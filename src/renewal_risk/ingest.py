"""Load a CRM or CS-platform export, map it to the canonical schema, clean it, and report on data quality.

The goal is to accept real-world exports without hand-editing: currency strings like "$1.2M", dates in
mixed formats, Yes/No booleans, Gainsight Red/Yellow/Green sentiment, NPS on either the 0-10 response
scale or the -100..100 account scale, and percentages written as 0.42 or 42. Every row that can't be scored is
counted, with its ARR when it has one, so a forecast never leaves renewals out without saying so.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import IO, Any

import numpy as np
import pandas as pd
import yaml

from .schema import ALIAS_INDEX, ALIAS_RANK, FIELD_BY_NAME, FIELDS, OUTCOME_SYNONYMS, REQUIRED, normalize_header
from .tables import read_table

TRUE_STRINGS = {"true", "t", "yes", "y", "1", "x", "checked", "on"}
FALSE_STRINGS = {"false", "f", "no", "n", "0", "", "unchecked", "off", "none"}
SENTIMENT_WORDS = {
    "red": 1.0,
    "poor": 1.0,
    "at risk": 1.0,
    "yellow": 3.0,
    "amber": 3.0,
    "neutral": 3.0,
    "average": 3.0,
    "green": 5.0,
    "good": 5.0,
    "healthy": 5.0,
}
SEGMENTS = {
    "smb": "SMB",
    "small business": "SMB",
    "small": "SMB",
    "velocity": "SMB",
    "mid market": "Mid-Market",
    "midmarket": "Mid-Market",
    "mm": "Mid-Market",
    "mid": "Mid-Market",
    "commercial": "Mid-Market",
    "enterprise": "Enterprise",
    "ent": "Enterprise",
    "strategic": "Enterprise",
    "large enterprise": "Enterprise",
}


class IngestError(ValueError):
    """Raised when an export cannot be scored at all (for example, a required column is missing)."""


@dataclass
class DataQualityReport:
    rows_in: int = 0
    rows_out: int = 0
    column_map: dict[str, str] = field(default_factory=dict)
    unmapped_columns: list[str] = field(default_factory=list)
    coverage: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    dropped: dict[str, int] = field(default_factory=dict)
    dropped_arr: dict[str, float] = field(default_factory=dict)  # ARR on the dropped rows, where it could be read

    def dropped_lines(self) -> list[str]:
        """One line per reason rows were left out, with the ARR they carried: '2 ($60,000 ARR): duplicate...'."""
        out = []
        for reason, n in self.dropped.items():
            arr = self.dropped_arr.get(reason, 0.0)
            out.append(f"{n}{f' (${arr:,.0f} ARR)' if arr > 0 else ''}: {reason}")
        return out

    def to_dict(self) -> dict[str, object]:
        return {
            "rows_in": self.rows_in,
            "rows_out": self.rows_out,
            "column_map": self.column_map,
            "unmapped_columns": self.unmapped_columns,
            "coverage": {k: round(v, 3) for k, v in self.coverage.items()},
            "warnings": self.warnings,
            "dropped": self.dropped,
            "dropped_arr": {k: round(v, 2) for k, v in self.dropped_arr.items()},
        }

    def summary(self) -> str:
        lines = [f"Rows: {self.rows_in} in, {self.rows_out} scored"]
        lines += [f"  dropped {line}" for line in self.dropped_lines()]
        lines.append("Columns mapped: " + ", ".join(f"{src} -> {dst}" for src, dst in self.column_map.items()))
        if self.unmapped_columns:
            lines.append("Ignored columns: " + ", ".join(self.unmapped_columns))
        sparse = [f"{k} {v:.0%}" for k, v in self.coverage.items() if 0 < v < 0.6]
        if sparse:
            lines.append("Partly filled columns (missing values are reweighted): " + ", ".join(sparse))
        lines.extend(f"Warning: {w}" for w in self.warnings)
        return "\n".join(lines)


def load_mapping(path: str | Path | None) -> dict[str, str]:
    """Read an optional YAML file of {source column: canonical field} overrides."""
    if path is None:
        return {}
    data = yaml.safe_load(Path(path).read_text()) or {}
    mapping = data.get("columns", data) if isinstance(data, dict) else None
    if not isinstance(mapping, dict):
        raise IngestError("Mapping file must be a YAML mapping of {source column: canonical field}")
    unknown = sorted(v for v in mapping.values() if v not in FIELD_BY_NAME)
    if unknown:
        raise IngestError(f"Mapping file targets unknown fields: {', '.join(unknown)}")
    return {normalize_header(k): v for k, v in mapping.items()}


def map_columns(columns: list[str], overrides: dict[str, str] | None = None) -> tuple[dict[str, str], list[str]]:
    """Return {source column: canonical field} and the list of columns that weren't used.

    When two columns fit one field, a mapping override wins, then the closest name: "ARR" beats "Annual Contract
    Value" for ARR and "Account ID" beats "Id", whichever order they come in.
    """
    overrides = {normalize_header(k): v for k, v in (overrides or {}).items()}
    best: dict[str, tuple[int, str]] = {}  # canonical field -> (rank, source column)
    for col in columns:
        key = normalize_header(col)
        target = overrides.get(key) or ALIAS_INDEX.get(key)
        if not target:
            continue
        rank = -1 if key in overrides else ALIAS_RANK[key]
        if target not in best or rank < best[target][0]:
            best[target] = (rank, col)
    chosen = {col: target for target, (_, col) in best.items()}
    return {c: chosen[c] for c in columns if c in chosen}, [c for c in columns if c not in chosen]


# Fields where picking the wrong one of two columns would change the forecast, so the choice is always reported.
_REPORT_CLASHES = ("account_id", "arr", "renewal_date", "outcome", "renewed_arr")


def _clashes(col_map: dict[str, str], unmapped: list[str]) -> list[str]:
    used = {target: col for col, target in col_map.items()}
    out = []
    for target in _REPORT_CLASHES:
        others = [c for c in unmapped if ALIAS_INDEX.get(normalize_header(c)) == target]
        if target in used and others:
            out.append(
                f'{FIELD_BY_NAME[target].label} read from "{used[target]}", not '
                + " or ".join(f'"{c}"' for c in others)
                + ". Pass a mapping file to use another column."
            )
    return out


_MULT = {"k": 1e3, "thousand": 1e3, "m": 1e6, "mm": 1e6, "mn": 1e6, "million": 1e6, "b": 1e9, "bn": 1e9, "billion": 1e9}
_CURRENCY = {"$": "$", "usd": "$", "us$": "$", "€": "€", "eur": "€", "£": "£", "gbp": "£", "cad": "CAD", "aud": "AUD"}
_CURRENCY_RE = re.compile(r"us\$|usd|eur|gbp|cad|aud|[$€£]")
_NUMBER_RE = re.compile(r"([-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?)\s*(thousand|million|billion|mm|mn|bn|[kmb])?")
# 85.000,00 or 1.200.000 or 850,5
_EURO_RE = re.compile(r"[-+]?(?:\d{1,3}(?:\.\d{3})+,\d{1,2}|\d{1,3}(?:\.\d{3}){2,}|\d+,\d{1,2})")


def parse_number(value: object) -> float:
    """Parse '$1,250.00', '1.2M', '35k', '(500)', '42%', '1.2E+06' and '85.000,00' into floats.

    Currency symbols are dropped, not converted. Unparseable values become NaN.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        return float(value)
    s = _CURRENCY_RE.sub("", str(value).strip().lower()).replace("%", "").strip()
    if s in {"", "-", "n/a", "na", "null", "none", "nan", "--"}:
        return np.nan
    negative = s.startswith("(") and s.endswith(")")
    s = s.strip("()").strip()
    # A comma with one or two digits after it is a decimal comma; every other comma separates thousands.
    s = s.replace(".", "").replace(",", ".") if _EURO_RE.fullmatch(s) else s.replace(",", "")
    m = _NUMBER_RE.fullmatch(s)
    if not m:
        return np.nan
    num = float(m.group(1)) * _MULT.get(m.group(2) or "", 1.0)
    return -num if negative else num


def _currencies(col: pd.Series) -> list[str]:
    """The currencies a money column names, by symbol or code."""
    found = {_CURRENCY[m] for v in col.astype(str).unique() for m in _CURRENCY_RE.findall(v.lower())}
    return sorted(found)


_DAY_MONTH_RE = re.compile(r"^\s*(\d{1,2})[/.-](\d{1,2})[/.-](?:\d{4}|\d{2})\b")


def parse_dates(col: pd.Series, label: str = "Dates", warnings: list[str] | None = None) -> pd.Series:
    """Dates in mixed formats, Excel day numbers included. Unparseable values become missing.

    03/04/2027 is March 4 unless the column shows it is written day first (a 31/03/2027 and nothing that can only
    be month first); then the whole column is read day first, and the report says so.
    """
    text = col.astype(str).str.strip()
    parts = text.str.extract(_DAY_MONTH_RE).astype(float)
    day_first = bool((parts[0] > 12).any())
    month_first = bool((parts[1] > 12).any())
    if day_first and warnings is not None:
        warnings.append(
            f"{label} mixes day-first and month-first dates (31/03/2027 and 03/31/2027); ones that could be either "
            "were read month first."
            if month_first
            else f"{label} is written day first (31/03/2027), so the whole column was read that way."
        )
    serial = pd.to_numeric(text.where(text.str.fullmatch(r"\d{5}(?:\.\d+)?")), errors="coerce")
    serial = serial.where(serial.between(20000, 80000))  # 1954 to 2119
    out = pd.to_datetime(col.mask((text == "") | serial.notna()), errors="coerce", format="mixed")
    if day_first and not month_first:
        # Only the 04/05/2027 kind: pandas would also swap month and day in 2027-06-07.
        slashed = parts[0].notna()
        out[slashed] = pd.to_datetime(text[slashed], errors="coerce", format="mixed", dayfirst=True)
    if serial.notna().any():
        out = out.fillna(pd.to_datetime(serial, unit="D", origin="1899-12-30").dt.normalize())
        if warnings is not None:
            warnings.append(f"{label} had Excel day numbers (46477); converted to dates.")
    return out


def parse_bool(value: object) -> float:
    """Return 1.0, 0.0 or NaN (unknown). Unknown is kept distinct from False on purpose."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    if isinstance(value, (bool, np.bool_)):
        return float(value)
    s = str(value).strip().lower()
    if s in TRUE_STRINGS:
        return 1.0
    if s in FALSE_STRINGS and s != "":
        return 0.0
    try:  # 1.0 / 0.0 from spreadsheets and numeric exports
        num = float(s)
    except ValueError:
        return np.nan
    return num if num in (0.0, 1.0) else np.nan


def parse_sentiment(value: object) -> float:
    """CSM sentiment on a 1-5 scale. Accepts numbers or Red/Yellow/Green words."""
    if isinstance(value, str) and value.strip().lower() in SENTIMENT_WORDS:
        return SENTIMENT_WORDS[value.strip().lower()]
    return parse_number(value)


def _as_percent(series: pd.Series, name: str, report: DataQualityReport) -> pd.Series:
    valid = series.dropna()
    if len(valid) and valid.abs().max() <= 1.0 and (valid != 0).any():
        report.warnings.append(f"{name} looked like fractions (max <= 1); converted to percent.")
        return series * 100.0
    return series


_TOTAL_WORDS = {"total", "totals", "grand total", "subtotal", "grand totals", "sum"}


def _footer_rows(df: pd.DataFrame) -> pd.Series:
    """Lines a report adds under the data: "Grand Total", "Confidential Information", a copyright notice."""
    ids = df["account_id"].astype(str).str.strip().str.lower().str.rstrip(":")
    others = [c for c in df.columns if c != "account_id"]
    lone = df["account_id"].notna() & df[others].isna().all(axis=1)
    return ids.isin(_TOTAL_WORDS) | lone


def _known_header(text: str) -> bool:
    return normalize_header(text) in ALIAS_INDEX


def ingest(
    source: str | Path | IO[Any] | pd.DataFrame,
    *,
    as_of: date | str | None = None,
    mapping: dict[str, str] | None = None,
    require_outcome: bool = False,
) -> tuple[pd.DataFrame, DataQualityReport]:
    """Load, map, clean and enrich an export. Returns the canonical frame and a data-quality report."""
    if isinstance(source, pd.DataFrame):
        raw = source.copy()
    else:
        named = {normalize_header(k) for k in mapping or {}}
        raw = read_table(
            source,
            known=lambda h: _known_header(h) or normalize_header(h) in named,
            dtype=str,
            keep_default_na=False,
        )
    report = DataQualityReport(rows_in=len(raw))
    col_map, unmapped = map_columns(list(raw.columns), mapping)
    report.column_map, report.unmapped_columns = col_map, unmapped
    report.warnings += _clashes(col_map, unmapped)

    missing = [f for f in REQUIRED if f not in col_map.values()]
    if require_outcome and "outcome" not in col_map.values():
        missing.append("outcome")
    if missing:
        raise IngestError(
            "Missing required columns: "
            + ", ".join(missing)
            + ". Rename them, or pass a mapping file (see examples/mapping.yaml)."
        )

    df = raw[list(col_map)].rename(columns=col_map)
    out = pd.DataFrame(index=df.index)
    for name in df.columns:
        f = FIELD_BY_NAME[name]
        col = df[name]
        if f.type == "str" or f.type == "category":
            out[name] = col.astype(str).str.strip().replace({"": np.nan, "nan": np.nan})
        elif f.type == "bool":
            out[name] = col.map(parse_bool).astype(float)
        elif f.type == "date":
            out[name] = parse_dates(col, f.label, report.warnings)
        elif name == "csm_sentiment":
            out[name] = col.map(parse_sentiment).astype(float)
        else:
            out[name] = col.map(parse_number).astype(float)
    money = _currencies(df["arr"])
    if len(money) > 1:
        report.warnings.append(
            f"ARR is in more than one currency ({', '.join(money)}). The amounts were added up as they are, not "
            "converted: convert the column to one currency first."
        )

    # Drop rows that cannot be scored, and say why.
    def _drop(mask: pd.Series, reason: str) -> None:
        n = int(mask.sum())
        if n:
            report.dropped[reason] = report.dropped.get(reason, 0) + n
            lost = float(out.loc[mask, "arr"].clip(lower=0).sum())
            report.dropped_arr[reason] = report.dropped_arr.get(reason, 0.0) + lost

    footer = _footer_rows(out)
    n_footer = int(footer.sum())
    if n_footer:  # not renewals, so their "ARR" isn't counted as left out
        report.dropped["report totals and footer lines"] = n_footer
        out = out[~footer]
    checks = (
        ("missing account_id", lambda d: d["account_id"].isna()),
        ("missing or invalid ARR", lambda d: d["arr"].isna() | (d["arr"] <= 0)),
        ("missing or unparseable renewal date", lambda d: d["renewal_date"].isna()),
    )
    for reason, test in checks:  # each check runs on the rows that survived the previous one
        mask = test(out)
        _drop(mask, reason)
        out = out[~mask]
    dupes = out["account_id"].duplicated(keep="first")
    if dupes.any() and not require_outcome:
        _drop(dupes, "another row with the same account ID (only the first is kept)")
        out = out[~dupes]

    if "outcome" in out.columns:
        normalized = out["outcome"].astype(str).str.strip().str.lower().map(OUTCOME_SYNONYMS)
        bad = normalized.isna()
        if require_outcome:
            _drop(bad, "unrecognized outcome value")
            out, normalized = out[~bad], normalized[~bad]
        out["outcome"] = normalized

    _normalize_scales(out, report)
    as_of_ts = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp(date.today())
    _derive(out, as_of_ts)

    if "account_name" not in out.columns:
        out["account_name"] = out["account_id"]
    out["account_name"] = out["account_name"].fillna(out["account_id"])

    report.rows_out = len(out)
    report.coverage = {
        f.name: float(out[f.name].notna().mean()) if f.name in out.columns and len(out) else 0.0
        for f in FIELDS
        if not f.history_only and not f.required
    }
    if report.rows_out == 0:
        raise IngestError("No scorable rows after cleaning. " + report.summary())
    return out.reset_index(drop=True), report


def _normalize_scales(df: pd.DataFrame, report: DataQualityReport) -> None:
    for pct in (
        "feature_adoption_pct",
        "price_increase_pct",
        "discount_pct",
        "reserved_capacity_utilization_pct",
        "connected_units_pct",
        "supported_firmware_pct",
        "sla_attainment_pct",
        "milestones_on_time_pct",
        "production_usage_pct",
        "deprecated_model_usage_pct",
        "ticket_reopen_rate_pct",
    ):
        if pct in df.columns:
            df[pct] = _as_percent(df[pct], pct, report)
    if "csat" in df.columns:
        valid = df["csat"].dropna()
        if len(valid) and valid.max() <= 5.0:
            df["csat"] = df["csat"] * 20.0  # 1-5 scale to percent
    if "nps" in df.columns:
        valid = df["nps"].dropna()
        if len(valid) and (valid.min() < 0 or valid.max() > 10):
            report.warnings.append("NPS looked like account-level scores (-100..100); mapped to the 0-10 scale.")
            df["nps"] = ((df["nps"].clip(-100, 100) + 100.0) / 20.0).round(1)
    if "csm_sentiment" in df.columns:
        valid = df["csm_sentiment"].dropna()
        if len(valid) and valid.max() > 5:
            df["csm_sentiment"] = (df["csm_sentiment"].clip(0, 100) / 20.0).clip(1, 5)
    if "segment" in df.columns:
        df["segment"] = df["segment"].map(lambda s: SEGMENTS.get(normalize_header(s), s) if isinstance(s, str) else s)
    for count in (
        "licensed_seats",
        "active_users",
        "active_users_prior",
        "tickets_90d",
        "p1_tickets_90d",
        "days_since_last_login",
        "days_since_last_meeting",
        "days_past_due",
        "committed_spend",
        "consumed_to_date",
        "consumption_30d",
        "consumption_30d_prior",
        "installed_units",
        "units_under_contract",
        "units_past_eosl",
        "contracted_hours",
        "hours_used",
    ):
        if count in df.columns:
            neg = df[count] < 0
            if neg.any():
                report.warnings.append(f"{int(neg.sum())} negative values in {count} treated as missing.")
                df.loc[neg, count] = np.nan


# Which inputs each derived signal is computed from, so a reason built on a derived signal can say where its
# data came from (seat utilization from ChurnZero's active users, say). Kept next to _derive: add a line here
# when you add a derived signal there.
DERIVED_FROM: dict[str, tuple[str, ...]] = {
    "seat_utilization": ("active_users", "licensed_seats"),
    "usage_trend_pct": ("active_users", "active_users_prior"),
    "tickets_per_100_seats": ("tickets_90d", "licensed_seats"),
    "commit_pacing_pct": ("committed_spend", "consumed_to_date"),
    "consumption_trend_pct": ("consumption_30d", "consumption_30d_prior"),
    "run_rate_vs_commit_pct": ("committed_spend", "consumption_30d"),
    "projected_commit_use_pct": ("committed_spend", "consumed_to_date", "consumption_30d"),
    "seat_change_pct": ("licensed_seats", "licensed_seats_prior"),
    "seat_compression": ("licensed_seats", "licensed_seats_prior", "consumption_30d", "consumption_30d_prior"),
    "contract_coverage_pct": ("installed_units", "units_under_contract"),
    "eosl_exposure_pct": ("installed_units", "units_past_eosl"),
    "hours_pacing_pct": ("contracted_hours", "hours_used"),
    "support_strain_flag": ("ticket_reopen_rate_pct", "ticket_resolution_hours"),
    "ticket_volume_change_pct": ("tickets_90d", "tickets_90d_prior"),
    "support_silence_flag": ("tickets_90d", "tickets_90d_prior"),
}


def rederive(df: pd.DataFrame, as_of: date | str | pd.Timestamp | None = None) -> pd.DataFrame:
    """Recompute derived signals after columns change (for example after a data add-on fills ticket counts)."""
    out = df.copy()
    _derive(out, pd.Timestamp(as_of) if as_of is not None else pd.Timestamp(date.today()))
    return out


def _derive(df: pd.DataFrame, as_of: pd.Timestamp) -> None:
    """Add the derived signals the scorecard and model use."""
    if {"active_users", "licensed_seats"} <= set(df.columns):
        seats = df["licensed_seats"].where(df["licensed_seats"] > 0)
        df["seat_utilization"] = (df["active_users"] / seats).clip(0, 1.5)
    if {"active_users", "active_users_prior"} <= set(df.columns):
        prior = df["active_users_prior"].where(df["active_users_prior"] > 0)
        df["usage_trend_pct"] = ((df["active_users"] - prior) / prior * 100.0).clip(-100, 200)
    if {"tickets_90d", "licensed_seats"} <= set(df.columns):
        seats = df["licensed_seats"].where(df["licensed_seats"] > 0)
        df["tickets_per_100_seats"] = (df["tickets_90d"] / seats * 100.0).clip(0, 500)
    # Each row is measured from its own snapshot date when one is given (history exports usually carry one,
    # because signals are captured some weeks before each renewal), otherwise from the as-of date.
    ref = df["snapshot_date"].fillna(as_of) if "snapshot_date" in df.columns else pd.Series(as_of, index=df.index)
    days_left = (df["renewal_date"] - ref).dt.days
    # Share of the current term elapsed, used to pace commits and hour blocks. Without a term start we assume
    # a 12-month term ending on the renewal date.
    if "term_start_date" in df.columns:
        term_days = (df["renewal_date"] - df["term_start_date"]).dt.days.where(lambda d: d > 0)
        elapsed = ((ref - df["term_start_date"]).dt.days / term_days).fillna(1 - days_left / 365.0)
    else:
        elapsed = 1 - days_left / 365.0
    elapsed = elapsed.clip(0.08, 1.0)
    if {"committed_spend", "consumed_to_date"} <= set(df.columns):
        commit = df["committed_spend"].where(df["committed_spend"] > 0)
        df["commit_pacing_pct"] = (df["consumed_to_date"] / (commit * elapsed) * 100).clip(0, 300)
    if {"consumption_30d", "consumption_30d_prior"} <= set(df.columns):
        prior = df["consumption_30d_prior"].where(df["consumption_30d_prior"] > 0)
        df["consumption_trend_pct"] = ((df["consumption_30d"] - prior) / prior * 100).clip(-100, 300)
    if {"committed_spend", "consumption_30d"} <= set(df.columns):
        commit = df["committed_spend"].where(df["committed_spend"] > 0)
        df["run_rate_vs_commit_pct"] = (df["consumption_30d"] * 12.17 / commit * 100).clip(0, 400)
    if {"committed_spend", "consumed_to_date", "consumption_30d"} <= set(df.columns):
        # Where the commit lands at term end if the last 30 days' run rate holds. Two-sided: well under 100%
        # means a smaller re-commit; well over it means overage, throttling or bill shock before renewal.
        commit = df["committed_spend"].where(df["committed_spend"] > 0)
        remaining = days_left.clip(lower=0) / 30.44 * df["consumption_30d"]
        df["projected_commit_use_pct"] = ((df["consumed_to_date"] + remaining) / commit * 100).clip(0, 400)
    if {"licensed_seats", "licensed_seats_prior"} <= set(df.columns):
        prior = df["licensed_seats_prior"].where(df["licensed_seats_prior"] > 0)
        df["seat_change_pct"] = ((df["licensed_seats"] - prior) / prior * 100).clip(-100, 300)
    if {"seat_change_pct", "consumption_trend_pct"} <= set(df.columns):
        # Seat compression: fewer seats while AI usage grows. The customer is substituting work, not leaving,
        # which is a repricing risk (contraction), not a churn signal.
        known = df["seat_change_pct"].notna() & df["consumption_trend_pct"].notna()
        flag = (df["seat_change_pct"] <= -10) & (df["consumption_trend_pct"] >= 10)
        df["seat_compression"] = flag.astype(float).where(known)
    if {"installed_units", "units_under_contract"} <= set(df.columns):
        units = df["installed_units"].where(df["installed_units"] > 0)
        df["contract_coverage_pct"] = (df["units_under_contract"] / units * 100).clip(0, 100)
    if {"installed_units", "units_past_eosl"} <= set(df.columns):
        units = df["installed_units"].where(df["installed_units"] > 0)
        df["eosl_exposure_pct"] = (df["units_past_eosl"] / units * 100).clip(0, 100)
    if {"contracted_hours", "hours_used"} <= set(df.columns):
        hours = df["contracted_hours"].where(df["contracted_hours"] > 0)
        df["hours_pacing_pct"] = (df["hours_used"] / (hours * elapsed) * 100).clip(0, 300)
    if {"ticket_reopen_rate_pct", "ticket_resolution_hours"} & set(df.columns):
        # Support strain: a quarter or more of tickets reopened, or a median fix time over five days.
        reopen = df.get("ticket_reopen_rate_pct", pd.Series(np.nan, index=df.index))
        hours = df.get("ticket_resolution_hours", pd.Series(np.nan, index=df.index))
        strain = (reopen >= 25) | (hours >= 120)
        df["support_strain_flag"] = strain.astype(float).where(reopen.notna() | hours.notna())
    if {"tickets_90d", "tickets_90d_prior"} <= set(df.columns):
        prior = df["tickets_90d_prior"]
        change = (df["tickets_90d"] - prior) / prior.where(prior > 0) * 100.0
        df["ticket_volume_change_pct"] = change.clip(-100, 300)
        # Support gone quiet: an account that used to file tickets has nearly stopped. Practitioners read a
        # sudden silence as disengagement more often than as a product that suddenly works.
        known = df["tickets_90d"].notna() & prior.notna()
        silent = (prior >= 6) & (df["tickets_90d"] <= prior * 0.3)
        df["support_silence_flag"] = silent.astype(float).where(known)
    if "contract_start_date" in df.columns:
        # Tenure at the renewal being scored, so training history and the current book measure the same thing.
        df["tenure_months"] = ((df["renewal_date"] - df["contract_start_date"]).dt.days / 30.44).clip(lower=0)
    # Drives urgency and some alerts, never the model.
    df["days_to_renewal"] = days_left.astype(float)
