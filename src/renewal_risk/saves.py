"""Save tracker: which plays were run on which renewals, and what happened when they came due.

The scorer says who is at risk and what to do. This closes the loop with one CSV the team keeps:

1. **Track.** :func:`add_renewals` adds each scored renewal once, with its tier, odds, recommended play and
   forecast call as they stood that day. Later runs never rewrite that first call, so nothing is graded with
   hindsight.
2. **Fill in.** The team writes which play was run and when, and how the renewal ended.
   :func:`apply_outcomes` can fill the endings from a CRM export of closed renewals.
3. **Compare.** :func:`review_saves` shows renewal results and dollars by tier, by play and by forecast
   category, against what the scorer expected at the time.

The comparison is honest about its limits. Accounts that got a play weren't chosen at random, so a gap between
them and the rest is not proof the play caused it. Small groups say they are too small to judge.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import date
from importlib import resources
from pathlib import Path
from typing import IO, Any

import numpy as np
import pandas as pd
import yaml

from .changes import TIER_ORDER
from .forecast import (
    CATEGORIES,
    CATEGORY_LABELS,
    COMMIT,
    fiscal_quarter,
    load_forecast_config,
    normalize_rep_call,
)
from .ingest import ingest, parse_dates, parse_number
from .pipeline import fmt_money, plural
from .playbook import default_playbook
from .schema import OUTCOME_SYNONYMS
from .tables import read_table

# What the scorer knew the day a renewal was first tracked, then what the team fills in.
SCORED_COLUMNS = (
    "account_id",
    "account_name",
    "segment",
    "csm_owner",
    "renewal_date",
    "arr",
    "tracked_on",
    "risk_tier",
    "churn_probability",
    "expected_renewed",
    "recommended_play",
    "forecast_category",
    "rep_call",
)
TEAM_COLUMNS = ("play_run", "play_started", "outcome", "renewed_arr", "notes")
TRACKER_COLUMNS = (*SCORED_COLUMNS, *TEAM_COLUMNS)
REQUIRED = ("account_id", "renewal_date", "arr", "risk_tier", "churn_probability")

YES = {"yes", "y", "x", "true", "1", "1.0", "done", "ran", "recommended"}
NO = {"", "no", "n", "none", "nan", "false", "0", "0.0", "not run", "skipped", "n/a", "-"}
Z95 = 1.96
KEPT = ("renewed", "contracted")
NOT_PROOF = (
    "Accounts that got a play weren't chosen at random, so a gap between them and the rest is not proof the play "
    "caused it."
)


class SavesError(ValueError):
    pass


# --------------------------------------------------------------------------------------------- config


@dataclass(frozen=True)
class SavesConfig:
    at_risk_tiers: tuple[str, ...] = ("critical", "high")
    min_to_judge: int = 20
    match_days: int = 120
    raw: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)


def _read_yaml(text: str) -> dict[str, Any]:
    data = yaml.safe_load(text) or {}
    if not isinstance(data, dict):
        raise SavesError("Save tracker rules must be a YAML mapping")
    return data


def parse_saves_config(data: dict[str, Any]) -> SavesConfig:
    unknown = set(data) - {"at_risk_tiers", "min_to_judge", "match_days"}
    if unknown:
        raise SavesError(f"Save tracker rules: unknown key {', '.join(sorted(map(str, unknown)))}")
    tiers = data.get("at_risk_tiers")
    if not isinstance(tiers, list) or not tiers:
        raise SavesError("Save tracker rules: at_risk_tiers must be a list of risk tiers, such as [critical, high]")

    def whole(key: str, lo: int, hi: int) -> int:
        v = data.get(key)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v != int(v) or not lo <= v <= hi:
            raise SavesError(f"Save tracker rules: {key} must be a whole number from {lo} to {hi}")
        return int(v)

    return SavesConfig(
        at_risk_tiers=tuple(str(t).strip().lower() for t in tiers),
        min_to_judge=whole("min_to_judge", 5, 1000),
        match_days=whole("match_days", 0, 365),
        raw=data,
    )


def load_saves_config(path: str | Path | None = None, *, settings: dict[str, Any] | None = None) -> SavesConfig:
    """The built-in rules, then ``settings`` (a settings file's saves section), then ``path``'s keys."""
    data = _read_yaml(resources.files("renewal_risk").joinpath("saves_rules/default.yaml").read_text())
    data.update(settings or {})
    if path is not None:
        data.update(_read_yaml(Path(path).read_text()))
    return parse_saves_config(data)


# -------------------------------------------------------------------------------------------- tracker


def _blank(v: Any) -> bool:
    return v is None or (not isinstance(v, str) and bool(pd.isna(v))) or not str(v).strip()


def _text(col: pd.Series) -> pd.Series:
    return pd.Series(["" if _blank(v) else str(v).strip() for v in col], index=col.index, dtype=object)


def _share(col: pd.Series) -> pd.Series:
    """Odds as 0 to 1, whether the file holds 0.35 or 35%."""
    percent = col.astype(str).str.contains("%", regex=False)
    v = col.map(parse_number).astype(float)
    return v.where(~percent, v / 100)


def empty_tracker() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype=object) for c in TRACKER_COLUMNS})


def _known(text: str) -> bool:
    return text.strip().lower().replace(" ", "_") in TRACKER_COLUMNS


def read_tracker(source: str | Path | IO[Any] | pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """A tracker CSV with its columns typed, and what in it couldn't be read. IDs stay text."""
    raw = source.copy() if isinstance(source, pd.DataFrame) else read_table(source, known=_known, dtype=str)
    raw.columns = [str(c).strip().lower().replace(" ", "_") for c in raw.columns]
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise SavesError(
            f"That isn't a save tracker: no {', '.join(missing)} column. Start one from a scored book with "
            "`renewal-risk saves save_tracker.csv --add out/scored_accounts.csv`."
        )
    warnings: list[str] = []
    out = raw.loc[~_text(raw["account_id"]).eq("")].reset_index(drop=True)
    for c in TRACKER_COLUMNS:
        if c not in out.columns:
            out[c] = None
    for c in ("arr", "renewed_arr", "expected_renewed"):
        text = _text(out[c])
        out[c] = out[c].map(parse_number).astype(float)
        bad = int((out[c].isna() & text.ne("")).sum())
        if bad:
            warnings.append(f"{plural(bad, 'row')} with an amount in {c} that couldn't be read.")
    out["churn_probability"] = _share(out["churn_probability"])
    for c, label in (("renewal_date", "Renewal dates"), ("play_started", "Play dates"), ("tracked_on", "Track dates")):
        text = _text(out[c])
        out[c] = parse_dates(out[c], label, warnings)
        bad = int((out[c].isna() & text.ne("")).sum())
        if bad:
            warnings.append(f"{plural(bad, 'row')} with a date in {c} that couldn't be read.")
    for c in ("account_id", "account_name", "segment", "csm_owner", "recommended_play", "play_run", "notes"):
        out[c] = _text(out[c])
    out["risk_tier"] = _text(out["risk_tier"]).str.lower()
    calls = load_forecast_config()
    for c in ("forecast_category", "rep_call"):
        out[c] = [normalize_rep_call(v, calls) if not _blank(v) else None for v in out[c]]
    said = _text(out["outcome"])
    out["outcome"] = said.str.lower().map(OUTCOME_SYNONYMS)
    bad_words = sorted(set(said[out["outcome"].isna() & said.ne("")]))
    if bad_words:
        n = int((out["outcome"].isna() & said.ne("")).sum())
        shown = ", ".join(repr(w) for w in bad_words[:3])
        warnings.append(
            f"{plural(n, 'row')} with an outcome that isn't renewed, contracted or churned ({shown}), counted as open."
        )
    return out, warnings


def _write_ready(tracker: pd.DataFrame) -> pd.DataFrame:
    """The tracker as a sheet a person fills in: labels, plain dates, whole dollars."""
    t = tracker.copy()
    extra = [c for c in t.columns if c not in TRACKER_COLUMNS]
    t = t[[*TRACKER_COLUMNS, *extra]]
    for c in ("renewal_date", "tracked_on", "play_started"):
        d = pd.to_datetime(t[c], errors="coerce")
        t[c] = ["" if pd.isna(x) else x.date().isoformat() for x in d]
    for c in ("arr", "expected_renewed", "renewed_arr"):
        t[c] = pd.to_numeric(t[c], errors="coerce").round(0).astype("Int64")
    for c in ("forecast_category", "rep_call"):
        t[c] = [CATEGORY_LABELS.get(v, "") if isinstance(v, str) else "" for v in t[c]]
    return t


def tracker_csv(tracker: pd.DataFrame) -> str:
    return str(_write_ready(tracker).to_csv(index=False))


def _find(tracker: pd.DataFrame, by_id: dict[str, list[int]], account_id: str, due: Any, days: int) -> int | None:
    """The tracked renewal for an account whose date is closest to ``due``, within ``days``."""
    rows = by_id.get(account_id, [])
    if pd.isna(due):
        return rows[0] if len(rows) == 1 else None
    gaps = [
        (abs((tracker.at[i, "renewal_date"] - due).days), i) for i in rows if pd.notna(tracker.at[i, "renewal_date"])
    ]
    best = min(gaps, default=None)
    return best[1] if best is not None and best[0] <= days else None


def _by_id(tracker: pd.DataFrame) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for i, a in tracker["account_id"].astype(str).items():
        out.setdefault(a, []).append(int(str(i)))
    return out


def add_renewals(
    tracker: pd.DataFrame | None,
    scored: pd.DataFrame,
    *,
    as_of: date,
    forecast: pd.DataFrame | None = None,
    config: SavesConfig | None = None,
) -> tuple[pd.DataFrame, int]:
    """Add scored renewals the tracker doesn't hold yet. Returns the tracker and how many were added.

    ``scored`` is a scored book (``scored_accounts.csv`` or ``ScoreResult.accounts``) and ``forecast`` the matching
    ``forecast_accounts.csv``. A renewal already tracked keeps its first tier, odds and forecast call: grading a
    call that was updated the week before the renewal would flatter it.
    """
    cfg = config or load_saves_config()
    need = {"account_id", "arr", "renewal_date", "risk_tier", "churn_probability"} - set(scored.columns)
    if need:
        raise SavesError(f"That isn't a scored book: no {', '.join(sorted(need))} column. Pass scored_accounts.csv.")
    base = empty_tracker() if tracker is None else tracker.reset_index(drop=True)
    by_id = _by_id(base)
    calls: dict[str, tuple[Any, Any]] = {}
    if forecast is not None:
        fcfg = load_forecast_config()
        cat = "category" if "category" in forecast.columns else "forecast_category"
        if cat not in forecast.columns or "account_id" not in forecast.columns:
            raise SavesError("That isn't a renewal forecast: pass forecast_accounts.csv from `renewal-risk forecast`.")
        reps = forecast["rep_call"] if "rep_call" in forecast.columns else pd.Series([None] * len(forecast))
        for a, c, r in zip(forecast["account_id"].astype(str), forecast[cat], reps, strict=True):
            calls[a] = (normalize_rep_call(c, fcfg), normalize_rep_call(r, fcfg))
    due = pd.to_datetime(scored["renewal_date"], errors="coerce")
    rows = []
    for (_, r), d in zip(scored.iterrows(), due, strict=True):
        a = str(r["account_id"])
        if pd.isna(d) or pd.isna(r["arr"]) or _find(base, by_id, a, d, cfg.match_days) is not None:
            continue
        arr, p = float(r["arr"]), float(r["churn_probability"])
        loss = r.get("expected_arr_loss")
        category, rep = calls.get(a, (None, None))
        rows.append(
            {
                "account_id": a,
                "account_name": r.get("account_name", ""),
                "segment": r.get("segment", ""),
                "csm_owner": r.get("csm_owner", ""),
                "renewal_date": d,
                "arr": arr,
                "tracked_on": pd.Timestamp(as_of),
                "risk_tier": str(r["risk_tier"]),
                "churn_probability": p,
                "expected_renewed": arr - float(loss) if loss is not None and pd.notna(loss) else arr * (1 - p),
                "recommended_play": r.get("save_play", ""),
                "forecast_category": category,
                "rep_call": rep,
                "play_run": "",
                "play_started": pd.NaT,
                "outcome": None,
                "renewed_arr": math.nan,
                "notes": "",
            }
        )
    if not rows:
        return base, 0
    new = pd.DataFrame(rows).sort_values("renewal_date", kind="stable")
    out = new if base.empty else pd.concat([base.astype(object), new.astype(object)], ignore_index=True)
    return read_tracker(out.reset_index(drop=True))[0], len(rows)


def apply_outcomes(
    tracker: pd.DataFrame, closed: pd.DataFrame, *, config: SavesConfig | None = None
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Fill in blank outcomes from closed renewals (account_id, outcome, and renewal_date and renewed_arr if known).

    An outcome the team already wrote stays, and a disagreement is counted so someone looks.
    """
    cfg = config or load_saves_config()
    t = tracker.reset_index(drop=True).copy()
    by_id = _by_id(t)
    counts = {"filled": 0, "unmatched": 0, "disagree": 0}
    due = pd.to_datetime(closed["renewal_date"], errors="coerce") if "renewal_date" in closed.columns else None
    for n, (_, r) in enumerate(closed.iterrows()):
        i = _find(t, by_id, str(r["account_id"]), pd.NaT if due is None else due.iloc[n], cfg.match_days)
        if i is None:
            counts["unmatched"] += 1
            continue
        if _blank(t.at[i, "outcome"]):
            t.at[i, "outcome"] = r["outcome"]
            counts["filled"] += 1
        elif t.at[i, "outcome"] != r["outcome"]:
            counts["disagree"] += 1
            continue
        if pd.isna(t.at[i, "renewed_arr"]) and pd.notna(r.get("renewed_arr")):
            t.at[i, "renewed_arr"] = float(r["renewed_arr"])
    return t, counts


def read_outcomes(source: Any, *, as_of: date | None = None, mapping: dict[str, str] | None = None) -> pd.DataFrame:
    """Closed renewals from the same past-renewals export the model trains on."""
    df, _ = ingest(source, as_of=as_of, mapping=mapping, require_outcome=True)
    return df


# --------------------------------------------------------------------------------------------- review


@dataclass
class SavesReport:
    renewals: pd.DataFrame  # one row per tracked renewal, with what counted
    summary: dict[str, Any]
    config: SavesConfig


def wilson(k: int, n: int) -> tuple[float, float]:
    """A 95% range for a rate. It stays sensible at 0%, at 100% and for small groups."""
    if n <= 0:
        return 0.0, 1.0
    p, z2 = k / n, Z95**2
    mid = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = Z95 / (1 + z2 / n) * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return max(0.0, mid - half), min(1.0, mid + half)


def _group(d: pd.DataFrame, cfg: SavesConfig) -> dict[str, Any]:
    """Results for a set of closed renewals, against what the scorer expected when each was first tracked."""
    n = len(d)
    kept = int(d["outcome"].isin(KEPT).sum())
    arr = float(d["arr"].sum())
    lo, hi = wilson(kept, n)
    expected = float((1 - d["churn_probability"]).sum())
    return {
        "renewals": n,
        "renewed": kept,
        "downsold": int((d["outcome"] == "contracted").sum()),
        "churned": n - kept,
        "renewal_rate": round(kept / n, 4) if n else None,
        "range": [round(lo, 4), round(hi, 4)] if n else None,
        "expected_renewed": round(expected, 1),
        "expected_rate": round(expected / n, 4) if n else None,
        "arr": round(arr, 2),
        "arr_kept": round(float(d["kept_arr"].sum()), 2),
        "arr_lost": round(float((d["arr"] - d["kept_arr"]).sum()), 2),
        "arr_expected": round(float(d["expected_renewed"].sum()), 2),
        "grr": round(float(d["kept_arr"].sum()) / arr, 4) if arr > 0 else None,
        "enough": n >= cfg.min_to_judge,
    }


def _in_line(d: pd.DataFrame) -> str:
    """Whether actual churn sits inside the range the odds allow for a group this size."""
    p = d["churn_probability"].to_numpy(float)
    expected, sd = float(p.sum()), math.sqrt(float((p * (1 - p)).sum()))
    actual = int((d["outcome"] == "churned").sum())
    if abs(actual - expected) <= max(Z95 * sd, 0.5):
        return "in line"
    return "more churn than expected" if actual > expected else "less churn than expected"


def _same_tier(closed: pd.DataFrame, tiers: list[str], cfg: SavesConfig) -> dict[str, Any]:
    """Play against no play inside each tier, then across tiers weighted by how much each can say.

    Comparing all plays with all non-plays would mostly compare risky accounts with safe ones. Staying inside a
    tier removes the part of that the scorer can see, and no more.
    """
    rows: list[dict[str, Any]] = []
    num = den = var = 0.0
    for tier in tiers:
        d = closed[closed["risk_tier"] == tier]
        a, b = d[d["got_play"]], d[~d["got_play"]]
        row: dict[str, Any] = {"tier": tier, "with_play": _group(a, cfg), "no_play": _group(b, cfg), "gap": None}
        if len(a) and len(b):
            ka, kb = row["with_play"]["renewed"], row["no_play"]["renewed"]
            row["gap"] = round(ka / len(a) - kb / len(b), 4)
            w = len(a) * len(b) / (len(a) + len(b))
            # One success and one failure added to each side keeps a 100% group from claiming certainty.
            pa, pb = (ka + 1) / (len(a) + 2), (kb + 1) / (len(b) + 2)
            num, den = num + w * row["gap"], den + w
            var += w * w * (pa * (1 - pa) / len(a) + pb * (1 - pb) / len(b))
        rows.append(row)
    both = [r for r in rows if r["gap"] is not None]
    n_play = sum(r["with_play"]["renewals"] for r in both)
    n_none = sum(r["no_play"]["renewals"] for r in both)
    out: dict[str, Any] = {"tiers": rows, "n_play": n_play, "n_none": n_none, "gap": None, "range": None}
    out["enough"] = min(n_play, n_none) >= cfg.min_to_judge
    if den > 0:
        gap, se = num / den, math.sqrt(var) / den
        out["gap"] = round(gap, 4)
        out["range"] = [round(max(-1.0, gap - Z95 * se), 4), round(min(1.0, gap + Z95 * se), 4)]
    return out


def _forecast_part(closed: pd.DataFrame, cfg: SavesConfig, start_month: int) -> dict[str, Any]:
    """Expected against actual by quarter, and how each forecast call held up."""

    def by_call(d: pd.DataFrame, column: str) -> list[dict[str, Any]]:
        parts = [(c, d[d[column] == c]) for c in CATEGORIES]
        return [{"category": c, "label": CATEGORY_LABELS[c], **_group(x, cfg)} for c, x in parts if len(x)]

    quarters = []
    if len(closed):
        qs = [fiscal_quarter(d.date(), start_month) for d in closed["renewal_date"]]
        keyed = closed.assign(_key=[q.key for q in qs], _label=[q.label for q in qs])
        for _, d in keyed.groupby("_key", sort=True):
            quarters.append({"quarter": str(d["_label"].iloc[0]), **_group(d, cfg)})
    called = closed[closed["forecast_category"].notna()]
    out: dict[str, Any] = {"by_quarter": quarters, "by_category": by_call(called, "forecast_category"), "rep": None}
    # Commit against commit, on renewals both of them called. Counting who was right on each disagreement would
    # favor whoever is more hopeful, because most renewals renew.
    both = called[called["rep_call"].notna()]
    if len(both):
        out["rep"] = {
            "both_called": len(both),
            "by_category": by_call(both, "rep_call"),
            "rep_commit": _group(both[both["rep_call"] == COMMIT], cfg),
            "model_commit": _group(both[both["forecast_category"] == COMMIT], cfg),
        }
    return out


def _play_names(d: pd.DataFrame) -> pd.Series:
    """The play that was run, by name: a yes means the recommended one, and any other name is kept as written."""
    pb = default_playbook()
    known = {p["name"].lower(): p["name"] for part in (pb.alerts, pb.groups, pb.special) for p in part.values()}
    known |= {name.lower(): name for name in d["recommended_play"] if name}
    out = []
    for said, rec in zip(d["play_run"], d["recommended_play"], strict=True):
        key = " ".join(str(said).lower().split())
        if key in NO:
            out.append("")
        elif key in YES:
            out.append(rec or "Play not named")
        else:
            out.append(known.get(key, str(said).strip()))
    return pd.Series(out, index=d.index, dtype=object)


def review_saves(
    tracker: pd.DataFrame,
    config: SavesConfig | None = None,
    *,
    as_of: date | None = None,
    warnings: list[str] | None = None,
    fiscal_year_start_month: int = 1,
) -> SavesReport:
    """What happened to every tracked renewal, by tier, play and forecast call."""
    cfg = config or load_saves_config()
    today = pd.Timestamp(as_of or date.today())
    said = list(warnings or [])
    d = tracker.reset_index(drop=True)
    usable = d["arr"].notna() & d["renewal_date"].notna() & d["churn_probability"].between(0, 1)
    if not usable.all():
        said.append(f"{plural(int((~usable).sum()), 'row')} left out: no readable ARR, renewal date or churn odds.")
    again = usable & d.duplicated(["account_id", "renewal_date"])
    if again.any():
        said.append(f"{plural(int(again.sum()), 'row')} left out: the same account and renewal date twice.")
    d = d[usable & ~again].reset_index(drop=True)
    d["play"] = _play_names(d)
    d["got_play"] = d["play"].ne("")
    # A play that began after the renewal date can't have helped it.
    late = d["got_play"] & d["play_started"].notna() & (d["play_started"] > d["renewal_date"])
    if late.any():
        d.loc[late, "got_play"] = False
        said.append(f"{plural(int(late.sum()), 'play')} started after the renewal date, not counted as a play.")
    d["expected_renewed"] = d["expected_renewed"].fillna(d["arr"] * (1 - d["churn_probability"])).astype(float)

    is_closed = d["outcome"].notna()
    # A renewal kept at $0 is a blank someone typed as zero, not a free contract.
    amount = d["renewed_arr"].where(d["renewed_arr"] > 0)
    no_amount = is_closed & d["outcome"].isin(KEPT) & amount.isna()
    renewed = amount.fillna(d["arr"]).where(d["outcome"] != "churned", 0.0)
    # Kept ARR leaves expansion out, as gross retention does.
    d["kept_arr"] = np.where(is_closed, np.minimum(renewed, d["arr"]), np.nan)
    d["net_arr"] = np.where(is_closed, renewed, np.nan)
    down = int((no_amount & (d["outcome"] == "contracted")).sum())
    if down:
        said.append(
            f"{plural(down, 'downsell')} with no renewed ARR, counted at full ARR, so kept ARR reads too high. "
            "Fill in renewed_arr to fix it."
        )
    overdue = ~is_closed & (d["renewal_date"] < today)
    d["status"] = np.where(is_closed, "closed", np.where(overdue, "outcome missing", "open"))
    d["is_save"] = d["got_play"] & d["outcome"].isin(KEPT) & d["risk_tier"].isin(cfg.at_risk_tiers)

    closed = d[is_closed]
    seen = set(d["risk_tier"])
    tiers = [t for t in TIER_ORDER if t in seen] + sorted(seen - set(TIER_ORDER))
    by_tier = [
        {"tier": t, **_group(c, cfg), "churn_vs_expected": _in_line(c)}
        for t in tiers
        if len(c := closed[closed["risk_tier"] == t])
    ]
    played = closed[closed["got_play"]]
    by_play = [{"play": str(name), **_group(g, cfg)} for name, g in played.groupby("play", sort=True)]
    by_play.sort(key=lambda r: (-r["arr"], r["play"]))
    at_risk = played[played["risk_tier"].isin(cfg.at_risk_tiers)]
    saves = at_risk[at_risk["is_save"]]
    totals = _group(closed, cfg)
    totals["nrr"] = round(float(closed["net_arr"].sum()) / totals["arr"], 4) if totals["arr"] > 0 else None
    summary = {
        "as_of": today.date().isoformat(),
        "tracked": len(d),
        "closed": len(closed),
        "open": int((~is_closed & ~overdue).sum()),
        "outcome_missing": {"renewals": int(overdue.sum()), "arr": round(float(d.loc[overdue, "arr"].sum()), 2)},
        "at_risk_tiers": list(cfg.at_risk_tiers),
        "min_to_judge": cfg.min_to_judge,
        "totals": totals,
        "saves": {
            "at_risk_with_play": len(at_risk),
            "renewed": len(saves),
            "arr_with_play": round(float(at_risk["arr"].sum()), 2),
            "arr_kept": round(float(saves["kept_arr"].sum()), 2),
        },
        "by_tier": by_tier,
        "same_tier": _same_tier(closed, tiers, cfg),
        "by_play": by_play,
        "forecast": _forecast_part(closed, cfg, fiscal_year_start_month),
        "warnings": said,
        "not_proof": NOT_PROOF,
    }
    return SavesReport(renewals=d, summary=summary, config=cfg)


# ---------------------------------------------------------------------------------------------- words


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.0f}%"


def _points(x: float) -> str:
    return f"{100 * x:+.0f}"


def _tier_words(tiers: list[str] | tuple[str, ...]) -> str:
    return " or ".join(tiers)


def comparison_line(s: dict[str, Any]) -> str:
    """Play against no play inside the same tier, in one honest sentence or two."""
    c = s["same_tier"]
    if c["gap"] is None:
        return "No tier has closed renewals both with and without a play yet, so there is nothing to compare."
    if not c["enough"]:
        return (
            f"Too few to compare plays with no plays: {c['n_play']} with and {c['n_none']} without in the same tiers, "
            f"and each side needs {s['min_to_judge']}."
        )
    lo, hi = c["range"]
    points = round(100 * c["gap"])
    how = f"{plural(abs(points), 'point')} {'more' if points > 0 else 'less'} often than" if points else "as often as"
    text = (
        f"Inside the same tier, renewals with a play renewed {how} those without "
        f"(95% range {_points(lo)} to {_points(hi)}). "
    )
    if lo <= 0 <= hi:
        return text + "That range includes zero, so this many renewals can't tell the two apart."
    return text + "That is more than chance alone would explain. " + NOT_PROOF


def _rank_line(s: dict[str, Any]) -> str | None:
    rows = [r for r in s["by_tier"] if r["enough"]]
    if len(rows) < 2:
        return None
    churn = [1 - r["renewal_rate"] for r in rows]
    listed = ", ".join(f"{r['tier']} {_pct(c)}" for r, c in zip(rows, churn, strict=True))
    right = all(a >= b for a, b in zip(churn, churn[1:], strict=False))
    return f"Churn by tier when first tracked: {listed}. " + (
        "The tiers ranked risk in the right order."
        if right
        else "The tiers did not rank risk in order: check the model."
    )


def headline(report: SavesReport) -> list[str]:
    s = report.summary
    t, sv = s["totals"], s["saves"]
    miss = s["outcome_missing"]
    if not s["closed"]:
        lines = [f"{plural(s['tracked'], 'renewal')} tracked, none closed yet. Results show here as outcomes come in."]
    else:
        lines = [
            f"{t['renewals']:,} of {plural(s['tracked'], 'tracked renewal')} closed: {_pct(t['renewal_rate'])} "
            f"renewed, and {fmt_money(t['arr_kept'])} of {fmt_money(t['arr'])} was kept "
            f"({100 * (t['grr'] or 0):.1f}% GRR)."
        ]
        if sv["at_risk_with_play"]:
            lines.append(
                f"Saves: {sv['renewed']} of {plural(sv['at_risk_with_play'], 'renewal')} that were "
                f"{_tier_words(s['at_risk_tiers'])} risk and got a play renewed, worth {fmt_money(sv['arr_kept'])}."
            )
        lines.append(comparison_line(s))
        rank = _rank_line(s)
        if rank:
            lines.append(rank)
        diff = t["arr_kept"] - t["arr_expected"]
        lines.append(
            f"The scorer expected {fmt_money(t['arr_expected'])} to renew. {fmt_money(t['arr_kept'])} did, "
            f"{fmt_money(abs(diff))} {'more' if diff >= 0 else 'less'}."
        )
    if miss["renewals"]:
        lines.append(
            f"{plural(miss['renewals'], 'renewal')} ({fmt_money(miss['arr'])}) past the renewal date with no outcome "
            "written down. They are in none of the numbers above, so fill them in first."
        )
    return lines


def reading(r: dict[str, Any], s: dict[str, Any]) -> str:
    """What a row can support: its 95% range, or that it's too small."""
    if not r["enough"]:
        return f"Too few to judge (under {s['min_to_judge']})"
    return f"95% range {_pct(r['range'][0])} to {_pct(r['range'][1])}"


def _cell(x: Any) -> str:
    return str(x).replace("|", "/").replace("\n", " ")


_HEAD = "| Closed | Renewed | Rate | Expected rate | ARR up | ARR kept | ARR lost | How sure |"
_RULE = "|---:|---:|---:|---:|---:|---:|---:|---|"


def _row(label: str, r: dict[str, Any], s: dict[str, Any]) -> str:
    return (
        f"| {_cell(label)} | {r['renewals']} | {r['renewed']} | {_pct(r['renewal_rate'])} | "
        f"{_pct(r['expected_rate'])} | {fmt_money(r['arr'])} | {fmt_money(r['arr_kept'])} | "
        f"{fmt_money(r['arr_lost'])} | {reading(r, s)} |"
    )


def rep_line(rep: dict[str, Any]) -> str:
    """The rep's commits against the model's, on the renewals both of them called."""

    def part(who: str, g: dict[str, Any]) -> str:
        if not g["renewals"]:
            return f"{who} called none commit"
        churned = f"{g['churned']} of the {g['renewals']} {who} called commit churned"
        return f"{churned} ({_pct(1 - g['renewal_rate'])}, {fmt_money(g['arr_lost'])} lost, downsells included)"

    r, m = rep["rep_commit"], rep["model_commit"]
    both = plural(rep["both_called"], "renewal")
    text = f"On {both} that both called: {part('the rep', r)}, and {part('the model', m)}."
    return text if r["enough"] and m["enough"] else text + " Too few commits to call either one better."


def saves_markdown(report: SavesReport) -> str:
    s = report.summary
    out = ["# Save tracker", "", f"As of {s['as_of']}.", ""]
    out += [f"- {line}" for line in headline(report)]
    if s["warnings"]:
        out += ["", "**Check these rows**", ""] + [f"- {w}" for w in s["warnings"]]
    if not s["closed"]:
        return "\n".join(out) + "\n"
    out += [
        "",
        f"> **{NOT_PROOF}** Teams put effort where they see trouble or hope, and some of that never reaches the score.",
        "",
        "## By risk tier",
        "",
        "Tiers and expected rates are as they stood the day each renewal was first tracked.",
        "",
        "| Tier " + _HEAD,
        "|---" + _RULE,
        *[_row(r["tier"], r, s) for r in s["by_tier"]],
        "",
        "Churn against the odds: " + "; ".join(f"{r['tier']} {r['churn_vs_expected']}" for r in s["by_tier"]) + ".",
        "",
        "## With a play and without, inside each tier",
        "",
        comparison_line(s),
        "",
        "| Tier | With a play | Renewed | No play logged | Renewed | Gap in points |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in s["same_tier"]["tiers"]:
        a, b = r["with_play"], r["no_play"]
        gap = "n/a" if r["gap"] is None else _points(r["gap"])
        out.append(
            f"| {r['tier']} | {a['renewals']} | {_pct(a['renewal_rate'])} | {b['renewals']} | "
            f"{_pct(b['renewal_rate'])} | {gap} |"
        )
    out += ["", "## By play", ""]
    if s["by_play"]:
        out += ["| Play " + _HEAD, "|---" + _RULE, *[_row(r["play"], r, s) for r in s["by_play"]]]
        out += ["", "Plays go to different kinds of trouble, so don't rank them by rate. Compare each with its own"]
        out[-1] += " expected rate."
    else:
        out.append("No play logged on a closed renewal yet.")
    f = s["forecast"]
    out += ["", "## Forecast against what happened", "", "| Quarter " + _HEAD, "|---" + _RULE]
    out += [_row(r["quarter"], r, s) for r in f["by_quarter"]]
    if f["by_category"]:
        out += ["", "| Model's call " + _HEAD, "|---" + _RULE, *[_row(r["label"], r, s) for r in f["by_category"]]]
    else:
        out += ["", "Add `--forecast forecast_accounts.csv` when you track renewals to grade the commit call too."]
    if f["rep"]:
        out += ["", "| Rep's call " + _HEAD, "|---" + _RULE]
        out += [_row(r["label"], r, s) for r in f["rep"]["by_category"]]
        out += ["", rep_line(f["rep"])]
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------------------------- output


RESULT_COLUMNS = (
    "account_id",
    "account_name",
    "csm_owner",
    "renewal_date",
    "arr",
    "risk_tier",
    "churn_probability",
    "play",
    "got_play",
    "outcome",
    "kept_arr",
    "status",
    "is_save",
)


def results_table(report: SavesReport) -> pd.DataFrame:
    """Every tracked renewal and how it counted, the ones missing an outcome first, then by date."""
    t = report.renewals[list(RESULT_COLUMNS)].copy()
    t["_o"] = t["status"].map({"outcome missing": 0, "open": 1, "closed": 2})
    t = t.sort_values(["_o", "renewal_date"], kind="stable").drop(columns="_o").reset_index(drop=True)
    t["renewal_date"] = pd.to_datetime(t["renewal_date"]).dt.date
    t["outcome"] = t["outcome"].fillna("")
    return t


def write_saves(report: SavesReport, out_dir: str | Path) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"markdown": out / "saves.md", "csv": out / "saves_accounts.csv", "summary": out / "saves_summary.json"}
    paths["markdown"].write_text(saves_markdown(report))
    results_table(report).to_csv(paths["csv"], index=False)
    paths["summary"].write_text(json.dumps(report.summary, indent=2))
    return paths


# ------------------------------------------------------------------------------------------ synthetic

SAMPLE_EFFECT = 0.25  # the share of would-be churns a play turns into renewals in the synthetic sample
_PLAY_RATE = {"critical": 0.75, "high": 0.6, "watch": 0.3, "low": 0.05}
SAMPLE_NOTE = (
    f"Synthetic sample: every name, play and outcome is made up. It plants a real effect, so a play turns "
    f"{SAMPLE_EFFECT:.0%} of would-be churns into renewals. See how much of that this many renewals can show."
)


def generate_saves(
    history: pd.DataFrame,
    config: Any,
    *,
    as_of: date,
    open_book: pd.DataFrame | None = None,
    n: int = 400,
    seed: int = 17,
) -> pd.DataFrame:
    """A synthetic tracker for the demo: a year of closed renewals scored before they closed, plus open ones.

    ``history`` is ingested synthetic past renewals. The scorer trains on the older ones only, so the tiers and
    odds on the tracked ones are real predictions. Plays go mostly to risky accounts, as they would in life.
    """
    from .forecast import categorize, simulated_rep_calls
    from .model import train
    from .pipeline import score

    rng = np.random.default_rng(seed)
    cut = pd.Timestamp(as_of) - pd.Timedelta(days=365)
    past = history[history["renewal_date"] < cut].reset_index(drop=True)
    recent = history[history["renewal_date"] >= cut]
    recent = recent.sample(min(n, len(recent)), random_state=seed).reset_index(drop=True)
    acc = score(recent, config, train(past, config), as_of=as_of, simulations=200).accounts
    fcfg = load_forecast_config()

    def track(a: pd.DataFrame) -> pd.DataFrame:
        a = a.reset_index(drop=True)
        fc = pd.DataFrame(
            {
                "account_id": a["account_id"],
                "category": [categorize(r, fcfg)[0] for _, r in a.iterrows()],
                "rep_call": simulated_rep_calls(a, seed=seed),
            }
        )
        t, _ = add_renewals(None, a, as_of=as_of, forecast=fc)
        ran = rng.random(len(t)) < t["risk_tier"].map(_PLAY_RATE).fillna(0.0).to_numpy(float)
        t["play_run"] = np.where(ran, "yes", "")
        return t

    t = track(acc)
    # Score dates sit 60 to 120 days before each renewal, as in the history the scorer trained on.
    t["tracked_on"] = t["renewal_date"] - pd.to_timedelta(rng.integers(60, 121, len(t)), unit="D")
    ran = t["play_run"].eq("yes")
    started = t["tracked_on"] + pd.to_timedelta(rng.integers(2, 30, len(t)), unit="D")
    t["play_started"] = started.where(ran)
    truth = recent.drop_duplicates("account_id").set_index("account_id")
    t["outcome"] = t["account_id"].map(truth["outcome"])
    t["renewed_arr"] = t["account_id"].map(truth["renewed_arr"]).astype(float)
    saved = ran & (t["outcome"] == "churned") & (rng.random(len(t)) < SAMPLE_EFFECT)
    t.loc[saved, "outcome"] = "renewed"
    t.loc[saved, "renewed_arr"] = t.loc[saved, "arr"]
    # A few outcomes nobody wrote down yet, on the newest renewals.
    newest = t.sort_values("renewal_date").index[-40:]
    blank = rng.choice(newest, size=min(8, len(newest)), replace=False)
    t["outcome"] = t["outcome"].astype(object)
    t.loc[blank, "outcome"] = None
    t.loc[blank, "renewed_arr"] = np.nan
    if open_book is not None:
        soon = open_book[open_book["days_to_renewal"] >= 0].nsmallest(80, "days_to_renewal")
        o = track(soon)
        o["play_started"] = pd.Series(pd.Timestamp(as_of), index=o.index).where(o["play_run"].eq("yes"))
        t = pd.concat([t.astype(object), o.astype(object)], ignore_index=True)
    return read_tracker(t.sort_values("renewal_date", kind="stable").reset_index(drop=True))[0]
