"""Return-to-support forecaster: which lapsed support customers are likely to come back, and what it costs them.

Vendors of on-premise licenses and enterprise support subscriptions lose customers to third-party support
providers or to self-support. Some come back later, almost always because something forces the move: the
provider winds down, an upgrade needs vendor releases, a new purchase needs the old licenses back on support,
an auditor asks for vendor-supported software. Coming back is expensive, because most published policies
charge back support for the lapsed months, often with an upcharge or a reinstatement fee.

For every lapsed account the forecaster:

1. **Scores** the odds of a return from forcing events and blockers, as a logistic of a base by support
   status plus points per signal. The weights are unvalidated defaults (see ``lapsed_rules/default.yaml``).
2. **Quotes** the reinstatement: back support for the lapsed months, an optional cap, an upcharge, an
   optional flat fee, a waiver, and the forward year. Every term is a setting, so one shape covers the
   common published policies without naming any vendor.
3. **Prices waiting**: what the same quote costs if the customer comes back a few months later, and when,
   if ever, buying new licenses becomes cheaper than coming back.

docs/lapsed.md explains the model, the quote and where the evidence is thin.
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

from .ingest import parse_dates, parse_number
from .pipeline import fmt_money
from .tables import read_table

DAYS_PER_MONTH = 365.25 / 12
STATUSES = ("third_party", "self_support")
STATUS_LABELS = {"third_party": "Third-party support", "self_support": "Self-support"}
PLAYS = ("work_now", "nurture", "watch")
TRUE_WORDS = {"1", "1.0", "true", "t", "yes", "y", "x"}


class LapsedError(ValueError):
    pass


# --------------------------------------------------------------------------------------------- config


@dataclass(frozen=True)
class Signal:
    field: str
    label: str
    points: float
    why: str = ""


@dataclass(frozen=True)
class QuoteTerms:
    back_share: float = 1.0
    cap_months: float = 0.0
    upcharge_pct: float = 50.0
    flat_fee_pct: float = 0.0
    waiver_pct: float = 0.0
    forward_months: float = 12.0
    forward_uplift_pct: float = 0.0


@dataclass(frozen=True)
class LapsedConfig:
    validated: bool
    note: str
    base: dict[str, float]
    default_base: float
    signals: tuple[Signal, ...]
    recent_months: float
    recent_points: float
    work_now: float
    nurture: float
    play_labels: dict[str, str]
    play_what: dict[str, str]
    quote: QuoteTerms
    wait_months: int
    horizon_months: int
    raw: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)


def _read_yaml(text: str) -> dict[str, Any]:
    data = yaml.safe_load(text) or {}
    if not isinstance(data, dict):
        raise LapsedError("Lapsed rules must be a YAML mapping")
    return data


def _merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    """Mappings merge key by key; anything else (numbers, lists) replaces the built-in value."""
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _num(raw: dict[str, Any], key: str, where: str, *, lo: float = 0.0, hi: float = math.inf) -> float:
    try:
        v = float(raw[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise LapsedError(f"Lapsed rules: {where}.{key} must be a number") from exc
    if not lo <= v <= hi:
        raise LapsedError(f"Lapsed rules: {where}.{key} must be between {lo:g} and {hi:g}, got {v:g}")
    return v


def parse_lapsed_config(data: dict[str, Any]) -> LapsedConfig:
    scoring = data.get("scoring") or {}
    base_raw = scoring.get("base") or {}
    if not isinstance(base_raw, dict):
        raise LapsedError("Lapsed rules: scoring.base maps a support status to a starting log-odds")
    base = {str(k): _num(base_raw, k, "scoring.base", lo=-10, hi=10) for k in base_raw}
    signals = []
    seen: set[str] = set()
    for i, s in enumerate(scoring.get("signals") or []):
        if not isinstance(s, dict) or not {"field", "label", "points"} <= set(s):
            raise LapsedError(f"Lapsed rules: scoring.signals[{i}] needs field, label and points")
        name = str(s["field"])
        if name in seen:
            raise LapsedError(f"Lapsed rules: scoring.signals lists {name!r} twice")
        seen.add(name)
        signals.append(
            Signal(
                field=name,
                label=str(s["label"]),
                points=_num(s, "points", f"scoring.signals[{i}]", lo=-10, hi=10),
                why=str(s.get("why", "")),
            )
        )
    recent = scoring.get("recent") or {}
    plays = data.get("plays") or {}
    q = data.get("quote") or {}
    wait = data.get("waiting") or {}
    cfg = LapsedConfig(
        validated=bool(data.get("validated", False)),
        note=str(data.get("note", "")).strip(),
        base=base,
        default_base=_num(scoring, "default_base", "scoring", lo=-10, hi=10),
        signals=tuple(signals),
        recent_months=_num(recent, "months", "scoring.recent", hi=120),
        recent_points=_num(recent, "points", "scoring.recent", lo=-10, hi=10),
        work_now=_num(plays, "work_now", "plays", hi=1),
        nurture=_num(plays, "nurture", "plays", hi=1),
        play_labels={p: str((plays.get("labels") or {}).get(p, p)) for p in PLAYS},
        play_what={p: str((plays.get("what") or {}).get(p, "")) for p in PLAYS},
        quote=QuoteTerms(
            back_share=_num(q, "back_share", "quote", hi=1),
            cap_months=_num(q, "cap_months", "quote", hi=120),
            upcharge_pct=_num(q, "upcharge_pct", "quote", hi=500),
            flat_fee_pct=_num(q, "flat_fee_pct", "quote", hi=500),
            waiver_pct=_num(q, "waiver_pct", "quote", hi=100),
            forward_months=_num(q, "forward_months", "quote", hi=60),
            forward_uplift_pct=_num(q, "forward_uplift_pct", "quote", hi=100),
        ),
        wait_months=int(_num(wait, "months", "waiting", lo=1, hi=36)),
        horizon_months=int(_num(wait, "horizon_months", "waiting", lo=1, hi=120)),
        raw=data,
    )
    if cfg.nurture > cfg.work_now:
        raise LapsedError("Lapsed rules: plays.nurture can't be above plays.work_now")
    return cfg


def load_lapsed_config(path: str | Path | None = None, *, settings: dict[str, Any] | None = None) -> LapsedConfig:
    """The built-in rules, then ``settings`` (a settings file's lapsed section), then ``path``'s keys."""
    data = _read_yaml(resources.files("renewal_risk").joinpath("lapsed_rules/default.yaml").read_text())
    if settings:
        data = _merge(data, settings)
    if path is not None:
        data = _merge(data, _read_yaml(Path(path).read_text()))
    return parse_lapsed_config(data)


# ---------------------------------------------------------------------------------------------- quote


def quote(annual_fee: float, months_lapsed: float, terms: QuoteTerms, *, waiver_pct: float | None = None) -> dict:
    """The reinstatement quote for one account, term by term."""
    a, m = max(float(annual_fee), 0.0), max(float(months_lapsed), 0.0)
    waiver = terms.waiver_pct if waiver_pct is None else float(waiver_pct)
    back_months = m * terms.back_share
    if terms.cap_months > 0:
        back_months = min(back_months, terms.cap_months)
    back = a / 12 * back_months
    upcharge = back * terms.upcharge_pct / 100
    flat = a * terms.flat_fee_pct / 100 if m > 0 else 0.0
    before_waiver = back + upcharge + flat
    waived = before_waiver * waiver / 100
    reinstatement = before_waiver - waived
    forward = a * (1 + terms.forward_uplift_pct / 100) * terms.forward_months / 12
    return {
        "back_months": back_months,
        "back_support": back,
        "upcharge": upcharge,
        "flat_fee": flat,
        "waived": waived,
        "reinstatement": reinstatement,
        "forward_year": forward,
        "total": reinstatement + forward,
    }


def waiting_curve(annual_fee: float, months_lapsed: float, terms: QuoteTerms, horizon: int) -> pd.DataFrame:
    """The total quote if the customer came back 0, 1, ... ``horizon`` months from now."""
    rows = [
        {"months_from_now": k, "quote": quote(annual_fee, months_lapsed + k, terms)["total"]}
        for k in range(horizon + 1)
    ]
    return pd.DataFrame(rows)


def _parity_months(annual_fee: float, months: float, terms: QuoteTerms, repurchase: float, horizon: int) -> int | None:
    """Months from now until coming back costs more than buying new; 0 if it already does, None if not soon."""
    for k in range(horizon + 1):
        if quote(annual_fee, months + k, terms)["total"] >= repurchase:
            return k
    return None


# ------------------------------------------------------------------------------------------- the book


def _present(v: Any) -> bool:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return False
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v) != 0
    return str(v).strip().lower() in TRUE_WORDS


def _status(v: Any) -> str:
    s = "" if v is None or (isinstance(v, float) and math.isnan(v)) else str(v).strip().lower()
    s = s.replace("-", "_").replace(" ", "_")
    if s in ("third_party", "3rd_party", "thirdparty", "tpm", "third_party_support"):
        return "third_party"
    if s in ("self_support", "self", "self_supported", "none", "in_house", "internal"):
        return "self_support"
    return "unknown"


def prepare_lapsed(df: pd.DataFrame, *, as_of: date | None = None) -> pd.DataFrame:
    """Check and normalize a lapsed-accounts table: one row per account, months lapsed as a number."""
    d = df.copy()
    d.columns = [str(c).strip().lower().replace(" ", "_") for c in d.columns]
    missing = [c for c in ("account_id", "last_annual_fee") if c not in d.columns]
    if missing:
        raise LapsedError(f"The lapsed accounts file needs {', '.join(missing)}. See docs/lapsed.md for the columns.")
    if "months_lapsed" not in d.columns and "lapse_date" not in d.columns:
        raise LapsedError("The lapsed accounts file needs lapse_date or months_lapsed")
    d["account_id"] = d["account_id"].astype(str)
    if d["account_id"].duplicated().any():
        dupes = d.loc[d["account_id"].duplicated(), "account_id"].head(3).tolist()
        raise LapsedError(f"Each account should appear once; repeated: {', '.join(dupes)}")
    d["last_annual_fee"] = d["last_annual_fee"].map(parse_number).astype(float)
    if d["last_annual_fee"].isna().any() or (d["last_annual_fee"] < 0).any():
        raise LapsedError("last_annual_fee must be a number of zero or more on every row")
    if "account_name" not in d.columns:
        d["account_name"] = d["account_id"]
    d["account_name"] = d["account_name"].fillna(d["account_id"]).astype(str)
    ref = pd.Timestamp(as_of or date.today())
    if "lapse_date" in d.columns:
        lapse = parse_dates(d["lapse_date"])
        from_date = (ref - lapse).dt.days / DAYS_PER_MONTH
    else:
        from_date = pd.Series(np.nan, index=d.index)
    given = pd.to_numeric(d["months_lapsed"], errors="coerce") if "months_lapsed" in d.columns else from_date * np.nan
    months = given.fillna(from_date)
    if months.isna().any():
        bad = d.loc[months.isna(), "account_id"].head(3).tolist()
        raise LapsedError(f"No lapse_date or months_lapsed for: {', '.join(bad)}")
    d["months_lapsed"] = months.clip(lower=0).round(1)
    d["support_status"] = d["support_status"].map(_status) if "support_status" in d.columns else "unknown"
    if "repurchase_cost" in d.columns:
        d["repurchase_cost"] = d["repurchase_cost"].map(parse_number).astype(float)
    return d.reset_index(drop=True)


# -------------------------------------------------------------------------------------------- scoring


@dataclass
class LapsedPlan:
    accounts: pd.DataFrame  # one row per account: work now first, then nurture, then watch; by expected value
    summary: dict[str, Any]
    config: LapsedConfig


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _score_one(rec: pd.Series, cfg: LapsedConfig) -> tuple[float, list[tuple[str, float]]]:
    logit = cfg.base.get(str(rec["support_status"]), cfg.default_base)
    drivers: list[tuple[str, float]] = []
    for s in cfg.signals:
        if s.field in rec.index and _present(rec[s.field]):
            logit += s.points
            drivers.append((s.label, s.points))
    if cfg.recent_points and float(rec["months_lapsed"]) < cfg.recent_months:
        logit += cfg.recent_points
        drivers.append((f"Lapsed under {cfg.recent_months:g} months ago", cfg.recent_points))
    drivers.sort(key=lambda d: -abs(d[1]))
    return _sigmoid(logit), drivers


def _play(p: float, cfg: LapsedConfig) -> str:
    if p >= cfg.work_now:
        return "work_now"
    if p >= cfg.nurture:
        return "nurture"
    return "watch"


def _lc(s: str) -> str:
    return s[:1].lower() + s[1:]


def _why(drivers: list[tuple[str, float]]) -> str:
    if not drivers:
        return "No forcing event on record; odds come from support status alone."
    return "; ".join(f"{_lc(label)} ({pts:+g})" for label, pts in drivers) + "."


def read_lapsed(source: str | Path | IO[Any]) -> pd.DataFrame:
    """A CSV of lapsed support customers, for :func:`plan_lapsed`. IDs stay text, so 00123 keeps its zeros."""
    df = read_table(source, dtype=str)
    for c in df.columns:
        if str(c).strip().lower().replace(" ", "_") in ("account_id", "account_name"):
            continue
        numbers = pd.to_numeric(df[c], errors="coerce")
        if numbers.notna().equals(df[c].notna()):
            df[c] = numbers
    return df


def plan_lapsed(accounts: pd.DataFrame, config: LapsedConfig | None = None, *, as_of: date | None = None) -> LapsedPlan:
    """Score, quote and price waiting for every lapsed account."""
    cfg = config or load_lapsed_config()
    d = prepare_lapsed(accounts, as_of=as_of)
    t, k = cfg.quote, cfg.wait_months
    rows = []
    for _, rec in d.iterrows():
        p, drivers = _score_one(rec, cfg)
        fee, m = float(rec["last_annual_fee"]), float(rec["months_lapsed"])
        q = quote(fee, m, t)
        later = quote(fee, m + k, t)["total"]
        raw_rep = rec.get("repurchase_cost")
        rep = math.nan if raw_rep is None or pd.isna(raw_rep) else float(raw_rep)
        has_rep = rep > 0
        parity = _parity_months(fee, m, t, rep, cfg.horizon_months) if has_rep else None
        play = _play(p, cfg)
        # A customer who can buy new for less will. Either way the vendor books the cheaper of the two.
        booked = min(q["total"], rep) if has_rep else q["total"]
        match = None
        before_waiver = q["reinstatement"] + q["waived"]
        if has_rep and parity == 0 and before_waiver > 0:
            # The share of the reinstatement, before any waiver, to waive so the quote equals buying new.
            match = min(100.0, (q["total"] + q["waived"] - rep) / before_waiver * 100)
        rows.append(
            {
                "account_id": rec["account_id"],
                "account_name": rec["account_name"],
                "product": rec.get("product", ""),
                "support_status": rec["support_status"],
                "months_lapsed": m,
                "last_annual_fee": fee,
                "return_probability": round(p, 4),
                "play": play,
                "play_label": cfg.play_labels[play],
                "back_months_charged": round(q["back_months"], 2),
                "back_support": round(q["back_support"], 2),
                "upcharge": round(q["upcharge"], 2),
                "flat_fee": round(q["flat_fee"], 2),
                "waived": round(q["waived"], 2),
                "reinstatement": round(q["reinstatement"], 2),
                "forward_year": round(q["forward_year"], 2),
                "quote_total": round(q["total"], 2),
                "expected_value": round(p * booked, 2),
                f"cost_of_waiting_{k}mo": round(later - q["total"], 2),
                "cost_of_waiting_per_month": round((later - q["total"]) / k, 2),
                "repurchase_cost": rep if has_rep else None,
                "repurchase_cheaper": bool(has_rep and parity == 0),
                "months_until_repurchase_cheaper": parity,
                "waiver_to_match_repurchase_pct": None if match is None else round(match, 1),
                "drivers": [{"signal": label, "points": pts} for label, pts in drivers],
                "why": _why(drivers),
                "next_step": cfg.play_what[play],
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out["_order"] = out["play"].map({p: i for i, p in enumerate(PLAYS)})
        out = (
            out.sort_values(["_order", "expected_value"], ascending=[True, False])
            .drop(columns="_order")
            .reset_index(drop=True)
        )
    return LapsedPlan(accounts=out, summary=_summary(out, cfg, as_of), config=cfg)


def _summary(a: pd.DataFrame, cfg: LapsedConfig, as_of: date | None) -> dict[str, Any]:
    k = cfg.wait_months
    by_play = {
        p: {
            "label": cfg.play_labels[p],
            "accounts": int((a["play"] == p).sum()) if len(a) else 0,
            "expected_value": float(a.loc[a["play"] == p, "expected_value"].sum()) if len(a) else 0.0,
        }
        for p in PLAYS
    }
    work = a[a["play"] == "work_now"] if len(a) else a
    t = cfg.quote
    return {
        "as_of": (as_of or date.today()).isoformat(),
        "accounts": len(a),
        "lapsed_annual_fees": float(a["last_annual_fee"].sum()) if len(a) else 0.0,
        "quote_total": float(a["quote_total"].sum()) if len(a) else 0.0,
        "reinstatement_total": float(a["reinstatement"].sum()) if len(a) else 0.0,
        "expected_value": float(a["expected_value"].sum()) if len(a) else 0.0,
        "by_play": by_play,
        "work_now_cost_of_waiting": float(work[f"cost_of_waiting_{k}mo"].sum()) if len(work) else 0.0,
        "wait_months": k,
        "repurchase_cheaper": int(a["repurchase_cheaper"].sum()) if len(a) else 0,
        "weights_validated": cfg.validated,
        "weights_note": cfg.note,
        "quote_terms": {
            "back_share": t.back_share,
            "cap_months": t.cap_months,
            "upcharge_pct": t.upcharge_pct,
            "flat_fee_pct": t.flat_fee_pct,
            "waiver_pct": t.waiver_pct,
            "forward_months": t.forward_months,
            "forward_uplift_pct": t.forward_uplift_pct,
        },
    }


def describe_terms(t: QuoteTerms) -> str:
    """The quote policy in one sentence."""
    back = "full back support" if t.back_share >= 1 else f"{t.back_share:.0%} of the lapsed months as back support"
    if t.cap_months > 0:
        back += f", capped at {t.cap_months:g} months of fees"
    parts = [back]
    if t.upcharge_pct:
        parts.append(f"a {t.upcharge_pct:g}% upcharge on it")
    if t.flat_fee_pct:
        parts.append(f"a flat fee of {t.flat_fee_pct:g}% of the annual fee")
    if t.waiver_pct:
        parts.append(f"{t.waiver_pct:g}% of that waived")
    fwd = f"{t.forward_months:g} months forward"
    if t.forward_uplift_pct:
        fwd += f" at a {t.forward_uplift_pct:g}% increase"
    parts.append(fwd)
    return "Quote: " + ", ".join(parts[:-1]) + ", plus " + parts[-1] + "."


def headline(plan: LapsedPlan) -> list[str]:
    s, bp = plan.summary, plan.summary["by_play"]
    lines = [
        f"{fmt_money(s['expected_value'])} expected return revenue across {s['accounts']} lapsed accounts "
        f"({fmt_money(s['quote_total'])} in quotes, forward year included, if every one came back).",
        f"{bp['work_now']['label']}: {bp['work_now']['accounts']}. {bp['nurture']['label']}: "
        f"{bp['nurture']['accounts']}. {bp['watch']['label']}: {bp['watch']['accounts']}.",
    ]
    if bp["work_now"]["accounts"]:
        lines.append(
            f"Waiting {s['wait_months']} months adds {fmt_money(s['work_now_cost_of_waiting'])} to the work-now quotes."
        )
    if s["repurchase_cheaper"]:
        lines.append(f"{s['repurchase_cheaper']} accounts would pay less to buy new licenses than to come back.")
    if not s["weights_validated"]:
        lines.append(s["weights_note"])
    return lines


# --------------------------------------------------------------------------------------------- output


def plan_table(plan: LapsedPlan) -> pd.DataFrame:
    """The plan as a flat table for CSV and the app."""
    if plan.accounts.empty:
        return plan.accounts
    return plan.accounts.drop(columns=["drivers"])


def _md_cell(x: Any) -> str:
    return str(x).replace("|", "/").replace("\n", " ")


def account_markdown(r: pd.Series, cfg: LapsedConfig) -> str:
    k = cfg.wait_months
    lines = [
        f"**{r['account_name']}** ({STATUS_LABELS.get(r['support_status'], 'Support status unknown')}, "
        f"lapsed {r['months_lapsed']:g} months, last annual fee {fmt_money(r['last_annual_fee'])}): "
        f"{r['play_label']}, return odds {r['return_probability']:.0%}.",
        f"Why: {r['why']}",
        f"Quote {fmt_money(r['quote_total'])}: back support {fmt_money(r['back_support'])} "
        f"({r['back_months_charged']:g} months), upcharge {fmt_money(r['upcharge'])}"
        + (f", flat fee {fmt_money(r['flat_fee'])}" if r["flat_fee"] else "")
        + (f", waived {fmt_money(r['waived'])}" if r["waived"] else "")
        + f", forward year {fmt_money(r['forward_year'])}.",
        f"Waiting {k} months adds {fmt_money(r[f'cost_of_waiting_{k}mo'])}.",
    ]
    rep = r.get("repurchase_cost")
    if rep is not None and not (isinstance(rep, float) and math.isnan(rep)):
        parity = r.get("months_until_repurchase_cheaper")
        if r["repurchase_cheaper"]:
            w = r.get("waiver_to_match_repurchase_pct")
            lines.append(
                f"Buying new ({fmt_money(rep)}) is already cheaper than coming back, so expect that comparison"
                + (f"; waiving {w:g}% of the reinstatement matches it." if w is not None and w < 100 else ".")
            )
        elif parity is not None and not (isinstance(parity, float) and math.isnan(parity)):
            lines.append(f"Coming back costs more than buying new ({fmt_money(rep)}) in {int(parity)} months.")
    lines.append(f"Next step: {r['next_step']}")
    return "\n".join(lines)


def lapsed_markdown(plan: LapsedPlan, *, top: int = 15) -> str:
    s, cfg = plan.summary, plan.config
    out = ["# Return-to-support forecast", ""]
    if not s["weights_validated"]:
        out += [f"> **{s['weights_note']}**", ""]
    out += [f"As of {s['as_of']}. {describe_terms(cfg.quote)}", ""]
    out += [f"- {line}" for line in headline(plan) if line != s["weights_note"]]
    out += ["", "## By play", "", "| Play | Accounts | Expected return revenue | What to do |", "|---|---:|---:|---|"]
    for p in PLAYS:
        b = s["by_play"][p]
        out.append(f"| {b['label']} | {b['accounts']} | {fmt_money(b['expected_value'])} | {cfg.play_what[p]} |")
    a = plan.accounts
    if not a.empty:
        k = cfg.wait_months
        out += [
            "",
            f"## Top {min(top, len(a))} accounts, work now first, then by expected return revenue",
            "",
            f"| Account | Status | Months lapsed | Return odds | Play | Quote | Expected | Waiting {k} months adds |",
            "|---|---|---:|---:|---|---:|---:|---:|",
        ]
        for _, r in a.head(top).iterrows():
            out.append(
                f"| {_md_cell(r['account_name'])} | {STATUS_LABELS.get(r['support_status'], 'Unknown')} | "
                f"{r['months_lapsed']:g} | {r['return_probability']:.0%} | {r['play_label']} | "
                f"{fmt_money(r['quote_total'])} | {fmt_money(r['expected_value'])} | "
                f"{fmt_money(r[f'cost_of_waiting_{k}mo'])} |"
            )
        out += ["", "## Account detail", ""]
        for _, r in a.head(top).iterrows():
            out += [account_markdown(r, cfg), ""]
    return "\n".join(out).rstrip() + "\n"


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if math.isnan(float(obj)) else float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp, date)):
        return obj.isoformat()
    return obj


def write_lapsed(plan: LapsedPlan, out_dir: str | Path, *, top: int = 15) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "csv": out / "lapsed_plan.csv",
        "markdown": out / "lapsed_plan.md",
        "summary": out / "lapsed_summary.json",
    }
    plan_table(plan).to_csv(paths["csv"], index=False)
    paths["markdown"].write_text(lapsed_markdown(plan, top=top))
    summary = dict(plan.summary)
    summary["accounts_detail"] = plan.accounts.to_dict(orient="records")
    paths["summary"].write_text(json.dumps(_jsonable(summary), indent=2))
    return paths


# ------------------------------------------------------------------------------------------ synthetic


PRODUCTS = (
    "ERP suite",
    "Database",
    "HR and payroll",
    "Supply chain planning",
    "Document management",
    "Middleware",
    "Analytics platform",
    "Customer service suite",
)

# How often each signal shows up in the synthetic book, by support status.
_RATES = {
    "provider_exit": {"third_party": 0.18, "self_support": 0.0},
    "upgrade_project": {"third_party": 0.22, "self_support": 0.28},
    "new_purchase": {"third_party": 0.15, "self_support": 0.18},
    "end_of_support": {"third_party": 0.25, "self_support": 0.35},
    "compliance_mandate": {"third_party": 0.15, "self_support": 0.22},
    "provider_term_ending": {"third_party": 0.30, "self_support": 0.0},
    "active_engagement": {"third_party": 0.20, "self_support": 0.25},
    "incentive": {"third_party": 0.15, "self_support": 0.15},
    "new_leader": {"third_party": 0.18, "self_support": 0.18},
    "locked_in": {"third_party": 0.20, "self_support": 0.08},
}


def generate_lapsed(n: int = 40, *, as_of: date | None = None, seed: int = 11) -> pd.DataFrame:
    """A synthetic book of lapsed support customers. Every name and number is made up."""
    from .synth import _names

    rng = np.random.default_rng(seed)
    ref = pd.Timestamp(as_of or date.today())
    names, _ = _names(rng, n)
    status = np.where(rng.random(n) < 0.6, "third_party", "self_support")
    months = rng.integers(2, 41, n)
    fee = np.round(rng.lognormal(np.log(260_000), 0.7, n) / 5_000) * 5_000
    fee = np.clip(fee, 25_000, 2_500_000)
    d = pd.DataFrame(
        {
            "account_id": [f"L-{i + 1:03d}" for i in range(n)],
            "account_name": names,
            "product": rng.choice(PRODUCTS, n),
            "support_status": status,
            "lapse_date": [(ref - pd.DateOffset(months=int(m))).date().isoformat() for m in months],
            "last_annual_fee": fee,
        }
    )
    for name, rate in _RATES.items():
        p = np.array([rate[s] for s in status])
        d[name] = np.where(rng.random(n) < p, "yes", "")
    # New licenses plus a first year of support: support often runs about a fifth of the license price a year,
    # so buying again costs several times the old annual fee, less whatever discount the new deal carries.
    d["repurchase_cost"] = np.round(fee * rng.uniform(3.0, 5.5, n) / 10_000) * 10_000
    return d
