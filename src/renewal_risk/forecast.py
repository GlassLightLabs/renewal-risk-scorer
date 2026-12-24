"""Quarterly renewal forecast: commit, most likely and best case for every quarter, rolled up to GRR and NRR.

The number a CRO asks for on the forecast call is not a list of risky accounts; it is "what will we renew
this quarter, what are you committing to, and what's the upside?" The forecast answers it from the same
scores the risk list uses, so the list and the number never disagree:

1. **Categorize** every open renewal as commit, best case or at risk, from its churn and downsell odds,
   its risk tier and its alerts. Every category comes with the reason it was given.
2. **Count** each quarter three ways. *Commit* is the ARR of commit renewals at today's price: the floor the
   team would sign up to. *Most likely* weights every renewal by its odds of renewing and of shrinking, and
   adds the uplift planner's recommended increase where it lands; a simulation gives its P10 to P90 range.
   *Best case* is every commit and best-case renewal renewing in full, with the increase and any expansion.
3. **Roll up** each line to gross revenue retention (what renews, without increases or expansion, over the
   ARR up for renewal) and net revenue retention (with them), per quarter and for the next 12 months.
4. **Check the call.** When the book carries the reps' own forecast category, the forecast lists every
   renewal where the rep and the model disagree, biggest dollars first.

Every rule is a setting in ``forecast_rules/default.yaml``; docs/forecast.md explains each one.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import date, timedelta
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .expansion import FIX_FIRST, STATUS_LABELS, ExpansionPlan
from .model import RiskModel
from .pipeline import DEFAULT_CONTRACTION_DEPTH, TIER_REASON_DOLLARS, ScoreResult, fmt_money, plural
from .tables import read_table
from .uplift import UpliftPlan

COMMIT, BEST_CASE, AT_RISK = "commit", "best_case", "at_risk"
CATEGORIES = (COMMIT, BEST_CASE, AT_RISK)
CATEGORY_LABELS = {COMMIT: "Commit", BEST_CASE: "Best case", AT_RISK: "At risk"}
REP_CALL_FIELD = "forecast_category"
EXPANSION_COLUMNS = ("account_id", "expansion_arr")


class ForecastError(ValueError):
    pass


# --------------------------------------------------------------------------------------------- config


@dataclass(frozen=True)
class ForecastConfig:
    fiscal_year_start_month: int
    horizon_days: int
    at_risk_min_churn: float
    at_risk_tiers: tuple[str, ...]
    at_risk_on_high_alert: bool
    commit_max_churn: float
    commit_max_contraction: float
    commit_tiers: tuple[str, ...]
    commit_overdue: bool
    commit_blocked_by_high_alert: bool
    commit_blocked_by_size_lift: bool
    commit_includes_uplift: bool
    commit_net_of_downsell: bool
    best_case_includes_uplift: bool
    best_case_includes_expansion: bool
    best_case_expansion_at_likelihood: bool
    simulations: int
    top_per_quarter: int
    rep_categories: dict[str, str]


def _read_yaml(text: str) -> dict[str, Any]:
    data = yaml.safe_load(text) or {}
    if not isinstance(data, dict):
        raise ForecastError("Forecast rules must be a YAML mapping")
    return data


def _merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _num(raw: dict[str, Any], key: str, where: str, *, lo: float = 0.0, hi: float = math.inf) -> float:
    try:
        v = float(raw[key])
    except (KeyError, TypeError, ValueError):
        raise ForecastError(f"Forecast rules: {where}.{key} must be a number") from None
    if not lo <= v <= hi:
        raise ForecastError(f"Forecast rules: {where}.{key} must be between {lo:g} and {hi:g}")
    return v


def _names(raw: Any, where: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, (list, tuple)):
        raise ForecastError(f"Forecast rules: {where} must be a list of tier names")
    return tuple(str(x) for x in raw)


def parse_forecast_config(data: dict[str, Any]) -> ForecastConfig:
    cats = data.get("categories") or {}
    risk = cats.get("at_risk") or {}
    commit = cats.get("commit") or {}
    amounts = data.get("amounts") or {}
    reps = data.get("rep_categories") or {}
    bad = sorted({str(v) for v in reps.values()} - set(CATEGORIES))
    if bad:
        raise ForecastError(f"Forecast rules: rep_categories values must be one of {', '.join(CATEGORIES)}: {bad}")
    cfg = ForecastConfig(
        fiscal_year_start_month=int(_num(data, "fiscal_year_start_month", "", lo=1, hi=12)),
        horizon_days=int(_num(data, "horizon_days", "", lo=1, hi=3 * 365)),
        at_risk_min_churn=_num(risk, "min_churn_probability", "categories.at_risk", hi=1),
        at_risk_tiers=_names(risk.get("tiers"), "categories.at_risk.tiers"),
        at_risk_on_high_alert=bool(risk.get("high_severity_alert", False)),
        commit_max_churn=_num(commit, "max_churn_probability", "categories.commit", hi=1),
        commit_max_contraction=_num(commit, "max_contraction_probability", "categories.commit", hi=1),
        commit_tiers=_names(commit.get("tiers"), "categories.commit.tiers"),
        commit_overdue=bool(commit.get("overdue", False)),
        commit_blocked_by_high_alert=not bool(commit.get("high_severity_alert", False)),
        commit_blocked_by_size_lift=bool(commit.get("size_lift_blocks", False)),
        commit_includes_uplift=bool(amounts.get("commit_includes_uplift", False)),
        commit_net_of_downsell=bool(amounts.get("commit_net_of_downsell", True)),
        best_case_includes_uplift=bool(amounts.get("best_case_includes_uplift", True)),
        best_case_includes_expansion=bool(amounts.get("best_case_includes_expansion", True)),
        best_case_expansion_at_likelihood=bool(amounts.get("best_case_expansion_at_likelihood", True)),
        simulations=int(_num(data, "simulations", "", lo=100, hi=100_000)),
        top_per_quarter=int(_num(data, "top_per_quarter", "", hi=50)),
        rep_categories={str(k).strip().lower(): str(v) for k, v in reps.items()},
    )
    if cfg.commit_max_churn > cfg.at_risk_min_churn:
        raise ForecastError(
            "Forecast rules: categories.commit.max_churn_probability can't be above "
            "categories.at_risk.min_churn_probability"
        )
    return cfg


def load_forecast_config(
    path: str | Path | None = None,
    *,
    fiscal_year_start_month: int | None = None,
    settings: dict[str, Any] | None = None,
) -> ForecastConfig:
    """The built-in forecast rules, then ``settings`` (a settings file's section), then ``path``'s keys."""
    data = _read_yaml(resources.files("renewal_risk").joinpath("forecast_rules/default.yaml").read_text())
    if settings:
        data = _merge(data, settings)
    if path is not None:
        data = _merge(data, _read_yaml(Path(path).read_text()))
    if fiscal_year_start_month is not None:
        data["fiscal_year_start_month"] = fiscal_year_start_month
    return parse_forecast_config(data)


# ------------------------------------------------------------------------------------------ quarters


@dataclass(frozen=True)
class Quarter:
    key: str  # sortable: "2027-1" is the fiscal year's first quarter
    label: str
    start: date
    end: date


def fiscal_quarter(d: date, start_month: int = 1) -> Quarter:
    """The fiscal quarter a day falls in. A fiscal year that doesn't start in January is named by the
    calendar year it ends in, so with a February start, February 2027 to January 2028 is FY2028."""
    shift = (d.month - start_month) % 12
    q = shift // 3 + 1
    fy = d.year if start_month == 1 else d.year + (1 if d.month >= start_month else 0)
    back = shift % 3
    m0 = d.month - back
    y0 = d.year
    if m0 < 1:
        m0, y0 = m0 + 12, y0 - 1
    start = date(y0, m0, 1)
    m1, y1 = m0 + 3, y0
    if m1 > 12:
        m1, y1 = m1 - 12, y1 + 1
    end = date(y1, m1, 1) - timedelta(days=1)
    label = f"Q{q} {fy}" if start_month == 1 else f"FY{fy} Q{q}"
    return Quarter(f"{fy}-{q}", label, start, end)


# -------------------------------------------------------------------------------------- categories


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def categorize(rec: pd.Series, cfg: ForecastConfig) -> tuple[str, str]:
    """A renewal's forecast category and the reason, in words a forecast call can repeat."""
    p = float(rec["churn_probability"])
    pc = float(rec.get("contraction_probability", 0.0) or 0.0)
    tier = str(rec.get("risk_tier", ""))
    alerts = rec.get("alerts")
    high = [a for a in (alerts if isinstance(alerts, list) else []) if a.get("severity") == "high"]
    # At risk: any one reason.
    if p >= cfg.at_risk_min_churn:
        return AT_RISK, f"Churn odds {_pct(p)}, at or above the {_pct(cfg.at_risk_min_churn)} at-risk line"
    if tier in cfg.at_risk_tiers:
        return AT_RISK, f"{tier.capitalize()} risk tier"
    if cfg.at_risk_on_high_alert and high:
        return AT_RISK, f"High-severity alert: {high[0]['message']}"
    # Commit: every condition.
    misses = []
    if p > cfg.commit_max_churn:
        misses.append(f"churn odds {_pct(p)} are above the {_pct(cfg.commit_max_churn)} commit line")
    if pc > cfg.commit_max_contraction:
        misses.append(f"downsell odds {_pct(pc)} are above {_pct(cfg.commit_max_contraction)}")
    if cfg.commit_blocked_by_high_alert and high:
        misses.append(f"a high-severity alert is open ({high[0]['message'].rstrip('.')})")
    # The scorer lifts its biggest dollar exposures to high so someone works them; that says what is at stake,
    # not how likely the renewal is. Unless the rules say otherwise, such a renewal is judged on its odds.
    size_only = str(rec.get("tier_reason", "")) == TIER_REASON_DOLLARS and not cfg.commit_blocked_by_size_lift
    if cfg.commit_tiers and tier not in cfg.commit_tiers and not size_only:
        misses.append(f"it sits in the {tier} tier")
    if not cfg.commit_overdue and float(rec["days_to_renewal"]) < 0:
        late = -int(rec["days_to_renewal"])
        misses.append(f"it is {late} day{'s' if late != 1 else ''} past its renewal date and still open")
    if misses:
        text = "; ".join(misses)
        return BEST_CASE, "Not commit: " + text
    return COMMIT, f"Churn odds {_pct(p)}, downsell odds {_pct(pc)}" + (
        ", no high-severity alerts" if cfg.commit_blocked_by_high_alert else ""
    ) + (f"; {tier} tier for its size, not its odds" if cfg.commit_tiers and tier not in cfg.commit_tiers else "")


def normalize_rep_call(v: Any, cfg: ForecastConfig) -> str | None:
    """A rep's forecast category picklist value as commit, best_case or at_risk; None when blank or unknown."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    key = " ".join(str(v).replace("_", " ").strip().lower().split())
    return cfg.rep_categories.get(key) if key else None


def simulated_rep_calls(accounts: pd.DataFrame, *, seed: int = 21) -> pd.Series:
    """Rep forecast calls for the synthetic demo: reps see roughly what the model sees, lean optimistic, and
    haven't called about one renewal in ten yet. Real books carry the reps' own call."""
    rng = np.random.default_rng(seed)
    n = len(accounts)
    p = accounts["churn_probability"].to_numpy(float)
    seen = np.clip(p * np.exp(rng.normal(-0.45, 0.75, n)), 0, 1)  # happy ears: most reps read risk low
    call = np.where(seen >= 0.30, "Omitted", np.where(seen <= 0.08, "Commit", "Best Case"))
    call = np.where(rng.random(n) < 0.10, "", call)
    return pd.Series(call, index=accounts.index, dtype=object)


# ---------------------------------------------------------------------------------------- expansion


FINDER_COLUMNS = ("account_id", "potential_arr", "likelihood")


def _expansion_table(ids: pd.Series, arr: pd.Series, prob: pd.Series | None) -> pd.DataFrame:
    out = pd.DataFrame({"account_id": ids.astype(str), "expansion_arr": pd.to_numeric(arr, errors="coerce")})
    out["expansion_arr"] = out["expansion_arr"].fillna(0.0).clip(lower=0)
    if prob is not None:
        p = pd.to_numeric(prob, errors="coerce")
        if (p.dropna() > 1).any():
            p = p / 100  # given as a percentage
        out["expansion_probability"] = p.clip(0, 1).to_numpy()
    else:
        out["expansion_probability"] = np.nan
    # Rows for one account add up; their combined odds are the dollar-weighted average.
    out["_weighted"] = out["expansion_arr"] * out["expansion_probability"]
    g = out.groupby("account_id", as_index=False).agg(
        expansion_arr=("expansion_arr", "sum"),
        _weighted=("_weighted", lambda x: x.sum(min_count=1)),
    )
    g["expansion_probability"] = np.where(g["expansion_arr"] > 0, g["_weighted"] / g["expansion_arr"], np.nan)
    return g.drop(columns="_weighted")


def load_expansion(path: str | Path) -> pd.DataFrame:
    """Expected expansion per account, from either of two files:

    - the expansion finder's ``expansion_plan.csv``: potential ARR at the finder's likelihood, with its fix-first
      accounts left out, as the finder leaves them out of its own pipeline;
    - any CSV with account_id, expansion_arr and, optionally, probability (0 to 1).

    Without a probability, expansion counts only in best case: the forecast won't weight upsell it has no
    odds for."""
    df = read_table(path, dtype={"account_id": str})
    df.columns = [str(c).strip().lower() for c in df.columns]
    if "expansion_arr" not in df.columns and all(c in df.columns for c in FINDER_COLUMNS):
        if "status" in df.columns:
            df = df[df["status"].astype(str).str.strip().str.lower() != STATUS_LABELS[FIX_FIRST].lower()]
        return _expansion_table(df["account_id"], df["potential_arr"], df["likelihood"])
    missing = [c for c in EXPANSION_COLUMNS if c not in df.columns]
    if missing:
        raise ForecastError(
            f"Expansion file needs columns {', '.join(EXPANSION_COLUMNS)} (or the expansion finder's "
            f"expansion_plan.csv); missing {missing}"
        )
    return _expansion_table(df["account_id"], df["expansion_arr"], df.get("probability"))


def expansion_from_plan(plan: ExpansionPlan) -> pd.DataFrame:
    """The expansion finder's targets and expand-with-care accounts, as the forecast's expansion input: potential
    ARR at the finder's likelihood. Fix-first accounts stay out, as they do in the finder's pipeline."""
    a = plan.accounts
    live = a[a["status"] != FIX_FIRST]
    return _expansion_table(live["account_id"], live["potential_arr"], live["likelihood"])


# ------------------------------------------------------------------------------------------- forecast


@dataclass
class Forecast:
    accounts: pd.DataFrame  # one row per open renewal inside the horizon, by quarter then expected loss
    quarters: pd.DataFrame  # one row per quarter
    summary: dict[str, Any]
    config: ForecastConfig


ACCOUNT_KEEP = (
    "rank",
    "account_id",
    "account_name",
    "segment",
    "csm_owner",
    "arr",
    "renewal_date",
    "days_to_renewal",
    "risk_tier",
    "tier_reason",
    "churn_probability",
    "contraction_probability",
    "alerts",
    "top_reason",
    "save_play",
)


def build_forecast(
    result: ScoreResult,
    book: pd.DataFrame,
    *,
    uplift: UpliftPlan | None = None,
    model: RiskModel | None = None,
    expansion: pd.DataFrame | None = None,
    config: ForecastConfig | None = None,
    seed: int = 0,
) -> Forecast:
    """The quarterly renewal forecast for a scored book.

    ``uplift`` is the uplift plan for the same book: its recommended increases feed most likely, best case and
    NRR. ``model`` gives the typical downsell depth (the scorer's default without one). ``expansion`` is an
    optional table from :func:`load_expansion`.
    """
    cfg = config or load_forecast_config()
    as_of = date.fromisoformat(str(result.summary["as_of"])[:10])
    acc = result.accounts
    df = acc[[c for c in ACCOUNT_KEEP if c in acc.columns]].copy()
    if REP_CALL_FIELD in book.columns:
        calls = book[["account_id", REP_CALL_FIELD]].drop_duplicates("account_id")
        df = df.merge(calls, on="account_id", how="left")
    if uplift is not None:
        u = uplift.accounts[["account_id", "uplift_pct", "arr_added", "action_label"]]
        df = df.merge(u.rename(columns={"action_label": "uplift_action"}), on="account_id", how="left")
    for col, fill in (("uplift_pct", 0.0), ("arr_added", 0.0)):
        df[col] = df[col].astype(float).fillna(fill) if col in df.columns else fill
    if expansion is not None and len(expansion):
        df = df.merge(expansion, on="account_id", how="left")
    if "expansion_arr" not in df.columns:
        df["expansion_arr"] = 0.0
        df["expansion_probability"] = np.nan
    df["expansion_arr"] = df["expansion_arr"].astype(float).fillna(0.0)
    df["expansion_probability"] = df["expansion_probability"].astype(float)

    beyond = df[df["days_to_renewal"] > cfg.horizon_days]
    df = df[df["days_to_renewal"] <= cfg.horizon_days].copy()
    depth = float(model.contraction_depth) if model is not None else DEFAULT_CONTRACTION_DEPTH

    current = fiscal_quarter(as_of, cfg.fiscal_year_start_month)
    quarters = [
        current if d < 0 else fiscal_quarter(pd.Timestamp(r).date(), cfg.fiscal_year_start_month)
        for d, r in zip(df["days_to_renewal"], df["renewal_date"], strict=True)
    ]
    df["quarter_key"] = [q.key for q in quarters]
    df["quarter"] = [q.label for q in quarters]
    df["slipped"] = df["days_to_renewal"] < 0

    cats = [categorize(rec, cfg) for _, rec in df.iterrows()]
    df["category"] = [c for c, _ in cats]
    df["category_reason"] = [r for _, r in cats]
    df["category_label"] = df["category"].map(CATEGORY_LABELS)

    arr = df["arr"].astype(float)
    p = df["churn_probability"].astype(float)
    pc = df["contraction_probability"].astype(float)
    keep = (1 - p) * (1 - pc * depth)
    is_commit = df["category"] == COMMIT
    in_best = df["category"].isin([COMMIT, BEST_CASE])
    exp_prob = df["expansion_probability"].fillna(0.0)
    # Commit renewals renew, but a commit renewal can still renew smaller: by default commit counts each one net
    # of its expected downsell (odds x typical depth), so commit stays a floor and not a list of full contracts.
    commit_keep = (1 - pc * depth) if cfg.commit_net_of_downsell else 1.0
    df["commit_gross_amount"] = np.where(is_commit, arr * commit_keep, 0.0)
    df["commit_amount"] = df["commit_gross_amount"] + np.where(
        is_commit & cfg.commit_includes_uplift, df["arr_added"] * commit_keep, 0.0
    )
    df["expected_renewed_gross"] = arr * keep
    df["expected_uplift"] = df["arr_added"] * keep
    df["expected_expansion"] = df["expansion_arr"] * exp_prob * (1 - p)
    df["expected_renewed_net"] = df["expected_renewed_gross"] + df["expected_uplift"] + df["expected_expansion"]
    # Best case: commit and best-case renewals close in full; at-risk renewals land where the model expects.
    # So best case is never below most likely, and an at-risk renewal still counts for what it should bring.
    # Expansion counts at its likelihood by default: "every renewal closes" is a fair upside, "every expansion
    # opportunity closes too" is not one anyone forecasts. Expansion given without odds still counts in full here,
    # since best case is the only line it can reach.
    best_prob = df["expansion_probability"].fillna(1.0) if cfg.best_case_expansion_at_likelihood else 1.0
    best_expansion = df["expansion_arr"] * best_prob
    df["best_case_gross"] = np.where(in_best, arr, df["expected_renewed_gross"])
    df["best_case_amount"] = np.where(
        in_best,
        arr
        + (df["arr_added"] if cfg.best_case_includes_uplift else 0.0)
        + (best_expansion if cfg.best_case_includes_expansion else 0.0),
        df["expected_renewed_net"],
    )
    df["expected_loss"] = arr - df["expected_renewed_gross"]
    if REP_CALL_FIELD in df.columns:
        df["rep_call"] = [normalize_rep_call(v, cfg) for v in df[REP_CALL_FIELD]]
        df["rep_call_label"] = df["rep_call"].map(CATEGORY_LABELS).fillna("")
        df["call_gap"] = [_gap(r, m) for r, m in zip(df["rep_call"], df["category"], strict=True)]

    sims = _simulate(df, depth, cfg.simulations, seed)
    qrows = []
    for key, part in df.groupby("quarter_key", sort=True):
        q = next(x for x in quarters if x.key == key)
        qrows.append(_quarter_row(part, q, as_of, cfg, sims[str(key)]))
    qt = pd.DataFrame(qrows)
    total = _quarter_row(df, None, as_of, cfg, sims["total"]) if len(df) else {}

    df = df.sort_values(["quarter_key", "expected_loss"], ascending=[True, False]).reset_index(drop=True)
    summary = _summary(df, qt, total, beyond, result, cfg, uplift, depth, as_of)
    return Forecast(accounts=df, quarters=qt, summary=summary, config=cfg)


def _gap(rep: Any, model: str) -> str:
    """How a rep's call compares with the model's category."""
    if not isinstance(rep, str):
        return "no rep call"
    if rep == model:
        return "agree"
    order = {COMMIT: 0, BEST_CASE: 1, AT_RISK: 2}
    return "rep more optimistic" if order[rep] < order[model] else "rep more cautious"


def _simulate(df: pd.DataFrame, depth: float, n: int, seed: int) -> dict[str, dict[str, np.ndarray]]:
    """Simulated renewed ARR, gross and net, per quarter and in total. Each draw decides churn, then a downsell,
    then (where it has odds) expansion, independently per account. Real risks move together (a recession, a
    competitor launch), so the low end reads as a bad quarter, not the worst case."""
    rng = np.random.default_rng(seed)
    arr = df["arr"].to_numpy(float)
    p = df["churn_probability"].to_numpy(float)
    pc = df["contraction_probability"].to_numpy(float)
    up = df["arr_added"].to_numpy(float)
    ex = df["expansion_arr"].to_numpy(float)
    ep = df["expansion_probability"].fillna(0.0).to_numpy(float)
    keys = df["quarter_key"].astype(str).to_numpy()
    groups = {k: np.flatnonzero(keys == k) for k in np.unique(keys)}
    gross = {k: np.empty(n) for k in [*groups, "total"]}
    net = {k: np.empty(n) for k in [*groups, "total"]}
    chunk = max(1, min(n, 2_000_000 // max(1, len(arr))))
    done = 0
    while done < n:
        k = min(chunk, n - done)
        stay = rng.random((k, len(arr))) >= p
        shrink = stay & (rng.random((k, len(arr))) < pc)
        grow = stay & (rng.random((k, len(arr))) < ep)
        factor = stay * (1 - shrink * depth)
        g = factor * arr
        nt = factor * (arr + up) + grow * ex
        for key, idx in groups.items():
            gross[key][done : done + k] = g[:, idx].sum(axis=1)
            net[key][done : done + k] = nt[:, idx].sum(axis=1)
        gross["total"][done : done + k] = g.sum(axis=1)
        net["total"][done : done + k] = nt.sum(axis=1)
        done += k
    return {key: {"gross": gross[key], "net": net[key]} for key in gross}


def _rate(x: float, atr: float) -> float | None:
    return round(x / atr, 4) if atr > 0 else None


def _quarter_row(
    part: pd.DataFrame, q: Quarter | None, as_of: date, cfg: ForecastConfig, sim: dict[str, np.ndarray]
) -> dict[str, Any]:
    atr = float(part["arr"].sum())
    commit = float(part["commit_amount"].sum())
    commit_gross = float(part["commit_gross_amount"].sum())
    best_gross = float(part["best_case_gross"].sum())
    best = float(part["best_case_amount"].sum())
    gross = float(part["expected_renewed_gross"].sum())
    net = float(part["expected_renewed_net"].sum())
    row: dict[str, Any] = {}
    if q is not None:
        horizon_end = as_of + timedelta(days=cfg.horizon_days)
        note = []
        if q.start < as_of <= q.end:
            note.append(f"from {as_of.isoformat()}")
        if q.end > horizon_end:
            note.append(f"renewals through {horizon_end.isoformat()}")
        row.update(
            {
                "quarter": q.label,
                "quarter_key": q.key,
                "start": q.start.isoformat(),
                "end": q.end.isoformat(),
                "partial": "; ".join(note),
            }
        )
    else:
        row["quarter"] = f"Next {cfg.horizon_days} days"
    slipped = part[part["slipped"]]
    commit_part = part[part["category"] == COMMIT]
    row.update(
        {
            "renewals": int(len(part)),
            "arr_up_for_renewal": round(atr, 2),
            "slipped_renewals": int(len(slipped)),
            "slipped_arr": round(float(slipped["arr"].sum()), 2),
            **{f"{c}_renewals": int((part["category"] == c).sum()) for c in CATEGORIES},
            **{f"{c}_arr": round(float(part.loc[part["category"] == c, "arr"].sum()), 2) for c in CATEGORIES},
            "commit": round(commit, 2),
            "commit_gross": round(commit_gross, 2),
            "most_likely_gross": round(gross, 2),
            "most_likely_net": round(net, 2),
            "best_case": round(best, 2),
            "best_case_gross": round(best_gross, 2),
            "expected_loss": round(atr - gross, 2),
            "at_risk_expected_loss": round(float(part.loc[part["category"] == AT_RISK, "expected_loss"].sum()), 2),
            "recommended_uplift": round(float(part["arr_added"].sum()), 2),
            "expected_uplift": round(float(part["expected_uplift"].sum()), 2),
            "expected_expansion": round(float(part["expected_expansion"].sum()), 2),
            "commit_expected": round(float(commit_part["expected_renewed_gross"].sum()), 2),
            "grr_commit": _rate(commit_gross, atr),
            "grr_most_likely": _rate(gross, atr),
            "grr_p10": _rate(float(np.percentile(sim["gross"], 10)), atr),
            "grr_p90": _rate(float(np.percentile(sim["gross"], 90)), atr),
            "grr_best_case": _rate(best_gross, atr),
            "nrr_commit": _rate(commit, atr),
            "nrr_most_likely": _rate(net, atr),
            "nrr_p10": _rate(float(np.percentile(sim["net"], 10)), atr),
            "nrr_p90": _rate(float(np.percentile(sim["net"], 90)), atr),
            "nrr_best_case": _rate(best, atr),
        }
    )
    if "rep_call" in part.columns:
        called = part[part["rep_call"].notna()]
        row["rep_commit"] = round(float(called.loc[called["rep_call"] == COMMIT, "arr"].sum()), 2)
        row["rep_commit_expected"] = round(
            float(called.loc[called["rep_call"] == COMMIT, "expected_renewed_gross"].sum()), 2
        )
        row["rep_calls_missing"] = int(part["rep_call"].isna().sum())
    return row


def call_note(q: dict[str, Any]) -> str:
    """How the commit sits against the model's view, in a sentence or two for the forecast call."""
    c, lo, ml = q.get("grr_commit"), q.get("grr_p10"), q.get("grr_most_likely")
    if c is None or lo is None or ml is None:
        return ""
    if c > ml:
        return (
            f"Commit covers {c:.0%} of the ARR up for renewal, above the model's most likely GRR of {ml:.1%}: the "
            "commit list carries risk the model sees. Check its renewals with the highest churn odds first."
        )
    out = f"Commit covers {c:.0%} of the ARR up for renewal."
    if c > lo:
        out += f" That is above the model's bad-quarter GRR (P10 {lo:.1%}), so a few slips would miss it."
    base = q.get("commit_gross", q["commit"])  # the commit number without any increase on top
    slip = base - q["commit_expected"]
    if base > 0 and slip > 0:
        out += f" The model expects {fmt_money(slip)} of the commit itself to slip."
    gap = q["most_likely_gross"] - (base - max(slip, 0))
    if gap > 0:
        out += f" The other {fmt_money(gap)} of the most likely number has to come from best-case and at-risk renewals."
    return out


def _brief(rec: pd.Series) -> dict[str, Any]:
    return {
        "account_id": rec["account_id"],
        "account_name": rec.get("account_name") or rec["account_id"],
        "arr": round(float(rec["arr"]), 2),
        "renewal_date": pd.Timestamp(rec["renewal_date"]).date().isoformat(),
        "risk_tier": rec.get("risk_tier", ""),
        "churn_probability": round(float(rec["churn_probability"]), 4),
        "expected_loss": round(float(rec["expected_loss"]), 2),
        "reason": rec["category_reason"],
        "play": rec.get("save_play", ""),
        "rep_call": rec.get("rep_call_label", "") or "",
    }


def _summary(
    df: pd.DataFrame,
    qt: pd.DataFrame,
    total: dict[str, Any],
    beyond: pd.DataFrame,
    result: ScoreResult,
    cfg: ForecastConfig,
    uplift: UpliftPlan | None,
    depth: float,
    as_of: date,
) -> dict[str, Any]:
    n = cfg.top_per_quarter
    moves: dict[str, Any] = {}
    for key, part in df.groupby("quarter_key", sort=True):
        risk = part[part["category"] == AT_RISK].sort_values("expected_loss", ascending=False).head(n)
        firm = part[part["category"] == BEST_CASE].sort_values("arr", ascending=False).head(n)
        moves[str(key)] = {
            "at_risk": [_brief(r) for _, r in risk.iterrows()],
            "best_case_to_firm_up": [_brief(r) for _, r in firm.iterrows()],
        }
    s: dict[str, Any] = {
        "as_of": as_of.isoformat(),
        "profile": result.summary.get("profile"),
        "profile_label": result.summary.get("profile_label"),
        "risk_source": result.summary.get("risk_source"),
        "fiscal_year_start_month": cfg.fiscal_year_start_month,
        "horizon_days": cfg.horizon_days,
        "downsell_depth": round(depth, 4),
        "simulations": cfg.simulations,
        "total": total,
        "quarters": qt.to_dict("records"),
        "what_moves_the_number": moves,
        "beyond_horizon": {"renewals": int(len(beyond)), "arr": round(float(beyond["arr"].sum()), 2)},
        "uplift": None,
        "expansion_given": bool((df["expansion_arr"] > 0).any()),
        "rules": {
            "at_risk": {
                "min_churn_probability": cfg.at_risk_min_churn,
                "tiers": list(cfg.at_risk_tiers),
                "high_severity_alert": cfg.at_risk_on_high_alert,
            },
            "commit": {
                "max_churn_probability": cfg.commit_max_churn,
                "max_contraction_probability": cfg.commit_max_contraction,
                "tiers": list(cfg.commit_tiers),
                "overdue": cfg.commit_overdue,
                "high_severity_alert": not cfg.commit_blocked_by_high_alert,
                "size_lift_blocks": cfg.commit_blocked_by_size_lift,
            },
            "commit_includes_uplift": cfg.commit_includes_uplift,
            "best_case_includes_uplift": cfg.best_case_includes_uplift,
            "best_case_includes_expansion": cfg.best_case_includes_expansion,
            "commit_net_of_downsell": cfg.commit_net_of_downsell,
            "best_case_expansion_at_likelihood": cfg.best_case_expansion_at_likelihood,
        },
    }
    if uplift is not None:
        uc = uplift.config
        s["uplift"] = {
            "index_label": uc.index_label,
            "index_pct": uc.index_pct,
            "model_check": bool(uplift.summary.get("model_check", {}).get("used")),
        }
    if "rep_call" in df.columns:
        s["rep_calls"] = _rep_summary(df)
    return s


def _rep_summary(df: pd.DataFrame) -> dict[str, Any]:
    called = df[df["rep_call"].notna()]
    matrix = {
        rep: {m: int(((called["rep_call"] == rep) & (called["category"] == m)).sum()) for m in CATEGORIES}
        for rep in CATEGORIES
    }
    optimistic = called[called["call_gap"] == "rep more optimistic"].sort_values("expected_loss", ascending=False)
    cautious = called[called["call_gap"] == "rep more cautious"].sort_values("arr", ascending=False)
    rep_commit = called[called["rep_call"] == COMMIT]
    return {
        "called": int(len(called)),
        "not_called": int(df["rep_call"].isna().sum()),
        "not_called_arr": round(float(df.loc[df["rep_call"].isna(), "arr"].sum()), 2),
        "agree": int((called["call_gap"] == "agree").sum()),
        "matrix": matrix,
        "rep_commit_arr": round(float(rep_commit["arr"].sum()), 2),
        "rep_commit_expected": round(float(rep_commit["expected_renewed_gross"].sum()), 2),
        "rep_commit_at_risk": {
            "renewals": int((rep_commit["category"] == AT_RISK).sum()),
            "arr": round(float(rep_commit.loc[rep_commit["category"] == AT_RISK, "arr"].sum()), 2),
        },
        "more_optimistic": {
            "renewals": int(len(optimistic)),
            "arr": round(float(optimistic["arr"].sum()), 2),
            "top": [_brief(r) for _, r in optimistic.head(10).iterrows()],
        },
        "more_cautious": {
            "renewals": int(len(cautious)),
            "arr": round(float(cautious["arr"].sum()), 2),
            "top": [_brief(r) for _, r in cautious.head(5).iterrows()],
        },
    }


# ----------------------------------------------------------------------------------------------- output

QUARTER_COLUMNS = (
    "quarter",
    "start",
    "end",
    "partial",
    "renewals",
    "arr_up_for_renewal",
    "slipped_renewals",
    "slipped_arr",
    "commit_renewals",
    "best_case_renewals",
    "at_risk_renewals",
    "commit_arr",
    "best_case_arr",
    "at_risk_arr",
    "commit",
    "most_likely_gross",
    "most_likely_net",
    "best_case",
    "best_case_gross",
    "expected_loss",
    "recommended_uplift",
    "expected_uplift",
    "expected_expansion",
    "grr_commit",
    "grr_most_likely",
    "grr_p10",
    "grr_p90",
    "grr_best_case",
    "nrr_commit",
    "nrr_most_likely",
    "nrr_p10",
    "nrr_p90",
    "nrr_best_case",
    "rep_commit",
    "rep_commit_expected",
    "rep_calls_missing",
)

ACCOUNT_COLUMNS = (
    "quarter",
    "account_id",
    "account_name",
    "segment",
    "csm_owner",
    "renewal_date",
    "days_to_renewal",
    "slipped",
    "arr",
    "risk_tier",
    "churn_probability",
    "contraction_probability",
    "category_label",
    "category_reason",
    "rep_call_label",
    "call_gap",
    "uplift_action",
    "uplift_pct",
    "arr_added",
    "expansion_arr",
    "expansion_probability",
    "commit_amount",
    "best_case_amount",
    "expected_renewed_gross",
    "expected_renewed_net",
    "expected_loss",
    "top_reason",
    "save_play",
)


def quarter_table(fc: Forecast) -> pd.DataFrame:
    """Quarters plus a total row, as a flat table for CSV and the app."""
    rows = [*fc.quarters.to_dict("records")]
    if fc.summary["total"]:
        rows.append(fc.summary["total"])
    t = pd.DataFrame(rows)
    return t[[c for c in QUARTER_COLUMNS if c in t.columns]]


def account_table(fc: Forecast) -> pd.DataFrame:
    t = fc.accounts[[c for c in ACCOUNT_COLUMNS if c in fc.accounts.columns]].copy()
    t = t.rename(columns={"category_label": "category", "rep_call_label": "rep_call"})
    for c in ("commit_amount", "best_case_amount", "expected_renewed_gross", "expected_renewed_net", "expected_loss"):
        t[c] = t[c].round(0)
    t["renewal_date"] = pd.to_datetime(t["renewal_date"]).dt.date
    return t


def _md(x: Any) -> str:
    return str(x).replace("|", "/").replace("\n", " ")


def _r(x: Any) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{float(x):.1%}"


def _day(iso: str) -> str:
    d = date.fromisoformat(iso)
    return f"{d:%B} {d.day}, {d.year}"


def headline(fc: Forecast) -> list[str]:
    """The forecast in four lines, for a terminal or a summary panel."""
    t, s = fc.summary["total"], fc.summary
    if not t:
        return ["No open renewals inside the forecast window."]
    lines = [
        f"Next {s['horizon_days']} days: {plural(t['renewals'], 'renewal')}, "
        f"{fmt_money(t['arr_up_for_renewal'])} up for renewal.",
        f"Commit {fmt_money(t['commit'])} ({_r(t['grr_commit'])} of the ARR up for renewal). "
        f"Most likely GRR {_r(t['grr_most_likely'])}, P10 {_r(t['grr_p10'])} to P90 {_r(t['grr_p90'])}; "
        f"NRR {_r(t['nrr_most_likely'])} with "
        + ("price increases and expansion." if t["expected_expansion"] else "price increases."),
        f"Best case GRR {_r(t['grr_best_case'])}, NRR {_r(t['nrr_best_case'])}. At risk: {t['at_risk_renewals']} "
        f"renewals, {fmt_money(t['at_risk_arr'])} ARR, {fmt_money(t['at_risk_expected_loss'])} expected loss.",
    ]
    rc = s.get("rep_calls")
    if rc:
        lines.append(
            f"Rep calls: {rc['more_optimistic']['renewals']} renewals ({fmt_money(rc['more_optimistic']['arr'])}) "
            f"called higher than the model, {rc['rep_commit_at_risk']['renewals']} of them commit the model has "
            "at risk."
        )
    return lines


def forecast_markdown(fc: Forecast) -> str:
    s, t, cfg = fc.summary, fc.summary["total"], fc.config
    lines = [
        "# Renewal forecast",
        "",
        f"{s.get('profile_label', '')}, as of {_day(s['as_of'])}. Risk from: {s.get('risk_source', '')}. "
        f"Fiscal year starts in {date(2000, cfg.fiscal_year_start_month, 1):%B}.",
    ]
    up = s.get("uplift")
    if up:
        lines[-1] += f" Price increases from the uplift planner (index base {up['index_pct']:g}%)."
    if not t:
        return "\n".join([*lines, "", "No open renewals inside the forecast window.", ""])
    lines += ["", f"## Next {s['horizon_days']} days", ""]
    lines += [
        f"- **Up for renewal:** {fmt_money(t['arr_up_for_renewal'])} across {t['renewals']} renewals"
        + (
            f", including {t['slipped_renewals']} past their date and still open ({fmt_money(t['slipped_arr'])})"
            if t["slipped_renewals"]
            else ""
        )
        + ".",
        f"- **Commit:** {fmt_money(t['commit'])} from {t['commit_renewals']} renewals"
        + (
            f" ({fmt_money(t['commit_arr'])} of ARR, net of {fmt_money(t['commit_arr'] - t['commit_gross'])} of "
            "expected downsell)"
            if cfg.commit_net_of_downsell and t["commit_arr"] > t["commit_gross"]
            else ""
        )
        + f", **{_r(t['grr_commit'])}** of the ARR up for renewal: the floor if nothing else renews.",
        f"- **Most likely:** GRR **{_r(t['grr_most_likely'])}** (P10 {_r(t['grr_p10'])} to P90 {_r(t['grr_p90'])}), "
        f"NRR **{_r(t['nrr_most_likely'])}** with {fmt_money(t['expected_uplift'])} of price increases"
        + (f" and {fmt_money(t['expected_expansion'])} of expansion" if t["expected_expansion"] else "")
        + ".",
        f"- **Best case:** GRR **{_r(t['grr_best_case'])}**, NRR **{_r(t['nrr_best_case'])}**, if every commit "
        "and best-case renewal closes in full"
        + (
            ", expansion lands at its likelihood,"
            if t["expected_expansion"] and cfg.best_case_expansion_at_likelihood
            else ""
        )
        + " and at-risk renewals land where the model expects.",
        f"- **At risk:** {t['at_risk_renewals']} renewals, {fmt_money(t['at_risk_arr'])} ARR, "
        f"{fmt_money(t['at_risk_expected_loss'])} expected loss.",
    ]
    if t["commit_gross"] > 0:
        slip = t["commit_gross"] - t["commit_expected"]
        lines.append(
            f"- **Commit check:** the model expects {fmt_money(slip)} of the commit number to slip to "
            + ("churn" if cfg.commit_net_of_downsell else "churn or downsell")
            + f" ({slip / t['commit_gross']:.1%} of it)."
        )
    if s["beyond_horizon"]["renewals"]:
        b = s["beyond_horizon"]
        lines.append(f"- {b['renewals']} renewals ({fmt_money(b['arr'])}) renew after the window and aren't counted.")
    if not s["expansion_given"]:
        lines.append(
            "- NRR counts price increases only: no expansion was given. Run with `--with-expansion` to add the "
            "expansion finder's pipeline, or pass a file with `--expansion` (see docs/forecast.md)."
        )

    q = fc.quarters
    lines += [
        "",
        "## By quarter",
        "",
        "Renewed ARR. Commit is commit renewals at today's price"
        + (", net of expected downsell" if cfg.commit_net_of_downsell else "")
        + ". Most likely weights every renewal by its odds; most likely and best case include the recommended "
        "price increases.",
        "",
    ]
    lines.append("| Quarter | Renewals | Up for renewal | Commit | Most likely | Best case | At risk ARR |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for _, r in q.iterrows():
        lines.append(
            f"| {_qlabel(r)} | {r['renewals']} | {fmt_money(r['arr_up_for_renewal'])} | {fmt_money(r['commit'])} | "
            f"{fmt_money(r['most_likely_net'])} | {fmt_money(r['best_case'])} | {fmt_money(r['at_risk_arr'])} |"
        )
    lines.append(
        f"| **Total** | {t['renewals']} | {fmt_money(t['arr_up_for_renewal'])} | {fmt_money(t['commit'])} | "
        f"{fmt_money(t['most_likely_net'])} | {fmt_money(t['best_case'])} | {fmt_money(t['at_risk_arr'])} |"
    )
    lines += [
        "",
        "| Quarter | Commit floor GRR | GRR most likely (P10 to P90) | GRR best case | NRR most likely "
        "| NRR best case |",
    ]
    lines.append("|---|---:|---:|---:|---:|---:|")
    for _, r in q.iterrows():
        lines.append(_rate_row(_qlabel(r), r))
    lines.append(_rate_row("**Total**", t))
    lines += [
        "",
        "GRR is renewed ARR without increases or expansion, over the ARR up for renewal. NRR adds them. The commit "
        "floor counts commit renewals only. Over a full year in which every customer renews once, these equal "
        "company GRR and NRR.",
    ]

    moves = s["what_moves_the_number"]
    for _, r in q.iterrows():
        m = moves.get(r["quarter_key"], {})
        lines += ["", f"## {r['quarter']}: what moves the number", ""]
        note = call_note({str(k): v for k, v in r.to_dict().items()})
        lines.append(
            f"Before price increases and expansion: commit {fmt_money(r['commit_gross'])}, "
            f"most likely {fmt_money(r['most_likely_gross'])}, best case {fmt_money(r['best_case_gross'])}. "
            f"{note}".strip()
        )
        if r["slipped_renewals"]:
            lines.append("")
            lines.append(
                f"{r['slipped_renewals']} renewals ({fmt_money(r['slipped_arr'])}) are past their date and still "
                "open; they count here until they close."
            )
        if m.get("at_risk"):
            lines += ["", "**At risk, by expected loss:**", ""]
            for b in m["at_risk"]:
                lines.append(_brief_line(b, loss=True))
        if m.get("best_case_to_firm_up"):
            lines += ["", "**Largest best-case renewals to firm up:**", ""]
            for b in m["best_case_to_firm_up"]:
                lines.append(_brief_line(b, loss=False))

    rc = s.get("rep_calls")
    if rc:
        lines += ["", "## Rep calls versus the model", ""]
        lines.append(
            f"Reps have called {rc['called']} renewals; {rc['agree']} agree with the model. "
            f"Rep commit is {fmt_money(rc['rep_commit_arr'])}; the model expects "
            f"{fmt_money(rc['rep_commit_expected'])} of it to renew."
            + (
                f" {rc['not_called']} renewals ({fmt_money(rc['not_called_arr'])}) have no rep call yet."
                if rc["not_called"]
                else ""
            )
        )
        lines += ["", "| Rep call \\ Model | Commit | Best case | At risk |", "|---|---:|---:|---:|"]
        for rep in CATEGORIES:
            row = rc["matrix"][rep]
            lines.append(f"| {CATEGORY_LABELS[rep]} | {row[COMMIT]} | {row[BEST_CASE]} | {row[AT_RISK]} |")
        if rc["more_optimistic"]["top"]:
            lines += ["", "**Called higher than the model, by expected loss** (the risk to the number):", ""]
            for b in rc["more_optimistic"]["top"]:
                lines.append(_brief_line(b, loss=True))
        if rc["more_cautious"]["top"]:
            lines += ["", "**Called lower than the model, by ARR** (possible upside):", ""]
            for b in rc["more_cautious"]["top"]:
                lines.append(_brief_line(b, loss=False))

    r = s["rules"]
    lines += [
        "",
        "## Rules used",
        "",
        f"At risk: churn odds of {r['at_risk']['min_churn_probability']:.0%} or more"
        + (f", the {', '.join(r['at_risk']['tiers'])} tier" if r["at_risk"]["tiers"] else "")
        + (", or a high-severity alert" if r["at_risk"]["high_severity_alert"] else "")
        + f". Commit: churn odds up to {r['commit']['max_churn_probability']:.0%}, downsell odds up to "
        f"{r['commit']['max_contraction_probability']:.0%}"
        + (f", tier {' or '.join(r['commit']['tiers'])}" if r["commit"]["tiers"] else "")
        + (", no high-severity alert open" if not r["commit"]["high_severity_alert"] else "")
        + (", not past its renewal date" if not r["commit"]["overdue"] else "")
        + ". Everything else is best case. Commit counts today's ARR"
        + (" plus the recommended increase" if r["commit_includes_uplift"] else "")
        + (", less each renewal's expected downsell (odds x typical depth)" if r["commit_net_of_downsell"] else "")
        + ". Best case counts commit and best-case renewals in full and at-risk renewals at their expected value"
        + (
            ("; expansion at its likelihood" if r["best_case_expansion_at_likelihood"] else "; expansion in full")
            if r["best_case_includes_expansion"] and s["expansion_given"]
            else ""
        )
        + f". Typical downsell depth {s['downsell_depth']:.0%}. Range from {s['simulations']:,} simulated "
        "quarters with independent outcomes, so P10 reads as a bad quarter, not the worst case. "
        "See docs/forecast.md.",
        "",
    ]
    return "\n".join(lines)


def _qlabel(r: Any) -> str:
    return f"{r['quarter']} ({r['partial']})" if r.get("partial") else str(r["quarter"])


def _rate_row(label: str, r: Any) -> str:
    return (
        f"| {label} | {_r(r['grr_commit'])} | {_r(r['grr_most_likely'])} ({_r(r['grr_p10'])} to {_r(r['grr_p90'])}) | "
        f"{_r(r['grr_best_case'])} | {_r(r['nrr_most_likely'])} | {_r(r['nrr_best_case'])} |"
    )


def _brief_line(b: dict[str, Any], *, loss: bool) -> str:
    money = f"{fmt_money(b['expected_loss'])} expected loss" if loss else f"{fmt_money(b['arr'])} ARR"
    rep = f", rep call {b['rep_call']}" if b.get("rep_call") else ""
    play = f" Play: {b['play']}." if loss and b.get("play") else ""
    return (
        f"- **{_md(b['account_name'])}** ({fmt_money(b['arr'])}, renews {b['renewal_date']}, "
        f"{b['churn_probability']:.0%} churn{rep}): {money}. {_md(b['reason'])}.{play}"
    ).replace("..", ".")


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return None if math.isnan(float(obj)) else float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp, date)):
        return obj.isoformat()
    return obj


def write_forecast(fc: Forecast, out_dir: str | Path) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "markdown": out / "forecast.md",
        "quarters": out / "forecast_quarters.csv",
        "accounts": out / "forecast_accounts.csv",
        "summary": out / "forecast_summary.json",
    }
    paths["markdown"].write_text(forecast_markdown(fc))
    quarter_table(fc).to_csv(paths["quarters"], index=False)
    account_table(fc).to_csv(paths["accounts"], index=False)
    paths["summary"].write_text(json.dumps(_jsonable(fc.summary), indent=2))
    return paths
