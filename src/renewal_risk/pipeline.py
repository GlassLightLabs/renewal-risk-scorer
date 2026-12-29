"""End-to-end scoring: scorecard + model (or scorecard prior) -> ranked, explained, dollarized renewal risk.

The output answers the three questions a renewals leader asks every week:

1. **Who is at risk, and how much money is it?** Churn and contraction probabilities become expected ARR
   loss, so a $2M account at 20% risk outranks a $20k account at 60%.
2. **Who do we act on first?** Expected loss is weighted by how close the renewal is (urgency), so the
   priority list reflects what can still be saved this quarter.
3. **Why, and what do we do?** Every account carries its top risk drivers (exact SHAP values from the
   model), the scorecard measures that cost it the most points, any rule-based alerts, and a save play.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from .config import FeatureSpec, ScorecardConfig
from .ingest import DataQualityReport
from .model import RiskModel, describe_value, rank_columns, reason_codes, reason_records
from .playbook import Playbook, default_playbook, plays_summary, recommend
from .provenance import SOURCES_COLUMN, add_on_fields, annotate, source_label, with_source
from .scorecard import ScorecardResult, compute_health, scorecard_prior_probability, urgency

# Used only when there is no trained model: industry-typical contraction odds and depth for a renewal.
DEFAULT_CONTRACTION_RATE = 0.15
DEFAULT_CONTRACTION_DEPTH = 0.25

# Output column -> key in the play returned by :func:`renewal_risk.playbook.recommend`.
PLAY_COLUMNS = {
    "save_play": "play",
    "play_id": "id",
    "play_owner": "owner",
    "play_timing": "timing",
    "play_actions": "actions",
    "play_motion": "motion",
    "play_cadence": "cadence",
    "play_escalation": "escalation",
    "play_talk_track": "talk_track",
    "play_exit_criteria": "exit_criteria",
    "supporting_plays": "supporting",
}


@dataclass
class ScoreResult:
    accounts: pd.DataFrame  # one row per account, ranked by priority
    summary: dict[str, Any]
    drivers: pd.DataFrame  # portfolio-level risk drivers by group
    forecast: dict[str, Any]
    config: ScorecardConfig
    scorecard: ScorecardResult
    quality: DataQualityReport | None = None
    model_metrics: dict[str, Any] = field(default_factory=dict)

    def top(self, n: int = 20) -> pd.DataFrame:
        return self.accounts.head(n)


def _label(name: str, specs: dict[str, FeatureSpec]) -> str:
    return specs[name].label if name in specs else name.replace("_", " ").capitalize()


def scorecard_gaps(
    points_lost: pd.DataFrame, config: ScorecardConfig, *, top_n: int = 3, min_points: float = 2.0
) -> pd.Series:
    """The measures that cost each account the most health points, e.g. Seat utilization (-11.2 pts)."""
    specs = {f.name: f for f in config.features}
    groups = config.measure_groups
    names = list(points_lost.columns)
    # What each gap says apart from its points, worked out once per measure rather than once per account.
    fixed = [{"feature": k, "group": groups.get(str(k), ""), "label": _label(str(k), specs)} for k in names]
    points = points_lost.to_numpy(dtype=float)
    ranked = rank_columns(np.where(points >= min_points, points, np.nan))
    out = [
        [{**fixed[j], "points": round(float(row[j]), 1)} for j in top[:top_n]]
        for row, top in zip(points, ranked, strict=True)
    ]
    return pd.Series(out, index=points_lost.index, dtype=object)


def _scorecard_reasons(df: pd.DataFrame, gaps: pd.Series, config: ScorecardConfig) -> pd.Series:
    """Reason codes in the model's format, built from scorecard gaps, for when no model is trained."""
    specs = {f.name: f for f in config.features}
    out = []
    quoted = {it["feature"] for items in gaps for it in items}
    for items, rec in zip(gaps, reason_records(df, quoted), strict=True):
        reasons = []
        for it in items:
            spec = specs.get(it["feature"])
            value = describe_value(spec, rec) if spec else str(rec.get(it["feature"], ""))
            reasons.append(
                {
                    **{k: it[k] for k in ("feature", "group", "label")},
                    "value": value,
                    "effect": round(it["points"] / 25.0, 3),
                }
            )
        out.append(reasons)
    return pd.Series(out, index=df.index, dtype=object)


TIER_REASON_CHURN = "churn odds"
TIER_REASON_ALERT = "high-severity alert"
TIER_REASON_DOWNSELL = "likely downsell"
TIER_REASON_DOLLARS = "large expected loss"


def assign_tier(
    p: pd.Series,
    days: pd.Series,
    config: ScorecardConfig,
    alerts: pd.Series | None = None,
    downsell: pd.Series | None = None,
    large_loss: pd.Series | None = None,
) -> pd.Series:
    """The account's priority tier. See :func:`assign_tiers` for the rules."""
    return assign_tiers(p, days, config, alerts, downsell, large_loss)[0]


def assign_tiers(
    p: pd.Series,
    days: pd.Series,
    config: ScorecardConfig,
    alerts: pd.Series | None = None,
    downsell: pd.Series | None = None,
    large_loss: pd.Series | None = None,
) -> tuple[pd.Series, pd.Series]:
    """Tier and the reason for it, per account.

    The tier is the first one whose churn-probability and time-window thresholds both hold. A high-severity
    alert (champion left, competitor evaluation, 60+ days past due...) never sits in "low": it is at least on
    the watch list. A large expected loss (``large_loss`` true) lifts the account to at least the profile's
    ``dollar_lift`` tier, and a likely downsell (``downsell`` true) to at least its ``downsell_lift`` tier.
    Tiers only ever move up; the reason names the rule that set the final tier.
    """
    tier = pd.Series("low", index=p.index, dtype=object)
    reason = pd.Series("", index=p.index, dtype=object)
    assigned = pd.Series(False, index=p.index)
    for t in config.tiers:
        hit = (p >= t.min_churn_probability) & ~assigned
        if t.max_days_to_renewal is not None:
            hit &= days <= t.max_days_to_renewal
        tier[hit] = t.name
        reason[hit] = TIER_REASON_CHURN
        assigned |= hit
    if alerts is not None and config.tiers:
        flagged = alerts.map(lambda items: any(a["severity"] == "high" for a in items)).astype(bool)
        floor = flagged & (tier == "low")
        tier[floor] = config.tiers[-1].name
        reason[floor] = TIER_REASON_ALERT
    order = {name: i for i, name in enumerate([*(t.name for t in config.tiers), "low"])}
    lifts = (
        (large_loss, config.dollar_lift.tier if config.dollar_lift else None, TIER_REASON_DOLLARS),
        (downsell, config.downsell_lift.tier if config.downsell_lift else None, TIER_REASON_DOWNSELL),
    )
    for flags, to, why in lifts:
        if flags is None or to is None:
            continue
        lift = flags.astype(bool) & (tier.map(order).astype(int) > order[to])
        tier[lift] = to
        reason[lift] = why
    return tier, reason


DEFAULT_ACT_BY_DAYS = 120


def act_by_dates(book: pd.DataFrame, as_of: date, lead_days: pd.Series | int) -> pd.Series:
    """The date work on each renewal should start: ``lead_days`` before it renews, or today if that has passed."""
    today = pd.Timestamp(as_of)
    if "renewal_date" in book.columns:
        renewal = pd.to_datetime(book["renewal_date"])
    else:
        renewal = today + pd.to_timedelta(book["days_to_renewal"].astype(float), unit="D")
    lead = lead_days if isinstance(lead_days, pd.Series) else pd.Series(lead_days, index=book.index)
    start = renewal - pd.to_timedelta(lead.astype(float), unit="D")
    return start.where(start > today, today).dt.normalize()


def act_by_label(act_by: Any, days_to_renewal: float, as_of: date | str) -> str:
    """How the act-by date reads in a report: overdue, now, or the date."""
    if days_to_renewal < 0:
        return "overdue"
    when = pd.Timestamp(act_by)
    return "now" if pd.isna(when) or when <= pd.Timestamp(as_of) else when.strftime("%Y-%m-%d")


def expected_downsell(arr: pd.Series, p: pd.Series, pc: pd.Series, depth: float) -> pd.Series:
    """Expected ARR lost to contraction alone: the account renews (1 - p), smaller (pc), by the typical depth."""
    return arr.astype(float) * (1 - p.astype(float)) * pc.astype(float) * depth


def downsell_modeled(model: RiskModel | None, contraction: pd.Series) -> bool:
    """Whether the downsell odds come from a trained contraction model and differ by account.

    Without one, every account carries the same default rate (15% with no model, the history's base rate with a
    churn model but too few contractions to train on). A column of identical numbers says nothing about any
    account, so the report, command output and app hide it; the CSV keeps it for anyone who joins on it.
    """
    return bool(model is not None and model.contraction is not None and contraction.nunique() > 1)


def likely_downsell(pc: pd.Series, downsell_dollars: pd.Series, config: ScorecardConfig) -> pd.Series:
    """Accounts the profile's ``downsell_lift`` rule flags: contraction is likely, or costly for the book."""
    rule = config.downsell_lift
    hit = pd.Series(False, index=pc.index)
    if rule is None or len(pc) == 0:
        return hit
    if rule.min_contraction_probability is not None:
        hit |= pc.astype(float) >= rule.min_contraction_probability
    if rule.top_share_of_book is not None:
        bar = float(downsell_dollars.quantile(1 - rule.top_share_of_book))
        hit |= (downsell_dollars >= bar) & (downsell_dollars > 0)
    return hit


def large_expected_loss(loss: pd.Series, days: pd.Series, config: ScorecardConfig) -> pd.Series:
    """Accounts the profile's ``dollar_lift`` rule flags: expected ARR loss among the book's largest."""
    rule = config.dollar_lift
    hit = pd.Series(False, index=loss.index)
    if rule is None or len(loss) == 0:
        return hit
    loss = loss.astype(float)
    if rule.top_share_of_book is not None:
        bar = float(loss.quantile(1 - rule.top_share_of_book))
        hit |= (loss >= bar) & (loss > 0)
    if rule.min_expected_loss is not None:
        hit |= loss >= rule.min_expected_loss
    if rule.max_days_to_renewal is not None:
        hit &= days.astype(float) <= rule.max_days_to_renewal
    return hit


# Monthly spend bands. ChartMogul's 2025 AI retention study found the split between "tourists" and
# committed buyers sits on monthly spend, so the book is broken out the same way.
PLAN_SIZE_BANDS: tuple[tuple[str, float, float], ...] = (
    ("Under $50/mo", 0.0, 50.0),
    ("$50-249/mo", 50.0, 250.0),
    ("$250-999/mo", 250.0, 1_000.0),
    ("$1k-9.9k/mo", 1_000.0, 10_000.0),
    ("$10k+/mo", 10_000.0, float("inf")),
)
# Median gross revenue retention for AI-native products by monthly spend (ChartMogul, December 2025).
# Only published for spend under $250/mo as separate bands; $250+ is one band, so the last three share it.
AI_NATIVE_GRR_BENCHMARK: dict[str, float] = {
    "Under $50/mo": 0.23,
    "$50-249/mo": 0.45,
    "$250-999/mo": 0.70,
    "$1k-9.9k/mo": 0.70,
    "$10k+/mo": 0.70,
}


def by_plan_size(accounts: pd.DataFrame, profile: str) -> list[dict[str, Any]]:
    """Accounts, ARR, expected loss and expected GRR for each monthly-spend band that has accounts."""
    monthly = accounts["arr"].astype(float) / 12.0
    rows: list[dict[str, Any]] = []
    for label, lo, hi in PLAN_SIZE_BANDS:
        part = accounts[(monthly >= lo) & (monthly < hi)]
        if part.empty:
            continue
        arr = float(part["arr"].sum())
        loss = float(part["expected_arr_loss"].sum())
        row: dict[str, Any] = {
            "band": label,
            "accounts": int(len(part)),
            "arr": round(arr, 2),
            "expected_arr_loss": round(loss, 2),
            "expected_grr": round(1 - loss / arr, 4) if arr > 0 else None,
        }
        if profile == "ai_usage":
            row["benchmark_grr"] = AI_NATIVE_GRR_BENCHMARK[label]
        rows.append(row)
    return rows


def watermelon_bar(config: ScorecardConfig, model: RiskModel | None) -> float:
    """Churn probability above which a green account counts as a watermelon: the profile's floor, or a multiple
    of how often green accounts churned in the training history, whichever is higher."""
    bar = config.watermelon_min_churn_probability
    green_rate = model.meta.get("green_band_churn_rate") if model is not None else None
    if green_rate:
        bar = max(bar, config.watermelon_lift * float(green_rate))
    return float(bar)


def forecast_grr(
    arr: np.ndarray,
    p_churn: np.ndarray,
    p_contract: np.ndarray,
    depth: float,
    *,
    simulations: int = 5000,
    seed: int = 0,
) -> dict[str, Any]:
    """Monte Carlo of gross revenue retention for a set of renewals.

    Each simulated quarter draws churn, then contraction, per account. Outcomes are treated as independent,
    which understates the tail when risks are correlated (a recession, a competitor launch), so read P10 as
    "a bad quarter", not "the worst case".
    """
    total = float(arr.sum())
    if total <= 0 or len(arr) == 0:
        return {"accounts": 0, "arr_up_for_renewal": 0.0}
    rng = np.random.default_rng(seed)
    losses = np.empty(simulations)
    chunk = max(1, min(simulations, 2_000_000 // max(1, len(arr))))
    done = 0
    while done < simulations:
        k = min(chunk, simulations - done)
        u1 = rng.random((k, len(arr)))
        u2 = rng.random((k, len(arr)))
        churned = u1 < p_churn
        contracted = (~churned) & (u2 < p_contract)
        losses[done : done + k] = (churned * arr).sum(axis=1) + (contracted * arr * depth).sum(axis=1)
        done += k
    grr = 1 - losses / total
    expected_loss = float((arr * (p_churn + (1 - p_churn) * p_contract * depth)).sum())
    return {
        "accounts": int(len(arr)),
        "arr_up_for_renewal": round(total, 2),
        "expected_arr_loss": round(expected_loss, 2),
        "expected_grr": round(1 - expected_loss / total, 4),
        "grr_p10": round(float(np.percentile(grr, 10)), 4),
        "grr_p50": round(float(np.percentile(grr, 50)), 4),
        "grr_p90": round(float(np.percentile(grr, 90)), 4),
        "arr_loss_p90": round(float(np.percentile(losses, 90)), 2),
        "expected_churned_logos": round(float(p_churn.sum()), 1),
        "simulations": simulations,
    }


def plural(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


def fmt_money(x: float) -> str:
    """Short dollar amounts for headlines and reports: $1.03M, $289k, $950."""
    x = float(x)
    if abs(x) >= 1e6:
        return f"${x / 1e6:,.2f}M"
    if abs(x) >= 1e3:
        return f"${x / 1e3:,.0f}k"
    return f"${x:,.0f}"


def _and(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


# Renewals this close need a plan in motion now: the end of the "negotiate" window in the 180/120/90 cadence.
PLAN_NOW_DAYS = 90


# Renewal windows split each tier (watch above all, which can hold half the book) into lists someone can work:
# inside 90 days is negotiation time, 91 to 180 days is engagement time, and anything later is planning.
RENEWAL_WINDOWS: tuple[tuple[str, float], ...] = (
    ("inside 90 days", PLAN_NOW_DAYS),
    ("91 to 180 days", 180),
    ("after 180 days", float("inf")),
)


def renewal_window(days_to_renewal: pd.Series) -> pd.Series:
    """Which renewal window each account falls in; overdue renewals count as inside 90 days."""
    out = pd.Series(RENEWAL_WINDOWS[-1][0], index=days_to_renewal.index, dtype=object)
    for label, upper in reversed(RENEWAL_WINDOWS):
        out[days_to_renewal.astype(float) <= upper] = label
    return out


def tiers_by_window(accounts: pd.DataFrame, tier_order: list[str]) -> list[dict[str, Any]]:
    """Accounts, ARR and expected loss for each tier in each renewal window."""
    rows = []
    for t in tier_order:
        part = accounts[accounts["risk_tier"] == t]
        for label, _ in RENEWAL_WINDOWS:
            w = part[part["renewal_window"] == label]
            rows.append(
                {
                    "tier": t,
                    "window": label,
                    "accounts": int(len(w)),
                    "arr": round(float(w["arr"].sum()), 2),
                    "expected_arr_loss": round(float(w["expected_arr_loss"].sum()), 2),
                }
            )
    return rows


def this_week(accounts: pd.DataFrame, fc: dict[str, Any], *, top_n: int = 3) -> dict[str, Any]:
    """Three lines a leader can read before the forecast call: the forecast, the biggest risks, what needs a plan.

    The scorer can't see which renewals already have a plan, so "needs a plan now" lists every renewal inside
    90 days (overdue included) that sits above the low tier, which is where an unplanned renewal hurts.
    """
    lines: list[str] = []
    if fc.get("accounts"):
        window = f"the next {fc['horizon_days']} days" if fc.get("horizon_days") is not None else "all open renewals"
        n = fc["accounts"]
        lines.append(
            f"Forecast: expected GRR {fc['expected_grr']:.1%} on {n} renewal{'s' if n != 1 else ''} in {window} "
            f"({fc['grr_p10']:.1%} in a bad quarter), about {fmt_money(fc['expected_arr_loss'])} lost."
        )
    else:
        lines.append("Forecast: no renewals inside the forecast window.")
    top = accounts.head(top_n)
    # The top of the priority list, read largest loss first so the amounts in the sentence run in order.
    spoken = top.sort_values("expected_arr_loss", ascending=False, kind="stable")
    names = [
        f"{r.get('account_name') or r['account_id']} ({fmt_money(r['expected_arr_loss'])}"
        + (" expected loss)" if i == 0 else ")")
        for i, (_, r) in enumerate(spoken.iterrows())
    ]
    lines.append(f"Most at risk: {_and(names)}." if names else "Most at risk: no accounts in the book.")
    soon = accounts[(accounts["days_to_renewal"] <= PLAN_NOW_DAYS) & (accounts["risk_tier"] != "low")]
    overdue = int((soon["days_to_renewal"] < 0).sum())
    if len(soon):
        lines.append(
            f"Needs a plan now: {len(soon)} renewal{'s' if len(soon) != 1 else ''} inside {PLAN_NOW_DAYS} days "
            f"sit{'s' if len(soon) == 1 else ''} above the low tier, {fmt_money(soon['arr'].sum())} ARR with "
            f"{fmt_money(soon['expected_arr_loss'].sum())} expected loss"
            + (f", {overdue} already overdue." if overdue else ".")
        )
    else:
        lines.append(f"Needs a plan now: no renewals inside {PLAN_NOW_DAYS} days sit above the low tier.")
    return {
        "lines": lines,
        "top_accounts": [
            {
                "rank": int(r["rank"]),
                "account": r.get("account_name") or r["account_id"],
                "expected_arr_loss": float(r["expected_arr_loss"]),
            }
            for _, r in top.iterrows()
        ],
        "plan_now": {
            "accounts": int(len(soon)),
            "arr": round(float(soon["arr"].sum()), 2),
            "expected_arr_loss": round(float(soon["expected_arr_loss"].sum()), 2),
            "overdue": overdue,
        },
    }


def portfolio_drivers(reasons: pd.Series, arr: pd.Series, config: ScorecardConfig) -> pd.DataFrame:
    """Which signal groups drive risk across the book, weighted by ARR, from each account's reason codes."""
    labels = config.group_labels | {"money": "Account size", "segment": "Segment"}
    rows: dict[tuple[str, str], dict[str, float]] = {}
    for items, a in zip(reasons, arr, strict=True):
        for it in items:
            key = (it["group"], it["label"])
            r = rows.setdefault(key, {"accounts": 0, "arr_weighted_effect": 0.0})
            r["accounts"] += 1
            r["arr_weighted_effect"] += float(it["effect"]) * float(a)
    if not rows:
        return pd.DataFrame(columns=["group", "group_label", "driver", "accounts", "share_of_risk"])
    df = pd.DataFrame(
        [{"group": g, "group_label": labels.get(g, g), "driver": lbl, **v} for (g, lbl), v in rows.items()]
    )
    df["share_of_risk"] = (df["arr_weighted_effect"] / df["arr_weighted_effect"].sum()).round(4)
    return df.sort_values("share_of_risk", ascending=False).drop(columns="arr_weighted_effect").reset_index(drop=True)


def score(
    df: pd.DataFrame,
    config: ScorecardConfig,
    model: RiskModel | None = None,
    *,
    as_of: date | None = None,
    horizon_days: int | None = None,
    quality: DataQualityReport | None = None,
    simulations: int = 5000,
    seed: int = 0,
    playbook: Playbook | None = None,
    previous: pd.DataFrame | None = None,
    previous_as_of: str | None = None,
) -> ScoreResult:
    """Score a canonical book of business (from :func:`renewal_risk.ingest.ingest`).

    ``playbook`` defaults to the built-in one; pass :func:`renewal_risk.playbook.load_playbook` output to use
    a team's own plays. ``previous`` is an earlier run's ``scored_accounts.csv`` (see
    :func:`renewal_risk.changes.load_previous`); with it the summary says what changed since that run.
    """
    if model is not None and model.profile != config.profile:
        raise ValueError(
            f"Model was trained for the '{model.profile}' profile but the book is scored as "
            f"'{config.profile}'. Train a model for this profile or pass --profile {model.profile}."
        )
    as_of = as_of or date.today()
    book = df.copy()
    sc = compute_health(book, config)
    prior = scorecard_prior_probability(sc.health["health_score"])
    gaps = scorecard_gaps(sc.points_lost, config)

    out = pd.DataFrame(index=book.index)
    keep = ["account_id", "account_name", "segment", "csm_owner", "arr", "renewal_date", "days_to_renewal"]
    for c in keep:
        if c in book.columns:
            out[c] = book[c]
    # The raw numbers the data add-ons supplied (open bugs, days since the last meeting...), so the scored file
    # can be filtered and pivoted on them, and the record of which add-on supplied each.
    added = [c for c in add_on_fields(book) if c not in out.columns]
    for c in added:
        out[c] = book[c]
    if SOURCES_COLUMN in book.columns:
        out[SOURCES_COLUMN] = book[SOURCES_COLUMN]
    out = out.join(sc.health)
    out["scorecard_churn_probability"] = prior

    if model is not None:
        preds = model.predict(book, prior)
        out["churn_probability"] = preds["churn_probability"]
        out["model_churn_probability"] = preds["model_churn_probability"]
        out["contraction_probability"] = preds["contraction_probability"]
        depth = model.contraction_depth
        contrib = model.churn.contributions(model.matrix(book))
        drivers, protective = reason_codes(contrib, book, model.features)
        out["risk_source"] = "model + scorecard (stacked)" if model.blend is not None else "model"
        model_metrics = {
            "churn": model.churn.metrics,
            "blend": model.blend.metrics if model.blend else None,
            "contraction": model.contraction.metrics if model.contraction else None,
            "meta": model.meta,
        }
    else:
        out["churn_probability"] = prior
        out["contraction_probability"] = DEFAULT_CONTRACTION_RATE
        depth = DEFAULT_CONTRACTION_DEPTH
        drivers = _scorecard_reasons(book, gaps, config)
        protective = pd.Series([[] for _ in range(len(book))], index=book.index, dtype=object)
        out["risk_source"] = "scorecard prior (no model trained)"
        model_metrics = {}

    p = out["churn_probability"].astype(float)
    pc = out["contraction_probability"].astype(float)
    arr = book["arr"].astype(float)
    out["expected_arr_loss"] = (arr * (p + (1 - p) * pc * depth)).round(0)
    out["renewal_urgency"] = urgency(book["days_to_renewal"], config)
    out["priority_arr"] = (out["expected_arr_loss"] * out["renewal_urgency"]).round(0)

    out["expected_downsell"] = expected_downsell(arr, p, pc, depth).round(0)
    out["risk_tier"], out["tier_reason"] = assign_tiers(
        p,
        book["days_to_renewal"].astype(float),
        config,
        sc.alerts,
        likely_downsell(pc, out["expected_downsell"], config),
        large_expected_loss(out["expected_arr_loss"], book["days_to_renewal"], config),
    )
    out["renewal_window"] = renewal_window(book["days_to_renewal"])
    lead = out["risk_tier"].map(lambda t: config.act_by_days.get(str(t), DEFAULT_ACT_BY_DAYS)).astype(int)
    out["act_by"] = act_by_dates(book, as_of, lead)
    # Watermelon: green on the scorecard, red underneath. Judged on the model's own view (before stacking with
    # the scorecard), because the point is to catch accounts where the two disagree.
    # The bar is the higher of the profile's floor and a multiple of how often green accounts churned in the
    # training history, so "watermelon" means several times the risk the green band normally carries.
    p_view = out["model_churn_probability"].astype(float) if "model_churn_probability" in out.columns else p
    bar = watermelon_bar(config, model)
    out["watermelon"] = (out["health_band"] == "green") & (p_view >= bar)
    # Each alert names the signals it reads, so a brief can skip a driver that only repeats an alert.
    fields = alert_fields(config)
    alerts = sc.alerts.map(lambda items: [{**al, "signals": list(fields.get(al["id"], ()))} for al in items])
    if SOURCES_COLUMN in book.columns:
        # An add-on fed this book, so every reason says where its data came from.
        srcs = book[SOURCES_COLUMN].map(lambda d: d if isinstance(d, dict) else {})
        drivers = pd.Series([annotate(d, m) for d, m in zip(drivers, srcs, strict=True)], index=book.index)
        protective = pd.Series([annotate(d, m) for d, m in zip(protective, srcs, strict=True)], index=book.index)
        gaps = pd.Series([annotate(d, m) for d, m in zip(gaps, srcs, strict=True)], index=book.index)
        alerts = pd.Series(
            [
                [{**al, "source": source_label(al["signals"], m)} for al in items]
                for items, m in zip(alerts, srcs, strict=True)
            ],
            index=book.index,
        )
    out["risk_drivers"] = drivers
    out["protective_factors"] = protective
    out["scorecard_gaps"] = gaps
    out["alerts"] = alerts
    out["alert_count"] = sc.alerts.map(len)

    pb = playbook or default_playbook()
    # An account lifted for its dollars gets the downsell play when most of its expected loss is a smaller
    # renewal, not a lost one, so the play answers the risk that put it there.
    mostly_downsell = out["expected_downsell"] >= 0.5 * out["expected_arr_loss"]
    downsell_play = (out["tier_reason"] == TIER_REASON_DOWNSELL) | (
        (out["tier_reason"] == TIER_REASON_DOLLARS) & mostly_downsell & (out["expected_downsell"] > 0)
    )
    plays = [
        recommend(config.profile, d, a, days, w, tier=t, downsell=bool(ds), playbook=pb)
        for d, a, days, w, t, ds in zip(
            out["risk_drivers"],
            out["alerts"],
            book["days_to_renewal"],
            out["watermelon"],
            out["risk_tier"],
            downsell_play,
            strict=True,
        )
    ]
    for col, key in PLAY_COLUMNS.items():
        out[col] = [pl[key] for pl in plays]
    # The headline reason is the one the play answers, so "why" and "what to do" read as one story.
    out["top_reason"] = [
        _headline(d, a, pid, ds)
        for d, a, pid, ds in zip(
            out["risk_drivers"], out["alerts"], out["play_id"], out["expected_downsell"], strict=True
        )
    ]

    out = out.sort_values(["priority_arr", "expected_arr_loss"], ascending=False).reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))

    window = out if horizon_days is None else out[out["days_to_renewal"] <= horizon_days]
    fc = forecast_grr(
        window["arr"].to_numpy(float),
        window["churn_probability"].to_numpy(float),
        window["contraction_probability"].to_numpy(float),
        depth,
        simulations=simulations,
        seed=seed,
    )
    fc["horizon_days"] = horizon_days

    tiers = out["risk_tier"].value_counts().to_dict()
    summary = {
        "as_of": as_of.isoformat(),
        "profile": config.profile,
        "profile_label": config.label,
        "risk_source": str(out["risk_source"].iloc[0]) if len(out) else "",
        "accounts": int(len(out)),
        "total_arr": round(float(arr.sum()), 2),
        "expected_arr_loss": round(float(out["expected_arr_loss"].sum()), 2),
        "accounts_by_tier": {t: int(tiers.get(t, 0)) for t in [*(x.name for x in config.tiers), "low"]},
        "arr_by_tier": {
            t: round(float(out.loc[out["risk_tier"] == t, "arr"].sum()), 2)
            for t in [*(x.name for x in config.tiers), "low"]
        },
        "tiers_by_window": tiers_by_window(out, [*(x.name for x in config.tiers), "low"]),
        "watermelons": int(out["watermelon"].sum()),
        "lifted_for_downsell": int((out["tier_reason"] == TIER_REASON_DOWNSELL).sum()),
        "lifted_for_dollars": int((out["tier_reason"] == TIER_REASON_DOLLARS).sum()),
        "downsell_modeled": downsell_modeled(model, out["contraction_probability"]),
        "add_on_fields": added,
        "overdue_renewals": int((out["days_to_renewal"] < 0).sum()),
        "low_confidence_scores": int((out["confidence"] == "low").sum()),
        "health_bands": {k: int(v) for k, v in out["health_band"].value_counts().items()},
        "forecast": fc,
        "by_plan_size": by_plan_size(out, config.profile),
        "plays": plays_summary(out, tier_order=[t.name for t in config.tiers]),
        "play_tiers": {t.name: pb.tiers[t.name] for t in config.tiers if t.name in pb.tiers},
        "this_week": this_week(out, fc),
    }
    if previous is not None:
        from .changes import compare

        summary["changes"] = compare(
            out, previous, tier_order=[*(t.name for t in config.tiers), "low"], previous_as_of=previous_as_of
        )
    return ScoreResult(
        accounts=out,
        summary=summary,
        drivers=portfolio_drivers(out["risk_drivers"], out["arr"], config),
        forecast=fc,
        config=config,
        scorecard=sc,
        quality=quality,
        model_metrics=model_metrics,
    )


def alert_fields(config: ScorecardConfig) -> dict[str, tuple[str, ...]]:
    """The signals each alert reads, without the renewal date (which only says when an alert matters)."""
    return {a.id: tuple(f for f, _, _ in a.when if f != "days_to_renewal") for a in config.alerts}


def _headline(
    drivers: list[dict[str, Any]],
    alerts: list[dict[str, str]],
    play_id: str = "",
    downsell: float = 0.0,
) -> str:
    """The account's one-line reason: the signal its play was chosen for, else its strongest signal."""
    kind, _, key = play_id.partition(":")
    if kind == "alert":
        hit = [a for a in alerts if a.get("id") == key]
        if hit:
            return with_source(hit[0]["message"], hit[0])
    if kind == "special" and key == "watermelon":
        return "Green on the scorecard, but the model sees risk the scorecard is missing"
    if kind == "special" and key == "downsell":
        return f"Likely downsell: about {fmt_money(downsell)} of this renewal could shrink even if the account stays"
    if kind == "group":
        for d in drivers:
            if d.get("group") == key:
                return with_source(f"{d['label']}: {d['value']}", d)
    high = [a for a in alerts if a["severity"] == "high"]
    if high:
        return with_source(high[0]["message"], high[0])
    if drivers:
        d = drivers[0]
        return with_source(f"{d['label']}: {d['value']}", d)
    return "No material risk drivers"
