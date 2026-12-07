"""Expansion signal finder: the accounts ready to grow, what each could add, and the play to run.

The scorer answers "who might we lose". This module answers the other half of net retention: who is ready
to buy more, how much, how likely, and what to do about it. It works the way a RevOps lead would build an
expansion pipeline from usage data, and writes down why for every account:

1. **Motions.** Each motion reads its own signals and sizes the ARR it could add: a seat true-up where every
   seat is in use, seat expansion near the entitlement or growing toward it, a larger commit where usage is
   on pace to burn past it, a bigger hours block, coverage for installed units with none, and an edition
   upgrade or new use case where adoption runs deep.
2. **Likelihood.** A base rate per motion (usage that already exists closes more often than a new use case),
   moved by health, an executive sponsor, NPS, growth evidence and whether the renewal is open soon.
3. **Risk gate.** An account the scorer rates critical or high (other than a high tier given only for its size,
   which is gated on its own odds), or with a blocking alert, is not an expansion target: its signals are listed
   under "fix first" with what to fix, and its dollars stay out of the expected pipeline. Watch-tier accounts,
   watermelons and likely downsells stay on the list with a caveat and a lower likelihood.

Expected expansion is potential times likelihood, and targets are ranked by it. Every number is a setting in
``expansion_rules/default.yaml``; docs/expansion.md says which numbers are measured and which are judgment.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import date
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .pipeline import TIER_REASON_DOLLARS, TIER_REASON_DOWNSELL, ScoreResult, fmt_money
from .scorecard import _condition


class ExpansionError(ValueError):
    pass


MOTIONS = ("seat_true_up", "seat_growth", "commit_expansion", "hours_expansion", "coverage_attach", "upgrade")
TARGET, CARE, FIX_FIRST = "target", "care", "fix_first"
STATUS_LABELS = {TARGET: "Target", CARE: "Expand with care", FIX_FIRST: "Fix first"}
STATUS_ORDER = {TARGET: 0, CARE: 0, FIX_FIRST: 1}
UNITS = ("ratio", "pct", "trend", "trend_year", "score10", "number")
OPS = ("<", "<=", ">", ">=", "==", "!=")
NOW = "Now, mid-term"


# --------------------------------------------------------------------------------------------- config


@dataclass(frozen=True)
class Check:
    field: str
    op: str
    value: Any
    label: str
    unit: str = "number"
    motions: tuple[str, ...] = ()


@dataclass(frozen=True)
class Play:
    name: str
    owner: str
    steps: tuple[str, ...]


@dataclass(frozen=True)
class ExpansionConfig:
    labels: dict[str, str]
    base_likelihood: dict[str, float]
    true_up_utilization: float
    growth_min_utilization: float
    growing_utilization: float
    growing_trend_pct: float
    target_utilization: float
    seat_growth_periods: float
    commit_min_projected_pct: float
    commit_recommit_share: float
    commit_growth_periods: float
    hours_min_pacing_pct: float
    hours_recommit_share: float
    coverage_max_pct: float
    coverage_capture_share: float
    upgrade_share_of_arr: float
    upgrade_rules: tuple[tuple[Check, ...], ...]
    evidence: tuple[Check, ...]
    max_likelihood: float
    health_bands: tuple[tuple[float, float], ...]
    sponsor_mult: float
    promoter_mult: float
    growth_mult: float
    window_days: int
    window_mult: float
    fix_tiers: tuple[str, ...]
    fix_min_churn: float
    fix_alerts: dict[str, str]
    size_lift_fix_first: bool
    size_lift_mult: float
    care_tiers: dict[str, float]
    watermelon_mult: float
    care_min_downsell: float
    downsell_mult: float
    care_alerts: dict[str, tuple[float, str]]
    max_share_of_arr: float
    min_potential_arr: float
    min_potential_share: float
    bundle_days: int
    plays: dict[str, Play]
    raw: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)


def _read_yaml(text: str) -> dict[str, Any]:
    data = yaml.safe_load(text) or {}
    if not isinstance(data, dict):
        raise ExpansionError("Expansion rules must be a YAML mapping")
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
        raise ExpansionError(f"Expansion rules: {where}.{key} must be a number") from exc
    if not lo <= v <= hi:
        raise ExpansionError(f"Expansion rules: {where}.{key} must be between {lo:g} and {hi:g}, got {v:g}")
    return v


def _check(it: Any, where: str, *, with_motions: bool = False) -> Check:
    if not isinstance(it, dict) or not {"field", "op", "value", "label"} <= set(it):
        raise ExpansionError(f"Expansion rules: {where} needs field, op, value and label")
    if it["op"] not in OPS:
        raise ExpansionError(f"Expansion rules: {where} has an unknown op {it['op']!r}")
    unit = str(it.get("unit", "number"))
    if unit not in UNITS:
        raise ExpansionError(f"Expansion rules: {where} unit must be one of {', '.join(UNITS)}")
    motions: tuple[str, ...] = ()
    if with_motions:
        motions = tuple(str(m) for m in it.get("motions") or [])
        bad = [m for m in motions if m not in MOTIONS]
        if not motions or bad:
            raise ExpansionError(f"Expansion rules: {where} motions must name some of {', '.join(MOTIONS)}")
    return Check(str(it["field"]), str(it["op"]), it["value"], str(it["label"]), unit, motions)


def _mult(v: Any, where: str) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError) as exc:
        raise ExpansionError(f"Expansion rules: {where} must be a number") from exc
    if not 0 <= x <= 1:
        raise ExpansionError(f"Expansion rules: {where} must be between 0 and 1 (it cuts the likelihood), got {x:g}")
    return x


def parse_expansion_config(data: dict[str, Any]) -> ExpansionConfig:
    m = data.get("motions") or {}
    for name in MOTIONS:
        if not isinstance(m.get(name), dict):
            raise ExpansionError(f"Expansion rules: motions.{name} is missing")
    seats = m.get("seats") or {}
    lk = data.get("likelihood") or {}
    fix = data.get("fix_first") or {}
    care = data.get("care") or {}
    limits = data.get("limits") or {}
    bands = []
    for b in lk.get("health") or []:
        if not isinstance(b, (list, tuple)) or len(b) != 2:
            raise ExpansionError("Expansion rules: likelihood.health entries are [min health score, multiplier]")
        bands.append((float(b[0]), float(b[1])))
    rules = []
    for i, rs in enumerate(m["upgrade"].get("rules") or []):
        if not isinstance(rs, list) or not rs:
            raise ExpansionError(f"Expansion rules: motions.upgrade.rules[{i}] must be a list of checks")
        rules.append(tuple(_check(c, f"motions.upgrade.rules[{i}][{j}]") for j, c in enumerate(rs)))
    care_alerts: dict[str, tuple[float, str]] = {}
    for aid, spec in (care.get("alerts") or {}).items():
        if not isinstance(spec, (list, tuple)) or len(spec) != 2:
            raise ExpansionError(f"Expansion rules: care.alerts.{aid} is [multiplier, why]")
        care_alerts[str(aid)] = (_mult(spec[0], f"care.alerts.{aid}"), str(spec[1]))
    plays = {}
    for name in MOTIONS:
        p = (data.get("plays") or {}).get(name)
        if not isinstance(p, dict) or not p.get("name") or not p.get("steps"):
            raise ExpansionError(f"Expansion rules: plays.{name} needs a name and steps")
        plays[name] = Play(str(p["name"]), str(p.get("owner", "")), tuple(str(s) for s in p["steps"]))
    cfg = ExpansionConfig(
        labels={n: str(m[n].get("label", n.replace("_", " "))) for n in MOTIONS},
        base_likelihood={n: _num(m[n], "likelihood", f"motions.{n}", hi=1) for n in MOTIONS},
        true_up_utilization=_num(m["seat_true_up"], "min_seat_utilization", "motions.seat_true_up", hi=2),
        growth_min_utilization=_num(m["seat_growth"], "min_seat_utilization", "motions.seat_growth", hi=2),
        growing_utilization=_num(m["seat_growth"], "growing_seat_utilization", "motions.seat_growth", hi=2),
        growing_trend_pct=_num(m["seat_growth"], "growing_usage_trend_pct", "motions.seat_growth", hi=500),
        target_utilization=_num(seats, "target_utilization", "motions.seats", lo=0.1, hi=1),
        seat_growth_periods=_num(seats, "growth_periods", "motions.seats", hi=8),
        commit_min_projected_pct=_num(
            m["commit_expansion"], "min_projected_commit_use_pct", "motions.commit_expansion", lo=100, hi=1000
        ),
        commit_recommit_share=_num(m["commit_expansion"], "recommit_share", "motions.commit_expansion", lo=0.1, hi=1),
        commit_growth_periods=_num(m["commit_expansion"], "growth_periods", "motions.commit_expansion", hi=8),
        hours_min_pacing_pct=_num(m["hours_expansion"], "min_hours_pacing_pct", "motions.hours_expansion", lo=100),
        hours_recommit_share=_num(m["hours_expansion"], "recommit_share", "motions.hours_expansion", lo=0.1, hi=1),
        coverage_max_pct=_num(m["coverage_attach"], "max_contract_coverage_pct", "motions.coverage_attach", hi=100),
        coverage_capture_share=_num(m["coverage_attach"], "capture_share", "motions.coverage_attach", hi=1),
        upgrade_share_of_arr=_num(m["upgrade"], "size_share_of_arr", "motions.upgrade", hi=5),
        upgrade_rules=tuple(rules),
        evidence=tuple(
            _check(c, f"evidence[{i}]", with_motions=True) for i, c in enumerate(data.get("evidence") or [])
        ),
        max_likelihood=_num(lk, "max", "likelihood", lo=0.01, hi=1),
        health_bands=tuple(sorted(bands, reverse=True)),
        sponsor_mult=_num(lk, "exec_sponsor", "likelihood", hi=3),
        promoter_mult=_num(lk, "promoter", "likelihood", hi=3),
        growth_mult=_num(lk, "growth_evidence", "likelihood", hi=3),
        window_days=int(_num(lk, "renewal_window_days", "likelihood", hi=730)),
        window_mult=_num(lk, "renewal_window", "likelihood", hi=3),
        fix_tiers=tuple(str(t) for t in fix.get("tiers") or []),
        fix_min_churn=_num(fix, "min_churn_probability", "fix_first", hi=1),
        fix_alerts={str(k): str(v) for k, v in (fix.get("alerts") or {}).items()},
        size_lift_fix_first=bool(fix.get("size_lift", False)),
        size_lift_mult=_mult(care.get("size_lift", 1.0), "care.size_lift"),
        care_tiers={str(k): _mult(v, f"care.tiers.{k}") for k, v in (care.get("tiers") or {}).items()},
        watermelon_mult=_mult(care.get("watermelon", 1.0), "care.watermelon"),
        care_min_downsell=_num(care, "min_downsell_probability", "care", hi=1),
        downsell_mult=_mult(care.get("downsell", 1.0), "care.downsell"),
        care_alerts=care_alerts,
        max_share_of_arr=_num(limits, "max_share_of_arr", "limits", lo=0.01, hi=20),
        min_potential_arr=_num(limits, "min_potential_arr", "limits"),
        min_potential_share=_num(limits, "min_potential_share", "limits", hi=1),
        bundle_days=int(_num(data.get("timing") or {}, "bundle_days", "timing", hi=730)),
        plays=plays,
        raw=data,
    )
    if cfg.growing_utilization > cfg.growth_min_utilization:
        raise ExpansionError(
            "Expansion rules: motions.seat_growth.growing_seat_utilization can't be above min_seat_utilization"
        )
    return cfg


def load_expansion_config(path: str | Path | None = None, *, settings: dict[str, Any] | None = None) -> ExpansionConfig:
    """The built-in expansion rules, then ``settings`` (a settings file's section), then ``path``'s keys."""
    data = _read_yaml(resources.files("renewal_risk").joinpath("expansion_rules/default.yaml").read_text())
    if settings:
        data = _merge(data, settings)
    if path is not None:
        data = _merge(data, _read_yaml(Path(path).read_text()))
    return parse_expansion_config(data)


# ------------------------------------------------------------------------------------------- helpers


def _missing(v: Any) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NaT


def _f(rec: pd.Series, name: str) -> float | None:
    v: Any = rec.get(name)
    if _missing(v):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _show(v: Any, unit: str) -> str:
    x = float(v)
    return {
        "ratio": f"{x:.0%}",
        "pct": f"{x:.0f}%",
        "trend": f"{x:+.0f}% vs 90 days ago",
        "trend_year": f"{x:+.0f}% vs a year ago",
        "score10": f"{x:.0f}/10",
    }.get(unit, f"{x:,.0f}" if abs(x) >= 10 or x.is_integer() else f"{x:,.1f}")


def _lc(label: str) -> str:
    return label if label[:2].isupper() else label[:1].lower() + label[1:]


def _holds(rec: pd.Series, c: Check) -> bool:
    if c.field not in rec.index or _missing(rec[c.field]):
        return False
    return bool(_condition(pd.Series([rec[c.field]]), c.op, c.value).iloc[0])


def _date(v: Any) -> str:
    if _missing(v):
        return ""
    d = pd.Timestamp(v)
    return f"{d:%b} {d.day}, {d.year}"


def _quarter(v: Any) -> str:
    """Calendar quarter, written the way the renewal forecast writes it (Q1 2027)."""
    d = pd.Timestamp(v)
    return f"Q{(d.month - 1) // 3 + 1} {d.year}"


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


# ------------------------------------------------------------------------------------------- motions


def _opp(motion: str, potential: float, signals: list[str], sizing: str, fields: set[str]) -> dict[str, Any]:
    return {"motion": motion, "potential": float(potential), "signals": signals, "sizing": sizing, "fields": fields}


def _seat_motion(rec: pd.Series, cfg: ExpansionConfig) -> list[dict[str, Any]] | None:
    """Seat motions. Seats already in use beyond the entitlement are a true-up: the usage exists, so it is the
    likeliest motion to close. Headroom on top of that (enough seats that target_utilization of them are in use
    after the growth periods) is a seat expansion, with its lower likelihood, so the true-up's odds are never
    applied to seats nobody uses yet."""
    util, seats, users = _f(rec, "seat_utilization"), _f(rec, "licensed_seats"), _f(rec, "active_users")
    if util is None or not seats or users is None:
        return None
    trend = _f(rec, "usage_trend_pct")
    past_entitlement = util >= cfg.true_up_utilization
    if not past_entitlement and not (
        util >= cfg.growth_min_utilization
        or (util >= cfg.growing_utilization and trend is not None and trend >= cfg.growing_trend_pct)
    ):
        return None
    arr = float(rec["arr"])
    commit = _f(rec, "committed_spend") or 0.0
    seat_revenue = arr - commit if 0 < commit < arr else arr if commit == 0 else 0.0
    if seat_revenue <= 0:
        return None  # a pure consumption contract: seats aren't what it sells
    licensed = int(round(seats))
    per_seat = seat_revenue / seats
    growth = (1 + max(trend or 0.0, 0.0) / 100) ** cfg.seat_growth_periods
    target = math.ceil(users * growth / cfg.target_utilization - 1e-9)
    over = max(int(math.ceil(users - 1e-9)) - licensed, 0) if past_entitlement else 0
    headroom = max(target - licensed - over, 0)
    signals = [f"{users:,.0f} of {seats:,.0f} seats in use ({util:.0%})"]
    fields = {"seat_utilization", "licensed_seats", "active_users"}
    if trend is not None and trend > 0:
        signals.append(f"active users {_show(trend, 'trend')}")
        fields.add("usage_trend_pct")
    out = []
    if over > 0:
        sizing = (
            f"{_plural(over, 'seat')} already in use beyond the {licensed:,} licensed, at {fmt_money(per_seat)} a seat"
        )
        out.append(_opp("seat_true_up", over * per_seat, list(signals), sizing, set(fields)))
    if headroom > 0:
        grow_text = (
            f" after {cfg.seat_growth_periods:g} more quarter{'s' if cfg.seat_growth_periods != 1 else ''} at the "
            "current growth"
            if growth > 1
            else ""
        )
        on_top = " on top of the true-up" if over > 0 else ""
        sizing = (
            f"{_plural(headroom, 'seat')}{on_top} at {fmt_money(per_seat)} a seat, so "
            f"{cfg.target_utilization:.0%} of seats are in use{grow_text}"
        )
        out.append(_opp("seat_growth", headroom * per_seat, list(signals), sizing, set(fields)))
    return out or None


def _commit_motion(rec: pd.Series, cfg: ExpansionConfig) -> dict[str, Any] | None:
    proj, commit = _f(rec, "projected_commit_use_pct"), _f(rec, "committed_spend")
    if proj is None or not commit or proj < cfg.commit_min_projected_pct:
        return None
    rr = _f(rec, "run_rate_vs_commit_pct") or proj
    trend = max(_f(rec, "consumption_trend_pct") or 0.0, 0.0)
    annual = commit * rr / 100 * (1 + trend / 100) ** cfg.commit_growth_periods
    new = cfg.commit_recommit_share * annual
    if new <= commit:
        return None
    signals = [f"on pace to use {proj:.0f}% of the {fmt_money(commit)} commit by term end"]
    sizing = (
        f"a {fmt_money(new)} commit, {cfg.commit_recommit_share:.0%} of the projected annual run rate "
        f"({fmt_money(annual)})"
    )
    return _opp("commit_expansion", new - commit, signals, sizing, {"projected_commit_use_pct", "committed_spend"})


def _hours_motion(rec: pd.Series, cfg: ExpansionConfig) -> dict[str, Any] | None:
    pacing = _f(rec, "hours_pacing_pct")
    if pacing is None or pacing < cfg.hours_min_pacing_pct:
        return None
    arr = float(rec["arr"])
    new = arr * pacing / 100 * cfg.hours_recommit_share
    if new <= arr:
        return None
    hours = _f(rec, "contracted_hours")
    of = f" of the {hours:,.0f}-hour block" if hours else ""
    signals = [f"hours burning at {pacing:.0f}% of plan{of}"]
    sizing = f"a block worth {fmt_money(new)}, {cfg.hours_recommit_share:.0%} of the current pace for a full term"
    return _opp("hours_expansion", new - arr, signals, sizing, {"hours_pacing_pct"})


def _coverage_motion(rec: pd.Series, cfg: ExpansionConfig) -> dict[str, Any] | None:
    cov, installed, under = (_f(rec, k) for k in ("contract_coverage_pct", "installed_units", "units_under_contract"))
    if cov is None or not installed or not under or cov >= cfg.coverage_max_pct:
        return None
    uncovered = installed - under
    if uncovered <= 0:
        return None
    per_unit = float(rec["arr"]) / under
    units = math.floor(uncovered * cfg.coverage_capture_share)
    if units <= 0:
        return None
    signals = [f"{uncovered:,.0f} of {installed:,.0f} installed units have no support contract ({cov:.0f}% covered)"]
    sizing = (
        f"coverage for {units:,} units ({cfg.coverage_capture_share:.0%} of the gap) at {fmt_money(per_unit)} a unit"
    )
    return _opp("coverage_attach", units * per_unit, signals, sizing, {"contract_coverage_pct", "installed_units"})


def _upgrade_motion(rec: pd.Series, cfg: ExpansionConfig) -> dict[str, Any] | None:
    for rs in cfg.upgrade_rules:
        if all(_holds(rec, c) for c in rs):
            signals = [f"{_lc(c.label)} {_show(rec[c.field], c.unit)}" for c in rs]
            sizing = f"{cfg.upgrade_share_of_arr:.0%} of current ARR, the default edition step"
            return _opp("upgrade", float(rec["arr"]) * cfg.upgrade_share_of_arr, signals, sizing, {c.field for c in rs})
    return None


MOTION_FINDERS = (_seat_motion, _commit_motion, _hours_motion, _coverage_motion, _upgrade_motion)


def _likelihood(rec: pd.Series, opp: dict[str, Any], cfg: ExpansionConfig) -> tuple[float, list[str]]:
    """The motion's base rate, moved by what the account shows. Returns the likelihood and what moved it."""
    p = cfg.base_likelihood[opp["motion"]]
    moved: list[str] = []
    hs = _f(rec, "health_score")
    if hs is not None:
        for floor, mult in cfg.health_bands:
            if hs >= floor:
                if mult != 1:
                    moved.append(f"health score {hs:.0f}")
                p *= mult
                break
    if bool(rec.get("exec_sponsor")) and not _missing(rec.get("exec_sponsor")):
        p *= cfg.sponsor_mult
        moved.append("executive sponsor")
    nps = _f(rec, "nps")
    if nps is not None and nps >= 9:
        p *= cfg.promoter_mult
        moved.append(f"NPS {nps:.0f}")
    if opp.get("evidence_fired"):
        p *= cfg.growth_mult
    days = _f(rec, "days_to_renewal")
    if days is not None and 0 <= days <= cfg.window_days:
        p *= cfg.window_mult
        moved.append(f"renewal in {days:.0f} days")
    return min(p, cfg.max_likelihood), moved


def _gate(rec: pd.Series, cfg: ExpansionConfig) -> tuple[str, float, list[str]]:
    """Target, expand with care (with the likelihood cut and caveats) or fix first (with what to fix)."""
    tier = str(rec.get("risk_tier", ""))
    churn = _f(rec, "churn_probability")
    odds = f"{churn:.0%} churn odds" if churn is not None else "churn odds unknown"
    reason = str(rec.get("tier_reason") or "").strip()
    if reason and reason not in ("nan", "churn odds"):
        odds = f"{reason}, {odds}"
    fix: list[str] = []
    # A tier the scorer lifted only because the account is one of the book's biggest dollar exposures says how
    # much is at stake, not how likely it is to leave. Unless the rules say otherwise, such an account is gated
    # on its own odds and expanded with care, so the largest healthy accounts aren't all held back.
    size_only = reason == TIER_REASON_DOLLARS and not cfg.size_lift_fix_first
    if tier in cfg.fix_tiers and not size_only:
        if reason == TIER_REASON_DOWNSELL or (reason == TIER_REASON_DOLLARS and _mostly_downsell(rec)):
            act = "the scorer expects this renewal to shrink; protect its size before proposing more."
        else:
            act = "save the renewal before proposing more."
        fix.append(f"Risk tier is {tier} ({odds}): {act}")
    elif churn is not None and churn >= cfg.fix_min_churn:
        fix.append(f"{churn:.0%} churn odds: save the renewal before proposing more.")
    alerts = [str(a.get("id")) for a in rec.get("alerts") or []]
    for aid in alerts:
        if aid in cfg.fix_alerts:
            fix.append(cfg.fix_alerts[aid])
    if fix:
        return FIX_FIRST, 0.0, fix
    mult, care = 1.0, []
    if tier in cfg.fix_tiers and size_only:
        mult *= cfg.size_lift_mult
        what = (
            "most of its expected loss is a smaller renewal, so protect its size"
            if _mostly_downsell(rec)
            else "secure the renewal terms"
        )
        care.append(
            f"Risk tier is {tier} for its size, not its odds ({odds}): one of the book's largest dollar exposures; "
            f"{what} before or alongside the proposal."
        )
    if tier in cfg.care_tiers and cfg.care_tiers[tier] < 1:
        mult *= cfg.care_tiers[tier]
        care.append(f"Risk tier is {tier} ({odds}): confirm the renewal is safe as you propose.")
    if bool(rec.get("watermelon")) and cfg.watermelon_mult < 1:
        mult *= cfg.watermelon_mult
        care.append("Green on the scorecard but red underneath (watermelon): validate the usage story first.")
    pc = _f(rec, "contraction_probability")
    if pc is not None and pc >= cfg.care_min_downsell and cfg.downsell_mult < 1:
        mult *= cfg.downsell_mult
        care.append(f"{pc:.0%} downsell odds: lead with value and size the proposal conservatively.")
    for aid in alerts:
        if aid in cfg.care_alerts:
            mult *= cfg.care_alerts[aid][0]
            care.append(cfg.care_alerts[aid][1])
    return (CARE if care else TARGET), mult, care


def _mostly_downsell(rec: pd.Series) -> bool:
    """Whether most of the scorer's expected loss on the account is a smaller renewal rather than a lost one."""
    down, loss = _f(rec, "expected_downsell"), _f(rec, "expected_arr_loss")
    return bool(down and loss and down >= 0.5 * loss)


def _timing(rec: pd.Series, motion: str, cfg: ExpansionConfig) -> tuple[str, str]:
    """When to run it, and the bucket it lands in for the rollup."""
    days, renew = _f(rec, "days_to_renewal"), rec.get("renewal_date")
    when = _date(renew)
    if days is None or _missing(renew):
        return "Now.", NOW
    if days < 0:
        return f"The renewal date ({when}) has passed: close the renewal first, then quote the expansion.", NOW
    if motion == "seat_true_up":
        if days <= cfg.bundle_days:
            return (
                f"Quote the added seats with the renewal on {when}, {days:.0f} days out.",
                f"Renewal {_quarter(renew)}",
            )
        return f"Now: the seats are already in use. Co-term them to the {when} renewal.", NOW
    if days <= cfg.bundle_days:
        return (
            f"Quote it with the renewal on {when}, {days:.0f} days out: one paper process, one budget conversation.",
            f"Renewal {_quarter(renew)}",
        )
    return (
        f"Mid-term add-on now, co-termed to the {when} renewal ({days:.0f} days out).",
        NOW,
    )


def _evidence(rec: pd.Series, opp: dict[str, Any], cfg: ExpansionConfig) -> None:
    for c in cfg.evidence:
        if opp["motion"] in c.motions and c.field not in opp["fields"] and _holds(rec, c):
            opp["signals"].append(f"{_lc(c.label)} {_show(rec[c.field], c.unit)}")
            opp["fields"].add(c.field)
            opp["evidence_fired"] = True


def find_account(rec: pd.Series, cfg: ExpansionConfig) -> dict[str, Any] | None:
    """Every expansion motion one account qualifies for, sized, weighted and gated. None if it has none."""
    arr = float(rec["arr"]) if not _missing(rec.get("arr")) else 0.0
    if arr <= 0:
        return None
    opps = []
    found = []
    for finder in MOTION_FINDERS:
        o = finder(rec, cfg)
        found += o if isinstance(o, list) else [] if o is None else [o]
    for o in found:
        if o["potential"] < cfg.min_potential_arr or o["potential"] < cfg.min_potential_share * arr:
            continue
        _evidence(rec, o, cfg)
        o["likelihood"], o["moved_by"] = _likelihood(rec, o, cfg)
        opps.append(o)
    if not opps:
        return None
    total = sum(o["potential"] for o in opps)
    scale = min(1.0, cfg.max_share_of_arr * arr / total)
    status, mult, caveats = _gate(rec, cfg)
    for o in opps:
        o["potential"] = round(o["potential"] * scale, 0)
        o["likelihood"] = round(o["likelihood"] * (mult if status == CARE else 1.0), 3)
        o["expected"] = round(o["potential"] * o["likelihood"], 0)
    for o in opps:
        o.pop("fields", None)
        o.pop("evidence_fired", None)
    opps.sort(key=lambda o: -o["expected"])
    primary = opps[0]
    timing, bucket = _timing(rec, primary["motion"], cfg)
    potential = float(sum(o["potential"] for o in opps))
    expected = float(sum(o["expected"] for o in opps))
    return {
        "status": status,
        "primary_motion": primary["motion"],
        "opportunities": opps,
        "potential_arr": potential,
        "likelihood": round(expected / potential, 3) if potential else 0.0,
        "expected_arr": 0.0 if status == FIX_FIRST else expected,
        "held_back_arr": expected if status == FIX_FIRST else 0.0,
        "capped": scale < 1,
        "caveats": caveats,
        "timing": timing,
        "when": bucket,
    }


# ------------------------------------------------------------------------------------------- planning


@dataclass
class ExpansionPlan:
    accounts: pd.DataFrame  # one row per account with a signal: targets by expected expansion, then fix first
    summary: dict[str, Any]
    config: ExpansionConfig


def _frame(result: ScoreResult, book: pd.DataFrame) -> pd.DataFrame:
    """The scored accounts with every book column they don't already carry, in the scorer's priority order."""
    acc = result.accounts
    extra = [c for c in book.columns if c not in acc.columns]
    b = book[["account_id", *extra]].drop_duplicates("account_id")
    return acc.merge(b, on="account_id", how="left")


def _why(r: dict[str, Any], cfg: ExpansionConfig) -> str:
    o = r["opportunities"][0]
    text = (
        f"{cfg.labels[o['motion']]}: {', '.join(o['signals'])}. Sized at {o['sizing']}: "
        f"{fmt_money(o['potential'])} potential, {o['likelihood']:.0%} likely"
    )
    if o["moved_by"]:
        text += f" ({', '.join(o['moved_by'])})"
    text += "."
    for other in r["opportunities"][1:]:
        text += (
            f" Also {_lc(cfg.labels[other['motion']])}: {', '.join(other['signals'])}, "
            f"{fmt_money(other['potential'])} potential, {other['likelihood']:.0%} likely."
        )
    if r["capped"]:
        text += f" Total potential capped at {cfg.max_share_of_arr:.0%} of current ARR."
    if len(r["opportunities"]) > 1:
        expected = sum(o["expected"] for o in r["opportunities"])
        text += (
            f" Together: {fmt_money(r['potential_arr'])} potential, {r['likelihood']:.0%} likely, "
            f"{fmt_money(expected)} expected."
        )
    return text


def find_expansion(
    result: ScoreResult,
    book: pd.DataFrame,
    config: ExpansionConfig | None = None,
) -> ExpansionPlan:
    """Every account in a scored book that shows an expansion signal, with what it could add and the play.

    ``book`` is the canonical book the result was scored on (after any data add-ons), so the finder reads the
    raw usage fields the scorer doesn't keep.
    """
    cfg = config or load_expansion_config()
    df = _frame(result, book)
    rows = []
    for _, rec in df.iterrows():
        found = find_account(rec, cfg)
        if found is None:
            continue
        play = cfg.plays[found["primary_motion"]]
        rows.append(
            {
                "risk_rank": rec.get("rank"),
                "account_id": rec["account_id"],
                "account_name": rec.get("account_name", rec["account_id"]),
                "segment": rec.get("segment"),
                "csm_owner": rec.get("csm_owner"),
                "risk_tier": rec.get("risk_tier"),
                "churn_probability": rec.get("churn_probability"),
                "health_score": rec.get("health_score"),
                "arr": float(rec["arr"]),
                "renewal_date": rec.get("renewal_date"),
                "days_to_renewal": rec.get("days_to_renewal"),
                **found,
                "motion_label": cfg.labels[found["primary_motion"]],
                "motions": [cfg.labels[o["motion"]] for o in found["opportunities"]],
                "signals": list(found["opportunities"][0]["signals"]),
                "play": play.name,
                "play_owner": play.owner,
                "play_steps": list(play.steps),
                "why": _why(found, cfg),
            }
        )
    cols = [
        "risk_rank",
        "account_id",
        "account_name",
        "segment",
        "csm_owner",
        "risk_tier",
        "churn_probability",
        "health_score",
        "arr",
        "renewal_date",
        "days_to_renewal",
        "status",
        "primary_motion",
        "opportunities",
        "potential_arr",
        "likelihood",
        "expected_arr",
        "held_back_arr",
        "capped",
        "caveats",
        "timing",
        "when",
        "motion_label",
        "motions",
        "signals",
        "play",
        "play_owner",
        "play_steps",
        "why",
    ]
    out = pd.DataFrame(rows, columns=cols)
    if len(out):
        out["_order"] = out["status"].map(STATUS_ORDER)
        # Targets by expected expansion; fix-first accounts by the potential waiting behind the save.
        out["_value"] = out["expected_arr"].where(out["status"] != FIX_FIRST, out["potential_arr"])
        out = out.sort_values(["_order", "_value", "arr"], ascending=[True, False, False]).drop(
            columns=["_order", "_value"]
        )
    out = out.reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    out["status_label"] = out["status"].map(STATUS_LABELS)
    return ExpansionPlan(accounts=out, summary=_summary(out, cfg, result), config=cfg)


def _summary(out: pd.DataFrame, cfg: ExpansionConfig, result: ScoreResult) -> dict[str, Any]:
    live = out[out["status"] != FIX_FIRST]
    fix = out[out["status"] == FIX_FIRST]
    by_status = {
        st: {
            "label": STATUS_LABELS[st],
            "accounts": int((out["status"] == st).sum()),
            "arr": round(float(out.loc[out["status"] == st, "arr"].sum()), 2),
            "potential_arr": round(float(out.loc[out["status"] == st, "potential_arr"].sum()), 2),
            "expected_arr": round(float(out.loc[out["status"] == st, "expected_arr"].sum()), 2),
        }
        for st in (TARGET, CARE, FIX_FIRST)
    }
    motions: dict[str, dict[str, Any]] = {
        m: {"label": cfg.labels[m], "accounts": 0, "potential_arr": 0.0, "expected_arr": 0.0, "fix_first_accounts": 0}
        for m in MOTIONS
    }
    for _, r in out.iterrows():
        for o in r["opportunities"]:
            slot = motions[o["motion"]]
            if r["status"] == FIX_FIRST:
                slot["fix_first_accounts"] += 1
                continue
            slot["accounts"] += 1
            slot["potential_arr"] = round(slot["potential_arr"] + o["potential"], 2)
            slot["expected_arr"] = round(slot["expected_arr"] + o["expected"], 2)
    motions = {k: v for k, v in motions.items() if v["accounts"] or v["fix_first_accounts"]}
    when = (
        live.groupby("when")["expected_arr"].agg(["count", "sum"]).reset_index()
        if len(live)
        else pd.DataFrame(columns=["when", "count", "sum"])
    )
    when_rows = sorted(
        ({"when": str(w), "accounts": int(c), "expected_arr": round(float(s), 2)} for w, c, s in when.to_numpy()),
        key=lambda x: (x["when"] != NOW, str(x["when"])[-4:], str(x["when"])),  # "Renewal Q1 2027": year first
    )
    owners = []
    if "csm_owner" in live and live["csm_owner"].notna().any():
        g = live.groupby("csm_owner").agg(accounts=("account_id", "size"), expected_arr=("expected_arr", "sum"))
        for name, v in g.sort_values("expected_arr", ascending=False).iterrows():
            owners.append(
                {"owner": str(name), "accounts": int(v["accounts"]), "expected_arr": round(float(v["expected_arr"]), 2)}
            )
    fix_reasons: dict[str, int] = {}
    for _, r in fix.iterrows():
        first = str(r["caveats"][0]) if r["caveats"] else "other"
        key = (
            f"risk tier {r['risk_tier']}"
            if first.startswith("Risk tier")
            else "churn odds"
            if "churn odds" in first
            else first.split(";")[0].rstrip(".")
        )
        fix_reasons[key] = fix_reasons.get(key, 0) + 1
    total_arr = float(result.summary.get("total_arr") or out["arr"].sum())
    loss = float(result.summary.get("expected_arr_loss") or 0.0)
    expected = float(live["expected_arr"].sum())
    # Expansion only lands on an account that renews, so NRR weights each account's expected expansion by its
    # odds of renewing, the same way the renewal forecast does. Price increases aren't in this NRR.
    stays = 1 - pd.to_numeric(live["churn_probability"], errors="coerce").fillna(0.0).clip(0, 1)
    landing = float((live["expected_arr"] * stays).sum())
    nrr = {
        "book_arr": round(total_arr, 2),
        "expected_arr_loss": round(loss, 2),
        "expected_expansion": round(landing, 2),
        "expected_grr": round(1 - loss / total_arr, 4) if total_arr else None,
        "expected_nrr": round((total_arr - loss + landing) / total_arr, 4) if total_arr else None,
    }
    return {
        "as_of": result.summary.get("as_of"),
        "profile": result.summary.get("profile"),
        "profile_label": result.summary.get("profile_label"),
        "risk_source": result.summary.get("risk_source"),
        "accounts_in_book": int(len(result.accounts)),
        "accounts_with_signals": int(len(out)),
        "potential_arr": round(float(live["potential_arr"].sum()), 2),
        "expected_arr": round(expected, 2),
        "held_back_potential_arr": round(float(fix["potential_arr"].sum()), 2),
        "held_back_expected_arr": round(float(fix["held_back_arr"].sum()), 2),
        "by_status": by_status,
        "by_motion": motions,
        "by_when": when_rows,
        "by_owner": owners,
        "fix_first_reasons": dict(sorted(fix_reasons.items(), key=lambda kv: -kv[1])),
        "nrr": nrr,
        "capped_accounts": int(out["capped"].sum()) if len(out) else 0,
    }


# ----------------------------------------------------------------------------------------------- output

CSV_COLUMNS = (
    "rank",
    "account_id",
    "account_name",
    "segment",
    "csm_owner",
    "status_label",
    "risk_tier",
    "risk_rank",
    "churn_probability",
    "health_score",
    "arr",
    "renewal_date",
    "days_to_renewal",
    "motion_label",
    "motions",
    "potential_arr",
    "likelihood",
    "expected_arr",
    "held_back_arr",
    "when",
    "timing",
    "play",
    "play_owner",
    "play_steps",
    "caveats",
    "why",
)


def plan_table(plan: ExpansionPlan) -> pd.DataFrame:
    """The per-account plan as a flat table (lists joined), for CSV and the app."""
    t = plan.accounts[[c for c in CSV_COLUMNS if c in plan.accounts.columns]].copy()
    t["motions"] = t["motions"].map(lambda m: "; ".join(m))
    t["play_steps"] = t["play_steps"].map(lambda s: " ".join(f"{i}. {x}" for i, x in enumerate(s, 1)))
    t["caveats"] = t["caveats"].map(lambda c: " ".join(c))
    return t.rename(columns={"status_label": "status", "motion_label": "motion"})


def _md_cell(x: Any) -> str:
    return str(x).replace("|", "/").replace("\n", " ")


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def expansion_markdown(plan: ExpansionPlan, *, top: int = 15) -> str:
    s, a, cfg = plan.summary, plan.accounts, plan.config
    bs, nrr = s["by_status"], s["nrr"]
    live_n = bs[TARGET]["accounts"] + bs[CARE]["accounts"]
    lines = [
        "# Expansion signals",
        "",
        f"{s.get('profile_label', '')}, as of {s.get('as_of', '')}. Risk from: {s.get('risk_source', '')}.",
        "",
        "## Summary",
        "",
        f"- **{fmt_money(s['expected_arr'])} expected expansion** ({fmt_money(s['potential_arr'])} potential) "
        f"across {_plural(live_n, 'account')}, out of {s['accounts_in_book']} in the book.",
        f"- **Targets:** {bs[TARGET]['accounts']} accounts, {fmt_money(bs[TARGET]['expected_arr'])} expected. "
        f"**Expand with care:** {bs[CARE]['accounts']} accounts, {fmt_money(bs[CARE]['expected_arr'])} expected, "
        "each with a caveat and a lower likelihood.",
        f"- **Fix first:** {bs[FIX_FIRST]['accounts']} accounts show expansion signals but are at risk of not "
        f"renewing; their {fmt_money(s['held_back_potential_arr'])} potential is kept out of the pipeline.",
    ]
    if nrr["expected_nrr"] is not None:
        lines.append(
            f"- **Net retention:** expected GRR {_pct(nrr['expected_grr'])} on this book; with the expected "
            f"expansion on accounts that renew ({fmt_money(nrr['expected_expansion'])}), NRR "
            f"{_pct(nrr['expected_nrr'])}, before price increases. Both are probability-weighted values for the "
            "whole book, not a forecast for one period; `renewal-risk forecast --with-expansion` puts this "
            "expansion and the price increases into the quarterly forecast."
        )
    if s["by_motion"]:
        lines += ["", "## By motion", ""]
        lines.append("| Motion | Accounts | Potential | Expected | Fix-first accounts |")
        lines.append("|---|---:|---:|---:|---:|")
        for v in sorted(s["by_motion"].values(), key=lambda x: -x["expected_arr"]):
            lines.append(
                f"| {v['label']} | {v['accounts']} | {fmt_money(v['potential_arr'])} | "
                f"{fmt_money(v['expected_arr'])} | {v['fix_first_accounts']} |"
            )
    if s["by_when"]:
        lines += ["", "## When it lands", ""]
        lines.append("| When | Accounts | Expected |")
        lines.append("|---|---:|---:|")
        for w in s["by_when"]:
            lines.append(f"| {w['when']} | {w['accounts']} | {fmt_money(w['expected_arr'])} |")
    if s["by_owner"]:
        owners = s["by_owner"][:10]
        lines += ["", f"## By CSM (top {len(owners)})", ""]
        lines.append("| CSM | Accounts | Expected |")
        lines.append("|---|---:|---:|")
        for o in owners:
            lines.append(f"| {_md_cell(o['owner'])} | {o['accounts']} | {fmt_money(o['expected_arr'])} |")
    live = a[a["status"] != FIX_FIRST].head(top)
    if len(live):
        lines += ["", f"## Top {len(live)} expansion targets", ""]
        lines.append("| # | Account | Status | Motion | ARR | Potential | Likely | Expected |")
        lines.append("|---:|---|---|---|---:|---:|---:|---:|")
        for _, r in live.iterrows():
            lines.append(
                f"| {r['rank']} | {_md_cell(r['account_name'])} | {r['status_label']} | {r['motion_label']} | "
                f"{fmt_money(r['arr'])} | {fmt_money(r['potential_arr'])} | {r['likelihood']:.0%} | "
                f"{fmt_money(r['expected_arr'])} |"
            )
        lines += ["", "### Why, and the play", ""]
        for _, r in live.iterrows():
            lines.append(f"**{_md_cell(r['account_name'])}** ({r['account_id']}, {r['risk_tier']} risk): {r['why']}")
            lines.append("")
            lines.append(f"- Play: {r['play']} ({r['play_owner']}). {r['timing']}")
            for i, step in enumerate(r["play_steps"], 1):
                lines.append(f"  {i}. {step}")
            for c in r["caveats"]:
                lines.append(f"- Caveat: {c}")
            lines.append("")
    fix = a[a["status"] == FIX_FIRST].head(top)
    if len(fix):
        lines += [f"## Fix first (top {len(fix)} of {bs[FIX_FIRST]['accounts']} by potential)", ""]
        lines.append(
            "These accounts show expansion signals, but the scorer says the renewal itself is at risk. Don't "
            "propose an expansion until the save play has worked."
        )
        lines.append("")
        for _, r in fix.iterrows():
            o = r["opportunities"][0]
            lines.append(
                f"- **{_md_cell(r['account_name'])}** ({fmt_money(r['arr'])}, {r['risk_tier']}): "
                f"{_lc(cfg.labels[o['motion']])}, {fmt_money(r['potential_arr'])} potential "
                f"({', '.join(o['signals'])}). {' '.join(r['caveats'])}"
            )
        lines.append("")
    lines += [
        "## Rules used",
        "",
        f"Seat true-up for seats in use past the entitlement (at {cfg.true_up_utilization:.0%}+ of seats in use); "
        f"seat expansion at "
        f"{cfg.growth_min_utilization:.0%}, or {cfg.growing_utilization:.0%} with active users up "
        f"{cfg.growing_trend_pct:g}%+, sized so {cfg.target_utilization:.0%} of seats are in use. Commit expansion "
        f"when on pace for {cfg.commit_min_projected_pct:g}%+ of the commit, re-committed at "
        f"{cfg.commit_recommit_share:.0%} of the run rate. Hours at {cfg.hours_min_pacing_pct:g}%+ of plan. Coverage "
        f"below {cfg.coverage_max_pct:g}%, {cfg.coverage_capture_share:.0%} of the gap captured. Upgrade sized at "
        f"{cfg.upgrade_share_of_arr:.0%} of ARR. Base likelihoods: "
        + ", ".join(f"{_lc(cfg.labels[m])} {cfg.base_likelihood[m]:.0%}" for m in MOTIONS)
        + f". Fix first: tiers {', '.join(cfg.fix_tiers) or 'none'}"
        + ("" if cfg.size_lift_fix_first else " (a tier given only for the account's size is gated on its odds)")
        + f", churn odds {cfg.fix_min_churn:.0%}+, or a blocking alert. Expected NRR weights expansion by the odds "
        "the account renews. See docs/expansion.md for what each default is based on.",
        "",
    ]
    return "\n".join(lines)


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, (pd.Timestamp, date)):
        return obj.isoformat()
    return obj


def write_expansion(plan: ExpansionPlan, out_dir: str | Path, *, top: int = 15) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "csv": out / "expansion_plan.csv",
        "markdown": out / "expansion_plan.md",
        "summary": out / "expansion_summary.json",
    }
    table = plan_table(plan)
    if len(table):
        table["renewal_date"] = pd.to_datetime(table["renewal_date"]).dt.date
    table.to_csv(paths["csv"], index=False)
    paths["markdown"].write_text(expansion_markdown(plan, top=top))
    paths["summary"].write_text(json.dumps(_jsonable(plan.summary), indent=2))
    return paths
