"""Renewal price uplift planner: a recommended price increase for every renewal, with the reasoning behind it.

Renewals leaders set price increases account by account, usually from a spreadsheet and a blanket number.
The planner does it the way a careful pricing desk would, and writes down why:

1. **Build up** the increase from parts a buyer recognizes: an inflation index base (CPI-U by default),
   a value premium where the customer is visibly getting more, a step-down of a deep signing discount,
   and a partial catch-up where the price hasn't moved in a long time.
2. **Guard** it with what the scorer knows: a contractual price lock, the risk tier, alerts such as a
   competitor in the deal or a late invoice, weak usage, and the odds of a downsell. A guard can only
   lower the action, from a full raise to the index alone, or to holding the price flat.
3. **Limit** it by the contract's renewal cap (fixed, CPI, lesser of CPI or X%, CPI plus X%), an overall
   ceiling, and, when a trained model reads the renewal uplift, a check that the increase still adds
   expected ARR after the churn and downsell risk it brings.

Every number is a setting in ``uplift_rules/default.yaml``. docs/uplift.md lists the published practice
behind each default and says which numbers are benchmarks and which are design choices.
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

from .model import RiskModel
from .pipeline import TIER_REASON_DOLLARS, ScoreResult, fmt_money
from .scorecard import _condition, compute_health, scorecard_prior_probability


class UpliftError(ValueError):
    pass


# Actions from strictest to most permissive. A guard can only move an account toward the start of this list.
HOLD, INDEX_ONLY, FULL = "hold", "index_only", "full"
ACTIONS = (HOLD, INDEX_ONLY, FULL)


def _rank(action: str) -> int:
    """How much an action allows: hold < index_only < full."""
    return ACTIONS.index(action)


ACTION_LABELS = {
    "locked": "Price locked",
    HOLD: "Hold flat",
    INDEX_ONLY: "Index only",
    FULL: "Raise",
}
CAP_BASES = ("fixed", "cpi", "lesser_of_cpi", "greater_of_cpi", "cpi_plus")
UNITS = ("ratio", "pct", "trend", "score10", "number")
# Alerts that read the planned uplift itself. The planner replaces the planned number, so these never guard.
PLANNED_UPLIFT_FIELD = "price_increase_pct"


# --------------------------------------------------------------------------------------------- config


@dataclass(frozen=True)
class Check:
    """One condition on an account field, with how to show its value and why it matters."""

    field: str
    op: str
    value: Any
    label: str
    unit: str = "number"
    pct: float = 0.0
    why: str = ""


@dataclass(frozen=True)
class UpliftConfig:
    index_label: str
    index_pct: float
    index_source: str
    index_released: str
    base_floor_pct: float
    value_max_pct: float
    health_bands: tuple[tuple[float, float], ...]
    value_signals: tuple[Check, ...]
    discount_target_pct: float
    discount_recover_share: float
    discount_max_points: float
    catch_up_after_months: float
    catch_up_share: float
    catch_up_max_pct: float
    max_total_pct: float
    min_raise_pct: float
    round_to: float
    tiers: dict[str, str]
    size_lift: str
    watermelon: str
    alerts: dict[str, tuple[str, str]]
    weak_value: tuple[Check, ...]
    expansion: tuple[Check, ...]
    notice_days: int
    multi_year_years: int
    multi_year_escalator_pct: float
    model_check: bool
    raw: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)

    @property
    def base_pct(self) -> float:
        """The index base every raised account starts from: the index, never below the floor."""
        return max(self.index_pct, self.base_floor_pct)


def _read_yaml(text: str) -> dict[str, Any]:
    data = yaml.safe_load(text) or {}
    if not isinstance(data, dict):
        raise UpliftError("Uplift rules must be a YAML mapping")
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
        raise UpliftError(f"Uplift rules: {where}.{key} must be a number") from exc
    if not lo <= v <= hi:
        raise UpliftError(f"Uplift rules: {where}.{key} must be between {lo:g} and {hi:g}, got {v:g}")
    return v


def _action(v: Any, where: str) -> str:
    if v not in ACTIONS:
        raise UpliftError(f"Uplift rules: {where} must be one of {', '.join(ACTIONS)}, got {v!r}")
    return str(v)


def _checks(items: Any, where: str, *, need_pct: bool = False) -> tuple[Check, ...]:
    out = []
    for i, it in enumerate(items or []):
        if not isinstance(it, dict) or not {"field", "op", "value", "label"} <= set(it):
            raise UpliftError(f"Uplift rules: {where}[{i}] needs field, op, value and label")
        if it["op"] not in ("<", "<=", ">", ">=", "==", "!="):
            raise UpliftError(f"Uplift rules: {where}[{i}] has an unknown op {it['op']!r}")
        unit = str(it.get("unit", "number"))
        if unit not in UNITS:
            raise UpliftError(f"Uplift rules: {where}[{i}] unit must be one of {', '.join(UNITS)}")
        if need_pct and "pct" not in it:
            raise UpliftError(f"Uplift rules: {where}[{i}] needs pct, the points it adds")
        out.append(
            Check(
                field=str(it["field"]),
                op=str(it["op"]),
                value=it["value"],
                label=str(it["label"]),
                unit=unit,
                pct=float(it.get("pct", 0.0)),
                why=str(it.get("why", "")),
            )
        )
    return tuple(out)


def _date_text(raw: Any, where: str) -> str:
    """An optional ISO date as text: the day an index figure was published."""
    if raw is None or str(raw).strip() == "":
        return ""
    try:
        return pd.Timestamp(str(raw)).date().isoformat()
    except (ValueError, TypeError) as exc:
        raise UpliftError(f"Uplift rules: {where} must be a date like 2026-10-14, got {raw!r}") from exc


def parse_uplift_config(data: dict[str, Any]) -> UpliftConfig:
    idx = data.get("index") or {}
    value = data.get("value") or {}
    disc = data.get("discount") or {}
    catch = data.get("catch_up") or {}
    limits = data.get("limits") or {}
    multi = data.get("multi_year") or {}
    bands = []
    for b in value.get("health") or []:
        if not isinstance(b, (list, tuple)) or len(b) != 2:
            raise UpliftError("Uplift rules: value.health entries are [min health score, points]")
        bands.append((float(b[0]), float(b[1])))
    alerts: dict[str, tuple[str, str]] = {}
    for aid, spec in (data.get("alerts") or {}).items():
        if isinstance(spec, str):
            spec = {"action": spec}
        alerts[str(aid)] = (_action(spec.get("action"), f"alerts.{aid}.action"), str(spec.get("why", "")))
    tiers = {str(k): _action(v, f"tiers.{k}") for k, v in (data.get("tiers") or {}).items()}
    cfg = UpliftConfig(
        index_label=str(idx.get("label", "inflation index")),
        index_pct=_num(idx, "pct", "index", lo=-5, hi=50),
        index_source=str(idx.get("source", "")),
        index_released=_date_text(idx.get("released"), "index.released"),
        base_floor_pct=_num(data.get("base") or {}, "floor_pct", "base", hi=50),
        value_max_pct=_num(value, "max_pct", "value", hi=50),
        health_bands=tuple(sorted(bands, reverse=True)),
        value_signals=_checks(value.get("signals"), "value.signals", need_pct=True),
        discount_target_pct=_num(disc, "target_pct", "discount", hi=100),
        discount_recover_share=_num(disc, "recover_share", "discount", hi=1),
        discount_max_points=_num(disc, "max_points", "discount", hi=100),
        catch_up_after_months=_num(catch, "after_months", "catch_up", lo=1, hi=240),
        catch_up_share=_num(catch, "share", "catch_up", hi=1),
        catch_up_max_pct=_num(catch, "max_pct", "catch_up", hi=50),
        max_total_pct=_num(limits, "max_total_pct", "limits", hi=100),
        min_raise_pct=_num(limits, "min_raise_pct", "limits", hi=100),
        round_to=_num(limits, "round_to", "limits", lo=0.01, hi=5),
        tiers=tiers,
        size_lift=_action(data.get("size_lift", INDEX_ONLY), "size_lift"),
        watermelon=_action(data.get("watermelon", INDEX_ONLY), "watermelon"),
        alerts=alerts,
        weak_value=_checks(data.get("weak_value"), "weak_value"),
        expansion=_checks(data.get("expansion"), "expansion"),
        notice_days=int(_num(data.get("notice") or {}, "days", "notice", hi=365)),
        multi_year_years=int(_num(multi, "years", "multi_year", lo=2, hi=10)),
        multi_year_escalator_pct=_num(multi, "escalator_pct", "multi_year", hi=50),
        model_check=bool(data.get("model_check", True)),
        raw=data,
    )
    if cfg.min_raise_pct > cfg.max_total_pct:
        raise UpliftError("Uplift rules: limits.min_raise_pct can't be above limits.max_total_pct")
    return cfg


def load_uplift_config(
    path: str | Path | None = None, *, index_pct: float | None = None, settings: dict[str, Any] | None = None
) -> UpliftConfig:
    """The built-in uplift rules, then ``settings`` (a settings file's uplift section), then ``path``'s keys,
    then an optional index override."""
    data = _read_yaml(resources.files("renewal_risk").joinpath("uplift_rules/default.yaml").read_text())
    if settings:
        data = _merge(data, settings)
    if path is not None:
        data = _merge(data, _read_yaml(Path(path).read_text()))
    if index_pct is not None:
        data = _merge(
            data, {"index": {"pct": index_pct, "label": f"index set to {index_pct:g}%", "source": "", "released": ""}}
        )
    return parse_uplift_config(data)


# ------------------------------------------------------------------------------------------ contract terms


def cap_basis(raw: Any) -> str:
    """Normalize a contract's cap wording: 'Lesser of CPI or 5%' -> lesser_of_cpi, 'CPI + 2%' -> cpi_plus."""
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return "fixed"
    s = str(raw).strip().lower().replace("-", " ").replace("_", " ")
    if not s or s == "nan":
        return "fixed"
    if "lesser" in s or "lower" in s:
        return "lesser_of_cpi"
    if "greater" in s or "higher" in s:
        return "greater_of_cpi"
    if "plus" in s or "+" in s:
        return "cpi_plus"
    if "cpi" in s or "index" in s or "inflation" in s:
        return "cpi"
    return "fixed"


def contract_cap(cap_pct: float | None, basis: str, index_pct: float) -> tuple[float | None, str]:
    """The most the contract lets the price rise at this renewal, and how to say it."""
    has = cap_pct is not None and not math.isnan(cap_pct)
    if basis == "cpi":
        return index_pct, f"CPI ({index_pct:g}%)"
    if basis == "lesser_of_cpi":
        if not has:
            return index_pct, f"CPI ({index_pct:g}%)"
        return min(index_pct, float(cap_pct)), f"the lesser of CPI ({index_pct:g}%) or {cap_pct:g}%"  # type: ignore[arg-type]
    if basis == "greater_of_cpi":
        if not has:
            return index_pct, f"CPI ({index_pct:g}%)"
        return max(index_pct, float(cap_pct)), f"the greater of CPI ({index_pct:g}%) or {cap_pct:g}%"  # type: ignore[arg-type]
    if basis == "cpi_plus":
        extra = float(cap_pct) if has else 0.0  # type: ignore[arg-type]
        return index_pct + extra, f"CPI plus {extra:g} points ({index_pct + extra:g}%)"
    if not has:
        return None, ""
    return float(cap_pct), f"{cap_pct:g}%"  # type: ignore[arg-type]


# ------------------------------------------------------------------------------------------- helpers


def _missing(v: Any) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NaT


def _show(v: Any, unit: str) -> str:
    if _missing(v):
        return "no data"
    x = float(v)
    return {
        "ratio": f"{x:.0%}",
        "pct": f"{x:.0f}%",
        "trend": f"{x:+.0f}% vs 90 days ago",
        "score10": f"{x:.0f}/10",
    }.get(unit, f"{x:,.0f}" if abs(x) >= 10 or x.is_integer() else f"{x:,.1f}")


def _lc(label: str) -> str:
    """Lowercase a label for use mid-sentence, keeping acronyms: 'Latest NPS response' -> 'latest NPS response'."""
    return label if label[:2].isupper() else label[:1].lower() + label[1:]


def _holds(rec: pd.Series, c: Check) -> bool:
    if c.field not in rec.index or _missing(rec[c.field]):
        return False
    return bool(_condition(pd.Series([rec[c.field]]), c.op, c.value).iloc[0])


def _floor_to(x: float, step: float) -> float:
    return round(math.floor(x / step + 1e-9) * step, 4)


def stepdown_pct(discount: float, points: float) -> float:
    """The price increase that moves a discount of ``discount`` points off list down by ``points``."""
    return ((1 - (discount - points) / 100) / (1 - discount / 100) - 1) * 100


def _date(v: Any) -> str:
    return "" if _missing(v) else pd.Timestamp(v).strftime("%b %-d, %Y")


def _strictest(a: str, b: str) -> str:
    return a if ACTIONS.index(a) <= ACTIONS.index(b) else b


# ---------------------------------------------------------------------------------------- model check


@dataclass
class ModelCheck:
    """Expected renewed ARR at a given increase, from re-scoring the book with the trained model."""

    model: RiskModel
    scorecard: Any
    book: pd.DataFrame
    cache: dict[float, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)

    @staticmethod
    def available(model: RiskModel | None) -> bool:
        return model is not None and any(f.name == PLANNED_UPLIFT_FIELD for f in model.features)

    def risk(self, uplift: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        key = None if isinstance(uplift, np.ndarray) else float(uplift)
        if key is not None and key in self.cache:
            return self.cache[key]
        b = self.book.copy()
        b[PLANNED_UPLIFT_FIELD] = uplift
        sc = compute_health(b, self.scorecard)
        preds = self.model.predict(b, scorecard_prior_probability(sc.health["health_score"]))
        out = (
            preds["churn_probability"].to_numpy(float),
            np.asarray(preds["contraction_probability"], dtype=float) * np.ones(len(b)),
        )
        if key is not None:
            self.cache[key] = out
        return out

    def expected_arr(self, arr: np.ndarray, uplift: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        """Expected renewed ARR and churn odds if every account renewed at ``uplift`` percent."""
        p, pc = self.risk(uplift)
        u = np.asarray(uplift, dtype=float) / 100
        return arr * (1 + u) * (1 - p) * (1 - pc * self.model.contraction_depth), p


# ---------------------------------------------------------------------------------------------- planning


@dataclass
class UpliftPlan:
    accounts: pd.DataFrame  # one row per account, the scorer's priority order
    summary: dict[str, Any]
    config: UpliftConfig


def _frame(result: ScoreResult, book: pd.DataFrame) -> pd.DataFrame:
    """The scored accounts with every book column they don't already carry, in priority order."""
    acc = result.accounts
    extra = [c for c in book.columns if c not in acc.columns]
    b = book[["account_id", *extra]].drop_duplicates("account_id")
    return acc.merge(b, on="account_id", how="left")


def _value_premium(rec: pd.Series, cfg: UpliftConfig) -> tuple[float, list[str]]:
    pts, evidence = 0.0, []
    hs: Any = rec.get("health_score")
    if not _missing(hs):
        for floor, add in cfg.health_bands:
            if float(hs) >= floor:
                pts += add
                evidence.append(f"health score {float(hs):.0f}")
                break
    for s in cfg.value_signals:
        if _holds(rec, s):
            pts += s.pct
            evidence.append(f"{_lc(s.label)} {_show(rec[s.field], s.unit)}")
    return min(pts, cfg.value_max_pct), evidence


def _discount_stepdown(rec: pd.Series, cfg: UpliftConfig) -> tuple[float, str]:
    d: Any = rec.get("discount_pct")
    if _missing(d) or float(d) <= cfg.discount_target_pct or float(d) >= 100:
        return 0.0, ""
    gap = float(d) - cfg.discount_target_pct
    points = min(gap * cfg.discount_recover_share, cfg.discount_max_points)
    if points <= 0:
        return 0.0, ""
    pct = stepdown_pct(float(d), points)
    return pct, (
        f"signed at {float(d):.0f}% off list against a {cfg.discount_target_pct:g}% target; "
        f"recovers {points:.1f} of the {gap:.0f} points above target"
    )


def _catch_up(rec: pd.Series, cfg: UpliftConfig) -> tuple[float, str]:
    last: Any = rec.get("last_price_increase_date")
    renew: Any = rec.get("renewal_date")
    if _missing(last) or _missing(renew):
        return 0.0, ""
    months = (pd.Timestamp(renew) - pd.Timestamp(last)).days / 30.44
    if months < cfg.catch_up_after_months:
        return 0.0, ""
    missed = math.floor(months / 12) - 1  # one year's move is the index base itself
    if missed < 1:
        return 0.0, ""
    pct = min(missed * cfg.catch_up_share * max(cfg.index_pct, 0.0), cfg.catch_up_max_pct)
    if pct <= 0:
        return 0.0, ""
    return pct, (
        f"last increase {_date(last)}, {months:.0f} months before this renewal; recovers "
        f"{cfg.catch_up_share:.0%} of the index for {missed} missed year{'s' if missed > 1 else ''}"
    )


def _guards(rec: pd.Series, cfg: UpliftConfig) -> list[dict[str, str]]:
    """Every guard that limits this account, each with the action it allows and why."""
    out: list[dict[str, str]] = []
    tier = str(rec.get("risk_tier", ""))
    allowed = cfg.tiers.get(tier, FULL)
    # A tier the scorer lifted only because the account is one of the book's biggest dollar exposures says how
    # much is at stake, not that the account is in trouble: its odds alone would have left it at watch or low.
    # It gets the size_lift action instead (the index by default), unless its own tier allows more.
    size_only = str(rec.get("tier_reason") or "").strip() == TIER_REASON_DOLLARS
    # A size-only tier eases to size_lift, but never past what the low tier allows: an account can't get
    # more room than the book's safest accounts.
    size_cap = min(cfg.size_lift, cfg.tiers.get("low", FULL), key=_rank)
    eased = size_only and _rank(size_cap) > _rank(allowed)
    if eased:
        allowed = size_cap
    if allowed != FULL:
        chance: Any = rec.get("churn_probability")
        reason = str(rec.get("tier_reason") or "").strip()
        detail = [reason] if reason and reason not in ("nan", "churn odds") else []
        if not _missing(chance):
            detail.append(f"{float(chance):.0%} churn odds")
        why = f"Risk tier is {tier} ({', '.join(detail)})."
        if eased:
            odds = f", at {detail[-1]}" if len(detail) > 1 else ""
            why = (
                f"Risk tier is {tier} only for its size (expected loss among the book's largest{odds}), which on "
                f"its own allows {ACTION_LABELS[allowed].lower()}."
            )
        out.append({"rule": "tier", "action": allowed, "why": why})
    if bool(rec.get("watermelon")) and cfg.watermelon != FULL:
        out.append(
            {
                "rule": "watermelon",
                "action": cfg.watermelon,
                "why": "Green on the scorecard but red underneath (watermelon).",
            }
        )
    for al in rec.get("alerts") or []:
        if PLANNED_UPLIFT_FIELD in (al.get("signals") or []):
            continue
        hit = cfg.alerts.get(str(al.get("id")))
        if hit:
            out.append({"rule": f"alert:{al['id']}", "action": hit[0], "why": hit[1] or str(al.get("message", ""))})
    for c in cfg.weak_value:
        if _holds(rec, c):
            shown = f"{_lc(c.label)} {_show(rec[c.field], c.unit)}"
            why = f"{c.why.rstrip('.')} ({shown})." if c.why else f"{shown[:1].upper()}{shown[1:]}."
            out.append({"rule": f"weak_value:{c.field}", "action": INDEX_ONLY, "why": why})
    return out


def _position(action: str, value_evidence: list[str], guard: dict[str, str] | None, cfg: UpliftConfig) -> str:
    if action == "locked":
        return "The price is held by contract. Plan the increase for the next term and leave price out of this one."
    if action == HOLD:
        return (
            "Tell the customer early that the price stays flat this renewal, and spend the conversation on the "
            "save play. Don't trade price later as a concession."
        )
    if action == INDEX_ONLY:
        topic = ""
        if guard and guard["rule"] not in ("tier", "watermelon"):
            topic = f" Keep the conversation on the issue behind the limit: {guard['why'].split(';')[0].rstrip('.')}."
        return (
            f"Present it as the standard index adjustment ({cfg.index_label}), in writing at least "
            f"{cfg.notice_days} days out, not as a negotiation.{topic}"
        )
    lead = f" ({', '.join(value_evidence[:3])})" if value_evidence else ""
    return (
        f"Open with the value delivered this term{lead}, then the new price, in writing at least "
        f"{cfg.notice_days} days out. Offer the multi-year option if they push back on the number."
    )


def plan_uplift(
    result: ScoreResult,
    book: pd.DataFrame,
    config: UpliftConfig | None = None,
    model: RiskModel | None = None,
) -> UpliftPlan:
    """A recommended renewal price increase for every account in a scored book, with its reasoning.

    ``book`` is the canonical book the result was scored on (after any data add-ons). ``model`` is the model
    the book was scored with; when its profile reads the renewal uplift, each increase is checked against the
    churn and downsell risk it adds.
    """
    cfg = config or load_uplift_config()
    df = _frame(result, book)
    arr = df["arr"].astype(float).to_numpy()
    check_on = cfg.model_check and ModelCheck.available(model)
    checker = None
    if check_on and model is not None:
        aligned = book.drop_duplicates("account_id").set_index("account_id").loc[df["account_id"]].reset_index()
        checker = ModelCheck(model, result.config, aligned)

    plan = pd.DataFrame([_plan_one(rec, cfg) for _, rec in df.iterrows()], index=df.index)

    # The model check: lower an increase until it adds expected ARR versus holding flat.
    plan["model_churn_flat"] = np.nan
    plan["model_churn_at_uplift"] = np.nan
    plan["expected_gain_vs_flat"] = np.nan
    if checker is not None:
        rec_u = plan["uplift_pct"].to_numpy(float)
        flat, p0 = (x.copy() for x in checker.expected_arr(arr, 0.0))
        at, p1 = (x.copy() for x in checker.expected_arr(arr, rec_u))
        grid = np.round(np.arange(0, cfg.max_total_pct + 1e-9, 0.5), 2)
        new_u, cut_from = rec_u.copy(), plan["model_cut_from"].to_numpy(float).copy()
        action, binding = plan["action"].to_numpy(object).copy(), plan["binding"].to_numpy(object).copy()
        for j in np.flatnonzero((rec_u > 0) & (at < flat)):
            best, best_e, best_p = 0.0, flat[j], p0[j]
            for g in grid[(grid > 0) & (grid < rec_u[j])][::-1]:
                e, p = checker.expected_arr(arr, float(g))
                if e[j] >= flat[j]:
                    best, best_e, best_p = float(g), e[j], p[j]
                    break
            before = rec_u[j]
            if best < cfg.min_raise_pct:
                best, best_e, best_p = 0.0, flat[j], p0[j]
            new_u[j], cut_from[j] = best, before
            at[j], p1[j] = best_e, best_p
            if best == 0:
                action[j], binding[j] = HOLD, "model"
        plan["uplift_pct"], plan["model_cut_from"] = new_u, cut_from
        plan["action"], plan["binding"] = action, binding
        plan["model_churn_flat"] = p0.round(4)
        plan["model_churn_at_uplift"] = p1.round(4)
        plan["expected_gain_vs_flat"] = (at - flat).round(0)

    out = df[
        [
            c
            for c in (
                "rank",
                "account_id",
                "account_name",
                "segment",
                "csm_owner",
                "risk_tier",
                "churn_probability",
                "contraction_probability",
                "health_score",
                "arr",
                "renewal_date",
                "days_to_renewal",
            )
            if c in df.columns
        ]
    ].copy()
    planned = df[PLANNED_UPLIFT_FIELD] if PLANNED_UPLIFT_FIELD in df.columns else pd.Series(np.nan, index=df.index)
    out["planned_uplift_pct"] = planned.astype(float)
    out["multi_year_flag"] = df["multi_year"] if "multi_year" in df.columns else np.nan
    for c in plan.columns:
        out[c] = plan[c]
    out["arr_added"] = (out["arr"].astype(float) * out["uplift_pct"] / 100).round(0)
    out["renewal_arr"] = (out["arr"].astype(float) + out["arr_added"]).round(0)
    p_risk = out["model_churn_at_uplift"].where(out["model_churn_at_uplift"].notna(), out["churn_probability"])
    out["risk_adjusted_arr_added"] = (out["arr_added"] * (1 - p_risk.astype(float))).round(0)
    out["multi_year_offer"] = [_multi_year(r, cfg) for _, r in out.iterrows()]
    out["checks"] = [_checks_for(r, d, cfg) for (_, r), (_, d) in zip(out.iterrows(), df.iterrows(), strict=True)]
    out["rationale"] = [_rationale(r, cfg, checker is not None) for _, r in out.iterrows()]
    out["action_label"] = out["action"].map(ACTION_LABELS)
    out["position"] = [
        _position(str(r["action"]), list(r["value_evidence"]), r["guard"] or None, cfg) for _, r in out.iterrows()
    ]
    summary = _summary(out, cfg, result, model_check=checker is not None, model=model)
    return UpliftPlan(accounts=out, summary=summary, config=cfg)


def _plan_one(rec: pd.Series, cfg: UpliftConfig) -> dict[str, Any]:
    """Build up, guard and limit one account's increase (before the model check)."""
    base = cfg.base_pct
    base_detail = f"{cfg.index_label}: {cfg.index_pct:g}%"
    if cfg.base_floor_pct > cfg.index_pct:
        base_detail += f", raised to the {cfg.base_floor_pct:g}% floor"
    value, evidence = _value_premium(rec, cfg)
    disc, disc_detail = _discount_stepdown(rec, cfg)
    catch, catch_detail = _catch_up(rec, cfg)
    components = [{"part": "Index base", "pct": round(base, 2), "detail": base_detail}]
    if value > 0:
        components.append({"part": "Value premium", "pct": round(value, 2), "detail": ", ".join(evidence)})
    if disc > 0:
        components.append({"part": "Discount step-down", "pct": round(disc, 2), "detail": disc_detail})
    if catch > 0:
        components.append({"part": "Catch-up", "pct": round(catch, 2), "detail": catch_detail})
    built = base + value + disc + catch

    guards = _guards(rec, cfg)
    action, binding, guard = FULL, "", None
    for g in guards:
        if ACTIONS.index(g["action"]) < ACTIONS.index(action):
            action, binding, guard = g["action"], g["rule"], g
    lock: Any = rec.get("price_locked_until")
    renew: Any = rec.get("renewal_date")
    locked = not _missing(lock) and not _missing(renew) and pd.Timestamp(lock) >= pd.Timestamp(renew)

    if locked:
        action, binding, guard, pre_cap = "locked", "price_lock", None, 0.0
    elif action == HOLD:
        pre_cap = 0.0
    elif action == INDEX_ONLY:
        pre_cap = base
    else:
        pre_cap = built

    cap, cap_text = contract_cap(
        None if _missing(rec.get("uplift_cap_pct")) else float(rec["uplift_cap_pct"]),
        cap_basis(rec.get("uplift_cap_basis")),
        cfg.index_pct,
    )
    limited = min(pre_cap, cfg.max_total_pct)
    ceiling_bound = pre_cap > cfg.max_total_pct
    cap_bound = cap is not None and limited > cap
    if cap is not None:
        limited = min(limited, max(cap, 0.0))
    final = _floor_to(limited, cfg.round_to)
    below_min = 0 < final < cfg.min_raise_pct
    if below_min:
        final = 0.0
        if action in (FULL, INDEX_ONLY):
            binding = "min_raise"
    if final == 0 and action in (FULL, INDEX_ONLY):
        action = HOLD
        binding = binding or "min_raise"
    return {
        "action": action,
        "uplift_pct": final,
        "built_up_pct": round(built, 2),
        "base_pct": round(base, 2),
        "value_pct": round(value, 2),
        "discount_stepdown_pct": round(disc, 2),
        "catch_up_pct": round(catch, 2),
        "components": components,
        "value_evidence": evidence,
        "guards": guards,
        "guard": guard,
        "binding": binding,
        "contract_cap_pct": cap,
        "contract_cap": cap_text,
        "cap_bound": bool(cap_bound),
        "cap_forgone_pct": round(min(pre_cap, cfg.max_total_pct) - max(cap or 0.0, 0.0), 2) if cap_bound else 0.0,
        "ceiling_bound": bool(ceiling_bound),
        "price_locked_until": lock if locked else pd.NaT,
        "model_cut_from": np.nan,
    }


def _multi_year(r: pd.Series, cfg: UpliftConfig) -> str:
    # Offered only where the full raise is above the index: the trade is a smaller first-year increase
    # for a longer, escalating term.
    if r["action"] != FULL or float(r["uplift_pct"]) <= float(r["base_pct"]):
        return ""
    if not _missing(r.get("multi_year_flag")) and bool(r.get("multi_year_flag")):
        return ""
    year1 = min(float(r["uplift_pct"]), float(r["base_pct"]))
    if r.get("contract_cap_pct") is not None and not _missing(r.get("contract_cap_pct")):
        year1 = min(year1, float(r["contract_cap_pct"]))
    esc = cfg.multi_year_escalator_pct
    arr = float(r["arr"])
    total = sum(arr * (1 + year1 / 100) * (1 + esc / 100) ** k for k in range(cfg.multi_year_years))
    return (
        f"{cfg.multi_year_years}-year term: {year1:.1f}% now, then {esc:g}% a year ({fmt_money(total)} over the term)"
    )


def _checks_for(r: pd.Series, d: pd.Series, cfg: UpliftConfig) -> list[str]:
    out: list[str] = []
    u = float(r["uplift_pct"])
    planned: Any = r.get("planned_uplift_pct")
    cap = r.get("contract_cap_pct")
    if not _missing(planned):
        p = float(planned)
        if cap is not None and not _missing(cap) and p > float(cap) + 1e-9:
            out.append(f"The planned {p:g}% breaks the contract cap of {r['contract_cap']}.")
        elif r["action"] == "locked" and p > 0:
            out.append(f"The planned {p:g}% conflicts with the price lock until {_date(r['price_locked_until'])}.")
        if p >= u + 2 and r["action"] in (HOLD, INDEX_ONLY):
            plan_text = "the plan holds it flat" if u == 0 else f"the plan keeps it to {u:.1f}%"
            out.append(f"The planned {p:g}% is more than this account's risk supports: {plan_text}.")
        elif r["action"] == FULL and p <= u - 2:
            gap = float(r["arr"]) * (u - p) / 100
            out.append(f"The planned {p:g}% leaves {fmt_money(gap)} on the table against the recommendation.")
        drivers = d.get("risk_drivers") or []
        if p > 0 and any(x.get("feature") == PLANNED_UPLIFT_FIELD for x in drivers):
            out.append(f"The planned {p:g}% increase is itself one of this account's top risk drivers.")
    days: Any = r.get("days_to_renewal")
    if u > 0 and not _missing(days):
        if float(days) < 0:
            out.append("The renewal date has passed: an increase now needs the customer's agreement.")
        elif float(days) < cfg.notice_days:
            out.append(
                f"Inside the {cfg.notice_days}-day notice window: check the contract's notice terms "
                "before sending an increase."
            )
    for c in cfg.expansion:
        if _holds(d, c):
            out.append(
                f"{c.label} is {_show(d[c.field], c.unit)}: size the renewal up with a true-up first; "
                "that grows it more than the rate does."
            )
            break
    return out


def _rationale(r: pd.Series, cfg: UpliftConfig, model_checked: bool) -> str:
    action, u = str(r["action"]), float(r["uplift_pct"])
    added = fmt_money(float(r["arr"]) * u / 100)
    if action == "locked":
        return f"Price locked until {_date(r['price_locked_until'])} by contract: no increase at this renewal."
    parts = [f"{c['part']} {c['pct']:.1f}% ({c['detail']})" for c in r["components"]]
    guard = r["guard"] or None
    text = ""
    if action == FULL:
        text = f"Raise {u:.1f}% (+{added} ARR). Built from: " + "; ".join(parts) + "."
    elif action == INDEX_ONLY:
        text = f"Index only: {u:.1f}% (+{added} ARR). {guard['why'] if guard else ''}".rstrip()
        if float(r["built_up_pct"]) > float(r["base_pct"]):
            text += f" Without that limit, the build-up would have been {float(r['built_up_pct']):.1f}%."
    else:
        binding = str(r["binding"])
        if binding == "model":
            text = (
                f"Hold flat. The model check took it down from {float(r['model_cut_from']):.1f}%: at any increase "
                "the added churn and downsell risk cost more than the increase brings."
            )
            guard = None  # every guard is then listed as context
        elif guard is not None:
            text = f"Hold flat. {guard['why']}"
        elif binding == "min_raise":
            text = (
                f"Hold flat. The increase the rules allow is under {cfg.min_raise_pct:g}%, not worth the conversation."
            )
        else:
            text = "Hold flat."
    others = [g["why"] for g in r["guards"] if guard is None or g["rule"] != guard["rule"]]
    if others and action != FULL:
        extra = len(others) - 3
        more = f" ({extra} more limit{'s apply' if extra > 1 else ' applies'}.)" if extra > 0 else ""
        text += " Also: " + " ".join(others[:3]) + more
    if r["ceiling_bound"] and action == FULL:
        text += f" Trimmed to the {cfg.max_total_pct:g}% ceiling."
    if r["cap_bound"]:
        text += (
            f" The contract caps the increase at {r['contract_cap']}, which takes "
            f"{float(r['cap_forgone_pct']):.1f} points off."
        )
    elif r["contract_cap"] and u > 0:
        text += f" Within the contract cap of {r['contract_cap']}."
    if model_checked and not _missing(r.get("model_churn_flat")):
        p0, p1 = float(r["model_churn_flat"]), float(r["model_churn_at_uplift"])
        if not _missing(r.get("model_cut_from")) and str(r["binding"]) != "model":
            text += (
                f" The model check lowered it from {float(r['model_cut_from']):.1f}%: at that level the added churn "
                "and downsell risk cost more than the increase brings."
            )
        if u > 0:
            text += (
                f" Model: churn odds {p0:.1%} flat versus {p1:.1%} at {u:.1f}%; expected gain over holding flat "
                f"{fmt_money(float(r['expected_gain_vs_flat']))}."
            )
    return text


INDEX_STALE_DAYS = 60  # CPI is published monthly; past this a newer release is almost certainly out


def _index_age(cfg: UpliftConfig, as_of: Any) -> int | None:
    """Days between the index figure's release and the plan's as-of date, when both are known."""
    if not cfg.index_released or as_of is None:
        return None
    try:
        return int((pd.Timestamp(str(as_of)) - pd.Timestamp(cfg.index_released)).days)
    except (ValueError, TypeError):
        return None


def _summary(
    out: pd.DataFrame, cfg: UpliftConfig, result: ScoreResult, *, model_check: bool, model: RiskModel | None
) -> dict[str, Any]:
    by_action = {}
    for a in ("full", "index_only", "hold", "locked"):
        sub = out[out["action"] == a]
        by_action[a] = {
            "label": ACTION_LABELS[a],
            "accounts": int(len(sub)),
            "arr": round(float(sub["arr"].sum()), 2),
            "arr_added": round(float(sub["arr_added"].sum()), 2),
        }
    held = out[out["action"].isin([HOLD, INDEX_ONLY, "locked"])]
    reasons: dict[str, dict[str, Any]] = {}
    for _, r in held.iterrows():
        key = str(r["binding"]).split(":")[0] if r["binding"] else "other"
        name = {
            "tier": f"risk tier {r.get('risk_tier', '')}",
            "watermelon": "watermelon",
            "price_lock": "price locked by contract",
            "min_raise": f"allowed increase under {cfg.min_raise_pct:g}%",
            "model": "model check",
        }.get(key, "")
        if key == "alert":
            name = f"alert: {str(r['binding']).split(':', 1)[1].replace('_', ' ')}"
        elif key == "weak_value":
            field_name = str(r["binding"]).split(":", 1)[1]
            label = next((c.label for c in cfg.weak_value if c.field == field_name), field_name.replace("_", " "))
            name = f"weak value: {_lc(label)}"
        name = name or key
        slot = reasons.setdefault(name, {"accounts": 0, "arr": 0.0, "actions": {}})
        slot["accounts"] += 1
        slot["arr"] = round(slot["arr"] + float(r["arr"]), 2)
        slot["actions"][r["action"]] = slot["actions"].get(r["action"], 0) + 1
    raised = out[out["uplift_pct"] > 0]
    w = raised["arr"].astype(float)
    avg = float((raised["uplift_pct"] * w).sum() / w.sum()) if len(raised) else 0.0
    s: dict[str, Any] = {
        "as_of": result.summary.get("as_of"),
        "profile": result.summary.get("profile"),
        "profile_label": result.summary.get("profile_label"),
        "risk_source": result.summary.get("risk_source"),
        "index": {
            "label": cfg.index_label,
            "pct": cfg.index_pct,
            "source": cfg.index_source,
            "released": cfg.index_released,
            "age_days": _index_age(cfg, result.summary.get("as_of")),
        },
        "base_pct": cfg.base_pct,
        "accounts": int(len(out)),
        "total_arr": round(float(out["arr"].sum()), 2),
        "arr_added": round(float(out["arr_added"].sum()), 2),
        "risk_adjusted_arr_added": round(float(out["risk_adjusted_arr_added"].sum()), 2),
        "accounts_raised": int(len(raised)),
        "avg_uplift_raised_pct": round(avg, 2),
        "by_action": by_action,
        "held_reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1]["arr"])),
        "cap_bound": {
            "accounts": int(out["cap_bound"].sum()),
            "arr_forgone": round(float((out["arr"] * out["cap_forgone_pct"] / 100).sum()), 2),
        },
        "contract_caps_known": int(out["contract_cap"].astype(bool).sum()),
        "model_check": {
            "used": model_check,
            "why_not": ""
            if model_check
            else (
                "turned off in the rules"
                if not cfg.model_check
                else "no trained model"
                if model is None
                else f"the {model.profile} model doesn't read the renewal uplift"
            ),
            "lowered": int(out["model_cut_from"].notna().sum()),
        },
        "multi_year_offers": int(out["multi_year_offer"].astype(bool).sum()),
        "notice_window": int(out["checks"].map(lambda f: any("notice window" in x for x in f)).sum()),
    }
    planned = out["planned_uplift_pct"]
    if planned.notna().any():
        has = out[planned.notna()]
        s["planned"] = {
            "accounts": int(len(has)),
            "arr_added": round(float((has["arr"] * has["planned_uplift_pct"] / 100).sum()), 2),
            "recommended_arr_added": round(float(has["arr_added"].sum()), 2),
            "above_cap": int(out["checks"].map(lambda f: any("breaks the contract cap" in x for x in f)).sum()),
            "above_risk": int(out["checks"].map(lambda f: any("risk supports" in x for x in f)).sum()),
            "on_held_accounts": int(((out["action"] == HOLD) & (planned > 0)).sum()),
            "under_recommended": int(out["checks"].map(lambda f: any("on the table" in x for x in f)).sum()),
        }
    return s


# ----------------------------------------------------------------------------------------------- output

CSV_COLUMNS = (
    "rank",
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
    "action_label",
    "uplift_pct",
    "arr_added",
    "renewal_arr",
    "risk_adjusted_arr_added",
    "planned_uplift_pct",
    "built_up_pct",
    "base_pct",
    "value_pct",
    "discount_stepdown_pct",
    "catch_up_pct",
    "contract_cap",
    "cap_bound",
    "price_locked_until",
    "binding",
    "model_churn_flat",
    "model_churn_at_uplift",
    "expected_gain_vs_flat",
    "rationale",
    "position",
    "multi_year_offer",
    "checks",
)


def plan_table(plan: UpliftPlan) -> pd.DataFrame:
    """The per-account plan as a flat table (lists joined), for CSV and the app."""
    t = plan.accounts[[c for c in CSV_COLUMNS if c in plan.accounts.columns]].copy()
    t["checks"] = t["checks"].map(lambda f: " ".join(f))
    t = t.rename(columns={"action_label": "action"})
    return t


def _md_cell(x: Any) -> str:
    return str(x).replace("|", "/").replace("\n", " ")


def _fmt_day(iso: str) -> str:
    d = pd.Timestamp(iso)
    return f"{d:%b} {d.day}, {d.year}"


def uplift_markdown(plan: UpliftPlan, *, top: int = 15) -> str:
    s, a, cfg = plan.summary, plan.accounts, plan.config
    ba = s["by_action"]
    lines = [
        "# Renewal price uplift plan",
        "",
        f"{s.get('profile_label', '')}, as of {s.get('as_of', '')}. Risk from: {s.get('risk_source', '')}. "
        f"Index base: {cfg.index_label}, {cfg.index_pct:g}%"
        + (f" (floor {cfg.base_floor_pct:g}%)" if cfg.base_floor_pct > cfg.index_pct else "")
        + (f", published {_fmt_day(cfg.index_released)}" if cfg.index_released else "")
        + ".",
        "",
        "## Summary",
        "",
        f"- **{fmt_money(s['arr_added'])} ARR added** if every recommendation lands "
        f"({fmt_money(s['risk_adjusted_arr_added'])} after churn risk), on {fmt_money(s['total_arr'])} ARR "
        f"across {s['accounts']} renewals.",
        f"- **Raise:** {ba['full']['accounts']} accounts, {fmt_money(ba['full']['arr_added'])} added. "
        f"**Index only:** {ba['index_only']['accounts']} accounts, {fmt_money(ba['index_only']['arr_added'])} added. "
        f"Average increase where raised: {s['avg_uplift_raised_pct']:.1f}%.",
        f"- **Held flat:** {ba['hold']['accounts']} accounts ({fmt_money(ba['hold']['arr'])} ARR)"
        + (f", plus {ba['locked']['accounts']} locked by contract" if ba["locked"]["accounts"] else "")
        + ".",
    ]
    if s["cap_bound"]["accounts"]:
        lines.append(
            f"- **Contract caps** limited {s['cap_bound']['accounts']} increases, "
            f"{fmt_money(s['cap_bound']['arr_forgone'])} below what the rules would ask."
        )
    age = s["index"].get("age_days")
    if age is not None and age > INDEX_STALE_DAYS:
        lines.append(
            f"- **Index:** the {cfg.index_pct:g}% figure was published {age} days before this plan's date. Check for "
            "a newer release and update index.pct, or pass --index-pct."
        )
    mc = s["model_check"]
    if mc["used"]:
        lines.append(
            f"- **Model check:** lowered {mc['lowered']} increases where the added churn and downsell risk "
            "cost more than the increase brings."
        )
    else:
        lines.append(f"- **Model check:** not run ({mc['why_not']}).")
    if s["notice_window"]:
        lines.append(
            f"- **Notice:** {s['notice_window']} recommended increases renew inside {cfg.notice_days} days; check "
            "each contract's notice terms first."
        )
    if s["multi_year_offers"]:
        lines.append(
            f"- **Multi-year option** prepared for {s['multi_year_offers']} accounts: a smaller year-one increase "
            f"and {cfg.multi_year_escalator_pct:g}% a year for a {cfg.multi_year_years}-year term."
        )
    if "planned" in s:
        p = s["planned"]
        lines += [
            "",
            "## Planned versus recommended",
            "",
            f"The book carries a planned increase for {p['accounts']} accounts: {fmt_money(p['arr_added'])} planned "
            f"against {fmt_money(p['recommended_arr_added'])} recommended.",
            "",
            f"- {p['above_cap']} planned increases break a contract cap.",
            f"- {p['above_risk']} are above what the account's risk supports "
            f"({p['on_held_accounts']} on accounts the plan holds flat).",
            f"- {p['under_recommended']} healthy accounts are planned at least 2 points below the recommendation.",
        ]
    if s["held_reasons"]:
        lines += ["", "## Why accounts were held flat or kept to the index", ""]
        lines.append("| Reason | Accounts | ARR | Held flat | Index only |")
        lines.append("|---|---:|---:|---:|---:|")
        for name, v in s["held_reasons"].items():
            acts = v["actions"]
            lines.append(
                f"| {_md_cell(name[:1].upper() + name[1:])} | {v['accounts']} | {fmt_money(v['arr'])} | "
                f"{acts.get('hold', 0) + acts.get('locked', 0)} | {acts.get('index_only', 0)} |"
            )
    raise_rows = a[a["uplift_pct"] > 0].sort_values("arr_added", ascending=False).head(top)
    if len(raise_rows):
        lines += ["", f"## Largest increases (top {len(raise_rows)} by ARR added)", ""]
        lines.append("| Account | Tier | ARR | Planned | Recommended | ARR added | Action |")
        lines.append("|---|---|---:|---:|---:|---:|---|")
        for _, r in raise_rows.iterrows():
            planned = "" if _missing(r["planned_uplift_pct"]) else f"{float(r['planned_uplift_pct']):g}%"
            lines.append(
                f"| {_md_cell(r['account_name'])} | {r['risk_tier']} | {fmt_money(r['arr'])} | {planned} | "
                f"{float(r['uplift_pct']):.1f}% | {fmt_money(r['arr_added'])} | {r['action_label']} |"
            )
        lines += ["", "### Why", ""]
        for _, r in raise_rows.iterrows():
            lines.append(f"**{_md_cell(r['account_name'])}** ({r['account_id']}): {r['rationale']}")
            lines.append("")
            lines.append(f"- How to position it: {r['position']}")
            if r["multi_year_offer"]:
                lines.append(f"- Alternative offer: {r['multi_year_offer']}")
            for f in r["checks"]:
                lines.append(f"- Check: {f}")
            lines.append("")
    held = a[a["action"].isin([HOLD, "locked"])].sort_values("arr", ascending=False).head(top)
    if len(held):
        lines += [f"## Largest accounts held flat (top {len(held)} by ARR)", ""]
        for _, r in held.iterrows():
            lines.append(
                f"- **{_md_cell(r['account_name'])}** ({fmt_money(r['arr'])}, {r['risk_tier']}): {r['rationale']}"
            )
            for f in r["checks"]:
                lines.append(f"  - Check: {f}")
        lines.append("")
    lines += [
        "## Rules used",
        "",
        f"Index base {cfg.base_pct:g}% ({cfg.index_label}). Value premium up to {cfg.value_max_pct:g} points. "
        f"Discount step-down: {cfg.discount_recover_share:.0%} of the points above a {cfg.discount_target_pct:g}% "
        f"target, at most {cfg.discount_max_points:g} points. Catch-up after {cfg.catch_up_after_months:g} months "
        f"without an increase, up to {cfg.catch_up_max_pct:g}%. Ceiling {cfg.max_total_pct:g}%; increases under "
        f"{cfg.min_raise_pct:g}% are held flat. Tiers: "
        + ", ".join(f"{t} {ACTION_LABELS[v].lower()}" for t, v in cfg.tiers.items())
        + f" (a tier given only for an account's size: {ACTION_LABELS[cfg.size_lift].lower()})"
        + ". See docs/uplift.md for the published practice behind each default.",
        "",
    ]
    return "\n".join(lines)


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, (pd.Timestamp, date)):
        return obj.isoformat()
    return obj


def write_uplift(plan: UpliftPlan, out_dir: str | Path, *, top: int = 15) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "csv": out / "uplift_plan.csv",
        "markdown": out / "uplift_plan.md",
        "summary": out / "uplift_summary.json",
    }
    table = plan_table(plan)
    table["renewal_date"] = pd.to_datetime(table["renewal_date"]).dt.date
    if "price_locked_until" in table:
        table["price_locked_until"] = pd.to_datetime(table["price_locked_until"]).dt.date
    table.to_csv(paths["csv"], index=False)
    paths["markdown"].write_text(uplift_markdown(plan, top=top))
    paths["summary"].write_text(json.dumps(_jsonable(plan.summary), indent=2))
    return paths
