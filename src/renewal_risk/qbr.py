"""QBR builder: a ready-to-present quarterly business review for one account, plus an internal prep sheet.

The scorer already knows a great deal about every account. A QBR needs to say some of it to the customer
and keep the rest in the room. So each account gets two documents:

* **The deck** (``qbr.md`` and a printable ``qbr.html``): the account at a glance, the quarter's trend,
  what's working, where there's more value, a support review, next quarter's success plan with owners and
  dates, and the renewal timeline. It only ever shows the measures listed as customer-facing in
  ``qbr_templates/default.yaml``, in customer-friendly words. Churn odds, tiers, alerts, late invoices,
  competitor evaluations and the CSM's own read never reach it.
* **The prep sheet** (``prep.md``, internal): where the renewal stands, why, the play behind the meeting,
  the questions to ask, and the things to handle with care off the slides.

Everything is built from a :class:`~renewal_risk.pipeline.ScoreResult` and the book it was scored on. A
quarterly history file (``account_id, quarter, metric, value``) adds a trend over the last four quarters.
"""

from __future__ import annotations

import html
import math
import re
from dataclasses import dataclass, field
from datetime import date
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .config import FeatureSpec
from .model import describe_value
from .pipeline import ScoreResult, act_by_label, fmt_money
from .tables import read_table

WIN_SCORE = 80.0  # a customer measure scoring at least this is a win
OPPORTUNITY_SCORE = 55.0  # and below this, a focus area
MAX_WINS = 3
MAX_OPPORTUNITIES = 3
MAX_QUESTIONS = 5
MIN_QUESTIONS = 3  # focus-area questions top the list up to this many
HISTORY_COLUMNS = ("account_id", "quarter", "metric", "value")
SECTIONS = {
    "usage": "Usage and value",
    "adoption": "Adoption",
    "reliability": "Reliability",
    "delivery": "Delivery",
    "support": "Support",
    "partnership": "Partnership",
}
STATUS_WORDS = {"win": "Strong", "steady": "On track", "opportunity": "Focus area"}
# Quarterly history metrics that aren't in a profile's headline list.
HISTORY_DEFAULTS = {
    "p1_tickets": ("Urgent (P1) tickets", "count", True),
    "csat": ("Support satisfaction (CSAT)", "pct", False),
}


class QbrError(ValueError):
    pass


# --------------------------------------------------------------------------------------------- config


@dataclass(frozen=True)
class QbrConfig:
    measures: dict[str, dict[str, Any]]
    internal_only: dict[str, dict[str, Any]]
    questions: dict[str, str]
    headline: dict[str, list[dict[str, Any]]]

    def customer_fields(self) -> set[str]:
        return set(self.measures)


def _read_yaml(text: str) -> dict[str, Any]:
    data = yaml.safe_load(text) or {}
    if not isinstance(data, dict):
        raise QbrError("A QBR config must be a YAML mapping")
    return data


def load_qbr_config(path: str | Path | None = None) -> QbrConfig:
    """The built-in QBR wording, with any entries from ``path`` replacing the built-in ones by key."""
    base = _read_yaml(resources.files("renewal_risk").joinpath("qbr_templates/default.yaml").read_text())
    if path is not None:
        over = _read_yaml(Path(path).read_text())
        for key in ("measures", "internal_only", "questions", "headline"):
            base[key] = {**(base.get(key) or {}), **(over.get(key) or {})}
    measures = {str(k): dict(v) for k, v in (base.get("measures") or {}).items()}
    internal = {str(k): dict(v or {}) for k, v in (base.get("internal_only") or {}).items()}
    both = sorted(set(measures) & set(internal))
    if both:
        raise QbrError(f"Fields can't be both customer-facing and internal-only: {', '.join(both)}")
    for name, m in measures.items():
        for required in ("label", "section", "unit", "win"):
            if not m.get(required):
                raise QbrError(f"QBR measure {name} needs a {required}")
        if m["section"] not in SECTIONS:
            raise QbrError(f"QBR measure {name}: section must be one of {', '.join(SECTIONS)}")
        if m.get("opportunity") and not m.get("goal"):
            raise QbrError(f"QBR measure {name} has an opportunity but no goal for the success plan")
        if m.get("owner", "Together") not in ("Us", "You", "Together"):
            raise QbrError(f"QBR measure {name}: owner must be Us, You or Together")
    return QbrConfig(
        measures=measures,
        internal_only=internal,
        questions={str(k): str(v) for k, v in (base.get("questions") or {}).items()},
        headline={str(k): list(v or []) for k, v in (base.get("headline") or {}).items()},
    )


def missing_questions(alert_ids: list[str] | set[str], config: QbrConfig | None = None) -> list[str]:
    """Alert ids with no prep-sheet question behind them."""
    cfg = config or load_qbr_config()
    return sorted({a for a in alert_ids if a not in cfg.questions})


# ---------------------------------------------------------------------------------------------- history


def load_history(path: str | Path) -> pd.DataFrame:
    """A quarterly history CSV: one row per account, quarter (e.g. 2026-Q3) and metric."""
    return validate_history(read_table(path, dtype={"account_id": str}))


def validate_history(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in HISTORY_COLUMNS if c not in df.columns]
    if missing:
        raise QbrError(f"Quarterly history is missing columns: {', '.join(missing)}")
    out = df[list(HISTORY_COLUMNS)].copy()
    out["account_id"] = out["account_id"].astype(str)
    out["quarter"] = out["quarter"].astype(str).str.strip().str.upper()
    bad = sorted(set(out.loc[~out["quarter"].str.fullmatch(r"\d{4}-Q[1-4]"), "quarter"]))
    if bad:
        raise QbrError(f"Quarters must look like 2026-Q3; got {', '.join(bad[:3])}")
    out["metric"] = out["metric"].astype(str).str.strip()
    out["value"] = pd.to_numeric(out["value"], errors="coerce")
    return out.dropna(subset=["value"])


def quarter_label(d: date | pd.Timestamp) -> str:
    """2026-12-01 -> 2026-Q4."""
    ts = pd.Timestamp(d)
    return f"{ts.year}-Q{(ts.month - 1) // 3 + 1}"


def quarter_end(d: date | pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(d).to_period("Q").end_time.normalize()


# ------------------------------------------------------------------------------------------- formatting


def _missing(v: Any) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NA


def _num(v: Any) -> float | None:
    """The value as a float, or None when it's missing."""
    return None if _missing(v) else float(v)


def format_value(name: str, unit: str, rec: pd.Series | dict[str, Any], label: str = "") -> str:
    """How a value reads on a slide, e.g. '80% (520 of 650 seats active)', 'Production', '$54,300'."""
    x = _num(rec.get(name))
    if x is None:
        return "no data"
    if unit == "stage":
        return "Pilot" if x >= 0.5 else "Production"
    if unit == "hours":
        return f"{x:,.0f} hours"
    if unit == "money":
        return f"${x:,.0f}"
    if unit == "trend":
        return f"{x:+.0f}% vs the prior 90 days"
    if unit == "months":
        years = x / 12
        return f"{years:.1f} years" if years >= 1 else f"{x:.0f} months"
    rec_series = rec if isinstance(rec, pd.Series) else pd.Series(rec)
    return describe_value(FeatureSpec(name, 0, "", label or name, unit), rec_series)


def _number(x: float, unit: str) -> str:
    if unit == "money":
        return fmt_money(x)
    if unit in ("pct", "ratio"):
        return f"{x * (100 if unit == 'ratio' else 1):.0f}%"
    if unit == "pct1":
        return f"{x:.1f}%"
    return f"{x:,.0f}"


def _change(current: Any, prior: Any) -> str:
    if _missing(current) or _missing(prior) or float(prior) == 0:
        return ""
    pct = (float(current) / float(prior) - 1) * 100
    return "flat vs last quarter" if abs(pct) < 0.5 else f"{pct:+.0f}% vs last quarter"


def _day(d: Any) -> str:
    ts = pd.Timestamp(d)
    return f"{ts.strftime('%b')} {ts.day}, {ts.year}"


# --------------------------------------------------------------------------------------------- building


@dataclass
class Qbr:
    """Everything both documents need, built once. Render with :func:`qbr_markdown`, :func:`qbr_html` and
    :func:`prep_markdown`."""

    account_id: str
    account_name: str
    period: str  # e.g. "Q4 2026"
    as_of: date
    csm: str
    profile_label: str
    glance: list[dict[str, str]]
    measures: list[dict[str, Any]]  # every customer-facing measure with data, in slide order
    wins: list[dict[str, Any]]
    opportunities: list[dict[str, Any]]
    success_plan: list[dict[str, str]]
    timeline: list[dict[str, str]]
    history: list[dict[str, Any]]  # [{metric, label, unit, lower_is_better, points: [(quarter, value)]}]
    prep: dict[str, Any] = field(default_factory=dict)
    note: str = ""

    @property
    def slug(self) -> str:
        name = re.sub(r"[^a-z0-9]+", "-", self.account_name.lower()).strip("-")
        safe_id = re.sub(r"[^A-Za-z0-9_-]+", "-", self.account_id)
        return f"{safe_id}_{name}"[:80] if name else safe_id


def find_account(result: ScoreResult, key: str) -> pd.Series:
    """The scored row for an account ID, or a unique (case-insensitive) account name."""
    a = result.accounts
    key = str(key).strip()
    hit = a[a["account_id"].astype(str) == key]
    if hit.empty and "account_name" in a.columns:
        names = a["account_name"].astype(str).str.strip().str.lower()
        hit = a[names == key.lower()]
        if len(hit) > 1:
            ids = ", ".join(hit["account_id"].astype(str).head(5))
            raise QbrError(f"More than one account is named {key!r} ({ids}); use the account ID")
    if hit.empty:
        raise QbrError(f"No account {key!r} in the scored book")
    return hit.iloc[0]


def _book_row(book: pd.DataFrame, result: ScoreResult, account_id: str) -> tuple[pd.Series, pd.Series]:
    """The account's raw fields and its 0-100 measure scores (the scorecard is indexed like the book)."""
    if len(book) != len(result.scorecard.measure_scores):
        raise QbrError("Pass the same book that was scored: its rows don't line up with the scorecard")
    pos = np.flatnonzero(book["account_id"].astype(str).to_numpy() == account_id)
    if len(pos) == 0:
        raise QbrError(f"Account {account_id} isn't in the book that was scored")
    idx = book.index[int(pos[0])]
    return book.loc[idx], result.scorecard.measure_scores.loc[idx]


def _status(score: float) -> str:
    if score >= WIN_SCORE:
        return "win"
    if score < OPPORTUNITY_SCORE:
        return "opportunity"
    return "steady"


def _customer_measures(rec: pd.Series, scores: pd.Series, cfg: QbrConfig) -> list[dict[str, Any]]:
    out = []
    for order, (name, m) in enumerate(cfg.measures.items()):
        if _missing(rec.get(name)):
            continue
        s = _num(scores.get(name))
        if s is None and m["section"] != "partnership":
            continue  # the profile doesn't score this measure, so the deck can't call it strong or weak
        status = "steady" if s is None else _status(s)
        if status == "opportunity" and not m.get("opportunity"):
            status = "steady"
        out.append(
            {
                "name": name,
                "label": m["label"],
                "section": m["section"],
                "value": format_value(name, m["unit"], rec, m["label"]),
                "score": None if s is None else round(s, 1),
                "status": status,
                "text": "" if status == "steady" else str(m.get(status, "")),
                "goal": m.get("goal", ""),
                "owner": m.get("owner", "Together"),
                "order": order,
            }
        )
    section_order = list(SECTIONS)
    out.sort(key=lambda x: (section_order.index(x["section"]), x["order"]))
    return out


def _glance(rec: pd.Series, profile: str, cfg: QbrConfig) -> list[dict[str, str]]:
    out = []
    for h in cfg.headline.get(profile, []):
        cur = rec.get(h["current"])
        if _missing(cur):
            continue
        prior = rec.get(h["prior"]) if h.get("prior") else None
        out.append(
            {
                "label": str(h["label"]),
                "value": format_value(h["current"], h["unit"], rec, h["label"]),
                "change": _change(cur, prior),
            }
        )
    return out


def _history(history: pd.DataFrame | None, account_id: str, profile: str, cfg: QbrConfig, as_of: date) -> list:
    if history is None or history.empty:
        return []
    mine = history[(history["account_id"] == account_id) & (history["quarter"] <= quarter_label(as_of))]
    if mine.empty:
        return []
    labels = {
        str(h["history"]): (str(h.get("history_label") or h["label"]), str(h["unit"]), False)
        for h in cfg.headline.get(profile, [])
        if h.get("history")
    }
    labels = {**labels, **{k: v for k, v in HISTORY_DEFAULTS.items() if k not in labels}}
    out = []
    for metric, rows in mine.groupby("metric", sort=False):
        rows = rows.drop_duplicates("quarter", keep="last").sort_values("quarter").tail(4)
        if len(rows) < 2:
            continue
        label, unit, lower = labels.get(str(metric), (str(metric).replace("_", " ").capitalize(), "number", False))
        out.append(
            {
                "metric": str(metric),
                "label": label,
                "unit": unit,
                "lower_is_better": lower,
                "points": [(str(q), float(v)) for q, v in zip(rows["quarter"], rows["value"], strict=True)],
            }
        )
    known = list(labels)
    out.sort(key=lambda h: known.index(h["metric"]) if h["metric"] in known else len(known))
    return out


def _due(as_of: date, renewal: pd.Timestamp | None) -> pd.Timestamp:
    """When next quarter's goals fall due: end of next quarter, or two weeks before an earlier renewal."""
    start = pd.Timestamp(as_of)
    due = quarter_end(start + pd.offsets.QuarterBegin(startingMonth=1))
    if renewal is not None and not pd.isna(renewal) and renewal - pd.Timedelta(days=14) < due:
        due = renewal - pd.Timedelta(days=14)
    return max(due, start + pd.Timedelta(days=14))


def _success_plan(opps: list[dict[str, Any]], as_of: date, renewal: pd.Timestamp | None) -> list[dict[str, str]]:
    due = _day(_due(as_of, renewal))
    plan = [{"goal": o["goal"], "owner": o["owner"], "due": due} for o in opps]
    if not plan:
        plan.append(
            {
                "goal": "Agree the outcomes you want next quarter and how we'll measure them",
                "owner": "Together",
                "due": due,
            }
        )
    check_in = pd.Timestamp(as_of) + pd.Timedelta(days=45)
    if renewal is None or pd.isna(renewal) or check_in < renewal:
        plan.append({"goal": "Mid-quarter check-in on this plan", "owner": "Together", "due": _day(check_in)})
    return plan


def _timeline(as_of: date, renewal: pd.Timestamp | None, days_to_renewal: float) -> list[dict[str, str]]:
    today = pd.Timestamp(as_of)
    steps: list[tuple[pd.Timestamp, str, str]] = [
        (today, _day(today), "This review: agree next quarter's success plan")
    ]
    if renewal is not None and not pd.isna(renewal):
        if days_to_renewal < 0:
            steps.append((today, "Now", "Complete the renewal, which is in progress"))
        else:
            check_in = today + pd.Timedelta(days=45)
            planning = renewal - pd.Timedelta(days=60)
            if check_in < renewal - pd.Timedelta(days=14):
                steps.append((check_in, _day(check_in), "Mid-quarter check-in on the success plan"))
            what = "Renewal planning: review results and the next term together"
            if planning > today + pd.Timedelta(days=7):
                steps.append((planning, _day(planning), what))
            else:
                steps.append((today + pd.Timedelta(days=1), "Next two weeks", what))
            steps.append((renewal, _day(renewal), "Renewal date"))
    steps.sort(key=lambda s: s[0])
    return [{"when": w, "what": x} for _, w, x in steps]


def _holds(value: Any, when: Any) -> bool:
    if _missing(value):
        return False
    x = float(value)
    if isinstance(when, bool):
        return (x >= 0.5) is when
    m = re.fullmatch(r"\s*(>=|<=|>|<|==)\s*(-?[\d.]+)\s*", str(when))
    if not m:
        raise QbrError(f"internal_only 'when' must be true, false or a comparison like '> 0'; got {when!r}")
    op, limit = m.group(1), float(m.group(2))
    return {
        ">=": x >= limit,
        "<=": x <= limit,
        ">": x > limit,
        "<": x < limit,
        "==": x == limit,
    }[op]


def _care_notes(rec: pd.Series, cfg: QbrConfig) -> list[str]:
    notes = []
    for name, rule in cfg.internal_only.items():
        if not rule.get("note") or "when" not in rule:
            continue
        segments = rule.get("segments")
        if segments and str(rec.get("segment", "")) not in segments:
            continue
        v = rec.get(name)
        if _holds(v, rule["when"]):
            x = _num(v)
            shown = "" if x is None else f"{x:,.0f}"
            notes.append(str(rule["note"]).replace("{value}", shown))
    return notes


def _questions(row: pd.Series, opps: list[dict[str, Any]], cfg: QbrConfig) -> list[str]:
    out: list[str] = []
    for a in row.get("alerts") or []:
        q = cfg.questions.get(str(a.get("id")))
        if q and q not in out:
            out.append(q)
    for o in opps:
        if len(out) >= MIN_QUESTIONS:
            break
        out.append(f"{o['label']} ({o['value']}): what's behind it on their side, and what would help?")
    return out[:MAX_QUESTIONS]


def _pct(x: Any) -> str:
    return "n/a" if _missing(x) else f"{float(x):.0%}"


def _prep(row: pd.Series, rec: pd.Series, opps: list[dict[str, Any]], cfg: QbrConfig, as_of: date) -> dict:
    days = float(row.get("days_to_renewal", np.nan))
    renewal = row.get("renewal_date")
    if _missing(days):
        when = "renewal date unknown"
    elif days < 0:
        when = f"renewal was due {_day(renewal)}, {abs(days):.0f} days overdue"
    else:
        when = f"renews {_day(renewal)}, in {days:.0f} days"
    return {
        "tier": str(row.get("risk_tier", "")),
        "tier_reason": str(row.get("tier_reason", "") or ""),
        "churn": _pct(row.get("churn_probability")),
        "downsell": _pct(row.get("contraction_probability")),
        "expected_loss": fmt_money(float(row.get("expected_arr_loss", 0) or 0)),
        "arr": fmt_money(float(row.get("arr", 0) or 0)),
        "when": when,
        "act_by": act_by_label(row.get("act_by"), days if not _missing(days) else 0.0, as_of),
        "health": f"{row.get('health_score')} ({row.get('health_band')}, {row.get('confidence')} confidence)",
        "watermelon": bool(row.get("watermelon", False)),
        "drivers": [f"{d['label']}: {d['value']}" for d in (row.get("risk_drivers") or [])],
        "alerts": [str(a["message"]) for a in (row.get("alerts") or [])],
        "favor": [f"{d['label']}: {d['value']}" for d in (row.get("protective_factors") or [])],
        "play": str(row.get("save_play", "") or ""),
        "motion": str(row.get("play_motion", "") or ""),
        "owner": str(row.get("play_owner", "") or ""),
        "talk_track": str(row.get("play_talk_track", "") or ""),
        "exit_criteria": str(row.get("play_exit_criteria", "") or ""),
        "supporting": [str(s) for s in (row.get("supporting_plays") or [])],
        "questions": _questions(row, opps, cfg),
        "care": _care_notes(rec, cfg),
        "deck_focus": [o["label"] for o in opps],
    }


def build_qbr(
    result: ScoreResult,
    book: pd.DataFrame,
    account: str,
    *,
    history: pd.DataFrame | None = None,
    config: QbrConfig | None = None,
    note: str = "",
) -> Qbr:
    """Build the QBR for one account (ID or exact name) from a scored book."""
    cfg = config or load_qbr_config()
    row = find_account(result, account)
    account_id = str(row["account_id"])
    rec, scores = _book_row(book, result, account_id)
    as_of = pd.Timestamp(result.summary["as_of"]).date()
    profile = str(result.summary.get("profile", result.config.profile))
    measures = _customer_measures(rec, scores, cfg)
    wins = sorted((m for m in measures if m["status"] == "win"), key=lambda m: -(m["score"] or 0))[:MAX_WINS]
    opps = sorted((m for m in measures if m["status"] == "opportunity"), key=lambda m: m["score"] or 0)
    opps = opps[:MAX_OPPORTUNITIES]
    renewal = pd.Timestamp(row["renewal_date"]) if not _missing(row.get("renewal_date")) else None
    days = float(row.get("days_to_renewal", np.nan))
    ts = pd.Timestamp(as_of)
    return Qbr(
        account_id=account_id,
        account_name=str(row.get("account_name") or account_id),
        period=f"Q{(ts.month - 1) // 3 + 1} {ts.year}",
        as_of=as_of,
        csm=str(row.get("csm_owner") or "") if not _missing(row.get("csm_owner")) else "",
        profile_label=str(result.summary.get("profile_label", "")),
        glance=_glance(rec, profile, cfg),
        measures=measures,
        wins=wins,
        opportunities=opps,
        success_plan=_success_plan(opps, as_of, renewal),
        timeline=_timeline(as_of, renewal, days if not _missing(days) else 0.0),
        history=_history(history, account_id, profile, cfg, as_of),
        prep=_prep(row, rec, opps, cfg, as_of),
        note=note,
    )


# -------------------------------------------------------------------------------------------- rendering

AGENDA = [
    "Where things stand",
    "What's working",
    "Where we see more value",
    "Support review",
    "Next quarter's success plan",
    "Timeline and next steps",
]


def _support(q: Qbr) -> list[dict[str, Any]]:
    return [m for m in q.measures if m["section"] == "support"]


def _renewal_line(q: Qbr) -> str:
    for step in q.timeline:
        if step["what"] == "Renewal date":
            return f"Renewal date: {step['when']}"
    return ""


def qbr_markdown(q: Qbr) -> str:
    """The customer-facing deck as Markdown, one section per slide."""
    lines = [f"# {q.account_name}: {q.period} business review", ""]
    byline = f"Prepared {_day(q.as_of)}" + (f" by {q.csm}" if q.csm else "")
    lines += [byline, ""]
    if q.note:
        lines += [f"_{q.note}_", ""]
    lines += ["## Agenda", "", *[f"{i}. {a}" for i, a in enumerate(AGENDA, 1)], ""]

    lines += ["## Where things stand", ""]
    for g in q.glance:
        lines.append(f"- **{g['label']}:** {g['value']}" + (f" ({g['change']})" if g["change"] else ""))
    tenure = next((m for m in q.measures if m["name"] == "tenure_months"), None)
    if tenure:
        lines.append(f"- **Partners for:** {tenure['value']}")
    if _renewal_line(q):
        lines.append(f"- **{_renewal_line(q).split(': ')[0]}:** {_renewal_line(q).split(': ', 1)[1]}")
    lines.append("")
    if q.history:
        quarters = sorted({p[0] for h in q.history for p in h["points"]})
        lines += ["### The last four quarters", ""]
        lines.append("| | " + " | ".join(quarters) + " |")
        lines.append("|---|" + "---:|" * len(quarters))
        for h in q.history:
            vals = dict(h["points"])
            cells = [_number(vals[k], h["unit"]) if k in vals else "" for k in quarters]
            lines.append(f"| {h['label']} | " + " | ".join(cells) + " |")
        lines.append("")
    shown = [m for m in q.measures if m["section"] not in ("support", "partnership")]
    if shown:
        lines += ["### The numbers", "", "| Measure | Now | |", "|---|---|---|"]
        for m in shown:
            lines.append(f"| {m['label']} | {m['value']} | {STATUS_WORDS[m['status']]} |")
        lines.append("")

    lines += ["## What's working", ""]
    if q.wins:
        lines += [f"- **{m['label']}:** {m['value']}. {m['text']}" for m in q.wins]
    else:
        lines.append("- We'll use this review to agree what success looks like and how we measure it.")
    lines.append("")

    lines += ["## Where we see more value", ""]
    if q.opportunities:
        lines += [f"- **{m['label']}:** {m['value']}. {m['text']}" for m in q.opportunities]
    else:
        lines.append("- Everything we measure is on track. Let's talk about what you'd like to achieve next.")
    lines.append("")

    support = _support(q)
    lines += ["## Support review", ""]
    if support:
        lines += ["| Measure | This quarter | |", "|---|---|---|"]
        lines += [f"| {m['label']} | {m['value']} | {STATUS_WORDS[m['status']]} |" for m in support]
        follow = [m for m in support if m["status"] == "opportunity"]
        if follow:
            lines += ["", *[f"- {m['text']}" for m in follow]]
    else:
        lines.append("- No support data for this quarter.")
    lines.append("")

    lines += ["## Next quarter's success plan", "", "| Goal | Owner | By |", "|---|---|---|"]
    lines += [f"| {p['goal']} | {p['owner']} | {p['due']} |" for p in q.success_plan]
    lines.append("")
    lines += ["## Timeline and next steps", ""]
    lines += [f"- **{s['when']}:** {s['what']}" for s in q.timeline]
    lines.append("")
    return "\n".join(lines)


def prep_markdown(q: Qbr) -> str:
    """The internal prep sheet: never send it to the customer."""
    p = q.prep
    lines = [
        f"# QBR prep: {q.account_name} ({q.account_id})",
        "",
        "> **Internal. Do not share with the customer.** The deck (qbr.md, qbr.html) is the customer version.",
        "",
        "## Where the renewal stands",
        "",
        f"- **Tier:** {p['tier']}" + (f" (set by {p['tier_reason']})" if p["tier_reason"] else ""),
        f"- **Churn odds:** {p['churn']}; **downsell odds:** {p['downsell']}; **expected loss:** "
        f"{p['expected_loss']} of {p['arr']} ARR",
        f"- **Renewal:** {p['when']}; **act by:** {p['act_by']}",
        f"- **Health score:** {p['health']}",
    ]
    if p["watermelon"]:
        lines.append("- **Watermelon:** green on the scorecard, high risk in the model. Don't let a good deck hide it.")
    lines.append("")
    if p["drivers"] or p["alerts"]:
        lines += ["## Why", ""]
        lines += [f"- {d}" for d in p["drivers"]]
        lines += [f"- Alert: {a}" for a in p["alerts"]]
        lines.append("")
    if p["favor"]:
        lines += ["**Working in their favor:** " + "; ".join(p["favor"]), ""]
    if p["play"]:
        lines += [f"## The play behind this meeting: {p['play']}", ""]
        meta = [x for x in (p["motion"], p["owner"]) if x]
        if meta:
            lines += [f"{' | '.join(meta)}", ""]
        if p["exit_criteria"]:
            lines += [f"**Done when:** {p['exit_criteria']}", ""]
        if p["talk_track"]:
            lines += [f"**Talk track:** {p['talk_track']}", ""]
        if p["supporting"]:
            lines += ["**Supporting plays:** " + "; ".join(p["supporting"]), ""]
    if p["questions"]:
        lines += ["## Questions to ask", "", *[f"{i}. {x}" for i, x in enumerate(p["questions"], 1)], ""]
    if p["care"]:
        lines += ["## Handle with care (off the slides)", "", *[f"- {x}" for x in p["care"]], ""]
    if p["deck_focus"]:
        lines += ["## What the deck raises", ""]
        lines.append("The deck names these as focus areas, so be ready to talk to them: " + ", ".join(p["deck_focus"]))
        lines.append("")
    return "\n".join(lines)


CSS = """
:root{--ink:#0f2a44;--muted:#5b6b7c;--teal:#12a39a;--amber:#c27c0e;--line:#dbe3ea;--bg:#f4f7fa}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:16px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
.slide{background:#fff;max-width:1100px;margin:24px auto;padding:48px 56px;border-radius:10px;
box-shadow:0 1px 3px rgba(15,42,68,.12);min-height:560px;position:relative}
.slide h2{margin:0 0 24px;font-size:28px}.slide h3{margin:28px 0 12px;font-size:18px;color:var(--muted)}
.title{background:var(--ink);color:#fff;display:flex;flex-direction:column;justify-content:center}
.title h1{font-size:44px;margin:0 0 12px}.title p{margin:4px 0;color:#c9d6e2;font-size:18px}
.bar{position:absolute;left:0;top:0;bottom:0;width:8px;background:var(--teal);border-radius:10px 0 0 10px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:16px}
.tile{border:1px solid var(--line);border-radius:8px;padding:16px}.tile .k{color:var(--muted);font-size:14px}
.tile .v{font-size:24px;font-weight:600;margin-top:4px}.tile .c{font-size:13px;color:var(--muted)}
table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:10px 8px;border-bottom:1px solid var(--line)}
th{color:var(--muted);font-weight:600;font-size:14px}
.pill{display:inline-block;padding:2px 10px;border-radius:999px;font-size:13px;font-weight:600}
.win{background:#e3f5f3;color:#0b7a73}.steady{background:#eef2f6;color:var(--muted)}
.opportunity{background:#fdf1de;color:var(--amber)}
.cards{display:grid;gap:14px}.card{border-left:4px solid var(--teal);padding:8px 16px;background:#f8fbfc}
.card.opp{border-color:var(--amber)}.card b{display:block}.card span{color:var(--muted)}
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:20px}
.chart .k{font-weight:600;margin-bottom:6px}
ol.agenda{font-size:22px;line-height:2}.note{color:var(--muted);font-size:13px;position:absolute;bottom:16px;right:24px}
.steps{list-style:none;padding:0;margin:0}
.steps li{display:flex;gap:24px;padding:14px 0;border-bottom:1px solid var(--line)}
.steps .w{min-width:160px;font-weight:600}
@media print{body{background:#fff}.chart,.tile,.card{break-inside:avoid}
.slide{box-shadow:none;margin:0;border-radius:0;page-break-after:always;
min-height:auto;max-width:none}@page{size:landscape;margin:12mm}}
@media (max-width:700px){.slide{padding:28px 20px;margin:12px}.title h1{font-size:30px}}
"""


def _e(x: Any) -> str:
    return html.escape(str(x))


def _bars(h: dict[str, Any]) -> str:
    """A small inline SVG bar chart of one metric over the quarters."""
    pts = h["points"]
    w, ht, pad = 300, 150, 24
    top = max(v for _, v in pts) or 1.0
    bw = (w - pad * 2) / len(pts)
    parts = [f'<svg viewBox="0 0 {w} {ht + 44}" width="100%" role="img" aria-label="{_e(h["label"])} by quarter">']
    # Text styling sits on the elements themselves so the chart reads the same in any renderer.
    text = 'font-family="sans-serif" font-size="12" fill="#5b6b7c" text-anchor="middle"'
    for i, (quarter, v) in enumerate(pts):
        bh = max(2.0, (v / top) * ht) if top > 0 else 2.0
        x = pad + i * bw + bw * 0.15
        y = ht - bh + 20
        last = i == len(pts) - 1
        fill = "#12a39a" if last else "#9fc9d6"
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw * 0.7:.1f}" height="{bh:.1f}" rx="3" fill="{fill}"/>')
        parts.append(f'<text x="{x + bw * 0.35:.1f}" y="{y - 5:.1f}" {text}>{_e(_number(v, h["unit"]))}</text>')
        parts.append(f'<text x="{x + bw * 0.35:.1f}" y="{ht + 38}" {text}>{_e(quarter)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _slide(body: str, cls: str = "", note: str = "") -> str:
    n = f'<div class="note">{_e(note)}</div>' if note else ""
    return f'<section class="slide {cls}"><div class="bar"></div>{body}{n}</section>'


def _measure_table(items: list[dict[str, Any]], head: str) -> str:
    rows = "".join(
        f"<tr><td>{_e(m['label'])}</td><td>{_e(m['value'])}</td>"
        f'<td><span class="pill {m["status"]}">{STATUS_WORDS[m["status"]]}</span></td></tr>'
        for m in items
    )
    return f"<table><tr><th>Measure</th><th>{_e(head)}</th><th></th></tr>{rows}</table>"


def qbr_html(q: Qbr) -> str:
    """The customer-facing deck as one self-contained HTML page: slide-sized sections, print to PDF."""
    note = q.note
    byline = f"Prepared {_day(q.as_of)}" + (f" by {q.csm}" if q.csm else "")
    slides = [
        f'<section class="slide title"><h1>{_e(q.account_name)}</h1><p>{_e(q.period)} business review</p>'
        f"<p>{_e(byline)}</p>" + (f"<p>{_e(note)}</p>" if note else "") + "</section>",
        _slide(
            "<h2>Agenda</h2><ol class='agenda'>" + "".join(f"<li>{_e(a)}</li>" for a in AGENDA) + "</ol>", note=note
        ),
    ]

    tiles = [(g["label"], g["value"], g["change"]) for g in q.glance]
    tenure = next((m for m in q.measures if m["name"] == "tenure_months"), None)
    if tenure:
        tiles.append(("Partners for", tenure["value"], ""))
    if _renewal_line(q):
        tiles.append(("Renewal date", _renewal_line(q).split(": ", 1)[1], ""))
    body = "<h2>Where things stand</h2><div class='tiles'>" + "".join(
        f"<div class='tile'><div class='k'>{_e(k)}</div><div class='v'>{_e(v)}</div>"
        + (f"<div class='c'>{_e(c)}</div>" if c else "")
        + "</div>"
        for k, v, c in tiles
    )
    body += "</div>"
    shown = [m for m in q.measures if m["section"] not in ("support", "partnership")]
    if shown:
        body += "<h3>The numbers</h3>" + _measure_table(shown, "Now")
    slides.append(_slide(body, note=note))

    if q.history:
        charts = "".join(f"<div class='chart'><div class='k'>{_e(h['label'])}</div>{_bars(h)}</div>" for h in q.history)
        slides.append(_slide(f"<h2>The last four quarters</h2><div class='charts'>{charts}</div>", note=note))

    wins = (
        "".join(
            f"<div class='card'><b>{_e(m['label'])}: {_e(m['value'])}</b><span>{_e(m['text'])}</span></div>"
            for m in q.wins
        )
        or "<div class='card'><b>Defining success</b><span>We'll use this review to agree what success looks like "
        "and how we measure it.</span></div>"
    )
    slides.append(_slide(f"<h2>What's working</h2><div class='cards'>{wins}</div>", note=note))
    opps = (
        "".join(
            f"<div class='card opp'><b>{_e(m['label'])}: {_e(m['value'])}</b><span>{_e(m['text'])}</span></div>"
            for m in q.opportunities
        )
        or "<div class='card'><b>On track</b><span>Everything we measure is on track. Let's talk about what you'd "
        "like to achieve next.</span></div>"
    )
    slides.append(_slide(f"<h2>Where we see more value</h2><div class='cards'>{opps}</div>", note=note))

    support = _support(q)
    sbody = "<h2>Support review</h2>"
    if support:
        sbody += _measure_table(support, "This quarter")
        follow = [m for m in support if m["status"] == "opportunity"]
        if follow:
            sbody += "<div class='cards' style='margin-top:20px'>" + "".join(
                f"<div class='card opp'><span>{_e(m['text'])}</span></div>" for m in follow
            )
            sbody += "</div>"
    else:
        sbody += "<p>No support data for this quarter.</p>"
    slides.append(_slide(sbody, note=note))

    rows = "".join(
        f"<tr><td>{_e(p['goal'])}</td><td>{_e(p['owner'])}</td><td>{_e(p['due'])}</td></tr>" for p in q.success_plan
    )
    slides.append(
        _slide(
            f"<h2>Next quarter's success plan</h2><table><tr><th>Goal</th><th>Owner</th><th>By</th></tr>{rows}</table>",
            note=note,
        )
    )
    steps = "".join(f"<li><span class='w'>{_e(s['when'])}</span><span>{_e(s['what'])}</span></li>" for s in q.timeline)
    slides.append(_slide(f"<h2>Timeline and next steps</h2><ul class='steps'>{steps}</ul>", note=note))
    title = f"{q.account_name}: {q.period} business review"
    return (
        f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width,initial-scale=1"><title>{_e(title)}</title>'
        f"<style>{CSS}</style></head><body>{''.join(slides)}</body></html>"
    )


def write_qbr(q: Qbr, out_dir: str | Path) -> dict[str, Path]:
    """Write qbr.md, qbr.html and prep.md into ``out_dir/<account_id>_<name>/``."""
    folder = Path(out_dir) / q.slug
    folder.mkdir(parents=True, exist_ok=True)
    paths = {"deck_md": folder / "qbr.md", "deck_html": folder / "qbr.html", "prep": folder / "prep.md"}
    paths["deck_md"].write_text(qbr_markdown(q), encoding="utf-8")
    paths["deck_html"].write_text(qbr_html(q), encoding="utf-8")
    paths["prep"].write_text(prep_markdown(q), encoding="utf-8")
    return paths


def default_accounts(result: ScoreResult, top: int) -> list[str]:
    """The top ``top`` accounts by priority."""
    return [str(x) for x in result.accounts["account_id"].head(max(0, top))]


__all__ = [
    "Qbr",
    "QbrConfig",
    "QbrError",
    "build_qbr",
    "default_accounts",
    "find_account",
    "load_history",
    "load_qbr_config",
    "missing_questions",
    "prep_markdown",
    "qbr_html",
    "qbr_markdown",
    "quarter_label",
    "validate_history",
    "write_qbr",
]
