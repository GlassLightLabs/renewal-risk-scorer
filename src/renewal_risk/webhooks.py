"""Renewal events for Zapier (or any webhook tool): the moments worth acting on, as flat JSON.

The scorer, the expansion finder and the forecast already decide what matters. This module turns those decisions
into small, self-describing events that a no-code tool can route without a line of code: post a Slack alert,
create a CRM task, open an expansion deal, email a CSM their week.

============================  ======================================================================  ===========
event_type                    when it fires                                                           command
============================  ======================================================================  ===========
``risk.escalated``            an account moved up into critical or high since the last run, or got   score, demo
                              new alerts while it sits there (needs ``--previous``)
``renewal.needs_plan``        a renewal inside 90 days (overdue included) above the low tier; with   score, demo
                              ``--previous``, only the ones that just entered that window
``worklist.digest``           one per CSM: their accounts to act on in the next 30 days               score, demo
``risk.summary``              one per run: the book, the forecast and what changed, in a few lines    score, demo
``expansion.ready``           an expansion target from the expansion finder                           expand
``forecast.summary``          one per run: commit, most likely and best case by quarter, GRR and NRR  forecast
============================  ======================================================================  ===========

Design choices, so the Zap stays simple:

* **Flat.** Zapier flattens nested JSON into ``parent__child`` keys, so every field a Zap maps sits at the top
  level. Lists come twice: as a list (for Looping by Zapier) and as ready-to-paste text (``*_text``).
* **Ready to use.** Each event carries a one-line ``message`` for Slack or Teams, and account events carry
  ``crm_task_subject``, ``crm_task_body`` and ``crm_task_due_date`` (deals: ``crm_deal_*``), so most Zaps need
  no Formatter step.
* **One request per event.** Each event is its own POST, so one Zap run handles one account and a failed POST is
  retried alone. (Zapier also runs once per object when a request holds a top-level array.)
* **Stable IDs.** ``event_id`` is a hash of what the event is about, not of when it ran: the same renewal needing
  a plan has the same ID every week. A Zap can look it up (in Storage by Zapier, or in the CRM) to skip repeats.
* **Capped.** A first run on a large book could open hundreds of CRM tasks, so a run sends at most
  ``max_events`` (100 by default), summaries first, then the largest expected losses. Every event, sent or not,
  is written to ``events.jsonl``.

Delivery uses only the standard library: https only, one JSON object per POST, retries with backoff on 429 and
5xx (honouring ``Retry-After``), as Zapier's webhook help asks. A webhook URL is a secret, so it is never printed.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta, timezone
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from .pipeline import PLAN_NOW_DAYS, ScoreResult, act_by_label, fmt_money
from .worklists import build_worklists

if TYPE_CHECKING:  # pragma: no cover
    from .expansion import ExpansionPlan
    from .forecast import Forecast

SCHEMA_VERSION = "1"
SOURCE = "renewal-risk-scorer"
URL_ENV = "RENEWAL_RISK_WEBHOOK_URL"
TOKEN_ENV = "RENEWAL_RISK_WEBHOOK_TOKEN"
DEFAULT_MAX_EVENTS = 100
TIER_ORDER = ("critical", "high", "watch", "low")

EVENT_TYPES: dict[str, str] = {
    "risk.escalated": "An account moved up into a high-risk tier, or got new alerts while in one, since the last run",
    "renewal.needs_plan": "A renewal inside 90 days (overdue included) sits above the low tier",
    "worklist.digest": "One per CSM: the accounts to act on in the next 30 days, in priority order",
    "risk.summary": "One per scoring run: the book, the GRR forecast and what changed since the last run",
    "expansion.ready": "An expansion target from the expansion finder, sized and weighted, ready for a CRM deal",
    "forecast.summary": "One per forecast run: commit, most likely and best case by quarter, as GRR and NRR",
}
SCORE_EVENTS = ("risk.summary", "risk.escalated", "renewal.needs_plan", "worklist.digest")
EXPAND_EVENTS = ("expansion.ready",)
FORECAST_EVENTS = ("forecast.summary",)
# Order used when a run has more events than it may send: summaries always go, then the urgent account events.
SEND_ORDER: tuple[str, ...] = (
    "risk.summary",
    "forecast.summary",
    "risk.escalated",
    "renewal.needs_plan",
    "expansion.ready",
    "worklist.digest",
)

# Book columns copied onto account events when present, so a Zap can route by email or match a CRM record by ID.
PASSTHROUGH_FIELDS = ("csm_email", "owner_email", "crm_account_id", "crm_owner_id")


class WebhookError(ValueError):
    """A webhook setting or delivery problem a person can act on. Never carries the URL."""


@dataclass(frozen=True)
class EventOptions:
    """What to build. The defaults match the report: critical and high escalate, 90 days needs a plan."""

    types: tuple[str, ...] | None = None  # None: every type the command can build
    escalate_tiers: tuple[str, ...] = ("critical", "high")
    plan_days: int = PLAN_NOW_DAYS
    expansion_statuses: tuple[str, ...] = ("target",)
    extra_fields: tuple[str, ...] = ()
    test: bool = False
    generated_at: datetime | None = None

    def wants(self, event_type: str) -> bool:
        return self.types is None or event_type in self.types


# -- small helpers ------------------------------------------------------------------------------------------


def _missing(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    try:
        return bool(pd.isna(v)) if not isinstance(v, (list, tuple, dict, set)) else False
    except (TypeError, ValueError):
        return False


def _plain(v: Any) -> Any:
    """A JSON-friendly scalar: numpy numbers to Python, NaN to None, timestamps to ISO dates."""
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if _missing(v):
        return None
    if isinstance(v, (pd.Timestamp, datetime)):
        return v.date().isoformat() if v.time() == datetime.min.time() else v.isoformat()
    if isinstance(v, date):
        return v.isoformat()
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, float):
        return round(v, 4)
    return v


def _day(v: Any) -> str | None:
    if _missing(v):
        return None
    try:
        return pd.Timestamp(v).date().isoformat()
    except (TypeError, ValueError):
        return None


def _long_day(iso: str | None) -> str:
    if not iso:
        return "no date"
    d = date.fromisoformat(iso)
    return f"{d:%b} {d.day}, {d.year}"


def _money(v: Any) -> float | None:
    return None if _missing(v) else round(float(v), 2)


def _str(v: Any) -> str | None:
    return None if _missing(v) or str(v).strip() == "" else str(v)


def _list(v: Any) -> list[Any]:
    if _missing(v):
        return []
    if isinstance(v, (list, tuple)):
        return list(v)
    return [v]


def event_id(event_type: str, *parts: Any) -> str:
    """A stable ID from what the event is about: the same thing gives the same ID on every run."""
    raw = "|".join([event_type, *(str(p) for p in parts)])
    return "evt_" + hashlib.sha256(raw.encode()).hexdigest()[:20]


def _now(opts: EventOptions) -> str:
    t = opts.generated_at or datetime.now(timezone.utc)
    return t.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _envelope(event_type: str, key: Iterable[Any], summary: dict[str, Any], opts: EventOptions) -> dict[str, Any]:
    env: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "event_type": event_type,
        "event_id": event_id(event_type, *key),
        "source": SOURCE,
        "as_of": _day(summary.get("as_of")),
        "generated_at": _now(opts),
        "profile": summary.get("profile"),
        "profile_label": summary.get("profile_label"),
        "test": bool(opts.test),
    }
    return env


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


# -- account events ----------------------------------------------------------------------------------------


def with_book_fields(accounts: pd.DataFrame, book: pd.DataFrame | None, extra: Iterable[str] = ()) -> pd.DataFrame:
    """Scored tables keep only the scoring columns, so copy pass-through columns (CSM email, CRM ids, any
    --event-fields) back from the book by account_id."""
    if book is None or "account_id" not in book.columns or "account_id" not in accounts.columns:
        return accounts
    cols = [c for c in dict.fromkeys((*PASSTHROUGH_FIELDS, *extra)) if c in book.columns and c not in accounts.columns]
    if not cols:
        return accounts
    side = book[["account_id", *cols]].copy()
    side["account_id"] = side["account_id"].astype(str)
    side = side.drop_duplicates("account_id")
    out = accounts.copy()
    keys = out["account_id"].astype(str)
    for c in cols:
        out[c] = keys.map(side.set_index("account_id")[c]).to_numpy()
    return out


def account_fields(r: pd.Series, as_of: Any, extra: Iterable[str] = ()) -> dict[str, Any]:
    """Everything a Zap needs about one scored account, flat, plus ready-made CRM task text."""
    name = _str(r.get("account_name")) or str(r["account_id"])
    days = None if _missing(r.get("days_to_renewal")) else int(round(float(r["days_to_renewal"])))
    renewal = _day(r.get("renewal_date"))
    act_by = _day(r.get("act_by"))
    actions = [str(a) for a in _list(r.get("play_actions"))]
    alerts = [a for a in _list(r.get("alerts")) if isinstance(a, dict)]
    churn = None if _missing(r.get("churn_probability")) else float(r["churn_probability"])
    loss = _money(r.get("expected_arr_loss"))
    out: dict[str, Any] = {
        "account_id": str(r["account_id"]),
        "account_name": name,
        "segment": _str(r.get("segment")),
        "csm_owner": _str(r.get("csm_owner")),
        "rank": None if _missing(r.get("rank")) else int(r["rank"]),
        "arr": _money(r.get("arr")),
        "arr_display": fmt_money(float(r["arr"])) if not _missing(r.get("arr")) else None,
        "renewal_date": renewal,
        "days_to_renewal": days,
        "overdue": bool(days is not None and days < 0),
        "act_by": act_by,
        "act_by_label": (
            act_by_label(r["act_by"], float(r["days_to_renewal"]), as_of) if act_by and days is not None else None
        ),
        "risk_tier": _str(r.get("risk_tier")),
        "tier_reason": _str(r.get("tier_reason")),
        "churn_probability": None if churn is None else round(churn, 4),
        "churn_pct": None if churn is None else int(round(churn * 100)),
        "contraction_probability": _plain(r.get("contraction_probability")),
        "expected_arr_loss": loss,
        "expected_arr_loss_display": fmt_money(loss) if loss is not None else None,
        "health_score": _plain(r.get("health_score")),
        "watermelon": bool(r.get("watermelon")) if not _missing(r.get("watermelon")) else False,
        "top_reason": _str(r.get("top_reason")),
        "alert_ids": ",".join(str(a.get("id")) for a in alerts),
        "alerts_text": "; ".join(str(a.get("message")) for a in alerts),
        "high_severity_alerts": sum(1 for a in alerts if a.get("severity") == "high"),
        "save_play": _str(r.get("save_play")),
        "play_owner": _str(r.get("play_owner")),
        "next_step": actions[0] if actions else None,
        "play_steps_text": "\n".join(f"{i}. {a}" for i, a in enumerate(actions, 1)),
        "done_when": _str(r.get("play_exit_criteria")),
    }
    for col in (*PASSTHROUGH_FIELDS, *extra):
        if col in r.index and col not in out:
            out[col] = _plain(r.get(col))
    return out


def _task_text(f: dict[str, Any], headline: str) -> dict[str, Any]:
    """CRM task subject, body and due date: due on the act-by date, never in the past."""
    when = "renewal overdue" if f["overdue"] else f"renews {_long_day(f['renewal_date'])} ({f['days_to_renewal']} days)"
    lines = [
        headline,
        f"ARR {f['arr_display']}, {when}, risk tier {f['risk_tier']}, "
        f"churn odds {f['churn_pct']}%, expected loss {f['expected_arr_loss_display']}.",
    ]
    if f.get("top_reason"):
        lines.append(f"Why: {f['top_reason']}")
    if f.get("alerts_text"):
        lines.append(f"Alerts: {f['alerts_text']}")
    if f.get("save_play"):
        owner = f" ({f['play_owner']})" if f.get("play_owner") else ""
        lines.append(f"Play: {f['save_play']}{owner}")
    if f.get("play_steps_text"):
        lines.append("Steps:\n" + f["play_steps_text"])
    if f.get("done_when"):
        lines.append(f"Done when: {f['done_when']}")
    return {"crm_task_body": "\n".join(lines)}


def _due(f: dict[str, Any], as_of: str | None) -> str | None:
    days = [d for d in (f.get("act_by"), as_of) if d]
    return max(days) if days else None


def _ids(cell: Any) -> set[str]:
    if _missing(cell):
        return set()
    if isinstance(cell, (list, tuple, set)):
        return {str(x) for x in cell}
    return {x.strip() for x in str(cell).split(",") if x.strip()}


def _tier_rank(tier: str, order: list[str]) -> int:
    return order.index(tier) if tier in order else len(order)


def _tier_order(result: ScoreResult) -> list[str]:
    try:
        return [*(t.name for t in result.config.tiers), "low"]
    except AttributeError:
        return list(TIER_ORDER)


def escalation_events(
    result: ScoreResult, previous: pd.DataFrame, opts: EventOptions, *, previous_as_of: str | None = None
) -> list[dict[str, Any]]:
    """Accounts that moved up into an escalation tier, or picked up new alerts while in one, since ``previous``."""
    s, a = result.summary, result.accounts
    if a.empty or previous is None or previous.empty:
        return []
    order = _tier_order(result)
    before = previous.drop_duplicates("account_id").copy()
    before.index = before["account_id"].astype(str).str.strip()
    alerts_known = "alert_ids" in before.columns
    out: list[dict[str, Any]] = []
    for _, r in a.iterrows():
        tier, aid = str(r["risk_tier"]), str(r["account_id"])
        if tier not in opts.escalate_tiers or aid not in before.index:
            continue
        old = before.loc[aid]
        was = str(old["risk_tier"])
        fresh: list[dict[str, Any]] = []
        if _tier_rank(tier, order) < _tier_rank(was, order):
            kind = "tier_up"
        else:
            if not alerts_known:
                continue
            seen = _ids(old["alert_ids"])
            fresh = [x for x in _list(r.get("alerts")) if isinstance(x, dict) and str(x.get("id")) not in seen]
            if not fresh:
                continue
            kind = "new_alerts"
        f = account_fields(r, s["as_of"], opts.extra_fields)
        if kind == "tier_up":
            head = f"{f['account_name']} moved from {was} to {tier} risk"
        else:
            head = f"{f['account_name']} ({tier} risk) has {_plural(len(fresh), 'new alert')}"
        new_text = "; ".join(str(x.get("message")) for x in fresh)
        ev = _envelope("risk.escalated", (aid, tier, s.get("as_of")), s, opts)
        ev |= f
        ev |= {
            "escalation": kind,
            "previous_tier": was,
            "previous_as_of": _day(previous_as_of),
            "new_alert_ids": ",".join(str(x.get("id")) for x in fresh),
            "new_alerts_text": new_text,
            "message": (
                f"{head}: {f['expected_arr_loss_display']} expected loss on {f['arr_display']} ARR, "
                + ("renewal overdue" if f["overdue"] else f"renews {_long_day(f['renewal_date'])}")
                + (f". New: {new_text}" if kind == "new_alerts" else f". Why: {f['top_reason']}")
                + (f". Play: {f['save_play']}." if f.get("save_play") else ".")
            ),
            "crm_task_subject": (
                f"Renewal risk: {f['account_name']} is {tier} ({f['expected_arr_loss_display']} at risk)"
            ),
            "crm_task_due_date": _due(f, _day(s.get("as_of"))),
        }
        ev |= _task_text(f, head + ".")
        out.append(ev)
    return sorted(out, key=lambda e: -(e["expected_arr_loss"] or 0))


def _plan_scope(df: pd.DataFrame, days: int) -> pd.Series:
    d = pd.to_numeric(df["days_to_renewal"], errors="coerce")
    return (d <= days) & (df["risk_tier"].astype(str) != "low")


def needs_plan_events(
    result: ScoreResult, opts: EventOptions, *, previous: pd.DataFrame | None = None
) -> list[dict[str, Any]]:
    """Renewals inside ``plan_days`` above the low tier; with ``previous``, only those new to that list."""
    s, a = result.summary, result.accounts
    if a.empty:
        return []
    scope = a[_plan_scope(a, opts.plan_days)]
    if previous is not None and not previous.empty and {"days_to_renewal", "risk_tier"} <= set(previous.columns):
        was_in = set(previous.loc[_plan_scope(previous, opts.plan_days), "account_id"].astype(str).str.strip())
        scope = scope[~scope["account_id"].astype(str).isin(was_in)]
    out = []
    for _, r in scope.iterrows():
        f = account_fields(r, s["as_of"], opts.extra_fields)
        when = (
            "renewal overdue"
            if f["overdue"]
            else f"renews {_long_day(f['renewal_date'])}, {_plural(f['days_to_renewal'], 'day')} out"
        )
        head = f"{f['account_name']} {when}, {f['risk_tier']} risk, and needs a renewal plan"
        ev = _envelope("renewal.needs_plan", (f["account_id"], f["renewal_date"]), s, opts)
        ev |= f
        ev |= {
            "plan_window_days": opts.plan_days,
            "message": (
                f"{head}: {f['expected_arr_loss_display']} expected loss on {f['arr_display']} ARR. "
                f"Why: {f['top_reason']}." + (f" Play: {f['save_play']}." if f.get("save_play") else "")
            ),
            "crm_task_subject": f"Renewal plan: {f['account_name']} "
            + ("(overdue)" if f["overdue"] else f"renews {_long_day(f['renewal_date'])}"),
            "crm_task_due_date": _due(f, _day(s.get("as_of"))),
        }
        ev |= _task_text(f, head + ".")
        out.append(ev)
    return sorted(out, key=lambda e: (not e["overdue"], -(e["expected_arr_loss"] or 0)))


def worklist_events(result: ScoreResult, opts: EventOptions) -> list[dict[str, Any]]:
    """One digest per CSM with something to act on in the next month."""
    s, a = result.summary, result.accounts
    emails: dict[str, str] = {}
    for col in ("csm_email", "owner_email"):
        if col in a.columns and "csm_owner" in a.columns:
            for owner, mail in a[["csm_owner", col]].dropna().drop_duplicates("csm_owner").itertuples(index=False):
                emails.setdefault(str(owner).strip(), str(mail).strip())
    out = []
    for w in build_worklists(result):
        if not w["accounts"]:
            continue
        items = []
        lines = []
        for i, it in enumerate(w["items"], 1):
            item = {k: _plain(v) for k, v in it.items()}
            item["arr_display"] = fmt_money(float(it["arr"]))
            item["expected_arr_loss_display"] = fmt_money(float(it["expected_arr_loss"]))
            items.append(item)
            when = (
                "renewal overdue"
                if it["days_to_renewal"] < 0
                else ("act now" if it["act_by"] == "now" else f"act by {it['act_by']}")
            )
            lines.append(
                f"{i}. {it['account']} ({it['risk_tier']}, {when}, {item['expected_arr_loss_display']} at risk). "
                f"Next step: {it['next_step'] or it['why']}"
            )
        later = (
            f"Later: {_plural(w['later'], 'more account')} above the low tier, the next to act on by "
            f"{w['next_act_by']}."
            if w["later"]
            else ""
        )
        ev = _envelope("worklist.digest", (w["csm"], s.get("as_of")), s, opts)
        ev |= {
            "csm_owner": w["csm"],
            "csm_email": emails.get(w["csm"]),
            "accounts": w["accounts"],
            "critical_or_high": w["critical_or_high"],
            "arr": _money(w["arr"]),
            "expected_arr_loss": _money(w["expected_arr_loss"]),
            "expected_arr_loss_display": fmt_money(float(w["expected_arr_loss"])),
            "later_accounts": w["later"],
            "next_act_by": w["next_act_by"],
            "items": items,
            "items_text": "\n".join(lines),
            "later_text": later,
            "subject": f"Your renewals to act on: {_plural(w['accounts'], 'account')}, "
            f"{fmt_money(float(w['expected_arr_loss']))} at risk",
            "message": f"{w['csm']}: {_plural(w['accounts'], 'account')} to act on in the next 30 days "
            f"({w['critical_or_high']} critical or high), {fmt_money(float(w['expected_arr_loss']))} expected loss.",
        }
        out.append(ev)
    return out


def summary_event(result: ScoreResult, opts: EventOptions) -> dict[str, Any]:
    """The run in a few lines: book, forecast, the three biggest risks, what needs a plan and what changed."""
    s = result.summary
    fc = s.get("forecast") or {}
    tw = s.get("this_week") or {}
    plan = tw.get("plan_now") or {}
    ch = s.get("changes")
    ev = _envelope("risk.summary", (s.get("profile"), s.get("as_of")), s, opts)
    tiers = {f"{k}_accounts": int(v) for k, v in (s.get("accounts_by_tier") or {}).items()}
    for t in TIER_ORDER:
        tiers.setdefault(f"{t}_accounts", 0)
    ev |= {
        "accounts": int(s.get("accounts", 0)),
        "total_arr": _money(s.get("total_arr")),
        "total_arr_display": fmt_money(float(s.get("total_arr") or 0)),
        "expected_arr_loss": _money(s.get("expected_arr_loss")),
        "expected_arr_loss_display": fmt_money(float(s.get("expected_arr_loss") or 0)),
        **tiers,
        "watermelons": int(s.get("watermelons", 0)),
        "overdue_renewals": int(s.get("overdue_renewals", 0)),
        "forecast_renewals": int(fc.get("accounts") or 0),
        "expected_grr": _plain(fc.get("expected_grr")),
        "grr_p10": _plain(fc.get("grr_p10")),
        "grr_p90": _plain(fc.get("grr_p90")),
        "plan_now_accounts": int(plan.get("accounts", 0)),
        "plan_now_arr": _money(plan.get("arr", 0)),
        "plan_now_expected_arr_loss": _money(plan.get("expected_arr_loss", 0)),
        "top_accounts_text": "\n".join(
            f"{t['rank']}. {t['account']}: {fmt_money(float(t['expected_arr_loss']))} expected loss"
            for t in tw.get("top_accounts", [])
        ),
        "this_week_text": "\n".join(tw.get("lines", [])),
        "compared_to_previous": bool(ch),
        "previous_as_of": _day(ch.get("previous_as_of")) if ch else None,
        "moved_up": int(ch["moved_up"]) if ch else None,
        "moved_down": int(ch["moved_down"]) if ch else None,
        "accounts_with_new_alerts": ch.get("accounts_with_new_alerts") if ch else None,
        "changes_text": None,
        "message": f"{s.get('profile_label')} renewals as of {_long_day(_day(s.get('as_of')))}: "
        + " ".join(tw.get("lines", [])),
    }
    if ch:
        from .changes import headline

        ev["changes_text"] = headline(ch, fmt_money)
        ev["message"] += " " + ev["changes_text"]
    return ev


def score_events(
    result: ScoreResult,
    opts: EventOptions | None = None,
    *,
    previous: pd.DataFrame | None = None,
    previous_as_of: str | None = None,
    book: pd.DataFrame | None = None,
) -> list[dict[str, Any]]:
    """Every event a scoring run can send, in send order. Pass the book to carry its pass-through columns."""
    opts = opts or EventOptions()
    if book is not None:
        result = replace(result, accounts=with_book_fields(result.accounts, book, opts.extra_fields))
    out: list[dict[str, Any]] = []
    if opts.wants("risk.summary"):
        out.append(summary_event(result, opts))
    if opts.wants("risk.escalated") and previous is not None:
        out += escalation_events(result, previous, opts, previous_as_of=previous_as_of)
    if opts.wants("renewal.needs_plan"):
        out += needs_plan_events(result, opts, previous=previous)
    if opts.wants("worklist.digest"):
        out += worklist_events(result, opts)
    return out


# -- expansion and forecast ----------------------------------------------------------------------------------


def expansion_events(
    plan: ExpansionPlan, opts: EventOptions | None = None, *, book: pd.DataFrame | None = None
) -> list[dict[str, Any]]:
    """Expansion targets as CRM-ready deals. Fix-first accounts are never sent: the risk gate holds them back."""
    opts = opts or EventOptions()
    if book is not None:
        plan = replace(plan, accounts=with_book_fields(plan.accounts, book, opts.extra_fields))
    if not opts.wants("expansion.ready") or plan.accounts.empty:
        return []
    s = plan.summary
    statuses = tuple(x for x in opts.expansion_statuses if x != "fix_first")
    rows = plan.accounts[plan.accounts["status"].isin(statuses)]
    as_of = _day(s.get("as_of")) or date.today().isoformat()
    out = []
    for _, r in rows.iterrows():
        name = _str(r.get("account_name")) or str(r["account_id"])
        motion = _str(r.get("motion_label")) or "Expansion"
        renewal = _day(r.get("renewal_date"))
        days = None if _missing(r.get("days_to_renewal")) else int(round(float(r["days_to_renewal"])))
        with_renewal = str(r.get("when", "")).startswith("Renewal") and renewal is not None
        # Close date: with the renewal when the plan bundles it, else a quarter out for a mid-term add-on.
        close = renewal if with_renewal else (date.fromisoformat(as_of) + timedelta(days=90)).isoformat()
        potential, expected = _money(r.get("potential_arr")), _money(r.get("expected_arr"))
        likely = None if _missing(r.get("likelihood")) else float(r["likelihood"])
        steps = [str(x) for x in _list(r.get("play_steps"))]
        caveats = [str(x) for x in _list(r.get("caveats"))]
        ev = _envelope("expansion.ready", (r["account_id"], motion), s, opts)
        ev |= {
            "account_id": str(r["account_id"]),
            "account_name": name,
            "segment": _str(r.get("segment")),
            "csm_owner": _str(r.get("csm_owner")),
            "status": str(r["status"]),
            "status_label": _str(r.get("status_label")),
            "risk_tier": _str(r.get("risk_tier")),
            "churn_probability": _plain(r.get("churn_probability")),
            "health_score": _plain(r.get("health_score")),
            "arr": _money(r.get("arr")),
            "arr_display": fmt_money(float(r["arr"])) if not _missing(r.get("arr")) else None,
            "renewal_date": renewal,
            "days_to_renewal": days,
            "motion": motion,
            "motions_text": "; ".join(str(m) for m in _list(r.get("motions"))),
            "potential_arr": potential,
            "potential_arr_display": fmt_money(potential) if potential is not None else None,
            "likelihood": None if likely is None else round(likely, 4),
            "likelihood_pct": None if likely is None else int(round(likely * 100)),
            "expected_arr": expected,
            "expected_arr_display": fmt_money(expected) if expected is not None else None,
            "when": _str(r.get("when")),
            "timing": _str(r.get("timing")),
            "play": _str(r.get("play")),
            "play_owner": _str(r.get("play_owner")),
            "play_steps_text": "\n".join(f"{i}. {x}" for i, x in enumerate(steps, 1)),
            "caveats_text": " ".join(caveats),
            "why": _str(r.get("why")),
            "crm_deal_name": f"Expansion: {name}, {motion}",
            "crm_deal_amount": potential,
            "crm_deal_probability_pct": None if likely is None else int(round(likely * 100)),
            "crm_deal_close_date": close,
            "crm_deal_description": "\n".join(
                x for x in (_str(r.get("why")), _str(r.get("timing")), "\n".join(steps), " ".join(caveats)) if x
            ),
            "message": f"Expansion ready: {name}, {motion}. {fmt_money(potential or 0)} potential, "
            f"{int(round((likely or 0) * 100))}% likely ({fmt_money(expected or 0)} expected). "
            f"{_str(r.get('timing')) or ''}".strip(),
        }
        for col in (*PASSTHROUGH_FIELDS, *opts.extra_fields):
            if col in r.index and col not in ev:
                ev[col] = _plain(r.get(col))
        out.append(ev)
    return sorted(out, key=lambda e: -(e["expected_arr"] or 0))


def _quarter_flat(q: dict[str, Any]) -> dict[str, Any]:
    keep = (
        "quarter",
        "start",
        "end",
        "partial",
        "renewals",
        "arr_up_for_renewal",
        "commit",
        "most_likely_net",
        "best_case",
        "expected_loss",
        "at_risk_renewals",
        "at_risk_arr",
        "grr_commit",
        "grr_most_likely",
        "grr_p10",
        "grr_p90",
        "grr_best_case",
        "nrr_most_likely",
        "nrr_best_case",
    )
    return {k: _plain(q.get(k)) for k in keep if k in q}


def _pct(x: Any) -> str:
    return "n/a" if _missing(x) else f"{float(x):.1%}"


def forecast_event(fc: Forecast, opts: EventOptions | None = None) -> dict[str, Any] | None:
    """The forecast run as one event: totals, the next quarter flat, every quarter as a list."""
    opts = opts or EventOptions()
    if not opts.wants("forecast.summary"):
        return None
    from .forecast import headline

    s = fc.summary
    t = s.get("total") or {}
    quarters = [_quarter_flat(q) for q in s.get("quarters", [])]
    nxt = quarters[0] if quarters else {}
    moves = s.get("what_moves_the_number") or {}
    # The biggest at-risk renewals across the window, not just the first (often partial) quarter.
    at_risk = sorted(
        (b for q in moves.values() for b in q.get("at_risk", [])), key=lambda b: -float(b["expected_loss"])
    )[:5]
    ev = _envelope("forecast.summary", (s.get("profile"), s.get("as_of")), s, opts)
    ev |= {
        "horizon_days": s.get("horizon_days"),
        "renewals": int(t.get("renewals") or 0),
        "arr_up_for_renewal": _money(t.get("arr_up_for_renewal")),
        "commit": _money(t.get("commit")),
        "commit_display": fmt_money(float(t.get("commit") or 0)),
        "most_likely_net": _money(t.get("most_likely_net")),
        "best_case": _money(t.get("best_case")),
        "expected_loss": _money(t.get("expected_loss")),
        "at_risk_renewals": int(t.get("at_risk_renewals") or 0),
        "at_risk_arr": _money(t.get("at_risk_arr")),
        "grr_commit": _plain(t.get("grr_commit")),
        "grr_most_likely": _plain(t.get("grr_most_likely")),
        "grr_p10": _plain(t.get("grr_p10")),
        "grr_p90": _plain(t.get("grr_p90")),
        "grr_best_case": _plain(t.get("grr_best_case")),
        "nrr_most_likely": _plain(t.get("nrr_most_likely")),
        "nrr_best_case": _plain(t.get("nrr_best_case")),
        "next_quarter": nxt.get("quarter"),
        "next_quarter_renewals": nxt.get("renewals"),
        "next_quarter_commit": nxt.get("commit"),
        "next_quarter_grr_most_likely": nxt.get("grr_most_likely"),
        "next_quarter_nrr_most_likely": nxt.get("nrr_most_likely"),
        "quarters": quarters,
        "quarters_text": "\n".join(
            f"{q.get('quarter')}: {q.get('renewals')} renewals, commit {fmt_money(float(q.get('commit') or 0))}, "
            f"GRR {_pct(q.get('grr_most_likely'))} most likely, NRR {_pct(q.get('nrr_most_likely'))}"
            for q in quarters
        ),
        "at_risk_text": "\n".join(
            f"{b['account_name']}: {fmt_money(float(b['expected_loss']))} expected loss, renews {b['renewal_date']}"
            for b in at_risk
        ),
        "headline_text": "\n".join(headline(fc)),
        "message": f"Renewal forecast as of {_long_day(_day(s.get('as_of')))}: " + " ".join(headline(fc)),
    }
    return ev


# -- choosing, writing, sending ---------------------------------------------------------------------------------


@dataclass
class Selection:
    send: list[dict[str, Any]]
    held: list[dict[str, Any]]


def select(events: list[dict[str, Any]], max_events: int = DEFAULT_MAX_EVENTS) -> Selection:
    """At most ``max_events``: summaries first, then escalations, plans, expansion, digests; big losses first."""
    if max_events < 0:
        raise WebhookError("--max-events can't be negative")

    def key(e: dict[str, Any]) -> tuple[int, float]:
        rank = SEND_ORDER.index(e["event_type"]) if e["event_type"] in SEND_ORDER else len(SEND_ORDER)
        value = e.get("expected_arr_loss") or e.get("expected_arr") or 0
        return rank, -float(value)

    ordered = sorted(events, key=key)
    return Selection(send=ordered[:max_events], held=ordered[max_events:])


def write_events(events: list[dict[str, Any]], path: str | Path) -> Path:
    """One JSON object per line (JSON Lines), the same objects that are POSTed."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(e, default=str) + "\n" for e in events))
    return p


def read_events(path: str | Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def counts(events: Iterable[dict[str, Any]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for e in events:
        out[e["event_type"]] = out.get(e["event_type"], 0) + 1
    return out


# (url, body, headers, timeout) -> (status, headers, body)
PostTransport = Callable[[str, bytes, dict[str, str], float], tuple[int, dict[str, str], bytes]]


def check_url(url: str) -> str:
    """Webhook URLs must be https with a host; Zapier's start https://hooks.zapier.com/hooks/catch/."""
    if not url or not isinstance(url, str):
        raise WebhookError(f"No webhook URL: pass --webhook-url or set {URL_ENV}.")
    parts = urllib.parse.urlsplit(url.strip())
    if parts.scheme != "https" or not parts.netloc:
        raise WebhookError("The webhook URL must start with https:// (Zapier's Catch Hook URLs do).")
    return url.strip()


def describe_url(url: str) -> str:
    """The host only: the path of a Catch Hook URL is the secret, so it is never printed."""
    return urllib.parse.urlsplit(url).netloc or "the webhook"


def urllib_post(url: str, body: bytes, headers: dict[str, str], timeout: float) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(check_url(url), data=body, headers=headers, method="POST")
    host = describe_url(url)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (https enforced in check_url)
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, {k.lower(): v for k, v in (e.headers or {}).items()}, e.read() or b""
    except urllib.error.URLError as e:
        raise ConnectionError(f"Could not reach {host}: {e.reason}") from None
    except TimeoutError:
        raise ConnectionError(f"{host} did not answer in time") from None


@dataclass
class Delivery:
    sent: int = 0
    failed: list[tuple[str, str]] = field(default_factory=list)  # (event_id, reason)
    request_ids: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failed


def _retry_after(headers: dict[str, str], attempt: int, max_wait: float) -> float:
    raw = headers.get("retry-after")
    if raw:
        try:
            return min(max(float(raw), 0.0), max_wait)
        except ValueError:
            pass
    return min(2.0**attempt, max_wait)


def post_events(
    events: list[dict[str, Any]],
    url: str,
    *,
    transport: PostTransport | None = None,
    timeout: float = 30.0,
    max_retries: int = 4,
    max_wait: float = 60.0,
    sleep: Callable[[float], None] = time.sleep,
    pause: float = 0.0,
    token: str | None = None,
) -> Delivery:
    """POST each event as its own JSON object. Retries 429, 5xx and network errors with backoff; stops on 4xx.

    A 4xx other than 429 (a deleted Zap's URL, a typo) won't get better on retry, so delivery stops there and the
    remaining events are reported as not sent. ``token`` is added to each body as ``shared_token`` at send time
    only (never written to events.jsonl), for a Filter step that drops requests without it.
    """
    url = check_url(url)
    send = transport or urllib_post
    headers = {"Content-Type": "application/json", "User-Agent": f"{SOURCE}/{SCHEMA_VERSION}"}
    out = Delivery()
    host = describe_url(url)
    for n, ev in enumerate(events):
        body = json.dumps(ev | {"shared_token": token} if token else ev, default=str).encode()
        reason = ""
        for attempt in range(max_retries + 1):
            try:
                status, rh, rb = send(url, body, headers, timeout)
            except ConnectionError as e:
                status, rh, rb, reason = 0, {}, b"", str(e)
            if 200 <= status < 300:
                out.sent += 1
                try:
                    rid = json.loads(rb or b"{}").get("request_id")
                except (json.JSONDecodeError, AttributeError):
                    rid = None
                if rid:
                    out.request_ids.append(str(rid))
                reason = ""
                break
            if status and status != 429 and status < 500:
                reason = f"{host} answered {status}; check the webhook URL and that the Zap exists"
                break
            reason = reason if status == 0 else f"{host} answered {status}"
            if attempt < max_retries:
                sleep(_retry_after(rh, attempt, max_wait))
        if reason:
            out.failed.append((str(ev.get("event_id")), reason))
            if "check the webhook URL" in reason:
                out.failed += [(str(e.get("event_id")), "not sent after an earlier error") for e in events[n + 1 :]]
                break
        elif pause:
            sleep(pause)
    return out


def url_from(arg: str | None) -> str:
    return check_url(arg or os.environ.get(URL_ENV, ""))


def token_from(arg: str | None) -> str | None:
    return arg or os.environ.get(TOKEN_ENV) or None


# -- the kit: schemas, samples and flows shipped with the package -------------------------------------------------


def _kit(*parts: str) -> Any:
    return resources.files("renewal_risk").joinpath("zapier", *parts)


def schema(event_type: str) -> dict[str, Any]:
    if event_type not in EVENT_TYPES:
        raise WebhookError(f"Unknown event type {event_type!r}; choose from {', '.join(EVENT_TYPES)}")
    return json.loads(_kit("schemas", f"{event_type}.schema.json").read_text())


def sample(event_type: str) -> dict[str, Any]:
    if event_type not in EVENT_TYPES:
        raise WebhookError(f"Unknown event type {event_type!r}; choose from {', '.join(EVENT_TYPES)}")
    data: dict[str, Any] = json.loads(_kit("samples", f"{event_type}.json").read_text())
    return data


def flows() -> list[dict[str, Any]]:
    import yaml

    data = yaml.safe_load(_kit("flows.yaml").read_text())
    return list(data["flows"])


def _kit_yaml() -> dict[str, Any]:
    import yaml

    data: dict[str, Any] = yaml.safe_load(_kit("flows.yaml").read_text())
    return data


def crm_recipes() -> dict[str, dict[str, Any]]:
    """Per CRM, how to create the task (``task``) and find or create the deal (``deal``) a flow needs."""
    data = _kit_yaml()
    tasks, deals = data.get("crm_tasks") or {}, data.get("crm_deals") or {}
    return {name: {"task": tasks.get(name), "deal": deals.get(name)} for name in dict.fromkeys([*tasks, *deals])}


def flow(flow_id: str) -> dict[str, Any]:
    for f in flows():
        if f["id"] == flow_id:
            return f
    raise WebhookError(f"Unknown flow {flow_id!r}; choose from {', '.join(f['id'] for f in flows())}")


def _fields_md(fields: dict[str, Any]) -> list[str]:
    return [f"   - **{k}:** `{v}`" if "{{" in str(v) else f"   - **{k}:** {v}" for k, v in fields.items()]


def flow_markdown(f: dict[str, Any], crm: str | None = None) -> str:
    """A step-by-step setup guide for one flow, with the CRM steps spelled out when ``crm`` is named."""
    recipes = crm_recipes()
    if crm is not None and crm not in recipes:
        raise WebhookError(f"Unknown CRM {crm!r}; choose from {', '.join(recipes)}")
    lines = [
        f"# Zapier flow: {f['name']}",
        "",
        f["summary"],
        "",
        f"- **Event:** `{f['event_type']}`",
        f"- **Runs:** {f['when']}",
        f"- **Command:** `renewal-risk {f['command']}`",
        "",
        "## Before you start",
        "",
        "1. A Zapier plan that includes Webhooks by Zapier (the Catch Hook trigger is on paid plans).",
        "2. Create the Zap's trigger first (step 1 below) and copy its Catch Hook URL.",
        "3. Put the URL where the toolkit can read it: `export RENEWAL_RISK_WEBHOOK_URL=<your Catch Hook URL>`.",
        "4. Send a sample so Zapier learns the fields: "
        + (
            "`renewal-risk zapier send-sample` (one of each event)."
            if " " in f["event_type"]
            else f"`renewal-risk zapier send-sample --event {f['event_type']}`."
        ),
        "",
        "## Steps",
        "",
    ]
    n = 0
    for step in f["steps"]:
        n += 1
        app, action = step["app"], step.get("action", "")
        opt = " (optional)" if step.get("optional") else ""
        recipe = None
        if app == "Your CRM" and crm is not None:
            kind = "deal" if "deal" in action.lower() else "task"
            recipe = recipes[crm][kind]
            app = crm
        if recipe:
            lines.append(f"{n}. **{app}{opt}:** {recipe['find']}")
            n += 1
            lines.append(f"{n}. **{app}:** {recipe['create']}")
            lines.extend(_fields_md(recipe.get("fields") or {}))
            continue
        head = f"{n}. **{app}{opt}:**" + (f" {action}" if action else "")
        lines.append(head)
        lines.extend(f"   - {rule}" for rule in step.get("rules") or [])
        lines.extend(_fields_md(step.get("fields") or {}))
    if crm is None and any(s["app"] == "Your CRM" for s in f["steps"]):
        lines += ["", "## Your CRM", ""]
        for name, r in recipes.items():
            kind = "deal" if any("deal" in s.get("action", "").lower() for s in f["steps"]) else "task"
            if r[kind]:
                lines.append(f"- **{name}:** {r[kind]['find']}; then {r[kind]['create']}.")
    lines += [
        "",
        "## Turn it on",
        "",
        "Test each step in the Zap editor with the sample event, then publish the Zap. Sample events carry "
        "`test: true`, so the filter in step 2 keeps them out once the Zap is live. docs/zapier.md has the "
        "field reference and a weekly schedule example.",
        "",
    ]
    return "\n".join(lines)
