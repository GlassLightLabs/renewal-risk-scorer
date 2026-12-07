"""Rebuild the Zapier kit's sample events and JSON Schemas from a synthetic demo run.

    python scripts/build_zapier_kit.py

Writes src/renewal_risk/zapier/samples/<event>.json (one synthetic event per type) and
src/renewal_risk/zapier/schemas/<event>.schema.json. Field descriptions live in FIELD_DOCS below; a field an
event carries with no description fails the build, so the schemas never fall behind the code.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from renewal_risk import webhooks
from renewal_risk.config import load_config
from renewal_risk.expansion import find_expansion, load_expansion_config
from renewal_risk.forecast import build_forecast
from renewal_risk.ingest import ingest
from renewal_risk.model import train
from renewal_risk.pipeline import score
from renewal_risk.report import accounts_table
from renewal_risk.synth import generate_book, generate_history
from renewal_risk.uplift import load_uplift_config, plan_uplift

KIT = Path(__file__).resolve().parents[1] / "src" / "renewal_risk" / "zapier"
AS_OF = date(2026, 12, 1)
GENERATED_AT = datetime(2026, 12, 1, 13, 0, tzinfo=timezone.utc)


def doctored_previous(result: Any) -> pd.DataFrame:
    """Last week's scored_accounts.csv, made up from this week's: one account a tier lower, one alert fewer."""
    prev = accounts_table(result).copy()
    a = result.accounts
    up = a[a["risk_tier"] == "critical"].head(1)
    if len(up):
        row = prev["account_id"] == up.iloc[0]["account_id"]
        prev.loc[row, "risk_tier"] = "watch"
        prev.loc[row, "expected_arr_loss"] = prev.loc[row, "expected_arr_loss"] / 2
    many = a[(a["risk_tier"] == "high") & (a["alerts"].map(len) >= 2)].head(1)
    if len(many):
        aid = many.iloc[0]["account_id"]
        ids = [x["id"] for x in many.iloc[0]["alerts"]][1:]
        prev.loc[prev["account_id"] == aid, "alert_ids"] = ",".join(ids)
    return prev


def demo_events(profile: str = "saas") -> dict[str, list[dict[str, Any]]]:
    cfg = load_config(profile)
    hist, _ = ingest(generate_history(4000, profile=profile, as_of=AS_OF), as_of=AS_OF, require_outcome=True)
    model = train(hist, cfg)
    book, report = ingest(generate_book(600, profile=profile, as_of=AS_OF), as_of=AS_OF)
    # A csm_email column, as a real book would have, so samples show the field Slack DMs look up.
    book["csm_email"] = book["csm_owner"].str.lower().str.replace(r"[^a-z]", "", regex=True) + "@example.com"
    first = score(book, cfg, model, as_of=AS_OF, horizon_days=180, quality=report)
    previous = doctored_previous(first)
    result = score(
        book,
        cfg,
        model,
        as_of=AS_OF,
        horizon_days=180,
        quality=report,
        previous=previous,
        previous_as_of="2026-11-24",
    )
    opts = webhooks.EventOptions(test=True, generated_at=GENERATED_AT)
    events = webhooks.score_events(result, opts, previous=previous, previous_as_of="2026-11-24", book=book)
    # With a previous run, needs_plan sends only renewals new to the 90-day window; the sample is a first run.
    events = [e for e in events if e["event_type"] != "renewal.needs_plan"]
    with_email = dataclasses.replace(result, accounts=webhooks.with_book_fields(result.accounts, book))
    events += webhooks.needs_plan_events(with_email, opts)
    plan = find_expansion(result, book, load_expansion_config())
    events += webhooks.expansion_events(plan, opts, book=book)
    uplift = plan_uplift(result, book, load_uplift_config(), model)
    fc = build_forecast(result, book, uplift=uplift, model=model)
    ev = webhooks.forecast_event(fc, opts)
    events += [ev] if ev else []
    out: dict[str, list[dict[str, Any]]] = {t: [] for t in webhooks.EVENT_TYPES}
    for e in events:
        out[e["event_type"]].append(e)
    return out


FIELD_DOCS: dict[str, str] = {
    # envelope
    "schema_version": "Version of this payload format. Bumped only for a change that would break a Zap.",
    "event_type": "What happened. Filter on this when one Catch Hook URL feeds several Zaps.",
    "event_id": "Stable ID for what the event is about (the same renewal gives the same ID every run). Use it to "
    "skip repeats, for example with Storage by Zapier or a CRM search.",
    "source": "Always renewal-risk-scorer.",
    "as_of": "Date the book was scored as of (YYYY-MM-DD).",
    "generated_at": "When the event was built (UTC, ISO 8601).",
    "profile": "Industry profile key used for scoring (saas, ai_usage, consumption, hardware, services).",
    "profile_label": "Industry profile name, for messages.",
    "test": "True for sample events sent while setting up a Zap. Add a Filter on test = false before any CRM step.",
    "shared_token": "Present only when RENEWAL_RISK_WEBHOOK_TOKEN is set: a shared secret a Filter step can check.",
    "message": "One-line, ready-to-post summary for Slack, Teams or an email subject line body.",
    # account
    "account_id": "Your account ID from the book (often the CRM account ID, such as a Salesforce Account ID).",
    "account_name": "Account name.",
    "segment": "Segment from the book, when it has one.",
    "csm_owner": "CSM or account owner from the book.",
    "csm_email": "CSM email, copied from a csm_email or owner_email column in the book when present.",
    "owner_email": "Owner email, copied from the book when present.",
    "crm_account_id": "CRM account ID, copied from the book when present.",
    "crm_owner_id": "CRM owner or user ID, copied from the book when present.",
    "rank": "Priority rank in this run (1 is the account to act on first).",
    "arr": "Annual recurring revenue up for renewal, in the book's currency.",
    "arr_display": "ARR, short and formatted (for example $1.37M).",
    "renewal_date": "Renewal date (YYYY-MM-DD).",
    "days_to_renewal": "Days from as_of to the renewal date; negative when overdue.",
    "overdue": "True when the renewal date has passed and the renewal is still open.",
    "act_by": "Date to start the play by, from the tier's lead time (YYYY-MM-DD).",
    "act_by_label": "act_by for people: 'now' when it has passed, else the date.",
    "risk_tier": "Risk tier: critical, high, watch or low.",
    "tier_reason": "Why the account sits in its tier.",
    "churn_probability": "Probability the account churns at renewal (0 to 1).",
    "churn_pct": "churn_probability as a whole percent.",
    "contraction_probability": "Probability of a downsell at renewal (0 to 1).",
    "expected_arr_loss": "Expected ARR lost at renewal: churn plus expected downsell.",
    "expected_arr_loss_display": "Expected loss, short and formatted.",
    "health_score": "Scorecard health score (0 to 100).",
    "watermelon": "True when the scorecard looks green but the model sees high risk.",
    "top_reason": "The single biggest reason for the risk, in words.",
    "alert_ids": "Comma-separated alert IDs on the account.",
    "alerts_text": "Alert messages, separated by semicolons.",
    "high_severity_alerts": "Number of high-severity alerts.",
    "save_play": "Name of the play the playbook assigns.",
    "play_owner": "Who runs the play.",
    "next_step": "The play's first step.",
    "play_steps_text": "Every step of the play, numbered, one per line.",
    "done_when": "When the play counts as done.",
    "crm_task_subject": "Ready-made subject for a CRM task.",
    "crm_task_body": "Ready-made description for a CRM task: numbers, reasons, alerts, play and steps.",
    "crm_task_due_date": "Due date for the CRM task: the act-by date, or as_of when that has passed (YYYY-MM-DD).",
    # escalation
    "escalation": "tier_up when the account moved up into an escalation tier; new_alerts when it was already "
    "there and picked up new alerts.",
    "previous_tier": "The account's tier in the previous run.",
    "previous_as_of": "As-of date of the previous run, when known.",
    "new_alert_ids": "Comma-separated IDs of alerts that are new since the previous run (new_alerts only).",
    "new_alerts_text": "Messages of the new alerts (new_alerts only).",
    # needs plan
    "plan_window_days": "The window that counts as 'needs a plan now' (90 days by default).",
    # worklist
    "accounts": "Number of accounts.",
    "critical_or_high": "How many of the CSM's accounts to act on are critical or high.",
    "later_accounts": "More of the CSM's accounts above the low tier, with act-by dates past the next 30 days.",
    "next_act_by": "Earliest act-by date among the later accounts.",
    "items": "The accounts to act on, as a list of objects (use Looping by Zapier to handle each).",
    "items_text": "The accounts to act on, numbered, one per line, ready for an email body.",
    "later_text": "One sentence about the later accounts, or empty.",
    "subject": "Ready-made email subject.",
    # summary
    "total_arr": "Total ARR in the book.",
    "total_arr_display": "Total ARR, short and formatted.",
    "critical_accounts": "Accounts in the critical tier.",
    "high_accounts": "Accounts in the high tier.",
    "watch_accounts": "Accounts in the watch tier.",
    "low_accounts": "Accounts in the low tier.",
    "watermelons": "Accounts that look green on the scorecard but high risk in the model.",
    "overdue_renewals": "Renewals past their date and still open.",
    "forecast_renewals": "Renewals inside the GRR forecast window.",
    "expected_grr": "Expected gross revenue retention on renewals in the forecast window (0 to 1).",
    "grr_p10": "GRR in a bad quarter (10th percentile, 0 to 1).",
    "grr_p90": "GRR in a good quarter (90th percentile, 0 to 1).",
    "plan_now_accounts": "Renewals inside 90 days above the low tier.",
    "plan_now_arr": "ARR on those renewals.",
    "plan_now_expected_arr_loss": "Expected loss on those renewals.",
    "top_accounts_text": "The three accounts most at risk, one per line.",
    "this_week_text": "The report's 'This week' lines, one per line.",
    "compared_to_previous": "True when the run was compared with a previous one (--previous).",
    "moved_up": "Accounts that moved up a tier since the previous run.",
    "moved_down": "Accounts that moved down a tier since the previous run.",
    "accounts_with_new_alerts": "Accounts with alerts that are new since the previous run.",
    "changes_text": "One sentence on what changed since the previous run, or null.",
    # expansion
    "status": "target or care (expand with care). Fix-first accounts are never sent.",
    "status_label": "Status in words.",
    "motion": "The main expansion motion (for example Seat expansion).",
    "motions_text": "Every motion found, separated by semicolons.",
    "potential_arr": "Sized expansion ARR if it closes.",
    "potential_arr_display": "Potential, short and formatted.",
    "likelihood": "Likelihood it closes (0 to 1).",
    "likelihood_pct": "Likelihood as a whole percent.",
    "expected_arr": "potential_arr times likelihood.",
    "expected_arr_display": "Expected expansion, short and formatted.",
    "when": "Timing bucket: with the renewal (Renewal YYYY-Qn) or Now, mid-term.",
    "timing": "When and how to run it, in a sentence.",
    "play": "Expansion play name.",
    "caveats_text": "Caveats to read before quoting, or empty.",
    "why": "The evidence and sizing, in words.",
    "crm_deal_name": "Ready-made deal or opportunity name.",
    "crm_deal_amount": "Deal amount: the potential ARR.",
    "crm_deal_probability_pct": "Deal probability as a whole percent.",
    "crm_deal_close_date": "Close date: the renewal date when quoted with the renewal, else 90 days after as_of.",
    "crm_deal_description": "Ready-made deal description: evidence, timing, steps and caveats.",
    # forecast
    "horizon_days": "Forecast window in days.",
    "renewals": "Renewals in the forecast window.",
    "arr_up_for_renewal": "ARR up for renewal in the window.",
    "commit": "Commit: ARR from renewals the rules call safe.",
    "commit_display": "Commit, short and formatted.",
    "most_likely_net": "Most likely renewed ARR, after expected losses, with price increases (and expansion if given).",
    "best_case": "Best case renewed ARR.",
    "expected_loss": "Expected ARR lost.",
    "at_risk_renewals": "Renewals the rules call at risk.",
    "at_risk_arr": "ARR on at-risk renewals.",
    "grr_commit": "Commit as GRR (0 to 1).",
    "grr_most_likely": "Most likely GRR (0 to 1).",
    "grr_best_case": "Best case GRR (0 to 1).",
    "nrr_most_likely": "Most likely NRR (0 to 1 and above).",
    "nrr_best_case": "Best case NRR.",
    "next_quarter": "The first quarter in the window (for example 2026-Q4).",
    "next_quarter_renewals": "Renewals in that quarter.",
    "next_quarter_commit": "Commit in that quarter.",
    "next_quarter_grr_most_likely": "Most likely GRR in that quarter.",
    "next_quarter_nrr_most_likely": "Most likely NRR in that quarter.",
    "quarters": "Every quarter in the window, as a list of objects.",
    "quarters_text": "One line per quarter: renewals, commit, GRR and NRR.",
    "at_risk_text": "The first quarter's biggest at-risk renewals, one per line.",
    "headline_text": "The forecast headline, one line per sentence.",
}


def _type(values: list[Any]) -> list[str] | str:
    seen: set[str] = set()
    for v in values:
        if v is None:
            seen.add("null")
        elif isinstance(v, bool):
            seen.add("boolean")
        elif isinstance(v, int):
            seen.add("integer")
        elif isinstance(v, float):
            seen.add("number")
        elif isinstance(v, str):
            seen.add("string")
        elif isinstance(v, list):
            seen.add("array")
        elif isinstance(v, dict):
            seen.add("object")
    if "number" in seen:
        seen.discard("integer")
    return sorted(seen)[0] if len(seen) == 1 else sorted(seen)


# Fields that can be null in real data even if the demo always fills them.
NULLABLE_EXTRA = {
    "segment",
    "csm_owner",
    "csm_email",
    "rank",
    "arr",
    "arr_display",
    "renewal_date",
    "days_to_renewal",
    "act_by",
    "act_by_label",
    "tier_reason",
    "churn_probability",
    "churn_pct",
    "contraction_probability",
    "health_score",
    "top_reason",
    "save_play",
    "play_owner",
    "next_step",
    "done_when",
    "previous_as_of",
    "next_act_by",
    "crm_task_due_date",
    "expected_grr",
    "grr_p10",
    "grr_p90",
    "changes_text",
    "moved_up",
    "moved_down",
    "accounts_with_new_alerts",
    "status_label",
    "risk_tier",
    "likelihood",
    "likelihood_pct",
    "when",
    "timing",
    "play",
    "why",
    "crm_deal_probability_pct",
    "potential_arr",
    "potential_arr_display",
    "expected_arr",
    "expected_arr_display",
    "crm_deal_amount",
    "next_quarter",
    "next_quarter_renewals",
    "next_quarter_commit",
    "next_quarter_grr_most_likely",
    "next_quarter_nrr_most_likely",
    "grr_commit",
    "grr_most_likely",
    "grr_best_case",
    "nrr_most_likely",
    "nrr_best_case",
    "arr_up_for_renewal",
    "commit",
    "most_likely_net",
    "best_case",
    "expected_loss",
    "at_risk_arr",
    "expected_arr_loss",
    "expected_arr_loss_display",
    "horizon_days",
    "profile",
    "profile_label",
    "as_of",
    "total_arr",
    "plan_now_arr",
    "plan_now_expected_arr_loss",
    "previous_tier",
}
ENUMS = {
    "risk.escalated": {"escalation": ["tier_up", "new_alerts"]},
    "expansion.ready": {"status": ["target", "care"]},
}


def build_schema(event_type: str, events: list[dict[str, Any]]) -> dict[str, Any]:
    keys = list(events[0])
    props: dict[str, Any] = {}
    missing = []
    for k in keys:
        if k not in FIELD_DOCS:
            missing.append(k)
            continue
        values = [e.get(k) for e in events]
        t = _type(values)
        if k in webhooks.PASSTHROUGH_FIELDS:
            t = ["null", "number", "string"]
        elif k in NULLABLE_EXTRA:
            t = sorted({*([t] if isinstance(t, str) else t), "null"})
            t = t[0] if len(t) == 1 else t
        prop: dict[str, Any] = {"type": t, "description": FIELD_DOCS[k]}
        if k in ("items", "quarters"):
            prop["items"] = {"type": "object"}
        if k == "event_type":
            prop["const"] = event_type
        if k == "schema_version":
            prop["const"] = webhooks.SCHEMA_VERSION
        if k in ENUMS.get(event_type, {}):
            prop["enum"] = ENUMS[event_type][k]
        props[k] = prop
    if missing:
        raise SystemExit(f"{event_type}: no FIELD_DOCS entry for {', '.join(missing)}")
    props["shared_token"] = {"type": "string", "description": FIELD_DOCS["shared_token"]}
    passthrough = [f for f in webhooks.PASSTHROUGH_FIELDS if f not in props]
    for f in passthrough:
        props[f] = {"type": ["string", "number", "null"], "description": FIELD_DOCS[f]}
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": f"urn:renewal-risk-scorer:event:{event_type}:v{webhooks.SCHEMA_VERSION}",
        "title": event_type,
        "description": webhooks.EVENT_TYPES[event_type],
        "type": "object",
        # Pass-through columns appear only when the book has them.
        "required": [k for k in keys if k not in webhooks.PASSTHROUGH_FIELDS],
        "properties": props,
        # Extra book columns (--event-fields) may be added to account events, so other keys are allowed.
        "additionalProperties": True,
    }


def main() -> int:
    events = demo_events()
    for t, evs in events.items():
        if not evs:
            print(f"no {t} events in the demo run", file=sys.stderr)
            return 1
        # The escalation sample shows the headline case, an account moving up a tier.
        pick = next((e for e in evs if e.get("escalation") == "tier_up"), evs[0])
        (KIT / "samples" / f"{t}.json").write_text(json.dumps(pick, indent=2) + "\n")
        (KIT / "schemas" / f"{t}.schema.json").write_text(json.dumps(build_schema(t, evs), indent=2) + "\n")
        print(f"{t}: {len(evs)} events in the demo; sample and schema written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
