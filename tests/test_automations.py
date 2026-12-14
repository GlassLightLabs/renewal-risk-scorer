"""The newer automation events (saves, milestones, CRM writeback, price increases, outreach drafts, churn reasons,
win-backs), the flows that use them, the diagrams and the events-file check."""

from __future__ import annotations

import dataclasses
import json
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from renewal_risk import webhooks
from renewal_risk.cli import main
from renewal_risk.config import load_config
from renewal_risk.lapsed import generate_lapsed, plan_lapsed
from renewal_risk.outreach import build_outreach
from renewal_risk.pipeline import score
from renewal_risk.reasons import analyze_reasons, lost_renewals, score_lost
from renewal_risk.report import accounts_table
from renewal_risk.uplift import load_uplift_config, plan_uplift

FIXED = datetime(2026, 12, 1, 13, 0, tzinfo=timezone.utc)
OPTS = webhooks.EventOptions(generated_at=FIXED)
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def scored(trained, books, as_of):
    _, model = trained["saas"]
    book = books["saas"].copy()
    book["csm_email"] = book["csm_owner"].str.lower().str.replace(r"[^a-z]", "", regex=True) + "@example.com"
    book["contact_email"] = "buyer@" + book["account_id"].str.lower() + ".example.com"
    result = score(book, load_config("saas"), model, as_of=as_of, horizon_days=180)
    return book, model, dataclasses.replace(result, accounts=webhooks.with_book_fields(result.accounts, book))


def _last_week(result) -> pd.DataFrame:
    """Last week's table: the same accounts a week further from renewal."""
    prev = accounts_table(result).copy()
    prev["days_to_renewal"] = pd.to_numeric(prev["days_to_renewal"]) + 7
    return prev


# -- risk.improved ------------------------------------------------------------------------------------------------


def test_improved_finds_saves_only(scored):
    _, _, result = scored
    a = result.accounts
    prev = _last_week(result)
    assert webhooks.improved_events(result, prev, OPTS) == []
    saved = str(a[a["risk_tier"] == "watch"].iloc[0]["account_id"])
    row = prev["account_id"] == saved
    prev.loc[row, "risk_tier"] = "critical"
    prev.loc[row, "expected_arr_loss"] = prev.loc[row, "expected_arr_loss"] * 3
    # An account that moved down but stays inside the escalation tiers is not a save.
    inside = str(a[a["risk_tier"] == "high"].iloc[0]["account_id"])
    prev.loc[prev["account_id"] == inside, "risk_tier"] = "critical"
    evs = webhooks.improved_events(result, prev, OPTS, previous_as_of="2026-11-24")
    assert [e["account_id"] for e in evs] == [saved]
    e = evs[0]
    assert e["previous_tier"] == "critical" and e["risk_tier"] == "watch"
    assert e["expected_loss_down"] == pytest.approx(2 * e["expected_arr_loss"], abs=0.05)
    assert "moved from critical to watch" in e["message"] and e["previous_as_of"] == "2026-11-24"


def test_improved_needs_a_previous_run(scored):
    _, _, result = scored
    kinds = webhooks.counts(webhooks.score_events(result, OPTS))
    assert "risk.improved" not in kinds and "risk.escalated" not in kinds


# -- renewal.milestone --------------------------------------------------------------------------------------------


def test_milestones_fire_once_per_crossing(scored):
    _, _, result = scored
    a = result.accounts
    prev = _last_week(result)
    evs = webhooks.milestone_events(result, OPTS, previous=prev)
    assert evs
    days = pd.to_numeric(a.set_index(a["account_id"].astype(str))["days_to_renewal"]).round().astype(int)
    for e in evs:
        d, m = days[e["account_id"]], e["milestone_days"]
        assert d <= m < d + 7, e["account_id"]
        assert e["crm_task_due_date"] <= e["renewal_date"] and e["calendar_event_date"] == e["renewal_date"]
        assert e["milestone_checkpoint"] == webhooks.MILESTONES[m]
    expected = sum(1 for d in days if d >= 0 and any(d <= m < d + 7 for m in webhooks.MILESTONES))
    assert len(evs) == expected
    # The same run again, compared with itself, crosses nothing.
    assert webhooks.milestone_events(result, OPTS, previous=accounts_table(result)) == []
    # Without a previous run, a weekly window gives the same answer.
    same = webhooks.milestone_events(result, OPTS)
    assert {e["event_id"] for e in same} == {e["event_id"] for e in evs}


def test_milestones_skip_overdue_and_take_custom_marks(scored):
    _, _, result = scored
    evs = webhooks.milestone_events(result, dataclasses.replace(OPTS, milestones=(45,), milestone_window_days=30))
    assert evs and all(e["milestone_days"] == 45 and 15 < e["days_to_renewal"] <= 45 for e in evs)
    assert all(not e["overdue"] for e in evs)


# -- account.scored ---------------------------------------------------------------------------------------------


def test_account_scored_is_opt_in_and_sends_only_changes(scored):
    _, _, result = scored
    assert "account.scored" not in webhooks.counts(webhooks.score_events(result, OPTS))
    named = dataclasses.replace(OPTS, types=("account.scored",))
    first = webhooks.score_events(result, named)
    assert len(first) == len(result.accounts) and {e["change"] for e in first} == {"first_run"}
    prev = accounts_table(result).copy()
    assert webhooks.scored_events(result, named, previous=prev) == []
    a = result.accounts
    moved = str(a[a["risk_tier"] == "high"].iloc[0]["account_id"])
    nudged = str(a[a["risk_tier"] == "low"].iloc[0]["account_id"])
    prev.loc[prev["account_id"] == moved, "risk_tier"] = "low"
    prev.loc[prev["account_id"] == nudged, "churn_probability"] += 0.10
    prev = prev[prev["account_id"] != str(a.iloc[-1]["account_id"])]
    evs = {e["account_id"]: e for e in webhooks.scored_events(result, named, previous=prev)}
    assert evs[moved]["change"] == "tier" and evs[moved]["previous_tier"] == "low"
    assert evs[nudged]["change"] == "churn"
    assert evs[str(a.iloc[-1]["account_id"])]["change"] == "new"
    assert len(evs) == 3
    assert all(e["risk_updated_on"] == e["as_of"] and e["crm_risk_summary"] for e in evs.values())


# -- uplift.ready -------------------------------------------------------------------------------------------------


def test_uplift_events_cover_raises_with_notice_due(scored, as_of):
    book, model, result = scored
    plan = plan_uplift(result, book, load_uplift_config(), model)
    wide = webhooks.uplift_events(plan, dataclasses.replace(OPTS, notice_window_days=400), book=book)
    raised = plan.accounts[plan.accounts["action"].isin(["full", "index_only"]) & (plan.accounts["arr_added"] > 0)]
    ahead = raised[pd.to_datetime(raised["renewal_date"]).dt.date >= as_of]
    assert len(wide) == len(ahead)
    evs = webhooks.uplift_events(plan, OPTS, book=book)
    assert 0 < len(evs) < len(wide)
    lo, hi = (as_of - timedelta(days=30)).isoformat(), (as_of + timedelta(days=30)).isoformat()
    for e in evs:
        assert e["action"] in ("full", "index_only") and e["arr_added"] > 0
        nb = date.fromisoformat(e["renewal_date"]) - timedelta(days=plan.config.notice_days)
        assert e["notice_by"] == nb.isoformat() and lo <= e["notice_by"] <= hi
        assert e["notice_late"] == (e["notice_by"] < as_of.isoformat())
        assert e["crm_task_due_date"] == max(e["notice_by"], as_of.isoformat())
        assert ("notice date passed" in e["crm_task_subject"]) == e["notice_late"]
        assert e["csm_email"].endswith("@example.com")
    assert webhooks.uplift_events(plan, webhooks.EventOptions(types=("risk.summary",))) == []


# -- outreach.draft -----------------------------------------------------------------------------------------------


def test_outreach_events_carry_the_draft_and_keep_internal_apart(scored):
    book, _, result = scored
    plan = build_outreach(result, book, top=4)
    evs = webhooks.outreach_events(plan, OPTS, book=book)
    assert len(evs) == len(plan.drafts) == 4
    for e, d in zip(evs, plan.drafts, strict=True):
        assert e["email_subject"] == d.email.subject and e["email_body"] == d.email.body
        assert e["contact_email"].endswith(".example.com") and e["csm_email"].endswith("@example.com")
        assert len(e["touches"]) == len(d.touches)
        assert "Keep out" in e["internal_brief_text"]
        # The internal numbers never ride in the customer-facing fields.
        assert d.internal["churn"] not in e["email_body"] and "risk tier" not in e["email_body"].lower()
    assert len({e["event_id"] for e in evs}) == len(evs)


# -- reasons.summary ----------------------------------------------------------------------------------------------


def test_reasons_event_reads_the_report(scored, trained, as_of):
    from renewal_risk.notes_synth import generate_notes

    _, _, result = scored
    hist, _ = trained["saas"]
    lost = score_lost(lost_renewals(hist, as_of, 365), load_config("saas"))
    rep = analyze_reasons(
        generate_notes(result.accounts, lost, profile="saas", as_of=as_of), open_result=result, lost=lost
    )
    ev = webhooks.reasons_event(rep.summary, OPTS, as_of=as_of)
    causes = rep.summary["lost"]["by_cause"]
    top = max((k for k in causes if k != "no_reason"), key=lambda k: causes[k]["dollars"])
    assert ev["top_cause"] == causes[top]["label"] and ev["top_cause_fix"] == causes[top]["fix"]
    assert [c["dollars"] for c in ev["causes"]] == sorted((c["dollars"] for c in ev["causes"]), reverse=True)
    assert ev["lost_arr"] == rep.summary["lost"]["dollars"] and ev["as_of"] == as_of.isoformat()
    assert ev["causes_text"].count("\n") == len(ev["causes"]) - 1
    assert webhooks.reasons_event(rep.summary, webhooks.EventOptions(types=("risk.summary",))) is None


# -- winback.ready ------------------------------------------------------------------------------------------------


def test_winback_events_are_work_now_deals(as_of):
    plan = plan_lapsed(generate_lapsed(40, as_of=as_of), as_of=as_of)
    evs = webhooks.winback_events(plan, OPTS)
    assert len(evs) == int((plan.accounts["play"] == "work_now").sum()) > 0
    for e in evs:
        assert e["play"] == "work_now" and e["crm_deal_amount"] == e["quote_total"]
        assert e["crm_deal_name"].startswith("Support reinstatement: ")
        assert e["weights_validated"] is False and "unvalidated" in e["weights_note"]
        assert "unvalidated" in e["message"]
    more = webhooks.winback_events(plan, dataclasses.replace(OPTS, winback_plays=("work_now", "nurture")))
    assert len(more) > len(evs)


# -- sending order, the check, the kit -------------------------------------------------------------------------


def test_select_order_puts_summaries_first_and_bulk_rows_last():
    evs = [webhooks.sample(t) for t in reversed(list(webhooks.EVENT_TYPES))]
    order = [e["event_type"] for e in webhooks.select(evs, 100).send]
    assert order[:3] == ["risk.summary", "forecast.summary", "reasons.summary"]
    assert order[-1] == "account.scored"
    assert set(webhooks.SEND_ORDER) == set(webhooks.EVENT_TYPES)


def test_check_events_passes_samples_and_names_problems():
    evs = [webhooks.sample(t) for t in webhooks.EVENT_TYPES]
    assert webhooks.check_events(evs) == []
    bad = [
        {"event_type": "risk.nope"},
        webhooks.sample("uplift.ready") | {"uplift_pct": "five"},
        {k: v for k, v in webhooks.sample("winback.ready").items() if k != "quote_total"},
        webhooks.sample("risk.summary") | {"schema_version": "0"},
    ]
    problems = webhooks.check_events(bad)
    assert len(problems) == 4
    assert "unknown event_type" in problems[0] and "uplift_pct" in problems[1]
    assert "missing quote_total" in problems[2] and "schema_version" in problems[3]


def test_every_flow_is_well_formed():
    apps = {
        "Webhooks by Zapier",
        "Filter by Zapier",
        "Paths by Zapier or two Filters",
        "Slack",
        "Microsoft Teams",
        "Gmail",
        "Microsoft Outlook",
        "Google Sheets",
        "Google Calendar",
        "Jira Software Cloud",
        "Asana",
        "Your CRM",
    }
    ids = [f["id"] for f in webhooks.flows()]
    assert len(ids) == len(set(ids))
    covered = set()
    for f in webhooks.flows():
        steps = f["steps"]
        assert steps[0]["app"] == "Webhooks by Zapier" and ("Filter" in steps[1]["app"] or "Paths" in steps[1]["app"])
        for s in steps:
            assert s["app"] in apps, (f["id"], s["app"])
            assert all(a["app"] in apps for a in s.get("alternatives") or [])
            if s["app"] == "Your CRM":
                assert s.get("crm") in webhooks.CRM_KINDS, f["id"]
        covered |= {k for k in webhooks.EVENT_TYPES if k in f["event_type"]}
    assert covered == set(webhooks.EVENT_TYPES)


def test_outreach_flow_never_sends_to_the_customer():
    f = webhooks.flow("outreach-drafts")
    actions = [s.get("action", "") for s in f["steps"]] + [
        a["action"] for s in f["steps"] for a in s.get("alternatives") or []
    ]
    assert not any(a.startswith("Send Email") or a == "Send Draft Email" for a in actions)
    assert any("Draft" in a for a in actions)


def test_every_crm_has_every_recipe():
    for name, r in webhooks.crm_recipes().items():
        for kind in webhooks.CRM_KINDS:
            assert r[kind] and r[kind]["find"] and r[kind]["create"], (name, kind)
    md = webhooks.flow_markdown(webhooks.flow("crm-writeback"), "HubSpot")
    assert "Find Company" in md and "Update Company" in md and "{{risk_tier}}" in md
    md = webhooks.flow_markdown(webhooks.flow("risk-escalation"))
    assert "Or **Microsoft Teams:** Send Channel Message" in md and "```mermaid" in md


# -- diagrams -----------------------------------------------------------------------------------------------------


def test_overview_diagram_names_every_command_and_event():
    mm = webhooks.overview_mermaid()
    assert mm.startswith("flowchart LR")
    for cmd in ("score", "uplift", "outreach", "expand", "forecast", "reasons", "lapsed"):
        assert f"renewal-risk {cmd}" in mm
    for t in webhooks.EVENT_TYPES:
        assert t in mm
    for f in webhooks.flows():
        assert webhooks.flow_mermaid(f).startswith("flowchart LR")
        assert "{{" not in webhooks.flow_mermaid(f)


def test_readme_and_guide_carry_the_current_diagrams():
    """Edit the flows, then paste `renewal-risk zapier diagram` into the README and docs/zapier.md."""
    mm = webhooks.overview_mermaid()
    assert mm in (ROOT / "README.md").read_text()
    guide = (ROOT / "docs" / "zapier.md").read_text()
    assert mm in guide
    for f in webhooks.flows():
        assert f"`{f['id']}`" in guide, f["id"]
    assert not re.search("\u2014", (ROOT / "docs" / "zapier.md").read_text())


# -- command line -------------------------------------------------------------------------------------------------


def test_cli_uplift_and_lapsed_write_events(tmp_path, capsys):
    rc = main(["uplift", "--demo", "--as-of", "2026-12-01", "--out", str(tmp_path / "u"), "--events"])
    assert rc == 0
    evs = webhooks.read_events(tmp_path / "u" / "events.jsonl")
    assert evs and set(webhooks.counts(evs)) == {"uplift.ready"} and webhooks.check_events(evs) == []
    rc = main(["lapsed", "--demo", "--as-of", "2026-12-01", "--out", str(tmp_path / "l"), "--events"])
    assert rc == 0
    evs = webhooks.read_events(tmp_path / "l" / "events.jsonl")
    assert evs and set(webhooks.counts(evs)) == {"winback.ready"}


def test_cli_outreach_events_never_send(tmp_path, capsys):
    rc = main(["outreach", "--demo", "--as-of", "2026-12-01", "--top", "2", "--out", str(tmp_path), "--events"])
    assert rc == 0
    evs = webhooks.read_events(tmp_path / "events.jsonl")
    assert webhooks.counts(evs) == {"outreach.draft": 2}
    assert "Nothing was sent" in capsys.readouterr().out


def test_cli_zapier_diagram_and_check(tmp_path, capsys):
    assert main(["zapier", "diagram"]) == 0
    assert capsys.readouterr().out.strip() == webhooks.overview_mermaid()
    assert main(["zapier", "diagram", "--flow", "save-recorded"]) == 0
    assert "risk.improved" in capsys.readouterr().out
    good = tmp_path / "good.jsonl"
    webhooks.write_events([webhooks.sample(t) for t in webhooks.EVENT_TYPES], good)
    assert main(["zapier", "check", str(good)]) == 0
    assert "all match the schemas" in capsys.readouterr().out
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"event_type": "risk.nope"}) + "\n")
    assert main(["zapier", "check", str(bad)]) == 1
    assert "unknown event_type" in capsys.readouterr().err
