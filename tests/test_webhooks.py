"""Events for Zapier: what fires, what it carries, how it is sent, and that the shipped kit matches the code."""

from __future__ import annotations

import dataclasses
import json
import re
from datetime import datetime, timezone

import jsonschema
import pandas as pd
import pytest

from renewal_risk import webhooks
from renewal_risk.cli import main
from renewal_risk.config import load_config
from renewal_risk.expansion import find_expansion, load_expansion_config
from renewal_risk.forecast import build_forecast
from renewal_risk.lapsed import generate_lapsed, plan_lapsed
from renewal_risk.notes_synth import generate_notes
from renewal_risk.outreach import build_outreach
from renewal_risk.pipeline import PLAN_NOW_DAYS, score
from renewal_risk.reasons import analyze_reasons, lost_renewals, score_lost
from renewal_risk.report import accounts_table
from renewal_risk.uplift import load_uplift_config, plan_uplift

FIXED = datetime(2026, 12, 1, 13, 0, tzinfo=timezone.utc)
OPTS = webhooks.EventOptions(generated_at=FIXED)


@pytest.fixture(scope="module")
def scored(trained, books, as_of):
    _, model = trained["saas"]
    book = books["saas"].copy()
    book["csm_email"] = book["csm_owner"].str.lower().str.replace(r"[^a-z]", "", regex=True) + "@example.com"
    result = score(book, load_config("saas"), model, as_of=as_of, horizon_days=180)
    return book, model, dataclasses.replace(result, accounts=webhooks.with_book_fields(result.accounts, book))


def _previous(result, *, lower: int = 1, drop_alert: bool = True) -> tuple[pd.DataFrame, str, str | None]:
    """Last week's table, made from this week's: the first critical account a tier lower, one alert fewer."""
    prev = accounts_table(result).copy()
    a = result.accounts
    up = str(a[a["risk_tier"] == "critical"].iloc[0]["account_id"])
    prev.loc[prev["account_id"] == up, "risk_tier"] = "watch" if lower else "critical"
    alerted = None
    if drop_alert:
        many = a[(a["risk_tier"].isin(["critical", "high"])) & (a["alerts"].map(len) >= 2)]
        many = many[many["account_id"] != up]
        alerted = str(many.iloc[0]["account_id"])
        keep = [x["id"] for x in many.iloc[0]["alerts"]][1:]
        prev.loc[prev["account_id"] == alerted, "alert_ids"] = ",".join(keep)
    return prev, up, alerted


def _validate(ev: dict) -> None:
    jsonschema.validate(ev, webhooks.schema(ev["event_type"]))


@pytest.fixture(scope="module")
def kit_events(scored, trained, as_of):
    """At least one event of every type, built the way the commands build them."""
    book, model, result = scored
    hist, _ = trained["saas"]
    prev = _previous_with_new_plan(result)
    opts = dataclasses.replace(OPTS, types=tuple(webhooks.EVENT_TYPES))
    built = webhooks.score_events(result, opts, previous=prev)
    built += webhooks.expansion_events(find_expansion(result, book, load_expansion_config()), OPTS)
    built += [webhooks.forecast_event(build_forecast(result, book, model=model), OPTS)]
    plan = plan_uplift(result, book, load_uplift_config(), model)
    built += webhooks.uplift_events(plan, dataclasses.replace(OPTS, notice_window_days=365), book=book)
    built += webhooks.outreach_events(build_outreach(result, book, top=3), OPTS, book=book)
    lost = score_lost(lost_renewals(hist, as_of, 365), load_config("saas"))
    notes = generate_notes(result.accounts, lost, profile="saas", as_of=as_of)
    rep = analyze_reasons(notes, open_result=result, lost=lost)
    built += [webhooks.reasons_event(rep.summary, OPTS, as_of=as_of)]
    built += webhooks.winback_events(plan_lapsed(generate_lapsed(40, as_of=as_of), as_of=as_of), OPTS)
    return built


# -- what fires -------------------------------------------------------------------------------------------------


def test_escalation_finds_tier_moves_and_new_alerts(scored):
    _, _, result = scored
    prev, up, alerted = _previous(result)
    evs = webhooks.escalation_events(result, prev, OPTS, previous_as_of="2026-11-24")
    by_id = {e["account_id"]: e for e in evs}
    assert by_id[up]["escalation"] == "tier_up"
    assert by_id[up]["previous_tier"] == "watch" and by_id[up]["risk_tier"] == "critical"
    assert "moved from watch to critical" in by_id[up]["message"]
    assert by_id[alerted]["escalation"] == "new_alerts"
    assert by_id[alerted]["new_alert_ids"] and by_id[alerted]["new_alert_ids"] not in by_id[alerted]["alert_ids"][1:]
    assert set(by_id) == {up, alerted}
    assert all(e["previous_as_of"] == "2026-11-24" for e in evs)
    for e in evs:
        _validate(e)


def test_no_escalation_when_nothing_changed(scored):
    _, _, result = scored
    same = accounts_table(result)
    assert webhooks.escalation_events(result, same, OPTS) == []


def test_escalation_ignores_moves_into_tiers_not_listed(scored):
    _, _, result = scored
    prev, up, _ = _previous(result, drop_alert=False)
    only_high = webhooks.EventOptions(escalate_tiers=("high",), generated_at=FIXED)
    assert up not in {e["account_id"] for e in webhooks.escalation_events(result, prev, only_high)}


def test_needs_plan_matches_the_report_and_only_new_with_previous(scored):
    _, _, result = scored
    evs = webhooks.needs_plan_events(result, OPTS)
    assert len(evs) == result.summary["this_week"]["plan_now"]["accounts"]
    assert all(e["days_to_renewal"] <= PLAN_NOW_DAYS and e["risk_tier"] != "low" for e in evs)
    assert evs[0]["overdue"] or not any(e["overdue"] for e in evs)  # overdue first
    assert webhooks.needs_plan_events(result, OPTS, previous=accounts_table(result)) == []
    prev = accounts_table(result)
    first = evs[0]["account_id"]
    prev.loc[prev["account_id"] == first, "days_to_renewal"] = 200
    again = webhooks.needs_plan_events(result, OPTS, previous=prev)
    assert [e["account_id"] for e in again] == [first]


def test_task_due_date_is_never_in_the_past(scored):
    _, _, result = scored
    for e in webhooks.needs_plan_events(result, OPTS):
        assert e["crm_task_due_date"] >= e["as_of"]
        assert e["crm_task_subject"].startswith("Renewal plan: ")
        assert e["account_name"] in e["crm_task_body"]


def test_worklists_carry_email_and_items(scored):
    _, _, result = scored
    evs = webhooks.worklist_events(result, OPTS)
    assert evs and all(e["accounts"] == len(e["items"]) > 0 for e in evs)
    named = [e for e in evs if e["csm_owner"] != "Unassigned"]
    assert all(e["csm_email"] and e["csm_email"].endswith("@example.com") for e in named)
    assert evs[0]["items_text"].startswith("1. ")


def test_book_columns_ride_along_when_the_book_is_passed(scored, trained, books, as_of):
    book, model, _ = scored
    bare = score(book, load_config("saas"), model, as_of=as_of, horizon_days=180)
    assert "csm_email" not in bare.accounts.columns  # scoring drops pass-through columns
    opts = webhooks.EventOptions(types=("renewal.needs_plan",), extra_fields=("nps",), generated_at=FIXED)
    without = webhooks.score_events(bare, opts)[0]
    assert "nps" not in without and "csm_email" not in without
    ev = webhooks.score_events(bare, opts, book=book)[0]
    assert ev["csm_email"].endswith("@example.com") and isinstance(ev["nps"], (int, float))


def test_summary_event_reads_the_run(scored):
    _, _, result = scored
    ev = webhooks.summary_event(result, OPTS)
    s = result.summary
    assert ev["accounts"] == s["accounts"] and ev["critical_accounts"] == s["accounts_by_tier"].get("critical", 0)
    assert ev["this_week_text"].count("\n") == len(s["this_week"]["lines"]) - 1
    assert ev["compared_to_previous"] is False and ev["changes_text"] is None
    _validate(ev)


def test_summary_event_says_what_changed(scored, as_of):
    book, model, result = scored
    prev, _, _ = _previous(result)
    again = score(
        book, load_config("saas"), model, as_of=as_of, horizon_days=180, previous=prev, previous_as_of="2026-11-24"
    )
    ev = webhooks.summary_event(again, OPTS)
    assert ev["compared_to_previous"] and ev["moved_up"] == 1
    assert ev["changes_text"].startswith("Since the 2026-11-24 run")
    _validate(ev)


def test_expansion_events_skip_fix_first_and_bundle_close_dates(scored):
    book, _, result = scored
    plan = find_expansion(result, book, load_expansion_config())
    evs = webhooks.expansion_events(plan, OPTS)
    assert evs and {e["status"] for e in evs} == {"target"}
    care = webhooks.expansion_events(plan, webhooks.EventOptions(expansion_statuses=("target", "care", "fix_first")))
    assert "fix_first" not in {e["status"] for e in care}
    for e in evs:
        if e["when"] and e["when"].startswith("Renewal"):
            assert e["crm_deal_close_date"] == e["renewal_date"]
        else:
            assert e["crm_deal_close_date"] == "2027-03-01"
        assert e["crm_deal_amount"] == e["potential_arr"]
        _validate(e)


def test_forecast_event(scored):
    book, model, result = scored
    fc = build_forecast(result, book, model=model)
    ev = webhooks.forecast_event(fc, OPTS)
    assert ev is not None
    assert ev["renewals"] == fc.summary["total"]["renewals"]
    assert len(ev["quarters"]) == len(fc.summary["quarters"]) == ev["quarters_text"].count("\n") + 1
    assert ev["next_quarter"] == ev["quarters"][0]["quarter"]
    _validate(ev)
    assert webhooks.forecast_event(fc, webhooks.EventOptions(types=("risk.summary",))) is None


def _previous_with_new_plan(result):
    prev, up, alerted = _previous(result)
    prev["days_to_renewal"] = prev["days_to_renewal"] + 7  # last run was a week ago
    first = webhooks.needs_plan_events(result, OPTS)[0]["account_id"]
    prev.loc[prev["account_id"] == first, "days_to_renewal"] = 200
    a = result.accounts
    saved = str(a[a["risk_tier"] == "watch"].iloc[0]["account_id"])
    prev.loc[prev["account_id"] == saved, "risk_tier"] = "high"
    return prev


def test_score_events_respect_types(scored):
    _, _, result = scored
    prev = _previous_with_new_plan(result)
    every = webhooks.score_events(result, OPTS, previous=prev)
    assert set(webhooks.counts(every)) == set(webhooks.SCORE_EVENTS) - set(webhooks.DEFAULT_OFF)
    named = webhooks.score_events(result, dataclasses.replace(OPTS, types=webhooks.SCORE_EVENTS), previous=prev)
    assert set(webhooks.counts(named)) == set(webhooks.SCORE_EVENTS)
    every += [e for e in named if e["event_type"] in webhooks.DEFAULT_OFF]
    only = webhooks.score_events(result, webhooks.EventOptions(types=("risk.summary",)), previous=prev)
    assert webhooks.counts(only) == {"risk.summary": 1}
    for e in every:
        _validate(e)
        json.dumps(e)  # plain JSON, no numpy or timestamps left


def test_event_ids_are_stable_and_specific(scored):
    _, _, result = scored
    a = webhooks.needs_plan_events(result, OPTS)
    later = webhooks.EventOptions(generated_at=datetime(2027, 1, 1, tzinfo=timezone.utc))
    b = webhooks.needs_plan_events(result, later)
    assert [e["event_id"] for e in a] == [e["event_id"] for e in b]
    assert len({e["event_id"] for e in a}) == len(a)
    assert webhooks.event_id("renewal.needs_plan", "A-1", "2027-01-01") != webhooks.event_id(
        "renewal.needs_plan", "A-1", "2027-04-01"
    )


# -- choosing and sending ---------------------------------------------------------------------------------------


def test_select_sends_summaries_first_then_biggest_losses():
    evs = [
        {"event_type": "worklist.digest", "expected_arr_loss": 9e9},
        {"event_type": "renewal.needs_plan", "expected_arr_loss": 10},
        {"event_type": "risk.escalated", "expected_arr_loss": 5},
        {"event_type": "risk.escalated", "expected_arr_loss": 50},
        {"event_type": "risk.summary"},
    ]
    pick = webhooks.select(evs, 3)
    assert [e["event_type"] for e in pick.send] == ["risk.summary", "risk.escalated", "risk.escalated"]
    assert pick.send[1]["expected_arr_loss"] == 50
    assert len(pick.held) == 2
    with pytest.raises(webhooks.WebhookError):
        webhooks.select(evs, -1)


class FakeHook:
    """Answers with the given statuses in turn (200 once they run out) and records what was POSTed."""

    def __init__(self, *statuses, headers=None):
        self.statuses = list(statuses)
        self.headers = headers or {}
        self.bodies: list[dict] = []

    def __call__(self, url, body, headers, timeout):
        assert headers["Content-Type"] == "application/json"
        status = self.statuses.pop(0) if self.statuses else 200
        if status == "down":
            raise ConnectionError("Could not reach hooks.zapier.com: refused")
        self.bodies.append(json.loads(body))
        return status, self.headers, b'{"status": "success", "request_id": "r1"}'


URL = "https://hooks.zapier.com/hooks/catch/123/abcdef/"


def test_post_events_retries_429_and_5xx_then_succeeds():
    hook, waits = FakeHook(429, 503, "down", headers={"retry-after": "2"}), []
    out = webhooks.post_events([{"event_id": "e1"}, {"event_id": "e2"}], URL, transport=hook, sleep=waits.append)
    assert out.ok and out.sent == 2 and out.request_ids == ["r1", "r1"]
    assert waits == [2.0, 2.0, 4.0]  # Retry-After when given, else backoff


def test_post_events_stops_on_a_dead_url_and_never_prints_it():
    hook = FakeHook(404)
    out = webhooks.post_events([{"event_id": f"e{i}"} for i in range(3)], URL, transport=hook, sleep=lambda s: None)
    assert out.sent == 0 and len(out.failed) == 3
    text = " ".join(why for _, why in out.failed)
    assert "abcdef" not in text and "hooks.zapier.com" in text


def test_post_events_gives_up_after_retries():
    hook = FakeHook(500, 500, 500)
    out = webhooks.post_events([{"event_id": "e1"}], URL, transport=hook, sleep=lambda s: None, max_retries=2)
    assert out.failed == [("e1", "hooks.zapier.com answered 500")]


def test_token_goes_in_the_body_only_at_send_time():
    hook, ev = FakeHook(), {"event_id": "e1"}
    webhooks.post_events([ev], URL, transport=hook, token="s3cret")
    assert hook.bodies[0]["shared_token"] == "s3cret" and "shared_token" not in ev


@pytest.mark.parametrize("bad", ["", "http://hooks.zapier.com/x", "hooks.zapier.com/x", "https://"])
def test_only_https_urls(bad):
    with pytest.raises(webhooks.WebhookError):
        webhooks.check_url(bad)


def test_jsonl_round_trip(tmp_path):
    evs = [webhooks.sample(t) for t in webhooks.EVENT_TYPES]
    p = webhooks.write_events(evs, tmp_path / "x" / "events.jsonl")
    assert webhooks.read_events(p) == evs


# -- the kit ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("event_type", list(webhooks.EVENT_TYPES))
def test_samples_match_their_schemas(event_type):
    s = webhooks.sample(event_type)
    sch = webhooks.schema(event_type)
    jsonschema.Draft202012Validator.check_schema(sch)
    jsonschema.validate(s, sch)
    assert s["event_type"] == event_type and s["test"] is True
    assert all(p.get("description") for p in sch["properties"].values())


def test_samples_carry_every_field_the_code_builds(scored, kit_events):
    """A field added to an event without rebuilding the kit (scripts/build_zapier_kit.py) fails here."""
    for t in webhooks.EVENT_TYPES:
        mine = next(e for e in kit_events if e["event_type"] == t)
        extra = {*webhooks.PASSTHROUGH_FIELDS, *webhooks.CONTACT_FIELDS}
        assert set(mine) - extra == set(webhooks.sample(t)) - extra, t


def test_flows_only_use_fields_their_events_have():
    for f in webhooks.flows():
        kinds = [k for k in webhooks.EVENT_TYPES if k in f["event_type"]]
        assert kinds, f["id"]
        props = set().union(*(webhooks.schema(k)["properties"] for k in kinds))
        used = set(re.findall(r"\{\{(\w+)\}\}", json.dumps(f)))
        assert used <= props, (f["id"], used - props)


# -- command line -------------------------------------------------------------------------------------------------


def test_demo_writes_events_without_sending(tmp_path, capsys):
    rc = main(
        ["demo", "--profile", "saas", "--history", "800", "--book", "120", "--as-of", "2026-12-01"]
        + ["--out", str(tmp_path), "--top", "1", "--events"]
    )
    assert rc == 0
    evs = webhooks.read_events(tmp_path / "events.jsonl")
    kinds = webhooks.counts(evs)
    assert kinds["risk.summary"] == 1 and "risk.escalated" not in kinds
    assert "need --previous" in capsys.readouterr().out


def test_notify_posts_and_caps(tmp_path, capsys, monkeypatch):
    hook = FakeHook()
    monkeypatch.setattr(webhooks, "urllib_post", hook)
    monkeypatch.setenv(webhooks.URL_ENV, URL)
    monkeypatch.setenv(webhooks.TOKEN_ENV, "tok")
    rc = main(
        ["demo", "--profile", "saas", "--history", "800", "--book", "120", "--as-of", "2026-12-01"]
        + ["--out", str(tmp_path), "--top", "1", "--notify", "--max-events", "3"]
    )
    assert rc == 0
    assert len(hook.bodies) == 3 and hook.bodies[0]["event_type"] == "risk.summary"
    assert all(b["shared_token"] == "tok" for b in hook.bodies)
    assert "shared_token" not in (tmp_path / "events.jsonl").read_text()
    out = capsys.readouterr().out
    assert "Sent 3 of 3 to hooks.zapier.com" in out and "abcdef" not in out


def test_notify_without_a_url_fails_before_scoring(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv(webhooks.URL_ENV, raising=False)
    rc = main(["demo", "--profile", "saas", "--out", str(tmp_path), "--notify"])
    assert rc == 2 and not (tmp_path / "scored_accounts.csv").exists()
    assert webhooks.URL_ENV in capsys.readouterr().err


def test_unknown_event_type_is_an_error(tmp_path, capsys):
    rc = main(
        ["demo", "--profile", "saas", "--history", "800", "--book", "120", "--out", str(tmp_path)]
        + ["--events", "--event-types", "risk.nope"]
    )
    assert rc == 2 and "risk.nope" in capsys.readouterr().err


def test_zapier_command(tmp_path, capsys, monkeypatch):
    assert main(["zapier", "flows"]) == 0
    assert "risk-escalation" in capsys.readouterr().out
    assert main(["zapier", "schema", "--event", "forecast.summary"]) == 0
    assert json.loads(capsys.readouterr().out)["title"] == "forecast.summary"
    assert main(["zapier", "sample", "--out", str(tmp_path)]) == 0
    assert len(list(tmp_path.glob("*.json"))) == len(webhooks.EVENT_TYPES)
    hook = FakeHook()
    monkeypatch.setattr(webhooks, "urllib_post", hook)
    assert main(["zapier", "send-sample", "--event", "risk.escalated", "--webhook-url", URL]) == 0
    assert [b["event_type"] for b in hook.bodies] == ["risk.escalated"] and hook.bodies[0]["test"] is True
