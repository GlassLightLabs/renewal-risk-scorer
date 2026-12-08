from __future__ import annotations

import csv
import io
import json
from types import SimpleNamespace

import pytest

from renewal_risk.cli import main
from renewal_risk.config import load_config
from renewal_risk.outreach import (
    CSV_COLUMNS,
    MAX_WORDS,
    SYSTEM_PROMPT,
    OutreachError,
    build_outreach,
    draft_account,
    draft_problems,
    internal_words,
    load_outreach_config,
    next_weekday,
    outreach_csv,
    outreach_json,
    outreach_markdown,
    rewrite_with_claude,
    write_outreach,
)
from renewal_risk.pipeline import score
from renewal_risk.playbook import default_playbook
from renewal_risk.synth import PROFILES


@pytest.fixture(scope="module")
def scored(trained, books, as_of):
    return {p: score(books[p], load_config(p), trained[p][1], as_of=as_of) for p in PROFILES}


class FakeClient:
    def __init__(self, payload=None, error=None, stop_reason="end_turn"):
        self.payload, self.error, self.stop_reason, self.calls = payload, error, stop_reason, []
        self.messages = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        text = json.dumps(self.payload)
        return SimpleNamespace(stop_reason=self.stop_reason, content=[SimpleNamespace(type="text", text=text)])


def _top_draft(scored, books, profile="saas", tier="critical"):
    a = scored[profile].accounts
    aid = str(a.loc[a["risk_tier"] == tier, "account_id"].iloc[0])
    return draft_account(scored[profile], books[profile], aid)


def test_config_covers_every_play():
    cfg = load_outreach_config()
    pb = default_playbook()
    ids = {f"alert:{k}" for k in pb.alerts} | {f"group:{k}" for k in pb.groups} | {f"special:{k}" for k in pb.special}
    assert ids - set(cfg.plays) == set(), "every play needs its email wording"
    assert set(cfg.plays) - ids == set(), "wording for a play the playbook doesn't have"
    for pid, entry in cfg.plays.items():
        assert entry.get("to") and entry.get("subject"), pid


def test_config_validation(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("plays:\n  alert:champion_left:\n    tone: chummy\n")
    with pytest.raises(OutreachError, match="unknown field"):
        load_outreach_config(bad)
    bad.write_text("settings:\n  emoji: true\n")
    with pytest.raises(OutreachError, match="unknown setting"):
        load_outreach_config(bad)
    bad.write_text("plays:\n  champion_left:\n    subject: Hi\n")
    with pytest.raises(OutreachError, match="play id"):
        load_outreach_config(bad)
    with pytest.raises(OutreachError, match="not found"):
        load_outreach_config(tmp_path / "missing.yaml")


def test_custom_config_layers_on_the_built_in_one(tmp_path, scored, books):
    custom = tmp_path / "outreach.yaml"
    custom.write_text('settings:\n  sign_off: "Cheers,"\n  minutes: 20\n  window:\n    critical: in two days\n')
    cfg = load_outreach_config(custom)
    assert cfg.settings["sign_off"] == "Cheers,"
    assert cfg.settings["window"]["critical"] == "in two days" and cfg.settings["window"]["low"]  # other tiers kept
    assert cfg.settings["greeting"] == "Hi [first name],"  # the rest is kept
    d = draft_account(scored["saas"], books["saas"], str(scored["saas"].accounts["account_id"].iloc[0]), config=cfg)
    assert "Cheers," in d.email.body and "20 minutes" in d.email.body


@pytest.mark.parametrize("profile", PROFILES)
def test_no_draft_leaks_internal_words_or_unknown_figures(profile, scored, books):
    plan = build_outreach(scored[profile], books[profile], top=300, tiers=["critical", "high", "watch", "low"])
    assert plan.summary["accounts"] == len(scored[profile].accounts)
    flagged = {k: v for k, v in plan.summary["flagged"].items() if v}
    assert flagged == {}, list(flagged.items())[:3]


def test_internal_words_match_whole_words_only():
    terms = ["tier", "at risk", "alert"]
    assert internal_words("Your account is AT RISK", terms) == ["at risk"]
    assert internal_words("Our frontier models stay alert-free", terms) == ["alert"]
    assert internal_words("Our frontier models", terms) == []


def test_problems_catch_a_leak_and_a_made_up_figure(scored, books):
    d = _top_draft(scored, books)
    cfg = load_outreach_config()
    assert draft_problems(d, cfg) == []
    d.touches[0].body += "\nYour churn odds are 41%."
    problems = draft_problems(d, cfg)
    assert any("churn" in p for p in problems) and any("41%" in p for p in problems)


def test_sequence_by_tier_lands_on_weekdays(scored, books):
    for tier, last in (("critical", "call"), ("high", "call"), ("watch", "email"), ("low", "email")):
        d = _top_draft(scored, books, tier=tier)
        assert [t.channel for t in d.touches] == ["email", "email", last], tier
        dates = [t.send_on for t in d.touches]
        assert dates == sorted(dates) and len(set(dates)) == 3
        assert all(x.weekday() < 5 for x in dates)
        assert d.touches[1].subject == f"Re: {d.email.subject}"
        assert d.email.body.startswith("Hi [first name],")


def test_next_weekday():
    from datetime import date

    assert next_weekday(date(2026, 12, 5)) == date(2026, 12, 7)  # Saturday -> Monday
    assert next_weekday(date(2026, 12, 8)) == date(2026, 12, 8)


def test_internal_notes_stay_out_of_the_customer_text(scored, books):
    d = _top_draft(scored, books)
    assert d.internal["keep_out"], "expected things to keep out of the email"
    customer = "\n".join(t.subject + "\n" + t.body for t in d.touches)
    assert "churn" not in customer.lower()
    md = outreach_markdown(build_outreach(scored["saas"], books["saas"], accounts=[d.account_id], top=0))
    assert "Before you send (internal, don't share)" in md
    assert "Nothing here has been sent" in md


def test_tiers_and_named_accounts(scored, books):
    r = scored["saas"]
    plan = build_outreach(r, books["saas"], top=5, tiers=["low"])
    assert {d.risk_tier for d in plan.drafts} == {"low"}
    named = str(r.accounts["account_id"].iloc[-1])
    plan = build_outreach(r, books["saas"], accounts=[named], top=3)
    assert plan.drafts[0].account_id == named and len(plan.drafts) == 4
    with pytest.raises(OutreachError, match="Unknown tier"):
        build_outreach(r, books["saas"], tiers=["red"])


def test_csv_and_json(scored, books, tmp_path):
    plan = build_outreach(scored["saas"], books["saas"], top=4)
    rows = list(csv.DictReader(io.StringIO(outreach_csv(plan))))
    assert tuple(rows[0]) == CSV_COLUMNS
    assert len(rows) == plan.summary["touches"]
    data = json.loads(outreach_json(plan))
    assert len(data["drafts"]) == 4
    paths = write_outreach(plan, tmp_path / "out")
    assert all(p.exists() for p in paths.values())


def test_claude_rewrite_is_kept_when_it_passes(scored, books):
    d = _top_draft(scored, books)
    cfg = load_outreach_config()
    body = "Hi [first name],\n\nI'd love 30 minutes to plan your next term together.\n\nBest,\n[your name]"
    client = FakeClient({"subject": "Planning your next term", "body": body})
    out = rewrite_with_claude(d, cfg, client, model="test-model")
    assert out.source == "test-model" and out.email.body == body
    assert out.touches[1].subject == "Re: Planning your next term"
    sent = json.loads(client.calls[0]["messages"][0]["content"].split("\n\n", 1)[1])
    assert set(sent) == {"facts", "recipient", "draft"}, "Claude sees customer facts and the draft only"
    assert "churn" not in json.dumps(sent).lower()


@pytest.mark.parametrize(
    "payload,reason",
    [
        ({"subject": "Your renewal", "body": "Hi [first name],\n\nYour churn risk is up.\n\nBest,"}, "internal word"),
        ({"subject": "Your renewal", "body": "Hi [first name],\n\nUsage fell 37%.\n\nBest,"}, "37%"),
        ({"subject": "Your renewal", "body": "Hello!\n\nLet's talk.\n\nThanks"}, "greeting"),
        ({"subject": "Your renewal", "body": "Hi [first name],\n\n" + "word " * MAX_WORDS + "\n\nBest,"}, "words"),
        ({"subject": "", "body": ""}, "empty"),
        (
            {"subject": "Your renewal", "body": "Hi [first name],\n\nDid the latest invoice reach you?\n\nBest,"},
            "invoice",
        ),
    ],
)
def test_claude_rewrite_falls_back_when_a_check_fails(scored, books, payload, reason):
    d = _top_draft(scored, books)
    original = d.email.body
    out = rewrite_with_claude(d, load_outreach_config(), FakeClient(payload), model="test-model")
    assert out.source == "rules" and out.email.body == original
    assert reason in out.note and "rules draft kept" in out.note


def test_collections_rewrite_may_keep_the_drafts_invoice_question(scored, books):
    cfg = load_outreach_config()
    found = [
        (p, str(aid))
        for p in PROFILES
        for aid, play in zip(scored[p].accounts["account_id"], scored[p].accounts["play_id"], strict=False)
        if play == "alert:payment_risk"
    ]
    assert found, "the sample books should hold an account on the collections play"
    p, aid = found[0]
    d = draft_account(scored[p], books[p], aid, config=cfg)
    assert "invoice" in d.email.body
    ask = "I wanted to check the open invoice reached the right person on your side."
    body = f"Hi [first name],\n\n{ask}\n\nBest,\n[your name]"
    out = rewrite_with_claude(d, cfg, FakeClient({"subject": d.email.subject, "body": body}), model="test-model")
    assert out.source == "test-model", out.note
    assert "Don't bring up invoices" in SYSTEM_PROMPT and "keep that question" in SYSTEM_PROMPT


def test_claude_errors_and_refusals_keep_the_rules_draft(scored, books):
    d = _top_draft(scored, books)
    out = rewrite_with_claude(d, load_outreach_config(), FakeClient(error=RuntimeError("boom")))
    assert out.source == "rules" and "RuntimeError" in out.note
    out = rewrite_with_claude(d, load_outreach_config(), FakeClient({}, stop_reason="refusal"))
    assert out.source == "rules" and "declined" in out.note


def test_claude_off_by_default_and_skipped_without_a_key(scored, books, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    plan = build_outreach(scored["saas"], books["saas"], top=2)
    assert all(d.source == "rules" for d in plan.drafts) and not plan.summary.get("claude_note")
    plan = build_outreach(scored["saas"], books["saas"], top=2, claude=True)
    assert all(d.source == "rules" for d in plan.drafts)


def test_cli_outreach(tmp_path, capsys):
    data = tmp_path / "data"
    assert main(["generate", "--profile", "saas", "--out", str(data), "--history", "1500", "--book", "150"]) == 0
    model = tmp_path / "model.json"
    assert main(["train", str(data / "saas_history.csv"), "--out", str(model), "--as-of", "2026-12-01"]) == 0
    out = tmp_path / "outreach"
    args = ["outreach", str(data / "saas_book.csv"), "--model", str(model), "--as-of", "2026-12-01"]
    assert main([*args, "--top", "5", "--out", str(out)]) == 0
    assert "Nothing was sent" in capsys.readouterr().out
    assert (out / "outreach.md").exists() and (out / "outreach.csv").exists()
    assert main([*args, "--tiers", "red", "--out", str(out)]) == 2
    assert "Unknown tier" in capsys.readouterr().err
