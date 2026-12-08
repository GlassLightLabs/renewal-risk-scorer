from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from renewal_risk import claude_eval as ce
from renewal_risk import narrate
from renewal_risk.cli import main
from renewal_risk.synth import PROFILES

# Every mistake planted in the bundled fixtures (23), and the check that must catch it. Nothing else may fail.
PLANTED = {
    ("brief-saas-A-90001", "figures_in_data"),
    ("brief-saas-A-00076", "no_em_dashes"),
    ("brief-saas-A-00101", "talk_track_customer_safe"),
    ("brief-consumption-A-00273", "owners_are_roles"),
    ("brief-consumption-A-00250", "valid_output"),
    ("brief-consumption-A-00037", "valid_output"),
    ("brief-consumption-A-00021", "talk_track_two_or_three_sentences"),
    ("saas-N-00079", "evidence_verbatim"),
    ("saas-N-00331", "cause_in_taxonomy"),
    ("saas-N-00331", "matches_planted_cause"),
    ("consumption-N-00114", "matches_planted_cause"),
    ("consumption-N-00358", "labeled"),
    ("hardware-N-00354", "evidence_verbatim"),
    ("services-N-00354", "matches_planted_cause"),
    ("outreach-saas-A-90001", "no_internal_words"),
    ("outreach-saas-A-00076", "figures_in_data"),
    ("outreach-consumption-A-00273", "keeps_greeting_and_sign_off"),
    ("outreach-consumption-A-00250", "under_word_limit"),
    ("outreach-consumption-A-00037", "no_exclamation_marks"),
    ("outreach-hardware-A-00273", "no_internal_words"),
    ("outreach-hardware-A-00273", "no_off_limits_topics"),
    ("outreach-hardware-A-90002", "keeps_the_ask"),
    ("outreach-hardware-A-00210", "no_off_limits_topics"),
}


@pytest.fixture(scope="module")
def fixtures_result() -> ce.EvalResult:
    return ce.replay()


def _failures(result: ce.EvalResult) -> set[tuple[str, str]]:
    return {(c.case, c.check) for checks in result.checks.values() for c in checks if c.passed is False}


def test_cases_cover_every_profile_and_tier():
    cases = ce.load_cases()
    assert len(cases["brief"]) == 20 and len(cases["outreach"]) == 15 and len(cases["reasons"]["notes"]) == 120
    assert {c["profile"] for c in cases["brief"]} == set(PROFILES)
    assert {c["row"]["risk_tier"] for c in cases["brief"]} == {"critical", "high", "watch", "low"}
    assert {n["note_cause"] for n in cases["reasons"]["notes"]} >= {"none", "price_budget", "competitor"}
    assert len({n["note_id"] for n in cases["reasons"]["notes"]}) == 120


def test_cases_rebuild_into_the_tools_inputs():
    cases = ce.load_cases()
    row = ce.brief_row(cases["brief"][0])
    assert narrate.account_facts(row)["account"]
    draft = ce.outreach_draft(cases["outreach"][0])
    assert draft.email.body.startswith("Hi [first name],") and draft.email.send_on.year >= 2026
    assert list(ce.notes_frame(cases).columns[:4]) == ["note_id", "account_id", "date", "source"]


def test_fixtures_still_match_the_prompts(fixtures_result):
    stale = [c for c in fixtures_result.calls if c.get("stale")]
    assert not stale, (
        "A prompt, schema or case changed, so the bundled fixtures no longer answer the tool's requests. "
        "Rebuild them: renewal-risk claude-eval --rebuild src/renewal_risk/claude_eval_data"
    )


def test_every_planted_mistake_is_caught_and_nothing_else(fixtures_result):
    assert _failures(fixtures_result) == PLANTED


def test_tool_guard_outcome_is_reported(fixtures_result):
    s = ce.summarize(fixtures_result)
    assert s["source"] == "fixtures"
    # The brief guard rejects invented figures, refusals, broken answers, internal words in the talk track and
    # people as owners; an em dash and a long talk track still get through, and the eval shows it.
    assert s["features"]["brief"]["kept_by_tool"]["kept"] == 15
    assert s["features"]["reasons"]["kept_by_tool"]["kept"] == 116
    assert s["features"]["outreach"]["kept_by_tool"]["kept"] == 9
    assert 0 < s["features"]["reasons"]["rules_only_accuracy"] < 1


def test_a_changed_prompt_reads_as_stale_not_as_a_pass(monkeypatch):
    monkeypatch.setattr(narrate, "SYSTEM_PROMPT", narrate.SYSTEM_PROMPT + "\nBe brief.")
    s = ce.summarize(ce.replay(features=["brief"]))
    f = s["features"]["brief"]
    assert f["stale"] == 20 and f["kept_by_tool"]["kept"] == 0
    assert f["checks"]["valid_output"]["passed"] == 0
    assert f["checks"]["figures_in_data"]["scored"] == 0
    assert "no recorded response" in f["failures"][0]["detail"]


def test_collections_email_keeps_its_invoice_question(fixtures_result):
    cases = {c["id"]: c for c in ce.load_cases()["outreach"]}
    collections = [cid for cid, c in cases.items() if c["draft"]["play_id"] == "alert:payment_risk"]
    assert collections
    failed = {case for case, _ in _failures(fixtures_result)}
    assert not set(collections) & failed


def test_request_key_ignores_the_model_only():
    a = {"model": "x", "max_tokens": 10, "system": "s", "messages": [{"role": "user", "content": "hi"}]}
    assert ce.request_key(a) == ce.request_key({**a, "model": "y", "max_tokens": 99})
    assert ce.request_key(a) != ce.request_key({**a, "system": "t"})


def test_estimate_uses_real_requests_and_given_prices():
    est = ce.estimate(model="some-new-model", price_in=1.0, price_out=10.0)
    assert est["calls"] == 38
    b = est["features"]["brief"]
    assert b["calls"] == 20 and b["max_output_tokens"] == 20 * 4000
    assert b["typical_usd"] == round((b["input_tokens"] * 1.0 + b["typical_output_tokens"] * 10.0) / 1e6, 2)
    assert est["features"]["reasons"]["calls"] == 3
    assert est["typical_usd"] < est["ceiling_usd"]
    with pytest.raises(ce.ClaudeEvalError, match="No price on file"):
        ce.estimate(model="some-new-model")
    assert ce.estimate()["model"] == narrate.default_model()


def test_actual_cost_reads_reported_usage():
    calls = [{"usage": {"input_tokens": 1_000_000, "output_tokens": 100_000, "cache_read_input_tokens": 1_000_000}}]
    p = ce.PRICES["claude-opus-5-5"]
    assert ce.actual_cost(calls, p) == round(p["input"] + p["output"] / 10 + p["cache_read"], 4)
    assert ce.actual_cost([{"text": "x"}], p) is None


class _FakeAnthropic:
    """Stands in for the Anthropic client: answers from the fixtures and reports token usage."""

    def __init__(self):
        rec = json.loads(ce._data_path("fixtures.json").read_text(encoding="utf-8"))
        self.by_key = {c["key"]: c for c in rec["calls"]}
        self.messages = self
        self.models: list[str] = []

    def create(self, **kwargs):
        self.models.append(kwargs["model"])
        c = self.by_key[ce.request_key(kwargs)]
        return SimpleNamespace(
            stop_reason=c["stop_reason"],
            content=[SimpleNamespace(type="text", text=c["text"])],
            usage=SimpleNamespace(input_tokens=500, output_tokens=200),
        )


def test_live_records_what_a_replay_scores_the_same(fixtures_result):
    fake = _FakeAnthropic()
    result, recording = ce.live(fake, model="claude-sonnet-5-5")
    assert result.source == "live" and set(fake.models) == {"claude-sonnet-5-5"}
    assert len(recording["calls"]) == 38 and all(c["usage"]["output_tokens"] == 200 for c in recording["calls"])
    again = ce.replay(recording)
    assert again.source == "replay" and again.model == "claude-sonnet-5-5"
    assert _failures(again) == _failures(result) == PLANTED
    assert ce.summarize(result)["actual_cost_usd"] == round(38 * (500 * 2.0 + 200 * 10.0) / 1e6, 4)


def test_cli_replays_the_fixtures_for_free_with_a_warning(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert main(["claude-eval", "--out", str(tmp_path)]) == 0
    md = (tmp_path / "report.md").read_text()
    assert "not Claude" in md and "What these checks can't tell you" in md and "Cost of one live run" in md
    assert chr(0x2014) not in md
    assert json.loads((tmp_path / "report.json").read_text())["source"] == "fixtures"
    assert not (tmp_path / "recording.json").exists()


def test_cli_live_needs_a_key_and_sends_nothing_without_one(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert main(["claude-eval", "--live", "--out", str(tmp_path)]) == 2
    assert "nothing was sent" in capsys.readouterr().err
    assert not (tmp_path / "report.md").exists()


def test_cli_live_refuses_above_the_cost_cap(tmp_path, monkeypatch, capsys):
    class Boom:
        @property
        def messages(self):
            raise AssertionError("no request may be sent above the cost cap")

    monkeypatch.setattr(narrate, "_client", lambda: Boom())
    assert main(["claude-eval", "--live", "--max-cost", "0.5", "--out", str(tmp_path)]) == 2
    assert "above --max-cost" in capsys.readouterr().err


def test_cli_live_writes_a_recording_that_replays(tmp_path, monkeypatch):
    monkeypatch.setattr(narrate, "_client", lambda: _FakeAnthropic())
    out = tmp_path / "live"
    assert main(["claude-eval", "--live", "--features", "outreach", "--out", str(out)]) == 0
    rec = out / "recording.json"
    assert len(json.loads(rec.read_text())["calls"]) == 15
    assert main(["claude-eval", "--recording", str(rec), "--features", "outreach", "--out", str(tmp_path / "r")]) == 0
    assert "Replay of" in (tmp_path / "r" / "report.md").read_text()


def test_cli_estimate_and_bad_feature(capsys):
    assert main(["claude-eval", "--estimate"]) == 0
    assert "Cost of one live run" in capsys.readouterr().out
    assert main(["claude-eval", "--features", "slides"]) == 2
