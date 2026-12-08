from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from renewal_risk.config import load_config
from renewal_risk.narrate import (
    MODEL,
    MODEL_ENV,
    ROLE_WORDS,
    account_facts,
    brief_problems,
    fallback_narrative,
    narrate,
    narrate_one,
    person_owners,
    talk_track_terms,
    to_markdown,
    unsupported_figures,
)
from renewal_risk.pipeline import score


@pytest.fixture(scope="module")
def scored(trained, books, as_of):
    _, model = trained["ai_usage"]
    return score(books["ai_usage"], load_config("ai_usage"), model, as_of=as_of).accounts


class FakeClient:
    def __init__(self, payload=None, stop_reason="end_turn", error=None):
        self.payload, self.stop_reason, self.error, self.calls = payload, stop_reason, error, []
        self.messages = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        text = json.dumps(self.payload)
        return SimpleNamespace(stop_reason=self.stop_reason, content=[SimpleNamespace(type="text", text=text)])


GOOD = {
    "headline": "h",
    "why_at_risk": ["a"],
    "save_plan": [{"action": "x", "owner": "CSM", "when": "now"}],
    "talk_track": "t",
}


def test_fallback_without_api_key(scored, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    briefs = narrate(scored, top=3)
    assert len(briefs) == 3 and all(b["source"] == "rules" for b in briefs)
    assert all(b["save_plan"] for b in briefs)
    assert "Save plan" in to_markdown(briefs)


def test_claude_path_uses_schema_cache_and_latest_model(scored, monkeypatch):
    monkeypatch.delenv(MODEL_ENV, raising=False)
    client = FakeClient(GOOD)
    out = narrate_one(scored.iloc[0], client)
    assert out["headline"] == "h" and out["source"] == MODEL == "claude-opus-5-5"
    call = client.calls[0]
    assert call["output_config"]["format"]["type"] == "json_schema"
    assert call["system"][0]["cache_control"] == {"type": "ephemeral"}
    sent = json.loads(call["messages"][0]["content"].split("\n\n", 1)[1])
    assert sent == json.loads(json.dumps(account_facts(scored.iloc[0]), default=str))


def test_failures_and_refusals_fall_back(scored):
    assert narrate_one(scored.iloc[0], FakeClient(error=RuntimeError("down")))["source"] == "rules"
    refused = narrate_one(scored.iloc[0], FakeClient(GOOD, stop_reason="refusal"))
    assert refused["source"] == "rules" and "declined" in refused["note"]


def test_model_can_be_chosen_by_argument_or_environment(scored, monkeypatch):
    client = FakeClient(GOOD)
    assert narrate_one(scored.iloc[0], client, model="claude-sonnet-5-5")["source"] == "claude-sonnet-5-5"
    monkeypatch.setenv(MODEL_ENV, "claude-haiku-5-5")
    assert narrate_one(scored.iloc[0], client)["source"] == "claude-haiku-5-5"
    assert [c["model"] for c in client.calls] == ["claude-sonnet-5-5", "claude-haiku-5-5"]


FACTS = {
    "arr": 1_154_800.0,
    "expected_arr_loss": 1_033_413.0,
    "churn_probability": 0.875,
    "days_to_renewal": 167,
    "risk_drivers": [{"signal": "Seats in use", "value": "62% of 400"}],
}


def _brief(*why, headline="h", talk="t"):
    return {"headline": headline, "why_at_risk": list(why), "save_plan": [], "talk_track": talk}


def test_figures_from_the_facts_pass_however_they_are_rounded():
    brief = _brief(
        "88% churn risk with $1.03M expected loss on $1.15M ARR",
        "Only 62% of 400 seats in use",
        "About $1.0M at risk, renewing in 167 days",
        talk="Could we find 30 minutes this week, and book 2 weeks of onboarding?",
    )
    assert unsupported_figures(brief, FACTS) == []


def test_made_up_figures_are_named():
    brief = _brief("Usage fell 45% last quarter", "A $5M expansion is on the table", "NPS dropped to 23, health 42,")
    assert unsupported_figures(brief, FACTS) == ["45%", "$5M", "23", "42"]


def test_a_brief_with_a_made_up_figure_is_replaced_by_the_rules_brief(scored):
    bad = GOOD | {"why_at_risk": ["Their spend fell by $987,654 last quarter"]}
    out = narrate_one(scored.iloc[0], FakeClient(bad))
    assert out["source"] == "rules"
    assert "$987,654" in out["note"] and "not in the data" in out["note"]


def test_the_rules_brief_passes_its_own_check(scored):
    for _, row in scored.head(25).iterrows():
        assert unsupported_figures(fallback_narrative(row), account_facts(row)) == []


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"talk_track": "I know churn has been on your mind. Can we talk this week?"}, "'churn' in the talk track"),
        ({"talk_track": "Your health score dipped, so I'd like to catch up."}, "'health score'"),
        ({"save_plan": [{"action": "Book a call", "owner": "Dana", "when": "this week"}]}, "Dana as an owner"),
        ({"talk_track": None}, "incomplete"),
    ],
)
def test_a_brief_that_fails_a_check_is_replaced_by_the_rules_brief(scored, change, reason):
    bad = {k: v for k, v in (GOOD | change).items() if v is not None}
    out = narrate_one(scored.iloc[0], FakeClient(bad))
    assert out["source"] == "rules" and reason in out["note"] and "rules-based brief used" in out["note"]


def test_roles_pass_and_names_dont():
    plan = [{"owner": o} for o in ("CSM", "Account Executive + Finance", "AE with the CSM", "Engagement manager")]
    assert person_owners(plan) == []
    assert person_owners([{"owner": "Dana"}, {"owner": "Priya Shah"}]) == ["Dana", "Priya Shah"]
    assert "csm" in ROLE_WORDS


def test_a_product_model_isnt_a_leak():
    assert brief_problems(GOOD | {"talk_track": "Your new model rollout went well."}, FACTS) == []


def test_the_rules_brief_passes_every_check(trained, books, as_of):
    terms = talk_track_terms()
    for p, (_, model) in trained.items():
        accounts = score(books[p], load_config(p), model, as_of=as_of).accounts
        for _, row in accounts.iterrows():
            assert brief_problems(fallback_narrative(row), account_facts(row), terms=terms) == [], (
                p,
                row["account_id"],
            )
