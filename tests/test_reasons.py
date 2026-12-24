"""Churn-reason analyzer: taxonomy, rules, the checked Claude labels and the dollar roll-ups. No API calls."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from renewal_risk.cli import main
from renewal_risk.config import load_config
from renewal_risk.notes_synth import generate_notes
from renewal_risk.pipeline import score
from renewal_risk.playbook import default_playbook
from renewal_risk.reasons import (
    NO_REASON,
    UNCLEAR,
    ReasonsError,
    _flagging,
    account_causes,
    analyze_reasons,
    check_labels,
    classify,
    estimate_calls,
    evidence_in_note,
    label_schema,
    load_notes,
    load_reasons_config,
    lost_renewals,
    parse_reasons_config,
    reasons_markdown,
    rules_label,
    score_lost,
    write_reasons,
)

PROFILE = "ai_usage"


class FakeClient:
    def __init__(self, payload=None, stop_reason="end_turn", error=None, echo=None):
        self.payload, self.stop_reason, self.error, self.echo, self.calls = payload, stop_reason, error, echo, []
        self.messages = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        payload = self.payload
        if self.echo:  # build a label for every note in the batch
            sent = json.loads(kwargs["messages"][0]["content"].split("\n\n", 1)[1])
            payload = {"labels": [self.echo(n) for n in sent]}
        return SimpleNamespace(
            stop_reason=self.stop_reason, content=[SimpleNamespace(type="text", text=json.dumps(payload))]
        )


@pytest.fixture(scope="module")
def cfg():
    return load_reasons_config()


@pytest.fixture(scope="module")
def sample(trained, books, as_of):
    hist, model = trained[PROFILE]
    sc = load_config(PROFILE)
    result = score(books[PROFILE], sc, model, as_of=as_of)
    lost = score_lost(lost_renewals(hist, as_of), sc)
    notes = generate_notes(result.accounts, lost, profile=PROFILE, as_of=as_of)
    return result, lost, notes


@pytest.fixture(scope="module")
def report(sample):
    result, lost, notes = sample
    return analyze_reasons(notes, open_result=result, lost=lost)


# ------------------------------------------------------------------------------------------ taxonomy


def test_taxonomy_loads_with_groups_plays_and_fixes(cfg):
    assert len(cfg.causes) == 10
    assert {c.group for c in cfg.causes.values()} == {"controllable", "uncontrollable", "involuntary"}
    for c in cfg.causes.values():
        assert c.patterns and c.play["name"] and c.play["steps"] and c.fix and c.owner
    assert set(cfg.symptoms["price_budget"]) <= set(cfg.causes)


def test_every_alert_play_exists_in_the_playbook(cfg):
    pb = default_playbook()
    for c in cfg.causes.values():
        missing = [a for a in c.alert_plays if a not in pb.alerts]
        assert not missing, f"{c.id}: {missing}"


def test_custom_taxonomy_layers_and_can_drop_a_cause(cfg, tmp_path):
    f = tmp_path / "reasons.yaml"
    f.write_text("causes:\n  competitor: null\n  price_budget:\n    label: Commercial terms\n")
    custom = load_reasons_config(f)
    assert "competitor" not in custom.causes
    assert custom.causes["price_budget"].label == "Commercial terms"
    assert custom.causes["price_budget"].patterns == cfg.causes["price_budget"].patterns


def test_bad_taxonomy_is_rejected():
    with pytest.raises(ReasonsError):
        parse_reasons_config({"causes": {"x": {"label": "X", "group": "nonsense", "patterns": ["a"]}}})
    with pytest.raises(ReasonsError):
        parse_reasons_config({"causes": {"x": {"label": "X", "group": "controllable", "patterns": ["("]}}})


# ------------------------------------------------------------------------------------------- rules


@pytest.mark.parametrize(
    ("text", "cause"),
    [
        ("Our champion left in October and nobody owns the renewal.", "sponsor_loss"),
        ("They moved to Norvale after a bake-off.", "competitor"),
        ("Three outages last quarter and the bugs never got fixed.", "product_quality"),
        ("Slow support responses were the main complaint in their survey.", "support_experience"),
        ("Billing error on the last invoice was disputed and never resolved.", "billing_payment"),
        ("They were acquired and the parent company standardizes on its own tools.", "business_change"),
        ("Six months in they were still in implementation.", "onboarding"),
        ("Thanks for the update, see you Thursday.", UNCLEAR),
    ],
)
def test_rules_label_common_notes(cfg, text, cause):
    assert rules_label(text, cfg)["cause"] == cause


def test_rules_ignore_negated_mentions(cfg):
    assert rules_label("No outages this quarter and no bugs reported.", cfg)["cause"] == UNCLEAR


def test_price_next_to_a_value_cause_is_the_symptom(cfg):
    lab = rules_label("Too expensive for what they get; adoption stayed low and nobody logs in.", cfg)
    assert lab["cause"] == "adoption_value"
    assert lab["secondary"] == "price_budget"


def test_evidence_is_the_sentence_with_the_match(cfg):
    lab = rules_label("Good call overall. Their champion left last month; renewal owner unclear.", cfg)
    assert lab["evidence"] == "Their champion left last month; renewal owner unclear."


def test_load_notes_maps_headers_and_sources(tmp_path):
    f = tmp_path / "n.csv"
    pd.DataFrame(
        {
            "Account ID": ["A-1", "A-2"],
            "Created": ["2026-10-01", "2026-11-01"],
            "Type": ["Churn", "Zendesk"],
            "Body": ["x", "y"],
        }
    ).to_csv(f, index=False)
    n = load_notes(f)
    assert list(n["source"]) == ["cancellation", "ticket"]
    assert n["note_id"].is_unique


def test_account_rollup_weights_cancellation_over_ticket(cfg):
    notes = pd.DataFrame(
        {
            "note_id": ["n1", "n2", "n3"],
            "account_id": ["A"] * 3,
            "date": pd.to_datetime(["2026-11-01"] * 3),
            "source": ["cancellation", "ticket", "ticket"],
            "cause": ["sponsor_loss", "product_quality", "product_quality"],
            "secondary": [None, None, None],
            "evidence": ["e1", "e2", "e3"],
            "confidence": ["medium"] * 3,
        }
    )
    res = account_causes(notes, [], cfg)
    assert res["primary_cause"] == "sponsor_loss"
    assert res["contributing_causes"] == ["product_quality"]


def test_signals_explain_a_silent_account(cfg):
    res = account_causes(pd.DataFrame(columns=["note_id", "cause"]), ["champion_left"], cfg)
    assert res["primary_cause"] == "sponsor_loss"
    assert res["basis"] == "signals only"
    assert account_causes(pd.DataFrame(columns=["note_id", "cause"]), [], cfg)["primary_cause"] == NO_REASON


# ---------------------------------------------------------------------------------------- synthetic


def test_notes_are_deterministic(sample):
    result, lost, notes = sample
    again = generate_notes(result.accounts, lost, profile=PROFILE, as_of=pd.Timestamp("2026-12-01").date())
    pd.testing.assert_frame_equal(notes, again)
    assert notes["note_id"].is_unique


def test_lost_renewals_dollars(trained, as_of):
    hist, _ = trained[PROFILE]
    lost = lost_renewals(hist, as_of)
    assert set(lost["outcome"]) <= {"churned", "contracted"}
    churned = lost[lost["outcome"] == "churned"]
    assert (churned["arr_lost"] == churned["arr"]).all()
    assert (lost["arr_lost"] >= 0).all()


# --------------------------------------------------------------------------------------------- report


def test_dollars_add_up_in_both_views(report, sample):
    result, lost, _ = sample
    s = report.summary
    assert sum(v["dollars"] for v in s["lost"]["by_cause"].values()) == pytest.approx(lost["arr_lost"].sum())
    at_risk = result.accounts[result.accounts["risk_tier"] != "low"]
    assert s["at_risk"]["dollars"] == pytest.approx(at_risk["expected_arr_loss"].sum(), rel=1e-6)
    assert sum(v["dollars"] for v in s["at_risk"]["by_cause"].values()) == pytest.approx(s["at_risk"]["dollars"])
    assert sum(v["accounts"] for v in s["lost"]["by_cause"].values()) == len(lost)


def test_quadrant_covers_every_explained_loss(report):
    lost = report.summary["lost"]
    q = sum(v["dollars"] for v in lost["quadrant"].values())
    unexplained = lost["by_cause"].get(NO_REASON, {"dollars": 0})["dollars"]
    assert q + unexplained == pytest.approx(lost["dollars"])
    assert lost["by_group"]["controllable"]["share"] > 0.5


def test_story_accounts_get_their_causes(report):
    a = report.accounts.set_index("account_id")
    assert a.loc["A-90001", "primary_cause"] == "sponsor_loss"
    assert a.loc["A-90002", "primary_cause"] == "product_quality"
    assert a.loc["A-90003", "primary_cause"] == "onboarding"
    assert a.loc["A-90005", "primary_cause"] == "billing_payment"


def test_rules_recover_planted_causes(report):
    pc = report.summary["planted_check"]
    assert pc["account_accuracy"] > 0.7
    assert pc["note_wrong_cause"] < 0.05  # the rules miss subtle notes but rarely name the wrong cause


def test_flagged_lead_time_and_unflagged_losses(report):
    lost = report.summary["lost"]
    f = lost["flagging"]
    fl, un, uc = f["flagged"], f["unflagged"], f["unflagged_controllable"]
    assert fl["accounts"] + un["accounts"] == lost["accounts"]
    assert abs(fl["dollars"] + un["dollars"] - lost["dollars"]) < 1
    q = lost["quadrant"]
    assert uc["accounts"] == q["unexpected_avoidable"]["accounts"]
    assert fl["accounts"] >= q["expected_avoidable"]["accounts"] + q["expected_unavoidable"]["accounts"]
    # the synthetic history snapshots every renewal 60 to 120 days out
    assert 60 <= fl["min_lead_days"] <= fl["median_lead_days"] <= 120
    assert uc["watch_accounts"] <= uc["accounts"] and uc["watch_dollars"] <= uc["dollars"]
    head = " ".join(report.summary["headline"])
    assert "days before renewal" in head and "Unflagged losses:" in head and "hadn't flagged" not in head
    assert "How early the scorecard saw them" in reasons_markdown(report)


def test_flagging_handles_missing_lead_days():
    cfg = load_reasons_config()
    acc = pd.DataFrame(
        {
            "account_id": ["a", "b", "c"],
            "dollars": [100.0, 50.0, 25.0],
            "expected": [True, False, None],
            "risk_tier": ["high", "watch", "low"],
            "group": ["controllable", "controllable", "uncontrollable"],
            "lead_days": [None, 90, 80],
        }
    )
    f = _flagging(acc, cfg)
    assert f["flagged"]["accounts"] == 1 and f["flagged"]["median_lead_days"] is None
    assert f["unflagged"]["accounts"] == 2 and f["unflagged_controllable"]["watch_dollars"] == 50.0


def test_markdown_and_files(report, tmp_path):
    md = reasons_markdown(report)
    assert "## Why we lost customers" in md and "## Why open renewals are at risk" in md
    for line in report.summary["headline"]:
        assert line in md
    paths = write_reasons(report, tmp_path)
    assert {p.name for p in paths.values()} == {
        "churn_reasons.md",
        "reason_accounts.csv",
        "note_labels.csv",
        "reasons_summary.json",
    }
    assert json.loads((tmp_path / "reasons_summary.json").read_text())["lost"]["accounts"] > 0


# ---------------------------------------------------------------------------------------------- Claude


def _notes() -> pd.DataFrame:
    return load_notes(
        pd.DataFrame(
            {
                "note_id": ["n1", "n2"],
                "account_id": ["A-1", "A-2"],
                "date": ["2026-11-01", "2026-11-02"],
                "source": ["cancellation", "call"],
                "text": [
                    "Main reason given was the price. Nobody on the call could say what the copilot changed.",
                    "Weekly sync, nothing new.",
                ],
            }
        )
    )


def test_claude_labels_are_kept_when_they_check_out(cfg):
    client = FakeClient(
        {
            "labels": [
                {
                    "note_id": "n1",
                    "cause": "adoption_value",
                    "secondary": "price_budget",
                    "evidence": "nobody on the call could say what the copilot changed",
                    "confidence": "medium",
                },
                {"note_id": "n2", "cause": "unclear", "secondary": "none", "evidence": "", "confidence": "low"},
            ]
        }
    )
    labels, stats = classify(_notes(), cfg, classifier="claude", client=client, model="m")
    assert list(labels["cause"]) == ["adoption_value", UNCLEAR]
    assert stats["accepted"] == 2 and stats["failed_batches"] == 0
    call = client.calls[0]
    assert call["model"] == "m"
    assert call["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert call["output_config"]["format"]["schema"] == label_schema(cfg)
    assert "arr" not in call["messages"][0]["content"].lower().split("label these notes")[1]


@pytest.mark.parametrize(
    ("bad", "problem"),
    [
        ({"note_id": "n9", "cause": "competitor", "evidence": "x"}, "label for a note that wasn't sent"),
        ({"note_id": "n1", "cause": "aliens", "evidence": "the price"}, "cause outside the taxonomy (aliens)"),
        ({"note_id": "n1", "cause": "competitor", "evidence": "switched to a rival"}, "evidence not found in the note"),
    ],
)
def test_bad_claude_labels_fall_back_to_rules(cfg, bad, problem):
    lab = {"secondary": "none", "confidence": "high", **bad}
    labels, stats = classify(_notes(), cfg, classifier="claude", client=FakeClient({"labels": [lab]}))
    assert problem in stats["problems"]
    rules = classify(_notes(), cfg)[0]
    assert list(labels["cause"]) == list(rules["cause"])
    assert labels["classifier"].str.startswith("rules").all()


def test_refusal_and_errors_fall_back_to_rules(cfg):
    rules = classify(_notes(), cfg)[0]
    for client in (FakeClient({}, stop_reason="refusal"), FakeClient(error=RuntimeError("boom"))):
        labels, stats = classify(_notes(), cfg, classifier="claude", client=client)
        assert stats["failed_batches"] == 1
        assert list(labels["cause"]) == list(rules["cause"])


def test_no_key_means_rules(cfg, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    labels, stats = classify(_notes(), cfg, classifier="claude")
    assert "no ANTHROPIC_API_KEY" in stats["note"]
    assert labels["classifier"].str.startswith("rules").all()


def test_model_env_override(cfg, monkeypatch):
    monkeypatch.setenv("RENEWAL_RISK_CLAUDE_MODEL", "claude-test-model")
    client = FakeClient({"labels": []})
    classify(_notes(), cfg, classifier="claude", client=client)
    assert client.calls[0]["model"] == "claude-test-model"


def test_claude_never_changes_dollars(report, sample, cfg):
    """Even a classifier that labels every note the same way leaves the totals alone: Claude only labels."""
    result, lost, notes = sample
    client = FakeClient(
        echo=lambda n: {
            "note_id": n["note_id"],
            "cause": "competitor",
            "secondary": "none",
            "evidence": n["text"],
            "confidence": "high",
        }
    )
    rep = analyze_reasons(notes, open_result=result, lost=lost, classifier="claude", client=client)
    assert rep.summary["lost"]["dollars"] == report.summary["lost"]["dollars"]
    assert rep.summary["at_risk"]["dollars"] == report.summary["at_risk"]["dollars"]
    assert len(client.calls) == estimate_calls(len(notes))
    assert rep.summary["classifier"]["accepted"] == len(notes)


def test_evidence_check_tolerates_case_and_quotes():
    assert evidence_in_note("They said it’s TOO slow", "they said it's too slow for month-end.")
    assert not evidence_in_note("ok", "ok then")
    assert not evidence_in_note("too fast", "they said it's too slow")


def test_check_labels_drops_duplicates(cfg):
    batch = _notes()
    lab = {"note_id": "n2", "cause": "unclear", "secondary": "none", "evidence": "", "confidence": "low"}
    kept, problems = check_labels([lab, lab], batch, cfg)
    assert list(kept) == ["n2"] and problems == ["second label for the same note"]


# ------------------------------------------------------------------------------------------------ CLI


def test_cli_demo_writes_the_report(tmp_path: Path, capsys):
    out = tmp_path / "r"
    assert main(["reasons", "--demo", "--as-of", "2026-12-01", "--no-add-ons", "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "ARR lost across" in printed and "Claude calls" in printed
    assert (out / "churn_reasons.md").exists()


def test_cli_needs_notes(tmp_path: Path, capsys):
    assert main(["reasons", "--out", str(tmp_path)]) == 2
    assert "--notes" in capsys.readouterr().err


def test_negation_stays_inside_its_sentence(cfg):
    lab = rules_label("Not renewing. Budget cuts across the department.", cfg)
    assert lab["cause"] == "price_budget"


def test_two_lost_renewals_on_one_account_keep_their_own_dollars(as_of):
    """A downsell then a churn on the same account used to report the first loss's dollars twice."""
    past = pd.DataFrame(
        {
            "account_id": ["A1", "A1"],
            "account_name": ["Alder", "Alder"],
            "arr": [100_000.0, 60_000.0],
            "renewed_arr": [60_000.0, 0.0],
            "renewal_date": pd.to_datetime(["2026-03-31", "2026-09-30"]),
            "days_to_renewal": [90.0, 90.0],
            "outcome": ["contracted", "churned"],
        }
    )
    lost = score_lost(lost_renewals(past, as_of), load_config("saas"), as_of=as_of)
    assert sorted(lost["arr_lost"]) == [40_000.0, 60_000.0]
