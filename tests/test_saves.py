"""The save tracker: what counts as a play and a save, results against expectations, and saying what is unproven."""

from __future__ import annotations

import io
import json
import re
from datetime import date

import pandas as pd
import pytest

from renewal_risk.ask import BookSession
from renewal_risk.cli import main
from renewal_risk.config import load_config
from renewal_risk.ingest import ingest
from renewal_risk.saves import (
    SavesError,
    add_renewals,
    apply_outcomes,
    generate_saves,
    headline,
    load_saves_config,
    read_tracker,
    review_saves,
    saves_markdown,
    tracker_csv,
    wilson,
)
from renewal_risk.synth import generate_history

AS_OF = date(2026, 12, 1)


def _scored(**over) -> pd.DataFrame:
    d = {
        "account_id": ["001", "002", "003"],
        "account_name": ["Alder", "Birch", "Cedar"],
        "arr": [100_000.0, 200_000.0, 50_000.0],
        "renewal_date": ["2026-09-30", "2026-10-31", "2027-03-31"],
        "risk_tier": ["critical", "low", "high"],
        "churn_probability": [0.6, 0.05, 0.4],
        "expected_arr_loss": [62_000.0, 12_000.0, 21_000.0],
        "save_play": ["Re-establish sponsorship", "Healthy renewal", "Usage recovery"],
    }
    return pd.DataFrame(d | over)


def _tracker(rows: list[dict]) -> pd.DataFrame:
    base = {
        "renewal_date": "2026-06-30",
        "arr": 100_000,
        "risk_tier": "high",
        "churn_probability": 0.3,
        "recommended_play": "Usage recovery",
    }
    return read_tracker(pd.DataFrame([{"account_id": f"A{i}", **base, **r} for i, r in enumerate(rows)]))[0]


# ------------------------------------------------------------------------------------ keeping the tracker


def test_a_tracked_renewal_keeps_its_first_call():
    t, n = add_renewals(None, _scored(), as_of=date(2026, 7, 1))
    assert n == 3 and t["account_id"].tolist() == ["001", "002", "003"]
    later = _scored(risk_tier=["low", "low", "low"], churn_probability=[0.01, 0.01, 0.01])
    again, n = add_renewals(t, later, as_of=date(2026, 9, 1))
    assert n == 0 and again["risk_tier"].tolist() == ["critical", "low", "high"]
    # The next year's renewal on the same account is a new row, and last year's stays as it was.
    next_year, n = add_renewals(t, _scored(renewal_date=["2027-09-30", "2026-10-31", "2027-03-31"]), as_of=AS_OF)
    assert n == 1 and next_year["account_id"].tolist().count("001") == 2


def test_the_tracker_survives_a_round_trip_with_the_teams_own_columns(tmp_path):
    t, _ = add_renewals(None, _scored(), as_of=date(2026, 7, 1))
    sheet = pd.read_csv(io.StringIO(tracker_csv(t)), dtype=str)
    sheet["exec sponsor"] = "Dana"
    sheet.loc[0, ["play_run", "play_started", "outcome", "renewed_arr", "notes"]] = [
        "Yes", "7/15/2026", "Closed Won", "$90,000", "saved, barely",
    ]  # fmt: skip
    path = tmp_path / "t.csv"
    sheet.to_csv(path, index=False)
    back, warnings = read_tracker(path)
    assert not warnings
    assert back.loc[0, "account_id"] == "001" and back.loc[0, "outcome"] == "renewed"
    assert back.loc[0, "renewed_arr"] == 90_000 and back.loc[0, "play_started"] == pd.Timestamp("2026-07-15")
    grown, n = add_renewals(back, _scored(account_id=["9", "8", "7"]), as_of=AS_OF)
    assert n == 3 and grown["exec_sponsor"].tolist()[:3] == ["Dana"] * 3
    assert "saved, barely" in tracker_csv(grown)


def test_forecast_calls_come_from_the_same_run():
    fc = pd.DataFrame({"account_id": ["001", "002"], "category": ["At risk", "Commit"], "rep_call": ["Commit", ""]})
    t, _ = add_renewals(None, _scored(), as_of=AS_OF, forecast=fc)
    assert t["forecast_category"].tolist()[:2] == ["at_risk", "commit"] and t["rep_call"].tolist()[0] == "commit"
    assert pd.isna(t["forecast_category"].tolist()[2]) and pd.isna(t["rep_call"].tolist()[1])
    with pytest.raises(SavesError, match="forecast_accounts.csv"):
        add_renewals(None, _scored(), as_of=AS_OF, forecast=pd.DataFrame({"x": [1]}))


def test_outcomes_fill_blanks_and_never_overwrite():
    t, _ = add_renewals(None, _scored(), as_of=date(2026, 7, 1))
    t.loc[1, "outcome"] = "renewed"
    closed = pd.DataFrame(
        {
            "account_id": ["001", "002", "003", "777"],
            # 003 is last year's renewal, not the one being tracked.
            "renewal_date": pd.to_datetime(["2026-10-05", "2026-10-31", "2026-03-31", "2026-09-30"]),
            "outcome": ["contracted", "churned", "churned", "renewed"],
            "renewed_arr": [70_000.0, 0.0, 0.0, 1.0],
        }
    )
    out, n = apply_outcomes(t, closed)
    assert n == {"filled": 1, "unmatched": 2, "disagree": 1}
    assert out["outcome"].tolist()[:2] == ["contracted", "renewed"] and pd.isna(out["outcome"].tolist()[2])
    assert out.loc[0, "renewed_arr"] == 70_000


def test_not_a_tracker_says_how_to_start_one():
    with pytest.raises(SavesError, match="--add"):
        read_tracker(pd.DataFrame({"account_id": ["A"], "arr": [1]}))


# -------------------------------------------------------------------------------------------- counting


def test_what_counts_as_a_save():
    t = _tracker(
        [
            {"play_run": "yes", "outcome": "renewed", "renewed_arr": 120_000},  # a save; expansion isn't kept ARR
            {"play_run": "x", "outcome": "contracted", "renewed_arr": 60_000},  # a save that shrank
            {"play_run": "Yes", "outcome": "churned"},
            {"play_run": "no", "outcome": "renewed", "renewed_arr": 100_000},  # nobody ran a play
            {"play_run": "yes", "outcome": "renewed", "risk_tier": "low"},  # never at risk
            {"play_run": "yes", "play_started": "2026-08-01", "outcome": "renewed"},  # too late to have helped
            {"play_run": "", "outcome": ""},  # past its date, nobody wrote it down
            {"play_run": "", "outcome": "", "renewal_date": "2027-02-01"},
        ]
    )
    r = review_saves(t, as_of=AS_OF)
    s = r.summary
    assert s["saves"] == {"at_risk_with_play": 3, "renewed": 2, "arr_with_play": 300_000.0, "arr_kept": 160_000.0}
    assert (s["closed"], s["open"], s["outcome_missing"]["renewals"]) == (6, 1, 1)
    assert s["totals"]["arr_kept"] == 460_000 and s["totals"]["nrr"] == pytest.approx(480 / 600)
    assert any("started after the renewal date" in w for w in s["warnings"])


def test_plays_are_named_the_way_the_playbook_names_them():
    t = _tracker(
        [
            {"play_run": "yes", "outcome": "renewed"},
            {"play_run": "competitive  DEFENSE", "outcome": "renewed"},
            {"play_run": "Exec dinner", "outcome": "churned"},
        ]
    )
    names = {p["play"] for p in review_saves(t, as_of=AS_OF).summary["by_play"]}
    assert names == {"Usage recovery", "Competitive defense", "Exec dinner"}


def test_bad_rows_are_said_and_left_out():
    t, warnings = read_tracker(
        pd.DataFrame(
            {
                "account_id": ["A", "A", "B", "C"],
                "renewal_date": ["2026-06-30", "2026-06-30", "2026-06-30", "someday"],
                "arr": ["100000", "100000", "80,000", "5"],
                "risk_tier": ["high"] * 4,
                "churn_probability": ["30%", "30%", "0.2", "0.1"],
                "outcome": ["renewed", "renewed", "contracted", "maybe"],
            }
        )
    )
    s = review_saves(t, as_of=AS_OF, warnings=warnings).summary
    assert s["tracked"] == 2 and s["totals"]["expected_renewed"] == 1.5
    said = " ".join(s["warnings"])
    for words in ("'maybe'", "twice", "no readable ARR", "couldn't be read", "no renewed ARR"):
        assert words in said


def test_expected_and_actual_by_tier():
    t = _tracker([{"outcome": "churned" if i < 12 else "renewed", "churn_probability": 0.3} for i in range(40)])
    row = review_saves(t, as_of=AS_OF).summary["by_tier"][0]
    assert (row["renewals"], row["churned"], row["expected_rate"]) == (40, 12, 0.7)
    assert row["churn_vs_expected"] == "in line" and row["enough"]
    t = _tracker([{"outcome": "churned", "churn_probability": 0.3} for _ in range(40)])
    assert review_saves(t, as_of=AS_OF).summary["by_tier"][0]["churn_vs_expected"] == "more churn than expected"


# --------------------------------------------------------------------------------------------- honesty


def _arms(n: int, kept_with: int, kept_without: int) -> pd.DataFrame:
    rows = [{"play_run": "yes", "outcome": "renewed" if i < kept_with else "churned"} for i in range(n)]
    rows += [{"play_run": "", "outcome": "renewed" if i < kept_without else "churned"} for i in range(n)]
    return _tracker(rows)


def test_small_samples_are_not_judged():
    lines = " ".join(headline(review_saves(_arms(8, 8, 2), as_of=AS_OF)))
    assert "Too few to compare" in lines and "points" not in lines


def test_a_gap_inside_the_noise_is_called_that():
    assert "can't tell the two apart" in " ".join(headline(review_saves(_arms(40, 30, 27), as_of=AS_OF)))


def test_a_large_gap_still_is_not_proof():
    r = review_saves(_arms(60, 55, 25), as_of=AS_OF)
    text = " ".join(headline(r))
    assert "50 points more often" in text and "not proof the play caused it" in text
    assert r.summary["same_tier"]["range"][0] > 0
    assert "not proof the play caused it" in saves_markdown(r)


def test_the_comparison_stays_inside_a_tier():
    """Plays on risky accounts and none on safe ones: the raw rates would blame the plays."""
    rows = []
    for tier, plays, none, rate in (("critical", 40, 20, 0.5), ("low", 20, 200, 1.0)):
        for n, ran in ((plays, "yes"), (none, "")):
            rows += [
                {"risk_tier": tier, "play_run": ran, "outcome": "renewed" if i < n * rate else "churned"}
                for i in range(n)
            ]
    s = review_saves(_tracker(rows), as_of=AS_OF).summary
    assert s["same_tier"]["gap"] == 0


def test_wilson_range():
    lo, hi = wilson(10, 20)
    assert (round(lo, 3), round(hi, 3)) == (0.299, 0.701)
    assert wilson(0, 0) == (0.0, 1.0)
    assert wilson(20, 20)[0] < 0.9 and wilson(20, 20)[1] == pytest.approx(1.0)


def test_rep_and_model_commits_are_compared_on_the_same_renewals():
    rows = [{"forecast_category": "Commit", "rep_call": "Commit", "outcome": "renewed"} for _ in range(20)]
    rows += [{"forecast_category": "At risk", "rep_call": "Commit", "outcome": "churned"} for _ in range(5)]
    rows += [{"forecast_category": "At risk", "rep_call": "", "outcome": "churned"} for _ in range(3)]
    rep = review_saves(_tracker(rows), as_of=AS_OF).summary["forecast"]["rep"]
    assert rep["both_called"] == 25
    assert (rep["rep_commit"]["churned"], rep["model_commit"]["churned"]) == (5, 0)


# -------------------------------------------------------------------------------- rules, files, sample


def test_rules_are_checked():
    assert load_saves_config(settings={"min_to_judge": 30}).min_to_judge == 30
    for bad in ({"min_to_judge": 1}, {"match_days": 1.5}, {"at_risk_tiers": "critical"}, {"typo": 1}):
        with pytest.raises(SavesError):
            load_saves_config(settings=bad)


@pytest.fixture(scope="module")
def sample() -> pd.DataFrame:
    hist, _ = ingest(generate_history(2400, profile="ai_usage", as_of=AS_OF), as_of=AS_OF, require_outcome=True)
    return generate_saves(hist, load_config("ai_usage"), as_of=AS_OF, n=300)


def test_the_sample_is_made_up_and_reads_like_a_year(sample):
    s = review_saves(sample, as_of=AS_OF).summary
    assert s["tracked"] == 300 and s["outcome_missing"]["renewals"] == 8
    churn = {r["tier"]: 1 - r["renewal_rate"] for r in s["by_tier"]}
    assert churn["critical"] > churn["low"]
    assert s["forecast"]["by_category"] and s["forecast"]["rep"]
    json.dumps(s)
    assert not re.search(r"\bnan\b", saves_markdown(review_saves(sample, as_of=AS_OF)), re.I)


def test_the_command_starts_grows_and_reports(tmp_path, capsys):
    run = tmp_path / "run"
    run.mkdir()
    _scored().to_csv(run / "scored_accounts.csv", index=False)
    (run / "summary.json").write_text(json.dumps({"summary": {"as_of": "2026-07-01"}}))
    tracker, out = tmp_path / "save_tracker.csv", ["--as-of", "2026-12-01", "--out", str(tmp_path / "o")]
    assert main(["saves", str(tracker), *out]) == 2
    assert "Start one from a scored book" in capsys.readouterr().err
    assert main(["saves", str(tracker), "--add", str(run / "scored_accounts.csv"), *out]) == 0
    assert "Next: open" in capsys.readouterr().out
    sheet = pd.read_csv(tracker, dtype=str)
    assert set(sheet["tracked_on"]) == {"2026-07-01"} and sheet["account_id"].tolist() == ["001", "002", "003"]
    closed = tmp_path / "closed.csv"
    closed.write_text("Account ID,ARR,Renewal Date,Outcome,Renewed ARR\n001,100000,2026-09-30,Closed Lost,0\n")
    assert main(["saves", str(tracker), "--outcomes", str(closed), *out]) == 0
    assert "Filled in 1 outcome" in capsys.readouterr().out
    assert pd.read_csv(tracker)["outcome"].tolist()[0] == "churned"
    before = pd.read_csv(tmp_path / "save_tracker.previous.csv")
    assert before["outcome"].isna().all()  # the version before each change is kept
    assert (tmp_path / "o" / "saves.md").read_text().startswith("# Save tracker")


def test_demo_does_not_touch_your_tracker(tmp_path, capsys):
    mine = tmp_path / "save_tracker.csv"
    mine.write_text("keep me")
    assert main(["saves", str(mine), "--demo", "--out", str(tmp_path / "o")]) == 2
    assert mine.read_text() == "keep me"


def test_the_assistant_gets_results_only_with_a_tracker(tmp_path):
    book = tmp_path / "book.csv"
    book.write_text("Account ID,ARR,Renewal Date\nA1,100000,2027-01-15\n")
    assert BookSession.from_files(book, as_of=AS_OF).save_results()["available"] is False
    t = tmp_path / "t.csv"
    t.write_text(tracker_csv(_arms(8, 8, 2)))
    s = BookSession.from_files(book, saves=t, as_of=AS_OF)
    assert s.describe()["can_answer"]["save_results"]
    out = s.save_results(status="closed", limit=5)
    assert "not proof" in out["read_this_first"] and "Too few" in out["play_against_no_play"]
    assert out["matched"] == 16 and len(out["renewals"]) == 5
