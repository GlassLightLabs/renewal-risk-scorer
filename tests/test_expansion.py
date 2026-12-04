from __future__ import annotations

import copy
import json
import math

import pandas as pd
import pytest

from renewal_risk.cli import main
from renewal_risk.config import load_config
from renewal_risk.expansion import (
    CARE,
    FIX_FIRST,
    MOTIONS,
    NOW,
    TARGET,
    ExpansionError,
    expansion_markdown,
    find_account,
    find_expansion,
    load_expansion_config,
    plan_table,
    write_expansion,
)
from renewal_risk.pipeline import score
from renewal_risk.synth import PROFILES

CFG = load_expansion_config()


@pytest.fixture(scope="module")
def scored(trained, books, as_of):
    return {p: score(books[p], load_config(p), trained[p][1], as_of=as_of) for p in PROFILES}


@pytest.fixture(scope="module")
def plans(scored, books):
    return {p: find_expansion(scored[p], books[p]) for p in PROFILES}


def acct(**kw) -> pd.Series:
    """A healthy, low-risk account with no usage fields; tests add the signals they need."""
    base = {
        "account_id": "A-1",
        "account_name": "Test Co",
        "arr": 100_000.0,
        "risk_tier": "low",
        "churn_probability": 0.03,
        "contraction_probability": 0.05,
        "health_score": 70.0,
        "watermelon": False,
        "alerts": [],
        "days_to_renewal": 300.0,
        "renewal_date": pd.Timestamp("2027-09-27"),
    }
    base.update(kw)
    return pd.Series(base)


# ------------------------------------------------------------------------------------------- the rules file


def test_default_rules_load():
    assert set(CFG.labels) == set(MOTIONS) and set(CFG.plays) == set(MOTIONS)
    assert CFG.fix_tiers == ("critical", "high")
    assert 0 < CFG.target_utilization <= 1
    assert all(0 < p <= 1 for p in CFG.base_likelihood.values())
    assert CFG.base_likelihood["seat_true_up"] > CFG.base_likelihood["upgrade"]  # existing usage closes more often


def test_override_layers_on_the_built_in_rules(tmp_path):
    f = tmp_path / "rules.yaml"
    f.write_text("motions:\n  upgrade:\n    size_share_of_arr: 0.3\nfix_first:\n  tiers: [critical]\n")
    cfg = load_expansion_config(f)
    assert cfg.upgrade_share_of_arr == 0.3 and cfg.base_likelihood["upgrade"] == CFG.base_likelihood["upgrade"]
    assert cfg.fix_tiers == ("critical",)
    assert cfg.upgrade_rules == CFG.upgrade_rules  # untouched keys survive


@pytest.mark.parametrize(
    "yaml_text",
    [
        "motions:\n  seat_growth:\n    likelihood: 1.5\n",
        "motions:\n  seats:\n    target_utilization: banana\n",
        "motions:\n  seat_growth:\n    growing_seat_utilization: 0.95\n",
        "care:\n  tiers:\n    watch: 1.4\n",
        "care:\n  alerts:\n    detractor: 0.7\n",
        "evidence:\n  - {field: nps, op: '>=', value: 9, label: NPS, motions: [resell]}\n",
        "motions:\n  upgrade:\n    rules:\n      - [{field: nps, op: '~', value: 9, label: NPS}]\n",
        "plays:\n  upgrade: {name: '', steps: []}\n",
    ],
)
def test_bad_rules_fail_with_a_clear_error(tmp_path, yaml_text):
    f = tmp_path / "rules.yaml"
    f.write_text(yaml_text)
    with pytest.raises(ExpansionError, match="Expansion rules"):
        load_expansion_config(f)


# ----------------------------------------------------------------------------------------------- motions


def test_seat_growth_is_sized_to_headroom_after_growth():
    # 90 of 100 seats in use, users up 20%: 90 x 1.2 / 0.85 = 127.06 -> 128 seats, 28 to add at $1,000 a seat.
    r = find_account(acct(seat_utilization=0.9, licensed_seats=100, active_users=90, usage_trend_pct=20), CFG)
    assert r is not None and r["primary_motion"] == "seat_growth"
    o = r["opportunities"][0]
    assert o["potential"] == pytest.approx(28 * 1000)
    assert "28 seats at $1k a seat" in o["sizing"]
    assert "90 of 100 seats in use (90%)" in o["signals"][0]


def test_seats_past_the_entitlement_are_a_true_up_and_the_headroom_is_seat_expansion():
    # 110 users on 100 seats: the 10 seats already in use are the true-up. 110 / 0.85 = 129.4 -> 130 seats, so the
    # other 20 are headroom, sold as seat expansion at that motion's lower likelihood.
    r = find_account(acct(seat_utilization=1.1, licensed_seats=100, active_users=110), CFG)
    assert r is not None
    by = {o["motion"]: o for o in r["opportunities"]}
    assert by["seat_true_up"]["potential"] == pytest.approx(10 * 1000)
    assert "10 seats already in use beyond the 100 licensed" in by["seat_true_up"]["sizing"]
    assert by["seat_growth"]["potential"] == pytest.approx(20 * 1000)
    assert "on top of the true-up" in by["seat_growth"]["sizing"]
    assert by["seat_true_up"]["likelihood"] > by["seat_growth"]["likelihood"]


def test_exactly_full_seats_have_nothing_to_true_up():
    # Every seat in use but none over: there is no overage to bill, only headroom to sell.
    r = find_account(acct(seat_utilization=1.0, licensed_seats=100, active_users=100), CFG)
    assert r is not None and [o["motion"] for o in r["opportunities"]] == ["seat_growth"]
    assert r["opportunities"][0]["potential"] == pytest.approx(18 * 1000)  # 100 / 0.85 = 117.6 -> 118


def test_seats_below_the_thresholds_or_without_data_show_nothing():
    assert find_account(acct(seat_utilization=0.7, licensed_seats=100, active_users=70), CFG) is None
    # 80% used but users flat: not enough on its own.
    assert find_account(acct(seat_utilization=0.8, licensed_seats=100, active_users=80, usage_trend_pct=2), CFG) is None
    assert find_account(acct(seat_utilization=0.95), CFG) is None  # no seat counts to size it


def test_seat_price_excludes_the_usage_commit():
    # $100k ARR of which $60k is a usage commit: seats are priced on the $40k that is seat revenue.
    r = find_account(acct(seat_utilization=1.0, licensed_seats=40, active_users=40, committed_spend=60_000.0), CFG)
    assert r is not None
    o = next(o for o in r["opportunities"] if o["motion"] == "seat_growth")
    assert o["potential"] == pytest.approx(8 * 1000)  # 40 / 0.85 = 47.06 -> 48 seats at $40k / 40


def test_commit_expansion_recommits_at_the_run_rate():
    # $100k commit, run rate 150% of commit, consumption up 10%: annual 165k, re-commit 90% = 148.5k.
    rec = acct(
        committed_spend=100_000.0, projected_commit_use_pct=140, run_rate_vs_commit_pct=150, consumption_trend_pct=10
    )
    r = find_account(rec, CFG)
    assert r is not None and r["primary_motion"] == "commit_expansion"
    assert r["opportunities"][0]["potential"] == pytest.approx(48_500)
    assert find_account(acct(committed_spend=100_000.0, projected_commit_use_pct=105), CFG) is None


def test_hours_and_coverage_motions():
    hours = find_account(acct(hours_pacing_pct=150, contracted_hours=1000), CFG)
    assert hours is not None and hours["primary_motion"] == "hours_expansion"
    assert hours["opportunities"][0]["potential"] == pytest.approx(100_000 * 1.5 * 0.9 - 100_000)
    cov = find_account(acct(contract_coverage_pct=60, installed_units=100, units_under_contract=60), CFG)
    assert cov is not None and cov["primary_motion"] == "coverage_attach"
    # 40 uncovered, half captured = 20 units at $100k / 60 a unit.
    assert cov["opportunities"][0]["potential"] == pytest.approx(round(20 * 100_000 / 60))


def test_upgrade_needs_every_check_in_one_rule_set():
    assert find_account(acct(feature_adoption_pct=80, health_score=60), CFG) is None
    r = find_account(acct(feature_adoption_pct=80, health_score=75), CFG)
    assert r is not None and r["primary_motion"] == "upgrade"
    assert r["opportunities"][0]["potential"] == pytest.approx(20_000)


def test_small_opportunities_are_dropped_and_totals_capped():
    # One seat on a $10k account ($100 a seat) is under the $1,000 floor.
    tiny = acct(arr=10_000.0, seat_utilization=0.9, licensed_seats=100, active_users=90)
    assert find_account(tiny, CFG) is None
    big = acct(hours_pacing_pct=300, feature_adoption_pct=90, health_score=90)
    r = find_account(big, CFG)
    assert r is not None and r["capped"]
    assert r["potential_arr"] <= CFG.max_share_of_arr * 100_000 + 1


def test_likelihood_moves_with_the_account_and_is_capped():
    weak = find_account(acct(hours_pacing_pct=150, health_score=45), CFG)
    strong = find_account(
        acct(hours_pacing_pct=150, health_score=95, exec_sponsor=True, nps=10, days_to_renewal=90.0), CFG
    )
    assert weak is not None and strong is not None
    assert weak["likelihood"] < CFG.base_likelihood["hours_expansion"] < strong["likelihood"]
    assert strong["likelihood"] <= CFG.max_likelihood
    assert {"executive sponsor", "NPS 10", "renewal in 90 days"} <= set(strong["opportunities"][0]["moved_by"])


# ------------------------------------------------------------------------------------------- the risk gate


@pytest.mark.parametrize("tier", ["critical", "high"])
def test_high_risk_accounts_are_fix_first_with_the_reason(tier):
    r = find_account(acct(hours_pacing_pct=150, risk_tier=tier, churn_probability=0.5), CFG)
    assert r is not None and r["status"] == FIX_FIRST
    assert r["expected_arr"] == 0 and r["held_back_arr"] > 0
    assert r["caveats"][0].startswith(f"Risk tier is {tier} (50% churn odds)")


def test_high_churn_odds_are_fix_first_even_outside_the_tier_window():
    r = find_account(acct(hours_pacing_pct=150, risk_tier="watch", churn_probability=0.3), CFG)
    assert r is not None and r["status"] == FIX_FIRST and "30% churn odds" in r["caveats"][0]


def test_a_blocking_alert_is_fix_first_on_a_low_tier_account():
    r = find_account(acct(hours_pacing_pct=150, alerts=[{"id": "competitor_eval"}]), CFG)
    assert r is not None and r["status"] == FIX_FIRST and "competitor" in r["caveats"][0]


def test_watch_and_caution_signals_expand_with_care_at_lower_odds():
    clean = find_account(acct(hours_pacing_pct=150), CFG)
    care = find_account(
        acct(hours_pacing_pct=150, risk_tier="watch", tier_reason="likely downsell", alerts=[{"id": "champion_left"}]),
        CFG,
    )
    assert clean is not None and care is not None
    assert clean["status"] == TARGET and not clean["caveats"]
    assert care["status"] == CARE and len(care["caveats"]) == 2
    assert "likely downsell" in care["caveats"][0]
    assert care["likelihood"] == pytest.approx(clean["likelihood"] * 0.75 * 0.7, abs=0.002)


LIFTED = {"risk_tier": "high", "tier_reason": "large expected loss", "churn_probability": 0.04}


def test_a_tier_lifted_for_size_alone_is_expanded_with_care():
    rec = acct(seat_utilization=0.95, licensed_seats=100, active_users=95, **LIFTED)
    r = find_account(rec, CFG)
    assert r is not None and r["status"] == CARE
    assert "for its size, not its odds" in r["caveats"][0] and "secure the renewal terms" in r["caveats"][0]
    plain = find_account(acct(seat_utilization=0.95, licensed_seats=100, active_users=95), CFG)
    assert plain is not None
    assert r["expected_arr"] == pytest.approx(plain["expected_arr"] * CFG.size_lift_mult, rel=0.01)
    # Mostly a smaller renewal: the caveat says so.
    rec2 = acct(
        seat_utilization=0.95,
        licensed_seats=100,
        active_users=95,
        expected_downsell=9000.0,
        expected_arr_loss=12000.0,
        **LIFTED,
    )
    r2 = find_account(rec2, CFG)
    assert r2 is not None and "protect its size" in r2["caveats"][0]
    # Its own odds still gate it, and the rules can send every high-tier account to fix first.
    risky = find_account(
        acct(seat_utilization=0.95, licensed_seats=100, active_users=95, **{**LIFTED, "churn_probability": 0.3}), CFG
    )
    assert risky is not None and risky["status"] == FIX_FIRST
    strict = copy.deepcopy(CFG.raw)
    strict["fix_first"]["size_lift"] = True
    from renewal_risk.expansion import parse_expansion_config

    r3 = find_account(rec, parse_expansion_config(strict))
    assert r3 is not None and r3["status"] == FIX_FIRST


def test_timing_bundles_near_renewals_and_trues_up_now():
    near = find_account(acct(hours_pacing_pct=150, days_to_renewal=60.0, renewal_date=pd.Timestamp("2027-01-30")), CFG)
    far = find_account(acct(hours_pacing_pct=150), CFG)
    assert near is not None and far is not None
    assert near["when"] == "Renewal Q1 2027" and near["timing"].startswith("Quote it with the renewal on Jan 30, 2027")
    assert far["when"] == NOW and far["timing"].startswith("Mid-term add-on now")
    past = find_account(acct(hours_pacing_pct=150, days_to_renewal=-5.0, renewal_date=pd.Timestamp("2026-11-26")), CFG)
    assert past is not None and "has passed" in past["timing"]


# ------------------------------------------------------------------------------------------- whole books


@pytest.mark.parametrize("profile", PROFILES)
def test_every_profile_finds_expansion_and_gates_risk(plans, scored, profile):
    plan = plans[profile]
    a, s = plan.accounts, plan.summary
    assert len(a) > 0 and s["expected_arr"] > 0
    # No account the scorer rates critical or high is ever an expansion target. One rated high only for its size
    # is gated on its own odds, so it can be expanded with care; every other critical or high account is fix first.
    risky = a["risk_tier"].isin(["critical", "high"])
    assert (a.loc[risky, "status"] != TARGET).all()
    lifted = (
        a["account_id"].map(scored[profile].accounts.set_index("account_id")["tier_reason"]) == "large expected loss"
    )
    assert (a.loc[risky & ~lifted, "status"] == FIX_FIRST).all()
    assert (a.loc[a["status"] == FIX_FIRST, "expected_arr"] == 0).all()
    assert (a.loc[a["status"] == FIX_FIRST, "caveats"].map(len) > 0).all()
    assert (a.loc[a["status"] == CARE, "caveats"].map(len) > 0).all()
    # Targets come first, ranked by expected expansion.
    live = a[a["status"] != FIX_FIRST]
    assert live["expected_arr"].is_monotonic_decreasing
    assert (a["status"] == FIX_FIRST).idxmax() == len(live) or not (a["status"] == FIX_FIRST).any()
    assert a["rank"].tolist() == list(range(1, len(a) + 1))
    # The summary adds up.
    assert s["expected_arr"] == pytest.approx(live["expected_arr"].sum())
    assert sum(v["accounts"] for v in s["by_status"].values()) == len(a)
    assert sum(w["expected_arr"] for w in s["by_when"]) == pytest.approx(s["expected_arr"], abs=1)
    assert sum(v["expected_arr"] for v in s["by_motion"].values()) == pytest.approx(s["expected_arr"], abs=len(a))
    assert (a["potential_arr"] <= a["arr"] * plan.config.max_share_of_arr + 1).all()
    nrr = s["nrr"]
    # Expansion counts in NRR only on accounts that renew.
    assert 0 < nrr["expected_expansion"] <= s["expected_arr"]
    assert nrr["expected_nrr"] == pytest.approx(
        nrr["expected_grr"] + nrr["expected_expansion"] / nrr["book_arr"], abs=1e-4
    )
    years = [(w["when"][-4:], w["when"]) for w in s["by_when"] if w["when"] != NOW]
    assert years == sorted(years)  # renewal quarters in time order


def test_profiles_reach_their_own_motions(plans):
    motions = {p: set(plans[p].summary["by_motion"]) for p in PROFILES}
    assert "seat_growth" in motions["saas"] or "seat_true_up" in motions["saas"]
    assert "commit_expansion" in motions["ai_usage"] and "commit_expansion" in motions["consumption"]
    assert "hours_expansion" in motions["services"]
    assert "coverage_attach" in motions["hardware"]


def test_book_without_usage_fields_finds_nothing(scored, books):
    usage = [
        "licensed_seats",
        "active_users",
        "seat_utilization",
        "feature_adoption_pct",
        "usage_trend_pct",
    ]
    plan = find_expansion(scored["saas"], books["saas"].drop(columns=usage, errors="ignore"))
    # The scored frame still carries a few signals, but the seat motions have nothing to size.
    assert "seat_growth" not in plan.summary["by_motion"] and "seat_true_up" not in plan.summary["by_motion"]


# ------------------------------------------------------------------------------------------------ output


def test_outputs_are_written_and_readable(plans, tmp_path):
    plan = plans["ai_usage"]
    paths = write_expansion(plan, tmp_path, top=5)
    csv = pd.read_csv(paths["csv"])
    assert len(csv) == len(plan.accounts)
    assert {"status", "motion", "potential_arr", "likelihood", "expected_arr", "play", "caveats", "why"} <= set(
        csv.columns
    )
    summary = json.loads(paths["summary"].read_text())
    assert summary["expected_arr"] == pytest.approx(plan.summary["expected_arr"])
    md = paths["markdown"].read_text()
    for heading in ("## Summary", "## By motion", "## When it lands", "expansion targets", "## Rules used"):
        assert heading in md
    assert md.count("- Play: ") == 5
    assert "—" not in md and "—" not in " ".join(csv["why"]) + " ".join(csv["caveats"].fillna(""))
    assert plan_table(plan)["play_steps"].map(type).eq(str).all()


def test_markdown_lists_fix_first_accounts_with_why(plans):
    plan = next(plans[p] for p in PROFILES if plans[p].summary["by_status"]["fix_first"]["accounts"])
    md = expansion_markdown(plan)
    assert "## Fix first" in md and "Don't propose an expansion until the save play has worked." in md


def test_empty_book_writes_empty_outputs(scored, books, tmp_path):
    empty = copy.copy(scored["saas"])
    empty.accounts = scored["saas"].accounts.iloc[0:0]
    plan = find_expansion(empty, books["saas"])
    assert len(plan.accounts) == 0 and plan.summary["expected_arr"] == 0
    paths = write_expansion(plan, tmp_path)
    assert "# Expansion signals" in paths["markdown"].read_text()


def test_cli_expand_on_a_csv(books, trained, tmp_path, capsys):
    book_csv = tmp_path / "book.csv"
    books["services"].to_csv(book_csv, index=False)
    model = tmp_path / "model.json"
    trained["services"][1].save(model)
    out = tmp_path / "o"
    rc = main(["expand", str(book_csv), "--model", str(model), "--as-of", "2026-12-01", "--out", str(out)])
    assert rc == 0
    text = capsys.readouterr().out
    assert "expected expansion" in text and "fix first" in text and "NRR" in text
    assert (out / "expansion_plan.md").exists() and (out / "expansion_plan.csv").exists()


def test_cli_expand_rejects_bad_rules(books, tmp_path, capsys):
    book_csv = tmp_path / "book.csv"
    books["saas"].to_csv(book_csv, index=False)
    bad = tmp_path / "bad.yaml"
    bad.write_text("likelihood:\n  max: 3\n")
    assert main(["expand", str(book_csv), "--expansion-config", str(bad), "--out", str(tmp_path / "o")]) == 2
    assert "Expansion rules" in capsys.readouterr().err


def test_seat_math_rounds_up_to_whole_seats():
    r = find_account(acct(seat_utilization=0.92, licensed_seats=50, active_users=46), CFG)
    assert r is not None
    added = r["opportunities"][0]["potential"] / (100_000 / 50)
    assert added == math.ceil(46 / 0.85) - 50
