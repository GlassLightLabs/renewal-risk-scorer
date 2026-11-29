"""A likely downsell lifts a low-tier account onto the watch list, so a renewal that will shrink gets worked."""

from __future__ import annotations

from importlib import resources

import pandas as pd
import pytest
import yaml

from renewal_risk.config import ConfigError, list_profiles, load_config
from renewal_risk.pipeline import TIER_REASON_DOWNSELL, assign_tiers, expected_downsell, likely_downsell, score
from renewal_risk.playbook import recommend

PROFILES = sorted(list_profiles())


def _profile_with(tmp_path, lift):
    """A copy of the saas profile with its own downsell_lift setting."""
    data = yaml.safe_load(resources.files("renewal_risk").joinpath("profiles", "saas.yaml").read_text())
    data["downsell_lift"] = lift
    path = tmp_path / "custom.yaml"
    path.write_text(yaml.safe_dump(data))
    return load_config(path=path)


@pytest.mark.parametrize("profile", PROFILES)
def test_every_built_in_profile_has_the_rule(profile):
    rule = load_config(profile).downsell_lift
    assert rule is not None
    assert (rule.tier, rule.min_contraction_probability, rule.top_share_of_book) == ("watch", 0.35, 0.10)


def test_a_profile_can_turn_the_rule_off(tmp_path):
    assert _profile_with(tmp_path, None).downsell_lift is None


@pytest.mark.parametrize(
    ("lift", "message"),
    [
        ({"tier": "nope", "top_share_of_book": 0.1}, "must be one of the profile's tiers"),
        ({"tier": "watch"}, "give min_contraction_probability, top_share_of_book or both"),
        ({"tier": "watch", "min_contraction_probability": 1.5}, "at most 1"),
        ({"tier": "watch", "top_share_of_book": 1}, "between 0 and 1"),
        ({"tier": "watch", "top_share": 0.1}, "use tier, min_contraction_probability and top_share_of_book"),
    ],
)
def test_bad_rules_are_explained(tmp_path, lift, message):
    with pytest.raises(ConfigError, match=message):
        _profile_with(tmp_path, lift)


def test_lift_only_moves_accounts_up_to_the_lift_tier():
    cfg = load_config("saas")
    p = pd.Series([0.02, 0.02, 0.60, 0.02])
    days = pd.Series([100.0, 100.0, 100.0, 100.0])
    downsell = pd.Series([True, False, True, True])
    alerts = pd.Series([[], [], [], [{"id": "x", "severity": "high", "message": "m"}]])
    tier, reason = assign_tiers(p, days, cfg, alerts, downsell)
    assert list(tier) == ["watch", "low", "critical", "watch"]
    # A downsell never pulls a riskier account down, and an alert that already set watch keeps its reason.
    assert list(reason) == [TIER_REASON_DOWNSELL, "", "churn odds", "high-severity alert"]


def test_either_trigger_flags_a_likely_downsell():
    cfg = load_config("saas")
    arr = pd.Series([100_000.0] * 9 + [5_000_000.0])
    p = pd.Series([0.01] * 10)
    pc = pd.Series([0.40] + [0.10] * 9)
    dollars = expected_downsell(arr, p, pc, 0.25)
    assert dollars.iloc[0] == pytest.approx(100_000 * 0.99 * 0.40 * 0.25)
    flagged = likely_downsell(pc, dollars, cfg)
    # Row 0 clears the probability bar; row 9 is the largest downsell in dollars (top 10% of the book).
    assert list(flagged[flagged].index) == [0, 9]


def test_the_downsell_play_runs_when_nothing_more_specific_does():
    r = recommend("saas", [], [], 120, tier="watch", downsell=True)
    assert r["play"] == "Protect the renewal size"
    medium = [{"id": "champion_left", "severity": "medium", "message": "m"}]
    r = recommend("saas", [], medium, 120, tier="watch", downsell=True)
    assert r["play"] != "Protect the renewal size"
    assert "Protect the renewal size" in r["supporting"]


@pytest.mark.parametrize("profile", PROFILES)
def test_scored_book_lifts_low_accounts_and_gives_them_the_play(trained, books, as_of, profile):
    _, model = trained[profile]
    cfg = load_config(profile)
    r = score(books[profile], cfg, model, as_of=as_of, simulations=200)
    a = r.accounts
    lifted = a[a["tier_reason"] == TIER_REASON_DOWNSELL]
    assert len(lifted) > 0
    assert r.summary["lifted_for_downsell"] == len(lifted)
    assert (lifted["risk_tier"] == "watch").all()
    watch_bar = cfg.tiers[-1].min_churn_probability
    assert (lifted["churn_probability"] < watch_bar).all(), "a lifted account was already above low on churn odds"
    has_play = (lifted["save_play"] == "Protect the renewal size") | lifted["supporting_plays"].map(
        lambda xs: "Protect the renewal size" in xs
    )
    assert has_play.all()
    # The flag is a minority of the book, not most of it.
    assert len(lifted) < 0.2 * len(a)
    assert (a["expected_downsell"] <= a["expected_arr_loss"] + 1).all()
