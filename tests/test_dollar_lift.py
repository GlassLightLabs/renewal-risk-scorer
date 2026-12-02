"""A large expected loss lifts an account to at least high, so the biggest dollar risks never sit in watch."""

from __future__ import annotations

from importlib import resources

import pandas as pd
import pytest
import yaml

from renewal_risk.config import ConfigError, list_profiles, load_config
from renewal_risk.pipeline import TIER_REASON_DOLLARS, assign_tiers, large_expected_loss, score

PROFILES = sorted(list_profiles())


def _profile_with(tmp_path, lift):
    """A copy of the saas profile with its own dollar_lift setting."""
    data = yaml.safe_load(resources.files("renewal_risk").joinpath("profiles", "saas.yaml").read_text())
    data["dollar_lift"] = lift
    path = tmp_path / "custom.yaml"
    path.write_text(yaml.safe_dump(data))
    return load_config(path=path)


@pytest.mark.parametrize("profile", PROFILES)
def test_every_built_in_profile_has_the_rule(profile):
    rule = load_config(profile).dollar_lift
    assert rule is not None
    assert (rule.tier, rule.top_share_of_book, rule.min_expected_loss, rule.max_days_to_renewal) == (
        "high",
        0.05,
        None,
        270,
    )


def test_a_profile_can_turn_the_rule_off(tmp_path):
    assert _profile_with(tmp_path, None).dollar_lift is None


@pytest.mark.parametrize(
    ("lift", "message"),
    [
        ({"tier": "nope", "top_share_of_book": 0.05}, "must be one of the profile's tiers"),
        ({"tier": "high"}, "give top_share_of_book, min_expected_loss or both"),
        ({"tier": "high", "top_share_of_book": 1}, "between 0 and 1"),
        ({"tier": "high", "min_expected_loss": 0}, "must be above 0"),
        ({"tier": "high", "min_expected_loss": 1, "max_days_to_renewal": 900}, "between 0 and 730"),
        ({"tier": "high", "floor": 1}, "use tier, top_share_of_book, min_expected_loss and max_days_to_renewal"),
    ],
)
def test_bad_rules_are_explained(tmp_path, lift, message):
    with pytest.raises(ConfigError, match=message):
        _profile_with(tmp_path, lift)


def test_either_trigger_flags_a_large_loss_inside_the_window(tmp_path):
    cfg = _profile_with(
        tmp_path, {"tier": "high", "top_share_of_book": 0.1, "min_expected_loss": 200_000, "max_days_to_renewal": 270}
    )
    loss = pd.Series([10_000.0] * 7 + [250_000.0, 900_000.0, 900_000.0])
    days = pd.Series([100.0] * 9 + [400.0])
    flagged = large_expected_loss(loss, days, cfg)
    # Row 8 is the top 10% by dollars, row 7 clears the dollar floor, row 9 renews outside the window.
    assert list(flagged[flagged].index) == [7, 8]


def test_lift_only_moves_accounts_up_and_names_the_rule():
    cfg = load_config("saas")
    p = pd.Series([0.15, 0.02, 0.60, 0.15])
    days = pd.Series([100.0, 100.0, 100.0, 100.0])
    big = pd.Series([True, True, True, False])
    downsell = pd.Series([True, False, False, False])
    tier, reason = assign_tiers(p, days, cfg, None, downsell, big)
    assert list(tier) == ["high", "high", "critical", "watch"]
    # A critical account stays critical, and the dollar rule wins over the smaller downsell lift.
    assert list(reason) == [TIER_REASON_DOLLARS, TIER_REASON_DOLLARS, "churn odds", "churn odds"]


@pytest.mark.parametrize("profile", PROFILES)
def test_scored_book_lifts_its_biggest_dollar_risks(trained, books, as_of, profile):
    _, model = trained[profile]
    cfg = load_config(profile)
    r = score(books[profile], cfg, model, as_of=as_of, simulations=200)
    a = r.accounts
    lifted = a[a["tier_reason"] == TIER_REASON_DOLLARS]
    assert r.summary["lifted_for_dollars"] == len(lifted)
    assert (lifted["risk_tier"] == "high").all()
    assert (lifted["days_to_renewal"] <= 270).all()
    # Nothing left in watch or low inside the window has a bigger expected loss than the smallest one lifted.
    if len(lifted):
        rest = a[a["risk_tier"].isin(["watch", "low"]) & (a["days_to_renewal"] <= 270)]
        assert (rest["expected_arr_loss"] < lifted["expected_arr_loss"].min()).all()
    assert len(lifted) <= 0.05 * len(a) + 1
    # An account lifted mostly for a smaller renewal gets the downsell play, so the play fits the risk.
    shrink = lifted[
        (lifted["expected_downsell"] >= 0.5 * lifted["expected_arr_loss"])
        & (lifted["alert_count"] == 0)
        & ~lifted["watermelon"]
    ]
    assert (shrink["save_play"] == "Protect the renewal size").all()
