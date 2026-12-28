from __future__ import annotations

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from renewal_risk.model import RiskModel, describe_value, rank_columns, reason_codes


@pytest.mark.parametrize("profile", ["saas", "consumption", "hardware", "services", "ai_usage"])
def test_model_beats_chance_and_stack_matches_or_beats_scorecard(trained, profile):
    _, model = trained[profile]
    m = model.churn.metrics
    assert m["roc_auc"] > 0.75
    assert model.blend is not None
    assert model.blend.metrics["roc_auc"] >= m["scorecard_baseline"]["roc_auc"] - 0.01
    assert model.blend.metrics["brier"] <= m["scorecard_baseline"]["brier"] + 0.002
    assert "cross-validation" in m["evaluation"]


def test_calibration_is_reasonable(trained):
    hist, model = trained["saas"]
    p = model.churn.predict(model.matrix(hist))
    observed = (hist["outcome"] == "churned").mean()
    assert abs(p.mean() - observed) < 0.03


def test_monotone_constraints_hold(trained, books):
    _, model = trained["saas"]
    X = model.matrix(books["saas"]).copy()
    base = model.churn.predict(X)
    X2 = X.copy()
    X2["seat_utilization"] = X2["seat_utilization"] + 0.3  # more active seats must never raise risk
    assert np.all(model.churn.predict(X2) <= base + 1e-9)
    X3 = X.copy()
    X3["days_past_due"] = X3["days_past_due"].fillna(0) + 60  # a later invoice must never lower risk
    assert np.all(model.churn.predict(X3) >= base - 1e-9)


def test_save_load_roundtrip(trained, books, tmp_path):
    _, model = trained["ai_usage"]
    path = tmp_path / "m.json"
    model.save(path)
    loaded = RiskModel.load(path)
    a = model.predict(books["ai_usage"])
    b = loaded.predict(books["ai_usage"])
    assert np.allclose(a["churn_probability"], b["churn_probability"])
    assert loaded.blend is not None and loaded.profile == "ai_usage"
    assert "booster" in path.read_text()[:2000] or path.stat().st_size > 1000


def test_load_rejects_other_files(tmp_path):
    p = tmp_path / "x.json"
    p.write_text('{"format": "something-else"}')
    with pytest.raises(ValueError):
        RiskModel.load(p)


def test_reason_codes_are_structured_and_ordered(trained, books):
    _, model = trained["saas"]
    book = books["saas"]
    contrib = model.churn.contributions(model.matrix(book))
    risks, protects = reason_codes(contrib, book, model.features)
    for items in risks:
        effects = [i["effect"] for i in items]
        assert effects == sorted(effects, reverse=True)
        assert all(set(i) == {"feature", "group", "label", "value", "effect"} for i in items)
    assert all(i["effect"] < 0 for items in protects for i in items)


def test_rank_columns_orders_ties_and_gaps_like_pandas():
    rng = np.random.default_rng(3)
    values = np.round(rng.normal(size=(300, 24)), 1)  # one decimal, so nearly every row has ties
    values[rng.random(values.shape) < 0.1] = np.nan
    for row, ranked in zip(values, rank_columns(values), strict=True):
        assert ranked == pd.Series(row).sort_values(ascending=False).dropna().index.tolist()


def test_reason_values_match_the_account_they_describe(trained, books):
    """Reasons are written from plain dicts for speed; they must read the same as from the account's own row."""
    _, model = trained["saas"]
    book = books["saas"].sample(frac=1, random_state=1)  # labels out of order, so a position mix-up would show
    specs = {f.name: f for f in model.features}
    risks, protects = reason_codes(model.churn.contributions(model.matrix(book)), book, model.features)
    assert risks.index.equals(book.index)
    for items in (risks, protects):
        for label, reasons in items.items():
            for r in reasons:
                assert r["value"] == describe_value(specs[r["feature"]], book.loc[label])


def test_command_line_starts_without_the_modeling_libraries():
    code = "import sys, renewal_risk.cli; sys.exit(bool({'lightgbm', 'sklearn'} & set(sys.modules)))"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_shap_values_add_up_to_the_raw_score(trained, books):
    _, model = trained["hardware"]
    X = model.matrix(books["hardware"])
    full = model.churn.booster.predict(
        X[model.churn.feature_names], pred_contrib=True, num_iteration=model.churn.booster.best_iteration
    )
    raw = model.churn.booster.predict(
        X[model.churn.feature_names], raw_score=True, num_iteration=model.churn.booster.best_iteration
    )
    assert np.allclose(full.sum(axis=1), raw, atol=1e-6)


def test_training_needs_enough_outcomes(trained):
    from renewal_risk.config import load_config
    from renewal_risk.model import train

    hist, _ = trained["saas"]
    tiny = hist.head(60).copy()
    tiny["outcome"] = "renewed"
    with pytest.raises(ValueError, match="churned"):
        train(tiny, load_config("saas"))


def test_arr_capture_ranks_by_expected_churned_arr():
    import numpy as np

    from renewal_risk.metrics import arr_capture_at

    # One big account at modest risk churns; small accounts at high risk renew.
    y = np.array([1, 0, 0, 0, 0])
    p = np.array([0.3, 0.9, 0.8, 0.7, 0.1])
    arr = np.array([1_000_000.0, 10_000.0, 10_000.0, 10_000.0, 10_000.0])
    assert arr_capture_at(y, p, arr, 0.2) == 1.0
