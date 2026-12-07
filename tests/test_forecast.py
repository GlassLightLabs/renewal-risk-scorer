from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from renewal_risk.cli import main
from renewal_risk.config import load_config
from renewal_risk.expansion import FIX_FIRST, find_expansion, write_expansion
from renewal_risk.forecast import (
    AT_RISK,
    BEST_CASE,
    COMMIT,
    ForecastError,
    account_table,
    build_forecast,
    call_note,
    categorize,
    expansion_from_plan,
    fiscal_quarter,
    forecast_markdown,
    headline,
    load_expansion,
    load_forecast_config,
    normalize_rep_call,
    quarter_table,
    simulated_rep_calls,
    write_forecast,
)
from renewal_risk.pipeline import score
from renewal_risk.synth import PROFILES
from renewal_risk.uplift import plan_uplift


@pytest.fixture(scope="module")
def scored(trained, books, as_of):
    return {p: score(books[p], load_config(p), trained[p][1], as_of=as_of) for p in PROFILES}


@pytest.fixture(scope="module")
def forecasts(scored, books, trained):
    out = {}
    for p in PROFILES:
        plan = plan_uplift(scored[p], books[p], model=trained[p][1])
        out[p] = build_forecast(scored[p], books[p], uplift=plan, model=trained[p][1])
    return out


def with_rep_calls(result, book):
    calls = pd.DataFrame(
        {"account_id": result.accounts["account_id"], "forecast_category": simulated_rep_calls(result.accounts)}
    )
    return book.merge(calls, on="account_id", how="left")


# ------------------------------------------------------------------------------------------- the rules file


def test_default_rules_load():
    cfg = load_forecast_config()
    assert cfg.fiscal_year_start_month == 1 and cfg.horizon_days == 365
    assert cfg.commit_max_churn < cfg.at_risk_min_churn
    assert cfg.at_risk_tiers == ("critical",) and set(cfg.commit_tiers) == {"low", "watch"}
    assert not cfg.commit_includes_uplift and cfg.best_case_includes_uplift
    assert cfg.commit_blocked_by_high_alert and not cfg.at_risk_on_high_alert
    assert cfg.rep_categories["omitted"] == AT_RISK and cfg.rep_categories["best case"] == BEST_CASE


def test_override_layers_on_the_built_in_rules(tmp_path):
    f = tmp_path / "rules.yaml"
    f.write_text("categories:\n  commit:\n    max_churn_probability: 0.15\namounts:\n  commit_includes_uplift: true\n")
    cfg = load_forecast_config(f, fiscal_year_start_month=7)
    assert cfg.commit_max_churn == 0.15 and cfg.commit_max_contraction == 0.35  # untouched keys survive
    assert cfg.commit_includes_uplift and cfg.fiscal_year_start_month == 7


@pytest.mark.parametrize(
    "text, message",
    [
        ("categories:\n  commit:\n    max_churn_probability: 0.5\n", "can't be above"),
        ("rep_categories:\n  maybe: perhaps\n", "rep_categories"),
        ("fiscal_year_start_month: 13\n", "between 1 and 12"),
        ("categories:\n  at_risk:\n    tiers: critical\n", "list of tier names"),
    ],
)
def test_bad_rules_are_refused(tmp_path, text, message):
    f = tmp_path / "bad.yaml"
    f.write_text(text)
    with pytest.raises(ForecastError, match=message):
        load_forecast_config(f)


# ---------------------------------------------------------------------------------------------- quarters


@pytest.mark.parametrize(
    "day, start_month, label, start, end",
    [
        (date(2026, 12, 1), 1, "Q4 2026", date(2026, 10, 1), date(2026, 12, 31)),
        (date(2027, 1, 1), 1, "Q1 2027", date(2027, 1, 1), date(2027, 3, 31)),
        (date(2027, 1, 15), 2, "FY2027 Q4", date(2026, 11, 1), date(2027, 1, 31)),
        (date(2027, 2, 1), 2, "FY2028 Q1", date(2027, 2, 1), date(2027, 4, 30)),
        (date(2026, 12, 1), 7, "FY2027 Q2", date(2026, 10, 1), date(2026, 12, 31)),
        (date(2027, 6, 30), 7, "FY2027 Q4", date(2027, 4, 1), date(2027, 6, 30)),
    ],
)
def test_fiscal_quarters(day, start_month, label, start, end):
    q = fiscal_quarter(day, start_month)
    assert (q.label, q.start, q.end) == (label, start, end)


# -------------------------------------------------------------------------------------------- categories


def _rec(**kw):
    base = {
        "churn_probability": 0.03,
        "contraction_probability": 0.1,
        "risk_tier": "low",
        "alerts": [],
        "days_to_renewal": 60,
    }
    return pd.Series({**base, **kw})


def test_categories_follow_the_rules():
    cfg = load_forecast_config()
    assert categorize(_rec(), cfg)[0] == COMMIT
    cat, why = categorize(_rec(churn_probability=0.30), cfg)
    assert cat == AT_RISK and "30%" in why
    assert categorize(_rec(risk_tier="critical", churn_probability=0.2), cfg)[0] == AT_RISK
    cat, why = categorize(_rec(churn_probability=0.14), cfg)
    assert cat == BEST_CASE and "above the 10% commit line" in why
    cat, why = categorize(_rec(contraction_probability=0.5), cfg)
    assert cat == BEST_CASE and "downsell odds 50%" in why
    cat, why = categorize(_rec(risk_tier="high"), cfg)
    assert cat == BEST_CASE and "high tier" in why
    # Lifted to high only because it is one of the book's biggest dollar exposures: judged on its odds.
    cat, why = categorize(_rec(risk_tier="high", tier_reason="large expected loss"), cfg)
    assert cat == COMMIT and "high tier for its size, not its odds" in why
    cat, why = categorize(_rec(risk_tier="high", tier_reason="large expected loss", churn_probability=0.14), cfg)
    assert cat == BEST_CASE and "tier" not in why
    cat, why = categorize(_rec(days_to_renewal=-1), cfg)
    assert cat == BEST_CASE and "1 day past" in why
    alert = [{"id": "competitor_eval", "severity": "high", "message": "Customer is evaluating a competitor"}]
    cat, why = categorize(_rec(alerts=alert), cfg)
    assert cat == BEST_CASE and "evaluating a competitor" in why
    medium = [{"id": "x", "severity": "medium", "message": "Something minor"}]
    assert categorize(_rec(alerts=medium), cfg)[0] == COMMIT


def test_size_lift_can_be_set_to_block_commit(tmp_path):
    f = tmp_path / "rules.yaml"
    f.write_text("categories:\n  commit:\n    size_lift_blocks: true\n")
    cfg = load_forecast_config(f)
    cat, why = categorize(_rec(risk_tier="high", tier_reason="large expected loss"), cfg)
    assert cat == BEST_CASE and "high tier" in why


def test_high_alerts_can_be_called_at_risk(tmp_path):
    f = tmp_path / "rules.yaml"
    f.write_text("categories:\n  at_risk:\n    high_severity_alert: true\n")
    alert = [{"id": "competitor_eval", "severity": "high", "message": "Customer is evaluating a competitor"}]
    assert categorize(_rec(alerts=alert), load_forecast_config(f))[0] == AT_RISK


def test_rep_calls_normalize_salesforce_picklist_values():
    cfg = load_forecast_config()
    assert normalize_rep_call("Commit", cfg) == COMMIT
    assert normalize_rep_call("Best Case", cfg) == BEST_CASE
    assert normalize_rep_call("best_case", cfg) == BEST_CASE
    assert normalize_rep_call(" Omitted ", cfg) == AT_RISK
    assert normalize_rep_call("Closed Won", cfg) == COMMIT
    for blank in ("", None, float("nan"), "Not sure"):
        assert normalize_rep_call(blank, cfg) is None


# ---------------------------------------------------------------------------------------------- forecast


@pytest.mark.parametrize("profile", PROFILES)
def test_forecast_adds_up_and_stays_in_order(forecasts, scored, profile):
    fc = forecasts[profile]
    a, q, t = fc.accounts, fc.quarters, fc.summary["total"]
    assert set(a["category"]) <= {COMMIT, BEST_CASE, AT_RISK}
    assert (a["days_to_renewal"] <= fc.config.horizon_days).all()
    # Quarters add up to the total.
    for col in ("renewals", "arr_up_for_renewal", "commit", "best_case", "most_likely_gross", "at_risk_arr"):
        assert q[col].sum() == pytest.approx(t[col], rel=1e-6)
    assert t["commit_arr"] + t["best_case_arr"] + t["at_risk_arr"] == pytest.approx(t["arr_up_for_renewal"])
    # Every scenario sits in order, and increases only add.
    for r in [*q.to_dict("records"), t]:
        assert r["grr_commit"] <= r["grr_best_case"] + 1e-9
        assert r["grr_most_likely"] <= r["grr_best_case"] + 1e-9
        assert r["grr_p10"] <= r["grr_most_likely"] <= r["grr_p90"]
        assert r["nrr_most_likely"] >= r["grr_most_likely"] - 1e-9
        assert r["nrr_best_case"] >= r["grr_best_case"] - 1e-9
        assert r["grr_best_case"] <= 1 + 1e-9
    # Most likely is the risk list's own expected loss: the number and the list never disagree.
    acc = scored[profile].accounts
    inside = acc[acc["days_to_renewal"] <= fc.config.horizon_days]
    assert t["expected_loss"] == pytest.approx(float(inside["expected_arr_loss"].sum()), rel=1e-3)


def test_overdue_renewals_count_in_the_current_quarter(forecasts, as_of):
    fc = forecasts["saas"]
    late = fc.accounts[fc.accounts["days_to_renewal"] < 0]
    assert len(late) and (late["quarter"] == fiscal_quarter(as_of).label).all()
    assert late["slipped"].all() and not (late["category"] == COMMIT).any()
    first = fc.quarters.iloc[0]
    assert first["slipped_renewals"] == len(late) and first["partial"].startswith("from ")
    assert "renewals through" in fc.quarters.iloc[-1]["partial"]


def test_without_uplift_nrr_equals_grr(scored, books, trained):
    fc = build_forecast(scored["saas"], books["saas"], model=trained["saas"][1])
    t = fc.summary["total"]
    assert t["recommended_uplift"] == 0 and fc.summary["uplift"] is None
    assert t["nrr_most_likely"] == pytest.approx(t["grr_most_likely"])
    assert t["nrr_best_case"] == pytest.approx(t["grr_best_case"])


def test_commit_can_include_the_increase(scored, books, trained, tmp_path, forecasts):
    f = tmp_path / "rules.yaml"
    f.write_text("amounts:\n  commit_includes_uplift: true\n")
    plan = plan_uplift(scored["saas"], books["saas"], model=trained["saas"][1])
    fc = build_forecast(
        scored["saas"], books["saas"], uplift=plan, model=trained["saas"][1], config=load_forecast_config(f)
    )
    base = forecasts["saas"].summary["total"]
    t = fc.summary["total"]
    assert t["commit"] > base["commit"] and t["grr_commit"] == pytest.approx(base["grr_commit"])
    assert t["nrr_commit"] > t["grr_commit"]


def test_fiscal_year_start_changes_the_quarters(scored, books):
    jan = build_forecast(scored["saas"], books["saas"], config=load_forecast_config(fiscal_year_start_month=1))
    feb = build_forecast(scored["saas"], books["saas"], config=load_forecast_config(fiscal_year_start_month=2))
    assert jan.quarters["quarter"].iloc[1] == "Q1 2027"
    assert feb.quarters["quarter"].iloc[0] == "FY2027 Q4"
    assert jan.summary["total"]["arr_up_for_renewal"] == pytest.approx(feb.summary["total"]["arr_up_for_renewal"])


def test_expansion_counts_in_best_case_and_most_likely_only_with_odds(scored, books, tmp_path):
    top = scored["saas"].accounts.sort_values("arr", ascending=False)
    ids = top[top["days_to_renewal"].between(0, 300)]["account_id"].head(4).tolist()
    plain = build_forecast(scored["saas"], books["saas"]).summary["total"]

    f = tmp_path / "expansion.csv"
    pd.DataFrame({"account_id": ids, "expansion_arr": [100_000] * 4}).to_csv(f, index=False)
    no_odds = build_forecast(scored["saas"], books["saas"], expansion=load_expansion(f))
    t = no_odds.summary["total"]
    assert t["expected_expansion"] == 0 and t["nrr_most_likely"] == pytest.approx(plain["nrr_most_likely"])
    in_best = no_odds.accounts[no_odds.accounts["account_id"].isin(ids) & (no_odds.accounts["category"] != AT_RISK)]
    assert t["best_case"] == pytest.approx(plain["best_case"] + 100_000 * len(in_best))

    pd.DataFrame({"account_id": ids, "expansion_arr": [100_000] * 4, "probability": [50] * 4}).to_csv(f, index=False)
    exp = load_expansion(f)
    assert (exp["expansion_probability"] == 0.5).all()  # 50 read as a percentage
    odds = build_forecast(scored["saas"], books["saas"], expansion=exp).summary["total"]
    assert 0 < odds["expected_expansion"] < 200_000
    assert odds["nrr_most_likely"] > plain["nrr_most_likely"]


def test_the_expansion_finders_plan_feeds_the_forecast(scored, books, tmp_path):
    xplan = find_expansion(scored["saas"], books["saas"])
    exp = expansion_from_plan(xplan)
    live = xplan.accounts[xplan.accounts["status"] != FIX_FIRST]
    assert set(exp["account_id"]) == set(live["account_id"])  # fix-first accounts stay out
    assert (exp["expansion_arr"] * exp["expansion_probability"]).sum() == pytest.approx(
        live["expected_arr"].sum(), rel=1e-3
    )
    # The finder's CSV reads the same as the plan itself.
    paths = write_expansion(xplan, tmp_path / "x")
    from_csv = load_expansion(paths["csv"])
    pd.testing.assert_frame_equal(
        from_csv.sort_values("account_id").reset_index(drop=True),
        exp.sort_values("account_id").reset_index(drop=True),
        check_exact=False,
        atol=1e-3,
    )
    plain = build_forecast(scored["saas"], books["saas"])
    fc = build_forecast(scored["saas"], books["saas"], expansion=exp)
    t, p0 = fc.summary["total"], plain.summary["total"]
    # Most likely adds each account's expected expansion, weighted by its odds of renewing.
    a = fc.accounts
    want = (a["expansion_arr"] * a["expansion_probability"].fillna(0) * (1 - a["churn_probability"])).sum()
    assert t["expected_expansion"] == pytest.approx(want) and t["expected_expansion"] > 0
    assert t["nrr_most_likely"] > p0["nrr_most_likely"] and t["grr_most_likely"] == p0["grr_most_likely"]
    assert "with price increases and expansion" in headline(fc)[1]


def test_expansion_rows_for_one_account_combine_by_dollars(tmp_path):
    f = tmp_path / "x.csv"
    pd.DataFrame(
        {"account_id": ["A", "A", "B"], "expansion_arr": [30_000, 10_000, 5_000], "probability": [0.8, 0.4, None]}
    ).to_csv(f, index=False)
    exp = load_expansion(f).set_index("account_id")
    assert exp.loc["A", "expansion_arr"] == 40_000
    assert exp.loc["A", "expansion_probability"] == pytest.approx(0.7)  # (24k + 4k) / 40k
    assert np.isnan(exp.loc["B", "expansion_probability"])


def test_expansion_file_needs_its_columns(tmp_path):
    f = tmp_path / "bad.csv"
    f.write_text("account,amount\nA-1,5\n")
    with pytest.raises(ForecastError, match="expansion_arr"):
        load_expansion(f)


def test_rep_calls_are_compared_with_the_model(scored, books):
    book = with_rep_calls(scored["saas"], books["saas"])
    fc = build_forecast(scored["saas"], book)
    rc = fc.summary["rep_calls"]
    called = sum(sum(row.values()) for row in rc["matrix"].values())
    assert called == rc["called"] and rc["called"] + rc["not_called"] == len(fc.accounts)
    assert rc["agree"] == sum(rc["matrix"][c][c] for c in rc["matrix"])
    opt = rc["more_optimistic"]["top"]
    assert opt and all(o["expected_loss"] >= p["expected_loss"] for o, p in zip(opt, opt[1:], strict=False))
    assert "Rep calls versus the model" in forecast_markdown(fc)
    assert "rep_commit" in quarter_table(fc).columns
    assert set(account_table(fc)["call_gap"]) <= {"agree", "rep more optimistic", "rep more cautious", "no rep call"}


def test_simulated_rep_calls_lean_optimistic(scored):
    acc = scored["saas"].accounts
    calls = simulated_rep_calls(acc)
    assert set(calls) <= {"Commit", "Best Case", "Omitted", ""}
    assert (calls == "").mean() < 0.2
    assert simulated_rep_calls(acc).equals(calls)  # same seed, same calls


def test_call_note_reads_the_commit_against_the_range():
    row = {
        "grr_commit": 0.5,
        "grr_p10": 0.85,
        "grr_most_likely": 0.9,
        "commit": 500.0,
        "commit_expected": 480.0,
        "most_likely_gross": 900.0,
    }
    note = call_note(row)
    assert note.startswith("Commit covers 50%") and "$20 of the commit itself" in note
    assert "above the model's most likely" in call_note({**row, "grr_commit": 0.95})
    assert "bad-quarter" in call_note({**row, "grr_commit": 0.87})
    assert call_note({**row, "grr_commit": None}) == ""


def test_markdown_and_files(forecasts, tmp_path):
    fc = forecasts["ai_usage"]
    md = forecast_markdown(fc)
    for part in ("# Renewal forecast", "## By quarter", "what moves the number", "## Rules used", "Commit check"):
        assert part in md
    assert "—" not in md  # no em dashes in generated prose
    paths = write_forecast(fc, tmp_path / "out")
    assert {p.name for p in paths.values()} == {
        "forecast.md",
        "forecast_quarters.csv",
        "forecast_accounts.csv",
        "forecast_summary.json",
    }
    summary = json.loads(paths["summary"].read_text())
    assert summary["total"]["renewals"] == len(fc.accounts)
    q = pd.read_csv(paths["quarters"])
    assert q["quarter"].iloc[-1].startswith("Next ") and len(q) == len(fc.quarters) + 1
    acc = pd.read_csv(paths["accounts"])
    assert len(acc) == len(fc.accounts) and acc["category"].isin(["Commit", "Best case", "At risk"]).all()
    assert len(headline(fc)) == 3


def test_empty_window(scored, books, tmp_path):
    f = tmp_path / "rules.yaml"
    f.write_text("horizon_days: 1\n")
    acc = scored["saas"].accounts
    keep = acc[acc["days_to_renewal"] > 1]["account_id"]
    result = scored["saas"]
    trimmed = type(result)(**{**result.__dict__, "accounts": acc[acc["account_id"].isin(keep)]})
    fc = build_forecast(trimmed, books["saas"], config=load_forecast_config(f))
    assert fc.summary["total"] == {} and fc.summary["beyond_horizon"]["renewals"] == len(keep)
    assert "No open renewals" in forecast_markdown(fc) and headline(fc)[0].startswith("No open renewals")
    assert np.isclose(fc.summary["beyond_horizon"]["arr"], acc[acc["account_id"].isin(keep)]["arr"].sum())


# ---------------------------------------------------------------------------------------------------- CLI


def test_cli_forecast(books, trained, scored, tmp_path, capsys):
    book = with_rep_calls(scored["saas"], books["saas"]).rename(columns={"forecast_category": "Forecast Category"})
    book_csv = tmp_path / "book.csv"
    book.to_csv(book_csv, index=False)
    model = tmp_path / "model.json"
    trained["saas"][1].save(model)
    rc = main(["forecast", str(book_csv), "--model", str(model), "--as-of", "2026-12-01", "--out", str(tmp_path / "o")])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Most likely GRR" in out and "Rep calls:" in out
    assert "of the ARR up for renewal" in out
    assert (tmp_path / "o" / "forecast.md").exists()
    rc = main(
        [
            "forecast",
            str(book_csv),
            "--model",
            str(model),
            "--as-of",
            "2026-12-01",
            "--with-expansion",
            "--out",
            str(tmp_path / "x"),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Expansion from the expansion finder" in out and "price increases and expansion" in out
    both = ["forecast", str(book_csv), "--with-expansion", "--expansion", str(book_csv), "--out", str(tmp_path / "y")]
    assert main(both) == 2
    assert "not both" in capsys.readouterr().err


def test_cli_forecast_rejects_bad_rules(books, tmp_path, capsys):
    book_csv = tmp_path / "book.csv"
    books["saas"].to_csv(book_csv, index=False)
    bad = tmp_path / "bad.yaml"
    bad.write_text("categories:\n  commit:\n    max_churn_probability: 2\n")
    assert main(["forecast", str(book_csv), "--forecast-config", str(bad), "--out", str(tmp_path / "o")]) == 2
    assert "Forecast rules" in capsys.readouterr().err


def test_commit_is_net_of_expected_downsell(scored, books, trained, tmp_path, forecasts):
    fc = forecasts["saas"]
    acc, t = fc.accounts, fc.summary["total"]
    commit = acc[acc["category"] == "commit"]
    assert len(commit) and (commit["contraction_probability"] > 0).any()
    depth = fc.summary["downsell_depth"]
    want = float((commit["arr"] * (1 - commit["contraction_probability"] * depth)).sum())
    assert t["commit_gross"] == pytest.approx(want, rel=1e-3)
    assert t["commit_gross"] < t["commit_arr"]
    # The commit floor never sits above what the model expects those renewals to bring before churn.
    assert t["commit_gross"] >= t["commit_expected"]
    md = forecast_markdown(fc)
    assert "of expected downsell" in md and "to slip to churn (" in md

    f = tmp_path / "rules.yaml"
    f.write_text("amounts:\n  commit_net_of_downsell: false\n")
    plan = plan_uplift(scored["saas"], books["saas"], model=trained["saas"][1])
    full = build_forecast(
        scored["saas"], books["saas"], uplift=plan, model=trained["saas"][1], config=load_forecast_config(f)
    )
    assert full.summary["total"]["commit_gross"] == pytest.approx(t["commit_arr"])
    assert full.summary["rules"]["commit_net_of_downsell"] is False


def test_best_case_expansion_counts_at_its_likelihood(scored, books, trained, tmp_path):
    p = "ai_usage"
    plan = plan_uplift(scored[p], books[p], model=trained[p][1])
    exp = pd.DataFrame(
        {
            "account_id": scored[p].accounts["account_id"].head(40),
            "expansion_arr": 10_000.0,
            "expansion_probability": 0.25,
        }
    )
    weighted = build_forecast(scored[p], books[p], uplift=plan, model=trained[p][1], expansion=exp)
    f = tmp_path / "rules.yaml"
    f.write_text("amounts:\n  best_case_expansion_at_likelihood: false\n")
    full = build_forecast(
        scored[p], books[p], uplift=plan, model=trained[p][1], expansion=exp, config=load_forecast_config(f)
    )
    tw, tf = weighted.summary["total"], full.summary["total"]
    assert tw["best_case"] < tf["best_case"]
    assert tw["best_case"] >= tw["most_likely_net"]
    assert tw["best_case_gross"] == pytest.approx(tf["best_case_gross"])
