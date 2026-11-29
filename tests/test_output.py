"""The report's reading aids: this-week headline, act-by dates, watch windows, worklists, run-over-run changes."""

from __future__ import annotations

import pytest

from renewal_risk.config import load_config
from renewal_risk.pipeline import PLAN_NOW_DAYS, ScoreResult, score
from renewal_risk.report import markdown_report


@pytest.fixture(scope="module")
def ai_result(trained, books, as_of) -> ScoreResult:
    _, model = trained["ai_usage"]
    return score(books["ai_usage"], load_config("ai_usage"), model, as_of=as_of, horizon_days=180, simulations=200)


def test_this_week_headline_has_three_lines_that_match_the_book(ai_result):
    week = ai_result.summary["this_week"]
    assert len(week["lines"]) == 3
    forecast, top, plan = week["lines"]
    assert forecast.startswith("Forecast: expected GRR") and "next 180 days" in forecast
    first = ai_result.accounts.iloc[0]
    assert top.startswith("Most at risk: ") and str(first["account_name"]) in top
    a = ai_result.accounts
    soon = a[(a["days_to_renewal"] <= PLAN_NOW_DAYS) & (a["risk_tier"] != "low")]
    assert week["plan_now"]["accounts"] == len(soon)
    assert plan.startswith(f"Needs a plan now: {len(soon)} renewal")
    report = markdown_report(ai_result)
    assert report.index("## This week") < report.index("## Summary")
