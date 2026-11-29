"""The report's reading aids: this-week headline, act-by dates, watch windows, worklists, run-over-run changes."""

from __future__ import annotations

import pandas as pd
import pytest

from renewal_risk.changes import compare, load_previous
from renewal_risk.changes import headline as changes_headline
from renewal_risk.config import ConfigError, _act_by_days, load_config
from renewal_risk.pipeline import PLAN_NOW_DAYS, ScoreResult, act_by_label, score
from renewal_risk.report import accounts_table, markdown_report, write_outputs
from renewal_risk.worklists import build_worklists, worklists_markdown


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


def test_act_by_date_gives_riskier_renewals_a_longer_runway(ai_result, as_of):
    a = ai_result.accounts
    leads = load_config("ai_usage").act_by_days
    assert leads == {"critical": 180, "high": 150, "watch": 120, "low": 90}
    today = pd.Timestamp(as_of)
    assert (pd.to_datetime(a["act_by"]) >= today).all()
    for _, r in a.iterrows():
        start = pd.Timestamp(r["renewal_date"]) - pd.Timedelta(days=leads[r["risk_tier"]])
        assert pd.Timestamp(r["act_by"]) == max(start.normalize(), today)
    # Every critical account renews inside 180 days, so it starts now.
    crit = a[a["risk_tier"] == "critical"]
    assert (pd.to_datetime(crit["act_by"]) == today).all()
    assert act_by_label(today, -3, as_of) == "overdue"
    assert act_by_label(today, 40, as_of) == "now"
    assert act_by_label(today + pd.Timedelta(days=30), 200, as_of) == (today + pd.Timedelta(days=30)).strftime(
        "%Y-%m-%d"
    )
    assert "| # | Act by | Account |" in markdown_report(ai_result)
    assert accounts_table(ai_result)["act_by"].str.match(r"\d{4}-\d{2}-\d{2}$").all()


@pytest.mark.parametrize(
    ("raw", "message"),
    [({"urgent": 30}, "unknown tier urgent"), ({"watch": "soon"}, "whole number"), ({"low": 900}, "between 0")],
)
def test_bad_act_by_settings_are_explained(raw, message):
    with pytest.raises(ConfigError, match=message):
        _act_by_days(raw, ["critical", "high", "watch", "low"])


def test_renewal_windows_split_every_tier(ai_result):
    a = ai_result.accounts
    days = a["days_to_renewal"]
    expect = days.map(lambda d: "inside 90 days" if d <= 90 else "91 to 180 days" if d <= 180 else "after 180 days")
    assert (a["renewal_window"] == expect).all()
    rows = ai_result.summary["tiers_by_window"]
    for tier, n in ai_result.summary["accounts_by_tier"].items():
        assert sum(r["accounts"] for r in rows if r["tier"] == tier) == n
    watch_now = [r for r in rows if r["tier"] == "watch" and r["window"] == "inside 90 days"][0]
    assert watch_now["accounts"] == int(((a["risk_tier"] == "watch") & (days <= 90)).sum())
    assert "## Tiers by renewal window" in markdown_report(ai_result)
    assert "renewal_window" in accounts_table(ai_result).columns


def test_worklists_give_each_csm_their_next_month(ai_result, tmp_path):
    lists = build_worklists(ai_result)
    a = ai_result.accounts
    in_scope = (a["risk_tier"] != "low") | (a["days_to_renewal"] < 0)
    assert sum(w["accounts"] + w["later"] for w in lists) == int(in_scope.sum())
    horizon = pd.Timestamp(ai_result.summary["as_of"]) + pd.Timedelta(days=30)
    for w in lists:
        ranks = [it["rank"] for it in w["items"]]
        assert ranks == sorted(ranks)
        mine = a[a["rank"].isin(ranks)]
        assert (mine["csm_owner"] == w["csm"]).all()
        assert (pd.to_datetime(mine["act_by"]) <= horizon).all()
        assert all(it["next_step"] and it["play"] for it in w["items"])
    losses = [w["expected_arr_loss"] for w in lists]
    assert losses == sorted(losses, reverse=True)
    md = worklists_markdown(ai_result, lists)
    assert md.count("\n## ") == len(lists) and "Next step: " in md
    paths = write_outputs(ai_result, tmp_path)
    assert paths["worklists"].read_text() == md
    assert "## Work by CSM" in paths["report"].read_text()


def test_accounts_without_an_owner_land_on_an_unassigned_list(ai_result):
    import dataclasses

    acc = ai_result.accounts.copy()
    acc["csm_owner"] = None
    lists = build_worklists(dataclasses.replace(ai_result, accounts=acc))
    assert [w["csm"] for w in lists] == ["Unassigned"]


def _last_week(ai_result, tmp_path):
    """Last week's file: two accounts a tier lower, one with no alerts yet, one that has since renewed."""
    prev = accounts_table(ai_result).copy()
    moved = prev.index[prev["risk_tier"].isin(["critical", "high"])][:2]
    prev.loc[moved, "risk_tier"] = "low"
    alerted = prev.index[(prev["alert_ids"] != "") & ~prev.index.isin(moved)][0]
    prev.loc[alerted, "alert_ids"] = ""
    gone = prev.iloc[[0]].assign(account_id="GONE-1", account_name="Renewed Co")
    path = tmp_path / "scored_accounts.csv"
    pd.concat([prev, gone]).to_csv(path, index=False)
    (tmp_path / "summary.json").write_text('{"summary": {"as_of": "2026-11-24"}}')
    return path, prev.loc[moved, "account_id"].tolist(), prev.loc[alerted, "account_id"]


def test_changes_since_the_last_run(trained, books, as_of, ai_result, tmp_path):
    path, moved, alerted = _last_week(ai_result, tmp_path)
    previous, previous_as_of = load_previous(path)
    assert previous_as_of == "2026-11-24"
    _, model = trained["ai_usage"]
    r = score(
        books["ai_usage"],
        load_config("ai_usage"),
        model,
        as_of=as_of,
        horizon_days=180,
        simulations=200,
        previous=previous,
        previous_as_of=previous_as_of,
    )
    ch = r.summary["changes"]
    assert ch["moved_up"] == 2 and ch["moved_down"] == 0
    assert {m["account_id"] for m in ch["tier_moves_up"]} == set(moved)
    assert all(m["from"] == "low" for m in ch["tier_moves_up"])
    assert ch["accounts_with_new_alerts"] == 1 and ch["new_alerts"][0]["account_id"] == alerted
    assert ch["gone_accounts"] == 1 and ch["gone_account_names"] == ["Renewed Co"]
    assert ch["new_accounts"] == 0
    line = changes_headline(ch, str)
    assert line.startswith("Since the 2026-11-24 run: 2 accounts moved up a tier, 0 moved down and 1 have new alerts.")
    report = markdown_report(r)
    assert "## What changed since the last run" in report and "**Moved up a tier**" in report


def test_previous_file_without_alert_ids_still_compares_tiers(ai_result):
    prev = accounts_table(ai_result).drop(columns=["alert_ids"])
    ch = compare(ai_result.accounts, prev)
    assert ch["alerts_compared"] is False and ch["accounts_with_new_alerts"] is None
    assert ch["moved_up"] == ch["moved_down"] == 0
    assert "have new alerts" not in changes_headline(ch, str)


def test_a_file_that_is_not_a_scored_book_is_refused(tmp_path):
    p = tmp_path / "other.csv"
    p.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="not a scored_accounts.csv"):
        load_previous(p)


def test_flat_downsell_is_hidden_without_a_contraction_model(books, as_of, capsys):
    from renewal_risk.cli import _print_top

    r = score(books["saas"], load_config("saas"), None, as_of=as_of, simulations=200)
    assert r.summary["downsell_modeled"] is False
    assert r.accounts["contraction_probability"].nunique() == 1
    assert "contraction_probability" in r.accounts.columns  # the CSV keeps it
    md = markdown_report(r)
    header = next(line for line in md.splitlines() if line.startswith("| # |"))
    assert "Downsell" not in header
    assert "No downsell column" in md
    _print_top(r, 3)
    lines = capsys.readouterr().out.splitlines()
    header = next(line for line in lines if "Act by" in line)
    assert "Churn" in header and "Downsell" not in header


def test_modeled_downsell_keeps_its_column(ai_result):
    assert ai_result.summary["downsell_modeled"] is True
    md = markdown_report(ai_result)
    assert "Downsell" in next(line for line in md.splitlines() if line.startswith("| # |"))
    assert "No downsell column" not in md
