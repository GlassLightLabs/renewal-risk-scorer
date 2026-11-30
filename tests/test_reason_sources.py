"""Every risk reason says where its data came from once a data add-on has fed the book."""

from __future__ import annotations

import pandas as pd

from renewal_risk.config import load_config
from renewal_risk.narrate import account_facts, fallback_narrative
from renewal_risk.pipeline import score
from renewal_risk.provenance import BASE_SOURCE, SOURCES_COLUMN, field_sources, source_label
from renewal_risk.report import accounts_table
from renewal_risk.sources import apply_sources
from renewal_risk.sources.apply import merge_signals
from renewal_risk.sources.base import SourceResult

DEMO_SOURCES = {name: {"simulate": True} for name in ("zendesk", "jira", "hubspot", "churnzero", "pendo")}


def test_merge_records_which_add_on_wrote_each_value():
    df = pd.DataFrame({"account_id": ["A1", "A2"], "nps": [9.0, 8.0]})
    sig = pd.DataFrame({"nps": [3.0]}, index=pd.Index(["A1"], name="account_id"))
    out = merge_signals(df, SourceResult(source="ChurnZero", signals=sig, matched_accounts=1))
    assert out[SOURCES_COLUMN].tolist() == [{"nps": "ChurnZero"}, {}]
    assert SOURCES_COLUMN not in df.columns  # the input book is left alone


def test_derived_signals_take_the_sources_of_their_inputs():
    sources = {"active_users": "ChurnZero"}
    assert field_sources("seat_utilization", sources) == ["ChurnZero"]
    assert source_label(["seat_utilization"], {}) == BASE_SOURCE
    both = {"tickets_90d": "Zendesk", "active_users": "Pendo"}
    assert source_label(["tickets_90d", "usage_trend_pct"], both) == "Zendesk and Pendo"


def test_scored_reasons_name_their_source(trained, books, as_of):
    _, model = trained["ai_usage"]
    book, _ = apply_sources(books["ai_usage"], DEMO_SOURCES, as_of=as_of)
    r = score(book, load_config("ai_usage"), model, as_of=as_of, simulations=200)
    drivers = [d for items in r.accounts["risk_drivers"] for d in items]
    alerts = [a for items in r.accounts["alerts"] for a in items]
    assert drivers and all(d["source"] for d in drivers)
    assert alerts and all(a["source"] for a in alerts)
    add_on_labels = {"Zendesk", "Jira", "HubSpot", "ChurnZero", "Pendo"}
    assert any(set(a["source"].split(" and ")) & add_on_labels for a in alerts)
    # A detractor NPS alert reads NPS, which the ChurnZero or Pendo add-on supplies in the demo.
    nps = [a for a in alerts if a["id"] == "detractor"]
    assert nps and all(a["source"] in {"ChurnZero", "Pendo", BASE_SOURCE} for a in nps)
    assert any(a["source"] != BASE_SOURCE for a in nps)
    flat = accounts_table(r)
    filled = flat["risk_drivers"][flat["risk_drivers"] != ""]
    assert filled.str.contains("(from ", regex=False).all()
    row = r.accounts.iloc[0]
    facts = account_facts(row)
    assert all("source" in d for d in facts["risk_drivers"])
    assert all(line.endswith(")") for line in fallback_narrative(row)["why_at_risk"])


def test_a_book_without_add_ons_shows_no_sources(trained, books, as_of):
    _, model = trained["ai_usage"]
    r = score(books["ai_usage"], load_config("ai_usage"), model, as_of=as_of, simulations=200)
    assert not any("source" in d for items in r.accounts["risk_drivers"] for d in items)
    assert "(from " not in " ".join(accounts_table(r)["top_reason"])


def test_scored_file_keeps_the_numbers_add_ons_supplied(trained, books, as_of):
    _, model = trained["ai_usage"]
    book, _ = apply_sources(books["ai_usage"], DEMO_SOURCES, as_of=as_of)
    r = score(book, load_config("ai_usage"), model, as_of=as_of, simulations=200)
    flat = accounts_table(r)
    for field in ("open_bugs", "days_since_last_meeting", "nps", "tickets_90d"):
        assert field in r.summary["add_on_fields"]
        assert field in flat.columns
        assert flat[field].notna().any()
    assert flat.columns[-1] == SOURCES_COLUMN
    assert flat[SOURCES_COLUMN].str.contains("open_bugs: Jira", regex=False).any()
    # The values are the ones the model scored.
    by_id = book.set_index("account_id")
    row = flat.iloc[0]
    assert row["nps"] == by_id.loc[row["account_id"], "nps"] or pd.isna(row["nps"])


def test_scored_file_without_add_ons_has_no_extra_columns(trained, books, as_of):
    _, model = trained["ai_usage"]
    r = score(books["ai_usage"], load_config("ai_usage"), model, as_of=as_of, simulations=200)
    assert r.summary["add_on_fields"] == []
    assert SOURCES_COLUMN not in accounts_table(r).columns
