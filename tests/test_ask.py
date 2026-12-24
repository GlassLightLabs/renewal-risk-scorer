"""The question layer behind the MCP server: plain answers about one book, no MCP or API key needed."""

from __future__ import annotations

import json
from datetime import date

import pytest

from renewal_risk.ask import AskError, BookSession, clean, resolve_quarter
from renewal_risk.synth import generate_book

AS_OF = date(2026, 12, 1)


@pytest.fixture(scope="module")
def sample() -> BookSession:
    return BookSession.sample(as_of=AS_OF, accounts=250, history=1500)


@pytest.mark.parametrize(
    ("text", "label", "start"),
    [
        ("this quarter", "Q4 2026", date(2026, 10, 1)),
        ("", "Q4 2026", date(2026, 10, 1)),
        ("next quarter", "Q1 2027", date(2027, 1, 1)),
        ("last quarter", "Q3 2026", date(2026, 7, 1)),
        ("Q1 2027", "Q1 2027", date(2027, 1, 1)),
        ("2027-Q2", "Q2 2027", date(2027, 4, 1)),
        ("q3", "Q3 2027", date(2027, 7, 1)),  # a bare quarter is the next one from today's
    ],
)
def test_resolve_quarter(text, label, start):
    q = resolve_quarter(text, AS_OF)
    assert (q.label, q.start) == (label, start)


def test_resolve_quarter_follows_the_fiscal_year():
    q = resolve_quarter("this quarter", AS_OF, start_month=2)  # FY starting February: Nov to Jan is Q4
    assert q.start == date(2026, 11, 1) and q.end == date(2027, 1, 31)


def test_resolve_quarter_rejects_nonsense():
    with pytest.raises(AskError, match="Couldn't read the quarter"):
        resolve_quarter("sometime soon", AS_OF)


def test_describe_flags_sample_data(sample):
    info = sample.describe()
    assert info["synthetic"] and info["accounts"] == 250
    assert all(info["can_answer"].values())
    assert "synthetic sample data" in info["notes"][0]
    json.dumps(sample.overview())  # every answer is plain JSON


def test_renewals_filters(sample):
    out = sample.renewals(min_arr=50_000, tiers=["critical", "high"], quarter="this quarter", limit=5)
    assert out["shown"] <= 5 and out["matched"] >= out["shown"]
    quarter = out["filters"]["quarter"]
    assert quarter["label"] == "Q4 2026" and quarter["includes_overdue"]
    for r in out["renewals"]:
        assert r["arr"] >= 50_000 and r["risk_tier"] in ("critical", "high")
        assert r["renewal_date"] <= "2026-12-31"
    nxt = sample.renewals(quarter="next quarter", limit=200)
    assert nxt["filters"]["quarter"]["includes_overdue"] is False
    assert all("2027-01-01" <= r["renewal_date"] <= "2027-03-31" for r in nxt["renewals"])


def test_renewals_sorting_and_bad_input(sample):
    by_arr = sample.renewals(sort_by="arr", limit=10)["renewals"]
    assert [r["arr"] for r in by_arr] == sorted((r["arr"] for r in by_arr), reverse=True)
    with pytest.raises(AskError, match="risk tier"):
        sample.renewals(tiers=["bogus"])
    with pytest.raises(AskError, match="sort_by"):
        sample.renewals(sort_by="vibes")


def test_find_by_id_name_and_ambiguity(sample):
    row = sample.result.accounts.iloc[0]
    assert sample.find(str(row["account_id"]))["account_name"] == row["account_name"]
    assert sample.find(str(row["account_name"]).upper())["account_id"] == row["account_id"]
    first_word = str(row["account_name"]).split()[0]
    hits = sample.result.accounts["account_name"].str.contains(first_word, case=False).sum()
    if hits > 1:
        with pytest.raises(AskError, match="accounts match"):
            sample.find(first_word)
    with pytest.raises(AskError):
        sample.find("no such account anywhere")


def test_account_and_plans(sample):
    name = str(sample.result.accounts.iloc[0]["account_name"])
    detail = sample.account(name)
    assert detail["account"]["account_name"] == name
    fc = sample.forecast("this quarter")
    assert "Q4 2026" in json.dumps(fc)
    assert sample.expansion(limit=3)
    assert sample.uplift(limit=3)
    assert sample.churn_reasons(limit=3).get("available", True)
    assert sample.return_to_support(limit=3).get("available", True)
    for answer in (detail, fc):
        json.dumps(answer)


def test_drafts_are_never_sent(sample):
    name = str(sample.result.accounts.iloc[0]["account_name"])
    out = sample.outreach(name)
    assert out["sent"] is False and out["sequence"]
    q = sample.qbr(name)
    assert q["customer_deck_markdown"] and q["internal_prep_markdown_do_not_share"]


def test_own_book_without_notes_or_lapsed(tmp_path):
    path = tmp_path / "book.csv"
    generate_book(120, profile="saas", as_of=AS_OF, seed=9).to_csv(path, index=False)
    session = BookSession.from_files(path, as_of=AS_OF)
    info = session.describe()
    assert info["source"] == "book.csv" and not info["synthetic"]
    assert not info["can_answer"]["churn_reasons"] and not info["can_answer"]["return_to_support"]
    assert any("scorecard alone" in n for n in info["notes"])  # no model or history given
    assert session.churn_reasons()["available"] is False
    assert session.return_to_support()["available"] is False
    assert session.renewals(limit=3)["matched"] == 120


def test_missing_file_is_a_readable_error(tmp_path):
    with pytest.raises((AskError, FileNotFoundError, ValueError)):
        BookSession.from_files(tmp_path / "nope.csv")


def test_clean_makes_json_safe():
    import numpy as np
    import pandas as pd

    out = clean(
        {"a": np.int64(3), "b": np.float64(float("nan")), "c": pd.Timestamp("2026-12-01"), "d": [np.bool_(True)]}
    )
    assert json.loads(json.dumps(out)) == {"a": 3, "b": None, "c": "2026-12-01", "d": [True]}


def test_open_churn_reasons_reach_the_assistant(sample):
    """The analyzer calls the open view "at_risk"; asking for "open" used to come back empty."""
    out = sample.churn_reasons(view="open")
    assert "lost" not in out and out["open"]["accounts"] > 0 and out["open"]["by_cause"]
    both = sample.churn_reasons()
    assert both["lost"] and both["open"]
    top = out["open"]["by_cause"][0]["label"]
    rows = sample.churn_reasons(view="open", cause=top)["accounts_with_cause"]
    assert rows and {r["view"] for r in rows} == {"open"} and all(r["renewal_date"] is None for r in rows)
    assert sample.account(rows[0]["account_id"])["churn_reason"]["primary_label"] == top


def test_rows_left_out_are_said_before_any_answer(tmp_path):
    book = tmp_path / "book.csv"
    book.write_text("Account ID,ARR,Renewal Date\nA1,100000,2027-01-15\nA1,60000,2027-01-15\nA2,40000,2027-02-01\n")
    s = BookSession.from_files(book, as_of=AS_OF)
    assert any("$60,000 ARR" in n for n in s.describe()["notes"])
    assert s.overview()["data_quality"]["rows_left_out"]
