from __future__ import annotations

import json
from dataclasses import replace
from datetime import date

import pandas as pd
import pytest

from renewal_risk import settings as rs
from renewal_risk.cli import main
from renewal_risk.lapsed import (
    LapsedError,
    QuoteTerms,
    describe_terms,
    generate_lapsed,
    lapsed_markdown,
    load_lapsed_config,
    parse_lapsed_config,
    plan_lapsed,
    prepare_lapsed,
    quote,
    waiting_curve,
)

AS_OF = date(2026, 12, 1)


def _book(**extra: object) -> pd.DataFrame:
    row = {
        "account_id": "A-1",
        "account_name": "Test Co",
        "support_status": "third_party",
        "months_lapsed": 10,
        "last_annual_fee": 120_000,
    }
    row.update(extra)
    return pd.DataFrame([row])


def test_default_quote_is_full_back_support_plus_upcharge_plus_forward_year() -> None:
    q = quote(120_000, 10, load_lapsed_config().quote)
    assert q["back_support"] == pytest.approx(100_000)
    assert q["upcharge"] == pytest.approx(50_000)
    assert q["forward_year"] == pytest.approx(120_000)
    assert q["total"] == pytest.approx(270_000)


def test_quote_terms_cover_a_capped_policy_a_flat_fee_and_a_waiver() -> None:
    capped = QuoteTerms(back_share=0.5, cap_months=6, upcharge_pct=0)
    q = quote(120_000, 20, capped)
    assert q["back_months"] == 6  # half of 20 months is 10, capped at 6
    assert q["back_support"] == pytest.approx(60_000)
    assert q["total"] == pytest.approx(180_000)
    fee = QuoteTerms(upcharge_pct=0, flat_fee_pct=20, forward_uplift_pct=5)
    q = quote(120_000, 6, fee, waiver_pct=50)
    assert q["flat_fee"] == pytest.approx(24_000)
    assert q["waived"] == pytest.approx((60_000 + 24_000) / 2)
    assert q["forward_year"] == pytest.approx(126_000)
    assert quote(120_000, 0, fee)["flat_fee"] == 0  # nothing lapsed, nothing to reinstate


def test_waiting_curve_grows_by_a_month_of_back_support_and_upcharge() -> None:
    curve = waiting_curve(120_000, 10, load_lapsed_config().quote, 3)
    assert curve["months_from_now"].tolist() == [0, 1, 2, 3]
    assert curve["quote"].diff().dropna().round(2).tolist() == [15_000.0] * 3
    capped = waiting_curve(120_000, 10, QuoteTerms(cap_months=10), 2)
    assert capped["quote"].nunique() == 1  # already at the cap, waiting costs nothing more


def test_forcing_events_raise_the_odds_and_a_lock_in_lowers_them() -> None:
    cfg = load_lapsed_config()
    base = plan_lapsed(_book(months_lapsed=24), cfg, as_of=AS_OF).accounts.iloc[0]
    forced = plan_lapsed(
        _book(months_lapsed=24, provider_exit="yes", upgrade_project="Y"), cfg, as_of=AS_OF
    ).accounts.iloc[0]
    locked = plan_lapsed(_book(months_lapsed=24, locked_in=True), cfg, as_of=AS_OF).accounts.iloc[0]
    assert base["play"] == "watch" and base["why"].startswith("No forcing event")
    assert forced["play"] == "work_now" and forced["return_probability"] > 0.8
    assert forced["why"].startswith("their third-party provider is winding down support")
    assert locked["return_probability"] < base["return_probability"]
    recent = plan_lapsed(_book(months_lapsed=3), cfg, as_of=AS_OF).accounts.iloc[0]
    assert recent["return_probability"] > base["return_probability"]
    assert "lapsed under 12 months ago (+0.6)" in recent["why"]


def test_expected_value_uses_the_cheaper_of_coming_back_and_buying_new() -> None:
    cfg = load_lapsed_config()
    r = plan_lapsed(_book(months_lapsed=30, repurchase_cost=300_000), cfg, as_of=AS_OF).accounts.iloc[0]
    assert r["quote_total"] == pytest.approx(120_000 / 12 * 30 * 1.5 + 120_000)
    assert r["repurchase_cheaper"] and r["months_until_repurchase_cheaper"] == 0
    assert r["expected_value"] == pytest.approx(r["return_probability"] * 300_000, rel=1e-3)
    w = r["waiver_to_match_repurchase_pct"]
    assert quote(120_000, 30, cfg.quote, waiver_pct=w)["total"] == pytest.approx(300_000, rel=1e-3)
    later = plan_lapsed(_book(months_lapsed=6, repurchase_cost=300_000), cfg, as_of=AS_OF).accounts.iloc[0]
    assert not later["repurchase_cheaper"]
    assert later["months_until_repurchase_cheaper"] == 6  # 120k forward + 15k a month reaches 300k at 12 months


def test_prepare_reads_dates_flags_and_status_words() -> None:
    d = prepare_lapsed(
        pd.DataFrame(
            {
                "Account ID": ["A-1", "A-2"],
                "Last Annual Fee": [100_000, 50_000],
                "Lapse Date": ["2025-12-01", "2026-06-01"],
                "Support Status": ["Third-party", "in-house"],
            }
        ),
        as_of=AS_OF,
    )
    assert d["months_lapsed"].tolist() == [12.0, 6.0]
    assert d["support_status"].tolist() == ["third_party", "self_support"]
    assert d["account_name"].tolist() == ["A-1", "A-2"]
    with pytest.raises(LapsedError, match="needs last_annual_fee"):
        prepare_lapsed(pd.DataFrame({"account_id": ["A"], "months_lapsed": [3]}))
    with pytest.raises(LapsedError, match="lapse_date or months_lapsed"):
        prepare_lapsed(pd.DataFrame({"account_id": ["A"], "last_annual_fee": [3]}))
    with pytest.raises(LapsedError, match="repeated: A"):
        prepare_lapsed(pd.DataFrame({"account_id": ["A", "A"], "last_annual_fee": [1, 2], "months_lapsed": [1, 2]}))


def test_rules_are_checked_and_can_be_changed_by_settings() -> None:
    cfg = load_lapsed_config(settings={"quote": {"back_share": 0.5, "cap_months": 6, "upcharge_pct": 0}})
    assert cfg.quote == replace(load_lapsed_config().quote, back_share=0.5, cap_months=6, upcharge_pct=0)
    assert describe_terms(cfg.quote) == (
        "Quote: 50% of the lapsed months as back support, capped at 6 months of fees, plus 12 months forward."
    )
    with pytest.raises(LapsedError, match="nurture can't be above"):
        load_lapsed_config(settings={"plays": {"nurture": 0.9}})
    with pytest.raises(LapsedError, match="back_share must be between 0 and 1"):
        load_lapsed_config(settings={"quote": {"back_share": 1.5}})
    raw = load_lapsed_config().raw
    with pytest.raises(LapsedError, match="lists 'provider_exit' twice"):
        parse_lapsed_config({**raw, "scoring": {**raw["scoring"], "signals": raw["scoring"]["signals"] * 2}})


def test_default_weights_are_labelled_unvalidated_everywhere() -> None:
    plan = plan_lapsed(generate_lapsed(12, as_of=AS_OF), as_of=AS_OF)
    assert plan.summary["weights_validated"] is False
    assert "unvalidated defaults" in plan.summary["weights_note"]
    md = lapsed_markdown(plan)
    assert md.splitlines()[2].startswith("> **Scoring weights are unvalidated defaults")


def test_synthetic_book_is_repeatable_and_vendor_neutral() -> None:
    a, b = generate_lapsed(30, as_of=AS_OF), generate_lapsed(30, as_of=AS_OF)
    pd.testing.assert_frame_equal(a, b)
    assert set(a["support_status"]) == {"third_party", "self_support"}
    assert (a.loc[a["support_status"] == "self_support", "provider_exit"] == "").all()
    plan = plan_lapsed(a, as_of=AS_OF)
    assert set(plan.accounts["play"]) == {"work_now", "nurture", "watch"}
    order = plan.accounts["play"].map({"work_now": 0, "nurture": 1, "watch": 2})
    assert order.is_monotonic_increasing


def test_cli_demo_and_csv(tmp_path, capsys) -> None:
    out = tmp_path / "demo"
    assert main(["lapsed", "--demo", "--as-of", "2026-12-01", "--out", str(out), "--top", "3"]) == 0
    text = capsys.readouterr().out
    assert "expected return revenue across 40 lapsed accounts" in text
    assert "unvalidated defaults" in text
    summary = json.loads((out / "lapsed_summary.json").read_text())
    assert summary["accounts"] == 40 and summary["weights_validated"] is False
    assert len(pd.read_csv(out / "lapsed_plan.csv")) == 40

    csv = tmp_path / "lapsed.csv"
    _book(provider_exit="yes").to_csv(csv, index=False)
    rules = tmp_path / "rules.yaml"
    rules.write_text("quote:\n  upcharge_pct: 0\n")
    assert main(["lapsed", str(csv), "--lapsed-config", str(rules), "--out", str(tmp_path / "mine")]) == 0
    row = pd.read_csv(tmp_path / "mine" / "lapsed_plan.csv").iloc[0]
    assert row["upcharge"] == 0 and row["quote_total"] == pytest.approx(220_000)
    assert main(["lapsed", "--out", str(tmp_path / "x")]) == 2  # no file and no --demo


def test_cli_reads_the_lapsed_settings_section(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(rs.PATH_ENV, raising=False)
    (tmp_path / "renewal-risk.settings.yaml").write_text("lapsed:\n  quote:\n    cap_months: 6\n")
    csv = tmp_path / "lapsed.csv"
    _book(months_lapsed=20).to_csv(csv, index=False)
    assert main(["lapsed", str(csv), "--out", "out"]) == 0
    row = pd.read_csv(tmp_path / "out" / "lapsed_plan.csv").iloc[0]
    assert row["back_months_charged"] == 6
