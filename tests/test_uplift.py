from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from renewal_risk.cli import main
from renewal_risk.config import load_config
from renewal_risk.pipeline import TIER_REASON_DOLLARS, score
from renewal_risk.synth import PROFILES, STORY_TERMS, _contract_terms, generate_book
from renewal_risk.uplift import (
    ModelCheck,
    UpliftError,
    cap_basis,
    contract_cap,
    load_uplift_config,
    plan_table,
    plan_uplift,
    stepdown_pct,
    uplift_markdown,
    write_uplift,
)

TERM_COLUMNS = ["uplift_cap_pct", "uplift_cap_basis", "price_locked_until", "last_price_increase_date"]


@pytest.fixture(scope="module")
def scored(trained, books, as_of):
    return {p: score(books[p], load_config(p), trained[p][1], as_of=as_of) for p in PROFILES}


@pytest.fixture(scope="module")
def plans(scored, books, trained):
    return {p: plan_uplift(scored[p], books[p], model=trained[p][1]) for p in PROFILES}


# ------------------------------------------------------------------------------------------- the rules file


def test_default_rules_load_and_document_their_index():
    cfg = load_uplift_config()
    assert cfg.index_pct > 0 and cfg.index_source.startswith("https://www.bls.gov/")
    assert cfg.base_pct == max(cfg.index_pct, cfg.base_floor_pct)
    assert cfg.tiers["critical"] == "hold" and cfg.tiers["low"] == "full"
    assert cfg.min_raise_pct < cfg.max_total_pct
    assert cfg.index_released == "2026-10-14" and "September 2026" in cfg.index_label


def test_override_layers_on_the_built_in_rules(tmp_path):
    f = tmp_path / "rules.yaml"
    f.write_text("limits:\n  max_total_pct: 6\ntiers:\n  watch: full\n")
    cfg = load_uplift_config(f, index_pct=2.5)
    assert cfg.max_total_pct == 6 and cfg.round_to == 0.1  # untouched keys survive
    assert cfg.tiers == {"critical": "hold", "high": "hold", "watch": "full", "low": "full"}
    assert cfg.index_pct == 2.5 and cfg.base_pct == 3.0  # the floor still applies
    assert cfg.index_released == ""  # an override is not the published figure


@pytest.mark.parametrize(
    "yaml_text",
    [
        "tiers:\n  low: raise\n",
        "limits:\n  max_total_pct: banana\n",
        "limits:\n  min_raise_pct: 20\n",
        "discount:\n  recover_share: 2\n",
        "value:\n  signals:\n    - {field: nps, op: '~', value: 9, pct: 1, label: NPS}\n",
        "value:\n  signals:\n    - {field: nps, op: '>=', value: 9, label: NPS}\n",
        "alerts:\n  payment_risk: {action: maybe}\n",
        "index:\n  released: last month\n",
    ],
)
def test_bad_rules_fail_with_a_clear_error(tmp_path, yaml_text):
    f = tmp_path / "rules.yaml"
    f.write_text(yaml_text)
    with pytest.raises(UpliftError, match="Uplift rules"):
        load_uplift_config(f)


# ---------------------------------------------------------------------------------------- contract terms


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Lesser of CPI or 5%", "lesser_of_cpi"),
        ("greater-of-cpi", "greater_of_cpi"),
        ("CPI + 2%", "cpi_plus"),
        ("cpi_plus", "cpi_plus"),
        ("CPI-U", "cpi"),
        ("fixed", "fixed"),
        ("", "fixed"),
        (None, "fixed"),
        (float("nan"), "fixed"),
    ],
)
def test_cap_basis_reads_contract_wording(raw, expected):
    assert cap_basis(raw) == expected


def test_contract_cap_for_each_basis():
    assert contract_cap(5.0, "fixed", 3.7)[0] == 5.0
    assert contract_cap(None, "fixed", 3.7)[0] is None
    assert contract_cap(None, "cpi", 3.7)[0] == 3.7
    assert contract_cap(5.0, "lesser_of_cpi", 3.7)[0] == 3.7
    assert contract_cap(3.0, "lesser_of_cpi", 3.7)[0] == 3.0
    assert contract_cap(3.0, "greater_of_cpi", 3.7)[0] == 3.7
    assert contract_cap(2.0, "cpi_plus", 3.7)[0] == pytest.approx(5.7)
    assert "lesser of CPI" in contract_cap(5.0, "lesser_of_cpi", 3.7)[1]


def test_discount_stepdown_is_the_price_change_that_closes_the_gap():
    # 20% off list to 15% off list: the price goes from 80 to 85, a 6.25% increase.
    assert stepdown_pct(20, 5) == pytest.approx(6.25)
    assert stepdown_pct(0, 0) == 0


def test_contract_terms_are_their_own_random_stream(as_of):
    book = generate_book(200, profile="saas", as_of=as_of, seed=5)
    again = _contract_terms(book.drop(columns=TERM_COLUMNS), 5)
    pd.testing.assert_frame_equal(book, again[book.columns])  # deterministic, and nothing else changes
    assert book["uplift_cap_pct"].notna().mean() > 0.3
    for aid, t in STORY_TERMS.items():
        row = book[book["account_id"] == aid].iloc[0]
        if t["uplift_cap_pct"] is None:
            assert pd.isna(row["uplift_cap_pct"])
        else:
            assert row["uplift_cap_pct"] == t["uplift_cap_pct"]


# ---------------------------------------------------------------------------------------------- the plan


@pytest.mark.parametrize("profile", PROFILES)
def test_every_account_gets_a_reasoned_recommendation(plans, books, profile):
    a = plans[profile].accounts
    assert len(a) == len(books[profile])
    assert set(a["action"]) <= {"full", "index_only", "hold", "locked"}
    assert a["rationale"].str.len().gt(20).all()
    assert a["position"].str.len().gt(20).all()
    raised = a[a["uplift_pct"] > 0]
    assert len(raised) and (raised["action"].isin(["full", "index_only"])).all()
    # Every raise names its index base and the number it lands on.
    for _, r in raised.head(20).iterrows():
        assert f"{r['uplift_pct']:.1f}%" in r["rationale"]
        assert r["components"][0]["part"] == "Index base"


@pytest.mark.parametrize("profile", PROFILES)
def test_limits_are_never_exceeded(plans, profile):
    a, cfg = plans[profile].accounts, plans[profile].config
    assert (a["uplift_pct"] <= cfg.max_total_pct + 1e-9).all()
    capped = a[a["contract_cap_pct"].notna()]
    assert (capped["uplift_pct"] <= capped["contract_cap_pct"].astype(float) + 1e-9).all()
    nonzero = a.loc[a["uplift_pct"] > 0, "uplift_pct"]
    assert (nonzero >= cfg.min_raise_pct).all()
    index_only = a[a["action"] == "index_only"]
    assert (index_only["uplift_pct"] <= cfg.base_pct + 1e-9).all()
    assert np.allclose(a["arr_added"], (a["arr"] * a["uplift_pct"] / 100).round(0))


@pytest.mark.parametrize("profile", PROFILES)
def test_at_risk_and_locked_accounts_are_held(plans, profile):
    a = plans[profile].accounts
    size_only = a["guards"].map(lambda gs: any("only for its size" in g["why"] for g in gs))
    hot = a["risk_tier"].isin(["critical", "high"])
    assert (a.loc[hot & ~size_only, "uplift_pct"] == 0).all()
    # A tier given only for an account's size eases to index only by default, never a full raise.
    assert (a.loc[hot & size_only, "uplift_pct"] <= plans[profile].config.base_pct + 1e-9).all()
    locked = a[a["action"] == "locked"]
    assert len(locked) and (locked["uplift_pct"] == 0).all()
    assert locked["rationale"].str.startswith("Price locked until").all()
    assert (a.loc[a["risk_tier"] == "watch", "uplift_pct"] <= plans[profile].config.base_pct + 1e-9).all()


def test_planned_uplift_alert_never_guards_the_plan(plans):
    a = plans["saas"].accounts
    assert not a["binding"].astype(str).str.contains("uplift_without_value").any()
    assert not a["guards"].map(lambda gs: any("uplift_without_value" in g["rule"] for g in gs)).any()


def test_planted_accounts_tell_their_stories(plans):
    a = plans["saas"].accounts.set_index("account_id")
    halcyon, ironleaf = a.loc["A-90001"], a.loc["A-90004"]
    assert halcyon["uplift_pct"] < 12
    assert any("breaks the contract cap of 5%" in c for c in halcyon["checks"])
    # Healthy and unchanged in price for two years: the build-up runs past its 7% cap.
    assert ironleaf["catch_up_pct"] > 0 and ironleaf["built_up_pct"] > 7
    assert 0 < ironleaf["uplift_pct"] <= 7.0
    # Copperline's invoice is 78 days late: hold until it is paid.
    assert a.loc["A-90005", "action"] == "hold"
    assert "invoice" in a.loc["A-90005", "rationale"]


def test_model_check_only_reads_profiles_that_model_the_uplift(trained):
    have = {p for p in PROFILES if ModelCheck.available(trained[p][1])}
    assert have == {"saas", "hardware", "services"}


@pytest.mark.parametrize("profile", ["saas", "hardware", "services"])
def test_model_check_only_ever_lowers_an_increase(scored, books, trained, plans, profile):
    without = plan_uplift(scored[profile], books[profile]).accounts.set_index("account_id")
    with_model = plans[profile].accounts.set_index("account_id")
    assert (with_model["uplift_pct"] <= without.loc[with_model.index, "uplift_pct"] + 1e-9).all()
    s = plans[profile].summary["model_check"]
    assert s["used"] and s["lowered"] == int(with_model["model_cut_from"].notna().sum())
    raised = with_model[with_model["uplift_pct"] > 0]
    assert (raised["expected_gain_vs_flat"] >= -1).all()  # every remaining increase adds expected ARR
    cut = with_model[with_model["model_cut_from"].notna()]
    assert cut["rationale"].str.contains("model check").all()


def test_model_check_says_why_it_did_not_run(scored, books, trained):
    s = plan_uplift(scored["ai_usage"], books["ai_usage"], model=trained["ai_usage"][1]).summary
    assert not s["model_check"]["used"] and "doesn't read the renewal uplift" in s["model_check"]["why_not"]
    assert "no trained model" in plan_uplift(scored["saas"], books["saas"]).summary["model_check"]["why_not"]


def test_index_and_rules_change_the_plan(scored, books, tmp_path):
    base = plan_uplift(scored["saas"], books["saas"]).summary["arr_added"]
    higher = plan_uplift(scored["saas"], books["saas"], load_uplift_config(index_pct=5.0)).summary["arr_added"]
    assert higher > base
    f = tmp_path / "rules.yaml"
    f.write_text("tiers:\n  watch: hold\n  low: hold\n")
    flat = plan_uplift(scored["saas"], books["saas"], load_uplift_config(f)).accounts
    assert (flat["uplift_pct"] == 0).all()
    assert flat["rationale"].str.startswith(("Hold flat", "Price locked")).all()


def test_summary_adds_up(plans):
    for p in PROFILES:
        s, a = plans[p].summary, plans[p].accounts
        assert s["accounts"] == len(a)
        assert sum(v["accounts"] for v in s["by_action"].values()) == len(a)
        assert s["arr_added"] == pytest.approx(a["arr_added"].sum())
        assert s["risk_adjusted_arr_added"] <= s["arr_added"] + 1
        held = a["action"].isin(["hold", "index_only", "locked"]).sum()
        assert sum(v["accounts"] for v in s["held_reasons"].values()) == held


def test_book_without_terms_or_planned_uplift_still_plans(scored, books):
    bare = books["consumption"].drop(columns=[*TERM_COLUMNS, "price_increase_pct", "discount_pct"], errors="ignore")
    plan = plan_uplift(scored["consumption"], bare)
    assert "planned" not in plan.summary
    assert plan.summary["contract_caps_known"] == 0
    assert (plan.accounts["uplift_pct"] <= plan.config.max_total_pct).all()


# ------------------------------------------------------------------------------------------------ output


def test_outputs_are_written_and_readable(plans, tmp_path):
    paths = write_uplift(plans["saas"], tmp_path, top=5)
    csv = pd.read_csv(paths["csv"])
    assert len(csv) == len(plans["saas"].accounts)
    assert {"action", "uplift_pct", "arr_added", "rationale", "contract_cap", "checks"} <= set(csv.columns)
    summary = json.loads(paths["summary"].read_text())
    assert summary["arr_added"] == pytest.approx(plans["saas"].summary["arr_added"])
    md = paths["markdown"].read_text()
    for heading in ("## Summary", "## Planned versus recommended", "## Why accounts were held flat", "## Rules used"):
        assert heading in md
    assert "—" not in md and "—" not in " ".join(csv["rationale"])
    assert plan_table(plans["saas"])["checks"].map(type).eq(str).all()


def test_markdown_lists_the_top_increases(plans):
    md = uplift_markdown(plans["services"], top=3)
    assert md.count("- How to position it:") == 3


def test_cli_uplift_on_a_csv(books, trained, tmp_path, capsys):
    book_csv = tmp_path / "book.csv"
    books["saas"].to_csv(book_csv, index=False)
    model = tmp_path / "model.json"
    trained["saas"][1].save(model)
    rc = main(["uplift", str(book_csv), "--model", str(model), "--as-of", "2026-12-01", "--out", str(tmp_path / "o")])
    assert rc == 0
    out = capsys.readouterr().out
    assert "ARR added" in out and "Model check: lowered" in out
    assert (tmp_path / "o" / "uplift_plan.md").exists()


def test_cli_uplift_rejects_bad_rules(books, tmp_path, capsys):
    book_csv = tmp_path / "book.csv"
    books["saas"].to_csv(book_csv, index=False)
    bad = tmp_path / "bad.yaml"
    bad.write_text("tiers:\n  low: sometimes\n")
    assert main(["uplift", str(book_csv), "--uplift-config", str(bad), "--out", str(tmp_path / "o")]) == 2
    assert "Uplift rules" in capsys.readouterr().err


def test_plan_dates_the_index_and_flags_a_stale_one(scored, books, tmp_path):
    as_of = str(scored["saas"].summary["as_of"])
    fresh = tmp_path / "fresh.yaml"
    fresh.write_text(f"index:\n  released: {as_of}\n")
    plan = plan_uplift(scored["saas"], books["saas"], load_uplift_config(fresh))
    assert plan.summary["index"]["age_days"] == 0
    md = uplift_markdown(plan)
    assert ", published " in md and "- **Index:**" not in md
    stale = tmp_path / "stale.yaml"
    stale.write_text("index:\n  released: 2025-01-15\n")
    plan = plan_uplift(scored["saas"], books["saas"], load_uplift_config(stale))
    assert plan.summary["index"]["age_days"] > 60
    assert "- **Index:** the 3.7% figure was published" in uplift_markdown(plan)


def test_size_only_high_tier_gets_index_only_not_a_hold(scored, books, trained, tmp_path):
    p = "saas"
    acc = scored[p].accounts
    sized = acc.loc[acc["tier_reason"] == TIER_REASON_DOLLARS, "account_id"]
    assert len(sized), "the sample book should have accounts tiered high for their size alone"
    plan = plan_uplift(scored[p], books[p], model=trained[p][1]).accounts.set_index("account_id")
    tier = plan.loc[sized].apply(lambda r: next(g for g in r["guards"] if g["rule"] == "tier"), axis=1)
    assert (tier.map(lambda g: g["action"]) == "index_only").all()
    assert tier.map(lambda g: "only for its size" in g["why"]).all()

    f = tmp_path / "rules.yaml"
    f.write_text("size_lift: hold\n")
    held = plan_uplift(scored[p], books[p], model=trained[p][1], config=load_uplift_config(f)).accounts
    held = held.set_index("account_id").loc[sized]
    assert (held["uplift_pct"] == 0).all()
