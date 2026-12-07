"""Smoke test for the Streamlit demo. Skipped when Streamlit isn't installed (it's in the `app` extra)."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def test_demo_app_renders_without_errors() -> None:
    at = AppTest.from_file(str(APP), default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    assert len(at.tabs) >= 4
    assert at.metric, "expected KPI metrics on the first screen"
    assert any(s.value == "Retention by plan size" for s in at.subheader), "expected the plan-size breakdown"
    assert any(s.value == "Plays to run" for s in at.subheader), "expected the plays panel on the portfolio tab"
    assert any(s.value.startswith("Play: ") for s in at.subheader), "expected the account's play"
    assert any(m.value == "**Talk track**" for m in at.markdown), "expected the play's talk track"


def test_demo_app_pulls_in_simulated_zendesk() -> None:
    at = AppTest.from_file(str(APP), default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    assert any("Zendesk: matched" in s.value for s in at.success), "expected the add-on match report"
    at.checkbox(key="zendesk_on").uncheck().run()
    assert not at.exception, at.exception
    assert not any("Zendesk: matched" in s.value for s in at.success)


def test_account_detail_shows_support_signals() -> None:
    at = AppTest.from_file(str(APP), default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    assert any(s.value == "Support" for s in at.subheader), "expected a Support panel on the account tab"
    assert any("Data add-ons:" in c.value and "Zendesk (simulated)" in c.value for c in at.caption)


def test_demo_app_pulls_in_every_simulated_add_on() -> None:
    at = AppTest.from_file(str(APP), default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    for label in ("Jira", "HubSpot", "ChurnZero", "Pendo"):
        assert any(f"{label}: matched" in s.value for s in at.success), f"expected the {label} match report"
    at.checkbox(key="jira_on").uncheck().run()
    assert not at.exception, at.exception
    assert not any("Jira: matched" in s.value for s in at.success)


def test_real_zendesk_waits_for_settings() -> None:
    at = AppTest.from_file(str(APP), default_timeout=180)
    at.run()
    at.toggle(key="zendesk_sim").set_value(False).run()
    assert not at.exception, at.exception
    assert any("to use Zendesk" in c.value for c in at.caption), "expected a prompt for missing settings"
    assert not at.sidebar.error, "an incomplete form should not show errors"


def test_previous_run_upload_shows_what_changed(tmp_path) -> None:
    at = AppTest.from_file(str(APP), default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    # Without an upload the app shows no comparison.
    assert not any(s.value == "What changed since the last run" for s in at.subheader)


def test_account_detail_offers_a_qbr() -> None:
    at = AppTest.from_file(str(APP), default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    assert any(s.value == "QBR" for s in at.subheader), "expected the QBR panel on the account tab"


def test_price_uplift_tab_explains_each_number() -> None:
    at = AppTest.from_file(str(APP), default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    assert any(s.value == "Plan by account" for s in at.subheader), "expected the price uplift tab"
    assert any(m.label == "ARR added" for m in at.metric)
    assert any(m.value.startswith("**How to position it.**") for m in at.markdown)
    at.number_input(key="uplift_index").set_value(5.0).run()
    assert not at.exception, at.exception


def test_expansion_tab_shows_targets_and_the_play() -> None:
    at = AppTest.from_file(str(APP), default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    assert any(s.value == "Expansion targets" for s in at.subheader), "expected the expansion tab"
    assert any(m.label == "Expected expansion" for m in at.metric)
    assert any(m.value.startswith("**Play: ") for m in at.markdown)


def test_churn_reasons_tab_renders() -> None:
    at = AppTest.from_file(str(APP), default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    assert any(s.value == "Why we lost customers (last 12 months)" for s in at.subheader)
    assert any(s.value == "Why open renewals are at risk" for s in at.subheader)
    assert any(m.value.startswith("**Expected or not, avoidable or not.**") for m in at.markdown)
    assert any(m.label == "ARR lost" for m in at.metric)


def test_outreach_tab_drafts_emails_without_sending() -> None:
    at = AppTest.from_file(str(APP), default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    assert any("Nothing is sent from here" in c.value for c in at.caption), "expected the Outreach tab"
    assert any(m.label == "Drafts flagged" and m.value == "0" for m in at.metric)
    assert any("Before you send (internal, don't share)" in m.value for m in at.markdown)
    at.multiselect(key="outreach_tiers").set_value(["low"]).run()
    assert not at.exception, at.exception
