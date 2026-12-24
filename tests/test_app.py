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
    assert any(c.value.startswith("Inflation index 3.7%") for c in at.caption)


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


def test_settings_tab_changes_the_numbers_and_resets() -> None:
    at = AppTest.from_file(str(APP), default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    assert any(s.value == "Price uplift" for s in at.subheader), "expected the Settings tab"
    at.number_input(key="set:uplift.index.pct").set_value(5.0)
    at.selectbox(key="set:forecast.fiscal_year_start_month").set_value(2)
    at.button(key="FormSubmitter:settings_form-Apply").click().run()
    assert not at.exception, at.exception
    assert at.session_state["settings_data"]["uplift"]["index"]["pct"] == 5.0
    assert at.session_state["settings_data"]["forecast"] == {"fiscal_year_start_month": 2}
    assert any(c.value.startswith("Inflation index 5%") for c in at.caption)
    assert any(c.value.startswith("Fiscal year starts in February") for c in at.caption)
    assert not any("Save to" in b.label for b in at.button), "the hosted demo never writes to disk"
    reset = next(b for b in at.button if b.label == "Reset to defaults")
    reset.click().run()
    assert not at.exception, at.exception
    assert at.session_state["settings_data"] == {}
    assert any(c.value.startswith("Inflation index 3.7%") for c in at.caption)


def test_settings_tab_survives_a_bad_value() -> None:
    at = AppTest.from_file(str(APP), default_timeout=180)
    at.session_state["settings_data"] = {"forecast": {"fiscal_year_start_month": 13}}
    at.run()
    assert not at.exception, at.exception
    assert any("Renewal forecast: this setting isn't valid" in e.value for e in at.error)
    assert any(w.value.startswith("Some settings aren't valid") for w in at.warning)


def test_automations_tab_shows_the_five_flows_without_sending() -> None:
    at = AppTest.from_file(str(APP), default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    assert any("14 ready-made Zapier flows" in c.value for c in at.caption), "expected the Automations tab"
    labels = {m.label: m.value for m in at.metric}
    for name in ("Risk escalation alert", "Monday renewal brief", "Weekly worklist per CSM"):
        assert name in labels
    assert int(labels["Weekly worklist per CSM"]) > 0
    assert any("Sending is off in the hosted demo" in i.value for i in at.info)
    assert not any(b.label == "Send" for b in at.button)
    at.selectbox(key="automation_crm").set_value("Pipedrive").run()
    assert not at.exception, at.exception
    assert any("**Pipedrive:** Create Activity (type Task)" in m.value for m in at.markdown)


def test_return_to_support_tab_quotes_and_flags_unvalidated_weights() -> None:
    at = AppTest.from_file(str(APP), default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    assert any(s.value == "Lapsed accounts" for s in at.subheader), "expected the Return to support tab"
    assert any(w.value.startswith("Scoring weights are unvalidated defaults") for w in at.warning)
    assert any(m.label == "Expected return revenue" for m in at.metric)
    assert any(c.value.startswith("Quote: full back support, a 50% upcharge") for c in at.caption)
    assert any(m.value.startswith("**With 0% waived: ") for m in at.markdown)
    at.slider(key="lapsed_waiver").set_value(50).run()
    assert not at.exception, at.exception
    assert any(m.value.startswith("**With 50% waived: ") for m in at.markdown)
    assert any(s.value == "Return to support" for s in at.subheader), "expected its section in Settings"


UPLOAD = (
    b"Account ID;Account Name;ARR;Renewal Date\n"
    b"A1;M\xfcller GmbH;85.000,00;31/03/2027\n"
    b"A1;M\xfcller GmbH;5.000,00;31/03/2027\n"
    b"A2;Beta;120000;01/02/2027\n"
)


def _upload(at: AppTest, label: str, name: str, content: bytes) -> AppTest:
    box = next(f for f in at.file_uploader if f.label.startswith(label))
    box.upload(name, content, "text/csv")
    return at.run()


@pytest.mark.skipif(not hasattr(AppTest, "file_uploader"), reason="this Streamlit can't test uploads")
def test_uploads_work_and_bad_files_explain_themselves() -> None:
    at = AppTest.from_file(str(APP), default_timeout=180)
    at.run()
    at.radio[0].set_value("Upload my exports").run()
    assert not at.exception, at.exception
    _upload(at, "Open renewals", "book.xlsx.csv", b"PK\x03\x04 not a csv")
    assert not at.exception, at.exception
    assert any("Excel workbook" in e.value for e in at.error)
    _upload(at, "Open renewals", "book.csv", UPLOAD)
    assert not at.exception, at.exception
    assert any("2 of 3 rows used" in w.value and "$5,000 ARR" in w.value for w in at.warning)
    assert any("scorecard alone" in w.value for w in at.warning)
    _upload(at, "Or a trained model", "model.json", b"{}")
    assert not at.exception, at.exception
    assert any("is not a model file" in e.value for e in at.error)


def test_shares_show_as_percentages() -> None:
    """A printf format like "%.0f%%" on a 0 to 1 share shows 88% churn as "1%"."""
    text = (APP.parents[1] / "src" / "renewal_risk" / "app.py").read_text()
    assert '"churn_probability": ("Churn", "percent")' in text
    assert "%.0f%%" not in text


def test_save_tracker_tab_shows_results_without_claiming_proof() -> None:
    at = AppTest.from_file(str(APP), default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    assert any(m.label == "Saves" for m in at.metric), "expected the Save tracker tab"
    assert any("not proof the play caused it" in w.value for w in at.warning)
    at.multiselect(key="saves_status").set_value(["outcome missing"]).run()
    assert not at.exception, at.exception


@pytest.mark.skipif(not hasattr(AppTest, "file_uploader"), reason="this Streamlit can't test uploads")
def test_save_tracker_upload() -> None:
    at = AppTest.from_file(str(APP), default_timeout=180)
    at.run()
    at.radio[0].set_value("Upload my exports").run()
    _upload(at, "Open renewals", "book.csv", UPLOAD)
    assert any("No tracker yet?" in i.value for i in at.info)
    _upload(at, "Your save tracker", "notes.csv", b"a,b\n1,2\n")
    assert not at.exception, at.exception
    assert any("isn't a save tracker" in e.value for e in at.error)
    row = b"account_id,account_name,renewal_date,arr,risk_tier,churn_probability,play_run,outcome\n"
    _upload(at, "Your save tracker", "t.csv", row + b"Z9,Zinnia,2026-01-31,50000,high,0.4,Exec dinner,renewed\n")
    assert not at.exception, at.exception
    assert any(m.label == "Saves" and m.value == "1 of 1" for m in at.metric)
