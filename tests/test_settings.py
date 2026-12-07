"""The shared settings file: loading, layering under the --X-config files, the CLI, and the app's local mode."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest
import yaml

from renewal_risk import settings as rs
from renewal_risk import webhooks
from renewal_risk.cli import app_command, main
from renewal_risk.config import load_config
from renewal_risk.forecast import load_forecast_config
from renewal_risk.outreach import load_outreach_config
from renewal_risk.reasons import load_reasons_config
from renewal_risk.uplift import load_uplift_config


def test_every_field_points_at_a_real_rule() -> None:
    for f in rs.FIELDS:
        value = rs.default_value(f, "saas")
        assert value is not None, f.key
        if f.kind == "choice":
            assert value in f.choices, f.key
        if f.low is not None and f.kind != "bool":
            assert f.low <= float(value) <= (f.high if f.high is not None else float(value)), f.key


def test_no_file_means_defaults(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv(rs.PATH_ENV, raising=False)
    monkeypatch.chdir(tmp_path)
    s = rs.load_settings()
    assert s.empty and s.path is None
    with pytest.raises(rs.SettingsError, match="not found"):
        rs.load_settings(tmp_path / "missing.yaml")


def test_round_trip_and_bad_files(tmp_path) -> None:
    path = rs.save_settings({"uplift": {"index": {"pct": 2.9}}, "forecast": {}}, tmp_path / "s.yaml")
    text = path.read_text()
    assert text.startswith("# Renewal risk toolkit settings")
    assert "forecast" not in text, "empty sections are dropped"
    s = rs.load_settings(path)
    assert s.section("uplift") == {"index": {"pct": 2.9}}
    assert s.changed() == ["uplift.index.pct"]
    with pytest.raises(rs.SettingsError, match="unknown section"):
        rs.parse_settings("pricing: {a: 1}\n")
    with pytest.raises(rs.SettingsError, match="should be a mapping"):
        rs.parse_settings("uplift: 3\n")
    with pytest.raises(rs.SettingsError, match="not valid YAML"):
        rs.parse_settings("uplift: [\n")


def test_paths_helpers() -> None:
    d: dict = {}
    rs.write_path(d, "a.b.c", 1)
    rs.write_path(d, "a.d", 2)
    assert rs.read_path(d, "a.b.c") == 1
    rs.drop_path(d, "a.b.c")
    assert d == {"a": {"d": 2}}
    rs.drop_path(d, "a.d")
    assert d == {}
    rs.drop_path(d, "x.y")  # missing keys are fine


def test_settings_sit_under_the_config_file_and_flags(tmp_path) -> None:
    rules = tmp_path / "uplift.yaml"
    rules.write_text("limits:\n  max_total_pct: 9\n")
    s = {"index": {"pct": 5.0}, "limits": {"max_total_pct": 6.0}}
    cfg = load_uplift_config(rules, settings=s)
    assert cfg.index_pct == 5.0, "the settings file applies"
    assert cfg.max_total_pct == 9, "a --uplift-config file wins over it"
    assert load_uplift_config(settings=s, index_pct=2.0).index_pct == 2.0, "a flag wins over both"
    assert load_forecast_config(settings={"fiscal_year_start_month": 2}).fiscal_year_start_month == 2
    assert load_reasons_config(settings={"recency_half_life_days": 30}).recency_half_life_days == 30
    assert load_outreach_config(settings={"settings": {"minutes": 45}}).settings["minutes"] == 45
    lifted = load_config("saas", settings={"dollar_lift": {"top_share_of_book": 0.1}})
    assert lifted.dollar_lift.top_share_of_book == 0.1
    assert load_config("saas").dollar_lift.top_share_of_book == 0.05


def test_describe_reads_like_a_person() -> None:
    by_key = {f.key: f for f in rs.FIELDS}
    assert rs.describe(by_key["scoring.dollar_lift.top_share_of_book"], 0.05) == "5%"
    assert rs.describe(by_key["uplift.index.pct"], 3.7) == "3.7%"
    assert rs.describe(by_key["forecast.fiscal_year_start_month"], 2) == "February"
    assert rs.describe(by_key["reasons.source_weights.cancellation"], 3.0) == "3x"
    assert rs.describe(by_key["outreach.settings.minutes"], 30) == "30 minutes"


def test_cli_settings_list_shows_your_values(tmp_path, capsys) -> None:
    f = tmp_path / "mine.yaml"
    rs.save_settings({"uplift": {"index": {"pct": 2.9}}}, f)
    assert main(["settings", "list", "--settings", str(f)]) == 0
    out = capsys.readouterr()
    assert "2.9%  <- yours (default 3.7%)" in out.out
    assert "Using settings from" in out.err
    assert main(["settings", "template"]) == 0
    template = yaml.safe_load(capsys.readouterr().out)
    assert template["uplift"]["index"]["pct"] == 3.7
    assert main(["settings", "list", "--settings", str(tmp_path / "nope.yaml")]) == 2


def test_cli_uplift_demo_follows_the_settings_file(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(rs.PATH_ENV, raising=False)
    assert main(["uplift", "--demo", "--out", "plain"]) == 0
    rs.save_settings({"uplift": {"index": {"pct": 5.5}}})  # ./renewal-risk.settings.yaml, read without a flag
    assert main(["uplift", "--demo", "--out", "mine"]) == 0
    plain = json.loads(Path("plain/uplift_summary.json").read_text())
    mine = json.loads(Path("mine/uplift_summary.json").read_text())
    assert plain["index"]["pct"] == 3.7 and mine["index"]["pct"] == 5.5
    assert mine["arr_added"] > plain["arr_added"]


def test_cli_zapier_guide(tmp_path, capsys) -> None:
    assert main(["zapier", "guide", "--flow", "expansion-to-crm", "--crm", "Zoho CRM"]) == 0
    out = capsys.readouterr().out
    assert "# Zapier flow: Expansion target to a CRM deal" in out
    assert "**Zoho CRM:** Create Module Entry (Module Deals)" in out
    assert main(["zapier", "guide", "--out", str(tmp_path / "g")]) == 0
    assert len(list((tmp_path / "g").glob("zapier-*.md"))) == len(webhooks.flows())


def test_flow_markdown_without_a_crm_lists_every_crm() -> None:
    md = webhooks.flow_markdown(webhooks.flow("renewal-needs-plan"))
    for crm in webhooks.crm_recipes():
        assert f"- **{crm}:**" in md
    with pytest.raises(webhooks.WebhookError):
        webhooks.flow_markdown(webhooks.flow("renewal-needs-plan"), "Notion")
    with pytest.raises(webhooks.WebhookError):
        webhooks.flow("nope")


def test_app_command_stays_on_this_machine() -> None:
    cmd = app_command(argparse.Namespace(port=8600, network=False, no_browser=True))
    assert cmd[1:4] == ["-m", "streamlit", "run"] and cmd[4].endswith("app.py")
    assert cmd[cmd.index("--server.address") + 1] == "localhost"
    assert cmd[cmd.index("--browser.gatherUsageStats") + 1] == "false"
    wide = app_command(argparse.Namespace(port=8600, network=True, no_browser=False))
    assert wide[wide.index("--server.address") + 1] == "0.0.0.0"


def test_cli_app_sets_local_mode(monkeypatch, tmp_path) -> None:
    pytest.importorskip("streamlit")
    seen: dict = {}

    def fake_call(cmd, env):
        seen.update(cmd=cmd, env=env)
        return 0

    monkeypatch.setattr("subprocess.call", fake_call)
    f = tmp_path / "s.yaml"
    assert main(["app", "--no-browser", "--settings", str(f)]) == 0
    assert seen["env"]["RENEWAL_RISK_LOCAL"] == "1"
    assert seen["env"][rs.PATH_ENV] == str(f.resolve())


def test_local_app_saves_the_settings_file(tmp_path, monkeypatch) -> None:
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    target = tmp_path / "renewal-risk.settings.yaml"
    monkeypatch.setenv("RENEWAL_RISK_LOCAL", "1")
    monkeypatch.setenv(rs.PATH_ENV, str(target))
    script = Path(rs.__file__).with_name("app.py")
    at = AppTest.from_file(str(script), default_timeout=240)
    at.run()
    assert not at.exception, at.exception
    assert any("Files you upload stay on it" in c.value for c in at.sidebar.caption)
    at.number_input(key="set:outreach.settings.minutes").set_value(45)
    at.button(key="FormSubmitter:settings_form-Apply").click().run()
    save = next(b for b in at.button if b.label.startswith("Save to"))
    save.click().run()
    assert not at.exception, at.exception
    assert rs.load_settings(target).data == {"outreach": {"settings": {"minutes": 45}}}
    assert any(b.label == "Send" for b in at.button), "sending is offered when the app runs locally"
