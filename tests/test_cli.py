from __future__ import annotations

import json

from renewal_risk.cli import main


def test_profiles(capsys):
    assert main(["profiles"]) == 0
    assert "ai_usage" in capsys.readouterr().out


def test_generate_train_score_inspect(tmp_path, capsys):
    d = tmp_path / "data"
    assert (
        main(
            [
                "generate",
                "--profile",
                "saas",
                "--out",
                str(d),
                "--history",
                "1500",
                "--book",
                "150",
                "--as-of",
                "2026-12-01",
            ]
        )
        == 0
    )
    model = tmp_path / "model.json"
    assert (
        main(["train", str(d / "saas_history.csv"), "--profile", "saas", "--out", str(model), "--as-of", "2026-12-01"])
        == 0
    )
    out = tmp_path / "out"
    assert (
        main(
            [
                "score",
                str(d / "salesforce_report.csv"),
                "--model",
                str(model),
                "--out",
                str(out),
                "--as-of",
                "2026-12-01",
                "--narrate",
                "2",
            ]
        )
        == 0
    )
    summary = json.loads((out / "summary.json").read_text())
    assert summary["summary"]["accounts"] == 150 and len(summary["briefs"]) == 2
    assert (out / "report.md").read_text().startswith("# Renewal risk report")
    assert main(["inspect", str(d / "gainsight_export.csv"), "--as-of", "2026-12-01"]) == 0
    assert "model signals present" in capsys.readouterr().out


def test_bad_input_returns_error_code(tmp_path, capsys):
    bad = tmp_path / "bad.csv"
    bad.write_text("foo,bar\n1,2\n")
    assert main(["score", str(bad)]) == 2
    assert "Missing required columns" in capsys.readouterr().err


def test_sources_list_and_test(tmp_path, capsys, monkeypatch):
    assert main(["sources", "list"]) == 0
    assert "zendesk" in capsys.readouterr().out
    demo = tmp_path / "demo.yaml"
    demo.write_text("sources:\n  zendesk:\n    simulate: true\n")
    assert main(["sources", "test", "--sources", str(demo)]) == 0
    assert "Connected to demo.zendesk.com" in capsys.readouterr().out
    real = tmp_path / "real.yaml"
    real.write_text("sources:\n  zendesk:\n    subdomain: acme\n    email: ${ZD_EMAIL}\n    api_token: x\n")
    monkeypatch.delenv("ZD_EMAIL", raising=False)
    assert main(["sources", "test", "--sources", str(real)]) == 2
    assert "ZD_EMAIL is not set" in capsys.readouterr().err


def test_demo_with_simulated_zendesk(tmp_path, capsys):
    demo = tmp_path / "demo.yaml"
    demo.write_text("sources:\n  zendesk:\n    simulate: true\n")
    args = ["demo", "--profile", "saas", "--history", "1200", "--book", "120", "--as-of", "2026-12-01"]
    assert main([*args, "--sources", str(demo), "--out", str(tmp_path / "o")]) == 0
    assert "Zendesk: matched" in capsys.readouterr().out


def test_evaluate_on_a_history_file(tmp_path, capsys):
    from renewal_risk.synth import generate_history

    f = tmp_path / "hist.csv"
    generate_history(1600, profile="saas", as_of=__import__("datetime").date(2026, 12, 1)).to_csv(f, index=False)
    out = tmp_path / "evaluation.md"
    assert main(["evaluate", str(f), "--profile", "saas", "--as-of", "2026-12-01", "--out", str(out)]) == 0
    assert "How accurate is it?" in out.read_text()
    assert "ROC AUC" in capsys.readouterr().out


def test_demo_runs_the_simulated_add_ons_like_the_app(tmp_path, capsys):
    args = ["demo", "--profile", "saas", "--history", "1200", "--book", "120", "--as-of", "2026-12-01"]
    assert main([*args, "--out", str(tmp_path / "on")]) == 0
    out = capsys.readouterr().out
    assert "Zendesk: matched" in out and "simulated demo data" in out
    assert main([*args, "--no-add-ons", "--out", str(tmp_path / "off")]) == 0
    assert "Zendesk: matched" not in capsys.readouterr().out


def test_clip_cuts_at_a_word_boundary():
    from renewal_risk.cli import _clip

    assert _clip("short", 10) == "short"
    clipped = _clip("Pilot with under 40% of usage in production; it ends without a business case", 40)
    assert (
        len(clipped) <= 40 and clipped.endswith("…") and clipped[:-1] in "Pilot with under 40% of usage in production"
    )


def test_claude_model_flag_reaches_the_briefs(tmp_path, monkeypatch):
    import renewal_risk.cli as cli

    seen = {}

    def fake_narrate(accounts, *, top, model=None):
        seen.update(top=top, model=model)
        return []

    monkeypatch.setattr(cli, "narrate", fake_narrate)
    args = ["demo", "--book", "60", "--history", "600", "--out", str(tmp_path), "--as-of", "2026-12-01"]
    assert main([*args, "--narrate", "3", "--claude-model", "claude-sonnet-5-5", "--no-add-ons"]) == 0
    assert seen == {"top": 3, "model": "claude-sonnet-5-5"}


def test_the_terminal_says_what_was_left_out(tmp_path, capsys):
    book = tmp_path / "book.csv"
    book.write_text("Account ID,ARR,Renewal Date\nA1,100000,2027-01-15\nA1,60000,2027-01-15\nA2,TBD,2027-02-01\n")
    assert main(["score", str(book), "--as-of", "2026-12-01", "--out", str(tmp_path / "out")]) == 0
    err = capsys.readouterr().err
    assert "Your book: 2 of 3 rows left out, $60,000 ARR not in the numbers below" in err
    assert "($60,000 ARR)" in (tmp_path / "out" / "report.md").read_text()


def test_top_zero_and_bad_inputs_are_handled(tmp_path, capsys):
    book = tmp_path / "book.csv"
    book.write_text("Account ID,ARR,Renewal Date\nA1,100000,2027-01-15\n")
    out = ["--out", str(tmp_path / "out")]
    assert main(["score", str(book), "--as-of", "2026-12-01", "--top", "0", *out]) == 0
    assert main(["score", str(book), "--as-of", "12/1/2026", *out]) == 2
    assert "--as-of needs a date like 2026-12-01" in capsys.readouterr().err
    assert main(["score", str(book), "--model", str(book), *out]) == 2
    assert "is not a model file" in capsys.readouterr().err


def test_training_raises_no_deprecation_warnings(as_of):
    """scikit-learn 1.10 deprecated LogisticRegression(C=...): every command printed pages of warnings."""
    import warnings

    from renewal_risk.config import load_config
    from renewal_risk.ingest import ingest
    from renewal_risk.model import train
    from renewal_risk.synth import generate_history

    hist, _ = ingest(generate_history(600, profile="saas", as_of=as_of), as_of=as_of, require_outcome=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        train(hist, load_config("saas"))
