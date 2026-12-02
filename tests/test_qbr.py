from __future__ import annotations

import re
from html.parser import HTMLParser

import pandas as pd
import pytest

from renewal_risk.cli import main
from renewal_risk.config import load_config
from renewal_risk.pipeline import score
from renewal_risk.qbr import (
    QbrError,
    build_qbr,
    load_qbr_config,
    missing_questions,
    prep_markdown,
    qbr_html,
    qbr_markdown,
    quarter_label,
    validate_history,
    write_qbr,
)
from renewal_risk.synth import PROFILES, QUARTERLY_METRICS, generate_quarterly_history

# Words that must never reach the customer deck: they belong to the internal risk view.
INTERNAL_WORDS = re.compile(
    r"churn|\brisk\b|tier|watermelon|downsell|expected loss|competitor|past due|champion|sentiment|"
    r"detractor|\bnps\b|discount|price increase|escalat|act by|experimental budget",
    re.IGNORECASE,
)


@pytest.fixture(scope="module")
def scored(trained, books, as_of):
    return {p: score(books[p], load_config(p), trained[p][1], as_of=as_of) for p in PROFILES}


@pytest.fixture(scope="module")
def histories(books, as_of):
    return {p: generate_quarterly_history(books[p], profile=p, as_of=as_of, seed=2) for p in PROFILES}


def _customer_text(q) -> str:
    """Everything the customer sees: the Markdown deck and the visible text of the HTML deck."""

    class Text(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.parts: list[str] = []
            self._skip = False

        def handle_starttag(self, tag, attrs):
            self._skip = tag in ("style", "script")

        def handle_endtag(self, tag):
            self._skip = False

        def handle_data(self, data):
            if not self._skip:
                self.parts.append(data)

    t = Text()
    t.feed(qbr_html(q))
    return qbr_markdown(q) + "\n" + " ".join(t.parts)


def _sample(result, n: int = 25) -> list[str]:
    """The top accounts plus the planted stories, so every tier and story is covered."""
    ids = list(result.accounts["account_id"].head(n))
    ids += [x for x in result.accounts["account_id"] if str(x).startswith("A-900")]
    return list(dict.fromkeys(ids))


@pytest.mark.parametrize("profile", PROFILES)
def test_deck_never_shows_internal_signals(profile, scored, books, histories):
    result = scored[profile]
    for account in _sample(result):
        q = build_qbr(result, books[profile], account, history=histories[profile])
        text = _customer_text(q)
        hit = INTERNAL_WORDS.search(text)
        assert hit is None, f"{profile} {account}: deck says {hit.group(0)!r}"
        assert "Internal" not in text


@pytest.mark.parametrize("profile", PROFILES)
def test_every_part_is_built(profile, scored, books, histories, tmp_path):
    result = scored[profile]
    top = str(result.accounts["account_id"].iloc[0])
    q = build_qbr(result, books[profile], top, history=histories[profile])
    assert q.glance, "expected headline numbers on the first slide"
    assert q.measures and all(m["status"] in ("win", "steady", "opportunity") for m in q.measures)
    assert q.success_plan and all(p["owner"] in ("Us", "You", "Together") for p in q.success_plan)
    assert q.timeline[0]["what"].startswith("This review")
    assert q.history, "expected a trend from the quarterly history"
    assert len(q.opportunities) <= 3 and len(q.wins) <= 3
    prep = prep_markdown(q)
    assert "Do not share" in prep and q.prep["tier"] in prep
    assert q.prep["questions"], "expected questions to ask"
    paths = write_qbr(q, tmp_path)
    assert {p.name for p in paths.values()} == {"qbr.md", "qbr.html", "prep.md"}
    assert all(p.read_text() for p in paths.values())


def test_config_covers_every_alert_and_measure():
    cfg = load_qbr_config()
    alert_ids: set[str] = set()
    for p in PROFILES:
        c = load_config(p)
        alert_ids |= {a.id for a in c.alerts}
        for g in c.groups:
            for m in g.measures:
                assert m.name in cfg.measures or m.name in cfg.internal_only, f"{p}: {m.name} has no QBR wording"
    assert missing_questions(alert_ids, cfg) == []
    for p in PROFILES:
        assert cfg.headline.get(p), f"{p} has no headline numbers"


def test_customer_wording_has_no_internal_words():
    cfg = load_qbr_config()
    for name, m in cfg.measures.items():
        for key in ("label", "win", "opportunity", "goal"):
            hit = INTERNAL_WORDS.search(str(m.get(key, "")))
            assert hit is None, f"{name}.{key} says {hit.group(0)!r}"


def test_watermelon_story_keeps_the_hard_parts_in_prep(scored, books, histories):
    result = scored["ai_usage"]
    q = build_qbr(result, books["ai_usage"], "A-90001", history=histories["ai_usage"])
    prep = prep_markdown(q)
    assert "main contact changed" in prep  # champion left: a care note, never a slide
    assert "price increase" in prep
    assert "Usage on retiring models" in [m["label"] for m in q.opportunities]
    assert "Complete the migration off retiring models" in [p["goal"] for p in q.success_plan]


def test_healthy_account_still_gets_a_plan(scored, books):
    result = scored["saas"]
    q = build_qbr(result, books["saas"], "A-90004")
    assert not q.opportunities
    assert len(q.wins) >= 1
    assert any("outcomes" in p["goal"] for p in q.success_plan)


def test_find_account_by_name_and_errors(scored, books, as_of):
    result = scored["saas"]
    names = result.accounts["account_name"]
    unique = names[~names.duplicated(keep=False)].iloc[0]
    expected = result.accounts.loc[names == unique, "account_id"].iloc[0]
    assert build_qbr(result, books["saas"], f"  {unique.upper()} ").account_id == expected
    with pytest.raises(QbrError, match="No account"):
        build_qbr(result, books["saas"], "Nobody Inc")
    dupes = books["saas"].copy()
    dupes.loc[dupes.index[1], "account_name"] = dupes.loc[dupes.index[0], "account_name"]
    res = score(dupes, load_config("saas"), None, as_of=as_of)
    with pytest.raises(QbrError, match="More than one"):
        build_qbr(res, dupes, str(dupes.loc[dupes.index[0], "account_name"]))
    with pytest.raises(QbrError, match="same book"):
        build_qbr(result, books["saas"].head(10), "A-90004")


def test_html_escapes_account_names(scored, books, as_of):
    book = books["saas"].copy()
    book.loc[book["account_id"] == "A-90004", "account_name"] = "<script>alert(1)</script> & Co"
    res = score(book, load_config("saas"), None, as_of=as_of)
    page = qbr_html(build_qbr(res, book, "A-90004"))
    assert "<script>alert" not in page
    assert "&lt;script&gt;" in page


def test_history_matches_the_book(books, histories, as_of):
    h = histories["ai_usage"]
    assert set(h.columns) == {"account_id", "quarter", "metric", "value"}
    assert sorted(h["quarter"].unique()) == ["2026-Q1", "2026-Q2", "2026-Q3", "2026-Q4"]
    book = books["ai_usage"].set_index("account_id")
    usage = h[h["metric"] == "usage"].pivot(index="account_id", columns="quarter", values="value")
    common = usage.index.intersection(book.index)
    assert (usage.loc[common, "2026-Q4"] == book.loc[common, "consumption_30d"].round(0)).all()
    assert (usage.loc[common, "2026-Q3"] == book.loc[common, "consumption_30d_prior"].round(0)).all()
    assert quarter_label(as_of) == "2026-Q4"


@pytest.mark.parametrize("profile", ["ai_usage", "saas"])
def test_history_is_believable(profile, books, histories):
    h = histories[profile]
    wide = {m: g.pivot(index="account_id", columns="quarter", values="value") for m, g in h.groupby("metric")}
    active, seats = wide["active_users"], wide["seats"]
    book = books[profile].set_index("account_id")
    now = (book["active_users"] / book["licensed_seats"]).clip(lower=1.0).reindex(active.index)
    # Never more active users than licensed seats, beyond the ratio the book already shows today.
    assert (active.le(seats.mul(now, axis=0) + 1)).all().all()
    # A change in the book shows up as this quarter's change, not as a slide that ran all year.
    for metric, *_ in QUARTERLY_METRICS[profile]:
        early = wide[metric][["2026-Q1", "2026-Q2", "2026-Q3"]].to_numpy()
        assert not pd.isna(early).any(), f"{metric} has gaps"
        steps = early[:, 1:] / early[:, :-1]
        assert ((steps > 0.6) & (steps < 1.6)).mean() > 0.97, f"{metric} swings too much before this quarter"


def test_history_validation():
    with pytest.raises(QbrError, match="missing columns"):
        validate_history(pd.DataFrame({"account_id": ["A"], "quarter": ["2026-Q1"]}))
    with pytest.raises(QbrError, match="2026-Q3"):
        validate_history(pd.DataFrame({"account_id": ["A"], "quarter": ["Q1 2026"], "metric": ["x"], "value": [1]}))
    ok = validate_history(pd.DataFrame({"account_id": [1], "quarter": ["2026-q2"], "metric": ["x"], "value": ["3"]}))
    assert ok.iloc[0]["quarter"] == "2026-Q2" and ok.iloc[0]["account_id"] == "1"


def test_custom_config_overrides_wording(tmp_path, scored, books):
    custom = tmp_path / "qbr.yaml"
    custom.write_text(
        "measures:\n  seat_utilization:\n    label: Licenses in use\n    section: adoption\n    unit: ratio\n"
        "    win: Great activation.\n    opportunity: Let's activate more.\n    goal: Activate more licenses\n"
    )
    cfg = load_qbr_config(custom)
    assert cfg.measures["seat_utilization"]["label"] == "Licenses in use"
    assert "csat" in cfg.measures  # the rest of the built-in wording is kept
    q = build_qbr(scored["saas"], books["saas"], "A-90004", config=cfg)
    assert any(m["label"] == "Licenses in use" for m in q.measures)
    bad = tmp_path / "bad.yaml"
    bad.write_text("internal_only:\n  seat_utilization: {when: true}\n")
    with pytest.raises(QbrError, match="both"):
        load_qbr_config(bad)


def test_cli_qbr(tmp_path, capsys):
    data = tmp_path / "data"
    args = ["generate", "--profile", "saas", "--out", str(data), "--history", "1500", "--book", "150"]
    assert main([*args, "--as-of", "2026-12-01"]) == 0
    assert (data / "saas_quarterly.csv").exists()
    model = tmp_path / "model.json"
    assert main(["train", str(data / "saas_history.csv"), "--out", str(model), "--as-of", "2026-12-01"]) == 0
    out = tmp_path / "qbr"
    code = main(
        [
            "qbr",
            str(data / "saas_book.csv"),
            "--model",
            str(model),
            "--as-of",
            "2026-12-01",
            "--history",
            str(data / "saas_quarterly.csv"),
            "--account",
            "A-90001",
            "--top",
            "2",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    folders = sorted(p.name for p in out.iterdir())
    assert len(folders) == 3 and folders[0].startswith("A-")
    assert "The last four quarters" in (out / "A-90001_halcyon-freight" / "qbr.md").read_text()
    assert main(["qbr", str(data / "saas_book.csv"), "--out", str(out)]) == 2
    assert "--account" in capsys.readouterr().err
