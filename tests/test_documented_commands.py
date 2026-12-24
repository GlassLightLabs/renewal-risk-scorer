"""Every `renewal-risk ...` command shown in the README, the docs or the app has to parse."""

from __future__ import annotations

import contextlib
import io
import re
import shlex
from pathlib import Path

import pytest

from renewal_risk.cli import build_parser

ROOT = Path(__file__).resolve().parents[1]
PAGES = [ROOT / "README.md", ROOT / "CLAUDE.md", *sorted((ROOT / "docs").glob("*.md"))]


def _commands(text: str) -> list[list[str]]:
    """Command lines in fenced code, joined across line continuations, without comments, pipes or redirects."""
    out = []
    for block in re.findall(r"^```\w*\n(.*?)^```", text, re.S | re.M):
        for line in block.replace("\\\n", " ").splitlines():
            # A command starts its line, or follows a prompt, a CI "run:" or a cron time.
            m = re.match(r"\s*(?:\$ |- run: |run: |(?:[\d*/,-]+ ){5})?renewal-risk (.*)", line)
            if m:
                words = shlex.split(m.group(1), comments=True)
                stop = next((i for i, w in enumerate(words) if w in {"|", ">", ">>", "&&", "&"}), len(words))
                out.append(words[:stop])
    return out


PARSER = build_parser()


def _error(words: list[str]) -> str | None:
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            PARSER.parse_args(words)
    except SystemExit as exc:
        return err.getvalue().strip().splitlines()[-1] if exc.code else None
    return None


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_commands_on_the_page_parse(page):
    bad = {" ".join(c): e for c in _commands(page.read_text()) if (e := _error(c))}
    assert not bad


def test_the_apps_weekly_schedule_line_parses():
    app = (ROOT / "src" / "renewal_risk" / "app.py").read_text()
    line = re.search(r'"0 7 \* \* 1 .*?language=', app, re.S)
    assert line
    command = "".join(re.findall(r'"([^"]*)"', line.group(0)))
    assert _error(shlex.split(command.split("renewal-risk ", 1)[1])) is None


def test_the_reader_finds_the_commands():
    """If the pattern above stops matching, every page would pass without checking anything."""
    assert len(_commands((ROOT / "README.md").read_text())) >= 20
