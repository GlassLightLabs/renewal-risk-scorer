"""The MCP server, driven by the SDK's own client in-process (no subprocess, no API key)."""

from __future__ import annotations

import asyncio
import json
from datetime import date

import pytest

pytest.importorskip("mcp")

from mcp import Client  # noqa: E402

from renewal_risk import cli  # noqa: E402
from renewal_risk.ask import BookSession  # noqa: E402
from renewal_risk.mcp_server import build_server  # noqa: E402

AS_OF = date(2026, 12, 1)
TOOLS = {
    "book_overview",
    "list_renewals",
    "account_detail",
    "renewal_forecast",
    "expansion_targets",
    "price_uplift",
    "churn_reasons",
    "return_to_support",
    "save_results",
    "draft_outreach",
    "qbr_prep",
    "load_book",
    "use_sample_data",
}


@pytest.fixture(scope="module")
def server():
    session = BookSession.sample(as_of=AS_OF, accounts=200, history=1500)
    return build_server(lambda: session)


def _run(server, steps):
    async def go():
        async with Client(server) as client:
            return await steps(client)

    return asyncio.run(go())


def test_lists_read_only_tools_and_prompts(server):
    async def steps(client):
        return await client.list_tools(), await client.list_prompts()

    tools, prompts = _run(server, steps)
    by_name = {t.name: t for t in tools.tools}
    assert set(by_name) == TOOLS
    for name, tool in by_name.items():
        assert tool.description, name
        assert tool.annotations.read_only_hint and not tool.annotations.destructive_hint, name
    schema = by_name["list_renewals"].input_schema["properties"]
    assert schema["tiers"]["anyOf"][0]["items"]["enum"] == ["critical", "high", "watch", "low"]
    assert {p.name for p in prompts.prompts} == {"weekly_renewal_review", "account_brief"}


def test_answers_a_plain_question(server):
    async def steps(client):
        return await client.call_tool(
            "list_renewals", {"min_arr": 50000, "tiers": ["critical", "high"], "quarter": "this quarter", "limit": 3}
        )

    result = _run(server, steps)
    assert not result.is_error
    data = json.loads(result.content[0].text)
    assert data["filters"]["quarter"]["label"] == "Q4 2026"
    assert data["shown"] <= 3 and data["matched"] >= data["shown"]


def test_errors_reach_the_client_in_words(server):
    async def steps(client):
        return (
            await client.call_tool("account_detail", {"account": "no such account anywhere"}),
            await client.call_tool("list_renewals", {"quarter": "sometime soon"}),
            await client.call_tool("load_book", {"book_csv": "/no/such/book.csv"}),
            await client.call_tool("book_overview", {}),
        )

    missing, quarter, bad_book, overview = _run(server, steps)
    assert missing.is_error and "no such account anywhere" in missing.content[0].text
    assert quarter.is_error and "Couldn't read the quarter" in quarter.content[0].text
    assert bad_book.is_error and "book.csv" in bad_book.content[0].text
    # a bad file leaves the book that was loaded in place
    assert not overview.is_error
    assert json.loads(overview.content[0].text)["book"]["synthetic"] is True


def test_load_book_swaps_in_your_own_file(tmp_path):
    from renewal_risk.synth import generate_book

    path = tmp_path / "book.csv"
    generate_book(80, profile="saas", as_of=AS_OF, seed=4).to_csv(path, index=False)
    server = build_server(lambda: BookSession.sample(as_of=AS_OF, accounts=100, history=1000))

    async def steps(client):
        loaded = await client.call_tool("load_book", {"book_csv": str(path), "as_of": "2026-12-01"})
        overview = await client.call_tool("book_overview", {})
        return loaded, overview

    loaded, overview = _run(server, steps)
    assert not loaded.is_error, loaded.content[0].text
    info = json.loads(overview.content[0].text)["book"]
    assert info["source"] == "book.csv" and info["accounts"] == 80 and not info["synthetic"]


def test_cli_check_and_print_config(tmp_path, capsys):
    assert cli.main(["mcp", "--check", "--as-of", "2026-12-01"]) == 0
    out = capsys.readouterr().out
    assert "synthetic sample data" in out and "Ready." in out

    book = tmp_path / "book.csv"
    book.write_text("account_id\n")
    assert cli.main(["mcp", "--print-config", "--book", str(book), "--profile", "saas"]) == 0
    entry = json.loads(capsys.readouterr().out)["mcpServers"]["renewal-risk"]
    assert entry["args"][:3] == ["-m", "renewal_risk.cli", "mcp"]
    assert str(book.resolve()) in entry["args"] and "--profile" in entry["args"]

    assert cli.main(["mcp", "--print-config", "--book", str(tmp_path / "nope.csv")]) != 0
    assert "no such file" in capsys.readouterr().err
