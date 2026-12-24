"""An MCP server, so Claude Desktop (or any MCP client) can answer questions about a renewal book.

Start it with ``renewal-risk mcp`` (sample data) or ``renewal-risk mcp --book my_data/open_renewals.csv``.
It speaks MCP over stdin and stdout, the way Claude Desktop and Claude Code launch local servers. Every tool
is read-only: none writes a file, sends a webhook event or calls the Claude API. The client's model asks the
questions; this server answers from the scorer, so it needs no API key.

Needs the ``mcp`` extra: ``pip install -e ".[mcp]"``.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from datetime import date
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from . import __version__
from .ask import DEFAULT_PROFILE, AskError, BookSession
from .config import list_profiles

SERVER_NAME = "renewal-risk"

INSTRUCTIONS = """\
These tools answer questions about one book of open renewals, scored by the Renewal Risk Scorer: churn and
downsell risk with reasons and save plays, a quarterly GRR and NRR forecast, price uplift, expansion targets,
churn reasons from account notes, a return-to-support forecast, outreach drafts and QBR material.

Start with book_overview when you don't know the book yet. list_renewals answers most "which renewals..."
questions: "at risk" means the critical and high tiers unless the person says otherwise, and "this quarter"
is a valid quarter value. account_detail explains one account. Every answer says which book it came from;
when it's the synthetic sample, say so. Money is in the book's currency (US dollars in the sample),
probabilities are 0 to 1, and dates are ISO days. Quote the numbers the tools return rather than estimating.
Nothing these tools return has been sent to a customer: outreach and QBR output are drafts for the account
team, and anything marked internal must not go to the customer.
"""

# Every tool reads; none writes a file or reaches anyone. load_book and use_sample_data change only which book
# this server answers from.
READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)

PROFILES = ", ".join(list_profiles())
Tier = Literal["critical", "high", "watch", "low"]
Limit = Annotated[int, Field(ge=1, le=200, description="Most rows to return (1 to 200)")]
Account = Annotated[str, Field(description="Account ID (A-00558) or name; part of a name works if only one fits")]


class _Book:
    """The session the tools read. Built on the first question, so the server starts at once."""

    def __init__(self, loader: Callable[[], BookSession]) -> None:
        self._loader = loader
        self._session: BookSession | None = None
        self._lock = threading.Lock()

    def get(self) -> BookSession:
        with self._lock:
            if self._session is None:
                self._session = self._loader()
            return self._session

    def replace(self, loader: Callable[[], BookSession]) -> BookSession:
        session = loader()  # load first: a bad file leaves the current book in place
        with self._lock:
            self._loader, self._session = loader, session
        return session


def _answer(fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """Run a question. One the book can't answer as asked (an unknown account, a bad quarter, a missing file)
    comes back as an error message the client's model can read and act on; anything else stays a crash."""
    try:
        return fn()
    except (ValueError, KeyError, FileNotFoundError) as exc:  # AskError, IngestError and friends are ValueErrors
        raise ToolError(str(exc).strip("'\"")) from exc


def build_server(loader: Callable[[], BookSession] | None = None) -> MCPServer:
    """The MCP server. ``loader`` builds the book on first use (default: the synthetic sample)."""
    book = _Book(loader or (lambda: BookSession.sample(DEFAULT_PROFILE)))
    server = MCPServer(SERVER_NAME, instructions=INSTRUCTIONS, version=__version__)

    @server.tool(annotations=READ_ONLY)
    def book_overview() -> dict[str, Any]:
        """The whole book at a glance: where the data came from, this week's headline, ARR and expected loss
        by risk tier and renewal window, the forecast GRR range, the biggest save plays, and which questions
        this book can answer. Start here."""
        return _answer(lambda: book.get().overview())

    @server.tool(annotations=READ_ONLY)
    def list_renewals(
        min_arr: Annotated[float | None, Field(description="Only renewals with at least this ARR")] = None,
        max_arr: Annotated[float | None, Field(description="Only renewals with at most this ARR")] = None,
        tiers: Annotated[
            list[Tier] | None,
            Field(description="Risk tiers to keep. 'At risk' usually means critical and high."),
        ] = None,
        quarter: Annotated[
            str | None,
            Field(
                description=(
                    "Renewal quarter: 'this quarter', 'next quarter', 'Q1 2027' or '2027-Q1' (fiscal year as set "
                    "for the forecast). This quarter also includes overdue renewals still to close."
                )
            ),
        ] = None,
        renews_within_days: Annotated[
            int | None, Field(description="Only renewals due within this many days (overdue ones included)")
        ] = None,
        segment: Annotated[str | None, Field(description="Segment contains this text, e.g. Enterprise")] = None,
        owner: Annotated[str | None, Field(description="CSM owner contains this text")] = None,
        alert: Annotated[
            str | None, Field(description="Has an alert whose id or message contains this text, e.g. 'past due'")
        ] = None,
        play: Annotated[str | None, Field(description="Save play contains this text")] = None,
        watermelons_only: Annotated[
            bool, Field(description="Only accounts that look healthy but carry high churn odds")
        ] = False,
        sort_by: Annotated[
            Literal["priority", "expected_loss", "arr", "churn", "renewal_date"],
            Field(description="priority is the scorer's ranking: expected loss weighted by how soon it renews"),
        ] = "priority",
        limit: Limit = 25,
    ) -> dict[str, Any]:
        """Find renewals by size, risk tier, quarter, timing, segment, owner, alert or play. Answers questions
        like "which renewals over $100k are at risk this quarter?". Returns the match count with total ARR
        and expected loss, then one row per renewal with its tier, churn odds, top reason and save play."""
        return _answer(
            lambda: book.get().renewals(
                min_arr=min_arr,
                max_arr=max_arr,
                tiers=tiers,
                quarter=quarter,
                renews_within_days=renews_within_days,
                segment=segment,
                owner=owner,
                alert=alert,
                play=play,
                watermelons_only=watermelons_only,
                sort_by=sort_by,
                limit=limit,
            )
        )

    @server.tool(annotations=READ_ONLY)
    def account_detail(account: Account) -> dict[str, Any]:
        """Everything about one account: risk tier and churn odds with the reasons behind them, alerts, the
        save play with its steps and talk track, the recommended price increase, any expansion opportunity,
        its forecast category and, when notes are loaded, the likely churn cause."""
        return _answer(lambda: book.get().account(account))

    @server.tool(annotations=READ_ONLY)
    def renewal_forecast(
        quarter: Annotated[
            str | None,
            Field(description="A quarter to detail ('this quarter', 'Q1 2027'), with its biggest expected losses"),
        ] = None,
    ) -> dict[str, Any]:
        """The renewal forecast by fiscal quarter for the next 365 days: commit, most likely and best case, GRR
        and NRR with a P10 to P90 range, renewals at risk, and slipped (overdue) renewals."""
        return _answer(lambda: book.get().forecast(quarter))

    @server.tool(annotations=READ_ONLY)
    def expansion_targets(
        status: Annotated[
            list[Literal["target", "care", "fix_first"]] | None,
            Field(description="target: ready; care: expand but mind the risk; fix_first: fix the renewal first"),
        ] = None,
        motion: Annotated[
            str | None, Field(description="Motion contains this text, e.g. 'seat', 'commit', 'upgrade'")
        ] = None,
        min_expected_arr: Annotated[float | None, Field(description="Only expected expansion of at least this")] = None,
        limit: Limit = 20,
    ) -> dict[str, Any]:
        """Accounts ready to expand: the motion (seats, commit, upgrade...), potential and expected ARR,
        likelihood, timing and why, gated by renewal risk so at-risk accounts aren't pitched."""
        return _answer(
            lambda: book.get().expansion(status=status, motion=motion, min_expected_arr=min_expected_arr, limit=limit)
        )

    @server.tool(annotations=READ_ONLY)
    def price_uplift(
        action: Annotated[
            list[Literal["full", "index_only", "hold", "locked"]] | None,
            Field(description="full: raise above the index; index_only; hold: flat; locked: contract locks price"),
        ] = None,
        min_arr: Annotated[float | None, Field(description="Only accounts with at least this ARR")] = None,
        sort_by: Literal["arr_added", "arr", "renewal_date"] = "arr_added",
        limit: Limit = 20,
    ) -> dict[str, Any]:
        """The recommended renewal price increase per account, with the reasoning: the price index, value
        evidence, the guards that held an increase back, and ARR added before and after churn risk."""
        return _answer(lambda: book.get().uplift(action=action, min_arr=min_arr, sort_by=sort_by, limit=limit))

    @server.tool(annotations=READ_ONLY)
    def churn_reasons(
        view: Annotated[
            Literal["both", "lost", "open"],
            Field(description="lost: renewals already lost in the last year; open: risk in open renewals"),
        ] = "both",
        cause: Annotated[
            str | None, Field(description="List the accounts whose main cause contains this, e.g. 'price'")
        ] = None,
        limit: Limit = 15,
    ) -> dict[str, Any]:
        """Why customers leave, in dollars: root causes read from account notes (keyword rules, no API call),
        split into controllable and not, with each cause's owner, the fix, and quotes from the notes."""
        return _answer(lambda: book.get().churn_reasons(view=view, cause=cause, limit=limit))

    @server.tool(annotations=READ_ONLY)
    def return_to_support(
        play: Annotated[
            list[Literal["work_now", "nurture", "watch"]] | None,
            Field(description="work_now, nurture (to the event that forces a return) or watch"),
        ] = None,
        limit: Limit = 15,
    ) -> dict[str, Any]:
        """Customers who left direct support and are likely to come back: return odds, the reinstatement
        quote (back support, upcharge), the cost of waiting, and when buying new would be cheaper. The
        scoring weights are unvalidated defaults: say so when you quote the odds."""
        return _answer(lambda: book.get().return_to_support(play=play, limit=limit))

    @server.tool(annotations=READ_ONLY)
    def save_results(
        status: Annotated[
            Literal["closed", "open", "outcome_missing"] | None,
            Field(description="Also list the tracked renewals in this state, largest ARR first"),
        ] = None,
        limit: Limit = 15,
    ) -> dict[str, Any]:
        """What happened to tracked renewals: results and dollars by risk tier, by play and by forecast call,
        against what the scorer expected. Accounts that got a play weren't chosen at random, so never say a
        play caused a renewal, and say so when a group is marked too few to judge (enough: false)."""
        return _answer(lambda: book.get().save_results(status=status, limit=limit))

    @server.tool(annotations=READ_ONLY)
    def draft_outreach(account: Account) -> dict[str, Any]:
        """Drafts the customer email sequence behind an account's save play: subject, body and send dates for
        each touch, plus an internal section for the account team. Rules-based; nothing is sent."""
        return _answer(lambda: book.get().outreach(account))

    @server.tool(annotations=READ_ONLY)
    def qbr_prep(account: Account) -> dict[str, Any]:
        """A QBR for one account: the customer-facing deck as Markdown and the internal prep sheet (risks,
        questions to ask, what to keep out of the meeting). The prep sheet must never go to the customer."""
        return _answer(lambda: book.get().qbr(account))

    @server.tool(annotations=READ_ONLY)
    def load_book(
        book_csv: Annotated[str, Field(description="Path to a CSV of open renewals on this computer")],
        profile: Annotated[
            str | None, Field(description=f"Industry profile: {PROFILES} (default saas, or the model's)")
        ] = None,
        model_json: Annotated[str | None, Field(description="model.json from `renewal-risk train`")] = None,
        history_csv: Annotated[
            str | None, Field(description="Past renewals with outcomes: trains the model and feeds churn reasons")
        ] = None,
        notes_csv: Annotated[str | None, Field(description="Account notes, for churn reasons")] = None,
        lapsed_csv: Annotated[str | None, Field(description="Customers who left direct support")] = None,
        saves_csv: Annotated[str | None, Field(description="Save tracker from `renewal-risk saves`")] = None,
        mapping_yaml: Annotated[str | None, Field(description="Column mapping, if headers aren't matched")] = None,
        as_of: Annotated[str | None, Field(description="Score as of this day (YYYY-MM-DD); default today")] = None,
    ) -> dict[str, Any]:
        """Switch to your own book: reads CSV files on this computer and scores them. Nothing is written or
        sent. The other tools then answer from this book. Returns the new book's overview."""
        day = _day(as_of)

        def loader() -> BookSession:
            return BookSession.from_files(
                book_csv,
                profile=profile,
                model=model_json,
                history=history_csv,
                notes=notes_csv,
                lapsed=lapsed_csv,
                saves=saves_csv,
                mapping=mapping_yaml,
                as_of=day,
            )

        return _answer(lambda: book.replace(loader).overview())

    @server.tool(annotations=READ_ONLY)
    def use_sample_data(
        profile: Annotated[
            str, Field(description=f"Industry profile for the synthetic book: {PROFILES}")
        ] = DEFAULT_PROFILE,
    ) -> dict[str, Any]:
        """Switch to the synthetic sample book (600 made-up renewals) for a profile. Returns its overview."""
        return _answer(lambda: book.replace(lambda: BookSession.sample(profile)).overview())

    @server.prompt()
    def weekly_renewal_review() -> str:
        """A weekly renewal review for a CS or RevOps leader."""
        return (
            "Run my weekly renewal review. Use book_overview for the headline, then list_renewals for critical and "
            "high renewals due this quarter, sorted by expected loss. For the top three, use account_detail and "
            "give the save play's next step and owner. Close with this quarter's forecast from renewal_forecast "
            "(commit, most likely GRR and NRR). Keep it to one screen, and say if the book is sample data."
        )

    @server.prompt()
    def account_brief(account: str) -> str:
        """A one-page brief on one account before a call."""
        return (
            f"Brief me on {account} before a call. Use account_detail: why it's at risk (or not), the alerts, the "
            "save play's next steps and talk track, the price increase recommendation, and any expansion "
            "opportunity. End with three questions to ask the customer. Keep anything internal out of what I'd "
            "say to the customer."
        )

    return server


def _day(text: str | None) -> date | None:
    if not text:
        return None
    try:
        return date.fromisoformat(text)
    except ValueError as exc:
        raise AskError(f"as_of must be a day like 2026-12-01, not {text!r}") from exc


def run(loader: Callable[[], BookSession] | None = None) -> None:
    """Serve over stdio until the client closes the connection."""
    build_server(loader).run("stdio")
