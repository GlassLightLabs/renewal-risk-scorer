# Ask Claude about your book (MCP server)

`renewal-risk mcp` serves a scored book of renewals over the [Model Context Protocol](https://modelcontextprotocol.io/), so Claude Desktop, Claude Code or any other MCP client can answer plain questions about it:

- "Which renewals over $100k are at risk this quarter?"
- "Why is Oakmont Supply critical, and what's the play?"
- "What GRR and NRR should I commit for next quarter?"
- "Which accounts are ready for an expansion conversation?"
- "Draft the outreach for Stonebridge Labs and prep me for its QBR."

The server runs on your own computer and needs no Anthropic API key. It reads your files, scores them with the same code as the app and the command line, and hands Claude the answer as data. Claude then writes the reply in your chat.

On the bundled synthetic sample (as of 2026-12-01), the first question comes back as 10 renewals with $7.68M ARR and $1.66M expected loss, led by Copperline Cloudworks.

## Set it up

You need Python 3.10 or newer and the repo on your computer (see [Quick start](../README.md#quick-start)).

```bash
pip install -e ".[mcp]"
renewal-risk mcp --check                    # loads the sample book and prints what it can answer
renewal-risk mcp --print-config             # prints the entry for Claude Desktop
```

`--check` and `--print-config` take the same options as the server, so the entry you print starts the server on the book you checked:

```bash
renewal-risk mcp --book my_data/renewals.csv --history my_data/past_renewals.csv --notes my_data/notes.csv --check
renewal-risk mcp --book my_data/renewals.csv --history my_data/past_renewals.csv --notes my_data/notes.csv --print-config
```

The printed entry holds full paths to your Python and your files, because Claude Desktop starts servers from another folder. It also passes along your `renewal-risk.settings.yaml` if one is in effect.

**Claude Desktop.** Open Claude's own Settings from the menu bar (not the settings inside a chat window), go to **Developer**, and click **Edit Config**. Paste the printed `"renewal-risk"` entry inside `"mcpServers"` (add that key if the file has none), save, then quit Claude Desktop completely and start it again. The file lives at `~/Library/Application Support/Claude/claude_desktop_config.json` on a Mac and `%APPDATA%\Claude\claude_desktop_config.json` on Windows. If the tools don't appear, the server's own errors are in `mcp-server-renewal-risk.log` in Claude's log folder (`~/Library/Logs/Claude` on a Mac, `%APPDATA%\Claude\logs` on Windows).

**Claude Code.** From the repo folder, with the environment active:

```bash
claude mcp add renewal-risk -- "$(which python)" -m renewal_risk.cli mcp --book "$PWD/my_data/renewals.csv"
```

**Another client.** Any MCP client that starts a local server over stdio works: run `python -m renewal_risk.cli mcp` with the options you want.

You can also switch books mid-conversation. Ask Claude to load a file (it calls `load_book` with the path) or to go back to the sample (`use_sample_data`). A file that fails to load leaves the current book in place.

## What it exposes

Thirteen tools, all read-only: none writes a file, sends anything or calls a paid API. `load_book` and `use_sample_data` change only which book the server answers from.

| Tool | Answers |
|---|---|
| `book_overview` | Where the data came from, this week's headline, ARR and expected loss by tier, the GRR forecast, overdue renewals, watermelons and data quality |
| `list_renewals` | Most "which renewals..." questions: filter by ARR, risk tier, quarter, days to renewal, segment, owner, alert, play or watermelons; sort by priority, expected loss, ARR, churn odds or renewal date |
| `account_detail` | One account: tier and churn odds with the reasons behind them, alerts, the save play and act-by date, its price uplift and expansion readiness |
| `renewal_forecast` | GRR and NRR by quarter for the next year: commit, most likely, best case and the P10 to P90 range, with the biggest expected losses in the quarter you ask about |
| `expansion_targets` | Accounts ready to grow, by motion and expected expansion ARR |
| `price_uplift` | The recommended increase per account and what it adds |
| `churn_reasons` | Why customers leave or say they might, from account notes (needs notes) |
| `return_to_support` | Customers who left direct support: odds they come back, the reinstatement quote, the cost of waiting (needs a lapsed-customer file) |
| `save_results` | What happened to tracked renewals: results by tier, play and forecast call, against what was expected (needs a save tracker) |
| `draft_outreach` | The customer email sequence behind an account's play, as drafts |
| `qbr_prep` | The QBR deck and the internal prep sheet for one account |
| `load_book` | Switch to your own files |
| `use_sample_data` | Switch back to the synthetic sample |

Two prompts give Claude a ready-made brief: `weekly_renewal_review` (a CS or RevOps leader's weekly review) and `account_brief` (one page on one account before a call). Clients that support MCP prompts list them alongside your other prompts.

Accounts can be named by ID (`A-00558`), full name, or part of a name when only one account fits. When several fit, the error lists them so Claude can ask which you meant.

## Defaults

| Setting | Default | Change it with |
|---|---|---|
| Book | The synthetic sample: 600 accounts on the AI profile, as of today, with the five data add-ons simulated, as in `renewal-risk demo` | `--book` and friends, or `load_book` |
| Profile for your own book | Taken from `--model` when you give one, otherwise `saas` | `--profile` |
| Risk calibration | Trained on `--history` when given; a saved model with `--model`; otherwise the scorecard alone, and the answers say the odds aren't calibrated | `--history`, `--model` |
| "At risk" | The critical and high tiers, unless you ask otherwise | Ask for other tiers |
| "This quarter" | The current fiscal quarter plus overdue renewals still to close, as the forecast counts them | Ask for "next quarter", "Q1 2027" or "2027-Q1" |
| Fiscal year | Starts in January | `fiscal_year_start_month` in the settings file's `forecast` section |
| GRR window | Renewals in the next 180 days | |
| List length | 25 rows per answer, 200 at most | Ask for more |
| Churn reasons | Keyword rules, never the paid Claude classifier | |
| Outreach | Rules-based drafts, never the paid Claude rewrite, never sent | |
| Return to support | The sample has 40 lapsed accounts; the scoring weights are unvalidated defaults | `--lapsed`, `lapsed` settings |
| Save results | The sample is a synthetic year of plays and outcomes; under 20 closed renewals is marked too few to judge | `--saves`, `saves` settings |

Every other number (tiers, plays, uplift, expansion, forecast bars) comes from the same settings file the app and the command line use. See [settings.md](settings.md).

## Privacy

The server itself sends nothing anywhere: it reads your files on your computer and answers your MCP client. But whatever the tools return becomes part of your conversation with Claude, so account names, ARR, notes excerpts and drafts go to Anthropic the way anything you paste into a chat does. Use the sample, or a book you're allowed to share with your AI provider, and follow your company's rules on customer data.

## Limits

- One book at a time per server. Run a second server entry for a second book.
- The book loads on the first question (about 10 seconds for the sample, longer for a big history file); later answers come back in a second or two.
- The answers are only as good as the export. Read `book_overview`'s data-quality section before you trust a number.
- Webhooks and the paid Claude features aren't available through the server. Data add-ons work with `--sources`, as on the command line; in live mode they call your vendors' APIs with your credentials when the book loads.
