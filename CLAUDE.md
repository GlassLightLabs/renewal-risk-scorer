# Working in this repo with Claude Code

This is a renewals toolkit for customer success and RevOps teams: it scores a book of open renewals for churn and
downsell risk, explains each account, and builds forecasts, price uplift plans, expansion targets, outreach drafts,
QBRs and churn-reason reports, plus a return-to-support forecast for customers who left direct support. It runs as a
local web app (Streamlit) and as a command line tool (`renewal-risk`).

Most people who open this repo with Claude want one thing: **get the app running on their own computer and point
it at their own export, privately.** Do that first, and keep it simple.

## Set it up and start the app

1. Check for Python 3.10 or newer (`python3 --version`). If it's missing, tell the person to install it from
   https://www.python.org/downloads/ rather than installing it for them.
2. From the repo folder, start the app:
   - Mac or Linux: `./start.sh`
   - Windows: `start.bat`

   The script makes a private environment in `.venv` the first time (about a minute), installs the package with
   its `app` extra, and runs `renewal-risk app`, which serves the app at http://localhost:8501 on this computer
   only. If the person already uses uv, `uv run --extra app renewal-risk app` does the same.
3. Tell them the address, and that it opens on synthetic sample data. Their own data goes in through the sidebar
   (**Data**, then **Upload my exports**).

If `start.sh` is not executable after a download, run `bash start.sh`. If the port is busy, pass `--port 8502`.

## Working with their data

- Put their exports in `my_data/` (it's in `.gitignore`), never in `data/`, `examples/` or anywhere tracked.
- Never commit, push, paste into an issue, or send anywhere a file with their customer data.
- Before scoring, check how their columns map: `renewal-risk inspect my_data/<file>.csv --profile <profile>`.
  `renewal-risk profiles` lists the profiles (saas, ai_usage, consumption, hardware, services). If a column is
  missed, write a mapping file (see `examples/mapping.yaml`) rather than renaming their columns.
- Score from the command line with `renewal-risk score my_data/<file>.csv --profile <profile> --out my_data/out`.
  With past renewals that have outcomes, train first: `renewal-risk train my_data/<history>.csv --profile <profile>
  --out my_data/model.json`, then pass `--model my_data/model.json`.
- Read only what you need from their files. Summarize; don't print whole tables.
- A list of customers who left direct support goes to `renewal-risk lapsed my_data/<file>.csv --out my_data/lapsed`
  (columns in docs/lapsed.md). Its scoring weights are unvalidated defaults: say so when you share the odds, and
  don't present its totals as a forecast unless they have checked the weights against their own returns.
- To record plays and outcomes, keep one tracker: `renewal-risk saves my_data/save_tracker.csv --add
  <run>/scored_accounts.csv --out my_data/saves` (docs/saves.md). It holds the team's own notes, so never rebuild or
  overwrite it. When you share results, never say a play caused a renewal, and say which groups are too small to judge.

## Answering questions from Claude Desktop (MCP)

If the person wants to ask Claude about their book in plain words, set up the MCP server: `pip install -e ".[mcp]"`,
then `renewal-risk mcp --book my_data/<file>.csv --check` (add `--history`, `--notes` and the other files they have),
then `renewal-risk mcp ... --print-config` and help them paste the entry into Claude Desktop's config (docs/mcp.md).
The server only reads and makes no API calls, but its answers become part of their Claude chat: say so before they
point it at real customer data.

## Things that cost money or reach other people: ask first

- **Claude API features** (`--claude` flags, `claude-eval --live`, the "Rewrite with Claude" and "Read the notes with Claude" buttons)
  make paid API calls with the person's own key. Only use them when they ask.
- **Webhook sends** (`--notify`, the Send button on the Automations tab) post events to their Zapier Catch Hook,
  which can create CRM tasks and deals, write risk fields onto CRM accounts, add calendar entries, open tickets,
  create email drafts and post to Slack or Teams. Only send when they ask, and say how many events go out.
  Outreach events become drafts only; never set up a flow that sends them to customers.
- **Data add-ons** in live mode call their vendors' APIs (Zendesk, HubSpot, Salesforce...) with their credentials.
  Keep credentials in environment variables or `.streamlit/secrets.toml` (ignored by git), never in a file you
  write to the repo.

## Changing the numbers

The app's **Settings** tab writes `renewal-risk.settings.yaml` in the folder the app was started from; the command
line reads the same file. `renewal-risk settings list` shows every setting, its default and the current value.
docs/settings.md explains the order in which files apply. Changing a setting changes results, so tell the person
what you changed.

## Developing

```bash
pip install -e ".[app,claude,dev]"
ruff check . && ruff format --check . && mypy src && pytest
```

The app is `src/renewal_risk/app.py`; `app/streamlit_app.py` is the entry point for the hosted demo. Every tool's
rules are YAML files under `src/renewal_risk/` (for example `uplift_rules/default.yaml`), and the demo numbers in
README.md come from `renewal-risk demo`, so a change that moves them needs the README updated too.
