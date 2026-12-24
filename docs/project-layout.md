# Project layout

Where everything lives. Each tool is one module plus a YAML file of rules, so changing a number never means changing code.

```
src/renewal_risk/
  schema.py      canonical fields and header aliases
  ingest.py      load, map, clean and derive signals; data-quality report
  tables.py      reads messy CSV exports: encodings, separators, title rows, clear errors
  config.py      profile loading and validation
  profiles/      one YAML per industry profile
  scorecard.py   measures, groups, reweighting, bands, alerts
  model.py       LightGBM churn and downsell models, calibration, SHAP reasons, stacking
  pipeline.py    expected loss, urgency, tiers, watermelons, GRR forecast
  metrics.py     ROC AUC, PR AUC, Brier, lift and ARR capture
  changes.py     what changed since the last run: tier moves, new alerts, accounts in and out
  evaluate.py    time-ordered backtest and the accuracy report
  forecast.py    quarterly renewal forecast: commit, most likely, best case, GRR and NRR, rep calls
  forecast_rules/ the default forecast rules (YAML)
  playbook.py    picks and sizes a play for every account; loads and checks playbooks
  playbooks/     the built-in playbook (YAML)
  worklists.py   one worklist per CSM: accounts to act on next, with plays and next steps
  webhooks.py    events for Zapier and other webhook tools: build, write, send with retries
  zapier/        flows (YAML), JSON Schemas and sample payloads for each event
  narrate.py     Claude account briefs with rules fallback
  claude_eval.py eval harness for the Claude features: checks, free replay, live run, cost estimate
  claude_eval_data/ the fixed eval set and the fixture answers CI replays (JSON)
  qbr.py         QBR deck (HTML and Markdown) and internal prep sheet per account
  qbr_templates/ customer-facing wording, internal-only fields and prep questions (YAML)
  outreach.py    outreach copilot: email, follow-up and call per play, leak and figure checks, checked Claude rewrite
  outreach_templates/ recipients, subjects, timing and internal words for every play (YAML)
  uplift.py      price uplift planner: build-up, guards, contract caps, model check, reasoning
  uplift_rules/  the default uplift rules (YAML)
  expansion.py   expansion finder: motions, sizing, likelihood, risk gate, timing and plays
  expansion_rules/ the default expansion rules and plays (YAML)
  reasons.py     churn-reason analyzer: rules and checked Claude labels, account roll-up, dollars by cause
  reasons_rules/ the root-cause taxonomy, keyword patterns, plays and fixes (YAML)
  lapsed.py      return-to-support forecaster: odds, reinstatement quote, cost of waiting
  lapsed_rules/  the default return-to-support rules (YAML)
  saves.py       save tracker: plays run, renewal outcomes, results by tier, play and forecast call
  saves_rules/   what counts as at risk, too few to judge, and the same renewal (YAML)
  notes_synth.py synthetic cancellation notes, call notes, tickets and surveys
  provenance.py  which system each account's signals came from, so reasons can cite it
  report.py      CSV, JSON and Markdown outputs
  synth.py       synthetic history and books for every profile
  settings.py    the shared settings file the app's Settings tab writes and every command reads
  ask.py         plain questions about one scored book, as small JSON answers
  mcp_server.py  those answers as an MCP server for Claude Desktop and Claude Code
  app.py         the Streamlit app (`renewal-risk app`)
  cli.py         the renewal-risk command
  sources/       data add-ons: plug-in contract, HTTP client, CSV export helpers, registry,
                 Zendesk, Jira, ChurnZero, Pendo, and a shared CRM core for HubSpot,
                 Salesforce, Dynamics 365, Zoho CRM and Pipedrive
app/streamlit_app.py  entry point for the hosted demo
start.sh, start.bat, start.command   one-step local start (sets up .venv, runs `renewal-risk app`)
CLAUDE.md        how Claude Code sets this up and works with your data
scripts/         build_zapier_kit.py (Zapier sample events and JSON Schemas), make_readme_figures.py (README charts)
docs/images/     the README figures, light and dark
tests/           ingest, scorecard, model, pipeline, playbooks, add-ons, narratives, QBRs, outreach drafts, uplift plans, expansion plans, churn reasons, save tracker, webhook events, settings, CLI and app smoke tests
```
