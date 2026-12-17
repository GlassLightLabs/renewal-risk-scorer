# Renewal Risk Scorer

[![CI](https://github.com/GlassLightLabs/renewal-risk-scorer/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/GlassLightLabs/renewal-risk-scorer/actions/workflows/ci.yml) ![Python 3.10 to 3.13](https://img.shields.io/badge/python-3.10%20to%203.13-blue) [![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE) [![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://renewal-risk-scorer.streamlit.app/)

**Find the renewals you're about to lose, know why, and know what to do this week.**

**[Try the live demo](https://renewal-risk-scorer.streamlit.app/)**, no install or sign-up, on synthetic data. (Free Streamlit apps sleep, so the first visit can take a minute to wake.)

Feed it a Salesforce or Gainsight export of open renewals. It ranks every account by dollars at risk and how soon it renews, gives each one its reasons and a play, and builds the forecast, QBR deck, outreach drafts, price increase and expansion plan from the same scored book. It runs on your own computer, so your data stays there. Built first for AI companies, with profiles for seat-based SaaS, consumption, hardware and services.

> Every number in this README comes from the bundled synthetic data. It shows the method works end to end; train on your own history before trusting the accuracy.

## Bring your own stack

CS teams rarely run one tool. The scorer reads your renewal export, then adds what your other tools know through one plug-in contract: each data add-on maps its tool's records onto the same account fields, so every score, play and forecast runs the same way whatever mix you have. Built integrations with **Zendesk**, **Jira**, **HubSpot**, **Salesforce**, **Dynamics 365 Sales**, **Zoho CRM**, **Pipedrive**, **ChurnZero** and **Pendo**. Pick yours in the app or a YAML file; every reason then says where it came from, like "Latest NPS response is a detractor (0-6) (from ChurnZero)". See [what proves each one today](#connector-status).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/architecture-dark.png">
  <img alt="How it fits together: your renewal export, past renewals, support, product and CRM add-ons and notes feed a health scorecard and calibrated churn and downsell models; the scored book drives the priority list, account briefs and QBRs, outreach drafts, price uplift, expansion, the renewal forecast and churn reasons, delivered through the Streamlit app, the CLI and webhooks." src="docs/images/architecture-light.png">
</picture>

## How a CSM uses it

1. **Load the book.** Upload a Salesforce or Gainsight renewals export. Columns map automatically.
2. **Read the top line.** The GRR forecast, the accounts with the most money at risk, and the renewals inside 90 days that need a plan now.
3. **Work the priority list.** Ranked by expected dollar loss and renewal date, each account with its reasons, an act-by date and a play.
4. **Prepare the call.** An account brief, the QBR deck with an internal prep sheet, and the customer email behind the play, drafted and never sent.
5. **Plan the renewal.** A recommended price increase, whether the account is ready to grow, and where the model's forecast call differs from the rep's.

**Why I built this:** renewal teams need more than a churn score. They need to know which contracts, in dollars, by renewal date, for what reason, and what to do this week. It pairs with [Account Intelligence Engine](https://github.com/GlassLightLabs/account-intelligence-engine), which builds an account picture month over month and checks every number with a second, independent engine. Built by [Peter Inglehart](https://www.linkedin.com/in/peter-inglehart/) at GlassLight Labs.

[Quick start](#quick-start) · [Also included](#also-included) · [Ask Claude](#ask-claude-about-your-book) · [Automations](#automations) · [Connector status](#connector-status) · [Accuracy](#accuracy-on-synthetic-data) · [How it works](#how-it-works) · [Limits](#limits)

## Quick start

**Look around:** the [live demo](https://renewal-risk-scorer.streamlit.app/) runs on synthetic data, nothing to install.

**Run it on your own computer**, so your exports never leave it. You need [Python 3.10 or newer](https://www.python.org/downloads/).

```bash
git clone https://github.com/GlassLightLabs/renewal-risk-scorer && cd renewal-risk-scorer
./start.sh            # Mac or Linux. Windows: start.bat. On a Mac you can also double-click start.command.
```

The first run sets up a private Python environment (about a minute), then the app opens at http://localhost:8501, reachable from this computer only. It starts on synthetic data; pick **Upload my exports** in the sidebar for your own. The **Settings** tab changes the numbers every tool uses, and the **Automations** tab sets up the Zapier flows. [docs/run-locally.md](docs/run-locally.md) covers what stays private, using your own data, and why there is no installer yet.

**Or let Claude set it up.** In [Claude Code](https://claude.com/claude-code), paste:

```text
Set up the renewal risk scorer from https://github.com/GlassLightLabs/renewal-risk-scorer on this computer and
start the app. Clone it into a folder called renewal-risk-scorer in my home folder, follow the repo's CLAUDE.md,
and tell me the address to open. Keep everything on this machine: don't upload my data anywhere, and don't use
any paid API.
```

[CLAUDE.md](CLAUDE.md) tells Claude how to install it, where your files go, and which steps cost money or reach other people, so it asks you first.

<details>
<summary><b>From the command line, with sample output</b></summary>

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[app,dev]"

renewal-risk demo                         # AI profile, five add-ons simulated: train, score, write demo_out/report.md
renewal-risk app                          # the same app the start script opens
```

Install takes under a minute and the demo about 10 seconds. The app and `renewal-risk demo` score the same synthetic book with the same simulated add-ons, so their numbers match. Sample output (AI profile, as of 2026-12-01):

```
                        ROC AUC   PR AUC    Brier  Lift@10%  ARR@20%
Scorecard alone           0.911    0.712   0.1043      4.70      82%
Model alone               0.923    0.762   0.0716      5.01      88%
Model + scorecard         0.925    0.769   0.0705      5.04      88%
ChurnZero: matched 565 of 600 accounts, 570 ChurnZero accounts read, ChurnZero records with no matching account: 5 (simulated demo data)
HubSpot: matched 564 of 600 accounts, 1,415 companies and deals read, HubSpot companies with no matching account: 2 (simulated demo data)
Jira: matched 369 of 600 accounts, 955 issues read, customers named in Jira with no matching account: 4 (simulated demo data)
Pendo: matched 540 of 600 accounts, 547 Pendo accounts read, Pendo records with no matching account: 7 (simulated demo data)
Zendesk: matched 579 of 600 accounts, 17,503 tickets read, organizations with no matching account: 3 (simulated demo data)

This week
  Forecast: expected GRR 87.8% on 316 renewals in the next 180 days (84.8% in a bad quarter), about $9.28M lost.
  Most at risk: Oakmont Supply ($1.03M expected loss), Copperline Cloudworks ($289k) and Stonebridge Labs ($273k).
  Needs a plan now: 110 renewals inside 90 days sit above the low tier, $36.20M ARR with $4.79M expected loss, 22 already overdue.

AI products (credits, tokens, hybrid plans): 600 accounts, $139,469,100 ARR, expected ARR loss $15,775,005
Tiers: critical 34, high 63, watch 262, low 241 | watermelons 14 | overdue 35
Watch by renewal window: inside 90 days 72, 91 to 180 days 60, after 180 days 130
GRR forecast (316 renewals): expected 87.8%, P10 84.8% to P90 90.5%

  #  Act by     Account                              ARR  Days  Churn Downsell   Exp. loss  Tier     Why
  1  now        Oakmont Supply                 1,154,800   167    88%      42%   1,033,413  critical Pilot with under 40% of usage in production; it ends without a…
  2  now        Copperline Cloudworks          1,340,700     8    13%      38%     289,494  high     Invoice 60+ days past due (from CRM export)
  3  now        Stonebridge Labs                 391,000    44    66%      44%     273,298  critical Three or more P1 tickets or escalations in the last 90 days (from…
```

**ARR@20%** is the share of churned ARR caught in the fifth of accounts with the highest expected churned ARR (churn odds × ARR). Ranked by churn probability alone, the scorecard and the model are close (66% and 64%); weighting each account by its dollars is where the model pulls ahead.

</details>

## Also included

One book of open renewals goes in. Nine tools come out, plus the flows and settings around them, all reading the same scored book, so the priority list, the forecast, the price plan and the expansion pipeline never disagree about an account. A tenth, the return-to-support forecaster, works on the customers who already left direct support.

| Tool | The question it answers | Command | App tab |
|---|---|---|---|
| **Risk scorer** | Which renewals am I about to lose, how much is at stake, and why? | `renewal-risk score` | Priority list, Account detail, Portfolio |
| **Plays and worklists** | What does each CSM do this week, in what order? | `renewal-risk score` (writes `worklists.md`) | Priority list |
| **Account briefs and QBRs** | What do I say on the next call, and what goes in the QBR deck? | `renewal-risk qbr` | Account detail |
| **Outreach copilot** | What do I write to each customer this week, and when do I follow up? | `renewal-risk outreach` | Outreach |
| **Renewal forecast** | What will we renew this quarter: commit, most likely, best case, GRR and NRR? | `renewal-risk forecast` | Forecast |
| **Price uplift planner** | What increase can each renewal carry, and what does it add? | `renewal-risk uplift` | Price uplift |
| **Expansion finder** | Who is ready to grow, by how much, and when do we propose it? | `renewal-risk expand` | Expansion |
| **Churn-reason analyzer** | Why did customers leave last year, in dollars, and what fixes it? | `renewal-risk reasons` | Churn reasons |
| **Return-to-support forecaster** | Which customers who left direct support are likely to come back, what is their reinstatement quote, and what does waiting add? | `renewal-risk lapsed` | Return to support |
| **Accuracy check** | Does it beat the health score we use today, on renewals it never saw? | `renewal-risk evaluate` | Model quality |
| **Zapier flows** | How do alerts, CRM tasks, deals and risk fields, calendar dates, email drafts and the Monday brief reach people without anyone opening the app? | `--notify`, `renewal-risk zapier` | Automations |
| **Settings** | Which numbers does each tool use, and how do I change them for my business? | `renewal-risk settings` | Settings |

Every tool runs on synthetic data with `--demo`, and on your own book with a CSV. Data comes from a CRM or CS platform export plus [nine optional add-ons](#connector-status), and results go out as CSV, JSON, Markdown, an HTML deck, or webhook events for Zapier.

<details>
<summary><b>Everything each piece does</b></summary>

- a **health scorecard** CS teams can read and tune (Gainsight-style weighted measures and groups),
- a **calibrated churn and downsell model** trained on your renewal history, with plain-English reason codes for every account,
- a **playbook**: every account gets a play with steps, an owner, a talk track for the next call and exit criteria, run harder as its risk tier rises (save, recover, monitor), plus a **plays to run** view of where the team's time needs to go,
- a **GRR forecast** with a P10 to P90 range for the quarter, plus **retention by plan size** (monthly spend bands, with the AI-native benchmark for the `ai_usage` profile) so small self-serve plans don't hide inside a blended number,
- a **renewal forecast** by quarter: commit, most likely with a P10 to P90 range, best case and at risk, each rolled up to GRR and NRR, with the renewals that move the number and, when the book has the reps' forecast category, every call the model disagrees with,
- **watermelon** flags (green on the scorecard, red underneath),
- **deal signals from the CRM**: a deep discount at signing and a contract signer who has left, each with its own alert and save play,
- optional **Claude-written account briefs** for call prep, with every figure checked against the scored data, the talk track checked for internal words and owners checked to be roles, and a rules-based fallback when no API key is set or a check fails,
- a **QBR builder**: a ready-to-present quarterly business review deck for any account (HTML to present or print, and Markdown), with only customer-friendly measures on the slides, plus an internal prep sheet with the risk, the play and the questions to ask,
- a **renewal outreach copilot**: the customer email behind every account's play, a follow-up and a call script or closing email, each dated by tier, written from the play's talk track and the QBR's customer-facing measures, checked so no internal word (churn, tier, discount) or unknown figure reaches the customer, with an internal checklist under each draft and an optional Claude rewrite under the same checks. It drafts; it never sends,
- a **price uplift planner**: a recommended increase for every renewal, built from the inflation index, the value the customer gets, a signing discount to step down and years without an increase, then held back by the risk tier, alerts, weak usage, contract caps and price locks, with the ARR it adds and the reasoning in plain words,
- an **expansion finder**: accounts ready for seat growth, a true-up, a bigger commit, more hours, more coverage or the next edition, read from seat use, usage and consumption trends, adoption and health, ranked by expected expansion dollars with the reason, the play and when to propose it. Accounts the risk scorer rates critical or high on their odds are held back as "fix first", and watch-tier accounts carry a caveat, so the pipeline never leans on an account that may not renew,
- a **churn-reason analyzer**: reads cancellation notes, call notes, tickets and survey comments, gives each a root cause from a ten-cause taxonomy, and puts dollars on each cause for last year's lost renewals and this year's open risk, with the play for each account and the program-level fix for each cause. Keyword rules run free; Claude reads the notes when you ask, and every Claude label is checked against the note it came from,
- a **return-to-support forecaster** for on-premise license and enterprise support vendors: every customer who moved to third-party support or self-support gets return odds from the events that bring customers back (a provider winding down, an upgrade, a new purchase, an end-of-life release, a mandate), a reinstatement quote built from back support, a cap, an upcharge, a fee and a waiver that you set to your own policy, the cost of waiting, and when buying new becomes cheaper than coming back. Its scoring weights are unvalidated defaults and every output says so,
- **data add-ons** that pull signals from other tools: **Zendesk** (ticket trend per seat, urgent tickets, CSAT, reopen rate, time to resolution), **Jira** (open customer bugs, how long they've been open, engineering escalations), **HubSpot**, **Salesforce**, **Dynamics 365 Sales**, **Zoho CRM** and **Pipedrive** (days since last contact, renewal deal versus current ARR, competitors, discounts), **ChurnZero** (active users, last login, NPS) and **Pendo** (active visitors, last visit, core feature adoption), configured in the app or a YAML file. Once an add-on runs, every reason says where it came from, for example "Latest NPS response is a detractor (0-6) (from ChurnZero)".

</details>

<details>
<summary><b>How a CSM uses it, step by step</b></summary>

1. **Load the book.** Export open renewals from Salesforce or Gainsight as a CSV and upload it. Columns are matched automatically. Optionally upload past renewals with outcomes so the model learns your customers, or load a `model.json` RevOps trained.
2. **Read the top line.** Three "this week" lines open the report, the app and the command output: the GRR forecast, the accounts with the most money at risk, and the renewals inside 90 days above the low tier that need a plan now. Below them: ARR, expected ARR loss, GRR forecast range, critical and high counts, watermelons.
3. **Work the priority list.** Ranked by expected loss × renewal urgency, with an **act by** date beside each rank (when work should start: now for every critical renewal, later for a watch account renewing next autumn). Filter by tier, by CSM and by renewal window (inside 90 days, 91 to 180, later), so a long watch tier becomes a list you can work.
4. **Open an account.** Top risk drivers in plain English, alerts, group scores, the play from the playbook (steps, cadence, talk track, and what done looks like), and a one-click brief for call prep.
5. **Run the one-on-ones.** Each CSM gets a worklist (`worklists.md`, or the download on the priority list): their accounts with an act-by date in the next 30 days, in priority order, each with its play, next step and what done looks like.
6. **Prepare the QBR.** Download the account's QBR deck and its internal prep sheet from the account view, or build them for a list of accounts with `renewal-risk qbr`.
7. **Send the outreach.** The Outreach tab drafts the email behind each account's play, a follow-up and the call, each with its date, plus what to keep out of writing. Review, fill in the name and send from your own mail or sequence tool.
8. **Plan the price increase.** The Price uplift tab gives each renewal a recommended increase, why, and how to put it to the customer, and checks the increases you had planned against contract caps and risk.
9. **Find the expansion.** The Expansion tab lists the accounts ready to grow, the play for each and whether to propose it now or with the renewal, plus the book's expected NRR once that expansion lands.
10. **Call the forecast.** The Forecast tab puts every open renewal in commit, best case or at risk with the reason, rolls them up by quarter as GRR and NRR with a P10 to P90 range, and shows where reps' own calls disagree with the model.
11. **Learn why customers leave.** The Churn reasons tab reads cancellation notes, call notes, tickets and surveys, names the root cause behind each loss, and puts dollars on each cause with the fix that would have saved it.
12. **Leaders and RevOps** use the Portfolio tab (plays to run across the book, what drives risk, watermelons, retention by plan size), Model quality (accuracy against the scorecard, calibration) and Data quality (what mapped, what's missing).

Data stays on the machine running the app. The outbound calls are the ones you turn on: a data add-on reads from its tool (read-only), or reads a CSV export you point it at, the optional account brief sends that one account's computed facts to Claude when `ANTHROPIC_API_KEY` is set, the churn-reason analyzer's optional Claude pass sends the notes it labels (never ARR or account names), the outreach copilot's optional Claude rewrite sends the customer-facing facts and the draft (never risk, tiers or ARR), and webhook events go only to a URL you give.

</details>

<details>
<summary><b>Why another churn tool: what AI renewals need</b></summary>

Most open-source churn projects predict whether a subscriber cancels, from event logs, as a single number. Renewal teams need something else: which contracts, in dollars, by renewal date, for what reason, and what to do about it. No public project I found models the things that decide AI renewals:

| AI renewal risk | What the scorer does |
|---|---|
| **Pilots that never reach production.** Innovation budgets fell from about 25% to 7% of enterprise LLM spend in a year ([a16z, Jun 2025](https://a16z.com/ai-enterprise-2025/)); pilots get cut when budgets consolidate. | Production share of usage, pilot and experimental-budget flags, and a `stalled_pilot` alert with a pilot-to-production play. |
| **Burn in both directions.** Under-burn means a smaller re-commit. Over-burn means overage, rate limits and bill shock, which turned into refunds and backlash in 2025 pricing changes. | Projects commit use at term end and scores it best near 100%, worse either side. `under_burn` and `bill_shock` alerts. |
| **Seat compression.** AI absorbs work, so customers cut seats while usage grows. That's a repricing conversation, not churn. | Detects seats down while usage grows, routes it to the downsell model and a seat-to-usage repricing play. |
| **Model retirement.** Usage on models retiring before renewal forces a migration inside the renewal window. | Deprecated-model exposure and active integrations as stickiness. |
| **Weak, commitment-driven retention.** Median GRR for AI-native companies was 40%, but 70% on plans over $250 a month ([ChartMogul and Kyle Poyar, Dec 2025](https://chartmogul.com/reports/saas-retention-the-ai-churn-wave/)). | Weights commitment and depth of embedding, forecasts GRR as a range, not a point, and splits it by monthly spend against the same benchmark. |

Beyond AI, three things are uncommon in public tools: the scorecard and the model are **reconciled** rather than competing (a logistic stack of both, plus watermelons where they disagree), risk is **dollarized and time-weighted** (expected ARR loss × renewal urgency), and every score comes with its **reasons and a play**.

</details>

<details>
<summary><b>Bring your own data: commands and file formats</b></summary>

```bash
renewal-risk inspect my_renewals.csv --profile saas            # how columns map, what's missing
renewal-risk train past_renewals.csv --profile saas --out model.json   # train and evaluate
renewal-risk score my_renewals.csv --model model.json --out out/ --narrate 10
# next week: what moved since this run (tier changes, new alerts, renewals that joined or left)
renewal-risk score next_week.csv --model model.json --out out_next/ --previous out/scored_accounts.csv
```

`score` writes `scored_accounts.csv` (with a column for each number a data add-on supplied, like open bugs or days since the last meeting), `summary.json`, `report.md` and `worklists.md` (one list per CSM for weekly one-on-ones: their accounts to act on in the next 30 days, each with its play, next step and definition of done). Without a model it scores from the scorecard alone and says so. `examples/` has Salesforce- and Gainsight-shaped exports and a column mapping file:

```bash
renewal-risk inspect examples/salesforce_report.csv --mapping examples/mapping.yaml
```

The minimum is an account ID, ARR and a renewal date. Every other signal is optional: missing measures are reweighted, and each account gets a confidence level so thin data is visible. For training, history needs an outcome column (renewed, contracted or churned; common CRM values like "Closed Lost" are recognized).

To tune a profile, copy its YAML from `src/renewal_risk/profiles/`, edit breakpoints, weights or alerts, and pass `--config my_profile.yaml`. To change the plays, write a YAML file with just the plays you want to change and pass `--playbook my_playbook.yaml`; `renewal-risk playbook` checks that every alert has a play. See [docs/playbooks.md](docs/playbooks.md).

</details>

<details>
<summary><b>QBRs</b></summary>

```bash
renewal-risk qbr --demo                                     # sample QBRs on synthetic data, into qbr_out/
renewal-risk qbr my_renewals.csv --model model.json --account A-00338 --top 5 --history quarterly.csv
```

Each account gets `qbr.html` (a slide-style deck to present or print to PDF), `qbr.md` (the same deck to paste into slides) and `prep.md` (internal only). The deck covers where things stand, the last four quarters, what's working, where there's more value, a support review, next quarter's success plan with owners and dates, and the renewal timeline. It only ever shows customer-facing measures in customer words: churn odds, tiers, alerts, late invoices and competitor evaluations stay in the prep sheet, with the play, the questions to ask and what to handle off the slides. From the demo, for Halcyon Freight:

```
## Where we see more value
- Usage trend: -35% vs the prior 90 days. Usage has dipped this quarter. Let's find out what changed and what would bring it back.
- Usage on retiring models: 45%. Part of your usage runs on models that are being retired. We'll plan the move with you so nothing breaks.

## Next quarter's success plan
| Goal                                                         | Owner    | By           |
| Review the usage dip together and agree a plan to restore it | Together | Jan 31, 2027 |
| Complete the migration off retiring models                   | Us       | Jan 31, 2027 |
| Mid-quarter check-in on this plan                            | Together | Jan 15, 2027 |
```

and in its prep sheet: "Your main contact changed in the last 90 days. Confirm who attends and who signs before you send the invite." See [docs/qbr.md](docs/qbr.md) for the history file format and how to change the wording.

</details>

<details>
<summary><b>Outreach copilot</b></summary>

```bash
renewal-risk outreach --demo                                        # 20 sample sequences on synthetic data, into outreach_out/
renewal-risk outreach my_renewals.csv --model model.json --top 25   # the top 25 accounts by priority
```

Every account's play becomes a three-touch sequence: a first email, a follow-up on the same thread, then a call script for critical and high accounts or a closing email for the rest, each dated by tier (a critical account asks to meet this week and is followed up two days later). The message is the play's talk track, the recipient comes from the play (the economic buyer, the technical lead, accounts payable), and the one thing that's working comes from the account's QBR measures. Each draft is checked for internal words and for any figure the customer-facing data doesn't hold, and the rules drafts pass on every account in all five profiles. From the ai_usage demo (synthetic data):

> **To:** Pilot owner · **Subject:** Turning the pilot into results your team keeps
>
> Hi [first name],
>
> The pilot has shown what's possible, and I want to make sure it turns into results your team keeps. Can we agree on what success looks like and pick one workflow to put into production this month?
>
> One thing worth building on: your usage runs on current models.
>
> If it's easier to talk it through, I'm happy to find 30 minutes this week.

Under each draft, a checklist the customer never sees: the late invoice and the planned price increase to keep out of writing, what to attach, questions for the call and what done looks like. `--claude` has Claude rewrite each first email under the same checks, and keeps the rules draft if a check fails. Nothing is sent. See [docs/outreach.md](docs/outreach.md).

</details>

<details>
<summary><b>Renewal forecast</b></summary>

```bash
renewal-risk forecast --demo                                # sample forecast on synthetic data, into forecast_out/
renewal-risk forecast my_renewals.csv --model model.json    # your book; add --fiscal-year-start 2 for a February year
renewal-risk forecast --demo --with-expansion               # add the expansion finder's pipeline to most likely and NRR
```

Every open renewal is called commit, best case or at risk from its churn and downsell odds, tier and alerts, with the reason. Each quarter gets a commit number, a most likely number with the uplift planner's increases and a P10 to P90 range, and a best case, each as GRR and NRR. From the saas demo:

```
Next 365 days: 600 renewals, $99.51M up for renewal.
Commit $62.94M (63.2% of the ARR up for renewal). Most likely GRR 89.6%, P10 87.2% to P90 91.9%; NRR 92.7% with price increases.
Best case GRR 97.9%, NRR 101.2%. At risk: 67 renewals, $4.47M ARR, $2.08M expected loss.
Rep calls: 110 renewals ($24.10M) called higher than the model, 6 of them commit the model has at risk.
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/forecast-dark.png">
  <img alt="Renewal forecast by quarter for the synthetic SaaS book: commit, most likely with its P10 to P90 range, and best case for each quarter from Q4 2026 to Q4 2027." src="docs/images/forecast-light.png">
</picture>

The commit bar is strict by default and commit counts each renewal net of its expected downsell, so commit reads as a floor. With `--with-expansion` (on by default in the app), the expansion finder's pipeline joins most likely and NRR: 95.5% in the same demo. [docs/forecast.md](docs/forecast.md) explains every rule, the defaults most teams change, and the expansion inputs.

</details>

<details>
<summary><b>Price uplift planner</b></summary>

```bash
renewal-risk uplift --demo                                  # sample plan on synthetic data, into uplift_out/
renewal-risk uplift my_renewals.csv --model model.json      # your book; add --uplift-config my_rules.yaml to change rules
```

Every renewal gets a recommended increase built in three steps. **Build up:** the headline CPI-U (3.7% over the 12 months ended September 2026, the latest BLS figure, with a 3% floor), up to 3 points for visible value (health, seat use, adoption, usage growth, NPS), a step-down of a signing discount deeper than 30%, and a partial catch-up after 18+ months without an increase. **Guard:** critical and high tiers hold flat (a high tier given only for an account's size gets the index), watch accounts and weak usage get the index only, and alerts such as a competitor in the deal or a late invoice hold the price. **Limit:** the contract's renewal cap (fixed, CPI, lesser of CPI or X%, CPI plus X), a price lock, a 7% ceiling and, for profiles whose model reads the uplift, a check that the increase still adds expected ARR after the churn it causes. It also checks the increases you had already planned. From the saas demo, shortened:

```
$3.30M ARR added if every recommendation lands ($3.20M after churn risk), on $99.51M ARR across 600 renewals.
Raise: 198 accounts. Index only: 272. Held flat: 109, plus 21 locked by contract. Average increase where raised: 4.0%.
Planned increases: 146 break a contract cap; 185 are above what the account's risk supports.

Ironleaf Manufacturing: Raise 7.0% (+$64k ARR). Built from: Index base 3.7%; Value premium 3.0% (health score 97,
seat utilization 90%, feature adoption 80%, latest NPS response 10/10); Catch-up 1.9% (last increase 26 months
before this renewal). Trimmed to the 7% ceiling. Within the contract cap of 7%.

Halcyon Freight: Hold flat. Usage has collapsed. Also: risk tier high only for its size; the champion left.
  Check: The planned 12% breaks the contract cap of 5%.
  Check: The planned 12% increase is itself one of this account's top risk drivers.
```

Every default is a setting, and [docs/uplift.md](docs/uplift.md) cites the published practice behind each one (Simon-Kucher, Tropic, Zylo, Vertice, Cledara and others, 2025 to 2026), says which numbers are benchmarks and which are design choices, and flags where the evidence is thin.

</details>

<details>
<summary><b>Expansion finder</b></summary>

```bash
renewal-risk expand --demo                                  # sample plan on synthetic data, into expansion_out/
renewal-risk expand my_renewals.csv --model model.json      # your book; add --expansion-config my_rules.yaml to change rules
```

Every account is checked for five motions: **seat growth or a true-up** (seats nearly full or growing toward it; seats already in use past the licensed count are a true-up, priced apart from headroom), a **bigger commit** (projected use of a prepaid commit above 110% by term end), **more hours** (a services retainer pacing ahead of plan), **more coverage** (part of the fleet or estate not under contract) and an **edition upgrade or new use case** (deep adoption with good health, or the equivalent for each profile). Each motion is sized in dollars and given a likelihood from health, an executive sponsor, NPS, growth and how close the renewal is. Then the risk gate: critical and high tiers (a high tier given only for an account's size is judged on its odds instead), churn odds of 25% or more, or alerts such as a competitor in the deal or a late invoice make an account **fix first**, with no expected dollars counted; watch-tier accounts and alerts such as a departed champion stay in with a caveat and a lower likelihood. From the saas demo, shortened:

```
$2.86M expected expansion ($5.72M potential) across 120 accounts.
Targets 97, expand with care 23, fix first 6 ($330k potential held back).
Expected GRR 89.6%; with expected expansion, NRR 92.5% (before price increases).

Stonebridge Health (low risk): Seat expansion: 2,205 of 2,567 seats in use (86%), active users +25% vs 90 days ago.
Sized at 676 seats at $533 a seat, so 85% of seats are in use after 1 more quarter at the current growth:
$361k potential, 76% likely (health score 91, executive sponsor, renewal in 44 days).
  Play: Seat expansion ahead of the renewal (AE, sourced by the CSM). Quote it with the renewal on Jan 14, 2027.
```

Every default is a setting. [docs/expansion.md](docs/expansion.md) explains each motion, the likelihoods and the risk gate, and marks which numbers are judgment to tune to your own win rates.

</details>

<details>
<summary><b>Churn-reason analyzer</b></summary>

```bash
renewal-risk reasons --demo                                                  # sample on synthetic notes, into reasons_out/
renewal-risk reasons book.csv --notes notes.csv --history past_renewals.csv  # your notes, losses and open book
renewal-risk reasons book.csv --notes notes.csv --history past_renewals.csv --classifier claude   # Claude reads them
```

Every note gets a root cause from ten (value not realized, failed onboarding, product gap, reliability, support, lost champion, competitor, price or budget, customer business change, billing), each tagged controllable, uncontrollable or involuntary. Notes roll up to accounts, weighted by source (a cancellation note counts more than a ticket) and age, and the scorer's alerts back them up or fill in when the notes are silent. Price is treated as a symptom when a value cause shows up for the same account, since "too expensive" usually means the value wasn't proven. Lost renewals also go into an expected/avoidable two-by-two, judged by the scorecard rating before each renewal. From the ai_usage demo:

```
Last 12 months: $34.00M ARR lost across 404 churned or contracted renewals. Top root cause: value not realized, $7.11M (21%).
83% of lost ARR was controllable. The scorecard rated 98 of these renewals critical or high, $16.63M (49% of lost ARR), a median 96 days before renewal.
Unflagged losses: $14.38M of controllable lost ARR came from 261 accounts the scorecard didn't rate critical or high; 183 of them, $12.06M, were on watch.
Open renewals: $14.16M expected loss across 359 accounts above the low tier. Biggest cause: value not realized, $2.99M (21%).
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/churn-reasons-dark.png">
  <img alt="Lost ARR by root cause for the synthetic AI-products book: value not realized $7.1M, price or budget $6.0M, lost champion $4.9M, and eight smaller causes; 83% controllable." src="docs/images/churn-reasons-light.png">
</picture>

Claude only labels notes: it never sees ARR and never computes a number. A Claude label is kept only if its cause is in the taxonomy and its evidence is copied word for word from the note; anything else falls back to the keyword rules. On the synthetic notes the rules find the intended cause on 66% of notes that state one and name a wrong cause on 1%, and recover the planted root cause for 84% of accounts. [docs/churn-reasons.md](docs/churn-reasons.md) cites where the taxonomy comes from, marks which parts are design choices, and gives the cost of a Claude run.

</details>

<details>
<summary><b>Return-to-support forecaster</b></summary>

```bash
renewal-risk lapsed --demo                                  # 40 synthetic lapsed accounts, into lapsed_out/
renewal-risk lapsed my_lapsed.csv                           # your list of customers off direct support
```

For vendors of on-premise licenses and enterprise support subscriptions. Customers who leave direct support for a third-party provider or self-support keep their licenses, and some come back, usually because something forces it: the provider winds down, an upgrade needs vendor releases, a new purchase needs the old licenses back on support, an auditor asks for vendor-supported software. Each lapsed account gets **return odds** from those events, a **play** (work now, nurture to the event, watch), a **reinstatement quote** (back support for the lapsed months, an optional cap, an upcharge, a flat fee, a waiver, and the year ahead, all settings so one shape fits your policy), the **cost of waiting**, and the point where **buying new** becomes cheaper than coming back. From the demo, shortened:

```
$20.15M expected return revenue across 40 lapsed accounts ($54.52M in quotes, forward year included, if every one came back).
Work now: 12. Nurture to the event: 11. Watch: 17.
Waiting 3 months adds $1.43M to the work-now quotes.
16 accounts would pay less to buy new licenses than to come back.
Scoring weights are unvalidated defaults: a ranking to start from, not a fitted probability. Check them against your own history of returns before you forecast with them.
```

No public data says how often lapsed customers return, so the weights are a starting point, not a fitted model; every output carries that label. [docs/lapsed.md](docs/lapsed.md) explains the signals, the quote, the policy shapes it covers and how to check the weights against your own returns.

</details>

<details>
<summary><b>Data add-ons: setup and what each one adds</b></summary>

A CRM export rarely carries good support, engineering or product data. Add-ons fetch it from the source and merge it into the book before scoring. In the app, open **Data add-ons** in the sidebar, tick a tool, fill in its settings and press **Test connection**. The demo, in the app and from `renewal-risk demo`, runs simulated versions of five of them (Zendesk, Jira, HubSpot, ChurnZero, Pendo), so you can see them without any account (`--no-add-ons` turns them off). The other CRM add-ons have a simulated mode too. On the command line:

```bash
renewal-risk sources test --sources examples/sources.yaml
renewal-risk score my_renewals.csv --model model.json --sources examples/sources.yaml
# Jira, HubSpot, ChurnZero and Pendo from CSV exports, no tokens (synthetic sample files included):
renewal-risk inspect examples/salesforce_report.csv --mapping examples/mapping.yaml \
  --as-of 2026-12-01 --sources examples/sources.exports.yaml
# Salesforce, Dynamics 365, Zoho CRM and Pipedrive from CSV exports (pick the one your team uses):
renewal-risk inspect examples/salesforce_report.csv --mapping examples/mapping.yaml \
  --as-of 2026-12-01 --sources examples/sources.crm.yaml
```

| Add-on | Reads | Adds per account |
|---|---|---|
| Zendesk | API | Ticket trend per seat, urgent tickets, CSAT, reopen rate, time to resolution |
| Jira | Issue export or API | Open customer bugs, their median age, engineering escalations (with two new alerts) |
| HubSpot | Companies and deals export, or API | Days since last contact, renewal deal versus ARR, competitor in play, discount |
| Salesforce | Accounts and opportunities reports, or REST API | The same four CRM signals, with Last Activity for last contact |
| Dynamics 365 Sales | Accounts, opportunities and activities views, or Dataverse Web API | The same four, with completed activities for last contact |
| Zoho CRM | Accounts and deals export, or REST API | The same four, with an optional last-contacted field of your own |
| Pipedrive | Organizations and deals export, or API v2 | The same four, with a Renewals pipeline counted as renewals |
| ChurnZero | Account export | Active users and trend, last login, NPS, sentiment, sponsor and champion flags |
| Pendo | Account report export | Active visitors and trend, last visit, core feature adoption, NPS polls |

The Zendesk add-on doesn't just copy ticket counts. It scores volume per 100 seats, compares each account with its own previous quarter, raises **support strain** when reopens or fix times climb, and raises **support gone quiet** when a formerly active account stops filing tickets while its usage falls. It honors Zendesk's rate limits, explains bad credentials in one line, and never prints a token. The export-based add-ons match rows to accounts by ID first, then by company name, and never guess between two records with the same name. Other tools plug in the same way, as separate pip-installable packages. See [docs/add-ons.md](docs/add-ons.md) to set one up or write your own.

</details>

<details>
<summary><b>Industry profiles</b></summary>

| Profile | For | Weighted toward |
|---|---|---|
| `ai_usage` (default) | AI APIs, copilots, agents, AI-native apps on credits, tokens or hybrid plans | Burn pacing both ways, pilot to production, embedding depth, seat compression, model retirement |
| `saas` | Per-seat subscriptions | Seat activation, active-user trend, adoption breadth, engagement (Gainsight DEAR) |
| `consumption` | Cloud, data platforms, compute and data-center capacity | Commit pacing and run rate, consumption trend, workload breadth |
| `hardware` | Devices and infrastructure with support contracts | Installed-base coverage, end-of-service-life exposure, failure rates, telemetry |
| `services` | Professional and managed services | Hours pacing, SLA attainment, milestones, delivery-lead stability |

</details>

## Ask Claude about your book

The same scored book can answer questions in Claude Desktop or Claude Code through an MCP server, with no API key: "Which renewals over $100k are at risk this quarter?", "Why is Oakmont Supply critical?", "What GRR should I commit for next quarter?". On the synthetic sample (as of 2026-12-01) the first comes back as 10 renewals with $7.68M ARR and $1.66M expected loss.

```bash
pip install -e ".[mcp]"
renewal-risk mcp --check            # loads the sample book and says what it can answer
renewal-risk mcp --print-config     # the entry to paste into Claude Desktop (add --book my_data/renewals.csv for yours)
```

In Claude Desktop, open Settings from the menu bar, then **Developer**, then **Edit Config**. Paste the printed entry inside `"mcpServers"`, save, and restart Claude. Twelve read-only tools cover the priority list, account detail, forecast, expansion, uplift, churn reasons, return to support, outreach drafts and QBR prep. Answers become part of your Claude chat, so use a book you're allowed to share with your AI provider. [docs/mcp.md](docs/mcp.md) lists the tools, the defaults and the Claude Code setup.

## Automations

Every tool can hand its results to Zapier, so alerts, CRM updates, calendar dates and email drafts reach people without anyone opening the app. A run posts flat JSON events to one Zapier **Catch Hook**; each Zap filters on `event_type` and sends the event on to the app your team already works in.

```mermaid
flowchart LR
    subgraph run["Your machine or a scheduled job"]
    direction TB
        c_score["renewal-risk score"]
        c_uplift["renewal-risk uplift"]
        c_outreach["renewal-risk outreach"]
        c_expand["renewal-risk expand"]
        c_forecast["renewal-risk forecast"]
        c_reasons["renewal-risk reasons"]
        c_lapsed["renewal-risk lapsed"]
    end
    subgraph zap["Zapier"]
    direction TB
        hook["Catch Hook<br/>one URL, all events"] --> filt{"Filter or Paths<br/>on event_type"}
    end
    c_score -->|"risk.summary<br/>risk.escalated<br/>risk.improved<br/>renewal.needs_plan<br/>renewal.milestone<br/>worklist.digest<br/>account.scored"| hook
    c_uplift -->|"uplift.ready"| hook
    c_outreach -->|"outreach.draft"| hook
    c_expand -->|"expansion.ready"| hook
    c_forecast -->|"forecast.summary"| hook
    c_reasons -->|"reasons.summary"| hook
    c_lapsed -->|"winback.ready"| hook
    filt --> d_chat["Slack or Microsoft Teams<br/>channel posts and DMs"]
    filt --> d_crm["Your CRM<br/>tasks, deals, risk fields"]
    filt --> d_mail["Gmail or Outlook<br/>emails and drafts"]
    filt --> d_ticket["Jira or Asana<br/>escalation tickets"]
    filt --> d_sheet["Google Sheets<br/>tracker and logs"]
    filt --> d_cal["Google Calendar or Outlook<br/>renewal dates"]
```

Fourteen flows come ready to build, each with the steps for Salesforce, HubSpot, Dynamics 365, Zoho CRM and Pipedrive where a CRM is involved:

| Flow | Event | What happens |
|---|---|---|
| Risk escalation alert | `risk.escalated` | Channel post, CRM task for the owner, email to the CSM |
| Executive escalation ticket | `risk.escalated` | Jira or Asana ticket for big accounts that went critical |
| Save recorded | `risk.improved` | Channel post crediting the CSM, new tier on the CRM account, save logged to a sheet |
| Renewal needs a plan | `renewal.needs_plan` | CRM task due on the act-by date |
| Renewal milestones | `renewal.milestone` | Renewal date on the calendar; a CRM task at 120, 90, 60 and 30 days out |
| Risk fields on the CRM account | `account.scored` | Tier, churn odds, expected loss, top reason, play and act-by date written onto the account |
| Renewal tracker in Google Sheets | `account.scored` | One row per account, kept current |
| Price increase notice | `uplift.ready` | CRM task due on the notice date, with the number and how to position it |
| Outreach drafts | `outreach.draft` | A draft in the CSM's Gmail or Outlook, never sent; the internal brief goes to the CSM separately |
| Expansion target to a CRM deal | `expansion.ready` | Find or create the expansion deal |
| Win-back deals | `winback.ready` | CRM deal priced at the reinstatement quote for lapsed support customers worth calling now |
| Monday renewal brief | `risk.summary`, `forecast.summary` | The week and the forecast in one channel post |
| Churn reasons digest | `reasons.summary` | Top causes in dollars, each with an owner and a fix |
| Weekly worklist per CSM | `worklist.digest` | Each CSM's accounts for the next 30 days, by email |

Each flow is also a diagram. The risk escalation alert (dotted line: optional step):

```mermaid
flowchart LR
    cmd["renewal-risk score"] -->|"risk.escalated"| hook
    hook["Webhooks by Zapier<br/>Catch Hook"]
    s1{"Filter by Zapier"}
    hook --> s1
    s2["Slack<br/>Send Channel Message<br/>or Microsoft Teams"]
    s1 --> s2
    s3["Your CRM<br/>task"]
    s2 --> s3
    s4["Gmail<br/>Send Email<br/>or Microsoft Outlook"]
    s3 -.-> s4
```

```bash
renewal-risk demo --events                       # demo_out/events.jsonl: what a run would send, nothing sent
renewal-risk zapier flows                        # the fourteen flows
renewal-risk zapier diagram --flow crm-writeback # any flow as a diagram (no --flow: the overview above)
renewal-risk zapier guide --flow risk-escalation --crm HubSpot
renewal-risk zapier check demo_out/events.jsonl  # every event against the shipped schemas
export RENEWAL_RISK_WEBHOOK_URL='https://hooks.zapier.com/hooks/catch/...'   # your Catch Hook, kept out of files
renewal-risk zapier send-sample --event renewal.needs_plan                    # teach the Zap the fields
renewal-risk score book.csv --model model.json --previous last/scored_accounts.csv --notify
```

Events carry ready-made text (`message`, `crm_task_*`, `crm_deal_*`, `calendar_event_*`, `email_*`), so a Zap maps fields straight into Slack, Teams, email, a calendar, a sheet or the CRM with no Formatter or code steps. A stable `event_id` lets a Zap skip repeats, sample events are marked `test` so a Filter keeps them out of the CRM, the URL is never printed, and a run sends at most 100 events, retrying Zapier's rate limits with backoff. `account.scored` is off unless named, since it sends one event per changed account. Outreach only ever lands as drafts: the flow has no send step.

In the app, the **Automations** tab shows each flow with your CRM's steps, how many events this run would send, the first event as Zapier will see it, and downloadable setup guides. [docs/zapier.md](docs/zapier.md) walks through every event and flow, the CRM fields each one writes, the weekly schedule, and what comes from Zapier's docs versus what is a setting. Webhooks by Zapier needs a paid Zapier plan; the events work with any webhook tool (Make, n8n, Power Automate).

## Connector status

What proves each add-on today. None has been run against a live account yet: the API modes are tested against hand-written responses that follow each vendor's documented format (paging, rate limits, bad credentials, token kept out of URLs), and the export modes against the synthetic sample files in `examples/`. Every add-on also has a simulated demo mode that runs its real parsing code on generated data.

| Add-on | Reads | Proven by | Live account |
|---|---|---|---|
| Zendesk | API | Tests with hand-written API responses | Not yet |
| Jira | CSV export or API | Synthetic sample export, tests with hand-written API responses | Not yet |
| HubSpot | CSV exports or API | Synthetic sample exports, tests with hand-written API responses | Not yet |
| Salesforce | CSV reports or REST API | Synthetic sample exports, tests with hand-written API responses | Not yet |
| Dynamics 365 Sales | CSV views or Dataverse Web API | Synthetic sample exports, tests with hand-written API responses | Not yet |
| Zoho CRM | CSV exports or REST API | Synthetic sample exports, tests with hand-written API responses | Not yet |
| Pipedrive | CSV exports or API v2 | Synthetic sample exports, tests with hand-written API responses | Not yet |
| ChurnZero | CSV export | Synthetic sample export | Not yet |
| Pendo | CSV export | Synthetic sample export | Not yet |

## Accuracy on synthetic data

On synthetic history the stacked model reaches ROC AUC 0.925 on the AI profile and improves calibration (Brier score) on every profile. The generator draws outcomes from the same kinds of signals the model reads, so expect noticeably lower accuracy on a real book, and judge it the way the backtest does: against the health score you use today, on renewals it never saw.

<details>
<summary><b>Results by profile, the backtest and planted test accounts</b></summary>

Five-fold out-of-fold evaluation on 4,000 synthetic past renewals per profile.

| Profile | ROC AUC: scorecard / model / stacked | Brier: scorecard / stacked |
|---|---|---|
| AI products | 0.911 / 0.923 / **0.925** | 0.104 / **0.071** |
| Seat-based SaaS | 0.878 / 0.896 / **0.896** | 0.066 / **0.058** |
| Consumption and compute | 0.891 / 0.904 / **0.904** | 0.064 / **0.057** |
| Hardware and support | 0.900 / 0.934 / **0.933** | 0.063 / **0.048** |
| Professional services | 0.864 / 0.873 / **0.876** | 0.074 / **0.064** |

The model adds the most where interactions matter (hardware fleets, AI burn) and the least where the scorecard already captures the story. The stack keeps the scorecard's transparency and the model's calibration: Brier score, which measures whether a 30% probability really means 30%, improves on every profile.

**Why these numbers are high, and what to expect on yours.** The synthetic generator draws each outcome from the same kinds of signals the model reads, plus noise and random shocks. Real books also churn for reasons no export records, such as a reorganization, a new CFO or a budget freeze, so expect noticeably lower accuracy on your own history. Judge it the way the backtest below does: against the health score you use today, on renewals the model never saw.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/accuracy-dark.png">
  <img alt="Held-out backtest on synthetic AI-products history: working the top 20% of accounts in the scorer's dollar order catches 92% of churned ARR against 86% for the scorecard alone, and predicted churn odds match actual churn in each fifth of accounts." src="docs/images/accuracy-light.png">
</picture>

**Backtest.** Cross-validation can flatter a model, so `renewal-risk evaluate` also trains on the earlier 75% of renewals and scores the later 25% it never saw, the way it would be used. It reports ranking against the scorecard alone, calibration, churn by health band, whether flagged watermelons really churned more than other green accounts, and whether actual GRR landed inside the forecast range. The full synthetic report, including where it falls short (one profile's GRR landed outside its range, and no profile flags enough watermelons to judge them on a 1,000-renewal test set), is in [docs/evaluation.md](docs/evaluation.md). Run it on your own history:

```bash
renewal-risk evaluate past_renewals.csv --profile saas --out evaluation.md
```

Every synthetic book also carries five planted accounts that tests check are surfaced for the right reason. In the AI profile: a stalled pilot (critical, pilot-to-production play), an over-burner with 14 rate-limit hits (bill-shock alert), seat compression from 230 to 155 seats (repricing alert), a green account whose champion left as usage fell 35% on soon-retired models (alerts floor it to watch even though the model rates churn low), and a healthy control.

</details>

## How it works

```
CSV export ──> ingest ──> scorecard ──┐
 (any headers)  map, clean,  measures,  │──> stack ──> expected ARR loss ──> priority, tier, play
                derive       groups,    │     (logistic)  × renewal urgency
                             alerts     │
past renewals ──> LightGBM churn + ─────┘                └──> GRR forecast (Monte Carlo)
                  downsell, calibrated,                  └──> Claude brief (or rules)
                  TreeSHAP reasons
```

Full detail, design choices and sources are in [docs/methodology.md](docs/methodology.md).

<details>
<summary><b>Project layout</b></summary>

```
src/renewal_risk/
  schema.py      canonical fields and header aliases
  ingest.py      load, map, clean and derive signals; data-quality report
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
  notes_synth.py synthetic cancellation notes, call notes, tickets and surveys
  provenance.py  which system each account's signals came from, so reasons can cite it
  report.py      CSV, JSON and Markdown outputs
  synth.py       synthetic history and books for every profile
  settings.py    the shared settings file the app's Settings tab writes and every command reads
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
tests/           ingest, scorecard, model, pipeline, playbooks, add-ons, narratives, QBRs, outreach drafts, uplift plans, expansion plans, churn reasons, webhook events, settings, CLI and app smoke tests
```

</details>

## Host the demo

A live copy runs at [renewal-risk-scorer.streamlit.app](https://renewal-risk-scorer.streamlit.app/). Free Streamlit apps sleep when nobody has opened them for a while, so the first visit may need a click to wake it and a minute to train the demo model.

To host your own, the app runs on [Streamlit Community Cloud](https://streamlit.io/cloud) with no secrets: it opens on synthetic data with all five data add-ons simulated. Sign in there with GitHub, choose **Create app**, pick this repository, branch `main` and main file `app/streamlit_app.py`, and set Python 3.12 under Advanced settings. `app/requirements.txt` and `packages.txt` cover the dependencies.

## Development

```bash
pip install -e ".[app,claude,dev,mcp]"
ruff check . && ruff format --check . && mypy src && pytest
```

The README figures are drawn from the synthetic demos and the backtest, so every number on them traces to a command. Rebuild them with `pip install -e ".[figures]"` and `python scripts/make_readme_figures.py`.

CI runs lint, type checks, tests and the end-to-end demo for every profile on Python 3.10, 3.12 and 3.13. A separate workflow, started by hand, runs the paid Claude eval with a repository secret ([docs/claude-eval.md](docs/claude-eval.md)).

## Limits

- Synthetic accuracy is not a benchmark. Real labels are noisier; expect lower numbers and retrain on your outcomes.
- Breakpoints and weights are informed defaults, not published standards. Tune them.
- The GRR forecast treats accounts as independent, so it understates correlated shocks.
- The model ranks risk. It doesn't prove a play works; track play outcomes for that.
- The uplift rules are documented judgment, not a published standard: no source sets per-account increases by risk. Set them to your pricing policy.
- The expansion likelihoods, sizing and risk gate are judgment too. Check them against your own expansion win rates before you forecast with them.
- The churn-reason taxonomy and keyword patterns are a design choice, tuned on synthetic notes that are cleaner than real ones. Expect the rules to leave more of your notes unclear.
- No paid Claude run has been made for this repo, so it claims no accuracy for the Claude brief, labels or email rewrite. `renewal-risk claude-eval` scores them: free on saved answers, or live with your own API key for about $1.10 a run on Claude Opus 5.5 ($3.40 at most). See [docs/claude-eval.md](docs/claude-eval.md).
- The Zapier events are checked against Zapier's documented webhook behavior and the shipped schemas, not against a live Zap. Check the Zap's history after the first real run.
- The data add-ons are tested against hand-written responses in each vendor's documented format and against synthetic exports, not against live accounts. See [Connector status](#connector-status).
- Add-ons only read. Nothing writes back to a CRM except through Zapier flows you build yourself, such as the CRM writeback flow, which writes to custom fields you create first.

## About

I also build [renewals dashboards](https://www.upwork.com/services/product/2115172707765207465), [renewal playbooks](https://www.upwork.com/services/product/2115171681721008553) and [AI account summaries](https://www.upwork.com/services/product/2115173762599004801) for renewal teams.

## License

MIT
