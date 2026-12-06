# Churn-reason analyzer

The risk scorer says who might leave and which signals point that way. The question a CS leader gets asked every quarter is a different one: **why do we lose customers, and what would fix it?** The answer is usually sitting in text nobody has time to read: cancellation notes, call notes, support tickets, survey comments. The churn-reason analyzer reads that text, gives every note a root cause, rolls the causes up to accounts, and puts dollars on each cause, with the play for each account and the program-level fix for each cause.

```bash
renewal-risk reasons --demo                                                  # sample on synthetic notes, into reasons_out/
renewal-risk reasons --notes notes.csv --history past_renewals.csv           # why last year's losses happened
renewal-risk reasons book.csv --notes notes.csv --model model.json           # why open renewals are at risk
renewal-risk reasons book.csv --notes notes.csv --history past_renewals.csv --classifier claude   # Claude reads the notes
```

In the app, open the **Churn reasons** tab. On your own data it asks for the notes file there.

It writes four files:

| File | What's in it |
|---|---|
| `churn_reasons.md` | The headline, the root causes of lost ARR, the expected/avoidable quadrant, the fix for the top causes with quotes, the causes of open risk, the plays to run and the top accounts |
| `reason_accounts.csv` | One row per account: root cause, contributing causes, how it was decided (notes, scorer alerts or both), confidence, the evidence quote, the play and its owner |
| `note_labels.csv` | Every note with its cause, secondary cause, evidence quote, confidence and who labeled it |
| `reasons_summary.json` | The summary numbers, for a dashboard or a board deck |

## What it found on the sample

On the bundled synthetic data (`renewal-risk reasons --demo --as-of 2026-12-01`, AI usage profile, 1,514 notes):

- **Last 12 months:** $34.00M ARR lost across 404 churned or contracted renewals. The top root cause was value not realized, $7.11M (21%).
- **83% of lost ARR was controllable.** The scorecard rated 98 of the lost renewals critical or high, $16.63M (49% of lost ARR), a median 96 days before renewal.
- **Unflagged losses:** $14.38M of controllable lost ARR came from 261 accounts the scorecard didn't rate critical or high. 183 of them, $12.06M, were on watch, so most of this is the scorecard seeing trouble and rating it a tier too low, not missing it entirely.
- **Open renewals:** $14.16M expected loss across 359 accounts above the low tier. The biggest cause is value not realized, $2.99M (21%).

These are synthetic numbers that show the method end to end. They are not a benchmark.

## Your notes file

One row per note. Column names are matched loosely, so a CRM or help-desk export usually works as it is.

| Column | Also read as | Notes |
|---|---|---|
| `account_id` | Account ID, Account, Customer ID | Must match the IDs in your book or history |
| `text` | Note, Notes, Body, Comment, Description, Message, Reason | The note itself |
| `date` | Created, Created Date, Created At, Timestamp | Older notes count less |
| `source` | Type, Channel, Kind | Mapped to cancellation, call, survey, email, ticket or other ("Zendesk" is a ticket, "Exit interview" a cancellation, "NPS" a survey) |
| `note_id` | ID, Ticket ID | Made up when missing or repeated |

A cancellation reason picklist works too: put the picklist value and any free-text comment in `text`. The analyzer reads the words, so "Budget" alone is labeled price or budget, and a comment that says why is labeled by the why.

## How it works

### 1. Label every note

Each note gets one root cause from the taxonomy, an optional secondary cause, a confidence, and the words in the note that support the label.

Two labelers can do this:

- **Keyword rules** (default, free, no API key). Each cause has a list of patterns in [`reasons_rules/default.yaml`](../src/renewal_risk/reasons_rules/default.yaml). The cause with the most matches wins; a match within a few words after "no", "not" or "never" doesn't count. The evidence is the sentence that matched.
- **Claude** (`--classifier claude`, or the toggle in the app when `ANTHROPIC_API_KEY` is set). Claude reads the notes in batches of 40 and returns a label per note in a fixed JSON schema. It is told to find the root, not the last link in the chain, and to quote the note word for word.

Claude only labels notes. It never sees ARR, renewal dates or tiers, and never computes a number. Every dollar in the output comes from the scored data. Each Claude label is checked before it's used:

| Check | If it fails |
|---|---|
| The note ID is one that was sent in that batch | Dropped; the note keeps its rules label |
| The note wasn't already labeled in that batch | Second label dropped |
| The cause is in the taxonomy (or "unclear") | Dropped; rules label used |
| The evidence is copied from the note (case, spacing and curly quotes aside, at least 4 characters) | Dropped; rules label used |
| The call fails, times out or the model declines | The whole batch uses the rules labels |

The report says how many Claude labels were kept, why the others were dropped, and how often Claude agreed with the rules.

### 2. Roll notes up to accounts

An account's notes don't always agree, so each note gets a weight:

- **By source.** A cancellation note or exit interview is the customer's own stated reason, so it counts 3x a support ticket. Calls count 2x, surveys and emails 1.5x.
- **By age.** A note 90 days older than the account's latest note counts half.
- **Secondary causes** count half their note's weight.

The cause with the highest total is the root cause. Any other cause with at least a quarter of that total is listed as contributing.

**Price is treated as a symptom.** When price or budget comes out on top but a value cause (value not realized, onboarding, product gap, product quality or support) also shows up for the account, the value cause becomes the root and price is listed as contributing. This follows a common view in CS that "too expensive" usually means the value wasn't proven, not that the price was wrong. It's a design choice you can switch off by removing the `symptoms` block.

**The scorer's alerts back the notes up.** Each cause lists the alerts that point to it (champion left points to lost champion; usage decline to value not realized). When an alert agrees with the notes, the account is marked "notes and signals" and the confidence goes up. When an account has no notes that name a cause, its alerts give the cause, marked "signals only" with low confidence. When neither has anything, the account is "no reason found".

### 3. Put dollars on each cause

Two views, both from data the tool already has:

- **Lost renewals.** Churned and contracted renewals from your history in the last 365 days (`--lookback-days` to change it). A churned account counts its full ARR; a contracted one counts the ARR it shrank by.
- **Open renewals at risk.** Accounts above the low tier in the scored book, at their expected ARR loss from the risk scorer.

Each account counts once, under its root cause, so the causes add up to the total.

**Expected or not, avoidable or not.** Lost renewals also go into a two-by-two. Expected means the scorecard rated the account critical or high on the signal snapshot taken before the renewal; avoidable means a controllable cause. The scorecard is used here, not the trained model, because the model was trained on these same outcomes and would call almost every loss expected. "Unexpected and avoidable" is the box worth studying: customers the team could have kept that the scorecard didn't rate critical or high.

**Lead time.** For the losses the scorecard did flag, the report gives the median and shortest days between the snapshot and the renewal, and for the unflagged ones, how many were on watch. Your history has one snapshot per renewal, so lead time is how far ahead the flag was already up at that snapshot, not the first day it could have gone up. On the synthetic history every snapshot is 60 to 120 days out, so the lead time there is bounded by that range.

### 4. The play and the fix

Each account gets a play. When one of the cause's alerts fired, the play comes from your playbook for that alert, so it matches what the risk scorer recommends. Otherwise it's the cause's own play from the taxonomy. Each cause also carries a fix: the program-level change a CS leader would take to the next QBR or planning cycle, and who owns it (Engineering for reliability, Finance for billing, and so on).

## Where the taxonomy comes from

The ten causes are:

| Cause | Group | Fix owner |
|---|---|---|
| Value not realized | Controllable | CS leader |
| Failed implementation or onboarding | Controllable | Onboarding and professional services |
| Missing capability or poor fit | Controllable | Product, with Sales for fit |
| Reliability, bugs and performance | Controllable | Engineering |
| Poor support or service experience | Controllable | Support and CS |
| Lost champion or sponsor | Controllable | CSM |
| Switched to a competitor or built in-house | Controllable | Product marketing and Sales |
| Price or budget | Controllable | Pricing and Sales leadership |
| Customer business change | Uncontrollable | CS leader (to track, not to fix) |
| Billing or payment failure | Involuntary | Finance and billing operations |

What's drawn from published practice, and what's a choice made here:

| Part | Basis |
|---|---|
| Splitting causes into ones you can influence and ones you can't | Common practice: Dave Kellogg's "cause of death" post (2019) and the PostHog customer success handbook both sort churn this way |
| Voluntary vs involuntary churn (failed payments as their own group) | Common practice: Gainsight's churn guide |
| Expected/unexpected by avoidable/unavoidable | Lincoln Murphy (2018) and ClientSuccess's "quadrant of churn" |
| Price as a symptom, not usually a root cause | A widely held CS view, argued by Jay Nathan on the ChurnZero blog (2020) |
| Not trusting the CRM's churn reason picklist alone | Widely reported: the picklist records the last link in the chain, entered by whoever closed the deal |
| The ten causes themselves | **Design choice.** A merge of the common picklists. No published standard fixes the list |
| Source weights, the 90-day half-life, the 25% contributing cut-off | **Design choice** |
| Which alerts back which cause | **Design choice**, matched to the alerts in the built-in profiles |
| The keyword patterns | **Design choice**, tuned on the synthetic notes |
| Expected = scorecard critical or high | **Design choice** |

To change any of it, copy the parts you want into your own YAML and pass `--reasons-config`. Your file is layered on the built-in one, so a cause you don't mention stays as it is, and a cause set to `null` is dropped:

```yaml
causes:
  competitor: null              # drop it
  price_budget:
    label: Commercial terms     # rename it, keep its patterns
symptoms: {}                    # never treat price as a symptom
expected_tiers: [critical]      # only critical counts as expected
```

## How good is it

On the synthetic notes, each note was written to express a known cause, and about a third are written subtly ("Their exec asked what they got for the money last year and the team came up empty") so a keyword list won't catch them. Against that:

- The keyword rules found the intended cause on **66%** of the notes that state one and named a **different** cause on **1%**. The rest were left unclear. The rules rarely say something wrong; they miss.
- At the account level, the rules recovered the planted root cause for **84%** of accounts with notes (86% weighted by dollars), because the scorer's alerts and an account's other notes fill gaps.

The misses are exactly the notes where Claude should help: a note that leads with "it came down to cost" and then explains, without keywords, that nobody used the product. Claude's accuracy on these notes **has not been measured yet**: no paid run has been made on this repo. Run `--classifier claude` on the demo and the report prints how often Claude's kept labels agree with the rules, and the synthetic data check shows its accuracy against the planted causes.

**Cost.** The demo's 1,514 notes take about 38 Claude calls. At Claude Opus 5.5 prices ($4 input, $20 output per million tokens) that's an estimate of a few dollars for the run, mostly output; it hasn't been measured. Set `RENEWAL_RISK_CLAUDE_MODEL` or `--claude-model` to use a different model.

## Limits

- **Synthetic notes are cleaner than real ones.** Real notes are shorter, messier and often empty. Expect the rules to leave more notes unclear on your data; that's where `--classifier claude` earns its cost.
- **One root cause per account.** Real losses often have two. The contributing causes column lists the others, but the dollars go to the root.
- **Notes are only as good as who writes them.** A CSM who logs "budget" for every loss will make price look bigger than it is. The symptom rule helps; it doesn't fix the habit.
- **English only.** The keyword rules are English. Claude reads other languages, but the evidence check still needs the quote to appear in the note.
- **Expected vs unexpected uses the scorecard at the snapshot.** If your history has no signal snapshot before each renewal, that split isn't meaningful.
