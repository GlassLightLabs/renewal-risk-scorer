# Measuring the Claude features

Three features can ask Claude for help, each only when you turn it on and set `ANTHROPIC_API_KEY`:

| Feature | What Claude writes | What the tool already checks before it keeps Claude's answer |
|---|---|---|
| Account brief (`demo`, `score`, the app) | headline, why at risk, save plan, talk track | every figure is in the account's data, the talk track has no internal word (churn, tier, score...), and every owner is a role; a refusal or broken answer falls back to the rules brief too |
| Churn-reason labels (`reasons --classifier claude`) | a root cause and a quote from each note | the cause is in the taxonomy and the quote is copied word for word from the note |
| Outreach rewrite (`outreach --claude`) | the first renewal email | no internal word, no figure outside the customer-facing facts, no invoice, payment or pricing change the draft didn't raise, greeting and sign-off kept, 170 words or fewer |

When a check fails, the tool keeps its rules version, so a bad answer never reaches a CSM or a customer. What the checks above don't tell you is how often Claude gets it right, and what kind of miss it makes when it doesn't. `renewal-risk claude-eval` measures that.

No live run has been made for this repository yet, so no accuracy figure for Claude is claimed anywhere in it.

## What it runs

A fixed eval set in `src/renewal_risk/claude_eval_data/cases.json`, built from the synthetic sample book (no real customers):

- **20 account briefs:** one critical, high, watch and low account from each of the five industry profiles.
- **120 notes** for the churn-reason labels: 24 per profile, spread across the ten causes and notes that give no reason, each with the cause the note generator planted.
- **15 outreach emails:** three accounts per profile.

That is 38 Claude requests a run: 20 briefs, 3 batches of 40 notes, 15 emails. The harness sends them through the tool's own functions, so the requests are exactly the ones a user's run sends, and it scores Claude's raw answer before the tool's own check decides whether to keep it.

## The checks

**Account brief**

- Answered with JSON in the expected shape (a refusal, a cut-off answer or broken JSON fails)
- Every number is in the account's data
- The headline names the account
- Owners are roles (CSM, Account Executive...), not people
- The save plan has steps, each with a when
- The save plan builds on the playbook's play (at least one step shares two or more words with a play action)
- The talk track has no internal word: churn, at risk, tier, health score, probability, score, risk model and the rest of the outreach list
- The talk track is short: 2 to 4 sentences (the prompt asks for 2 or 3; one extra is allowed)
- No em dashes
- A low-risk account gets a light plan: 3 steps or fewer

**Churn-reason labels**, per note

- The batch answered with JSON in the expected shape
- The note got a label
- The cause is in the taxonomy
- The evidence is copied word for word from the note
- The cause matches the one the generator planted

The report also gives the share of notes whose final label, after the tool's check, matches the planted cause, next to the same figure for the free keyword rules alone.

**Outreach rewrite**

- Answered with JSON in the expected shape
- No internal word (the `internal_terms` list in the outreach templates)
- Every number is in the customer-facing facts
- Keeps the greeting and sign-off
- 170 words or fewer
- Keeps the ask (the meeting length the rules draft asks for)
- No invoices, payments, billing, pricing changes, competitors, past due, overdue, forecasts or price increases, unless the rules draft or its facts already raise it (the collections play asks about an open invoice)
- No em dashes and no exclamation marks

Every feature also reports how many answers the tool itself kept.

## Running it

**Free replay (the default, and what CI runs):**

```bash
renewal-risk claude-eval
```

With no recording given, it replays `claude_eval_data/fixtures.json`: the rules output with 23 mistakes planted on purpose (an invented figure, an em dash, "churn" in a talk track, a person as owner, a refusal, paraphrased evidence, a cause outside the taxonomy, a dropped sign-off, a padded email and so on). The report carries a banner saying these are fixtures, not Claude. The tests check that every planted mistake is caught by its check and that nothing else fails, so a check that stops working fails CI.

**What a live run would cost, without calling anything:**

```bash
renewal-risk claude-eval --estimate
renewal-risk claude-eval --estimate --claude-model claude-sonnet-5-5
```

The estimate sizes the 38 real requests offline (about 3 characters a token) and prices them from the list in `claude_eval.py`, taken from [Claude's pricing page](https://platform.claude.com/docs/en/about-claude/pricing) on 2026-12-08. Input is priced as if nothing were cached. Typical output is an assumption per feature (1,200 tokens a brief, 4,000 a note batch, 600 an email, thinking included); the ceiling assumes every request uses its whole `max_tokens`. For a model that isn't listed, or when prices change, pass `--price-in` and `--price-out` in dollars per million tokens.

On 2026-12-08 that came to:

| Model | Typical | Ceiling |
|---|---|---|
| Claude Opus 5.5 (the default) | about $1.11 | $3.37 |
| Claude Sonnet 5.5 | about $0.56 | $1.69 |
| Claude Haiku 5.5 | about $0.03 | $0.09 |

**Live run (paid):**

```bash
export ANTHROPIC_API_KEY=...        # your key, in your own terminal
renewal-risk claude-eval --live
```

It runs only with both `--live` and a key in the environment. It prints the estimate first and stops without sending anything when the ceiling is above `--max-cost` (default $5). It writes to `claude_eval_out/`:

- `report.md` and `report.json`: pass rates per check and feature, the misses, and what the run cost from the token counts the API reported
- `recording.json`: every response, so the same run can be scored again for free with `renewal-risk claude-eval --recording claude_eval_out/recording.json`

`--claude-model` picks the model (default: `RENEWAL_RISK_CLAUDE_MODEL` or the built-in one); `--features brief,outreach` runs a subset.

**From GitHub instead of your computer:** add the key as a repository secret named `ANTHROPIC_API_KEY` (Settings, Secrets and variables, Actions), then run the **Claude eval (live, paid)** workflow from the Actions tab. It runs only when someone with write access starts it, never on a push or pull request, and uploads the report and recording as an artifact.

A recording from a live run can be committed and replayed in CI in place of the fixtures. It stays valid until a prompt or the eval set changes; after that the report counts the old answers as stale rather than scoring them.

## What these checks can't tell you

- The checks are mechanical. They catch invented numbers, leaked internal words, dropped greetings and broken format, not whether a brief's advice is good or an email reads well. Read a sample of the answers in the recording yourself.
- A figure can be in the data and still be used wrongly, the right number in the wrong sentence. The figure check only proves it came from the facts.
- Cause accuracy is measured against causes planted in synthetic notes, which are cleaner than real ones. Treat it as a ceiling, not a forecast for your own notes.
- The cases are synthetic accounts: real books have messier names, missing fields and longer notes.
- One run is one sample. Claude's answers vary from run to run, so a small difference between two runs means little.
- Source attribution in the brief ("NPS of 6, from ChurnZero") isn't checked, because the cases carry no add-on sources.

## Rebuilding the eval set

Rebuild only when the tool's inputs change shape, since a rebuild makes earlier recordings stale:

```bash
renewal-risk claude-eval --rebuild src/renewal_risk/claude_eval_data
```
