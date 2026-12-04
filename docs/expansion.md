# Expansion signal finder

The risk scorer answers "who might we lose". Net retention has a second half: who is ready to buy more. The expansion finder reads the same book, finds every account showing an expansion signal, sizes what it could add, weighs how likely it is, checks it against the renewal risk, and hands the account team a ranked list with the reason and the play for each one.

```bash
renewal-risk expand --demo                                        # sample on synthetic data, into expansion_out/
renewal-risk expand my_book.csv --model model.json                # your book; the model sets the risk gate
renewal-risk expand my_book.csv --model model.json --expansion-config my_rules.yaml
```

In the app, open the **Expansion** tab.

It writes three files:

| File | What's in it |
|---|---|
| `expansion_plan.csv` | One row per account with a signal: status (target, expand with care, fix first), motion, potential ARR, likelihood, expected ARR, when it lands, the play and its owner, caveats, and the reasoning |
| `expansion_plan.md` | The pipeline summary, expansion by motion, when it lands, by CSM, the top targets with their reasoning and play, and the fix-first list |
| `expansion_summary.json` | The summary numbers, for a dashboard or a forecast |

## How an opportunity is found

Every account goes through the same three steps. Every number below is a setting in [`expansion_rules/default.yaml`](../src/renewal_risk/expansion_rules/default.yaml).

### 1. Motions: what could the account buy, and how much

Each motion reads its own signals and sizes the ARR it could add. A motion whose fields aren't in your book never fires, so a seat-based book never shows a commit motion.

| Motion | Opens when | Sized as |
|---|---|---|
| **Seat true-up** | More seats in use than licensed | The seats already in use beyond the licensed count, at the account's current price per seat |
| **Seat expansion** | 90%+ of seats in use, or 80%+ with active users up 10%+ over 90 days, or past the entitlement | Enough seats that 85% are in use after one more quarter of the current active-user growth, less any true-up |
| **Commit expansion** | Usage-based or consumption contract on pace to use 110%+ of the commit by term end | A new commit at 90% of the projected annual run rate (with one more quarter of consumption growth), minus today's commit. Because the new commit sits below the run rate, a flat account needs to run at about 115% of its commit before the step clears the 3% floor below |
| **Larger hours block** | Services retainer burning hours at 115%+ of plan | A block at 90% of the current pace for a full term, minus today's ARR |
| **Coverage attach** | Hardware fleet under 85% covered by a support contract | Half of the uncovered units, at the account's current price per covered unit |
| **Edition upgrade or new use case** | Deep adoption: feature adoption 75%+ with health 70+, or 85%+ of AI usage in production with 4+ integrations, or 6+ workloads with consumption growing, or SLAs and milestones on time | 20% of current ARR |

A true-up and the headroom on top of it are kept apart on purpose. Seats already in use are a near-certain close (the customer is using them today); headroom for next quarter's users is a decision the customer still has to fund, so it carries the seat expansion's lower likelihood. An account at exactly 100% has nothing to true up, only headroom.

Price per seat on a mixed contract (seats plus a usage commit) is worked out on the seat revenue only, so seats aren't priced as if they carried the commit.

Some signals strengthen a motion without opening one: licensed seats up 10%+ in a year, rate-limit or spend-cap hits, reserved capacity 90%+ used, consumption or active users growing. They show in the reasoning and nudge the likelihood up.

Opportunities under $1,000 or under 3% of the account's ARR are dropped as noise, and the total across motions on one account is capped at 100% of its current ARR.

### 2. Likelihood: how likely is it to close

Each motion starts from a base rate, then moves with what the account shows.

| Motion | Base | Why this order |
|---|---:|---|
| Seat true-up | 75% | The usage already exists; the customer is paying for less than it uses |
| Commit expansion | 65% | The overage is coming either way; a bigger commit at a better rate is usually the cheaper outcome for the customer |
| Larger hours block | 60% | Same logic as the commit, with more discretion on the customer's side |
| Seat expansion | 55% | Growth is visible, but the customer still has to decide to fund the next seats |
| Coverage attach | 35% | The units exist, but the customer has chosen to run them uncovered so far |
| Edition upgrade or new use case | 30% | New scope: a new budget, often a new buyer |

| Modifier | Effect |
|---|---|
| Health score 80+ / 65-79 / 50-64 / under 50 | x1.15 / x1.0 / x0.8 / x0.5 |
| Executive sponsor on record | x1.1 |
| Latest NPS response 9 or 10 | x1.1 |
| A strengthening signal fired | x1.1 |
| Renewal inside 180 days | x1.1: the paper is open and the budget conversation is already happening |

Likelihood is capped at 85%. **Expected expansion = potential x likelihood.** Targets are ranked by it.

### 3. Risk gate: is it safe to propose

An expansion pitch to an account that is about to leave is worse than no pitch: it tells the customer you aren't listening, and it puts dollars in the pipeline that won't come. So the scorer's risk decides the status:

- **Fix first.** The scorer rates the account critical or high on its odds, its churn odds are 25%+ (which catches risky accounts whose renewal is too far out to be tiered high), or it carries a blocking alert: a competitor in the deal, an invoice 60+ days late, collapsed usage, a stalled pilot, or an experimental budget. The account is listed with its signals and what to fix, and **its dollars stay out of the expected pipeline**. When a high tier comes from an expected downsell rather than churn odds, the caveat says to protect the renewal's size first.
- **High for its size only.** The scorer lifts the book's biggest dollar exposures to high so someone works them, whatever their odds. That says how much is at stake, not that the customer may leave, and those are often the best expansion accounts. So such an account is gated on its own odds and alerts like any other, and at worst goes to expand with care (x0.75) with a caveat to secure the renewal terms first. Set `fix_first.size_lift: true` to hold every high-tier account back instead.
- **Expand with care.** Watch tier (x0.75), a watermelon (x0.7), downsell odds 35%+ (x0.7), or a caution alert such as a champion or signer who left, a detractor NPS, P1 incidents, open escalations, missed SLAs, no meeting in 90+ days, or a customer already hitting spend caps (x0.7 to x0.85 each). The account stays on the list with a lower likelihood and the caveat the rep needs to see.
- **Target.** Everything else.

The tests hold this line: no account the scorer rates critical or high ever appears as a target.

## When it lands, and the play

Each opportunity gets a timing: inside 180 days of the renewal, quote it with the renewal (one paper process, one budget conversation); further out, a mid-term add-on co-termed to the renewal date. A seat true-up further out than 180 days is quoted now, because the seats are already in use; inside 180 days it rides with the renewal. The summary rolls expected expansion up by when it lands (now, or the renewal quarter), by motion and by CSM.

Each motion has a play with an owner and three steps, in `plays` in the rules file. Expansion is usually run by the AE and sourced by the CSM; the owners say so.

## Net retention

The summary puts the two halves together: expected GRR on the book (from the scorer's churn and downsell odds) and, with the expected expansion from targets and expand-with-care accounts, expected NRR. Expansion only lands on an account that renews, so each account's expected expansion is weighted by its odds of renewing, the same way the renewal forecast weights it. Price increases aren't in this NRR. Both are probability-weighted values for the whole book, not a forecast for one quarter. Fix-first potential is reported separately and not counted.

To see expansion and price increases together, by quarter, run `renewal-risk forecast --with-expansion`, or pass `expansion_plan.csv` to the forecast with `--expansion`. In the app, the Forecast tab counts the Expansion tab's pipeline by default. See [forecast.md](forecast.md#expansion).

For scale: SaaS Capital's 2025 survey of private B2B SaaS companies put median NRR at 102% for companies with annual contract values of $25,000 to $50,000 ([SaaS Capital, September 18, 2025](https://www.saas-capital.com/research/saas-retention-benchmarks-for-private-b2b-companies/)). High Alpha reports expansion as 23% of revenue at $1M to $5M ARR, 34% at $5M to $20M and 40% at $20M to $50M ([High Alpha, February 2026](https://www.highalpha.com/blog/how-expansion-revenue-drives-sustainable-saas-growth); the page doesn't name the survey behind those figures).

## Which numbers are judgment

Most of the defaults here are design choices, not benchmarks. No published source gives close rates by expansion motion, and the right sizing depends on your price list and your motion. Set these first:

- **Base likelihoods.** The order (existing usage closes more often than new scope) is well grounded; the exact rates aren't. If you track expansion opportunities in your CRM, replace them with your own win rates by motion.
- **Upgrade size (20% of ARR).** The book has no price list. Set it to the real step between your editions, or the typical size of an add-on module.
- **Target utilization (85%) and re-commit share (90%).** How much headroom to sell and how much of the run rate a customer will commit to. Lower the re-commit share if your customers prefer to stay on pay-as-you-go.
- **Coverage capture (50%).** How much of an uncovered fleet a coverage push realistically adds.
- **The risk gate.** Critical and high tiers (other than a high tier given only for size) and 25%+ churn odds are fix-first. Loosen it only with care: the point is to keep risky accounts out of the expansion pipeline.

To change any of them, write a YAML file with just those keys and pass it with `--expansion-config`.

## Data

The finder reads fields the scorer already maps: licensed seats, active users and their trend, licensed seats a year ago, feature adoption, the commit, consumption and its trend, rate-limit hits, reserved capacity, production share of usage, integrations and workloads, contracted and used hours, SLA attainment and milestones, and installed and covered units. Any data add-on that fills these (ChurnZero or Pendo for usage, say) feeds the finder too. Everything in the demo is synthetic.
