# Renewal forecast

On the forecast call, a CRO doesn't want the list of risky accounts. They want to know three things: what we will renew this quarter, what the team commits to, and where the upside is. The renewal forecast answers from the same scores as the risk list, so the list and the number always agree. For every quarter it gives a commit number, a most likely number with a P10 to P90 range, a best case and the at-risk renewals. It rolls each one up to GRR and NRR, and it lists the few renewals that move the number.

```bash
renewal-risk forecast --demo                                    # sample forecast on synthetic data, into forecast_out/
renewal-risk forecast my_renewals.csv --model model.json        # your book, scored by your trained model
renewal-risk forecast my_renewals.csv --model model.json --with-expansion           # adds the expansion finder's pipeline
renewal-risk forecast my_renewals.csv --model model.json --fiscal-year-start 2 --expansion expansion.csv
renewal-risk forecast my_renewals.csv --model model.json --forecast-config my_rules.yaml --no-uplift
```

In the app, open the **Forecast** tab. The fiscal year, the commit and at-risk bars and what commit counts are in the **Settings** tab ([settings.md](settings.md)).

It writes four files:

| File | What's in it |
|---|---|
| `forecast.md` | The headline, the quarter-by-quarter table in dollars and as GRR and NRR, what moves the number in each quarter, rep calls against the model, and the rules used |
| `forecast_quarters.csv` | One row per quarter plus a total: renewals, ARR up for renewal, each category's count and ARR, commit, most likely with its P10 and P90, best case, expected loss, increases, expansion, and every line as GRR and NRR |
| `forecast_accounts.csv` | One row per open renewal in the window: quarter, category and the reason for it, churn and downsell odds, commit, most likely and best-case amounts, expected loss, the recommended increase, the rep's call and how it compares |
| `forecast_summary.json` | The summary numbers, for a dashboard or a board deck |

From the saas demo (600 synthetic renewals, as of December 1, 2026):

```
Next 365 days: 600 renewals, $99.51M up for renewal.
Commit $62.94M (63.2% of the ARR up for renewal). Most likely GRR 89.6%, P10 87.2% to P90 91.9%; NRR 92.7% with price increases.
Best case GRR 97.9%, NRR 101.2%. At risk: 67 renewals, $4.47M ARR, $2.08M expected loss.
Rep calls: 110 renewals ($24.10M) called higher than the model, 6 of them commit the model has at risk.
```

With `--with-expansion`, the expansion finder's pipeline joins most likely and best case. GRR doesn't move; NRR does:

```
Commit $62.94M (63.2% of the ARR up for renewal). Most likely GRR 89.6%, P10 87.2% to P90 91.9%; NRR 95.5% with price increases and expansion.
Best case GRR 97.9%, NRR 104.1%. At risk: 67 renewals, $4.47M ARR, $2.08M expected loss.
```

## The three lines

| Line | What it counts | What it's for |
|---|---|---|
| **Commit** | The ARR of commit renewals, at today's price, less each one's expected downsell (downsell odds × typical depth) | The number the team signs up to. If nothing else renews, this does. |
| **Most likely** | Every renewal, weighted by its odds: ARR × (1 − churn odds) × (1 − downsell odds × typical downsell depth). Adds the uplift planner's recommended increase and any expansion, weighted the same way | The number to plan on. A simulation of 5,000 quarters gives its P10 to P90 range. |
| **Best case** | Every commit and best-case renewal in full, with the recommended increase and any expansion at its likelihood. At-risk renewals count at their most likely value | The upside if the deals the team is working on close. Best case is never below most likely. |

**At risk** is the renewals the model expects to lose real money on, with their expected loss. The typical downsell depth is the one the model learned from your history (25% when there's no model).

### GRR and NRR

Each line is also shown as a rate over the ARR up for renewal in that quarter:

- **GRR** is renewed ARR without increases or expansion, over the ARR up for renewal.
- **NRR** adds increases and expansion.
- The **commit floor GRR** counts commit renewals only.

These rates use renewals in the quarter as the base. Company GRR and NRR use every customer in the base. Over a full year in which every contract renews once, the two match. Within a quarter they don't, so call these "renewal GRR" when you present them.

The P10 to P90 range treats renewals as independent. A downturn or a pricing change that hits many accounts at once would make the real range wider. The backtest in [evaluation.md](evaluation.md) shows how the scorer's GRR ranges have held up on synthetic history.

## How a renewal gets its category

At risk is checked first, then commit. Everything else is best case. Each renewal's reason is written out in `forecast_accounts.csv`, for example "Not commit: churn odds 14% are above the 10% commit line; a high-severity alert is open (Customer is evaluating a competitor)".

| Category | Default rule | Setting |
|---|---|---|
| **At risk** | Churn odds of 25% or more, or the critical risk tier | `categories.at_risk.min_churn_probability`, `tiers` |
| **Commit** | All of these: churn odds 10% or less, downsell odds 35% or less, the low or watch tier, no high-severity alert open, not past its renewal date | `categories.commit.*` |
| **Best case** | Everything else | |

The scorer lifts the book's biggest dollar exposures to the high tier so someone works them, whatever their odds. The tier test ignores that lift: such a renewal is judged on its churn and downsell odds and its alerts like any other, so the largest healthy renewals can be commit (its reason says "high tier for its size, not its odds"). Set `categories.commit.size_lift_blocks: true` to keep every high-tier renewal out of commit.

A high-severity alert, such as a competitor evaluation, a champion who left or three P1s, keeps a renewal out of commit. On its own, it doesn't make the renewal at risk, because the churn odds already weigh the alert. Set `categories.at_risk.high_severity_alert: true` to call every renewal with such an alert at risk.

## Quarters and timing

- **Fiscal year:** starts in January by default, so quarters are calendar quarters (Q1 2027). Pass `--fiscal-year-start 2` or set `fiscal_year_start_month`. With any other start month, quarters are named for the fiscal year they end in: with February, February 2027 to January 2028 is FY2028.
- **Window:** the next 365 days (`horizon_days`). The first and last quarters are partial and say so. Renewals further out are counted on their own.
- **Overdue renewals** that are still open count in the current quarter as slipped renewals, and they can't be commit until they close.

## Defaults you may want to change

All of these are judgment calls, not published standards. Set them to how your team calls its forecast.

1. **The commit bar is strict.** 10% churn odds, no high-severity alert, and the low or watch tier. That makes commit a floor. In the saas demo it covers 63% of the ARR up for renewal, and the model still expects 2.3% of it to slip to churn. In the ai_usage demo, high-severity alerts (bill shock, under-burn, a stalled pilot) hold commit to 37%. A team that commits more aggressively would raise `max_churn_probability` to 0.15 or let high alerts into commit.
2. **High alerts go to best case, not at risk** (see above).
3. **The at-risk line is 25% churn odds.**
4. **Commit leaves out price increases.** Most teams commit the renewal and treat the increase as upside. Set `amounts.commit_includes_uplift: true` if yours commits both.
5. **Overdue renewals can't be commit** (`categories.commit.overdue`).
6. **The fiscal year starts in January.**
7. **Expansion counts in most likely only when it comes with odds** (see below).
8. **A high tier given only for size doesn't block commit** (`categories.commit.size_lift_blocks`).
9. **Commit is net of expected downsell.** A commit renewal can still renew smaller, so each one counts at its ARR less its downsell odds times the typical downsell depth (about 27% in the demos). In the saas demo that takes $2.56M off $65.50M of commit ARR. Set `amounts.commit_net_of_downsell: false` to commit full contracts.
10. **Best case counts expansion at its likelihood.** "Every renewal closes" is a fair upside; "every expansion opportunity closes too" is not. An opportunity at 40% adds 40% of its ARR to best case. Expansion given without odds still counts in full, since best case is the only line it reaches. Set `amounts.best_case_expansion_at_likelihood: false` to count all of it.

To change any of them, write a YAML file with just the keys you want and pass `--forecast-config my_rules.yaml`:

```yaml
fiscal_year_start_month: 2
categories:
  commit:
    max_churn_probability: 0.15
amounts:
  commit_includes_uplift: true
```

The forecast refuses rules that contradict each other, such as a commit line above the at-risk line.

## Price increases

By default the forecast runs the [uplift planner](uplift.md) and adds each renewal's recommended increase to most likely (weighted by its odds) and to best case (in full). Pass `--uplift-config` to use your uplift rules, or `--no-uplift` to leave increases out. With no increases and no expansion, NRR equals GRR.

## Expansion

Expansion is optional. There are three ways in:

- `--with-expansion` runs the [expansion finder](expansion.md) on the same book and counts its targets and expand-with-care accounts: each one's potential ARR at the finder's likelihood. Fix-first accounts stay out, as they do in the finder's own pipeline. In the app, the Forecast tab does this by default (untick "Count the Expansion tab's pipeline" to leave it out).
- `--expansion expansion_out/expansion_plan.csv` reads a plan the finder already wrote, the same way.
- `--expansion my_file.csv` reads any CSV with one row per account:

| Column | Required | Meaning |
|---|---|---|
| `account_id` | yes | Matches `account_id` in the book |
| `expansion_arr` | yes | Expected added ARR at renewal |
| `probability` | no | Odds it closes, 0 to 1 (a value over 1 is read as a percentage) |

Expansion counts in best case at its likelihood, or in full when it comes without odds. It counts in most likely only when it comes with a probability, weighted by that probability and by the odds the account renews at all. The forecast won't weight upsell it has no odds for. Rows for the same account are added up, and their odds combine as a dollar-weighted average.

Expansion counts in the quarter the account renews, whether the finder says to quote it with the renewal or as a mid-term add-on co-termed to the renewal date. Accounts that renew after the window aren't counted.

## Rep calls against the model

When the book has a `forecast_category` column (a Salesforce renewal opportunity's Forecast Category, or any field with a header like "Forecast Category" or "Rep forecast"), the forecast compares each rep's call with the model:

- a count of renewals for each pair of rep call and model category,
- the renewals the rep calls higher than the model, largest expected loss first, and how many rep commits the model has at risk,
- the renewals the rep calls lower than the model, largest ARR first, which is often local knowledge the data doesn't have,
- the rep commit number next to the model's commit, and what the model expects the rep commit to actually renew.

Picklist values map to the three categories in `rep_categories`. Commit, Closed and Closed Won map to commit. Best Case, Most Likely, Upside, Pipeline and Forecast map to best case. At Risk, Omitted, Lost and Closed Lost map to at risk. Add your own values there. Blank calls are counted as missing.

The `--demo` forecast simulates rep calls that are noisier and more optimistic than the model, so the comparison has something to show.

## Limits

- The forecast is only as good as the churn and downsell odds behind it. Train the model on your own renewal history before you take a number to a forecast call.
- Renewals are treated as independent in the P10 to P90 range.
- Downsell uses one typical depth for every account. An account that would cut half its seats counts the same as one that would cut a tenth.
- New business isn't in scope. This is the renewal line of the forecast only.
