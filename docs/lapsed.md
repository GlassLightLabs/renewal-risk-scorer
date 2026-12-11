# Return-to-support forecaster

Vendors of on-premise licenses and enterprise support subscriptions lose some customers from direct support every year. They move to a third-party support provider, or they keep running the software and support it themselves. The licenses stay, so the relationship isn't over: some of these customers come back, and when they do they usually pay back support for the months they were away, often with an upcharge on top.

Most teams track this, if at all, in a spreadsheet someone updates before quarter end. The forecaster gives every lapsed account three numbers: the odds it comes back, the quote it would get, and what waiting adds to that quote.

```bash
renewal-risk lapsed --demo                                   # 40 synthetic lapsed accounts, into lapsed_out/
renewal-risk lapsed my_lapsed.csv                            # your list
renewal-risk lapsed my_lapsed.csv --lapsed-config my_rules.yaml --as-of 2026-12-01
```

In the app, open the **Return to support** tab. On the synthetic demo it shows 40 made-up accounts; on your own data, upload the list there. The quote terms and the work-now threshold are in the **Settings** tab ([settings.md](settings.md)).

> **The scoring weights are unvalidated defaults.** No public data says how often lapsed customers come back or which events bring them back, so the weights are a starting point drawn from how returns tend to happen, not a model fitted to outcomes. Read the return odds as a ranking until you have checked them against your own history (see [Checking the weights](#checking-the-weights)). Every output says so: the command's last line, the top of `lapsed_plan.md`, `weights_validated: false` in the JSON, and a warning in the app.

It writes three files:

| File | What's in it |
|---|---|
| `lapsed_plan.csv` | One row per account: return odds, play, every part of the quote, expected return revenue, cost of waiting, the comparison with buying new, the drivers in words and the next step |
| `lapsed_plan.md` | The book-level summary, the totals by play, and the top accounts with their reasoning |
| `lapsed_summary.json` | The summary numbers, the quote terms in use and every account, for a dashboard |

From the demo, shortened:

```
$20.15M expected return revenue across 40 lapsed accounts ($54.52M in quotes, forward year included, if every one came back).
Work now: 12. Nurture to the event: 11. Watch: 17.
Waiting 3 months adds $1.43M to the work-now quotes.
16 accounts would pay less to buy new licenses than to come back.

Maple Bay Travel (Third-party support, lapsed 23 months, last annual fee $460k): Work now, return odds 62%.
Why: their third-party provider is winding down support for this product (+2.2); a vendor incentive applies,
such as credits tied to new spend (+0.5).
Quote $1.78M: back support $882k (23 months), upcharge $441k, forward year $460k.
Waiting 3 months adds $172k.
Coming back costs more than buying new ($1.89M) in 2 months.
```

## Why customers come back

Customers rarely come back because the price got better. They come back because something forces the decision. The forecaster looks for those events:

| Signal | Column | Default points | Why it matters |
|---|---|---:|---|
| Their third-party provider is winding down support for this product | `provider_exit` | +2.2 | The customer has to find support somewhere, and the vendor is the default. |
| A major upgrade or migration is planned | `upgrade_project` | +1.6 | Upgrades need new releases, patches and upgrade rights, which come only with vendor support. |
| They want to buy new licenses or cloud services from the vendor | `new_purchase` | +1.5 | Many vendors won't sell new products to a customer whose existing licenses are off support. |
| Their release is near end of life and needs security patches | `end_of_support` | +1.0 | Security fixes for an aging release usually come only from the vendor. |
| An auditor, regulator or insurer requires vendor-supported software | `compliance_mandate` | +0.9 | A mandate turns a preference into a deadline. |
| Their third-party support contract ends within 12 months | `provider_term_ending` | +0.8 | The end of a term is the natural point to compare going back with renewing elsewhere. |
| Recent contact with the vendor, such as a pricing or upgrade question | `active_engagement` | +0.7 | A customer asking questions is already weighing a return. |
| A vendor incentive applies, such as credits tied to new spend | `incentive` | +0.5 | An incentive lowers the effective cost of coming back. |
| New IT leadership in the last 12 months | `new_leader` | +0.4 | A new leader often revisits the decision to leave. |
| Locked into a multi-year third-party contract or a replacement project | `locked_in` | −2.0 | A signed alternative makes a return unlikely until it ends. |
| Lapsed under 12 months ago | (from the lapse date) | +0.6 | The relationship and the people who knew the product are still there. |

Each account starts from a base by how it is supported now: −2.2 log-odds for a third-party provider (there is a contract and a relationship to unwind), −1.6 for self-support, −1.9 when the status is missing. Present signals add their points, and the odds are the logistic of the total. With no signal, a third-party account sits at 10% and a self-supported one at 17%; a provider exit plus a planned upgrade takes a third-party account to 83%.

## Plays

| Play | Default threshold | What to do |
|---|---|---|
| **Work now** | 60% and up | Call with a reinstatement quote now, before the event lands, and show what each month of waiting adds. |
| **Nurture to the event** | 35% to 60% | Stay close to the event that would bring them back, and have the quote ready when it moves. |
| **Watch** | below 35% | Check in when a signal changes; no outreach plan yet. |

Accounts are listed work now first, then nurture, then watch, and by expected return revenue within each play.

## The quote

Published reinstatement policies differ a lot between vendors, but they are built from the same few parts. The forecaster uses one vendor-neutral shape and makes every part a setting:

```
back support   = annual fee / 12 x months lapsed x back_share, capped at cap_months of fees (0 = no cap)
upcharge       = back support x upcharge_pct
flat fee       = annual fee x flat_fee_pct (only when something lapsed)
reinstatement  = (back support + upcharge + flat fee) x (1 - waiver_pct)
forward year   = annual fee x (1 + forward_uplift_pct) x forward_months / 12
quote          = reinstatement + forward year
```

The default is full back support for every lapsed month plus a 50% upcharge on it, and a 12-month forward year at the last annual fee. That is a common shape for large on-premise vendors, but it is not the only one, so set yours:

| Policy shape | Settings |
|---|---|
| Full back support plus 50% (the default) | `back_share: 1`, `upcharge_pct: 50` |
| Half of the lapsed months, at most 6 months of fees, no fee | `back_share: 0.5`, `cap_months: 6`, `upcharge_pct: 0` |
| Full back support plus a late charge | `back_share: 1`, `upcharge_pct: 10` (or your rate) |
| Full back support plus a one-time reinstatement fee | `back_share: 1`, `upcharge_pct: 0`, `flat_fee_pct: 20` |
| A new forward year at a higher rate | `forward_uplift_pct: 5` |

Some vendors don't reinstate at all and require a repurchase. For those, put the repurchase price in `repurchase_cost` and read that column, not the quote.

### Cost of waiting

Back support keeps accruing while the customer stays away, so the quote grows each month until it reaches a cap, if there is one. The forecaster reports what the same quote costs 3 months later (`waiting.months`), per month, and for the work-now accounts as a total. The app draws the quote month by month for 24 months (`waiting.horizon_months`), with the cost of buying new beside it.

### Coming back against buying new

When the list has `repurchase_cost` (new licenses plus a first year of support), the forecaster compares the two:

- `repurchase_cheaper` is true when buying new already costs less than coming back. Expect the customer to make that comparison. `waiver_to_match_repurchase_pct` says how much of the reinstatement to waive to match it.
- `months_until_repurchase_cheaper` says when coming back will cost more than buying new, if that happens within the horizon. It is the honest version of "the price goes up every month."
- Expected return revenue is the return odds times the cheaper of the two, since a customer who can buy new for less will.

In the app, the waiver slider shows the quote for the selected account at any waiver, for a negotiation.

## Your data

One row per lapsed account. Column names are matched without regard to case or spaces.

| Column | Needed | What it is |
|---|---|---|
| `account_id` | yes | Unique per account |
| `last_annual_fee` | yes | The last annual support fee before the lapse |
| `lapse_date` or `months_lapsed` | one of them | When support ended, or how many months ago; months are counted to `--as-of` (today by default) |
| `account_name` | no | Shown in the outputs; the id is used without it |
| `product` | no | Shown in the outputs |
| `support_status` | no | `third_party` or `self_support` (also read: "third-party", "self", "in-house"); anything else uses the default base |
| `repurchase_cost` | no | New licenses plus a first year of support, for the comparison above |
| one column per signal | no | `yes`, `y`, `true`, `x` or `1` counts as present; anything else, or a missing column, counts as absent |

Most of the signals live in places a renewals team already has: provider exits and term ends in win-loss and account notes, upgrade projects and new purchases in the opportunity pipeline, end-of-life dates in the product lifecycle calendar, mandates and leadership changes in account notes. Keep the file in `my_data/` (ignored by git), like any customer data.

## Changing the rules

Every number is in [`lapsed_rules/default.yaml`](../src/renewal_risk/lapsed_rules/default.yaml). Change the quote terms and the work-now threshold in the app's Settings tab, or put any key in a file and pass it with `--lapsed-config`:

```yaml
# my_rules.yaml: half the lapsed months, capped at 6, and a stricter work-now bar
quote:
  back_share: 0.5
  cap_months: 6
  upcharge_pct: 0
plays:
  work_now: 0.7
scoring:
  signals:            # a list replaces the built-in list, so copy it and edit
    - field: provider_exit
      label: Their third-party provider is winding down support for this product
      points: 2.5
```

## Checking the weights

The weights have not been fitted to real outcomes. Before you forecast revenue with them:

1. Pull the accounts that lapsed two or more years ago, with the signals as they stood then and whether each one came back.
2. Run the forecaster on that list with `--as-of` set to the date the signals were true.
3. Compare: do the accounts it ranked work now come back more often than the ones it ranked watch? Does a return rate near the predicted odds show up across 20 or more accounts per play?
4. Move the weights toward what you see, and set `validated: true` in your rules file only once the ranking holds on accounts it didn't see. The unvalidated label disappears from the outputs then, so only set it when that is true.

With fewer than a few dozen returns, keep the label on and use the ranking for prioritizing, not the totals for forecasting.

## Where the evidence is thin

- **Return rates.** No vendor or analyst publishes how often lapsed customers come back. The odds are a ranking.
- **Signal weights.** The order of the signals follows how returns are usually described (forced by a provider exit, an upgrade or a purchase, rarely by price), but the sizes are judgment.
- **Policy terms.** Published policies change, some vendors don't publish their terms at all, and negotiated waivers are common. Check your own policy before quoting from this.
- **Repurchase cost.** It depends on the discount the new deal carries, which the list has to supply.
