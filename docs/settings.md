# Settings

The numbers people most often want to change, in one file. The app's **Settings** tab writes it; every command
reads it. With no settings file, every number is the built-in default and the demo output doesn't change.

## Where the file lives

`renewal-risk.settings.yaml` in the folder you start the app or run a command from. Point elsewhere with
`--settings FILE` on any command, or with the `RENEWAL_RISK_SETTINGS` environment variable. `renewal-risk settings path`
says which file a command would read, and `renewal-risk settings list` shows every setting with its default and
your value. `renewal-risk settings template` prints a file with every setting at its default, to edit by hand.

The hosted demo keeps settings for your browser session only; download them from the Settings tab to keep them.

## What wins

Lowest to highest: the built-in rules, then the settings file, then a `--X-config` file (`--uplift-config`,
`--forecast-config`, `--config` for the scorecard...), then a flag such as `--index-pct` or `--fiscal-year-start`.
So a team can share one settings file and still try a one-off change from the command line.

## The format

One section per tool, holding the same keys as that tool's rule file, merged the same way: mappings key by key,
lists replace the built-in list. Only the numbers you changed need to be there:

```yaml
uplift:
  index:
    pct: 2.9
  limits:
    max_total_pct: 6.0
forecast:
  fiscal_year_start_month: 2
```

Any other key from a tool's rule file works in its section too; it just has no control in the app. The sections
and their rule files:

| Section | Tool | Rule file | Explained in |
|---|---|---|---|
| `scoring` | Risk tiers | `src/renewal_risk/profiles/*.yaml (the profile in use)` | [methodology.md](methodology.md) |
| `uplift` | Price uplift | `src/renewal_risk/uplift_rules/default.yaml` | [uplift.md](uplift.md) |
| `expansion` | Expansion | `src/renewal_risk/expansion_rules/default.yaml` | [expansion.md](expansion.md) |
| `forecast` | Renewal forecast | `src/renewal_risk/forecast_rules/default.yaml` | [forecast.md](forecast.md) |
| `outreach` | Outreach | `src/renewal_risk/outreach_templates/default.yaml` | [outreach.md](outreach.md) |
| `reasons` | Churn reasons | `src/renewal_risk/reasons_rules/default.yaml` | [churn-reasons.md](churn-reasons.md) |
| `lapsed` | Return to support | `src/renewal_risk/lapsed_rules/default.yaml` | [lapsed.md](lapsed.md) |
| `saves` | Save tracker | `src/renewal_risk/saves_rules/default.yaml` | [saves.md](saves.md) |

## The settings in the app

Risk-tier defaults are for the seat-based SaaS profile; other profiles can differ (`renewal-risk settings list --profile ai_usage`).

| Setting | Key | Default | What it does |
|---|---|---|---|
| Dollar floor: share of the book raised to high | `scoring.dollar_lift.top_share_of_book` | 5% | Accounts in this top share by expected dollar loss, renewing soon, are raised to at least high. |
| Dollar floor: renewing within | `scoring.dollar_lift.max_days_to_renewal` | 270 days | The dollar floor only applies to accounts renewing within this many days. |
| Downsell rule: contraction odds that raise the tier | `scoring.downsell_lift.min_contraction_probability` | 35% | An account this likely to shrink at renewal is raised one tier even if churn odds are low. |
| Act-by lead for critical accounts | `scoring.act_by_days.critical` | 180 days ahead | How far ahead of the renewal date a critical account's plan should start. |
| Inflation index (CPI) | `uplift.index.pct` | 3.7% | The 12-month index change every raise starts from. Update it after each CPI release. |
| Ceiling on any one increase | `uplift.limits.max_total_pct` | 7% | No recommendation goes above this, whatever the value premium or catch-up adds. |
| Smallest raise worth asking for | `uplift.limits.min_raise_pct` | 1% | Below this the plan holds the price flat rather than ask for a token increase. |
| Discount the step-down works toward | `uplift.discount.target_pct` | 30% off list | Discounts at or below this are left alone; deeper ones are stepped down a little each renewal. |
| Accounts raised to high only for their size | `uplift.size_lift` | index_only | Accounts the dollar floor lifted to high for their size alone. index_only: the index, no premiums. hold: flat, like other high accounts. full: the full build-up, capped at what the low tier gets. |
| Notice before renewal | `uplift.notice.days` | 90 days | How far ahead the price notice should go out. |
| Upgrade size as a share of ARR | `expansion.motions.upgrade.size_share_of_arr` | 20% | An edition upgrade or add-on, sized as a share of current ARR. Set it to your edition step. |
| Seat true-up target use | `expansion.motions.seats.target_utilization` | 85% | Seat motions add enough seats that this share is in use once current growth continues. |
| Commit expansion: share of run rate re-committed | `expansion.motions.commit_expansion.recommit_share` | 90% | The new commit as a share of the projected annual run rate. |
| Coverage attach: share captured | `expansion.motions.coverage_attach.capture_share` | 50% | Share of the uncovered installed units a coverage push realistically adds. |
| Fix first above this churn risk | `expansion.fix_first.min_churn_probability` | 25% | Accounts at or above this churn risk are held back as fix first, even when not tiered critical or high. |
| Fiscal year starts in | `forecast.fiscal_year_start_month` | January | Quarters in the forecast follow this fiscal year. |
| Commit: churn odds at most | `forecast.categories.commit.max_churn_probability` | 10% | Accounts above this churn risk cannot be in commit. |
| At risk: churn odds at least | `forecast.categories.at_risk.min_churn_probability` | 25% | Accounts at or above this churn risk are counted as at risk. |
| Commit is net of expected downsell | `forecast.amounts.commit_net_of_downsell` | on | On: commit counts each account at its value after expected contraction. |
| Commit includes the price uplift | `forecast.amounts.commit_includes_uplift` | off | On: commit counts the recommended price increase. Off keeps commit conservative. |
| Meeting length to ask for | `outreach.settings.minutes` | 30 minutes | The length of the meeting each outreach email asks for. |
| Note recency half-life | `reasons.recency_half_life_days` | 90 days | A note this old counts half as much as one written today. |
| Weight of a cancellation note | `reasons.source_weights.cancellation` | 3x | How much a cancellation note counts relative to a support ticket (1.0). |
| Share of the lapsed months charged as back support | `lapsed.quote.back_share` | 100% | 100% charges every month the customer was off support; 50% charges half of them. |
| Cap on back support | `lapsed.quote.cap_months` | 0 months of fees | The most back support charged, in months of fees. 0 means no cap. |
| Upcharge on back support | `lapsed.quote.upcharge_pct` | 50% | A penalty on top of the back support, as a share of it. 50% makes back support cost 150%. |
| Flat reinstatement fee | `lapsed.quote.flat_fee_pct` | 0% | A one-time fee as a share of the last annual support fee, charged on any return. |
| Increase on the year going forward | `lapsed.quote.forward_uplift_pct` | 0% | The forward year is quoted at the last annual fee plus this increase. |
| Return odds that make an account work now | `lapsed.plays.work_now` | 60% | Accounts at or above these odds get a reinstatement quote now. The odds come from unvalidated weights. |
| Closed renewals needed before a group is judged | `saves.min_to_judge` | 20 renewals | Groups smaller than this still show their counts, marked too few to judge. |
| How far apart an outcome and a renewal date can be | `saves.match_days` | 120 days | A closed renewal this many days or less from a tracked renewal date counts as the same renewal. |
