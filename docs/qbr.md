# QBR builder

A quarterly business review is where a renewal is won or lost months before the paperwork. The scorer already knows what's working on an account and what isn't; the QBR builder turns that into a deck you can put in front of the customer, and a prep sheet you keep to yourself.

```bash
renewal-risk qbr --demo                                   # three sample QBRs on synthetic data, into qbr_out/
renewal-risk qbr my_renewals.csv --model model.json --account A-00338 --account "Stonebridge Labs"
renewal-risk qbr my_renewals.csv --model model.json --top 10 --history quarterly.csv
```

In the app, open **Account detail**, pick an account and use the **QBR** downloads.

## What you get

Each account gets a folder, `qbr_out/<account id>_<name>/`, with three files:

| File | For | What's in it |
|---|---|---|
| `qbr.html` | The customer | The deck: one slide-sized section per topic, ready to present in a browser or print to PDF (landscape) |
| `qbr.md` | The customer | The same deck as Markdown, to paste into Google Slides, PowerPoint or a doc |
| `prep.md` | You, internal only | Where the renewal stands, why, the play behind the meeting, questions to ask, and what to handle off the slides |

The deck's slides:

1. **Title and agenda.**
2. **Where things stand:** the profile's headline numbers (usage, seats, active users, workloads, installed units or delivery measures) with the change against last quarter, time as a customer, the renewal date, and every customer-facing measure marked Strong, On track or Focus area.
3. **The last four quarters** (when you pass a quarterly history): a bar chart per metric.
4. **What's working:** up to three measures scoring 80 or more on the scorecard, in customer words.
5. **Where we see more value:** up to three measures scoring under 55, worded as opportunities, not problems.
6. **Support review:** urgent tickets, CSAT, reopen rate and time to resolve, where the profile scores them.
7. **Next quarter's success plan:** one goal per focus area with an owner (Us, You or Together) and a date: the end of next quarter, or two weeks before the renewal if that comes first. Healthy accounts get a goal to agree next quarter's outcomes. Every plan ends with a mid-quarter check-in.
8. **Timeline and next steps:** this review, the check-in, renewal planning (60 days before the renewal) and the renewal date.

## What stays off the slides

The deck shows only the measures listed under `measures` in [`qbr_templates/default.yaml`](../src/renewal_risk/qbr_templates/default.yaml), and only those the profile actually scores. Churn and downsell odds, tiers, expected loss, alerts, the play, competitor evaluations, late invoices, discounts, planned price increases, NPS and the CSM's own read never reach it. A test builds decks for the top accounts and the planted stories in every profile and fails if any of those words appear.

They go in `prep.md` instead:

- **Where the renewal stands:** tier and what set it, churn and downsell odds, expected loss, renewal date, act-by date, health score, and a warning when the account is a watermelon (a good-looking deck is exactly how a watermelon hides).
- **Why:** the model's risk drivers and every alert, plus what's working in their favor.
- **The play behind this meeting:** the play's name, owner, talk track, supporting plays and what done looks like.
- **Questions to ask:** one for each alert (from `questions` in the YAML), topped up with the deck's focus areas.
- **Handle with care:** notes for signals that belong off the slides, for example "An invoice is 16 days past due. Settle it with finance before the meeting, not in it."
- **What the deck raises:** the focus areas the customer will see, so nothing on the slides surprises you.

## Quarterly history

The trend slide needs a CSV with one row per account, quarter and metric:

```
account_id,quarter,metric,value
A-00338,2026-Q1,usage,48200
A-00338,2026-Q2,usage,51900
A-00338,2026-Q1,p1_tickets,0
```

Quarters look like `2026-Q3`. The last four up to the as-of date are shown. Metric names match the `history` keys in the YAML's `headline` list (`usage`, `seats`, `active_users`, `workloads`, `units`, `sla`), plus `p1_tickets` and `csat`; any other metric is shown with its name. Without a history file the deck still shows the change against last quarter wherever the book has an earlier value (for example `active_users_prior`).

`renewal-risk generate` writes a synthetic `<profile>_quarterly.csv` alongside the book, and `qbr --demo` writes `sample_quarterly_history.csv`. Their latest quarter matches the book, and the quarter before matches the book's 90-day-earlier values, so the trend agrees with the scorecard.

## Changing the wording

Copy the parts you want from `qbr_templates/default.yaml` into your own file and pass `--qbr-config my_qbr.yaml`. Entries replace the built-in entry with the same key; everything else is kept.

```yaml
measures:
  seat_utilization:
    label: Licenses in use
    section: adoption          # usage, adoption, reliability, delivery, support or partnership
    unit: ratio                # how the value reads: ratio, pct, pct1, trend, count, days, hours, money, ...
    win: Nearly every license is in use.
    opportunity: Some licenses sit unused. We'll run enablement for the teams that haven't started.
    goal: Run enablement and lift licenses in use by 15 points
    owner: Us                  # Us, You or Together
internal_only:
  days_past_due:
    when: "> 30"               # true, false, or a comparison like "> 0"
    note: An invoice is {value} days past due. Raise it with finance first.
questions:
  stalled_pilot: What would your executive need to see to fund production?
```

A field can't be both customer-facing and internal-only. A field in neither list never reaches the deck. A test checks that every scorecard measure in every built-in profile is in one list or the other, and that every alert has a question; run the tests after adding a profile.

## Limits

- The deck's wording is rules-based. It doesn't yet use Claude to write a narrative summary, the way `--narrate` does for account briefs.
- Measures the profile doesn't score (and so can't call strong or weak) are left out of the deck rather than shown without a status.
- Dates in the success plan and timeline are suggestions from the renewal date; edit them before you present.
