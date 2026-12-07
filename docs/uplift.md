# Price uplift planner

Most renewal price increases are set with one blanket number: "5% across the book." That number is too low for the accounts getting the most value, too high for the ones already wobbling, and often breaks the cap written into the contract. The uplift planner recommends an increase for every renewal, account by account, and writes down why: which inputs drove it, which rule set the number, what it adds in ARR, and how to put it to the customer.

```bash
renewal-risk uplift --demo                                   # sample plan on synthetic data, into uplift_out/
renewal-risk uplift my_renewals.csv --model model.json       # your book; the model turns on the risk check
renewal-risk uplift my_renewals.csv --model model.json --uplift-config my_rules.yaml --index-pct 2.9
```

In the app, open the **Price uplift** tab. The index, the ceiling, the smallest raise, the discount target and the notice period are in the **Settings** tab ([settings.md](settings.md)).

It writes three files:

| File | What's in it |
|---|---|
| `uplift_plan.csv` | One row per account: action, recommended increase, ARR added, each part of the build-up, the contract cap, the rule that bound it, the model check, the rationale, how to position it, the multi-year alternative and anything to check before sending |
| `uplift_plan.md` | The book-level summary, planned versus recommended, why accounts were held flat, and the largest increases with their reasoning |
| `uplift_summary.json` | The summary numbers, for a dashboard or a forecast |

## How a recommendation is made

Every recommendation goes through the same three steps, in order. Every number below is a setting in [`uplift_rules/default.yaml`](../src/renewal_risk/uplift_rules/default.yaml); the sources section says where each default comes from.

### 1. Build up the increase

| Part | Default | What it does |
|---|---|---|
| **Index base** | CPI-U, all items, not seasonally adjusted, 12 months ended September 2026: 3.7% (BLS, published October 14, 2026), never below a 3% floor | Every account that is raised starts here. It is the least contentious part of any increase: buyers and their procurement teams expect an inflation adjustment and most cap clauses are written against CPI. |
| **Value premium** | Up to 3 points | Added where the customer is visibly getting more: a health score of 85+ (1.5 points) or 75+ (1 point), and half a point to a point each for seats 90%+ used, active users up 15%+, feature adoption 70%+, consumption up 15%+, 85%+ of usage in production, 6+ integrations, SLA attainment 98%+ and a promoter NPS response. A signal whose column isn't in your book never fires. |
| **Discount step-down** | A third of the points above a 30% target, at most 3 points | An account signed at 40% off list moves to 37% off at this renewal, a 5% price increase. The planner converts points to a price change correctly: 20% off to 15% off is a 6.25% increase, not 5%. Discounts of 30% or less are left alone, because that is what buyers commonly get. |
| **Catch-up** | Half the index per missed year, after 18 months without an increase, up to 3 points | Needs `last_price_increase_date`. An account whose price hasn't moved in over two years recovers part of the inflation it skipped. |

### 2. Guard it with what the scorer knows

Each guard can only lower the action, never raise it. There are three actions:

- **Raise:** the full build-up.
- **Index only:** the index base and nothing else.
- **Hold flat:** no increase this renewal.

| Guard | Default action | Why |
|---|---|---|
| **Price lock** (`price_locked_until` on or after the renewal date) | No increase | The contract says so. The plan flags any planned increase on a locked account. |
| **Risk tier** critical or high | Hold flat | An increase on an account that is likely to leave or shrink speeds that up. |
| **Risk tier** high only for its size | Index only (`size_lift`) | The scorer lifts the largest dollar exposures to high even at low churn odds. Holding them all flat would forgo an increase on the biggest, often healthiest, renewals. It never gets more than the low tier allows. |
| **Risk tier** watch | Index only | Keep to the adjustment the customer expects; no premiums. |
| **Watermelon** | Index only | Green on the scorecard, red underneath. |
| **Alerts:** competitor evaluation, invoice 60+ days late, bill shock, stalled pilot, experimental budget, usage collapse | Hold flat | Each one is a reason the renewal itself is in question. |
| **Alerts:** falling usage or consumption, champion or signer gone, P1s, escalations, SLA misses, reliability, detractor, seat compression, shelfware, under-used commits or retainers, a forced model migration | Index only | Each one makes a premium hard to justify in the room. |
| **Weak value:** health under 50, seats under 60% used, under 70% of commit, hours under 60% of plan, active users down 15%+, downsell odds 35%+ | Index only | Even a low-tier account shouldn't get a premium on value it isn't using. |

The strictest guard wins, and the rationale names it, along with up to three other guards that also apply. The saas profile's `uplift_without_value` alert reads the planned uplift itself, so the planner ignores it: the plan replaces the planned number.

### 3. Apply the limits

1. **The contract's renewal cap.** Set `uplift_cap_pct` and `uplift_cap_basis` per account. The basis reads contract wording: `fixed` (the cap is the percentage), `cpi` (the index), `lesser_of_cpi` ("the lesser of CPI or 5%"), `greater_of_cpi`, `cpi_plus` ("CPI plus 2 points"). When the cap binds, the plan says how many points it took off and the summary adds up the ARR the caps cost.
2. **A 7% ceiling.** Buyers describe 5% to 7% as the routine renewal increase and accept caps up to 7%. Above that it is a repricing conversation, not a renewal uplift.
3. **The model check** (saas, hardware and services profiles, with `--model`). Those profiles' models read the renewal uplift as a risk input, so the planner re-scores each account at the recommended increase and compares expected renewed ARR against holding flat:

   expected ARR at increase u = ARR × (1 + u) × (1 − churn odds at u) × (1 − downsell odds at u × typical downsell depth)

   If the increase brings in less than holding flat, it steps down in half-point steps until it doesn't. The check only ever lowers an increase. The ai_usage and consumption models don't read the uplift, so the plan says the check didn't run and why.
4. **Rounding** down to 0.1, and **a 1% minimum:** below that, hold flat. The conversation costs more goodwill than it brings.

### What else the plan tells you

- **Planned versus recommended.** If your book has `price_increase_pct` (the increase you were already planning), every account is checked against it: planned increases that break a contract cap or a price lock, that are above what the account's risk supports, that are among the account's top risk drivers, or that leave 2+ points on the table on a healthy account.
- **Notice.** Recommended increases on renewals inside 90 days, or already past the renewal date, are flagged: check each contract's notice terms first.
- **True-up first.** Accounts using more than they bought (commit 110%+, every seat used, hours 115%+) get a note to size the renewal up before touching the rate; it grows the renewal more.
- **A multi-year alternative** for raised accounts whose recommendation is above the index: the index now, then 3% a year for three years, with the total contract value. Use it if they push back on the number.
- **How to position it.** One line per action: lead with the value for a raise, present the index as the standard adjustment for index only, and tell held accounts early that the price stays flat so price doesn't become the concession later.

## Changing the rules

Write a YAML file with only the keys you want to change and pass it with `--uplift-config`. Mappings merge key by key; lists replace the built-in list.

```yaml
# my_rules.yaml: a more conservative policy (the index figure is illustrative)
index: {pct: 2.9, label: "CPI-U, 12 months ended November 2026", released: 2026-12-10}
size_lift: hold
limits: {max_total_pct: 5}
tiers: {watch: hold}
discount: {target_pct: 35}
alerts:
  champion_left: {action: hold, why: "No champion, no increase."}
```

`--index-pct` sets the index alone. Bad rules fail with a message naming the key.

The default index is the headline CPI-U (U.S. city average, all items, not seasonally adjusted): up 3.7% in the 12 months ended September 2026, published by BLS on October 14, 2026. That is the latest 12-month figure BLS has published. The October 2026 release, on November 10, carried no 12-month change, because October 2025 prices were never collected during the 2025 shutdown. Core CPI (all items less food and energy) rose 2.6% over the same 12 months; use it only if your contracts name it.

The index is dated in the rules file, so it can be refreshed:

```yaml
index:
  label: "CPI-U, all items, not seasonally adjusted, 12 months ended November 2026"
  pct: 2.9          # illustrative
  released: 2026-12-10
```

The plan prints the publication date next to the index, and flags it when the figure is more than 60 days older than the plan's date, since BLS publishes monthly. Update it after each release (the next is December 10, 2026), or pass `--index-pct`, or set it to whatever index your contracts name.

## Your data

Four optional columns, all recognized under common header names:

| Field | Example headers | Used for |
|---|---|---|
| `uplift_cap_pct` | Price cap, Renewal cap, Max uplift | The contract cap |
| `uplift_cap_basis` | Cap basis, Cap type | Fixed, CPI, lesser of CPI or X, greater of, CPI plus X |
| `price_locked_until` | Price lock, Price protection until | Holds the price flat |
| `last_price_increase_date` | Last price increase, Last uplift date | The catch-up |

Already in the scorer's schema and also used: `discount_pct` (signing discount), `price_increase_pct` (the planned uplift), `multi_year`, and every usage, health and alert signal. Without the contract columns the planner still works: it applies the rules without caps, locks or catch-up, and the summary says how many caps it knew.

## Sources, and which numbers are which

Published practice is thin and mostly comes from companies that sell procurement or negotiation tools to buyers, so read the figures as a range of practice, not a standard. Simon-Kucher's survey is the one large seller-side study. None of these sources publishes how a single seller should set an increase per account; the per-account rules are this tool's design.

### What the sources say

| Topic | What the source says | Source |
|---|---|---|
| How much prices rose | SaaS inflation of 12.7% to 16.4% year on year through mid-2026; average renewal uplift of 11% in 2026; 58% of vendors raised prices in six months. Vendor data, methodology not published. | [Vertice SaaS Inflation Index](https://www.vertice.one/inside-saas/saas-inflation), [Vertice inflation rate](https://www.vertice.one/insights/saas-inflation-rate) |
| How much prices rose | SaaS vendors raised prices 9% to 25% in 2025 while IT budgets grew 2.8% (Gartner, quoted). | [The Register, Sep 2025](https://www.theregister.com/2025/09/20/saas_license_negotiation_advice/) |
| How much prices rose | Large vendors raised prices 10% to 20% (Gartner, quoted). | [CIO.com, Dec 2025](https://www.cio.com/article/4104365/saas-price-hikes-put-cios-budgets-in-a-bind.html) |
| How many vendors raise | About 75% of vendors raised prices in 2022 to 2023, 55% in 2024. | [TechTarget, Jan 2025](https://www.techtarget.com/it-strategy/news/366618291/Gartner-tech-spending-forecast-tempered-by-price-hikes) |
| How much sticks | 79% of companies raised prices, by 9% on average (11% in tech, media and telecom), but realized only about half of the planned increase after discounts. For 2025 to 2026, 48% planned increases in line with inflation, 20% above it and 4% well above it. Cross-industry survey of 2,253 companies, February to March 2025. | [Simon-Kucher, State of Pricing 2025](https://www.simon-kucher.com/sites/default/files/media-document/2025-05/Simon-Kucher_State%20of%20Pricing%202025.pdf) |
| How much prices rose | Renewal increases average 8% to 12% a year, 15% to 25% with aggressive vendors; published list changes in 2025 to 2026 ranged from about 5% (HubSpot, Microsoft E5) to 33% (Microsoft F1). | [Cledara, Nov 2026](https://www.cledara.com/blog/saas-renewal-price-increases-cancellation-terms), [SaaStr, Oct 2025](https://www.saastr.com/the-great-price-surge-of-2025-a-comprehensive-breakdown-of-pricing-increases-and-the-issues-they-have-created-for-all-of-us) |
| Typical uplift | 79% of IT leaders saw a renewal increase in the past year; the "routine 5% to 7% renewal bump" is now often 15% or more. | [Zylo, Jun 2026](https://zylo.com/blog/better-buyer-saas-pricing) |
| Typical uplift | "Typical 3 to 9% annual uplift"; AI products asked 20% to 37% and settled near 12%; three quarters of contracts run 13 to 24 months. | [Tropic, software spending trends](https://www.tropicapp.io/reports/software-spending-trends-2025) |
| Typical uplift | A "typical 3 to 9% uplift on a standard, non-AI SaaS renewal"; caps in the 3% to 5% range. | [Tropic, Sep 2026](https://www.tropicapp.io/blog/software-pricing-benchmark-renewal) |
| Caps | A renewal cap of 3% to 5% is reasonable and achievable; uncapped contracts allow 5% to 25%; auto-renew notice runs 30, 60 or 90 days. | [Tropic, negotiation terms, Mar 2026](https://www.tropicapp.io/blog/saas-contract-negotiation-terms) |
| Caps | 3% to 5% is acceptable, otherwise tie the cap to CPI; caps used to be 5% to 7% and asks now run 15%+. | [Zylo, multi-year contracts](https://zylo.com/blog/multi-year-saas-contracts) |
| Caps | CPI is the usual reference for a cap; caps rarely cover large new features. | [Zylo, price caps](https://zylo.com/blog/negotiate-saas-price-cap) |
| Caps | A hard ceiling of "CPI or 5% to 7%"; a typical clause is "5% or CPI, whichever is lower". Vendors agree to lock the price within a term but resist committing the renewal rate. | [Zylo, Jun 2026](https://zylo.com/blog/better-buyer-saas-pricing) |
| Caps and notice | Standard terms carry no cap and move to the then-current list price, usually on 30 days' notice (15 to 60 across large vendors). Buyers are told to ask for 3% to 5% or CPI. | [Cledara, Nov 2026](https://www.cledara.com/blog/saas-renewal-price-increases-cancellation-terms) |
| Caps and term | Caps were historically 3% or 5% applied once; some vendors now multiply the cap by the term in years; longer terms should earn lower caps. | [UpperEdge, Oct 2025](https://upperedge.com/contract-negotiations/hidden-renewal-clause-that-could-inflate-your-saas-costs/) |
| Raising on existing customers | Churn from increases shows up two to three years later; tie an increase to clearly more value; give three to four months' notice. | [SaaStr, Nov 2026](https://www.saastr.com/5-reasons-not-to-raise-prices-on-existing-customers-and-2-better-ways-to-do-it-anyway) |
| Raising on existing customers | Smaller, more frequent increases keep satisfaction; large late increases hurt it. | [Paddle](https://www.paddle.com/blog/pricing-and-customer-satisfaction) |
| Raising on existing customers | Check health and sentiment before sending an increase, and don't send one to a customer who is unhappy, not using the product or about to churn; a downgrade beats losing the account. | [Custify, Jul 2025](https://www.custify.com/blog/pricing-changes-customer-downgrades-upsells) |
| Timing | Start renewal planning 90 to 120 days out for annual and enterprise contracts. | [HubSpot, Jul 2026](https://blog.hubspot.com/service/customer-success-renewals) |
| Discounts | Average savings off list of 24% to 42% across 16 software categories in Q3 2026 (preliminary); the baseline for "savings" isn't defined. | [Vertice, Oct 2026](https://www.vertice.one/insights/average-discount-from-list-price) |
| Discounts | Deals discounted 10% to 30% grew revenue per customer best; deeper discounts grew it about half as much. Older study (2014). | [McKinsey](https://www.mckinsey.com/capabilities/growth-marketing-and-sales/our-insights/how-much-value-did-you-give-away-to-close-your-last-saas-deal) |
| Multi-year | A fixed 3% escalator is the usual ask; a 5% escalator can cost the buyer more over five years than a smaller discount. Negotiation adviser, figures unsourced. | [Redress Compliance](https://redresscompliance.com/sap-uplift-cap-benchmark-what-buyers-get) |
| Multi-year | A capped, index-linked escalator is the least contentious multi-year structure; ramped prices need a hard end date. | [Rework, multi-year deal framework](https://resources.rework.com/libraries/growth-frameworks/multi-year-deal-framework) |
| The index | CPI-U, all items, "increased 3.7 percent before seasonal adjustment" in the 12 months ended September 2026; all items less food and energy rose 2.6%. Released October 14, 2026. | [BLS, Oct 14 2026 release](https://www.bls.gov/news.release/archives/cpi_10142026.htm) |

### Benchmarks versus design choices

| Default | Kind | Basis |
|---|---|---|
| Index base 3.7% | **Benchmark** | Published CPI-U, the latest 12-month figure as of December 2, 2026. |
| 3% floor | Benchmark-informed | The low end of the 3% to 5% cap range buyers accept (Tropic, Zylo, UpperEdge). |
| 7% ceiling | Benchmark-informed | The top of the "routine 5% to 7%" increase (Zylo) and of the caps buyers accept ("CPI or 5% to 7%"), inside Tropic's 3% to 9%. The 8% to 12% averages (Cledara, SaaStr) are mostly list-price asks from large vendors, and only about half of a planned increase is realized (Simon-Kucher). |
| Value premium, up to 3 points | Design choice | The sources agree an increase should be tied to visible value (SaaStr, Custify) but publish no size. The index plus the full 3 points is 6.7%, just inside the 7% ceiling. No source says what share of a book should be raised above inflation, so there is nothing to check the premium's reach against. |
| Discount target 30%, recover a third, at most 3 points | Benchmark-informed target, design-choice pace | 30% is the top of McKinsey's healthy 10% to 30% band and about where Vertice's category averages sit (24% to 42%), so only discounts deeper than the market norm are stepped down. Recovering a third at a time, at most 3 points, follows the "smaller and more frequent" advice (Paddle) and keeps the step-down near 5%. |
| Catch-up, half the index per missed year | Design choice | Recovers some skipped inflation without a jump the customer reads as punitive. |
| Hold critical and high, index only for watch and for a high tier given only for size | Design choice | Follows the advice not to raise on accounts already at risk (SaaStr, Custify); no source gives tier rules. |
| 1% minimum | Design choice | Below that, the conversation costs more than it brings. |
| 90-day notice | Benchmark-informed | Contract minimums run 15 to 90 days, most often 30 (Cledara, Zylo, Tropic); practitioners advise three to four months (SaaStr) and plan renewals 90 to 120 days out (HubSpot). 90 days is above most contract minimums on purpose. |
| Multi-year: 3 years at 3% a year | Benchmark-informed | Three-year terms and 3% escalators are the common pattern (UpperEdge, Rework, Redress). |
| Model check | Design choice | Uses this repo's trained model, so it is only as good as the model's read of past increases. See [evaluation.md](evaluation.md). |

### Where the evidence is thin

- **No published per-account rule set exists.** The sources describe ranges, caps and buyer tactics; none says how a seller should vary an increase by risk or value. The guard and premium rules are judgment, written down so you can change them.
- **The inflation figures come from vendors that sell to buyers**, use unpublished methods, and mostly measure list-price moves, not what was negotiated. Tropic's 3% to 9% is closer to what actually lands, and Simon-Kucher's finding that about half of a planned increase is realized points the same way.
- **Simon-Kucher's survey is cross-industry**, not software only, and dates from early 2025. Its 9% average is a planned figure before discounts.
- **The discount figures don't share a baseline.** Vertice reports "savings" without defining what they are measured against, and McKinsey's study is from 2014. The 30% target is a reasonable middle, not a measured norm.
- **The catch-up has no published benchmark.** It is a judgment about recovering skipped inflation without a jump the customer reads as punitive.
- **How much an increase raises churn depends on your history.** The model check learns it from your renewals; in the synthetic demo it is learned from planted behavior, so treat the demo's model check as an illustration.
- **The risk tier already reflects the planned increase** in the saas, hardware and services profiles, because those models read `price_increase_pct`. A large planned increase can push an account into a tier the plan then holds. That is deliberate, and conservative: the model check shows what the account would look like at the recommended increase instead.
- **Synthetic contract terms** (caps, locks, last increase) in the demo are illustrative: about half of the demo contracts carry a cap, most of them a fixed 3% to 7%. Demo signing discounts are shallower than Vertice's averages, so only about 3% of demo accounts get a discount step-down.
