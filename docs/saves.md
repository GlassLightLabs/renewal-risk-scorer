# Save tracker

The scorer says who is at risk and what to do about it. The save tracker records what your team did and how each renewal ended, so you can see whether the calls held up.

```bash
renewal-risk saves --demo                                                        # a synthetic year, into saves_out/
renewal-risk saves save_tracker.csv --add out/scored_accounts.csv   # start a tracker, or add new renewals
renewal-risk saves save_tracker.csv                                              # the report, any time
```

In the app, it's the Save tracker tab. There you download a tracker with your book already in it, fill it in and upload it. The app keeps no copy.

## How it works

1. **Track.** After a scoring run, `--add` puts every renewal the tracker doesn't hold yet into one CSV, with its risk tier, churn odds, recommended play and expected ARR as they stand that day. Add `--forecast forecast_out/forecast_accounts.csv` from the same run to record the commit call and the rep's call too.
2. **Fill in.** Open the CSV in a spreadsheet. The last five columns are yours.
3. **Close.** When a renewal closes, write how it ended. Or let a CRM export do it: `--outcomes past_renewals.csv` fills in blank outcomes from the same kind of past-renewals file the model trains on.
4. **Read.** The report shows results and dollars by tier, by play, by quarter and by forecast call.

A renewal already in the tracker keeps its **first** tier, odds and forecast call, however often you add runs. A call updated the week before the renewal is easy to get right, so grading that one would flatter the scorer. Each time the file changes, the version before it is kept beside it as `save_tracker.previous.csv`.

## The columns you fill in

| Column | What to write |
|---|---|
| `play_run` | `yes` when the recommended play was run, or the name of another play. Blank or `no` when none was |
| `play_started` | The date it began. A play that began after the renewal date isn't counted |
| `outcome` | `renewed`, `contracted` (a downsell) or `churned`. Words like Closed Won and Closed Lost work too |
| `renewed_arr` | What it renewed at. Left blank on a renewal, the report assumes the full ARR, and says so for downsells |
| `notes` | Anything. The report doesn't read it |

You can add columns of your own. They're kept.

## What the report shows

- **Saves:** renewals that were critical or high risk when first tracked, got a play, and renewed. A downsell counts as renewed, with the dollars it kept. It's a count of what happened, not of what the play did.
- **By risk tier:** the renewal rate beside the rate the churn odds implied, and whether churn landed in line with those odds for a group that size.
- **With a play and without, inside each tier:** see the next section.
- **By play:** each play beside its own expected rate. Plays go to different kinds of trouble, so ranking them by renewal rate would mostly rank the trouble.
- **Forecast against what happened:** expected and kept ARR by quarter, and how commit, best case and at risk each turned out, for the model and for the rep.

Expansion is left out of ARR kept, as gross retention does. `saves_summary.json` also has NRR.

## What it can't tell you

**It can't prove a play worked.** Nobody picks accounts for plays at random. Teams go where they see trouble, which makes plays look bad, or where they see a chance, which makes plays look good. Comparing inside a risk tier removes the part of that the scorer can see. The rest stays.

To find out whether a play works, run it on a coin flip: take the accounts it fits, run it on a random half, and compare. Do that where skipping it is acceptable, not on the account you can't afford to lose.

**Small groups say so.** Under 20 closed renewals, a group is marked too few to judge. That's a floor, not a comfort: at 20 renewals the 95% range around a rate is still about 35 points wide.

**Some of the comparison is unavoidable circularity.** If your model was trained on years when the same plays were being run, its odds already include their usual effect, so beating them means doing better than usual.

The synthetic sample shows how hard this is. It has a real effect planted in it: a play turns 1 in 4 would-be churns into renewals. A year of 392 closed renewals gives:

```
392 of 480 tracked renewals closed: 85% renewed, and $75.27M of $85.14M was kept (88.4% GRR).
Saves: 36 of 60 renewals that were critical or high risk and got a play renewed, worth $15.77M.
Inside the same tier, renewals with a play renewed 5 points more often than those without (95% range -4 to +14).
That range includes zero, so this many renewals can't tell the two apart.
```

The effect is there and the sample can't show it. Expect the same from your first year, and read the tier and forecast tables first: those questions need fewer renewals.

## The math

- **Expected rate:** the average of one minus the churn odds, as first tracked. **Expected ARR** also takes off the expected downsell.
- **Range around a rate:** the 95% Wilson interval, which stays sensible for small groups and at 0% or 100%.
- **Play against no play:** the gap in renewal rate inside each tier, averaged across tiers. A tier with many renewals on both sides counts for more. The range is 95%, with one renewal and one churn added to each side so that a small group at 100% doesn't claim to be certain. It says whether chance alone could explain the gap, and nothing about how the accounts were picked.
- **In line with the odds:** actual churn within 1.96 standard deviations of what the odds add up to, treating renewals as independent.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `at_risk_tiers` | critical, high | Tiers that count as at risk, for saves |
| `min_to_judge` | 20 | Closed renewals a group needs before it's judged |
| `match_days` | 120 | How far apart an outcome's date and a tracked renewal date can be and still be the same renewal |

Change them in the app's Settings tab, in the `saves` section of your [settings file](settings.md), or with `--saves-config my_rules.yaml`. These are design choices, not published benchmarks.

## Files

| File | Contents |
|---|---|
| `saves.md` | The report |
| `saves_accounts.csv` | Every tracked renewal and how it counted, missing outcomes first |
| `saves_summary.json` | Every figure in the report, for a dashboard |

The tracker holds customer names and ARR, so keep it with your own data (`my_data/` is never committed).
