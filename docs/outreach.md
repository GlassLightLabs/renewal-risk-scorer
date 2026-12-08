# Renewal outreach copilot

The scorer tells you which accounts need a conversation and which play to run. The outreach copilot writes the conversation's opening: the customer email behind each account's play, a follow-up, and the call or closing email after that. It drafts. It never sends.

```bash
renewal-risk outreach --demo                                        # 20 sample sequences on synthetic data, into outreach_out/
renewal-risk outreach my_renewals.csv --model model.json --top 25   # the top 25 accounts by priority, all tiers but low
renewal-risk outreach my_renewals.csv --model model.json --account A-00338 --tiers critical,high --top 10
```

In the app, open the **Outreach** tab: pick tiers and how many accounts, read any account's drafts, and download them all as CSV or Markdown.

## What you get

`outreach_out/` holds three files with the same drafts:

| File | For | What's in it |
|---|---|---|
| `outreach.md` | Reading and editing | A summary table, then per account: who it's for, why now, each touch with its date, and an internal checklist |
| `outreach.csv` | Your mail or sequence tool | One row per touch: account, tier, play, touch number, channel, send date, recipient role, subject, body, internal note |
| `outreach.json` | Code | Everything above, plus the customer-facing facts each draft was allowed to use |

Each account gets a three-touch sequence:

1. **Email 1**, dated the day you run it (the Monday, on a weekend): the play's message, one thing that's working for the customer, and an ask for a short meeting.
2. **Email 2**, a reply on the same thread a few days later: a short nudge that offers to reach someone else on their team.
3. **A call** for critical and high accounts, with the script, the voicemail fallback and the play's escalation path. Watch and low accounts get a short closing email instead.

How soon each touch lands depends on the tier: a critical account's email asks to meet "this week" and gets its follow-up two days later; a low account's asks for "the next few weeks" and waits a week. Weekend dates move to the Monday.

Here's a critical account from the demo (synthetic data):

> **To:** Pilot owner
> **Subject:** Turning the pilot into results your team keeps
>
> Hi [first name],
>
> The pilot has shown what's possible, and I want to make sure it turns into results your team keeps. Can we agree on what success looks like and pick one workflow to put into production this month?
>
> One thing worth building on: your usage runs on current models.
>
> If it's easier to talk it through, I'm happy to find 30 minutes this week.
>
> Best,
> A. Rivera

## Where the words come from

- **The message** is the play's talk track from the [playbook](playbooks.md). Talk tracks are already written in words a customer can hear, so the email and the call say the same thing. A few plays whose talk track shouldn't go in writing (a competitor evaluation, a usage collapse) have an email body of their own.
- **Who it's for** comes from the play: the economic buyer for pricing plays, the technical lead for an escalation, accounts payable for an open invoice, your remaining contacts for a lost champion. The draft names the role and leaves `[first name]` for you.
- **What's working** is the strongest customer-facing measure from the account's [QBR](qbr.md): a headline number that grew at least 3% on last quarter, or else the deck's top "what's working" item. Apology and hard-conversation plays leave this line out.
- **The signature** is the account owner from the book, or `[your name]`.

## What stays out of the email

Every draft carries an internal checklist under the customer text, marked "don't share": why now (tier, play, timing), what to keep out (late invoices, planned price increases, an experimental budget, an NPS detractor, the CSM's own read), what to attach, questions for the call, what done looks like, and the ARR, churn odds and expected loss. None of that reaches the customer text.

Two checks back that up, and run on every draft:

1. **Internal words.** Each touch, including the call script, is checked for words like churn, at risk, tier, health score, downsell, competitor, past due, price increase and escalation (the list is `internal_terms` in the YAML). A test drafts every account in every profile and fails if any draft uses one.
2. **Figures.** Every number in the customer text has to appear in the customer-facing facts for that account (the QBR deck's measures and the renewal date). A churn probability or an expected loss can't slip in.

A draft that fails either check is listed under `flagged` in the summary and counted in the app. The built-in rules drafts pass both on all five profiles.

## Claude rewrites (optional, paid)

```bash
export ANTHROPIC_API_KEY=...
renewal-risk outreach my_renewals.csv --model model.json --top 10 --claude
```

With `--claude`, or the button on the app's Outreach tab, Claude rewrites each account's first email to read more like a person wrote it to that customer. It costs one API call per account, so it's off by default. Claude sees only the customer-facing facts and the rules draft: never churn odds, tiers, alerts or the internal checklist. Its email has to keep the greeting and sign-off, stay under 170 words, pass both checks above, and raise no invoice, payment, billing or pricing change the rules draft didn't. The collections play's email is about an open invoice, so its rewrite keeps that question as the draft puts it. If it doesn't, or the call fails, the rules draft is kept and the reason is noted (`Email 1 source` in the Markdown, `source` in the CSV). The follow-up's subject line follows the new subject.

## Your own wording

The wording lives in [`outreach_templates/default.yaml`](../src/renewal_risk/outreach_templates/default.yaml). Layer your own file on top:

```bash
renewal-risk outreach my_renewals.csv --model model.json --outreach-config my_outreach.yaml
```

```yaml
settings:
  sign_off: "Cheers,"
  minutes: 20
  window:
    critical: in the next two days
  call_tiers: [critical]
  internal_terms: [churn, at risk, tier, our codename]   # replaces the built-in list
plays:
  alert:champion_left:
    to: VP of Operations
    subject: "Introducing myself ahead of your {renewal}"
    body: "I'm your new point of contact here, and I'd like to make sure the next term is set up around what your team needs."
    attach: The one-page value summary from the last QBR
```

A setting you set replaces the built-in one, except the per-tier settings (`window`, `follow_up_days`), where you can change one tier and keep the rest. A play entry you set replaces the built-in entry for that play. Everything else is kept. A play is keyed by its playbook id (`special:<key>`, `alert:<id>` or `group:<id>`). A custom play with no entry uses its talk track with a generic subject, so every play gets an email. `{account}` and `{renewal}` (for example "March 2027 renewal") are filled in. An entry can set `to`, `subject`, `body`, `proof` (false drops the "what's working" line), `minutes`, `attach` and `avoid`.

## Sending

Nothing here sends anything. Review each draft, fill in the name, and send from your own mail client or sequence tool. `outreach.csv` has one row per touch with its send date, so it maps onto a sequence's steps.
