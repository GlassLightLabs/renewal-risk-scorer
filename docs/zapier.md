# Zapier flows

Every tool in the kit can turn its results into events that a Zap acts on: a Slack or Teams alert when an account escalates, a CRM task when a renewal needs a plan or crosses a milestone, risk fields written onto the CRM account, a calendar entry for each renewal date, an expansion or win-back deal, a price increase task due on the notice date, outreach drafts waiting in the CSM's mailbox, and the Monday brief. Every event is one flat JSON object posted to a Zapier **Catch Hook**, with ready-made text fields (`message`, `crm_task_*`, `crm_deal_*`, `calendar_event_*`, `email_*`), so a Zap needs no Formatter or code steps to read it.

```mermaid
flowchart LR
    subgraph run["Your machine or a scheduled job"]
    direction TB
        c_score["renewal-risk score"]
        c_uplift["renewal-risk uplift"]
        c_outreach["renewal-risk outreach"]
        c_expand["renewal-risk expand"]
        c_forecast["renewal-risk forecast"]
        c_reasons["renewal-risk reasons"]
        c_lapsed["renewal-risk lapsed"]
    end
    subgraph zap["Zapier"]
    direction TB
        hook["Catch Hook<br/>one URL, all events"] --> filt{"Filter or Paths<br/>on event_type"}
    end
    c_score -->|"risk.summary<br/>risk.escalated<br/>risk.improved<br/>renewal.needs_plan<br/>renewal.milestone<br/>worklist.digest<br/>account.scored"| hook
    c_uplift -->|"uplift.ready"| hook
    c_outreach -->|"outreach.draft"| hook
    c_expand -->|"expansion.ready"| hook
    c_forecast -->|"forecast.summary"| hook
    c_reasons -->|"reasons.summary"| hook
    c_lapsed -->|"winback.ready"| hook
    filt --> d_chat["Slack or Microsoft Teams<br/>channel posts and DMs"]
    filt --> d_crm["Your CRM<br/>tasks, deals, risk fields"]
    filt --> d_mail["Gmail or Outlook<br/>emails and drafts"]
    filt --> d_ticket["Jira or Asana<br/>escalation tickets"]
    filt --> d_sheet["Google Sheets<br/>tracker and logs"]
    filt --> d_cal["Google Calendar or Outlook<br/>renewal dates"]
```

Nothing here needs a Zapier account to try. `--events` writes the events to a file and sends nothing.

```bash
renewal-risk demo --events                          # demo_out/events.jsonl, nothing sent
renewal-risk zapier events                          # the 13 event types
renewal-risk zapier flows                           # the 14 ready-made flows
renewal-risk zapier diagram                         # the diagram above (Mermaid); --flow <id> for one flow
renewal-risk zapier guide --flow crm-writeback --crm Salesforce
renewal-risk zapier guide --crm HubSpot --out guides/   # every flow's guide for one CRM
renewal-risk zapier sample --event renewal.milestone
renewal-risk zapier schema --event account.scored
renewal-risk zapier check demo_out/events.jsonl     # every event against the shipped schemas
```

In the app, the **Automations** tab shows the flows with the steps for your CRM, how many events this run would send for each, the first event as Zapier will see it, and downloads for every setup guide and this run's events. Run on your own computer, it can also send them to your Catch Hook (the hosted demo never sends).

## What fires

| Event | From | Fires when | Typical Zap |
|---|---|---|---|
| `risk.summary` | `score`, `demo` | Once per run: tiers, forecast GRR, the biggest risks, what needs a plan, what changed. | Monday post to the renewals channel |
| `risk.escalated` | `score`, `demo` | An account moved up into a listed tier (critical or high by default), or picked up new alerts while in one. Needs `--previous`. | Slack or Teams alert, CRM task, email to the CSM, Jira ticket for big accounts |
| `risk.improved` | `score` | An account was in a listed tier last run and is below it now. Needs `--previous`. | Save announcement, new tier on the CRM account, saves log |
| `renewal.needs_plan` | `score`, `demo` | A renewal is inside 90 days above the low tier, or overdue. With `--previous`, only renewals new to that list. | CRM task due on the act-by date |
| `renewal.milestone` | `score`, `demo` | Any renewal, any tier, crossed 120, 90, 60 or 30 days out since last run (without `--previous`: in the last 7 days). | Calendar entry for the renewal date, CRM task with that checkpoint |
| `worklist.digest` | `score`, `demo` | One per CSM with accounts to act on in the next 30 days. | Email or DM to each CSM |
| `account.scored` | `score`, `demo` | Off unless named in `--event-types`. One per account; with `--previous`, only accounts whose tier, alerts or churn odds (5 points or more) changed, plus new ones. | Risk fields on the CRM account, a tracker sheet |
| `uplift.ready` | `uplift` | A recommended increase whose notice date falls within 30 days either side of today (`--notice-window-days`). | CRM task due on the notice date |
| `outreach.draft` | `outreach` | One per drafted email: the customer-facing draft, its follow-ups and the internal brief. | Gmail or Outlook draft, never sent |
| `expansion.ready` | `expand` | An expansion target that passed the risk gate (fix-first accounts are never sent). | Find or create the CRM deal |
| `winback.ready` | `lapsed` | A lapsed support customer in the work-now play, with its reinstatement quote. | Win-back deal in the CRM |
| `forecast.summary` | `forecast` | Once per run: commit, most likely, best case, GRR and NRR by quarter. | Monday post or leadership email |
| `reasons.summary` | `reasons` | Once per run: lost ARR by root cause, the controllable share and the fix for the top cause. | CS and product leadership channel |

Each event carries the same envelope: `schema_version`, `event_type`, `event_id`, `source`, `as_of`, `generated_at`, `profile`, `profile_label` and `test`. Account events add the account's ARR, renewal date, tier, odds, expected loss, top reason, alerts, play and next step. The full field list for each event, with a description of every field, is in [src/renewal_risk/zapier/schemas/](../src/renewal_risk/zapier/schemas) (JSON Schema), and a real example of each is in [src/renewal_risk/zapier/samples/](../src/renewal_risk/zapier/samples), built from the synthetic demo by `scripts/build_zapier_kit.py`.

Columns in your book that a Zap needs ride along when present: `csm_email`, `owner_email`, `crm_account_id` and `crm_owner_id`, plus `contact_email` and `contact_name` on outreach drafts. Add others with `--event-fields`, for example `--event-fields region,crm_parent_id`.

`renewal-risk zapier check events.jsonl` checks a file of events against the shipped schemas (known type, every required field, the right types) before you point a Zap at it. It needs no JSON Schema library and exits non-zero on any problem, so it can run in CI.

## Set up

You need a Zapier plan that includes **Webhooks by Zapier**. Zapier lists it as a premium app on Professional, Team and Enterprise plans, not on the free plan.

1. In Zapier, create a Zap with the trigger **Webhooks by Zapier, Catch Hook**, and copy the URL it gives you.
2. Keep that URL out of files and shell history. Put it in an environment variable:
   ```bash
   export RENEWAL_RISK_WEBHOOK_URL='https://hooks.zapier.com/hooks/catch/...'
   ```
3. Send Zapier a sample so it learns the fields:
   ```bash
   renewal-risk zapier send-sample --event renewal.needs_plan
   ```
   Samples are marked `"test": true`, so the filter in step 4 keeps them away from your CRM.
4. Add the steps for the flow you want (below). Start every flow with a **Filter by Zapier** step: `event_type` exactly matches the event, and `test` is false.
5. Run it for real with `--notify`:
   ```bash
   renewal-risk score book.csv --model model.json --previous last_week/scored_accounts.csv --notify
   renewal-risk uplift book.csv --model model.json --notify
   renewal-risk outreach book.csv --model model.json --notify
   renewal-risk expand book.csv --model model.json --notify
   renewal-risk forecast book.csv --model model.json --notify
   renewal-risk lapsed lapsed_customers.csv --notify
   ```

`--notify` always writes `events.jsonl` to the output folder first, so a run that fails partway still leaves every event on disk. Add `--event-types` to send only some, for example `--event-types risk.summary,worklist.digest`; naming a type is also how you turn on `account.scored`.

One Catch Hook can feed several Zaps if each filters on `event_type`, or you can give each Zap its own URL and run the command once per URL with `--webhook-url` and `--event-types`.

### Run it every week

The scorer runs where your data is, so schedule it there. A cron line on a server:

```
0 7 * * 1  cd /srv/renewals && renewal-risk score book.csv --model model.json --previous last/scored_accounts.csv --notify --out this_week && rm -rf last && mv this_week last
```

Or GitHub Actions: [examples/zapier/weekly-renewals.yml](../examples/zapier/weekly-renewals.yml) is a workflow to copy into your own repository's `.github/workflows/`, with the URL kept as a repository secret.

`--previous` matters for most score flows: it is what lets `risk.escalated` and `risk.improved` fire at all, keeps `renewal.needs_plan` and `renewal.milestone` to what is new this week, and keeps `account.scored` to accounts that changed.

## The fourteen flows

`renewal-risk zapier flows` lists them, and [flows.yaml](../src/renewal_risk/zapier/flows.yaml) has each one step by step in a form a script can read. App and action names are as Zapier's app pages listed them on Dec 11, 2026. A step marked "Your CRM" uses the recipe for your CRM in [CRM recipes](#crm-recipes); `renewal-risk zapier guide --flow <id> --crm <CRM>` writes it out with your CRM's fields. In the diagrams, a dotted line is an optional step.

### 1. Risk escalation alert (`risk-escalation`)

An account moved up into critical or high, or picked up new alerts while there: post it to the renewals channel, open a CRM task for the owner, and email the CSM.

- **Event:** `risk.escalated`
- **Command:** `renewal-risk score --previous last_week/scored_accounts.csv --notify`
- **Runs:** After each scoring run (weekly is typical)

```mermaid
flowchart LR
    cmd["renewal-risk score"] -->|"risk.escalated"| hook
    hook["Webhooks by Zapier<br/>Catch Hook"]
    s1{"Filter by Zapier"}
    hook --> s1
    s2["Slack<br/>Send Channel Message<br/>or Microsoft Teams"]
    s1 --> s2
    s3["Your CRM<br/>task"]
    s2 --> s3
    s4["Gmail<br/>Send Email<br/>or Microsoft Outlook"]
    s3 -.-> s4
```

1. **Webhooks by Zapier:** Catch Hook
2. **Filter by Zapier:**
   - event_type (Text) exactly matches risk.escalated
   - test (Boolean) is false
3. **Slack:** Send Channel Message
   - **Channel:** #renewals-at-risk
   - **Message Text:** `{{message}}`
   - Or **Microsoft Teams:** Send Channel Message
4. **Your CRM:** Create a task on the account (see crm_tasks below)
   - **Subject:** `{{crm_task_subject}}`
   - **Description:** `{{crm_task_body}}`
   - **Due date:** `{{crm_task_due_date}}`
5. **Gmail (optional):** Send Email
   - **To:** `{{csm_email}}`
   - **Subject:** `{{crm_task_subject}}`
   - **Body:** `{{crm_task_body}}`
   - Or **Microsoft Outlook:** Send Email

### 2. Executive escalation ticket (`exec-escalation-ticket`)

A big account went critical: open a ticket on the escalation board so leadership, product and support see it in the tool they already work from, with the evidence and the play attached.

- **Event:** `risk.escalated`
- **Command:** `renewal-risk score --previous last_week/scored_accounts.csv --notify`
- **Runs:** After each scoring run

```mermaid
flowchart LR
    cmd["renewal-risk score"] -->|"risk.escalated"| hook
    hook["Webhooks by Zapier<br/>Catch Hook"]
    s1{"Filter by Zapier"}
    hook --> s1
    s2["Jira Software Cloud<br/>Create Issue<br/>or Asana"]
    s1 --> s2
    s3["Slack<br/>Send Channel Message<br/>or Microsoft Teams"]
    s2 -.-> s3
```

1. **Webhooks by Zapier:** Catch Hook
2. **Filter by Zapier:**
   - event_type (Text) exactly matches risk.escalated
   - test (Boolean) is false
   - risk_tier (Text) exactly matches critical
   - arr (Number) greater than 250000 (your exec threshold)
3. **Jira Software Cloud:** Create Issue
   - **Project:** your escalation project
   - **Issue type:** Task
   - **Summary:** `{{crm_task_subject}}`
   - **Description:** `{{crm_task_body}}`
   - **Due date:** `{{crm_task_due_date}}`
   - Or **Asana:** Create Task
4. **Slack (optional):** Send Channel Message
   - **Channel:** #exec-escalations
   - **Message Text:** `{{message}}`
   - Or **Microsoft Teams:** Send Channel Message

### 3. Save recorded (`save-recorded`)

An account left critical or high: say so in the channel with who gets the credit, write the new tier onto the CRM account, and log the save with the drop in expected loss.

- **Event:** `risk.improved`
- **Command:** `renewal-risk score --previous last_week/scored_accounts.csv --notify`
- **Runs:** After each scoring run

```mermaid
flowchart LR
    cmd["renewal-risk score"] -->|"risk.improved"| hook
    hook["Webhooks by Zapier<br/>Catch Hook"]
    s1{"Filter by Zapier"}
    hook --> s1
    s2["Slack<br/>Send Channel Message<br/>or Microsoft Teams"]
    s1 --> s2
    s3["Your CRM<br/>update account fields"]
    s2 --> s3
    s4["Google Sheets<br/>Create Spreadsheet Row"]
    s3 -.-> s4
```

1. **Webhooks by Zapier:** Catch Hook
2. **Filter by Zapier:**
   - event_type (Text) exactly matches risk.improved
   - test (Boolean) is false
3. **Slack:** Send Channel Message
   - **Channel:** #renewals
   - **Message Text:** `{{message}}`
   - Or **Microsoft Teams:** Send Channel Message
4. **Your CRM:** Update the account's risk fields (see crm_updates below)
   - **Renewal risk tier:** `{{risk_tier}}`
   - **Risk summary:** `{{crm_risk_summary}}`
   - **Risk updated:** `{{as_of}}`
5. **Google Sheets (optional):** Create Spreadsheet Row
   - **Spreadsheet:** Saves log
   - **Date:** `{{as_of}}`
   - **Account:** `{{account_name}}`
   - **From:** `{{previous_tier}}`
   - **To:** `{{risk_tier}}`
   - **Loss avoided:** `{{expected_loss_down}}`
   - **CSM:** `{{csm_owner}}`

### 4. Renewal inside 90 days with no plan (`renewal-needs-plan`)

A renewal entered the 90-day window above the low tier (or is overdue): open a CRM task due on the act-by date so a plan exists before the quote goes out.

- **Event:** `renewal.needs_plan`
- **Command:** `renewal-risk score --previous last_week/scored_accounts.csv --notify`
- **Runs:** After each scoring run

```mermaid
flowchart LR
    cmd["renewal-risk score"] -->|"renewal.needs_plan"| hook
    hook["Webhooks by Zapier<br/>Catch Hook"]
    s1{"Filter by Zapier"}
    hook --> s1
    s2["Your CRM<br/>task"]
    s1 --> s2
    s3["Slack<br/>Find User by Email, then Send Direct Message<br/>or Microsoft Teams"]
    s2 -.-> s3
```

1. **Webhooks by Zapier:** Catch Hook
2. **Filter by Zapier:**
   - event_type (Text) exactly matches renewal.needs_plan
   - test (Boolean) is false
3. **Your CRM:** Create a task on the account (see crm_tasks below)
   - **Subject:** `{{crm_task_subject}}`
   - **Description:** `{{crm_task_body}}`
   - **Due date:** `{{crm_task_due_date}}`
4. **Slack (optional):** Find User by Email, then Send Direct Message
   - **Email:** `{{csm_email}}`
   - **Message Text:** `{{message}}`
   - Or **Microsoft Teams:** Send Chat Message

### 5. Renewal milestones on the calendar (`renewal-milestones`)

Every renewal, any tier, as it crosses 120, 90, 60 and 30 days out: the renewal date goes on the calendar once, and each milestone opens a CRM task with what should be true by then.

- **Event:** `renewal.milestone`
- **Command:** `renewal-risk score --previous last_week/scored_accounts.csv --notify`
- **Runs:** After each scoring run (weekly; without --previous a mark counts if it fell in the last 7 days)

The checkpoints are defaults (120: who signs; 90: plan, value recap, notice terms; 60: quote out; 30: paperwork). Change MILESTONES in webhooks.py to match your process.

```mermaid
flowchart LR
    cmd["renewal-risk score"] -->|"renewal.milestone"| hook
    hook["Webhooks by Zapier<br/>Catch Hook"]
    s1{"Filter by Zapier"}
    hook --> s1
    s2["Google Calendar<br/>Find or Create Events<br/>or Microsoft Outlook"]
    s1 --> s2
    s3["Your CRM<br/>task"]
    s2 --> s3
```

1. **Webhooks by Zapier:** Catch Hook
2. **Filter by Zapier:**
   - event_type (Text) exactly matches renewal.milestone
   - test (Boolean) is false
3. **Google Calendar:** Find or Create Events
   - Search for {{calendar_event_title}}, so the renewal date is added once, not at every milestone
   - **Calendar:** the CSM's or a shared renewals calendar
   - **Summary:** `{{calendar_event_title}}`
   - **Start:** `{{calendar_event_date}}`
   - **All day:** yes
   - **Description:** `{{calendar_event_description}}`
   - Or **Microsoft Outlook:** Create Event (add a Filter on first_milestone = true so it runs once)
4. **Your CRM:** Create a task on the account (see crm_tasks below)
   - **Subject:** `{{crm_task_subject}}`
   - **Description:** `{{crm_task_body}}`
   - **Due date:** `{{crm_task_due_date}}`

### 6. Risk fields on the CRM account (`crm-writeback`)

Write each account's risk tier, churn odds, expected loss, top reason, play and act-by date onto the CRM account, so reports, list views and the account page show the same numbers as the report.

- **Event:** `account.scored`
- **Command:** `renewal-risk score --previous last_week/scored_accounts.csv --notify --event-types account.scored --max-events 1000`
- **Runs:** After each scoring run, as its own run of the command

account.scored is off unless named in --event-types. Without --previous it fires for every account, so run the first one on a small --max-events and check the Zap history. Each event is one Zap run (one task for the update, one for the find): a 600-account book is about 1,200 tasks the first time, then only changes.

```mermaid
flowchart LR
    cmd["renewal-risk score"] -->|"account.scored"| hook
    hook["Webhooks by Zapier<br/>Catch Hook"]
    s1{"Filter by Zapier"}
    hook --> s1
    s2["Your CRM<br/>update account fields"]
    s1 --> s2
```

1. **Webhooks by Zapier:** Catch Hook
2. **Filter by Zapier:**
   - event_type (Text) exactly matches account.scored
   - test (Boolean) is false
3. **Your CRM:** Update the account's risk fields (see crm_updates below)
   - **Renewal risk tier:** `{{risk_tier}}`
   - **Churn odds (%):** `{{churn_pct}}`
   - **Expected ARR loss:** `{{expected_arr_loss}}`
   - **Top risk reason:** `{{top_reason}}`
   - **Save play:** `{{save_play}}`
   - **Next step:** `{{next_step}}`
   - **Act by:** `{{act_by}}`
   - **Risk summary:** `{{crm_risk_summary}}`
   - **Risk updated:** `{{risk_updated_on}}`

### 7. Renewal tracker in Google Sheets (`sheets-tracker`)

One row per account, kept current: the sheet finance, sales and leadership can filter and chart without a CRM seat. New accounts get a row; known ones get their row updated.

- **Event:** `account.scored`
- **Command:** `renewal-risk score --previous last_week/scored_accounts.csv --notify --event-types account.scored --max-events 1000`
- **Runs:** After each scoring run

```mermaid
flowchart LR
    cmd["renewal-risk score"] -->|"account.scored"| hook
    hook["Webhooks by Zapier<br/>Catch Hook"]
    s1{"Filter by Zapier"}
    hook --> s1
    s2["Google Sheets<br/>Find or Create Row"]
    s1 --> s2
    s3["Google Sheets<br/>Update Spreadsheet Row"]
    s2 --> s3
```

1. **Webhooks by Zapier:** Catch Hook
2. **Filter by Zapier:**
   - event_type (Text) exactly matches account.scored
   - test (Boolean) is false
3. **Google Sheets:** Find or Create Row
   - Lookup column: account_id; lookup value: {{account_id}}
   - **Spreadsheet:** Renewal tracker
   - **Worksheet:** Accounts
4. **Google Sheets:** Update Spreadsheet Row
   - **Row:** the row found in the last step
   - **account_name:** `{{account_name}}`
   - **csm_owner:** `{{csm_owner}}`
   - **arr:** `{{arr}}`
   - **renewal_date:** `{{renewal_date}}`
   - **risk_tier:** `{{risk_tier}}`
   - **churn_pct:** `{{churn_pct}}`
   - **expected_arr_loss:** `{{expected_arr_loss}}`
   - **top_reason:** `{{top_reason}}`
   - **save_play:** `{{save_play}}`
   - **act_by:** `{{act_by}}`
   - **change:** `{{change}}`
   - **updated:** `{{risk_updated_on}}`

### 8. Price increase notice (`price-increase-notice`)

Each recommended increase becomes a CRM task due on the date the notice has to go out by, with the number, the reasoning and how to position it; the pricing channel and a log sheet see the same list.

- **Event:** `uplift.ready`
- **Command:** `renewal-risk uplift --notify`
- **Runs:** Monthly, or before each quarter's renewals go out

```mermaid
flowchart LR
    cmd["renewal-risk uplift"] -->|"uplift.ready"| hook
    hook["Webhooks by Zapier<br/>Catch Hook"]
    s1{"Filter by Zapier"}
    hook --> s1
    s2["Your CRM<br/>task"]
    s1 --> s2
    s3["Slack<br/>Send Channel Message<br/>or Microsoft Teams"]
    s2 -.-> s3
    s4["Google Sheets<br/>Create Spreadsheet Row"]
    s2 -.-> s4
```

1. **Webhooks by Zapier:** Catch Hook
2. **Filter by Zapier:**
   - event_type (Text) exactly matches uplift.ready
   - test (Boolean) is false
3. **Your CRM:** Create a task on the account (see crm_tasks below)
   - **Subject:** `{{crm_task_subject}}`
   - **Description:** `{{crm_task_body}}`
   - **Due date:** `{{crm_task_due_date}}`
4. **Slack (optional):** Send Channel Message
   - **Channel:** #pricing
   - **Message Text:** `{{message}}`
   - Or **Microsoft Teams:** Send Channel Message
5. **Google Sheets (optional):** Create Spreadsheet Row
   - **Spreadsheet:** Price increases
   - **Account:** `{{account_name}}`
   - **Renewal:** `{{renewal_date}}`
   - **Increase (%):** `{{uplift_pct}}`
   - **ARR added:** `{{arr_added}}`
   - **Notice by:** `{{notice_by}}`
   - **Owner:** `{{csm_owner}}`

### 9. Outreach drafts in the CSM's mailbox (`outreach-drafts`)

Each drafted email lands as a draft, addressed to the customer contact when the book has one, for the CSM to read, edit and send themselves. The internal brief (why now, what to keep out) goes to the CSM separately.

- **Event:** `outreach.draft`
- **Command:** `renewal-risk outreach --notify`
- **Runs:** Weekly, after scoring

Drafts only: never use a Send Email action on this event. A draft is created in the mailbox connected to the Zap, so each CSM runs their own copy of this Zap with the filter on their address, or one shared Zap emails the CSM the draft instead.

```mermaid
flowchart LR
    cmd["renewal-risk outreach"] -->|"outreach.draft"| hook
    hook["Webhooks by Zapier<br/>Catch Hook"]
    s1{"Filter by Zapier"}
    hook --> s1
    s2["Gmail<br/>Create Draft<br/>or Microsoft Outlook"]
    s1 --> s2
    s3["Slack<br/>Find User by Email, then Send Direct Message<br/>or Microsoft Teams"]
    s2 -.-> s3
```

1. **Webhooks by Zapier:** Catch Hook
2. **Filter by Zapier:**
   - event_type (Text) exactly matches outreach.draft
   - test (Boolean) is false
   - csm_email (Text) exactly matches your own address
3. **Gmail:** Create Draft
   - **To:** `{{contact_email}}`
   - **Subject:** `{{email_subject}}`
   - **Body:** `{{email_body}}`
   - Or **Microsoft Outlook:** Create Draft Email
4. **Slack (optional):** Find User by Email, then Send Direct Message
   - **Email:** `{{csm_email}}`
   - **Message Text:** `Draft ready for {{account_name}}. Before you send: {{internal_brief_text}}`
   - Or **Microsoft Teams:** Send Chat Message

### 10. Expansion target to a CRM deal (`expansion-to-crm`)

The expansion finder sized a target that passed the risk gate: find or create the expansion deal in the CRM with the amount, probability, close date and the evidence behind it.

- **Event:** `expansion.ready`
- **Command:** `renewal-risk expand --notify`
- **Runs:** Weekly or monthly, after the expansion finder runs

```mermaid
flowchart LR
    cmd["renewal-risk expand"] -->|"expansion.ready"| hook
    hook["Webhooks by Zapier<br/>Catch Hook"]
    s1{"Filter by Zapier"}
    hook --> s1
    s2["Your CRM<br/>deal"]
    s1 --> s2
    s3["Slack<br/>Send Channel Message<br/>or Microsoft Teams"]
    s2 -.-> s3
```

1. **Webhooks by Zapier:** Catch Hook
2. **Filter by Zapier:**
   - event_type (Text) exactly matches expansion.ready
   - test (Boolean) is false
3. **Your CRM:** Find the deal by name, create it if missing (see crm_deals below)
   - **Name:** `{{crm_deal_name}}`
   - **Amount:** `{{crm_deal_amount}}`
   - **Close date:** `{{crm_deal_close_date}}`
   - **Probability:** `{{crm_deal_probability_pct}}`
   - **Description:** `{{crm_deal_description}}`
4. **Slack (optional):** Send Channel Message
   - **Channel:** #expansion
   - **Message Text:** `{{message}}`
   - Or **Microsoft Teams:** Send Channel Message

### 11. Win-back deals for lapsed support (`win-back-deals`)

Lapsed support customers worth calling now become CRM deals priced at the reinstatement quote, with why now, the next step and what each month of waiting adds.

- **Event:** `winback.ready`
- **Command:** `renewal-risk lapsed lapsed_customers.csv --notify`
- **Runs:** Monthly

The return odds come from unvalidated default weights (the event says so in weights_note): treat the probability as a ranking until you've checked it against your own history.

```mermaid
flowchart LR
    cmd["renewal-risk lapsed"] -->|"winback.ready"| hook
    hook["Webhooks by Zapier<br/>Catch Hook"]
    s1{"Filter by Zapier"}
    hook --> s1
    s2["Your CRM<br/>deal"]
    s1 --> s2
    s3["Slack<br/>Send Channel Message<br/>or Microsoft Teams"]
    s2 -.-> s3
```

1. **Webhooks by Zapier:** Catch Hook
2. **Filter by Zapier:**
   - event_type (Text) exactly matches winback.ready
   - test (Boolean) is false
3. **Your CRM:** Find the deal by name, create it if missing (see crm_deals below)
   - **Name:** `{{crm_deal_name}}`
   - **Amount:** `{{crm_deal_amount}}`
   - **Close date:** `{{crm_deal_close_date}}`
   - **Probability:** `{{crm_deal_probability_pct}}`
   - **Description:** `{{crm_deal_description}}`
4. **Slack (optional):** Send Channel Message
   - **Channel:** #renewals
   - **Message Text:** `{{message}}`
   - Or **Microsoft Teams:** Send Channel Message

### 12. Monday renewal brief (`monday-renewal-brief`)

The week in one post: the forecast, the three biggest risks, what needs a plan and what changed since last week, plus the quarter-by-quarter commit, GRR and NRR.

- **Event:** `risk.summary and forecast.summary`
- **Command:** `renewal-risk score --previous ... --notify --event-types risk.summary; forecast --notify`
- **Runs:** Monday morning, from a scheduled job (cron or the GitHub Actions example)

```mermaid
flowchart LR
    cmd["renewal-risk score"] -->|"risk.summary and forecast.summary"| hook
    hook["Webhooks by Zapier<br/>Catch Hook"]
    s1{"Paths by Zapier or two Filters"}
    hook --> s1
    s2["Slack<br/>Send Channel Message<br/>or Microsoft Teams"]
    s1 --> s2
    s3["Gmail<br/>Send Email<br/>or Microsoft Outlook"]
    s2 -.-> s3
```

1. **Webhooks by Zapier:** Catch Hook
2. **Paths by Zapier or two Filters:**
   - event_type exactly matches risk.summary
   - event_type exactly matches forecast.summary
3. **Slack:** Send Channel Message
   - **Channel:** #renewals
   - **Message Text:** `{{this_week_text}} / {{changes_text}} or {{headline_text}} / {{quarters_text}}`
   - Or **Microsoft Teams:** Send Channel Message
4. **Gmail (optional):** Send Email
   - **To:** your leadership list
   - **Subject:** `Renewal brief, {{as_of}}`
   - **Body:** `{{message}}`
   - Or **Microsoft Outlook:** Send Email

### 13. Churn reasons digest (`churn-reasons-digest`)

Why customers left, in dollars: the top causes with an owner and a fix each, how much was controllable and how much the scorecard flagged in time, for the CS and product leadership channel.

- **Event:** `reasons.summary`
- **Command:** `renewal-risk reasons book.csv --notes notes.csv --history past.csv --notify`
- **Runs:** Monthly or quarterly, before the business review

```mermaid
flowchart LR
    cmd["renewal-risk reasons"] -->|"reasons.summary"| hook
    hook["Webhooks by Zapier<br/>Catch Hook"]
    s1{"Filter by Zapier"}
    hook --> s1
    s2["Slack<br/>Send Channel Message<br/>or Microsoft Teams"]
    s1 --> s2
    s3["Gmail<br/>Send Email<br/>or Microsoft Outlook"]
    s2 -.-> s3
```

1. **Webhooks by Zapier:** Catch Hook
2. **Filter by Zapier:**
   - event_type (Text) exactly matches reasons.summary
   - test (Boolean) is false
3. **Slack:** Send Channel Message
   - **Channel:** #cs-leadership
   - **Message Text:** `{{headline_text}}

{{causes_text}}`
   - Or **Microsoft Teams:** Send Channel Message
4. **Gmail (optional):** Send Email
   - **To:** your leadership list
   - **Subject:** `Why customers left, as of {{as_of}}`
   - **Body:** `{{headline_text}}

Top causes:
{{causes_text}}

Fix for the top cause ({{top_cause_owner}}): {{top_cause_fix}}`
   - Or **Microsoft Outlook:** Send Email

### 14. Weekly worklist per CSM (`csm-weekly-worklist`)

Each CSM gets their own list: the accounts to act on in the next 30 days, in priority order, each with its play and next step.

- **Event:** `worklist.digest`
- **Command:** `renewal-risk score --notify --event-types worklist.digest`
- **Runs:** Monday morning, before one-on-ones

```mermaid
flowchart LR
    cmd["renewal-risk score"] -->|"worklist.digest"| hook
    hook["Webhooks by Zapier<br/>Catch Hook"]
    s1{"Filter by Zapier"}
    hook --> s1
    s2["Gmail<br/>Send Email<br/>or Microsoft Outlook"]
    s1 --> s2
```

1. **Webhooks by Zapier:** Catch Hook
2. **Filter by Zapier:**
   - event_type (Text) exactly matches worklist.digest
   - test (Boolean) is false
   - csm_email exists
3. **Gmail:** Send Email
   - **To:** `{{csm_email}}`
   - **Subject:** `{{subject}}`
   - **Body:** `{{items_text}}  {{later_text}}`
   - Or **Microsoft Outlook:** Send Email

## CRM recipes

Find the account first when your book's account IDs aren't the CRM's own IDs (or carry them in a `crm_account_id` column).

### CRM tasks

Used by `risk-escalation`, `renewal-needs-plan`, `renewal-milestones` and `price-increase-notice`.

| CRM | Find the account | Create the task | Fields |
|---|---|---|---|
| Salesforce | Find Record (Object Account, field Id = {{account_id}}, or Name = {{account_name}}) | Create Record (Object Task) | Subject, Comments (Description), Due Date Only, Related To ID, Status, Priority |
| HubSpot | Find Company (by name or your account ID property) | Create Engagement (type Task) | Subject, Body, Due date, Associated company |
| Microsoft Dynamics 365 CRM | Find Account | API Request (Beta), POST to the tasks table (the app lists no task action) | subject, description, scheduledend, regardingobjectid_account_task@odata.bind |
| Zoho CRM | Find Module Entry (Module Accounts) | Create Module Entry (Module Tasks) | Subject, Description, Due Date, Related To |
| Pipedrive | Find Organizations (by name) | Create Activity (type Task) | Subject, Note, Due date, Organization |

Zapier's Dynamics 365 CRM app lists no task action, so that row uses its API Request action against the Dataverse `tasks` table.

### CRM deals

Used by `expansion-to-crm` and `win-back-deals`. The deal name is fixed per account and motion ("Expansion: Stonebridge Health, Seat expansion"; "Support reinstatement: Riverbend Ventures, Document management"), so the find step stops a weekly run from creating duplicates.

| CRM | Find | Create | Fields |
|---|---|---|---|
| Salesforce | Find Record (Object Opportunity, Name = {{crm_deal_name}}), with "create if not found" on | Create Record (Object Opportunity) | Name, Amount, Close Date, Probability, Stage, Type, Account ID, Description |
| HubSpot | Find Deal, or Find or Create Deal | Create Deal | Deal name, Amount, Close date, Pipeline and stage, Associated company |
| Microsoft Dynamics 365 CRM | Find or Create Opportunity | Create Opportunity | Topic, Est. Revenue, Est. Close Date, Probability, Account, Description |
| Zoho CRM | Find Module Entry (Module Deals, Deal Name = {{crm_deal_name}}) | Create Module Entry (Module Deals) | Deal Name, Amount, Closing Date, Probability, Stage, Account Name |
| Pipedrive | Find or Create Deal (title {{crm_deal_name}}) | Create Deal | Title, Value, Expected close date, Probability, Organization |

### Risk fields on the account

Used by `crm-writeback` and `save-recorded`. These are custom fields: create them in your CRM first (text for tier, reason, play and summary; number or percent for odds; currency for expected loss; date for act-by and updated). The names below are suggestions; use your own and map them in the Zap.

| CRM | Find the account | Update | Fields |
|---|---|---|---|
| Salesforce | Find Record (Object Account, Id = {{account_id}}, or your external ID field) | Update Record (Object Account) | Renewal_Risk_Tier__c, Churn_Odds__c, Expected_ARR_Loss__c, Top_Risk_Reason__c, Save_Play__c, Risk_Act_By__c, Risk_Summary__c, Risk_Updated__c |
| HubSpot | Find Company (by name or your account ID property) | Update Company | Renewal risk tier, Churn odds, Expected ARR loss, Top risk reason, Save play, Risk act by, Risk summary, Risk updated |
| Microsoft Dynamics 365 CRM | Find Account | Update Account | Renewal risk tier, Churn odds, Expected ARR loss, Top risk reason, Save play, Risk act by, Risk summary, Risk updated |
| Zoho CRM | Find Module Entry (Module Accounts) | Update Module Entry (Module Accounts) | Renewal Risk Tier, Churn Odds, Expected ARR Loss, Top Risk Reason, Save Play, Risk Act By, Risk Summary, Risk Updated |
| Pipedrive | Find Organizations (by name) | Update Organization | Renewal risk tier, Churn odds, Expected ARR loss, Top risk reason, Save play, Risk act by, Risk summary, Risk updated |

In Salesforce, custom fields need field-level security for the user Zapier connects as, or the update fails.

## Safety and limits

- **The Catch Hook URL is a secret.** Zapier says it is secured by obscurity, so anyone who has it can send your Zap events. The scorer never prints it (only its host) and only sends to `https` URLs. To check events really came from you, set `RENEWAL_RISK_WEBHOOK_TOKEN`; every sent event then carries a `shared_token` field (never written to `events.jsonl`), and a Filter step can require it.
- **Outreach is drafts only.** `outreach-drafts` has no send step, and an `outreach.draft` event should never feed a Send Email action: the CSM reads, edits and sends each email themselves. The internal brief (`internal_*` fields) is kept apart from the customer-facing text so it can't end up in the email.
- **Repeats.** `event_id` is stable for the same thing (the same account, tier and run date; the same renewal and milestone; the same expansion motion; the same lapsed product), so a Storage by Zapier or CRM search step can skip one it has already seen.
- **Volume.** A run sends at most 100 events by default (`--max-events`), in a fixed order: summaries first, then escalations, plans and milestones, saves, uplift, win-back, expansion, outreach, worklists and last `account.scored`, each by dollars. The rest stay in `events.jsonl`. Each event is one request, so one Zap run, and filtered-out runs don't use tasks: Zapier doesn't count triggers or Filter steps as tasks.
- **CRM writeback volume.** `account.scored` sends one event per account the first time (600 for the demo book), and each Zap run uses a task for the find and one for the update. Run the first one with a small `--max-events` and check the Zap history; after that `--previous` keeps it to accounts that changed.
- **Unvalidated weights.** `winback.ready` comes from the return-to-support forecaster, whose weights are a starting point, not fitted to real returns. Each event carries `weights_validated` and `weights_note`, and its message says so.
- **Rate limits and retries.** Zapier allows 20,000 webhook requests per 5 minutes per user and answers 429 above that. The scorer retries 429, 5xx and network errors up to 4 times, waiting for Zapier's Retry-After header when it sends one and backing off otherwise (at most 60 seconds), and stops at any other 4xx, such as a deleted hook. A run that couldn't send everything exits with an error and lists what wasn't sent.
- **Zapier always answers success**, even when the Zap is off. Check the Zap's history after the first real run.

## Sharing a flow as a template

Zapier is retiring shared Zap template links on Dec 15, 2026; existing links stop working. Its replacement, guided templates, is created from a working Zap inside a Zapier account, and the person who uses one connects their own apps. That's why the flows here ship as guides and a `flows.yaml` rather than template links: build a flow once in your account from the steps above, then use Zapier's **Create a Template** to share it with your team.

## What comes from Zapier's docs, and what is a choice

From Zapier's help center and app pages (read Dec 6 and Dec 11, 2026): Webhooks by Zapier is premium and not on the free plan; Catch Hook parses JSON and flattens nested keys; a top-level list runs the Zap once per item; the URL is secured by obscurity; the 10 MB payload and 20,000 requests per 5 minutes limits, the 429 answer and the advice to retry with backoff; that Zapier answers success even when a Zap is off; that triggers and Filter steps aren't tasks; the shared-template retirement date and guided templates; that Gmail's Create Draft puts the draft in the mailbox connected to the Zap; and every app and action name in the flows. The Dataverse `tasks` fields come from Microsoft's Dataverse reference.

Design choices, each a setting you can change:

| Default | Setting |
|---|---|
| Flat events, one request per event, so each Zap run is one account and needs no Looping step | built in |
| At most 100 events per run, in the order above, then by dollars | `--max-events` |
| Escalation means moving into critical or high, or new alerts while there; a save means leaving those tiers | `--escalate-tiers` |
| A renewal needs a plan inside 90 days above the low tier (same rule as the report) | built in, matches `this_week` |
| With `--previous`, `renewal.needs_plan` sends only renewals new to the list | run without `--previous` to send all |
| Milestones at 120, 90, 60 and 30 days, with a checkpoint for each (who signs; plan, value recap and notice terms; quote out; paperwork) | `MILESTONES` in `webhooks.py` |
| A milestone task is due a week after the run, never after the renewal date | built in |
| `account.scored` is off unless named, and with `--previous` sends only changes: new account, tier, alerts, or churn odds moved 5 points | `--event-types`, built in |
| Price increase events only when the notice date is within 30 days either side of the run; a passed notice date says to check the contract | `--notice-window-days` |
| Win-back deals only for the work-now play; amount is the reinstatement quote, close date 90 days out | built in |
| Only expansion targets are sent; "expand with care" needs `--include-care`; fix first never | `--include-care` |
| Deal close date is the renewal date for motions quoted with the renewal, otherwise 90 days out | built in |
| CRM task due date is the act-by date (or notice date), never earlier than the run date | built in |
| The executive ticket flow filters on $250k ARR | the Filter step in your Zap |
| Risk field names on the CRM account | your own custom fields |
| 4 retries, at most 60 seconds between tries | built in |

## Other webhook tools

Nothing in the events is Zapier-only. Make, n8n, Power Automate or your own endpoint can take the same POSTs, and `events.jsonl` (one event per line) can be loaded by anything that reads JSON.
