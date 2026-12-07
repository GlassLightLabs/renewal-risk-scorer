# Zapier flows

The scorer can turn each run into events that a Zap acts on: a Slack alert when an account escalates, a CRM task when a renewal needs a plan, an expansion deal in the CRM, a Monday brief, and a worklist email for each CSM. Every event is one flat JSON object, posted to a Zapier **Catch Hook** URL, with ready-made text fields (`message`, `crm_task_subject`, `crm_task_body`, `crm_deal_*`) so a Zap needs no Formatter or code steps to read it.

Nothing here needs a Zapier account to try. `--events` writes the events to a file and sends nothing.

```bash
renewal-risk demo --events                     # demo_out/events.jsonl, nothing sent
renewal-risk zapier flows                      # the five ready-made flows
renewal-risk zapier sample --event risk.escalated
renewal-risk zapier schema --event renewal.needs_plan
```

In the app, the **Automations** tab shows the five flows with the steps for your CRM, how many events this run
would send for each, the first event as Zapier will see it, and downloads for every setup guide and this run's
events. Run on your own computer, it can also send them to your Catch Hook (the hosted demo never sends). From the
command line, `renewal-risk zapier guide --flow risk-escalation --crm HubSpot` prints one guide, and
`renewal-risk zapier guide --crm HubSpot --out guides/` writes all five.

## What fires

| Event | From | Fires when | Typical Zap |
|---|---|---|---|
| `risk.escalated` | `score`, `demo` | An account moved up into a listed tier (critical or high by default), or picked up new alerts while in one. Needs `--previous`. | Slack alert, CRM task, email to the CSM |
| `renewal.needs_plan` | `score`, `demo` | A renewal is inside 90 days above the low tier, or overdue. With `--previous`, only renewals new to that list. | CRM task due on the act-by date |
| `worklist.digest` | `score`, `demo` | One per CSM with accounts to act on in the next 30 days. | Email or Slack DM to each CSM |
| `risk.summary` | `score`, `demo` | Once per run: tiers, forecast GRR, the biggest risks, what needs a plan, what changed. | Monday post to the renewals channel |
| `expansion.ready` | `expand` | An expansion target that passed the risk gate (fix-first accounts are never sent). | Find or create the CRM deal |
| `forecast.summary` | `forecast` | Once per run: commit, most likely, best case, GRR and NRR by quarter. | Monday post or leadership email |

Each event carries the same envelope: `schema_version`, `event_type`, `event_id`, `source`, `as_of`, `generated_at`, `profile`, `profile_label` and `test`. Account events add the account's ARR, renewal date, tier, odds, expected loss, top reason, alerts, play and next step. The full field list for each event, with a description of every field, is in [src/renewal_risk/zapier/schemas/](../src/renewal_risk/zapier/schemas) (JSON Schema), and a real example of each is in [src/renewal_risk/zapier/samples/](../src/renewal_risk/zapier/samples), built from the synthetic demo.

Columns in your book that a Zap needs ride along when present: `csm_email`, `owner_email`, `crm_account_id` and `crm_owner_id`. Add others with `--event-fields`, for example `--event-fields region,crm_parent_id`.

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
   renewal-risk expand book.csv --model model.json --notify
   renewal-risk forecast book.csv --model model.json --notify
   ```

`--notify` always writes `events.jsonl` to the output folder first, so a run that fails partway still leaves every event on disk. Add `--event-types` to send only some, for example `--event-types risk.summary,worklist.digest`.

One Catch Hook can feed several Zaps if each filters on `event_type`, or you can give each Zap its own URL and run the command once per URL with `--webhook-url` and `--event-types`.

### Run it every week

The scorer runs where your data is, so schedule it there. A cron line on a server:

```
0 7 * * 1  cd /srv/renewals && renewal-risk score book.csv --model model.json --previous last/scored_accounts.csv --notify --out this_week && rm -rf last && mv this_week last
```

Or GitHub Actions: [examples/zapier/weekly-renewals.yml](../examples/zapier/weekly-renewals.yml) is a workflow to copy into your own repository's `.github/workflows/`, with the URL kept as a repository secret.

## The five flows

`renewal-risk zapier flows` lists them, and [flows.yaml](../src/renewal_risk/zapier/flows.yaml) has each one step by step in a form a script can read. App and action names are as Zapier's app pages listed them on Dec 6, 2026.

### 1. Risk escalation alert (`risk.escalated`)

1. Webhooks by Zapier, **Catch Hook**.
2. Filter by Zapier: `event_type` exactly matches `risk.escalated`; `test` is false.
3. Slack, **Send Channel Message**: channel `#renewals-at-risk`, message `{{message}}`.
4. Your CRM: create a task on the account (see [CRM tasks](#crm-tasks)), subject `{{crm_task_subject}}`, description `{{crm_task_body}}`, due `{{crm_task_due_date}}`.
5. Optional: Gmail or Microsoft Outlook, **Send Email** to `{{csm_email}}`.

From the sample: "Brightwater Clinics moved from watch to critical risk: $133k expected loss on $243k ARR, renews Jan 10, 2027. Why: Customer is evaluating a competitor. Play: Competitive defense." `escalation` says which kind it is (`tier_up` or `new_alerts`), and `new_alert_ids` lists the alerts that are new since last run.

### 2. Renewal inside 90 days with no plan (`renewal.needs_plan`)

1. Catch Hook.
2. Filter: `event_type` exactly matches `renewal.needs_plan`; `test` is false.
3. Your CRM: create a task on the account, due `{{crm_task_due_date}}`. The due date is the act-by date, or today when that has passed, so a task is never created already late.
4. Optional: Slack, **Find User by Email** with `{{csm_email}}`, then **Send Direct Message** with `{{message}}`.

Run with `--previous` so each renewal creates its task once: the event then fires only for renewals that weren't on last run's list.

### 3. Expansion target to a CRM deal (`expansion.ready`)

1. Catch Hook.
2. Filter: `event_type` exactly matches `expansion.ready`; `test` is false.
3. Your CRM: find the deal by `{{crm_deal_name}}` and create it if missing (see [CRM deals](#crm-deals)), with amount `{{crm_deal_amount}}`, close date `{{crm_deal_close_date}}`, probability `{{crm_deal_probability_pct}}` and description `{{crm_deal_description}}`.
4. Optional: Slack, **Send Channel Message** to `#expansion` with `{{message}}`.

The deal name is fixed per account and motion ("Expansion: Stonebridge Health, Seat expansion"), so the find step stops a weekly run from creating duplicates. Add `--include-care` to also send "expand with care" accounts.

### 4. Monday renewal brief (`risk.summary` and `forecast.summary`)

1. Catch Hook.
2. Paths by Zapier, or two Filters: one path for `risk.summary`, one for `forecast.summary`.
3. Slack, **Send Channel Message** to `#renewals`: `{{this_week_text}}` and `{{changes_text}}` for the risk summary; `{{headline_text}}` and `{{quarters_text}}` for the forecast.
4. Optional: email the same text to your leadership list.

### 5. Weekly worklist per CSM (`worklist.digest`)

1. Catch Hook.
2. Filter: `event_type` exactly matches `worklist.digest`; `test` is false; `csm_email` exists.
3. Gmail or Microsoft Outlook, **Send Email**: to `{{csm_email}}`, subject `{{subject}}`, body `{{items_text}}` then `{{later_text}}`.

`items` holds the same accounts as a list, for a Looping by Zapier step if you'd rather write one row per account to a sheet.

### CRM tasks

Find the account first when your book's account IDs aren't the CRM's own IDs (or carry them in a `crm_account_id` column).

| CRM | Find the account | Create the task | Fields |
|---|---|---|---|
| Salesforce | Find Record (Account) | Create Record (Task) | Subject, Comments (Description), Due Date Only, Related To ID |
| HubSpot | Find CRM Object (Companies) | Create Engagement (Task) | Subject, Body, Due date, associated company |
| Dynamics 365 CRM | Find Account | API Request (Beta), POST to `tasks` | `subject`, `description`, `scheduledend`, `regardingobjectid_account_task@odata.bind` |
| Zoho CRM | Search Module Entry (Accounts) | Create Module Entry (Tasks) | Subject, Description, Due Date, Related To |
| Pipedrive | Find Organizations | Create Activity (type Task) | Subject, Note, Due date, Organization |

Zapier's Dynamics 365 CRM app lists no task action, so that row uses its API Request action against the Dataverse `tasks` table.

### CRM deals

| CRM | Find or create | Fields |
|---|---|---|
| Salesforce | Find Record (Opportunity, by Name, create if not found) | Name, Amount, Close Date, Probability, Stage, Type, Account ID, Description |
| HubSpot | Find or Create Deal | Deal name, Amount, Close date, pipeline and stage, associated company |
| Dynamics 365 CRM | Find or Create Opportunity | Topic, Est. Revenue, Est. Close Date, Probability, Account, Description |
| Zoho CRM | Search Module Entry (Deals), then Create Module Entry | Deal Name, Amount, Closing Date, Probability, Stage, Account Name |
| Pipedrive | Find or Create Deal | Title, Value, Expected close date, Probability, Organization |

## Safety and limits

- **The Catch Hook URL is a secret.** Zapier says it is secured by obscurity, so anyone who has it can send your Zap events. The scorer never prints it (only its host) and only sends to `https` URLs. To check events really came from you, set `RENEWAL_RISK_WEBHOOK_TOKEN`; every sent event then carries a `shared_token` field (never written to `events.jsonl`), and a Filter step can require it.
- **Repeats.** `event_id` is stable for the same thing (the same account, tier and run date; the same renewal; the same expansion motion), so a Storage by Zapier or CRM search step can skip one it has already seen.
- **Volume.** A run sends at most 100 events by default (`--max-events`), summaries first, then the largest expected losses; the rest stay in `events.jsonl`. Each event is one request, so one Zap run, and filtered-out runs don't use tasks: Zapier doesn't count triggers or Filter steps as tasks.
- **Rate limits and retries.** Zapier allows 20,000 webhook requests per 5 minutes per user and answers 429 above that. The scorer retries 429, 5xx and network errors up to 4 times, waiting for Zapier's Retry-After header when it sends one and backing off otherwise (at most 60 seconds), and stops at any other 4xx, such as a deleted hook. A run that couldn't send everything exits with an error and lists what wasn't sent.
- **Zapier always answers success**, even when the Zap is off. Check the Zap's history after the first real run.

## Sharing a flow as a template

Zapier is retiring shared Zap template links on Dec 15, 2026; existing links stop working. Its replacement, guided templates, is created from a working Zap inside a Zapier account, and the person who uses one connects their own apps. That's why the flows here ship as guides and a `flows.yaml` rather than template links: build a flow once in your account from the steps above, then use Zapier's **Create a Template** to share it with your team.

## What comes from Zapier's docs, and what is a choice

From Zapier's help center and app pages (read Dec 6, 2026): Webhooks by Zapier is premium and not on the free plan; Catch Hook parses JSON and flattens nested keys; a top-level list runs the Zap once per item; the URL is secured by obscurity; the 10 MB payload and 20,000 requests per 5 minutes limits, the 429 answer and the advice to retry with backoff; that Zapier answers success even when a Zap is off; that triggers and Filter steps aren't tasks; the shared-template retirement date and guided templates; and every app and action name in the flows. The Dataverse `tasks` fields come from Microsoft's Dataverse reference.

Design choices, each a setting you can change:

| Default | Setting |
|---|---|
| Flat events, one request per event, so each Zap run is one account and needs no Looping step | built in |
| At most 100 events per run, summaries first, then by expected loss | `--max-events` |
| Escalation means moving into critical or high, or new alerts while there | `--escalate-tiers` |
| A renewal needs a plan inside 90 days above the low tier (same rule as the report) | built in, matches `this_week` |
| With `--previous`, `renewal.needs_plan` sends only renewals new to the list | run without `--previous` to send all |
| Only expansion targets are sent; "expand with care" needs `--include-care`; fix first never | `--include-care` |
| Deal close date is the renewal date for motions quoted with the renewal, otherwise 90 days out | built in |
| Deal amount is the potential ARR; probability is the finder's likelihood | built in |
| CRM task due date is the act-by date, never earlier than the run date | built in |
| 4 retries, at most 60 seconds between tries | built in |

## Other webhook tools

Nothing in the events is Zapier-only. Make, n8n, Power Automate or your own endpoint can take the same POSTs, and `events.jsonl` (one event per line) can be loaded by anything that reads JSON.
