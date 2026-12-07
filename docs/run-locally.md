# Run it on your own computer

The [hosted demo](https://renewal-risk-scorer.streamlit.app/) is fine for a look around on synthetic data. For your
own book, run the app on your own computer: the app only listens on this machine, the files you upload stay on
it, and nothing is sent anywhere unless you press a button that says so.

## The quick way

You need Python 3.10 or newer ([python.org](https://www.python.org/downloads/); on Windows, tick **Add python.exe
to PATH** in the installer) and the code, either with `git clone https://github.com/GlassLightLabs/renewal-risk-scorer`
or as a zip from the green **Code** button on GitHub.

| On | Do this |
|---|---|
| Mac | Double-click `start.command` (or run `./start.sh` in Terminal) |
| Windows | Double-click `start.bat` |
| Linux | `./start.sh` |

The first run sets up a private Python environment in a `.venv` folder inside the project and installs what the
app needs, which takes about a minute. Then your browser opens at http://localhost:8501. Later runs start in a few
seconds. To stop the app, close the window or press Ctrl+C.

If a Mac says `start.command` can't be opened because it came from the internet, open **System Settings**,
**Privacy & Security**, and choose **Open Anyway** (on older macOS, right-click it and choose **Open**). If it still
won't start, open Terminal in the project folder and run `bash start.sh`. If you already use [uv](https://docs.astral.sh/uv/), `uv run --extra app renewal-risk app` from the
project folder does the same as the start script.

## Let Claude set it up

If you use [Claude Code](https://claude.com/claude-code), paste this into it:

```text
Set up the renewal risk scorer from https://github.com/GlassLightLabs/renewal-risk-scorer on this computer and
start the app. Clone it into a folder called renewal-risk-scorer in my home folder, follow the repo's CLAUDE.md,
and tell me the address to open. Keep everything on this machine: don't upload my data anywhere, and don't use
any paid API.
```

The repo's [CLAUDE.md](../CLAUDE.md) tells Claude how to install and start it, where your files go (`my_data/`,
which git ignores), how to check your columns map before scoring, and which steps cost money or reach other people
so it asks you first. Once it's running, you can hand Claude an export:

```text
Here is my open renewals export: ~/Downloads/renewals.csv. Copy it into my_data, check how its columns map for the
saas profile, and tell me what's missing before you score it.
```

## Your own data

In the app, pick **Upload my exports** in the sidebar and upload a CSV of open renewals. Add a renewal history with
outcomes to train a model on your own past, or a `model.json` you trained before. Column names are matched
automatically for Salesforce and Gainsight style headers; `renewal-risk inspect my_data/renewals.csv` shows the
mapping and what's missing.

Keep your exports in `my_data/` inside the project. Git ignores that folder, along with `*_out/` output folders
and your settings file, so nothing of yours gets committed by accident.

## What stays on your computer, and what can leave

| | |
|---|---|
| Files you upload, scores, plans, drafts | Stay on your computer. The app runs at `localhost` and other machines can't reach it. (`renewal-risk app --network` opens it to your network, if you want that.) |
| Streamlit usage statistics | Off (`.streamlit/config.toml` and `renewal-risk app` both turn them off). |
| Claude features | Off unless you set `ANTHROPIC_API_KEY`. Then the **Rewrite with Claude** and **Read the notes with Claude** buttons send that account's facts or notes to Anthropic's API, as a paid call, only when you press them. |
| Data add-ons | Simulated by default. In live mode they read from your own Zendesk, HubSpot, Salesforce and the rest with your credentials, and send nothing back. |
| Zapier | The Automations tab shows what a run would send. It sends only when you enter your Catch Hook URL, tick the confirmation and press **Send**. |

## Settings

The **Settings** tab holds the numbers people most often want to change: the inflation index, the ceiling on a
price increase, the fiscal year, the commit and at-risk bars, and so on. Press **Apply** and every tab recalculates;
press **Save** and they go into `renewal-risk.settings.yaml` in the project folder, where the command line reads
them too. [settings.md](settings.md) lists them all.

## The command line

The same tools run from a terminal, which suits scheduled runs. Inside the project:

```bash
source .venv/bin/activate          # Windows: .venv\Scripts\activate
renewal-risk demo                  # the whole pipeline on synthetic data
renewal-risk score my_data/renewals.csv --profile saas --out my_data/this_week
```

## A desktop app?

We looked at shipping an installer (a Mac `.app` and a Windows `.exe`) instead of the start scripts, and decided not
to for now. Here is why, and what would change our mind.

- **It wouldn't be more private.** The app already runs only on your computer. An installer would wrap the same
  local web app in a window.
- **It would be large and slow to build.** The app needs pandas, scikit-learn, LightGBM and Streamlit, so a bundle
  with its own Python comes to several hundred megabytes, built separately for Mac (Apple chips and Intel) and
  Windows, and rebuilt for every release.
- **Unsigned installers scare people off.** macOS Gatekeeper and Windows SmartScreen warn about or block unsigned
  apps. Signing needs an Apple Developer account ($99 a year) and a Windows signing service or certificate (from
  about $10 a month to a few hundred dollars a year), plus notarization on every Mac build.
- **It adds upkeep.** Each dependency update can break a bundle in ways the tests don't catch.

The start scripts give most of the benefit: one double-click, a private local app, no terminal knowledge needed
after the first run. If a team wants an installer, the next step would be a signed Mac build with a tool such as
PyInstaller or Briefcase, tried on one team first.

## Troubleshooting

- **"python3: command not found" or "This needs Python 3.10 or newer":** install Python from python.org and run the
  script again.
- **Port 8501 is busy:** `./start.sh --port 8502` (or `start.bat --port 8502`).
- **The install stopped partway:** delete the `.venv` folder and run the script again.
- **Your columns weren't recognized:** run `renewal-risk inspect` on the file, then write a mapping file like
  `examples/mapping.yaml` and pass it with `--mapping`.
