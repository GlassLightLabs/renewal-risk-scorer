"""Streamlit demo: run with `streamlit run app/streamlit_app.py` (after `pip install -e ".[app]"`).

Works on synthetic data out of the box, or on your own exports: upload a book of open renewals, and either
a renewal history to train on or a model.json from `renewal-risk train`.
"""

from __future__ import annotations

import io
import sys
import tempfile
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

try:
    import renewal_risk  # noqa: F401
except ImportError:  # hosted demo: run from a clone without installing the package
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from renewal_risk.changes import headline as changes_headline
from renewal_risk.config import list_profiles, load_config
from renewal_risk.expansion import expansion_markdown, find_expansion
from renewal_risk.expansion import plan_table as expansion_table
from renewal_risk.forecast import (
    CATEGORY_LABELS,
    REP_CALL_FIELD,
    account_table,
    build_forecast,
    call_note,
    expansion_from_plan,
    forecast_markdown,
    load_forecast_config,
    quarter_table,
    simulated_rep_calls,
)
from renewal_risk.ingest import ingest
from renewal_risk.model import RiskModel, train
from renewal_risk.narrate import narrate_one
from renewal_risk.outreach import (
    build_outreach,
    draft_markdown,
    load_outreach_config,
    outreach_csv,
    outreach_markdown,
    rewrite_with_claude,
)
from renewal_risk.pipeline import RENEWAL_WINDOWS, ScoreResult, score
from renewal_risk.qbr import QbrError, build_qbr, prep_markdown, qbr_html, qbr_markdown, validate_history
from renewal_risk.reasons import (
    GROUP_LABELS,
    analyze_reasons,
    claude_available,
    estimate_calls,
    load_notes,
    lost_renewals,
    reasons_markdown,
    score_lost,
)
from renewal_risk.reasons import account_table as reasons_accounts
from renewal_risk.reasons import note_table as reasons_notes
from renewal_risk.report import accounts_table, markdown_report
from renewal_risk.sources import DataSource, SourceError, SourceRun, apply_sources, discover
from renewal_risk.synth import generate_book, generate_history, generate_quarterly_history
from renewal_risk.uplift import load_uplift_config, plan_table, plan_uplift, uplift_markdown
from renewal_risk.worklists import worklists_markdown

st.set_page_config(page_title="Renewal Risk Scorer", layout="wide")


@st.cache_resource(show_spinner="Training on synthetic renewal history...")
def demo_model(profile: str, as_of: date) -> RiskModel:
    hist, _ = ingest(generate_history(4000, profile=profile, as_of=as_of), as_of=as_of, require_outcome=True)
    return train(hist, load_config(profile))


@st.cache_data(show_spinner="Scoring last year's lost renewals...")
def demo_lost(profile: str, as_of: date) -> pd.DataFrame:
    hist, _ = ingest(generate_history(4000, profile=profile, as_of=as_of), as_of=as_of, require_outcome=True)
    return score_lost(lost_renewals(hist, as_of), load_config(profile))


@st.cache_data(show_spinner=False)
def demo_book(profile: str, as_of: date) -> pd.DataFrame:
    return generate_book(600, profile=profile, as_of=as_of)


def push_label(effect: float) -> str:
    """How hard a driver pushes churn risk up, in words a rep reads rather than log-odds."""
    size = abs(float(effect))
    return "raises risk a lot" if size >= 1.0 else "raises risk" if size >= 0.4 else "raises risk a little"


def money(x: float) -> str:
    return f"${x / 1e6:,.2f}M" if abs(x) >= 1e6 else f"${x / 1e3:,.0f}k"


def sidebar() -> tuple[str, date, int, str]:
    st.sidebar.title("Renewal Risk Scorer")
    profiles = list_profiles()
    names = list(profiles)
    profile = st.sidebar.selectbox(
        "Industry profile", names, index=names.index("ai_usage"), format_func=lambda p: load_config(p).label
    )
    st.sidebar.caption(profiles[profile])
    as_of = st.sidebar.date_input("As of", value=date.today())
    horizon = st.sidebar.slider("GRR forecast window (days)", 30, 365, 180, step=30)
    source = st.sidebar.radio("Data", ["Synthetic demo", "Upload my exports"])
    return profile, as_of, horizon, source


def load_inputs(profile: str, as_of: date, source: str) -> tuple[pd.DataFrame, RiskModel | None, object]:
    if source == "Synthetic demo":
        book, report = ingest(demo_book(profile, as_of), as_of=as_of)
        return book, demo_model(profile, as_of), report
    book_file = st.sidebar.file_uploader("Open renewals (CSV)", type="csv")
    hist_file = st.sidebar.file_uploader("Renewal history with outcomes (CSV, optional)", type="csv")
    model_file = st.sidebar.file_uploader("Or a trained model.json (optional)", type="json")
    if book_file is None:
        st.info(
            "Upload a CSV of open renewals. Column names are matched automatically (Salesforce and "
            "Gainsight style headers work); `renewal-risk inspect` shows the mapping."
        )
        st.stop()
    book, report = ingest(io.BytesIO(book_file.getvalue()), as_of=as_of)  # type: ignore[arg-type]
    model = None
    if model_file is not None:
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
            tmp.write(model_file.getvalue())
        model = RiskModel.load(Path(tmp.name))
    elif hist_file is not None:
        hist, _ = ingest(io.BytesIO(hist_file.getvalue()), as_of=as_of, require_outcome=True)  # type: ignore[arg-type]
        with st.spinner("Training on your renewal history..."):
            model = train(hist, load_config(profile))
    else:
        st.warning("No history or model uploaded: risk comes from the scorecard alone, uncalibrated.")
    return book, model, report


def _secret_defaults(name: str) -> dict[str, str]:
    """Settings from .streamlit/secrets.toml ([zendesk] subdomain=..., email=..., api_token=...), if any."""
    try:
        return {str(k): str(v) for k, v in dict(st.secrets.get(name, {})).items()}
    except Exception:  # no secrets file is the normal case
        return {}


def addon_settings(src: DataSource, demo: bool, on: bool | None = None) -> dict[str, object] | None:
    """Draw one add-on's settings from its declared fields. Returns its config, or None when it is off."""
    name = src.name
    if not st.checkbox(f"Use {src.label}", value=demo if on is None else on, key=f"{name}_on", help=src.description):
        return None
    if src.supports_simulation and st.toggle(
        "Simulated demo data", value=demo, key=f"{name}_sim", help="No account or credentials needed."
    ):
        return {"simulate": True}
    saved = _secret_defaults(name)
    cfg: dict[str, object] = {}
    for f in src.fields:
        key = f"{name}_{f.name}"
        default = saved.get(f.name, "" if f.default is None else str(f.default))
        if f.kind == "choice" and f.choices:
            plain = [c for c in f.choices if not c.endswith(":")]
            options = plain + (["custom field"] if len(plain) < len(f.choices) else [])
            picked = st.selectbox(f.label, options, key=key, help=f.help)
            if picked == "custom field":
                field_key = st.text_input("Organization field key", key=f"{key}_field", placeholder="sfdc_account_id")
                cfg[f.name] = f"field:{field_key.strip()}" if field_key.strip() else "auto"
            else:
                cfg[f.name] = picked
        else:
            cfg[f.name] = st.text_input(
                f.label, value=default, key=key, help=f.help, type="password" if f.secret else "default"
            )
    missing = [f.label for f in src.fields if f.required and not str(cfg.get(f.name) or "").strip()]
    if missing:
        st.caption(f"Add {', '.join(missing)} to use {src.label}.")
        return None
    if st.button("Test connection", key=f"{name}_test"):
        try:
            st.success(src.test_connection(cfg))
        except SourceError as err:
            st.error(str(err))
    return cfg


def addons_panel(demo: bool) -> dict[str, dict[str, object]]:
    sources, problems = discover()
    chosen: dict[str, dict[str, object]] = {}
    with st.sidebar.expander("Data add-ons", expanded=False):
        st.caption("Pull signals from other tools into the book before scoring. Read-only.")
        for name, cls in sorted(sources.items()):
            # A demo opens with one CRM (HubSpot); the other CRMs are there to switch on, simulated.
            cfg = addon_settings(cls(), demo, on=demo and getattr(cls, "in_demo", True))
            if cfg is not None:
                chosen[name] = cfg
        for p in problems:
            st.warning(p)
    return chosen


@st.cache_data(ttl=900, show_spinner="Reading data add-ons...")
def run_addons(
    book: pd.DataFrame, sources: dict[str, dict[str, object]], as_of: date
) -> tuple[pd.DataFrame, SourceRun]:
    # Cached for 15 minutes so moving around the app doesn't re-read Zendesk (and hit its rate limit).
    return apply_sources(book, sources, as_of=as_of)


def addons_report(run: SourceRun, book: pd.DataFrame) -> None:
    if not run.results and not run.errors:
        st.caption("No data add-ons in use. Turn one on under Data add-ons in the sidebar.")
        return
    for res in run.results:
        st.success(res.summary())
        for w in res.warnings:
            st.caption(w)
        if res.unmatched_accounts:
            with st.expander(f"{len(res.unmatched_accounts)} accounts not found in {res.source}"):
                st.caption(
                    "These keep the values from your export. To match them, set the organization's external ID "
                    "to the account ID, or try another 'Match organizations by' setting."
                )
                cols = [c for c in ("account_id", "account_name", "arr", "renewal_date") if c in book.columns]
                missing = book[book["account_id"].astype(str).isin(res.unmatched_accounts)][cols]
                st.dataframe(
                    missing.sort_values("arr", ascending=False) if "arr" in cols else missing,
                    hide_index=True,
                    width="stretch",
                    column_config={"arr": st.column_config.NumberColumn("ARR", format="$%d")},
                )
    for name, err in run.errors.items():
        st.error(f"{name}: not used. {err}")


def kpis(r: ScoreResult) -> None:
    s, fc = r.summary, r.forecast
    c = st.columns(5)
    c[0].metric("ARR in book", money(s["total_arr"]), f"{s['accounts']} accounts", delta_color="off")
    c[1].metric("Expected ARR loss", money(s["expected_arr_loss"]))
    if fc.get("accounts"):
        c[2].metric(
            f"Expected GRR, next {fc['horizon_days']}d",
            f"{fc['expected_grr']:.1%}",
            f"P10 {fc['grr_p10']:.1%} to P90 {fc['grr_p90']:.1%}",
            delta_color="off",
        )
    t = s["accounts_by_tier"]
    c[3].metric("Critical / high", f"{t.get('critical', 0)} / {t.get('high', 0)}")
    c[4].metric("Watermelons", s["watermelons"], help="Green on the scorecard, high risk in the model")


def priority_tab(r: ScoreResult) -> None:
    table = accounts_table(r)
    tiers = st.multiselect("Tier", ["critical", "high", "watch", "low"], default=["critical", "high", "watch"])
    owners = sorted(table["csm_owner"].dropna().unique()) if "csm_owner" in table else []
    owner = st.selectbox("CSM", ["All", *owners])
    windows = st.multiselect(
        "Renews",
        [w for w, _ in RENEWAL_WINDOWS],
        default=[w for w, _ in RENEWAL_WINDOWS],
        help="Split a long tier into lists you can work: inside 90 days first",
    )
    view = table[table["risk_tier"].isin(tiers)]
    if "renewal_window" in view:
        view = view[view["renewal_window"].isin(windows)]
    if owner != "All":
        view = view[view["csm_owner"] == owner]
    cols = [
        "rank",
        "act_by",
        "account_name",
        "arr",
        "days_to_renewal",
        "risk_tier",
        "renewal_window",
        "tier_reason",
        "churn_probability",
        "contraction_probability",
        "expected_arr_loss",
        "health_score",
        "health_band",
        "watermelon",
        "top_reason",
        "save_play",
    ]
    st.dataframe(
        view[[c for c in cols if c in view]],
        hide_index=True,
        width="stretch",
        column_config={
            "churn_probability": st.column_config.ProgressColumn("Churn", format="%.0f%%", min_value=0, max_value=1),
            "contraction_probability": st.column_config.NumberColumn("Downsell", format="%.2f"),
            "arr": st.column_config.NumberColumn("ARR", format="$%d"),
            "expected_arr_loss": st.column_config.NumberColumn("Exp. loss", format="$%d"),
            "act_by": st.column_config.TextColumn(
                "Act by", help="When work on this renewal should start; today's date means start now"
            ),
        },
    )
    st.download_button("Download scored accounts (CSV)", table.to_csv(index=False), "scored_accounts.csv")
    st.download_button("Download report (Markdown)", markdown_report(r), "report.md")
    st.download_button(
        "Download CSM worklists (Markdown)",
        worklists_markdown(r),
        "worklists.md",
        help="Each CSM's accounts to act on in the next 30 days, with plays and next steps",
    )


SUPPORT_FIELDS = {
    "tickets_90d": ("Tickets (90d)", "{:.0f}"),
    "tickets_90d_prior": ("Previous 90d", "{:.0f}"),
    "tickets_per_100_seats": ("Per 100 seats", "{:.1f}"),
    "p1_tickets_90d": ("Urgent", "{:.0f}"),
    "csat": ("CSAT", "{:.0f}%"),
    "ticket_reopen_rate_pct": ("Reopened", "{:.0f}%"),
    "ticket_resolution_hours": ("Median fix", "{:.0f} h"),
}


def support_panel(book: pd.DataFrame, account_id: object, run: SourceRun) -> None:
    """The account's support signals, with where they came from."""
    rows = book[book["account_id"].astype(str) == str(account_id)]
    if rows.empty:
        return
    rec = rows.iloc[0]
    shown = [(label, fmt.format(rec[k])) for k, (label, fmt) in SUPPORT_FIELDS.items() if k in rec and pd.notna(rec[k])]
    if not shown:
        return
    origin = "your export"
    for res in run.results:
        if str(account_id) not in res.unmatched_accounts and res.matched_accounts:
            origin = res.source + (" (simulated)" if res.simulated else "")
    st.subheader("Support")
    st.caption(f"From {origin}")
    cols = st.columns(min(4, len(shown)))
    for i, (label, value) in enumerate(shown):
        cols[i % len(cols)].metric(label, value)


def play_panel(row: pd.Series) -> None:
    """The account's play from the playbook: what to do, who leads, what to say and when it's done."""
    motion = row.get("play_motion") or ""
    st.subheader(f"Play: {row['save_play']}")
    st.caption(" · ".join(x for x in (motion, row["play_owner"], row["play_timing"]) if x))
    for step in row["play_actions"]:
        st.markdown(f"1. {step}")
    if row.get("play_cadence"):
        st.markdown(f"**Cadence:** {row['play_cadence']}. {row.get('play_escalation') or ''}".rstrip())
    if row.get("play_talk_track"):
        st.markdown("**Talk track**")
        st.info(row["play_talk_track"])
    if row.get("play_exit_criteria"):
        st.markdown(f"**Done when:** {row['play_exit_criteria']}")
    if row.get("supporting_plays"):
        st.caption("Also run: " + "; ".join(row["supporting_plays"]))


def plays_panel(plays: list[dict]) -> None:
    """Plays to staff across the book, by primary play, largest expected loss first."""
    st.subheader("Plays to run")
    if not plays:
        st.caption("Every account is in the low tier: business as usual.")
        return
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Play": p["play"],
                    "Owner": p["owner"],
                    "Accounts": p["accounts"],
                    "By tier": ", ".join(f"{t} {n}" for t, n in p["by_tier"].items()),
                    "ARR": p["arr"],
                    "Expected loss": p["expected_arr_loss"],
                }
                for p in plays
            ]
        ),
        hide_index=True,
        width="stretch",
        column_config={
            "ARR": st.column_config.NumberColumn("ARR", format="$%d"),
            "Expected loss": st.column_config.NumberColumn("Expected loss", format="$%d"),
        },
    )
    st.caption("Accounts above the low tier. Each account's tier sets how hard to run its play.")


def qbr_panel(r: ScoreResult, book: pd.DataFrame, account_id: str, history: pd.DataFrame | None, demo: bool) -> None:
    st.subheader("QBR")
    st.caption(
        "A ready-to-present quarterly business review for this account, plus an internal prep sheet. The deck "
        "shows only customer-friendly measures; risk, alerts and the play stay in the prep sheet."
    )
    try:
        q = build_qbr(r, book, account_id, history=history, note="Prepared from synthetic sample data" if demo else "")
    except QbrError as exc:
        st.error(f"Couldn't build the QBR: {exc}")
        return
    slug = q.slug
    st.download_button("Download QBR deck (HTML, print to PDF)", qbr_html(q), f"{slug}_qbr.html", mime="text/html")
    st.download_button("Download QBR deck (Markdown)", qbr_markdown(q), f"{slug}_qbr.md")
    st.download_button("Download prep sheet (internal)", prep_markdown(q), f"{slug}_prep.md")
    if q.opportunities:
        st.caption("The deck raises: " + ", ".join(m["label"] for m in q.opportunities))


def account_tab(
    r: ScoreResult, book: pd.DataFrame, run: SourceRun, history: pd.DataFrame | None = None, demo: bool = False
) -> None:
    a = r.accounts
    labels = (a["rank"].astype(str) + ". " + a["account_name"].fillna(a["account_id"])).tolist()
    pick = st.selectbox("Account", range(len(a)), format_func=lambda i: labels[i])
    row = a.iloc[pick]
    c = st.columns(4)
    c[0].metric("ARR", money(row["arr"]))
    c[1].metric(
        "Churn risk",
        f"{row['churn_probability']:.0%}",
        # The downsell odds are a flat default until a contraction model is trained; hide them then.
        f"downsell {row['contraction_probability']:.0%}" if r.summary.get("downsell_modeled", True) else None,
        delta_color="off",
    )
    c[2].metric(
        "Health",
        f"{row['health_score']:.0f} ({row['health_band']})",
        f"confidence {row['confidence']}",
        delta_color="off",
    )
    c[3].metric("Days to renewal", f"{row['days_to_renewal']:.0f}", row["risk_tier"], delta_color="off")
    if row["watermelon"]:
        st.warning("Watermelon: the scorecard is green, but the model sees risk it is missing.")
    if row.get("tier_reason") == "large expected loss":
        st.info(
            f"In the {row['risk_tier']} tier for its size: about ${row['expected_arr_loss']:,.0f} of expected loss "
            "puts it among the biggest dollar risks in the book, even though its churn odds alone would rank lower."
        )
    if row.get("tier_reason") == "likely downsell":
        st.info(
            f"In the {row['risk_tier']} tier for a likely downsell: about ${row['expected_downsell']:,.0f} "
            "of this renewal is at risk of shrinking, even though losing the account is unlikely."
        )
    left, right = st.columns(2)
    with left:
        st.subheader("Why")
        for d in row["risk_drivers"]:
            src = f", from {d['source']}" if d.get("source") else ""
            st.markdown(f"- **{d['label']}**: {d['value']}  ({push_label(d['effect'])}{src})")
        for al in row["alerts"]:
            src = f" _(from {al['source']})_" if al.get("source") else ""
            st.markdown(f"- :red[{al['severity']}] {al['message']}{src}")
        if row["protective_factors"]:
            st.caption(
                "Working in their favor: " + "; ".join(f"{d['label']}: {d['value']}" for d in row["protective_factors"])
            )
        groups = {g.label: row.get(f"{g.name}_score") for g in r.config.groups}
        st.bar_chart(pd.Series(groups, name="Group score").dropna(), horizontal=True)
    with right:
        play_panel(row)
        support_panel(book, row["account_id"], run)
        if st.button("Write account brief"):
            brief = narrate_one(row)
            st.markdown(f"**{brief['headline']}**")
            st.markdown("\n".join(f"- {w}" for w in brief["why_at_risk"]))
            st.markdown("\n".join(f"1. {s['action']} ({s['owner']}, {s['when']})" for s in brief["save_plan"]))
            st.info(brief["talk_track"])
            if brief.get("done_when"):
                st.markdown(f"**Done when:** {brief['done_when']}")
            st.caption(f"Source: {brief.get('source')}" + (f" ({brief['note']})" if brief.get("note") else ""))
        qbr_panel(r, book, str(row["account_id"]), history, demo)


def outreach_tab(r: ScoreResult, book: pd.DataFrame, demo: bool) -> None:
    st.caption(
        "The customer email behind each account's play: a first email, a follow-up, then a call for critical and "
        "high accounts or a closing email for the rest. Nothing is sent from here. Each draft is checked for "
        "internal words (churn, tier, discount...) and for any figure the customer couldn't recognize. "
        "Wording: outreach_templates/default.yaml; see docs/outreach.md."
    )
    tiers = st.multiselect(
        "Tiers", ["critical", "high", "watch", "low"], default=["critical", "high", "watch"], key="outreach_tiers"
    )
    top = st.slider("Accounts (by priority)", 5, 100, 20, key="outreach_top")
    if not tiers:
        st.info("Pick at least one tier.")
        return
    note = "Drafted from synthetic sample data" if demo else ""
    plan = build_outreach(r, book, top=top, tiers=tiers, note=note)
    s = plan.summary
    c = st.columns(4)
    c[0].metric("Accounts", s["accounts"])
    c[1].metric("Emails", s["touches"] - s["calls"])
    c[2].metric("Calls", s["calls"])
    c[3].metric("Drafts flagged", sum(bool(v) for v in s["flagged"].values()), help="Internal word or unknown figure")
    if not plan.drafts:
        st.info("No accounts in those tiers.")
        return
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Account": d.account_name,
                    "Tier": d.risk_tier,
                    "Play": d.play,
                    "To": d.to,
                    "First email": d.email.send_on,
                    "Subject": d.email.subject,
                }
                for d in plan.drafts
            ]
        ),
        hide_index=True,
    )
    names = [f"{d.account_name} ({d.risk_tier})" for d in plan.drafts]
    i = st.selectbox("Read the drafts", range(len(names)), format_func=lambda k: names[k], key="outreach_account")
    draft = plan.drafts[i]
    if claude_available() and st.button("Rewrite the first email with Claude (one paid API call)"):
        draft = rewrite_with_claude(draft, load_outreach_config())
        if draft.note:
            st.warning(draft.note)
    st.markdown(draft_markdown(draft))
    st.download_button("Download every draft (CSV, one row per touch)", outreach_csv(plan), "outreach.csv", "text/csv")
    st.download_button("Download every draft (Markdown)", outreach_markdown(plan), "outreach.md", "text/markdown")


def changes_panel(ch: dict) -> None:
    st.subheader("What changed since the last run")
    st.markdown(changes_headline(ch, money))
    rows = [
        {
            "Account": m["account"],
            "Rank": m["rank"],
            "Was": m["from"],
            "Now": m["to"],
            "Exp. loss": m["expected_arr_loss"],
        }
        for m in ch["tier_moves_up"] + ch["tier_moves_down"]
    ]
    if rows:
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            width="stretch",
            column_config={"Exp. loss": st.column_config.NumberColumn(format="$%d")},
        )
    for x in ch["new_alerts"]:
        st.markdown(f"- **{x['account']}** (#{x['rank']}): new alerts\n" + "".join(f"  - {m}\n" for m in x["alerts"]))


def portfolio_tab(r: ScoreResult) -> None:
    if r.summary.get("changes"):
        changes_panel(r.summary["changes"])
    st.subheader("What is driving risk across the book")
    d = r.drivers.head(12)
    st.bar_chart(d.set_index("driver")["share_of_risk"], horizontal=True)
    plays_panel(r.summary.get("plays") or [])
    st.subheader("Watermelons")
    wm = r.accounts[r.accounts["watermelon"]]
    if len(wm):
        st.dataframe(
            accounts_table(r).loc[
                wm.index,
                ["account_name", "arr", "days_to_renewal", "health_score", "model_churn_probability", "risk_drivers"],
            ],
            hide_index=True,
            width="stretch",
        )
    else:
        st.caption("None in this book.")
    plan_size_panel(r.summary.get("by_plan_size") or [])


def plan_size_panel(bands: list[dict]) -> None:
    has_bench = any("benchmark_grr" in b for b in bands)
    if len(bands) < 2 and not has_bench:
        return
    st.subheader("Retention by plan size")
    table = pd.DataFrame(
        [
            {
                "Monthly spend": b["band"],
                "Accounts": b["accounts"],
                "ARR": money(b["arr"]),
                "Expected loss": money(b["expected_arr_loss"]),
                "Expected GRR": f"{b['expected_grr']:.0%}" if b["expected_grr"] is not None else "n/a",
                **({"AI-native median GRR": f"{b['benchmark_grr']:.0%}"} if has_bench else {}),
            }
            for b in bands
        ]
    )
    st.dataframe(table, hide_index=True, width="stretch")
    if has_bench:
        st.caption(
            "Benchmark: median GRR for AI-native products by monthly spend (ChartMogul, December 2025). "
            "Small self-serve plans churn far faster than committed spend, so read each band on its own."
        )


def uplift_tab(r: ScoreResult, book: pd.DataFrame, model: RiskModel | None) -> None:
    default = load_uplift_config()
    index = st.number_input(
        "Inflation index for the base (%)",
        value=float(default.index_pct),
        step=0.1,
        key="uplift_index",
        help=f"Default: {default.index_label}. Every rule is in uplift_rules/default.yaml; see docs/uplift.md.",
    )
    plan = plan_uplift(r, book, load_uplift_config(index_pct=index), model)
    s, ba = plan.summary, plan.summary["by_action"]
    c = st.columns(4)
    c[0].metric("ARR added", money(s["arr_added"]), help="If every recommendation lands")
    c[1].metric("After churn risk", money(s["risk_adjusted_arr_added"]))
    c[2].metric("Accounts raised", f"{s['accounts_raised']}", help=f"Average {s['avg_uplift_raised_pct']:.1f}%")
    c[3].metric("Held flat", f"{ba['hold']['accounts'] + ba['locked']['accounts']}")
    mc = s["model_check"]
    st.caption(
        f"Index base {plan.config.base_pct:g}%. Model check: "
        + (f"lowered {mc['lowered']} increases." if mc["used"] else f"not run ({mc['why_not']}).")
    )
    if "planned" in s:
        p = s["planned"]
        st.info(
            f"Planned increases add {money(p['arr_added'])} against {money(p['recommended_arr_added'])} recommended. "
            f"{p['above_cap']} break a contract cap and {p['above_risk']} are above what the account's risk supports."
        )
    st.subheader("Why accounts were held flat or kept to the index")
    st.dataframe(
        pd.DataFrame(
            [{"Reason": k, "Accounts": v["accounts"], "ARR": money(v["arr"])} for k, v in s["held_reasons"].items()]
        ),
        hide_index=True,
    )
    st.subheader("Plan by account")
    table = plan_table(plan)
    actions = st.multiselect("Action", sorted(table["action"].unique()), key="uplift_actions")
    shown = table[table["action"].isin(actions)] if actions else table
    st.dataframe(
        shown[["account_name", "risk_tier", "arr", "planned_uplift_pct", "action", "uplift_pct", "arr_added"]],
        hide_index=True,
    )
    names = shown["account_name"].tolist()
    if names:
        pick = st.selectbox("Why this number", names, key="uplift_account")
        row = plan.accounts[plan.accounts["account_name"] == pick].iloc[0]
        st.markdown(f"**{row['action_label']}: {row['uplift_pct']:.1f}%.** {row['rationale']}")
        st.markdown(f"**How to position it.** {row['position']}")
        if row["multi_year_offer"]:
            st.markdown(f"**Alternative offer.** {row['multi_year_offer']}")
        for chk in row["checks"]:
            st.warning(chk)
    st.download_button("Download the plan (CSV)", table.to_csv(index=False), "uplift_plan.csv", "text/csv")
    st.download_button("Download the summary (Markdown)", uplift_markdown(plan), "uplift_plan.md", "text/markdown")


def expansion_tab(r: ScoreResult, book: pd.DataFrame) -> None:
    plan = find_expansion(r, book)
    s, bs = plan.summary, plan.summary["by_status"]
    c = st.columns(4)
    c[0].metric("Expected expansion", money(s["expected_arr"]), help="Potential x likelihood, targets and care")
    c[1].metric("Potential", money(s["potential_arr"]))
    c[2].metric("Accounts to expand", f"{bs['target']['accounts'] + bs['care']['accounts']}")
    c[3].metric(
        "Fix first", f"{bs['fix_first']['accounts']}", help="Expansion signals on accounts at risk of not renewing"
    )
    nrr = s["nrr"]
    if nrr["expected_nrr"] is not None:
        st.caption(
            f"Expected GRR {nrr['expected_grr']:.1%} on this book; with the expected expansion on accounts that "
            f"renew, NRR {nrr['expected_nrr']:.1%}, before price increases. The Forecast tab adds both by quarter. "
            "Rules: expansion_rules/default.yaml; see docs/expansion.md."
        )
    if bs["fix_first"]["accounts"]:
        st.info(
            f"{bs['fix_first']['accounts']} accounts show expansion signals but may not renew: "
            f"{money(s['held_back_potential_arr'])} potential is kept out of the pipeline until the save play works."
        )
    st.subheader("Expansion by motion")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Motion": v["label"],
                    "Accounts": v["accounts"],
                    "Potential": money(v["potential_arr"]),
                    "Expected": money(v["expected_arr"]),
                    "Fix first": v["fix_first_accounts"],
                }
                for v in sorted(s["by_motion"].values(), key=lambda x: -x["expected_arr"])
            ]
        ),
        hide_index=True,
    )
    st.subheader("Expansion targets")
    table = expansion_table(plan)
    statuses = st.multiselect("Status", sorted(table["status"].unique()), key="expansion_status")
    shown = table[table["status"].isin(statuses)] if statuses else table
    st.dataframe(
        shown[
            [
                "rank",
                "account_name",
                "status",
                "risk_tier",
                "motion",
                "arr",
                "potential_arr",
                "likelihood",
                "expected_arr",
            ]
        ],
        hide_index=True,
    )
    names = shown["account_name"].tolist()
    if names:
        pick = st.selectbox("Why, and the play", names, key="expansion_account")
        row = plan.accounts[plan.accounts["account_name"] == pick].iloc[0]
        st.markdown(f"**{row['status_label']}: {row['motion_label']}.** {row['why']}")
        st.markdown(f"**Play: {row['play']}** ({row['play_owner']}). {row['timing']}")
        st.markdown("\n".join(f"{i}. {step}" for i, step in enumerate(row["play_steps"], 1)))
        for cav in row["caveats"]:
            st.warning(cav)
    st.download_button("Download the targets (CSV)", table.to_csv(index=False), "expansion_plan.csv", "text/csv")
    st.download_button(
        "Download the summary (Markdown)", expansion_markdown(plan), "expansion_plan.md", "text/markdown"
    )


def forecast_tab(r: ScoreResult, book: pd.DataFrame, model: RiskModel | None, demo: bool) -> None:
    month = st.selectbox(
        "Fiscal year starts in",
        range(1, 13),
        format_func=lambda m: date(2000, m, 1).strftime("%B"),
        key="forecast_fy",
        help="Every rule is in forecast_rules/default.yaml; see docs/forecast.md.",
    )
    if demo and REP_CALL_FIELD not in book.columns:
        calls = pd.DataFrame({"account_id": r.accounts["account_id"], REP_CALL_FIELD: simulated_rep_calls(r.accounts)})
        book = book.merge(calls, on="account_id", how="left")
    with_expansion = st.checkbox(
        "Count the Expansion tab's pipeline",
        value=True,
        key="forecast_expansion",
        help="Targets and expand-with-care accounts at their likelihood, weighted by the odds the account renews. "
        "Fix-first accounts stay out.",
    )
    plan = plan_uplift(r, book, load_uplift_config(), model)
    expansion = expansion_from_plan(find_expansion(r, book)) if with_expansion else None
    fc = build_forecast(
        r,
        book,
        uplift=plan,
        model=model,
        expansion=expansion,
        config=load_forecast_config(fiscal_year_start_month=month),
    )
    t = fc.summary["total"]
    if not t:
        st.info("No open renewals inside the forecast window.")
        return
    c = st.columns(4)
    c[0].metric("Up for renewal", money(t["arr_up_for_renewal"]), help=f"{t['renewals']} renewals, next 12 months")
    c[1].metric("Commit", money(t["commit"]), help=f"{t['grr_commit']:.0%} of the ARR up for renewal")
    c[2].metric(
        "Most likely GRR", f"{t['grr_most_likely']:.1%}", help=f"P10 {t['grr_p10']:.1%} to P90 {t['grr_p90']:.1%}"
    )
    c[3].metric(
        "Most likely NRR",
        f"{t['nrr_most_likely']:.1%}",
        help="With the uplift planner's price increases" + (" and the expected expansion" if with_expansion else ""),
    )
    st.caption(
        f"Best case GRR {t['grr_best_case']:.1%}, NRR {t['nrr_best_case']:.1%}. At risk: {t['at_risk_renewals']} "
        f"renewals, {money(t['at_risk_arr'])} ARR." + (" Rep calls simulated for the demo." if demo else "")
    )
    q = quarter_table(fc)
    shown = q[["quarter", "renewals", "arr_up_for_renewal", "commit", "most_likely_net", "best_case", "at_risk_arr"]]
    st.dataframe(
        shown.assign(**{k: shown[k].map(money) for k in shown.columns[2:]}).rename(
            columns={
                "arr_up_for_renewal": "Up for renewal",
                "most_likely_net": "Most likely",
                "best_case": "Best case",
                "at_risk_arr": "At risk ARR",
            }
        ),
        hide_index=True,
    )
    rates = q[["quarter", "grr_commit", "grr_p10", "grr_most_likely", "grr_p90", "grr_best_case", "nrr_most_likely"]]
    st.dataframe(rates.assign(**{k: rates[k].map(lambda x: f"{x:.1%}") for k in rates.columns[1:]}), hide_index=True)
    names = fc.quarters["quarter"].tolist()
    pick = st.selectbox("What moves the number in", names, key="forecast_quarter")
    row = fc.quarters[fc.quarters["quarter"] == pick].iloc[0]
    st.markdown(call_note({str(k): v for k, v in row.to_dict().items()}))
    accounts = account_table(fc)
    part = accounts[accounts["quarter"] == pick]
    cats = st.multiselect("Category", list(CATEGORY_LABELS.values()), key="forecast_categories")
    part = part[part["category"].isin(cats)] if cats else part
    cols = ["account_name", "arr", "risk_tier", "churn_probability", "category", "category_reason"]
    if "rep_call" in part.columns:
        cols.insert(5, "rep_call")
    st.dataframe(part[cols], hide_index=True)
    st.download_button("Download the forecast (Markdown)", forecast_markdown(fc), "forecast.md", "text/markdown")
    st.download_button("Download quarters (CSV)", q.to_csv(index=False), "forecast_quarters.csv", "text/csv")
    st.download_button("Download accounts (CSV)", accounts.to_csv(index=False), "forecast_accounts.csv", "text/csv")


def reasons_tab(r: ScoreResult, profile: str, as_of: date, demo: bool) -> None:
    lost: pd.DataFrame | None = None
    if demo:
        from renewal_risk.notes_synth import generate_notes

        lost = demo_lost(profile, as_of)
        notes = generate_notes(r.accounts, lost, profile=profile, as_of=as_of)
        st.caption(
            "Synthetic cancellation notes, call notes, tickets, surveys and emails for last year's lost renewals and "
            "this book's open ones. Upload your own on your data."
        )
    else:
        notes_file = st.file_uploader("Notes (CSV): account_id, date, source, text", type="csv", key="reason_notes")
        hist_file = st.file_uploader(
            "Past renewals with outcomes (CSV, optional): explains churned and contracted ones",
            type="csv",
            key="reason_history",
        )
        if notes_file is None:
            st.info(
                "Upload cancellation notes, call notes, ticket summaries or survey comments with an account_id. "
                "Each one gets a root cause, and the causes are rolled up with the dollars at stake."
            )
            return
        try:
            notes = load_notes(pd.read_csv(notes_file, dtype={"account_id": str}))
            if hist_file is not None:
                hist, _ = ingest(io.BytesIO(hist_file.getvalue()), as_of=as_of, require_outcome=True)  # type: ignore[arg-type]
                lost = score_lost(lost_renewals(hist, as_of), r.config)
        except Exception as exc:  # a bad upload should never stop the app
            st.error(f"Couldn't use that file: {exc}")
            return
    use_claude = False
    if claude_available():
        use_claude = st.toggle(
            f"Read the notes with Claude (about {estimate_calls(len(notes))} paid API calls)",
            key="reasons_claude",
            help="Off: keyword rules label the notes. On: Claude labels them, and every label is checked "
            "against its note before it is used.",
        )
    rep = analyze_reasons(notes, open_result=r, lost=lost, classifier="claude" if use_claude else "rules")
    s = rep.summary
    st.info("\n".join(f"- {line}" for line in s["headline"]))
    views = [(v, s[v]) for v in ("lost", "at_risk") if s.get(v)]
    labels = {"lost": "Why we lost customers (last 12 months)", "at_risk": "Why open renewals are at risk"}
    for view, block in views:
        st.subheader(labels[view])
        money_label = "ARR lost" if view == "lost" else "Expected loss"
        c = st.columns(4)
        c[0].metric(money_label, money(block["dollars"]))
        c[1].metric("Accounts", block["accounts"])
        g = block["by_group"]
        c[2].metric("Controllable", f"{g.get('controllable', {}).get('share', 0):.0%}")
        c[3].metric("Explained by a note", block["accounts_with_stated_cause"])
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Root cause": v["label"],
                        "Group": GROUP_LABELS.get(v["group"], v["group"]),
                        "Accounts": v["accounts"],
                        money_label: money(v["dollars"]),
                        "Share": f"{v['share']:.0%}",
                        "Backed by scorer data": v["backed_by_data"],
                        "Also a factor in": v["contributing_accounts"],
                        "Fix owner": v["owner"],
                    }
                    for v in block["by_cause"].values()
                ]
            ),
            hide_index=True,
        )
        if view == "lost":
            q = block["quadrant"]
            st.markdown(
                "**Expected or not, avoidable or not.** Expected: the scorecard rated it critical or high before "
                "the renewal. Avoidable: a controllable cause."
            )
            st.dataframe(
                pd.DataFrame(
                    {
                        "Avoidable": [
                            f"{money(q['expected_avoidable']['dollars'])} ({q['expected_avoidable']['accounts']})",
                            f"{money(q['unexpected_avoidable']['dollars'])} ({q['unexpected_avoidable']['accounts']})",
                        ],
                        "Unavoidable": [
                            f"{money(q['expected_unavoidable']['dollars'])} ({q['expected_unavoidable']['accounts']})",
                            f"{money(q['unexpected_unavoidable']['dollars'])} "
                            f"({q['unexpected_unavoidable']['accounts']})",
                        ],
                    },
                    index=["Expected", "Unexpected"],
                )
            )
            fl, uc = block["flagging"]["flagged"], block["flagging"]["unflagged_controllable"]
            if fl["median_lead_days"] is not None:
                st.caption(
                    f"The scorecard rated {fl['accounts']} lost renewals ({money(fl['dollars'])}) critical or high "
                    f"a median {fl['median_lead_days']:.0f} days before renewal. Of the unflagged controllable "
                    f"losses, {uc['watch_accounts']} accounts ({money(uc['watch_dollars'])}) were on watch."
                )
            with st.expander("What fixes the top causes"):
                for v in [v for k, v in block["by_cause"].items() if v.get("fix")][:3]:
                    st.markdown(f"**{v['label']}** ({money(v['dollars'])}). {v['fix']} Owner: {v['owner']}.")
                    for qte in v["quotes"]:
                        st.caption(f"\u201c{qte['quote']}\u201d ({qte['account']})")
        else:
            st.markdown("**Plays to run by root cause**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Play": p["play"],
                            "Owner": p["owner"],
                            "Accounts": p["accounts"],
                            money_label: money(p["dollars"]),
                        }
                        for p in block["plays"]
                    ]
                ),
                hide_index=True,
            )
    table = reasons_accounts(rep)
    if len(table):
        st.subheader("Account by account")
        shown = table[table["view"] == "at_risk"] if (table["view"] == "at_risk").any() else table
        pick = st.selectbox("Why this account, and the play", shown["account_name"].tolist(), key="reasons_account")
        acc = rep.accounts[rep.accounts["account_name"] == pick].iloc[0]
        st.markdown(
            f"**{acc['primary_label']}** ({acc['confidence']} confidence, from {acc['basis']})"
            + (f". Also: {acc['contributing']}." if acc["contributing"] else ".")
        )
        if acc["evidence"]:
            st.caption(f"\u201c{acc['evidence']}\u201d")
        if acc["symptom_note"]:
            st.caption(acc["symptom_note"])
        if acc["play"]:
            st.markdown(f"**Play: {acc['play']}** ({acc['play_owner']})")
            st.markdown("\n".join(f"{i}. {step}" for i, step in enumerate(acc["play_steps"], 1)))
        st.dataframe(
            rep.notes[rep.notes["account_id"] == acc["account_id"]][["date", "source", "text", "cause"]],
            hide_index=True,
        )
    st.caption(
        "Taxonomy and rules: reasons_rules/default.yaml; see docs/churn-reasons.md. Claude only labels notes: "
        "every dollar comes from the scored data."
    )
    st.download_button("Download accounts (CSV)", table.to_csv(index=False), "reason_accounts.csv", "text/csv")
    st.download_button(
        "Download note labels (CSV)", reasons_notes(rep).to_csv(index=False), "note_labels.csv", "text/csv"
    )
    st.download_button("Download the summary (Markdown)", reasons_markdown(rep), "churn_reasons.md", "text/markdown")


def model_tab(r: ScoreResult) -> None:
    m = r.model_metrics.get("churn")
    if not m:
        st.info("No trained model: scores come from the scorecard alone.")
        return
    rows = {"Scorecard alone": m.get("scorecard_baseline", {}), "Model alone": m}
    if r.model_metrics.get("blend"):
        rows["Model + scorecard (used)"] = r.model_metrics["blend"]
    st.dataframe(
        pd.DataFrame(
            {
                k: {x: v.get(x) for x in ("roc_auc", "pr_auc", "brier", "lift_top_10pct", "arr_capture_top_20pct")}
                for k, v in rows.items()
            }
        ).T
    )
    st.caption(m.get("evaluation", ""))
    cal = pd.DataFrame(rows.get("Model + scorecard (used)", m).get("calibration", []))
    if len(cal):
        st.subheader("Calibration: predicted vs actual churn by decile")
        st.line_chart(cal.set_index("predicted")["actual"])


def main() -> None:
    profile, as_of, horizon, source = sidebar()
    book, model, report = load_inputs(profile, as_of, source)
    chosen = addons_panel(demo=source == "Synthetic demo")
    run = SourceRun()
    if chosen:
        book, run = run_addons(book, chosen, as_of)
        for name, err in run.errors.items():
            st.sidebar.error(f"{name}: {err}")
    prev_file = st.sidebar.file_uploader(
        "Last run's scored_accounts.csv (optional)",
        type="csv",
        key="previous_run",
        help="Shows what changed since that run: tier moves, new alerts, accounts that joined or left",
    )
    previous = None
    if prev_file is not None:
        try:
            previous = pd.read_csv(prev_file, dtype={"account_id": str})
            if not {"account_id", "risk_tier"} <= set(previous.columns):
                raise ValueError("it has no account_id and risk_tier columns")
        except Exception as exc:  # a bad upload should never stop the app
            st.sidebar.error(f"Couldn't use that file: {exc}")
            previous = None
    history = None
    if source == "Synthetic demo":
        history = generate_quarterly_history(book, profile=profile, as_of=as_of)
    else:
        hist_q = st.sidebar.file_uploader(
            "Quarterly history for QBRs (CSV, optional)",
            type="csv",
            key="quarterly_history",
            help="Columns: account_id, quarter (2026-Q3), metric, value. Adds a four-quarter trend to each QBR.",
        )
        if hist_q is not None:
            try:
                history = validate_history(pd.read_csv(hist_q))
            except Exception as exc:  # a bad upload should never stop the app
                st.sidebar.error(f"Couldn't use that history file: {exc}")
    result = score(
        book,
        load_config(profile),
        model,  # type: ignore[arg-type]
        as_of=as_of,
        horizon_days=horizon,
        quality=report,  # type: ignore[arg-type]
        previous=previous,
    )
    st.title(f"Renewal risk: {result.config.label}")
    used = [r.source + (" (simulated)" if r.simulated else "") for r in run.results]
    st.caption(
        f"Risk source: {result.summary['risk_source']}" + (f" · Data add-ons: {', '.join(used)}" if used else "")
    )
    week = result.summary.get("this_week")
    if week:
        lines = list(week["lines"])
        if result.summary.get("changes"):
            lines.append(changes_headline(result.summary["changes"], money))
        st.info("**This week**\n\n" + "\n".join(f"- {line}" for line in lines))
    kpis(result)
    tabs = st.tabs(
        [
            "Priority list",
            "Account detail",
            "Outreach",
            "Portfolio",
            "Price uplift",
            "Expansion",
            "Forecast",
            "Churn reasons",
            "Model quality",
            "Data quality",
        ]
    )
    with tabs[0]:
        priority_tab(result)
    with tabs[1]:
        account_tab(result, book, run, history, demo=source == "Synthetic demo")
    with tabs[2]:
        outreach_tab(result, book, demo=source == "Synthetic demo")
    with tabs[3]:
        portfolio_tab(result)
    with tabs[4]:
        uplift_tab(result, book, model)
    with tabs[5]:
        expansion_tab(result, book)
    with tabs[6]:
        forecast_tab(result, book, model, demo=source == "Synthetic demo")
    with tabs[7]:
        reasons_tab(result, profile, as_of, demo=source == "Synthetic demo")
    with tabs[8]:
        model_tab(result)
    with tabs[9]:
        st.subheader("Data add-ons")
        addons_report(run, book)
        st.subheader("Columns and coverage")
        st.text(report.summary())  # type: ignore[attr-defined]


main()
