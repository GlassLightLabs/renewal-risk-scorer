"""The renewal risk app (Streamlit).

Start it on your own computer with `renewal-risk app` (or the start script in the repo), which binds it to this
machine only. The hosted demo runs the same code from app/streamlit_app.py.

Works on synthetic data out of the box, or on your own exports: upload a book of open renewals, and either
a renewal history to train on or a model.json from `renewal-risk train`. The Settings tab changes the
numbers the tools use; the Automations tab shows the Zapier flows and the events this run would send.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from typing import Any, TypeVar, cast

import pandas as pd
import streamlit as st
import yaml

from renewal_risk import settings as rs
from renewal_risk import webhooks
from renewal_risk.changes import headline as changes_headline
from renewal_risk.config import ScorecardConfig, list_profiles, load_config
from renewal_risk.expansion import (
    ExpansionConfig,
    ExpansionPlan,
    expansion_markdown,
    find_expansion,
    load_expansion_config,
)
from renewal_risk.expansion import plan_table as expansion_table
from renewal_risk.forecast import (
    CATEGORY_LABELS,
    REP_CALL_FIELD,
    Forecast,
    ForecastConfig,
    account_table,
    build_forecast,
    call_note,
    expansion_from_plan,
    forecast_markdown,
    load_forecast_config,
    quarter_table,
    simulated_rep_calls,
)
from renewal_risk.ingest import DataQualityReport, ingest
from renewal_risk.lapsed import (
    STATUS_LABELS,
    LapsedConfig,
    LapsedPlan,
    account_markdown,
    describe_terms,
    generate_lapsed,
    lapsed_markdown,
    load_lapsed_config,
    plan_lapsed,
    quote,
    read_lapsed,
    waiting_curve,
)
from renewal_risk.lapsed import headline as lapsed_headline
from renewal_risk.lapsed import plan_table as lapsed_table
from renewal_risk.model import RiskModel, train
from renewal_risk.narrate import narrate_one
from renewal_risk.outreach import (
    OutreachConfig,
    build_outreach,
    draft_markdown,
    load_outreach_config,
    outreach_csv,
    outreach_markdown,
    rewrite_with_claude,
)
from renewal_risk.pipeline import RENEWAL_WINDOWS, ScoreResult, fmt_money, plural, score
from renewal_risk.provenance import SOURCES_COLUMN
from renewal_risk.qbr import QbrError, build_qbr, prep_markdown, qbr_html, qbr_markdown, validate_history
from renewal_risk.reasons import (
    GROUP_LABELS,
    ReasonsConfig,
    analyze_reasons,
    claude_available,
    estimate_calls,
    load_notes,
    load_reasons_config,
    lost_renewals,
    read_notes,
    reasons_markdown,
    score_lost,
)
from renewal_risk.reasons import account_table as reasons_accounts
from renewal_risk.reasons import note_table as reasons_notes
from renewal_risk.report import accounts_table, markdown_report
from renewal_risk.saves import (
    SAMPLE_NOTE,
    SavesConfig,
    SavesReport,
    add_renewals,
    comparison_line,
    generate_saves,
    load_saves_config,
    read_tracker,
    rep_line,
    results_table,
    review_saves,
    saves_markdown,
    tracker_csv,
)
from renewal_risk.saves import headline as saves_headline
from renewal_risk.saves import reading as saves_reading
from renewal_risk.sources import DataSource, SourceError, SourceRun, apply_sources, discover
from renewal_risk.synth import generate_book, generate_history, generate_quarterly_history
from renewal_risk.tables import read_table
from renewal_risk.uplift import UpliftConfig, UpliftPlan, load_uplift_config, plan_table, plan_uplift, uplift_markdown
from renewal_risk.worklists import worklists_markdown

# Set by `renewal-risk app`: the app runs on this computer, so it may save settings and send webhook events.
# The hosted demo never does either.
LOCAL = os.environ.get("RENEWAL_RISK_LOCAL") == "1"


@st.cache_resource(show_spinner="Training on synthetic renewal history...")
def demo_model(profile: str, as_of: date) -> RiskModel:
    hist, _ = ingest(generate_history(4000, profile=profile, as_of=as_of), as_of=as_of, require_outcome=True)
    return train(hist, load_config(profile))


@st.cache_data(show_spinner="Scoring last year's lost renewals...")
def demo_lost(profile: str, as_of: date, scoring: str = "") -> pd.DataFrame:
    hist, _ = ingest(generate_history(4000, profile=profile, as_of=as_of), as_of=as_of, require_outcome=True)
    return score_lost(lost_renewals(hist, as_of), load_config(profile, settings=yaml.safe_load(scoring) or None))


@st.cache_data(show_spinner="Building a sample year of plays and outcomes...")
def demo_saves(profile: str, as_of: date, scoring: str, _open: pd.DataFrame) -> pd.DataFrame:
    hist, _ = ingest(generate_history(4000, profile=profile, as_of=as_of), as_of=as_of, require_outcome=True)
    cfg = load_config(profile, settings=yaml.safe_load(scoring) or None)
    return generate_saves(hist, cfg, as_of=as_of, open_book=_open)


@st.cache_data(show_spinner=False)
def demo_book(profile: str, as_of: date) -> pd.DataFrame:
    return generate_book(600, profile=profile, as_of=as_of)


def push_label(effect: float) -> str:
    """How hard a driver pushes churn risk up, in words a rep reads rather than log-odds."""
    size = abs(float(effect))
    return "raises risk a lot" if size >= 1.0 else "raises risk" if size >= 0.4 else "raises risk a little"


money = fmt_money
T = TypeVar("T")


def memo(name: str, key: tuple[Any, ...], build: Callable[[], T]) -> T:
    """Keep the last result of a slow step for this session, and rebuild it only when ``key`` changes.

    Streamlit runs the whole script on every click. Without this, changing a filter on one tab would score the
    book and rebuild every plan again. One result per name is kept, so memory stays flat.
    """
    store: dict[str, tuple[tuple[Any, ...], Any]] = st.session_state.setdefault("_memo", {})
    hit = store.get(name)
    if hit is None or hit[0] != key:
        store[name] = hit = (key, build())
    return cast(T, hit[1])


def frame_key(df: pd.DataFrame | None) -> str:
    """A short fingerprint of a table's contents, for :func:`memo` keys."""
    if df is None:
        return ""
    rows = pd.util.hash_pandas_object(df.astype(str), index=False).to_numpy()
    return hashlib.sha1(rows.tobytes() + "|".join(map(str, df.columns)).encode()).hexdigest()


@st.cache_resource(show_spinner="Training on your renewal history...", max_entries=3)
def trained_model(history: bytes, profile: str, as_of: date) -> tuple[RiskModel, DataQualityReport]:
    """A model trained on an uploaded history, kept so that moving around the app doesn't train it again."""
    hist, report = ingest(io.BytesIO(history), as_of=as_of, require_outcome=True)
    return train(hist, load_config(profile)), report


def quality_warning(report: DataQualityReport, what: str) -> None:
    """Say up front what an upload left out of the numbers."""
    lines = [f"Left out {line}" for line in report.dropped_lines()] + list(report.warnings)
    if lines:
        st.warning(
            f"**{what}: {report.rows_out:,} of {report.rows_in:,} rows used.**\n\n" + "\n".join(f"- {x}" for x in lines)
        )


# How a column reads in the app: a header a CSM would write, and the number format. Tables keep their own names.
_COLUMNS: dict[str, tuple[str, str | None]] = {
    "rank": ("#", None),
    "account_id": ("Account ID", None),
    "account_name": ("Account", None),
    "arr": ("ARR", "dollar"),
    "risk_tier": ("Tier", None),
    "churn_probability": ("Churn", "percent"),
    "expected_arr": ("Expected", "dollar"),
    "potential_arr": ("Potential", "dollar"),
    "likelihood": ("Likelihood", "percent"),
    "status": ("Status", None),
    "motion": ("Motion", None),
    "planned_uplift_pct": ("Planned", "%.1f%%"),
    "action": ("Action", None),
    "uplift_pct": ("Increase", "%.1f%%"),
    "arr_added": ("ARR added", "dollar"),
    "category": ("Forecast call", None),
    "category_reason": ("Why", None),
    "rep_call": ("Rep call", None),
    "product": ("Product", None),
    "support_status": ("Support today", None),
    "months_lapsed": ("Months lapsed", "%.0f"),
    "return_probability": ("Return odds", "percent"),
    "play_label": ("Play", None),
    "quote_total": ("Quote", "dollar"),
    "expected_value": ("Expected", "dollar"),
    "days_to_renewal": ("Days", "%d"),
    "health_score": ("Health", "%.0f"),
    "model_churn_probability": ("Churn (model)", "percent"),
    "risk_drivers": ("Why", None),
    "renewal_date": ("Renews", None),
    "play": ("Play run", None),
    "outcome": ("Outcome", None),
    "kept_arr": ("ARR kept", "dollar"),
    "csm_owner": ("CSM", None),
    "tier": ("Tier when tracked", None),
    "label": ("Forecast call", None),
    "quarter": ("Quarter", None),
    "renewals": ("Closed", "%d"),
    "renewed": ("Renewed", "%d"),
    "renewal_rate": ("Rate", "percent"),
    "expected_rate": ("Expected rate", "percent"),
    "arr_kept": ("ARR kept", "dollar"),
    "arr_lost": ("ARR lost", "dollar"),
    "how_sure": ("How sure", None),
}


_STEP = {"dollar": 1.0, "percent": 0.01}  # whole dollars, whole percents


def columns(names: Any, **extra: str) -> dict[str, Any]:
    """Column settings for :func:`streamlit.dataframe`, from the shared labels plus any one-off ones."""
    out: dict[str, Any] = {}
    for c in names:
        if c in extra:
            out[c] = extra[c]
        elif c in _COLUMNS:
            label, fmt = _COLUMNS[c]
            out[c] = st.column_config.NumberColumn(label, format=fmt, step=_STEP.get(fmt)) if fmt else label
    return out


def pick_account(label: str, table: pd.DataFrame, key: str) -> str | None:
    """A picker over a table's accounts. Returns the account ID, so two accounts with one name stay apart."""
    if table.empty:
        return None
    ids = table["account_id"].astype(str).tolist()
    names = dict(zip(ids, table["account_name"].astype(str), strict=True))
    repeated = set(table["account_name"][table["account_name"].duplicated(keep=False)].astype(str))
    return st.selectbox(
        label, ids, key=key, format_func=lambda i: f"{names[i]} ({i})" if names[i] in repeated else names[i]
    )


def sidebar() -> tuple[str, date, int, str]:
    st.sidebar.title("Renewal Risk Scorer")
    profiles = list_profiles()
    names = list(profiles)
    profile = str(
        st.sidebar.selectbox(
            "Industry profile", names, index=names.index("ai_usage"), format_func=lambda p: load_config(p).label
        )
    )
    st.sidebar.caption(profiles[profile])
    as_of = st.sidebar.date_input("As of", value=date.today())
    horizon = st.sidebar.slider("GRR forecast window (days)", 30, 365, 180, step=30)
    source = str(st.sidebar.radio("Data", ["Synthetic demo", "Upload my exports"]))
    return profile, as_of, horizon, source


@st.cache_resource(show_spinner=False, max_entries=3)
def loaded_model(content: bytes, name: str) -> RiskModel:
    return RiskModel.from_text(content.decode("utf-8", errors="replace"), name)


def load_inputs(
    profile: str, as_of: date, source: str
) -> tuple[pd.DataFrame, RiskModel | None, DataQualityReport, str]:
    """The book, the model if there is one, the data-quality report, and a key that says which model it is."""
    if source == "Synthetic demo":
        book, report = ingest(demo_book(profile, as_of), as_of=as_of)
        return book, demo_model(profile, as_of), report, "demo"
    book_file = st.sidebar.file_uploader("Open renewals (CSV)", type="csv")
    hist_file = st.sidebar.file_uploader("Renewal history with outcomes (CSV, optional)", type="csv")
    model_file = st.sidebar.file_uploader("Or a trained model.json (optional)", type="json")
    if book_file is None:
        st.info(
            "Upload a CSV of open renewals. Column names are matched automatically (Salesforce and "
            "Gainsight style headers work); `renewal-risk inspect` shows the mapping."
        )
        st.stop()
    try:
        book, report = ingest(book_file, as_of=as_of)
    except ValueError as exc:  # says what is wrong with the file and what to do
        st.error(f"Couldn't use {book_file.name}. {exc}")
        st.stop()
    quality_warning(report, "Open renewals")
    model, model_key = None, "none"
    try:
        if model_file is not None:
            model = loaded_model(model_file.getvalue(), model_file.name)
            if model.profile != profile:
                raise ValueError(
                    f"It was trained for the {load_config(model.profile).label} profile. Pick that profile at the top "
                    "of the sidebar, or upload a model trained for this one."
                )
        elif hist_file is not None:
            model, hist_report = trained_model(hist_file.getvalue(), profile, as_of)
            quality_warning(hist_report, "Renewal history")
        used = model_file or hist_file
        if used is not None:
            model_key = hashlib.sha1(used.getvalue()).hexdigest()
    except ValueError as exc:
        model = None
        st.error(f"Couldn't use {(model_file or hist_file).name}, so risk comes from the scorecard alone. {exc}")  # type: ignore[union-attr]
    if model_file is None and hist_file is None:
        st.warning("No history or model uploaded: risk comes from the scorecard alone, uncalibrated.")
    return book, model, report, model_key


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
                    column_config={"arr": st.column_config.NumberColumn("ARR", format="dollar", step=1)},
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
            "rank": "#",
            "account_name": "Account",
            "days_to_renewal": st.column_config.NumberColumn("Days", format="%d", help="Days to renewal"),
            "risk_tier": "Tier",
            "renewal_window": "Renews",
            "tier_reason": "Tier set by",
            "churn_probability": st.column_config.ProgressColumn(
                "Churn", format="percent", min_value=0, max_value=1, step=0.01
            ),
            "contraction_probability": st.column_config.NumberColumn("Downsell", format="percent", step=0.01),
            "arr": st.column_config.NumberColumn("ARR", format="dollar", step=1),
            "expected_arr_loss": st.column_config.NumberColumn("Exp. loss", format="dollar", step=1),
            "health_score": st.column_config.NumberColumn("Health", format="%d"),
            "health_band": "Band",
            "watermelon": "Watermelon",
            "top_reason": "Why",
            "save_play": "Play",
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
    simulated = {res.source for res in run.results if res.simulated}
    recorded = rec.get(SOURCES_COLUMN)
    by_field = recorded if isinstance(recorded, dict) else {}
    named = sorted({str(by_field[k]) for k in SUPPORT_FIELDS if k in by_field and k in rec and pd.notna(rec[k])})
    origin = " and ".join(s + (" (simulated)" if s in simulated else "") for s in named) or "your export"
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
            "ARR": st.column_config.NumberColumn("ARR", format="dollar", step=1),
            "Expected loss": st.column_config.NumberColumn("Expected loss", format="dollar", step=1),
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
    row = a.iloc[int(pick or 0)]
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


def outreach_tab(r: ScoreResult, book: pd.DataFrame, demo: bool, cfg: OutreachConfig, key: tuple[Any, ...]) -> None:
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
    plan = memo(
        "outreach",
        (*key, top, tuple(tiers)),
        lambda: build_outreach(r, book, top=top, tiers=tiers, note=note, config=cfg),
    )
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
    draft = plan.drafts[int(i or 0)]
    if claude_available() and st.button("Rewrite the first email with Claude (one paid API call)"):
        draft = rewrite_with_claude(draft, cfg)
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
            column_config={"Exp. loss": st.column_config.NumberColumn(format="dollar", step=1)},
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
        cols = ["account_name", "arr", "days_to_renewal", "health_score", "model_churn_probability", "risk_drivers"]
        st.dataframe(
            accounts_table(r).loc[wm.index, cols], hide_index=True, width="stretch", column_config=columns(cols)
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


def uplift_tab(plan: UpliftPlan) -> None:
    st.caption(
        f"Inflation index {plan.config.index_pct:g}% ({plan.config.index_label}). Change it, the ceiling and the "
        "discount target in the Settings tab. Every rule is in uplift_rules/default.yaml; see docs/uplift.md."
    )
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
    view = shown[["account_name", "risk_tier", "arr", "planned_uplift_pct", "action", "uplift_pct", "arr_added"]]
    st.dataframe(view, hide_index=True, column_config=columns(view.columns))
    pick = pick_account("Why this number", shown, "uplift_account")
    if pick is not None:
        row = plan.accounts[plan.accounts["account_id"].astype(str) == pick].iloc[0]
        st.markdown(f"**{row['action_label']}: {row['uplift_pct']:.1f}%.** {row['rationale']}")
        st.markdown(f"**How to position it.** {row['position']}")
        if row["multi_year_offer"]:
            st.markdown(f"**Alternative offer.** {row['multi_year_offer']}")
        for chk in row["checks"]:
            st.warning(chk)
    st.download_button("Download the plan (CSV)", table.to_csv(index=False), "uplift_plan.csv", "text/csv")
    st.download_button("Download the summary (Markdown)", uplift_markdown(plan), "uplift_plan.md", "text/markdown")


def expansion_tab(plan: ExpansionPlan) -> None:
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
    cols = ["rank", "account_name", "status", "risk_tier", "motion", "arr", "potential_arr", "likelihood"]
    view = shown[[*cols, "expected_arr"]]
    st.dataframe(view, hide_index=True, column_config=columns(view.columns))
    pick = pick_account("Why, and the play", shown, "expansion_account")
    if pick is not None:
        row = plan.accounts[plan.accounts["account_id"].astype(str) == pick].iloc[0]
        st.markdown(f"**{row['status_label']}: {row['motion_label']}.** {row['why']}")
        st.markdown(f"**Play: {row['play']}** ({row['play_owner']}). {row['timing']}")
        st.markdown("\n".join(f"{i}. {step}" for i, step in enumerate(row["play_steps"], 1)))
        for cav in row["caveats"]:
            st.warning(cav)
    st.download_button("Download the targets (CSV)", table.to_csv(index=False), "expansion_plan.csv", "text/csv")
    st.download_button(
        "Download the summary (Markdown)", expansion_markdown(plan), "expansion_plan.md", "text/markdown"
    )


def forecast_tab(
    r: ScoreResult,
    book: pd.DataFrame,
    model: RiskModel | None,
    demo: bool,
    uplift: UpliftPlan,
    growth: ExpansionPlan,
    cfg: ForecastConfig,
    key: tuple[Any, ...],
) -> Forecast | None:
    st.caption(
        f"Fiscal year starts in {rs.MONTHS[cfg.fiscal_year_start_month - 1]}. The fiscal year, the commit and at-risk "
        "bars are in the Settings tab; every rule is in forecast_rules/default.yaml (docs/forecast.md)."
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
    fc = memo(
        "forecast",
        (*key, with_expansion),
        lambda: build_forecast(
            r,
            book,
            uplift=uplift,
            model=model,
            expansion=expansion_from_plan(growth) if with_expansion else None,
            config=cfg,
        ),
    )
    t = fc.summary["total"]
    if not t:
        st.info("No open renewals inside the forecast window.")
        return None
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
                "quarter": "Quarter",
                "renewals": "Renewals",
                "commit": "Commit",
                "arr_up_for_renewal": "Up for renewal",
                "most_likely_net": "Most likely",
                "best_case": "Best case",
                "at_risk_arr": "At risk ARR",
            }
        ),
        hide_index=True,
    )
    rates = q[["quarter", "grr_commit", "grr_p10", "grr_most_likely", "grr_p90", "grr_best_case", "nrr_most_likely"]]
    st.dataframe(
        rates.assign(**{k: rates[k].map(lambda x: f"{x:.1%}") for k in rates.columns[1:]}).rename(
            columns={
                "quarter": "Quarter",
                "grr_commit": "GRR, commit",
                "grr_p10": "GRR, bad quarter (P10)",
                "grr_most_likely": "GRR, most likely",
                "grr_p90": "GRR, good quarter (P90)",
                "grr_best_case": "GRR, best case",
                "nrr_most_likely": "NRR, most likely",
            }
        ),
        hide_index=True,
    )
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
    st.dataframe(part[cols], hide_index=True, column_config=columns(cols))
    st.download_button("Download the forecast (Markdown)", forecast_markdown(fc), "forecast.md", "text/markdown")
    st.download_button("Download quarters (CSV)", q.to_csv(index=False), "forecast_quarters.csv", "text/csv")
    st.download_button("Download accounts (CSV)", accounts.to_csv(index=False), "forecast_accounts.csv", "text/csv")
    return fc


def reasons_tab(
    r: ScoreResult,
    profile: str,
    as_of: date,
    demo: bool,
    cfg: ReasonsConfig,
    scoring: str = "",
    key: tuple[Any, ...] = (),
) -> None:
    lost: pd.DataFrame | None = None
    if demo:
        from renewal_risk.notes_synth import generate_notes

        lost = demo_lost(profile, as_of, scoring)
        demo_losses = lost
        notes = memo("notes", key, lambda: generate_notes(r.accounts, demo_losses, profile=profile, as_of=as_of))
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
            notes = load_notes(read_notes(notes_file))
            if hist_file is not None:
                hist, _ = ingest(hist_file, as_of=as_of, require_outcome=True)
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
    rep = memo(
        "reasons",
        (*key, frame_key(notes), frame_key(lost), use_claude),
        lambda: analyze_reasons(
            notes, open_result=r, lost=lost, config=cfg, classifier="claude" if use_claude else "rules"
        ),
    )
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
        pick = pick_account("Why this account, and the play", shown.drop_duplicates("account_id"), "reasons_account")
        same_view = rep.accounts[rep.accounts["view"] == shown["view"].iloc[0]]
        acc = same_view[same_view["account_id"].astype(str) == pick].iloc[0]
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


def model_tab(r: ScoreResult, demo: bool) -> None:
    m = r.model_metrics.get("churn")
    if not m:
        st.info("No trained model: scores come from the scorecard alone.")
        return
    rows = {"Scorecard alone": m.get("scorecard_baseline", {}), "Model alone": m}
    if r.model_metrics.get("blend"):
        rows["Model + scorecard (used)"] = r.model_metrics["blend"]
    names = {
        "roc_auc": st.column_config.NumberColumn("ROC AUC", format="%.3f", help="0.5 is a coin flip, 1 is perfect"),
        "pr_auc": st.column_config.NumberColumn("PR AUC", format="%.3f"),
        "brier": st.column_config.NumberColumn("Brier", format="%.4f", help="Calibration error: lower is better"),
        "lift_top_10pct": st.column_config.NumberColumn(
            "Lift, top 10%", format="%.1f×", help="Churn rate in the riskiest tenth, over the average"
        ),
        "arr_capture_top_20pct": st.column_config.NumberColumn(
            "Churned ARR in top 20%",
            format="percent",
            step=0.01,
            help="Working the fifth with the most expected churned ARR",
        ),
    }
    st.dataframe(pd.DataFrame({k: {x: v.get(x) for x in names} for k, v in rows.items()}).T, column_config=names)
    st.caption(
        f"{m.get('evaluation', '')}. "
        + (
            "Synthetic history: outcomes come from the same kinds of signals the model reads, so expect lower numbers "
            "on a real book."
            if demo
            else "Measured on your own past renewals."
        )
    )
    cal = pd.DataFrame(rows.get("Model + scorecard (used)", m).get("calibration", []))
    if len(cal):
        st.subheader("Calibration: predicted vs actual churn by decile")
        st.line_chart(cal.set_index("predicted")["actual"])


# -- settings -----------------------------------------------------------------------------------------------------


@dataclass
class Configs:
    """Every tool's rules for this run: the built-in defaults with the Settings tab's changes merged in."""

    scoring: ScorecardConfig
    uplift: UpliftConfig
    expansion: ExpansionConfig
    forecast: ForecastConfig
    outreach: OutreachConfig
    reasons: ReasonsConfig
    lapsed: LapsedConfig
    saves: SavesConfig
    scoring_key: str = ""
    errors: dict[str, str] = field(default_factory=dict)


def settings_data() -> dict[str, Any]:
    """The settings in use this session. Locally they start from the settings file; the demo starts empty."""
    if "settings_data" not in st.session_state:
        data: dict[str, Any] = {}
        if LOCAL:
            try:
                data = rs.load_settings().data
            except rs.SettingsError as exc:
                st.session_state["settings_load_error"] = str(exc)
        st.session_state["settings_data"] = data
    current: dict[str, Any] = st.session_state["settings_data"]
    return current


def build_configs(profile: str, data: dict[str, Any]) -> Configs:
    """Load each tool's rules with its settings section. A bad section falls back to the built-in rules."""
    errors: dict[str, str] = {}

    def attempt(section: str, load: Any, fallback: Any) -> Any:
        part = data.get(section) or None
        try:
            return load(part)
        except (ValueError, TypeError, KeyError) as exc:  # bad values from an edited or uploaded file
            errors[section] = str(exc)
            return fallback()

    scoring_part = data.get("scoring") or {}
    return Configs(
        scoring=attempt("scoring", lambda d: load_config(profile, settings=d), lambda: load_config(profile)),
        uplift=attempt("uplift", lambda d: load_uplift_config(settings=d), load_uplift_config),
        expansion=attempt("expansion", lambda d: load_expansion_config(settings=d), load_expansion_config),
        forecast=attempt("forecast", lambda d: load_forecast_config(settings=d), load_forecast_config),
        outreach=attempt("outreach", lambda d: load_outreach_config(settings=d), load_outreach_config),
        reasons=attempt("reasons", lambda d: load_reasons_config(settings=d), load_reasons_config),
        lapsed=attempt("lapsed", lambda d: load_lapsed_config(settings=d), load_lapsed_config),
        saves=attempt("saves", lambda d: load_saves_config(settings=d), load_saves_config),
        scoring_key=yaml.safe_dump(scoring_part, sort_keys=True) if scoring_part and "scoring" not in errors else "",
        errors=errors,
    )


def _widget_key(f: rs.SettingField, profile: str) -> str:
    # Risk-tier defaults differ by industry profile, so their controls are kept per profile.
    return f"set:{profile}:{f.key}" if f.section == "scoring" else f"set:{f.key}"


def _to_widget(f: rs.SettingField, value: Any) -> Any:
    if f.kind == "share":
        return round(float(value) * 100, 4)
    if f.kind == "int":
        return int(value)
    if f.kind == "number":
        return float(value)
    if f.kind == "month":
        return int(value)
    return value


def _from_widget(f: rs.SettingField, value: Any) -> Any:
    if f.kind == "share":
        return round(float(value) / 100, 6)
    if f.kind in ("int", "month"):
        return int(value)
    if f.kind == "number":
        return float(value)
    return value


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(float(a) - float(b)) < 1e-9
    return bool(a == b)


def _fits(f: rs.SettingField, value: Any) -> bool:
    """Whether a value can be shown in its control (an edited file can hold anything)."""
    try:
        if f.kind == "bool":
            return isinstance(value, bool)
        if f.kind == "choice":
            return value in f.choices
        if f.kind == "month":
            return int(value) == value and 1 <= int(value) <= 12
        number = float(value)
        return (f.low is None or number >= f.low) and (f.high is None or number <= f.high)
    except (TypeError, ValueError):
        return False


def setting_control(f: rs.SettingField, value: Any, default: Any, key: str) -> None:
    shown = _to_widget(f, value if _fits(f, value) else default)
    help_text = f"{f.help} Built-in default: {rs.describe(f, default)}."
    if f.kind == "bool":
        st.checkbox(f.label, value=bool(shown), key=key, help=help_text)
    elif f.kind == "choice":
        st.selectbox(f.label, f.choices, index=f.choices.index(shown), key=key, help=help_text)
    elif f.kind == "month":
        st.selectbox(
            f.label, range(1, 13), index=shown - 1, format_func=lambda m: rs.MONTHS[m - 1], key=key, help=help_text
        )
    elif f.kind == "int":
        st.number_input(
            f"{f.label} ({f.unit})" if f.unit else f.label,
            min_value=int(f.low) if f.low is not None else None,
            max_value=int(f.high) if f.high is not None else None,
            value=shown,
            step=int(f.step or 1),
            key=key,
            help=help_text,
        )
    else:
        scale = 100 if f.kind == "share" else 1
        unit = "%" if f.kind == "share" else f.unit
        st.number_input(
            f"{f.label} ({unit})" if unit else f.label,
            min_value=float(f.low) * scale if f.low is not None else None,
            max_value=float(f.high) * scale if f.high is not None else None,
            value=float(shown),
            step=float(f.step or 0.1) * scale,
            format="%g",
            key=key,
            help=help_text,
        )


def apply_settings(profile: str) -> None:
    """Form callback: keep only what differs from the built-in defaults, plus any keys an uploaded file set."""
    data = json.loads(json.dumps(st.session_state.get("settings_data") or {}))
    for f in rs.FIELDS:
        key = _widget_key(f, profile)
        if key not in st.session_state:
            continue
        value = _from_widget(f, st.session_state[key])
        section = data.setdefault(f.section, {})
        if _same(value, rs.default_value(f, profile)):
            rs.drop_path(section, f.path)
        else:
            rs.write_path(section, f.path, value)
    index = (data.get("uplift") or {}).get("index") or {}
    if "pct" in index:
        index.update(label=f"index set to {index['pct']:g}% in Settings", source="", released="")
    elif index:
        for k in ("label", "source", "released"):
            index.pop(k, None)
        if not index:
            data["uplift"].pop("index", None)
    st.session_state["settings_data"] = {k: v for k, v in data.items() if v}
    st.session_state["settings_note"] = "Applied. Every tab now uses these numbers."


def _clear_controls() -> None:
    for key in [k for k in st.session_state if str(k).startswith("set:")]:
        del st.session_state[key]


def reset_settings() -> None:
    st.session_state["settings_data"] = {}
    _clear_controls()
    st.session_state["settings_note"] = "Back to the built-in defaults."


def load_uploaded_settings() -> None:
    up = st.session_state.get("settings_upload")
    if up is None:
        return
    try:
        st.session_state["settings_data"] = rs.parse_settings(up.getvalue().decode("utf-8"), up.name)
        _clear_controls()
        st.session_state["settings_note"] = f"Loaded {up.name}."
    except (rs.SettingsError, UnicodeDecodeError) as exc:
        st.session_state["settings_note"] = f"Couldn't use that file: {exc}"


def settings_tab(profile: str, cfg: Configs) -> None:
    data = settings_data()
    st.caption(
        "The numbers the tools use, in one place. Change any of them and press Apply: every tab recalculates. "
        "Each control shows its built-in default when you hover on it. Anything not here is still in the rule "
        "files (docs/settings.md lists them) and can go in the same settings file."
    )
    note = st.session_state.pop("settings_note", None)
    if note:
        (st.error if note.startswith("Couldn't") else st.success)(note)
    if st.session_state.get("settings_load_error"):
        st.error(
            f"The settings file couldn't be read, so the defaults are in use: {st.session_state['settings_load_error']}"
        )
    for section, err in cfg.errors.items():
        st.error(f"{rs.SECTION_LABELS[section]}: this setting isn't valid, so the built-in rules are in use. {err}")
    changed = rs.Settings(data).changed()
    if changed:
        st.info(f"{len(changed)} setting(s) differ from the built-in defaults: " + ", ".join(changed))
    with st.form("settings_form"):
        cols = st.columns(2)
        for i, section in enumerate(rs.SECTIONS):
            eff = rs.effective(section, data, profile)
            with cols[i % 2]:
                st.subheader(rs.SECTION_LABELS[section])
                st.caption(f"Details: {rs.SECTION_DOCS[section]}")
                for f in rs.FIELDS_BY_SECTION[section]:
                    setting_control(f, rs.read_path(eff, f.path), rs.default_value(f, profile), _widget_key(f, profile))
        st.form_submit_button("Apply", type="primary", on_click=apply_settings, args=(profile,))
    c = st.columns(3)
    c[0].button("Reset to defaults", on_click=reset_settings, disabled=not data)
    c[1].download_button(
        "Download settings (YAML)", rs.dump_settings(data), rs.DEFAULT_FILENAME, "text/yaml", key="settings_download"
    )
    c[2].file_uploader(
        "Load a settings file", type=["yaml", "yml"], key="settings_upload", on_change=load_uploaded_settings
    )
    if LOCAL:
        path = rs.settings_path()
        saved = rs.load_settings().data if path.exists() else {}
        if saved == data:
            st.caption(f"Saved in {path}. The command line reads the same file when you run it from this folder.")
        elif st.button(f"Save to {path}", key="settings_save"):
            rs.save_settings(data, path)
            st.success(f"Saved to {path}. Run the command line from this folder and it uses the same numbers.")
    else:
        st.caption(
            "This hosted demo keeps settings for this browser session only. Download the file, or run the app on "
            "your own computer (README, Quick start) to save it next to your data."
        )


# -- automations --------------------------------------------------------------------------------------------------


def _flow_types(f: dict[str, Any]) -> list[str]:
    return [t.strip() for t in str(f["event_type"]).split(" and ")]


def automations_events(
    r: ScoreResult,
    book: pd.DataFrame,
    growth: ExpansionPlan,
    fc: Forecast | None,
    previous: pd.DataFrame | None,
    *,
    uplift: UpliftPlan | None = None,
    outreach_cfg: OutreachConfig | None = None,
    lapsed: LapsedPlan | None = None,
) -> list[dict[str, Any]]:
    """Every event this run can build, off-by-default types included, so each flow shows its count."""
    opts = webhooks.EventOptions(types=tuple(webhooks.EVENT_TYPES))
    events = webhooks.score_events(r, opts, previous=previous, book=book)
    if uplift is not None:
        events += webhooks.uplift_events(uplift, opts, book=book)
    if outreach_cfg is not None:
        events += webhooks.outreach_events(build_outreach(r, book, top=5, config=outreach_cfg), opts, book=book)
    events += webhooks.expansion_events(growth, opts, book=book)
    if lapsed is not None:
        events += webhooks.winback_events(lapsed, opts)
    if fc is not None:
        event = webhooks.forecast_event(fc, opts)
        if event:
            events.append(event)
    return events


# What to run for a flow whose events this app run doesn't build.
_FLOW_HINTS = {
    "reasons.summary": "Built by the churn-reason analyzer: `renewal-risk reasons book.csv --notes notes.csv "
    "--history past.csv --notify`.",
    "winback.ready": "Built from your lapsed support list: `renewal-risk lapsed lapsed_customers.csv --notify`.",
    "risk.escalated": "Compares against the last run: upload last run's scored_accounts.csv in the sidebar.",
    "risk.improved": "Compares against the last run: upload last run's scored_accounts.csv in the sidebar.",
}


@st.cache_data(show_spinner=False)
def guides_zip(crm: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in webhooks.flows():
            z.writestr(f"zapier-{f['id']}.md", webhooks.flow_markdown(f, crm))
        for name in webhooks.EVENT_TYPES:
            z.writestr(f"samples/{name}.json", json.dumps(webhooks.sample(name), indent=2) + "\n")
    return buf.getvalue()


def lapsed_tab(as_of: date, demo: bool, cfg: LapsedConfig) -> None:
    st.caption(
        "Customers who left direct support for a third-party provider or self-support: who is likely to come back, "
        "what the reinstatement quote is, and what waiting adds. A separate list from the renewal book. "
        "Rules: lapsed_rules/default.yaml; see docs/lapsed.md."
    )
    if not cfg.validated:
        st.warning(cfg.note)
    if demo:
        accounts = generate_lapsed(40, as_of=as_of)
        st.caption("40 synthetic lapsed accounts. Every name and number is made up. Upload your own on your data.")
    else:
        up = st.file_uploader(
            "Lapsed support customers (CSV): account_id, last_annual_fee, lapse_date or months_lapsed, "
            "support_status and a yes column for each signal",
            type="csv",
            key="lapsed_file",
        )
        if up is None:
            st.info(
                "Upload a list of customers who are off direct support. Each one gets return odds from the events "
                "that bring customers back, a reinstatement quote and the cost of waiting. docs/lapsed.md lists "
                "the columns."
            )
            return
        try:
            accounts = read_lapsed(up)
        except Exception as exc:  # a bad upload should never stop the app
            st.error(f"Couldn't read that file: {exc}")
            return
    try:
        plan = plan_lapsed(accounts, cfg, as_of=as_of)
    except ValueError as exc:
        st.error(f"Couldn't use that file: {exc}")
        return
    s, bp = plan.summary, plan.summary["by_play"]
    c = st.columns(4)
    c[0].metric(
        "Expected return revenue",
        money(s["expected_value"]),
        help="Return odds x the quote, or x the cost of buying new where that is cheaper",
    )
    c[1].metric("Work now", f"{bp['work_now']['accounts']}", help=f"Return odds of {cfg.work_now:.0%} or more")
    c[2].metric(
        f"Waiting {s['wait_months']} months adds",
        money(s["work_now_cost_of_waiting"]),
        help="To the quotes of the work-now accounts",
    )
    c[3].metric(
        "Cheaper to buy new",
        f"{s['repurchase_cheaper']}",
        help="Accounts whose quote is above the cost of new licenses plus a year of support",
    )
    st.caption(describe_terms(cfg.quote) + " Change the quote terms in the Settings tab.")
    st.info("\n".join(f"- {line}" for line in lapsed_headline(plan) if line != cfg.note))
    st.subheader("Lapsed accounts")
    table = lapsed_table(plan)
    if table.empty:
        st.info("No accounts in that file.")
        return
    plays = st.multiselect("Play", sorted(table["play_label"].unique()), key="lapsed_plays")
    shown = table[table["play_label"].isin(plays)] if plays else table
    k = s["wait_months"]
    view = shown[
        [
            "account_name",
            "product",
            "support_status",
            "months_lapsed",
            "return_probability",
            "play_label",
            "quote_total",
            "expected_value",
            f"cost_of_waiting_{k}mo",
        ]
    ]
    view = view.assign(support_status=view["support_status"].map(lambda x: STATUS_LABELS.get(x, "Unknown")))
    waiting = {
        f"cost_of_waiting_{k}mo": st.column_config.NumberColumn(f"Waiting {k} months adds", format="dollar", step=1)
    }
    st.dataframe(view, hide_index=True, column_config=columns(view.columns) | waiting)
    pick = pick_account("Quote for", shown, "lapsed_account")
    if pick is not None:
        row = plan.accounts[plan.accounts["account_id"].astype(str) == pick].iloc[0]
        st.markdown(account_markdown(row, cfg).replace("\n", "\n\n"))
        waiver = st.slider(
            "Waive part of the reinstatement (back support, upcharge and fee)",
            0,
            100,
            int(cfg.quote.waiver_pct),
            5,
            format="%d%%",
            key="lapsed_waiver",
        )
        q = quote(row["last_annual_fee"], row["months_lapsed"], cfg.quote, waiver_pct=waiver)
        st.markdown(
            f"**With {waiver}% waived: {money(q['total'])}** ({money(q['reinstatement'])} to reinstate, "
            f"{money(q['forward_year'])} for the year ahead)."
        )
        curve = waiting_curve(row["last_annual_fee"], row["months_lapsed"], cfg.quote, cfg.horizon_months)
        chart = curve.rename(columns={"quote": "Quote to come back"}).set_index("months_from_now")
        rep = row.get("repurchase_cost")
        if rep is not None and not pd.isna(rep):
            chart["Cost to buy new"] = float(rep)
        st.caption("What the same quote costs by month of waiting, before any waiver")
        st.line_chart(chart)
    st.download_button("Download the plan (CSV)", table.to_csv(index=False), "lapsed_plan.csv", "text/csv")
    st.download_button("Download the summary (Markdown)", lapsed_markdown(plan), "lapsed_plan.md", "text/markdown")


def _results(rows: list[dict[str, Any]], name: str, s: dict[str, Any]) -> None:
    """One table of renewal results: a row per tier, play, quarter or forecast call."""
    keep = [name, "renewals", "renewed", "renewal_rate", "expected_rate", "arr", "arr_kept", "arr_lost"]
    t = pd.DataFrame(rows)[keep].assign(how_sure=[saves_reading(r, s) for r in rows])
    st.dataframe(t, hide_index=True, column_config=columns(t.columns))


def saves_tab(
    r: ScoreResult,
    profile: str,
    as_of: date,
    demo: bool,
    cfg: SavesConfig,
    fc: Forecast | None,
    start_month: int,
    scoring_key: str,
) -> None:
    st.caption(
        "Which plays were run, what renewed, and how the tiers and the forecast held up. The tracker is one CSV your "
        "team keeps: the scorer fills in what it expected, you fill in the play and the outcome. See docs/saves.md."
    )
    calls = None
    if fc is not None and len(fc.accounts):
        calls = fc.accounts[[c for c in ("account_id", "category", "rep_call") if c in fc.accounts.columns]]
    warnings: list[str] = []
    if demo:
        tracker = demo_saves(profile, as_of, scoring_key, r.accounts)
        st.caption(SAMPLE_NOTE)
    else:
        up = st.file_uploader("Your save tracker (CSV)", type="csv", key="saves_file")
        if up is None:
            fresh, n = add_renewals(None, r.accounts, as_of=as_of, forecast=calls, config=cfg)
            st.info(
                "No tracker yet? Download one with this book's renewals already in it. Write yes in play_run when the "
                "recommended play was run, and renewed, contracted or churned in outcome when a renewal closes. Then "
                "upload it here."
            )
            st.download_button(
                f"Start a tracker with these {n:,} renewals (CSV)", tracker_csv(fresh), "save_tracker.csv", "text/csv"
            )
            return
        try:
            tracker, warnings = read_tracker(up)
        except Exception as exc:  # a bad upload should never stop the app
            st.error(f"Couldn't read that file: {exc}")
            return
        grown, n = add_renewals(tracker, r.accounts, as_of=as_of, forecast=calls, config=cfg)
        if n:
            st.download_button(
                f"Download it with {plural(n, 'new renewal')} from this book added (CSV)",
                tracker_csv(grown),
                "save_tracker.csv",
                "text/csv",
            )
    saves_results(review_saves(tracker, cfg, as_of=as_of, warnings=warnings, fiscal_year_start_month=start_month))


def saves_results(report: SavesReport) -> None:
    s = report.summary
    if s["warnings"]:
        st.warning("**Check these rows**\n\n" + "\n".join(f"- {w}" for w in s["warnings"]))
    t, sv = s["totals"], s["saves"]
    if s["closed"]:
        c = st.columns(4)
        c[0].metric(
            "Renewed", f"{t['renewal_rate']:.0%}", help=f"{t['renewed']:,} of {t['renewals']:,} closed renewals"
        )
        c[1].metric(
            "GRR", f"{t['grr']:.1%}" if t["grr"] is not None else "n/a", help="ARR kept over ARR up for renewal"
        )
        c[2].metric(
            "Saves",
            f"{sv['renewed']} of {sv['at_risk_with_play']}",
            help=f"At risk when first tracked ({', '.join(s['at_risk_tiers'])}), got a play, and renewed",
        )
        c[3].metric("ARR in those saves", money(sv["arr_kept"]))
    st.info("\n".join(f"- {line}" for line in saves_headline(report)).replace("$", "\\$"))
    if s["closed"]:
        st.warning(s["not_proof"])
        st.subheader("Did the tiers hold up?")
        st.caption("Tiers and expected rates as they stood the day each renewal was first tracked.")
        _results(s["by_tier"], "tier", s)
        st.subheader("With a play and without, inside each tier")
        st.write(comparison_line(s))
        gaps = [
            {
                "Tier when tracked": x["tier"],
                "With a play": x["with_play"]["renewals"],
                "Renewed ": x["with_play"]["renewal_rate"],
                "No play logged": x["no_play"]["renewals"],
                "Renewed": x["no_play"]["renewal_rate"],
            }
            for x in s["same_tier"]["tiers"]
        ]
        share = st.column_config.NumberColumn(format="percent", step=0.01)
        st.dataframe(pd.DataFrame(gaps), hide_index=True, column_config={"Renewed ": share, "Renewed": share})
        if s["by_play"]:
            st.subheader("By play")
            st.caption("Plays go to different kinds of trouble, so compare each with its own expected rate.")
            _results(s["by_play"], "play", s)
        st.subheader("Forecast against what happened")
        f = s["forecast"]
        _results(f["by_quarter"], "quarter", s)
        if f["by_category"]:
            st.caption("The model's call")
            _results(f["by_category"], "label", s)
        if f["rep"]:
            st.caption("The rep's call")
            _results(f["rep"]["by_category"], "label", s)
            st.write(rep_line(f["rep"]).replace("$", "\\$"))
    st.subheader("Every tracked renewal")
    table = results_table(report)
    states = st.multiselect("Status", ["outcome missing", "open", "closed"], key="saves_status")
    shown = table[table["status"].isin(states)] if states else table
    view = shown[
        ["account_name", "csm_owner", "renewal_date", "arr", "risk_tier", "play", "status", "outcome", "kept_arr"]
    ]
    st.dataframe(view, hide_index=True, column_config=columns(view.columns))
    st.download_button("Download the results (CSV)", table.to_csv(index=False), "saves_accounts.csv", "text/csv")
    st.download_button("Download the summary (Markdown)", saves_markdown(report), "saves.md", "text/markdown")


def _mermaid(body: str, alt: str) -> None:
    """A Mermaid diagram where this Streamlit can draw one, its source otherwise."""
    draw = getattr(st, "mermaid_chart", None)
    if draw is not None:
        draw(body, alt=alt)
    else:
        st.code(body, language="mermaid")


def automations_tab(
    r: ScoreResult,
    book: pd.DataFrame,
    growth: ExpansionPlan,
    fc: Forecast | None,
    previous: pd.DataFrame | None,
    demo: bool,
    *,
    uplift: UpliftPlan | None = None,
    outreach_cfg: OutreachConfig | None = None,
    lapsed_cfg: LapsedConfig | None = None,
    as_of: date | None = None,
    key: tuple[Any, ...] = (),
) -> None:
    flows = webhooks.flows()
    st.caption(
        f"{len(flows)} ready-made Zapier flows. This app builds the events; a Zap you set up turns each one into a "
        "Slack or Teams post, a CRM task, deal or account update, a calendar entry, a sheet row, a ticket or an "
        "email draft. The CRM add-ons in the sidebar pull deal signals in; these flows push results back out. "
        "Field reference: docs/zapier.md."
    )
    _mermaid(webhooks.overview_mermaid(), "How each command's events reach your tools through Zapier")
    recipes = webhooks.crm_recipes()
    crm = str(st.selectbox("Your CRM (the guides spell out its steps)", list(recipes), key="automation_crm"))

    def build() -> list[dict[str, Any]]:
        lapsed = None
        if demo and lapsed_cfg is not None and as_of is not None:
            lapsed = plan_lapsed(generate_lapsed(40, as_of=as_of), lapsed_cfg, as_of=as_of)
        return automations_events(
            r, book, growth, fc, previous, uplift=uplift, outreach_cfg=outreach_cfg, lapsed=lapsed
        )

    events = memo("events", (*key, bool(st.session_state.get("forecast_expansion", True))), build)
    n = webhooks.counts(events)
    per_row = 4
    for i in range(0, len(flows), per_row):
        row = flows[i : i + per_row]
        cols = st.columns(per_row)
        for col, f in zip(cols, row, strict=False):
            col.metric(f["name"], sum(n.get(t, 0) for t in _flow_types(f)), help="Events this run would send")
    if previous is None:
        st.info(
            "Risk escalations and saves compare against the last run. Upload last run's scored_accounts.csv in the "
            "sidebar to see them; the other flows work without it."
        )
    for f in flows:
        types = _flow_types(f)
        mine = [e for e in events if e["event_type"] in types]
        with st.expander(f"{f['name']}: {len(mine)} event(s) from this run"):
            if not mine:
                for t in types:
                    if t in _FLOW_HINTS:
                        st.caption(_FLOW_HINTS[t])
            guide = webhooks.flow_markdown(f, crm)
            head, _, rest = guide.partition("```mermaid")
            st.markdown(head)
            _mermaid(webhooks.flow_mermaid(f), f"The {f['name']} flow, step by step")
            st.markdown(rest.partition("```\n")[2])
            if mine:
                st.markdown("**First event from this run** (what Zapier receives):")
                st.json(mine[0], expanded=False)
            st.download_button(
                "Download this setup guide (Markdown)",
                guide,
                f"zapier-{f['id']}.md",
                "text/markdown",
                key=f"guide_{f['id']}",
            )
    c = st.columns(2)
    c[0].download_button(
        f"Download all {len(flows)} guides and sample events (zip)",
        guides_zip(crm),
        "zapier-flows.zip",
        "application/zip",
    )
    c[1].download_button(
        f"Download this run's {len(events)} events (JSON Lines)",
        "".join(json.dumps(e, default=str) + "\n" for e in events),
        "events.jsonl",
        "application/x-ndjson",
    )
    st.subheader("Send to Zapier")
    if not LOCAL:
        st.info(
            "Sending is off in the hosted demo. Run the app on your own computer (README, Quick start) to send "
            "these events to your own Zapier Catch Hook, or schedule the command line to do it every week."
        )
    else:
        url = st.text_input(
            "Your Zapier Catch Hook URL",
            value=os.environ.get(webhooks.URL_ENV, ""),
            type="password",
            key="automation_url",
            help=f"Or set {webhooks.URL_ENV} before starting the app.",
        )
        test = st.checkbox("Mark them as test events (your Zap's filter skips them)", value=demo, key="automation_test")
        chosen = st.multiselect(
            "Event types",
            list(n),
            default=[t for t in n if t not in webhooks.DEFAULT_OFF],
            key="automation_types",
            format_func=lambda t: f"{t} ({n[t]})",
            help="account.scored (one per changed account, for CRM fields or a sheet) is off unless you add it.",
        )
        pick = webhooks.select([e for e in events if e["event_type"] in chosen])
        if pick.held:
            st.caption(f"{len(pick.held)} more held back by the {webhooks.DEFAULT_MAX_EVENTS}-event cap per run.")
        confirm = st.checkbox(
            f"Send {len(pick.send)} event(s) to {webhooks.describe_url(url) if url else 'the URL above'} now",
            key="automation_confirm",
        )
        if st.button("Send", disabled=not (url and confirm and pick.send), key="automation_send"):
            try:
                sent = webhooks.post_events(
                    [e | {"test": test} for e in pick.send], webhooks.check_url(url), token=webhooks.token_from(None)
                )
            except webhooks.WebhookError as exc:
                st.error(str(exc))
            else:
                (st.success if sent.ok else st.warning)(f"Sent {sent.sent} of {len(pick.send)} events.")
                for eid, why in sent.failed:
                    st.caption(f"Not sent {eid}: {why}")
    st.subheader("Run it every week")
    st.markdown(
        "The command line sends the same events on a schedule, with no app open. On a Mac or Linux, `crontab -e` "
        "and add a line like this (Mondays at 7am); docs/zapier.md has a GitHub Actions version."
    )
    st.code(
        "0 7 * * 1  cd ~/renewals && renewal-risk score my_data/open_renewals.csv "
        "--previous last_week/scored_accounts.csv --out this_week --notify",
        language="bash",
    )


# -- the app ------------------------------------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(page_title="Renewal Risk Scorer", layout="wide")
    profile, as_of, horizon, source = sidebar()
    demo = source == "Synthetic demo"
    if LOCAL:
        st.sidebar.caption("Running on this computer. Files you upload stay on it.")
    book, model, report, model_key = load_inputs(profile, as_of, source)
    chosen = addons_panel(demo=demo)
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
            previous = read_table(prev_file, dtype={"account_id": str})
            if not {"account_id", "risk_tier"} <= set(previous.columns):
                raise ValueError("it has no account_id and risk_tier columns")
        except Exception as exc:  # a bad upload should never stop the app
            st.sidebar.error(f"Couldn't use that file: {exc}")
            previous = None
    history = None
    if demo:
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
                history = validate_history(read_table(hist_q, dtype={"account_id": str}))
            except Exception as exc:  # a bad upload should never stop the app
                st.sidebar.error(f"Couldn't use that history file: {exc}")
    cfg = build_configs(profile, settings_data())
    # Everything below depends on these and nothing else, so a click that changes none of them reuses the results.
    key = (profile, as_of, horizon, model_key, frame_key(book), frame_key(previous), cfg.scoring_key)
    result = memo(
        "score",
        key,
        lambda: score(book, cfg.scoring, model, as_of=as_of, horizon_days=horizon, quality=report, previous=previous),
    )
    settings_key = yaml.safe_dump({k: v for k, v in settings_data().items() if k != "scoring"}, sort_keys=True)
    plan_key = (*key, settings_key)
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
    if cfg.errors:
        st.warning("Some settings aren't valid, so those tools use their defaults. See the Settings tab.")
    kpis(result)
    uplift = memo("uplift", plan_key, lambda: plan_uplift(result, book, cfg.uplift, model))
    growth = memo("expansion", plan_key, lambda: find_expansion(result, book, cfg.expansion))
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
            "Save tracker",
            "Return to support",
            "Automations",
            "Model quality",
            "Data quality",
            "Settings",
        ]
    )
    with tabs[0]:
        priority_tab(result)
    with tabs[1]:
        account_tab(result, book, run, history, demo=demo)
    with tabs[2]:
        outreach_tab(result, book, demo, cfg.outreach, plan_key)
    with tabs[3]:
        portfolio_tab(result)
    with tabs[4]:
        uplift_tab(uplift)
    with tabs[5]:
        expansion_tab(growth)
    with tabs[6]:
        fc = forecast_tab(result, book, model, demo, uplift, growth, cfg.forecast, plan_key)
    with tabs[7]:
        reasons_tab(result, profile, as_of, demo, cfg.reasons, cfg.scoring_key, plan_key)
    with tabs[8]:
        saves_tab(result, profile, as_of, demo, cfg.saves, fc, cfg.forecast.fiscal_year_start_month, cfg.scoring_key)
    with tabs[9]:
        lapsed_tab(as_of, demo, cfg.lapsed)
    with tabs[10]:
        automations_tab(
            result,
            book,
            growth,
            fc,
            previous,
            demo,
            uplift=uplift,
            outreach_cfg=cfg.outreach,
            lapsed_cfg=cfg.lapsed,
            as_of=as_of,
            key=plan_key,
        )
    with tabs[11]:
        model_tab(result, demo)
    with tabs[12]:
        st.subheader("Data add-ons")
        addons_report(run, book)
        st.subheader("Columns and coverage")
        st.text(report.summary())
    with tabs[13]:
        settings_tab(profile, cfg)


if __name__ == "__main__":
    main()
