"""Ask your book: plain questions about a renewal book, answered by the toolkit's own tools.

A :class:`BookSession` loads one book (the synthetic sample, or your own CSV), scores it once and builds each plan
the first time it's asked for. Every method returns a small, JSON-safe dict that an assistant can read and
quote. :mod:`renewal_risk.mcp_server` puts these methods behind an MCP server, so Claude Desktop (or any MCP
client) can answer "which renewals over $100k are at risk this quarter?" from the scorer itself.

Nothing here writes a file, sends an event or calls the Claude API: the client's own model does the asking.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, TypeVar, cast

import numpy as np
import pandas as pd

from . import settings as rs
from .config import ScorecardConfig, list_profiles, load_config
from .expansion import ExpansionConfig, ExpansionPlan, find_expansion, load_expansion_config
from .forecast import (
    REP_CALL_FIELD,
    Forecast,
    ForecastConfig,
    Quarter,
    build_forecast,
    expansion_from_plan,
    fiscal_quarter,
    load_forecast_config,
    simulated_rep_calls,
)
from .forecast import headline as forecast_headline
from .ingest import DataQualityReport, ingest, load_mapping
from .lapsed import LapsedConfig, LapsedPlan, generate_lapsed, load_lapsed_config, plan_lapsed, read_lapsed
from .lapsed import headline as lapsed_headline
from .model import RiskModel, train
from .outreach import OutreachConfig, build_outreach, draft_problems, load_outreach_config
from .pipeline import ScoreResult, score
from .playbook import Playbook, load_playbook
from .qbr import QbrConfig, build_qbr, load_history, load_qbr_config, prep_markdown, qbr_markdown
from .reasons import (
    ReasonsConfig,
    ReasonsReport,
    analyze_reasons,
    load_notes,
    load_reasons_config,
    lost_renewals,
    score_lost,
)
from .reasons import headline as reasons_headline
from .saves import (
    SavesConfig,
    SavesReport,
    comparison_line,
    generate_saves,
    load_saves_config,
    read_tracker,
    results_table,
    review_saves,
)
from .saves import headline as saves_headline
from .uplift import UpliftConfig, UpliftPlan, load_uplift_config, plan_uplift

TIERS = ("critical", "high", "watch", "low")
DEFAULT_PROFILE = "ai_usage"  # the app and `renewal-risk demo` open on this profile too
DEFAULT_HORIZON_DAYS = 180  # the GRR window the app and the command line use
MAX_ROWS = 200
T = TypeVar("T")
SAMPLE_SOURCE = "synthetic sample data"

# sort_by name -> (column, ascending)
RENEWAL_SORTS: dict[str, tuple[str, bool]] = {
    "priority": ("rank", True),
    "expected_loss": ("expected_arr_loss", False),
    "arr": ("arr", False),
    "churn": ("churn_probability", False),
    "renewal_date": ("days_to_renewal", True),
}
UPLIFT_ACTIONS = ("full", "index_only", "hold", "locked")
EXPANSION_STATUSES = ("target", "care", "fix_first")
LAPSED_PLAYS = ("work_now", "nurture", "watch")
# What this layer calls each churn-reason view -> what the analyzer calls it.
REASON_VIEWS = {"lost": "lost", "open": "at_risk"}


class AskError(ValueError):
    """A question the book can't answer as asked: the message says what to change."""


# ------------------------------------------------------------------------------------------ JSON-safe output


def clean(value: Any, digits: int = 4) -> Any:
    """Make a value JSON-safe: numpy and pandas scalars to Python, dates to ISO days, NaN to None."""
    if value is None or value is pd.NA or value is pd.NaT:  # NaT also passes for a datetime below
        return None
    if isinstance(value, dict):
        return {str(k): clean(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [clean(v, digits) for v in value]
    if isinstance(value, np.ndarray):
        return [clean(v, digits) for v in value.tolist()]
    if isinstance(value, pd.Timestamp):
        return None if pd.isna(value) else value.date().isoformat()
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return round(value, digits)
    return value


def _rows(df: pd.DataFrame, columns: Iterable[str]) -> list[dict[str, Any]]:
    keep = [c for c in columns if c in df.columns]
    return [clean(rec) for rec in df[keep].to_dict(orient="records")]


def _limit(limit: int | None, default: int = 25) -> int:
    n = default if limit is None else int(limit)
    if n < 1:
        raise AskError("limit must be 1 or more")
    return min(n, MAX_ROWS)


def _choices(values: str | Iterable[str] | None, allowed: Iterable[str], what: str) -> list[str] | None:
    """A list of allowed names from a list or a comma-separated string; None when nothing was given."""
    if values is None:
        return None
    items = [values] if isinstance(values, str) else list(values)
    out = [p.strip().lower().replace(" ", "_").replace("-", "_") for v in items for p in str(v).split(",")]
    out = [p for p in out if p]
    allowed = tuple(allowed)
    bad = sorted(set(out) - set(allowed))
    if bad:
        raise AskError(f"Unknown {what}: {', '.join(bad)}. Choose from {', '.join(allowed)}.")
    return out or None


def _contains(series: pd.Series, text: str) -> pd.Series:
    return series.astype(str).str.lower().str.contains(text.strip().lower(), regex=False, na=False)


# ------------------------------------------------------------------------------------------------ quarters

_QUARTER_RE = re.compile(r"^(?:fy\s*(?P<fy1>\d{4})\s*)?q(?P<q>[1-4])(?:\s*(?:fy)?\s*(?P<fy2>\d{4}))?$")
_KEY_RE = re.compile(r"^(?P<fy>\d{4})\s*-\s*q?(?P<q>[1-4])$")


def resolve_quarter(text: str, as_of: date, start_month: int = 1) -> Quarter:
    """A fiscal quarter from words: "this quarter", "next quarter", "last quarter", "Q1 2027", "2027-Q1",
    "FY2028 Q1" or "Q2" (the next Q2 on or after today's quarter). Follows the forecast's fiscal year."""
    t = re.sub(r"\s+", " ", str(text).strip().lower()).replace("quarter", "").strip()
    current = fiscal_quarter(as_of, start_month)
    if t in ("", "this", "current", "this fiscal"):
        return current
    if t == "next":
        return fiscal_quarter(current.end + timedelta(days=1), start_month)
    if t in ("last", "previous", "prior"):
        return fiscal_quarter(current.start - timedelta(days=1), start_month)
    m = _KEY_RE.match(t.replace(" ", ""))
    if m:
        fy, q = int(m["fy"]), int(m["q"])
    else:
        m = _QUARTER_RE.match(t)
        if not m:
            raise AskError(
                f"Couldn't read the quarter {text!r}. Try 'this quarter', 'next quarter', 'Q1 2027' or '2027-Q1'."
            )
        q = int(m["q"])
        fy_text = m["fy1"] or m["fy2"]
        if fy_text is None:  # a bare "Q2": the next one from today's quarter
            probe = current
            for _ in range(4):
                if probe.key.endswith(f"-{q}"):
                    return probe
                probe = fiscal_quarter(probe.end + timedelta(days=1), start_month)
        fy = int(fy_text) if fy_text else current.start.year
    # walk from today's quarter to the one with that key (keys are "<fiscal year>-<quarter>")
    key = f"{fy}-{q}"
    probe = current
    step = 1 if key >= current.key else -1
    for _ in range(80):
        if probe.key == key:
            return probe
        nxt = probe.end + timedelta(days=1) if step > 0 else probe.start - timedelta(days=1)
        probe = fiscal_quarter(nxt, start_month)
    raise AskError(f"The quarter {text!r} is more than 20 years from {as_of}")


# --------------------------------------------------------------------------------------------- the session


@dataclass
class ToolConfigs:
    """Each tool's rules, with the settings file's sections applied (as the command line does)."""

    scoring: ScorecardConfig
    uplift: UpliftConfig
    expansion: ExpansionConfig
    forecast: ForecastConfig
    outreach: OutreachConfig
    reasons: ReasonsConfig
    lapsed: LapsedConfig
    saves: SavesConfig
    qbr: QbrConfig
    playbook: Playbook
    settings_file: str | None = None

    @classmethod
    def load(cls, profile: str, settings: str | Path | None = None, playbook: str | Path | None = None) -> ToolConfigs:
        s = rs.load_settings(settings)

        def part(name: str) -> dict[str, Any] | None:
            return s.section(name) or None

        try:
            return cls(
                scoring=load_config(profile, settings=part("scoring")),
                uplift=load_uplift_config(settings=part("uplift")),
                expansion=load_expansion_config(settings=part("expansion")),
                forecast=load_forecast_config(settings=part("forecast")),
                outreach=load_outreach_config(settings=part("outreach")),
                reasons=load_reasons_config(settings=part("reasons")),
                lapsed=load_lapsed_config(settings=part("lapsed")),
                saves=load_saves_config(settings=part("saves")),
                qbr=load_qbr_config(None),
                playbook=load_playbook(playbook),
                settings_file=str(s.path) if s.path is not None and not s.empty else None,
            )
        except (TypeError, KeyError) as exc:
            raise AskError(f"The settings file has a value the tools can't use: {exc}") from exc


@dataclass
class BookSession:
    """One scored book and everything built from it, built once and kept for the session."""

    book: pd.DataFrame
    result: ScoreResult
    model: RiskModel | None
    configs: ToolConfigs
    source: str
    synthetic: bool
    quality: DataQualityReport | None = None
    lost: pd.DataFrame | None = None  # scored past renewals that churned or contracted (for churn reasons)
    notes: pd.DataFrame | None = None  # account notes (for churn reasons)
    quarterly: pd.DataFrame | None = None  # quarterly history (for the QBR trend)
    lapsed_accounts: pd.DataFrame | None = None  # customers who left direct support
    save_tracker: Callable[[], tuple[pd.DataFrame, list[str]]] | None = None  # plays run and renewal outcomes
    files: dict[str, str] = field(default_factory=dict)
    _cache: dict[str, Any] = field(default_factory=dict, repr=False)

    # ---------------------------------------------------------------- loading

    @classmethod
    def sample(
        cls,
        profile: str = DEFAULT_PROFILE,
        *,
        as_of: date | None = None,
        settings: str | Path | None = None,
        add_ons: bool = True,
        accounts: int = 600,
        history: int = 4000,
    ) -> BookSession:
        """The synthetic sample book, as `renewal-risk demo` and the app build it."""
        from .notes_synth import generate_notes
        from .synth import generate_book, generate_history, generate_quarterly_history

        _check_profile(profile)
        as_of = as_of or date.today()
        cfg = ToolConfigs.load(profile, settings)
        hist, _ = ingest(generate_history(history, profile=profile, as_of=as_of), as_of=as_of, require_outcome=True)
        model = train(hist, cfg.scoring)
        book, report = ingest(generate_book(accounts, profile=profile, as_of=as_of), as_of=as_of)
        if add_ons:
            from .cli import simulated_sources
            from .sources import apply_sources

            book, run = apply_sources(book, simulated_sources(), as_of=as_of)
            run.record(report, book)
        result = score(
            book,
            cfg.scoring,
            model,
            as_of=as_of,
            horizon_days=DEFAULT_HORIZON_DAYS,
            quality=report,
            playbook=cfg.playbook,
        )
        lost = score_lost(lost_renewals(hist, as_of), cfg.scoring, playbook=cfg.playbook)
        return cls(
            book=book,
            result=result,
            model=model,
            configs=cfg,
            source=SAMPLE_SOURCE,
            synthetic=True,
            quality=report,
            lost=lost,
            notes=generate_notes(result.accounts, lost, profile=profile, as_of=as_of),
            quarterly=generate_quarterly_history(book, profile=profile, as_of=as_of),
            lapsed_accounts=generate_lapsed(40, as_of=as_of),
            save_tracker=lambda: (generate_saves(hist, cfg.scoring, as_of=as_of, open_book=result.accounts), []),
        )

    @classmethod
    def from_files(
        cls,
        book: str | Path,
        *,
        profile: str | None = None,
        model: str | Path | None = None,
        history: str | Path | None = None,
        notes: str | Path | None = None,
        quarterly: str | Path | None = None,
        lapsed: str | Path | None = None,
        saves: str | Path | None = None,
        mapping: str | Path | None = None,
        sources: str | Path | None = None,
        settings: str | Path | None = None,
        playbook: str | Path | None = None,
        as_of: date | None = None,
    ) -> BookSession:
        """Your own book. ``model`` (from `renewal-risk train`) or ``history`` (past renewals with outcomes,
        trained on at load) calibrates the risk; without either the scorecard's prior is used."""
        paths = {
            "book": book,
            "model": model,
            "history": history,
            "notes": notes,
            "quarterly": quarterly,
            "lapsed": lapsed,
            "saves": saves,
            "mapping": mapping,
            "sources": sources,
            "playbook": playbook,
        }
        files = {k: str(_existing(v, k)) for k, v in paths.items() if v}
        risk_model = RiskModel.load(files["model"]) if "model" in files else None
        profile = profile or (risk_model.profile if risk_model is not None else None) or "saas"
        _check_profile(profile)
        cfg = ToolConfigs.load(profile, settings, files.get("playbook"))
        col_map = load_mapping(files.get("mapping"))
        frame, report = ingest(files["book"], as_of=as_of, mapping=col_map)
        if "sources" in files:
            from .sources import apply_sources, load_sources_config

            frame, run = apply_sources(frame, load_sources_config(files["sources"]), as_of=as_of or date.today())
            run.record(report, frame)
        hist = None
        if "history" in files:
            hist, _ = ingest(files["history"], as_of=as_of, mapping=col_map, require_outcome=True)
            if risk_model is None:
                risk_model = train(hist, cfg.scoring)
        result = score(
            frame,
            cfg.scoring,
            risk_model,
            as_of=as_of,
            horizon_days=DEFAULT_HORIZON_DAYS,
            quality=report,
            playbook=cfg.playbook,
        )
        day = pd.Timestamp(result.summary["as_of"]).date()
        lost = score_lost(lost_renewals(hist, day), cfg.scoring, playbook=cfg.playbook) if hist is not None else None
        lapsed_df = read_lapsed(files["lapsed"]) if "lapsed" in files else None
        tracked = read_tracker(files["saves"]) if "saves" in files else None
        return cls(
            book=frame,
            result=result,
            model=risk_model,
            configs=cfg,
            source=Path(files["book"]).name,
            synthetic=False,
            quality=report,
            lost=lost,
            notes=load_notes(files["notes"]) if "notes" in files else None,
            quarterly=load_history(files["quarterly"]) if "quarterly" in files else None,
            lapsed_accounts=lapsed_df,
            save_tracker=(lambda: tracked) if tracked is not None else None,
            files=files,
        )

    # ---------------------------------------------------------------- plans, built on first use

    @property
    def as_of(self) -> date:
        return pd.Timestamp(self.result.summary["as_of"]).date()

    @property
    def profile(self) -> str:
        return str(self.result.summary["profile"])

    def _cached(self, key: str, build: Callable[[], T]) -> T:
        if key not in self._cache:
            self._cache[key] = build()
        return cast(T, self._cache[key])

    def uplift_plan(self) -> UpliftPlan:
        return self._cached("uplift", lambda: plan_uplift(self.result, self.book, self.configs.uplift, self.model))

    def expansion_plan(self) -> ExpansionPlan:
        return self._cached("expansion", lambda: find_expansion(self.result, self.book, self.configs.expansion))

    def forecast_plan(self) -> Forecast:
        def build() -> Forecast:
            book = self.book
            if self.synthetic and REP_CALL_FIELD not in book.columns:  # as `renewal-risk forecast --demo` does
                calls = simulated_rep_calls(self.result.accounts)
                book = book.merge(
                    pd.DataFrame({"account_id": self.result.accounts["account_id"], REP_CALL_FIELD: calls.to_numpy()}),
                    on="account_id",
                    how="left",
                )
            return build_forecast(
                self.result,
                book,
                uplift=self.uplift_plan(),
                model=self.model,
                expansion=expansion_from_plan(self.expansion_plan()),
                config=self.configs.forecast,
            )

        return self._cached("forecast", build)

    def reasons_report(self) -> ReasonsReport | None:
        notes = self.notes
        if notes is None:
            return None
        return self._cached(
            "reasons",
            lambda: analyze_reasons(
                notes,
                open_result=self.result,
                lost=self.lost,
                config=self.configs.reasons,
                classifier="rules",  # keyword rules only: never a paid Claude call from here
                playbook=self.configs.playbook,
            ),
        )

    def lapsed_plan(self) -> LapsedPlan | None:
        lapsed = self.lapsed_accounts
        if lapsed is None:
            return None
        return self._cached("lapsed", lambda: plan_lapsed(lapsed, self.configs.lapsed, as_of=self.as_of))

    def saves_report(self) -> SavesReport | None:
        load = self.save_tracker
        if load is None:
            return None

        def build() -> SavesReport:
            tracker, warnings = load()
            return review_saves(
                tracker,
                self.configs.saves,
                as_of=self.as_of,
                warnings=warnings,
                fiscal_year_start_month=self.configs.forecast.fiscal_year_start_month,
            )

        return self._cached("saves", build)

    # ---------------------------------------------------------------- finding an account

    def find(self, account: str) -> pd.Series:
        """An account by ID, by exact name, or by a piece of its name that fits only one account."""
        a = self.result.accounts
        key = str(account).strip()
        if not key:
            raise AskError("Name an account (its ID or its name)")
        ids = a["account_id"].astype(str)
        names = a["account_name"].astype(str) if "account_name" in a.columns else ids
        for hit in (a[ids.str.lower() == key.lower()], a[names.str.strip().str.lower() == key.lower()]):
            if len(hit) == 1:
                return hit.iloc[0]
            if len(hit) > 1:
                raise AskError(f"More than one account is named {key!r}: {_listing(hit)}. Use the account ID.")
        hit = a[_contains(names, key) | _contains(ids, key)]
        if len(hit) == 1:
            return hit.iloc[0]
        if len(hit) > 1:
            raise AskError(f"{len(hit)} accounts match {key!r}: {_listing(hit)}. Use the account ID or full name.")
        raise AskError(f"No account matches {key!r} in this book. list_renewals shows the accounts.")

    # ---------------------------------------------------------------- answers

    def describe(self) -> dict[str, Any]:
        """Where the book came from and which questions it can answer."""
        s = self.result.summary
        notes = []
        if self.quality is not None and self.quality.dropped:
            notes.append(
                "Some rows were left out, so their ARR is missing from every number: "
                + "; ".join(self.quality.dropped_lines())
                + "."
            )
        if self.synthetic:
            notes.append(
                "This is synthetic sample data, not a real customer book. Load your own export with load_book."
            )
        if self.model is None:
            notes.append(
                "No trained model or renewal history was given, so churn odds come from the scorecard alone and "
                "aren't calibrated. Train on past renewals (renewal-risk train) for calibrated odds."
            )
        return clean(
            {
                "source": self.source,
                "synthetic": self.synthetic,
                "profile": s["profile"],
                "profile_label": s["profile_label"],
                "as_of": s["as_of"],
                "risk_source": s["risk_source"],
                "accounts": s["accounts"],
                "settings_file": self.configs.settings_file,
                "can_answer": {
                    "renewals_and_accounts": True,
                    "forecast": True,
                    "price_uplift": True,
                    "expansion": True,
                    "outreach_drafts": True,
                    "qbr": True,
                    "qbr_quarterly_trend": self.quarterly is not None,
                    "churn_reasons": self.notes is not None,
                    "return_to_support": self.lapsed_accounts is not None,
                    "save_results": self.save_tracker is not None,
                },
                "notes": notes,
            }
        )

    def overview(self) -> dict[str, Any]:
        s = self.result.summary
        fc = s["forecast"]
        q = self.quality
        return clean(
            {
                "book": self.describe(),
                "this_week": (s.get("this_week") or {}).get("lines", []),
                "totals": {
                    "arr_up_for_renewal": s["total_arr"],
                    "expected_arr_loss": s["expected_arr_loss"],
                    "expected_grr": fc.get("expected_grr"),
                    "grr_p10": fc.get("grr_p10"),
                    "grr_p90": fc.get("grr_p90"),
                    "grr_window_days": fc.get("horizon_days"),
                    "expected_churned_logos": fc.get("expected_churned_logos"),
                },
                "by_tier": [
                    {"tier": t, "accounts": s["accounts_by_tier"].get(t, 0), "arr": s["arr_by_tier"].get(t, 0.0)}
                    for t in TIERS
                ],
                "tiers_by_window": s["tiers_by_window"],
                "overdue_renewals": s.get("overdue_renewals"),
                "watermelons": s.get("watermelons"),
                "health_bands": s.get("health_bands"),
                "top_plays": s.get("plays", [])[:6],
                "data_quality": (
                    {
                        "rows_in": q.rows_in,
                        "rows_scored": q.rows_out,
                        "rows_left_out": q.dropped_lines(),
                        "warnings": q.warnings[:10],
                    }
                    if q
                    else None
                ),
                "glossary": {
                    "risk_tier": "critical, high, watch or low, from churn odds, downsell odds and dollars at stake",
                    "expected_arr_loss": "ARR times churn odds, plus expected downsell",
                    "watermelons": "accounts that look green on health but carry high churn odds",
                    "grr_p10": "GRR in a bad quarter (10th percentile of 5,000 simulations)",
                },
            }
        )

    def renewals(
        self,
        *,
        min_arr: float | None = None,
        max_arr: float | None = None,
        tiers: str | Iterable[str] | None = None,
        quarter: str | None = None,
        renews_within_days: int | None = None,
        segment: str | None = None,
        owner: str | None = None,
        alert: str | None = None,
        play: str | None = None,
        watermelons_only: bool = False,
        sort_by: str = "priority",
        limit: int | None = 25,
    ) -> dict[str, Any]:
        a = self.result.accounts.copy()
        tier_list = _choices(tiers, TIERS, "risk tier")
        if sort_by not in RENEWAL_SORTS:
            raise AskError(f"sort_by must be one of {', '.join(RENEWAL_SORTS)}")
        applied: dict[str, Any] = {}
        if min_arr is not None:
            a = a[a["arr"] >= float(min_arr)]
            applied["min_arr"] = min_arr
        if max_arr is not None:
            a = a[a["arr"] <= float(max_arr)]
            applied["max_arr"] = max_arr
        if tier_list:
            a = a[a["risk_tier"].isin(tier_list)]
            applied["tiers"] = tier_list
        if quarter:
            qtr = resolve_quarter(quarter, self.as_of, self.configs.forecast.fiscal_year_start_month)
            dates = pd.to_datetime(a["renewal_date"], errors="coerce")
            inside = (dates >= pd.Timestamp(qtr.start)) & (dates <= pd.Timestamp(qtr.end))
            current = fiscal_quarter(self.as_of, self.configs.forecast.fiscal_year_start_month)
            if qtr.key == current.key:  # overdue renewals still to close land in this quarter, as in the forecast
                inside |= dates < pd.Timestamp(qtr.start)
            a = a[inside]
            applied["quarter"] = {
                "label": qtr.label,
                "start": qtr.start,
                "end": qtr.end,
                "includes_overdue": qtr.key == current.key,
            }
        if renews_within_days is not None:
            a = a[a["days_to_renewal"] <= int(renews_within_days)]
            applied["renews_within_days"] = int(renews_within_days)
        if segment:
            a = a[_contains(a["segment"], segment)] if "segment" in a.columns else a.iloc[0:0]
            applied["segment"] = segment
        if owner:
            a = a[_contains(a["csm_owner"], owner)] if "csm_owner" in a.columns else a.iloc[0:0]
            applied["owner"] = owner
        if alert:
            text = alert.strip().lower()
            a = a[
                a["alerts"].map(
                    lambda items: any(
                        text in str(x.get("id", "")).lower() or text in str(x.get("message", "")).lower()
                        for x in (items or [])
                    )
                )
            ]
            applied["alert"] = alert
        if play:
            a = a[_contains(a["save_play"], play)]
            applied["play"] = play
        if watermelons_only:
            a = a[a["watermelon"].astype(bool)]
            applied["watermelons_only"] = True
        col, asc = RENEWAL_SORTS[sort_by]
        a = a.sort_values(col, ascending=asc, kind="stable")
        n = _limit(limit)
        shown = a.head(n).copy()
        shown["overdue"] = shown["days_to_renewal"] < 0
        shown["alerts"] = shown["alerts"].map(lambda items: [x.get("message") for x in (items or [])])
        return clean(
            {
                "book": self.source,
                "as_of": self.as_of,
                "filters": applied,
                "sorted_by": sort_by,
                "matched": len(a),
                "matched_arr": float(a["arr"].sum()),
                "matched_expected_arr_loss": float(a["expected_arr_loss"].sum()),
                "matched_by_tier": {t: int((a["risk_tier"] == t).sum()) for t in TIERS if (a["risk_tier"] == t).any()},
                "shown": len(shown),
                "renewals": _rows(
                    shown,
                    [
                        "rank",
                        "account_id",
                        "account_name",
                        "segment",
                        "csm_owner",
                        "arr",
                        "renewal_date",
                        "days_to_renewal",
                        "overdue",
                        "risk_tier",
                        "tier_reason",
                        "churn_probability",
                        "contraction_probability",
                        "expected_arr_loss",
                        "expected_downsell",
                        "health_score",
                        "watermelon",
                        "top_reason",
                        "alerts",
                        "save_play",
                        "play_owner",
                        "act_by",
                    ],
                ),
            }
        )

    def account(self, account: str) -> dict[str, Any]:
        row = self.find(account)
        aid = str(row["account_id"])
        out: dict[str, Any] = {
            "account": {
                k: row.get(k)
                for k in (
                    "rank",
                    "account_id",
                    "account_name",
                    "segment",
                    "csm_owner",
                    "arr",
                    "renewal_date",
                    "days_to_renewal",
                    "renewal_window",
                    "act_by",
                    "risk_tier",
                    "tier_reason",
                    "churn_probability",
                    "contraction_probability",
                    "expected_arr_loss",
                    "expected_downsell",
                    "health_score",
                    "health_band",
                    "confidence",
                    "watermelon",
                    "risk_source",
                )
                if k in row.index
            },
            "group_scores": {
                k.removesuffix("_score"): row[k]
                for k in row.index
                if k.endswith("_score") and k != "health_score" and pd.notna(row[k])
            },
            "risk_drivers": row.get("risk_drivers"),
            "protective_factors": row.get("protective_factors"),
            "health_points_lost": row.get("scorecard_gaps"),
            "alerts": row.get("alerts"),
            "save_play": {
                "play": row.get("save_play"),
                "motion": row.get("play_motion"),
                "owner": row.get("play_owner"),
                "timing": row.get("play_timing"),
                "actions": row.get("play_actions"),
                "cadence": row.get("play_cadence"),
                "escalation": row.get("play_escalation"),
                "talk_track": row.get("play_talk_track"),
                "exit_criteria": row.get("play_exit_criteria"),
                "supporting_plays": row.get("supporting_plays"),
            },
        }
        up = self.uplift_plan().accounts
        hit = up[up["account_id"].astype(str) == aid]
        if len(hit):
            out["price_uplift"] = _rows(
                hit,
                ["action_label", "uplift_pct", "arr_added", "renewal_arr", "guard", "rationale", "multi_year_offer"],
            )[0]
        xp = self.expansion_plan().accounts
        hit = xp[xp["account_id"].astype(str) == aid]
        out["expansion"] = (
            _rows(
                hit,
                [
                    "status_label",
                    "motion_label",
                    "potential_arr",
                    "likelihood",
                    "expected_arr",
                    "when",
                    "why",
                    "caveats",
                    "play",
                ],
            )[0]
            if len(hit)
            else None
        )
        fa = self.forecast_plan().accounts
        hit = fa[fa["account_id"].astype(str) == aid]
        if len(hit):
            out["forecast"] = _rows(
                hit, ["quarter", "category_label", "category_reason", "expected_renewed_net", "expected_loss"]
            )[0]
        rep = self.reasons_report()
        if rep is not None:
            ra = rep.accounts
            hit = ra[(ra["account_id"].astype(str) == aid) & (ra["view"] == REASON_VIEWS["open"])]
            out["churn_reason"] = (
                _rows(hit, ["primary_label", "group", "contributing", "confidence", "evidence", "basis"])[0]
                if len(hit)
                else None
            )
        out["book"] = self.source
        out["as_of"] = self.as_of
        return clean(out)

    def forecast(self, quarter: str | None = None, *, top: int = 10) -> dict[str, Any]:
        fc = self.forecast_plan()
        fields = [
            "quarter",
            "start",
            "end",
            "partial",
            "renewals",
            "arr_up_for_renewal",
            "slipped_renewals",
            "slipped_arr",
            "commit",
            "most_likely_gross",
            "most_likely_net",
            "best_case",
            "at_risk_renewals",
            "at_risk_arr",
            "at_risk_expected_loss",
            "expected_loss",
            "expected_uplift",
            "expected_expansion",
            "grr_commit",
            "grr_most_likely",
            "grr_p10",
            "grr_p90",
            "grr_best_case",
            "nrr_most_likely",
            "nrr_p10",
            "nrr_p90",
            "nrr_best_case",
        ]
        out: dict[str, Any] = {
            "book": self.source,
            "as_of": self.as_of,
            "headline": forecast_headline(fc),
            "basis": (
                "Most likely and the P10 to P90 range come from 5,000 simulations of the churn and downsell odds. "
                "NRR adds the recommended price increases (weighted by renewal odds) and expected expansion from "
                "the expansion finder. Commit counts only renewals that pass the commit rules."
            ),
            "fiscal_year_start_month": fc.config.fiscal_year_start_month,
            "next_365_days": {k: fc.summary["total"].get(k) for k in fields if k in fc.summary["total"]},
            "quarters": _rows(fc.quarters, fields),
        }
        if quarter:
            qtr = resolve_quarter(quarter, self.as_of, fc.config.fiscal_year_start_month)
            rows = fc.quarters[fc.quarters["quarter_key"].astype(str) == qtr.key]
            if rows.empty:
                raise AskError(
                    f"{qtr.label} has no renewals in the forecast window "
                    f"(it covers {len(fc.quarters)} quarters from {self.as_of})."
                )
            acc = fc.accounts[fc.accounts["quarter_key"].astype(str) == qtr.key]
            out["selected_quarter"] = _rows(rows, fields)[0]
            out["biggest_expected_losses"] = _rows(
                acc.sort_values("expected_loss", ascending=False).head(_limit(top, 10)),
                [
                    "account_id",
                    "account_name",
                    "arr",
                    "renewal_date",
                    "risk_tier",
                    "category_label",
                    "churn_probability",
                    "expected_loss",
                    "top_reason",
                    "save_play",
                ],
            )
        return clean(out)

    def expansion(
        self,
        *,
        status: str | Iterable[str] | None = None,
        motion: str | None = None,
        min_expected_arr: float | None = None,
        limit: int | None = 20,
    ) -> dict[str, Any]:
        plan = self.expansion_plan()
        a = plan.accounts
        statuses = _choices(status, EXPANSION_STATUSES, "status")
        if statuses:
            a = a[a["status"].isin(statuses)]
        if motion:
            a = a[_contains(a["motion_label"], motion) | _contains(a["primary_motion"], motion)]
        if min_expected_arr is not None:
            a = a[a["expected_arr"] >= float(min_expected_arr)]
        s = plan.summary
        return clean(
            {
                "book": self.source,
                "as_of": self.as_of,
                "summary": {
                    k: s.get(k)
                    for k in (
                        "accounts_with_signals",
                        "potential_arr",
                        "expected_arr",
                        "held_back_potential_arr",
                        "by_status",
                        "by_motion",
                        "nrr",
                    )
                },
                "statuses": {
                    "target": "healthy and ready to expand",
                    "care": "expand, but mind the renewal risk",
                    "fix_first": "renewal risk too high: fix the account before asking for more",
                },
                "matched": len(a),
                "matched_expected_arr": float(a["expected_arr"].sum()),
                "accounts": _rows(
                    a.head(_limit(limit, 20)),
                    [
                        "rank",
                        "account_id",
                        "account_name",
                        "segment",
                        "arr",
                        "risk_tier",
                        "renewal_date",
                        "status_label",
                        "motion_label",
                        "potential_arr",
                        "likelihood",
                        "expected_arr",
                        "when",
                        "why",
                        "caveats",
                        "play",
                        "play_owner",
                    ],
                ),
            }
        )

    def uplift(
        self,
        *,
        action: str | Iterable[str] | None = None,
        min_arr: float | None = None,
        sort_by: str = "arr_added",
        limit: int | None = 20,
    ) -> dict[str, Any]:
        plan = self.uplift_plan()
        a = plan.accounts
        actions = _choices(action, UPLIFT_ACTIONS, "action")
        if actions:
            a = a[a["action"].isin(actions)]
        if min_arr is not None:
            a = a[a["arr"] >= float(min_arr)]
        sorts = {"arr_added": ("arr_added", False), "arr": ("arr", False), "renewal_date": ("days_to_renewal", True)}
        if sort_by not in sorts:
            raise AskError(f"sort_by must be one of {', '.join(sorts)}")
        col, asc = sorts[sort_by]
        a = a.sort_values(col, ascending=asc, kind="stable")
        s = plan.summary
        held = sorted(s.get("held_reasons", {}).items(), key=lambda kv: -kv[1].get("arr", 0.0))[:8]
        return clean(
            {
                "book": self.source,
                "as_of": self.as_of,
                "summary": {
                    "index": s.get("index"),
                    "base_pct": s.get("base_pct"),
                    "arr_added": s.get("arr_added"),
                    "risk_adjusted_arr_added": s.get("risk_adjusted_arr_added"),
                    "accounts_raised": s.get("accounts_raised"),
                    "avg_uplift_raised_pct": s.get("avg_uplift_raised_pct"),
                    "by_action": s.get("by_action"),
                    "top_reasons_held_back": dict(held),
                    "model_check": s.get("model_check"),
                },
                "actions": {
                    "full": "raise above the index, backed by value evidence",
                    "index_only": "raise by the price index only",
                    "hold": "hold flat: the renewal is too risky to raise",
                    "locked": "contract locks the price",
                },
                "matched": len(a),
                "accounts": _rows(
                    a.head(_limit(limit, 20)),
                    [
                        "account_id",
                        "account_name",
                        "arr",
                        "renewal_date",
                        "risk_tier",
                        "churn_probability",
                        "action_label",
                        "uplift_pct",
                        "arr_added",
                        "risk_adjusted_arr_added",
                        "guard",
                        "rationale",
                        "multi_year_offer",
                    ],
                ),
            }
        )

    def churn_reasons(self, *, view: str = "both", cause: str | None = None, limit: int | None = 15) -> dict[str, Any]:
        if view not in ("both", "lost", "open"):
            raise AskError("view must be both, lost or open")
        rep = self.reasons_report()
        if rep is None:
            return {
                "available": False,
                "why": (
                    "Churn reasons need account notes (account_id, date, source, text). Load the book again with "
                    "notes, and past renewals with outcomes for the lost-ARR view."
                ),
            }
        s = rep.summary
        out: dict[str, Any] = {
            "available": True,
            "book": self.source,
            "as_of": self.as_of,
            "headline": reasons_headline(s, rep.config),
            "labeled_by": "keyword rules (no Claude call)",
            "notes_read": s.get("notes"),
        }

        def causes(part: dict[str, Any] | None) -> list[dict[str, Any]]:
            if not part:
                return []
            keep = ("label", "group", "accounts", "dollars", "share", "owner", "fix")
            rows = []
            for key, c in (part.get("by_cause") or {}).items():
                rows.append({"cause": key, **{k: c.get(k) for k in keep}, "quotes": (c.get("quotes") or [])[:2]})
            return rows

        for name, key in REASON_VIEWS.items():
            if view in (name, "both") and s.get(key):
                part = s[key]
                out[name] = {
                    **{k: v for k, v in part.items() if k != "by_cause" and not isinstance(v, (dict, list))},
                    "by_cause": causes(part),
                }
        if cause:
            a = rep.accounts
            if view != "both":
                a = a[a["view"] == REASON_VIEWS[view]]
            a = a[_contains(a["primary_cause"], cause) | _contains(a["primary_label"], cause)]
            a = a.assign(view=a["view"].map({v: k for k, v in REASON_VIEWS.items()}))
            out["accounts_with_cause"] = _rows(
                a.sort_values("dollars", ascending=False).head(_limit(limit, 15)),
                [
                    "view",
                    "account_id",
                    "account_name",
                    "arr",
                    "dollars",
                    "risk_tier",
                    "primary_label",
                    "contributing",
                    "confidence",
                    "evidence",
                    "play",
                    "outcome",
                    "renewal_date",
                ],
            )
        return clean(out)

    def return_to_support(self, *, play: str | Iterable[str] | None = None, limit: int | None = 15) -> dict[str, Any]:
        plan = self.lapsed_plan()
        if plan is None:
            return {
                "available": False,
                "why": (
                    "Return to support needs a CSV of customers who left direct support (columns in docs/lapsed.md). "
                    "Load the book again with that file."
                ),
            }
        a = plan.accounts
        plays = _choices(play, LAPSED_PLAYS, "play")
        if plays:
            a = a[a["play"].isin(plays)]
        a = a.sort_values("expected_value", ascending=False, kind="stable")
        s = plan.summary
        return clean(
            {
                "available": True,
                "book": "synthetic sample data" if self.synthetic else self.files.get("lapsed", ""),
                "as_of": self.as_of,
                "headline": lapsed_headline(plan),
                "weights_validated": s.get("weights_validated"),
                "weights_note": s.get("weights_note"),
                "summary": {k: v for k, v in s.items() if k not in ("weights_note",)},
                "matched": len(a),
                "accounts": _rows(
                    a.head(_limit(limit, 15)),
                    [
                        "account_id",
                        "account_name",
                        "product",
                        "months_lapsed",
                        "last_annual_fee",
                        "return_probability",
                        "play_label",
                        "back_support",
                        "upcharge",
                        "reinstatement",
                        "quote_total",
                        "expected_value",
                        "cost_of_waiting_3mo",
                        "repurchase_cheaper",
                        "why",
                        "next_step",
                    ],
                ),
            }
        )

    def save_results(self, *, status: str | None = None, limit: int | None = 15) -> dict[str, Any]:
        """How tracked renewals ended, by tier, play and forecast call. ``status`` also lists renewals."""
        report = self.saves_report()
        if report is None:
            return {
                "available": False,
                "why": (
                    "Save results need a save tracker: the CSV `renewal-risk saves` keeps of plays run and how each "
                    "renewal ended (docs/saves.md). Load the book again with that file."
                ),
            }
        s = report.summary
        out: dict[str, Any] = {
            "available": True,
            "book": "synthetic sample data" if self.synthetic else self.files.get("saves", ""),
            "headline": saves_headline(report),
            "read_this_first": s["not_proof"],
            "play_against_no_play": comparison_line(s),
            **{k: v for k, v in s.items() if k != "not_proof"},
        }
        if status is not None:
            words = {"closed": "closed", "open": "open", "outcome_missing": "outcome missing"}
            want = _choices(status, tuple(words), "status") or []
            t = results_table(report)
            t = t[t["status"].isin([words[w] for w in want])]
            out["matched"] = len(t)
            out["renewals"] = _rows(t.sort_values("arr", ascending=False).head(_limit(limit, 15)), list(t.columns))
        return clean(out)

    def outreach(self, account: str) -> dict[str, Any]:
        row = self.find(account)
        plan = build_outreach(
            self.result,
            self.book,
            accounts=[str(row["account_id"])],
            top=0,
            config=self.configs.outreach,
            qbr_config=self.configs.qbr,
            claude=False,  # rules-based drafts: no API key, no cost
            note="Drafted from synthetic sample data" if self.synthetic else "",
        )
        d = plan.drafts[0]
        return clean(
            {
                "sent": False,
                "note": "Drafts only: nothing was sent. The internal section is for the account team, not the "
                "customer.",
                "account_id": d.account_id,
                "account_name": d.account_name,
                "risk_tier": d.risk_tier,
                "play": d.play,
                "to": d.to,
                "sequence": [
                    {
                        "touch": t.touch,
                        "channel": t.channel,
                        "send_on": t.send_on,
                        "subject": t.subject,
                        "body": t.body,
                        "internal_note": t.internal_note,
                    }
                    for t in d.touches
                ],
                "internal_do_not_share": d.internal,
                "draft_checks": draft_problems(d, self.configs.outreach) or "passed",
            }
        )

    def qbr(self, account: str) -> dict[str, Any]:
        row = self.find(account)
        q = build_qbr(
            self.result,
            self.book,
            str(row["account_id"]),
            history=self.quarterly,
            config=self.configs.qbr,
            note="Prepared from synthetic sample data" if self.synthetic else "",
        )
        return clean(
            {
                "account_id": q.account_id,
                "account_name": q.account_name,
                "period": q.period,
                "customer_deck_markdown": qbr_markdown(q),
                "internal_prep_markdown_do_not_share": prep_markdown(q),
                "note": "The deck is customer-facing. The prep sheet is internal: never send it to the customer.",
            }
        )


def _check_profile(profile: str) -> None:
    names = list(list_profiles())
    if profile not in names:
        raise AskError(f"Unknown profile {profile!r}. Profiles: {', '.join(names)}")


def _existing(path: str | Path, what: str) -> Path:
    p = Path(str(path)).expanduser()
    if not p.is_file():
        raise AskError(f"The {what} file {str(p)!r} doesn't exist or isn't a file")
    return p.resolve()


def _listing(hit: pd.DataFrame, n: int = 8) -> str:
    items = [f"{r['account_name']} ({r['account_id']})" for _, r in hit.head(n).iterrows()]
    more = f" and {len(hit) - n} more" if len(hit) > n else ""
    return ", ".join(items) + more
