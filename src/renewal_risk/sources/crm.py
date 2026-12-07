"""What every CRM add-on shares: linking deals to accounts, the four relationship and deal signals, and the flow.

CRMs differ in what they call things (a HubSpot company is a Salesforce account and a Pipedrive organization; a
deal is an opportunity in Salesforce and Dynamics) and in how their APIs page, but the renewal questions are the
same everywhere:

========================  =================================================================================
days_since_last_meeting   days since anyone on your side last logged a call, meeting or email with the customer
price_increase_pct        the open renewal deal closing soonest, versus the account's current ARR, as a percent
competitor_eval           1 when a competitor field is filled in on the customer record or its open renewal
discount_pct              the discount on the most recent won deal
========================  =================================================================================

Each add-on turns its CRM's export (or API answers) into the same tidy tables, using these keys:

* **customer records**: ``record_id`` (the CRM's own ID), ``name``, ``account_ref`` (your account ID, if the CRM
  holds it), ``last_contacted``, ``competitor``.
* **deals**: ``deal_id``, ``deal_name``, ``amount``, ``close_date`` (expected), ``closed_at`` (actual, for closed
  deals), ``stage``, ``status`` (open, won or lost), ``pipeline``, ``deal_type``, ``is_closed``, ``is_won``,
  ``company_ref`` (the customer record's ``record_id``), ``company_name``, ``competitor``, ``discount``.
* **activities** (for CRMs that keep no last-contacted date on the customer record): ``company_ref``,
  ``company_name``, ``done_at``.

:class:`CrmSource` then does the rest the same way for every CRM, so a fix to the renewal logic reaches them all.
"""

from __future__ import annotations

import re
import time
from abc import abstractmethod
from collections.abc import Callable
from datetime import date, timedelta
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from .base import ConfigField, DataSource, SourceError, SourceResult
from .exports import (
    MATCH_FIELD,
    days_since,
    end_of,
    flags,
    match_records,
    normalize_export,
    numbers,
    read_export,
    timestamps,
)
from .http import Transport

CRM_PROVIDES: tuple[str, ...] = ("days_since_last_meeting", "price_increase_pct", "competitor_eval", "discount_pct")
MAX_PAGES = 1000

# A field or property name typed into a setting goes into an API query, so only plain names are allowed.
FIELD_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


# -- linking --------------------------------------------------------------------------------------------------
def link_records(
    records: pd.DataFrame,
    companies: pd.DataFrame,
    accounts: pd.DataFrame,
    warnings: list[str],
    *,
    service: str,
    noun: tuple[str, str] = ("deal", "deals"),
    parent: str = "companies",
) -> pd.DataFrame:
    """Give each deal (or activity) the account of its customer record: by the CRM's ID, otherwise by name."""
    out = records.copy()
    out["account_id"] = np.nan
    out["account_id"] = out["account_id"].astype(object)
    if "company_ref" in out.columns and "record_id" in companies.columns:
        by_record = dict(zip(companies["record_id"].astype(str), companies["account_id"], strict=True))
        first_ref = out["company_ref"].astype(str).str.split(r"[;,]").str[0].str.strip()
        out["account_id"] = first_ref.map(by_record)
    pending = out["account_id"].isna()
    if pending.any() and "company_name" in out.columns:
        by_name, _, _ = match_records(
            out.loc[pending, ["company_name"]].rename(columns={"company_name": "name"}),
            accounts,
            mode="name",
            service=service,
            one_per_account=False,
        )
        out.loc[pending, "account_id"] = by_name
    unlinked = int(out["account_id"].isna().sum())
    if unlinked:
        what = f"1 {noun[0]} is" if unlinked == 1 else f"{unlinked:,} {noun[1]} are"
        warnings.append(f"{what} on {parent} that matched no account and were not used.")
    return out


# -- deal logic -----------------------------------------------------------------------------------------------
def is_renewal(deals: pd.DataFrame, keyword: str, renewal_types: tuple[str, ...] = ("existingbusiness",)) -> pd.Series:
    """A deal whose name, pipeline, type or stage contains the keyword, or whose type is a renewal type."""
    hit = pd.Series(False, index=deals.index)
    for col in ("deal_name", "pipeline", "deal_type", "stage"):
        if col in deals.columns:
            hit |= deals[col].astype(str).str.lower().str.contains(keyword, regex=False, na=False)
    if renewal_types and "deal_type" in deals.columns:
        hit |= deals["deal_type"].astype(str).str.lower().str.replace(r"[^a-z]", "", regex=True).isin(renewal_types)
    return hit


def closed_won(deals: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Which deals are closed, and which of those were won, from whichever columns the CRM gives."""
    none = pd.Series(False, index=deals.index)
    stage = deals["stage"].astype(str) if "stage" in deals.columns else pd.Series("", index=deals.index)
    stage = stage.str.lower().str.replace(r"[^a-z]", "", regex=True)
    closed = flags(deals["is_closed"]) == 1 if "is_closed" in deals.columns else none
    won = flags(deals["is_won"]) == 1 if "is_won" in deals.columns else none
    closed = closed | stage.str.contains("closedwon|closedlost", regex=True)
    won = won | stage.str.contains("closedwon", regex=False)
    if "status" in deals.columns:
        status = deals["status"].astype(str).str.strip().str.lower()
        won = won | status.eq("won")
        closed = closed | status.isin({"won", "lost", "deleted"})
    return closed, won


def compute_crm_signals(
    companies: pd.DataFrame,
    deals: pd.DataFrame | None,
    accounts: pd.DataFrame,
    as_of: date,
    renewal_keyword: str = "renewal",
    renewal_types: tuple[str, ...] = ("existingbusiness",),
    activities: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """The four CRM signals per matched account. Companies (and deals, activities) carry ``account_id`` already."""
    cols = list(CRM_PROVIDES)
    matched = companies[companies["account_id"].notna()].copy()
    ids = sorted(set(matched["account_id"].astype(str)))
    out = pd.DataFrame(index=pd.Index(ids, name="account_id"), columns=cols, dtype=float)
    if not ids:
        return out
    matched["account_id"] = matched["account_id"].astype(str)
    if "last_contacted" in matched.columns:
        matched["days"] = days_since(matched["last_contacted"], as_of)
        out["days_since_last_meeting"] = matched.groupby("account_id")["days"].min().reindex(ids)
    if activities is not None and len(activities) and "done_at" in activities.columns:
        a = activities[activities["account_id"].notna()].copy()
        a["account_id"] = a["account_id"].astype(str)
        a = a[a["account_id"].isin(ids)]
        if len(a):
            done = timestamps(a["done_at"])
            a = a[done.notna() & (done < end_of(as_of))]  # an activity logged after the as-of date hadn't happened
            if len(a):
                a["days"] = days_since(a["done_at"], as_of)
                act_days = a.groupby("account_id")["days"].min().reindex(ids)
                out["days_since_last_meeting"] = pd.concat([out["days_since_last_meeting"], act_days], axis=1).min(
                    axis=1
                )
    comp_flag = pd.Series(np.nan, index=pd.Index(ids))
    have_competitor = "competitor" in matched.columns
    if have_competitor:
        comp_flag = flags(matched["competitor"]).groupby(matched["account_id"]).max().reindex(ids)

    if deals is not None and len(deals) and "account_id" in deals.columns:
        d = deals[deals["account_id"].astype(str).isin(ids)].copy()
        d["account_id"] = d["account_id"].astype(str)
        d["amount_num"] = numbers(d["amount"]) if "amount" in d.columns else np.nan
        d["close_ts"] = timestamps(d["close_date"]) if "close_date" in d.columns else pd.NaT
        if "closed_at" in d.columns:
            d["close_ts"] = timestamps(d["closed_at"]).fillna(d["close_ts"])
        closed, won = closed_won(d)
        renewal_open = d[is_renewal(d, renewal_keyword, renewal_types) & ~closed & (d["amount_num"] > 0)]
        nxt = renewal_open.sort_values("close_ts", na_position="last").groupby("account_id").first()
        if len(nxt) and "arr" in accounts.columns:
            arr = pd.to_numeric(accounts.set_index(accounts["account_id"].astype(str))["arr"], errors="coerce")
            arr = arr[~arr.index.duplicated()].reindex(nxt.index)
            change = (nxt["amount_num"] / arr.where(arr > 0) - 1) * 100
            out["price_increase_pct"] = change.clip(-100, 300).round(1).reindex(ids)
        have_competitor |= "competitor" in d.columns
        if "competitor" in d.columns and len(renewal_open):
            deal_flag = flags(renewal_open["competitor"]).groupby(renewal_open["account_id"]).max().reindex(ids)
            comp_flag = pd.concat([comp_flag, deal_flag], axis=1).max(axis=1)
        if "discount" in d.columns:
            won_deals = d[won & numbers(d["discount"]).notna()]
            last = won_deals.sort_values("close_ts", na_position="first").groupby("account_id").last()
            disc = numbers(last["discount"]) if len(last) else pd.Series(dtype=float)
            disc = disc.where(disc.abs() > 1, disc * 100)  # 0.25 and 25 both mean 25%
            out["discount_pct"] = disc.clip(0, 100).reindex(ids)
    # A competitor field that exists but is blank means "none recorded": 0, not unknown.
    if have_competitor:
        out["competitor_eval"] = comp_flag.reindex(ids).fillna(0.0)
    return out


# -- settings every CRM add-on shares ------------------------------------------------------------------------
def crm_fields(id_example: str, competitor_example: str, discount_example: str) -> tuple[ConfigField, ...]:
    return (
        ConfigField(
            "account_id_column",
            "Field holding your account ID",
            required=False,
            help=f"Only if the CRM keeps your account ID in a field of its own, e.g. {id_example}. Blank detects it.",
        ),
        MATCH_FIELD,
        ConfigField(
            "renewal_keyword",
            "Deals counted as renewals",
            required=False,
            default="renewal",
            help="A word in the deal name, pipeline, type or stage.",
        ),
        ConfigField(
            "competitor_field",
            "Competitor field",
            required=False,
            help=f"Optional: a field naming a competitor in play, e.g. {competitor_example}. Blank detects one.",
        ),
        ConfigField(
            "discount_field",
            "Discount field",
            required=False,
            help=f"Optional: a deal field holding the discount percent, e.g. {discount_example}. Blank detects one.",
        ),
    )


def check_field_names(cfg: dict[str, Any], keys: tuple[str, ...], label: str) -> None:
    """Field names from settings go into API queries: refuse anything but a plain name."""
    for k in keys:
        v = cfg.get(k)
        if v and not FIELD_NAME.match(str(v)):
            raise SourceError("config", f"{label}: '{v}' is not a field name. Use the field's API name, e.g. Discount.")


def custom_value(v: Any) -> Any:
    """Custom field values: plain, or an object such as {"value": 25, "currency": "USD"} or {"name": ...}."""
    if isinstance(v, dict):
        for k in ("value", "name", "label", "id"):
            if k in v:
                return v[k]
        return None
    if isinstance(v, list):
        return ",".join(str(custom_value(x)) for x in v if custom_value(x) not in (None, ""))
    return v


# -- the add-on base class ------------------------------------------------------------------------------------
class CrmSource(DataSource):
    """A CRM add-on: reads customer records, deals and (optionally) activities; returns the four CRM signals.

    A subclass declares its column aliases and nouns, and implements ``_client``-backed ``read_api``,
    ``ping`` and ``simulated_export``. Optional hooks let it tidy IDs before matching.
    """

    supports_simulation = True
    in_demo = False  # the demo already shows a CRM (HubSpot); a book lives in one CRM, not five
    provides = CRM_PROVIDES

    company_columns: ClassVar[dict[str, tuple[str, ...]]]
    deal_columns: ClassVar[dict[str, tuple[str, ...]]]
    activity_columns: ClassVar[dict[str, tuple[str, ...]] | None] = None
    deal_required: ClassVar[tuple[str, ...]] = ("amount",)
    company_file: ClassVar[str] = "accounts_file"
    deal_file: ClassVar[str] = "opportunities_file"
    activity_file: ClassVar[str | None] = None
    company_noun: ClassVar[tuple[str, str]] = ("account", "accounts")
    deal_noun: ClassVar[tuple[str, str]] = ("opportunity", "opportunities")
    renewal_types: ClassVar[tuple[str, ...]] = ()
    api_settings: ClassVar[tuple[str, ...]] = ("access_token",)
    api_hint: ClassVar[str] = "an access token"
    field_settings: ClassVar[tuple[str, ...]] = ("account_id_column", "competitor_field", "discount_field")
    # Whether field names from settings go into API queries (and so must be plain names).
    query_field_names: ClassVar[bool] = True
    # Whether the CRM's own record ID can stand in for your account ID (true when the book came out of this CRM).
    id_falls_back_to_record: ClassVar[bool] = False

    def __init__(self, transport: Transport | None = None, sleep: Callable[[float], None] = time.sleep):
        self._transport = transport
        self._sleep = sleep

    # -- settings ---------------------------------------------------------------------------------------------
    def validate(self, config: dict[str, Any]) -> dict[str, Any]:
        cfg = super().validate(config)
        for k in self.field_settings:
            cfg[k] = str(cfg.get(k) or "").strip()
        cfg["renewal_keyword"] = str(cfg.get("renewal_keyword") or "renewal").strip().lower()
        company, deals = self.company_noun[1], self.deal_noun[1]
        if cfg["simulate"]:
            cfg["mode"] = "simulate"
        elif cfg.get(self.company_file):
            cfg["mode"] = "file"
        elif all(cfg.get(k) for k in self.api_settings):
            cfg["mode"] = "api"
            if self.query_field_names:
                check_field_names(cfg, self.field_settings, self.label)
            self.check_api(cfg)
        elif any(cfg.get(k) for k in self.api_settings):
            raise SourceError("config", f"{self.label}: the API needs {self.api_hint}.")
        elif cfg.get(self.deal_file) or (self.activity_file and cfg.get(self.activity_file)):
            raise SourceError("config", f"{self.label}: add the {company} export too; {deals} are matched through it.")
        else:
            raise SourceError("config", f"{self.label}: add {_a(company)} export file, or {self.api_hint}.")
        return cfg

    def check_api(self, cfg: dict[str, Any]) -> None:
        """Check API settings (addresses, versions). Raise SourceError(kind="config") on anything off."""

    def test_connection(self, config: dict[str, Any]) -> str:
        cfg = self.validate(config)
        if cfg["mode"] == "simulate":
            return f"{self.label}: simulated demo data, no account needed."
        if cfg["mode"] == "file":
            companies, deals, activities = self._read_files(cfg)
            extra = f" and {len(deals):,} {self.deal_noun[1]}" if deals is not None else ""
            if activities is not None:
                extra += f" and {len(activities):,} activities"
            return f"{self.label} export read: {len(companies):,} {self.company_noun[1]}{extra}."
        return self.ping(cfg)

    @abstractmethod
    def ping(self, cfg: dict[str, Any]) -> str:
        """One cheap API call that proves the token works."""

    # -- fetch ------------------------------------------------------------------------------------------------
    def fetch(self, config: dict[str, Any], accounts: pd.DataFrame, as_of: date) -> SourceResult:
        cfg = config if "mode" in config else self.validate(config)
        warnings: list[str] = []
        activities: pd.DataFrame | None = None
        if cfg["mode"] == "simulate":
            raw = self.simulated_export(accounts, as_of)
            companies = normalize_export(raw[0], self.company_columns, service=self.label, required=("name",))
            deals: pd.DataFrame | None = normalize_export(raw[1], self.deal_columns, service=self.label)
            if raw[2] is not None and self.activity_columns:
                activities = normalize_export(raw[2], self.activity_columns, service=self.label)
        elif cfg["mode"] == "file":
            companies, deals, activities = self._read_files(cfg)
        else:
            companies, deals, activities = self.read_api(cfg, as_of, warnings)

        companies = self.prepare_companies(companies, accounts)
        acct, unmatched, match_warnings = match_records(
            companies, accounts, mode=cfg["match_on"], service=f"{self.label} {self.company_noun[0]}"
        )
        warnings += match_warnings
        companies = companies.assign(account_id=acct)
        parent = f"{self.label} {self.company_noun[1]}"
        if deals is not None and len(deals):
            deals = self.prepare_deals(deals)
            deals = link_records(
                deals,
                companies,
                accounts,
                warnings,
                service=f"{self.label} {self.deal_noun[0]} {self.company_noun[0]}",
                noun=self.deal_noun,
                parent=parent,
            )
        if activities is not None and len(activities):
            activities = self.prepare_activities(activities, deals)
            activities = link_records(
                activities,
                companies,
                accounts,
                warnings,
                service=f"{self.label} activity {self.company_noun[0]}",
                noun=("activity", "activities"),
                parent=f"{self.label} records",
            )
        signals = compute_crm_signals(
            companies, deals, accounts, as_of, cfg["renewal_keyword"], self.renewal_types, activities
        )

        ids = accounts["account_id"].astype(str)
        matched = set(signals.index)
        if not matched and len(companies):
            warnings.append(
                f"No {self.label} {self.company_noun[0]} matched an account. Set 'Field holding your account ID'."
            )
        n_records = len(companies) + sum(len(t) for t in (deals, activities) if t is not None)
        records_label = f"{self.company_noun[1]} and {self.deal_noun[1]}"
        if activities is not None:
            records_label = f"{self.company_noun[1]}, {self.deal_noun[1]} and activities"
        return SourceResult(
            source=self.label,
            signals=signals,
            matched_accounts=len(matched & set(ids)),
            unmatched_accounts=[a for a in ids if a not in matched],
            unmatched_records=unmatched,
            records_read=n_records,
            warnings=warnings,
            simulated=cfg["mode"] == "simulate",
            records_label=records_label,
            unmatched_label=f"{self.label} {self.company_noun[1]}",
        )

    # -- hooks ------------------------------------------------------------------------------------------------
    def prepare_companies(self, companies: pd.DataFrame, accounts: pd.DataFrame) -> pd.DataFrame:
        if not (self.id_falls_back_to_record and "record_id" in companies.columns):
            return companies
        out = companies.copy()
        ref = out["account_ref"] if "account_ref" in out.columns else pd.Series(np.nan, index=out.index)
        out["account_ref"] = ref.where(ref.notna(), out["record_id"])
        return out

    def prepare_deals(self, deals: pd.DataFrame) -> pd.DataFrame:
        return deals

    def prepare_activities(self, activities: pd.DataFrame, deals: pd.DataFrame | None) -> pd.DataFrame:
        return activities

    # -- reading ----------------------------------------------------------------------------------------------
    def extra_aliases(self, cfg: dict[str, Any], table: str) -> dict[str, str]:
        extra: dict[str, str] = {}
        if cfg.get("account_id_column") and table == "company":
            extra[cfg["account_id_column"]] = "account_ref"
        if cfg.get("competitor_field") and table in ("company", "deal"):
            extra[cfg["competitor_field"]] = "competitor"
        if cfg.get("discount_field") and table == "deal":
            extra[cfg["discount_field"]] = "discount"
        return extra

    def _read_files(self, cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]:
        companies = read_export(
            cfg[self.company_file],
            self.company_columns,
            service=self.label,
            required=("name",),
            extra_aliases=self.extra_aliases(cfg, "company"),
        )
        deals = None
        if cfg.get(self.deal_file):
            deals = read_export(
                cfg[self.deal_file],
                self.deal_columns,
                service=f"{self.label} {self.deal_noun[1]}",
                required=self.deal_required,
                extra_aliases=self.extra_aliases(cfg, "deal"),
            )
        activities = None
        if self.activity_file and self.activity_columns and cfg.get(self.activity_file):
            activities = read_export(
                cfg[self.activity_file],
                self.activity_columns,
                service=f"{self.label} activities",
                required=("done_at",),
            )
        return companies, deals, activities

    @abstractmethod
    def read_api(
        self, cfg: dict[str, Any], as_of: date, warnings: list[str]
    ) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]:
        """Customer records, deals and activities (or None) from the API, in the canonical keys."""

    @abstractmethod
    def simulated_export(
        self, accounts: pd.DataFrame | None, as_of: date
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
        """Exports in the CRM's own column names, built from the book, for the demo mode."""

    def frames(
        self, companies: list[dict[str, Any]], deals: list[dict[str, Any]], activities: list[dict[str, Any]] | None
    ) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]:
        """API rows (dicts in canonical keys) as tidy tables, through the same cleaning as an export."""
        comp = normalize_export(
            pd.DataFrame(companies, columns=list(self.company_columns)), self.company_columns, service=self.label
        )
        deal = normalize_export(
            pd.DataFrame(deals, columns=list(self.deal_columns)), self.deal_columns, service=self.label
        )
        act = None
        if activities is not None and self.activity_columns:
            act = normalize_export(
                pd.DataFrame(activities, columns=list(self.activity_columns)), self.activity_columns, service=self.label
            )
        return comp, deal, act


def _a(word: str) -> str:
    return f"an {word}" if word[:1] in "aeiou" else f"a {word}"


# -- simulated rows -------------------------------------------------------------------------------------------
def simulated_rows(accounts: pd.DataFrame | None, as_of: date, *, seed: int) -> tuple[list[dict], list[dict]]:
    """Customer records and deals built from the book, in canonical keys, for the CRM demo modes.

    Last-contacted dates and renewal quotes follow the book's own values where it has them, so a demo stays
    coherent. About 5% of accounts are missing from the CRM and about 8% more carry only a name (no account ID).
    Each record's ``index`` is its row in the book; ``id_known`` says whether the CRM holds the account ID.
    """
    if accounts is None or not len(accounts):
        return [], []
    rng = np.random.default_rng(seed)
    acc = accounts.reset_index(drop=True)
    end = end_of(as_of)

    def col(name: str, default: float) -> np.ndarray:
        if name in acc.columns:
            return pd.to_numeric(acc[name], errors="coerce").fillna(default).to_numpy(float)
        return np.full(len(acc), default)

    last_meeting = col("days_since_last_meeting", np.nan)
    uplift = col("price_increase_pct", np.nan)
    discount = col("discount_pct", np.nan)
    competitor = col("competitor_eval", 0)
    arr = col("arr", 0)
    days_left = col("days_to_renewal", 200)
    names = acc["account_name"].astype(str) if "account_name" in acc.columns else acc["account_id"].astype(str)
    companies: list[dict[str, Any]] = []
    deals: list[dict[str, Any]] = []
    for i in range(len(acc)):
        u = rng.random()
        if u < 0.05:
            continue  # not in this CRM
        gap = last_meeting[i] if not np.isnan(last_meeting[i]) else float(rng.integers(3, 120))
        companies.append(
            {
                "index": i,
                "name": names[i],
                "account_id": str(acc.loc[i, "account_id"]),
                "id_known": u >= 0.13,
                "last_contacted": end - pd.Timedelta(days=gap + 0.5),
                "competitor": str(rng.choice(["Vendr", "Rivalry Co"])) if competitor[i] >= 1 else "",
            }
        )
        if arr[i] > 0:
            disc = discount[i] if not np.isnan(discount[i]) else float(rng.choice([0, 0, 5, 10, 15, 20]))
            signed = end - pd.Timedelta(days=float(365 - min(max(days_left[i], 0), 365)) + 1)
            deals.append(
                {
                    "index": i,
                    "name": f"{names[i]} - New business",
                    "amount": float(arr[i]),
                    "close": signed,
                    "won": True,
                    "renewal": False,
                    "discount": disc,
                }
            )
            if 0 <= days_left[i] <= 240 and rng.random() < 0.85:
                change = uplift[i] if not np.isnan(uplift[i]) else float(rng.choice([0, 3, 5, 7]))
                deals.append(
                    {
                        "index": i,
                        "name": f"{names[i]} - Renewal",
                        "amount": float(arr[i] * (1 + change / 100)),
                        "close": end + pd.Timedelta(days=days_left[i]),
                        "won": False,
                        "renewal": True,
                        "discount": np.nan,
                        "stage_pick": int(rng.integers(0, 3)),
                    }
                )
    return companies, deals


def window_start(as_of: date, days: int) -> date:
    """The first day of a look-back window ending on the as-of date."""
    return as_of - timedelta(days=days)
