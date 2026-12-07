"""Pipedrive add-on: relationship recency and renewal-deal signals.

This add-on reads Pipedrive organizations, deals and completed activities, read-only:

* **Organizations**, matched to the book by a custom field holding your account ID, otherwise by name.
* **Deals** (optional), for the open renewal deal and the most recent won deal on each organization. Deals whose
  title or pipeline contains the renewal keyword count as renewals, so a "Renewals" pipeline works as is.
* **Last contact**, from the Last activity date column of an organizations export, or, through the API, from the
  most recent activity marked done.

Two ways in: list view exports (Organizations and Deals, Export filter results, CSV), or API v2 with a personal
API token (Settings, Personal preferences, API). Custom fields in the API are named by their 40-character key,
shown under Settings, Data fields.
"""

from __future__ import annotations

import urllib.parse
from datetime import date
from typing import Any

import pandas as pd

from .base import ConfigField, SourceError
from .crm import MAX_PAGES, CrmSource, crm_fields, custom_value, simulated_rows, window_start
from .http import JsonClient

PAGE_SIZE = 500
DEFAULT_DOMAIN = "api.pipedrive.com"

COMPANY_COLUMNS: dict[str, tuple[str, ...]] = {
    "record_id": ("Organization - ID", "ID", "id"),
    "name": ("Organization - Name", "Name", "Organization"),
    "account_ref": ("Organization - Account ID", "Account ID", "Organization - CRM ID"),
    "last_contacted": ("Organization - Last activity date", "Last activity date", "last_activity_date"),
    "competitor": ("Organization - Competitor", "Competitor"),
}
DEAL_COLUMNS: dict[str, tuple[str, ...]] = {
    "deal_id": ("Deal - ID", "ID", "id"),
    "deal_name": ("Deal - Title", "Title", "title"),
    "amount": ("Deal - Value", "Value", "value"),
    "close_date": ("Deal - Expected close date", "Expected close date", "expected_close_date"),
    "closed_at": ("Deal - Deal closed on", "Deal closed on", "close_time", "Deal - Won time", "Won time"),
    "status": ("Deal - Status", "Status", "status"),
    "stage": ("Deal - Stage", "Stage"),
    "pipeline": ("Deal - Pipeline", "Pipeline"),
    "company_ref": ("Deal - Organization ID", "Organization - ID", "Organization ID", "org_id"),
    "company_name": ("Deal - Organization", "Organization - Name", "Organization"),
    "competitor": ("Deal - Competitor", "Competitor"),
    "discount": ("Deal - Discount", "Discount", "Discount %"),
}


class PipedriveSource(CrmSource):
    name = "pipedrive"
    label = "Pipedrive"
    description = "Days since last activity, renewal deal versus current ARR, competitors and discounts per account."
    company_columns = COMPANY_COLUMNS
    deal_columns = DEAL_COLUMNS
    company_file = "organizations_file"
    deal_file = "deals_file"
    company_noun = ("organization", "organizations")
    deal_noun = ("deal", "deals")
    api_settings = ("api_token",)
    api_hint = "a personal API token"
    query_field_names = False  # custom field keys are only looked up in answers, never put into a query
    fields = (
        ConfigField("organizations_file", "Organizations export (CSV)", required=False, help="Or use an API token."),
        ConfigField(
            "deals_file",
            "Deals export (CSV)",
            required=False,
            help="Optional. Include Title, Value, Status, Expected close date, Pipeline and Organization.",
        ),
        ConfigField(
            "api_token",
            "API token",
            secret=True,
            required=False,
            help="For the API: Settings, Personal preferences, API.",
        ),
        ConfigField(
            "company_domain",
            "Company domain",
            required=False,
            default=DEFAULT_DOMAIN,
            help="Optional: your-company.pipedrive.com. Blank uses api.pipedrive.com.",
        ),
        *crm_fields("an Account ID custom field (its 40-character key, for the API)", "Competitor", "Discount"),
    )

    def check_api(self, cfg: dict[str, Any]) -> None:
        raw = str(cfg.get("company_domain") or DEFAULT_DOMAIN).strip().lower()
        host = urllib.parse.urlsplit(raw if "//" in raw else f"//{raw}").netloc
        if not (host == DEFAULT_DOMAIN or (host.endswith(".pipedrive.com") and host.count(".") == 2)):
            raise SourceError("config", "Pipedrive: the company domain looks like your-company.pipedrive.com.")
        cfg["company_domain"] = host

    def _client(self, cfg: dict[str, Any]) -> JsonClient:
        return JsonClient(
            f"https://{cfg.get('company_domain') or DEFAULT_DOMAIN}/api/v2",
            headers={"x-api-token": str(cfg["api_token"])},
            transport=self._transport,
            sleep=self._sleep,
            service="Pipedrive",
        )

    def ping(self, cfg: dict[str, Any]) -> str:
        self._client(cfg).get("organizations", {"limit": 1})
        return "Connected to Pipedrive. The token can read organizations."

    def prepare_deals(self, deals: pd.DataFrame) -> pd.DataFrame:
        return _plain_ids(deals, "company_ref")

    def prepare_companies(self, companies: pd.DataFrame, accounts: pd.DataFrame) -> pd.DataFrame:
        return _plain_ids(companies, "record_id")

    def prepare_activities(self, activities: pd.DataFrame, deals: pd.DataFrame | None) -> pd.DataFrame:
        # An activity logged on a deal with no organization counts for the deal's organization.
        out = _plain_ids(activities, "company_ref")
        if (
            deals is None
            or not len(deals)
            or "deal_ref" not in out.columns
            or not {"deal_id", "company_ref"} <= set(deals)
        ):
            return out
        by_deal = dict(zip(_plain_ids(deals, "deal_id")["deal_id"].astype(str), deals["company_ref"], strict=True))
        filled = _plain_ids(out, "deal_ref")["deal_ref"].astype(str).map(by_deal)
        return out.assign(company_ref=out["company_ref"].where(out["company_ref"].notna(), filled))

    # -- API --------------------------------------------------------------------------------------------------
    def read_api(
        self, cfg: dict[str, Any], as_of: date, warnings: list[str]
    ) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]:
        client = self._client(cfg)
        id_key, comp, disc = cfg["account_id_column"], cfg["competitor_field"], cfg["discount_field"]
        companies = []
        for r in self._pages(client, "organizations", {}, warnings):
            custom = r.get("custom_fields") or {}
            companies.append(
                {
                    "record_id": r.get("id"),
                    "name": r.get("name"),
                    "account_ref": custom_value(custom.get(id_key)) if id_key else None,
                    "competitor": custom_value(custom.get(comp)) if comp else None,
                }
            )
        pipelines = {str(p.get("id")): p.get("name") for p in self._pages(client, "pipelines", {}, warnings)}
        deals = []
        for r in self._pages(client, "deals", {"status": "open,won,lost"}, warnings):
            custom = r.get("custom_fields") or {}
            deals.append(
                {
                    "deal_id": r.get("id"),
                    "deal_name": r.get("title"),
                    "amount": r.get("value"),
                    "close_date": r.get("expected_close_date"),
                    "closed_at": r.get("close_time") or r.get("won_time"),
                    "status": r.get("status"),
                    "pipeline": pipelines.get(str(r.get("pipeline_id"))),
                    "company_ref": r.get("org_id"),
                    "competitor": custom_value(custom.get(comp)) if comp else None,
                    "discount": custom_value(custom.get(disc)) if disc else None,
                }
            )
        since = f"{window_start(as_of, 365).isoformat()}T00:00:00Z"
        activities = [
            {
                "company_ref": r.get("org_id"),
                "deal_ref": r.get("deal_id"),
                "done_at": r.get("marked_as_done_time") or r.get("due_date"),
            }
            for r in self._pages(client, "activities", {"done": "true", "updated_since": since}, warnings)
        ]
        comp_df, deal_df, _ = self.frames(companies, deals, None)
        # object dtype keeps IDs as given (no 7 -> 7.0) and blanks as None.
        act_df = pd.DataFrame(activities, columns=["company_ref", "deal_ref", "done_at"], dtype=object)
        return comp_df, deal_df, act_df

    def _pages(self, client: JsonClient, path: str, params: dict[str, Any], warnings: list[str]) -> list[dict]:
        out: list[dict[str, Any]] = []
        query: dict[str, Any] = {"limit": PAGE_SIZE, **params}
        for _ in range(MAX_PAGES):
            page = client.get(path, query)
            out += [r for r in page.get("data") or [] if isinstance(r, dict)]
            cursor = (page.get("additional_data") or {}).get("next_cursor")
            if not cursor:
                return out
            query = {**query, "cursor": cursor}
        warnings.append(f"Stopped after {len(out):,} Pipedrive {path}.")
        return out

    # -- simulated export -------------------------------------------------------------------------------------
    def simulated_export(
        self, accounts: pd.DataFrame | None, as_of: date
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
        """Organizations and Deals list exports in Pipedrive's column names, built from the book."""
        companies, deals = simulated_rows(accounts, as_of, seed=53)
        oid = {c["index"]: 1000 + c["index"] for c in companies}
        names = {c["index"]: c["name"] for c in companies}
        competitor = {c["index"]: c["competitor"] for c in companies}
        org_rows = [
            {
                "Organization - ID": oid[c["index"]],
                "Organization - Name": c["name"],
                "Organization - Account ID": c["account_id"] if c["id_known"] else "",
                "Organization - Last activity date": c["last_contacted"].strftime("%Y-%m-%d"),
            }
            for c in companies
        ]
        org_rows.append({"Organization - ID": 999_999, "Organization - Name": "Prospect Holdings"})
        stages = ("Qualified", "Proposal made", "Negotiations started")
        deal_rows = []
        for n, d in enumerate(deals):
            i = d["index"]
            if i not in oid:
                continue
            deal_rows.append(
                {
                    "Deal - ID": 5000 + n,
                    "Deal - Title": d["name"],
                    "Deal - Organization": names[i],
                    "Deal - Organization ID": oid[i],
                    "Deal - Value": f"{d['amount']:.2f}",
                    "Deal - Expected close date": d["close"].strftime("%Y-%m-%d"),
                    "Deal - Deal closed on": d["close"].strftime("%Y-%m-%d %H:%M:%S") if d["won"] else "",
                    "Deal - Status": "Won" if d["won"] else "Open",
                    "Deal - Pipeline": "Renewals" if d["renewal"] else "New business",
                    "Deal - Stage": "Contract signed" if d["won"] else stages[d["stage_pick"]],
                    "Deal - Competitor": competitor[i] if d["renewal"] else "",
                    "Deal - Discount": "" if pd.isna(d["discount"]) else f"{d['discount']:g}",
                }
            )
        return pd.DataFrame(org_rows), pd.DataFrame(deal_rows, columns=list(_DEAL_HEADERS)), None


_DEAL_HEADERS = (
    "Deal - ID",
    "Deal - Title",
    "Deal - Organization",
    "Deal - Organization ID",
    "Deal - Value",
    "Deal - Expected close date",
    "Deal - Deal closed on",
    "Deal - Status",
    "Deal - Pipeline",
    "Deal - Stage",
    "Deal - Competitor",
    "Deal - Discount",
)


def _plain_ids(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Numeric IDs as plain text, so 1042, 1042.0 and "1042" are the same organization."""
    if col not in df.columns:
        return df

    def one(v: Any) -> Any:
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return None
        s = str(v).strip()
        return s[:-2] if s.endswith(".0") and s[:-2].isdigit() else s

    return df.assign(**{col: df[col].map(one)})
