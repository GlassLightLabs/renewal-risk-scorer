"""Zoho CRM add-on: relationship recency and renewal-deal signals.

This add-on reads Zoho CRM's Accounts and Deals modules, read-only:

* **Accounts**, for when each customer was last touched. Zoho's Last Activity Time also moves when anyone edits
  the record, not only when someone calls or emails, so it can make a customer look more recently contacted than
  they were. Many Zoho teams keep a "last contacted" field of their own; name it in ``last_contacted_field``.
* **Deals** (optional), for the open renewal deal and the most recent won deal on each account. Deals of type
  Existing Business count as renewals, as do deals whose name, pipeline or stage contain the renewal keyword.

Two ways in: module exports (Setup, Data Administration, Export, or a list view's export) saved as CSV, or the
REST API with an OAuth access token that has read scope on Accounts and Deals (``ZohoCRM.modules.READ``). Pick
the API domain of your Zoho data center.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd

from .base import ConfigField
from .crm import MAX_PAGES, CrmSource, crm_fields, custom_value, simulated_rows
from .http import JsonClient

API_VERSION = "v8"
PAGE_SIZE = 200
API_DOMAINS = (
    "www.zohoapis.com",
    "www.zohoapis.eu",
    "www.zohoapis.in",
    "www.zohoapis.com.au",
    "www.zohoapis.jp",
    "www.zohoapis.ca",
    "www.zohoapis.sa",
    "www.zohoapis.com.cn",
)

COMPANY_COLUMNS: dict[str, tuple[str, ...]] = {
    "record_id": ("Record Id", "id", "Account Id"),
    "name": ("Account Name", "Account_Name"),
    "account_ref": ("Account Number", "Account_Number", "Account ID", "External Account ID"),
    "last_contacted": ("Last Activity Time", "Last_Activity_Time"),
    "competitor": ("Competitor",),
}
DEAL_COLUMNS: dict[str, tuple[str, ...]] = {
    "deal_id": ("Record Id", "id", "Deal Id"),
    "deal_name": ("Deal Name", "Deal_Name"),
    "amount": ("Amount",),
    "close_date": ("Closing Date", "Closing_Date"),
    "stage": ("Stage",),
    "deal_type": ("Type",),
    "pipeline": ("Pipeline",),
    "company_ref": ("Account Name.id", "Account_Name.id", "Account Id", "Account ID"),
    "company_name": ("Account Name", "Account_Name"),
    "competitor": ("Competitor",),
    "discount": ("Discount", "Discount %"),
}


class ZohoSource(CrmSource):
    name = "zoho"
    label = "Zoho CRM"
    description = "Days since last activity, renewal deal versus current ARR, competitors and discounts per account."
    company_columns = COMPANY_COLUMNS
    deal_columns = DEAL_COLUMNS
    company_file = "accounts_file"
    deal_file = "deals_file"
    company_noun = ("account", "accounts")
    deal_noun = ("deal", "deals")
    renewal_types = ("existingbusiness",)
    api_hint = "an OAuth access token with read access to Accounts and Deals"
    field_settings = ("account_id_column", "competitor_field", "discount_field", "last_contacted_field")
    fields = (
        ConfigField("accounts_file", "Accounts export (CSV)", required=False, help="Or use the API instead."),
        ConfigField(
            "deals_file",
            "Deals export (CSV)",
            required=False,
            help="Optional. Include Account Name, Amount, Closing Date, Stage and Type.",
        ),
        ConfigField(
            "access_token",
            "OAuth access token",
            secret=True,
            required=False,
            help="For the API: a token with the ZohoCRM.modules.READ scope.",
        ),
        ConfigField(
            "api_domain",
            "API domain",
            required=False,
            default=API_DOMAINS[0],
            kind="choice",
            choices=API_DOMAINS,
            help="The Zoho data center your account lives in: .com, .eu, .in, .com.au, .jp, .ca, .sa or .com.cn.",
        ),
        ConfigField(
            "last_contacted_field",
            "Last contacted field",
            required=False,
            help="Optional: an account field your team keeps for the last call or email. Blank: Last Activity Time.",
        ),
        *crm_fields("Account_Number or CRM_ID", "Competitor", "Discount"),
    )

    def _client(self, cfg: dict[str, Any]) -> JsonClient:
        return JsonClient(
            f"https://{cfg.get('api_domain') or API_DOMAINS[0]}/crm/{API_VERSION}",
            headers={"Authorization": f"Zoho-oauthtoken {cfg['access_token']}"},
            transport=self._transport,
            sleep=self._sleep,
            service="Zoho CRM",
        )

    def ping(self, cfg: dict[str, Any]) -> str:
        self._client(cfg).get("Accounts", {"fields": "Account_Name", "per_page": 1})
        return "Connected to Zoho CRM. The token can read accounts."

    def extra_aliases(self, cfg: dict[str, Any], table: str) -> dict[str, str]:
        extra = super().extra_aliases(cfg, table)
        if cfg.get("last_contacted_field") and table == "company":
            extra[cfg["last_contacted_field"]] = "last_contacted"
        return extra

    def prepare_companies(self, companies: pd.DataFrame, accounts: pd.DataFrame) -> pd.DataFrame:
        return _strip_prefix(companies, "record_id")

    def prepare_deals(self, deals: pd.DataFrame) -> pd.DataFrame:
        return _strip_prefix(deals, "company_ref")

    # -- API --------------------------------------------------------------------------------------------------
    def read_api(
        self, cfg: dict[str, Any], as_of: date, warnings: list[str]
    ) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]:
        client = self._client(cfg)
        id_field, contact_field = cfg["account_id_column"], cfg["last_contacted_field"] or "Last_Activity_Time"
        comp, disc = cfg["competitor_field"], cfg["discount_field"]
        acc_fields = ["Account_Name", contact_field] + [f for f in (id_field, comp) if f]
        companies = [
            {
                "record_id": r.get("id"),
                "name": r.get("Account_Name"),
                "account_ref": custom_value(r.get(id_field)) if id_field else None,
                "last_contacted": r.get(contact_field),
                "competitor": custom_value(r.get(comp)) if comp else None,
            }
            for r in self._pages(client, "Accounts", acc_fields, warnings)
        ]
        deal_fields = ["Deal_Name", "Amount", "Closing_Date", "Stage", "Type", "Pipeline", "Account_Name"]
        deal_fields += [f for f in (comp, disc) if f and f not in deal_fields]
        deals = []
        for r in self._pages(client, "Deals", deal_fields, warnings):
            lookup = r.get("Account_Name")
            account: dict[str, Any] = lookup if isinstance(lookup, dict) else {}
            deals.append(
                {
                    "deal_id": r.get("id"),
                    "deal_name": r.get("Deal_Name"),
                    "amount": r.get("Amount"),
                    "close_date": r.get("Closing_Date"),
                    "stage": custom_value(r.get("Stage")),
                    "deal_type": custom_value(r.get("Type")),
                    "pipeline": custom_value(r.get("Pipeline")),
                    "company_ref": account.get("id"),
                    "company_name": account.get("name"),
                    "competitor": custom_value(r.get(comp)) if comp else None,
                    "discount": custom_value(r.get(disc)) if disc else None,
                }
            )
        return self.frames(companies, deals, None)

    def _pages(self, client: JsonClient, module: str, fields: list[str], warnings: list[str]) -> list[dict]:
        out: list[dict[str, Any]] = []
        base = {"fields": ",".join(dict.fromkeys(["id", *fields])), "per_page": PAGE_SIZE}
        query: dict[str, Any] = {**base, "page": 1}
        for _ in range(MAX_PAGES):
            page = client.get(module, query)  # Zoho answers 204 with no body when a module is empty
            out += [r for r in page.get("data") or [] if isinstance(r, dict)]
            info = page.get("info") or {}
            token = info.get("next_page_token")
            if not info.get("more_records") or not token:
                return out
            query = {**base, "page_token": token}  # page and page_token can't be combined
        warnings.append(f"Stopped after {len(out):,} Zoho CRM {module.lower()}.")
        return out

    # -- simulated export -------------------------------------------------------------------------------------
    def simulated_export(
        self, accounts: pd.DataFrame | None, as_of: date
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
        """Accounts and Deals exports in Zoho's column names, built from the book."""
        companies, deals = simulated_rows(accounts, as_of, seed=47)
        rid = {c["index"]: f"zcrm_{4_876_000_000_000_000 + c['index']}" for c in companies}
        names = {c["index"]: c["name"] for c in companies}
        competitor = {c["index"]: c["competitor"] for c in companies}
        acc_rows = [
            {
                "Record Id": rid[c["index"]],
                "Account Name": c["name"],
                "Account Number": c["account_id"] if c["id_known"] else "",
                "Last Activity Time": c["last_contacted"].strftime("%Y-%m-%d %H:%M:%S"),
                "Competitor": c["competitor"],
            }
            for c in companies
        ]
        acc_rows.append({"Record Id": "zcrm_4876999999999999", "Account Name": "Prospect Holdings"})
        stages = ("Needs Analysis", "Proposal/Price Quote", "Negotiation/Review")
        deal_rows = []
        for n, d in enumerate(deals):
            i = d["index"]
            if i not in rid:
                continue
            deal_rows.append(
                {
                    "Record Id": f"zcrm_{4_877_000_000_000_000 + n}",
                    "Deal Name": d["name"],
                    "Account Name": names[i],
                    "Account Name.id": rid[i],
                    "Amount": f"{d['amount']:.2f}",
                    "Closing Date": d["close"].strftime("%Y-%m-%d"),
                    "Stage": "Closed Won" if d["won"] else stages[d["stage_pick"]],
                    "Type": "Existing Business" if d["renewal"] else "New Business",
                    "Competitor": competitor[i] if d["renewal"] else "",
                    "Discount": "" if pd.isna(d["discount"]) else f"{d['discount']:g}",
                }
            )
        return pd.DataFrame(acc_rows), pd.DataFrame(deal_rows, columns=list(_DEAL_HEADERS)), None


_DEAL_HEADERS = (
    "Record Id",
    "Deal Name",
    "Account Name",
    "Account Name.id",
    "Amount",
    "Closing Date",
    "Stage",
    "Type",
    "Competitor",
    "Discount",
)


def _strip_prefix(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Zoho exports write record IDs as zcrm_123...; the API writes 123... They are the same record."""
    if col not in df.columns:
        return df
    return df.assign(**{col: df[col].map(lambda v: v[5:] if isinstance(v, str) and v.startswith("zcrm_") else v)})
