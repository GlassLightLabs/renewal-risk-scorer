"""Salesforce add-on: relationship recency and renewal-opportunity signals from Sales Cloud.

The book itself is often a Salesforce report, but a renewal report rarely carries the opportunity pipeline or
when anyone last talked to the customer. This add-on reads two things, read-only:

* **Accounts**, for Salesforce's Last Activity date: the most recent logged event or completed task.
* **Opportunities** (optional), for the open renewal opportunity and the most recent won one on each account.

Two ways in: report exports (Accounts, and Opportunities with the Account ID column) saved as CSV, or the REST API
with an access token for your org (a connected app or the Salesforce CLI can issue one). The API reads accounts
and opportunities that are open or closed in the last two years, through SOQL queries, and only reads.

What it returns per matched account is described in crm.py. Salesforce's own Account ID is used as your account
ID unless you name another field, and 15-character IDs from reports match 18-character IDs in the book.
"""

from __future__ import annotations

import re
import urllib.parse
from datetime import date
from typing import Any

import pandas as pd

from .base import ConfigField, SourceError
from .crm import MAX_PAGES, CrmSource, crm_fields, custom_value, simulated_rows, window_start
from .http import JsonClient

DEFAULT_API_VERSION = "v64.0"

COMPANY_COLUMNS: dict[str, tuple[str, ...]] = {
    "record_id": ("Account ID", "Id", "Account: Account ID", "18 Digit Account ID", "Account ID (18)"),
    "name": ("Account Name", "Name", "Account: Account Name"),
    "account_ref": ("External Account ID", "Account Number", "AccountNumber"),
    "last_contacted": ("Last Activity", "LastActivityDate", "Last Activity Date"),
    "competitor": ("Competitor",),
}
DEAL_COLUMNS: dict[str, tuple[str, ...]] = {
    "deal_id": ("Opportunity ID", "Id", "Opportunity: Opportunity ID"),
    "deal_name": ("Opportunity Name", "Name", "Opportunity: Opportunity Name"),
    "amount": ("Amount", "Amount (converted)", "Opportunity Amount"),
    "close_date": ("Close Date", "CloseDate"),
    "stage": ("Stage", "StageName"),
    "deal_type": ("Type", "Opportunity Type"),
    "is_closed": ("Closed", "IsClosed"),
    "is_won": ("Won", "IsWon"),
    "company_ref": ("Account ID", "AccountId", "Account: Account ID", "18 Digit Account ID"),
    "company_name": ("Account Name", "Account: Account Name"),
    "competitor": ("Competitor", "Main Competitor(s)", "Main Competitors"),
    "discount": ("Discount", "Discount %", "Discount Percent"),
}

_SFDC_ID = re.compile(r"^[A-Za-z0-9]{15}$|^[A-Za-z0-9]{18}$")


class SalesforceSource(CrmSource):
    name = "salesforce"
    label = "Salesforce"
    description = "Days since last activity, renewal opportunity versus current ARR, competitors and discounts."
    company_columns = COMPANY_COLUMNS
    deal_columns = DEAL_COLUMNS
    company_file = "accounts_file"
    deal_file = "opportunities_file"
    company_noun = ("account", "accounts")
    deal_noun = ("opportunity", "opportunities")
    api_settings = ("instance_url", "access_token")
    api_hint = "your instance URL (https://yourcompany.my.salesforce.com) and an access token"
    id_falls_back_to_record = True
    fields = (
        ConfigField("accounts_file", "Accounts report (CSV)", required=False, help="Or use the API instead."),
        ConfigField(
            "opportunities_file",
            "Opportunities report (CSV)",
            required=False,
            help="Optional. Include Account ID, Amount, Close Date, Stage, Closed and Won.",
        ),
        ConfigField(
            "instance_url",
            "Instance URL",
            required=False,
            help="For the API: your My Domain address, e.g. https://acme.my.salesforce.com.",
        ),
        ConfigField(
            "access_token",
            "Access token",
            secret=True,
            required=False,
            help="For the API: an OAuth access token from a connected app. Read access is enough.",
        ),
        ConfigField("api_version", "API version", required=False, default=DEFAULT_API_VERSION, help="e.g. v64.0"),
        *crm_fields("AccountNumber or External_ID__c", "Competitor__c", "Discount__c"),
    )

    # -- settings ---------------------------------------------------------------------------------------------
    def check_api(self, cfg: dict[str, Any]) -> None:
        url = str(cfg["instance_url"]).strip().rstrip("/")
        parts = urllib.parse.urlsplit(url)
        host = parts.netloc.lower()
        if parts.scheme != "https" or not host.endswith((".salesforce.com", ".force.com")) or parts.path:
            raise SourceError(
                "config", "Salesforce: the instance URL looks like https://yourcompany.my.salesforce.com."
            )
        cfg["instance_url"] = url
        version = str(cfg.get("api_version") or DEFAULT_API_VERSION).strip()
        if not version.startswith("v"):
            version = f"v{version}"
        if not re.fullmatch(r"v\d{2,3}\.0", version):
            raise SourceError("config", "Salesforce: the API version looks like v64.0.")
        cfg["api_version"] = version

    def _client(self, cfg: dict[str, Any]) -> JsonClient:
        return JsonClient(
            cfg["instance_url"],
            headers={"Authorization": f"Bearer {cfg['access_token']}"},
            transport=self._transport,
            sleep=self._sleep,
            service="Salesforce",
        )

    def ping(self, cfg: dict[str, Any]) -> str:
        self._client(cfg).get(f"services/data/{cfg['api_version']}/query", {"q": "SELECT Id FROM Account LIMIT 1"})
        return "Connected to Salesforce. The token can read accounts."

    # -- matching ---------------------------------------------------------------------------------------------
    def prepare_companies(self, companies: pd.DataFrame, accounts: pd.DataFrame) -> pd.DataFrame:
        out = super().prepare_companies(companies, accounts)
        if "account_ref" not in out.columns:
            return out
        out["account_ref"] = out["account_ref"].map(lambda v: _to_book_id(v, _book_ids(accounts)))
        return out

    # -- API --------------------------------------------------------------------------------------------------
    def read_api(
        self, cfg: dict[str, Any], as_of: date, warnings: list[str]
    ) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]:
        client = self._client(cfg)
        id_field = cfg["account_id_column"]
        acc_fields = ["Id", "Name", "LastActivityDate"] + ([id_field] if id_field and id_field != "Id" else [])
        companies = [
            {
                "record_id": r.get("Id"),
                "name": r.get("Name"),
                "account_ref": custom_value(r.get(id_field)) if id_field else None,
                "last_contacted": r.get("LastActivityDate"),
            }
            for r in self._query(client, cfg, f"SELECT {', '.join(acc_fields)} FROM Account", warnings)
        ]
        comp, disc = cfg["competitor_field"], cfg["discount_field"]
        opp_fields = ["Id", "Name", "Amount", "CloseDate", "StageName", "Type", "IsClosed", "IsWon", "AccountId"]
        opp_fields += [f for f in (comp, disc) if f and f not in opp_fields]
        since = window_start(as_of, 730).isoformat()
        soql = (
            f"SELECT {', '.join(opp_fields)} FROM Opportunity "
            f"WHERE AccountId != null AND (IsClosed = false OR CloseDate >= {since})"
        )
        deals = [
            {
                "deal_id": r.get("Id"),
                "deal_name": r.get("Name"),
                "amount": r.get("Amount"),
                "close_date": r.get("CloseDate"),
                "stage": r.get("StageName"),
                "deal_type": r.get("Type"),
                "is_closed": _bool_text(r.get("IsClosed")),
                "is_won": _bool_text(r.get("IsWon")),
                "company_ref": r.get("AccountId"),
                "competitor": custom_value(r.get(comp)) if comp else None,
                "discount": custom_value(r.get(disc)) if disc else None,
            }
            for r in self._query(client, cfg, soql, warnings)
        ]
        return self.frames(companies, deals, None)

    def _query(self, client: JsonClient, cfg: dict[str, Any], soql: str, warnings: list[str]) -> list[dict]:
        out: list[dict[str, Any]] = []
        page = client.get(f"services/data/{cfg['api_version']}/query", {"q": soql})
        for _ in range(MAX_PAGES):
            out += [r for r in page.get("records") or [] if isinstance(r, dict)]
            nxt = page.get("nextRecordsUrl")
            if page.get("done", True) or not nxt:
                return out
            page = client.get(str(nxt))
        warnings.append(f"Stopped after {len(out):,} Salesforce records.")
        return out

    # -- simulated export -------------------------------------------------------------------------------------
    def simulated_export(
        self, accounts: pd.DataFrame | None, as_of: date
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
        """Accounts and Opportunities reports in Salesforce's column names, built from the book."""
        companies, deals = simulated_rows(accounts, as_of, seed=41)
        record = {c["index"]: (c["account_id"] if c["id_known"] else f"001SIM{c['index']:012d}") for c in companies}
        names = {c["index"]: c["name"] for c in companies}
        competitor = {c["index"]: c["competitor"] for c in companies}
        acc_rows = [
            {"Account ID": record[c["index"]], "Account Name": c["name"], "Last Activity": _mdy(c["last_contacted"])}
            for c in companies
        ]
        acc_rows.append({"Account ID": "001SIMPROSPECT0001", "Account Name": "Prospect Holdings", "Last Activity": ""})
        stages = ("Needs Analysis", "Proposal/Price Quote", "Negotiation/Review")
        opp_rows = []
        for n, d in enumerate(deals):
            i = d["index"]
            if i not in record:
                continue
            opp_rows.append(
                {
                    "Opportunity ID": f"006SIM{n:012d}",
                    "Opportunity Name": d["name"],
                    "Account ID": record[i],
                    "Account Name": names[i],
                    "Amount": f"{d['amount']:.2f}",
                    "Close Date": _mdy(d["close"]),
                    "Stage": "Closed Won" if d["won"] else stages[d["stage_pick"]],
                    "Type": "Renewal" if d["renewal"] else "New Customer",
                    "Closed": "TRUE" if d["won"] else "FALSE",
                    "Won": "TRUE" if d["won"] else "FALSE",
                    "Main Competitor(s)": competitor[i] if d["renewal"] else "",
                    "Discount": "" if pd.isna(d["discount"]) else f"{d['discount']:g}",
                }
            )
        return pd.DataFrame(acc_rows), pd.DataFrame(opp_rows, columns=list(_OPP_HEADERS)), None


_OPP_HEADERS = (
    "Opportunity ID",
    "Opportunity Name",
    "Account ID",
    "Account Name",
    "Amount",
    "Close Date",
    "Stage",
    "Type",
    "Closed",
    "Won",
    "Main Competitor(s)",
    "Discount",
)


def _book_ids(accounts: pd.DataFrame) -> dict[str, str]:
    """The book's Salesforce-looking IDs by their case-sensitive 15-character form."""
    ids = accounts["account_id"].astype(str)
    return {i[:15]: i for i in ids if _SFDC_ID.match(i)}


def _to_book_id(v: Any, by_15: dict[str, str]) -> Any:
    """A 15-character report ID and its 18-character API form are the same record; use the book's form."""
    if not isinstance(v, str) or not _SFDC_ID.match(v.strip()):
        return v
    s = v.strip()
    return by_15.get(s[:15], s)


def _bool_text(v: Any) -> Any:
    if isinstance(v, bool):
        return "true" if v else "false"
    return v


def _mdy(ts: pd.Timestamp) -> str:
    return ts.strftime("%m/%d/%Y")
