"""Microsoft Dynamics 365 Sales add-on: relationship recency and renewal-opportunity signals from Dataverse.

Dynamics 365 Sales keeps accounts, opportunities and activities (calls, meetings, emails, tasks) in Dataverse.
This add-on reads them, read-only:

* **Accounts**, matched to the book by Account Number (or a field you name), otherwise by name.
* **Opportunities** (optional), for the open renewal opportunity and the most recent won one. Dynamics has a
  standard Opportunity Discount (%) column, which is used for the discount.
* **Activities** (optional), for the last completed call, meeting, email or task on each account. Dynamics keeps
  no "last contacted" date on the account itself, so without activities this signal stays blank.

Two ways in: views exported from Dynamics (Export to Excel, then save each sheet as CSV), or the Dataverse Web API
with your environment URL and an access token from a Microsoft Entra ID app registration. The API reads accounts,
opportunities that are open or closed in the last two years, and activities completed in the last year.
"""

from __future__ import annotations

import urllib.parse
from datetime import date
from typing import Any

import pandas as pd

from .base import ConfigField, SourceError
from .crm import MAX_PAGES, CrmSource, crm_fields, custom_value, simulated_rows, window_start
from .http import JsonClient

API_PATH = "api/data/v9.2"
PAGE_SIZE = 1000
STATE = {"0": "Open", "1": "Won", "2": "Lost"}  # opportunity statecode
ALLOWED_HOSTS = (".dynamics.com", ".microsoftdynamics.us", ".dynamics.cn")

COMPANY_COLUMNS: dict[str, tuple[str, ...]] = {
    "record_id": ("(Do Not Modify) Account", "accountid", "Account GUID"),
    "name": ("Account Name", "name"),
    "account_ref": ("Account Number", "accountnumber", "Account ID"),
    "last_contacted": ("Last Activity Date", "Last Contacted"),
    "competitor": ("Competitor",),
}
DEAL_COLUMNS: dict[str, tuple[str, ...]] = {
    "deal_id": ("(Do Not Modify) Opportunity", "opportunityid"),
    "deal_name": ("Topic", "name", "Opportunity Name"),
    "amount": ("Est. Revenue", "estimatedvalue", "Estimated Revenue"),
    "close_date": ("Est. Close Date", "estimatedclosedate", "Estimated Close Date"),
    "closed_at": ("Actual Close Date", "actualclosedate"),
    "status": ("Status", "statecode"),
    "stage": ("Status Reason", "statuscode", "Pipeline Phase", "Sales Stage"),
    "deal_type": ("Opportunity Type", "Type"),
    "company_ref": ("_parentaccountid_value", "parentaccountid", "Account GUID"),
    "company_name": ("Account", "Potential Customer"),
    "competitor": ("Competitor",),
    "discount": ("Opportunity Discount (%)", "discountpercentage"),
}
ACTIVITY_COLUMNS: dict[str, tuple[str, ...]] = {
    "company_ref": ("_regardingobjectid_value", "regardingobjectid"),
    "company_name": ("Regarding",),
    "done_at": ("Actual End", "actualend", "Date Completed"),
    "status": ("Activity Status", "statecode"),
}


class DynamicsSource(CrmSource):
    name = "dynamics"
    label = "Dynamics 365"
    description = "Days since last activity, renewal opportunity versus current ARR, competitors and discounts."
    company_columns = COMPANY_COLUMNS
    deal_columns = DEAL_COLUMNS
    activity_columns = ACTIVITY_COLUMNS
    company_file = "accounts_file"
    deal_file = "opportunities_file"
    activity_file = "activities_file"
    company_noun = ("account", "accounts")
    deal_noun = ("opportunity", "opportunities")
    api_settings = ("environment_url", "access_token")
    api_hint = "your environment URL (https://yourorg.crm.dynamics.com) and an access token"
    id_falls_back_to_record = True
    fields = (
        ConfigField("accounts_file", "Accounts view (CSV)", required=False, help="Or use the API instead."),
        ConfigField(
            "opportunities_file",
            "Opportunities view (CSV)",
            required=False,
            help="Optional. Include Account, Est. Revenue, Est. Close Date, Status and Opportunity Discount (%).",
        ),
        ConfigField(
            "activities_file",
            "Activities view (CSV)",
            required=False,
            help="Optional. Completed activities with Regarding and Actual End, for days since last contact.",
        ),
        ConfigField(
            "environment_url",
            "Environment URL",
            required=False,
            help="For the API: e.g. https://acme.crm.dynamics.com.",
        ),
        ConfigField(
            "access_token",
            "Access token",
            secret=True,
            required=False,
            help="For the API: a token from an Entra ID app registration with read access to Dataverse.",
        ),
        *crm_fields("accountnumber or new_crmid", "new_competitor", "discountpercentage"),
    )

    # -- settings ---------------------------------------------------------------------------------------------
    def check_api(self, cfg: dict[str, Any]) -> None:
        url = str(cfg["environment_url"]).strip().rstrip("/")
        parts = urllib.parse.urlsplit(url)
        if parts.scheme != "https" or not parts.netloc.lower().endswith(ALLOWED_HOSTS) or parts.path:
            raise SourceError(
                "config", "Dynamics 365: the environment URL looks like https://yourorg.crm.dynamics.com."
            )
        cfg["environment_url"] = url
        for k in ("account_id_column", "competitor_field", "discount_field"):
            cfg[k] = cfg[k].lower()  # Dataverse logical names are lower case

    def _client(self, cfg: dict[str, Any]) -> JsonClient:
        return JsonClient(
            f"{cfg['environment_url']}/{API_PATH}",
            headers={
                "Authorization": f"Bearer {cfg['access_token']}",
                "OData-MaxVersion": "4.0",
                "OData-Version": "4.0",
                "Prefer": f"odata.maxpagesize={PAGE_SIZE}",
            },
            transport=self._transport,
            sleep=self._sleep,
            service="Dynamics 365",
        )

    def ping(self, cfg: dict[str, Any]) -> str:
        self._client(cfg).get("WhoAmI")
        return "Connected to Dynamics 365. The token works for this environment."

    # -- matching ---------------------------------------------------------------------------------------------
    def prepare_activities(self, activities: pd.DataFrame, deals: pd.DataFrame | None) -> pd.DataFrame:
        out = activities
        if "status" in out.columns:
            status = out["status"].astype("string").str.strip().str.lower()
            # A blank status (the API filters on completed already) keeps the row.
            out = out[status.isna() | status.isin({"completed", "1", ""})]
        # An activity regarding an opportunity counts for the opportunity's account.
        if (
            deals is not None
            and len(deals)
            and "company_ref" in out.columns
            and {"deal_id", "company_ref"} <= set(deals)
        ):
            by_deal = dict(zip(deals["deal_id"].astype(str), deals["company_ref"], strict=True))
            ref = out["company_ref"].astype(str)
            out = out.assign(company_ref=ref.map(by_deal).fillna(out["company_ref"]))
        return out

    # -- API --------------------------------------------------------------------------------------------------
    def read_api(
        self, cfg: dict[str, Any], as_of: date, warnings: list[str]
    ) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]:
        client = self._client(cfg)
        id_field = cfg["account_id_column"] or "accountnumber"
        select = ["accountid", "name", id_field]
        companies = [
            {
                "record_id": r.get("accountid"),
                "name": r.get("name"),
                "account_ref": custom_value(r.get(id_field)),
            }
            for r in self._pages(client, "accounts", select, None, "accountid", warnings)
        ]
        comp, disc = cfg["competitor_field"], cfg["discount_field"] or "discountpercentage"
        opp_select = [
            "opportunityid",
            "name",
            "estimatedvalue",
            "estimatedclosedate",
            "actualclosedate",
            "statecode",
            "_parentaccountid_value",
            disc,
        ] + ([comp] if comp else [])
        since = window_start(as_of, 730).isoformat()
        opp_filter = f"statecode eq 0 or actualclosedate ge {since}"
        deals = [
            {
                "deal_id": r.get("opportunityid"),
                "deal_name": r.get("name"),
                "amount": r.get("estimatedvalue"),
                "close_date": r.get("estimatedclosedate"),
                "closed_at": r.get("actualclosedate"),
                "status": STATE.get(str(r.get("statecode")), r.get("statecode")),
                "company_ref": r.get("_parentaccountid_value"),
                "competitor": custom_value(r.get(comp)) if comp else None,
                "discount": custom_value(r.get(disc)),
            }
            for r in self._pages(client, "opportunities", opp_select, opp_filter, "opportunityid", warnings)
        ]
        act_since = window_start(as_of, 365).isoformat()
        activities = [
            {"company_ref": r.get("_regardingobjectid_value"), "done_at": r.get("actualend")}
            for r in self._pages(
                client,
                "activitypointers",
                ["activityid", "_regardingobjectid_value", "actualend"],
                f"statecode eq 1 and actualend ge {act_since}",
                "activityid",
                warnings,
            )
        ]
        return self.frames(companies, deals, activities)

    def _pages(
        self,
        client: JsonClient,
        entity_set: str,
        select: list[str],
        filter_: str | None,
        order_by: str,
        warnings: list[str],
    ) -> list[dict]:
        query = {"$select": ",".join(dict.fromkeys(select)), "$orderby": order_by}
        if filter_:
            query["$filter"] = filter_
        # OData reads $ and spaces as written; the next link is used exactly as Dataverse returns it.
        url = f"{entity_set}?{urllib.parse.urlencode(query, safe='$,', quote_via=urllib.parse.quote)}"
        out: list[dict[str, Any]] = []
        for _ in range(MAX_PAGES):
            page = client.get(url)
            out += [r for r in page.get("value") or [] if isinstance(r, dict)]
            nxt = page.get("@odata.nextLink")
            if not nxt:
                return out
            url = str(nxt)
        warnings.append(f"Stopped after {len(out):,} Dynamics 365 {entity_set}.")
        return out

    # -- simulated export -------------------------------------------------------------------------------------
    def simulated_export(
        self, accounts: pd.DataFrame | None, as_of: date
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
        """Accounts, Opportunities and Activities views as Dynamics exports them, built from the book."""
        companies, deals = simulated_rows(accounts, as_of, seed=43)
        guid = {c["index"]: _guid("a", c["index"]) for c in companies}
        names = {c["index"]: c["name"] for c in companies}
        competitor = {c["index"]: c["competitor"] for c in companies}
        acc_rows = [
            {
                "(Do Not Modify) Account": guid[c["index"]],
                "Account Name": c["name"],
                "Account Number": c["account_id"] if c["id_known"] else "",
            }
            for c in companies
        ]
        acc_rows.append({"(Do Not Modify) Account": _guid("a", 999_999), "Account Name": "Prospect Holdings"})
        reasons = ("In Progress", "In Progress", "On Hold")
        opp_rows = []
        for n, d in enumerate(deals):
            i = d["index"]
            if i not in guid:
                continue
            opp_rows.append(
                {
                    "(Do Not Modify) Opportunity": _guid("o", n),
                    "Topic": d["name"],
                    "Account": names[i],
                    "Est. Revenue": f"{d['amount']:.2f}",
                    "Est. Close Date": d["close"].strftime("%m/%d/%Y"),
                    "Actual Close Date": d["close"].strftime("%m/%d/%Y") if d["won"] else "",
                    "Status": "Won" if d["won"] else "Open",
                    "Status Reason": "Won" if d["won"] else reasons[d["stage_pick"]],
                    "Competitor": competitor[i] if d["renewal"] else "",
                    "Opportunity Discount (%)": "" if pd.isna(d["discount"]) else f"{d['discount']:g}",
                }
            )
        kinds = ("Phone Call", "Appointment", "Email")
        act_rows = [
            {
                "Activity Type": kinds[c["index"] % 3],
                "Regarding": c["name"],
                "Activity Status": "Completed",
                "Actual End": c["last_contacted"].strftime("%m/%d/%Y %I:%M %p"),
            }
            for c in companies
        ]
        return (
            pd.DataFrame(acc_rows),
            pd.DataFrame(opp_rows, columns=list(_OPP_HEADERS)),
            pd.DataFrame(act_rows, columns=["Activity Type", "Regarding", "Activity Status", "Actual End"]),
        )


_OPP_HEADERS = (
    "(Do Not Modify) Opportunity",
    "Topic",
    "Account",
    "Est. Revenue",
    "Est. Close Date",
    "Actual Close Date",
    "Status",
    "Status Reason",
    "Competitor",
    "Opportunity Discount (%)",
)


def _guid(kind: str, n: int) -> str:
    """A stable, obviously fake GUID for the demo."""
    h = f"{ord(kind):02x}{n:030x}"
    return f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}"
