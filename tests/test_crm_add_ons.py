"""Salesforce, Dynamics 365, Zoho CRM and Pipedrive add-ons, and the CRM logic they share with HubSpot.

No network: API calls go through a scripted transport, and file modes read small CSVs written by the tests in each
CRM's own column names. Every value here is made up.
"""

from __future__ import annotations

import json
import urllib.parse
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from renewal_risk.cli import simulated_sources
from renewal_risk.ingest import ingest, load_mapping
from renewal_risk.sources import SourceError, apply_sources, discover, load_sources_config
from renewal_risk.sources.crm import CRM_PROVIDES, CrmSource, closed_won, is_renewal
from renewal_risk.sources.dynamics import DynamicsSource
from renewal_risk.sources.pipedrive import PipedriveSource
from renewal_risk.sources.salesforce import SalesforceSource
from renewal_risk.sources.zoho import ZohoSource

AS_OF = date(2026, 11, 26)
ROOT = Path(__file__).resolve().parents[1]
TOKEN = "s3cr3t-token-value"
CRMS = ("salesforce", "dynamics", "zoho", "pipedrive")


def book() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "account_id": ["A1", "A2", "A3", "A4"],
            "account_name": ["Acme Corp", "Globex, Inc.", "Initech", "Umbrella"],
            "arr": [100_000.0, 50_000.0, 80_000.0, 20_000.0],
        }
    )


def write(tmp_path: Path, name: str, rows: list[dict[str, Any]]) -> str:
    path = tmp_path / name
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


def ago(days: float, fmt: str = "%Y-%m-%d %H:%M") -> str:
    return (pd.Timestamp("2026-11-26T12:00:00Z") - pd.Timedelta(days=days)).strftime(fmt)


class Scripted:
    """Answers by URL path from a queue of (status, body) responses, and records every call."""

    def __init__(self, routes: dict[str, list[tuple[int, Any]]]):
        self.routes = {k: list(v) for k, v in routes.items()}
        self.calls: list[tuple[str, dict[str, str]]] = []

    def __call__(self, url: str, headers: dict[str, str], timeout: float) -> tuple[int, dict[str, str], bytes]:
        self.calls.append((url, headers))
        queue = self.routes.get(urllib.parse.urlsplit(url).path)
        if not queue:
            return 404, {}, b"{}"
        status, body = queue.pop(0) if len(queue) > 1 else queue[0]
        return status, {}, b"" if body is None else json.dumps(body).encode()

    def paths(self) -> list[str]:
        return [urllib.parse.urlsplit(u).path for u, _ in self.calls]

    def query(self, i: int) -> dict[str, list[str]]:
        return urllib.parse.parse_qs(urllib.parse.urlsplit(self.calls[i][0]).query)


def no_sleep(_: float) -> None:
    return None


# -- shared logic ---------------------------------------------------------------------------------------------
def test_status_and_stage_words_from_every_crm_close_deals() -> None:
    deals = pd.DataFrame(
        {
            "stage": ["Closed-Lost to Competition", "Negotiation/Review", "Closed Won", None, None, None],
            "status": [None, None, None, "won", "Lost", "open"],
        }
    )
    closed, won = closed_won(deals)
    assert closed.tolist() == [True, False, True, True, True, False]
    assert won.tolist() == [False, False, True, True, False, False]


def test_renewal_types_are_per_crm() -> None:
    deals = pd.DataFrame({"deal_name": ["Acme expansion", "Acme"], "deal_type": ["Existing Business", "x"]})
    assert is_renewal(deals, "renewal", ("existingbusiness",)).tolist() == [True, False]
    assert is_renewal(deals, "renewal", ()).tolist() == [False, False]


def test_every_crm_add_on_is_built_in_fills_the_same_signals_and_stays_out_of_the_demo() -> None:
    sources, problems = discover()
    assert not problems
    for name in CRMS:
        cls = sources[name]
        assert issubclass(cls, CrmSource) and cls.provides == CRM_PROVIDES and cls.supports_simulation
        assert not cls.in_demo
    demo = simulated_sources()
    assert "hubspot" in demo and not set(CRMS) & set(demo)
    assert sources["hubspot"].provides == CRM_PROVIDES


@pytest.mark.parametrize("name", CRMS)
def test_simulated_crm_follows_the_book(name: str, books: dict[str, pd.DataFrame], as_of: date) -> None:
    out, run = apply_sources(books["saas"], {name: {"simulate": True}}, as_of=as_of)
    assert not run.errors, run.errors
    res = run.results[0]
    assert res.simulated and res.matched_accounts > 250 and res.unmatched_records >= 1
    before = books["saas"].set_index("account_id")
    after = out.set_index("account_id")
    matched = list(res.signals.index)
    for col in ("days_since_last_meeting", "discount_pct"):
        diff = (after.loc[matched, col] - before.loc[matched, col]).abs()
        assert diff.max() < 1e-6, (name, col)  # the demo stays coherent with the book
    assert out["price_increase_pct"].notna().sum() > 50


@pytest.mark.parametrize(
    ("cls", "config", "message"),
    [
        (SalesforceSource, {}, "accounts export file, or your instance URL"),
        (SalesforceSource, {"opportunities_file": "o.csv"}, "add the accounts export too"),
        (SalesforceSource, {"access_token": "x"}, "the API needs your instance URL"),
        (DynamicsSource, {"activities_file": "a.csv"}, "add the accounts export too"),
        (DynamicsSource, {"environment_url": "https://acme.crm.dynamics.com"}, "the API needs"),
        (ZohoSource, {}, "accounts export file, or an OAuth access token"),
        (PipedriveSource, {"deals_file": "d.csv"}, "add the organizations export too"),
        (PipedriveSource, {}, "an organizations export file, or a personal API token"),
    ],
)
def test_validation_says_what_to_add(cls: type[CrmSource], config: dict[str, Any], message: str) -> None:
    with pytest.raises(SourceError, match=message) as e:
        cls().validate(config)
    assert e.value.kind == "config"


# -- Salesforce -----------------------------------------------------------------------------------------------
SF_ACME_18 = "001A000001AcMeAAAQ"
SF_GLOBEX_18 = "001A000001GlObAAAQ"


def sf_book() -> pd.DataFrame:
    df = book()
    df["account_id"] = [SF_ACME_18, SF_GLOBEX_18, "001A000001InItAAAQ", "001A000001UmBrAAAQ"]
    return df


def test_salesforce_reports_match_15_character_ids_and_read_opportunities(tmp_path: Path) -> None:
    accounts = write(
        tmp_path,
        "accounts.csv",
        [
            {"Account ID": SF_ACME_18[:15], "Account Name": "Acme Corp", "Last Activity": ago(12, "%m/%d/%Y")},
            {"Account ID": "001A000009ZzZzZ", "Account Name": "GLOBEX INC", "Last Activity": ago(40, "%m/%d/%Y")},
            {"Account ID": "001A000001InItA", "Account Name": "Initech", "Last Activity": ""},
            {"Account ID": "001A00000PrOsPe", "Account Name": "Prospect Holdings", "Last Activity": ""},
        ],
    )
    opp = {"Closed": "FALSE", "Won": "FALSE", "Main Competitor(s)": "", "Discount": ""}
    opportunities = write(
        tmp_path,
        "opportunities.csv",
        [
            {
                **opp,
                "Opportunity Name": "Acme - Renewal 2027",
                "Account ID": SF_ACME_18[:15],
                "Amount": "112000",
                "Close Date": "01/15/2027",
                "Stage": "Negotiation/Review",
                "Type": "Existing Customer - Upgrade",
            },
            {
                **opp,
                "Opportunity Name": "Acme - New",
                "Account ID": SF_ACME_18[:15],
                "Amount": "100000",
                "Close Date": "01/10/2026",
                "Stage": "Closed Won",
                "Closed": "TRUE",
                "Won": "TRUE",
                "Discount": "15",
            },
            {
                **opp,
                "Opportunity Name": "Globex renewal",
                "Account ID": "001A000009ZzZzZ",
                "Amount": "45000",
                "Close Date": "03/01/2027",
                "Stage": "Proposal/Price Quote",
                "Type": "Renewal",
                "Main Competitor(s)": "Rival Co",
            },
            {
                **opp,
                "Opportunity Name": "Lost renewal",
                "Account ID": "001A000001InItA",
                "Amount": "70000",
                "Close Date": "10/01/2026",
                "Stage": "Closed Lost",
                "Type": "Renewal",
                "Closed": "TRUE",
            },
            {**opp, "Opportunity Name": "Mystery renewal", "Account ID": "001A00000NoNe00", "Amount": "5"},
        ],
    )
    src = SalesforceSource()
    cfg = src.validate({"accounts_file": accounts, "opportunities_file": opportunities})
    res = src.fetch(cfg, sf_book(), AS_OF)
    s = res.signals
    assert s.loc[SF_ACME_18, "days_since_last_meeting"] == 12  # matched by the 15-character report ID
    assert s.loc[SF_ACME_18, "price_increase_pct"] == 12.0
    assert s.loc[SF_ACME_18, "discount_pct"] == 15.0
    assert s.loc[SF_GLOBEX_18, "price_increase_pct"] == -10.0  # matched by name: its ID is not in the book
    assert s.loc[SF_GLOBEX_18, "competitor_eval"] == 1 and s.loc[SF_ACME_18, "competitor_eval"] == 0
    assert np.isnan(s.loc["001A000001InItAAAQ", "price_increase_pct"])  # a lost renewal is not an open quote
    assert res.matched_accounts == 3 and res.unmatched_records == 1
    assert any("1 opportunity is on Salesforce accounts" in w for w in res.warnings)
    assert "4 accounts and 5 opportunities" in src.test_connection(cfg)


def test_salesforce_api_pages_soql_and_keeps_the_token_out_of_urls() -> None:
    acc_page1 = {
        "done": False,
        "totalSize": 2,
        "nextRecordsUrl": "/services/data/v64.0/query/01gNEXT-2000",
        "records": [
            {
                "attributes": {"type": "Account"},
                "Id": "001X",
                "Name": "Acme Corp",
                "LastActivityDate": "2026-11-16",
                "External_ID__c": "A1",
            }
        ],
    }
    acc_page2 = {"done": True, "records": [{"Id": "001Y", "Name": "Initech", "LastActivityDate": None}]}
    opps = {
        "done": True,
        "records": [
            {
                "Id": "006A",
                "Name": "Acme Renewal",
                "Amount": 105000,
                "CloseDate": "2027-01-15",
                "StageName": "Negotiation/Review",
                "Type": "Renewal",
                "IsClosed": False,
                "IsWon": False,
                "AccountId": "001X",
                "Competitor__c": None,
            },
            {
                "Id": "006B",
                "Name": "Initech New",
                "Amount": 80000,
                "CloseDate": "2026-02-01",
                "StageName": "Closed Won",
                "IsClosed": True,
                "IsWon": True,
                "AccountId": "001Y",
                "Competitor__c": "Rival",
                "Discount__c": 0.2,
            },
        ],
    }
    t = Scripted(
        {
            "/services/data/v64.0/query": [(200, acc_page1), (200, opps)],
            "/services/data/v64.0/query/01gNEXT-2000": [(200, acc_page2)],
        }
    )
    src = SalesforceSource(transport=t, sleep=no_sleep)
    cfg = src.validate(
        {
            "instance_url": "https://acme.my.salesforce.com/",
            "access_token": TOKEN,
            "account_id_column": "External_ID__c",
            "competitor_field": "Competitor__c",
            "discount_field": "Discount__c",
        }
    )
    res = src.fetch(cfg, book(), AS_OF)
    assert res.signals.loc["A1", "days_since_last_meeting"] == 10
    assert res.signals.loc["A1", "price_increase_pct"] == 5.0
    assert res.signals.loc["A3", "discount_pct"] == 20.0  # 0.2 read as 20%; Initech matched by name
    assert t.paths() == ["/services/data/v64.0/query", "/services/data/v64.0/query/01gNEXT-2000"] + [
        "/services/data/v64.0/query"
    ]
    acc_soql = t.query(0)["q"][0]
    assert acc_soql == "SELECT Id, Name, LastActivityDate, External_ID__c FROM Account"
    opp_soql = t.query(2)["q"][0]
    assert "Competitor__c, Discount__c FROM Opportunity" in opp_soql and "CloseDate >= 2024-11-26" in opp_soql
    assert t.query(1) == {}  # the next-records link is followed as given
    assert all(h["Authorization"] == f"Bearer {TOKEN}" and TOKEN not in u for u, h in t.calls)


def test_salesforce_refuses_odd_addresses_field_names_and_bad_tokens() -> None:
    src = SalesforceSource(transport=Scripted({"/services/data/v64.0/query": [(401, {})]}), sleep=no_sleep)
    good = {"instance_url": "https://acme.my.salesforce.com", "access_token": TOKEN}
    for url in ("http://acme.my.salesforce.com", "https://evil.example.com", "https://acme.my.salesforce.com/x"):
        with pytest.raises(SourceError, match="instance URL looks like"):
            src.validate({**good, "instance_url": url})
    with pytest.raises(SourceError, match="is not a field name"):
        src.validate({**good, "discount_field": "Discount__c FROM User--"})
    with pytest.raises(SourceError, match="API version"):
        src.validate({**good, "api_version": "latest"})
    assert src.validate({**good, "api_version": "62.0"})["api_version"] == "v62.0"
    with pytest.raises(SourceError) as e:
        src.test_connection(good)
    assert e.value.kind == "auth" and TOKEN not in str(e.value)


# -- Dynamics 365 ---------------------------------------------------------------------------------------------
def test_dynamics_views_with_activities(tmp_path: Path) -> None:
    accounts = write(
        tmp_path,
        "accounts.csv",
        [
            {"(Do Not Modify) Account": "g-1", "Account Name": "Acme Corp", "Account Number": "A1"},
            {"(Do Not Modify) Account": "g-2", "Account Name": "Globex", "Account Number": ""},
            {"(Do Not Modify) Account": "g-3", "Account Name": "Initech", "Account Number": "A3"},
        ],
    )
    opportunities = write(
        tmp_path,
        "opportunities.csv",
        [
            {
                "Topic": "Acme renewal",
                "Account": "Acme Corp",
                "Est. Revenue": "$110,000.00",
                "Est. Close Date": "2/1/2027",
                "Actual Close Date": "",
                "Status": "Open",
                "Opportunity Discount (%)": "",
            },
            {
                "Topic": "Acme first year",
                "Account": "Acme Corp",
                "Est. Revenue": "100000",
                "Est. Close Date": "6/30/2027",  # the estimate was never updated; it closed long ago
                "Actual Close Date": "1/5/2026",
                "Status": "Won",
                "Opportunity Discount (%)": "5",
            },
            {
                "Topic": "Acme add-on",
                "Account": "Acme Corp",
                "Est. Revenue": "10000",
                "Est. Close Date": "1/1/2025",
                "Actual Close Date": "3/1/2025",
                "Status": "Won",
                "Opportunity Discount (%)": "40",
            },
            {
                "Topic": "Globex Renewal",
                "Account": "Globex",
                "Est. Revenue": "52500",
                "Est. Close Date": "1/20/2027",
                "Status": "Open",
            },
        ],
    )
    activities = write(
        tmp_path,
        "activities.csv",
        [
            {"Regarding": "Acme Corp", "Activity Status": "Completed", "Actual End": ago(30, "%m/%d/%Y %I:%M %p")},
            {"Regarding": "Acme Corp", "Activity Status": "Completed", "Actual End": ago(6, "%m/%d/%Y %I:%M %p")},
            {"Regarding": "Acme Corp", "Activity Status": "Open", "Actual End": ago(1, "%m/%d/%Y %I:%M %p")},
            {"Regarding": "Acme Corp", "Activity Status": "Completed", "Actual End": ago(-5, "%m/%d/%Y %I:%M %p")},
            {"Regarding": "Jane Doe", "Activity Status": "Completed", "Actual End": ago(2, "%m/%d/%Y %I:%M %p")},
        ],
    )
    src = DynamicsSource()
    cfg = src.validate({"accounts_file": accounts, "opportunities_file": opportunities, "activities_file": activities})
    res = src.fetch(cfg, book(), AS_OF)
    s = res.signals
    assert s.loc["A1", "days_since_last_meeting"] == 6  # open and future activities don't count
    assert s.loc["A1", "price_increase_pct"] == 10.0
    assert s.loc["A1", "discount_pct"] == 5.0  # most recent by actual close date, not the stale estimate
    assert s.loc["A2", "price_increase_pct"] == 5.0
    assert np.isnan(s.loc["A3", "days_since_last_meeting"])  # no activities: unknown, not zero
    assert any("activity is on Dynamics 365 records" in w for w in res.warnings)
    assert "3 accounts and 4 opportunities and 5 activities" in src.test_connection(cfg)


def test_dynamics_api_follows_next_links_and_maps_states() -> None:
    base = "https://acme.crm.dynamics.com/api/data/v9.2"
    acc1 = {
        "value": [{"accountid": "g-1", "name": "Acme Corp", "accountnumber": "A1"}],
        "@odata.nextLink": f"{base}/accounts?$select=accountid&$skiptoken=%3Ccookie%20page=%222%22%3E",
    }
    acc2 = {"value": [{"accountid": "g-3", "name": "Initech", "accountnumber": None}]}
    opps = {
        "value": [
            {
                "opportunityid": "o-1",
                "name": "Acme renewal",
                "estimatedvalue": 95000,
                "estimatedclosedate": "2027-02-01",
                "statecode": 0,
                "_parentaccountid_value": "g-1",
                "discountpercentage": None,
            },
            {
                "opportunityid": "o-2",
                "name": "Initech deal",
                "estimatedvalue": 80000,
                "actualclosedate": "2026-01-10",
                "statecode": 1,
                "_parentaccountid_value": "g-3",
                "discountpercentage": 12.5,
            },
        ]
    }
    acts = {
        "value": [
            {"activityid": "x1", "_regardingobjectid_value": "o-1", "actualend": ago(4, "%Y-%m-%dT%H:%M:%SZ")},
            {"activityid": "x2", "_regardingobjectid_value": "g-3", "actualend": ago(20, "%Y-%m-%dT%H:%M:%SZ")},
        ]
    }
    t = Scripted(
        {
            "/api/data/v9.2/accounts": [(200, acc1), (200, acc2)],
            "/api/data/v9.2/opportunities": [(200, opps)],
            "/api/data/v9.2/activitypointers": [(200, acts)],
            "/api/data/v9.2/WhoAmI": [(200, {"UserId": "u"})],
        }
    )
    src = DynamicsSource(transport=t, sleep=no_sleep)
    cfg = src.validate({"environment_url": "https://acme.crm.dynamics.com", "access_token": TOKEN})
    res = src.fetch(cfg, book(), AS_OF)
    s = res.signals
    assert s.loc["A1", "price_increase_pct"] == -5.0
    assert s.loc["A1", "days_since_last_meeting"] == 4  # an activity on its opportunity counts for the account
    assert s.loc["A3", "discount_pct"] == 12.5 and s.loc["A3", "days_since_last_meeting"] == 20
    assert t.calls[1][0] == acc1["@odata.nextLink"]  # used exactly as returned
    first = t.calls[0][0]
    assert "$select=accountid,name,accountnumber" in first and "$orderby=accountid" in first
    opp_url = urllib.parse.unquote(t.calls[2][0])
    assert "$filter=statecode eq 0 or actualclosedate ge 2024-11-26" in opp_url
    headers = t.calls[0][1]
    assert headers["Prefer"] == "odata.maxpagesize=1000" and headers["Authorization"] == f"Bearer {TOKEN}"
    assert "Connected to Dynamics 365" in src.test_connection(cfg)
    with pytest.raises(SourceError, match="environment URL looks like"):
        src.validate({"environment_url": "https://acme.example.com", "access_token": TOKEN})


# -- Zoho CRM -------------------------------------------------------------------------------------------------
def test_zoho_exports_strip_record_prefixes_and_count_existing_business(tmp_path: Path) -> None:
    accounts = write(
        tmp_path,
        "accounts.csv",
        [
            {
                "Record Id": "zcrm_111",
                "Account Name": "Acme Corp",
                "Account Number": "A1",
                "Last Activity Time": ago(50, "%Y-%m-%d %H:%M:%S"),
                "Last Call": ago(9, "%Y-%m-%d"),
            },
            {"Record Id": "zcrm_222", "Account Name": "Umbrella", "Account Number": "", "Last Call": ""},
        ],
    )
    deals = write(
        tmp_path,
        "deals.csv",
        [
            {
                "Deal Name": "Acme FY27",
                "Account Name": "Acme Corp",
                "Account Name.id": "zcrm_111",
                "Amount": "103000",
                "Closing Date": "2027-01-31",
                "Stage": "Negotiation/Review",
                "Type": "Existing Business",
            },
            {
                "Deal Name": "Umbrella FY27",
                "Account Name": "Umbrella",
                "Account Name.id": "zcrm_222",
                "Amount": "15000",
                "Closing Date": "2026-11-01",
                "Stage": "Closed-Lost to Competition",
                "Type": "Existing Business",
            },
        ],
    )
    src = ZohoSource()
    cfg = src.validate({"accounts_file": accounts, "deals_file": deals, "last_contacted_field": "Last Call"})
    s = src.fetch(cfg, book(), AS_OF).signals
    assert s.loc["A1", "days_since_last_meeting"] == 9  # the team's own field, not Last Activity Time
    assert s.loc["A1", "price_increase_pct"] == 3.0
    assert np.isnan(s.loc["A4", "price_increase_pct"])  # lost to a competitor: closed, so not an open quote
    plain = src.fetch(src.validate({"accounts_file": accounts}), book(), AS_OF).signals
    assert plain.loc["A1", "days_since_last_meeting"] == 50


def test_zoho_api_pages_with_tokens_and_reads_account_lookups() -> None:
    page1 = {
        "data": [{"id": "111", "Account_Name": "Acme Corp", "Last_Activity_Time": "2026-11-20T09:00:00+05:30"}],
        "info": {"more_records": True, "next_page_token": "tok-2", "per_page": 200},
    }
    page2 = {"data": [{"id": "333", "Account_Name": "Initech"}], "info": {"more_records": False}}
    deals = {
        "data": [
            {
                "id": "9",
                "Deal_Name": "Initech renewal",
                "Amount": 84000,
                "Closing_Date": "2027-02-01",
                "Stage": "Proposal/Price Quote",
                "Type": "Existing Business",
                "Account_Name": {"name": "Initech", "id": "333"},
            }
        ],
        "info": {"more_records": False},
    }
    t = Scripted({"/crm/v8/Accounts": [(200, page1), (200, page2)], "/crm/v8/Deals": [(200, deals)]})
    src = ZohoSource(transport=t, sleep=no_sleep)
    cfg = src.validate({"access_token": TOKEN, "api_domain": "www.zohoapis.eu"})
    s = src.fetch(cfg, book(), AS_OF).signals
    assert s.loc["A1", "days_since_last_meeting"] == 6
    assert s.loc["A3", "price_increase_pct"] == 5.0
    assert all(urllib.parse.urlsplit(u).netloc == "www.zohoapis.eu" for u, _ in t.calls)
    assert t.query(0)["page"] == ["1"] and "page_token" not in t.query(0)
    assert t.query(1)["page_token"] == ["tok-2"] and "page" not in t.query(1)
    assert t.query(0)["fields"] == ["id,Account_Name,Last_Activity_Time"]
    assert all(h["Authorization"] == f"Zoho-oauthtoken {TOKEN}" and TOKEN not in u for u, h in t.calls)
    with pytest.raises(SourceError, match="API domain"):
        src.validate({"access_token": TOKEN, "api_domain": "evil.example.com"})


def test_zoho_empty_module_answers_204() -> None:
    t = Scripted({"/crm/v8/Accounts": [(200, {"data": [{"id": "1", "Account_Name": "Acme Corp"}]})]})
    t.routes["/crm/v8/Deals"] = [(204, None)]
    src = ZohoSource(transport=t, sleep=no_sleep)
    res = src.fetch(src.validate({"access_token": TOKEN}), book(), AS_OF)
    assert res.matched_accounts == 1 and np.isnan(res.signals.loc["A1", "price_increase_pct"])


# -- Pipedrive ------------------------------------------------------------------------------------------------
def test_pipedrive_exports_use_status_and_the_renewals_pipeline(tmp_path: Path) -> None:
    orgs = write(
        tmp_path,
        "orgs.csv",
        [
            {"Organization - ID": 7, "Organization - Name": "Acme Corp", "Organization - Last activity date": ago(3)},
            {"Organization - ID": 8, "Organization - Name": "Globex", "Organization - Last activity date": ""},
        ],
    )
    deals = write(
        tmp_path,
        "deals.csv",
        [
            {
                "Deal - Title": "Acme 2027",
                "Deal - Organization ID": 7.0,
                "Deal - Value": "108000",
                "Deal - Expected close date": "2027-01-01",
                "Deal - Status": "Open",
                "Deal - Pipeline": "Renewals",
                "Deal - Discount": "",
            },
            {
                "Deal - Title": "Acme 2026",
                "Deal - Organization ID": 7.0,
                "Deal - Value": "100000",
                "Deal - Expected close date": "2026-01-01",
                "Deal - Status": "Won",
                "Deal - Pipeline": "Renewals",
                "Deal - Discount": "0.1",
            },
            {
                "Deal - Title": "Globex 2027",
                "Deal - Organization ID": 8.0,
                "Deal - Value": "60000",
                "Deal - Expected close date": "2027-02-01",
                "Deal - Status": "Lost",
                "Deal - Pipeline": "Renewals",
                "Deal - Discount": "",
            },
        ],
    )
    src = PipedriveSource()
    res = src.fetch(src.validate({"organizations_file": orgs, "deals_file": deals}), book(), AS_OF)
    s = res.signals
    assert s.loc["A1", "days_since_last_meeting"] == 3
    assert s.loc["A1", "price_increase_pct"] == 8.0 and s.loc["A1", "discount_pct"] == 10.0
    assert np.isnan(s.loc["A2", "price_increase_pct"])  # its only renewal was lost
    assert res.records_label == "organizations and deals"


def test_pipedrive_api_cursors_custom_fields_and_activities() -> None:
    id_key = "8f2c1d0e9b7a6f5e4d3c2b1a0f9e8d7c6b5a4f3e"  # a 40-character key that starts with a digit
    disc_key = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
    orgs1 = {
        "data": [{"id": 7, "name": "Acme Corp", "custom_fields": {id_key: "A1"}}],
        "additional_data": {"next_cursor": "c2"},
    }
    orgs2 = {"data": [{"id": 9, "name": "Initech", "custom_fields": {id_key: None}}], "additional_data": {}}
    pipelines = {"data": [{"id": 1, "name": "Sales"}, {"id": 2, "name": "Renewals"}]}
    deals = {
        "data": [
            {
                "id": 50,
                "title": "Acme FY27",
                "value": 98000,
                "status": "open",
                "expected_close_date": "2027-01-10",
                "pipeline_id": 2,
                "org_id": 7,
                "custom_fields": {},
            },
            {
                "id": 51,
                "title": "Initech first year",
                "value": 80000,
                "status": "won",
                "won_time": "2026-01-03T10:00:00Z",
                "close_time": "2026-01-03T10:00:00Z",
                "pipeline_id": 1,
                "org_id": 9,
                "custom_fields": {disc_key: {"value": 12, "currency": None}},
            },
        ],
        "additional_data": {"next_cursor": None},
    }
    acts = {
        "data": [
            {"id": 1, "done": True, "org_id": 7, "marked_as_done_time": ago(15, "%Y-%m-%d %H:%M:%S")},
            {"id": 2, "done": True, "org_id": None, "deal_id": 51, "marked_as_done_time": ago(2, "%Y-%m-%d %H:%M:%S")},
            {"id": 3, "done": True, "org_id": None, "deal_id": None, "marked_as_done_time": ago(1)},
        ]
    }
    t = Scripted(
        {
            "/api/v2/organizations": [(200, orgs1), (200, orgs2)],
            "/api/v2/pipelines": [(200, pipelines)],
            "/api/v2/deals": [(200, deals)],
            "/api/v2/activities": [(200, acts)],
        }
    )
    src = PipedriveSource(transport=t, sleep=no_sleep)
    cfg = src.validate(
        {
            "api_token": TOKEN,
            "company_domain": "https://acme.pipedrive.com/",
            "account_id_column": id_key,
            "discount_field": disc_key,
        }
    )
    res = src.fetch(cfg, book(), AS_OF)
    s = res.signals
    assert s.loc["A1", "price_increase_pct"] == -2.0  # in the Renewals pipeline
    assert s.loc["A1", "days_since_last_meeting"] == 15
    assert s.loc["A3", "discount_pct"] == 12.0
    assert s.loc["A3", "days_since_last_meeting"] == 2  # logged on its deal, which has no organization ID
    assert t.query(1)["cursor"] == ["c2"]
    assert t.query(3)["status"] == ["open,won,lost"]
    acts_q = t.query(4)
    assert acts_q["done"] == ["true"] and acts_q["updated_since"] == ["2025-11-26T00:00:00Z"]
    assert all(urllib.parse.urlsplit(u).netloc == "acme.pipedrive.com" for u, _ in t.calls)
    assert all(h["x-api-token"] == TOKEN and TOKEN not in u for u, h in t.calls)
    assert any("1 activity is on Pipedrive records" in w for w in res.warnings)
    for domain in ("evil.example.com", "acme.pipedrive.com.evil.io", "a.b.pipedrive.com"):
        with pytest.raises(SourceError, match="company domain"):
            src.validate({"api_token": TOKEN, "company_domain": domain})


# -- sample files ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", CRMS)
def test_the_bundled_crm_sample_exports_load(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)
    book_df, _ = ingest(
        "examples/salesforce_report.csv", as_of=date(2026, 12, 1), mapping=load_mapping("examples/mapping.yaml")
    )
    cfg = load_sources_config("examples/sources.crm.yaml")
    out, run = apply_sources(book_df, {name: cfg[name]}, as_of=date(2026, 12, 1))
    assert not run.errors, run.errors
    assert run.results[0].matched_accounts >= 150 and not run.results[0].simulated
    assert out["price_increase_pct"].notna().sum() > 50
