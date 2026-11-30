"""One worklist per CSM: their accounts to act on in the next month, each with its play and next step.

Built for weekly one-on-ones. A CSM's list holds every account of theirs above the low tier whose act-by date
falls within the next ``days`` days (30 by default), plus any overdue renewal, in priority order. The rest of
their book above the low tier is counted, with the next act-by date, so nothing drops off silently.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd

from .pipeline import ScoreResult, act_by_label, fmt_money

UNASSIGNED = "Unassigned"
WORKLIST_DAYS = 30


def _owners(accounts: pd.DataFrame) -> pd.Series:
    if "csm_owner" not in accounts.columns:
        return pd.Series(UNASSIGNED, index=accounts.index, dtype=object)
    owner = accounts["csm_owner"].astype("string").str.strip()
    return owner.mask(owner.isna() | (owner == ""), UNASSIGNED).astype(object)


def _in_scope(accounts: pd.DataFrame) -> pd.Series:
    return (accounts["risk_tier"] != "low") | (accounts["days_to_renewal"] < 0)


def build_worklists(result: ScoreResult, *, days: int = WORKLIST_DAYS) -> list[dict[str, Any]]:
    """Per CSM, largest expected loss on the list first: the accounts to act on now and a count of the rest."""
    a = result.accounts
    if a.empty:
        return []
    as_of = pd.Timestamp(result.summary["as_of"])
    owners = _owners(a)
    scope = _in_scope(a)
    due = scope & (pd.to_datetime(a["act_by"]) <= as_of + pd.Timedelta(days=days))
    out: list[dict[str, Any]] = []
    for owner in sorted(owners[scope].unique(), key=lambda o: (o == UNASSIGNED, str(o))):
        mine = owners == owner
        now = a[mine & due]
        later = a[mine & scope & ~due]
        out.append(
            {
                "csm": str(owner),
                "accounts": int(len(now)),
                "arr": round(float(now["arr"].sum()), 2),
                "expected_arr_loss": round(float(now["expected_arr_loss"].sum()), 2),
                "critical_or_high": int(now["risk_tier"].isin(["critical", "high"]).sum()),
                "later": int(len(later)),
                "next_act_by": (pd.to_datetime(later["act_by"]).min().strftime("%Y-%m-%d") if len(later) else None),
                "items": [_item(r, result.summary["as_of"]) for _, r in now.iterrows()],
            }
        )
    out.sort(key=lambda w: (w["csm"] == UNASSIGNED, -w["expected_arr_loss"]))
    return out


def _item(r: pd.Series, as_of: date | str) -> dict[str, Any]:
    actions = list(r.get("play_actions") or [])
    return {
        "rank": int(r["rank"]),
        "account_id": r.get("account_id"),
        "account": r.get("account_name") or r.get("account_id"),
        "act_by": act_by_label(r["act_by"], float(r["days_to_renewal"]), as_of),
        "days_to_renewal": float(r["days_to_renewal"]),
        "risk_tier": r["risk_tier"],
        "arr": float(r["arr"]),
        "expected_arr_loss": float(r["expected_arr_loss"]),
        "why": r.get("top_reason"),
        "play": r.get("save_play"),
        "play_owner": r.get("play_owner"),
        "next_step": actions[0] if actions else None,
        "done_when": r.get("play_exit_criteria") or None,
    }


def worklists_markdown(result: ScoreResult, lists: list[dict[str, Any]] | None = None) -> str:
    """The worklists as a Markdown file, one section per CSM."""
    lists = build_worklists(result) if lists is None else lists
    s = result.summary
    lines = [
        f"# CSM worklists: {s['profile_label']}",
        "",
        f"As of {s['as_of']}. Each list holds the CSM's accounts above the low tier whose act-by date falls in the "
        f"next {WORKLIST_DAYS} days, plus overdue renewals, in priority order.",
    ]
    if not lists:
        return "\n".join([*lines, "", "No accounts to act on."]) + "\n"
    for w in lists:
        lines += [
            "",
            f"## {w['csm']}: {w['accounts']} account{'s' if w['accounts'] != 1 else ''}, "
            f"{fmt_money(w['expected_arr_loss'])} expected loss",
            "",
        ]
        for i, it in enumerate(w["items"], 1):
            if it["days_to_renewal"] < 0:
                when = "renewal overdue"
            else:
                act = "act now" if it["act_by"] == "now" else f"act by {it['act_by']}"
                when = f"{act}, renews in {it['days_to_renewal']:.0f} days"
            lines.append(
                f"{i}. **{it['account']}** (#{it['rank']}, {it['risk_tier']}, {when}, "
                f"{fmt_money(it['arr'])} ARR, {fmt_money(it['expected_arr_loss'])} at risk)"
            )
            lines.append(f"   - Why: {it['why']}")
            if it["play"]:
                owner = f" ({it['play_owner']})" if it["play_owner"] else ""
                lines.append(f"   - Play: {it['play']}{owner}")
            if it["next_step"]:
                lines.append(f"   - Next step: {it['next_step']}")
            if it["done_when"]:
                lines.append(f"   - Done when: {it['done_when']}")
        if not w["items"]:
            lines.append("Nothing to act on in the next month.")
        if w["later"]:
            lines += [
                "",
                f"Later: {w['later']} more account{'s' if w['later'] != 1 else ''} above the low tier, the next "
                f"to act on by {w['next_act_by']}.",
            ]
    return "\n".join(lines) + "\n"


def worklists_summary(lists: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The worklists without their items, for summary.json and the report's table."""
    return [{k: v for k, v in w.items() if k != "items"} for w in lists]
