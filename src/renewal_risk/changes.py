"""What changed since the last run: tier moves, new alerts, accounts that came and went.

Pass the ``scored_accounts.csv`` a previous run wrote (``--previous`` on the command line). Accounts are matched
by account ID. For the weekly forecast call, the useful questions are which accounts got riskier, which alerts
are new, and which renewals left or joined the book.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .tables import read_table

TIER_ORDER = ("critical", "high", "watch", "low")


def load_previous(path: str | Path) -> tuple[pd.DataFrame, str | None]:
    """A previous run's scored accounts, and its as-of date when its summary.json sits beside it."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Previous run not found: {p}. Pass the scored_accounts.csv an earlier run wrote.")
    df = read_table(p, dtype={"account_id": str})
    missing = {"account_id", "risk_tier"} - set(df.columns)
    if missing:
        raise ValueError(f"{p} is not a scored_accounts.csv from renewal-risk: no {', '.join(sorted(missing))} column.")
    as_of = None
    summary = p.with_name("summary.json")
    if summary.exists():
        try:
            as_of = json.loads(summary.read_text()).get("summary", {}).get("as_of")
        except (json.JSONDecodeError, AttributeError):
            as_of = None
    return df, as_of


def _ids(cell: Any) -> set[str]:
    if cell is None or (isinstance(cell, float) and pd.isna(cell)):
        return set()
    if isinstance(cell, (list, tuple, set)):
        return {str(x) for x in cell}
    return {x.strip() for x in str(cell).split(",") if x.strip()}


def _rank(tier: str, order: list[str]) -> int:
    return order.index(tier) if tier in order else len(order)


def compare(
    accounts: pd.DataFrame,
    previous: pd.DataFrame,
    *,
    tier_order: list[str] | None = None,
    previous_as_of: str | None = None,
    top: int = 10,
) -> dict[str, Any]:
    """Tier moves, new alerts and book changes between ``previous`` and this run's ``accounts``."""
    order = list(tier_order or TIER_ORDER)
    now = accounts.copy()
    now["account_id"] = now["account_id"].astype(str)
    before = previous.drop_duplicates("account_id").set_index(previous["account_id"].astype(str).str.strip())
    name = now["account_name"].fillna(now["account_id"]) if "account_name" in now else now["account_id"]
    names = dict(zip(now.index, name.astype(str), strict=True))

    moves: list[dict[str, Any]] = []
    new_alerts: list[dict[str, Any]] = []
    alerts_known = "alert_ids" in before.columns
    for i, r in now.iterrows():
        aid = r["account_id"]
        if aid not in before.index:
            continue
        old = before.loc[aid]
        was, is_ = str(old["risk_tier"]), str(r["risk_tier"])
        if was != is_:
            moves.append(
                {
                    "account_id": aid,
                    "account": names[i],
                    "rank": int(r["rank"]),
                    "from": was,
                    "to": is_,
                    "direction": "up" if _rank(is_, order) < _rank(was, order) else "down",
                    "arr": float(r["arr"]),
                    "expected_arr_loss": float(r["expected_arr_loss"]),
                }
            )
        if alerts_known:
            fresh = [a for a in r["alerts"] if a["id"] not in _ids(old["alert_ids"])]
            if fresh:
                new_alerts.append(
                    {
                        "account_id": aid,
                        "account": names[i],
                        "rank": int(r["rank"]),
                        "risk_tier": is_,
                        "alerts": [a["message"] for a in fresh],
                        "alert_ids": [a["id"] for a in fresh],
                        "expected_arr_loss": float(r["expected_arr_loss"]),
                    }
                )
    joined = now[~now["account_id"].isin(before.index)]
    left = before[~before.index.isin(set(now["account_id"]))]
    old_loss = before["expected_arr_loss"] if "expected_arr_loss" in before.columns else pd.Series(dtype=float)
    loss_before = float(pd.to_numeric(old_loss, errors="coerce").sum())
    loss_now = float(accounts["expected_arr_loss"].sum())

    def by_loss(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return sorted(items, key=lambda x: -x["expected_arr_loss"])

    up = by_loss([m for m in moves if m["direction"] == "up"])
    down = by_loss([m for m in moves if m["direction"] == "down"])
    return {
        "previous_as_of": previous_as_of,
        "matched_accounts": int(now["account_id"].isin(before.index).sum()),
        "moved_up": len(up),
        "moved_down": len(down),
        "accounts_with_new_alerts": len(new_alerts) if alerts_known else None,
        "new_accounts": int(len(joined)),
        "gone_accounts": int(len(left)),
        "expected_arr_loss_before": round(loss_before, 2),
        "expected_arr_loss_now": round(loss_now, 2),
        "tier_moves_up": up[:top],
        "tier_moves_down": down[:top],
        "new_alerts": by_loss(new_alerts)[:top],
        "new_account_names": [str(x) for x in name[joined.index][:top]],
        "gone_account_names": [
            str(x) for x in (left["account_name"] if "account_name" in left else left.index.to_series())[:top]
        ],
        "alerts_compared": alerts_known,
    }


def headline(ch: dict[str, Any], money: Any) -> str:
    """One sentence for the top of the report and the command output."""
    since = f"Since the {ch['previous_as_of']} run" if ch.get("previous_as_of") else "Since the last run"
    parts = [
        f"{ch['moved_up']} account{'s' if ch['moved_up'] != 1 else ''} moved up a tier",
        f"{ch['moved_down']} moved down",
    ]
    if ch.get("accounts_with_new_alerts") is not None:
        parts.append(f"{ch['accounts_with_new_alerts']} have new alerts")
    delta = ch["expected_arr_loss_now"] - ch["expected_arr_loss_before"]
    sign = "+" if delta >= 0 else "-"
    out = f"{since}: " + ", ".join(parts[:-1]) + " and " + parts[-1] + "."
    if ch["new_accounts"] or ch["gone_accounts"]:
        out += f" {ch['new_accounts']} renewal{'s' if ch['new_accounts'] != 1 else ''} joined the book"
        out += f" and {ch['gone_accounts']} left it."
    return (
        out + f" Expected ARR loss went from {money(ch['expected_arr_loss_before'])} to "
        f"{money(ch['expected_arr_loss_now'])} ({sign}{money(abs(delta))})."
    )
