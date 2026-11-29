"""A brief states each reason once: a driver that only repeats an alert is left out."""

from __future__ import annotations

import pandas as pd

from renewal_risk.config import load_config
from renewal_risk.narrate import fallback_narrative, why_lines
from renewal_risk.pipeline import score


def _row(**kw):
    base = {
        "alerts": [
            {"id": "detractor", "severity": "medium", "message": "NPS detractor", "signals": ["nps"]},
            {
                "id": "past_due",
                "severity": "high",
                "message": "Invoice 60+ days past due",
                "signals": ["days_past_due"],
            },
        ],
        "risk_drivers": [
            {"feature": "days_past_due", "label": "Days past due", "value": "88 days"},
            {"feature": "nps", "label": "NPS", "value": "4"},
            {"feature": "seat_utilization", "label": "Seat utilization", "value": "41%"},
        ],
    }
    base.update(kw)
    return pd.Series(base)


def test_a_driver_covered_by_an_alert_folds_into_it():
    assert why_lines(_row()) == [
        "NPS detractor (NPS: 4)",
        "Invoice 60+ days past due (days past due: 88 days)",
        "Seat utilization: 41%",
    ]


def test_only_the_alerts_shown_cover_drivers():
    # With one alert shown, the past-due driver is the only place days past due appears, so it stays.
    assert why_lines(_row(), alerts=1) == ["NPS detractor (NPS: 4)", "Days past due: 88 days", "Seat utilization: 41%"]


def test_exact_repeats_are_dropped():
    drivers = [{"feature": "x", "label": "Usage", "value": "down"}] * 2
    assert why_lines(_row(alerts=[], risk_drivers=drivers)) == ["Usage: down"]


def test_scored_briefs_repeat_no_signal(trained, books, as_of):
    _, model = trained["ai_usage"]
    r = score(books["ai_usage"], load_config("ai_usage"), model, as_of=as_of, simulations=200)
    assert all("signals" in a for items in r.accounts["alerts"] for a in items)
    for _, row in r.accounts.head(60).iterrows():
        why = fallback_narrative(row)["why_at_risk"]
        assert len(why) == len(set(why))
        shown = {a["message"] for a in row["alerts"]}
        listed = [a for a in row["alerts"] if any(w.startswith(a["message"]) for w in why)]
        covered = {s for a in listed for s in a["signals"]}
        repeated = [d for d in row["risk_drivers"] if d["feature"] in covered and f"{d['label']}: {d['value']}" in why]
        assert not repeated, (row["account_id"], shown, why)
