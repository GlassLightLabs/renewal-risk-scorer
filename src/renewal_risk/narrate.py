"""Optional account narratives written by Claude, grounded strictly in the scored facts.

Each at-risk account gets a short brief a CSM or renewals rep can act on: a headline, why it is at risk, a
save plan with owners and dates, and a talk track for the next customer call. Claude only sees the facts the
scorer computed (scores, drivers, alerts, the rule-based play), is told to use nothing else, and returns
JSON that is validated against a schema. Every dollar amount, percentage and count in Claude's brief is
then checked against those facts (:func:`unsupported_figures`); a brief that uses a number the data doesn't
hold is replaced by the rules-based brief, with a note naming the figure.

Without an API key, or if a call fails, every account still gets a deterministic narrative built from the
same facts and the rule-based play, so the tool never depends on the API to be useful.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable
from typing import Any

import pandas as pd

from .provenance import with_source

MODEL = "claude-opus-5-5"
MODEL_ENV = "RENEWAL_RISK_CLAUDE_MODEL"


def default_model() -> str:
    """The Claude model for briefs: ``RENEWAL_RISK_CLAUDE_MODEL`` if set, else :data:`MODEL`."""
    return os.environ.get(MODEL_ENV, "").strip() or MODEL


SYSTEM_PROMPT = """You are a senior customer success and renewals strategist at a B2B technology company.
You write short, specific account briefs for CSMs and renewals reps from scored account data.

Rules:
- Use only the facts in the account JSON. Never invent numbers, names, dates, products or events.
- Write numbers as they appear in the facts (rounding is fine). Don't work out new ones: no sums, differences,
  ratios or per-seat math. Every figure in the brief is checked against the facts.
- Lead with what matters most for the renewal and what to do about it.
- Tie every risk to a fact from the data (a driver, an alert or a score) and every action to a risk.
- When a fact has a source, name it the first time you use that fact, for example "NPS of 6, from ChurnZero".
- Say each fact once. An alert and a driver often describe the same thing (a detractor alert and an NPS score,
  a past-due alert and days past due); combine them into one point.
- Owners are roles (CSM, Account Executive, Solutions Engineer, Support manager, CS leader), not people.
- Dates are relative to the renewal ("this week", "within 30 days", "before the renewal").
- The talk track is what the rep would actually say on the next call: plain, warm and specific, two or
  three sentences, no jargon, no mention of scores or models.
- If the data shows little risk, say so plainly and keep the plan light.
- The recommended play comes from the team's playbook. Build the save plan on it, adapt its talk track to
  this account's facts, and keep its exit criteria as the definition of done.
- Write in plain English without em dashes."""

NARRATIVE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "headline": {"type": "string"},
        "why_at_risk": {"type": "array", "items": {"type": "string"}},
        "save_plan": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "action": {"type": "string"},
                    "owner": {"type": "string"},
                    "when": {"type": "string"},
                },
                "required": ["action", "owner", "when"],
                "additionalProperties": False,
            },
        },
        "talk_track": {"type": "string"},
    },
    "required": ["headline", "why_at_risk", "save_plan", "talk_track"],
    "additionalProperties": False,
}


def account_facts(row: pd.Series) -> dict[str, Any]:
    """The only data the narrative may use."""

    def num(key: str, nd: int = 3) -> Any:
        v = row.get(key)
        return None if v is None or pd.isna(v) else round(float(v), nd)

    return {
        "account": row.get("account_name") or row.get("account_id"),
        "segment": row.get("segment"),
        "arr": num("arr", 0),
        "days_to_renewal": num("days_to_renewal", 0),
        "health_score": num("health_score", 1),
        "health_band": row.get("health_band"),
        "score_confidence": row.get("confidence"),
        "churn_probability": num("churn_probability"),
        "contraction_probability": num("contraction_probability"),
        "expected_arr_loss": num("expected_arr_loss", 0),
        "risk_tier": row.get("risk_tier"),
        "watermelon": bool(row.get("watermelon", False)),
        "risk_drivers": [_src({"signal": d["label"], "value": d["value"]}, d) for d in row.get("risk_drivers", [])],
        "protective_factors": [
            _src({"signal": d["label"], "value": d["value"]}, d) for d in row.get("protective_factors", [])
        ],
        "scorecard_gaps": [
            _src({"measure": g["label"], "points_lost": g["points"]}, g) for g in row.get("scorecard_gaps", [])
        ],
        "alerts": [_src({"alert": a["message"]}, a) for a in row.get("alerts", [])],
        "recommended_play": {
            "name": row.get("save_play"),
            "owner": row.get("play_owner"),
            "timing": row.get("play_timing"),
            "actions": list(row.get("play_actions", [])),
            "motion": row.get("play_motion") or None,
            "cadence": row.get("play_cadence") or None,
            "talk_track": row.get("play_talk_track") or None,
            "exit_criteria": row.get("play_exit_criteria") or None,
            "supporting_plays": list(row.get("supporting_plays") or []),
        },
    }


def _src(fact: dict[str, Any], item: dict[str, Any]) -> dict[str, Any]:
    """A fact with the system it came from, when the scorer knows it (see renewal_risk.provenance)."""
    return {**fact, "source": item["source"]} if item.get("source") else fact


def why_lines(row: pd.Series, *, alerts: int = 2, limit: int = 4) -> list[str]:
    """Why the account is at risk, each fact once: the first alerts, then the drivers they don't already cover.

    "Invoice 60+ days past due" and "Days past due: 88 days" are one fact, as are a detractor alert and an NPS
    driver, so a driver is folded into a listed alert that reads the same signal: the alert keeps the driver's
    value ("Invoice 60+ days past due (days past due: 88 days)") and the driver gets no line of its own.
    """
    shown = list(row.get("alerts") or [])[:alerts]
    drivers = list(row.get("risk_drivers") or [])
    covered = {s for a in shown for s in a.get("signals", [])}
    lines = []
    for a in shown:
        # Keep the number behind the alert: "Invoice 60+ days past due (days past due: 88 days)".
        same = [d for d in drivers if d.get("feature") in a.get("signals", [])]
        value = str(same[0]["value"]) if len(same) == 1 else ""
        text = a["message"]
        if value and value.lower() not in {"yes", "no", "true", "false"}:
            label = str(same[0]["label"])
            label = label if label[:2].isupper() else label[:1].lower() + label[1:]
            text = f"{text} ({label}: {value})"
        lines.append(with_source(text, a))
    for d in drivers:
        if d.get("feature") in covered:
            continue
        lines.append(with_source(f"{d['label']}: {d['value']}", d))
    out: list[str] = []
    for line in lines:
        if line not in out:
            out.append(line)
    return out[:limit]


def fallback_narrative(row: pd.Series) -> dict[str, Any]:
    """A deterministic brief from the same facts, used without an API key or when a call fails."""
    f = account_facts(row)
    p = f["churn_probability"] or 0.0
    loss = f["expected_arr_loss"] or 0.0
    days = f["days_to_renewal"]
    when_txt = "overdue" if days is not None and days < 0 else f"renews in {days:.0f} days" if days is not None else ""
    headline = f"{f['account']}: {p:.0%} churn risk, ${loss:,.0f} expected ARR at risk, {when_txt}".rstrip(", ")
    why = why_lines(row)
    if f["watermelon"]:
        why.insert(0, "Scorecard is green, but the model sees risk the scorecard is missing")
    if not why:
        why = ["No material risk drivers in the data"]
    play = f["recommended_play"]
    plan = [{"action": a, "owner": play["owner"] or "CSM", "when": play["timing"] or ""} for a in play["actions"]]
    talk = play.get("talk_track") or (
        "I'd like to make sure the next term is set up around what matters most to your team. "
        "Can we find 30 minutes this week to look at how things are going and what you need from us?"
    )
    out = {"headline": headline, "why_at_risk": why, "save_plan": plan, "talk_track": talk, "source": "rules"}
    if play.get("exit_criteria"):
        out["done_when"] = play["exit_criteria"]
    return out


# A figure in prose: an optional $, a number with optional thousands commas and decimals, an optional k/M/B
# scale, an optional %. Durations ("within 30 days", "2 weeks") are plan timing the prompt asks for, so a
# number followed by a time unit is not checked.
_FIGURE = re.compile(
    r"(?<![\w.])(\$)?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?!\d|,\d)\s?([kKmMbB](?![a-zA-Z]))?(\s?%)?"
    r"(?!\s?(?:-\s?)?(?:days?|weeks?|months?|quarters?|years?|hours?|minutes?|mins?|business days)\b)"
)
_SCALE = {"k": 1e3, "m": 1e6, "b": 1e9}


def _figures(text: str) -> list[tuple[str, float, float, bool, bool]]:
    """(as written, value, rounding, is money, is percent) for each figure in ``text``.

    Rounding is half a unit of the last digit written, so "$1.0M" covers $950k to $1.05M and "$289k" covers
    $288.5k to $289.5k.
    """
    out = []
    for m in _FIGURE.finditer(text):
        dollar, whole, frac, scale, pct = m.groups()
        factor = _SCALE[scale.lower()] if scale else 1.0
        value = float(whole.replace(",", "") + (frac or "")) * factor
        rounding = 0.5 * 10 ** -(len(frac) - 1 if frac else 0) * factor
        out.append((m.group(0).strip(), value, rounding, bool(dollar) or bool(scale), bool(pct)))
    return out


def _fact_numbers(facts: Any, key: str = "") -> list[float]:
    """Every number the facts hold, as the brief might write it (probabilities also as percentages)."""
    if isinstance(facts, dict):
        return [x for k, v in facts.items() for x in _fact_numbers(v, str(k))]
    if isinstance(facts, (list, tuple)):
        return [x for v in facts for x in _fact_numbers(v, key)]
    if isinstance(facts, bool) or facts is None:
        return []
    if isinstance(facts, (int, float)):
        v = float(facts)
        return [v, round(v * 100, 1)] if key.endswith("probability") and 0 <= v <= 1 else [v]
    return [value for _, value, _, _, _ in _figures(str(facts))]


def _matches(value: float, rounding: float, known: list[float], *, pct: bool) -> bool:
    """Whether a written figure is one of the facts, allowing for how it was rounded ("$1.03M", "88%")."""
    slack = 1.0 if pct else 0.0  # a probability of 0.875 may be written 87% or 88%
    return any(abs(value - k) <= rounding + slack + 0.01 * abs(k) * (not pct) for k in known)


def unsupported_figures(brief: dict[str, Any], facts: dict[str, Any]) -> list[str]:
    """Figures in the brief that none of the facts support, as written. Single digits are not checked.

    A figure matches a fact within the rounding it was written with plus 1% ("$1.03M" and "$1.0M" both match
    1,033,413), and a percentage within a point. A figure the model made up, or took from somewhere other
    than the facts it was given, shows up here.
    """
    texts = [brief.get("headline", ""), *brief.get("why_at_risk", []), brief.get("talk_track", "")]
    texts += [f"{s.get('action', '')} {s.get('when', '')}" for s in brief.get("save_plan", [])]
    return unsupported_in(texts, facts)


def unsupported_in(texts: Iterable[str], facts: Any) -> list[str]:
    """Figures in ``texts`` that none of the numbers in ``facts`` support, as written (see
    :func:`unsupported_figures`). Single digits are not checked."""
    known = _fact_numbers(facts)
    bad: list[str] = []
    for text in texts:
        for written, value, rounding, money, pct in _figures(str(text)):
            if not money and not pct and value < 10:
                continue
            if not _matches(value, rounding, known, pct=pct) and written not in bad:
                bad.append(written)
    return bad


def _client() -> Any | None:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    try:
        import anthropic
    except ImportError:
        return None
    return anthropic.Anthropic()


def narrate_one(row: pd.Series, client: Any | None = None, *, model: str | None = None) -> dict[str, Any]:
    """Claude-written brief for one account, or the rules-based fallback."""
    model = model or default_model()
    client = client if client is not None else _client()
    if client is None:
        return fallback_narrative(row)
    facts = account_facts(row)
    try:
        response = client.messages.create(
            model=model,
            max_tokens=4000,
            system=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
            messages=[
                {
                    "role": "user",
                    "content": "Write the account brief for this account.\n\n" + json.dumps(facts, default=str),
                }
            ],
            output_config={"effort": "medium", "format": {"type": "json_schema", "schema": NARRATIVE_SCHEMA}},
        )
        if getattr(response, "stop_reason", None) == "refusal":
            return fallback_narrative(row) | {"note": "model declined; rules-based brief used"}
        text = next(b.text for b in response.content if getattr(b, "type", None) == "text")
        data = json.loads(text)
        bad = unsupported_figures(data, facts)
        if bad:
            note = f"Claude's brief used figures not in the data ({', '.join(bad[:3])}); rules-based brief used"
            return fallback_narrative(row) | {"note": note}
        done = row.get("play_exit_criteria")
        # The definition of done comes from the playbook word for word, not from the model.
        return {**data, **({"done_when": done} if done else {}), "source": model}
    except Exception as exc:  # network, auth, rate limit, schema: never break scoring over a narrative
        return fallback_narrative(row) | {"note": f"Claude call failed ({type(exc).__name__}); rules-based brief used"}


def narrate(
    accounts: pd.DataFrame, *, top: int = 10, client: Any | None = None, model: str | None = None
) -> list[dict[str, Any]]:
    """Briefs for the top ``top`` accounts by priority."""
    client = client if client is not None else _client()
    rows: Iterable[tuple[Any, pd.Series]] = accounts.head(top).iterrows()
    return [{"account_id": r.get("account_id"), **narrate_one(r, client, model=model)} for _, r in rows]


def to_markdown(briefs: list[dict[str, Any]]) -> str:
    out = []
    for b in briefs:
        out.append(f"### {b['headline']}")
        out.append("")
        out.append("**Why it is at risk**")
        out.extend(f"- {w}" for w in b["why_at_risk"])
        out.append("")
        out.append("**Save plan**")
        out.extend(f"1. {s['action']} ({s['owner']}, {s['when']})" for s in b["save_plan"])
        out.append("")
        out.append(f"**Talk track:** {b['talk_track']}")
        if b.get("done_when"):
            out.append(f"**Done when:** {b['done_when']}")
        out.append(f"\n_Source: {b.get('source', 'rules')}_" + (f" _({b['note']})_" if b.get("note") else ""))
        out.append("")
    return "\n".join(out)
