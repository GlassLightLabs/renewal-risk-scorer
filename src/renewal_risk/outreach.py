"""Renewal outreach copilot: the email behind each account's play, two follow-ups and the call, ready to send.

The scorer already picks a play for every account and the playbook gives each play a talk track: what the rep
would say on the next call, in words a customer can hear. This module turns that into an outreach sequence a
CSM can send today:

* **The first email:** to the right person for the play (a new decision maker, the economic buyer, the
  technical lead), with a subject line, the play's message, one thing that's working for the customer and a
  specific ask, paced to the account's risk tier.
* **A follow-up email** a few days later, and a **third touch**: a call for critical and high accounts, a
  short closing email for the rest. Send dates skip weekends.
* **Internal notes** that never go to the customer: why this account and why now, what to keep out of
  writing, what to attach, the questions for the call and how you know the play worked.

What a draft may say is the QBR's boundary: only the customer-facing measures in
``qbr_templates/default.yaml``, in customer words. Churn odds, tiers, alerts, late invoices and competitor
evaluations never reach a draft. Every draft is checked for internal words and for numbers the
customer-facing facts don't hold (:func:`draft_problems`).

An optional Claude pass rewrites the first email to read more naturally. Claude sees only the customer-facing
facts and the rules draft, never the risk data, and its email gets the same checks; one that fails them is
replaced by the rules draft with a note. Nothing is ever sent: the output is drafts for a person to review.
"""

from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import asdict, dataclass, field, replace
from datetime import date, timedelta
from importlib import resources
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from .narrate import _client, default_model, unsupported_in, whole_words
from .pipeline import ScoreResult, fmt_money
from .qbr import Qbr, QbrConfig, build_qbr, find_account

TIER_ORDER = ("critical", "high", "watch", "low")
ENTRY_FIELDS = ("to", "subject", "body", "proof", "minutes", "attach", "avoid")
SETTING_FIELDS = (
    "greeting",
    "sign_off",
    "no_name",
    "minutes",
    "window",
    "follow_up_days",
    "call_tiers",
    "internal_terms",
)
CSV_COLUMNS = (
    "account_id",
    "account_name",
    "risk_tier",
    "play",
    "touch",
    "channel",
    "send_on",
    "to",
    "subject",
    "body",
    "internal_note",
    "source",
)
MAX_WORDS = 170  # a Claude rewrite longer than this is replaced by the rules draft


class OutreachError(ValueError):
    pass


# --------------------------------------------------------------------------------------------- config


@dataclass(frozen=True)
class OutreachConfig:
    settings: dict[str, Any]
    plays: dict[str, dict[str, Any]]

    def entry(self, play_id: str) -> dict[str, Any]:
        """The template for a play id, falling back to the standard renewal motion's subject and recipient."""
        base = dict(self.plays.get("special:default", {}))
        base.pop("body", None)
        return base | self.plays.get(play_id, {})


def _validate(data: dict[str, Any], where: str) -> dict[str, Any]:
    unknown = set(data) - {"settings", "plays"}
    if unknown:
        raise OutreachError(f"{where}: unknown section(s) {', '.join(sorted(unknown))}")
    settings = data.get("settings") or {}
    plays = data.get("plays") or {}
    if not isinstance(settings, dict) or not isinstance(plays, dict):
        raise OutreachError(f"{where}: settings and plays must be mappings")
    bad = set(settings) - set(SETTING_FIELDS)
    if bad:
        raise OutreachError(f"{where}: unknown setting(s) {', '.join(sorted(bad))}")
    for key, entry in plays.items():
        if not isinstance(entry, dict):
            raise OutreachError(f"{where}: plays.{key} must be a mapping")
        bad = set(entry) - set(ENTRY_FIELDS)
        if bad:
            raise OutreachError(f"{where}: plays.{key} has unknown field(s) {', '.join(sorted(bad))}")
        if ":" not in str(key):
            raise OutreachError(f"{where}: plays.{key} must be a play id like alert:champion_left")
    return {"settings": settings, "plays": {str(k): v for k, v in plays.items()}}


def load_outreach_config(path: str | Path | None = None, *, settings: dict[str, Any] | None = None) -> OutreachConfig:
    """The built-in templates, then ``settings`` (a settings file's outreach section), then a custom YAML."""
    text = resources.files("renewal_risk").joinpath("outreach_templates").joinpath("default.yaml").read_text()
    base = _validate(yaml.safe_load(text) or {}, "outreach_templates/default.yaml")
    values, plays = dict(base["settings"]), dict(base["plays"])
    layers: list[tuple[dict[str, Any], str]] = []
    if settings:
        layers.append((settings, "settings file, outreach section"))
    if path is not None:
        p = Path(path)
        if not p.is_file():
            raise OutreachError(f"Outreach config not found: {p}")
        raw = yaml.safe_load(p.read_text()) or {}
        if not isinstance(raw, dict):
            raise OutreachError(f"{p}: an outreach config is a YAML mapping with settings and plays")
        layers.append((raw, str(p)))
    for raw, where in layers:
        extra = _validate(raw, where)
        for key, value in extra["settings"].items():  # a per-tier setting can change one tier and keep the rest
            both = isinstance(value, dict) and isinstance(values.get(key), dict)
            values[key] = values[key] | value if both else value
        plays |= extra["plays"]
    return OutreachConfig(settings=values, plays=plays)


# --------------------------------------------------------------------------------------------- drafts


@dataclass
class Touch:
    touch: int
    channel: str  # "email" or "call"
    send_on: date
    subject: str
    body: str
    internal_note: str = ""


@dataclass
class OutreachDraft:
    account_id: str
    account_name: str
    risk_tier: str
    play: str
    play_id: str
    to: str
    touches: list[Touch]
    internal: dict[str, Any] = field(default_factory=dict)
    facts: dict[str, Any] = field(default_factory=dict)  # the customer-facing facts a draft may use
    source: str = "rules"
    note: str = ""

    @property
    def email(self) -> Touch:
        return self.touches[0]


@dataclass
class OutreachPlan:
    drafts: list[OutreachDraft]
    as_of: date
    summary: dict[str, Any]
    note: str = ""


def next_weekday(d: date) -> date:
    """The date itself on a weekday, else the Monday after."""
    return d + timedelta(days=(7 - d.weekday()) % 7) if d.weekday() >= 5 else d


def _renewal_label(row: pd.Series) -> str:
    days = row.get("days_to_renewal")
    when = row.get("renewal_date")
    if when is None or pd.isna(when) or days is None or pd.isna(days) or float(days) < 0:
        return "renewal"
    ts = pd.Timestamp(when)
    return f"{ts.strftime('%B')} {ts.year} renewal"


def _lower_first(text: str) -> str:
    return text[:1].lower() + text[1:] if text[:2] != text[:2].upper() else text


GROWTH_PCT = 3  # a headline measure up at least this much on last quarter is worth naming


def _proof_line(q: Qbr) -> str:
    """One thing that's working for the customer, from the QBR deck: a headline measure that grew, else the
    strongest customer-facing measure in the deck's own words."""
    for g in q.glance:
        m = re.fullmatch(r"\+(\d+)% vs last quarter", str(g["change"]))
        if m and int(m.group(1)) >= GROWTH_PCT:
            label = str(g["label"])
            period = re.search(r"\s*\(([^)]*)\)", label)
            label = _lower_first(label.replace(period.group(0), "") if period else label)
            at = f"{g['value']} ({period.group(1)})" if period else str(g["value"])
            return f"One thing worth building on: {label} is up {m.group(1)}% on last quarter, at {at}."
    # "No urgent issues" is a fine slide but a flat opener in an email, so prefer a win that names something
    wins = [w for w in q.wins if not str(w["text"]).lower().startswith(("no ", "thank"))]
    if not wins:
        return ""
    w = wins[0]
    text = _lower_first(str(w["text"]).rstrip("."))
    value = str(w["value"])
    label = _lower_first(re.sub(r"\s*\([^)]*\)", "", str(w["label"])))
    value = re.sub(r"\s*\(([^)]*)\)$", r", \1", value)  # "80% (520 of 650 seats active)" -> "80%, 520 of 650 ..."
    shown = f" ({label}: {value})" if re.search(r"[1-9]", value) else ""
    return f"One thing worth building on: {text}{shown}."


def _ask(core: str, minutes: int, window: str) -> str:
    if core.rstrip().endswith("?"):
        return f"If it's easier to talk it through, I'm happy to find {minutes} minutes {window}."
    return f"Could we find {minutes} minutes {window}?"


def _sign(lines: list[str], cfg: OutreachConfig, name: str) -> str:
    s = cfg.settings
    return "\n\n".join([s["greeting"], *[x for x in lines if x], f"{s['sign_off']}\n{name or s['no_name']}"])


def customer_facts(q: Qbr, renewal: str) -> dict[str, Any]:
    """The only facts an outreach draft may use: the QBR deck's customer-facing measures."""
    return {
        "account": q.account_name,
        "renewal": renewal,
        "at_a_glance": [{"measure": g["label"], "value": g["value"], "change": g["change"]} for g in q.glance],
        "working_well": [{"measure": m["label"], "value": m["value"], "in_words": m["text"]} for m in q.wins],
        "focus_areas": [{"measure": m["label"], "value": m["value"], "in_words": m["text"]} for m in q.opportunities],
    }


def internal_words(text: str, terms: list[str]) -> list[str]:
    """Internal terms that appear in ``text`` as whole words, case-insensitive."""
    return whole_words(text, terms)


# Topics a rewrite may keep but never bring up: the collections play's email asks about an open invoice, so the
# rewrite keeps that question; any other play's rewrite that mentions an invoice or a pricing change is rejected.
DRAFT_ONLY_TOPICS = ("invoice", "invoices", "payment", "payments", "pricing change", "pricing changes", "billing")


def new_topics(draft_text: str, text: str) -> list[str]:
    """Draft-only topics that ``text`` raises and ``draft_text`` (the rules draft and its facts) doesn't."""
    allowed = set(whole_words(draft_text, DRAFT_ONLY_TOPICS))
    return [t for t in whole_words(text, DRAFT_ONLY_TOPICS) if t not in allowed]


def draft_problems(draft: OutreachDraft, cfg: OutreachConfig) -> list[str]:
    """What's wrong with a draft's customer-facing text: internal words, and figures the facts don't hold.

    The call's script is checked too, since the rep says it to the customer; internal notes are not.
    """
    terms = list(cfg.settings.get("internal_terms") or [])
    texts = [t.subject + "\n" + t.body for t in draft.touches]
    problems = [f"uses the internal word '{w}'" for text in texts for w in internal_words(text, terms)]
    problems += [f"uses {x}, which isn't in the customer-facing data" for x in unsupported_in(texts, draft.facts)]
    out: list[str] = []
    for p in problems:
        if p not in out:
            out.append(p)
    return out


def _internal(row: pd.Series, q: Qbr, entry: dict[str, Any]) -> dict[str, Any]:
    prep = q.prep
    why = f"{prep['tier'].capitalize()} tier, {prep['play']}"
    if row.get("play_timing"):
        why += f". {row['play_timing']}"
    if prep.get("tier_reason"):
        why += f". Tier set by {prep['tier_reason']}"
    keep_out = list(prep.get("care") or [])
    if entry.get("avoid"):
        keep_out.insert(0, str(entry["avoid"]))
    keep_out.append("Churn odds, the risk tier, alerts and the play name stay internal.")
    return {
        "why": why,
        "churn": prep["churn"],
        "expected_loss": prep["expected_loss"],
        "expected_loss_usd": round(float(row.get("expected_arr_loss") or 0), 2),
        "arr": prep["arr"],
        "when": prep["when"],
        "owner": prep["owner"],
        "attach": str(entry.get("attach") or ""),
        "keep_out": keep_out,
        "questions": list(prep.get("questions") or []),
        "done_when": prep["exit_criteria"],
        "supporting": list(prep.get("supporting") or []),
    }


def draft_account(
    result: ScoreResult,
    book: pd.DataFrame,
    account: str,
    *,
    config: OutreachConfig | None = None,
    qbr_config: QbrConfig | None = None,
) -> OutreachDraft:
    """The rules-based outreach sequence for one account (ID or exact name)."""
    cfg = config or load_outreach_config()
    s = cfg.settings
    row = find_account(result, account)
    q = build_qbr(result, book, str(row["account_id"]), config=qbr_config)
    play_id = str(row.get("play_id") or "special:default")
    entry = cfg.entry(play_id)
    tier = str(row.get("risk_tier") or "watch")
    renewal = _renewal_label(row)
    window = str((s.get("window") or {}).get(tier, "in the next two weeks"))
    minutes = int(entry.get("minutes") or s.get("minutes") or 30)
    days = list((s.get("follow_up_days") or {}).get(tier, [5, 12]))
    first = next_weekday(q.as_of)
    fill = {"account": q.account_name, "renewal": renewal}

    subject = str(entry.get("subject") or "Planning your {renewal}").format(**fill)
    core = str(entry.get("body") or row.get("play_talk_track") or "").strip()
    proof = _proof_line(q) if entry.get("proof", True) else ""
    lines = [core, proof, _ask(core, minutes, window)]
    email = Touch(1, "email", first, subject, _sign(lines, cfg, q.csm))

    nudge = (
        f"Following up on my note below. Would {minutes} minutes {window} work? If someone else on your "
        "team is closer to this, I'm glad to reach out to them instead."
    )
    second_day = next_weekday(first + timedelta(days=days[0]))
    follow = Touch(2, "email", second_day, f"Re: {subject}", _sign([nudge], cfg, q.csm))

    third_day = next_weekday(first + timedelta(days=days[1]))
    if tier in (s.get("call_tiers") or []):
        escalation = str(row.get("play_escalation") or "")
        third = Touch(
            3,
            "call",
            third_day,
            subject,
            core,
            internal_note="Call script above. If there's no answer, leave a short voicemail and try another "
            "stakeholder." + (f" Escalation: {escalation}." if escalation else ""),
        )
    else:
        when = f"before your {renewal}" if renewal != "renewal" else "soon"
        close = (
            f"I'll keep this short. I'd still value {minutes} minutes {when}. If now isn't a good time, "
            "just tell me when is and I'll follow up then."
        )
        third = Touch(3, "email", third_day, f"Re: {subject}", _sign([close], cfg, q.csm))

    return OutreachDraft(
        account_id=q.account_id,
        account_name=q.account_name,
        risk_tier=tier,
        play=str(row.get("save_play") or ""),
        play_id=play_id,
        to=str(entry.get("to") or "Primary contact"),
        touches=[email, follow, third],
        internal=_internal(row, q, entry),
        facts=customer_facts(q, renewal),
    )


# --------------------------------------------------------------------------------------------- Claude

SYSTEM_PROMPT = """You are an experienced customer success manager writing a renewal outreach email to a customer.

You get a draft email and the only facts you may use. Rewrite the draft so it reads like a thoughtful person
wrote it to this customer: warm, specific and short.

Rules:
- Keep the draft's purpose, its ask and its greeting and sign-off lines exactly as written, placeholders included.
- Use only the facts given. Never invent numbers, names, dates, products, events or promises.
- Write numbers exactly as they appear in the facts. Don't work out new ones.
- Never mention risk, scores, health, odds, forecasts, tiers or competitors.
- Don't bring up invoices, payments, billing or pricing changes. If the draft already asks about one (an open
  invoice, say), keep that question as the draft puts it and add nothing to it.
- At most 150 words in the body. Plain English, no jargon, no em dashes, no exclamation marks.
- Return the subject line and the full email body."""

EMAIL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"subject": {"type": "string"}, "body": {"type": "string"}},
    "required": ["subject", "body"],
    "additionalProperties": False,
}


def rewrite_with_claude(
    draft: OutreachDraft, cfg: OutreachConfig, client: Any | None = None, *, model: str | None = None
) -> OutreachDraft:
    """The draft with its first email rewritten by Claude, or unchanged with a note when the rewrite fails a check.

    Claude sees the customer-facing facts and the rules draft only. Its email must keep the greeting and sign-off,
    stay under :data:`MAX_WORDS` words, use no internal word and no figure the facts don't hold.
    """
    client = client if client is not None else _client()
    if client is None:
        return draft
    model = model or default_model()
    payload = {
        "facts": draft.facts,
        "recipient": draft.to,
        "draft": {"subject": draft.email.subject, "body": draft.email.body},
    }
    try:
        response = client.messages.create(
            model=model,
            max_tokens=2000,
            system=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": "Rewrite this email.\n\n" + json.dumps(payload, default=str)}],
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": EMAIL_SCHEMA}},
        )
        if getattr(response, "stop_reason", None) == "refusal":
            return _with_note(draft, "model declined; rules draft kept")
        text = next(b.text for b in response.content if getattr(b, "type", None) == "text")
        data = json.loads(text)
    except Exception as exc:  # network, auth, rate limit, schema: never lose the rules draft
        return _with_note(draft, f"Claude call failed ({type(exc).__name__}); rules draft kept")
    subject, body = str(data.get("subject", "")).strip(), str(data.get("body", "")).strip()
    greeting, sign_off = cfg.settings["greeting"], cfg.settings["sign_off"]
    old_re = f"Re: {draft.email.subject}"
    touches = [replace(t, subject=f"Re: {subject}") if t.subject == old_re else t for t in draft.touches]
    touches[0] = replace(draft.email, subject=subject, body=body)
    candidate = replace(draft, touches=touches)
    problems = draft_problems(candidate, cfg)
    if not subject or not body:
        problems.insert(0, "came back empty")
    if not body.startswith(greeting) or sign_off not in body:
        problems.append("dropped the greeting or sign-off")
    if len(body.split()) > MAX_WORDS:
        problems.append(f"ran over {MAX_WORDS} words")
    given = draft.email.subject + "\n" + draft.email.body + "\n" + json.dumps(draft.facts, default=str)
    raised = new_topics(given, subject + "\n" + body)
    if raised:
        problems.append(f"brought up {raised[0]}, which the draft didn't mention")
    if problems:
        return _with_note(draft, f"Claude's email {problems[0]}; rules draft kept")
    candidate.source = model
    return candidate


def _with_note(draft: OutreachDraft, note: str) -> OutreachDraft:
    draft.note = note
    return draft


# --------------------------------------------------------------------------------------------- the plan


def pick_accounts(
    result: ScoreResult, *, accounts: list[str] | None = None, top: int = 20, tiers: list[str] | None = None
) -> list[str]:
    """Named accounts first, then the top ``top`` by priority in the chosen tiers (all but low by default)."""
    out = [str(find_account(result, a)["account_id"]) for a in (accounts or [])]
    bad = sorted(set(tiers or []) - set(TIER_ORDER))
    if bad:
        raise OutreachError(f"Unknown tier(s) {', '.join(bad)}. Tiers are {', '.join(TIER_ORDER)}")
    keep = set(tiers) if tiers else set(TIER_ORDER) - {"low"}
    a = result.accounts
    for aid in a.loc[a["risk_tier"].isin(keep), "account_id"].astype(str).head(max(0, top)):
        if aid not in out:
            out.append(aid)
    return out


def build_outreach(
    result: ScoreResult,
    book: pd.DataFrame,
    *,
    accounts: list[str] | None = None,
    top: int = 20,
    tiers: list[str] | None = None,
    config: OutreachConfig | None = None,
    qbr_config: QbrConfig | None = None,
    claude: bool = False,
    client: Any | None = None,
    model: str | None = None,
    note: str = "",
) -> OutreachPlan:
    """Outreach sequences for the chosen accounts. With ``claude=True`` and an API key (or ``client``), the
    first emails are rewritten by Claude under the checks in :func:`rewrite_with_claude`."""
    cfg = config or load_outreach_config()
    ids = pick_accounts(result, accounts=accounts, top=top, tiers=tiers)
    drafts = [draft_account(result, book, aid, config=cfg, qbr_config=qbr_config) for aid in ids]
    claude_note = ""
    if claude:
        client = client if client is not None else _client()
        if client is None:
            claude_note = "Claude rewrite skipped: no ANTHROPIC_API_KEY or anthropic package"
        else:
            drafts = [rewrite_with_claude(d, cfg, client, model=model) for d in drafts]
    as_of = pd.Timestamp(result.summary["as_of"]).date()
    return OutreachPlan(drafts=drafts, as_of=as_of, summary=_summary(drafts, cfg, claude_note), note=note)


def _summary(drafts: list[OutreachDraft], cfg: OutreachConfig, claude_note: str) -> dict[str, Any]:
    by_tier = {t: sum(d.risk_tier == t for d in drafts) for t in TIER_ORDER}
    plays: dict[str, int] = {}
    for d in drafts:
        plays[d.play] = plays.get(d.play, 0) + 1
    flagged = {d.account_id: draft_problems(d, cfg) for d in drafts}
    return {
        "accounts": len(drafts),
        "touches": sum(len(d.touches) for d in drafts),
        "calls": sum(t.channel == "call" for d in drafts for t in d.touches),
        "by_tier": {k: v for k, v in by_tier.items() if v},
        "by_play": dict(sorted(plays.items(), key=lambda kv: -kv[1])),
        "claude_rewrites": sum(d.source != "rules" for d in drafts),
        "claude_kept_rules": sum(bool(d.note) for d in drafts),
        "claude_note": claude_note,
        "flagged": {k: v for k, v in flagged.items() if v},
    }


# --------------------------------------------------------------------------------------------- output


def outreach_rows(plan: OutreachPlan) -> list[dict[str, Any]]:
    """One row per touch, for a mail merge or a sequence import (Outreach, Salesloft, HubSpot, Gainsight)."""
    rows = []
    for d in plan.drafts:
        for t in d.touches:
            rows.append(
                {
                    "account_id": d.account_id,
                    "account_name": d.account_name,
                    "risk_tier": d.risk_tier,
                    "play": d.play,
                    "touch": t.touch,
                    "channel": t.channel,
                    "send_on": t.send_on.isoformat(),
                    "to": d.to,
                    "subject": t.subject,
                    "body": t.body,
                    "internal_note": t.internal_note,
                    "source": d.source if t.touch == 1 else "rules",
                }
            )
    return rows


def outreach_csv(plan: OutreachPlan) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(CSV_COLUMNS))
    w.writeheader()
    w.writerows(outreach_rows(plan))
    return buf.getvalue()


def _quote(text: str) -> list[str]:
    return [f"> {line}" if line else ">" for line in text.split("\n")]


def draft_markdown(d: OutreachDraft) -> str:
    i = d.internal
    out = [f"## {d.account_name} ({d.account_id})", ""]
    out.append(f"**To:** {d.to}  ")
    when = str(i["when"])
    out.append(f"**Why now (internal):** {i['why']}. {when[:1].upper() + when[1:]}.")
    out.append("")
    for t in d.touches:
        label = "Call" if t.channel == "call" else f"Email {t.touch}"
        out.append(f"### {label}, {t.send_on:%a %b} {t.send_on.day}")
        out.append("")
        if t.channel == "email":
            out.append(f"**Subject:** {t.subject}")
            out.append("")
            out.extend(_quote(t.body))
        else:
            out.append("**What to say:**")
            out.append("")
            out.extend(_quote(t.body))
            out.append("")
            out.append(f"_{t.internal_note}_")
        out.append("")
    out.append("**Before you send (internal, don't share)**")
    out.append("")
    if i.get("attach"):
        out.append(f"- Attach: {i['attach']}")
    out.extend(f"- Keep out: {k}" for k in i["keep_out"])
    if i["questions"]:
        out.append("- Questions for the call: " + " ".join(i["questions"]))
    if i.get("done_when"):
        out.append(f"- Done when: {i['done_when']}")
    out.append(
        f"- Context: {i['arr']} ARR, {i['churn']} churn odds, {i['expected_loss']} expected loss. Owner: {i['owner']}."
    )
    src = f"_Email 1 source: {d.source}_" + (f" _({d.note})_" if d.note else "")
    out.extend(["", src, ""])
    return "\n".join(out)


def outreach_markdown(plan: OutreachPlan) -> str:
    s = plan.summary
    out = [f"# Renewal outreach: {s['accounts']} accounts, {s['touches']} touches", ""]
    out.append(
        f"Drafted {plan.as_of:%b} {plan.as_of.day}, {plan.as_of.year}. Nothing here has been sent: review each "
        "draft, fill in the name, and send from your own mail or sequence tool."
        + (f" {plan.note}." if plan.note else "")
    )
    out.append("")
    tiers = ", ".join(f"{v} {k}" for k, v in s["by_tier"].items())
    out.append(f"- **By tier:** {tiers or 'none'}")
    out.append(f"- **Calls to make:** {s['calls']}")
    if s["claude_rewrites"] or s["claude_kept_rules"]:
        out.append(
            f"- **Claude:** rewrote {s['claude_rewrites']} first emails; kept the rules draft for "
            f"{s['claude_kept_rules']} that failed a check"
        )
    if s.get("claude_note"):
        out.append(f"- **Claude:** {s['claude_note']}")
    if s["flagged"]:
        out.append(f"- **Check before sending:** {len(s['flagged'])} drafts were flagged (see each draft)")
    out.append("")
    out.append("| Account | Tier | Play | To | First email | Subject |")
    out.append("|---|---|---|---|---|---|")
    for d in plan.drafts:
        e = d.email
        out.append(
            f"| {d.account_name} | {d.risk_tier} | {d.play} | {d.to} | {e.send_on:%b} {e.send_on.day} | {e.subject} |"
        )
    out.append("")
    for d in plan.drafts:
        out.append(draft_markdown(d))
        problems = s["flagged"].get(d.account_id)
        if problems:
            out.append(f"**Flagged:** {'; '.join(problems)}\n")
    return "\n".join(out)


def outreach_json(plan: OutreachPlan) -> str:
    def enc(o: Any) -> Any:
        return o.isoformat() if isinstance(o, date) else str(o)

    data = {
        "as_of": plan.as_of.isoformat(),
        "summary": plan.summary,
        "drafts": [asdict(d) for d in plan.drafts],
    }
    return json.dumps(data, indent=2, default=enc)


def write_outreach(plan: OutreachPlan, out_dir: str | Path) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "markdown": out / "outreach.md",
        "csv": out / "outreach.csv",
        "json": out / "outreach.json",
    }
    paths["markdown"].write_text(outreach_markdown(plan))
    paths["csv"].write_text(outreach_csv(plan))
    paths["json"].write_text(outreach_json(plan))
    return paths


def headline(plan: OutreachPlan) -> str:
    s = plan.summary
    tiers = ", ".join(f"{v} {k}" for k, v in s["by_tier"].items())
    loss = sum(float(d.internal.get("expected_loss_usd", 0)) for d in plan.drafts)
    return (
        f"{s['accounts']} outreach sequences ({tiers}), {s['touches']} touches including {s['calls']} calls, "
        f"covering about {fmt_money(loss)} of expected loss."
    )


__all__ = [
    "OutreachConfig",
    "OutreachDraft",
    "OutreachError",
    "OutreachPlan",
    "Touch",
    "build_outreach",
    "customer_facts",
    "draft_account",
    "draft_markdown",
    "draft_problems",
    "headline",
    "internal_words",
    "load_outreach_config",
    "next_weekday",
    "outreach_csv",
    "outreach_json",
    "outreach_markdown",
    "outreach_rows",
    "pick_accounts",
    "rewrite_with_claude",
    "write_outreach",
]
