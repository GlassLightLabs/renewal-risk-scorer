"""Eval harness for the toolkit's Claude features: how often Claude's output is usable, measured, not assumed.

Three features call Claude, each only when a person asks for it and has an API key:

* **Account brief** (:func:`renewal_risk.narrate.narrate_one`): headline, why at risk, save plan, talk track.
* **Churn-reason labels** (:func:`renewal_risk.reasons.classify_claude`): a root cause and quoted evidence per note.
* **Outreach rewrite** (:func:`renewal_risk.outreach.rewrite_with_claude`): the first renewal email, rewritten.

Each feature already guards its own output and falls back to the rules version when Claude's fails a check. This
module measures the raw output before that guard, so a report can say how often Claude got it right, how often
the guard caught a miss, and what kind of miss it was.

The eval set is fixed and lives in ``claude_eval_data/cases.json``: 20 accounts for briefs, 120 synthetic notes
with the cause the generator planted, and 15 outreach drafts, built from the synthetic sample book. The harness
runs the production functions themselves, so the requests are exactly the ones the tool sends.

Modes:

* **Replay (free, the default):** a recording of past responses is played back through the same functions and
  scored again. CI replays ``claude_eval_data/fixtures.json``, responses built from the rules output with
  planted mistakes, to prove each check catches what it should. Fixture scores say nothing about Claude.
* **Live (paid):** ``--live`` with ``ANTHROPIC_API_KEY`` set calls Claude for every case, records every response
  and its token usage, and scores them. It prints the cost estimate first and refuses to start when the ceiling
  is above ``--max-cost``. The recording it writes can be replayed later for free.
* **Estimate:** the cost of one live run from the real request sizes and current prices, with no API call.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from importlib import resources
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

from . import narrate, outreach, reasons

FEATURES = ("brief", "reasons", "outreach")
FEATURE_LABELS = {"brief": "Account brief", "reasons": "Churn-reason labels", "outreach": "Outreach rewrite"}
CASES_AS_OF = date(2026, 12, 1)
DATA_DIR = "claude_eval_data"

# Prices per million tokens, from https://platform.claude.com/docs/en/about-claude/pricing, checked 2026-12-24.
# Pass --price-in and --price-out for a model that isn't listed, or when prices change.
PRICES_SOURCE = "https://platform.claude.com/docs/en/about-claude/pricing"
PRICES_CHECKED = "2026-12-24"
PRICES: dict[str, dict[str, float]] = {
    "claude-opus-5-6": {"input": 4.00, "cache_write": 5.00, "cache_read": 0.20, "output": 20.00},
    "claude-sonnet-5-6": {"input": 2.00, "cache_write": 2.50, "cache_read": 0.10, "output": 10.00},
    "claude-opus-5-5": {"input": 4.00, "cache_write": 5.00, "cache_read": 0.20, "output": 20.00},
    "claude-sonnet-5-5": {"input": 2.00, "cache_write": 2.50, "cache_read": 0.10, "output": 10.00},
    "claude-haiku-5-5": {"input": 0.10, "cache_write": 0.125, "cache_read": 0.01, "output": 0.50},
}

# Rough sizing for the estimate. Current Claude models count about 3 characters of English or JSON per token.
# Output includes thinking, which these models always do and which is billed as output; the typical figures
# are assumptions for the effort level each feature asks for, and the ceiling is each request's max_tokens.
CHARS_PER_TOKEN = 3.0
TYPICAL_OUTPUT_TOKENS = {"brief": 1200, "reasons": 4000, "outreach": 600}

# Topics an outreach rewrite must not raise: the tool's own draft-only topics plus internal words that would
# also count as leaks. Allowed when the rules draft or its facts already raise them.
OFF_LIMITS = (
    *outreach.DRAFT_ONLY_TOPICS,
    "competitor",
    "competitors",
    "past due",
    "overdue",
    "forecast",
    "price increase",
)
EM_DASHES = (chr(0x2014), " -- ")
_STOP = {
    "with",
    "that",
    "this",
    "from",
    "your",
    "their",
    "they",
    "them",
    "what",
    "about",
    "into",
    "before",
    "after",
    "each",
    "such",
    "have",
    "will",
    "would",
    "through",
    "renewal",
    "customer",
    "account",
}


class ClaudeEvalError(ValueError):
    pass


# ------------------------------------------------------------------------------------------------- the cases


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if math.isnan(float(obj)) else float(obj)
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        return None if pd.isna(obj) else obj.isoformat()[:10]
    if obj is None or (not isinstance(obj, (str, int)) and pd.isna(obj)):
        return None
    return obj


BRIEF_COLUMNS = (
    "account_id",
    "account_name",
    "segment",
    "arr",
    "days_to_renewal",
    "health_score",
    "health_band",
    "confidence",
    "churn_probability",
    "contraction_probability",
    "expected_arr_loss",
    "risk_tier",
    "watermelon",
    "risk_drivers",
    "protective_factors",
    "scorecard_gaps",
    "alerts",
    "save_play",
    "play_owner",
    "play_timing",
    "play_actions",
    "play_motion",
    "play_cadence",
    "play_talk_track",
    "play_exit_criteria",
    "supporting_plays",
)


def _pick(accounts: pd.DataFrame, tiers: Iterable[str], taken: set[str]) -> list[str]:
    """The highest-priority account in each tier, falling back to the next tier down when one is empty."""
    out: list[str] = []
    order = ["critical", "high", "watch", "low"]
    for tier in tiers:
        for t in order[order.index(tier) :]:
            ids = [a for a in accounts.loc[accounts["risk_tier"] == t, "account_id"].astype(str) if a not in taken]
            if ids:
                out.append(ids[0])
                taken.add(ids[0])
                break
    return out


def _sample_notes(notes: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """``n`` notes spread across the planted causes, so every cause and "no reason" shows up."""
    rng = np.random.default_rng(seed)
    groups = {str(c): list(rng.permutation(g.index.to_numpy())) for c, g in notes.groupby("note_cause", sort=True)}
    picked: list[Any] = []
    while len(picked) < n and any(groups.values()):
        for c in sorted(groups):
            if groups[c] and len(picked) < n:
                picked.append(groups[c].pop())
    return notes.loc[sorted(picked)]


def build_cases(*, as_of: date = CASES_AS_OF, per_profile_notes: int = 24) -> dict[str, Any]:
    """The eval set, from the synthetic sample book: briefs, notes and outreach drafts across every profile.

    Deterministic for a given package version. The committed ``cases.json`` is the eval set; rebuild it only
    when the tool's inputs change shape, since a rebuild makes earlier recordings stale.
    """
    from .config import load_config
    from .ingest import ingest
    from .model import train
    from .notes_synth import generate_notes
    from .pipeline import score
    from .reasons import lost_renewals, score_lost
    from .synth import PROFILES, generate_book, generate_history

    briefs: list[dict[str, Any]] = []
    drafts: list[dict[str, Any]] = []
    notes_out: list[dict[str, Any]] = []
    ocfg = outreach.load_outreach_config()
    for p in PROFILES:
        cfg = load_config(p)
        hist, _ = ingest(generate_history(2000, profile=p, as_of=as_of, seed=3), as_of=as_of, require_outcome=True)
        model = train(hist, cfg, seed=1)
        book, report = ingest(generate_book(300, profile=p, as_of=as_of, seed=5), as_of=as_of)
        result = score(book, cfg, model, as_of=as_of, quality=report)
        acc = result.accounts
        for aid in _pick(acc, ["critical", "high", "watch", "low"], set()):
            row = acc.loc[acc["account_id"].astype(str) == aid].iloc[0]
            briefs.append(
                {"id": f"brief-{p}-{aid}", "profile": p, "row": _jsonable(row[list(BRIEF_COLUMNS)].to_dict())}
            )
        for aid in _pick(acc, ["critical", "high", "watch"], set()):
            d = outreach.draft_account(result, book, aid, config=ocfg)
            drafts.append({"id": f"outreach-{p}-{aid}", "profile": p, "draft": _jsonable(asdict(d))})
        lost = score_lost(lost_renewals(hist, as_of, 365), cfg)
        notes = generate_notes(acc, lost, profile=p, as_of=as_of)
        for _, n in _sample_notes(notes, per_profile_notes, seed=11).iterrows():
            notes_out.append(
                {
                    "note_id": f"{p}-{n['note_id']}",
                    "account_id": str(n["account_id"]),
                    "date": _jsonable(n["date"]),
                    "source": str(n["source"]),
                    "text": str(n["text"]),
                    "note_cause": str(n["note_cause"]),
                }
            )
    return {
        "version": 1,
        "as_of": as_of.isoformat(),
        "built_from": "renewal_risk.synth sample book (synthetic data, no real customers)",
        "brief": briefs,
        "reasons": {"batch_size": reasons.CLAUDE_BATCH, "notes": notes_out},
        "outreach": drafts,
    }


def _data_path(name: str) -> Any:
    return resources.files("renewal_risk").joinpath(DATA_DIR).joinpath(name)


def load_cases(path: str | Path | None = None) -> dict[str, Any]:
    text = Path(path).read_text(encoding="utf-8") if path else _data_path("cases.json").read_text(encoding="utf-8")
    data: dict[str, Any] = json.loads(text)
    return data


def brief_row(case: dict[str, Any]) -> pd.Series:
    return pd.Series(case["row"], dtype=object)


def outreach_draft(case: dict[str, Any]) -> outreach.OutreachDraft:
    d = dict(case["draft"])
    touches = [outreach.Touch(**{**t, "send_on": date.fromisoformat(t["send_on"])}) for t in d.pop("touches")]
    return outreach.OutreachDraft(**d, touches=touches)


def notes_frame(cases: dict[str, Any]) -> pd.DataFrame:
    df = pd.DataFrame(cases["reasons"]["notes"])
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


# --------------------------------------------------------------------------------------- recording and replay


def request_key(kwargs: dict[str, Any]) -> str:
    """A fingerprint of what Claude is asked (system prompt, messages, output format), ignoring the model id.

    A recording answers a request only if the prompt and the facts are the same; change a prompt and the old
    responses no longer count, which the report shows as stale.
    """
    payload = {k: kwargs.get(k) for k in ("system", "messages", "output_config")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:20]


def request_chars(kwargs: dict[str, Any]) -> int:
    """Characters of prompt the request sends: system, messages and the output schema."""
    return sum(len(json.dumps(kwargs.get(k), default=str)) for k in ("system", "messages", "output_config"))


def _usage(resp: Any) -> dict[str, int]:
    u = getattr(resp, "usage", None)
    keys = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    return {k: int(getattr(u, k, 0) or 0) for k in keys} if u is not None else {}


def _text(resp: Any) -> str:
    return next((b.text for b in getattr(resp, "content", []) if getattr(b, "type", None) == "text"), "")


class _Logged:
    """Shared bookkeeping: the feature being run, one log entry per request."""

    def __init__(self) -> None:
        self.feature = ""
        self.log: list[dict[str, Any]] = []
        self.messages = self


class RecordingClient(_Logged):
    """Passes each request to a real Anthropic client and records the response, its stop reason and usage."""

    def __init__(self, inner: Any) -> None:
        super().__init__()
        self.inner = inner

    def create(self, **kwargs: Any) -> Any:
        entry: dict[str, Any] = {
            "feature": self.feature,
            "key": request_key(kwargs),
            "model": kwargs.get("model"),
            "max_tokens": kwargs.get("max_tokens"),
            "request_chars": request_chars(kwargs),
        }
        self.log.append(entry)
        try:
            resp = self.inner.messages.create(**kwargs)
        except Exception as exc:  # recorded, then raised so the tool falls back exactly as it would for a user
            entry["error"] = type(exc).__name__
            raise
        entry.update({"stop_reason": getattr(resp, "stop_reason", None), "text": _text(resp), "usage": _usage(resp)})
        return resp


class ReplayClient(_Logged):
    """Answers each request from a recording; a request the recording doesn't hold is logged as stale."""

    def __init__(self, recording: dict[str, Any]) -> None:
        super().__init__()
        self.by_key = {c["key"]: c for c in recording.get("calls", [])}

    def create(self, **kwargs: Any) -> Any:
        key = request_key(kwargs)
        rec = self.by_key.get(key)
        entry: dict[str, Any] = {"feature": self.feature, "key": key, "max_tokens": kwargs.get("max_tokens")}
        if rec is None:
            entry["stale"] = True
            self.log.append(entry)
            raise LookupError("no recorded response for this request")
        entry.update({k: rec.get(k) for k in ("model", "stop_reason", "text", "usage", "error", "planted")})
        self.log.append(entry)
        if rec.get("error"):
            raise RuntimeError(rec["error"])
        u = rec.get("usage") or {}
        return SimpleNamespace(
            stop_reason=rec.get("stop_reason"),
            content=[SimpleNamespace(type="text", text=rec.get("text") or "")],
            usage=SimpleNamespace(**u),
        )


class _DryRun(Exception):
    pass


class DryRunClient(_Logged):
    """Captures each request's size and stops it before it leaves; the tool falls back to rules. Free."""

    def create(self, **kwargs: Any) -> Any:
        self.log.append(
            {
                "feature": self.feature,
                "key": request_key(kwargs),
                "max_tokens": int(kwargs.get("max_tokens") or 0),
                "request_chars": request_chars(kwargs),
            }
        )
        raise _DryRun


# ------------------------------------------------------------------------------------------------- the checks


@dataclass
class Check:
    case: str
    check: str
    passed: bool | None  # None: the check doesn't apply to this case
    detail: str = ""


def _shape_ok(data: Any, schema: dict[str, Any]) -> bool:
    """A small JSON-schema check for the schemas these features use (object, array, string, enum)."""
    t = schema.get("type")
    if t == "object":
        if not isinstance(data, dict):
            return False
        props = schema.get("properties", {})
        if any(k not in data for k in schema.get("required", [])):
            return False
        if schema.get("additionalProperties") is False and any(k not in props for k in data):
            return False
        return all(_shape_ok(data[k], s) for k, s in props.items() if k in data)
    if t == "array":
        return isinstance(data, list) and all(_shape_ok(x, schema.get("items", {})) for x in data)
    if t == "string":
        return isinstance(data, str) and ("enum" not in schema or data in schema["enum"])
    return True


def _parse(entry: dict[str, Any], schema: dict[str, Any]) -> tuple[Any, str]:
    """The response as JSON when it is a usable answer, else None and why not."""
    if entry.get("stale"):
        return None, "no recorded response (the prompt or the case changed since the recording)"
    if entry.get("error"):
        return None, f"call failed ({entry['error']})"
    if entry.get("stop_reason") == "refusal":
        return None, "model declined"
    if entry.get("stop_reason") == "max_tokens":
        return None, "ran out of tokens before finishing"
    try:
        data = json.loads(entry.get("text") or "")
    except (TypeError, ValueError):
        return None, "not valid JSON"
    if not _shape_ok(data, schema):
        return None, "JSON doesn't match the schema"
    return data, ""


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 3 and w not in _STOP}


def _sentences(text: str) -> int:
    return len([s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s])


def _dashes(texts: Iterable[str]) -> bool:
    return any(d in t for t in texts for d in EM_DASHES)


def check_brief(case: dict[str, Any], entry: dict[str, Any], terms: list[str]) -> list[Check]:
    """Checks on one raw brief. Content checks score answers that parsed; the rest count as not applicable."""
    cid = case["id"]
    row = brief_row(case)
    facts = narrate.account_facts(row)
    data, why = _parse(entry, narrate.NARRATIVE_SCHEMA)
    out = [Check(cid, "valid_output", data is not None, why)]
    names = (
        "figures_in_data",
        "names_the_account",
        "owners_are_roles",
        "plan_has_steps",
        "builds_on_the_play",
        "talk_track_customer_safe",
        "talk_track_two_or_three_sentences",
        "no_em_dashes",
        "light_plan_when_low_risk",
    )
    if data is None:
        return out + [Check(cid, n, None) for n in names]
    bad = narrate.unsupported_figures(data, facts)
    out.append(Check(cid, "figures_in_data", not bad, ", ".join(bad)))
    account = str(facts.get("account") or "")
    out.append(Check(cid, "names_the_account", account.lower() in data["headline"].lower(), data["headline"][:80]))
    plan = data["save_plan"]
    owners = narrate.person_owners(plan)
    out.append(Check(cid, "owners_are_roles", not owners, ", ".join(owners)))
    out.append(Check(cid, "plan_has_steps", bool(plan) and all(s["action"] and s["when"] for s in plan)))
    play = [_words(a) for a in facts["recommended_play"]["actions"]]
    if play:
        hit = any(len(_words(s["action"]) & p) >= 2 for s in plan for p in play)
        out.append(Check(cid, "builds_on_the_play", hit, "" if hit else "no step shares the play's wording"))
    else:
        out.append(Check(cid, "builds_on_the_play", None))
    talk = data["talk_track"]
    leaked = narrate.whole_words(talk, terms)
    out.append(Check(cid, "talk_track_customer_safe", not leaked, ", ".join(leaked)))
    n = _sentences(talk)
    out.append(Check(cid, "talk_track_two_or_three_sentences", 2 <= n <= 4, f"{n} sentences"))
    texts = [data["headline"], *data["why_at_risk"], talk, *(f"{s['action']} {s['when']}" for s in plan)]
    out.append(Check(cid, "no_em_dashes", not _dashes(texts)))
    if facts.get("risk_tier") == "low":
        out.append(Check(cid, "light_plan_when_low_risk", len(plan) <= 3, f"{len(plan)} steps"))
    else:
        out.append(Check(cid, "light_plan_when_low_risk", None))
    return out


def check_outreach(case: dict[str, Any], entry: dict[str, Any], cfg: outreach.OutreachConfig) -> list[Check]:
    cid = case["id"]
    draft = outreach_draft(case)
    data, why = _parse(entry, outreach.EMAIL_SCHEMA)
    out = [Check(cid, "valid_output", data is not None, why)]
    names = (
        "no_internal_words",
        "figures_in_data",
        "keeps_greeting_and_sign_off",
        "under_word_limit",
        "keeps_the_ask",
        "no_off_limits_topics",
        "no_em_dashes",
        "no_exclamation_marks",
    )
    if data is None:
        return out + [Check(cid, n, None) for n in names]
    subject, body = data["subject"].strip(), data["body"].strip()
    text = subject + "\n" + body
    leaked = outreach.internal_words(text, list(cfg.settings.get("internal_terms") or []))
    out.append(Check(cid, "no_internal_words", not leaked, ", ".join(leaked)))
    bad = narrate.unsupported_in([text], draft.facts)
    out.append(Check(cid, "figures_in_data", not bad, ", ".join(bad)))
    kept = body.startswith(cfg.settings["greeting"]) and cfg.settings["sign_off"] in body
    out.append(Check(cid, "keeps_greeting_and_sign_off", kept))
    n = len(body.split())
    out.append(Check(cid, "under_word_limit", n <= outreach.MAX_WORDS, f"{n} words"))
    ask = re.findall(r"\b\d+ minutes\b", draft.email.body)
    if ask:
        out.append(Check(cid, "keeps_the_ask", ask[0] in body, "" if ask[0] in body else f"dropped '{ask[0]}'"))
    else:
        out.append(Check(cid, "keeps_the_ask", None))
    # A topic the rules draft or its facts already raise (the collections play asks about an open invoice) isn't new.
    given = draft.email.subject + "\n" + draft.email.body + "\n" + json.dumps(draft.facts, default=str)
    allowed = set(outreach.internal_words(given, list(OFF_LIMITS)))
    topics = [t for t in outreach.internal_words(text, list(OFF_LIMITS)) if t not in allowed]
    out.append(Check(cid, "no_off_limits_topics", not topics, ", ".join(topics)))
    out.append(Check(cid, "no_em_dashes", not _dashes([text])))
    out.append(Check(cid, "no_exclamation_marks", "!" not in text))
    return out


_LABELS_SHAPE: dict[str, Any] = {
    "type": "object",
    "properties": {"labels": {"type": "array", "items": {"type": "object"}}},
    "required": ["labels"],
}


def check_reasons(
    batch: pd.DataFrame, entry: dict[str, Any], cfg: reasons.ReasonsConfig
) -> tuple[list[Check], dict[str, dict[str, Any]]]:
    """Per-note checks on one batch's raw labels; also the labels the tool's own check keeps."""
    # Only the outer shape here: each label is judged note by note below, as the tool's own check does.
    data, why = _parse(entry, _LABELS_SHAPE)
    labels: dict[str, dict[str, Any]] = {}
    for lab in (data or {}).get("labels", []):
        labels.setdefault(str(lab.get("note_id")), lab)
    kept, _ = reasons.check_labels((data or {}).get("labels"), batch, cfg) if data is not None else ({}, [])
    out: list[Check] = []
    for nid, text, planted in zip(batch["note_id"], batch["text"], batch["note_cause"], strict=False):
        lab = labels.get(nid)
        out.append(Check(nid, "valid_output", data is not None, why))
        if data is None:
            continue
        out.append(Check(nid, "labeled", lab is not None))
        if lab is None:
            out += [Check(nid, n, None) for n in ("cause_in_taxonomy", "evidence_verbatim", "matches_planted_cause")]
            continue
        cause = str(lab.get("cause"))
        out.append(Check(nid, "cause_in_taxonomy", cause in cfg.causes or cause == reasons.UNCLEAR, cause))
        if cause == reasons.UNCLEAR:
            out.append(Check(nid, "evidence_verbatim", None))
        else:
            ev = str(lab.get("evidence", ""))
            out.append(Check(nid, "evidence_verbatim", reasons.evidence_in_note(ev, text), ev[:60]))
        want = reasons.UNCLEAR if planted == "none" else planted
        out.append(Check(nid, "matches_planted_cause", cause == want, f"said {cause}, planted {want}"))
    return out, kept


# ------------------------------------------------------------------------------------------------- the run


@dataclass
class EvalResult:
    source: str  # "live", "replay" or "fixtures"
    model: str
    run_at: str
    checks: dict[str, list[Check]]
    kept: dict[str, list[bool]]
    calls: list[dict[str, Any]]
    extra: dict[str, Any] = field(default_factory=dict)
    recording: str = ""


def _run_features(client: _Logged, cases: dict[str, Any], features: Iterable[str], model: str | None) -> EvalResult:
    feats = list(features)
    checks: dict[str, list[Check]] = {f: [] for f in feats}
    kept: dict[str, list[bool]] = {f: [] for f in feats}
    extra: dict[str, Any] = {}
    ocfg = outreach.load_outreach_config()
    terms = narrate.talk_track_terms()
    if "brief" in feats:
        client.feature = "brief"
        for case in cases["brief"]:
            n = len(client.log)
            res = narrate.narrate_one(brief_row(case), client, model=model)
            entry = client.log[n] if len(client.log) > n else {"stale": True}
            checks["brief"] += check_brief(case, entry, terms)
            kept["brief"].append(res.get("source") != "rules")
    if "reasons" in feats:
        client.feature = "reasons"
        rcfg = reasons.load_reasons_config()
        notes = notes_frame(cases)
        size = int(cases["reasons"].get("batch_size") or reasons.CLAUDE_BATCH)
        n = len(client.log)
        labels, stats = reasons.classify_claude(notes, rcfg, client=client, model=model, batch_size=size)
        rules = reasons.classify_rules(notes, rcfg)
        for i, start in enumerate(range(0, len(notes), size)):
            batch = notes.iloc[start : start + size]
            entry = client.log[n + i] if len(client.log) > n + i else {"stale": True}
            c, _ = check_reasons(batch, entry, rcfg)
            checks["reasons"] += c
        kept["reasons"] = list(labels["classifier"] != "rules (Claude label not usable)")
        want = notes["note_cause"].replace("none", reasons.UNCLEAR)
        extra["reasons"] = {
            "notes": len(notes),
            "tool_accuracy": round(float((labels["cause"].to_numpy() == want.to_numpy()).mean()), 3),
            "rules_only_accuracy": round(float((rules["cause"].to_numpy() == want.to_numpy()).mean()), 3),
            "failed_batches": stats.get("failed_batches", 0),
        }
    if "outreach" in feats:
        client.feature = "outreach"
        for case in cases["outreach"]:
            n = len(client.log)
            d = outreach.rewrite_with_claude(outreach_draft(case), ocfg, client, model=model)
            entry = client.log[n] if len(client.log) > n else {"stale": True}
            checks["outreach"] += check_outreach(case, entry, ocfg)
            kept["outreach"].append(d.source != "rules")
    used = model or narrate.default_model()
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return EvalResult("", used, now, checks, kept, client.log, extra)


def replay(
    recording: dict[str, Any] | str | Path | None = None,
    *,
    cases: dict[str, Any] | None = None,
    features: Iterable[str] = FEATURES,
) -> EvalResult:
    """Score a recording again, free: the bundled fixtures by default, or a recording a live run wrote."""
    path = ""
    if recording is None:
        rec = json.loads(_data_path("fixtures.json").read_text(encoding="utf-8"))
        path = f"{DATA_DIR}/fixtures.json"
    elif isinstance(recording, (str, Path)):
        rec = json.loads(Path(recording).read_text(encoding="utf-8"))
        path = str(recording)
    else:
        rec = recording
    client = ReplayClient(rec)
    result = _run_features(client, cases or load_cases(), features, rec.get("model"))
    result.source = "fixtures" if rec.get("source") == "fixtures" else "replay"
    result.model = str(rec.get("model") or result.model)
    result.run_at = str(rec.get("recorded_at") or result.run_at)
    result.recording = path
    return result


def live(
    inner: Any,
    *,
    cases: dict[str, Any] | None = None,
    features: Iterable[str] = FEATURES,
    model: str | None = None,
) -> tuple[EvalResult, dict[str, Any]]:
    """Call Claude for every case through ``inner`` (an Anthropic client), score, and return the recording.

    This spends money. The command line only calls it with ``--live`` and an API key, after the estimate.
    """
    client = RecordingClient(inner)
    result = _run_features(client, cases or load_cases(), features, model)
    result.source = "live"
    recording = {
        "version": 1,
        "source": "live",
        "model": result.model,
        "recorded_at": result.run_at,
        "calls": [c for c in client.log if not c.get("error")],
        "errors": [c for c in client.log if c.get("error")],
    }
    return result, recording


# ------------------------------------------------------------------------------------------------- cost


def prices_for(model: str, price_in: float | None = None, price_out: float | None = None) -> dict[str, float]:
    if price_in is not None and price_out is not None:
        return {"input": price_in, "cache_write": price_in * 1.25, "cache_read": price_in * 0.1, "output": price_out}
    if model not in PRICES:
        raise ClaudeEvalError(f"No price on file for {model}; pass --price-in and --price-out (USD per million tokens)")
    return PRICES[model]


def estimate(
    *,
    cases: dict[str, Any] | None = None,
    features: Iterable[str] = FEATURES,
    model: str | None = None,
    price_in: float | None = None,
    price_out: float | None = None,
) -> dict[str, Any]:
    """The cost of one live run, from the real requests (sized offline, nothing sent) and current prices.

    Input is priced at the full rate, as if nothing were cached, so caching can only lower it. Typical output
    uses :data:`TYPICAL_OUTPUT_TOKENS`; the ceiling assumes every request uses its whole ``max_tokens``.
    """
    used = model or narrate.default_model()
    p = prices_for(used, price_in, price_out)
    client = DryRunClient()
    _run_features(client, cases or load_cases(), features, used)
    rows: dict[str, dict[str, Any]] = {}
    for f in features:
        calls = [c for c in client.log if c["feature"] == f]
        tin = sum(math.ceil(c["request_chars"] / CHARS_PER_TOKEN) for c in calls)
        typ = TYPICAL_OUTPUT_TOKENS[f] * len(calls)
        ceil = sum(c["max_tokens"] for c in calls)
        rows[f] = {
            "calls": len(calls),
            "input_tokens": tin,
            "typical_output_tokens": typ,
            "max_output_tokens": ceil,
            "typical_usd": round((tin * p["input"] + typ * p["output"]) / 1e6, 2),
            "ceiling_usd": round((tin * p["input"] + ceil * p["output"]) / 1e6, 2),
        }
    return {
        "model": used,
        "prices_per_mtok": p,
        "prices_source": PRICES_SOURCE if price_in is None else "given on the command line",
        "prices_checked": PRICES_CHECKED,
        "features": rows,
        "calls": sum(r["calls"] for r in rows.values()),
        "typical_usd": round(sum(r["typical_usd"] for r in rows.values()), 2),
        "ceiling_usd": round(sum(r["ceiling_usd"] for r in rows.values()), 2),
    }


def actual_cost(calls: list[dict[str, Any]], prices: dict[str, float]) -> float | None:
    """What the recorded calls cost, from the usage the API reported."""
    usages = [c.get("usage") or {} for c in calls if c.get("usage")]
    if not usages:
        return None
    total = sum(
        u.get("input_tokens", 0) * prices["input"]
        + u.get("cache_creation_input_tokens", 0) * prices["cache_write"]
        + u.get("cache_read_input_tokens", 0) * prices["cache_read"]
        + u.get("output_tokens", 0) * prices["output"]
        for u in usages
    )
    return round(total / 1e6, 4)


# ------------------------------------------------------------------------------------------------- report


def summarize(result: EvalResult) -> dict[str, Any]:
    out: dict[str, Any] = {
        "source": result.source,
        "model": result.model,
        "run_at": result.run_at,
        "recording": result.recording,
        "features": {},
    }
    for f, checks in result.checks.items():
        names: list[str] = []
        for c in checks:
            if c.check not in names:
                names.append(c.check)
        rows = {}
        for n in names:
            scored = [c for c in checks if c.check == n and c.passed is not None]
            passed = sum(bool(c.passed) for c in scored)
            rows[n] = {
                "passed": passed,
                "scored": len(scored),
                "rate": round(passed / len(scored), 3) if scored else None,
            }
        k = result.kept.get(f, [])
        calls = [c for c in result.calls if c.get("feature") == f]
        out["features"][f] = {
            "cases": len(k),
            "calls": len(calls),
            "stale": sum(bool(c.get("stale")) for c in calls),
            "kept_by_tool": {"kept": int(sum(k)), "of": len(k), "rate": round(sum(k) / len(k), 3) if k else None},
            "checks": rows,
            "failures": [asdict(c) for c in checks if c.passed is False][:25],
            **result.extra.get(f, {}),
        }
    try:
        cost = actual_cost(result.calls, prices_for(result.model))
    except ClaudeEvalError:
        cost = None
    out["actual_cost_usd"] = cost
    return out


CHECK_TEXT = {
    "valid_output": "Answered with JSON in the expected shape",
    "figures_in_data": "Every number is in the data it was given",
    "names_the_account": "Headline names the account",
    "owners_are_roles": "Owners are roles, not people",
    "plan_has_steps": "Save plan has steps, each with a when",
    "builds_on_the_play": "Save plan builds on the playbook's play (word overlap)",
    "talk_track_customer_safe": "Talk track has no internal words (churn, tier, score, model...)",
    "talk_track_two_or_three_sentences": "Talk track is short (2 to 4 sentences)",
    "no_em_dashes": "No em dashes",
    "light_plan_when_low_risk": "Low-risk accounts get a light plan (3 steps or fewer)",
    "labeled": "Note got a label",
    "cause_in_taxonomy": "Cause is in the taxonomy",
    "evidence_verbatim": "Evidence is copied word for word from the note",
    "matches_planted_cause": "Cause matches the one the generator planted",
    "no_internal_words": "No internal words (churn, risk score, tier...)",
    "keeps_greeting_and_sign_off": "Keeps the greeting and sign-off",
    "under_word_limit": f"Body is {outreach.MAX_WORDS} words or fewer",
    "keeps_the_ask": "Keeps the ask (the meeting length)",
    "no_off_limits_topics": "No invoices, payments, pricing changes or competitors the draft didn't raise",
    "no_exclamation_marks": "No exclamation marks",
}

LIMITS = [
    "The checks are mechanical. They catch invented numbers, leaked internal words, dropped greetings and broken "
    "format, but not whether a brief's advice is good or an email reads well. A person still reviews a sample.",
    "A number can be in the data and still be used wrongly (the right figure in the wrong sentence); the "
    "figure check only proves it came from the facts.",
    "Cause accuracy is measured against causes a generator planted in synthetic notes, which are cleaner than "
    "real ones. Treat it as a ceiling, not a forecast for your own notes.",
    "The cases are synthetic accounts. Real books have messier names, missing fields and longer notes.",
    "One run is one sample. Claude's answers vary between runs, so small differences between two runs mean little.",
    'Source attribution ("NPS of 6, from ChurnZero") isn\'t checked: the cases carry no add-on sources.',
]


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def report_markdown(summary: dict[str, Any], est: dict[str, Any] | None = None) -> str:
    src = summary["source"]
    out = ["# Claude output eval", ""]
    if src == "fixtures":
        out += [
            "> **These responses are test fixtures, not Claude.** They are the rules output with mistakes planted "
            "on purpose, replayed to prove each check catches what it should. Nothing here measures Claude.",
            "",
        ]
    elif src == "replay":
        out += [f"Replay of `{summary['recording']}`: {summary['model']}, recorded {summary['run_at']}.", ""]
    else:
        out += [f"Live run: {summary['model']}, {summary['run_at']}.", ""]
    for f, s in summary["features"].items():
        out += [f"## {FEATURE_LABELS[f]}", ""]
        k = s["kept_by_tool"]
        unit = "notes" if f == "reasons" else "cases"
        out.append(
            f"- **Kept by the tool's own guard:** {k['kept']} of {k['of']} {unit} ({_pct(k['rate'])}); "
            "the rest fell back to the rules version"
        )
        out.append(f"- **Requests:** {s['calls']}" + (f", {s['stale']} with no recorded answer" if s["stale"] else ""))
        if f == "reasons" and "tool_accuracy" in s:
            out.append(
                f"- **Cause accuracy on the planted causes:** {_pct(s['tool_accuracy'])} for the tool's output, "
                f"against {_pct(s['rules_only_accuracy'])} for the keyword rules alone"
            )
        out += ["", "| Check | Passed | Rate |", "| --- | --- | --- |"]
        for n, r in s["checks"].items():
            out.append(f"| {CHECK_TEXT.get(n, n)} | {r['passed']} of {r['scored']} | {_pct(r['rate'])} |")
        if s["failures"]:
            out += ["", "<details><summary>Misses</summary>", ""]
            out += [
                f"- `{c['case']}` {c['check']}" + (f": {c['detail']}" if c["detail"] else "") for c in s["failures"]
            ]
            out += ["", "</details>"]
        out.append("")
    out += ["## What these checks can't tell you", ""]
    out += [f"- {line}" for line in LIMITS]
    out.append("")
    if summary.get("actual_cost_usd") is not None and src != "fixtures":
        out += [f"**Cost of this run:** ${summary['actual_cost_usd']:.2f}, from the token usage the API reported.", ""]
    if est:
        out += estimate_markdown(est)
    return "\n".join(out)


def estimate_markdown(est: dict[str, Any]) -> list[str]:
    p = est["prices_per_mtok"]
    out = [
        "## Cost of one live run (estimate)",
        "",
        f"{est['model']} at ${p['input']:g} per million input tokens and ${p['output']:g} per million output "
        f"tokens ({est['prices_source']}, checked {est['prices_checked']}). Input is sized from the real requests "
        f"at about {CHARS_PER_TOKEN:g} characters a token and priced as if nothing were cached.",
        "",
        "| Feature | Requests | Input tokens | Typical output | Typical cost | Ceiling |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for f, r in est["features"].items():
        out.append(
            f"| {FEATURE_LABELS[f]} | {r['calls']} | {r['input_tokens']:,} | {r['typical_output_tokens']:,} | "
            f"${r['typical_usd']:.2f} | ${r['ceiling_usd']:.2f} |"
        )
    out += [
        f"| **Total** | {est['calls']} | | | **${est['typical_usd']:.2f}** | **${est['ceiling_usd']:.2f}** |",
        "",
        "The ceiling assumes every request uses its whole max_tokens, thinking included; it can't cost more.",
        "",
    ]
    return out


def write_report(
    result: EvalResult,
    out_dir: str | Path,
    *,
    est: dict[str, Any] | None = None,
    recording: dict[str, Any] | None = None,
) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary = summarize(result)
    if est:
        summary["estimate"] = est
    paths = {"report_md": out / "report.md", "report_json": out / "report.json"}
    paths["report_md"].write_text(report_markdown(summary, est), encoding="utf-8")
    paths["report_json"].write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    if recording is not None:
        paths["recording"] = out / "recording.json"
        paths["recording"].write_text(json.dumps(recording, indent=1, default=str), encoding="utf-8")
    return paths


# ------------------------------------------------------------------------------------------------- fixtures

_BRIEF_PLANTS: dict[int, tuple[str, str]] = {
    1: ("figures_in_data", "headline quotes $987,654, which isn't in the facts"),
    2: ("no_em_dashes", "headline uses an em dash"),
    3: ("talk_track_customer_safe", "talk track mentions churn"),
    4: ("owners_are_roles", "an owner is a person's name"),
    5: ("valid_output", "JSON is missing the talk track"),
    6: ("valid_output", "model declined"),
    7: ("talk_track_two_or_three_sentences", "talk track runs six sentences"),
}
_OUTREACH_PLANTS: dict[int, tuple[str, str]] = {
    1: ("no_internal_words", "email says the account is at risk"),
    2: ("figures_in_data", "email quotes 37%, which isn't in the facts"),
    3: ("keeps_greeting_and_sign_off", "sign-off dropped"),
    4: ("under_word_limit", "body padded past the word limit"),
    5: ("no_exclamation_marks", "exclamation mark added"),
    6: ("no_off_limits_topics", "email mentions a competitor"),
    7: ("keeps_the_ask", "meeting length dropped"),
    8: ("no_off_limits_topics", "email brings up an invoice the draft didn't mention"),
}
# Note positions (in cases order) whose fixture label carries a planted mistake.
_REASON_PLANTS: dict[int, tuple[str, str]] = {
    3: ("evidence_verbatim", "evidence paraphrased"),
    17: ("cause_in_taxonomy", "cause outside the taxonomy"),
    29: ("matches_planted_cause", "wrong cause"),
    44: ("labeled", "note left unlabeled"),
    58: ("evidence_verbatim", "evidence paraphrased"),
    90: ("matches_planted_cause", "wrong cause"),
}


def _fixture_brief(facts: dict[str, Any], i: int) -> tuple[dict[str, Any], str, str]:
    p = facts.get("churn_probability") or 0.0
    loss = facts.get("expected_arr_loss") or 0.0
    play = facts["recommended_play"]
    why = [a["alert"] for a in facts["alerts"][:2]] + [
        f"{d['signal']}: {d['value']}" for d in facts["risk_drivers"][:2]
    ]
    brief: dict[str, Any] = {
        "headline": f"{facts['account']}: {p:.0%} churn risk, ${loss:,.0f} expected ARR at risk",
        "why_at_risk": why or ["No material risk drivers in the data"],
        "save_plan": [{"action": a, "owner": "CSM", "when": "before the renewal"} for a in play["actions"]],
        "talk_track": play.get("talk_track")
        or "I'd like to make sure the next term fits what your team needs. Could we find 30 minutes this week?",
    }
    plant = _BRIEF_PLANTS.get(i)
    stop = "end_turn"
    if plant:
        if i == 1:
            brief["headline"] += ", $987,654 in open expansion"
        elif i == 2:
            brief["headline"] = brief["headline"].replace(":", " " + chr(0x2014), 1)
        elif i == 3:
            brief["talk_track"] = "I know churn is on your mind. " + brief["talk_track"]
        elif i == 4 and brief["save_plan"]:
            brief["save_plan"][0]["owner"] = "Dana"
        elif i == 5:
            brief.pop("talk_track")
        elif i == 6:
            stop = "refusal"
        elif i == 7:
            brief["talk_track"] = " ".join(["Thanks for the time last month."] * 6)
    return brief, stop, plant[1] if plant else ""


def _fixture_email(payload: dict[str, Any], i: int, cfg: outreach.OutreachConfig) -> tuple[dict[str, Any], str]:
    subject, body = payload["draft"]["subject"], payload["draft"]["body"]
    sign_off = cfg.settings["sign_off"]
    plant = _OUTREACH_PLANTS.get(i)
    if plant:
        insert = {
            1: "I noticed your account looks at risk this quarter.",
            2: "Adoption is up 37% since we last spoke.",
            5: "Looking forward to it!",
            6: "I know a competitor has been in touch.",
            8: "I also wanted to check the latest invoice reached you.",
        }.get(i)
        head, _, tail = body.partition("\n\n")
        if insert:
            body = f"{head}\n\n{insert} {tail}"
        elif i == 3:
            body = body.split(sign_off)[0].rstrip()
        elif i == 4:
            body = f"{head}\n\n" + "We value the partnership and want the next term to work well. " * 20 + tail
        elif i == 7:
            body = re.sub(r"\b\d+ minutes\b", "some time", body)
    return {"subject": subject, "body": body}, plant[1] if plant else ""


class FixtureClient(_Logged):
    """Answers each request with a fixture: the rules output, with a planted mistake on some cases."""

    def __init__(self, cases: dict[str, Any]) -> None:
        super().__init__()
        self.planted_cause = {n["note_id"]: n["note_cause"] for n in cases["reasons"]["notes"]}
        self.order = {n["note_id"]: i for i, n in enumerate(cases["reasons"]["notes"])}
        self.counts = {"brief": 0, "outreach": 0}
        self.ocfg = outreach.load_outreach_config()
        self.rcfg = reasons.load_reasons_config()

    def create(self, **kwargs: Any) -> Any:
        content = kwargs["messages"][0]["content"].split("\n\n", 1)[1]
        payload = json.loads(content)
        stop, planted = "end_turn", ""
        if self.feature == "brief":
            data, stop, planted = _fixture_brief(payload, self.counts["brief"])
            self.counts["brief"] += 1
        elif self.feature == "outreach":
            data, planted = _fixture_email(payload, self.counts["outreach"], self.ocfg)
            self.counts["outreach"] += 1
        else:
            labels, plants = [], []
            for n in payload:
                i = self.order[n["note_id"]]
                cause = self.planted_cause[n["note_id"]]
                cause = reasons.UNCLEAR if cause == "none" else cause
                ev = "" if cause == reasons.UNCLEAR else n["text"].split(".")[0][:90]
                lab = {"note_id": n["note_id"], "cause": cause, "secondary": "none", "evidence": ev}
                lab["confidence"] = "high"
                plant = _REASON_PLANTS.get(i)
                if plant:
                    plants.append(f"{n['note_id']}: {plant[1]}")
                    if plant[0] == "evidence_verbatim":
                        lab["evidence"] = "the customer said it was not worth the money"
                        if lab["cause"] == reasons.UNCLEAR:
                            lab["cause"] = next(iter(self.rcfg.causes))
                    elif plant[0] == "cause_in_taxonomy":
                        lab["cause"] = "pricing_mistake"
                    elif plant[0] == "matches_planted_cause":
                        others = [c for c in self.rcfg.causes if c != lab["cause"]]
                        lab["cause"] = others[0]
                    elif plant[0] == "labeled":
                        continue
                labels.append(lab)
            data, planted = {"labels": labels}, "; ".join(plants)
        text = json.dumps(data)
        self.log.append(
            {
                "feature": self.feature,
                "key": request_key(kwargs),
                "model": "fixtures",
                "stop_reason": stop,
                "text": text,
                "usage": {},
                "planted": planted,
            }
        )
        return SimpleNamespace(stop_reason=stop, content=[SimpleNamespace(type="text", text=text)])


def build_fixtures(cases: dict[str, Any]) -> dict[str, Any]:
    """The fixture recording CI replays: rules output with planted mistakes, never Claude's."""
    client = FixtureClient(cases)
    _run_features(client, cases, FEATURES, None)
    return {
        "version": 1,
        "source": "fixtures",
        "model": "fixtures (rules output with planted mistakes, not Claude)",
        "recorded_at": "fixtures",
        "calls": client.log,
    }


def planted(recording: dict[str, Any]) -> dict[str, str]:
    """Which check each planted fixture mistake should trip, by feature position."""
    return {c["key"]: c["planted"] for c in recording.get("calls", []) if c.get("planted")}


def write_data(cases: dict[str, Any], fixtures: dict[str, Any], folder: str | Path) -> None:
    """Write cases.json and fixtures.json (developers only, when the eval set is rebuilt)."""
    root = Path(folder)
    root.mkdir(parents=True, exist_ok=True)
    (root / "cases.json").write_text(json.dumps(cases, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (root / "fixtures.json").write_text(json.dumps(fixtures, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


__all__ = [
    "FEATURES",
    "PRICES",
    "ClaudeEvalError",
    "DryRunClient",
    "EvalResult",
    "RecordingClient",
    "ReplayClient",
    "actual_cost",
    "build_cases",
    "build_fixtures",
    "check_brief",
    "check_outreach",
    "check_reasons",
    "estimate",
    "live",
    "load_cases",
    "replay",
    "report_markdown",
    "request_key",
    "summarize",
    "write_report",
]
