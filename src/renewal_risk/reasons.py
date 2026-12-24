"""Churn-reason analyzer: why customers leave, read from what they said, in dollars, with the fix for each cause.

The scorer says who is at risk and which signals point that way. This module answers the question a CS leader
gets asked every quarter: why do we lose customers? It reads the text a renewal team already has (cancellation
notes, call notes, support tickets, survey comments) and works the way a good churn review does:

1. **Label every note** with a root cause from a fixed taxonomy (``reasons_rules/default.yaml``), plus an
   optional secondary cause and the words in the note that support the label. Claude does this when asked
   (``classifier="claude"``); a keyword classifier does it otherwise, so the tool runs with no API key.
2. **Roll notes up to accounts.** A cancellation note counts more than a ticket and recent notes more than old
   ones. Price is treated as a symptom when a value cause shows up for the same account, because "budget" is
   usually the last link in the chain, not the root. The scorer's alerts corroborate a cause, and give one
   when the notes are silent.
3. **Put dollars on each cause** in two views: ARR lost on churned and contracted renewals over the lookback
   window, and expected ARR loss (from the scorer) on open renewals at risk. Each cause carries its group
   (controllable, uncontrollable, involuntary), the play to run on each account and the program-level fix.

Claude only ever labels notes. It never sees ARR, never names accounts and never computes a number: every
dollar comes from the scored data. A Claude label is kept only if its cause is in the taxonomy, its note is in
the batch and its evidence is copied word for word from that note; anything else falls back to the rules label
for that note, and the output says how many did.
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from datetime import date
from importlib import resources
from pathlib import Path
from typing import IO, Any

import numpy as np
import pandas as pd
import yaml

from .config import ScorecardConfig
from .ingest import parse_dates
from .narrate import default_model
from .pipeline import ScoreResult, fmt_money, score
from .playbook import Playbook, default_playbook
from .tables import read_table


class ReasonsError(ValueError):
    pass


GROUPS = ("controllable", "uncontrollable", "involuntary")
GROUP_LABELS = {
    "controllable": "Controllable",
    "uncontrollable": "Uncontrollable",
    "involuntary": "Involuntary",
    "unexplained": "No reason found",
}
UNCLEAR = "unclear"
NO_REASON = "no_reason"
NO_REASON_LABEL = "No reason found"
SOURCES = ("cancellation", "call", "survey", "email", "ticket", "other")
CONFIDENCE = ("high", "medium", "low")
LOST_OUTCOMES = ("churned", "contracted")


# --------------------------------------------------------------------------------------------- config


@dataclass(frozen=True)
class Cause:
    id: str
    label: str
    group: str
    owner: str
    definition: str
    patterns: tuple[re.Pattern[str], ...]
    signals: tuple[str, ...]
    alert_plays: tuple[str, ...]
    play: dict[str, Any]
    fix: str


@dataclass(frozen=True)
class ReasonsConfig:
    causes: dict[str, Cause]
    source_weights: dict[str, float]
    recency_half_life_days: float
    secondary_weight: float
    contributing_share: float
    symptoms: dict[str, tuple[str, ...]]
    expected_tiers: tuple[str, ...]
    raw: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)

    def label(self, cause: str) -> str:
        if cause in self.causes:
            return self.causes[cause].label
        return NO_REASON_LABEL if cause in (NO_REASON, UNCLEAR) else cause


def _read_yaml(text: str) -> dict[str, Any]:
    data = yaml.safe_load(text) or {}
    if not isinstance(data, dict):
        raise ReasonsError("Churn-reason rules: the file must be a YAML mapping")
    return data


def _merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    """Mappings merge key by key; anything else (numbers, lists) replaces the built-in value."""
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _num(raw: dict[str, Any], key: str, *, lo: float = 0.0, hi: float = math.inf) -> float:
    try:
        v = float(raw[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise ReasonsError(f"Churn-reason rules: {key} must be a number") from exc
    if not lo <= v <= hi:
        raise ReasonsError(f"Churn-reason rules: {key} must be between {lo:g} and {hi:g}, got {v:g}")
    return v


def _cause(cid: str, raw: Any) -> Cause:
    where = f"causes.{cid}"
    if not isinstance(raw, dict):
        raise ReasonsError(f"Churn-reason rules: {where} must be a mapping")
    need = ["label", "group", "owner", "definition", "patterns", "play", "fix"]
    missing = [k for k in need if not raw.get(k)]
    if missing:
        raise ReasonsError(f"Churn-reason rules: {where} is missing {', '.join(missing)}")
    if raw["group"] not in GROUPS:
        raise ReasonsError(f"Churn-reason rules: {where}.group must be one of {', '.join(GROUPS)}")
    pats = raw["patterns"]
    if not isinstance(pats, list) or not pats:
        raise ReasonsError(f"Churn-reason rules: {where}.patterns must be a list of regular expressions")
    compiled = []
    for p in pats:
        try:
            compiled.append(re.compile(str(p), re.IGNORECASE))
        except re.error as exc:
            raise ReasonsError(f"Churn-reason rules: {where} has a bad pattern {p!r}: {exc}") from exc
    play = raw["play"]
    if not isinstance(play, dict) or not play.get("name") or not play.get("owner") or not play.get("steps"):
        raise ReasonsError(f"Churn-reason rules: {where}.play needs name, owner and steps")
    return Cause(
        id=cid,
        label=str(raw["label"]),
        group=str(raw["group"]),
        owner=str(raw["owner"]),
        definition=" ".join(str(raw["definition"]).split()),
        patterns=tuple(compiled),
        signals=tuple(str(s) for s in raw.get("signals") or []),
        alert_plays=tuple(str(s) for s in raw.get("alert_plays") or []),
        play={"name": str(play["name"]), "owner": str(play["owner"]), "steps": [str(s) for s in play["steps"]]},
        fix=" ".join(str(raw["fix"]).split()),
    )


def parse_reasons_config(data: dict[str, Any]) -> ReasonsConfig:
    raw_causes = data.get("causes") or {}
    if not isinstance(raw_causes, dict) or not raw_causes:
        raise ReasonsError("Churn-reason rules: causes must map cause ids to their settings")
    causes = {}
    for cid, raw in raw_causes.items():
        if raw is None:  # a custom file can drop a built-in cause with `cause_id: null`
            continue
        if not re.fullmatch(r"[a-z][a-z0-9_]*", str(cid)) or cid in (UNCLEAR, NO_REASON):
            raise ReasonsError(f"Churn-reason rules: {cid!r} is not a usable cause id (lowercase, digits, _)")
        causes[str(cid)] = _cause(str(cid), raw)
    weights_raw = data.get("source_weights") or {}
    if not isinstance(weights_raw, dict):
        raise ReasonsError("Churn-reason rules: source_weights must map note sources to weights")
    weights = {str(k): _num(weights_raw, k, hi=100) for k in weights_raw}
    weights.setdefault("other", 1.0)
    symptoms: dict[str, tuple[str, ...]] = {}
    for k, v in (data.get("symptoms") or {}).items():
        roots = tuple(str(x) for x in (v or []))
        bad = [x for x in (k, *roots) if x not in causes]
        if bad:
            raise ReasonsError(f"Churn-reason rules: symptoms names unknown cause(s) {', '.join(bad)}")
        symptoms[str(k)] = roots
    return ReasonsConfig(
        causes=causes,
        source_weights=weights,
        recency_half_life_days=_num(data, "recency_half_life_days", lo=1),
        secondary_weight=_num(data, "secondary_weight", hi=1),
        contributing_share=_num(data, "contributing_share", hi=1),
        symptoms=symptoms,
        expected_tiers=tuple(str(t) for t in data.get("expected_tiers") or ("critical", "high")),
        raw=data,
    )


def load_reasons_config(path: str | Path | None = None, *, settings: dict[str, Any] | None = None) -> ReasonsConfig:
    """The built-in churn-reason taxonomy, then ``settings`` (a settings file's section), then ``path``'s keys."""
    data = _read_yaml(resources.files("renewal_risk").joinpath("reasons_rules/default.yaml").read_text())
    if settings:
        data = _merge(data, settings)
    if path is not None:
        p = Path(path)
        if not p.is_file():
            raise ReasonsError(f"Churn-reason rules file not found: {p}")
        data = _merge(data, _read_yaml(p.read_text()))
    return parse_reasons_config(data)


# ---------------------------------------------------------------------------------------------- notes

_NOTE_ALIASES = {
    "account_id": ("account_id", "account id", "accountid", "account", "customer_id", "customer id", "org_id"),
    "text": ("text", "note", "notes", "body", "comment", "comments", "description", "message", "content", "reason"),
    "note_id": ("note_id", "note id", "id", "ticket_id", "ticket id", "activity_id"),
    "date": ("date", "created", "created_at", "created date", "timestamp", "activity_date", "submitted_at"),
    "source": ("source", "type", "channel", "note_type", "activity_type", "kind"),
}
_SOURCE_SYNONYMS = {
    "cancellation": ("cancellation", "cancel", "churn", "exit", "exit interview", "loss", "closed lost", "non-renewal"),
    "call": ("call", "meeting", "qbr", "call note", "call notes", "gong", "chorus", "csm note", "note"),
    "survey": ("survey", "nps", "csat", "review", "feedback"),
    "email": ("email", "e-mail", "mail"),
    "ticket": ("ticket", "support", "case", "zendesk", "jira", "incident"),
}


def _known_note_header(text: str) -> bool:
    norm = re.sub(r"\s+", " ", str(text).strip().lower())
    return any(norm in aliases for aliases in _NOTE_ALIASES.values())


def read_notes(source: str | Path | IO[Any]) -> pd.DataFrame:
    """A notes CSV as it is, every value as text; :func:`load_notes` gives it the canonical columns."""
    return read_table(source, known=_known_note_header, dtype=str)


def load_notes(notes: pd.DataFrame | str | Path) -> pd.DataFrame:
    """Notes with canonical columns: note_id, account_id, date, source, text. Headers are matched loosely."""
    df = read_notes(notes) if isinstance(notes, (str, Path)) else notes.copy()
    cols = {c: re.sub(r"\s+", " ", str(c).strip().lower()) for c in df.columns}
    rename: dict[str, str] = {}
    for canon, aliases in _NOTE_ALIASES.items():
        for orig, norm in cols.items():
            if norm in aliases and canon not in rename.values() and orig not in rename:
                rename[orig] = canon
                break
    df = df.rename(columns=rename)
    missing = [c for c in ("account_id", "text") if c not in df.columns]
    if missing:
        raise ReasonsError(f"Notes need {' and '.join(missing)} columns (found: {', '.join(map(str, cols))})")
    df["account_id"] = df["account_id"].astype(str).str.strip()
    df["text"] = df["text"].fillna("").astype(str).str.strip()
    df = df[df["text"] != ""].copy()
    if "note_id" not in df.columns or df["note_id"].isna().any() or df["note_id"].duplicated().any():
        df["note_id"] = [f"N-{i:05d}" for i in range(1, len(df) + 1)]
    df["note_id"] = df["note_id"].astype(str)
    df["date"] = parse_dates(df["date"]) if "date" in df.columns else pd.NaT
    raw_src = df["source"].fillna("").astype(str).str.strip().str.lower() if "source" in df.columns else ""
    df["source"] = [_source(s) for s in (raw_src if isinstance(raw_src, pd.Series) else [""] * len(df))]
    front = ["note_id", "account_id", "date", "source", "text"]
    return df[front + [c for c in df.columns if c not in front]].reset_index(drop=True)


def _source(s: str) -> str:
    for canon, words in _SOURCE_SYNONYMS.items():
        if s in words or any(w in s for w in words if len(w) > 4):
            return canon
    return "other"


# -------------------------------------------------------------------------------------- rules classifier

_NEGATION = re.compile(r"\b(no|not|never|without|zero|none|nothing)\b(\W+\w+){0,2}\W*$", re.IGNORECASE)
_SENTENCE = re.compile(r"[^.!?]+[.!?]?")


def _sentence_at(text: str, pos: int) -> str:
    for m in _SENTENCE.finditer(text):
        if m.start() <= pos < m.end():
            return m.group(0).strip()
    return text.strip()


def _rule_hits(text: str, cause: Cause) -> list[re.Match[str]]:
    hits = []
    for p in cause.patterns:
        for m in p.finditer(text):
            before = re.split(r"[.!?;:]", text[max(0, m.start() - 30) : m.start()])[-1]  # same clause only
            if _NEGATION.search(before):  # "no outages", "not a budget issue"
                continue
            hits.append(m)
    return hits


def rules_label(text: str, cfg: ReasonsConfig) -> dict[str, Any]:
    """The keyword label for one note: the cause with the most pattern hits, then the next one."""
    scored = []
    for i, (cid, cause) in enumerate(cfg.causes.items()):
        hits = _rule_hits(text, cause)
        if hits:
            scored.append((len(hits), -i, cid, hits[0]))
    if not scored:
        return {"cause": UNCLEAR, "secondary": None, "evidence": "", "confidence": "low"}
    scored.sort(reverse=True)
    n, _, cid, m = scored[0]
    secondary = scored[1][2] if len(scored) > 1 else None
    # Price named next to a value cause in the same note is the symptom, not the root.
    if secondary and cid in cfg.symptoms and secondary in cfg.symptoms[cid]:
        cid, secondary, m = secondary, cid, scored[1][3]
    return {
        "cause": cid,
        "secondary": secondary,
        "evidence": _sentence_at(text, m.start()),
        "confidence": "medium" if n > 1 else "low",
    }


def classify_rules(notes: pd.DataFrame, cfg: ReasonsConfig) -> pd.DataFrame:
    rows = [
        {"note_id": nid, **rules_label(t, cfg), "classifier": "rules"}
        for nid, t in zip(notes["note_id"], notes["text"], strict=False)
    ]
    return pd.DataFrame(rows, columns=["note_id", "cause", "secondary", "evidence", "confidence", "classifier"])


# ------------------------------------------------------------------------------------- Claude classifier

CLAUDE_BATCH = 40

SYSTEM_PROMPT = """You are a customer success operations analyst running a churn review for a B2B technology company.
You read customer notes (cancellation notes, call notes, support tickets, survey comments, emails) and label
the root cause of churn or churn risk each note gives, using only the taxonomy below.

Taxonomy (cause id: label. definition):
{taxonomy}

Rules:
- Label every note in the input exactly once, by its note_id.
- cause is the root cause the note gives. Use "unclear" when the note gives no reason for leaving, cutting back
  or being at risk (a password reset, a routine check-in, a happy customer).
- Find the root, not the last link in the chain. When a note says price or budget but also says the customer
  wasn't using the product or getting value from it, the value cause is the root and price is the secondary.
  The same goes for any cause that only describes how the loss happened.
- secondary is a second cause the same note gives, or "none".
- evidence is the shortest exact span of the note's own words that supports the cause: copy it character for
  character, do not paraphrase, fix or shorten words inside it. Leave it empty only for "unclear".
- confidence is high when the note states the cause outright, medium when it strongly implies it, low when
  you are reading between the lines.
- Use only the note's text. Do not guess from account names or ids, and do not add facts."""


def _taxonomy_text(cfg: ReasonsConfig) -> str:
    return "\n".join(f"- {c.id}: {c.label}. {c.definition}" for c in cfg.causes.values())


def label_schema(cfg: ReasonsConfig) -> dict[str, Any]:
    causes = [*cfg.causes, UNCLEAR]
    return {
        "type": "object",
        "properties": {
            "labels": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "note_id": {"type": "string"},
                        "cause": {"type": "string", "enum": causes},
                        "secondary": {"type": "string", "enum": [*cfg.causes, "none"]},
                        "evidence": {"type": "string"},
                        "confidence": {"type": "string", "enum": list(CONFIDENCE)},
                    },
                    "required": ["note_id", "cause", "secondary", "evidence", "confidence"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["labels"],
        "additionalProperties": False,
    }


def _norm(s: str) -> str:
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip().lower()


def evidence_in_note(evidence: str, text: str) -> bool:
    """Whether the quoted evidence is copied from the note (case, spacing and curly quotes aside)."""
    ev = _norm(evidence).strip(" .,;:!?\"'")
    return len(ev) >= 4 and ev in _norm(text)


def check_labels(labels: Any, batch: pd.DataFrame, cfg: ReasonsConfig) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Keep Claude's labels that pass every check; return them by note_id, and why the others were dropped."""
    texts = dict(zip(batch["note_id"], batch["text"], strict=False))
    kept: dict[str, dict[str, Any]] = {}
    problems: list[str] = []
    for lab in labels if isinstance(labels, list) else []:
        nid = str(lab.get("note_id", "")) if isinstance(lab, dict) else ""
        if nid not in texts:
            problems.append("label for a note that wasn't sent")
            continue
        if nid in kept:
            problems.append("second label for the same note")
            continue
        cause = str(lab.get("cause", ""))
        if cause not in cfg.causes and cause != UNCLEAR:
            problems.append(f"cause outside the taxonomy ({cause or 'blank'})")
            continue
        evidence = str(lab.get("evidence", "")).strip()
        if cause != UNCLEAR and not evidence_in_note(evidence, texts[nid]):
            problems.append("evidence not found in the note")
            continue
        sec = lab.get("secondary")
        sec = str(sec) if sec in cfg.causes and sec != cause and cause != UNCLEAR else None
        conf = str(lab.get("confidence", "medium"))
        kept[nid] = {
            "cause": cause,
            "secondary": sec,
            "evidence": evidence if cause != UNCLEAR else "",
            "confidence": conf if conf in CONFIDENCE else "medium",
        }
    return kept, problems


def _client() -> Any | None:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    try:
        import anthropic
    except ImportError:
        return None
    return anthropic.Anthropic()


def claude_available() -> bool:
    return _client() is not None


def estimate_calls(n_notes: int, batch_size: int = CLAUDE_BATCH) -> int:
    return math.ceil(n_notes / batch_size) if n_notes else 0


def classify_claude(
    notes: pd.DataFrame,
    cfg: ReasonsConfig,
    *,
    client: Any | None = None,
    model: str | None = None,
    batch_size: int = CLAUDE_BATCH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Claude's labels, checked note by note; any note without a valid Claude label gets the rules label."""
    model = model or default_model()
    client = client if client is not None else _client()
    rules = classify_rules(notes, cfg).set_index("note_id")
    stats: dict[str, Any] = {"model": model, "batches": 0, "failed_batches": 0, "accepted": 0, "problems": {}}
    if client is None:
        stats["note"] = "no ANTHROPIC_API_KEY (or the anthropic package) found; every note used the rules label"
        out = rules.reset_index()
        return out, stats
    system = [
        {
            "type": "text",
            "text": SYSTEM_PROMPT.format(taxonomy=_taxonomy_text(cfg)),
            "cache_control": {"type": "ephemeral"},
        }
    ]
    schema = label_schema(cfg)
    labels: dict[str, dict[str, Any]] = {}
    for start in range(0, len(notes), batch_size):
        batch = notes.iloc[start : start + batch_size]
        stats["batches"] += 1
        payload = [
            {"note_id": n, "source": s, "text": t}
            for n, s, t in zip(batch["note_id"], batch["source"], batch["text"], strict=False)
        ]
        try:
            response = client.messages.create(
                model=model,
                max_tokens=16000,
                system=system,
                messages=[{"role": "user", "content": "Label these notes.\n\n" + json.dumps(payload)}],
                output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}},
            )
            if getattr(response, "stop_reason", None) == "refusal":
                raise RuntimeError("model declined")
            text = next(b.text for b in response.content if getattr(b, "type", None) == "text")
            kept, problems = check_labels(json.loads(text).get("labels"), batch, cfg)
        except Exception as exc:  # network, auth, refusal, bad JSON: the rules labels stand for this batch
            stats["failed_batches"] += 1
            key = (
                f"batch failed ({type(exc).__name__}: {exc})"
                if str(exc) == "model declined"
                else f"batch failed ({type(exc).__name__})"
            )
            stats["problems"][key] = stats["problems"].get(key, 0) + len(batch)
            continue
        missing = len(batch) - len(kept)
        for p in problems:
            stats["problems"][p] = stats["problems"].get(p, 0) + 1
        if missing > len(problems):
            stats["problems"]["note left unlabeled"] = (
                stats["problems"].get("note left unlabeled", 0) + missing - len(problems)
            )
        labels.update(kept)
    rows = []
    for nid in notes["note_id"]:
        if nid in labels:
            rows.append({"note_id": nid, **labels[nid], "classifier": model})
        else:
            rows.append({"note_id": nid, **rules.loc[nid].to_dict(), "classifier": "rules (Claude label not usable)"})
    out = pd.DataFrame(rows, columns=["note_id", "cause", "secondary", "evidence", "confidence", "classifier"])
    stats["accepted"] = len(labels)
    agree = (
        (out.set_index("note_id")["cause"] == rules["cause"]).reindex(list(labels)).mean() if labels else float("nan")
    )
    stats["agreement_with_rules"] = None if np.isnan(agree) else round(float(agree), 3)
    return out, stats


def classify(
    notes: pd.DataFrame,
    cfg: ReasonsConfig,
    *,
    classifier: str = "rules",
    client: Any | None = None,
    model: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Label every note. ``classifier`` is "rules" (default, free, offline) or "claude"."""
    if classifier == "rules":
        return classify_rules(notes, cfg), {"method": "rules"}
    if classifier == "claude":
        labels, stats = classify_claude(notes, cfg, client=client, model=model)
        return labels, {"method": "claude", **stats}
    raise ReasonsError(f"Unknown classifier {classifier!r}: use rules or claude")


# --------------------------------------------------------------------------------------- account roll-up


def _recency(dates: pd.Series, half_life: float) -> np.ndarray:
    d = pd.to_datetime(dates, errors="coerce")
    if d.isna().all():
        return np.ones(len(d))
    latest = d.max()
    age = (latest - d).dt.days.fillna(0).to_numpy(dtype=float)
    return np.power(0.5, age / half_life)


def account_causes(notes: pd.DataFrame, alert_ids: list[str], cfg: ReasonsConfig) -> dict[str, Any]:
    """The primary and contributing causes for one account from its labeled notes and its scorer alerts."""
    scores: dict[str, float] = {}
    n_notes: dict[str, int] = {}
    best_note: dict[str, tuple[float, str, str]] = {}
    if len(notes):
        w = np.array([cfg.source_weights.get(s, cfg.source_weights["other"]) for s in notes["source"]])
        w = w * _recency(notes["date"], cfg.recency_half_life_days)
        for wi, (_, r) in zip(w, notes.iterrows(), strict=False):
            c = r["cause"]
            if c in cfg.causes:
                scores[c] = scores.get(c, 0.0) + wi
                n_notes[c] = n_notes.get(c, 0) + 1
                if wi > best_note.get(c, (-1.0, "", ""))[0] and r.get("evidence"):
                    best_note[c] = (wi, str(r["evidence"]), str(r["note_id"]))
            s = r.get("secondary")
            if isinstance(s, str) and s in cfg.causes:
                scores[s] = scores.get(s, 0.0) + wi * cfg.secondary_weight
    signal_causes = [c.id for a in alert_ids for c in cfg.causes.values() if a in c.signals]
    signal_causes = list(dict.fromkeys(signal_causes))
    symptom_note = ""
    if scores:
        order = list(cfg.causes)
        ranked = sorted(scores, key=lambda c: (-scores[c], order.index(c)))
        primary = ranked[0]
        if primary in cfg.symptoms:
            roots = [c for c in ranked[1:] if c in cfg.symptoms[primary]]
            if roots:
                symptom_note = f"{cfg.label(primary)} treated as a symptom of {cfg.label(roots[0]).lower()}"
                primary = roots[0]
        basis = "notes and signals" if primary in signal_causes else "notes"
        top = scores[ranked[0]]
        contributing = [c for c in ranked if c != primary and scores[c] >= cfg.contributing_share * top]
    elif signal_causes:
        primary, basis, contributing = signal_causes[0], "signals only", signal_causes[1:3]
    else:
        primary, basis, contributing = NO_REASON, "none", []
    if basis == "signals only":
        confidence = "low"
    elif basis == "notes and signals" or n_notes.get(primary, 0) >= 2:
        confidence = "high"
    else:
        confidence = "medium" if primary != NO_REASON else ""
    ev = best_note.get(primary, (0.0, "", ""))
    return {
        "primary_cause": primary,
        "contributing_causes": contributing,
        "basis": basis,
        "confidence": confidence,
        "evidence": ev[1],
        "evidence_note": ev[2],
        "symptom_note": symptom_note,
        "corroborating_alerts": [a for a in alert_ids if primary in cfg.causes and a in cfg.causes[primary].signals],
        "notes": int(len(notes)),
    }


def _play(cause: str, alert_ids: list[str], cfg: ReasonsConfig, playbook: Playbook) -> dict[str, Any]:
    if cause not in cfg.causes:
        return {"name": "", "owner": "", "steps": []}
    c = cfg.causes[cause]
    for a in c.alert_plays:
        if a in alert_ids and a in playbook.alerts:
            p = playbook.alerts[a]
            return {"name": p["name"], "owner": p["owner"], "steps": list(p["actions"]), "from": f"playbook ({a})"}
    return {**c.play, "from": "churn-reason rules"}


# ------------------------------------------------------------------------------------------- analysis


@dataclass
class ReasonsReport:
    accounts: pd.DataFrame  # one row per account in either view
    notes: pd.DataFrame  # every note with its label
    summary: dict[str, Any]
    config: ReasonsConfig


def lost_renewals(history: pd.DataFrame, as_of: date | None, lookback_days: int = 365) -> pd.DataFrame:
    """Churned and contracted renewals that renewed (or didn't) in the lookback window, with ARR lost."""
    if "outcome" not in history.columns:
        raise ReasonsError("Past renewals need an outcome column (renewed, contracted or churned)")
    h = history[history["outcome"].isin(LOST_OUTCOMES)].copy()
    if as_of is not None and "renewal_date" in h.columns:
        rd = pd.to_datetime(h["renewal_date"], errors="coerce")
        end = pd.Timestamp(as_of)
        h = h[(rd <= end) & (rd > end - pd.Timedelta(days=lookback_days))]
    arr = pd.to_numeric(h["arr"], errors="coerce").fillna(0.0)
    if "renewed_arr" in h.columns:
        renewed = pd.to_numeric(h["renewed_arr"], errors="coerce")
        lost = np.where(h["outcome"] == "churned", arr, (arr - renewed).clip(lower=0))
        lost = np.where(np.isnan(lost), np.where(h["outcome"] == "churned", arr, 0.0), lost)
    else:
        lost = np.where(h["outcome"] == "churned", arr, 0.0)
    h["arr_lost"] = lost
    return h.reset_index(drop=True)


def score_lost(
    lost: pd.DataFrame, config: ScorecardConfig, *, as_of: date | None = None, playbook: Playbook | None = None
) -> pd.DataFrame:
    """Score lost renewals with the scorecard alone, so each gets the tier and alerts it showed at its snapshot.

    The model is left out on purpose: it was trained on these outcomes, so its tier would say every loss was
    expected. The scorecard is fixed rules, which is the fair test of "did we see this coming?".
    """
    if not len(lost):
        return lost.assign(risk_tier=pd.Series(dtype=object), alerts=pd.Series(dtype=object))
    res = score(lost, config, None, as_of=as_of, playbook=playbook)
    keep = [c for c in ("outcome", "arr_lost", "renewed_arr") if c in lost.columns]
    # An account can have more than one lost renewal in the window, so the renewal date is part of the key.
    key = ["account_id", "renewal_date"] if "renewal_date" in lost.columns else ["account_id"]
    extra = lost[[*key, *keep]].drop_duplicates(key)
    return res.accounts.drop(columns=[c for c in keep if c in res.accounts.columns]).merge(extra, on=key, how="left")


def _view_rows(
    frame: pd.DataFrame,
    notes: pd.DataFrame,
    cfg: ReasonsConfig,
    playbook: Playbook,
    *,
    view: str,
    dollars: str,
) -> list[dict[str, Any]]:
    by_acct = {k: g for k, g in notes.groupby("account_id")} if len(notes) else {}
    rows = []
    for _, r in frame.iterrows():
        acct = str(r["account_id"])
        alerts = [str(a["id"]) for a in (r.get("alerts") or [])]
        res = account_causes(by_acct.get(acct, notes.iloc[0:0]), alerts, cfg)
        play = _play(res["primary_cause"], alerts, cfg, playbook)
        prim = res["primary_cause"]
        row = {
            "view": view,
            "account_id": acct,
            "account_name": r.get("account_name") or acct,
            "arr": float(r.get("arr") or 0.0),
            "dollars": float(r.get(dollars) or 0.0),
            "risk_tier": r.get("risk_tier"),
            "primary_cause": prim,
            "primary_label": cfg.label(prim),
            "group": cfg.causes[prim].group if prim in cfg.causes else "unexplained",
            "contributing": ", ".join(cfg.label(c) for c in res["contributing_causes"]),
            "contributing_causes": res["contributing_causes"],
            "basis": res["basis"],
            "confidence": res["confidence"],
            "evidence": res["evidence"],
            "symptom_note": res["symptom_note"],
            "corroborating_alerts": res["corroborating_alerts"],
            "notes": res["notes"],
            "play": play["name"],
            "play_owner": play["owner"],
            "play_steps": play["steps"],
        }
        if view == "lost":
            row["outcome"] = r.get("outcome")
            row["renewal_date"] = r.get("renewal_date")
            row["expected"] = r.get("risk_tier") in cfg.expected_tiers
            row["lead_days"] = r.get("days_to_renewal")
        else:
            row["days_to_renewal"] = r.get("days_to_renewal")
            row["scorer_play"] = r.get("save_play")
        rows.append(row)
    return rows


def _by_cause(acc: pd.DataFrame, notes: pd.DataFrame, cfg: ReasonsConfig) -> dict[str, Any]:
    total = float(acc["dollars"].sum())
    out: dict[str, Any] = {}
    keys = [*cfg.causes, NO_REASON]
    for c in keys:
        sub = acc[acc["primary_cause"] == c]
        contrib = acc[acc["contributing_causes"].apply(lambda xs, c=c: c in xs)]
        if not len(sub) and not len(contrib):
            continue
        quotes: list[dict[str, Any]] = []
        if c in cfg.causes and len(sub):
            ranked = sub.sort_values("dollars", ascending=False)
            for _, r in ranked.iterrows():
                if r["evidence"] and len(quotes) < 2 and r["evidence"] not in {q["quote"] for q in quotes}:
                    quotes.append({"account": r["account_name"], "quote": r["evidence"]})
        out[c] = {
            "label": cfg.label(c),
            "group": cfg.causes[c].group if c in cfg.causes else "unexplained",
            "accounts": int(len(sub)),
            "dollars": round(float(sub["dollars"].sum()), 2),
            "share": round(float(sub["dollars"].sum()) / total, 4) if total else 0.0,
            "backed_by_data": int((sub["basis"] == "notes and signals").sum()),
            "signals_only": int((sub["basis"] == "signals only").sum()),
            "contributing_accounts": int(len(contrib)),
            "contributing_dollars": round(float(contrib["dollars"].sum()), 2),
            "owner": cfg.causes[c].owner if c in cfg.causes else "",
            "fix": cfg.causes[c].fix if c in cfg.causes else "",
            "quotes": quotes,
        }
    return dict(sorted(out.items(), key=lambda kv: (kv[0] == NO_REASON, -kv[1]["dollars"])))


def _by_group(acc: pd.DataFrame) -> dict[str, Any]:
    total = float(acc["dollars"].sum())
    out = {}
    for g in (*GROUPS, "unexplained"):
        sub = acc[acc["group"] == g]
        out[g] = {
            "label": GROUP_LABELS[g],
            "accounts": int(len(sub)),
            "dollars": round(float(sub["dollars"].sum()), 2),
            "share": round(float(sub["dollars"].sum()) / total, 4) if total else 0.0,
        }
    return out


def _quadrant(acc: pd.DataFrame) -> dict[str, Any]:
    """Expected vs unexpected (did the scorecard flag it) by avoidable vs unavoidable (controllable or not)."""
    out = {}
    known = acc[acc["group"] != "unexplained"]
    for exp in (True, False):
        for avoid in (True, False):
            sub = known[(known["expected"] == exp) & ((known["group"] == "controllable") == avoid)]
            key = f"{'expected' if exp else 'unexpected'}_{'avoidable' if avoid else 'unavoidable'}"
            out[key] = {"accounts": int(len(sub)), "dollars": round(float(sub["dollars"].sum()), 2)}
    return out


def _flagging(acc: pd.DataFrame, cfg: ReasonsConfig) -> dict[str, Any]:
    """How much lost ARR the scorecard flagged (critical or high) and how far ahead, and where the rest sat.

    Lead days come from the snapshot each lost renewal was scored on, so they show the scorecard had flagged it
    at least that many days out, not the first day it could have.
    """
    total = float(acc["dollars"].sum())
    exp = acc["expected"].fillna(False).astype(bool)
    flagged = acc[exp]
    lead_col = flagged["lead_days"] if "lead_days" in flagged.columns else pd.Series([], dtype=float)
    lead = pd.to_numeric(lead_col, errors="coerce").dropna()

    def block(sub: pd.DataFrame) -> dict[str, Any]:
        tiers = sub["risk_tier"].astype(str)
        return {
            "accounts": int(len(sub)),
            "dollars": round(float(sub["dollars"].sum()), 2),
            "share": round(float(sub["dollars"].sum()) / total, 4) if total else 0.0,
            "watch_accounts": int((tiers == "watch").sum()),
            "watch_dollars": round(float(sub.loc[tiers == "watch", "dollars"].sum()), 2),
        }

    unflagged = acc[~exp]
    out = {
        "tiers": list(cfg.expected_tiers),
        "flagged": {
            "accounts": int(len(flagged)),
            "dollars": round(float(flagged["dollars"].sum()), 2),
            "share": round(float(flagged["dollars"].sum()) / total, 4) if total else 0.0,
            "median_lead_days": round(float(lead.median()), 1) if len(lead) else None,
            "min_lead_days": round(float(lead.min()), 1) if len(lead) else None,
        },
        "unflagged": block(unflagged),
        "unflagged_controllable": block(unflagged[unflagged["group"] == "controllable"]),
    }
    return out


def _planted_check(notes: pd.DataFrame, acc: pd.DataFrame) -> dict[str, Any] | None:
    """How well the labels recover the causes a synthetic generator planted (synthetic data only)."""
    if "note_cause" not in notes.columns or "planted_cause" not in notes.columns:
        return None
    nc = notes.dropna(subset=["note_cause"])
    note_acc = float((nc["cause"].replace(UNCLEAR, "none") == nc["note_cause"]).mean()) if len(nc) else float("nan")
    with_cause = nc[nc["note_cause"] != "none"]
    recall = float((with_cause["cause"] == with_cause["note_cause"]).mean()) if len(with_cause) else float("nan")
    wrong = (
        float(((with_cause["cause"] != with_cause["note_cause"]) & (with_cause["cause"] != UNCLEAR)).mean())
        if len(with_cause)
        else float("nan")
    )
    planted = notes.drop_duplicates("account_id").set_index("account_id")["planted_cause"]
    a = acc[acc["notes"] > 0].copy()
    a["planted"] = a["account_id"].map(planted)
    a = a[a["planted"].notna() & (a["planted"] != "none")]
    acct_acc = float((a["primary_cause"] == a["planted"]).mean()) if len(a) else float("nan")
    dollars = (
        float(a.loc[a["primary_cause"] == a["planted"], "dollars"].sum() / a["dollars"].sum())
        if len(a) and a["dollars"].sum()
        else float("nan")
    )
    return {
        "notes": int(len(nc)),
        "note_accuracy": round(note_acc, 3),
        "note_recall_with_cause": round(recall, 3),
        "note_wrong_cause": round(wrong, 3),
        "accounts": int(len(a)),
        "account_accuracy": round(acct_acc, 3),
        "dollar_weighted_account_accuracy": round(dollars, 3),
    }


def analyze_reasons(
    notes: pd.DataFrame,
    *,
    open_result: ScoreResult | None = None,
    lost: pd.DataFrame | None = None,
    config: ReasonsConfig | None = None,
    classifier: str = "rules",
    client: Any | None = None,
    model: str | None = None,
    playbook: Playbook | None = None,
    labels: pd.DataFrame | None = None,
    lookback_days: int = 365,
) -> ReasonsReport:
    """Label the notes and roll them up for lost renewals (``lost``: scored, with ``arr_lost``) and open renewals."""
    cfg = config or load_reasons_config()
    playbook = playbook or default_playbook()
    notes = load_notes(notes)
    if labels is None:
        labels, stats = classify(notes, cfg, classifier=classifier, client=client, model=model)
    else:
        stats = {"method": "precomputed"}
    labeled = notes.merge(labels, on="note_id", how="left")
    labeled["cause"] = labeled["cause"].fillna(UNCLEAR)
    known_ids: set[str] = set()
    rows: list[dict[str, Any]] = []
    if lost is not None and len(lost):
        rows += _view_rows(lost, labeled, cfg, playbook, view="lost", dollars="arr_lost")
        known_ids |= set(lost["account_id"].astype(str))
    if open_result is not None:
        at_risk = open_result.accounts[open_result.accounts["risk_tier"] != "low"]
        rows += _view_rows(at_risk, labeled, cfg, playbook, view="at_risk", dollars="expected_arr_loss")
        known_ids |= set(open_result.accounts["account_id"].astype(str))
    acc = pd.DataFrame(rows)
    summary: dict[str, Any] = {
        "notes": int(len(labeled)),
        "notes_unmatched": int((~labeled["account_id"].isin(known_ids)).sum()),
        "notes_with_cause": int((labeled["cause"] != UNCLEAR).sum()),
        "classifier": stats,
        "lookback_days": lookback_days,
    }
    for view in ("lost", "at_risk"):
        sub = acc[acc["view"] == view] if len(acc) else acc
        if not len(sub):
            summary[view] = None
            continue
        block = {
            "accounts": int(len(sub)),
            "dollars": round(float(sub["dollars"].sum()), 2),
            "accounts_with_notes": int((sub["notes"] > 0).sum()),
            "accounts_with_stated_cause": int(sub["basis"].isin(["notes", "notes and signals"]).sum()),
            "accounts_signals_only": int((sub["basis"] == "signals only").sum()),
            "by_cause": _by_cause(sub, labeled, cfg),
            "by_group": _by_group(sub),
        }
        if view == "lost":
            block["quadrant"] = _quadrant(sub)
            block["flagging"] = _flagging(sub, cfg)
        else:
            block["plays"] = _plays(sub)
        summary[view] = block
    check = _planted_check(labeled, acc) if len(acc) else None
    if check:
        summary["planted_check"] = check
    summary["headline"] = headline(summary, cfg)
    if len(acc):
        acc = acc.sort_values(["view", "dollars"], ascending=[True, False]).reset_index(drop=True)
    return ReasonsReport(accounts=acc, notes=labeled, summary=summary, config=cfg)


def _plays(sub: pd.DataFrame) -> list[dict[str, Any]]:
    known = sub[sub["play"] != ""]
    g = known.groupby("play").agg(
        accounts=("account_id", "count"), dollars=("dollars", "sum"), owner=("play_owner", "first")
    )
    g = g.sort_values("dollars", ascending=False).head(8)
    return [
        {"play": k, "owner": r["owner"], "accounts": int(r["accounts"]), "dollars": round(float(r["dollars"]), 2)}
        for k, r in g.iterrows()
    ]


def _top(block: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    named = [(k, v) for k, v in block["by_cause"].items() if k != NO_REASON]
    return named[0] if named else None


def headline(summary: dict[str, Any], cfg: ReasonsConfig) -> list[str]:
    lines = []
    lost = summary.get("lost")
    if lost:
        days = summary["lookback_days"]
        period = "Last 12 months" if days == 365 else f"Last {days} days"
        line = (
            f"{period}: {fmt_money(lost['dollars'])} ARR lost across {lost['accounts']} churned or contracted renewals."
        )
        top = _top(lost)
        if top:
            line += (
                f" Top root cause: {top[1]['label'].lower()}, {fmt_money(top[1]['dollars'])} ({top[1]['share']:.0%})."
            )
        lines.append(line)
        g, f = lost["by_group"], lost["flagging"]
        tiers = " or ".join(f["tiers"])
        fl, uc = f["flagged"], f["unflagged_controllable"]
        line = f"{g['controllable']['share']:.0%} of lost ARR was controllable."
        if fl["accounts"]:
            line += (
                f" The scorecard rated {fl['accounts']} of these renewals {tiers}, {fmt_money(fl['dollars'])} "
                f"({fl['share']:.0%} of lost ARR)"
            )
            if fl["median_lead_days"] is not None:
                line += f", a median {fl['median_lead_days']:.0f} days before renewal"
            line += "."
        lines.append(line)
        if uc["accounts"]:
            line = (
                f"Unflagged losses: {fmt_money(uc['dollars'])} of controllable lost ARR came from {uc['accounts']} "
                f"accounts the scorecard didn't rate {tiers}"
            )
            if uc["watch_accounts"]:
                line += f"; {uc['watch_accounts']} of them, {fmt_money(uc['watch_dollars'])}, were on watch"
            lines.append(line + ".")
    risk = summary.get("at_risk")
    if risk:
        line = (
            f"Open renewals: {fmt_money(risk['dollars'])} expected loss across {risk['accounts']} accounts "
            "above the low tier."
        )
        top = _top(risk)
        if top:
            line += (
                f" Biggest cause: {top[1]['label'].lower()}, {fmt_money(top[1]['dollars'])} ({top[1]['share']:.0%})."
            )
        lines.append(line)
    return lines


# --------------------------------------------------------------------------------------------- outputs


def account_table(report: ReasonsReport) -> pd.DataFrame:
    if not len(report.accounts):
        return report.accounts
    cols = [
        "view",
        "account_id",
        "account_name",
        "arr",
        "dollars",
        "risk_tier",
        "primary_label",
        "group",
        "contributing",
        "basis",
        "confidence",
        "evidence",
        "symptom_note",
        "play",
        "play_owner",
        "notes",
    ]
    out = report.accounts[cols].rename(columns={"primary_label": "root_cause", "dollars": "arr_at_stake"})
    out["corroborating_alerts"] = report.accounts["corroborating_alerts"].apply(", ".join)
    return out


def note_table(report: ReasonsReport) -> pd.DataFrame:
    n = report.notes.copy()
    n["cause_label"] = n["cause"].map(report.config.label)
    n["secondary"] = n["secondary"].where(n["secondary"].notna(), "")
    cols = [
        "note_id",
        "account_id",
        "date",
        "source",
        "cause",
        "cause_label",
        "secondary",
        "confidence",
        "classifier",
        "evidence",
        "text",
    ]
    return n[cols]


def _md(x: Any) -> str:
    return str(x).replace("|", "/").replace("\n", " ")


def _cause_table(block: dict[str, Any], dollars_label: str, *, lost: bool) -> list[str]:
    out = [
        f"| Root cause | Group | Accounts | {dollars_label} | Share | Backed by scorer data | Also a factor in "
        "| Fix owner |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for v in block["by_cause"].values():
        if not v["accounts"]:
            continue
        out.append(
            f"| {v['label']} | {GROUP_LABELS[v['group']] if v['group'] in GROUPS else '-'} | {v['accounts']} | "
            f"{fmt_money(v['dollars'])} | {v['share']:.0%} | "
            f"{v['backed_by_data']} | {v['contributing_accounts']} | {_md(v['owner'] or '-')} |"
        )
    return out


def reasons_markdown(report: ReasonsReport, *, top: int = 15) -> str:
    s, cfg = report.summary, report.config
    out = ["# Churn reasons", ""]
    out += [f"- {line}" for line in s["headline"]]
    out.append("")
    lost = s.get("lost")
    if lost:
        days = s["lookback_days"]
        out += [f"## Why we lost customers ({'last 12 months' if days == 365 else f'last {days} days'})", ""]
        out.append(
            f"{lost['accounts']} churned or contracted renewals, {fmt_money(lost['dollars'])} ARR lost. "
            f"{lost['accounts_with_stated_cause']} have a note that names a cause and {lost['accounts_signals_only']} "
            "more get it from the scorer's alerts. Each account counts once, under its root cause; "
            '"also a factor in" counts accounts where the cause contributed.'
        )
        out.append("")
        out += _cause_table(lost, "ARR lost", lost=True)
        out.append("")
        g = lost["by_group"]
        out.append(
            "By group: "
            + ", ".join(
                f"{v['label'].lower()} {fmt_money(v['dollars'])} ({v['share']:.0%})"
                for v in g.values()
                if v["accounts"]
            )
            + "."
        )
        out.append("")
        q = lost["quadrant"]
        out += [
            "**Expected or not, avoidable or not.** Expected means the scorecard rated the account critical or high "
            "on its snapshot before the renewal; avoidable means a controllable cause.",
            "",
            "| | Avoidable | Unavoidable |",
            "|---|---:|---:|",
            f"| Expected | {fmt_money(q['expected_avoidable']['dollars'])} ({q['expected_avoidable']['accounts']}) | "
            f"{fmt_money(q['expected_unavoidable']['dollars'])} ({q['expected_unavoidable']['accounts']}) |",
            f"| Unexpected | {fmt_money(q['unexpected_avoidable']['dollars'])} "
            f"({q['unexpected_avoidable']['accounts']}) | "
            f"{fmt_money(q['unexpected_unavoidable']['dollars'])} ({q['unexpected_unavoidable']['accounts']}) |",
            "",
            "Unexpected and avoidable is the box to study: good-fit customers the scorecard didn't rate critical "
            "or high.",
            "",
        ]
        f = lost["flagging"]
        fl, uc = f["flagged"], f["unflagged_controllable"]
        if fl["median_lead_days"] is not None:
            out += [
                f"**How early the scorecard saw them.** It rated {fl['accounts']} lost renewals "
                f"({fmt_money(fl['dollars'])}, {fl['share']:.0%} of lost ARR) critical or high a median "
                f"{fl['median_lead_days']:.0f} days before renewal (at least {fl['min_lead_days']:.0f}). Of the "
                f"unflagged controllable losses, {uc['watch_accounts']} accounts ({fmt_money(uc['watch_dollars'])}) "
                "were on watch. Lead time is counted from the snapshot each renewal was scored on, so it is how far "
                "ahead the flag was already up, not the first day it could have gone up.",
                "",
            ]
        out += ["### What fixes the top causes", ""]
        named = [(k, v) for k, v in lost["by_cause"].items() if k != NO_REASON and v["accounts"]][:3]
        for _, v in named:
            out.append(
                f"**{v['label']}** ({fmt_money(v['dollars'])}, {v['accounts']} accounts). {v['fix']} "
                f"Owner: {v['owner']}."
            )
            for qte in v["quotes"]:
                out.append(f'> "{_md(qte["quote"])}" ({_md(qte["account"])})')
            out.append("")
    risk = s.get("at_risk")
    if risk:
        out += ["## Why open renewals are at risk", ""]
        out.append(
            f"{risk['accounts']} open renewals above the low tier, {fmt_money(risk['dollars'])} expected loss "
            f"(from the risk scorer). {risk['accounts_with_stated_cause']} have a note that names a cause; "
            f"{risk['accounts_signals_only']} more get their cause from the scorer's alerts alone."
        )
        out.append("")
        out += _cause_table(risk, "Expected loss", lost=False)
        out.append("")
        if risk["plays"]:
            out += [
                "**Plays to run by root cause**",
                "",
                "| Play | Owner | Accounts | Expected loss |",
                "|---|---|---:|---:|",
            ]
            out += [
                f"| {p['play']} | {_md(p['owner'])} | {p['accounts']} | {fmt_money(p['dollars'])} |"
                for p in risk["plays"]
            ]
            out.append("")
        acc = report.accounts[report.accounts["view"] == "at_risk"].head(top)
        out += [
            f"**Top {len(acc)} by expected loss**",
            "",
            "| Account | Tier | Expected loss | Root cause | Basis | Play | Evidence |",
            "|---|---|---:|---|---|---|---|",
        ]
        for _, r in acc.iterrows():
            out.append(
                f"| {_md(r['account_name'])} | {r['risk_tier']} | {fmt_money(r['dollars'])} | {r['primary_label']} | "
                f"{r['basis']} | {_md(r['play'])} | {_md(r['evidence'][:110])} |"
            )
        out.append("")
    out += ["## How the notes were read", ""]
    c = s["classifier"]
    out.append(
        f"{s['notes']} notes, {s['notes_with_cause']} with a churn reason."
        + (f" {s['notes_unmatched']} notes matched no account in the data." if s["notes_unmatched"] else "")
    )
    out.append("")
    if c.get("method") == "claude":
        out.append(
            f"Labeled by {c['model']}: {c['accepted']} labels kept after checks, {s['notes'] - c['accepted']} notes "
            f"fell back to the rules label. Agreement with the rules on kept labels: {c.get('agreement_with_rules')}."
        )
        for k, v in c.get("problems", {}).items():
            out.append(f"- {k}: {v}")
        if c.get("note"):
            out.append(f"- {c['note']}")
    else:
        out.append(
            "Labeled by the keyword rules in reasons_rules/default.yaml. Run with --classifier claude to have "
            "Claude read them; every Claude label is checked against the note it came from."
        )
    pc = s.get("planted_check")
    if pc:
        out += [
            "",
            f"Synthetic data check: of the notes written to express a cause, the labels found it on "
            f"{pc['note_recall_with_cause']:.0%} and named a different cause on {pc['note_wrong_cause']:.0%}; the "
            f"rest were left unclear. At the account level they recovered the planted root cause for "
            f"{pc['account_accuracy']:.0%} of accounts with notes ({pc['dollar_weighted_account_accuracy']:.0%} "
            "weighted by dollars).",
        ]
    out += ["", f"Taxonomy: {len(cfg.causes)} root causes; see docs/churn-reasons.md for where they come from."]
    return "\n".join(out) + "\n"


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if np.isnan(obj) else float(obj)
    return obj


def write_reasons(report: ReasonsReport, out_dir: str | Path, *, top: int = 15) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "markdown": out / "churn_reasons.md",
        "accounts": out / "reason_accounts.csv",
        "notes": out / "note_labels.csv",
        "summary": out / "reasons_summary.json",
    }
    paths["markdown"].write_text(reasons_markdown(report, top=top))
    account_table(report).to_csv(paths["accounts"], index=False)
    note_table(report).to_csv(paths["notes"], index=False)
    paths["summary"].write_text(json.dumps(_jsonable(report.summary), indent=2, default=str))
    return paths
