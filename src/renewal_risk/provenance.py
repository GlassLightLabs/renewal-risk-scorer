"""Where each account's signals came from, so every risk reason can name its source.

When a data add-on writes a value into the book (ChurnZero's NPS, Jira's open bugs...), the merge records the
add-on's name against that account and field in the ``signal_sources`` column. Everything else came from the
CRM export the book was loaded from. A derived signal (seat utilization, usage trend...) takes the sources of
the inputs it is computed from.

A book that no add-on touched has no ``signal_sources`` column, and its reasons carry no source: every one of
them would only say "CRM export".
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from .ingest import DERIVED_FROM

SOURCES_COLUMN = "signal_sources"
BASE_SOURCE = "CRM export"


def record(df: pd.DataFrame, column: str, written: pd.Series, source: str) -> None:
    """Note in place that ``source`` wrote ``column`` for the rows where ``written`` is true."""
    if SOURCES_COLUMN not in df.columns:
        df[SOURCES_COLUMN] = pd.Series([{} for _ in range(len(df))], index=df.index, dtype=object)
    cells: list[dict[str, str]] = list(df[SOURCES_COLUMN])
    for cell, hit in zip(cells, written.to_numpy(), strict=True):
        if hit:
            cell[column] = source


def copy_sources(df: pd.DataFrame) -> None:
    """Give every row its own dict, so recording on a copy of the book never changes the original."""
    if SOURCES_COLUMN in df.columns:
        df[SOURCES_COLUMN] = pd.Series(
            [dict(d) if isinstance(d, dict) else {} for d in df[SOURCES_COLUMN]], index=df.index, dtype=object
        )


def field_sources(field: str, sources: dict[str, str], _seen: frozenset[str] = frozenset()) -> list[str]:
    """The add-ons behind one field for one account, following derived signals back to their inputs."""
    if field in sources:
        return [sources[field]]
    out: list[str] = []
    for f in DERIVED_FROM.get(field, ()):
        if f in _seen:
            continue
        for s in field_sources(f, sources, _seen | {field}):
            if s not in out:
                out.append(s)
    return out


def source_label(fields: list[str] | tuple[str, ...], sources: dict[str, str]) -> str:
    """One label for a reason built on ``fields``: the add-ons involved, or the CRM export if none were."""
    names: list[str] = []
    for f in fields:
        for s in field_sources(f, sources):
            if s not in names:
                names.append(s)
    return " and ".join(names) if names else BASE_SOURCE


def annotate(items: list[dict[str, Any]], sources: dict[str, str]) -> list[dict[str, Any]]:
    """Copies of reason dicts (drivers, gaps, protective factors) with a ``source`` key."""
    return [{**it, "source": source_label([str(it.get("feature", ""))], sources)} for it in items]


def with_source(text: str, item: dict[str, Any]) -> str:
    """``text`` followed by where it came from, when the item carries a source."""
    src = item.get("source")
    return f"{text} (from {src})" if src else text


def add_on_fields(df: pd.DataFrame) -> list[str]:
    """The fields any data add-on wrote into the book, in the book's column order."""
    if SOURCES_COLUMN not in df.columns:
        return []
    written = {f for d in df[SOURCES_COLUMN] if isinstance(d, dict) for f in d}
    return [c for c in df.columns if c in written]


def sources_text(sources: Any) -> str:
    """One account's sources as a spreadsheet cell: "nps: ChurnZero; open_bugs: Jira"."""
    if not isinstance(sources, dict):
        return ""
    return "; ".join(f"{k}: {v}" for k, v in sources.items())
