"""Read the CSV files people really export, and say plainly what is wrong with the ones that can't be read.

CRM and spreadsheet exports arrive in more shapes than plain comma-separated UTF-8: Excel saves Windows-1252 or
UTF-16, European locales use semicolons, reports put a title and a date above the header row, and some carry a
"Grand Total" or a copyright line at the bottom. :func:`read_table` handles all of those and hands the clean text to
pandas. Anything it can't read raises :class:`TableError` with a message a person can act on, not a parser error.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import IO, Any

import pandas as pd

DELIMITERS = (",", ";", "\t", "|")
HEADER_SEARCH_ROWS = 20  # a report's title block is a few rows; past this it isn't a title


class TableError(ValueError):
    """The file can't be read as a table. The message says why and what to do."""


def _bytes(source: str | Path | IO[Any]) -> tuple[bytes, str]:
    """The file's bytes and the name to call it in messages."""
    if isinstance(source, (str, Path)):
        path = Path(source).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"No such file: {source}")
        if path.is_dir():
            raise TableError(f"{path.name} is a folder, not a CSV file")
        return path.read_bytes(), path.name
    if hasattr(source, "seek"):
        source.seek(0)
    raw = source.read()
    name = str(getattr(source, "name", "") or "The file")
    return (raw.encode("utf-8") if isinstance(raw, str) else bytes(raw)), Path(name).name


def _text(raw: bytes, name: str) -> str:
    if raw[:4] == b"PK\x03\x04" or raw[:8] == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
        raise TableError(f"{name} is an Excel workbook. Open it and save the sheet as CSV, then use that file.")
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        try:
            return raw.decode("utf-16")
        except UnicodeDecodeError:
            raise TableError(f"{name} isn't a readable CSV file. Save it again as CSV (UTF-8).") from None
    if b"\x00" in raw[:4096]:
        raise TableError(f"{name} isn't a text file. Export it as CSV and use that.")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")  # Excel's "CSV" on Windows


def _rows(text: str, delimiter: str, limit: int | None = None) -> list[tuple[int, list[str]]]:
    """(line number, values) for each row that isn't blank."""
    csv.field_size_limit(10_000_000)  # long notes
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    out: list[tuple[int, list[str]]] = []
    for row in reader:
        if any(v.strip() for v in row):
            out.append((reader.line_num, row))
            if limit is not None and len(out) >= limit:
                break
    return out


def _known_count(row: list[str], known: Callable[[str], bool] | None) -> int:
    return sum(1 for v in row if v.strip() and known(v)) if known else 0


def _layout(text: str, known: Callable[[str], bool] | None) -> tuple[str, int]:
    """The delimiter and which non-blank row holds the headers.

    ``known`` says whether a header is one the caller understands. The first row is the header unless it holds
    none of them and a row just below holds at least two, which is how a report with a title block looks.
    """
    best: tuple[tuple[int, int], str, int] | None = None
    for delimiter in DELIMITERS:
        rows = [r for _, r in _rows(text, delimiter, HEADER_SEARCH_ROWS)]
        if not rows:
            continue
        at, hits = 0, _known_count(rows[0], known)
        if hits == 0:
            for i, r in enumerate(rows[1:], 1):
                n = _known_count(r, known)
                if n >= 2 and n > hits:
                    at, hits = i, n
        rank = ((hits, len(rows[at])), delimiter, at)
        if best is None or rank[0] > best[0]:
            best = rank
    return (best[1], best[2]) if best else (",", 0)


def iter_records(df: pd.DataFrame, columns: list[str]) -> Iterator[dict[str, Any]]:
    """Each row as a plain dict of the named columns: many times faster than building a Series with ``df.iloc[i]``."""
    if not columns:
        return ({} for _ in range(len(df)))
    return (dict(zip(columns, row, strict=True)) for row in zip(*(df[c].tolist() for c in columns), strict=True))


def _names(header: list[str]) -> list[str]:
    """Header names, with repeats numbered the way pandas does it (Labels, Labels.1)."""
    seen: dict[str, int] = {}
    out = []
    for i, h in enumerate(header):
        name = h.strip() or f"Unnamed: {i}"
        n = seen.get(name, 0)
        seen[name] = n + 1
        out.append(name if n == 0 else f"{name}.{n}")
    return out


def read_table(
    source: str | Path | IO[Any], *, known: Callable[[str], bool] | None = None, **read_csv: Any
) -> pd.DataFrame:
    """A CSV export as a DataFrame. Extra keywords (dtype, keep_default_na) go to :func:`pandas.read_csv`."""
    raw, name = _bytes(source)
    if not raw.strip():
        raise TableError(f"{name} is empty")
    text = _text(raw, name)
    delimiter, at = _layout(text, known)
    rows = _rows(text, delimiter)
    if not rows:
        raise TableError(f"{name} is empty")
    header = rows[at][1]
    while header and not header[-1].strip():  # trailing delimiters on every line
        header = header[:-1]
    width = len(header)
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(_names(header))
    for line, row in rows[at + 1 :]:
        if len(row) > width:
            if any(v.strip() for v in row[width:]):
                raise TableError(
                    f"{name}, line {line}: this row has {len(row)} values but the header has {width} columns. "
                    "A value that contains the separator, like 1,200 or Smith, Inc., needs quotes around it."
                )
            row = row[:width]
        writer.writerow([*row, *[""] * (width - len(row))])
    out.seek(0)
    return pd.read_csv(out, **read_csv)
