"""Messy exports: what Excel, European locales and CRM report pages really produce."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from renewal_risk.ingest import IngestError, ingest, map_columns, parse_dates, parse_number
from renewal_risk.tables import TableError, read_table

ROWS = "Account ID,Account Name,ARR,Renewal Date\nA1,Café Zürich,120000,2027-03-31\nA2,Beta,85000,2027-02-15\n"


def _write(tmp_path: Path, data: bytes | str, name: str = "book.csv") -> Path:
    p = tmp_path / name
    p.write_bytes(data if isinstance(data, bytes) else data.encode())
    return p


@pytest.mark.parametrize(
    "data",
    [
        ROWS.encode("cp1252"),
        b"\xef\xbb\xbf" + ROWS.encode(),
        ROWS.replace(",", "\t").encode("utf-16"),
        ROWS.replace(",", ";").encode(),
        ("Renewals Report\nAs of 12/1/2026\n\n" + ROWS).encode(),
        ROWS.replace("\n", ",,\n").encode(),
        (ROWS + 'Total,,205000,\n"Confidential Information - Do Not Distribute"\n').encode(),
    ],
    ids=["excel-windows", "utf8-bom", "excel-unicode-tabs", "semicolons", "title-rows", "trailing-commas", "footer"],
)
def test_exports_read_without_cleaning(tmp_path, as_of, data):
    df, report = ingest(_write(tmp_path, data), as_of=as_of)
    assert df["account_id"].tolist() == ["A1", "A2"]
    assert df["account_name"].tolist() == ["Café Zürich", "Beta"]
    assert df["arr"].tolist() == [120_000, 85_000]
    assert not report.dropped_arr, "a report's total line is not ARR left out"


def test_an_upload_reads_like_a_file(as_of):
    df, _ = ingest(io.BytesIO(ROWS.encode("cp1252")), as_of=as_of)
    assert df["account_name"].iloc[0] == "Café Zürich"


@pytest.mark.parametrize(
    "data, says",
    [
        (b"", "is empty"),
        (b"  \n\n", "is empty"),
        (b"PK\x03\x04 a workbook", "Excel workbook"),
        (b"\x00\x01\x02\x03", "isn't a text file"),
        (b"Account ID,ARR\nA1,120,000\n", "line 2: this row has 3 values but the header has 2 columns"),
    ],
)
def test_unreadable_files_say_what_to_do(tmp_path, data, says):
    with pytest.raises(TableError, match=says):
        read_table(_write(tmp_path, data))


def test_missing_file_and_folder(tmp_path):
    with pytest.raises(FileNotFoundError, match="No such file"):
        read_table(tmp_path / "nope.csv")
    with pytest.raises(TableError, match="is a folder"):
        read_table(tmp_path)


def test_repeated_headers_are_numbered():
    df = read_table(io.StringIO("id,label,label\n1,a,b\n"), dtype=str)
    assert list(df.columns) == ["id", "label", "label.1"]


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("1.2E+06", 1_200_000.0),
        ("5e6", 5_000_000.0),
        ("€85.000,00", 85_000.0),
        ("85.000,00", 85_000.0),  # was read as 85
        ("1.200.000", 1_200_000.0),
        ("850,50", 850.5),  # was read as 85,050
        ("£1,200", 1_200.0),
        ("1,234,567", 1_234_567.0),
        ("1.234", 1.234),
        ("$1.2 million", 1_200_000.0),
        ("2.5MM", 2_500_000.0),
        ("($500)", -500.0),
        ("USD 40,000", 40_000.0),
        ("ten", np.nan),
    ],
)
def test_amounts_in_the_wild(raw, expected):
    got = parse_number(raw)
    assert (np.isnan(got) and np.isnan(expected)) or got == pytest.approx(expected)


def test_day_first_columns_are_read_day_first_and_reported():
    notes: list[str] = []
    out = parse_dates(pd.Series(["31/03/2027", "04/05/2027", "2027-06-07"]), "Renewal date", notes)
    assert [d.date().isoformat() for d in out] == ["2027-03-31", "2027-05-04", "2027-06-07"]
    assert "day first" in notes[0]


def test_us_dates_stay_month_first():
    notes: list[str] = []
    out = parse_dates(pd.Series(["03/31/2027", "04/05/2027", "", "TBD"]), "Renewal date", notes)
    assert [None if pd.isna(d) else d.date().isoformat() for d in out] == ["2027-03-31", "2027-04-05", None, None]
    assert not notes


def test_excel_day_numbers_become_dates():
    assert parse_dates(pd.Series(["46477", "2027-03-31"])).dt.date.nunique() == 1


def test_the_closest_column_name_wins_whatever_the_order(as_of):
    mapped, unmapped = map_columns(["Id", "Account ID", "Annual Contract Value", "ARR", "Renewal Date"])
    assert mapped == {"Account ID": "account_id", "ARR": "arr", "Renewal Date": "renewal_date"}
    assert unmapped == ["Id", "Annual Contract Value"]
    mapped, _ = map_columns(["ARR", "Booked"], {"Booked": "arr"})
    assert mapped == {"Booked": "arr"}
    raw = pd.DataFrame({"Account ID": ["A1"], "ACV": ["120000"], "ARR": ["110000"], "Renewal Date": ["2027-01-15"]})
    df, report = ingest(raw, as_of=as_of)
    assert df["arr"].iloc[0] == 110_000
    assert any('ARR read from "ARR", not "ACV"' in w for w in report.warnings)


def test_rows_left_out_are_counted_with_their_arr(as_of):
    raw = pd.DataFrame(
        {
            "Account ID": ["A1", "A1", "A2", "A3"],
            "ARR": ["100000", "60000", "TBD", "40000"],
            "Renewal Date": ["2027-01-15", "2027-01-15", "2027-01-15", "someday"],
        }
    )
    _, report = ingest(raw, as_of=as_of)
    assert report.rows_out == 1 and sum(report.dropped.values()) == 3
    assert sum(report.dropped_arr.values()) == 100_000
    assert any(
        line.startswith("1 ($60,000 ARR): another row with the same account ID") for line in report.dropped_lines()
    )
    assert "$60,000 ARR" in report.summary()


def test_mixed_currencies_are_flagged_not_converted(as_of):
    raw = pd.DataFrame({"Account ID": ["A1", "A2"], "ARR": ["$1000", "€2000"], "Renewal Date": ["2027-01-15"] * 2})
    df, report = ingest(raw, as_of=as_of)
    assert df["arr"].sum() == 3000
    assert any("more than one currency" in w for w in report.warnings)


def test_a_file_with_no_known_columns_still_names_what_is_missing(tmp_path, as_of):
    with pytest.raises(IngestError, match="Missing required columns"):
        ingest(_write(tmp_path, "a,b\n1,2\n"), as_of=as_of)
