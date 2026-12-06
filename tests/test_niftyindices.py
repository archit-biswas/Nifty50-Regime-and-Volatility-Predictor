import itertools
import json
from datetime import date, timedelta

import pandas as pd
import pytest

from nifty_core.sources.niftyindices import parse_ohlc, parse_tri, year_chunks


def test_year_chunks_cover_range_without_gaps_or_overlap():
    start, end = date(1995, 11, 3), date(2026, 12, 4)
    chunks = list(year_chunks(start, end))
    assert chunks[0][0] == start and chunks[-1][1] == end
    for (a1, b1), (a2, _) in itertools.pairwise(chunks):
        assert a2 - b1 == timedelta(days=1)
    assert all((b - a).days <= 365 for a, b in chunks)


def test_year_chunks_rejects_reversed_range():
    with pytest.raises(ValueError):
        list(year_chunks(date(2020, 1, 2), date(2020, 1, 1)))


def test_parse_ohlc_handles_dash_and_commas():
    raw = json.dumps([
        {"HistoricalDate": "10 Jan 2020", "OPEN": "12,271.00", "HIGH": "12311.20",
         "LOW": "12213.20", "CLOSE": "12256.80"},
        {"HistoricalDate": "01 Nov 1995", "OPEN": "-", "HIGH": "-", "LOW": "-", "CLOSE": "1004.50"},
    ]).encode()
    df = parse_ohlc(raw)
    assert df.loc[0, "open"] == 12271.0
    assert df.loc[0, "trade_date"] == pd.Timestamp("2020-01-10")
    assert pd.isna(df.loc[1, "open"]) and df.loc[1, "close"] == 1004.5


def test_parse_empty_payloads():
    assert parse_ohlc(b"[]").empty
    assert parse_tri(b"[]").empty


def test_parse_tri():
    raw = json.dumps([{"Date": "10 Jan 2020", "TotalReturnsIndex": "17201.08",
                       "NTR_Value": "15816.86"}]).encode()
    df = parse_tri(raw)
    assert df.loc[0, "tri"] == 17201.08 and df.loc[0, "ntr"] == 15816.86
