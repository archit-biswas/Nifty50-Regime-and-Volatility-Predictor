"""Official Nifty index data from niftyindices.com (NSE Indices Ltd).

There is no public API. These are the JSON endpoints the site's own historical-data page calls
(found in its page scripts, Dec 2026). The site limits each request to <= 1 year, so requests are
chunked by calendar year and rate-limited. Endpoints may change without notice.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from datetime import date
from typing import Self

import httpx
import pandas as pd
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

BASE = "https://www.niftyindices.com"
PAGE = f"{BASE}/reports/historical-data"
ENDPOINTS = {
    "ohlc": "/BackPage/getHistoricaldatatabletoString",
    "tri": "/BackPage/getTotalReturnIndexString",
}
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0 Safari/537.36"
    ),
    "Content-Type": "application/json; charset=utf-8",
    "X-Requested-With": "XMLHttpRequest",
    "Origin": BASE,
    "Referer": PAGE,
}
NIFTY_BASE_DATE = date(1995, 11, 3)


class SourceError(RuntimeError):
    pass


def year_chunks(start: date, end: date) -> Iterator[tuple[date, date]]:
    """Split [start, end] into calendar-year windows (each <= 366 days, no gaps, no overlap)."""
    if start > end:
        raise ValueError("start after end")
    y = start.year
    while y <= end.year:
        a = max(start, date(y, 1, 1))
        b = min(end, date(y, 12, 31))
        yield a, b
        y += 1


def _fmt(d: date) -> str:
    return d.strftime("%d-%b-%Y")


class NiftyIndicesClient:
    def __init__(self, min_interval_s: float = 1.5, timeout: float = 30.0):
        self.min_interval_s = min_interval_s
        self._last = 0.0
        self.http = httpx.Client(headers=HEADERS, timeout=timeout, follow_redirects=False)
        self.http.get(PAGE, headers={"Content-Type": "text/html"})  # session cookies

    def close(self) -> None:
        self.http.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _throttle(self) -> None:
        wait = self.min_interval_s - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()

    @retry(
        retry=retry_if_exception_type((httpx.HTTPError, SourceError)),
        wait=wait_exponential(multiplier=2, min=2, max=30),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    def fetch_raw(self, kind: str, start: date, end: date, index: str = "NIFTY 50") -> bytes:
        self._throttle()
        cinfo = (
            f"{{'name':'{index}','startDate':'{_fmt(start)}',"
            f"'endDate':'{_fmt(end)}','indexName':'{index}'}}"
        )
        r = self.http.post(BASE + ENDPOINTS[kind], content=json.dumps({"cinfo": cinfo}))
        if r.status_code != 200:
            raise SourceError(f"{kind} {start}..{end}: HTTP {r.status_code}")
        try:
            data = r.json()
        except ValueError as e:
            raise SourceError(f"{kind} {start}..{end}: non-JSON response") from e
        if not isinstance(data, list):
            raise SourceError(f"{kind} {start}..{end}: unexpected payload {str(data)[:120]}")
        return r.content


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(
        s.astype(str).str.replace(",", "", regex=False).str.strip().replace({"-": None, "": None}),
        errors="coerce",
    )


def parse_ohlc(raw: bytes) -> pd.DataFrame:
    records = json.loads(raw)
    cols = ["trade_date", "open", "high", "low", "close"]
    if not records:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(records)
    out = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(df["HistoricalDate"], format="%d %b %Y"),
            "open": _num(df["OPEN"]),
            "high": _num(df["HIGH"]),
            "low": _num(df["LOW"]),
            "close": _num(df["CLOSE"]),
        }
    )
    return out[cols]


def parse_tri(raw: bytes) -> pd.DataFrame:
    records = json.loads(raw)
    cols = ["trade_date", "tri", "ntr"]
    if not records:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(records)
    return pd.DataFrame(
        {
            "trade_date": pd.to_datetime(df["Date"], format="%d %b %Y"),
            "tri": _num(df["TotalReturnsIndex"]),
            "ntr": _num(df.get("NTR_Value", pd.Series([None] * len(df)))),
        }
    )[cols]
