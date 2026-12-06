"""Yahoo Finance via yfinance. VALIDATION / provisional source only (personal-use terms)."""

from __future__ import annotations

import io

import pandas as pd

TICKERS = {"nifty50": "^NSEI", "india_vix": "^INDIAVIX"}


def fetch_raw(ticker: str) -> bytes:
    import yfinance as yf

    df = yf.Ticker(ticker).history(period="max", auto_adjust=False, actions=False)
    if df.empty:
        raise RuntimeError(f"yfinance returned no data for {ticker}")
    return df.to_csv().encode()


def parse(raw: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(raw))
    # Index is tz-aware IST midnight; keep the calendar date in IST.
    dates = pd.to_datetime(df["Date"].astype(str).str[:10], format="%Y-%m-%d")
    return pd.DataFrame(
        {
            "trade_date": dates,
            "open": df["Open"].astype(float),
            "high": df["High"].astype(float),
            "low": df["Low"].astype(float),
            "close": df["Close"].astype(float),
        }
    )
