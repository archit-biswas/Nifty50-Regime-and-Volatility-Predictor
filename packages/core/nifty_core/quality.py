"""Row-level data-quality checks. Each returns a DataFrame of issues (empty if clean)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from nifty_core.config import settings

ISSUE_COLS = ["trade_date", "rule", "severity", "detail"]


def _issues(df: pd.DataFrame, mask: pd.Series, rule: str, severity: str, detail) -> pd.DataFrame:
    hit = df.loc[mask]
    if hit.empty:
        return pd.DataFrame(columns=ISSUE_COLS)
    details = detail(hit) if callable(detail) else [detail] * len(hit)
    return pd.DataFrame(
        {"trade_date": hit["trade_date"].values, "rule": rule, "severity": severity, "detail": details}
    )


def has_full_ohlc(df: pd.DataFrame) -> pd.Series:
    return df[["open", "high", "low", "close"]].notna().all(axis=1)


def ohlc_integrity(df: pd.DataFrame) -> pd.DataFrame:
    full = has_full_ohlc(df)
    bad = full & (
        (df["low"] > df[["open", "close"]].min(axis=1) + 1e-9)
        | (df["high"] < df[["open", "close"]].max(axis=1) - 1e-9)
        | (df["high"] < df["low"])
    )
    return _issues(
        df, bad, "ohlc_integrity", "blocking",
        lambda h: [f"O={o} H={hi} L={lo} C={c}" for o, hi, lo, c in
                   zip(h["open"], h["high"], h["low"], h["close"])],
    )


def return_bound(df: pd.DataFrame, limit: float | None = None) -> pd.DataFrame:
    limit = limit or settings.max_abs_log_return
    r = np.log(df["close"]).diff()
    bad = r.abs() > limit
    return _issues(df.assign(_r=r), bad, "return_bound", "blocking",
                   lambda h: [f"log return {x:.4f}" for x in h["_r"]])


def flat_bar(df: pd.DataFrame) -> pd.DataFrame:
    full = has_full_ohlc(df)
    flat = full & (df["open"] == df["high"]) & (df["high"] == df["low"]) & (df["low"] == df["close"])
    return _issues(df, flat, "flat_bar", "warn", "O=H=L=C")


def stale_close(df: pd.DataFrame) -> pd.DataFrame:
    stale = df["close"].eq(df["close"].shift(1))
    return _issues(df, stale, "stale_close", "warn", "close equals previous close")


def duplicate_dates(df: pd.DataFrame) -> pd.DataFrame:
    dup = df["trade_date"].duplicated(keep=False)
    return _issues(df, dup, "duplicate_date", "blocking", "duplicate trade_date")


def run_all(df: pd.DataFrame, max_abs_log_return: float | None = None) -> pd.DataFrame:
    """Run every check. Pass a wider return bound for volatility indices (VIX moves >20%/day)."""
    df = df.sort_values("trade_date").reset_index(drop=True)
    parts = [duplicate_dates(df), ohlc_integrity(df), return_bound(df, max_abs_log_return),
             flat_bar(df), stale_close(df)]
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame(columns=ISSUE_COLS)
    return pd.concat(parts, ignore_index=True).sort_values(["trade_date", "rule"], ignore_index=True)
