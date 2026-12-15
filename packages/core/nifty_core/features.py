"""Point-in-time features. Every value at row t uses data up to and including the close of t.

The modelling frame uses regular sessions only; special sessions are dropped and returns are
recomputed close-to-close across the remaining days.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_SET = "fs_v1"
ANN = np.sqrt(252)


def garman_klass(df: pd.DataFrame) -> pd.Series:
    """Garman-Klass daily variance from OHLC (in log-return units squared)."""
    hl = np.log(df["high"] / df["low"])
    co = np.log(df["close"] / df["open"])
    return 0.5 * hl**2 - (2 * np.log(2) - 1) * co**2


def parkinson(df: pd.DataFrame) -> pd.Series:
    return np.log(df["high"] / df["low"]) ** 2 / (4 * np.log(2))


def modelling_frame(gold: pd.DataFrame, vix: pd.DataFrame | None = None) -> pd.DataFrame:
    df = gold[gold["session_type"] == "regular"].copy()
    df = df[df["has_full_ohlc"]].sort_values("trade_date").reset_index(drop=True)
    df["r"] = np.log(df["close"]).diff()
    # Daily realised variance = overnight gap^2 + Garman-Klass intraday variance, so it is on the
    # same close-to-close scale that GARCH models forecast.
    gap2 = (np.log(df["open"] / df["close"].shift(1)) ** 2).fillna(0)
    df["rv_gk"] = (garman_klass(df) + gap2).clip(lower=1e-10)
    df["rv_park"] = parkinson(df).clip(lower=1e-10)
    df["rv_d"] = df["rv_gk"]
    df["rv_w"] = df["rv_gk"].rolling(5).mean()
    df["rv_m"] = df["rv_gk"].rolling(22).mean()
    for w in (5, 21, 63):
        df[f"roll_vol_{w}"] = df["r"].rolling(w).std() * ANN
    lam = 0.94
    ewma_var = np.empty(len(df))
    ewma_var[:] = np.nan
    r2 = (df["r"] ** 2).to_numpy()
    v = np.nanmean(r2[1:22])
    for i in range(1, len(df)):
        v = lam * v + (1 - lam) * r2[i]
        ewma_var[i] = v
    df["ewma_var"] = ewma_var  # variance forecast for t+1 made at close of t
    df["drawdown"] = df["close"] / df["close"].cummax() - 1
    for n in (50, 200):
        df[f"ma_gap_{n}"] = df["close"] / df["close"].rolling(n).mean() - 1
    df["mom_21"] = np.log(df["close"]).diff(21)
    df["mom_63"] = np.log(df["close"]).diff(63)
    df["range"] = (df["high"] - df["low"]) / df["close"]
    df["gap"] = np.log(df["open"] / df["close"].shift(1))
    df["log_rv"] = np.log(df["rv_gk"])
    if vix is not None and len(vix):
        v = vix[["trade_date", "close"]].rename(columns={"close": "vix"})
        df = df.merge(v, on="trade_date", how="left")
        df["vix"] = df["vix"].ffill(limit=3)  # carry over a missing VIX day, never backward
        df["dvix"] = np.log(df["vix"]).diff()
    df["feature_set"] = FEATURE_SET
    return df


def future_variance(df: pd.DataFrame, h: int, col: str = "rv_gk") -> pd.Series:
    """Target: sum of daily variance over t+1..t+h (NaN where not yet realised)."""
    x = df[col]
    return sum(x.shift(-k) for k in range(1, h + 1))
