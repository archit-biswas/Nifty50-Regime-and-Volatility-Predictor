"""Kaggle CSV loader (manual download only; used for one-time historical cross-checks).

Kaggle datasets vary by uploader. Pass the column mapping explicitly; nothing is guessed silently.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DEFAULT_MAP = {"Date": "trade_date", "Open": "open", "High": "high", "Low": "low", "Close": "close"}


def load_csv(path: Path, column_map: dict[str, str] | None = None, date_format: str | None = None):
    raw = Path(path).read_bytes()
    df = pd.read_csv(path)
    mapping = column_map or DEFAULT_MAP
    missing = [c for c in mapping if c not in df.columns]
    if missing:
        raise ValueError(f"Kaggle file {path} lacks columns {missing}; pass column_map")
    df = df.rename(columns=mapping)[list(mapping.values())]
    df["trade_date"] = pd.to_datetime(df["trade_date"], format=date_format)
    return raw, df
