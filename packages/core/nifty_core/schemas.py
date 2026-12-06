"""Pandera schemas for silver and gold tables."""

from __future__ import annotations

import pandera.pandas as pa

_price = {"nullable": True, "checks": pa.Check.gt(0)}

silver_ohlc = pa.DataFrameSchema(
    {
        "trade_date": pa.Column("datetime64[ns]", unique=True),
        "open": pa.Column(float, **_price),
        "high": pa.Column(float, **_price),
        "low": pa.Column(float, **_price),
        "close": pa.Column(float, checks=pa.Check.gt(0), nullable=False),
    },
    checks=pa.Check(lambda df: df["trade_date"].is_monotonic_increasing, error="dates not sorted"),
    strict=True,
    coerce=True,
)

silver_tri = pa.DataFrameSchema(
    {
        "trade_date": pa.Column("datetime64[ns]", unique=True),
        "tri": pa.Column(float, checks=pa.Check.gt(0)),
        "ntr": pa.Column(float, checks=pa.Check.gt(0), nullable=True),
    },
    strict=True,
    coerce=True,
)
