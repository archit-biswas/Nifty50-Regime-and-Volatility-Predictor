"""Read-only REST API over the precomputed outputs (batch inference: results change once a day).

Run: uv run uvicorn apps.api.main:app --reload
"""

from __future__ import annotations

import json
from datetime import date
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query

from nifty_core import lake
from nifty_core.config import settings

app = FastAPI(title="Nifty 50 Regime & Risk API", version="0.1.0",
              description="For research and education only. Not investment advice.")


def _mtime(layer: str, name: str) -> float:
    p = lake.table_path(layer, name)
    if not p.exists():
        raise HTTPException(503, f"{layer}/{name} not built yet; run `uv run nifty run`")
    return p.stat().st_mtime


@lru_cache(maxsize=32)
def _load(layer: str, name: str, mtime: float) -> pd.DataFrame:
    return lake.read_table(layer, name)


def table(layer: str, name: str) -> pd.DataFrame:
    return _load(layer, name, _mtime(layer, name))


def _records(df: pd.DataFrame) -> list[dict]:
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            df[c] = df[c].dt.strftime("%Y-%m-%d")
    return json.loads(df.replace({np.nan: None}).to_json(orient="records"))


def _range(df: pd.DataFrame, start: date | None, end: date | None) -> pd.DataFrame:
    if start:
        df = df[df["trade_date"] >= pd.Timestamp(start)]
    if end:
        df = df[df["trade_date"] <= pd.Timestamp(end)]
    return df


def _results() -> dict:
    p = settings.project_root / "reports" / "results" / "results.json"
    if not p.exists():
        raise HTTPException(503, "results not built yet; run `uv run nifty run`")
    return json.loads(p.read_text())


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@app.get("/v1/market/ohlc")
def ohlc(start: date | None = None, end: date | None = None) -> dict:
    g = table("gold", "nifty50_daily")
    cols = ["trade_date", "open", "high", "low", "close", "tri", "recon_status", "session_type"]
    return {"data_version": g["data_version"].iloc[0], "rows": _records(_range(g[cols], start, end))}


@app.get("/v1/regimes/current")
def regime_current() -> dict:
    r = _results()
    return {"as_of": r["latest"]["date"], "data_version": r["data_version"], **r["latest"]}


@app.get("/v1/regimes/history")
def regime_history(view: str = Query("filtered", pattern="^(filtered|smoothed)$"),
                   start: date | None = None, end: date | None = None) -> dict:
    t = table("gold/outputs", "regimes_filtered" if view == "filtered" else "regimes_smoothed")
    note = None if view == "filtered" else "Smoothed regimes use hindsight; historical narrative only."
    return {"view": view, "note": note, "rows": _records(_range(t, start, end))}


@app.get("/v1/volatility/forecast")
def vol_forecast(horizon: int = Query(1, enum=[1, 5, 21]), model: str = "champion",
                 start: date | None = None, end: date | None = None) -> dict:
    r = _results()
    m = r["vol_champion"][str(horizon)] if model == "champion" else model
    f = table("gold/outputs", "vol_forecasts")
    f = f[(f.horizon == horizon) & (f.model == m)]
    if f.empty:
        raise HTTPException(404, f"no forecasts for model {m}")
    f = f.assign(forecast_vol_ann=np.sqrt(f.forecast_var / horizon * 252),
                 realised_vol_ann=np.sqrt(f.realised_var / horizon * 252))
    return {"model": m, "horizon": horizon, "rows": _records(_range(f, start, end))}


@app.get("/v1/volatility/scoreboard")
def vol_scoreboard() -> dict:
    return {"rows": _records(table("gold/outputs", "vol_scoreboard"))}


@app.get("/v1/risk/current")
def risk_current() -> dict:
    t = table("gold/outputs", "risk")
    last = t[t.trade_date == t.trade_date.max()]
    return {"as_of": str(t.trade_date.max().date()),
            "rows": _records(last[["method", "var_95", "var_99", "var_975", "es_975"]])}


@app.get("/v1/risk/history")
def risk_history(method: str = "fhs_gjr", start: date | None = None, end: date | None = None) -> dict:
    t = table("gold/outputs", "risk")
    t = t[t.method == method]
    if t.empty:
        raise HTTPException(404, f"unknown method {method}")
    t = t.assign(breach_99=-t.realised_next > t.var_99)
    return {"method": method, "rows": _records(_range(t, start, end))}


@app.get("/v1/backtests/summary")
def backtests() -> dict:
    return _results()["backtests"]


@app.get("/v1/data-quality/report")
def data_quality() -> dict:
    p = Path(settings.reports_dir) / "data_quality_report.json"
    if not p.exists():
        raise HTTPException(503, "run `uv run nifty data build`")
    return json.loads(p.read_text())
