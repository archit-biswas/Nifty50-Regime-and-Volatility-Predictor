"""End-to-end analytics flow: gold data -> features -> regimes -> volatility -> risk -> backtests
-> outputs (lake/gold/outputs/*.parquet) + results report (reports/results/)."""

from __future__ import annotations

import os

# Tiny matrices: multi-threaded BLAS only adds overhead (observed 10x slowdown). Set before numpy.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from datetime import UTC, datetime

import numpy as np
import pandas as pd

from nifty_core import features, lake
from nifty_core.config import settings
from nifty_core.evaluation.metrics import diebold_mariano, mse, qlike
from nifty_core.models import regime, vol
from nifty_core.risk import backtest
from nifty_core.risk import var as varmod

START = 1000  # first out-of-sample origin (~4 years of regular sessions)


def _log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def _out(df: pd.DataFrame, name: str) -> None:
    lake.write_table(df, "gold/outputs", name)


def run(with_lstm: bool = True) -> dict:
    gold = lake.read_table("gold", "nifty50_daily")
    vix = lake.read_table("gold", "india_vix_daily")
    data_version = gold["data_version"].iloc[0]

    # ---------------------------------------------------------------- features
    df = features.modelling_frame(gold, vix)
    _out(df, "features")
    _log(f"features: {len(df)} regular sessions, {df.trade_date.min().date()}..{df.trade_date.max().date()}")

    # ---------------------------------------------------------------- regimes
    # HMM needs VIX (from 2008); fall back to [r, log_rv] before that by fitting without dVIX.
    reg_df = df.drop(columns=["dvix"]) if "dvix" in df else df
    wf, wf_log = regime.walk_forward(reg_df, start_idx=START, refit_every=126, restarts=3)
    _log("regimes: walk-forward done")
    smooth, smooth_info = regime.full_sample_smoothed(reg_df, restarts=5)
    df = df.merge(wf, on="trade_date", how="left")
    df["trend_state"] = regime.trend_state(df)
    df["kmeans_regime"] = regime.kmeans_baseline(df, k=3, train_end=START)
    _out(df[["trade_date", *[c for c in wf.columns if c != "trade_date"], "trend_state",
             "kmeans_regime"]], "regimes_filtered")
    _out(smooth, "regimes_smoothed")
    _log(f"regimes: K={wf_log[0]['k']} ({len(wf_log)} walk-forward refits)")

    # ---------------------------------------------------------------- volatility
    models = {
        "ewma": vol.ewma(df, START),
        "garch": vol.garch_family(df, START, "garch"),
        "gjr": vol.garch_family(df, START, "gjr"),
        "egarch": vol.garch_family(df, START, "egarch"),
        "har": vol.har(df, START),
    }
    regime_cols = [c for c in wf.columns if c.startswith("p_")]
    df["log_vix"] = np.log(df["vix"]) if "vix" in df else np.nan
    harx_cols = [regime_cols[-1]]
    models["har_x"] = vol.har(df.assign(**{c: df[c].fillna(df[c].mean()) for c in harx_cols}),
                              START, extra=harx_cols)
    _log("vol: ewma, garch, gjr, egarch, har, har_x done")
    if with_lstm:
        models["lstm"] = vol.lstm(df, START)
        _log("vol: lstm done")
    real = vol.realised(df)

    fc_rows = []
    for name, m in models.items():
        for h in vol.HORIZONS:
            fc_rows.append(pd.DataFrame({"trade_date": df["trade_date"], "model": name, "horizon": h,
                                         "forecast_var": m[f"h{h}"], "realised_var": real[f"h{h}"]}))
    fc = pd.concat(fc_rows, ignore_index=True).dropna(subset=["forecast_var"])
    fc["data_version"] = data_version
    _out(fc, "vol_forecasts")

    # Evaluation on a common sample (all models present, target realised)
    score = []
    for h in vol.HORIZONS:
        piv = fc[fc.horizon == h].pivot(index="trade_date", columns="model", values="forecast_var")
        y = fc[fc.horizon == h].groupby("trade_date")["realised_var"].first()
        piv = piv.dropna(axis=1, how="all")
        common = piv.dropna().index.intersection(y.dropna().index)
        P, Y = piv.loc[common], y.loc[common].to_numpy()
        base = qlike(Y, P["garch"].to_numpy())
        prev = df.set_index("trade_date")["rv_w"].reindex(common).to_numpy() * h
        for mname in P.columns:
            f = P[mname].to_numpy()
            ql = qlike(Y, f)
            stat, p = diebold_mariano(ql, base, h) if mname != "garch" else (np.nan, np.nan)
            score.append({"horizon": h, "model": mname, "n": len(common),
                          "qlike": float(np.mean(ql)), "mse": float(np.mean(mse(Y, f))) * 1e8,
                          "mae": float(np.mean(np.abs(Y - f))) * 1e4,
                          "dir_acc": float(np.mean(np.sign(f - prev) == np.sign(Y - prev))),
                          "dm_vs_garch_stat": stat, "dm_vs_garch_p": p,
                          "eval_start": str(common.min().date()), "eval_end": str(common.max().date())})
    scores = pd.DataFrame(score).sort_values(["horizon", "qlike"])
    _out(scores, "vol_scoreboard")
    champion = {int(h): scores[scores.horizon == h].iloc[0]["model"] for h in vol.HORIZONS}
    _log(f"vol champions by QLIKE: {champion}")

    # ---------------------------------------------------------------- risk
    sig = np.sqrt(models["gjr"]["h1"])  # GJR-t sigma for t+1, issued at t
    sig_prev = sig.shift(1)  # ex-ante sigma for day t (issued at t-1)
    r = df["r"]
    risk = {
        "historical": varmod.historical(r),
        "normal_gjr": varmod.parametric(sig, "normal"),
        "student_t_gjr": varmod.parametric(sig, "t", models["gjr"]["nu"]),
        "fhs_gjr": varmod.filtered_hs(r, sig_prev, sig),
        "regime_mixture": varmod.regime_mixture(r, df[regime_cols], df["vol_regime"]),
    }
    r_next = r.shift(-1)
    risk_rows, bt = [], {}
    for name, rk in risk.items():
        rk = rk.copy()
        rk.iloc[:START] = np.nan
        bt[name] = backtest.summarise(r_next, rk, df["vol_regime"])
        risk_rows.append(rk.assign(trade_date=df["trade_date"], method=name,
                                   realised_next=r_next))
    risk_df = pd.concat(risk_rows, ignore_index=True).dropna(subset=["var_99"])
    risk_df["data_version"] = data_version
    _out(risk_df, "risk")
    _log("risk + backtests done")

    # ---------------------------------------------------------------- report
    latest = df.dropna(subset=["vol_regime"]).iloc[-1]
    result = {
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "data_version": data_version,
        "sample": {"first": str(df.trade_date.min().date()), "last": str(df.trade_date.max().date()),
                   "oos_start": str(df.trade_date.iloc[START].date()), "regular_sessions": len(df)},
        "regimes": {"k": wf_log[0]["k"], "walk_forward_refits": len(wf_log),
                    "full_sample": smooth_info,
                    "oos_share": df["vol_regime"].value_counts(normalize=True).round(3).to_dict(),
                    "trend_share": df["trend_state"].value_counts(normalize=True).round(3).to_dict()},
        "vol_scoreboard": scores.round(6).to_dict("records"),
        "vol_champion": champion,
        "backtests": bt,
        "latest": {"date": str(latest.trade_date.date()), "vol_regime": latest.vol_regime,
                   "trend_state": latest.trend_state,
                   "probs": {c: round(float(latest[c]), 3) for c in regime_cols},
                   "vol_forecast_ann_pct": {
                       f"h{h}": round(float(np.sqrt(models[champion[h]][f'h{h}'].iloc[-1] / h * 252)
                                            * 100), 2) for h in vol.HORIZONS},
                   "var_99_pct": {k: round(float(v["var_99"].iloc[-1] * 100), 2)
                                  for k, v in risk.items() if np.isfinite(v["var_99"].iloc[-1])}},
    }
    from nifty_core import report  # local import keeps matplotlib off the API path

    report.write(result, df, smooth, fc, risk_df)
    _log(f"report written to {settings.project_root / 'reports' / 'results'}")
    return result
