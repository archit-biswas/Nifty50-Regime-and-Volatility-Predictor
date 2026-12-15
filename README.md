# Nifty50-Regime-and-Volatility-Predictor

CDAC PGCP AI course group 4 project: **Nifty 50 Market Regime Detection and Volatility Forecasting**.

Detects Nifty 50 market regimes (calm / normal / turbulent volatility, plus trend state), forecasts short-term volatility, and backtests Value at Risk, with a production-grade data and ML platform design.

## Contents

| Path | What it is |
|---|---|
| [`reports/Nifty 50 regime volatility forecasting.md`](reports/Nifty%2050%20regime%20volatility%20forecasting.md) | Research report: methods, data sources, VaR backtesting, corrections to the original synopsis |
| [`reports/Nifty 50 platform system design.md`](reports/Nifty%2050%20platform%20system%20design.md) | Full system design: architecture, tech stack, schemas, end-to-end flowcharts, deployment, roadmap |
| [`research_notes/`](research_notes/) | Source research notes with citations |
| [`data/`](data/) | **Dataset**: canonical Nifty 50 daily CSV (1995 → 2026), India VIX, full raw/silver/gold lake. See [`data/README.md`](data/README.md) |

Diagrams are written in Mermaid and render directly on GitHub.

## Dataset pipeline (P0)

Builds a reconciled, versioned daily Nifty 50 dataset from the official source (niftyindices.com),
cross-checked against Yahoo Finance.

```bash
uv sync                 # install (Python 3.12+, uv)
uv run nifty data all   # download 1995 → today, validate, reconcile, build gold tables + report
uv run nifty data build # rebuild gold + report from already-downloaded raw files
uv run pytest           # tests
```

Outputs (local, not committed: `data/` is gitignored):

| Path | Content |
|---|---|
| `data/lake/bronze/` | Raw responses exactly as received, each with a `.sha256` |
| `data/lake/silver/` | Typed, validated tables per source |
| `data/lake/gold/nifty50_daily.parquet` | **Canonical dataset**: official OHLC + TRI + log return + `recon_status` + `data_version` |
| `data/lake/gold/india_vix_daily.parquet` | India VIX (Yahoo, interim) |
| `data/lake/gold/recon_breaks.parquet`, `quality_issues.parquet` | Audit tables |
| [`reports/data_quality/`](reports/data_quality/) | Data-quality report (committed) |

Code lives in [`packages/core/nifty_core/`](packages/core/nifty_core/): `sources/` (adapters),
`lake.py`, `schemas.py` (Pandera), `quality.py`, `reconcile.py`, `pipeline.py`, `cli.py`.

## Analytics flow (P1): regimes → volatility → risk → backtests

```bash
uv sync --extra dl        # adds PyTorch (CPU) for the LSTM
uv run nifty data all     # dataset (see above)
uv run nifty run          # full flow incl. LSTM  (use --no-lstm for a faster run)
uv run uvicorn apps.api.main:app --reload          # REST API  → http://127.0.0.1:8000/docs
uv run streamlit run apps/dashboard/app.py          # dashboard → http://localhost:8501
```

| Step | Module | What it does |
|---|---|---|
| Features | `features.py` | Point-in-time features on regular sessions only (special sessions dropped): returns, realised variance (overnight gap² + Garman-Klass), HAR components, rolling vol, EWMA, drawdown, trend, VIX |
| Regimes | `models/regime.py` | Gaussian HMM (K by BIC), **filtered** probabilities walk-forward (no look-ahead), smoothed view for history only, stability filter, rule-based trend state, K-Means baseline |
| Volatility | `models/vol.py` | EWMA, GARCH(1,1)-t, GJR-GARCH-t, EGARCH-t, log-HAR, HAR-X (regime), LSTM; horizons 1/5/21 days; expanding-window walk-forward |
| Evaluation | `evaluation/metrics.py` | QLIKE, MSE, MAE, direction accuracy, Diebold-Mariano vs GARCH |
| Risk | `risk/var.py` | 1-day VaR 95/99/97.5 and ES 97.5: historical, normal, Student-t, filtered HS, regime mixture |
| Backtests | `risk/backtest.py` | Kupiec, Christoffersen (independence + CC), Basel traffic light, Acerbi-Szekely Z2, per-regime hit rates |
| Report | `report.py` | [`reports/results/results.md`](reports/results/results.md) + charts |
| Serving | `apps/api`, `apps/dashboard` | FastAPI (read-only, precomputed) and Streamlit dashboard |

## Planned stack (summary)

100% free / open source: Dagster · Parquet + DuckDB · PostgreSQL · Pandera · hmmlearn / statsmodels / arch / PyTorch · MLflow · FastAPI + Valkey · Next.js · Keycloak · Docker Compose + Caddy + Cloudflare Tunnel · Ansible · GitHub Actions + GHCR · Grafana / GlitchTip / Uptime Kuma / Evidently. Hosted on your own machine or an Oracle Cloud Always Free VM.

## Disclaimer

For research and education only. Not investment advice.
