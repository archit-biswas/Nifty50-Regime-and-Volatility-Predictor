# Nifty 50 Market Regime Detection and Volatility Forecasting

Detects Nifty 50 market regimes (calm / normal / turbulent volatility, plus trend state), forecasts short-term volatility, and backtests Value at Risk, with a production-grade data and ML platform design.

## Contents

| Path | What it is |
|---|---|
| [`reports/Nifty 50 regime volatility forecasting.md`](reports/Nifty%2050%20regime%20volatility%20forecasting.md) | Research report: methods, data sources, VaR backtesting, corrections to the original synopsis |
| [`reports/Nifty 50 platform system design.md`](reports/Nifty%2050%20platform%20system%20design.md) | Full system design: architecture, tech stack, schemas, end-to-end flowcharts, deployment, roadmap |
| [`research_notes/`](research_notes/) | Source research notes with citations |

Diagrams are written in Mermaid and render directly on GitHub.

## Planned stack (summary)

100% free / open source: Dagster · Parquet + DuckDB · PostgreSQL · Pandera · hmmlearn / statsmodels / arch / PyTorch · MLflow · FastAPI + Valkey · Next.js · Keycloak · Docker Compose + Caddy + Cloudflare Tunnel · Ansible · GitHub Actions + GHCR · Grafana / GlitchTip / Uptime Kuma / Evidently. Hosted on your own machine or an Oracle Cloud Always Free VM.

## Disclaimer

For research and education only. Not investment advice.
