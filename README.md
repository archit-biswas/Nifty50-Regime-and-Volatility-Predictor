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

Dagster · S3 + Parquet + DuckDB · PostgreSQL · Pandera · hmmlearn / statsmodels / arch / PyTorch · MLflow · FastAPI + Redis · Next.js · AWS (ECS Fargate, RDS, CloudFront, Cognito) · Terraform · GitHub Actions · Grafana / Sentry / Evidently

## Disclaimer

For research and education only. Not investment advice.
