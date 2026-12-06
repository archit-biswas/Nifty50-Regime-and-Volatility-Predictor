# Dataset

Daily Nifty 50 data built by `uv run nifty data all` on 2026-12-06 (data_version `e76c7d292786`).

## Quick use

| File | Rows | Content |
|---|---|---|
| `csv/nifty50_daily.csv` | 7,733 | **Canonical Nifty 50**, 1995-11-03 → 2026-12-04: official OHLC, Total Returns Index (`tri`, from 1999-06-30), net TRI (`ntr`), `log_return`, `recon_status`, `has_full_ohlc`, `data_version` |
| `csv/india_vix_daily.csv` | 4,595 | India VIX OHLC, 2008-03-03 → 2026-12-04 (Yahoo; official endpoint unavailable) |

```python
import pandas as pd
df = pd.read_csv("data/csv/nifty50_daily.csv", parse_dates=["trade_date"])
df = df[df.recon_status != "QUARANTINE"]   # 1 day under review (2021-02-24, NSE trading halt)
```

`recon_status`: `OK` (matches Yahoo) · `UNVALIDATED` (no Yahoo row: before 2007-09-17 or a day Yahoo is missing) · `BREAK_RESOLVED` (small difference, official kept) · `QUARANTINE` (difference > 1%, review before use).

Volume is not included: the index has no traded volume of its own.

## Full lake (`lake/`)

| Layer | Content |
|---|---|
| `lake/bronze/` | Raw responses exactly as downloaded (niftyindices JSON per year, Yahoo CSV), each with a `.sha256` |
| `lake/silver/` | Typed, validated tables per source (Parquet) |
| `lake/gold/` | Canonical tables, `recon_breaks`, `quality_issues`, `missing_in_primary`, `manifest.json` |

Quality findings are in [`../reports/data_quality/data_quality_report.md`](../reports/data_quality/data_quality_report.md).

## Sources and terms

- **Nifty 50 OHLC and TRI:** NSE Indices Ltd, via niftyindices.com historical data. Data © NSE Indices Ltd. Redistribution and commercial use are subject to NSE Indices' terms; this copy is for academic, non-commercial use only.
- **Nifty 50 `^NSEI` and India VIX `^INDIAVIX`:** Yahoo Finance via the `yfinance` library, which is for personal, non-commercial use under Yahoo's terms.

If a data owner objects, remove the `data/` folder; the pipeline rebuilds it.
