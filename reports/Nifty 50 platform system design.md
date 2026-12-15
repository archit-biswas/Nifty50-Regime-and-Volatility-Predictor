# Nifty 50 Regime & Risk Intelligence Platform: System Design

**Version** 1.0 · **Date** 6 Dec 2026 · **Status** Draft for review
**Companion doc:** `Nifty 50 regime volatility forecasting.md` (research findings this design implements)

---

## 0. Summary of key decisions

| Area | Decision | Why |
|---|---|---|
| Product scope (v1) | Daily end-of-day (EOD) system. Historical research and nightly monitoring run on the **same code path** | The research showed models need point-in-time correctness. One code path for both prevents mistakes such as look-ahead and preprocessing differences |
| Primary data | Official NSE/niftyindices OHLC + India VIX. Yahoo is used **only for validation and a flagged provisional fallback**. Kaggle is used **for one-time backfill checks only** | Official source = ground truth. Yahoo and Kaggle have gaps, terms-of-use limits and stale coverage |
| Orchestration | **Dagster** (software-defined assets, daily partitions, asset checks) | Data lineage, backfills and data-quality gates are built in. Airflow is heavier and task-centric |
| Storage | **Parquet data lake on disk** (bronze/silver/gold, via `fsspec` so any S3-compatible store can be swapped in) + **PostgreSQL** for serving + **DuckDB** for research | The data is tiny (~7k trading days since 1999), so no TimescaleDB or warehouse is needed. Postgres handles API reads |
| Models | HMM (filtered probabilities) + rule-based trend axis for regimes. EWMA / GARCH / GJR / EGARCH-t / HAR / LSTM for volatility. HS / param-t / FHS / regime-conditional for VaR, plus ES 97.5% | Matches the research recommendations |
| Evaluation | Expanding-window walk-forward, QLIKE + MSE, Diebold-Mariano / MCS, Kupiec + Christoffersen + Basel traffic light | Statistically valid and free of look-ahead |
| ML lifecycle | **MLflow** tracking + model registry, champion/challenger with automated promotion gates | Reproducible and auditable |
| Serving | **Batch inference** (precomputed nightly) → Postgres → **FastAPI** (+ Valkey cache) | Predictions change once a day. Online inference adds risk with no benefit |
| Frontend | **Next.js (TypeScript)** + TradingView Lightweight Charts + Apache ECharts | Production web app. Streamlit is kept only for internal research |
| Infra | **100% free / open source.** Docker Compose on one host (your machine or an Oracle Cloud *Always Free* VM), Caddy (auto-HTTPS), Cloudflare free plan (DNS + tunnel), Keycloak auth, Ansible, GitHub Actions + GHCR | Costs ₹0. Every component is OSS, so no vendor lock-in; can move to any cloud later |
| Observability | OpenTelemetry → Grafana (Prometheus/Loki/Tempo), GlitchTip (OSS, Sentry-compatible), Uptime Kuma, Evidently for drift | Monitors pipeline, service **and** model health |

---

## 1. Scope and requirements

### 1.1 Functional requirements

| ID | Requirement |
|---|---|
| FR-1 | Ingest daily EOD OHLC for Nifty 50 (price index), Nifty 50 TRI and India VIX from multiple sources |
| FR-2 | Reconcile sources and publish one **canonical, versioned** daily series with a data-quality report |
| FR-3 | Compute point-in-time features (returns, realised vol, drawdown, trend, VIX) |
| FR-4 | Detect the market regime daily: **volatility regime** (Calm / Normal / Turbulent) × **trend state** (Up / Sideways / Down), with probabilities |
| FR-5 | Forecast volatility for horizons of 1, 5 and 21 trading days |
| FR-6 | Estimate VaR (95%, 99%) and ES (97.5%) daily by several methods |
| FR-7 | Continuously backtest forecasts and VaR (rolling and pooled) and expose the results |
| FR-8 | Web dashboard: current state, regime timeline (1999–today), forecasts, risk, model comparison, data quality |
| FR-9 | Alerts on regime change, VaR breach, traffic-light change and pipeline failure |
| FR-10 | Reproducible research workspace sharing the production library |
| FR-11 | Full historical backfill and re-computation for any date range |
| FR-12 | Versioned REST API |

**Out of scope for v1:** intraday data, single-stock analytics, buy/sell signals or order execution.

> **Design note:** the synopsis's "calm / trending / turbulent" mixes two different axes: *volatility level* and *direction*. A market can be trending **and** turbulent (e.g. Mar 2020). This design therefore models them as **two dimensions**. The HMM learns the volatility regime. A transparent rule assigns the trend state. The UI shows both.

### 1.2 Non-functional requirements

| Category | Target |
|---|---|
| Freshness | Outputs for trading day *T* published by **21:30 IST on T** (sensor-driven; see §9) |
| Availability | Dashboard/API 99% monthly (single free host; no multi-node redundancy in v1). The pipeline may run late, but it must never publish bad data |
| Correctness | **Zero look-ahead:** every output for date *T* uses only data available at the close of *T*. Enforced by tests |
| Reproducibility | Every number is traceable to (data snapshot hash, feature-set version, model version, git commit) |
| Latency | API p95 < 300 ms (all reads are precomputed) |
| Recoverability | Any date or range can be recomputed idempotently. RPO 24 h, RTO 4 h |
| Security | OIDC auth (Keycloak), least-privilege service accounts, TLS everywhere, encrypted disk + backups, secrets encrypted with SOPS/age |
| Auditability | Append-only forecast and risk tables. Nothing published is ever overwritten silently |

---

## 2. Architecture overview

### 2.1 High-level architecture

```mermaid
flowchart TB
    subgraph SRC["External sources"]
        NSE["NSE / niftyindices.com<br/>Nifty 50 OHLC, TRI, India VIX<br/>(PRIMARY)"]
        YF["Yahoo Finance<br/>^NSEI, ^INDIAVIX<br/>(VALIDATION / FALLBACK)"]
        KG["Kaggle archives<br/>(ONE-TIME BACKFILL CHECK)"]
        HOL["NSE holiday circulars<br/>(trading calendar)"]
    end

    subgraph ORCH["Orchestration: Dagster"]
        direction TB
        ING["Ingestion assets<br/>fetch · hash · store raw"]
        REC["Reconciliation assets<br/>validate · compare · resolve"]
        FEAT["Feature assets<br/>point-in-time features"]
        TRAIN["Training / walk-forward jobs<br/>champion vs challenger"]
        INF["Batch inference assets<br/>regimes · vol · VaR/ES"]
        BT["Backtest assets<br/>Kupiec · Christoffersen · traffic light"]
        PUB["Publish asset<br/>load serving DB · invalidate cache"]
    end

    subgraph LAKE["Data lake: Parquet on disk (versioned)"]
        BRZ["Bronze<br/>raw source files + sha256"]
        SLV["Silver<br/>normalised per-source tables"]
        GLD["Gold<br/>canonical prices · features · outputs"]
    end

    subgraph ML["ML platform"]
        MLF["MLflow<br/>tracking + model registry"]
        ART["Model artifacts<br/>(disk volume)"]
    end

    subgraph SERVE["Serving"]
        PG[("PostgreSQL 16<br/>(Docker) serving schema")]
        RED[("Valkey<br/>cache")]
        API["FastAPI service<br/>/v1 REST"]
        WEB["Next.js web app"]
        ALR["Alert service<br/>Email · Telegram · Slack"]
    end

    subgraph RES["Research"]
        NB["Jupyter + DuckDB<br/>reads Gold, same core library"]
    end

    subgraph OBS["Observability"]
        OT["OpenTelemetry → Grafana<br/>Prometheus · Loki · Tempo"]
        SEN["GlitchTip"]
        EVD["Evidently drift reports"]
    end

    USERS(["Users"]) --> CDN["Cloudflare (free)<br/>+ Caddy"] --> WEB --> API
    API --> RED --> PG
    NSE --> ING
    YF --> ING
    KG --> ING
    HOL --> ING
    ING --> BRZ --> REC --> SLV --> FEAT --> GLD
    GLD --> TRAIN --> MLF --> ART
    GLD --> INF
    MLF --> INF
    INF --> GLD
    INF --> BT --> GLD
    GLD --> PUB --> PG
    PUB --> ALR
    GLD --> NB
    ORCH -.-> OT
    API -.-> OT
    API -.-> SEN
    INF -.-> EVD
```

### 2.2 Logical layers

| # | Layer | Responsibility | Main components |
|---|---|---|---|
| 1 | Sources | Raw market data and the calendar | NSE, Yahoo, Kaggle, NSE holiday list |
| 2 | Ingestion | Fetch, retry, checksum, store immutable raw | Dagster assets, `httpx`, `tenacity` |
| 3 | Quality & reconciliation | Schema and value checks, cross-source comparison, resolution, quarantine | Pandera, Dagster asset checks |
| 4 | Lakehouse | Bronze → Silver → Gold, versioned | Parquet on disk, DuckDB, DVC (research snapshots) |
| 5 | Features | Point-in-time feature computation | `core.features` (Polars/Pandas) |
| 6 | Modelling | Regime, volatility, risk models + walk-forward evaluation | hmmlearn, statsmodels, arch, PyTorch, scikit-learn |
| 7 | ML lifecycle | Tracking, registry, promotion gates | MLflow |
| 8 | Inference & backtest | Nightly batch scoring, rolling backtests | Dagster assets |
| 9 | Serving | Read-optimised DB, API, cache | PostgreSQL, FastAPI, Valkey |
| 10 | Experience | Dashboard, alerts | Next.js, alert service |
| ✕ | Cross-cutting | Orchestration, observability, CI/CD, security, IaC | Dagster, Grafana, GitHub Actions, Docker Compose, Ansible |

---

## 3. Technology stack

### 3.1 Stack by layer (all free / open source)

| Layer | Choice | Licence | Alternatives considered → why not |
|---|---|---|---|
| Language (backend/ML) | Python 3.12 | PSF | — |
| Package/env mgmt | **uv** | MIT/Apache | Poetry: slower |
| Lint / type / format | ruff, mypy (strict on `core`) | MIT | — |
| Data frames | **Polars** for pipelines, Pandas where a library requires it | MIT / BSD | — |
| Validation | **Pandera** + Pydantic v2 | MIT | Great Expectations: heavier setup |
| Orchestration | **Dagster OSS** (self-hosted webserver + daemon) | Apache 2.0 | Airflow: heavy; Prefect OSS: fine alternative; cron: no retries or lineage |
| Lake storage | **Parquet files on a disk volume**, accessed through `fsspec` | — | MinIO: its community edition was cut back in 2025, so avoid. If object storage is wanted later: **Garage** or **SeaweedFS** (OSS, S3-compatible) or Cloudflare R2 free tier |
| Ad-hoc analytics | **DuckDB** | MIT | Spark: massive overkill |
| Serving DB | **PostgreSQL 16** in Docker | PostgreSQL | Supabase/Neon free tiers: OK for a demo, but they pause or cap storage |
| Cache + rate limit | **Valkey** (Linux Foundation fork of Redis) | BSD-3 | Redis 7.4+ changed licence; Valkey is the clean OSS option |
| Regime models | hmmlearn, statsmodels, scikit-learn | BSD | — |
| Volatility models | **arch**, statsmodels (HAR) | NCSA / BSD | — |
| Deep learning | **PyTorch**, CPU | BSD | — |
| Stats tests | SciPy + in-house Kupiec/Christoffersen/DM/MCS module | BSD | — |
| Experiment tracking & registry | **MLflow OSS** (Postgres backend, artifacts on disk volume) | Apache 2.0 | W&B: SaaS |
| Data versioning (research) | **DVC** (local remote or Google Drive remote) | Apache 2.0 | — |
| API | **FastAPI** + Uvicorn/Gunicorn, SQLAlchemy 2 + asyncpg | MIT | — |
| Frontend | **Next.js + TypeScript**, Tailwind, **TradingView Lightweight Charts**, **Apache ECharts**, TanStack Query | MIT / Apache | Streamlit: research only |
| Auth | **Keycloak** (OIDC/JWT, roles) | Apache 2.0 | Authentik: also good; Auth.js + GitHub OAuth: lighter, fewer admin features |
| Alerts | **Telegram Bot API**, Discord/Slack webhooks, email via SMTP (e.g. Gmail app password) | free | — |
| Reverse proxy + TLS | **Caddy** (automatic Let's Encrypt HTTPS) | Apache 2.0 | Traefik/Nginx: more config |
| Edge / exposure | **Cloudflare free plan**: DNS, CDN, basic WAF, **Cloudflare Tunnel** (no public IP or open ports needed) | free tier | — |
| Containers | **Docker + Docker Compose** | Apache 2.0 | k3s: only if you outgrow one host |
| Host provisioning | **Ansible** playbook (users, Docker, firewall, fail2ban, backups) | GPL-3 | OpenTofu: optional for the Oracle VM |
| CI/CD | **GitHub Actions** → **GHCR** (GitHub container registry) → deploy over SSH (`docker compose pull && up -d`) | free tier | — |
| Secrets | **SOPS + age** (encrypted `.env` in git) + GitHub Actions secrets | MPL / BSD | Vault: overkill |
| Backups | **restic** → second disk / Backblaze B2 or Cloudflare R2 free tier; nightly `pg_dump` | BSD | — |
| Security scanning | Trivy, pip-audit, Dependabot, gitleaks | Apache / free | — |
| Observability | OpenTelemetry → **Prometheus + Grafana + Loki + Tempo** (self-hosted) | Apache / AGPL | Grafana Cloud free tier: zero-ops alternative |
| Error tracking | **GlitchTip** (uses the Sentry SDKs) | MIT | Sentry self-hosted: heavy; Sentry free plan: OK for small volume |
| Uptime | **Uptime Kuma** | MIT | — |
| Drift | **Evidently** OSS | Apache 2.0 | — |
| Testing | pytest, hypothesis, Playwright, Schemathesis | MIT / Apache | — |
| Docs | MkDocs Material + ADRs | MIT | — |

### 3.2 Hosting options (all ₹0)

| Option | What | Pros | Cons |
|---|---|---|---|
| **A. Your own machine** | Whole stack in Docker Compose on your laptop / desktop / old PC, exposed with **Cloudflare Tunnel** | Truly free, no sign-ups beyond Cloudflare, home IP is less likely to be blocked by NSE | Only "up" while the machine is on |
| **B. Oracle Cloud Always Free VM** (recommended for prod) | Ampere ARM VM (Always Free allowance is up to 4 OCPU / 24 GB RAM), same Compose stack, Caddy + Cloudflare | Always on, plenty of RAM for the whole stack | Sign-up needs card verification; free capacity is sometimes unavailable in a region; ARM → build `linux/arm64` images; NSE may block cloud IPs |
| **C. Serverless free tiers** | Nightly pipeline as a **GitHub Actions cron job**, Postgres on **Neon/Supabase free**, web on **Vercel Hobby** or **Streamlit Community Cloud** | Zero servers to run | Many limits: private-repo Actions minutes (2,000/month on free plan), DB pausing, Vercel Hobby is non-commercial, NSE may block GitHub runner IPs, no Dagster UI |

**Recommendation:** develop on **A**, deploy prod on **B**. Keep **C** as a fallback demo. Free-tier terms change; re-check limits before relying on them.

### 3.3 Environments

| Env | Purpose | Infra |
|---|---|---|
| `local` | Development | `docker compose` on your machine: Postgres, Valkey, MLflow, Dagster webserver + daemon, API, web, Keycloak |
| `staging` | Pre-prod nightly run | Same Compose file with `COMPOSE_PROFILES=staging` on the prod host, separate DB + volumes (or skip until needed) |
| `prod` | Live | Oracle Always Free VM (or your own machine) + Caddy + Cloudflare |

---

## 4. Data layer

### 4.1 Sources and roles

| Source | Data | Role | Access method | Notes / risks |
|---|---|---|---|---|
| niftyindices.com / NSE | Nifty 50 OHLC (price), Nifty 50 TRI, India VIX | **Primary (ground truth)** | HTTP download with session cookies, ≤1 req/s, yearly chunks for backfill | No official API. Cloudflare and anti-bot measures. Request limits must be re-verified. **Commercial redistribution requires an NSE data licence** |
| Yahoo Finance (`yfinance`) | `^NSEI`, `^INDIAVIX` | Validation; **provisional** fallback only | yfinance, pinned version, cached | Rate-limit blocks in 2025. "Personal use" terms, so **do not display Yahoo data in a commercial prod app** |
| Kaggle | Historical archives | One-time backfill cross-check | Manual download → bronze | Mostly constituent data, stale (ends 2021), unclear licences |
| NSE holiday circulars | Trading calendar, special sessions (Muhurat) | Expected-dates spine | Maintained table `ref.trading_calendar`, updated each December | Drives "missing data" detection |

**Volume:** dropped. The index has no traded volume of its own.

### 4.2 Medallion layout (lake on disk)

```
{LAKE_ROOT}/        # e.g. /data/lake on a Docker volume; any fsspec URI (s3://, gs://) also works
  bronze/source={nse|yahoo|kaggle}/dataset={nifty50|tri|vix}/ingest_date=YYYY-MM-DD/{run_id}.{csv|json}   # immutable, + .sha256
  silver/source={...}/dataset={...}/year=YYYY/part.parquet        # typed, normalised, IST dates, one row per trade_date
  gold/canonical_prices/version={v}/year=YYYY/part.parquet         # reconciled
  gold/features/feature_set={fs_v}/year=YYYY/part.parquet
  gold/outputs/{regimes|vol_forecasts|risk|backtests}/model={id}/issue_date=YYYY-MM-DD/part.parquet
  gold/reports/data_quality/date=YYYY-MM-DD/report.json
```

Rules: bronze is write-once (files set read-only after write, backed up nightly with restic). Silver and gold are rebuildable from bronze. Outputs are **append-only by `issue_date`**.

### 4.3 Serving schema (PostgreSQL)

```sql
-- reference
ref.trading_calendar(trade_date date PK, is_trading bool, session_type text /* regular|muhurat|special */, note text)

-- pipeline / lineage
ops.pipeline_run(run_id uuid PK, partition_date date, started_at, finished_at, status, git_sha, dagster_run_id)
ops.ingestion_log(run_id, source, dataset, partition_date, fetched_at, s3_uri, sha256, row_count, http_status, status)

-- data
mkt.canonical_ohlc(trade_date date, dataset text, open, high, low, close numeric(12,2),
                   primary_source text, recon_status text /* OK|BREAK_RESOLVED|PROVISIONAL */,
                   data_version int, PRIMARY KEY (trade_date, dataset, data_version))
mkt.recon_break(id bigserial PK, trade_date, dataset, field, source_a, value_a, source_b, value_b,
                pct_diff numeric, severity text, resolution text, resolved_at, run_id)

-- outputs (append-only, point-in-time)
out.regime_state(issue_date date, model_version text, p_calm, p_normal, p_turbulent numeric,
                 vol_regime text, trend_state text, is_filtered bool default true,
                 PRIMARY KEY (issue_date, model_version))
out.vol_forecast(issue_date, target_date, horizon_days int, model_version, sigma_ann numeric, variance numeric,
                 PRIMARY KEY (issue_date, horizon_days, model_version))
out.risk_estimate(issue_date, horizon_days, method text, alpha numeric, var numeric, es numeric, model_version,
                  PRIMARY KEY (issue_date, horizon_days, method, alpha, model_version))
out.realised(trade_date PK, log_return, rv_gk, rv_parkinson)      -- filled when T+h arrives
out.backtest_summary(window_end date, window_days int, method, alpha, n_obs, n_exceptions,
                     kupiec_p, christoffersen_ind_p, cc_p, traffic_light text, PRIMARY KEY (...))
out.model_scoreboard(eval_date, model_version, horizon, qlike, mse, dm_vs_champion_p, in_mcs bool)

-- product
app.champion(model_family text PK, model_version, promoted_at, promoted_by, gate_report_uri)
app.alert_subscription(user_id, alert_type, channel, params jsonb)
app.alert_event(id, alert_type, trade_date, payload jsonb, created_at, delivered_at, channel)
```

Every "current" API view is defined as `WHERE model_version = champion AND issue_date = latest`. Historical views never re-issue past forecasts.

---

## 5. Data quality and reconciliation

### 5.1 Checks (Pandera schemas + Dagster asset checks)

| Check | Rule | Severity on fail |
|---|---|---|
| Schema | Types, non-null OHLC, one row per date | **Blocking** |
| OHLC integrity | `low ≤ min(open, close)`, `max(open, close) ≤ high`, `high > low` (except flagged special sessions) | **Blocking** |
| Calendar completeness | Every `is_trading` date present in primary | Warn → fallback flow |
| Non-trading leakage | No rows on non-trading dates (Muhurat allowed and flagged) | Blocking |
| Return bound | \|log return\| ≤ 20% (beyond the top NSE market-wide circuit-breaker band, so physically implausible) | **Blocking** |
| Stale price | Close identical to the previous day **and** O=H=L=C | Warn |
| Cross-source close diff | ≤ 0.05% OK; 0.05–1% break (resolve to primary, log); > 1% **quarantine + alert** | Graded |
| Restatement | A previously ingested primary value has changed | Alert; new `data_version`; downstream recompute |
| VIX sanity | 5 ≤ VIX ≤ 150 | Warn |

### 5.2 Reconciliation decision flow (per trading date, per dataset)

```mermaid
flowchart TD
    A["Partition date T arrives"] --> B{"Is T a trading day?<br/>(ref.trading_calendar)"}
    B -- No --> Z1["Skip. Assert no rows exist for T"]
    B -- Yes --> C{"Primary NSE row<br/>fetched for T?"}
    C -- No --> R["Retry with backoff<br/>(sensor re-polls every 15 min until 21:00 IST)"]
    R --> C2{"Fetched before cut-off?"}
    C2 -- Yes --> D
    C2 -- No --> F{"Yahoo row available<br/>and passes integrity checks?"}
    F -- Yes --> P["Publish as PROVISIONAL<br/>badge in UI + alert ops"]
    F -- No --> Q1["Hold publication for T<br/>alert ops · dashboard shows last good date"]
    P --> NEXT["Next run re-fetches NSE for T<br/>→ reconcile → promote or restate"]
    C -- Yes --> D["Pandera schema + OHLC integrity + return bound"]
    D --> D1{"Pass?"}
    D1 -- No --> Q2["QUARANTINE T<br/>block downstream · alert"]
    D1 -- Yes --> E{"Validation source (Yahoo)<br/>available for T?"}
    E -- No --> OK1["Accept primary · status OK<br/>(note: unvalidated)"]
    E -- Yes --> G["Compute pct diff per field"]
    G --> H{"Max close diff"}
    H -- "≤ 0.05%" --> OK2["Accept primary · status OK"]
    H -- "0.05% – 1%" --> BR["Accept primary · log recon_break<br/>status BREAK_RESOLVED"]
    H -- "> 1%" --> Q3["QUARANTINE · alert · manual review<br/>(likely wrong series, e.g. TRI vs price)"]
    OK1 --> W["Write gold canonical_ohlc + DQ report"]
    OK2 --> W
    BR --> W
    W --> DOWN["Trigger downstream assets"]
```

---

## 6. Feature engineering (point-in-time)

All features for date *T* use data **up to and including the close of T only**. Rolling statistics use trailing windows. Any scaling or normalisation is fitted **inside each training window** (see §8).

| Feature | Definition | Used by |
|---|---|---|
| `r_t` | log(C_t / C_{t-1}) | All |
| `rv_gk_t` | Garman-Klass daily variance from OHLC | Vol target, HAR, HMM |
| `rv_park_t` | Parkinson daily variance | Robustness target |
| `rv_d / rv_w / rv_m` | Mean RV over 1 / 5 / 22 days | HAR |
| `roll_vol_{5,21,63}` | Std of `r` over the window, annualised √252 | HMM, LSTM |
| `ewma_vol` | RiskMetrics λ = 0.94 | Baseline, features |
| `drawdown_t` | C_t / max(C_{≤t}) − 1 | UI, trend, HMM |
| `ma_gap_{50,200}` | C_t / SMA_n − 1 | Trend state |
| `mom_{21,63}` | Cumulative 21/63-day log return | Trend state, LSTM |
| `range_t` | (H − L) / C | HMM, LSTM |
| `vix_t`, `Δvix_t` | India VIX level and change | HMM, LSTM, HAR-X |
| `gap_t` | log(O_t / C_{t-1}) | LSTM |

Feature sets are versioned (`feature_set = fs_v1, fs_v2…`) and defined in code with a hash of the definition. A change creates a new version. Old versions are never mutated.

---

## 7. Modelling layer

### 7.1 Regime detection

| Component | Spec |
|---|---|
| **Volatility regime (primary)** | `hmmlearn.GaussianHMM`, `covariance_type="full"`, inputs standardised [`r`, log `rv_gk`, `Δvix`]. K ∈ {2, 3, 4} chosen by BIC on the training window (expect 2–3). `n_iter=500`, **20 random restarts**, keep the best log-likelihood |
| **Label alignment** | After every fit, sort states by the variance of `r` → Calm < Normal < Turbulent. A persisted mapping keeps labels stable across refits (no label switching) |
| **Inference** | **Filtered** probabilities only (forward algorithm on data ≤ T) for any live or out-of-sample output. Smoothed / Viterbi outputs are computed separately for the **historical-narrative** view (2008/2020 timeline) and tagged `is_filtered=false` |
| **Stability filter** | A regime switch is published only if p(new) > 0.6 for 2 consecutive days. Reduces flicker in alerts |
| **Benchmarks** | `statsmodels.MarkovRegression(k_regimes=2/3, switching_variance=True)` with `search_reps=20`; K-Means baseline (documented as having no persistence) |
| **Trend state (secondary axis)** | Rule-based, transparent: Up if `mom_63 > +θ` and C > SMA200; Down if `mom_63 < −θ` and C < SMA200; else Sideways. θ is tuned on training data only |
| **Outputs** | `p_calm, p_normal, p_turbulent`, `vol_regime`, `trend_state`, expected regime duration (from the transition matrix: 1/(1−p_ii)) |
| **Refit cadence** | Monthly (first trading day), plus an emergency refit if drift is detected |

### 7.2 Volatility forecasting

**Target:** future realised variance over horizon h (1, 5, 21 days) from **Garman-Klass** RV, with Parkinson as a robustness check. Squared returns are **not** used as the target (too noisy).

| Model | Spec | Refit |
|---|---|---|
| EWMA | λ = 0.94 | n/a |
| GARCH(1,1)-t | `arch_model(r*100, vol="GARCH", p=1, q=1, dist="t")` | Daily (expanding window) |
| GJR-GARCH(1,1,1)-t | `o=1` | Daily |
| EGARCH(1,1)-t | `vol="EGARCH"` | Daily |
| HAR-RV | OLS: RV_{t+h} ~ RV_d + RV_w + RV_m | Daily |
| HAR-RV-X | HAR + VIX + regime probabilities | Daily |
| LSTM | 1–2 layers, 32–64 hidden units, dropout, sequence length 63, multi-horizon head, inputs = feature set, loss = QLIKE (or MSE on log-RV), early stopping on a time-ordered validation split, 5 seeds averaged | Monthly |

Multi-step GARCH forecasts use the analytical recursion (`forecast(horizon=h)`). All models output **variance** so they can be compared directly.

### 7.3 Risk (VaR and ES)

| Method | Spec |
|---|---|
| Historical simulation | Rolling 500-day window |
| Parametric normal / Student-t | σ from the champion vol model; t degrees of freedom estimated in-window |
| Filtered historical simulation (FHS) | Standardised GJR residuals × σ_{T+1} forecast |
| Regime-conditional | Mixture: Σ p_k(T) × per-regime return distribution (t fitted per regime on training data) |
| Levels | VaR 95%, 99%; ES 97.5%; horizons 1 and 10 days (10-day by simulation, **not** √10 scaling, for GARCH-based methods) |

**Disclosure text in the UI:** "VaR is the loss threshold that is expected to be exceeded on (1−α) of days, given the model. It says nothing about how large losses beyond it can be. See ES."

---

## 8. Training, evaluation and model promotion

### 8.1 Walk-forward protocol

```mermaid
flowchart TD
    S["Gold canonical data<br/>1999 → T"] --> SPLIT["Reserve final 12 months as<br/>LOCKED HOLD-OUT (touched once, at the end)"]
    SPLIT --> INIT["Initial train window:<br/>first ~1,000 trading days"]
    INIT --> LOOP{"For each origin date t<br/>(step: 1 day for GARCH/HAR,<br/>21 days for HMM/LSTM)"}
    LOOP --> FIT["Fit scalers + model on data ≤ t only"]
    FIT --> GAP["Gap = horizon h<br/>(no overlap between train labels and test targets)"]
    GAP --> PRED["Forecast for t+1 … t+h<br/>store with issue_date = t"]
    PRED --> NEXTT["t ← t + step (expanding window)"]
    NEXTT --> LOOP
    LOOP -- done --> EVAL["Score vs realised:<br/>QLIKE, MSE (variance units)<br/>Diebold-Mariano vs champion<br/>Model Confidence Set"]
    EVAL --> VARBT["VaR / ES backtest:<br/>Kupiec POF, Christoffersen ind + CC,<br/>rolling 250-day Basel traffic light,<br/>Acerbi-Szekely ES test,<br/>per-regime hit rates + binomial CIs (diagnostic)"]
    VARBT --> REG["Log everything to MLflow:<br/>params, metrics, data hash, feature_set, git sha"]
    REG --> GATE{"Promotion gates pass?"}
    GATE -- Yes --> PROMOTE["Register as champion<br/>update app.champion"]
    GATE -- No --> KEEP["Keep current champion<br/>challenger stays in shadow mode"]
```

> **Crisis coverage check:** if the data starts in 1999, a 1,000-day initial window ends around 2003, so **2008 and 2020 are both genuinely out-of-sample**. If you fall back to Yahoo (~2007 start), 2008 would fall inside training. This is the key reason NSE is the primary source.

### 8.2 Metrics

| Task | Primary | Secondary | Notes |
|---|---|---|---|
| Volatility | **QLIKE**, **MSE** (variance) | MAE, directional accuracy of Δvol | MAPE **not** used (not robust to a noisy proxy; Patton 2011) |
| Model comparison | Diebold-Mariano (HAC), MCS (90%) | — | — |
| VaR | Kupiec POF, Christoffersen CC, Basel traffic light | Breach clustering, max consecutive breaches | Per-regime results are diagnostic only (low power) |
| ES | Acerbi-Szekely Z2 | — | — |
| Regimes | Mean duration, transition matrix, BIC, label stability across refits | Overlap of turbulent regime with known crises (2008, 2020) | No ground-truth labels exist, so judge by stability and economic sense |

### 8.3 Promotion gates (automated)

A challenger becomes champion **only if all** of the following hold:
1. Data and feature validation passed for the full evaluation window.
2. QLIKE ≤ champion's, **and** DM test p < 0.10 in its favour (or champion excluded from MCS).
3. VaR at 99% (using its σ): Kupiec p > 0.05, Christoffersen CC p > 0.05, traffic light **green** over the last 250 days.
4. Reproducibility: re-running training from the logged data hash + git sha gives identical metrics (±1e-6).
5. Inference latency and memory within budget.
6. For HMM: label mapping is stable (≥ 95% agreement with the previous model's filtered labels over the overlap).

A gate report (Markdown + JSON) is stored in MLflow and linked from `app.champion`.

---

## 9. End-to-end daily flow

### 9.1 Daily timeline (IST, trading days)

| Time | Event |
|---|---|
| 15:30 | NSE market close |
| 16:30 → 21:00 | Dagster **sensor** polls the primary source every 15 min for date T |
| On data arrival (+~10 min) | Ingest → reconcile → features → inference → backtest update → publish |
| ≤ 21:30 | **SLA**: dashboard and API show T. Alerts dispatched |
| 21:30 | If still no primary data: provisional (Yahoo) path or hold (see §5.2) |
| Daily 02:00 | Refit daily-cadence challengers (GARCH family, HAR); shadow scoring |
| 1st trading day of month, 03:00 | HMM + LSTM walk-forward refit → promotion gates |
| Weekly Sun 04:00 | Drift report (Evidently), DB backup verification, restatement scan |

### 9.2 Master end-to-end flowchart

```mermaid
flowchart TD
    START(["Trading day T · 16:30 IST"]) --> SENS{"Sensor: NSE data for T<br/>available?"}
    SENS -- "No (poll every 15 min)" --> CUT{"Past 21:00 IST?"}
    CUT -- No --> SENS
    CUT -- Yes --> FB["Fallback / hold flow (§5.2)"]
    SENS -- Yes --> I1["INGEST<br/>fetch NSE + Yahoo (+VIX)<br/>save raw to Bronze + sha256<br/>log ops.ingestion_log"]
    FB --> I1
    I1 --> V1["VALIDATE<br/>Pandera schema · OHLC integrity · return bound"]
    V1 --> V2{"Blocking check failed?"}
    V2 -- Yes --> STOP1["Quarantine T · stop downstream<br/>page on-call · UI keeps T-1"]
    V2 -- No --> R1["RECONCILE<br/>cross-source diffs · resolve · DQ report"]
    R1 --> R2{"Diff > 1%?"}
    R2 -- Yes --> STOP1
    R2 -- No --> G1["WRITE GOLD<br/>canonical_ohlc (versioned)"]
    G1 --> F1["FEATURES<br/>point-in-time feature row for T<br/>(+ recompute if restatement)"]
    F1 --> M0["LOAD CHAMPIONS from MLflow registry"]
    M0 --> M1["REGIME INFERENCE<br/>HMM filtered probs → vol regime<br/>+ trend rule → trend state"]
    M0 --> M2["VOL FORECAST<br/>h = 1, 5, 21 days (champion + challengers in shadow)"]
    M1 --> M3["RISK<br/>VaR 95/99, ES 97.5 by 4 methods"]
    M2 --> M3
    M3 --> B1["REALISE & BACKTEST<br/>fill realised for matured forecasts<br/>update rolling Kupiec/Christoffersen/traffic light<br/>update scoreboard (QLIKE, DM)"]
    B1 --> D1["DRIFT & HEALTH<br/>feature drift · prediction drift · breach clustering"]
    D1 --> P1["PUBLISH<br/>upsert out.* tables in Postgres (one transaction)<br/>invalidate Valkey keys"]
    P1 --> AL{"Alert conditions?<br/>regime switch · VaR breach on T ·<br/>traffic light change · drift · provisional data"}
    AL -- Yes --> AL1["Alert service → Email / Telegram / Slack<br/>log app.alert_event"]
    AL -- No --> DONE
    AL1 --> DONE(["Done · emit run metrics · SLA check"])
    STOP1 --> DONE2(["Run failed safely · nothing published"])
```

### 9.3 Monthly retraining and promotion

```mermaid
flowchart LR
    T0(["Schedule: 1st trading day 03:00"]) --> SNAP["Freeze data snapshot<br/>(gold version + hash)"]
    SNAP --> WF["Walk-forward train all challengers<br/>(parallel Dagster ops)"]
    WF --> SC["Score + backtest<br/>(§8.1)"]
    SC --> GR{"Gates (§8.3)"}
    GR -- pass --> PR["Promote in MLflow registry<br/>update app.champion<br/>notify team"]
    GR -- fail --> SH["Keep as shadow challenger<br/>gate report archived"]
    PR --> NX["Next nightly run<br/>uses new champion"]
```

---

## 10. Serving layer (API)

### 10.1 Endpoints (`/v1`, JSON, JWT-protected except health)

| Method | Path | Returns |
|---|---|---|
| GET | `/healthz`, `/readyz` | Liveness / readiness (DB + Valkey) |
| GET | `/market/ohlc?dataset=nifty50&from&to` | Canonical OHLC + `recon_status` per day |
| GET | `/regimes/current` | Latest filtered probabilities, vol regime, trend state, expected duration, `as_of` |
| GET | `/regimes/history?from&to&view=filtered\|smoothed` | Regime series (smoothed view labelled "historical narrative") |
| GET | `/volatility/forecast?horizon=1\|5\|21&model=champion` | Forecast σ, with `issue_date` and `model_version` |
| GET | `/volatility/history?horizon&from&to` | Forecast vs realised series |
| GET | `/risk/current?alpha=0.95\|0.99&method=` | VaR / ES |
| GET | `/risk/history?alpha&method&from&to` | VaR series with breach flags |
| GET | `/backtests/summary?window=250` | Kupiec / Christoffersen / traffic light per method |
| GET | `/models` | Champions, challengers, scoreboard, gate reports |
| GET | `/data-quality/report?date=` | DQ and reconciliation report for a date |
| GET/POST/DELETE | `/alerts/subscriptions` | Manage user alert subscriptions |

Every response includes `as_of`, `model_version`, `data_version` and `provisional: bool`.

Caching: Valkey with key `v1:{path}:{params}:{as_of}` and TTL until the next publish. The publish step invalidates by prefix. Rate limit: 60 req/min per user (token bucket in Valkey).

### 10.2 Request sequence

```mermaid
sequenceDiagram
    autonumber
    participant U as User browser
    participant CF as Cloudflare + Caddy
    participant W as Next.js
    participant C as Keycloak
    participant A as FastAPI
    participant R as Valkey
    participant P as PostgreSQL
    U->>CF: GET /dashboard
    CF->>W: forward
    W->>C: verify session (OIDC)
    C-->>W: JWT
    W->>A: GET /v1/regimes/current (Bearer JWT)
    A->>A: validate JWT, rate limit
    A->>R: GET cache key
    alt cache hit
        R-->>A: payload
    else cache miss
        A->>P: SELECT ... WHERE model_version = champion AND issue_date = latest
        P-->>A: rows
        A->>R: SET key (TTL to next publish)
    end
    A-->>W: JSON {as_of, model_version, probs, regime, trend}
    W-->>U: rendered dashboard
```

---

## 11. Frontend (Next.js)

| Page | Content |
|---|---|
| **Overview** | "Market weather" card: vol regime + trend state + probability bar + expected duration; vol forecast (1/5/21d) vs 1-year percentile; VaR/ES gauges; data-status badge (OK / provisional) and `as_of` |
| **Regime timeline** | Nifty price (log scale, Lightweight Charts) with regime-coloured bands 1999–today; toggle filtered vs smoothed; crisis presets (2008 GFC, 2020 COVID); regime duration and frequency stats; transition matrix heatmap |
| **Volatility** | Forecast vs realised per horizon; model comparison table (QLIKE, MSE, DM p-values, MCS membership) |
| **Risk** | Daily returns with VaR/ES bands and breach markers; rolling traffic light; per-regime hit-rate table with CIs |
| **Data quality** | Reconciliation report, recon breaks, provisional days, source coverage |
| **Model lab** (role: analyst) | Champions and challengers, gate reports, MLflow links |
| **Alerts** | Subscription management |

Every page has a permanent disclaimer footer: *"Analytics for information and education only. Not investment advice."* (see §14).

---

## 12. Alerting

| Alert | Trigger | Audience |
|---|---|---|
| Regime change | Published vol regime differs from yesterday (after the stability filter) | Subscribers |
| VaR breach | Realised loss on T > VaR_99 issued on T-1 | Subscribers |
| Traffic light change | Rolling 250-day zone changes (green → amber, etc.) | Subscribers + team |
| Pipeline failure / quarantine / SLA miss | Run failed, blocking check, not published by 21:30 | Team (Telegram / Discord) |
| Provisional data | Fallback path used | Team + UI badge |
| Drift | Evidently drift score above threshold, or breach clustering | Team |

Delivery is idempotent: dedupe on (`alert_type`, `trade_date`, `user_id`, `channel`).

---

## 13. Observability and model monitoring

| Signal | Tooling | Examples |
|---|---|---|
| Pipeline | Dagster UI + OTel metrics | Run duration, asset freshness, check pass rate, SLA timestamp |
| Service | Prometheus / Grafana, Tempo traces | API p50/p95/p99, error rate, cache hit ratio |
| Logs | Loki (structured JSON, `run_id` / `trace_id`) | Ingestion HTTP codes, reconciliation decisions |
| Errors | GlitchTip via Sentry SDKs (API, web, pipeline) | Exceptions with release tag = git sha |
| Data drift | Evidently weekly + nightly lightweight checks | PSI / KS on features versus the training window |
| Model health | Custom Grafana board from `out.*` | Rolling QLIKE, breach rate vs expected, traffic light, regime flicker rate |
| Uptime | Uptime Kuma | External HTTP checks on web/API, Telegram notification on downtime |
| Business | Grafana | Daily active users, alert deliveries |

**SLOs:** publish-by-21:30 on ≥ 98% of trading days; API availability 99%; zero silent data corrections (every restatement alerts).

---

## 14. Security and compliance

**Security**
- Keycloak OIDC; roles `viewer`, `analyst`, `admin`; FastAPI dependency-based RBAC.
- Only Caddy (443) is reachable, ideally **only through Cloudflare Tunnel** (no open inbound ports). Postgres, Valkey, Dagster, MLflow, Grafana bind to the internal Docker network; admin UIs sit behind Keycloak or Cloudflare Access (free for small teams).
- Host hardening via Ansible: SSH keys only, `ufw` default-deny, fail2ban, unattended security upgrades, non-root containers.
- Secrets: SOPS + age encrypted `.env.prod.enc` in git; decryption key lives only on the host and in GitHub Actions secrets.
- Encryption: TLS everywhere (Caddy + Cloudflare); encrypted restic backups; LUKS disk encryption where the host allows.
- Supply chain: pinned `uv.lock`, pip-audit, Trivy, Dependabot, gitleaks in CI.
- Backups: nightly `pg_dump` + restic snapshot of lake and MLflow volumes to an off-host target; monthly restore drill.

**Compliance (verify with legal before any public or commercial launch)**
- **Market data licensing:** displaying or redistributing NSE index data in a commercial product generally requires a data licence from NSE (NSE Indices / NSE Data & Analytics). Yahoo data is for personal use only per yfinance's README, so **do not serve it to end users in a commercial deployment**; keep it as an internal validation signal.
- **SEBI:** if the product were to offer buy/sell recommendations to the public, SEBI (Research Analysts) Regulations could apply. v1 deliberately shows **risk analytics only, no recommendations**, with a disclaimer on every page.
- **Privacy:** only store email and alert preferences; DPDP Act 2023 hygiene (consent, deletion on request).

---

## 15. Deployment architecture and CI/CD

### 15.1 Deployment (single free host)

```mermaid
flowchart TB
    U(["Users"]) --> CFL["Cloudflare free plan<br/>DNS · CDN · basic WAF"]
    CFL -->|"Cloudflare Tunnel<br/>(no open inbound ports)"| CFD
    subgraph HOST["Host: Oracle Always Free VM or your own machine · Docker Compose"]
        CFD["cloudflared"] --> CAD["Caddy<br/>reverse proxy + TLS"]
        subgraph APPNET["app network"]
            WEBS["web (Next.js)"]
            APIS["api (FastAPI)"]
            KC["Keycloak"]
            ALS["alert worker"]
        end
        subgraph PIPE["pipeline network"]
            DGW["dagster-webserver"]
            DGD["dagster-daemon<br/>(schedules + sensors)"]
            DGR["dagster run workers<br/>(Docker run launcher)"]
            MLS["mlflow server"]
        end
        subgraph DATA["data (internal only)"]
            PGD[("PostgreSQL 16<br/>app + dagster + mlflow + keycloak DBs")]
            VK[("Valkey")]
            VOL[("Volumes<br/>lake Parquet · MLflow artifacts")]
        end
        subgraph OBSN["observability"]
            GRF["Grafana · Prometheus · Loki · Tempo"]
            GT["GlitchTip"]
            UK["Uptime Kuma"]
        end
        CAD --> WEBS
        CAD --> APIS
        CAD -->|"Keycloak / CF Access only"| DGW
        CAD -->|"Keycloak / CF Access only"| MLS
        CAD -->|"Keycloak / CF Access only"| GRF
        CAD --> KC
        APIS --> VK
        APIS --> PGD
        DGR --> PGD
        DGR --> VOL
        MLS --> VOL
        MLS --> PGD
    end
    DGR --> EXT["NSE / Yahoo"]
    ALS --> NOTIF["Telegram · Discord · SMTP email"]
    RST["restic nightly"] -.-> OFF[("Off-host backup<br/>B2 / R2 free tier or 2nd disk")]
    VOL -.-> RST
    PGD -.-> RST
```

### 15.2 CI/CD pipeline

```mermaid
flowchart LR
    PR["Pull request"] --> L["ruff · mypy · gitleaks"]
    L --> UT["Unit + property tests<br/>(look-ahead tests, stats tests)"]
    UT --> IT["Integration tests<br/>docker compose: PG, Valkey, Dagster"]
    IT --> GOLDEN["Golden-dataset regression<br/>(frozen data slice → expected outputs)"]
    GOLDEN --> SEC["pip-audit · Trivy"]
    SEC --> REV["Code review + merge to main"]
    REV --> BUILD["Build multi-arch images (amd64 + arm64)<br/>tag git sha · push GHCR"]
    BUILD --> APPROVE{"Manual approval<br/>(GitHub environment)"}
    APPROVE --> DEPLOY["SSH to host:<br/>docker compose pull && up -d"]
    DEPLOY --> SMOKE["Smoke tests · health checks"]
    SMOKE -- fail --> RB["Roll back to previous image tag"]
```

---

## 16. Failure modes and recovery

| Failure | Detection | Automatic response | Manual / recovery |
|---|---|---|---|
| NSE site down or blocking | Sensor timeout, HTTP 403/429 | Backoff; Yahoo provisional after cut-off | Re-run partition when NSE returns; restatement flow |
| NSE changes format | Pandera schema failure | Quarantine, alert | Patch parser; backfill partition |
| Wrong series (TRI vs price) | > 1% cross-source diff | Quarantine | Fix mapping; re-run |
| Historical restatement | Hash change on re-fetch | New `data_version`, downstream recompute, alert | Review impact on published outputs |
| Model fit fails or doesn't converge | Exception / convergence flag | Keep yesterday's parameters for that model, flag in UI | Investigate; adjust starting values |
| HMM label flip | Label-stability check | Block promotion | Re-align mapping |
| Bad champion promoted | Live breach rate / QLIKE alarm | Auto-rollback to previous champion version | Post-mortem |
| DB / container crash | Readiness probe, Uptime Kuma | Docker `restart: unless-stopped` | Restore from last `pg_dump` / restic snapshot |
| Host down (VM reclaimed, power cut) | Uptime Kuma (external) | — | Re-provision with Ansible on any machine, restore backups (RTO ≈ 2–4 h) |
| Holiday table missing a new holiday | "Missing trading day" alert on a real holiday | Hold, no bad publish | Update `ref.trading_calendar` |
| yfinance breaks (library) | Import / runtime errors | Validation step degraded to "unvalidated" | Pin or upgrade version |

All Dagster assets are **idempotent per partition**. Re-running date T overwrites silver/gold for T, and writes a new `data_version` if values changed. Published outputs are never deleted.

---

## 17. Repository structure (monorepo)

```
nifty-regime-platform/
├── packages/core/                  # pure Python domain library (no I/O); used by pipelines, API, notebooks
│   ├── calendar.py                 # trading calendar logic
│   ├── schemas.py                  # Pandera schemas
│   ├── features/                   # point-in-time feature functions
│   ├── models/
│   │   ├── regime/  hmm.py  msr.py  kmeans.py  labels.py  trend.py
│   │   ├── vol/     ewma.py  garch.py  har.py  lstm.py
│   │   └── risk/    hs.py  parametric.py  fhs.py  regime_mix.py
│   ├── evaluation/  walkforward.py  losses.py  dm.py  mcs.py
│   └── backtest/    kupiec.py  christoffersen.py  traffic_light.py  es_tests.py
├── pipelines/                      # Dagster code location
│   ├── assets/  ingestion.py  reconcile.py  features.py  inference.py  backtest.py  publish.py
│   ├── jobs.py  sensors.py  schedules.py  resources.py  checks.py
├── apps/
│   ├── api/                        # FastAPI (routers, deps, auth, cache, db models)
│   ├── web/                        # Next.js + TypeScript
│   └── alerts/                     # alert worker
├── research/                       # notebooks (import packages/core; read gold via DuckDB)
├── infra/
│   ├── ansible/    playbooks/{host,backup,deploy}.yml  inventory/
│   ├── compose/    compose.yaml  compose.prod.yaml  Caddyfile  .env.prod.enc (SOPS)
│   └── docker/     Dockerfile.*
├── tests/  unit/  property/  integration/  golden/  e2e/
├── docs/   adr/  runbooks/  system-design.md
├── .github/workflows/
└── pyproject.toml  uv.lock  Makefile
```

Principle: **`packages/core` is pure and deterministic** (DataFrame in, DataFrame out). Pipelines, API and notebooks are thin shells around it, so research results equal production results.

---

## 18. Testing strategy

| Level | What | Example |
|---|---|---|
| Unit | Every feature, model wrapper, stat test | Kupiec LR on known textbook cases; GK estimator vs hand calculation |
| **Look-ahead tests** (critical) | Feature/forecast for T must not change when data after T is appended or perturbed | Property test with `hypothesis`: shuffle and modify rows > T → outputs ≤ T identical |
| Property | Invariants | VaR_99 ≥ VaR_95; ES_97.5 ≥ VaR_97.5; regime probabilities sum to 1; variance > 0 |
| Golden | Frozen data slice (e.g. 2019–2021) → stored expected outputs | Catches silent numerical changes on library upgrades |
| Integration | Full Dagster run on compose stack with MinIO | Ingest → publish for 5 sample dates, including a holiday and a Muhurat session |
| Contract | OpenAPI schema fuzzing | Schemathesis on `/v1` |
| E2E | Playwright | Dashboard renders current regime and the provisional badge |
| Statistical sanity | Simulated data with known regimes and GARCH params | HMM recovers planted regimes; GARCH recovers α, β within tolerance |

---

## 19. Delivery roadmap

| Phase | Scope | Exit criteria | Rough effort |
|---|---|---|---|
| **P0 Foundation** | Repo, CI, compose stack, trading calendar, NSE + Yahoo ingestion, reconciliation, gold canonical 1999→today | DQ report for full history; first-date question settled | 2 weeks |
| **P1 Research core** | Features, HMM / MS / K-Means, vol models, VaR methods, walk-forward + all tests, notebooks | Model scoreboard + backtest report; 2008/2020 case studies out-of-sample | 3–4 weeks |
| **P2 Productionise pipeline** | Dagster assets, sensors, MLflow registry, promotion gates, nightly inference, publish to Postgres | 10 consecutive trading days published by SLA on staging | 2 weeks |
| **P3 Product** | FastAPI, Next.js dashboard, Keycloak auth, alerts | E2E tests green; UAT sign-off | 3 weeks |
| **P4 Harden & launch** | Provision free host with Ansible, Cloudflare Tunnel, observability, runbooks, security review, load test, restore drill | SLOs met for 4 weeks; legal check on data licensing | 2 weeks |
| v2 (later) | Intraday RV (needs a licensed intraday feed), sector indices, Bank Nifty, stress scenarios | — | — |

Total ≈ **12–13 weeks** for 1–2 engineers. P1 is the academic deliverable and stands on its own.

---

## 20. Open decisions and risks

| # | Item | Owner action |
|---|---|---|
| 1 | Confirm the first available full-OHLC date on niftyindices.com and Yahoo `^NSEI` | Run a one-off check in P0 (blocks the crisis-coverage claim) |
| 2 | NSE data licence for any public or commercial deployment | Legal / commercial check before P4 |
| 3 | Current niftyindices request limits and anti-bot behaviour | Measure in P0; if hostile, consider a licensed vendor feed |
| 4 | Dagster vs Prefect (industry news: Prefect announced intent to acquire Dagster Labs, July 2026; deal status unverified) | Re-check before committing; the asset design ports to either |
| 5 | Exact Acerbi-Szekely thresholds | Verify against the 2014 paper during P1 |
| 6 | Number of regimes (BIC may pick 2) | Accept data-driven K; UI supports 2–4 |
| 7 | Free-tier dependence (Oracle capacity, NSE blocking cloud IPs) | Keep option A (own machine + Cloudflare Tunnel) as a working fallback; everything is plain Docker Compose, so moving hosts takes hours, not weeks |

---

### Viewing the diagrams
The flowcharts use **Mermaid**. They render on GitHub/GitLab, in Notion, on mermaid.ai / mermaid.live (paste a block to edit it), and in VS Code with the *Markdown Preview Mermaid Support* extension.
