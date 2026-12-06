# Risk Backtesting (VaR/ES) and Data-Pipeline Orchestration for a Nifty 50 Regime/Volatility Project

## A1. VaR methods (HS, parametric, GARCH-filtered/FHS, regime-conditional) and ES / why FRTB moved to 97.5% ES

### Takeaway
Use at least four VaR models side by side: historical simulation, parametric (normal and Student-t), GARCH-filtered HS (FHS), and regime-conditional VaR (HMM state-specific mean/vol/quantile). Report ES next to each. Basel FRTB replaced 99% VaR with 97.5% ES because VaR ignores the size of losses beyond the threshold and underestimated risk in the global financial crisis (GFC). Under normality the two numbers nearly coincide. Under fat tails, ES is larger.

### Cited Findings
- The Basel Committee's revised market-risk framework (FRTB) replaces VaR with expected shortfall (ES), defined as the average of losses beyond the VaR threshold. The stated reason is that the GFC "revealed fundamental problems" with VaR estimation, which led to underestimated market risk. — [BIS d457 in brief (Jan 2019)](https://www.bis.org/bcbs/publ/d457_inbrief.pdf)
- Calibration: under normality, 99% VaR = μ+2.326σ and 97.5% ES = μ+2.338σ, which are almost equal. With heavier-than-normal tails, 97.5% ES can be considerably larger than 99% VaR. — [BPI, "Why is the FRTB ES calculation designed as it is?"](https://bpi.com/why-is-the-frtb-expected-shortfall-calculation-designed-as-it-is/); [Hull & White, Risk.net](https://www.risk.net/node/2375185)
- Basel III monitoring estimated that FRTB would raise weighted-average market-risk capital by 63.2% for Group 1 banks. — [BPI](https://bpi.com/why-is-the-frtb-expected-shortfall-calculation-designed-as-it-is/)
- Under FRTB, capital is set by ES, but backtesting is still done on VaR. Bank-wide backtesting uses 99% VaR over 250 days. Desk-level backtesting uses VaR at **both 97.5% and 99%** (most recent 12 months, equally weighted). — [BIS MAR32 chapter PDF](https://www.bis.org/committees/bcbs/basel-framework/81326/chapter.pdf)
- The arch library's documentation describes GARCH VaR as conditional mean + conditional volatility × a quantile of the standardized residuals. The quantile can come from the fitted density (parametric: normal or skew-t) or from the **empirical distribution of standardized residuals**, which is filtered historical simulation. arch also supports simulation and bootstrap forecasts. — [arch docs: Volatility Forecasting, Value-at-Risk section](https://arch.readthedocs.io/en/stable/univariate/univariate_volatility_forecasting.html)
- FHS recipe: standardized residual z_t = (r_t − μ_t)/σ_t. Take the empirical p-quantile q̂_p of z. Then VaR_{t+1} = −(μ_{t+1} + σ_{t+1}·q̂_p). — [Lafarguette workshop, Conditional VaR](https://romainlafarguette.github.io/fxinterventions/docs/Volatility-Modelling/workshop/04-Conditional%20Value%20at%20Risk.html); [arXiv 2601.12896](https://arxiv.org/pdf/2601.12896); MATLAB FHS version, which bootstraps residuals for multi-day VaR: [MathWorks](https://www.mathworks.com/help/econ/using-bootstrapping-and-filtered-historical-simulation-to-evaluate-market-risk.html)
- A 2026 arXiv preprint covers continuous HMMs with heavy-tailed emissions and **regime-conditional VaR** for equity returns. It is directly relevant prior art for the project's "VaR across regimes" design (only the title was seen in search, not reviewed). — [arXiv 2606.23492](https://arxiv.org/pdf/2606.23492)

### Inferences
- Practical arch usage: `res = arch_model(r*100, vol='GARCH', p=1, q=1, dist='t').fit(last_obs=...)`; `f = res.forecast(start=..., reindex=False)`; parametric VaR uses `res.distribution.ppf(q, res.params[-1:])`, and FHS uses `np.quantile(res.std_resid.dropna(), q)`. Scale returns by 100 for numerical stability. Fit only on data up to t, using `last_obs` or refitting in a loop, to avoid look-ahead.
- Regime-conditional VaR: after the HMM assigns the filtered (not smoothed) state probability at t, compute VaR from the mixture, or from the most-likely state's μ_k, σ_k and its t-quantile. Smoothed (forward-backward) probabilities use future data and will leak.
- Report ES at 97.5% alongside VaR 95%/99%. The FRTB example (99% VaR ≈ 97.5% ES under normality) is a good teaching point: on Nifty data, the empirical 97.5% ES should come out noticeably above the 99% VaR, which shows the fat tails.

### Gaps
- I could not open the arch docs page in full (one URL returned 404). The code idioms above come from my knowledge of the arch API and should be checked against the installed version.
- I did not retrieve the original FHS paper (Barone-Adesi, Giannopoulos & Vosper 1999).

## A2. Backtests: Kupiec POF, Christoffersen independence and conditional coverage, Basel traffic light, ES backtests

### Takeaway
Run Kupiec POF (LR ~ χ²(1)), Christoffersen independence (χ²(1)) and conditional coverage (sum, χ²(2)) on the exceedance indicator series for each model × confidence level × regime. Add the Basel traffic light at 99% over rolling 250-day windows. Add Acerbi-Szekely Z2 for ES. All of these tests have low power on short samples, which matters for per-regime splits.

### Cited Findings
- **Kupiec (1995) POF**, *Journal of Derivatives* 3:73–84. With N observations, x exceptions and p = 1 − confidence: LR_POF = −2 ln[ (1−p)^(N−x) p^x / ((1−x/N)^(N−x) (x/N)^x) ] ~ χ²(1). — [MathWorks VaR backtesting overview](https://www.mathworks.com/help/risk/overview-of-var-backtesting.html)
- **Kupiec TUFF (time until first failure):** LR = −2 ln[ p(1−p)^(n−1) / ((1/n)(1−1/n)^(n−1)) ] ~ χ²(1). — [MathWorks](https://www.mathworks.com/help/risk/overview-of-var-backtesting.html)
- **Christoffersen (1998)**, "Evaluating Interval Forecasts", *International Economic Review* 39(4):841–862. — [EconPapers](https://econpapers.repec.org/RePEc:ier:iecrev:v:39:y:1998:i:4:p:841-62). Independence test: count the transitions n00, n01, n10, n11. Set π0 = n01/(n00+n01), π1 = n11/(n10+n11) and π = (n01+n11)/(total). Then LR_ind = −2 ln[ (1−π)^(n00+n10) π^(n01+n11) / ((1−π0)^n00 π0^n01 (1−π1)^n10 π1^n11) ] ~ χ²(1). **Conditional coverage** LR_CC = LR_POF + LR_ind ~ χ²(2). — [MathWorks](https://www.mathworks.com/help/risk/overview-of-var-backtesting.html)
- Haas time-between-failures test: LR_TBF = LR_POF + Σ over all exception gaps, ~ χ²(x+1). — [MathWorks](https://www.mathworks.com/help/risk/overview-of-var-backtesting.html)
- Too *few* exceptions also counts as a failure (over-conservative model), and more than one test should be used. — [MathWorks](https://www.mathworks.com/help/risk/overview-of-var-backtesting.html)
- **Low power:** these tests "have low empirical power" in simulations. — [Univ. Copenhagen WP 15-18](https://www.economics.ku.dk/research/publications/wp/dp_2015/1518.pdf). Low power means inaccurate models may be accepted. — [Lopez, NY Fed Staff Report 33](https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr33.pdf)
- **Basel traffic light (current framework, MAR32.9 Table 1, 250 observations at 99%):** Green 0–4 exceptions, multiplier 1.50. Amber 5 → 1.70, 6 → 1.76, 7 → 1.83, 8 → 1.88, 9 → 1.92. Red ≥10 → 2.00 (the multiplier is added to any qualitative add-on per MAR33.44). Exceptions are counted on both actual and hypothetical P&L, and the greater count is used. — [BIS MAR32 chapter PDF](https://www.bis.org/committees/bcbs/basel-framework/81326/chapter.pdf)
- Zones are set from cumulative binomial probabilities: Red when the cumulative probability is ≥ 99.99%, Yellow when it is ≥ 95% and < 99.99%, Green otherwise. — [MathWorks](https://www.mathworks.com/help/risk/overview-of-var-backtesting.html)
- Desk-level FRTB rule: more than 12 exceptions at 99%, or more than 30 at 97.5%, in the last 12 months triggers the capital consequence. — [BIS MAR32](https://www.bis.org/committees/bcbs/basel-framework/81326/chapter.pdf)
- Banks "may also implement backtesting for confidence intervals other than the 99th percentile" (MAR32.13), so a 95% backtest is legitimate but sits outside the regulatory traffic light. — [BIS MAR32](https://www.bis.org/committees/bcbs/basel-framework/81326/chapter.pdf)
- **ES backtesting:** Acerbi & Szekely (MSCI, Dec 2014) propose three non-parametric ES tests (Z1, Z2, Z3). They argue that ES's lack of elicitability matters for model selection, not for model testing. — [MSCI white paper](https://www.msci.com/documents/10199/22aa9922-f874-4060-b77a-0f0e267a489b); [Risk.net reprint PDF](https://www.msci.com/documents/1296102/1636401/risk1214msci.pdf). Suggested three-zone thresholds for Test 2 are 0.7 and 1.8, as reported by a secondary source; verify against the original. — [arXiv 1709.01337](https://arxiv.org/pdf/1709.01337). VaR and ES are *jointly* elicitable (Fissler-Ziegel), which enables comparative scoring backtests. — [arXiv 1507.00244](https://ar5iv.arxiv.org/html/1507.00244). A Brazilian study found failures in the Acerbi tests in some settings. — [RBFin](https://periodicos.fgv.br/rbfin/article/download/72953/76319/168131)

### Inferences
- Python: no mainstream library ships Kupiec/Christoffersen. Write about 30 lines with `numpy` and `scipy.stats.chi2.sf`, and handle the edge cases x = 0 and n11 = 0 (0·ln0 = 0). `scipy.stats.binom.cdf(x, 250, 0.01)` reproduces the traffic-light boundaries. arch provides the forecasts, and statsmodels is useful for Ljung-Box on hits or for a DQ-test regression (Engle-Manganelli). Community repos such as [cfrm17/VaRModelKPI](https://github.com/cfrm17/VaRModelKPI) can serve as a cross-check.
- **Per-regime backtests:** a calm regime with about 600 days at 99% expects about 6 hits, and a crisis regime with about 150 days expects about 1.5 hits. Kupiec power at that size is negligible. Report hit rates with exact binomial p-values and confidence intervals, and pool across regimes for the formal LR tests. The traffic light is defined only for 250-day windows at 99%, so use rolling 250-day windows rather than one per regime.
- Partitioning hits by an ex-post regime label is fine for *diagnosis*. The VaR forecast itself must use only information available at t.

### Gaps
- The 1996 "plus factor" multipliers (3.40–3.85, Green = 3.00) are the classic textbook version. I could not open the 1996 BCBS document to confirm them. The current MAR32 table above (1.50–2.00) is verified.
- I did not extract the exact Z1/Z2 formulas from the MSCI paper.

## A3. Is "VaR estimates potential loss ... under normal market conditions" correct?

### Takeaway
The phrase is standard textbook wording, but it is imprecise and somewhat misleading for this project. VaR is a quantile of the forecast loss distribution at a confidence level over a horizon. It says nothing about losses beyond that quantile, and "normal market conditions" can be misread as "normally distributed returns" or as "only valid in calm regimes", which is the opposite of what a regime-conditional study tests.

### Cited Findings
- VaR's failure to capture tail magnitude, and its underestimation in the GFC, are the reasons Basel adopted ES. — [BIS d457](https://www.bis.org/bcbs/publ/d457_inbrief.pdf)
- 97.5% ES ≈ 99% VaR only under normality, and they diverge with fat tails. — [BPI](https://bpi.com/why-is-the-frtb-expected-shortfall-calculation-designed-as-it-is/)

### Inferences
- Suggested rewording: "VaR at confidence level α over horizon h is the loss threshold that is expected to be exceeded with probability (1−α), given the model and the information available at time t. It does not describe the size of losses beyond that threshold, which Expected Shortfall measures." Replace "normal market conditions" with "conditional on the model and current information", and add a note that stress losses are handled with ES and stress tests.

### Gaps
- I did not fetch a primary textbook source (e.g., Jorion) for the original "normal market conditions" phrasing.

## A4. Nifty 50 empirical facts: worst days, drawdowns, India VIX

### Takeaway
The synopsis figures are broadly right. 23 Mar 2020 was −12.98%, the worst day on record. 2008 peak-to-trough was about −60%. 2020 was about −38% on a closing basis and about −39.6% intraday. India VIX peaked at about 92.5 intraday in Nov 2008 and 86.63 on 24 Mar 2020. Several figures vary by source, depending on closing vs intraday prices, so compute them from your own data.

### Cited Findings
- Worst single-day falls (closing basis): 23-Mar-2020 −12.98% (−1,135 pts, close about 7,610); 17-May-2004 −12.24%; 24-Oct-2008 −12.20%; 21-Jan-2008 −8.70%; 12-Mar-2020 −8.30%; 16-Mar-2020 −7.61%; 11-Nov-2008 −6.66%; 10-Oct-2008 −6.65%. — [StableInvestor list](https://stableinvestor.com/2021/03/biggest-nifty-1-day-falls.html?noamp=mobile); [Business Standard 23-Mar-2020](https://business-standard.com/article/markets/market-live-markets-sensex-nifty-bse-nse-coronavirus-hdfc-ril-120032300127_1.html)
- Data-quality warning: TradeBrains gives the 23-Mar-2020 close as 7,160.25, which looks like a typo for 7,610.25. — [TradeBrains](https://tradebrains.in/top-5-times-nifty-and-sensex-crashed-up-to-13-in-a-single-day/)
- 2008 drawdown: peak about 6,357 (Jan 2008) to trough about 2,524 (Oct 2008), roughly −60%. Some sources cite about −57% to Mar 2009. Recovery took about 5 years (late 2013). — [VestAI](https://www.vestai.io/learn/indian-stock-market-during-crisis); [NISM blog](https://www.nism.ac.in/blog/lessons-from-bear-markets); [Freefincal](https://freefincal.com/nifty-crash/)
- 2020 drawdown: intraday high 12,430.50 (20 Jan 2020) to intraday low 7,511.10 (24 Mar 2020) is −39.6%. On closing levels it is about −38 to −38.5% (close 7,610.25 on 23 Mar). Nifty regained the high in Nov 2020. — [AngelOne](https://www.angelone.in/news/share-market/nifty-rallies-200-covid-fall-past-4-years); [BloombergQuint](https://www.bloombergquint.com/markets/from-12168-to-7511-back-mapping-the-niftys-journey-in-2020); [EquitiesIndia](https://equitiesindia.com/glossary/covid-market-crash-march-2020)
- India VIX: the all-time intraday high of 92.53 came in Nov 2008, with a 2008 closing peak of about 85.13. On 24 Mar 2020 VIX touched 86.63, above the 2008 *closing* peak. — [Business Standard](https://www.business-standard.com/amp/article/markets/covid-19-impact-india-vix-touches-86-63-level-breaches-2008-peaks-120032400788_1.html); [Business Standard, Mar 2020](https://www.business-standard.com/article/markets/india-vix-rises-to-highest-level-since-2008-crisis-as-fear-grips-markets-120031201406_1.html)
- NSE research working paper on India VIX: [NSE WP9](https://nsearchives.nseindia.com/research/content/res_WorkingPaper9.pdf)

### Inferences
- A −12.98% day is about 9–10 standard deviations under a typical unconditional daily σ of about 1.3–1.4%. That is effectively impossible under a normal distribution, and it makes the case for Student-t or FHS VaR. The σ value is my estimate; compute it from the data.
- Use the same price basis (close-to-close log returns) throughout. Intraday highs and lows will not match.
- India VIX history starts in 2008 (NSE launched the index in 2008), so a VIX feature truncates the sample. Verify the exact start date on NSE.

### Gaps
- I did not compute or verify kurtosis or exact drawdown figures from NSE primary data. Compute them in the project.
- The exact Nifty 2008 closing peak (6,287 vs 6,357) is unresolved. The figures differ on closing vs intraday basis.

## A5. Published Nifty VaR backtesting studies

### Takeaway
Little high-quality peer-reviewed work came up. There is one IJRASET review-style study (Nifty 50 and sectoral indices, Kupiec + Christoffersen, RiskMetrics/HS/GARCH at 95/99%), plus BRICS multi-index studies.

### Cited Findings
- IJRASET: backtests VaR with Kupiec and Christoffersen on the top 5 Nifty sectoral indices (Apr 2007–Mar 2017) and with RiskMetrics, HS and GARCH at 95%/99% on Nifty 50 and S&P 500. Models pass the statistical tests, but only a few pass loss-function tests. The authors are practitioners and students, so treat it as low authority. — [IJRASET](https://www.ijraset.com/fileserve.php?FID=27401)
- KTU (Lithuania) study: GARCH/TARCH VaR with Kupiec and Christoffersen on BRICS and developed indices. Whether India is included was unconfirmed. — [Inžinerinė Ekonomika](https://inzeko.ktu.lt/index.php/EE/article/view/30335/15910)

### Gaps
- No peer-reviewed regime-switching VaR backtest on Nifty was found in this pass. Searching SSRN or the RBI Occasional Papers is recommended.

## B1. Right-sized orchestration, validation, storage, tracking, dashboard

### Takeaway
For a student project, use a Python CLI plus a Makefile (or `just`), with cron or GitHub Actions for the daily pull. If the project needs to show orchestration, Prefect is the lightest real orchestrator and Dagster has the best local UI and asset model. Airflow is overkill. Use Pandera for validation, Parquet + DuckDB for storage, MLflow (local file backend) for experiment tracking, and Streamlit for the dashboard.

### Cited Findings
- Airflow running locally still needs a metadata DB, webserver, scheduler and worker, usually through Docker Compose, so setup is the steepest of the three. — [ZenML comparison](https://www.zenml.io/blog/orchestration-showdown-dagster-vs-prefect-vs-airflow); [DEV 2026 comparison](https://dev.to/datastackx/airflow-vs-prefect-vs-dagster-picking-the-right-orchestrator-in-2026-1ifb)
- Dagster: asset-centric, `dagster dev` local UI, strong unit-testing. Prefect: plain-Python decorators with minimal setup. — [ZenML](https://www.zenml.io/blog/orchestration-showdown-dagster-vs-prefect-vs-airflow); [Prefect vs Airflow (vendor)](https://prefect.io/compare/airflow)
- Industry change: Prefect announced it was acquiring Dagster Labs (reported July 2026). Sources disagree on whether the deal has closed, so check roadmap stability before committing. — [Dagster blog banner](https://dagster.io/blog/dagster-airflow); [tech-insider 2026](https://tech-insider.org/airflow-vs-dagster-vs-prefect-2026/)
- Pandera is lightweight, "non-invasive", and pandas/Polars-native. Great Expectations has a larger surface area (data docs, profiling) and needs more setup. — [Pandera GitHub discussion #598](https://github.com/unionai-oss/pandera/discussions/598); [KDnuggets](https://www.kdnuggets.com/?p=202980); [Posit validation libs 2025](https://opensource.posit.co/blog/2025-06-04_validation-libs-2025/)
- DuckDB queries Parquet directly without a load step. In one small benchmark it took 0.04s vs 0.73s for Postgres after loading (anecdotal). DuckDB is single-node and has no RBAC. Postgres is for transactional or multi-user use. — [PostHog DuckDB vs Postgres](https://posthog.com/blog/duckdb-vs-postgres); [MotherDuck (vendor)](https://motherduck.com/learn-more/duckdb-vs-postgres-embedded-analytics)

### Inferences
- Suggested layout: `data/raw/{source}/date=YYYY-MM-DD/*.parquet` (immutable) → `data/clean/nifty_daily.parquet` → `data/features/`. Query with DuckDB. Track `data/` with DVC (git-tracked `.dvc` pointers, local or Google Drive remote). Log each walk-forward run to MLflow with params (model, window, α), metrics (hit rate, LR_POF p-value, LR_CC p-value, traffic-light zone, QLIKE/MSE for vol), and artifacts (hit plot). Use Streamlit pages for regime timeline, VaR bands with exceptions, and the backtest table.
- Setup effort, roughly: Makefile+cron about 1 hour; Prefect about half a day; Dagster about 1 day; Airflow 1–2 days plus Docker. Pandera takes minutes, GE takes hours. These estimates are judgment, not sourced.

### Gaps
- I did not fetch the DVC or MLflow docs. Their roles here (data versioning; experiment tracking with a local `mlruns`) come from general knowledge.

## B2. Multi-source reconciliation (NSE / Yahoo / Kaggle)

### Takeaway
Make NSE the primary (authoritative) source. Use Yahoo (`^NSEI`) as the validation and fallback source, and Kaggle only to backfill history. Reconcile on date-aligned closes with explicit tolerances, log every disagreement, and never silently overwrite.

### Cited Findings
- Secondary sources disagree even on headline numbers: the 23-Mar-2020 close appears as 7,160 vs 7,610, and drawdowns differ on closing vs intraday basis. Automated cross-source checks are needed. — [TradeBrains](https://tradebrains.in/top-5-times-nifty-and-sensex-crashed-up-to-13-in-a-single-day/) vs [Business Standard](https://business-standard.com/article/markets/market-live-markets-sensex-nifty-bse-nse-coronavirus-hdfc-ril-120032300127_1.html)

### Inferences
- Pattern:
  1. Fetch all sources.
  2. Use Pandera schema checks: dtypes, OHLC ordering (low ≤ open, close ≤ high), close > 0, unique monotonic dates, NSE trading calendar.
  3. Outer-join on date. Flag where |close_NSE/close_Yahoo − 1| > 0.1% (0.05–0.25% is a reasonable band), plus missing dates and |daily return| > 15%, and check flagged days against known crash days.
  4. Resolve with priority NSE > Yahoo > Kaggle.
  5. Write a `reconciliation_report.parquet` with source, field, values, diff and resolution.
  6. Fail the pipeline if more than N unresolved breaks occur.
- Watch Yahoo's adjusted vs unadjusted values (an index has no dividends, but check `auto_adjust`), timezone and date-shift issues, and holidays. Version raw snapshots with DVC so results are reproducible.

### Gaps
- No authoritative source on tolerance thresholds for index-level reconciliation was found. The thresholds above are suggestions.

## B3. Walk-forward / rolling-origin evaluation design

### Takeaway
Use a rolling-origin loop. At each date t, refit (or refit every k days) on data ≤ t only. Fit scalers, HMMs and GARCH in-window. Use filtered, not smoothed, regime probabilities. Set gap = forecast horizon. Then forecast t+1 VaR and volatility and record the hit.

### Cited Findings
- Rolling features that include the current observation leak the target, and `rolling(center=True)` uses future data. Shift features. — [temporalcv common pitfalls](https://temporalcv.readthedocs.io/en/latest/guide/common_pitfalls.html)
- Set gap equal to the forecast horizon, e.g. a 5-day horizon gets gap = 5. — [temporalcv](https://temporalcv.readthedocs.io/en/latest/guide/common_pitfalls.html)
- Standardisation and Box-Cox parameters must be estimated on the training interval only. — [temporalcv](https://temporalcv.readthedocs.io/en/latest/guide/why_time_series_is_different.html)
- An expanding window suits stable data. A sliding window adapts to regime change but loses history if it is too short. — [temporalcv WalkForwardCV](https://temporalcv.readthedocs.io/en/latest/model_cards/walk_forward_cv.html)
- sklearn `TimeSeriesSplit` supports `gap`, `test_size` and `max_train_size`, but it does not make feature engineering leakage-safe. One source claims it has no gap support; that claim is outdated. — [temporalcv](https://temporalcv.readthedocs.io/en/latest/model_cards/walk_forward_cv.html); [evalml rolling-origin splitter](https://evalml.alteryx.com/en/stable/autoapi/evalml/preprocessing/data_splitters/time_series_split/index.html)

### Inferences
- Concrete design:
  - Initial window of 1,000 trading days (about 4 years). Daily one-step-ahead forecasts. Refit GARCH every day or every 5 days. Refit the HMM every 21–63 days. Label HMM states consistently across refits, e.g. by sorting states on volatility.
  - The out-of-sample period must include 2008 (if data start around 2000) and 2020.
  - Keep a final untouched hold-out year for model selection.
  - For realized-volatility targets built from future returns (e.g. the next 5-day RV), purge or embargo overlapping samples.
  - Compare against naive (EWMA/RiskMetrics λ = 0.94) and GARCH(1,1) baselines using QLIKE loss.

### Gaps
- No volatility-specific walk-forward reference was found in this pass. The design above combines generic time-series CV guidance with standard practice.
