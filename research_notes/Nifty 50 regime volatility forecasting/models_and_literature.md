# Nifty 50 Market Regime Detection and Volatility Forecasting: Models and Literature

## Regime detection methods: K-Means vs Gaussian HMM vs Markov-switching vs alternatives (GMM, jump models, Wasserstein k-means); choosing K, label switching, look-ahead bias, persistence

### Takeaway
A Gaussian HMM (hmmlearn) or a Hamilton-style Markov-switching model (statsmodels) is the standard choice for this project. Both model regime persistence through a transition matrix, which K-Means and GMM do not. Statistical jump models make the same idea explicit: K-Means plus a penalty on switching. Fit with several random restarts, choose K with BIC, relabel the states after every fit (for example by sorting on variance), and use only filtered or expanding-window probabilities in any out-of-sample test. Smoothed or Viterbi output uses the full sample.

### Cited Findings
- Hamilton (1989), "A New Approach to the Economic Analysis of Nonstationary Time Series and the Business Cycle", Econometrica 57(2):357-384, March 1989. The synopsis citation is correct. — IDEAS/RePEc record surfaced via search (no direct URL captured); [Hamilton, Regime-Switching Models (Palgrave entry)](https://econweb.ucsd.edu/~jhamilton/palgrav1.pdf)
- Rabiner (1989), "A tutorial on hidden Markov models and selected applications in speech recognition", Proceedings of the IEEE 77(2):257-286, Feb 1989, DOI 10.1109/5.18626. The synopsis citation is correct. — [IEEE Xplore](https://ieeexplore.ieee.org/document/18626); [dblp](https://dblp.org/rec/journals/pieee/Rabiner89)
- hmmlearn's tutorial warns that EM "will generally get stuck in local optima" and advises running `fit` "with various initializations and select the highest scored model". It also says EM may not converge in the given number of iterations. — [hmmlearn tutorial](https://hmmlearn.readthedocs.io/en/latest/tutorial.html)
- hmmlearn shows label switching directly: states in a refitted model "will have a different order than those in the generating model". — [hmmlearn tutorial](https://hmmlearn.readthedocs.io/en/latest/tutorial.html)
- hmmlearn `GaussianHMM` provides `aic(X)` and `bic(X)`. BIC = -2·logL + p·log(N); lower is better. The defaults are `n_iter=10`, `tol=0.01` and `random_state=None`. `n_iter=10` is low, so raise it. — [hmmlearn API](https://hmmlearn.readthedocs.io/en/latest/api.html)
- hmmlearn `decode` supports `"viterbi"` (most likely state sequence given all emissions) and `"map"` (forward-backward smoothing: the individually most likely state given all emissions). `predict_proba` returns posterior state probabilities. Both condition on the whole sequence passed in, so they introduce look-ahead if run on the full sample. — [hmmlearn API](https://hmmlearn.readthedocs.io/en/latest/api.html)
- statsmodels `MarkovRegression(endog, k_regimes, switching_variance=True)` is fitted by maximum likelihood. `fit(search_reps=20)` searches over random starting values, and the docs warn these models "can be often difficult to estimate". `smoothed_marginal_probabilities` use the full sample. `expected_durations` gives regime persistence from the transition matrix. The docs' own S&P 500 absolute-weekly-returns example finds a low-variance regime (σ² ≈ 0.35) and a high-variance regime (σ² ≈ 2.58). In a rate example, a 3-regime model was preferred by AIC/BIC (AIC ≈ 400 vs 481), but one transition probability was near zero with undefined standard errors, which signals over-parameterisation. — [statsmodels MarkovRegression example](https://www.statsmodels.org/stable/examples/notebooks/generated/markov_regression.html)
- Statistical jump models (Nystrup et al.; applied by Shu, Yu & Mulvey) cluster temporal features while adding a jump penalty λ. With λ = 0 the model reduces to plain K-Means, and a larger λ makes transitions less frequent. A sparse jump model (Nystrup et al. 2021) adds feature selection. The authors present JMs as a more robust alternative to Markov-switching models and stress the trade-off between accuracy and latency. — [Shu, Yu, Mulvey, arXiv 2402.05272](https://www.arxiv.org/pdf/2402.05272); [Dynamic Asset Allocation with Asset-Specific Regime Forecasts, arXiv 2406.09578](https://arxiv.org/pdf/2406.09578)
- Wasserstein k-means (Horvath, Issa & Muguruza) clusters the empirical return distributions of rolling windows rather than single points. It "greatly outperforms" the alternatives tested on MMD metrics, on both synthetic and real data. A later paper notes it is hard to run computationally for dimensions above 1. — [arXiv 2110.11848](https://arxiv.org/pdf/2110.11848); [arXiv 2306.15835](https://arxiv.org/pdf/2306.15835)
- Practitioner HMM regime work commonly uses three Gaussian states (bull, neutral, bear), chooses the state count by BIC and runs about 10 random restarts. — [WebSearch summary of arXiv HMM papers, e.g. arXiv 2605.27848](https://arxiv.org/pdf/2605.27848.pdf)

### Inferences
- K-Means and GMM treat each day independently. They produce "flickering" labels and need ad hoc smoothing, so use them only as baselines. GMM is roughly an HMM without the transition matrix. HMM and Markov-switching models give persistence and expected durations of 1/(1-p_ii) directly.
- Fix label switching after every refit with a deterministic rule, such as ordering states by estimated variance (state 0 = lowest vol).
- For the descriptive part (dating 2008 and 2020), smoothed probabilities are fine. For any trading or forecasting use, refit on expanding windows and use the filtered probability at t, or the last-day posterior of a fit on data up to t. Never use full-sample Viterbi or smoothed labels as features.
- BIC tends to pick 2–3 regimes for daily equity index returns. With four or more regimes, check for near-zero transition probabilities or tiny regimes as a sign of over-fitting.

### Gaps
- No primary source fetched that compares HMM, K-Means and GMM head-to-head on Nifty with a common metric.
- The hmmlearn docs do not explicitly state that `predict_proba` uses forward-backward over the whole sequence; this is inferred from the `"map"` decoder description. The statsmodels notebook does not show `filtered_marginal_probabilities`, although the attribute exists in the results API (not verified here).

## Published regime studies on Nifty 50 / Indian markets and the regimes/dates found

### Takeaway
Peer-reviewed Nifty-specific HMM studies are scarce. The Indian literature mainly uses Markov-switching AR, VAR, VECM or GARCH models. These consistently find a persistent bull or low-volatility regime and bear or high-volatility regimes around the 2008 GFC, the 2010 euro crisis and the March 2020 COVID crash. This is a genuine gap the project can fill.

### Cited Findings
- Ahmad and Bandi (2011, MPRA 37174), "Identifying regime shifts in Indian stock market: A Markov switching approach". Their MS(2)-AR(2) model finds bull and bear regimes. The bull regime is highly persistent, and bear phases coincide with the 2008 US sub-prime crisis and the 2010 European debt crisis. The authors conclude the Indian market is sensitive to external shocks. The index and sample are not visible on the abstract page. — [MPRA](https://mpra.ub.uni-muenchen.de/37174/)
- Badge, "Capturing Fat Tails and Regime Shifts in Indian Stock Returns: Evidence from EGARCH and Hidden Markov Models" (IAENG Int. J. Applied Math 55(10)). It combines EGARCH(1,1) with Student-t errors and a 3-regime HMM, and interprets the transition probabilities for risk management. The paper states the Indian market is largely unstudied in regime-based volatility modelling using high-frequency data. — [IAENG IJAM](https://www.iaeng.org/IJAM/issues_v55/issue_10/IJAM_55_10_18.pdf) (the PDF could not be fetched because of an SSL error; details come from search snippets)
- A Markov-switching VAR study (Emerging Markets Finance & Trade, 2020) found negative returns and significantly higher volatility during the COVID-19 outbreak than during the demonetisation and GST phases. — [WebSearch snippet; PMC9756004](https://pmc.ncbi.nlm.nih.gov/articles/PMC9756004) (attribution to this exact URL not fully confirmed)
- Chaudhuri and Kumar (2015), "A Markov-Switching Model for Indian Stock Price and Volume". A two-regime MS-VECM on weekly data gives a good characterisation of the Indian market. — [British Library record](https://eld.bl.uk/catalog/100065427602_0x000001)
- A 2023 herding study on the S&P BSE 500 (2009–2023) identifies three regimes: high, low and extremely volatile. — [Colombo Business Journal 2023](https://mgmt.cmb.ac.lk/cbj/wp-content/uploads/2024/07/3.-CBJ-2023-FIN-3-V15I1-Regime-Dependent-Volatility.pdf)
- Chakrabarti (2022, Springer) applies Markov switching to Indian currency exposure (Jan 1999–Jul 2020) and finds that the exposure varies across regimes. — [Springer](https://link.springer.com/10.1007/978-981-16-7668-0_12)
- Chittineni applies Markov regime switching to India VIX. — [AgEcon Search](https://ageconsearch.umn.edu/record/285116/files/Chittineni.pdf)
- Thenmozhi and Chandra (NSE Working Paper 9) find Nifty returns are negatively related to changes in India VIX. India VIX is computed from near-term ATM Nifty options. — [NSE WP9](https://nsearchives.nseindia.com/research/content/res_WorkingPaper9.pdf)
- Non-peer-reviewed Nifty HMM material includes a MarketCalls Gaussian HMM tutorial on ^NSEI (Yahoo, 10 years) and a Hugging Face 5-state HMM plus ensemble predictor. Neither is suitable as academic evidence. — [MarketCalls](https://www.marketcalls.in/python/introduction-to-hidden-markov-models-hmm-for-traders-python-tutorial.html); [Hugging Face](https://huggingface.co/Prateek2001/nifty50-ensemble-predictor)

### Inferences
- The model's regimes should be validated against known stress episodes: 2008 GFC (Nifty fell more than 50% in 2008), the 2010–11 euro crisis, the 2015–16 China/commodity sell-off, and the 2020 COVID crash (March 2020 market-wide circuit breakers). A sensible face-validity test is whether the high-vol state switches on in Sep–Oct 2008 and Mar 2020.

### Gaps
- No sources found that give exact regime start and end dates for Nifty from a peer-reviewed HMM study. Ahmad and Bandi's dates require the full PDF.
- The Badge paper's sample period and dates could not be read because the PDF fetch failed.

## Volatility forecasting models and the India evidence; verification of Mahajan, Thakan & Malik (2022)

### Takeaway
Mahajan et al. (2022) does conclude that asymmetric GARCH (EGARCH and TARCH) is slightly better than GARCH(1,1), and that GARCH models slightly outperform LSTM. However, the series modelled is **India VIX**, an implied-volatility index, not Nifty realized volatility. The synopsis should state this precisely. Global evidence favours asymmetric GARCH for equity indices (Hansen & Lunde 2005) and HAR-RV as the realized-vol benchmark. India-specific HAR work is old (Pandey 2003; Kumar 2010). No peer-reviewed GARCH-LSTM hybrid for Nifty index volatility was found for 2024–2026.

### Cited Findings
- Mahajan, Thakan & Malik (RGIPT), "Modeling and Forecasting the Volatility of NIFTY 50 Using GARCH and RNN Models", Economies 10(5):102, 2022. Their findings:
  - They use India VIX as the measure of Nifty 50 volatility.
  - They find asymmetry and a leverage effect in EGARCH(1,1).
  - EGARCH(1,1) and TARCH(1,1) forecast "slightly better" than GARCH(1,1).
  - GARCH models "slightly outperform" LSTM.
  - Both model types predict the direction of volatility equally well, but GARCH is more accurate on the level.

  The claim in the brief is therefore essentially correct. Note that the abstract groups EGARCH and TARCH together as better, rather than singling out EGARCH as best. — [IDEAS/RePEc abstract](https://ideas.repec.org/a/gam/jecomi/v10y2022i5p102-d804553.html); [MDPI](https://www.mdpi.com/2227-7099/10/5/102)
- Bollerslev (1986), "Generalized Autoregressive Conditional Heteroskedasticity", J. Econometrics 31(3):307-327. The synopsis citation is correct. — [MathWorks bibliography](https://www.mathworks.com/help/econ/bibliography.html); [scan of first page](https://www.scribd.com/document/672010644/bollerslev-1986)
- Hansen & Lunde (2005, J. Applied Econometrics 20(7):873-889) compared 330 ARCH-type models using the SPA test. GARCH(1,1) was not beaten on DM/USD exchange rates, but was "clearly inferior" to leverage-effect models on IBM stock (realized-variance proxy). This is the key justification for EGARCH/GJR on equity indices. — [Hansen & Lunde PDF](https://www.bauer.uh.edu/rsusmel/phd/HansenLunde_Garch.pdf); [EconPapers](https://econpapers.repec.org/RePEc:jae:japmet:v:20:y:2005:i:7:p:873-889)
- Corsi (2009), "A Simple Approximate Long-Memory Model of Realized Volatility" (HAR-RV), J. Financial Econometrics 7(2):174-196. It regresses RV on daily, weekly and monthly RV components and is the standard RV benchmark. — [Corsi 2009 PDF](https://statmath.wu.ac.at/~hauser/LVs/FinEtricsQF/References/Corsi2009JFinEtrics_LMmodelRealizedVola.pdf)
- Parkinson (1980), J. Business 53(1):61-65, proposes a high-low range estimator that is much less noisy than squared returns and assumes zero drift. Garman & Klass (1980), J. Business 53(1):67-78, use OHLC and are even more efficient. — [Univ. of Stirling](https://www.stir.ac.uk/research/hub/file/1902566); [Molnar paper](https://www.phys.sinica.edu.tw/~socioecono/econophysics2010/pdfs/MolnarPaper.pdf)
- Kumar (2010, J. Industrial Engineering & Management, open access) applies HAR and log-HAR to S&P CNX Nifty realized volatility. Adding realized bipower variation improves forecasts. — [JIEM](https://jiem.org/index.php/jiem/article/view/114)
- Pandey (IIM Ahmedabad working paper 2003-08-03) built Nifty realized volatility from 5-minute returns (1999–2001). Conditional volatility (GARCH-type) models forecast weekly and monthly RV "extremely poorly", while some extreme-value (range) estimators did better. — [IIMA WP](https://iima.ac.in/sites/default/files/rnpfiles/2003-08-03ajaypandey.pdf)
- A 2022 IEEE conference paper on three NSE stocks found:
  - EGARCH was best for the banking stock.
  - GJR-GARCH was best for the IT and pharma stocks.
  - LSTM did relatively better on pharma.

  — [search summary; arXiv/IEEE listing](https://arxiv.org/abs/2210.02126?context=cs) (exact venue not confirmed)
- Gupta, George & Chanti (IEEE, 2025) studied five Nifty 50 stocks (2020–2023). An LSTM+RNN hybrid had the lowest MAE/RMSE, and early GARCH-hybrid trials overfit. — [WebSearch summary](https://archives.christuniversity.in/items/show/26137) (URL attribution uncertain; verify)
- Outside India, nonlinear regime-switching HAR variants (THAR, STHAR) consistently beat linear HAR for S&P 500 RV (Federal Reserve FEDS 2025-061). — [FRB FEDS 2025-061](https://www.federalreserve.gov/econres/feds/files/2025061pap.pdf)

### Inferences
- The project's design can be framed as novel relative to Mahajan et al.: it forecasts Nifty **realized/range-based** volatility (Parkinson or Garman-Klass from daily OHLC, since free Nifty intraday data is hard to get) rather than India VIX. India VIX can serve as a regressor or a comparison series.
- A regime-conditioned HAR or GARCH (for example, HAR with HMM-state dummies) links the two halves of the project and has support in the THAR/STHAR results.
- Recommended model set:
  - Benchmarks: historical or EWMA volatility and GARCH(1,1).
  - Asymmetric GARCH: GJR and EGARCH with Student-t errors.
  - Realized-vol model: HAR on Garman-Klass RV.
  - Neural model: LSTM, optionally as a hybrid fed GARCH or HAR forecasts as inputs.
- The `arch` Python package covers GARCH, EGARCH and GJR (via `o=1`), Student-t errors and rolling forecasts. HAR can be estimated by OLS in statsmodels.

### Gaps
- The full text of Mahajan et al. could not be fetched (MDPI returned 403). Their exact sample period, loss metrics (likely RMSE/MAE/MAPE) and LSTM configuration are unverified.
- No 2023–2026 peer-reviewed paper was found forecasting Nifty 50 index realized volatility with LSTM or GARCH-LSTM hybrids. The search was limited and Scopus/SSRN were not checked.
- The `arch` library documentation was not fetched in this session.

## Correct forecast target and loss functions (QLIKE vs MSE, Patton 2011), Diebold-Mariano, MAPE

### Takeaway
Evaluate against a realized-variance proxy. Use Garman-Klass or Parkinson from OHLC, or 5-minute RV if available, rather than raw squared returns, which are unbiased but very noisy. Rank models with MSE and QLIKE, the only common losses that are robust to proxy noise (Patton 2011). Test differences with Diebold-Mariano, or use the MCS/SPA test for many models. MAPE is not proxy-robust and should be reported, if at all, as a secondary metric.

### Cited Findings
- Patton (2011), "Volatility forecast comparison using imperfect volatility proxies", J. Econometrics 160(1):246-256, DOI 10.1016/j.jeconom.2010.03.034. Among common loss functions, only MSE and QLIKE give rankings robust to noise in a conditionally unbiased proxy. "Non-robust" losses can produce perverse rankings even with good proxies. — [EconPapers](https://econpapers.repec.org/RePEc:eee:econom:v:160:y:2011:i:1:p:246-256); [Patton NBER draft](https://www.nber.org/~confer/2006/si2006/efww\patton.pdf); [arXiv 2110.01189 summary](https://arxiv.org/pdf/2110.01189)
- In the Patton & Sheppard simulations, QLIKE has the greatest power among the robust losses for rejecting inferior forecasts. — [Oxford ORA (Patton & Sheppard)](https://ora.ox.ac.uk/objects/uuid:474e796d-5656-4e6b-94d3-b10125785fc5/files/mba0ba07178c0b21e3528d52e99430bd0)
- QLIKE is asymmetric: it penalises under-prediction more heavily than over-prediction. — [arXiv 2110.01189](https://arxiv.org/pdf/2110.01189) (secondary source)
- Range-based estimators (Parkinson; Garman-Klass) are much less noisy than squared daily returns. — [Molnar](https://www.phys.sinica.edu.tw/~socioecono/econophysics2010/pdfs/MolnarPaper.pdf)
- In a replication of Hansen & Lunde, whether the SPA test rejects GARCH(1,1) depends on the RV proxy. With coarse intraday proxies p ≈ 0.07–0.08; with finer proxies p < 0.05. This shows that proxy quality affects inference. — [forecastdom vignette](https://ftp.fau.de/cran/web/packages/forecastdom/vignettes/hl2005-spa-garch.html) (secondary)

### Inferences
- Formulas, using σ̂² as the forecast and RV as the proxy:
  - QLIKE = RV/σ̂² − log(RV/σ̂²) − 1
  - MSE = (RV − σ̂²)²
- Compute both losses in **variance** units, not standard-deviation units. Patton's robustness applies to variance forecasts.
- MAPE is not in Patton's robust family. It also blows up when RV is near zero, so it is inappropriate as the primary metric. This matters because Mahajan et al.-style comparisons that rely on RMSE/MAPE on VIX levels are not proxy-robust model rankings.
- Use the Diebold-Mariano test with HAC variance (use the Harvey-Leybourne-Newbold small-sample correction for multi-step horizons) on the loss differentials between pairs of models. With six or more models, prefer the Model Confidence Set or SPA test to avoid data snooping.

### Gaps
- Diebold & Mariano (1995), "Comparing Predictive Accuracy", J. Business & Economic Statistics 13(3):253-263, is the standard citation but was not verified by search in this session.

## LSTM pitfalls: leakage, scaling, walk-forward validation, small-sample overfitting

### Takeaway
LSTM results on about 4,000 daily Nifty observations are fragile, and published "LSTM beats GARCH" results often come from leakage. Examples are scalers fitted on the full sample, random train/test splits, using smoothed HMM regimes or centred rolling volatility as features, and targets that overlap the input window. Use strictly chronological walk-forward evaluation with all preprocessing fitted inside each training fold. Compare against GARCH and HAR under the identical protocol and losses.

### Cited Findings
- In the Mahajan et al. Nifty/India VIX study, LSTM was slightly worse than GARCH on level accuracy and equal on direction. — [IDEAS/RePEc](https://ideas.repec.org/a/gam/jecomi/v10y2022i5p102-d804553.html)
- Gupta et al. (2025) report overfitting in early GARCH-hybrid trials on Nifty stocks. — [WebSearch summary](https://archives.christuniversity.in/items/show/26137) (verify)
- HAR is a strong, simple benchmark: it is "the workhorse" of realized-vol forecasting because of consistently good performance. A forecasting paper titled "Can Anything Beat The Benchmark?" re-examines this. — [Corsi 2009](https://statmath.wu.ac.at/~hauser/LVs/FinEtricsQF/References/Corsi2009JFinEtrics_LMmodelRealizedVola.pdf); [arXiv 2506.07928](https://arxiv.org/pdf/2506.07928)

### Inferences
These points are practical guidance drawn from the findings above and standard ML practice; no single primary source was fetched for them.
- Fit `MinMaxScaler` or `StandardScaler` on the training window only, then transform the validation and test sets. Refit the scaler at each walk-forward step.
- Use `TimeSeriesSplit` or an expanding or rolling origin. Never shuffle across time.
- For an h-day-ahead RV target, leave a gap of at least h days between the end of the training data and the first test target (purging). This prevents overlapping-window leakage.
- Regime features must be computed causally: filtered probabilities from a model refit on data up to t.
- Keep the LSTM small (1 layer, 16–64 units). Use dropout and early stopping on a chronological validation split. Run 5–10 seeds and report the mean and spread.
- Model log-RV, which is closer to Gaussian, or volatility, not raw prices.
- Report QLIKE and MSE together with DM tests against HAR and GJR-GARCH.

### Gaps
- No primary peer-reviewed source was retrieved in this session that quantifies the effect of leakage on LSTM volatility results for Indian data. These recommendations are standard practice, not cited evidence.
