# Historical Nifty 50 Index Data Sources and Data-Quality Differences

Scope: daily OHLC(V) for the Nifty 50 index from NSE/niftyindices.com, Yahoo Finance (^NSEI via yfinance) and Kaggle, plus alternatives and how to reconcile them. Researched December 2026. yfinance was not installed in the research environment, so no live pull was run. Every Yahoo-specific date and field claim below is therefore unverified until someone runs `yf.Ticker("^NSEI").history(period="max", auto_adjust=False)`.

## 1. Yahoo Finance ^NSEI (yfinance)

### Takeaway
^NSEI is easy to pull but is a secondary, unofficial series. I found no primary source for its first date (the commonly cited ~Sept 2007 start is unconfirmed). Index volume is not a real traded quantity. yfinance has had repeated rate-limit breakages in 2025, and Yahoo's terms restrict use to personal, non-commercial purposes.

### Cited Findings
- yfinance lists NIFTY 50 as ticker `^NSEI`; tutorials fetch it with `history()` and a start date — [Marketcalls](https://www.marketcalls.in/python/mastering-yfinance-the-ultimate-guide-to-analyzing-stocks-market-data-in-python.html); [Medium (T. Ekawade)](https://medium.com/@TejasEkawade/getting-indian-stock-prices-using-python-19f8c83d2015)
- **Volume:** the NIFTY 50 is a benchmark index, not an exchange-traded security, so it has no traded volume or OI of its own. Broker feeds return 0 volume for the index — [Kite forum: "Volume 0 for historical data pull on Nifty 50"](https://kite.trade/forum/discussion/6918/volume-0-for-historical-data-pull-on-nifty-50); [Kite forum: Volume Zero for NIFTY](https://kite.trade/forum/discussion/comment/6353/). Fyers reports index volume data only from 1 Jul 2025 — [Fyers community](https://fyers.in/community/t/apiv3-historical-data-doesnt-return-volume-column-data/22762).
- **Rate limiting and breakages, 2025:** `YFRateLimitError` ("Too Many Requests") was reported on `yf.download('^GSPC')` in v0.2.57 — [yfinance #2422](https://github.com/ranaroussi/yfinance/issues/2422). The bug persisted across v0.2.57–0.2.59 — [#2480](https://github.com/ranaroussi/yfinance/issues/2480). One block lasted more than 24 hours, and PR #2430 did not fully fix it — [Discussion #2431](https://github.com/ranaroussi/yfinance/discussions/2431). The error was still occurring after upgrading to 0.2.54 — [#2297](https://github.com/ranaroussi/yfinance/issues/2297). Similar reports exist on [QuantConnect](https://www.quantconnect.com/forum/discussion/18702) and [Quantra](https://quantra.quantinsti.com/community/t/yfratelimiterror/26462). A suggested user-agent fix reportedly worked for stocks but not for index tickers (Reddit, unverified). yfinance-cache was suggested as a way to cut request volume.
- **Terms:** yfinance is "not affiliated, endorsed, or vetted by Yahoo". The README says the Yahoo Finance API is "intended for personal use only" and refers users to Yahoo's terms of use for their rights to the data — [yfinance README](https://raw.githubusercontent.com/ranaroussi/yfinance/main/README.md); [PyPI](https://pypi.org/project/yfinance/1.4.0/). A competing vendor's summary says Yahoo's API terms bar earning income from the APIs without written permission, that Yahoo may discontinue the APIs at any time, and that yfinance's Apache licence covers the code, not the data — [Massive vs yfinance](https://massive.com/compare/massive-vs-yfinance) (a competitor's claim; check it against Yahoo's own terms).
- Note that yfinance had reached v1.x on PyPI by 2026 — [PyPI yfinance 1.4.0](https://pypi.org/project/yfinance/1.4.0/).

### Inferences
- **Adj Close:** for a price index with no splits or dividends applied to the ticker, Adj Close should equal Close. Dividends are captured only in the TRI from niftyindices (section 2), not in ^NSEI. Verify this with `(Close != Adj Close).sum()`. If any rows differ, treat that as a data artefact.
- Do not use ^NSEI Volume as a feature. It is either 0/NaN or a vendor-specific aggregate with no exchange definition. Proxies are constituent turnover from the bhavcopy, or Nifty futures volume.
- For a reproducible academic pipeline, pull once, cache the raw CSV with a download timestamp and the yfinance version, and never re-pull silently. Yahoo history can be revised and the library breaks periodically.

### Gaps
- The exact first date of ^NSEI on Yahoo (the ~17 Sep 2007 claim) is not confirmed by any source I found. A one-line yfinance check settles it.
- I found no documented Yahoo-specific ^NSEI errors (stale bars, wrong values). Discrepancy reports exist mainly for broker feeds (section 5).
- I did not retrieve Yahoo's current Terms of Service directly.

## 2. NSE India / niftyindices.com (official)

### Takeaway
niftyindices.com (NSE Indices Ltd) is the authoritative source. The base date is 3 Nov 1995 with a base value of 1000. Downloadable price-index OHLC history is commonly reported to start around 1999 (I did not verify this on the live site), and the TRI starts 30 Jun 1999. There is no official API. The web endpoints sit behind Cloudflare and cookies and cap each request at about one year or less. nsepy is dead; jugaad-data, nselib and nsepython are the community scrapers.

### Cited Findings
- **Base:** base date 3 Nov 1995, base value 1000 — [Nifty 50 factsheet](https://www.niftyindices.com/Factsheet//ind_nifty50.pdf); [NSE archives factsheet](https://archives.nseindia.com/content/indices/ind_nifty50.pdf); [RBI Handbook table](https://website.rbi.org.in/documents/d/rbi/181t_hbs-2024-25_29082025-21). Methodology: [Nifty 50 whitepaper 2026](https://niftyindices.com/docs/default-source/indices/nifty-50/nifty-50-whitepaper_2026.pdf); [25 Years Journey of Nifty50](https://archives.nseindia.com/content/indices/25_Years_Journey_of_Nifty50_2022-01.pdf).
- **TRI:** Total Returns Index values are available from 30 Jun 1999, per the NSE whitepaper (reported via search snippet of [whitepaper 2024](https://www.niftyindices.com/docs/default-source/indices/nifty-50/nifty-50-whitepaper-2024.pdf); the PDF timed out on direct fetch). NSE's Nifty 50 page lists TRI among its historical data options — [NSE Nifty 50 underlying info](https://www.nseindia.com/static/products-services/equity-derivatives-underlying-information-nifty-50).
- **Download page:** a form where you pick index type, index and period — [niftyindices Historical Data Reports](https://niftyindices.com/reports/historical-data). The same page also offers P/E, P/B and dividend yield history, which freefincal repackages — [freefincal](https://freefincal.com/?p=18469).
- **Endpoints and limits (unofficial):**
  - Price OHLC: POST `/Backpage.aspx/getHistoricaldatatabletoString`
  - TRI: POST `/Backpage.aspx/getTotalReturnIndexString`
  - Both take a `cinfo` JSON with `startDate` and `endDate` (DD-Mon-YYYY) and return `HistoricalDate` plus OPEN/HIGH/LOW/CLOSE.
  - niftyindices is Cloudflare-protected (one library uses `cloudscraper`), and NSE archives need session cookies.
  - Sending requests faster than about 1 per second can trigger HTTP 403s or IP blocks. There is no official public API.
  - Index data is "typically available from 1999", trading days only.
  - Source: [indian-market-data docs](https://nikhilsuthar.github.io/indian-market-data/data-sources.html)
- **Range cap:** requests are limited to 365 days. One guide found the endpoint returned only about 50 days for a 90-day request and therefore chunks in about 40-day windows — [Unofficed nsepython course](https://unofficed.com/courses/mastering-algotrading-beginners-guide-nsepython/lessons/how-to-download-historical-data-from-nse-using-python/). Download year by year and stitch — [TradingQnA](https://tradingqna.com/t/nifty-historical-data/84424). These sources date from about 2021–23 and are unofficial.
- **Daily index file:** NSE archive `ind_close_all_{ddmmyyyy}.csv` gives a daily close for all indices — [indian-market-data docs](https://nikhilsuthar.github.io/indian-market-data/data-sources.html).
- **Libraries:**
  - nsepy: the maintainer has stopped maintaining it, and it will stop working when NSE's old site shuts — [nsepy GitHub](https://WWW.GITHUB.COM/swapniljariwala/nsepy).
  - jugaad-data: supports the new NSE site, includes index data and has a built-in cache — [PyPI jugaad-data](https://pypi.org/project/jugaad-data).
  - Blogs suggest nselib as the fallback when jugaad's index fetch fails — [Medium](https://medium.com/@TejasEkawade/getting-indian-stock-prices-using-python-19f8c83d2015).
  - nsepython has an index-history function that calls niftyindices endpoints — [nsepython source mirror](https://huggingface.co/spaces/eshan6704/backend/blob/main/nsepython.py).
  - Some nsepy functions, such as VIX history, had no endpoint on the new NSE site — [Unofficed nsepy docs](https://unofficed.com/nse-python/documentation/nsepy).

### Inferences
- The price-index OHLC from niftyindices should be the ground truth for an academic dataset. Download it manually as CSV per year (or scrape politely) and archive the raw files.
- Nov 1995–mid 1999 may be available as close-only or not at all, depending on the endpoint. Regime models needing OHLC (range-based volatility estimators such as Parkinson or Garman-Klass) should probably start in 1999 or later. Early-year opens may equal the previous close or the close itself; check for O=H=L=C rows.
- The TRI is the right series if total-return regimes matter. The price index is standard for volatility work.

### Gaps
- I found no official NSE statement of the terms of use or redistribution rights for niftyindices downloads. The site's T&C page was not retrieved. Assume redistribution of raw data is not permitted: share code plus derived results, not raw CSVs.
- The exact start date of OHLC (as opposed to close-only) history on niftyindices is not confirmed.
- Whether the current live endpoint still caps requests at 365 days (as of Dec 2026) is unverified.

## 3. Kaggle Nifty 50 datasets

### Takeaway
The best-known Kaggle set (Rohan Rao) is mostly constituent stock data from 2000 to 30 Apr 2021 and is stale. Minute-level index data exists (debashis74017, 2015 onward), but its date range is inconsistently described. Licences must be checked on each page: Kaggle pages did not render for fetching, and the Baselight mirror shut down in 2026.

### Cited Findings
- **"NIFTY-50 Stock Market Data (2000–2021)"** by rohanrao ([Kaggle](https://www.kaggle.com/datasets/rohanrao/nifty50-stock-market-data)): day-level pricing and trading data for NIFTY-50 *stocks* from NSE, 1 Jan 2000 to 30 Apr 2021 — [Baselight mirror via search snippet](https://baselight.app/u/kaggle/dataset/rohanrao_nifty50_stock_market_data). Downstream projects use it as a source — [GitHub ds-brx](https://github.com/ds-brx/Time-series-analysis-project). Its licence was not visible in any source I reached.
- **"NSE – Nifty 50 Index Minute Data (2015 to 2024)"** by debashis74017: 1-min index OHLC plus a volume column, described as "Weekly Updated", about 909k rows — [Baselight mirror](https://baselight.app/u/kaggle/dataset/debashis74017_nifty_50_minute_data). The same author's Nifty Bank set describes coverage of Jan 2015 to Jan 2022 — [Baselight](https://baselight.app/u/kaggle/dataset/debashis74017_nifty_bank_minute_data). The two descriptions conflict, so check the actual files.
- Other Kaggle and related sets: "Nifty-50 Stocks Dataset (2010–2021)" (setseries, no licence shown) — [Baselight](https://baselight.app/u/kaggle/dataset/setseries_nifty50_stocks_dataset20102021); Nifty futures (yashkmd, to Apr 2023) — [Baselight](https://baselight.app/u/kaggle/dataset/yashkmd_nifty_historical_futures_updated_apr_2023); NSE stocks database (ramamet4) — [Baselight](https://baselight.app/u/kaggle/dataset/ramamet4_nse_stocks_database).
- Academic alternatives with DOIs: Mendeley "Daily log returns of the NIFTY 50 index" — [Mendeley tm2kzgf3gd](https://data.mendeley.com/datasets/tm2kzgf3gd/1); "NSE Nifty 50 Daily Closing Prices" — [Mendeley gydk6c4mbt](https://data.mendeley.com/datasets/gydk6c4mbt); [Zenodo 10899828](https://zenodo.org/records/10899828).
- The Baselight mirror announced its shutdown on 7 Jul 2026 (Finisterra team joining Chainalysis), so mirror links may die — [baselight.ai](https://baselight.ai/u/kaggle/dataset/rohanrao_nifty50_stock_market_data).

### Inferences
- Kaggle is useful as a third, independent cross-check, or for intraday realised-volatility features (minute data). It should not be the primary daily index source: it is stale, third-party compiled and of unclear provenance.
- An index series can be cross-checked against constituent data only through a full free-float reconstruction, which is not practical. Use the rohanrao set for constituent-level features only.

### Gaps
- I could not verify licences (CC0, CC BY-NC-SA, "Other", etc.), last-updated dates or file lists, because the Kaggle pages return only a title to fetchers.
- I did not confirm whether rohanrao's set includes a NIFTY50 index file alongside the stock files.

## 4. Other sources (Investing.com, Stooq, Alpha Vantage, Nasdaq Data Link, broker APIs, India VIX)

### Takeaway
Broker APIs (Kite, Upstox) give clean index candles, but Kite's index history depth has been reported to start around 2015, and index volume is 0. India VIX is official from NSE (launched 2008), but continuous daily data may start only around 2010. I found no current evidence for Stooq, Alpha Vantage or Nasdaq Data Link Nifty coverage.

### Cited Findings
- **Zerodha Kite Connect:** `getHistoricalData()` serves NIFTY 50 candles. One response reported NIFTY 50 index data not available before 31 Jan 2015 — [Kite forum](https://www.kite.trade/forum/discussion/comment/499/); [Kite: how to get nifty50 historical data](https://kite.trade/forum/discussion/925/how-to-get-nifty50-historical-data). Index volume is 0 — [Kite forum](https://kite.trade/forum/discussion/6918/volume-0-for-historical-data-pull-on-nifty-50). Daily candles are synced with the end-of-day bhavcopy, and differences are attributed to corporate-action dates — [Kite forum](https://kite.trade/forum/discussion/comment/51153). Kite Connect is a paid subscription (general knowledge, not verified here).
- **Upstox:** a History V3 API data issue was reported — [Upstox community](https://community.upstox.com/t/history-v3-api-data-issue/13787). Another report described the NIFTY day-candle endpoint returning 0 candles — [Upstox community](https://community.upstox.com/t/trying-to-fetch-niftys-historical-data-day-candle-data-does-and-it-returns-0-candles-anybody-else-facing-this-issue-today-it-was-working-until-premarket-today/13376).
- **India VIX:**
  - NSE's historical-reports archive links "Historical Data – India VIX", and the India VIX product page has a historical value search — [NSE archives page](https://www.nseindia.com/static/resources/historical-reports-capital-market-daily-monthly-archives); [NSE India VIX](https://www.nseindia.com/products-services/indices-indiavix-index).
  - VIX was launched in 2008 using CBOE-licensed methodology — [Motilal Oswal MF](https://www.motilaloswalmf.com/motilal-oswal-edge/articles/a-study-on-india-volatility-index-vix).
  - One tracker's daily series runs only from 19 Jul 2010 — [Tapetide](https://tapetide.com/insight/market-valuation/india-vix-history).
  - "VIX" is a CBOE trademark — [NSE legacy VIX page](https://nseindia.com/products/content/equities/indices/india_vix.htm).
  - The new NSE site lacked a VIX-history endpoint for nsepy-style access — [Unofficed](https://unofficed.com/nse-python/documentation/nsepy).
- **Other aggregators:** Seeking Alpha has a NIFTY historical page — [Seeking Alpha](https://seekingalpha.com/symbol/NIFTY/historical-price-quotes). TradingView has NSE:INDIAVIX — [TradingView](https://in.tradingview.com/symbols/NSE-INDIAVIX/seasonals).

### Inferences
- If you need VIX as a feature, start the joint sample in 2008 or 2010. Pull VIX from NSE's CSV and check where the first continuous daily data begins.
- Investing.com has historically offered ^NSEI-style CSV downloads behind login, and its terms forbid scraping. Stooq historically had Indian indices. Both claims are unverified, so treat them as gaps.

### Gaps
- I found nothing current on Nifty coverage from Stooq, Alpha Vantage, Investing.com or Nasdaq Data Link/Quandl (the old Quandl "NSE" database is believed to be discontinued, but I found no source).
- I did not verify current Upstox or Kite history depth or pricing for 2026.

## 5. Documented discrepancies between sources and recommended reconciliation

### Takeaway
Documented discrepancies come mostly from broker and vendor feeds: decimal or rounding differences, corporate-action timing, feed outages, missing or duplicated days, and minute-close mismatches. Muhurat sessions are a known special case: a single short session falls on a day that is otherwise a holiday, and some feeds may skip it or record it under another date. For academic use, reconcile on the official niftyindices series.

### Cited Findings
- **Minute closes:** Nifty minute closes from Zerodha and from NSE's website did not match — [Kite forum #15362](https://kite.trade/forum/discussion/15362/nifty-50-data-from-zerodha-website-and-nse-website).
- **Day candles:** day-candle OHLC differed from other sources (TATASTEEL, 1 Mar 2024). Kite values previously differed from the NSE site only in decimals — [Kite forum](https://kite.trade/forum/discussion/comment/51153); [Kite forum #14295](https://kite.trade/forum/discussion/14295/data-discrepancies-observed-in-the-historical-api); [Kite: poor data quality](https://kite.trade/forum/discussion/13365/poor-data-quality).
- **Missing and duplicated days:** early Jan 2003 was missing for many scrips, and some days were duplicated — [Kite: sanity of historical data](https://kite.trade/forum/discussion/3932/sanity-of-historical-data).
- **Feed outages:** an NSE feed issue caused missing data for a day in Nov 2019, which a vendor backfilled later — [Chartink](https://chartink.com/articles/2019/11).
- **Wrong prices:** LTP and history values from an API did not match the NSE site — [AngelOne SmartAPI](https://smartapi.angelone.in/smartapi/forum/post/11247); [AngelOne wrong history](https://smartapi.angelone.in/smartapi/forum/topic/5377/wrong-history-data/).
- **Muhurat:** Muhurat trading 2026 was held on Sunday 8 Nov, 2:20–3:30 PM, and Nifty closed at 24,986.40 (−43.95) — [Siasat](https://www.siasat.com/dalal-street-rings-in-samvat-2083-with-sensex-up-250-points-3571752/). In 2025 the session ran in the afternoon of 21 Oct, while the market was closed for regular trading that day — [Free Press Journal](https://www.freepressjournal.in/business/muhurat-trading-2025-confusion-over-date-resolved-special-diwali-trading-session-to-be-held-in-the-afternoon-on-october-21); [Business Standard](https://www.business-standard.com/markets/news/will-stock-market-remain-closed-on-october-20-for-diwali-2025-all-you-need-to-know-125101700739_1.html). Session timings vary by year (evening sessions before 2024) — [HDFC Sky](https://hdfcsky.com/news/history-of-muhurat-trading).
- **Holiday calendar:** NSE publishes an official trading-holiday calendar, and niftyindices reports trading days only — [indian-market-data docs](https://nikhilsuthar.github.io/indian-market-data/data-sources.html).

### Inferences: recommended reconciliation practice
1. **Primary series.** Use niftyindices price-index OHLC (and the TRI if needed), downloaded in yearly chunks and archived raw with SHA-256 hashes and download dates. Use Yahoo ^NSEI and Kaggle only as validation sources.
2. **Calendar.** Build the master date index from the NSE trading calendar or the union of niftyindices dates. Flag Muhurat sessions explicitly (about 1 hour, often on a weekend or holiday): drop them, or keep them with a dummy variable. Their range and return are not comparable to a normal session, and they distort range-based volatility estimators.
3. **Timezone.** yfinance index timestamps are exchange-local (Asia/Kolkata). Normalise every source to a tz-naive IST date before joining, so that UTC conversion cannot shift a bar by one day. This is a generic yfinance behaviour and should be verified on the pull.
4. **Joins and tolerances.** Do an outer join on date, then report:
   - dates present in one source only;
   - absolute and relative differences in Close (tolerance of about 0.01 points, or 1e-5 relative, for rounding);
   - O/H/L mismatches, which tend to be larger in vendor data;
   - identical consecutive closes (stale prices);
   - O=H=L=C rows;
   - OHLC consistency checks (H ≥ max(O, C), L ≤ min(O, C)).
5. **Resolution rule.** Where the official and secondary sources disagree, the official value wins. Log every override in a reconciliation table that ships with the thesis.
6. **Volume.** Drop index volume. If a liquidity or activity feature is needed, use NSE bhavcopy constituent turnover or Nifty futures volume.
7. **Adjusted vs unadjusted.** The price index needs no split adjustment. Use the TRI rather than Yahoo's Adj Close for total returns.
8. **Reproducibility.** Pin library versions (yfinance, jugaad-data), cache responses and rate-limit requests to 1 per second or slower. Publish code and derived statistics rather than redistributing raw vendor data, given the Yahoo and NSE terms.

### Gaps
- I found no published, systematic comparison of ^NSEI and niftyindices (for example, a day-count or error study). The project would need to produce one itself.
- I found no documentation of how Yahoo records Muhurat sessions (date, partial bar, or omitted).
