"""P0 dataset pipeline: ingest -> bronze -> silver -> validate -> reconcile -> gold -> report."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from nifty_core import lake, quality, sessions
from nifty_core.config import settings
from nifty_core.reconcile import reconcile
from nifty_core.schemas import silver_ohlc, silver_tri
from nifty_core.sources import niftyindices, yahoo


def _log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def _existing_bronze(source: str, dataset: str, name: str, ext: str) -> Path | None:
    hits = sorted((settings.lake_root / "bronze" / f"source={source}" / f"dataset={dataset}")
                  .glob(f"ingest_date=*/{name}.{ext}"))
    return hits[-1] if hits else None


def _dedupe(df: pd.DataFrame, label: str) -> pd.DataFrame:
    df = df.drop_duplicates().sort_values("trade_date", ignore_index=True)
    conflicts = df["trade_date"].duplicated(keep=False)
    if conflicts.any():
        raise ValueError(f"{label}: conflicting rows for {df.loc[conflicts, 'trade_date'].unique()[:5]}")
    return df


# ---------------------------------------------------------------- ingestion
def ingest_niftyindices(start: date, end: date, refresh: bool = False) -> dict:
    """Fetch official Nifty 50 OHLC and TRI in yearly chunks. Closed past years are cached."""
    parsers = {"ohlc": niftyindices.parse_ohlc, "tri": niftyindices.parse_tri}
    schemas = {"ohlc": silver_ohlc, "tri": silver_tri}
    files: list[dict] = []
    frames: dict[str, list[pd.DataFrame]] = {"ohlc": [], "tri": []}
    current_year = date.today().year
    with niftyindices.NiftyIndicesClient() as client:
        for kind in ("ohlc", "tri"):
            dataset = f"nifty50_{kind}"
            for a, b in niftyindices.year_chunks(start, end):
                name = f"{kind}_{a:%Y%m%d}_{b:%Y%m%d}"
                cached = None if (refresh or a.year >= current_year) else \
                    _existing_bronze("niftyindices", dataset, name, "json")
                if cached:
                    raw = cached.read_bytes()
                    path, digest = cached, lake.sha256_bytes(raw)
                else:
                    raw = client.fetch_raw(kind, a, b)
                    path, digest = lake.write_bronze("niftyindices", dataset, name, raw, "json")
                df = parsers[kind](raw)
                frames[kind].append(df)
                files.append({"file": str(path.relative_to(settings.lake_root)), "sha256": digest,
                              "rows": len(df), "cached": bool(cached)})
                _log(f"niftyindices {kind} {a}..{b}: {len(df)} rows{' (cached)' if cached else ''}")
    for kind in ("ohlc", "tri"):
        df = _dedupe(pd.concat([f for f in frames[kind] if len(f)], ignore_index=True), kind)
        df = schemas[kind].validate(df)
        lake.write_table(df, "silver", f"niftyindices_nifty50_{kind}")
        _log(f"silver niftyindices_nifty50_{kind}: {len(df)} rows")
    return {"niftyindices": files}


def ingest_yahoo() -> dict:
    files = []
    for dataset, ticker in yahoo.TICKERS.items():
        raw = yahoo.fetch_raw(ticker)
        path, digest = lake.write_bronze("yahoo", dataset, f"{dataset}_max", raw, "csv")
        df = silver_ohlc.validate(_dedupe(yahoo.parse(raw), dataset))
        lake.write_table(df, "silver", f"yahoo_{dataset}")
        files.append({"file": str(path.relative_to(settings.lake_root)), "sha256": digest,
                      "rows": len(df)})
        _log(f"yahoo {ticker}: {len(df)} rows {df.trade_date.min().date()}..{df.trade_date.max().date()}")
    return {"yahoo": files}


# ---------------------------------------------------------------- build gold
def _git_sha() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       cwd=settings.project_root, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _span(df: pd.DataFrame) -> dict:
    return {"rows": len(df),
            "first": str(df["trade_date"].min().date()) if len(df) else None,
            "last": str(df["trade_date"].max().date()) if len(df) else None}


def _drawdown(close: pd.Series, dates: pd.Series, a: str, b: str) -> dict:
    sel = (dates >= a) & (dates <= b)
    c, d = close[sel].reset_index(drop=True), dates[sel].reset_index(drop=True)
    peak_idx = c.cummax()
    dd = c / peak_idx - 1
    t = int(dd.idxmin())
    p = int(c[: t + 1].idxmax())
    return {"peak_date": str(d[p].date()), "peak_close": float(c[p]),
            "trough_date": str(d[t].date()), "trough_close": float(c[t]),
            "drawdown": round(float(dd[t]), 4)}


def build_gold(ingest_files: dict | None = None) -> dict:
    nse = lake.read_table("silver", "niftyindices_nifty50_ohlc")
    tri = lake.read_table("silver", "niftyindices_nifty50_tri")
    yf_nifty = lake.read_table("silver", "yahoo_nifty50")
    yf_vix = lake.read_table("silver", "yahoo_india_vix")

    # Quality checks per source
    q_nse = quality.run_all(nse).assign(source="niftyindices")
    q_yf = quality.run_all(yf_nifty).assign(source="yahoo")
    q_vix = quality.run_all(yf_vix, settings.vix_max_abs_log_return).assign(source="yahoo_vix")
    issues = pd.concat([q for q in (q_nse, q_yf, q_vix) if len(q)], ignore_index=True)

    # Reconcile official vs Yahoo
    res = reconcile(nse, yf_nifty)
    canon = res.canonical
    canon["has_full_ohlc"] = quality.has_full_ohlc(canon)
    blocking = set(q_nse.loc[q_nse["severity"] == "blocking", "trade_date"])
    canon.loc[canon["trade_date"].isin(blocking), "recon_status"] = "QUARANTINE"
    # Documented manual resolutions (audit trail lives in data/manual_resolutions.csv)
    res_path = settings.project_root / "data" / "manual_resolutions.csv"
    if res_path.exists():
        manual = pd.read_csv(res_path, parse_dates=["trade_date"])
        hit = canon["trade_date"].isin(manual["trade_date"])
        canon.loc[hit, "recon_status"] = canon.loc[hit, "trade_date"].map(
            manual.set_index("trade_date")["resolution"])
    canon = canon.merge(tri, on="trade_date", how="left")
    canon["session_type"] = sessions.classify(canon)
    canon["log_return"] = np.log(canon["close"]).diff()

    data_version = lake.sha256_bytes(canon.to_csv(index=False).encode())[:12]
    canon["data_version"] = data_version

    vix = yf_vix.assign(source="yahoo", data_version=data_version)

    lake.write_table(canon, "gold", "nifty50_daily")
    lake.write_table(vix, "gold", "india_vix_daily")
    lake.write_table(res.breaks, "gold", "recon_breaks")
    lake.write_table(res.missing_primary, "gold", "missing_in_primary")
    lake.write_table(issues, "gold", "quality_issues")

    full = canon[canon["has_full_ohlc"]]
    worst = canon.nsmallest(5, "log_return")[["trade_date", "close", "log_return"]]
    report = {
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": _git_sha(),
        "data_version": data_version,
        "coverage": {
            "niftyindices_ohlc": _span(nse),
            "niftyindices_full_ohlc": _span(full),
            "niftyindices_close_only": _span(canon[~canon["has_full_ohlc"]]),
            "niftyindices_tri": _span(tri),
            "yahoo_nifty50": _span(yf_nifty),
            "yahoo_india_vix": _span(yf_vix),
        },
        "reconciliation": res.summary,
        "session_types": canon["session_type"].value_counts().to_dict(),
        "quality_issue_counts": (issues.groupby(["source", "rule", "severity"]).size()
                                 .rename("n").reset_index().to_dict("records")) if len(issues) else [],
        "blocking_issues": issues[issues["severity"] == "blocking"]
            .assign(trade_date=lambda d: d["trade_date"].astype(str)).to_dict("records"),
        "largest_daily_falls": worst.assign(
            trade_date=worst["trade_date"].astype(str),
            simple_return=np.expm1(worst["log_return"]).round(4),
        ).drop(columns="log_return").to_dict("records"),
        "crisis_drawdowns": {
            "gfc_2008": _drawdown(canon["close"], canon["trade_date"], "2007-06-01", "2009-06-30"),
            "covid_2020": _drawdown(canon["close"], canon["trade_date"], "2020-01-01", "2020-06-30"),
        },
        "top_breaks": res.breaks.sort_values("rel_diff", ascending=False).head(15)
            .assign(trade_date=lambda d: d["trade_date"].astype(str)).to_dict("records"),
        "missing_in_primary_sample": res.missing_primary.head(20)["trade_date"].astype(str).tolist(),
        "ingest_files": ingest_files or {},
    }
    lake.write_manifest({k: report[k] for k in ("built_at", "git_sha", "data_version", "coverage",
                                                  "ingest_files")})
    _write_report(report)
    _log(f"gold nifty50_daily: {len(canon)} rows, data_version {data_version}")
    return report


def _missing_validation_dates() -> list[str]:
    nse = lake.read_table("silver", "niftyindices_nifty50_ohlc")
    yf_ = lake.read_table("silver", "yahoo_nifty50")
    lo, hi = yf_["trade_date"].min(), yf_["trade_date"].max()
    s = set(yf_["trade_date"])
    return [str(d.date()) for d in nse["trade_date"] if lo <= d <= hi and d not in s]


def _write_report(r: dict) -> None:
    out = settings.reports_dir
    out.mkdir(parents=True, exist_ok=True)
    slim = {k: v for k, v in r.items() if k != "ingest_files"}
    (out / "data_quality_report.json").write_text(json.dumps(slim, indent=2, default=str))

    cov, rec = r["coverage"], r["reconciliation"]
    crd = rec["close_rel_diff"]
    miss_v = _missing_validation_dates()
    lines = [
        "# Nifty 50 dataset: data-quality report",
        "",
        f"Built {r['built_at']} · git `{r['git_sha']}` · data_version `{r['data_version']}`",
        "",
        ("Generated by `nifty data build`. Raw vendor data is not committed; rebuild with "
        "`nifty data all`."),
        "",
        "## Coverage",
        "",
        "| Series | Source | First | Last | Rows |",
        "|---|---|---|---|---|",
    ]
    labels = {
        "niftyindices_ohlc": ("Nifty 50 (all rows)", "niftyindices (official)"),
        "niftyindices_full_ohlc": ("Nifty 50 with full OHLC", "niftyindices (official)"),
        "niftyindices_close_only": ("Nifty 50 close only (no O/H/L)", "niftyindices (official)"),
        "niftyindices_tri": ("Nifty 50 Total Returns Index", "niftyindices (official)"),
        "yahoo_nifty50": ("Nifty 50 `^NSEI`", "Yahoo (validation)"),
        "yahoo_india_vix": ("India VIX `^INDIAVIX`", "Yahoo (interim; official endpoint unavailable)"),
    }
    for k, (name, src) in labels.items():
        c = cov[k]
        lines.append(f"| {name} | {src} | {c['first']} | {c['last']} | {c['rows']:,} |")
    lines += [
        "",
        "## Reconciliation: official vs Yahoo",
        "",
        f"- Overlap: {rec['overlap_start']} → {rec['overlap_end']} ({rec['overlap_rows']:,} common dates)",
        "- Status counts: " + ", ".join(f"{k} {v:,}" for k, v in rec["status_counts"].items()),
        (f"- Close relative difference: mean {crd['mean']:.6%}, p99 {crd['p99']:.4%}, "
        f"max {crd['max']:.4%}; identical to 2 dp on {crd['share_exact_2dp']:.1%} of days"),
        f"- Official trading days missing from Yahoo inside its own date range: "
        f"**{len(miss_v)}**" + (f" (first few: {', '.join(miss_v[:10])})" if miss_v else ""),
        f"- Yahoo dates with no official row: **{rec['missing_in_primary']}**"
        + (f" ({', '.join(r['missing_in_primary_sample'][:10])})" if r["missing_in_primary_sample"] else ""),
        "",
        ("Tolerances: ≤ 0.05% OK · 0.05–1% BREAK_RESOLVED (official kept) · > 1% QUARANTINE. "
        "Official values always win; Yahoo never fills gaps."),
        "",
    ]
    if r["top_breaks"]:
        lines += ["### Largest breaks", "", "| Date | Field | Official | Yahoo | Rel. diff |",
                  "|---|---|---|---|---|"]
        for b in r["top_breaks"]:
            lines.append(f"| {b['trade_date']} | {b['field']} | {b.get('value_niftyindices')} | "
                         f"{b.get('value_yahoo')} | {b['rel_diff']:.4%} |")
        lines.append("")
    lines += ["## Session types", "",
              ("Special sessions (weekend / Muhurat / short) are kept but flagged; the modelling "
              "dataset uses regular sessions only."), ""]
    lines += [f"- {k}: {v:,}" for k, v in r["session_types"].items()]
    lines += ["", "## Data-quality checks", "", "| Source | Rule | Severity | Count |", "|---|---|---|---|"]
    for q in r["quality_issue_counts"]:
        lines.append(f"| {q['source']} | {q['rule']} | {q['severity']} | {q['n']} |")
    if r["blocking_issues"]:
        lines += ["", "### Blocking issues", "", "| Source | Date | Rule | Detail |", "|---|---|---|---|"]
        for b in r["blocking_issues"][:30]:
            lines.append(f"| {b['source']} | {b['trade_date']} | {b['rule']} | {b['detail']} |")
    lines += ["", "## Sanity checks against known events", "", "| Date | Close | Daily return |",
              "|---|---|---|"]
    for w in r["largest_daily_falls"]:
        lines.append(f"| {w['trade_date']} | {w['close']:,.2f} | {w['simple_return']:.2%} |")
    lines += ["", "| Crisis | Peak | Trough | Drawdown |", "|---|---|---|---|"]
    for name, d in r["crisis_drawdowns"].items():
        lines.append(f"| {name} | {d['peak_date']} ({d['peak_close']:,.2f}) | "
                     f"{d['trough_date']} ({d['trough_close']:,.2f}) | {d['drawdown']:.1%} |")
    lines.append("")
    (out / "data_quality_report.md").write_text("\n".join(lines))
