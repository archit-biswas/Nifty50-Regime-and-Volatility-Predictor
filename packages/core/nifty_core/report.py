"""Results report: charts (PNG) + Markdown + JSON in reports/results/."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nifty_core.config import settings

COLORS = {"calm": "#3CB371", "normal": "#9DB4D3", "elevated": "#F2B84B", "turbulent": "#E07B39"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False})


def _shade(ax, dates, labels):
    lab = labels.to_numpy()
    d = dates.to_numpy()
    start = 0
    for i in range(1, len(lab) + 1):
        if i == len(lab) or lab[i] != lab[start]:
            if isinstance(lab[start], str):
                ax.axvspan(d[start], d[min(i, len(d) - 1)], color=COLORS.get(lab[start], "#ddd"),
                           alpha=0.35, lw=0)
            start = i


def _legend(ax, regs):
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=COLORS[g], alpha=0.5, label=g) for g in regs], loc="upper left",
              frameon=False, ncol=len(regs))


def charts(df, smooth, fc, risk_df, out):
    regs = [c[2:] for c in df.columns if c.startswith("p_")]
    # 1. regime timeline
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True)
    for ax, lab, title in ((axes[0], df.set_index("trade_date")["vol_regime"],
                            "Out-of-sample filtered regimes (walk-forward; usable in real time)"),
                           (axes[1], smooth.set_index("trade_date")["vol_regime"],
                            "Full-sample smoothed regimes (historical narrative; uses hindsight)")):
        s = df.set_index("trade_date")["close"]
        lab = lab.reindex(s.index)
        _shade(ax, pd.Series(s.index), lab)
        ax.plot(s.index, s.values, color="#0D1B2A", lw=0.8)
        ax.set_yscale("log")
        ax.set_title(title, loc="left", fontsize=10)
        _legend(ax, regs)
    fig.tight_layout()
    fig.savefig(out / "regime_timeline.png", dpi=130)
    plt.close(fig)

    # 2. crisis zooms
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for ax, (a, b, t) in zip(axes, [("2007-06-01", "2009-12-31", "2008 Global Financial Crisis"),
                                    ("2019-10-01", "2020-12-31", "2020 COVID-19 crash")], strict=True):
        sub = df[(df.trade_date >= a) & (df.trade_date <= b)]
        _shade(ax, sub["trade_date"].reset_index(drop=True), sub["vol_regime"].reset_index(drop=True))
        ax.plot(sub.trade_date, sub.close, color="#0D1B2A", lw=1)
        ax.set_title(t + " (out-of-sample regimes)", loc="left", fontsize=10)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    _legend(axes[0], regs)
    fig.tight_layout()
    fig.savefig(out / "crisis_zoom.png", dpi=130)
    plt.close(fig)

    # 3. volatility forecast vs realised (h=1, annualised %, 21d smoothing for readability)
    fig, ax = plt.subplots(figsize=(12, 3.8))
    h1 = fc[fc.horizon == 1]
    real = h1.groupby("trade_date")["realised_var"].first()
    ax.plot(real.index, np.sqrt(real.rolling(21).mean() * 252) * 100, color="#0D1B2A", lw=0.9,
            label="Realised (21d avg)")
    for m, c in (("garch", "#9DB4D3"), ("har", "#1A5FBE"), ("lstm", "#F2B84B")):
        s = h1[h1.model == m].set_index("trade_date")["forecast_var"]
        if len(s):
            ax.plot(s.index, np.sqrt(s.rolling(21).mean() * 252) * 100, color=c, lw=0.9, label=m)
    ax.set_ylabel("annualised vol, %")
    ax.set_title("1-day volatility forecasts vs realised", loc="left", fontsize=10)
    ax.legend(frameon=False, ncol=4)
    fig.tight_layout()
    fig.savefig(out / "vol_forecast.png", dpi=130)
    plt.close(fig)

    # 4. VaR backtest
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharey=True)
    for ax, (a, b) in zip(axes, [("2019-07-01", "2021-06-30"), ("2024-07-01", "2099-01-01")],
                          strict=True):
        for m, c in (("fhs_gjr", "#1A5FBE"), ("regime_mixture", "#E07B39")):
            s = risk_df[(risk_df.method == m) & (risk_df.trade_date >= a) & (risk_df.trade_date <= b)]
            if m == "fhs_gjr":
                ax.bar(s.trade_date, s.realised_next * 100, color="#9DB4D3", width=1.0,
                       label="next-day return")
                br = s[-s.realised_next > s.var_99]
                ax.scatter(br.trade_date, br.realised_next * 100, color="#0D1B2A", s=14, zorder=3,
                           label="breach of 99% VaR (FHS)")
            ax.plot(s.trade_date, -s.var_99 * 100, color=c, lw=1, label=f"−VaR 99% {m}")
        ax.set_ylabel("%")
        ax.legend(frameon=False, ncol=4, fontsize=8)
    axes[0].set_title("99% VaR backtest", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "var_backtest.png", dpi=130)
    plt.close(fig)


def write(result: dict, df, smooth, fc, risk_df) -> None:
    out = settings.project_root / "reports" / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(result, indent=2, default=str))
    charts(df, smooth, fc, risk_df, out)

    L = result["latest"]
    s = result["sample"]
    g = result["regimes"]
    lines = [
        "# Nifty 50 regimes, volatility and risk: results",
        "",
        (f"Built {result['built_at']} · data_version `{result['data_version']}` · "
        f"sample {s['first']} → {s['last']} ({s['regular_sessions']:,} regular sessions) · "
        f"**out-of-sample from {s['oos_start']}** (expanding-window walk-forward)."),
        "",
        "Generated by `uv run nifty run`. For research and education only; not investment advice.",
        "",
        "## Latest reading",
        "",
        f"- **{L['date']}: {L['vol_regime']} volatility regime, {L['trend_state']} trend**",
        "- Regime probabilities (filtered): " + ", ".join(f"{k[2:]} {v:.0%}" for k, v in L["probs"].items()),
        "- Volatility forecast (champion model, annualised): " + ", ".join(
            f"{k[1:]}d {v}%" for k, v in L["vol_forecast_ann_pct"].items()),
        "- 1-day 99% VaR: " + ", ".join(f"{k} {v}%" for k, v in L["var_99_pct"].items()),
        "",
        "## Regimes",
        "",
        (f"Gaussian HMM on [daily return, log realised variance], K = **{g['k']}** chosen by BIC "
        f"(full-sample BIC: {', '.join(f'K={k}: {v:,.0f}' for k, v in g['full_sample']['bic'].items())}). "
        f"{g['walk_forward_refits']} walk-forward refits every 63 sessions."),
        "",
        "| Regime | Expected duration (days) | Mean daily return | Share of OOS days |",
        "|---|---|---|---|",
    ]
    fs = g["full_sample"]
    for reg, dur in fs["expected_duration_days"].items():
        lines.append(f"| {reg} | {dur} | {fs['regime_means_r'][reg]:.3%} | "
                     f"{g['oos_share'].get(reg, 0):.1%} |")
    lines += ["", "Trend state share: " + ", ".join(f"{k} {v:.0%}" for k, v in g["trend_share"].items()),
              "", "![Regime timeline](regime_timeline.png)", "", "![Crisis zoom](crisis_zoom.png)", "",
              "## Volatility forecasting", "",
              ("Target: realised variance (overnight gap² + Garman-Klass) summed over the next h days. "
              "QLIKE is the primary loss (robust to a noisy proxy). DM = Diebold-Mariano vs GARCH(1,1) on "
              "QLIKE; negative stat = better than GARCH. MSE ×1e8, MAE ×1e4."), ""]
    sb = pd.DataFrame(result["vol_scoreboard"])
    for h in sorted(sb.horizon.unique()):
        t = sb[sb.horizon == h]
        lines += [f"**h = {h} day(s)** · {t.n.iloc[0]:,} forecasts {t.eval_start.iloc[0]} → {t.eval_end.iloc[0]}",
                  "", "| Model | QLIKE | MSE | MAE | Direction acc. | DM stat | DM p |",
                  "|---|---|---|---|---|---|---|"]
        for _, row in t.iterrows():
            dm = "—" if pd.isna(row.dm_vs_garch_stat) else f"{row.dm_vs_garch_stat:.2f}"
            dp = "—" if pd.isna(row.dm_vs_garch_p) else f"{row.dm_vs_garch_p:.3f}"
            lines.append(f"| {row.model} | {row.qlike:.4f} | {row.mse:.3f} | {row.mae:.3f} | "
                         f"{row.dir_acc:.1%} | {dm} | {dp} |")
        lines.append("")
    lines += ["![Volatility forecasts](vol_forecast.png)", "", "## VaR / ES backtests (1-day)", "",
              ("| Method | 95% hit rate (exp. 5%) | Kupiec p | Christoffersen CC p | 99% hit rate (exp. 1%) "
              "| Kupiec p | Christoffersen CC p | Traffic light (share green) | ES 97.5% Z2 |"),
              "|---|---|---|---|---|---|---|---|---|"]
    for m, b in result["backtests"].items():
        v5, v1 = b["var_95"], b["var_99"]
        lines.append(f"| {m} | {v5['hit_rate']:.2%} | {v5['kupiec_p']:.3f} | {v5['christoffersen_p_cc']:.3f} | "
                     f"{v1['hit_rate']:.2%} | {v1['kupiec_p']:.3f} | {v1['christoffersen_p_cc']:.3f} | "
                     f"{b['traffic_light_share'].get('green', 0):.0%} | {b.get('es_975_z2', float('nan')):.3f} |")
    lines += ["", ("Z2 ≈ 0 means ES is about right; negative means losses beyond VaR are larger than "
              "predicted. Per-regime hit rates (99%, with 95% Clopper-Pearson intervals; diagnostic only):"),
              "", "| Method | " + " | ".join(r for r in [c[2:] for c in result["latest"]["probs"]]) + " |",
              "|---|" + "---|" * len(result["latest"]["probs"])]
    for m, b in result["backtests"].items():
        per = b["var_99"].get("by_regime", {})
        cells = []
        for reg in [c[2:] for c in result["latest"]["probs"]]:
            x = per.get(reg)
            cells.append(f"{x['hit_rate']:.2%} [{x['ci95'][0]:.1%}, {x['ci95'][1]:.1%}] (n={x['n']})"
                         if x else "—")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    lines += ["", "![VaR backtest](var_backtest.png)", ""]
    (out / "results.md").write_text("\n".join(lines))
