"""Streamlit dashboard. Run: uv run streamlit run apps/dashboard/app.py"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from nifty_core import lake
from nifty_core.config import settings

st.set_page_config(page_title="Nifty 50 Market Weather", layout="wide")
COLORS = {"calm": "#3CB371", "normal": "#9DB4D3", "elevated": "#F2B84B", "turbulent": "#E07B39"}


@st.cache_data
def load():
    res = json.loads((settings.project_root / "reports" / "results" / "results.json").read_text())
    dq = json.loads((settings.reports_dir / "data_quality_report.json").read_text())
    feats = lake.read_table("gold/outputs", "features")
    reg = lake.read_table("gold/outputs", "regimes_filtered")
    smooth = lake.read_table("gold/outputs", "regimes_smoothed")
    fc = lake.read_table("gold/outputs", "vol_forecasts")
    risk = lake.read_table("gold/outputs", "risk")
    return res, dq, feats.merge(reg, on="trade_date", how="left"), smooth, fc, risk


try:
    res, dq, df, smooth, fc, risk = load()
except FileNotFoundError:
    st.error("Outputs not built. Run `uv run nifty data all` then `uv run nifty run`.")
    st.stop()

L = res["latest"]
st.title("Nifty 50 Market Weather")
st.caption(f"As of {L['date']} · data_version {res['data_version']} · out-of-sample since "
           f"{res['sample']['oos_start']} · research and education only, not investment advice")


def regime_price_chart(frame: pd.DataFrame, label_col: str, title: str) -> go.Figure:
    fig = go.Figure()
    lab = frame[label_col].to_numpy()
    d = frame["trade_date"].to_numpy()
    start = 0
    for i in range(1, len(lab) + 1):
        if i == len(lab) or lab[i] != lab[start]:
            if isinstance(lab[start], str):
                fig.add_vrect(x0=d[start], x1=d[min(i, len(d) - 1)], fillcolor=COLORS[lab[start]],
                              opacity=0.3, line_width=0)
            start = i
    fig.add_trace(go.Scatter(x=frame.trade_date, y=frame.close, line={"color": "#0D1B2A", "width": 1},
                             name="Nifty 50"))
    for g, c in COLORS.items():
        if g in set(lab):
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers",
                                     marker={"color": c, "size": 10}, name=g))
    fig.update_layout(title=title, yaxis_type="log", height=420, margin={"t": 40, "b": 10})
    return fig


tab1, tab2, tab3, tab4, tab5 = st.tabs(["Overview", "Regimes", "Volatility", "Risk", "Data quality"])

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Volatility regime", L["vol_regime"].title())
    c2.metric("Trend", L["trend_state"].title())
    c3.metric("Vol forecast, next 21d (ann.)", f"{L['vol_forecast_ann_pct']['h21']}%")
    best_var = L["var_99_pct"].get("fhs_gjr", next(iter(L["var_99_pct"].values())))
    c4.metric("1-day 99% VaR (FHS)", f"{best_var}%")
    st.subheader("Regime probabilities")
    st.bar_chart(pd.Series({k[2:]: v for k, v in L["probs"].items()}))
    recent = df[df.trade_date >= df.trade_date.max() - pd.Timedelta(days=365)]
    st.plotly_chart(regime_price_chart(recent, "vol_regime", "Last 12 months"), use_container_width=True)

with tab2:
    view = st.radio("View", ["Out-of-sample (filtered)", "Full-sample (smoothed, hindsight)"],
                    horizontal=True)
    if view.startswith("Out"):
        frame = df.dropna(subset=["vol_regime"])
    else:
        frame = df[["trade_date", "close"]].merge(smooth[["trade_date", "vol_regime"]], on="trade_date")
    preset = st.selectbox("Period", ["All", "2008 GFC", "2020 COVID"])
    rng = {"2008 GFC": ("2007-06-01", "2009-12-31"), "2020 COVID": ("2019-10-01", "2020-12-31")}
    if preset in rng:
        a, b = rng[preset]
        frame = frame[(frame.trade_date >= a) & (frame.trade_date <= b)]
    st.plotly_chart(regime_price_chart(frame, "vol_regime", "Nifty 50 with regimes"),
                    use_container_width=True)
    fs = res["regimes"]["full_sample"]
    st.write("Expected regime duration (days):", fs["expected_duration_days"])
    st.write("Transition matrix (rows: from, cols: to):")
    regs = list(fs["expected_duration_days"])
    st.dataframe(pd.DataFrame(fs["transition_matrix"], index=regs, columns=regs))

with tab3:
    h = st.selectbox("Horizon (days)", [1, 5, 21])
    models = sorted(fc.model.unique())
    pick = st.multiselect("Models", models, default=[res["vol_champion"][str(h)], "garch"])
    sub = fc[fc.horizon == h]
    fig = go.Figure()
    real = sub.groupby("trade_date")["realised_var"].first()
    fig.add_trace(go.Scatter(x=real.index, y=np.sqrt(real.rolling(21).mean() / h * 252) * 100,
                             name="realised (21d avg)", line={"color": "#0D1B2A", "width": 1}))
    for m in pick:
        s = sub[sub.model == m].set_index("trade_date")["forecast_var"]
        fig.add_trace(go.Scatter(x=s.index, y=np.sqrt(s.rolling(21).mean() / h * 252) * 100, name=m))
    fig.update_layout(yaxis_title="annualised vol %", height=420)
    st.plotly_chart(fig, use_container_width=True)
    sb = pd.DataFrame(res["vol_scoreboard"])
    st.dataframe(sb[sb.horizon == h].drop(columns=["horizon"]), use_container_width=True)

with tab4:
    method = st.selectbox("Method", sorted(risk.method.unique()),
                          index=sorted(risk.method.unique()).index("fhs_gjr"))
    r = risk[risk.method == method]
    period = st.slider("Years shown", 1, 20, 3)
    r = r[r.trade_date >= r.trade_date.max() - pd.Timedelta(days=365 * period)]
    br = r[-r.realised_next > r.var_99]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=r.trade_date, y=r.realised_next * 100, name="next-day return",
                         marker_color="#9DB4D3"))
    fig.add_trace(go.Scatter(x=r.trade_date, y=-r.var_99 * 100, name="−VaR 99%",
                             line={"color": "#1A5FBE"}))
    fig.add_trace(go.Scatter(x=r.trade_date, y=-r.es_975 * 100, name="−ES 97.5%",
                             line={"color": "#E07B39", "dash": "dot"}))
    fig.add_trace(go.Scatter(x=br.trade_date, y=br.realised_next * 100, mode="markers",
                             name="99% breach", marker={"color": "#0D1B2A", "size": 7}))
    fig.update_layout(yaxis_title="%", height=420)
    st.plotly_chart(fig, use_container_width=True)
    b = res["backtests"][method]
    st.json({"95%": {k: v for k, v in b["var_95"].items() if k != "by_regime"},
             "99%": {k: v for k, v in b["var_99"].items() if k != "by_regime"},
             "traffic_light_latest": b["traffic_light_latest"], "es_975_z2": b.get("es_975_z2")})
    st.write("99% hit rate by regime:", b["var_99"].get("by_regime"))

with tab5:
    st.json(dq["coverage"])
    st.json(dq["reconciliation"])
