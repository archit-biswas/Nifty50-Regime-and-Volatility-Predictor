"""Volatility forecasting, walk-forward (expanding window, periodic refit, no look-ahead).

All models output the forecast of the SUM of daily variance over t+1..t+h, made at the close of t,
in log-return units squared, so they are directly comparable with the realised target.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from arch import arch_model

HORIZONS = (1, 5, 21)


def _blocks(n: int, start: int, every: int):
    t0 = start
    while t0 < n:
        yield t0, min(t0 + every, n)
        t0 += every


def ewma(df: pd.DataFrame, start: int) -> pd.DataFrame:
    out = {f"h{h}": h * df["ewma_var"] for h in HORIZONS}
    res = pd.DataFrame(out)
    res.iloc[:start] = np.nan
    return res


def garch_family(df: pd.DataFrame, start: int, spec: str, refit_every: int = 21) -> pd.DataFrame:
    """spec: garch | gjr | egarch. Student-t errors. EGARCH: 1-step only (no closed-form multi-step)."""
    y = (df["r"].fillna(0) * 100).to_numpy()
    kw = {"garch": {"vol": "GARCH", "p": 1, "o": 0, "q": 1}, "gjr": {"vol": "GARCH", "p": 1, "o": 1, "q": 1},
          "egarch": {"vol": "EGARCH", "p": 1, "o": 1, "q": 1}}[spec]
    hmax = 1 if spec == "egarch" else max(HORIZONS)
    out = np.full((len(df), len(HORIZONS)), np.nan)
    nu = np.full(len(df), np.nan)
    for t0, t1 in _blocks(len(df), start, refit_every):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = arch_model(y[1:t0], mean="Constant", dist="t", **kw).fit(disp="off")
            fc = arch_model(y[1:t1], mean="Constant", dist="t", **kw).forecast(
                params=res.params, horizon=hmax, start=t0 - 1, reindex=False)
        v = fc.variance.to_numpy() / 1e4  # rows = origins t0..t1-1
        for j, h in enumerate(HORIZONS):
            if h <= hmax:
                out[t0:t1, j] = v[:, :h].sum(1)
        nu[t0:t1] = res.params.get("nu", np.nan)
    res_df = pd.DataFrame(out, columns=[f"h{h}" for h in HORIZONS])
    res_df["nu"] = nu
    return res_df


def har(df: pd.DataFrame, start: int, refit_every: int = 21, extra: list[str] | None = None
        ) -> pd.DataFrame:
    """log-HAR: log(mean RV over t+1..t+h) ~ log rv_d + log rv_w + log rv_m (+ extras).

    Training rows j satisfy j + h <= t0 (targets fully realised before the refit date).
    """
    extra = extra or []
    X_all = np.column_stack([np.ones(len(df)), np.log(df["rv_d"]), np.log(df["rv_w"]),
                             np.log(df["rv_m"]), *[df[c].to_numpy() for c in extra]])
    rv = df["rv_gk"].to_numpy()
    out = np.full((len(df), len(HORIZONS)), np.nan)
    for j, h in enumerate(HORIZONS):
        target = np.full(len(df), np.nan)
        cs = np.concatenate([[0], np.cumsum(rv)])
        idx = np.arange(len(df) - h)
        target[idx] = (cs[idx + h + 1] - cs[idx + 1]) / h
        y_all = np.log(target)
        for t0, t1 in _blocks(len(df), start, refit_every):
            tr = slice(0, t0 - h)
            X, y = X_all[tr], y_all[tr]
            ok = np.isfinite(X).all(1) & np.isfinite(y)
            beta, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
            s2 = np.var(y[ok] - X[ok] @ beta)
            Xp = X_all[t0:t1]
            out[t0:t1, j] = h * np.exp(Xp @ beta + 0.5 * s2)
    return pd.DataFrame(out, columns=[f"h{h}" for h in HORIZONS])


def lstm(df: pd.DataFrame, start: int, refit_every: int = 252, seq: int = 21, epochs: int = 12,
         hidden: int = 32, seed: int = 0) -> pd.DataFrame:
    """Small LSTM on log mean future RV for all horizons. Scalers fitted inside each window."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)
    cols = [c for c in ["r", "log_rv", "range", "gap", "dvix", "roll_vol_21"] if c in df.columns]
    F = df[cols].to_numpy(dtype=np.float32)
    rv = df["rv_gk"].to_numpy()
    cs = np.concatenate([[0], np.cumsum(rv)])
    H = max(HORIZONS)
    Y = np.full((len(df), len(HORIZONS)), np.nan, dtype=np.float32)
    for j, h in enumerate(HORIZONS):
        idx = np.arange(len(df) - h)
        Y[idx, j] = np.log((cs[idx + h + 1] - cs[idx + 1]) / h)

    class Net(nn.Module):
        def __init__(self, n_in):
            super().__init__()
            self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
            self.drop = nn.Dropout(0.1)
            self.head = nn.Linear(hidden, len(HORIZONS))

        def forward(self, x):
            o, _ = self.lstm(x)
            return self.head(self.drop(o[:, -1]))

    out = np.full((len(df), len(HORIZONS)), np.nan)
    for t0, t1 in _blocks(len(df), start, refit_every):
        mu = np.nanmean(F[:t0], 0)
        sd = np.nanstd(F[:t0], 0) + 1e-8
        Z = np.nan_to_num((F - mu) / sd)
        ends = np.arange(seq, t0 - H)  # sample ends at row e (inclusive); targets realised < t0
        ends = ends[np.isfinite(Y[ends]).all(1)]
        Xtr = torch.tensor(np.stack([Z[e - seq + 1:e + 1] for e in ends]))
        ytr = torch.tensor(Y[ends])
        ym, ys = ytr.mean(0), ytr.std(0)
        net = Net(len(cols))
        opt = torch.optim.Adam(net.parameters(), lr=2e-3)
        n_val = max(len(ends) // 10, 50)
        tr_x, va_x, tr_y, va_y = Xtr[:-n_val], Xtr[-n_val:], ytr[:-n_val], ytr[-n_val:]
        best, best_state = np.inf, None
        for _ in range(epochs):
            net.train()
            perm = torch.randperm(len(tr_x))
            for b in range(0, len(perm), 128):
                i = perm[b:b + 128]
                opt.zero_grad()
                loss = ((net(tr_x[i]) - (tr_y[i] - ym) / ys) ** 2).mean()
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                vl = ((net(va_x) - (va_y - ym) / ys) ** 2).mean().item()
            if vl < best:
                best, best_state = vl, {k: v.clone() for k, v in net.state_dict().items()}
        net.load_state_dict(best_state)
        net.eval()
        with torch.no_grad():
            resid = (net(va_x) * ys + ym - va_y).numpy()
            pe = np.arange(max(t0, seq), t1)
            Xp = torch.tensor(np.stack([Z[e - seq + 1:e + 1] for e in pe]))
            pred = (net(Xp) * ys + ym).numpy()
        s2 = resid.var(0)
        for j, h in enumerate(HORIZONS):
            out[pe, j] = h * np.exp(pred[:, j] + 0.5 * s2[j])
    return pd.DataFrame(out, columns=[f"h{h}" for h in HORIZONS])


def realised(df: pd.DataFrame) -> pd.DataFrame:
    rv = df["rv_gk"].to_numpy()
    cs = np.concatenate([[0], np.cumsum(rv)])
    out = {}
    for h in HORIZONS:
        v = np.full(len(df), np.nan)
        idx = np.arange(len(df) - h)
        v[idx] = cs[idx + h + 1] - cs[idx + 1]
        out[f"h{h}"] = v
    return pd.DataFrame(out)
