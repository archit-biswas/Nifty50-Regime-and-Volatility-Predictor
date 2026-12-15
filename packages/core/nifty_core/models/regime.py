"""Regime detection.

* Volatility regime: Gaussian HMM on [r, log RV, dVIX], K chosen by BIC, many random restarts,
  states ordered by return variance (Calm < Normal < Turbulent) after every fit.
* Out-of-sample: walk-forward refits on an expanding window; probabilities are FILTERED
  (forward algorithm, data <= t only). Smoothed/Viterbi output is for historical narrative only.
* Trend state: transparent rule on 63-day momentum and the 200-day moving average.
* K-Means baseline (no persistence) for comparison.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
from sklearn.cluster import KMeans

LABELS = {2: ["calm", "turbulent"], 3: ["calm", "normal", "turbulent"],
          4: ["calm", "normal", "elevated", "turbulent"]}
HMM_COLS = ["r", "log_rv", "dvix"]


@dataclass
class FittedHMM:
    model: GaussianHMM
    mean: np.ndarray
    std: np.ndarray
    order: np.ndarray  # order[i] = original state index of i-th lowest-variance regime
    k: int

    def standardise(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / self.std


def _cols(df: pd.DataFrame) -> list[str]:
    return [c for c in HMM_COLS if c in df.columns and df[c].notna().any()]


def fit_hmm(X: np.ndarray, k: int, restarts: int = 10, seed: int = 0) -> tuple[GaussianHMM, float]:
    best, best_ll = None, -np.inf
    for i in range(restarts):
        m = GaussianHMM(n_components=k, covariance_type="full", n_iter=200, tol=1e-3,
                        random_state=seed + i)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                m.fit(X)
                ll = m.score(X)
            except (ValueError, np.linalg.LinAlgError):
                continue
        if np.isfinite(ll) and ll > best_ll:
            best, best_ll = m, ll
    if best is None:
        raise RuntimeError("HMM failed to fit")
    return best, best_ll


def select_and_fit(X_raw: np.ndarray, ks=(2, 3, 4), restarts: int = 10) -> tuple[FittedHMM, dict]:
    mean, std = X_raw.mean(0), X_raw.std(0)
    X = (X_raw - mean) / std
    scores = {}
    fits = {}
    for k in ks:
        m, _ = fit_hmm(X, k, restarts)
        scores[k] = float(m.bic(X))
        fits[k] = m
    k = min(scores, key=scores.get)
    m = fits[k]
    order = np.argsort(m.covars_[:, 0, 0])  # variance of standardised return
    return FittedHMM(m, mean, std, order, k), scores


def filtered_probs(f: FittedHMM, X_raw: np.ndarray) -> np.ndarray:
    """Forward algorithm: P(state_t | x_1..x_t). Columns in regime order (calm -> turbulent)."""
    m = f.model
    X = f.standardise(X_raw)
    log_b = np.column_stack([
        multivariate_normal(m.means_[s], m.covars_[s], allow_singular=True).logpdf(X)
        for s in range(m.n_components)
    ])
    log_A = np.log(m.transmat_ + 1e-300)
    log_alpha = np.log(m.startprob_ + 1e-300) + log_b[0]
    log_alpha -= logsumexp(log_alpha)
    out = np.empty_like(log_b)
    out[0] = log_alpha
    for t in range(1, len(X)):
        log_alpha = logsumexp(log_alpha[:, None] + log_A, axis=0) + log_b[t]
        log_alpha -= logsumexp(log_alpha)
        out[t] = log_alpha
    return np.exp(out)[:, f.order]


def expected_durations(f: FittedHMM) -> np.ndarray:
    p = np.diag(f.model.transmat_)[f.order]
    return 1.0 / (1.0 - p)


def walk_forward(df: pd.DataFrame, start_idx: int = 1000, refit_every: int = 63,
                 restarts: int = 8, k_fixed: int | None = None) -> tuple[pd.DataFrame, list[dict]]:
    """Out-of-sample filtered regime probabilities. Refit on data <= t every `refit_every` days.

    The number of regimes is chosen by BIC on the first window and then held fixed so labels stay
    comparable across refits.
    """
    cols = _cols(df)
    data = df.dropna(subset=cols).reset_index(drop=True)
    X_all = data[cols].to_numpy()
    k = k_fixed
    if k is None:
        _, scores = select_and_fit(X_all[:start_idx], restarts=restarts)
        k = min(scores, key=scores.get)
    rows, log = [], []
    t0 = start_idx
    while t0 < len(data):
        t1 = min(t0 + refit_every, len(data))
        f, _ = select_and_fit(X_all[:t0], ks=(k,), restarts=restarts)
        # filter through all data up to t1-1 using params fitted on [:t0]; keep rows [t0, t1)
        p = filtered_probs(f, X_all[:t1])[t0:t1]
        rows.append(pd.DataFrame(p, columns=[f"p_{lab}" for lab in LABELS[k]])
                    .assign(trade_date=data["trade_date"].iloc[t0:t1].to_numpy()))
        print(f"  hmm refit through {data['trade_date'].iloc[t0 - 1].date()}", flush=True)
        log.append({"fit_end": str(data["trade_date"].iloc[t0 - 1].date()), "k": k,
                    "durations": expected_durations(f).round(1).tolist()})
        t0 = t1
    out = pd.concat(rows, ignore_index=True)
    probs = out[[c for c in out.columns if c.startswith("p_")]].to_numpy()
    out["vol_regime_raw"] = np.array(LABELS[k])[probs.argmax(1)]
    out["vol_regime"] = stabilise(out["vol_regime_raw"], probs.max(1))
    return out, log


def stabilise(labels: pd.Series, conf: np.ndarray, min_prob: float = 0.6, confirm: int = 2) -> pd.Series:
    """Publish a switch only after `confirm` consecutive days with prob > min_prob."""
    cur, streak_lab, streak = None, None, 0
    out = []
    for lab, c in zip(labels, conf, strict=True):
        if cur is None:
            cur = lab
        elif lab != cur and c > min_prob:
            streak = streak + 1 if lab == streak_lab else 1
            streak_lab = lab
            if streak >= confirm:
                cur, streak = lab, 0
        else:
            streak, streak_lab = 0, None
        out.append(cur)
    return pd.Series(out, index=labels.index)


def full_sample_smoothed(df: pd.DataFrame, restarts: int = 10) -> tuple[pd.DataFrame, dict]:
    """Historical narrative only (uses the whole sample => look-ahead). Never use for forecasting."""
    cols = _cols(df)
    data = df.dropna(subset=cols).reset_index(drop=True)
    f, scores = select_and_fit(data[cols].to_numpy(), restarts=restarts)
    post = f.model.predict_proba(f.standardise(data[cols].to_numpy()))[:, f.order]
    labs = LABELS[f.k]
    out = pd.DataFrame(post, columns=[f"p_{lab}" for lab in labs])
    out["trade_date"] = data["trade_date"].to_numpy()
    out["vol_regime"] = np.array(labs)[post.argmax(1)]
    A = f.model.transmat_[np.ix_(f.order, f.order)]
    info = {"k": f.k, "bic": scores, "transition_matrix": A.round(4).tolist(),
            "expected_duration_days": dict(zip(labs, expected_durations(f).round(1).tolist(),
                                               strict=True)),
            "regime_means_r": dict(zip(labs, (f.model.means_[f.order, 0] * f.std[0] + f.mean[0])
                                       .round(5).tolist(), strict=True))}
    return out, info


def trend_state(df: pd.DataFrame, theta: float = 0.03) -> pd.Series:
    up = (df["mom_63"] > theta) & (df["ma_gap_200"] > 0)
    down = (df["mom_63"] < -theta) & (df["ma_gap_200"] < 0)
    out = pd.Series("sideways", index=df.index)
    out[up] = "up"
    out[down] = "down"
    out[df["ma_gap_200"].isna()] = None
    return out


def kmeans_baseline(df: pd.DataFrame, k: int = 3, train_end: int = 1000) -> pd.Series:
    """Fit on the first `train_end` rows, label everything (no persistence, flickers by design)."""
    cols = ["r", "roll_vol_21", "range"]
    data = df.dropna(subset=cols)
    X = data[cols].to_numpy()
    mu, sd = X[:train_end].mean(0), X[:train_end].std(0)
    km = KMeans(n_clusters=k, n_init=20, random_state=0).fit((X[:train_end] - mu) / sd)
    order = np.argsort(km.cluster_centers_[:, 1])
    rank = np.empty(k, int)
    rank[order] = np.arange(k)
    lab = rank[km.predict((X - mu) / sd)]
    return pd.Series(np.array(LABELS[k])[lab], index=data.index)
