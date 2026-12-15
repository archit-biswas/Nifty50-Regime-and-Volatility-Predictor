"""One-day VaR and ES. Convention: VaR and ES are POSITIVE loss numbers for the log return of t+1,
issued at the close of t. Mean return is taken as zero (standard for 1-day risk)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize, stats

ALPHAS = (0.95, 0.99)
ES_ALPHA = 0.975


def _std_t_ppf(p: float, nu: float) -> float:
    """Quantile of a Student-t scaled to unit variance."""
    return stats.t.ppf(p, nu) * np.sqrt((nu - 2) / nu)


def _std_t_es(a: float, nu: float) -> float:
    """ES (positive) at level a of a unit-variance Student-t."""
    q = stats.t.ppf(1 - a, nu)
    es = (stats.t.pdf(q, nu) / (1 - a)) * (nu + q**2) / (nu - 1)
    return es * np.sqrt((nu - 2) / nu)


def historical(r: pd.Series, window: int = 500) -> pd.DataFrame:
    out = {}
    roll = r.rolling(window, min_periods=window)
    for a in ALPHAS:
        out[f"var_{int(a*100)}"] = -roll.quantile(1 - a)
    q = roll.quantile(1 - ES_ALPHA)
    out["var_975"] = -q
    vals = r.to_numpy()
    es = np.full(len(r), np.nan)
    for t in range(window - 1, len(r)):
        w = vals[t - window + 1:t + 1]
        es[t] = -w[w <= q.iloc[t]].mean()
    out["es_975"] = es
    return pd.DataFrame(out, index=r.index)


def parametric(sigma: pd.Series, dist: str = "normal", nu: pd.Series | None = None) -> pd.DataFrame:
    out = {}
    if dist == "normal":
        for a in ALPHAS:
            out[f"var_{int(a*100)}"] = sigma * stats.norm.ppf(a)
        z = stats.norm.ppf(ES_ALPHA)
        out["var_975"] = sigma * z
        out["es_975"] = sigma * stats.norm.pdf(z) / (1 - ES_ALPHA)
    else:
        n = nu.clip(lower=2.5).fillna(6.0)
        for a in ALPHAS:
            out[f"var_{int(a*100)}"] = -sigma * np.array([_std_t_ppf(1 - a, v) for v in n])
        out["var_975"] = -sigma * np.array([_std_t_ppf(1 - ES_ALPHA, v) for v in n])
        out["es_975"] = sigma * np.array([_std_t_es(ES_ALPHA, v) for v in n])
    return pd.DataFrame(out, index=sigma.index)


def filtered_hs(r: pd.Series, sigma_fit: pd.Series, sigma_next: pd.Series, window: int = 1000
                ) -> pd.DataFrame:
    """FHS: standardise past returns by their own (ex-ante) sigma, rescale by tomorrow's sigma."""
    z = (r / sigma_fit).to_numpy()
    out = np.full((len(r), 4), np.nan)
    for t in range(window, len(r)):
        w = z[t - window + 1:t + 1]
        w = w[np.isfinite(w)]
        if len(w) < window // 2 or not np.isfinite(sigma_next.iloc[t]):
            continue
        s = sigma_next.iloc[t]
        q95, q99, q975 = np.quantile(w, [0.05, 0.01, 1 - ES_ALPHA])
        out[t] = [-s * q95, -s * q99, -s * q975, -s * w[w <= q975].mean()]
    return pd.DataFrame(out, columns=["var_95", "var_99", "var_975", "es_975"], index=r.index)


def regime_mixture(r: pd.Series, probs: pd.DataFrame, labels: pd.Series, refit_every: int = 21,
                   min_obs: int = 30) -> pd.DataFrame:
    """Mixture of per-regime normals weighted by today's filtered regime probabilities.

    Per-regime mean/sd are estimated from past days carrying that (out-of-sample) regime label,
    refreshed every `refit_every` days. A mixture of normals is itself fat-tailed.
    """
    regs = [c[2:] for c in probs.columns]
    out = np.full((len(r), 4), np.nan)
    rv, lab = r.to_numpy(), labels.to_numpy()
    P = probs.to_numpy()
    mu = sd = None
    first = np.argmax(np.isfinite(P).all(1))
    for t in range(first, len(r)):
        if not np.isfinite(P[t]).all():
            continue
        if mu is None or (t - first) % refit_every == 0:
            mu, sd = np.zeros(len(regs)), np.zeros(len(regs))
            past_r, past_l = rv[:t + 1], lab[:t + 1]
            for k, g in enumerate(regs):
                x = past_r[(past_l == g) & np.isfinite(past_r)]
                if len(x) < min_obs:
                    x = past_r[np.isfinite(past_r)][-500:]
                mu[k], sd[k] = x.mean(), x.std()
        p = P[t] / P[t].sum()

        def cdf(x, p=p, mu=mu, sd=sd):
            return float(p @ stats.norm.cdf((x - mu) / sd))

        lo, hi = -1.0, 1.0
        q = {}
        for a in (0.95, 0.99, ES_ALPHA):
            q[a] = optimize.brentq(lambda x, a=a: cdf(x) - (1 - a), lo, hi)
        a_k = (q[ES_ALPHA] - mu) / sd
        es = -(p @ (mu * stats.norm.cdf(a_k) - sd * stats.norm.pdf(a_k))) / (1 - ES_ALPHA)
        out[t] = [-q[0.95], -q[0.99], -q[ES_ALPHA], es]
    return pd.DataFrame(out, columns=["var_95", "var_99", "var_975", "es_975"], index=r.index)
