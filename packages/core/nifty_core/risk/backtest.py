"""VaR / ES backtests: Kupiec POF, Christoffersen independence + conditional coverage,
Basel traffic light (250 days, 99%), Acerbi-Szekely Z2 for ES, per-regime hit rates."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def _ll(p: float, n1: int, n0: int) -> float:
    p = min(max(p, 1e-12), 1 - 1e-12)
    return n1 * np.log(p) + n0 * np.log(1 - p)


def kupiec(hits: np.ndarray, alpha: float) -> tuple[float, float]:
    hits = np.asarray(hits, bool)
    n, x = len(hits), int(hits.sum())
    p = 1 - alpha
    lr = -2 * (_ll(p, x, n - x) - _ll(x / n, x, n - x))
    return float(lr), float(stats.chi2.sf(lr, 1))


def christoffersen(hits: np.ndarray, alpha: float) -> dict:
    h = np.asarray(hits, int)
    a, b = h[:-1], h[1:]
    n00 = int(((a == 0) & (b == 0)).sum())
    n01 = int(((a == 0) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum())
    n11 = int(((a == 1) & (b == 1)).sum())
    pi0 = n01 / max(n00 + n01, 1)
    pi1 = n11 / max(n10 + n11, 1)
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    lr_ind = -2 * (_ll(pi, n01 + n11, n00 + n10) - (_ll(pi0, n01, n00) + _ll(pi1, n11, n10)))
    lr_uc, _ = kupiec(hits, alpha)
    lr_cc = lr_uc + lr_ind
    return {"lr_ind": float(lr_ind), "p_ind": float(stats.chi2.sf(lr_ind, 1)),
            "lr_cc": float(lr_cc), "p_cc": float(stats.chi2.sf(lr_cc, 2)),
            "p_breach_after_breach": float(pi1)}


def traffic_light(exceptions: int) -> str:
    return "green" if exceptions <= 4 else ("amber" if exceptions <= 9 else "red")


def rolling_traffic_light(hits_99: pd.Series, window: int = 250) -> pd.Series:
    n = hits_99.astype(float).rolling(window, min_periods=window).sum()
    return n.map(lambda x: traffic_light(int(x)) if np.isfinite(x) else None)


def acerbi_szekely_z2(loss: np.ndarray, var: np.ndarray, es: np.ndarray, alpha: float) -> float:
    """Z2 ~ 0 if ES is correct; negative => risk underestimated. (Losses positive.)"""
    hits = loss > var
    return float(1 - (loss * hits / es).sum() / (len(loss) * (1 - alpha)))


def clopper_pearson(x: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    a = 1 - conf
    lo = stats.beta.ppf(a / 2, x, n - x + 1) if x > 0 else 0.0
    hi = stats.beta.ppf(1 - a / 2, x + 1, n - x) if x < n else 1.0
    return float(lo), float(hi)


def summarise(r_next: pd.Series, risk: pd.DataFrame, regimes: pd.Series | None = None) -> dict:
    """r_next: realised log return of t+1 aligned to issue date t."""
    ok = r_next.notna() & risk["var_99"].notna() & risk["var_95"].notna()
    loss = -r_next[ok].to_numpy()
    out = {"n": int(ok.sum())}
    for a, col in ((0.95, "var_95"), (0.99, "var_99")):
        hits = loss > risk.loc[ok, col].to_numpy()
        _lr, p = kupiec(hits, a)
        ch = christoffersen(hits, a)
        out[col] = {"expected_rate": round(1 - a, 4), "hit_rate": round(float(hits.mean()), 4),
                    "exceptions": int(hits.sum()), "kupiec_p": round(p, 4),
                    "christoffersen_p_ind": round(ch["p_ind"], 4),
                    "christoffersen_p_cc": round(ch["p_cc"], 4)}
        if regimes is not None:
            reg = regimes[ok].to_numpy()
            per = {}
            for g in pd.unique(reg[pd.notna(reg)]):
                m = reg == g
                x, n = int(hits[m].sum()), int(m.sum())
                lo, hi = clopper_pearson(x, n)
                per[str(g)] = {"n": n, "exceptions": x, "hit_rate": round(x / n, 4),
                               "ci95": [round(lo, 4), round(hi, 4)]}
            out[col]["by_regime"] = per
    hits99 = pd.Series(loss > risk.loc[ok, "var_99"].to_numpy(), index=r_next[ok].index)
    tl = rolling_traffic_light(hits99)
    out["traffic_light_share"] = tl.value_counts(normalize=True).round(3).to_dict()
    out["traffic_light_latest"] = tl.dropna().iloc[-1] if tl.notna().any() else None
    es = risk.loc[ok, "es_975"].to_numpy()
    var975 = None
    if "var_975" in risk:
        var975 = risk.loc[ok, "var_975"].to_numpy()
    if var975 is not None:
        out["es_975_z2"] = round(acerbi_szekely_z2(loss, var975, es, 0.975), 4)
    return out
