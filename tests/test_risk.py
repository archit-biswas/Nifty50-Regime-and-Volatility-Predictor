import numpy as np
import pandas as pd
from scipy import stats

from nifty_core.evaluation.metrics import diebold_mariano, qlike
from nifty_core.risk import backtest
from nifty_core.risk import var as varmod


def test_kupiec_accepts_correct_rate_and_rejects_double_rate():
    hits = np.zeros(1000, bool)
    hits[::100] = True  # exactly 1%
    assert backtest.kupiec(hits, 0.99)[1] > 0.9
    hits2 = np.zeros(1000, bool)
    hits2[::33] = True  # ~3%
    assert backtest.kupiec(hits2, 0.99)[1] < 0.01


def test_christoffersen_detects_clustering():
    hits = np.zeros(1000, bool)
    hits[500:510] = True  # 10 clustered breaches
    assert backtest.christoffersen(hits, 0.99)["p_ind"] < 0.01


def test_traffic_light_zones():
    assert [backtest.traffic_light(x) for x in (0, 4, 5, 9, 10)] == \
        ["green", "green", "amber", "amber", "red"]


def test_parametric_normal_matches_textbook_and_is_ordered():
    sig = pd.Series([0.01])
    r = varmod.parametric(sig, "normal")
    assert np.isclose(r["var_99"].iloc[0], 0.01 * 2.326348, atol=1e-6)
    assert r["var_99"].iloc[0] > r["var_95"].iloc[0]
    assert r["es_975"].iloc[0] >= r["var_975"].iloc[0]


def test_student_t_is_fatter_than_normal_at_99():
    sig = pd.Series([0.01])
    t = varmod.parametric(sig, "t", pd.Series([4.0]))
    n = varmod.parametric(sig, "normal")
    assert t["var_99"].iloc[0] > n["var_99"].iloc[0]


def test_unit_variance_t_es_matches_simulation():
    rng = np.random.default_rng(0)
    nu = 5.0
    x = stats.t.rvs(nu, size=2_000_000, random_state=rng) * np.sqrt((nu - 2) / nu)
    q = np.quantile(x, 0.025)
    assert np.isclose(varmod._std_t_es(0.975, nu), -x[x <= q].mean(), rtol=0.01)


def test_qlike_minimised_at_truth_and_dm_sign():
    y = np.full(500, 2.0)
    assert qlike(y, y).max() < 1e-12
    good, bad = qlike(y, y * 1.01), qlike(y, y * 1.5)
    stat, p = diebold_mariano(good + np.random.default_rng(0).normal(0, 1e-3, 500), bad)
    assert stat < 0 and p < 0.01
