import numpy as np
import pandas as pd

from nifty_core.models import regime


def two_regime_data(seed=0):
    rng = np.random.default_rng(seed)
    states = np.repeat([0, 1, 0, 1, 0], [300, 150, 300, 150, 300])
    sd = np.where(states == 0, 0.005, 0.03)
    r = rng.normal(0, sd)
    log_rv = np.log(sd**2) + rng.normal(0, 0.3, len(sd))
    return np.column_stack([r, log_rv]), states


def test_filtered_probs_sum_to_one_and_recover_planted_regimes():
    X, states = two_regime_data()
    f, _ = regime.select_and_fit(X, ks=(2,), restarts=3)
    p = regime.filtered_probs(f, X)
    assert np.allclose(p.sum(1), 1)
    acc = ((p[:, 1] > 0.5).astype(int) == states).mean()
    assert acc > 0.9


def test_filtering_equals_smoothing_at_last_step():
    X, _ = two_regime_data(1)
    f, _ = regime.select_and_fit(X, ks=(2,), restarts=2)
    filt = regime.filtered_probs(f, X)
    smooth = f.model.predict_proba(f.standardise(X))[:, f.order]
    assert np.allclose(filt[-1], smooth[-1], atol=1e-6)


def test_filtered_probs_have_no_look_ahead():
    X, _ = two_regime_data(2)
    f, _ = regime.select_and_fit(X, ks=(2,), restarts=2)
    a = regime.filtered_probs(f, X)
    X2 = X.copy()
    X2[800:] *= 5
    b = regime.filtered_probs(f, X2)
    assert np.allclose(a[:800], b[:800])


def test_stabilise_requires_confirmation():
    lab = pd.Series(["calm", "turbulent", "calm", "turbulent", "turbulent", "turbulent"])
    out = regime.stabilise(lab, np.full(6, 0.9), confirm=2)
    assert list(out) == ["calm", "calm", "calm", "calm", "turbulent", "turbulent"]
