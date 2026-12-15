"""Look-ahead tests: values at t must not change when data after t changes."""

import numpy as np
import pandas as pd

from nifty_core import features


def gold_frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    close = 1000 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    open_ = close * np.exp(rng.normal(0, 0.003, n))
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.01, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.01, n))
    return pd.DataFrame({"trade_date": pd.bdate_range("2010-01-01", periods=n), "open": open_,
                         "high": high, "low": low, "close": close, "session_type": "regular",
                         "has_full_ohlc": True})


FEATURE_COLS = ["r", "rv_gk", "rv_w", "rv_m", "roll_vol_21", "roll_vol_63", "ewma_var", "drawdown",
                "ma_gap_200", "mom_63", "range", "gap"]


def test_features_are_point_in_time():
    g = gold_frame()
    base = features.modelling_frame(g)
    cut = 300
    g2 = g.copy()
    rng = np.random.default_rng(1)
    g2.loc[cut + 1:, ["open", "high", "low", "close"]] *= rng.uniform(0.5, 2.0, (len(g) - cut - 1, 1))
    pert = features.modelling_frame(g2)
    pd.testing.assert_frame_equal(base.loc[:cut, FEATURE_COLS], pert.loc[:cut, FEATURE_COLS])


def test_special_sessions_dropped():
    g = gold_frame(50)
    g.loc[10, "session_type"] = "weekend_special"
    df = features.modelling_frame(g)
    assert len(df) == 49 and g.loc[10, "trade_date"] not in set(df["trade_date"])


def test_future_variance_target_uses_next_h_days_only():
    df = pd.DataFrame({"rv_gk": [1.0, 2.0, 3.0, 4.0, 5.0]})
    t = features.future_variance(df, 2)
    assert t.iloc[0] == 5.0 and t.iloc[2] == 9.0 and np.isnan(t.iloc[4])
