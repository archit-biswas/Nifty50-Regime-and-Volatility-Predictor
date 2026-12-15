import numpy as np
import pandas as pd

from nifty_core import quality


def frame(rows):
    return pd.DataFrame(rows, columns=["trade_date", "open", "high", "low", "close"]).assign(
        trade_date=lambda d: pd.to_datetime(d["trade_date"]))


def test_clean_frame_has_no_issues():
    df = frame([("2020-01-01", 100, 102, 99, 101), ("2020-01-02", 101, 103, 100, 102)])
    assert quality.run_all(df).empty


def test_ohlc_integrity_flags_low_above_close():
    df = frame([("2020-01-01", 100, 102, 101.5, 101)])
    issues = quality.ohlc_integrity(df)
    assert list(issues["rule"]) == ["ohlc_integrity"]


def test_close_only_rows_are_not_integrity_failures():
    df = frame([("1995-11-03", np.nan, np.nan, np.nan, 1000.0)])
    assert quality.ohlc_integrity(df).empty


def test_return_bound_flags_implausible_jump():
    df = frame([("2020-01-01", 100, 100, 100, 100), ("2020-01-02", 130, 130, 130, 130)])
    issues = quality.return_bound(df)
    assert len(issues) == 1 and issues.iloc[0]["severity"] == "blocking"


def test_flat_bar_and_stale_close_warn():
    df = frame([("2020-01-01", 100, 101, 99, 100), ("2020-01-02", 100, 100, 100, 100)])
    rules = set(quality.run_all(df)["rule"])
    assert {"flat_bar", "stale_close"} <= rules


def test_duplicate_dates_blocking():
    df = frame([("2020-01-01", 100, 101, 99, 100), ("2020-01-01", 100, 101, 99, 100)])
    assert "duplicate_date" in set(quality.run_all(df)["rule"])


def test_vix_bound_is_configurable():
    df = frame([("2020-01-01", 20, 20, 20, 20), ("2020-01-02", 27, 27, 27, 27)])  # +30% VIX day
    assert "return_bound" in set(quality.run_all(df)["rule"])
    assert "return_bound" not in set(quality.run_all(df, max_abs_log_return=1.0)["rule"])
