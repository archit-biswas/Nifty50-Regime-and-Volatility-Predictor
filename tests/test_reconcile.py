import pandas as pd

from nifty_core.reconcile import reconcile


def frame(rows):
    return pd.DataFrame(rows, columns=["trade_date", "open", "high", "low", "close"]).assign(
        trade_date=lambda d: pd.to_datetime(d["trade_date"]))


PRIMARY = frame([
    ("2020-01-01", 100, 101, 99, 100.00),    # identical          -> OK
    ("2020-01-02", 100, 101, 99, 100.00),    # 0.03% diff          -> OK
    ("2020-01-03", 100, 101, 99, 100.00),    # 0.5% diff           -> BREAK_RESOLVED
    ("2020-01-06", 100, 101, 99, 100.00),    # 5% diff             -> QUARANTINE
    ("2020-01-07", 100, 101, 99, 100.00),    # missing in Yahoo    -> UNVALIDATED
])
VALIDATION = frame([
    ("2020-01-01", 100, 101, 99, 100.00),
    ("2020-01-02", 100, 101, 99, 100.03),
    ("2020-01-03", 100, 101, 99, 100.50),
    ("2020-01-06", 100, 101, 99, 105.00),
    ("2020-01-08", 100, 101, 99, 100.00),    # missing in primary  -> MISSING_PRIMARY
])


def test_status_per_tolerance_band():
    res = reconcile(PRIMARY, VALIDATION)
    status = dict(zip(res.canonical["trade_date"].dt.strftime("%m-%d"), res.canonical["recon_status"]))
    assert status == {"01-01": "OK", "01-02": "OK", "01-03": "BREAK_RESOLVED",
                      "01-06": "QUARANTINE", "01-07": "UNVALIDATED"}


def test_primary_values_always_win_and_validation_never_fills():
    res = reconcile(PRIMARY, VALIDATION)
    assert (res.canonical["close"] == 100.0).all()
    assert pd.Timestamp("2020-01-08") not in set(res.canonical["trade_date"])
    assert list(res.missing_primary["trade_date"]) == [pd.Timestamp("2020-01-08")]


def test_breaks_logged_with_severity():
    res = reconcile(PRIMARY, VALIDATION)
    assert set(res.breaks["severity"]) == {"break", "quarantine"}
    assert len(res.breaks) == 2 and set(res.breaks["field"]) == {"close"}
