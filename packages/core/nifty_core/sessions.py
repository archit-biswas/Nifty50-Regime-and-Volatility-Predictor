"""Session classification: separate regular sessions from special (weekend / short) sessions.

Special sessions (Diwali Muhurat, budget-day Saturdays, other weekend sessions) are real but are
often ~1 hour long, so their returns are not comparable with a regular day.

Rules (transparent, no external list needed):
  * weekend_special: trade_date falls on Saturday or Sunday
  * short_session:   weekday whose high-low range is < 25% of the trailing 63-day median range
                     (point-in-time: the median uses only earlier days)
  * regular:         everything else
"""

from __future__ import annotations

import pandas as pd

SHORT_RANGE_FRACTION = 0.25


def classify(df: pd.DataFrame) -> pd.Series:
    rng = (df["high"] - df["low"]) / df["close"]
    trailing_median = rng.shift(1).rolling(63, min_periods=20).median()
    weekend = df["trade_date"].dt.dayofweek >= 5
    short = (~weekend) & rng.notna() & (rng < SHORT_RANGE_FRACTION * trailing_median)
    out = pd.Series("regular", index=df.index)
    out[short] = "short_session"
    out[weekend] = "weekend_special"
    return out
