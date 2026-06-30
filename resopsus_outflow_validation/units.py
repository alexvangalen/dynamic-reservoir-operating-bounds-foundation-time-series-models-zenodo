"""Unit conversions used by the outflow validation pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .paths import M3_PER_MCM, SECONDS_PER_DAY


def cumecs_to_m3_day(values: pd.Series | np.ndarray | float) -> pd.Series | np.ndarray | float:
    """Convert cubic metres per second to cubic metres per day."""
    return pd.to_numeric(values, errors="coerce") * SECONDS_PER_DAY


def mcm_to_m3(values: pd.Series | np.ndarray | float) -> pd.Series | np.ndarray | float:
    """Convert million cubic metres to cubic metres."""
    return pd.to_numeric(values, errors="coerce") * M3_PER_MCM


def add_epiweek(dates: pd.Series | pd.DatetimeIndex) -> pd.Series:
    """Return ISO week numbers clipped to the 1-52 seasonal-bound convention."""
    timestamps = pd.to_datetime(pd.Series(dates), errors="coerce")
    weeks = timestamps.dt.isocalendar().week.astype("Int64")
    return weeks.clip(upper=52).astype("Int64")
