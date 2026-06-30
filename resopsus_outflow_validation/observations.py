"""ResOpsUS daily observation loading and validation split helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import DEFAULT_CUTOFF_DATE, RESOPSUS_DIR
from .units import add_epiweek, cumecs_to_m3_day, mcm_to_m3


@dataclass(frozen=True)
class ValidationContext:
    """Pre-2010 training context and post-2010 validation data for one dam."""

    training: pd.DataFrame
    validation: pd.DataFrame
    demand_by_week_m3_day: pd.Series
    average_outflow_m3_day: float
    average_inflow_m3_day: float
    training_days: int
    validation_days: int
    cutoff_date: pd.Timestamp


def _quality_flags(frame: pd.DataFrame) -> pd.Series:
    flags: list[str] = []
    for row in frame.itertuples(index=False):
        row_flags: list[str] = []
        if pd.isna(row.date):
            row_flags.append("missing_date")
        if pd.isna(row.storage_mcm):
            row_flags.append("missing_storage")
        elif row.storage_mcm < 0:
            row_flags.append("negative_storage")
        if pd.isna(row.inflow_m3_day):
            row_flags.append("missing_inflow")
        elif row.inflow_m3_day < 0:
            row_flags.append("negative_inflow")
        if pd.isna(row.outflow_m3_day):
            row_flags.append("missing_outflow")
        elif row.outflow_m3_day < 0:
            row_flags.append("negative_outflow")
        flags.append(";".join(row_flags) if row_flags else "ok")
    return pd.Series(flags, index=frame.index)


def read_resopsus_observations(dam_id: int, resopsus_dir: Path = RESOPSUS_DIR) -> pd.DataFrame:
    """Read one ResOpsUS daily file and normalize storage/inflow/outflow units.

    ResOpsUS stores storage in MCM and flows in cumecs. The validation wrapper
    runs the POINTDATA-style scalar model in m3 and m3/day, so both unit systems
    are retained in the output.
    """
    path = resopsus_dir / "time_series_all" / f"ResOpsUS_{int(dam_id)}.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    raw = pd.read_csv(path, usecols=["date", "storage", "inflow", "outflow"], na_values=["NA", ""])
    frame = pd.DataFrame(
        {
            "dam_id": int(dam_id),
            "date": pd.to_datetime(raw["date"], errors="coerce"),
            "storage_mcm": pd.to_numeric(raw["storage"], errors="coerce"),
            "inflow_cumecs": pd.to_numeric(raw["inflow"], errors="coerce"),
            "outflow_cumecs": pd.to_numeric(raw["outflow"], errors="coerce"),
        }
    )
    frame["epiweek"] = add_epiweek(frame["date"])
    frame["storage_m3"] = mcm_to_m3(frame["storage_mcm"])
    frame["inflow_m3_day"] = cumecs_to_m3_day(frame["inflow_cumecs"])
    frame["outflow_m3_day"] = cumecs_to_m3_day(frame["outflow_cumecs"])
    frame["quality_flags"] = _quality_flags(frame)
    return frame[
        [
            "dam_id",
            "date",
            "epiweek",
            "storage_mcm",
            "storage_m3",
            "inflow_cumecs",
            "inflow_m3_day",
            "outflow_cumecs",
            "outflow_m3_day",
            "quality_flags",
        ]
    ].sort_values("date")


def complete_observation_rows(observations: pd.DataFrame) -> pd.DataFrame:
    """Return rows with finite nonnegative storage, inflow, and outflow."""
    required = ["date", "storage_m3", "inflow_m3_day", "outflow_m3_day", "epiweek"]
    complete = observations.dropna(subset=required).copy()
    complete = complete[
        (complete["storage_m3"] >= 0)
        & (complete["inflow_m3_day"] >= 0)
        & (complete["outflow_m3_day"] >= 0)
    ]
    complete["epiweek"] = complete["epiweek"].astype(int)
    return complete


def weekly_outflow_climatology(training: pd.DataFrame, fallback: float) -> pd.Series:
    """Pre-validation weekly observed-outflow climatology used as demand proxy."""
    if training.empty:
        return pd.Series({week: fallback for week in range(1, 53)}, dtype=float)
    by_week = training.groupby("epiweek")["outflow_m3_day"].mean()
    fallback_value = float(by_week.mean()) if np.isfinite(by_week.mean()) else float(fallback)
    return pd.Series({week: float(by_week.get(week, fallback_value)) for week in range(1, 53)}, dtype=float)


def validation_context(
    observations: pd.DataFrame,
    cutoff_date: str | pd.Timestamp = DEFAULT_CUTOFF_DATE,
    min_training_days: int = 365,
    min_validation_days: int = 3650,
) -> tuple[ValidationContext | None, str | None]:
    """Build a leak-safe pre-cutoff training context and post-cutoff validation set."""
    cutoff = pd.Timestamp(cutoff_date)
    complete = complete_observation_rows(observations)
    if complete.empty:
        return None, "no_complete_storage_inflow_outflow_days"

    training = complete[complete["date"] < cutoff].copy()
    validation = complete[complete["date"] >= cutoff].copy()
    if len(training) < min_training_days:
        return None, f"insufficient_pre_cutoff_training_days:{len(training)}"
    if len(validation) < min_validation_days:
        return None, f"insufficient_post_cutoff_validation_days:{len(validation)}"

    average_outflow = float(training["outflow_m3_day"].mean())
    average_inflow = float(training["inflow_m3_day"].mean())
    if not np.isfinite(average_outflow) or average_outflow < 0:
        return None, "missing_training_average_outflow"
    if not np.isfinite(average_inflow) or average_inflow < 0:
        return None, "missing_training_average_inflow"

    return (
        ValidationContext(
            training=training,
            validation=validation,
            demand_by_week_m3_day=weekly_outflow_climatology(training, fallback=average_outflow),
            average_outflow_m3_day=average_outflow,
            average_inflow_m3_day=average_inflow,
            training_days=len(training),
            validation_days=len(validation),
            cutoff_date=cutoff,
        ),
        None,
    )
