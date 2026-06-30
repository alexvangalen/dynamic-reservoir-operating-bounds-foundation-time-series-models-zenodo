"""Shared helpers for turning Chronos forecasts into reservoir bounds."""

from __future__ import annotations

import numpy as np
import pandas as pd

from point_reservoir_model import add_epiweek


def calendar_covariates(dates: pd.Series | pd.DatetimeIndex) -> pd.DataFrame:
    timestamps = pd.to_datetime(pd.Series(dates))
    epiweek = add_epiweek(timestamps)
    month = timestamps.dt.month.astype(int)
    return pd.DataFrame(
        {
            "epiweek": epiweek.astype(int),
            "epiweek_sin": np.sin(2 * np.pi * epiweek / 52),
            "epiweek_cos": np.cos(2 * np.pi * epiweek / 52),
            "month": month,
            "month_sin": np.sin(2 * np.pi * month / 12),
            "month_cos": np.cos(2 * np.pi * month / 12),
        }
    )


def sanitize_covariate_name(name: str) -> str:
    return (
        name.strip()
        .replace(" ", "_")
        .replace("/", "_")
        .replace("-", "_")
        .replace("__", "_")
    )


def ensure_physical_bounds(bounds: pd.DataFrame) -> pd.DataFrame:
    frame = bounds.copy()
    frame["conservation_pct"] = pd.to_numeric(frame["conservation_pct"], errors="coerce").clip(lower=0)
    frame["flood_pct"] = pd.to_numeric(frame["flood_pct"], errors="coerce").clip(lower=0)
    frame["flood_pct"] = np.maximum(frame["flood_pct"], frame["conservation_pct"])
    return frame


def complete_weekly_bounds(bounds: pd.DataFrame) -> pd.DataFrame:
    """Interpolate one or more seasonal bound points to 52 epiweeks per dam."""
    rows: list[pd.DataFrame] = []
    for dam_id, group in bounds.groupby("dam_id"):
        weekly = (
            group.groupby("epiweek", as_index=True)[["flood_pct", "conservation_pct"]]
            .agg({"flood_pct": "max", "conservation_pct": "min"})
            .reindex(range(1, 53))
        )
        weekly[["flood_pct", "conservation_pct"]] = weekly[["flood_pct", "conservation_pct"]].interpolate(
            limit_direction="both"
        )
        weekly["dam_id"] = int(dam_id)
        weekly = weekly.reset_index().rename(columns={"index": "epiweek"})
        rows.append(weekly)
    if not rows:
        return pd.DataFrame(columns=["dam_id", "epiweek", "flood_pct", "conservation_pct"])
    return ensure_physical_bounds(pd.concat(rows, ignore_index=True))


def _quantile_column(pred_df: pd.DataFrame, quantile: float):
    if quantile in pred_df.columns:
        return quantile
    candidates = [
        str(quantile),
        f"{float(quantile):.6f}".rstrip("0").rstrip("."),
        f"{float(quantile):.4f}".rstrip("0").rstrip("."),
        f"{float(quantile):.3f}".rstrip("0").rstrip("."),
    ]
    for column in candidates:
        if column in pred_df.columns:
            return column
    numeric = pd.to_numeric(pd.Index(pred_df.columns), errors="coerce")
    matches = [
        column
        for column, value in zip(pred_df.columns, numeric)
        if pd.notna(value) and abs(float(value) - float(quantile)) < 1e-9
    ]
    return matches[0] if matches else quantile


def chronos_forecast_to_weekly_bounds(
    pred_df: pd.DataFrame,
    model_name: str,
    id_column: str = "dam_id",
    timestamp_column: str = "timestamp",
    lower_quantile: float = 0.1,
    upper_quantile: float = 0.9,
) -> pd.DataFrame:
    """Convert Chronos quantile forecasts to the common bound CSV shape."""
    lower_col = _quantile_column(pred_df, lower_quantile)
    upper_col = _quantile_column(pred_df, upper_quantile)
    required = {id_column, timestamp_column, lower_col, upper_col}
    missing = [col for col in required if col not in pred_df.columns]
    if missing:
        raise ValueError(f"Chronos output is missing required columns: {missing}")

    bounds = pred_df[[id_column, timestamp_column, lower_col, upper_col]].copy()
    bounds = bounds.rename(
        columns={
            id_column: "dam_id",
            timestamp_column: "timestamp",
            lower_col: "conservation_pct",
            upper_col: "flood_pct",
        }
    )
    bounds["dam_id"] = bounds["dam_id"].astype(int)
    bounds["epiweek"] = add_epiweek(bounds["timestamp"])
    weekly = complete_weekly_bounds(bounds[["dam_id", "epiweek", "flood_pct", "conservation_pct"]])
    weekly.insert(0, "model_name", model_name)
    weekly.insert(1, "prediction_type", "bound_timeseries")
    return weekly[["model_name", "prediction_type", "dam_id", "epiweek", "flood_pct", "conservation_pct"]]
