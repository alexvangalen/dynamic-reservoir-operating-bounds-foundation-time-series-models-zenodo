"""Daily simulation layer connecting weekly bounds to ResOpsUS observations."""

from __future__ import annotations

import pandas as pd

from .observations import ValidationContext
from .pointdata_turner import pointdata_turner_step

SIMULATION_MODES = ["RS_OBS", "RS_MONTHLY", "RS_SIM"]


def storage_state_for_mode(
    *,
    mode: str,
    observed_storage_m3: float,
    previous_storage_m3: float,
    date,
    previous_month,
) -> tuple[float, object]:
    """Return the storage state for a simulation mode and updated month key."""
    current_month = pd.Timestamp(date).to_period("M")
    if mode == "RS_OBS":
        return float(observed_storage_m3), current_month
    if mode == "RS_MONTHLY" and previous_month != current_month:
        return float(observed_storage_m3), current_month
    return float(previous_storage_m3), current_month


def simulate_reservoir(
    validation: pd.DataFrame,
    weekly_bounds: pd.DataFrame,
    context: ValidationContext,
    *,
    dam_id: int,
    capacity_m3: float,
    use_code: int,
    model_name: str,
    mode: str,
    environmental_flow_fraction: float = 0.10,
) -> pd.DataFrame:
    """Run a storage-state mode through the POINTDATA-compatible scalar wrapper."""
    if mode not in SIMULATION_MODES:
        raise ValueError(f"Unknown simulation mode: {mode}")
    if len(weekly_bounds) != 52:
        raise ValueError("weekly_bounds must contain exactly 52 epiweeks")

    bounds = weekly_bounds[["epiweek", "flood_pct", "conservation_pct"]].copy()
    bounds["epiweek"] = bounds["epiweek"].astype(int)
    data = validation.merge(bounds, on="epiweek", how="left").sort_values("date")
    if data[["flood_pct", "conservation_pct"]].isna().any().any():
        raise ValueError("validation data could not be matched to all weekly bounds")

    previous_storage = float(data["storage_m3"].dropna().iloc[0])
    previous_month = None
    env_flow = environmental_flow_fraction * max(float(context.average_outflow_m3_day), 0.0)
    rows: list[dict[str, object]] = []
    for row in data.itertuples(index=False):
        storage_state, previous_month = storage_state_for_mode(
            mode=mode,
            observed_storage_m3=float(row.storage_m3),
            previous_storage_m3=previous_storage,
            date=row.date,
            previous_month=previous_month,
        )
        result = pointdata_turner_step(
            storage_m3=storage_state,
            capacity_m3=capacity_m3,
            avg_outflow_m3_day=context.average_outflow_m3_day,
            flood_pct=float(row.flood_pct),
            conservation_pct=float(row.conservation_pct),
            inflow_m3_day=float(row.inflow_m3_day),
            demand_m3_day=float(context.demand_by_week_m3_day.get(int(row.epiweek), 0.0)),
            environmental_flow_m3_day=env_flow,
            use_code=use_code,
        )
        if mode in {"RS_MONTHLY", "RS_SIM"}:
            previous_storage = result.storage_after_m3
        rows.append(
            {
                "dam_id": int(dam_id),
                "model_name": model_name,
                "simulation_mode": mode,
                "date": row.date,
                "epiweek": int(row.epiweek),
                "capacity_m3": capacity_m3,
                "observed_storage_m3": float(row.storage_m3),
                "observed_storage_fraction": float(row.storage_m3) / capacity_m3,
                "observed_release_m3_day": float(row.outflow_m3_day),
                "inflow_m3_day": float(row.inflow_m3_day),
                "simulated_release_m3_day": result.release_m3_day,
                "simulated_storage_m3": result.storage_after_m3,
                "simulated_storage_fraction": result.storage_after_m3 / capacity_m3,
                "current_storage_before_release_m3": result.current_storage_before_release_m3,
                "raw_release_m3_day": result.raw_release_m3_day,
                "flood_bound_m3": result.flood_bound_m3,
                "conservation_bound_m3": result.conservation_bound_m3,
                "flood_bound_pct": float(row.flood_pct),
                "conservation_bound_pct": float(row.conservation_pct),
                "reduction_factor": result.reduction_factor,
                "demand_reduction_factor": result.demand_reduction_factor,
                "mass_balance_residual_m3": result.mass_balance_residual_m3,
                "flood_clipped_to_capacity": result.flood_clipped_to_capacity,
                "conservation_lifted_to_dead_storage": result.conservation_lifted_to_dead_storage,
                "bounds_reordered": result.bounds_reordered,
                "active_zone_widened": result.active_zone_widened,
                "release_limited_to_available_water": result.release_limited_to_available_water,
                "negative_simulated_storage": result.storage_after_m3 < 0,
                "negative_simulated_release": result.release_m3_day < 0,
            }
        )
    return pd.DataFrame(rows)
