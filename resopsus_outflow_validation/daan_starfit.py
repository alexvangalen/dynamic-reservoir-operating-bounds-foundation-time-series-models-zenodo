"""Daan STARFIT-style point-model adapter for ResOpsUS validation.

This module ports the pure release logic from ``origin/Daan`` commit
``d7590de`` into the common validation schema. It deliberately avoids the
notebook's POINTDATA and plotting dependencies so it can be compared against
the current Turner wrapper on identical ResOpsUS observations and STARFIT
bounds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .observations import ValidationContext
from .simulation import SIMULATION_MODES, storage_state_for_mode


BANKFULL_NUMBER = 2.3


@dataclass(frozen=True)
class DaanStepResult:
    release_m3_day: float
    operational_release_m3_day: float
    spillage_m3_day: float
    storage_after_m3: float
    current_storage_before_release_m3: float
    reduction_factor: float
    flood_bound_m3: float
    conservation_bound_m3: float
    effective_min_storage_m3: float
    raw_release_m3_day: float
    mass_balance_residual_m3: float
    flood_clipped_to_capacity: bool
    conservation_lifted_to_dead_storage: bool
    bounds_reordered: bool
    active_zone_widened: bool
    release_limited_to_available_water: bool


def _reduction_factor(
    current_storage: float,
    min_storage: float,
    max_storage: float,
    storage_capacity: float | None = None,
) -> float:
    if min_storage > max_storage:
        raise ValueError(
            f"Maximum Storage {max_storage:.2f} cannot Exceed Minimum Storage {min_storage:.2f}"
        )
    if current_storage <= max_storage:
        width = max_storage - min_storage
        if width <= 0:
            raise ValueError("Maximum Storage must exceed Minimum Storage")
        rf = (current_storage - min_storage) / width
    elif storage_capacity is not None and storage_capacity > max_storage:
        width = storage_capacity - max_storage
        rf = (current_storage - max_storage) / width if width > 0 else 1.0
    else:
        rf = 1.0
    return float(min(max(rf, 0.0), 1.0))


def _demand_reduction_factor(current_storage: float, storage_capacity: float, max_storage: float) -> float:
    denom = max_storage - 0.1 * storage_capacity
    if denom <= 0:
        return 1.0
    rf = (current_storage - 0.1 * storage_capacity) / denom
    return float(min(max(rf, 0.0), 1.0))


def _initial_discharge(
    current_storage: float,
    max_storage: float,
    min_storage: float,
    avg_outflow: float,
) -> float:
    return max(float(avg_outflow), 0.0) * _reduction_factor(current_storage, min_storage, max_storage)


def _flood_release(current_storage: float, release: float, max_storage: float) -> float:
    return max(current_storage - release - max_storage, 0.0)


def _initial_hydro_release(
    current_release: float,
    demand: float,
    current_storage: float,
    max_storage: float,
    storage_capacity: float,
) -> float:
    _ = current_release
    rf = _demand_reduction_factor(current_storage, storage_capacity, max_storage)
    return max(float(demand) * rf, 0.0)


def _hydroelectricity_release(
    current_storage: float,
    min_storage: float,
    max_storage: float,
    current_release: float,
    demand: float,
    storage_capacity: float,
) -> float:
    release = 0.0
    rhi = _initial_hydro_release(current_release, demand, current_storage, max_storage, storage_capacity)
    if min_storage < current_storage < max_storage and current_storage - rhi > min_storage:
        release = rhi
    elif current_storage - rhi < min_storage:
        release = max(current_storage - min_storage, 0.0)
    return float(release)


def _irrigation_release(
    min_storage: float,
    max_storage: float,
    current_storage: float,
    current_release: float,
    demand: float,
    storage_capacity: float,
) -> float:
    release = 0.0
    rf = _demand_reduction_factor(current_storage, storage_capacity, max_storage)
    if min_storage < current_storage < max_storage and current_release > demand:
        release = current_release
    elif min_storage < current_storage < max_storage and current_release < demand:
        release = rf * demand
    if current_storage - release < 0.1 * storage_capacity:
        release = max(current_storage - 0.1 * storage_capacity, 0.0)
    return float(release)


def daan_starfit_step(
    *,
    storage_m3: float,
    capacity_m3: float,
    avg_outflow_m3_day: float,
    flood_pct: float,
    conservation_pct: float,
    inflow_m3_day: float = 0.0,
    demand_m3_day: float = 0.0,
    environmental_flow_m3_day: float = 0.0,
    previous_operational_release_m3_day: float = 0.0,
    use_type: str = "Hydroelectricity",
) -> DaanStepResult:
    """Run one Daan STARFIT-style daily release/storage step.

    The release rule mirrors ``resevoir_functions_Daan.starfit_release`` from
    Daan's latest branch. Release is decided from starting storage, then inflow
    is added. Storage is capped at physical capacity, with surplus reported as
    explicit spillage added to total release.
    """
    capacity = float(capacity_m3)
    if capacity <= 0 or not np.isfinite(capacity):
        raise ValueError("capacity_m3 must be finite and positive")

    current_storage = max(float(storage_m3), 0.0)
    inflow = max(float(inflow_m3_day), 0.0)
    avg_outflow = max(float(avg_outflow_m3_day), 0.0)
    demand = max(float(demand_m3_day), 0.0)
    env_flow = max(float(environmental_flow_m3_day), 0.0)
    current_release = max(float(previous_operational_release_m3_day), 0.0)

    raw_flood = float(flood_pct) / 100.0 * capacity
    raw_conservation = float(conservation_pct) / 100.0 * capacity
    flood_bound = raw_flood
    conservation_bound = raw_conservation
    effective_min_storage = conservation_bound
    irrigation_types = {"Irrigation", "Water Supply"}
    if use_type in irrigation_types:
        effective_min_storage = 0.1 * capacity

    release = 0.0
    initial_discharge = _initial_discharge(current_storage, flood_bound, effective_min_storage, avg_outflow)
    irrigation = _irrigation_release(
        effective_min_storage,
        flood_bound,
        current_storage,
        current_release,
        demand,
        capacity,
    )
    hydro = _hydroelectricity_release(
        current_storage,
        effective_min_storage,
        flood_bound,
        current_release,
        demand,
        capacity,
    )

    if current_storage >= flood_bound:
        release = (current_storage - flood_bound) + initial_discharge
    elif effective_min_storage < current_storage < flood_bound and use_type in irrigation_types:
        release = irrigation
    elif effective_min_storage < current_storage < flood_bound:
        release = hydro

    if release < env_flow and current_storage - env_flow > 0:
        release = env_flow

    physical_spill_before_inflow = current_storage - release - capacity
    if physical_spill_before_inflow > 0:
        release += physical_spill_before_inflow

    raw_release = max(float(release), 0.0)
    uncapped_storage = current_storage + inflow - raw_release
    spillage = max(0.0, uncapped_storage - capacity)
    total_release = raw_release + spillage
    storage_after = min(uncapped_storage, capacity)
    residual = current_storage + inflow - total_release - storage_after

    return DaanStepResult(
        release_m3_day=float(total_release),
        operational_release_m3_day=float(raw_release),
        spillage_m3_day=float(spillage),
        storage_after_m3=float(storage_after),
        current_storage_before_release_m3=float(current_storage),
        reduction_factor=_reduction_factor(current_storage, effective_min_storage, flood_bound),
        flood_bound_m3=float(flood_bound),
        conservation_bound_m3=float(conservation_bound),
        effective_min_storage_m3=float(effective_min_storage),
        raw_release_m3_day=float(raw_release),
        mass_balance_residual_m3=float(residual),
        flood_clipped_to_capacity=raw_flood > capacity,
        conservation_lifted_to_dead_storage=effective_min_storage > conservation_bound,
        bounds_reordered=raw_flood < raw_conservation,
        active_zone_widened=False,
        release_limited_to_available_water=total_release > current_storage + inflow,
    )


def use_type_for_category(use_category: str) -> str:
    return "Hydroelectricity" if str(use_category) == "hydropower_like" else "Irrigation"


def simulate_reservoir_daan(
    validation: pd.DataFrame,
    weekly_bounds: pd.DataFrame,
    context: ValidationContext,
    *,
    dam_id: int,
    capacity_m3: float,
    use_category: str,
    model_name: str,
    mode: str,
    environmental_flow_fraction: float = 0.10,
) -> pd.DataFrame:
    """Run a storage-state mode through Daan's STARFIT-style point model."""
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
    previous_operational_release = 0.0
    env_flow = environmental_flow_fraction * max(float(context.average_outflow_m3_day), 0.0)
    use_type = use_type_for_category(use_category)
    rows: list[dict[str, object]] = []
    for row in data.itertuples(index=False):
        storage_state, previous_month = storage_state_for_mode(
            mode=mode,
            observed_storage_m3=float(row.storage_m3),
            previous_storage_m3=previous_storage,
            date=row.date,
            previous_month=previous_month,
        )
        result = daan_starfit_step(
            storage_m3=storage_state,
            capacity_m3=capacity_m3,
            avg_outflow_m3_day=context.average_outflow_m3_day,
            flood_pct=float(row.flood_pct),
            conservation_pct=float(row.conservation_pct),
            inflow_m3_day=float(row.inflow_m3_day),
            demand_m3_day=float(context.demand_by_week_m3_day.get(int(row.epiweek), 0.0)),
            environmental_flow_m3_day=env_flow,
            previous_operational_release_m3_day=previous_operational_release,
            use_type=use_type,
        )
        previous_operational_release = result.operational_release_m3_day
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
                "operational_release_m3_day": result.operational_release_m3_day,
                "spillage_m3_day": result.spillage_m3_day,
                "flood_bound_m3": result.flood_bound_m3,
                "conservation_bound_m3": result.conservation_bound_m3,
                "effective_min_storage_m3": result.effective_min_storage_m3,
                "flood_bound_pct": float(row.flood_pct),
                "conservation_bound_pct": float(row.conservation_pct),
                "reduction_factor": result.reduction_factor,
                "demand_reduction_factor": np.nan,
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
