"""Faithful scalar port of Steyaert's PCR-GLOBWB reservoir release rule.

This replicates ``getReservoirOutflow_Turner`` from the HESS 2025 PCR-GLOBWB
source (``external_sources/hess2025_pcrglobwb_turner/model/waterBodies.py``,
line 770) more closely than ``pointdata_turner.py`` does. The two scalar
differences that matter:

1. Reduction factor is TWO-SEGMENT with floodFactor = 1.5 (waterBodies.py
   lines 866-874): the release ramps from 0 at the conservation bound to only
   1.5x average outflow at the flood bound, then from 1.5x to 2.3x (bankfull)
   between the flood bound and capacity. ``pointdata_turner`` instead ramps
   straight to 2.3x at the flood bound, which over-releases in the normal
   operating zone.
2. The demand reduction factor is normalised by ``flood - 0.1*cap`` (line 882),
   not by ``conservation - dead`` as in ``pointdata_turner``.

Everything else (inflow handling, overflow spill, environmental flow, dead
storage, the result/flag schema) is kept identical to ``pointdata_turner`` so
the two can be swapped in the same validation harness and only the release-rule
shape differs.
"""

from __future__ import annotations

from math import isfinite

from .pointdata_turner import BANKFULL, DEAD_STORAGE_FRACTION, TurnerStepResult

FLOOD_FACTOR = 1.5  # Steyaert PCR-GLOBWB floodFactor (waterBodies.py line 866)


def _finite(value: float, name: str) -> float:
    result = float(value)
    if not isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def pointdata_steyaert_step(
    *,
    storage_m3: float,
    capacity_m3: float,
    avg_outflow_m3_day: float,
    flood_pct: float,
    conservation_pct: float,
    inflow_m3_day: float = 0.0,
    demand_m3_day: float = 0.0,
    environmental_flow_m3_day: float = 0.0,
    use_code: int = 1,
) -> TurnerStepResult:
    """One scalar daily step with Steyaert's two-segment release rule."""
    capacity = _finite(capacity_m3, "capacity_m3")
    if capacity <= 0:
        raise ValueError("capacity_m3 must be positive")
    storage = max(_finite(storage_m3, "storage_m3"), 0.0)
    avg_outflow = max(_finite(avg_outflow_m3_day, "avg_outflow_m3_day"), 0.0)
    inflow = max(_finite(inflow_m3_day, "inflow_m3_day"), 0.0)
    demand = max(_finite(demand_m3_day, "demand_m3_day"), 0.0)
    env_flow = max(_finite(environmental_flow_m3_day, "environmental_flow_m3_day"), 0.0)
    flood_pct_value = _finite(flood_pct, "flood_pct")
    conservation_pct_value = _finite(conservation_pct, "conservation_pct")

    dead_storage = DEAD_STORAGE_FRACTION * capacity
    raw_flood = flood_pct_value / 100.0 * capacity
    raw_conservation = conservation_pct_value / 100.0 * capacity

    bounds_reordered = raw_flood < raw_conservation
    ordered_flood = max(raw_flood, raw_conservation)
    ordered_conservation = min(raw_flood, raw_conservation)
    flood_bound = max(ordered_flood, dead_storage)
    conservation_bound = max(ordered_conservation, dead_storage)
    active_zone_widened = flood_bound <= conservation_bound
    if active_zone_widened:
        flood_bound = conservation_bound + 1e-9
    effective_capacity = max(capacity, flood_bound)

    current_storage = storage + inflow
    active_zone = max(flood_bound - conservation_bound, 1e-9)

    # --- Steyaert two-segment reduction factor (waterBodies.py 866-874) ---
    if current_storage <= flood_bound:
        rf = (current_storage - conservation_bound) / active_zone * FLOOD_FACTOR
    else:
        upper_zone = max(effective_capacity - flood_bound, 1e-9)
        rf = FLOOD_FACTOR + (current_storage - flood_bound) / upper_zone * (BANKFULL - FLOOD_FACTOR)
    reduction_factor = max(min(rf, BANKFULL), 0.0)

    release = reduction_factor * avg_outflow
    if current_storage - release > effective_capacity:
        release += current_storage - release - effective_capacity

    # demand factor normalised by flood - dead (waterBodies.py line 882)
    demand_reduction_denominator = max(flood_bound - dead_storage, 1e-9)
    demand_reduction_factor = (current_storage - dead_storage) / demand_reduction_denominator
    demand_reduction_factor = min(max(demand_reduction_factor, 0.0), 1.0)

    if release < demand and int(use_code) == 1:
        release = demand * demand_reduction_factor

    if release < demand and int(use_code) == 0:
        hydropower_release = demand * reduction_factor / BANKFULL
        if current_storage - hydropower_release < conservation_bound:
            release = max(current_storage - conservation_bound, 0.0)
        else:
            release = hydropower_release

    if current_storage - release < 0:
        release = release / BANKFULL * max(1.0 - flood_bound / capacity, 0.0)

    if release < env_flow and current_storage - env_flow > 0:
        release = env_flow

    if current_storage < dead_storage:
        release = 0.0

    raw_release = max(float(release), 0.0)
    limited_release = min(raw_release, current_storage)
    storage_after = max(current_storage - limited_release, 0.0)
    residual = current_storage - limited_release - storage_after
    return TurnerStepResult(
        release_m3_day=limited_release,
        storage_after_m3=storage_after,
        current_storage_before_release_m3=current_storage,
        reduction_factor=float(reduction_factor),
        demand_reduction_factor=float(demand_reduction_factor),
        flood_bound_m3=float(flood_bound),
        conservation_bound_m3=float(conservation_bound),
        raw_release_m3_day=float(raw_release),
        mass_balance_residual_m3=float(residual),
        flood_clipped_to_capacity=False,
        conservation_lifted_to_dead_storage=ordered_conservation < dead_storage,
        bounds_reordered=bool(bounds_reordered),
        active_zone_widened=bool(active_zone_widened),
        release_limited_to_available_water=raw_release > current_storage,
    )
