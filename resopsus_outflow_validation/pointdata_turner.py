"""Import-safe scalar wrapper for the POINTDATA Turner point model.

The raw source at ``POINTDATA/PointModel.py`` cannot be imported in this local
environment: it imports optional PCRaster/xarray modules and executes hard-coded
``/archive`` and ``/scratch`` reads at module import time. This file therefore
implements the scalar release equations used in that file's ``TurnerOutflow``
debug function and its PCR-style ``getReservoirOutflow_Turner`` method.

Rules intentionally mirrored from ``POINTDATA/PointModel.py``:

- negative inflow is ignored before adding it to storage;
- flood and conservation bounds are percentages of reservoir capacity;
- dead storage is 10 percent of capacity;
- the bankfull multiplier is 2.3;
- release starts as ``reduction_factor * average_outflow``;
- release is increased if storage would otherwise exceed capacity;
- irrigation-like reservoirs can use a demand-reduction release;
- hydropower-like reservoirs avoid drawing below conservation when possible;
- environmental-flow and dead-storage checks run after demand logic.

Shims required for stable validation:

- all inputs are scalar ``m3`` or ``m3/day`` values rather than PCRaster maps;
- crossed imported bounds are ordered as upper=flood and lower=conservation
  while retaining a ``bounds_reordered`` diagnostic flag;
- flood/conservation division by zero is guarded with a tiny active-zone width;
- flood bounds may exceed metadata capacity when the storage observations use a
  larger effective scale than the capacity metadata;
- final release is clipped to available water so mass balance is explicit;
- the function records physical flags instead of silently relying on PCRaster
  masking or external routing code.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


BANKFULL = 2.3
DEAD_STORAGE_FRACTION = 0.10


@dataclass(frozen=True)
class TurnerStepResult:
    release_m3_day: float
    storage_after_m3: float
    current_storage_before_release_m3: float
    reduction_factor: float
    demand_reduction_factor: float
    flood_bound_m3: float
    conservation_bound_m3: float
    raw_release_m3_day: float
    mass_balance_residual_m3: float
    flood_clipped_to_capacity: bool
    conservation_lifted_to_dead_storage: bool
    bounds_reordered: bool
    active_zone_widened: bool
    release_limited_to_available_water: bool


def _finite(value: float, name: str) -> float:
    result = float(value)
    if not isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def pointdata_turner_step(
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
    """Run one POINTDATA-compatible scalar daily release step.

    ``use_code`` follows the local POINTDATA convention used in the extracted
    source: ``1`` is non-hydropower/irrigation-like and ``0`` is hydropower-like.
    """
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

    # Imported curves can cross; use their physical position for operation.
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
    reduction_factor = max((current_storage - conservation_bound) / active_zone * BANKFULL, 0.0)
    if reduction_factor > BANKFULL and current_storage > flood_bound:
        reduction_factor = BANKFULL

    release = reduction_factor * avg_outflow
    if current_storage - release > effective_capacity:
        release += current_storage - release - effective_capacity

    demand_reduction_denominator = max(conservation_bound - dead_storage, 1e-9)
    demand_reduction_factor = (current_storage - dead_storage) / demand_reduction_denominator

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
