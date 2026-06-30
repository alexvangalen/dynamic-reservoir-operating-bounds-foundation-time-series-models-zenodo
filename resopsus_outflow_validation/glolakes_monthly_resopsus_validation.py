"""Validate monthly GloLakes storage resets against ResOpsUS outflow.

This experiment is intentionally narrower than the normal source-transfer
benchmark. GloLakes supplies one storage state per calendar month for each
matched HydroLAKES/ResOpsUS reservoir. Between those monthly storage states, the
POINTDATA-compatible Turner point model simulates daily release and storage.
Daily simulated release is validated against observed ResOpsUS outflow, while
storage is checked on reset days and at month end.
"""

from __future__ import annotations

import argparse
import gzip
import json
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from chronos2.glolakes_data import PRODUCT_FILES, glolakes_dates, glolakes_path
from validation_layer import metric_summary, storage_position_counts, transformed_nrmse

from .bounds import bounds_for_model, build_weekly_bounds
from .catalog import build_candidate_catalog
from .daan_starfit import daan_starfit_step, use_type_for_category
from .observations import ValidationContext, read_resopsus_observations, validation_context
from .paths import DEFAULT_CUTOFF_DATE, OUTPUT_ROOT, RANDOM_STATE
from .pointdata_turner import pointdata_turner_step
from .pointdata_steyaert import pointdata_steyaert_step
from .units import mcm_to_m3


SIMULATION_MODE = "GLOLAKES_MONTHLY"
POINT_MODEL_CHOICES = ("turner", "steyaert", "daan")
DEFAULT_MODEL_ORDER = ["observed_starfit", "glolakes_sentinel2_starfit", "generic_10_75"]
LOWER_IS_BETTER = {
    "release_rmse_m3_day",
    "release_nrmse",
    "release_transformed_nrmse",
    "release_mae_m3_day",
    "storage_rmse_m3",
    "storage_nrmse",
    "storage_fraction_rmse",
    "month_end_storage_rmse_m3",
    "month_end_storage_nrmse",
    "month_end_storage_fraction_rmse",
    "reset_storage_rmse_m3",
    "reset_storage_nrmse",
    "reset_storage_fraction_rmse",
}
HIGHER_IS_BETTER = {
    "release_pearson_r",
    "release_spearman_r",
    "release_kge",
    "storage_pearson_r",
    "storage_spearman_r",
    "storage_kge",
    "month_end_storage_pearson_r",
    "month_end_storage_kge",
    "within_bound_fraction",
}


def monthly_first_storage(storage: pd.DataFrame) -> pd.DataFrame:
    """Keep the first finite GloLakes observation in each calendar month."""
    required = {"hydrolakes_id", "date", "glolakes_storage_mcm"}
    missing = required.difference(storage.columns)
    if missing:
        raise ValueError(f"Missing GloLakes storage columns: {sorted(missing)}")

    frame = storage.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["glolakes_storage_mcm"] = pd.to_numeric(frame["glolakes_storage_mcm"], errors="coerce")
    frame = frame.dropna(subset=["hydrolakes_id", "date", "glolakes_storage_mcm"])
    frame = frame[frame["glolakes_storage_mcm"] >= 0].copy()
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "hydrolakes_id",
                "date",
                "month",
                "glolakes_storage_mcm",
                "source_observations_in_month",
            ]
        )

    frame["hydrolakes_id"] = frame["hydrolakes_id"].astype(int)
    frame["month"] = frame["date"].dt.to_period("M")
    first = (
        frame.sort_values(["hydrolakes_id", "date"])
        .groupby(["hydrolakes_id", "month"], as_index=False)
        .agg(
            date=("date", "first"),
            glolakes_storage_mcm=("glolakes_storage_mcm", "first"),
            source_observations_in_month=("glolakes_storage_mcm", "size"),
        )
    )
    first["month"] = first["month"].astype(str)
    return first.sort_values(["hydrolakes_id", "date"]).reset_index(drop=True)


def load_glolakes_monthly_storage(
    product: str,
    hydrolakes_ids: list[int] | pd.Series,
    *,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Load one monthly GloLakes storage value for selected HydroLAKES IDs."""
    if product not in PRODUCT_FILES:
        raise ValueError(f"Unknown GloLakes product {product!r}; expected one of {sorted(PRODUCT_FILES)}")

    requested = sorted({int(value) for value in pd.Series(hydrolakes_ids).dropna().astype(int)})
    if not requested:
        return pd.DataFrame(columns=["hydrolakes_id", "date", "month", "glolakes_storage_mcm"])

    path = glolakes_path(product)
    if not path.exists():
        raise FileNotFoundError(path)

    with h5py.File(path, "r") as handle:
        ids = handle["ID"][:].astype(int)
        index = {int(hydrolakes_id): idx for idx, hydrolakes_id in enumerate(ids)}
        dates = glolakes_dates(handle["time"][:])
        time_mask = np.ones(len(dates), dtype=bool)
        if start_date is not None:
            time_mask &= dates >= pd.Timestamp(start_date)
        if end_date is not None:
            time_mask &= dates <= pd.Timestamp(end_date)
        time_positions = np.flatnonzero(time_mask)
        selected_dates = dates[time_positions]

        rows: list[pd.DataFrame] = []
        storage = handle["lake_storage"]
        for hydrolakes_id in requested:
            column_idx = index.get(int(hydrolakes_id))
            if column_idx is None:
                continue
            values = storage[time_positions, column_idx].astype(float)
            frame = pd.DataFrame(
                {
                    "hydrolakes_id": int(hydrolakes_id),
                    "date": selected_dates,
                    "glolakes_storage_mcm": values,
                }
            )
            frame = frame[np.isfinite(frame["glolakes_storage_mcm"])]
            if not frame.empty:
                rows.append(frame)

    if not rows:
        return pd.DataFrame(columns=["hydrolakes_id", "date", "month", "glolakes_storage_mcm"])
    return monthly_first_storage(pd.concat(rows, ignore_index=True))


def glolakes_raw_ids(product: str) -> set[int]:
    """Return HydroLAKES IDs present in a local GloLakes product."""
    path = glolakes_path(product)
    if not path.exists():
        raise FileNotFoundError(path)
    with h5py.File(path, "r") as handle:
        return set(handle["ID"][:].astype(int).tolist())


def cap_weekly_bounds(bounds: pd.DataFrame, upper_pct: float, *, label: str) -> pd.DataFrame:
    """Clamp bound percentages before they enter the Turner point model."""
    frame = bounds.copy()
    for column in ["flood_pct", "conservation_pct"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").clip(lower=0.0, upper=float(upper_pct))
    frame["flood_pct"] = np.maximum(frame["flood_pct"], frame["conservation_pct"])
    if "bound_source" in frame.columns:
        frame["bound_source"] = frame["bound_source"].astype(str) + f";{label}"
    return frame


def _parse_dam_ids(value: str | None) -> list[int] | None:
    if not value:
        return None
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def _model_order(bounds: pd.DataFrame, requested: str | None) -> list[str]:
    if requested:
        return [item.strip() for item in requested.split(",") if item.strip()]
    available = set(bounds["model_name"].dropna().unique())
    ordered = [name for name in DEFAULT_MODEL_ORDER if name in available]
    ordered.extend(name for name in sorted(available) if name not in DEFAULT_MODEL_ORDER)
    return ordered


def _select_catalog(
    catalog: pd.DataFrame,
    *,
    product: str,
    dam_ids: list[int] | None,
    max_reservoirs: int | None,
) -> pd.DataFrame:
    raw_ids = glolakes_raw_ids(product)
    selected = catalog[catalog["cohort_strong_resopsus_all"]].copy()
    selected["Hylak_id_numeric"] = pd.to_numeric(selected["Hylak_id"], errors="coerce")
    selected = selected[selected["Hylak_id_numeric"].isin(raw_ids)].copy()
    if dam_ids:
        keep = {int(value) for value in dam_ids}
        selected = selected[selected["DAM_ID"].astype(int).isin(keep)].copy()
        order = {value: idx for idx, value in enumerate(dam_ids)}
        selected["_requested_order"] = selected["DAM_ID"].astype(int).map(order)
        selected = selected.sort_values("_requested_order").drop(columns=["_requested_order"])
    else:
        selected = selected.sort_values(["selection_score", "DAM_ID"], ascending=[False, True])
    if max_reservoirs is not None:
        selected = selected.head(max_reservoirs).copy()
    selected["DAM_ID"] = selected["DAM_ID"].astype(int)
    selected["Hylak_id"] = selected["Hylak_id_numeric"].astype(int)
    return selected.drop(columns=["Hylak_id_numeric"]).reset_index(drop=True)


def _attach_monthly_storage_counts(
    selected: pd.DataFrame,
    monthly_storage: pd.DataFrame,
    *,
    min_glolakes_months: int,
) -> pd.DataFrame:
    counts = (
        monthly_storage.groupby("dam_id")
        .agg(
            glolakes_months=("date", "nunique"),
            glolakes_first_reset_date=("date", "min"),
            glolakes_last_reset_date=("date", "max"),
        )
        .reset_index()
    )
    result = selected.merge(counts, left_on="DAM_ID", right_on="dam_id", how="left")
    result["glolakes_months"] = pd.to_numeric(result["glolakes_months"], errors="coerce").fillna(0).astype(int)
    result["cohort_glolakes_monthly_storage_overlap"] = result["glolakes_months"] >= int(min_glolakes_months)
    return result.drop(columns=[c for c in ["dam_id"] if c in result.columns])


def simulate_reservoir_with_glolakes_monthly_storage(
    validation: pd.DataFrame,
    weekly_bounds: pd.DataFrame,
    monthly_storage: pd.DataFrame,
    context: ValidationContext,
    *,
    dam_id: int,
    capacity_m3: float,
    use_code: int,
    model_name: str,
    point_model: str = "turner",
    use_category: str | None = None,
    environmental_flow_fraction: float = 0.10,
) -> pd.DataFrame:
    """Run the point model with storage reset only from monthly GloLakes data."""
    point_model_name = str(point_model).lower()
    if point_model_name not in POINT_MODEL_CHOICES:
        raise ValueError(f"Unknown point model {point_model!r}; expected one of {POINT_MODEL_CHOICES}")
    if len(weekly_bounds) != 52:
        raise ValueError("weekly_bounds must contain exactly 52 epiweeks")
    if monthly_storage.empty:
        return pd.DataFrame()

    bounds = weekly_bounds[["epiweek", "flood_pct", "conservation_pct"]].copy()
    bounds["epiweek"] = bounds["epiweek"].astype(int)

    resets = monthly_storage[["date", "glolakes_storage_m3", "glolakes_storage_mcm"]].copy()
    resets["date"] = pd.to_datetime(resets["date"], errors="coerce").dt.normalize()
    resets = resets.dropna(subset=["date", "glolakes_storage_m3"])
    resets = resets.sort_values("date").drop_duplicates("date", keep="first")
    if resets.empty:
        return pd.DataFrame()
    reset_by_date = resets.set_index("date").to_dict(orient="index")
    first_reset_date = resets["date"].min()

    data = validation.copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce").dt.normalize()
    data = data[data["date"] >= first_reset_date].copy()
    data = data.merge(bounds, on="epiweek", how="left").sort_values("date")
    if data.empty:
        return pd.DataFrame()
    if data[["flood_pct", "conservation_pct"]].isna().any().any():
        raise ValueError("validation data could not be matched to all weekly bounds")

    env_flow = environmental_flow_fraction * max(float(context.average_outflow_m3_day), 0.0)
    previous_storage: float | None = None
    previous_operational_release = 0.0
    last_reset_date: pd.Timestamp | None = None
    daan_use_type = use_type_for_category(use_category or "")
    rows: list[dict[str, object]] = []
    for row in data.itertuples(index=False):
        reset = reset_by_date.get(pd.Timestamp(row.date))
        simulated_storage_before_reset_m3 = previous_storage if reset is not None else np.nan
        simulated_storage_before_reset_fraction = (
            float(simulated_storage_before_reset_m3) / capacity_m3
            if simulated_storage_before_reset_m3 is not None
            and np.isfinite(float(simulated_storage_before_reset_m3))
            else np.nan
        )
        if reset is not None:
            storage_state = float(reset["glolakes_storage_m3"])
            storage_source = "glolakes_monthly"
            last_reset_date = pd.Timestamp(row.date)
            reset_storage_m3 = storage_state
            reset_storage_mcm = float(reset["glolakes_storage_mcm"])
        elif previous_storage is not None:
            storage_state = float(previous_storage)
            storage_source = "simulated_previous"
            reset_storage_m3 = np.nan
            reset_storage_mcm = np.nan
        else:
            continue

        if point_model_name == "daan":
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
                use_type=daan_use_type,
            )
            previous_operational_release = result.operational_release_m3_day
        else:
            step_fn = pointdata_steyaert_step if point_model_name == "steyaert" else pointdata_turner_step
            result = step_fn(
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
        previous_storage = result.storage_after_m3
        days_since_reset = (
            int((pd.Timestamp(row.date) - last_reset_date).days) if last_reset_date is not None else np.nan
        )
        rows.append(
            {
                "dam_id": int(dam_id),
                "model_name": model_name,
                "point_model_name": point_model_name,
                "simulation_mode": SIMULATION_MODE,
                "date": row.date,
                "month": pd.Timestamp(row.date).to_period("M").strftime("%Y-%m"),
                "epiweek": int(row.epiweek),
                "capacity_m3": capacity_m3,
                "observed_storage_m3": float(row.storage_m3),
                "observed_storage_fraction": float(row.storage_m3) / capacity_m3,
                "observed_release_m3_day": float(row.outflow_m3_day),
                "inflow_m3_day": float(row.inflow_m3_day),
                "storage_state_source": storage_source,
                "storage_state_m3": storage_state,
                "simulated_storage_before_reset_m3": simulated_storage_before_reset_m3,
                "simulated_storage_before_reset_fraction": simulated_storage_before_reset_fraction,
                "glolakes_reset_storage_m3": reset_storage_m3,
                "glolakes_reset_storage_mcm": reset_storage_mcm,
                "glolakes_reset_storage_fraction": reset_storage_m3 / capacity_m3
                if np.isfinite(reset_storage_m3)
                else np.nan,
                "days_since_glolakes_reset": days_since_reset,
                "simulated_release_m3_day": result.release_m3_day,
                "simulated_storage_m3": result.storage_after_m3,
                "simulated_storage_fraction": result.storage_after_m3 / capacity_m3,
                "current_storage_before_release_m3": result.current_storage_before_release_m3,
                "raw_release_m3_day": result.raw_release_m3_day,
                "operational_release_m3_day": getattr(result, "operational_release_m3_day", np.nan),
                "spillage_m3_day": getattr(result, "spillage_m3_day", np.nan),
                "flood_bound_m3": result.flood_bound_m3,
                "conservation_bound_m3": result.conservation_bound_m3,
                "effective_min_storage_m3": getattr(result, "effective_min_storage_m3", np.nan),
                "flood_bound_pct": float(row.flood_pct),
                "conservation_bound_pct": float(row.conservation_pct),
                "reduction_factor": result.reduction_factor,
                "demand_reduction_factor": getattr(result, "demand_reduction_factor", np.nan),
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


def reset_storage_checks(sim: pd.DataFrame) -> pd.DataFrame:
    """Storage error on days where the state is reset from GloLakes."""
    if sim.empty:
        return pd.DataFrame()
    checks = sim[sim["storage_state_source"] == "glolakes_monthly"].copy()
    if checks.empty:
        return checks
    checks["reset_storage_error_m3"] = checks["glolakes_reset_storage_m3"] - checks["observed_storage_m3"]
    checks["reset_storage_error_fraction_capacity"] = checks["reset_storage_error_m3"] / checks["capacity_m3"]
    return checks[
        [
            "dam_id",
            "model_name",
            "point_model_name",
            "simulation_mode",
            "date",
            "month",
            "capacity_m3",
            "observed_storage_m3",
            "glolakes_reset_storage_m3",
            "observed_storage_fraction",
            "glolakes_reset_storage_fraction",
            "reset_storage_error_m3",
            "reset_storage_error_fraction_capacity",
        ]
    ]


def month_end_storage_checks(sim: pd.DataFrame) -> pd.DataFrame:
    """Storage error on the final simulated day of each calendar month."""
    if sim.empty:
        return pd.DataFrame()
    month_end = sim.sort_values("date").groupby("month", as_index=False).tail(1).copy()
    month_end["month_end_storage_error_m3"] = month_end["simulated_storage_m3"] - month_end["observed_storage_m3"]
    month_end["month_end_storage_error_fraction_capacity"] = month_end["month_end_storage_error_m3"] / month_end["capacity_m3"]
    return month_end[
        [
            "dam_id",
            "model_name",
            "point_model_name",
            "simulation_mode",
            "date",
            "month",
            "capacity_m3",
            "observed_storage_m3",
            "simulated_storage_m3",
            "observed_storage_fraction",
            "simulated_storage_fraction",
            "month_end_storage_error_m3",
            "month_end_storage_error_fraction_capacity",
        ]
    ]


def _metrics_with_prefix(observed, simulated, prefix: str) -> dict[str, float]:
    summary = metric_summary(observed, simulated)
    return {
        f"{prefix}_rmse": summary["rmse"],
        f"{prefix}_mae": summary["mae"],
        f"{prefix}_bias": summary["bias"],
        f"{prefix}_nrmse": summary["nrmse"],
        f"{prefix}_pearson_r": summary["pearson_r"],
        f"{prefix}_spearman_r": summary["spearman_r"],
        f"{prefix}_kge": summary["kge"],
    }


def compute_metric_row(
    sim: pd.DataFrame,
    *,
    product: str,
    cohort: str,
    split_name: str,
    training_days: int,
    validation_days: int,
    average_outflow_m3_day: float,
    average_inflow_m3_day: float,
    use_category: str,
) -> dict[str, object]:
    """Compute daily release, daily storage, month-end, and reset metrics."""
    capacity_m3 = float(sim["capacity_m3"].iloc[0])
    release = metric_summary(sim["observed_release_m3_day"], sim["simulated_release_m3_day"])
    storage = metric_summary(sim["observed_storage_m3"], sim["simulated_storage_m3"])
    storage_fraction = metric_summary(sim["observed_storage_fraction"], sim["simulated_storage_fraction"])
    position = storage_position_counts(sim["simulated_storage_m3"], sim["flood_bound_m3"], sim["conservation_bound_m3"])
    resets = reset_storage_checks(sim)
    month_end = month_end_storage_checks(sim)

    reset_storage = metric_summary(resets["observed_storage_m3"], resets["glolakes_reset_storage_m3"])
    reset_fraction = metric_summary(
        resets["observed_storage_m3"] / capacity_m3,
        resets["glolakes_reset_storage_m3"] / capacity_m3,
    )
    month_end_storage = metric_summary(month_end["observed_storage_m3"], month_end["simulated_storage_m3"])
    month_end_fraction = metric_summary(
        month_end["observed_storage_m3"] / capacity_m3,
        month_end["simulated_storage_m3"] / capacity_m3,
    )

    return {
        "cohort": cohort,
        "product": product,
        "split_name": split_name,
        "dam_id": int(sim["dam_id"].iloc[0]),
        "model_name": sim["model_name"].iloc[0],
        "point_model_name": sim["point_model_name"].iloc[0] if "point_model_name" in sim.columns else "turner",
        "simulation_mode": sim["simulation_mode"].iloc[0],
        "use_category": use_category,
        "training_days": int(training_days),
        "validation_days": int(validation_days),
        "simulated_days": int(len(sim)),
        "monthly_resets_used": int(len(resets)),
        "month_end_checks": int(len(month_end)),
        "average_outflow_m3_day": float(average_outflow_m3_day),
        "average_inflow_m3_day": float(average_inflow_m3_day),
        "release_rmse_m3_day": release["rmse"],
        "release_nrmse": release["nrmse"],
        "release_transformed_nrmse": transformed_nrmse(sim["observed_release_m3_day"], sim["simulated_release_m3_day"]),
        "release_mae_m3_day": release["mae"],
        "release_bias_m3_day": release["bias"],
        "release_pearson_r": release["pearson_r"],
        "release_spearman_r": release["spearman_r"],
        "release_kge": release["kge"],
        "storage_rmse_m3": storage["rmse"],
        "storage_nrmse": storage["nrmse"],
        "storage_mae_m3": storage["mae"],
        "storage_bias_m3": storage["bias"],
        "storage_pearson_r": storage["pearson_r"],
        "storage_spearman_r": storage["spearman_r"],
        "storage_kge": storage["kge"],
        "storage_fraction_rmse": storage_fraction["rmse"],
        "storage_fraction_bias": storage_fraction["bias"],
        "storage_fraction_pearson_r": storage_fraction["pearson_r"],
        "storage_fraction_kge": storage_fraction["kge"],
        "month_end_storage_rmse_m3": month_end_storage["rmse"],
        "month_end_storage_nrmse": month_end_storage["nrmse"],
        "month_end_storage_fraction_rmse": month_end_fraction["rmse"],
        "month_end_storage_bias_m3": month_end_storage["bias"],
        "month_end_storage_pearson_r": month_end_storage["pearson_r"],
        "month_end_storage_kge": month_end_storage["kge"],
        "reset_storage_rmse_m3": reset_storage["rmse"],
        "reset_storage_nrmse": reset_storage["nrmse"],
        "reset_storage_fraction_rmse": reset_fraction["rmse"],
        "reset_storage_bias_m3": reset_storage["bias"],
        "reset_storage_pearson_r": reset_storage["pearson_r"],
        "reset_storage_kge": reset_storage["kge"],
        "max_abs_mass_balance_residual_m3": float(sim["mass_balance_residual_m3"].abs().max()),
        "negative_simulated_storage_days": int(sim["negative_simulated_storage"].sum()),
        "negative_simulated_release_days": int(sim["negative_simulated_release"].sum()),
        "release_limited_to_available_water_fraction": float(sim["release_limited_to_available_water"].mean()),
        "bound_conservation_lifted_to_dead_storage_fraction": float(sim["conservation_lifted_to_dead_storage"].mean()),
        "bound_bounds_reordered_fraction": float(sim["bounds_reordered"].mean()),
        "bound_active_zone_widened_fraction": float(sim["active_zone_widened"].mean()),
        "above_bound_fraction": position["above_fraction"],
        "within_bound_fraction": position["within_fraction"],
        "below_bound_fraction": position["below_fraction"],
    }


def build_model_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    """Aggregate median performance by model for the monthly-storage test."""
    if metrics.empty:
        return pd.DataFrame()
    numeric_cols = [
        "release_rmse_m3_day",
        "release_nrmse",
        "release_transformed_nrmse",
        "release_kge",
        "storage_nrmse",
        "storage_fraction_rmse",
        "storage_kge",
        "month_end_storage_nrmse",
        "month_end_storage_fraction_rmse",
        "reset_storage_nrmse",
        "reset_storage_fraction_rmse",
        "within_bound_fraction",
        "monthly_resets_used",
        "month_end_checks",
        "simulated_days",
        "max_abs_mass_balance_residual_m3",
    ]
    rows: list[dict[str, object]] = []
    group_cols = ["cohort", "product", "split_name", "point_model_name", "model_name", "simulation_mode"]
    for keys, group in metrics.groupby(group_cols, dropna=False):
        cohort, product, split_name, point_model_name, model_name, mode = keys
        row: dict[str, object] = {
            "cohort": cohort,
            "product": product,
            "split_name": split_name,
            "point_model_name": point_model_name,
            "model_name": model_name,
            "simulation_mode": mode,
            "reservoirs": int(group["dam_id"].nunique()),
        }
        for col in numeric_cols:
            values = pd.to_numeric(group[col], errors="coerce").dropna()
            row[f"median_{col}"] = float(values.median()) if not values.empty else np.nan
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["product", "split_name", "simulation_mode", "point_model_name", "model_name"])


def build_paired_deltas(metrics: pd.DataFrame, baselines: tuple[str, ...] = ("observed_starfit", "generic_10_75")) -> pd.DataFrame:
    """Paired model-vs-baseline deltas for daily and monthly metrics."""
    if metrics.empty:
        return pd.DataFrame()
    metric_cols = sorted(LOWER_IS_BETTER | HIGHER_IS_BETTER)
    rows: list[dict[str, object]] = []
    for (cohort, product, split_name, point_model_name, mode), group in metrics.groupby(
        ["cohort", "product", "split_name", "point_model_name", "simulation_mode"], dropna=False
    ):
        for baseline in baselines:
            baseline_rows = group[group["model_name"] == baseline][["dam_id"] + metric_cols].copy()
            if baseline_rows.empty:
                continue
            for model_name, model_rows in group[group["model_name"] != baseline].groupby("model_name"):
                paired = model_rows[["dam_id"] + metric_cols].merge(
                    baseline_rows,
                    on="dam_id",
                    how="inner",
                    suffixes=("_model", "_baseline"),
                )
                if paired.empty:
                    continue
                for metric in metric_cols:
                    values = paired[[f"{metric}_model", f"{metric}_baseline"]].dropna()
                    if values.empty:
                        continue
                    delta = values[f"{metric}_model"] - values[f"{metric}_baseline"]
                    higher_better = metric in HIGHER_IS_BETTER
                    wins = int((delta > 0).sum()) if higher_better else int((delta < 0).sum())
                    rows.append(
                        {
                            "cohort": cohort,
                            "product": product,
                            "split_name": split_name,
                            "point_model_name": point_model_name,
                            "simulation_mode": mode,
                            "baseline_model": baseline,
                            "model_name": model_name,
                            "metric": metric,
                            "paired_reservoirs": int(len(values)),
                            "median_delta_model_minus_baseline": float(delta.median()),
                            "mean_delta_model_minus_baseline": float(delta.mean()),
                            "wins": wins,
                            "losses": int(len(values) - wins),
                            "higher_is_better": higher_better,
                        }
                    )
    return pd.DataFrame(rows)


def _append_daily(handle, sim: pd.DataFrame, write_header: bool) -> bool:
    sim.to_csv(handle, index=False, header=write_header)
    return False


def _markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    if frame.empty:
        return "_No rows._"
    display = frame[columns].copy()
    for column in display.columns:
        if pd.api.types.is_float_dtype(display[column]):
            display[column] = display[column].map(lambda value: "" if pd.isna(value) else f"{value:.3f}")
    headers = [str(column) for column in display.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in display.itertuples(index=False):
        lines.append("| " + " | ".join("" if pd.isna(value) else str(value) for value in row) + " |")
    return "\n".join(lines)


def write_report(
    output: Path,
    *,
    manifest: dict[str, object],
    summary: pd.DataFrame,
    metrics: pd.DataFrame,
) -> None:
    """Write a compact Markdown report into the run directory."""
    columns = [
        "point_model_name",
        "model_name",
        "reservoirs",
        "median_release_rmse_m3_day",
        "median_release_nrmse",
        "median_month_end_storage_fraction_rmse",
        "median_month_end_storage_nrmse",
        "median_reset_storage_fraction_rmse",
        "median_reset_storage_nrmse",
    ]
    report = f"""# GloLakes Monthly Storage To ResOpsUS Outflow Validation

## Purpose

This run tests the error when the point model only receives reservoir storage
from GloLakes once per calendar month. Storage is reset on the first finite
GloLakes observation in each month and then simulated forward daily until the
next monthly reset. Daily simulated release is compared with observed ResOpsUS
outflow.

## Run Settings

- GloLakes product: `{manifest["product"]}`
- Selected reservoirs: `{manifest["selected_reservoirs"]}`
- Scored metric rows: `{manifest["metric_rows"]}`
- Cutoff date: `{manifest["cutoff_date"]}`
- Minimum GloLakes monthly reset count: `{manifest["min_glolakes_months"]}`
- Extra bound CSVs: `{manifest["extra_bounds_csv"]}`
- Point model: `{manifest["point_model"]}`
- Chronos bounds capped to 0-100%: `{manifest["cap_chronos_bounds"]}`
- Simulation mode: `{SIMULATION_MODE}`
- nRMSE definition: RMSE divided by observed standard deviation.

ResOpsUS still supplies observed inflow forcing and the training-period
observed-outflow climatology used as the demand proxy, because GloLakes has
storage but no daily inflow, demand, or outflow records.

## Median Model Summary

{_markdown_table(summary, [col for col in columns if col in summary.columns])}

## Outputs

- `candidate_reservoirs.csv`: overlap cohort and monthly storage coverage.
- `glolakes_monthly_storage.csv`: one GloLakes storage input per dam/month.
- `reset_storage_checks.csv`: GloLakes reset storage versus ResOpsUS storage on reset days.
- `month_end_storage_checks.csv`: simulated versus ResOpsUS storage at month end.
- `reservoir_metrics.csv`: per-reservoir release/storage RMSE and nRMSE.
- `model_summary.csv`: median metrics by bound model.
- `paired_model_deltas.csv`: paired model deltas against baselines.
"""
    if not metrics.empty:
        metric_note = metrics[["dam_id", "model_name", "monthly_resets_used", "simulated_days"]].drop_duplicates()
        report += "\n## Coverage Snapshot\n\n"
        report += (
            f"- Median monthly resets per reservoir/model: `{metric_note['monthly_resets_used'].median():.0f}`\n"
            f"- Median simulated days per reservoir/model: `{metric_note['simulated_days'].median():.0f}`\n"
        )
    (output / "README.md").write_text(report, encoding="utf-8")


def run_glolakes_monthly_validation(
    *,
    product: str = "icesat2",
    run_id: str | None = None,
    output_dir: Path | None = None,
    max_reservoirs: int | None = None,
    dam_ids: list[int] | None = None,
    model_order: str | None = None,
    extra_bounds_csv: list[str] | None = None,
    include_glolakes_sentinel2_starfit: bool = False,
    cap_chronos_bounds: bool = True,
    cap_all_bounds_upper_pct: float | None = None,
    point_model: str = "turner",
    cutoff_date: str = DEFAULT_CUTOFF_DATE,
    min_post2010_days: int = 3650,
    min_training_days: int = 365,
    min_glolakes_months: int = 24,
    no_daily_output: bool = False,
) -> Path:
    """Execute the monthly GloLakes storage assimilation validation."""
    point_model_name = str(point_model).lower()
    if point_model_name not in POINT_MODEL_CHOICES:
        raise ValueError(f"Unknown point model {point_model!r}; expected one of {POINT_MODEL_CHOICES}")
    run_id = run_id or f"glolakes_{product}_monthly_storage_resopsus_{datetime.now():%Y%m%d_%H%M%S}"
    output = output_dir or (OUTPUT_ROOT / run_id)
    output.mkdir(parents=True, exist_ok=True)

    catalog = build_candidate_catalog(min_post2010_days=min_post2010_days, cutoff_date=cutoff_date)
    selected_initial = _select_catalog(catalog, product=product, dam_ids=dam_ids, max_reservoirs=max_reservoirs)
    hydrolakes_ids = selected_initial["Hylak_id"].dropna().astype(int)
    monthly = load_glolakes_monthly_storage(product, hydrolakes_ids, start_date=cutoff_date)
    if not monthly.empty:
        mapping = selected_initial[["DAM_ID", "Hylak_id", "capacity_m3"]].rename(
            columns={"DAM_ID": "dam_id", "Hylak_id": "hydrolakes_id"}
        )
        mapping["hydrolakes_id"] = mapping["hydrolakes_id"].astype(int)
        monthly = monthly.merge(mapping, on="hydrolakes_id", how="inner")
        monthly["dam_id"] = monthly["dam_id"].astype(int)
        monthly["glolakes_storage_m3"] = mcm_to_m3(monthly["glolakes_storage_mcm"])
        monthly["glolakes_storage_fraction"] = monthly["glolakes_storage_m3"] / monthly["capacity_m3"]

    selected = _attach_monthly_storage_counts(
        selected_initial,
        monthly,
        min_glolakes_months=min_glolakes_months,
    )
    selected = selected[selected["cohort_glolakes_monthly_storage_overlap"]].copy().reset_index(drop=True)
    selected.to_csv(output / "candidate_reservoirs.csv", index=False)
    monthly = monthly[monthly["dam_id"].isin(set(selected["DAM_ID"].astype(int)))] if not monthly.empty else monthly
    monthly.to_csv(output / "glolakes_monthly_storage.csv", index=False)

    bounds = build_weekly_bounds(
        selected,
        extra_bounds_csv=extra_bounds_csv or [],
        include_glolakes_sentinel2_starfit=include_glolakes_sentinel2_starfit,
    )
    if cap_chronos_bounds and not bounds.empty:
        chronos_mask = bounds["model_name"].astype(str).str.contains("chronos", case=False, na=False)
        for column in ["flood_pct", "conservation_pct"]:
            bounds.loc[chronos_mask, column] = pd.to_numeric(bounds.loc[chronos_mask, column], errors="coerce").clip(
                lower=0.0,
                upper=100.0,
            )
        bounds.loc[chronos_mask, "flood_pct"] = np.maximum(
            bounds.loc[chronos_mask, "flood_pct"],
            bounds.loc[chronos_mask, "conservation_pct"],
        )
        bounds.loc[chronos_mask, "bound_source"] = bounds.loc[chronos_mask, "bound_source"].astype(str) + ";chronos_bounds_capped_0_100"
    if cap_all_bounds_upper_pct is not None and not bounds.empty:
        bounds = cap_weekly_bounds(
            bounds,
            cap_all_bounds_upper_pct,
            label=f"all_bounds_capped_0_{cap_all_bounds_upper_pct:g}",
        )
    bounds.to_csv(output / "weekly_bounds.csv", index=False)
    models = _model_order(bounds, model_order)

    daily_path = output / "daily_simulations.csv.gz"
    daily_handle = gzip.open(daily_path, "wt", newline="") if not no_daily_output else None
    write_header = True

    metrics_rows: list[dict[str, object]] = []
    reset_rows: list[pd.DataFrame] = []
    month_end_rows: list[pd.DataFrame] = []
    skipped_rows: list[dict[str, object]] = []
    context_rows: list[dict[str, object]] = []

    try:
        for row in selected.itertuples(index=False):
            dam_id = int(row.DAM_ID)
            try:
                observations = read_resopsus_observations(dam_id)
            except Exception as exc:
                skipped_rows.append({"dam_id": dam_id, "model_name": "", "reason": str(exc)})
                continue
            context, reason = validation_context(
                observations,
                cutoff_date=cutoff_date,
                min_training_days=min_training_days,
                min_validation_days=min_post2010_days,
            )
            if reason is not None or context is None:
                skipped_rows.append({"dam_id": dam_id, "model_name": "", "reason": reason})
                continue
            context_rows.append(
                {
                    "dam_id": dam_id,
                    "cutoff_date": context.cutoff_date.date().isoformat(),
                    "training_days": context.training_days,
                    "validation_days": context.validation_days,
                    "average_outflow_m3_day": context.average_outflow_m3_day,
                    "average_inflow_m3_day": context.average_inflow_m3_day,
                }
            )
            monthly_one = monthly[monthly["dam_id"] == dam_id].copy()
            capacity_m3 = float(row.capacity_m3)
            for model_name in models:
                weekly_bounds = bounds_for_model(bounds, dam_id, model_name)
                if len(weekly_bounds) != 52:
                    skipped_rows.append(
                        {"dam_id": dam_id, "model_name": model_name, "reason": f"missing_52_week_bounds:{len(weekly_bounds)}"}
                    )
                    continue
                sim = simulate_reservoir_with_glolakes_monthly_storage(
                    context.validation,
                    weekly_bounds,
                    monthly_one,
                    context,
                    dam_id=dam_id,
                    capacity_m3=capacity_m3,
                    use_code=int(row.use_code),
                    model_name=model_name,
                    point_model=point_model_name,
                    use_category=str(row.use_category),
                )
                if sim.empty:
                    skipped_rows.append({"dam_id": dam_id, "model_name": model_name, "reason": "empty_simulation"})
                    continue
                metrics_rows.append(
                    compute_metric_row(
                        sim,
                        product=product,
                        cohort="glolakes_monthly_storage_overlap",
                        split_name="post2010",
                        training_days=context.training_days,
                        validation_days=context.validation_days,
                        average_outflow_m3_day=context.average_outflow_m3_day,
                        average_inflow_m3_day=context.average_inflow_m3_day,
                        use_category=str(row.use_category),
                    )
                )
                reset_rows.append(reset_storage_checks(sim))
                month_end_rows.append(month_end_storage_checks(sim))
                if daily_handle is not None:
                    write_header = _append_daily(daily_handle, sim, write_header)
    finally:
        if daily_handle is not None:
            daily_handle.close()

    metrics = pd.DataFrame(metrics_rows)
    summary = build_model_summary(metrics)
    paired = build_paired_deltas(metrics)
    reset_checks = pd.concat(reset_rows, ignore_index=True) if reset_rows else pd.DataFrame()
    month_end_checks = pd.concat(month_end_rows, ignore_index=True) if month_end_rows else pd.DataFrame()
    skipped = pd.DataFrame(skipped_rows, columns=["dam_id", "model_name", "reason"])
    contexts = pd.DataFrame(context_rows)

    metrics.to_csv(output / "reservoir_metrics.csv", index=False)
    summary.to_csv(output / "model_summary.csv", index=False)
    paired.to_csv(output / "paired_model_deltas.csv", index=False)
    reset_checks.to_csv(output / "reset_storage_checks.csv", index=False)
    month_end_checks.to_csv(output / "month_end_storage_checks.csv", index=False)
    skipped.to_csv(output / "skipped_reservoirs.csv", index=False)
    contexts.to_csv(output / "validation_context_summary.csv", index=False)

    manifest = {
        "run_id": run_id,
        "product": product,
        "random_state": RANDOM_STATE,
        "cutoff_date": cutoff_date,
        "min_post2010_days": min_post2010_days,
        "min_training_days": min_training_days,
        "min_glolakes_months": min_glolakes_months,
        "max_reservoirs": max_reservoirs,
        "dam_ids": dam_ids or [],
        "extra_bounds_csv": extra_bounds_csv or [],
        "include_glolakes_sentinel2_starfit": include_glolakes_sentinel2_starfit,
        "cap_chronos_bounds": cap_chronos_bounds,
        "cap_all_bounds_upper_pct": cap_all_bounds_upper_pct,
        "point_model": point_model_name,
        "model_order": models,
        "selected_reservoirs": int(selected["DAM_ID"].nunique()),
        "monthly_storage_rows": int(len(monthly)),
        "metric_rows": int(len(metrics)),
        "skipped_rows": int(len(skipped)),
        "daily_simulations_written": not no_daily_output,
    }
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_report(output, manifest=manifest, summary=summary, metrics=metrics)
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--product", default="icesat2", choices=sorted(PRODUCT_FILES))
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-reservoirs", type=int, default=None)
    parser.add_argument("--dam-ids", default=None, help="Comma-separated ResOpsUS DAM_ID list.")
    parser.add_argument("--model-order", default=None, help="Comma-separated model names to run.")
    parser.add_argument(
        "--extra-bounds-csv",
        action="append",
        default=[],
        help="Additional weekly-bound CSV. Repeat for multiple files.",
    )
    parser.add_argument(
        "--include-glolakes-sentinel2-starfit",
        action="store_true",
        help="Include STARFIT bounds fitted from the local GloLakes/Sentinel-2 parameter export.",
    )
    parser.add_argument(
        "--no-cap-chronos-bounds",
        action="store_true",
        help="Disable the default 0-100 percent cap for models whose name contains 'chronos'.",
    )
    parser.add_argument("--cutoff-date", default=DEFAULT_CUTOFF_DATE)
    parser.add_argument("--min-post2010-days", type=int, default=3650)
    parser.add_argument("--min-training-days", type=int, default=365)
    parser.add_argument("--min-glolakes-months", type=int, default=24)
    parser.add_argument("--cap-all-bounds-upper-pct", type=float, default=None)
    parser.add_argument("--point-model", default="turner", choices=POINT_MODEL_CHOICES)
    parser.add_argument("--no-daily-output", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = run_glolakes_monthly_validation(
        product=args.product,
        run_id=args.run_id,
        output_dir=args.output_dir,
        max_reservoirs=args.max_reservoirs,
        dam_ids=_parse_dam_ids(args.dam_ids),
        model_order=args.model_order,
        extra_bounds_csv=args.extra_bounds_csv,
        include_glolakes_sentinel2_starfit=args.include_glolakes_sentinel2_starfit,
        cap_chronos_bounds=not args.no_cap_chronos_bounds,
        cap_all_bounds_upper_pct=args.cap_all_bounds_upper_pct,
        point_model=args.point_model,
        cutoff_date=args.cutoff_date,
        min_post2010_days=args.min_post2010_days,
        min_training_days=args.min_training_days,
        min_glolakes_months=args.min_glolakes_months,
        no_daily_output=args.no_daily_output,
    )
    print(f"GloLakes monthly storage validation outputs written to: {output}")


if __name__ == "__main__":
    main()
