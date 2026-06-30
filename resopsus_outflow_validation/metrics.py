"""Metric and reporting helpers for the ResOpsUS outflow benchmark."""

from __future__ import annotations

import numpy as np
import pandas as pd

from validation_layer import metric_summary, storage_position_counts, transformed_nrmse


ERROR_METRICS = {
    "release_rmse_m3_day",
    "release_nrmse",
    "release_transformed_nrmse",
    "release_mae_m3_day",
    "storage_rmse_m3",
    "storage_nrmse",
    "storage_fraction_rmse",
    "storage_mae_m3",
}
HIGHER_IS_BETTER = {
    "release_pearson_r",
    "release_spearman_r",
    "release_kge",
    "storage_pearson_r",
    "storage_spearman_r",
    "storage_kge",
}


def _fraction_true(frame: pd.DataFrame, column: str) -> float:
    if column not in frame or frame.empty:
        return np.nan
    return float(frame[column].fillna(False).astype(bool).mean())


def compute_metric_row(
    sim: pd.DataFrame,
    *,
    cohort: str,
    split_name: str,
    training_days: int,
    validation_days: int,
    average_outflow_m3_day: float,
    average_inflow_m3_day: float,
    use_category: str,
) -> dict[str, object]:
    """Compute one per-reservoir metric row."""
    release = metric_summary(sim["observed_release_m3_day"], sim["simulated_release_m3_day"])
    storage = metric_summary(sim["observed_storage_m3"], sim["simulated_storage_m3"])
    storage_fraction = metric_summary(sim["observed_storage_fraction"], sim["simulated_storage_fraction"])
    position = storage_position_counts(sim["simulated_storage_m3"], sim["flood_bound_m3"], sim["conservation_bound_m3"])
    return {
        "cohort": cohort,
        "split_name": split_name,
        "dam_id": int(sim["dam_id"].iloc[0]),
        "model_name": sim["model_name"].iloc[0],
        "simulation_mode": sim["simulation_mode"].iloc[0],
        "use_category": use_category,
        "training_days": int(training_days),
        "validation_days": int(validation_days),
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
        "max_abs_mass_balance_residual_m3": float(sim["mass_balance_residual_m3"].abs().max()),
        "negative_simulated_storage_days": int(sim["negative_simulated_storage"].sum()),
        "negative_simulated_release_days": int(sim["negative_simulated_release"].sum()),
        "release_limited_to_available_water_fraction": _fraction_true(sim, "release_limited_to_available_water"),
        "bound_flood_clipped_to_capacity_fraction": _fraction_true(sim, "flood_clipped_to_capacity"),
        "bound_conservation_lifted_to_dead_storage_fraction": _fraction_true(sim, "conservation_lifted_to_dead_storage"),
        "bound_bounds_reordered_fraction": _fraction_true(sim, "bounds_reordered"),
        "bound_active_zone_widened_fraction": _fraction_true(sim, "active_zone_widened"),
        "above_bound_fraction": position["above_fraction"],
        "within_bound_fraction": position["within_fraction"],
        "below_bound_fraction": position["below_fraction"],
    }


def build_model_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    """Aggregate median model skill for reporting."""
    if metrics.empty:
        return pd.DataFrame()
    numeric_cols = [
        "release_nrmse",
        "release_transformed_nrmse",
        "release_kge",
        "storage_nrmse",
        "storage_fraction_rmse",
        "storage_kge",
        "within_bound_fraction",
        "max_abs_mass_balance_residual_m3",
        "release_limited_to_available_water_fraction",
        "bound_flood_clipped_to_capacity_fraction",
        "bound_conservation_lifted_to_dead_storage_fraction",
        "bound_bounds_reordered_fraction",
        "bound_active_zone_widened_fraction",
    ]
    rows: list[dict[str, object]] = []
    for keys, group in metrics.groupby(["cohort", "split_name", "model_name", "simulation_mode"], dropna=False):
        cohort, split_name, model_name, mode = keys
        row: dict[str, object] = {
            "cohort": cohort,
            "split_name": split_name,
            "model_name": model_name,
            "simulation_mode": mode,
            "reservoirs": int(group["dam_id"].nunique()),
            "median_training_days": float(group["training_days"].median()),
            "median_validation_days": float(group["validation_days"].median()),
        }
        for col in numeric_cols:
            values = pd.to_numeric(group[col], errors="coerce").dropna()
            row[f"median_{col}"] = float(values.median()) if not values.empty else np.nan
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["cohort", "split_name", "simulation_mode", "model_name"])


def build_paired_deltas(
    metrics: pd.DataFrame,
    baselines: tuple[str, ...] = ("observed_starfit", "generic_10_75"),
) -> pd.DataFrame:
    """Compare each model against baseline models on paired reservoir rows."""
    if metrics.empty:
        return pd.DataFrame()
    metric_cols = sorted(ERROR_METRICS | HIGHER_IS_BETTER)
    rows: list[dict[str, object]] = []
    for (cohort, split_name, simulation_mode), group in metrics.groupby(
        ["cohort", "split_name", "simulation_mode"], dropna=False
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
                    model_col = f"{metric}_model"
                    baseline_col = f"{metric}_baseline"
                    values = paired[[model_col, baseline_col]].dropna()
                    if values.empty:
                        continue
                    delta = values[model_col] - values[baseline_col]
                    higher_better = metric in HIGHER_IS_BETTER
                    wins = int((delta > 0).sum()) if higher_better else int((delta < 0).sum())
                    rows.append(
                        {
                            "cohort": cohort,
                            "split_name": split_name,
                            "simulation_mode": simulation_mode,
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
