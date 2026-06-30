"""Rolling-year Chronos context test for ResOpsUS release validation.

The fixed RF and STARFIT curves do not change with recent hydrologic context.
This experiment tests whether Chronos bounds become more stable or more useful
when they are re-forecast each year from the storage history available before
that year.
"""

from __future__ import annotations

import argparse
import base64
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from chronos2.bound_utils import calendar_covariates
from validation_layer import metric_summary

from .bounds import bounds_for_model, build_weekly_bounds
from .catalog import build_candidate_catalog
from .observations import ValidationContext, complete_observation_rows, read_resopsus_observations, weekly_outflow_climatology
from .paths import DEFAULT_CUTOFF_DATE, OUTPUT_ROOT, PROJECT_DIR
from .quantile_bounds_experiment import RF_HELDOUT_BOUNDS
from .runner import _select_catalog
from .simulation import simulate_reservoir


HISTORICAL_QUANTILE_BOUNDS = OUTPUT_ROOT / "resopsus_quantile_sweep_58_20260528" / "historical_quantile_weekly_bounds.csv"
DEFAULT_CONTEXT_WINDOWS = [104, 260, 512]
DEFAULT_YEARS = list(range(2012, 2024))
LOWER_QUANTILE = 0.20
UPPER_QUANTILE = 0.95

INK = "#111827"
MUTED = "#475467"
GRID = "#D0D5DD"
PALE = "#F8FAFC"
GREEN = "#087F5B"
RED = "#C83C37"
BLUE = "#2563EB"
AMBER = "#B54708"
PURPLE = "#7C3AED"
TEAL = "#0E7490"
GRAY = "#667085"

FONT_REGULAR = Path("C:/Windows/Fonts/segoeui.ttf")
FONT_SEMIBOLD = Path("C:/Windows/Fonts/seguisb.ttf")
FONT_BOLD = Path("C:/Windows/Fonts/segoeuib.ttf")


def _font(path: Path, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return ImageFont.truetype(str(path), size=size) if path.exists() else ImageFont.load_default()


R16 = _font(FONT_REGULAR, 16)
R18 = _font(FONT_REGULAR, 18)
R20 = _font(FONT_REGULAR, 20)
R22 = _font(FONT_REGULAR, 22)
R24 = _font(FONT_REGULAR, 24)
SB18 = _font(FONT_SEMIBOLD, 18)
SB20 = _font(FONT_SEMIBOLD, 20)
SB22 = _font(FONT_SEMIBOLD, 22)
SB24 = _font(FONT_SEMIBOLD, 24)
B36 = _font(FONT_BOLD, 36)


@dataclass(frozen=True)
class YearContext:
    context: ValidationContext
    target_year: int
    antecedent_storage_z: float
    antecedent_storage_pct_anomaly: float
    antecedent_inflow_z: float
    validation_days: int


def _rgb(color: str) -> tuple[int, int, int]:
    value = color.removeprefix("#")
    return tuple(int(value[position : position + 2], 16) for position in (0, 2, 4))


def _text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], value: str, font, color: str = INK) -> None:
    draw.text(xy, value, font=font, fill=_rgb(color))


def _data_uri(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _parse_ints(value: str | None, default: list[int]) -> list[int]:
    if not value:
        return default
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def _window_label(weeks: int) -> str:
    if weeks == 104:
        return "Chronos rolling 2y"
    if weeks == 260:
        return "Chronos rolling 5y"
    if weeks == 512:
        return "Chronos rolling 10y"
    years = weeks / 52.0
    return f"Chronos rolling {years:g}y"


def _chronos_model_name(weeks: int, lower: float, upper: float) -> str:
    return f"chronos_rolling_{weeks}w_q{int(lower * 100):02d}_{int(upper * 100):02d}"


def _model_label(model_name: str, context_weeks: int | None = None) -> str:
    labels = {
        "rf_resopsus_cohort_heldout": "RF held-out",
        "observed_starfit": "Observed STARFIT",
        "hist_q30_75": "Historical q30/q75",
        "generic_10_75": "Generic 10/75",
    }
    if model_name.startswith("chronos_rolling_"):
        return _window_label(int(context_weeks or model_name.split("_")[2].removesuffix("w")))
    return labels.get(model_name, model_name)


def _series_color(label: str) -> str:
    colors = {
        "Chronos rolling 2y": GREEN,
        "Chronos rolling 5y": TEAL,
        "Chronos rolling 10y": AMBER,
        "RF held-out": RED,
        "Observed STARFIT": BLUE,
        "Historical q30/q75": PURPLE,
        "Generic 10/75": GRAY,
    }
    return colors.get(label, INK)


def _add_calendar(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.reset_index(drop=True).copy()
    calendar = calendar_covariates(result["timestamp"])
    for column in ["epiweek", "epiweek_sin", "epiweek_cos", "month", "month_sin", "month_cos"]:
        result[column] = calendar[column].to_numpy()
    return result


def select_reservoirs(cohort: str, max_reservoirs: int, min_post2010_days: int) -> pd.DataFrame:
    catalog = build_candidate_catalog(min_post2010_days=min_post2010_days, cutoff_date=DEFAULT_CUTOFF_DATE)
    selected = _select_catalog(catalog, cohort=cohort, max_reservoirs=max_reservoirs, dam_ids=None)
    return selected.reset_index(drop=True)


def build_year_context(
    complete: pd.DataFrame,
    *,
    target_year: int,
    min_training_days: int,
    min_year_days: int,
    capacity_m3: float,
) -> YearContext | None:
    start = pd.Timestamp(f"{target_year}-01-01")
    end = pd.Timestamp(f"{target_year + 1}-01-01")
    training = complete[complete["date"] < start].copy()
    validation = complete[(complete["date"] >= start) & (complete["date"] < end)].copy()
    if len(training) < min_training_days or len(validation) < min_year_days:
        return None

    average_outflow = float(training["outflow_m3_day"].mean())
    average_inflow = float(training["inflow_m3_day"].mean())
    if not np.isfinite(average_outflow) or not np.isfinite(average_inflow):
        return None

    storage_pct = (training["storage_m3"] / capacity_m3 * 100.0).replace([np.inf, -np.inf], np.nan).dropna()
    inflow = training["inflow_m3_day"].replace([np.inf, -np.inf], np.nan).dropna()
    previous = complete[(complete["date"] >= start - pd.Timedelta(days=365)) & (complete["date"] < start)].copy()
    previous_storage_pct = (previous["storage_m3"] / capacity_m3 * 100.0).replace([np.inf, -np.inf], np.nan).dropna()
    previous_inflow = previous["inflow_m3_day"].replace([np.inf, -np.inf], np.nan).dropna()

    storage_std = float(storage_pct.std(ddof=0)) if len(storage_pct) else np.nan
    inflow_std = float(inflow.std(ddof=0)) if len(inflow) else np.nan
    storage_anomaly = float(previous_storage_pct.mean() - storage_pct.mean()) if len(previous_storage_pct) else np.nan
    inflow_anomaly = float(previous_inflow.mean() - inflow.mean()) if len(previous_inflow) else np.nan
    storage_z = storage_anomaly / storage_std if np.isfinite(storage_std) and storage_std > 0 else np.nan
    inflow_z = inflow_anomaly / inflow_std if np.isfinite(inflow_std) and inflow_std > 0 else np.nan

    context = ValidationContext(
        training=training,
        validation=validation,
        demand_by_week_m3_day=weekly_outflow_climatology(training, fallback=average_outflow),
        average_outflow_m3_day=average_outflow,
        average_inflow_m3_day=average_inflow,
        training_days=len(training),
        validation_days=len(validation),
        cutoff_date=start,
    )
    return YearContext(
        context=context,
        target_year=target_year,
        antecedent_storage_z=float(storage_z),
        antecedent_storage_pct_anomaly=float(storage_anomaly),
        antecedent_inflow_z=float(inflow_z),
        validation_days=len(validation),
    )


def build_rolling_chronos_frames(
    selected: pd.DataFrame,
    *,
    years: list[int],
    context_windows: list[int],
    min_training_days: int,
    min_year_days: int,
    min_context_weeks: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    context_frames: list[pd.DataFrame] = []
    future_frames: list[pd.DataFrame] = []
    sample_rows: list[dict[str, object]] = []
    skipped_rows: list[dict[str, object]] = []

    for row in selected.itertuples(index=False):
        dam_id = int(row.DAM_ID)
        capacity_m3 = float(row.capacity_m3)
        capacity_mcm = float(row.capacity_mcm)
        try:
            observations = read_resopsus_observations(dam_id)
            complete = complete_observation_rows(observations)
        except Exception as exc:
            skipped_rows.append({"dam_id": dam_id, "target_year": "", "context_weeks": "", "reason": str(exc)})
            continue
        weekly_raw = complete.set_index("date")["storage_mcm"].resample("W-SUN").mean()
        weekly_index = pd.date_range(weekly_raw.dropna().index.min(), weekly_raw.dropna().index.max(), freq="W-SUN")
        weekly_storage = weekly_raw.reindex(weekly_index).interpolate(limit_direction="both")
        for target_year in years:
            year_context = build_year_context(
                complete,
                target_year=target_year,
                min_training_days=min_training_days,
                min_year_days=min_year_days,
                capacity_m3=capacity_m3,
            )
            if year_context is None:
                skipped_rows.append(
                    {
                        "dam_id": dam_id,
                        "target_year": target_year,
                        "context_weeks": "",
                        "reason": "insufficient_year_or_training_context",
                    }
                )
                continue
            target_start = pd.Timestamp(f"{target_year}-01-01")
            eligible_weekly = weekly_storage[weekly_storage.index < target_start].copy()
            for context_weeks in context_windows:
                context_storage = eligible_weekly.tail(context_weeks)
                if len(context_storage) < min_context_weeks:
                    skipped_rows.append(
                        {
                            "dam_id": dam_id,
                            "target_year": target_year,
                            "context_weeks": context_weeks,
                            "reason": f"insufficient_weekly_storage_context:{len(context_storage)}",
                        }
                    )
                    continue
                rolling_id = f"{dam_id}_{target_year}_{context_weeks}"
                context = pd.DataFrame(
                    {
                        "rolling_id": rolling_id,
                        "timestamp": context_storage.index,
                        "target_storage_pct": (context_storage.to_numpy(dtype=float) / capacity_mcm * 100.0).clip(0, 100),
                    }
                )
                context = _add_calendar(context)
                context_frames.append(context)

                future_index = pd.date_range(context_storage.index.max() + pd.offsets.Week(weekday=6), periods=52, freq="W-SUN")
                future = pd.DataFrame({"rolling_id": rolling_id, "timestamp": future_index})
                future = _add_calendar(future)
                future_frames.append(future)
                sample_rows.append(
                    {
                        "rolling_id": rolling_id,
                        "dam_id": dam_id,
                        "target_year": target_year,
                        "context_weeks": context_weeks,
                        "capacity_m3": capacity_m3,
                        "capacity_mcm": capacity_mcm,
                        "use_code": int(row.use_code),
                        "use_category": str(row.use_category),
                        "training_days": int(year_context.context.training_days),
                        "validation_days": int(year_context.validation_days),
                        "antecedent_storage_z": year_context.antecedent_storage_z,
                        "antecedent_storage_pct_anomaly": year_context.antecedent_storage_pct_anomaly,
                        "antecedent_inflow_z": year_context.antecedent_inflow_z,
                    }
                )

    if not context_frames:
        raise RuntimeError("No rolling Chronos context frames were created.")
    return (
        pd.concat(context_frames, ignore_index=True),
        pd.concat(future_frames, ignore_index=True),
        pd.DataFrame(sample_rows),
        pd.DataFrame(skipped_rows, columns=["dam_id", "target_year", "context_weeks", "reason"]),
    )


def run_chronos_predictions(
    context: pd.DataFrame,
    future: pd.DataFrame,
    *,
    lower_quantile: float,
    upper_quantile: float,
    batch_size: int,
    output_dir: Path,
) -> pd.DataFrame:
    from chronos import Chronos2Pipeline

    pipeline = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
    context_columns = [
        "rolling_id",
        "timestamp",
        "target_storage_pct",
        "epiweek_sin",
        "epiweek_cos",
        "month_sin",
        "month_cos",
    ]
    future_columns = ["rolling_id", "timestamp", "epiweek_sin", "epiweek_cos", "month_sin", "month_cos"]
    predictions = pipeline.predict_df(
        context[context_columns],
        future_df=future[future_columns],
        prediction_length=52,
        quantile_levels=sorted({lower_quantile, 0.5, upper_quantile}),
        id_column="rolling_id",
        timestamp_column="timestamp",
        target="target_storage_pct",
        batch_size=batch_size,
        context_length=None,
        cross_learning=False,
    )
    predictions.to_csv(output_dir / "chronos_rolling_raw_predictions.csv.gz", index=False)
    return predictions


def load_or_run_predictions(
    *,
    context: pd.DataFrame,
    future: pd.DataFrame,
    lower_quantile: float,
    upper_quantile: float,
    batch_size: int,
    output_dir: Path,
    reuse_predictions: bool,
) -> pd.DataFrame:
    path = output_dir / "chronos_rolling_raw_predictions.csv.gz"
    if reuse_predictions and path.exists():
        return pd.read_csv(path, parse_dates=["timestamp"])
    return run_chronos_predictions(
        context,
        future,
        lower_quantile=lower_quantile,
        upper_quantile=upper_quantile,
        batch_size=batch_size,
        output_dir=output_dir,
    )


def forecast_to_bounds(
    predictions: pd.DataFrame,
    *,
    lower_quantile: float,
    upper_quantile: float,
) -> pd.DataFrame:
    lower_col = str(lower_quantile)
    upper_col = str(upper_quantile)
    if lower_col not in predictions.columns or upper_col not in predictions.columns:
        raise ValueError(f"Prediction output lacks {lower_col!r}/{upper_col!r} columns.")
    frame = predictions[["rolling_id", "timestamp", lower_col, upper_col]].copy()
    frame = frame.rename(columns={lower_col: "conservation_pct", upper_col: "flood_pct"})
    calendar = calendar_covariates(frame["timestamp"])
    frame["epiweek"] = calendar["epiweek"].to_numpy().astype(int)
    rows: list[pd.DataFrame] = []
    for rolling_id, group in frame.groupby("rolling_id"):
        weekly = (
            group.groupby("epiweek", as_index=True)[["flood_pct", "conservation_pct"]]
            .agg({"flood_pct": "max", "conservation_pct": "min"})
            .reindex(range(1, 53))
        )
        weekly[["flood_pct", "conservation_pct"]] = weekly[["flood_pct", "conservation_pct"]].interpolate(
            limit_direction="both"
        )
        weekly["rolling_id"] = rolling_id
        weekly = weekly.reset_index().rename(columns={"index": "epiweek"})
        rows.append(weekly)
    bounds = pd.concat(rows, ignore_index=True)
    bounds["conservation_pct"] = pd.to_numeric(bounds["conservation_pct"], errors="coerce").clip(0, 100)
    bounds["flood_pct"] = pd.to_numeric(bounds["flood_pct"], errors="coerce").clip(0, 100)
    lower = np.minimum(bounds["conservation_pct"], bounds["flood_pct"])
    upper = np.maximum(bounds["conservation_pct"], bounds["flood_pct"])
    bounds["conservation_pct"] = lower
    bounds["flood_pct"] = upper
    return bounds[["rolling_id", "epiweek", "flood_pct", "conservation_pct"]]


def fixed_bounds(selected: pd.DataFrame) -> pd.DataFrame:
    extras = [str(RF_HELDOUT_BOUNDS)]
    if HISTORICAL_QUANTILE_BOUNDS.exists():
        extras.append(str(HISTORICAL_QUANTILE_BOUNDS))
    return build_weekly_bounds(selected, extra_bounds_csv=extras, include_glolakes_sentinel2_starfit=False)


def metric_row_from_sim(
    sim: pd.DataFrame,
    *,
    target_year: int,
    model_group: str,
    context_weeks: int | None,
    year_context: YearContext,
    sample: pd.Series,
) -> dict[str, object]:
    release = metric_summary(sim["observed_release_m3_day"], sim["simulated_release_m3_day"])
    storage_fraction = metric_summary(sim["observed_storage_fraction"], sim["simulated_storage_fraction"])
    return {
        "dam_id": int(sim["dam_id"].iloc[0]),
        "target_year": int(target_year),
        "model_name": str(sim["model_name"].iloc[0]),
        "model_group": model_group,
        "context_weeks": int(context_weeks) if context_weeks is not None else 0,
        "model_label": _model_label(str(sim["model_name"].iloc[0]), context_weeks),
        "simulation_mode": "RS_SIM",
        "days": int(len(sim)),
        "release_rmse_m3_day": release["rmse"],
        "release_rmse_mcm_day": release["rmse"] / 1_000_000.0,
        "release_nrmse": release["nrmse"],
        "release_mae_m3_day": release["mae"],
        "release_bias_m3_day": release["bias"],
        "release_kge": release["kge"],
        "storage_fraction_rmse": storage_fraction["rmse"],
        "storage_fraction_kge": storage_fraction["kge"],
        "training_days": int(year_context.context.training_days),
        "validation_days": int(year_context.validation_days),
        "antecedent_storage_z": float(sample["antecedent_storage_z"]),
        "antecedent_storage_pct_anomaly": float(sample["antecedent_storage_pct_anomaly"]),
        "antecedent_inflow_z": float(sample["antecedent_inflow_z"]),
        "max_abs_mass_balance_residual_m3": float(sim["mass_balance_residual_m3"].abs().max()),
        "negative_simulated_storage_days": int(sim["negative_simulated_storage"].sum()),
        "negative_simulated_release_days": int(sim["negative_simulated_release"].sum()),
    }


def simulate_rolling_metrics(
    selected: pd.DataFrame,
    samples: pd.DataFrame,
    rolling_bounds: pd.DataFrame,
    *,
    years: list[int],
    lower_quantile: float,
    upper_quantile: float,
    min_training_days: int,
    min_year_days: int,
    output_dir: Path,
) -> pd.DataFrame:
    fixed = fixed_bounds(selected)
    fixed.to_csv(output_dir / "fixed_baseline_weekly_bounds.csv", index=False)
    rolling_bounds.to_csv(output_dir / "chronos_rolling_weekly_bounds.csv", index=False)
    sample_by_id = samples.set_index("rolling_id")
    selected_by_dam = {int(row.DAM_ID): row for row in selected.itertuples(index=False)}
    observations_by_dam: dict[int, pd.DataFrame] = {}
    complete_by_dam: dict[int, pd.DataFrame] = {}
    year_contexts: dict[tuple[int, int], YearContext] = {}
    rows: list[dict[str, object]] = []

    for dam_id, row in selected_by_dam.items():
        observations = read_resopsus_observations(dam_id)
        complete = complete_observation_rows(observations)
        observations_by_dam[dam_id] = observations
        complete_by_dam[dam_id] = complete
        for year in years:
            year_context = build_year_context(
                complete,
                target_year=year,
                min_training_days=min_training_days,
                min_year_days=min_year_days,
                capacity_m3=float(row.capacity_m3),
            )
            if year_context is not None:
                year_contexts[(dam_id, year)] = year_context

    fixed_models = ["rf_resopsus_cohort_heldout", "observed_starfit", "hist_q30_75"]
    fixed_years = samples[["dam_id", "target_year"]].drop_duplicates()
    for fixed_sample in fixed_years.itertuples(index=False):
        dam_id = int(fixed_sample.dam_id)
        target_year = int(fixed_sample.target_year)
        year_context = year_contexts.get((dam_id, target_year))
        if year_context is None:
            continue
        row = selected_by_dam[dam_id]
        sample_row = samples[(samples["dam_id"] == dam_id) & (samples["target_year"] == target_year)].iloc[0]
        for model_name in fixed_models:
            weekly = bounds_for_model(fixed, dam_id, model_name)
            if len(weekly) != 52:
                continue
            sim = simulate_reservoir(
                year_context.context.validation,
                weekly,
                year_context.context,
                dam_id=dam_id,
                capacity_m3=float(row.capacity_m3),
                use_code=int(row.use_code),
                model_name=model_name,
                mode="RS_SIM",
            )
            rows.append(
                metric_row_from_sim(
                    sim,
                    target_year=target_year,
                    model_group="fixed",
                    context_weeks=None,
                    year_context=year_context,
                    sample=sample_row,
                )
            )

    for rolling_id, weekly in rolling_bounds.groupby("rolling_id"):
        sample = sample_by_id.loc[rolling_id]
        dam_id = int(sample["dam_id"])
        target_year = int(sample["target_year"])
        context_weeks = int(sample["context_weeks"])
        year_context = year_contexts.get((dam_id, target_year))
        if year_context is None:
            continue
        row = selected_by_dam[dam_id]
        model_name = _chronos_model_name(context_weeks, lower_quantile, upper_quantile)
        sim = simulate_reservoir(
            year_context.context.validation,
            weekly[["epiweek", "flood_pct", "conservation_pct"]],
            year_context.context,
            dam_id=dam_id,
            capacity_m3=float(row.capacity_m3),
            use_code=int(row.use_code),
            model_name=model_name,
            mode="RS_SIM",
        )
        rows.append(
            metric_row_from_sim(
                sim,
                target_year=target_year,
                model_group="chronos_rolling",
                context_weeks=context_weeks,
                year_context=year_context,
                sample=sample,
            )
        )

    metrics = pd.DataFrame(rows)
    metrics.to_csv(output_dir / "rolling_year_metrics.csv", index=False)
    return metrics


def summarize(metrics: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    yearly = (
        metrics.groupby(["model_label", "model_name", "context_weeks", "target_year"], as_index=False)
        .agg(
            reservoirs=("dam_id", "nunique"),
            median_release_nrmse=("release_nrmse", "median"),
            median_release_rmse_mcm_day=("release_rmse_mcm_day", "median"),
            median_release_kge=("release_kge", "median"),
            median_storage_fraction_rmse=("storage_fraction_rmse", "median"),
        )
        .sort_values(["target_year", "median_release_nrmse"])
    )
    overall = (
        metrics.groupby(["model_label", "model_name", "context_weeks"], as_index=False)
        .agg(
            reservoirs=("dam_id", "nunique"),
            dam_years=("release_nrmse", "count"),
            median_release_nrmse=("release_nrmse", "median"),
            median_release_rmse_mcm_day=("release_rmse_mcm_day", "median"),
            median_release_kge=("release_kge", "median"),
            median_storage_fraction_rmse=("storage_fraction_rmse", "median"),
        )
        .sort_values("median_release_nrmse")
    )
    per_dam_std = (
        metrics.groupby(["model_label", "model_name", "context_weeks", "dam_id"], as_index=False)["release_nrmse"]
        .std(ddof=0)
        .rename(columns={"release_nrmse": "year_to_year_release_nrmse_std"})
    )
    stability = (
        per_dam_std.groupby(["model_label", "model_name", "context_weeks"], as_index=False)
        .agg(
            reservoirs=("dam_id", "nunique"),
            median_year_to_year_release_nrmse_std=("year_to_year_release_nrmse_std", "median"),
            mean_year_to_year_release_nrmse_std=("year_to_year_release_nrmse_std", "mean"),
        )
        .sort_values("median_year_to_year_release_nrmse_std")
    )
    return overall, yearly, stability


def paired_context_improvement(metrics: pd.DataFrame) -> pd.DataFrame:
    rf = metrics[metrics["model_name"] == "rf_resopsus_cohort_heldout"][
        ["dam_id", "target_year", "release_nrmse"]
    ].rename(columns={"release_nrmse": "rf_release_nrmse"})
    chronos = metrics[metrics["model_group"] == "chronos_rolling"].copy()
    paired = chronos.merge(rf, on=["dam_id", "target_year"], how="inner")
    paired["rf_minus_chronos_release_nrmse"] = paired["rf_release_nrmse"] - paired["release_nrmse"]
    if paired["antecedent_storage_z"].dropna().nunique() >= 5:
        paired["antecedent_storage_bin"] = pd.qcut(
            paired["antecedent_storage_z"],
            q=5,
            labels=["Q1 driest", "Q2", "Q3", "Q4", "Q5 wettest"],
            duplicates="drop",
        )
    else:
        paired["antecedent_storage_bin"] = "all"
    summary = (
        paired.groupby(["model_label", "context_weeks", "antecedent_storage_bin"], as_index=False, observed=True)
        .agg(
            paired_dam_years=("rf_minus_chronos_release_nrmse", "count"),
            median_rf_minus_chronos_release_nrmse=("rf_minus_chronos_release_nrmse", "median"),
            median_antecedent_storage_z=("antecedent_storage_z", "median"),
        )
        .sort_values(["context_weeks", "antecedent_storage_bin"])
    )
    return summary


def _format_number(value: float, decimals: int = 3) -> str:
    return "" if pd.isna(value) else f"{float(value):.{decimals}f}"


def _draw_axes(draw: ImageDraw.ImageDraw, left: int, top: int, right: int, bottom: int) -> None:
    draw.line((left, bottom, right, bottom), fill=_rgb(GRID), width=2)
    draw.line((left, top, left, bottom), fill=_rgb(GRID), width=2)


def draw_yearly_lines(yearly: pd.DataFrame, output_dir: Path, *, metric: str, title: str, subtitle: str, filename: str) -> Path:
    data = yearly.copy()
    years = sorted(data["target_year"].unique())
    labels = [
        "Chronos rolling 2y",
        "Chronos rolling 5y",
        "Chronos rolling 10y",
        "RF held-out",
        "Observed STARFIT",
        "Historical q30/q75",
    ]
    labels = [label for label in labels if label in set(data["model_label"])]
    values = data[metric].replace([np.inf, -np.inf], np.nan).dropna()
    y_min = float(values.min())
    y_max = float(values.max())
    pad = (y_max - y_min) * 0.10 if y_max > y_min else max(y_max * 0.1, 0.1)
    y_min = max(0.0, y_min - pad)
    y_max = y_max + pad

    image = Image.new("RGB", (1740, 920), _rgb("#FFFFFF"))
    draw = ImageDraw.Draw(image)
    _text(draw, (58, 40), title, B36)
    _text(draw, (58, 92), subtitle, R22, MUTED)
    left, top, right, bottom = 165, 165, 1450, 735
    _draw_axes(draw, left, top, right, bottom)
    for tick in range(6):
        value = y_min + (y_max - y_min) * tick / 5
        y = bottom - int((value - y_min) / (y_max - y_min) * (bottom - top))
        draw.line((left, y, right, y), fill=_rgb("#EAECF0"), width=1)
        _text(draw, (60, y - 12), _format_number(value, 2), R18, MUTED)
    for index, year in enumerate(years):
        x = left + int(index / max(len(years) - 1, 1) * (right - left))
        if index % 2 == 0 or len(years) <= 10:
            _text(draw, (x - 24, bottom + 18), str(year), R18, MUTED)

    for label in labels:
        series = data[data["model_label"] == label].sort_values("target_year")
        points: list[tuple[int, int]] = []
        for item in series.itertuples(index=False):
            value = getattr(item, metric)
            if not np.isfinite(float(value)):
                continue
            x = left + int((int(item.target_year) - years[0]) / max(years[-1] - years[0], 1) * (right - left))
            y = bottom - int((float(value) - y_min) / (y_max - y_min) * (bottom - top))
            points.append((x, y))
        color = _series_color(label)
        for a, b in zip(points, points[1:]):
            draw.line((a[0], a[1], b[0], b[1]), fill=_rgb(color), width=4)
        for x, y in points:
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=_rgb(color))
        if points:
            _text(draw, (points[-1][0] + 12, points[-1][1] - 12), label, SB18, color)

    legend_y = 780
    legend_x = 160
    for label in labels:
        color = _series_color(label)
        draw.rounded_rectangle((legend_x, legend_y, legend_x + 28, legend_y + 14), radius=4, fill=_rgb(color))
        _text(draw, (legend_x + 38, legend_y - 5), label, R18)
        legend_x += 250
        if legend_x > 1380:
            legend_x = 160
            legend_y += 34
    path = output_dir / filename
    image.save(path, format="PNG", optimize=True, dpi=(180, 180))
    return path


def draw_stability_bars(stability: pd.DataFrame, output_dir: Path) -> Path:
    data = stability.copy().sort_values("median_year_to_year_release_nrmse_std")
    image = Image.new("RGB", (1740, 820), _rgb("#FFFFFF"))
    draw = ImageDraw.Draw(image)
    _text(draw, (58, 40), "Year-to-year release-error stability", B36)
    _text(draw, (58, 92), "Median within-dam standard deviation of annual release nRMSE; lower means more consistent", R22, MUTED)
    left, right = 580, 1560
    top = 165
    row_h = 75
    x_max = max(0.1, float(data["median_year_to_year_release_nrmse_std"].max()) * 1.15)
    for tick in range(6):
        value = x_max * tick / 5
        x = left + int((value / x_max) * (right - left))
        draw.line((x, top - 16, x, top + row_h * len(data) - 26), fill=_rgb(GRID), width=2)
        _text(draw, (x - 15, top + row_h * len(data) - 4), _format_number(value, 2), R18, MUTED)
    for row_index, row in enumerate(data.itertuples(index=False)):
        y = top + row_index * row_h
        label = str(row.model_label)
        _text(draw, (58, y + 9), f"{label} (n={int(row.reservoirs)})", R24)
        value = float(row.median_year_to_year_release_nrmse_std)
        width = int((value / x_max) * (right - left))
        color = _series_color(label)
        draw.rounded_rectangle((left, y + 8, right, y + 47), radius=7, fill=_rgb(PALE))
        draw.rounded_rectangle((left, y + 8, left + width, y + 47), radius=7, fill=_rgb(color))
        _text(draw, (min(left + width + 12, right - 70), y + 13), _format_number(value, 3), SB22)
    path = output_dir / "figure_3_year_to_year_stability.png"
    image.save(path, format="PNG", optimize=True, dpi=(180, 180))
    return path


def draw_context_improvement(context_summary: pd.DataFrame, output_dir: Path) -> Path:
    data = context_summary.copy()
    bins = [str(value) for value in data["antecedent_storage_bin"].dropna().unique()]
    labels = [_window_label(int(value)) for value in sorted(data["context_weeks"].unique())]
    values = data["median_rf_minus_chronos_release_nrmse"].replace([np.inf, -np.inf], np.nan).dropna()
    y_min = min(-0.1, float(values.min()) * 1.15)
    y_max = max(0.1, float(values.max()) * 1.15)

    image = Image.new("RGB", (1740, 900), _rgb("#FFFFFF"))
    draw = ImageDraw.Draw(image)
    _text(draw, (58, 40), "Chronos advantage across antecedent storage states", B36)
    _text(draw, (58, 92), "RF release nRMSE minus Chronos release nRMSE; positive means Chronos is better", R22, MUTED)
    left, top, right, bottom = 165, 165, 1450, 725
    _draw_axes(draw, left, top, right, bottom)
    for tick in range(6):
        value = y_min + (y_max - y_min) * tick / 5
        y = bottom - int((value - y_min) / (y_max - y_min) * (bottom - top))
        draw.line((left, y, right, y), fill=_rgb("#EAECF0"), width=1)
        _text(draw, (58, y - 12), _format_number(value, 2), R18, MUTED)
    zero_y = bottom - int((0 - y_min) / (y_max - y_min) * (bottom - top))
    draw.line((left, zero_y, right, zero_y), fill=_rgb(INK), width=2)
    for index, bin_label in enumerate(bins):
        x = left + int(index / max(len(bins) - 1, 1) * (right - left))
        _text(draw, (x - 45, bottom + 20), bin_label, R18, MUTED)

    for label in labels:
        weeks = int(round(float(label.split()[-1].removesuffix("y")) * 52)) if label.endswith("y") else 0
        if label == "Chronos rolling 2y":
            weeks = 104
        elif label == "Chronos rolling 5y":
            weeks = 260
        elif label == "Chronos rolling 10y":
            weeks = 512
        series = data[data["context_weeks"] == weeks].copy()
        points: list[tuple[int, int]] = []
        for index, bin_label in enumerate(bins):
            one = series[series["antecedent_storage_bin"].astype(str) == bin_label]
            if one.empty:
                continue
            value = float(one.iloc[0]["median_rf_minus_chronos_release_nrmse"])
            x = left + int(index / max(len(bins) - 1, 1) * (right - left))
            y = bottom - int((value - y_min) / (y_max - y_min) * (bottom - top))
            points.append((x, y))
        color = _series_color(label)
        for a, b in zip(points, points[1:]):
            draw.line((a[0], a[1], b[0], b[1]), fill=_rgb(color), width=4)
        for x, y in points:
            draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=_rgb(color))
        if points:
            _text(draw, (points[-1][0] + 12, points[-1][1] - 12), label, SB18, color)
    path = output_dir / "figure_4_context_state_improvement.png"
    image.save(path, format="PNG", optimize=True, dpi=(180, 180))
    return path


def html_table(frame: pd.DataFrame, columns: list[str]) -> str:
    shown = frame[columns].copy()
    for column in shown.columns:
        if pd.api.types.is_float_dtype(shown[column]):
            shown[column] = shown[column].map(lambda value: _format_number(value, 3))
    return shown.to_html(index=False, border=0, classes="data-table", escape=False)


def write_report(
    output_dir: Path,
    *,
    overall: pd.DataFrame,
    yearly: pd.DataFrame,
    stability: pd.DataFrame,
    context_summary: pd.DataFrame,
    figures: list[Path],
    manifest: dict[str, object],
) -> Path:
    best = overall.iloc[0]
    rf = overall[overall["model_name"] == "rf_resopsus_cohort_heldout"]
    rf_score = float(rf.iloc[0]["median_release_nrmse"]) if not rf.empty else np.nan
    best_score = float(best["median_release_nrmse"])
    actual_years = sorted(yearly["target_year"].dropna().astype(int).unique().tolist())
    html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Rolling Chronos Context Hindcast</title>
<style>
body {{ font-family: Segoe UI, Arial, sans-serif; color: #111827; margin: 0; background: #ffffff; }}
main {{ max-width: 1000px; margin: 0 auto; padding: 32px 24px 56px; }}
h1 {{ font-size: 34px; margin: 0 0 8px; }}
h2 {{ font-size: 23px; margin: 32px 0 8px; }}
p, li {{ font-size: 15px; line-height: 1.55; }}
.lead {{ color: #475467; font-size: 17px; }}
.callout {{ background: #f8fafc; border-left: 4px solid #087f5b; padding: 14px 16px; margin: 18px 0; }}
img {{ width: 100%; height: auto; border: 1px solid #d0d5dd; margin: 10px 0 4px; }}
.caption {{ color: #667085; font-size: 12px; margin: 0 0 18px; }}
.data-table {{ border-collapse: collapse; width: 100%; margin: 12px 0 24px; font-size: 13px; }}
.data-table th {{ text-align: left; border-bottom: 2px solid #d0d5dd; padding: 8px; }}
.data-table td {{ border-bottom: 1px solid #eaecf0; padding: 8px; vertical-align: top; }}
code {{ background: #f2f4f7; padding: 1px 4px; border-radius: 4px; }}
</style>
</head>
<body>
<main>
<h1>Rolling Chronos context hindcast</h1>
<p class="lead">This test checks whether Chronos can adapt bounds to recent storage context. Chronos is re-run for each dam and test year using only storage history before that year, while RF and STARFIT remain fixed seasonal curves.</p>

<div class="callout">
<strong>Main result.</strong> Best median annual release nRMSE is <code>{_format_number(best_score)}</code> for <code>{best['model_label']}</code>. RF held-out is <code>{_format_number(rf_score)}</code>. The key diagnostic is not only the median score, but whether Chronos is more stable across years and extreme antecedent storage states.
</div>

<h2>Protocol</h2>
<p>Cohort: <code>{manifest['cohort']}</code>; reservoirs: <code>{manifest['reservoir_count']}</code>; requested years: <code>{manifest['years']}</code>; years with enough annual data: <code>{actual_years}</code>; context windows: <code>{manifest['context_windows_weeks']}</code>. Chronos uses calendar covariates and storage context only. Bounds use q{int(manifest['lower_quantile'] * 100)}/q{int(manifest['upper_quantile'] * 100)} because that was the best calibration-selected mapping in the previous ResOpsUS Chronos sweep.</p>
<p>Annual release RMSE and nRMSE are computed after routing each year's bounds through the Turner pointmodel in <code>RS_SIM</code> mode.</p>

<h2>Annual Release nRMSE</h2>
<img src="{_data_uri(figures[0])}" alt="Annual release nRMSE lines">
<p class="caption">Figure 1. Median annual release nRMSE across reservoirs. Lower and flatter is better.</p>

<h2>Annual Release RMSE</h2>
<img src="{_data_uri(figures[1])}" alt="Annual release RMSE lines">
<p class="caption">Figure 2. Same annual view in physical release RMSE units, converted to MCM/day for readability.</p>

<h2>Year-To-Year Stability</h2>
<img src="{_data_uri(figures[2])}" alt="Year to year stability bars">
<p class="caption">Figure 3. Within-dam standard deviation of annual release nRMSE. This directly checks whether a method has more erratic year-to-year error.</p>

<h2>Dry/Wet Context Diagnostic</h2>
<img src="{_data_uri(figures[3])}" alt="Chronos improvement by antecedent storage state">
<p class="caption">Figure 4. Positive values mean Chronos has lower release nRMSE than RF for that antecedent storage group.</p>

<h2>Overall Summary</h2>
{html_table(overall, ['model_label', 'reservoirs', 'dam_years', 'median_release_nrmse', 'median_release_rmse_mcm_day', 'median_release_kge', 'median_storage_fraction_rmse'])}

<h2>Stability Summary</h2>
{html_table(stability, ['model_label', 'reservoirs', 'median_year_to_year_release_nrmse_std', 'mean_year_to_year_release_nrmse_std'])}

<h2>Context-State Summary</h2>
{html_table(context_summary, ['model_label', 'antecedent_storage_bin', 'paired_dam_years', 'median_rf_minus_chronos_release_nrmse', 'median_antecedent_storage_z'])}

<h2>Interpretation</h2>
<p>If Chronos is consistently better in dry/wet antecedent states, that supports the argument that storage-context history adds useful information beyond static RF features. If its year-to-year standard deviation is lower, that supports the stability argument. If not, the safer conclusion is that Chronos improves the bound mapping but does not yet prove a strong adaptive-context advantage in this focused run.</p>
</main>
</body>
</html>"""
    path = output_dir / "index.html"
    path.write_text(html, encoding="utf-8")
    return path


def run_experiment(
    *,
    run_id: str,
    cohort: str,
    max_reservoirs: int,
    years: list[int],
    context_windows: list[int],
    lower_quantile: float,
    upper_quantile: float,
    min_post2010_days: int,
    min_training_days: int,
    min_year_days: int,
    min_context_weeks: int,
    batch_size: int,
    reuse_predictions: bool,
) -> Path:
    output_dir = OUTPUT_ROOT / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = select_reservoirs(cohort, max_reservoirs, min_post2010_days)
    selected.to_csv(output_dir / "selected_reservoirs.csv", index=False)

    context, future, samples, skipped = build_rolling_chronos_frames(
        selected,
        years=years,
        context_windows=context_windows,
        min_training_days=min_training_days,
        min_year_days=min_year_days,
        min_context_weeks=min_context_weeks,
    )
    context.to_csv(output_dir / "chronos_rolling_context.csv.gz", index=False)
    future.to_csv(output_dir / "chronos_rolling_future.csv.gz", index=False)
    samples.to_csv(output_dir / "rolling_samples.csv", index=False)
    skipped.to_csv(output_dir / "rolling_skipped.csv", index=False)

    predictions = load_or_run_predictions(
        context=context,
        future=future,
        lower_quantile=lower_quantile,
        upper_quantile=upper_quantile,
        batch_size=batch_size,
        output_dir=output_dir,
        reuse_predictions=reuse_predictions,
    )
    rolling_bounds = forecast_to_bounds(predictions, lower_quantile=lower_quantile, upper_quantile=upper_quantile)
    metrics = simulate_rolling_metrics(
        selected,
        samples,
        rolling_bounds,
        years=years,
        lower_quantile=lower_quantile,
        upper_quantile=upper_quantile,
        min_training_days=min_training_days,
        min_year_days=min_year_days,
        output_dir=output_dir,
    )
    overall, yearly, stability = summarize(metrics)
    context_summary = paired_context_improvement(metrics)
    overall.to_csv(output_dir / "overall_model_summary.csv", index=False)
    yearly.to_csv(output_dir / "yearly_model_summary.csv", index=False)
    stability.to_csv(output_dir / "year_to_year_stability.csv", index=False)
    context_summary.to_csv(output_dir / "context_state_improvement.csv", index=False)

    figures = [
        draw_yearly_lines(
            yearly,
            output_dir,
            metric="median_release_nrmse",
            title="Annual release nRMSE under rolling context",
            subtitle="Median across reservoirs per year; lower and flatter is better",
            filename="figure_1_annual_release_nrmse.png",
        ),
        draw_yearly_lines(
            yearly,
            output_dir,
            metric="median_release_rmse_mcm_day",
            title="Annual release RMSE under rolling context",
            subtitle="Median across reservoirs per year, in MCM/day; lower and flatter is better",
            filename="figure_2_annual_release_rmse_mcm_day.png",
        ),
        draw_stability_bars(stability, output_dir),
        draw_context_improvement(context_summary, output_dir),
    ]
    manifest = {
        "run_id": run_id,
        "cohort": cohort,
        "reservoir_count": int(selected["DAM_ID"].nunique()),
        "years": years,
        "context_windows_weeks": context_windows,
        "lower_quantile": lower_quantile,
        "upper_quantile": upper_quantile,
        "min_post2010_days": min_post2010_days,
        "min_training_days": min_training_days,
        "min_year_days": min_year_days,
        "min_context_weeks": min_context_weeks,
        "batch_size": batch_size,
        "rolling_samples": int(len(samples)),
        "prediction_rows": int(len(predictions)),
        "metric_rows": int(len(metrics)),
        "metric_years": sorted(metrics["target_year"].dropna().astype(int).unique().tolist()),
        "skipped_rows": int(len(skipped)),
        "report": str(output_dir / "index.html"),
    }
    (output_dir / "rolling_context_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_report(
        output_dir,
        overall=overall,
        yearly=yearly,
        stability=stability,
        context_summary=context_summary,
        figures=figures,
        manifest=manifest,
    )
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="resopsus_rolling_context_hindcast_20_20260528")
    parser.add_argument("--cohort", default="glolakes_sentinel2_overlap")
    parser.add_argument("--max-reservoirs", type=int, default=20)
    parser.add_argument("--years", default=",".join(str(year) for year in DEFAULT_YEARS))
    parser.add_argument("--context-windows", default=",".join(str(value) for value in DEFAULT_CONTEXT_WINDOWS))
    parser.add_argument("--lower-quantile", type=float, default=LOWER_QUANTILE)
    parser.add_argument("--upper-quantile", type=float, default=UPPER_QUANTILE)
    parser.add_argument("--min-post2010-days", type=int, default=3650)
    parser.add_argument("--min-training-days", type=int, default=365)
    parser.add_argument("--min-year-days", type=int, default=330)
    parser.add_argument("--min-context-weeks", type=int, default=52)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--reuse-predictions", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = run_experiment(
        run_id=args.run_id,
        cohort=args.cohort,
        max_reservoirs=args.max_reservoirs,
        years=_parse_ints(args.years, DEFAULT_YEARS),
        context_windows=_parse_ints(args.context_windows, DEFAULT_CONTEXT_WINDOWS),
        lower_quantile=args.lower_quantile,
        upper_quantile=args.upper_quantile,
        min_post2010_days=args.min_post2010_days,
        min_training_days=args.min_training_days,
        min_year_days=args.min_year_days,
        min_context_weeks=args.min_context_weeks,
        batch_size=args.batch_size,
        reuse_predictions=args.reuse_predictions,
    )
    print(f"Rolling context hindcast written to: {output}")


if __name__ == "__main__":
    main()
