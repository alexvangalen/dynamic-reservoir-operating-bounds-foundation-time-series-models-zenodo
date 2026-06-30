"""Run Chronos-2 covariate variants and write weekly reservoir bounds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from chronos2.bound_utils import chronos_forecast_to_weekly_bounds


PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent
DATASET_ROOT = PROJECT_DIR / "validation_outputs" / "chronos2_covariates"
OUTPUT_ROOT = PROJECT_DIR / "validation_outputs" / "chronos2_bound_predictions"
TARGET_COLUMN = "target_storage_pct"
ID_COLUMN = "dam_id"
TIMESTAMP_COLUMN = "timestamp"
DEFAULT_QUANTILE_LEVELS = [0.1, 0.5, 0.9]

VARIANT_COLUMNS = {
    "chronos2_storage_only": [],
    "chronos2_calendar": ["epiweek_sin", "epiweek_cos", "month_sin", "month_cos"],
    "chronos2_inflow_demand": [
        "epiweek_sin",
        "epiweek_cos",
        "month_sin",
        "month_cos",
        "inflow_mcm_day",
        "demand_proxy_mcm_day",
        "env_flow_mcm_day",
    ],
    "chronos2_inflow_demand_no_future_inflow": [
        "epiweek_sin",
        "epiweek_cos",
        "month_sin",
        "month_cos",
        "inflow_mcm_day",
        "demand_proxy_mcm_day",
        "env_flow_mcm_day",
    ],
    "chronos2_full_covariates": "__FULL__",
    "chronos2_full_covariates_no_future_inflow": "__FULL__",
}


def load_dataset(dataset_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    context = pd.read_csv(dataset_dir / "chronos2_context_covariates.csv.gz", parse_dates=[TIMESTAMP_COLUMN])
    future = pd.read_csv(dataset_dir / "chronos2_future_covariates.csv.gz", parse_dates=[TIMESTAMP_COLUMN])
    manifest = json.loads((dataset_dir / "chronos2_covariate_manifest.json").read_text(encoding="utf-8"))
    return context, future, manifest


def full_covariate_columns(context: pd.DataFrame) -> list[str]:
    excluded = {ID_COLUMN, TIMESTAMP_COLUMN, TARGET_COLUMN, "epiweek", "month"}
    return [
        column
        for column in context.columns
        if column not in excluded and pd.api.types.is_numeric_dtype(context[column])
    ]


def columns_for_variant(variant: str, context: pd.DataFrame) -> list[str]:
    spec = VARIANT_COLUMNS[variant]
    if spec == "__FULL__":
        return full_covariate_columns(context)
    return [column for column in spec if column in context.columns]


def future_columns_for_variant(variant: str, columns: list[str], future: pd.DataFrame) -> list[str]:
    blocked = {ID_COLUMN, TIMESTAMP_COLUMN, TARGET_COLUMN}
    future_columns = [column for column in columns if column in future.columns and column not in blocked]
    if variant.endswith("_no_future_inflow"):
        future_columns = [column for column in future_columns if column != "inflow_mcm_day"]
    return future_columns


def parse_quantile_levels(value: str | None) -> list[float]:
    if not value:
        return DEFAULT_QUANTILE_LEVELS
    levels = [float(item.strip()) for item in value.split(",") if item.strip()]
    if not levels:
        raise ValueError("At least one quantile level is required.")
    if any(level <= 0 or level >= 1 for level in levels):
        raise ValueError(f"Quantile levels must be between 0 and 1: {levels}")
    return sorted(set(levels))


def clean_model_frame(frame: pd.DataFrame, columns: list[str], include_target: bool) -> pd.DataFrame:
    base = [ID_COLUMN, TIMESTAMP_COLUMN]
    if include_target:
        base.append(TARGET_COLUMN)
    keep = base + columns
    result = frame[keep].copy()
    for column in columns:
        result[column] = pd.to_numeric(result[column], errors="coerce")
        if result[column].isna().any():
            result[column] = result[column].fillna(result[column].median()).fillna(0)
    if include_target:
        result[TARGET_COLUMN] = pd.to_numeric(result[TARGET_COLUMN], errors="coerce")
        result = result.dropna(subset=[TARGET_COLUMN]).copy()
    return result


def run_variant(
    pipeline,
    context: pd.DataFrame,
    future: pd.DataFrame,
    variant: str,
    prediction_length: int,
    batch_size: int,
    context_length: int | None,
    cross_learning: bool,
    quantile_levels: list[float],
    bound_lower_quantile: float = 0.1,
    bound_upper_quantile: float = 0.9,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    context_columns = columns_for_variant(variant, context)
    future_columns = future_columns_for_variant(variant, context_columns, future)

    model_context = clean_model_frame(context, context_columns, include_target=True)
    model_future = None
    if future_columns:
        model_future = clean_model_frame(future, future_columns, include_target=False)

    pred_df = pipeline.predict_df(
        model_context,
        future_df=model_future,
        prediction_length=prediction_length,
        quantile_levels=quantile_levels,
        id_column=ID_COLUMN,
        timestamp_column=TIMESTAMP_COLUMN,
        target=TARGET_COLUMN,
        batch_size=batch_size,
        context_length=context_length,
        cross_learning=cross_learning,
    )
    bounds = chronos_forecast_to_weekly_bounds(
        pred_df,
        model_name=variant,
        lower_quantile=bound_lower_quantile,
        upper_quantile=bound_upper_quantile,
    )
    return bounds, pred_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--run-id", default=None)
    parser.add_argument(
        "--variants",
        default="chronos2_storage_only,chronos2_calendar,chronos2_inflow_demand,chronos2_inflow_demand_no_future_inflow,chronos2_full_covariates,chronos2_full_covariates_no_future_inflow",
        help="Comma-separated Chronos variants to run.",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--cross-learning", action="store_true")
    parser.add_argument(
        "--quantile-levels",
        default=",".join(str(value) for value in DEFAULT_QUANTILE_LEVELS),
        help="Comma-separated Chronos quantile levels to request, e.g. 0.05,0.1,0.5,0.9,0.95.",
    )
    parser.add_argument("--bound-lower-quantile", type=float, default=0.1)
    parser.add_argument("--bound-upper-quantile", type=float, default=0.9)
    parser.add_argument("--save-raw-predictions", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    context, future, manifest = load_dataset(args.dataset_dir)
    prediction_length = int(manifest["prediction_length"])
    variants = [variant.strip() for variant in args.variants.split(",") if variant.strip()]
    quantile_levels = parse_quantile_levels(args.quantile_levels)
    unknown = [variant for variant in variants if variant not in VARIANT_COLUMNS]
    if unknown:
        raise ValueError(f"Unknown Chronos variants: {unknown}")

    run_id = args.run_id or f"{args.dataset_dir.name}_chronos2_bounds"
    output_dir = OUTPUT_ROOT / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    from chronos import Chronos2Pipeline

    pipeline = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
    outputs: list[pd.DataFrame] = []
    for variant in variants:
        print(f"Running {variant}...")
        bounds, predictions = run_variant(
            pipeline,
            context,
            future,
            variant,
            prediction_length=prediction_length,
            batch_size=args.batch_size,
            context_length=args.context_length,
            cross_learning=args.cross_learning,
            quantile_levels=quantile_levels,
            bound_lower_quantile=args.bound_lower_quantile,
            bound_upper_quantile=args.bound_upper_quantile,
        )
        bounds.to_csv(output_dir / f"{variant}_weekly_bound_predictions.csv", index=False)
        if args.save_raw_predictions:
            predictions.to_csv(output_dir / f"{variant}_raw_predictions.csv.gz", index=False)
        outputs.append(bounds)

    combined = pd.concat(outputs, ignore_index=True)
    combined_path = output_dir / "chronos2_weekly_bound_predictions.csv"
    combined.to_csv(combined_path, index=False)
    run_manifest = {
        "dataset_dir": str(args.dataset_dir),
        "variants": variants,
        "prediction_length": prediction_length,
        "batch_size": args.batch_size,
        "context_length": args.context_length,
        "cross_learning": args.cross_learning,
        "quantile_levels": quantile_levels,
        "bound_lower_quantile": args.bound_lower_quantile,
        "bound_upper_quantile": args.bound_upper_quantile,
        "raw_predictions_saved": bool(args.save_raw_predictions),
        "combined_bounds": str(combined_path),
    }
    (output_dir / "chronos2_bound_run_manifest.json").write_text(json.dumps(run_manifest, indent=2), encoding="utf-8")
    print(f"Chronos bounds written to: {combined_path}")


if __name__ == "__main__":
    main()
