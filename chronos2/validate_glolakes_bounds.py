"""Validate GloLakes Chronos bounds against STARFIT/RF seasonal curves."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

from bound_model_adapters import generic_weekly_bounds, starfit_parameters_to_weekly_bounds
from run_rf_validation import RANDOM_STATE, VALIDATION_LABEL_COLUMNS, prepare_glolakes_rf_data
from validation_layer import bound_curve_metrics, bound_sanity_checks


PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent
OUTPUT_ROOT = PROJECT_DIR / "validation_outputs" / "glolakes_bound_validation"


def params_file_for_product(product: str) -> str:
    return "params_glolakes_no_inf.csv" if product == "sentinel2" else "params_glolakes_no_inf_iceSAT.csv"


def build_glolakes_baselines(product: str, max_reservoirs: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    features, labels, ids = prepare_glolakes_rf_data(params_file_for_product(product))
    split = train_test_split(
        features,
        labels,
        ids,
        test_size=0.25,
        random_state=RANDOM_STATE,
    )
    train_features, test_features, train_labels, test_labels, train_ids, test_ids = split
    if max_reservoirs is not None:
        test_features = test_features.head(max_reservoirs)
        test_labels = test_labels.head(max_reservoirs)
        test_ids = test_ids.head(max_reservoirs)

    model = RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE, oob_score=True)
    model.fit(train_features, train_labels)
    rf_predictions = pd.DataFrame(model.predict(test_features), columns=VALIDATION_LABEL_COLUMNS)
    test_ids = test_ids.reset_index(drop=True).astype(int)
    test_labels = test_labels.reset_index(drop=True)

    observed = starfit_parameters_to_weekly_bounds("observed_starfit", test_ids, test_labels).to_frame()
    rf = starfit_parameters_to_weekly_bounds("rf_starfit", test_ids, rf_predictions).to_frame()
    generic = generic_weekly_bounds("generic_10_75", test_ids).to_frame()
    bounds = pd.concat([rf, observed, generic], ignore_index=True)
    metadata = pd.DataFrame({"dam_id": test_ids})
    metadata["product"] = product
    metadata["rf_oob_score"] = float(model.oob_score_)
    return bounds, metadata


def evaluate_model(model_bounds: pd.DataFrame, observed_bounds: pd.DataFrame, model_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    observed = observed_bounds[["dam_id", "epiweek", "flood_pct", "conservation_pct"]].rename(
        columns={"flood_pct": "observed_flood", "conservation_pct": "observed_conservation"}
    )
    predicted = model_bounds[["dam_id", "epiweek", "flood_pct", "conservation_pct"]].rename(
        columns={"flood_pct": "predicted_flood", "conservation_pct": "predicted_conservation"}
    )
    joined = observed.merge(predicted, on=["dam_id", "epiweek"], how="inner")
    if joined.empty:
        return pd.DataFrame(), pd.DataFrame()

    metrics = bound_curve_metrics(
        joined,
        joined,
        observed_flood_col="observed_flood",
        observed_conservation_col="observed_conservation",
        predicted_flood_col="predicted_flood",
        predicted_conservation_col="predicted_conservation",
    )
    metrics.insert(0, "model_name", model_name)
    metrics.insert(1, "reservoirs", joined["dam_id"].nunique())
    metrics.insert(2, "rows", len(joined))

    per_rows = []
    for dam_id, group in joined.groupby("dam_id"):
        one = bound_curve_metrics(
            group,
            group,
            observed_flood_col="observed_flood",
            observed_conservation_col="observed_conservation",
            predicted_flood_col="predicted_flood",
            predicted_conservation_col="predicted_conservation",
        )
        for row in one.to_dict("records"):
            row.update({"dam_id": int(dam_id), "model_name": model_name})
            per_rows.append(row)
    return metrics, pd.DataFrame(per_rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--product", choices=["sentinel2", "icesat2"], required=True)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--max-reservoirs", type=int, default=None)
    parser.add_argument(
        "--extra-bounds-csv",
        action="append",
        default=[],
        help="Additional bound CSVs with model_name, dam_id, epiweek, flood_pct, conservation_pct.",
    )
    parser.add_argument(
        "--model-order",
        default=None,
        help="Optional comma-separated model order for summary output.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_id = args.run_id or f"{args.product}_direct_bound_validation"
    output_dir = OUTPUT_ROOT / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    bounds, metadata = build_glolakes_baselines(args.product, args.max_reservoirs)
    for csv_path in args.extra_bounds_csv:
        extra = pd.read_csv(csv_path)
        required = {"model_name", "dam_id", "epiweek", "flood_pct", "conservation_pct"}
        missing = required.difference(extra.columns)
        if missing:
            raise ValueError(f"{csv_path} missing columns: {sorted(missing)}")
        if args.max_reservoirs is not None:
            keep = set(metadata["dam_id"].astype(int))
            extra = extra[extra["dam_id"].astype(int).isin(keep)].copy()
        if "prediction_type" not in extra.columns:
            extra.insert(1, "prediction_type", "bound_timeseries")
        bounds = pd.concat(
            [bounds, extra[["model_name", "prediction_type", "dam_id", "epiweek", "flood_pct", "conservation_pct"]]],
            ignore_index=True,
        )

    observed = bounds[bounds["model_name"] == "observed_starfit"].copy()
    model_names = [m for m in bounds["model_name"].dropna().unique().tolist() if m != "observed_starfit"]
    if args.model_order:
        requested = [item.strip() for item in args.model_order.split(",") if item.strip()]
        model_names = [name for name in requested if name in model_names]

    metric_frames = []
    reservoir_metric_frames = []
    sanity_rows = []
    for model_name in model_names:
        model_bounds = bounds[bounds["model_name"] == model_name].copy()
        metrics, per_reservoir = evaluate_model(model_bounds, observed, model_name)
        if not metrics.empty:
            metric_frames.append(metrics)
        if not per_reservoir.empty:
            reservoir_metric_frames.append(per_reservoir)
        for dam_id, group in model_bounds.groupby("dam_id"):
            sanity = bound_sanity_checks(group, flood_col="flood_pct", conservation_col="conservation_pct", min_active_zone_fraction=5)
            sanity_rows.append({"model_name": model_name, "dam_id": int(dam_id), **sanity})

    summary = pd.concat(metric_frames, ignore_index=True) if metric_frames else pd.DataFrame()
    reservoir_metrics = pd.concat(reservoir_metric_frames, ignore_index=True) if reservoir_metric_frames else pd.DataFrame()
    sanity_df = pd.DataFrame(sanity_rows)

    bounds.to_csv(output_dir / "weekly_bound_predictions.csv", index=False)
    metadata.to_csv(output_dir / "split_metadata.csv", index=False)
    summary.to_csv(output_dir / "model_comparison_summary.csv", index=False)
    reservoir_metrics.to_csv(output_dir / "reservoir_curve_metrics.csv", index=False)
    sanity_df.to_csv(output_dir / "bound_sanity_checks.csv", index=False)

    print(f"GloLakes bound validation outputs written to: {output_dir}")
    if not summary.empty:
        print(summary[["model_name", "bound", "rmse", "bias", "pearson_r"]].to_string(index=False))


if __name__ == "__main__":
    main()
