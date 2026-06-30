"""Build Chronos-2 covariate dataframes for reservoir bound prediction."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from bound_model_adapters import build_resopsus_baseline_bundle
from chronos2.bound_utils import calendar_covariates, sanitize_covariate_name
from chronos2.glolakes_data import GLOLAKES_DOI, load_glolakes_static_features, load_glolakes_storage_long
from point_reservoir_model import add_epiweek, nonnegative_mean, weekly_demand_climatology
from run_point_model_validation import CUTOFF_DATE, read_resopsus_timeseries
from run_rf_validation import RANDOM_STATE, prepare_glolakes_rf_data


PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent
SCRIPTIE_DIR = PROJECT_DIR.parent
OUTPUT_ROOT = PROJECT_DIR / "validation_outputs" / "chronos2_covariates"
RF_DIR = PROJECT_DIR / "Data" / "RF"
POINTDATA_DIR = SCRIPTIE_DIR / "POINTDATA"
STATIC_PREFIXES = (
    "use_",
    "irr_",
    "dom_",
    "winter_",
    "spring_",
    "summer_",
    "autumn_",
)
STATIC_EXACT = {"area", "watershed_area", "dem_m", "capacity_mcm", "max_capacity"}


def safe_numeric(value: object, default: float = 0.0) -> float:
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(numeric) or not np.isfinite(float(numeric)):
        return default
    return float(numeric)


def add_calendar(frame: pd.DataFrame) -> pd.DataFrame:
    calendar = calendar_covariates(frame["timestamp"])
    result = frame.reset_index(drop=True).copy()
    for column in ["epiweek", "epiweek_sin", "epiweek_cos", "month", "month_sin", "month_cos"]:
        result[column] = calendar[column].to_numpy()
    return result


def static_covariates(row: pd.Series) -> dict[str, float]:
    values: dict[str, float] = {}
    for column, value in row.items():
        clean = sanitize_covariate_name(str(column))
        if clean in {"dam_id", "source_id", "use_category"}:
            continue
        if clean in STATIC_EXACT or clean.startswith(STATIC_PREFIXES):
            values[clean] = safe_numeric(value)

    capacity = safe_numeric(row.get("capacity_mcm", row.get("cap", row.get("max_capacity", np.nan))), default=np.nan)
    area = safe_numeric(row.get("area", row.get("Lake_area", np.nan)), default=np.nan)
    if np.isfinite(capacity) and capacity > 0:
        values["capacity_mcm"] = capacity
        values["log_capacity_mcm"] = float(np.log1p(capacity))
    if np.isfinite(area) and area > 0:
        values["area"] = area
        values["log_area"] = float(np.log1p(area))
    return values


def attach_static(frame: pd.DataFrame, row: pd.Series) -> pd.DataFrame:
    result = frame.copy()
    for column, value in static_covariates(row).items():
        result[column] = value
    return result


def resample_weekly(series: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    return series.reindex(index).interpolate(limit_direction="both")


def resopsus_training_inflow_mean(daily: pd.DataFrame) -> float:
    """Leak-safe inflow mean for ResOpsUS post-2010 covariate experiments."""
    return nonnegative_mean(daily.loc[daily["date"] < CUTOFF_DATE, "inflow_mcm_day"])


def build_resopsus_dataset(max_reservoirs: int | None, context_length: int | None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    bundle = build_resopsus_baseline_bundle()
    metadata = bundle.reservoir_metadata.sort_values("dam_id").reset_index(drop=True)
    if max_reservoirs is not None:
        metadata = metadata.head(max_reservoirs).copy()

    context_frames: list[pd.DataFrame] = []
    future_frames: list[pd.DataFrame] = []
    skipped: list[dict[str, object]] = []
    for row in metadata.itertuples(index=False):
        row_series = pd.Series(row._asdict())
        dam_id = int(row_series["dam_id"])
        capacity = safe_numeric(row_series.get("capacity_mcm"), default=np.nan)
        daily, reason = read_resopsus_timeseries(dam_id)
        if reason is not None or daily is None or not np.isfinite(capacity) or capacity <= 0:
            skipped.append({"dam_id": dam_id, "reason": reason or "missing_capacity"})
            continue

        training_daily = daily[daily["date"] < CUTOFF_DATE].copy()
        training_inflow_mean = resopsus_training_inflow_mean(daily)
        if not np.isfinite(training_inflow_mean):
            skipped.append({"dam_id": dam_id, "reason": "missing_pre2010_inflow"})
            continue

        train = training_daily[training_daily["observed_storage_mcm"].notna()].copy()
        if train.empty:
            skipped.append({"dam_id": dam_id, "reason": "missing_pre2010_storage"})
            continue
        storage = train.set_index("date")["observed_storage_mcm"].resample("W-SUN").mean()
        if storage.dropna().shape[0] < 52:
            skipped.append({"dam_id": dam_id, "reason": "insufficient_pre2010_weekly_storage"})
            continue
        context_index = pd.date_range(storage.dropna().index.min(), storage.dropna().index.max(), freq="W-SUN")
        storage = resample_weekly(storage, context_index)
        if context_length is not None:
            storage = storage.tail(context_length)

        daily_indexed = daily.set_index("date")
        inflow = daily_indexed["inflow_mcm_day"].resample("W-SUN").mean().reindex(storage.index).interpolate(limit_direction="both")
        demand = weekly_demand_climatology(training_daily, fallback=training_inflow_mean)
        env_flow = 0.10 * training_inflow_mean
        context = pd.DataFrame(
            {
                "dam_id": dam_id,
                "timestamp": storage.index,
                "target_storage_pct": (storage.to_numpy(dtype=float) / capacity * 100).clip(0, 100),
                "inflow_mcm_day": inflow.to_numpy(dtype=float),
            }
        )
        context["demand_proxy_mcm_day"] = add_epiweek(context["timestamp"]).map(demand).astype(float)
        context["env_flow_mcm_day"] = env_flow
        context = attach_static(add_calendar(context), row_series)
        context_frames.append(context)

        future_index = pd.date_range(storage.index.max() + pd.offsets.Week(weekday=6), periods=52, freq="W-SUN")
        future_inflow = (
            daily_indexed["inflow_mcm_day"].resample("W-SUN").mean().reindex(future_index).interpolate(limit_direction="both")
        )
        future = pd.DataFrame(
            {
                "dam_id": dam_id,
                "timestamp": future_index,
                "inflow_mcm_day": future_inflow.to_numpy(dtype=float),
            }
        )
        future["demand_proxy_mcm_day"] = add_epiweek(future["timestamp"]).map(demand).astype(float)
        future["env_flow_mcm_day"] = env_flow
        future = attach_static(add_calendar(future), row_series)
        future_frames.append(future)

    if not context_frames:
        raise RuntimeError("No ResOpsUS reservoirs produced Chronos context rows.")
    settings = {
        "scope": "resopsus",
        "frequency": "W-SUN",
        "prediction_length": 52,
        "source": "ResOpsUS",
        "inflow_mean_policy": "pre2010_training_only_for_resopsus",
    }
    return pd.concat(context_frames, ignore_index=True), pd.concat(future_frames, ignore_index=True), pd.DataFrame(skipped), settings


def glolakes_test_metadata(product: str, max_reservoirs: int | None) -> pd.DataFrame:
    params_file = "params_glolakes_no_inf.csv" if product == "sentinel2" else "params_glolakes_no_inf_iceSAT.csv"
    features, labels, ids = prepare_glolakes_rf_data(params_file)
    _, test_features, _, _, _, test_ids = train_test_split(
        features,
        labels,
        ids,
        test_size=0.25,
        random_state=RANDOM_STATE,
    )
    metadata = test_features.reset_index(drop=True).copy()
    metadata.insert(0, "dam_id", test_ids.reset_index(drop=True).astype(int))

    params = pd.read_csv(RF_DIR / params_file)
    params = params.rename(columns={"hydrolakes_id": "dam_id"})
    metadata = metadata.merge(params[["dam_id", "max_capacity"]], on="dam_id", how="left")
    metadata = metadata.rename(columns={"cap": "capacity_mcm"})
    metadata["capacity_mcm"] = metadata["max_capacity"].combine_first(metadata["capacity_mcm"])

    static = load_glolakes_static_features(product, metadata["dam_id"])
    metadata = metadata.merge(
        static[["hydrolakes_id", "latitude", "longitude", "lake_name", "country_name"]],
        left_on="dam_id",
        right_on="hydrolakes_id",
        how="left",
    )
    if max_reservoirs is not None:
        metadata = metadata.head(max_reservoirs).copy()
    return metadata


def pointdata_dates(raw_time: np.ndarray) -> pd.DatetimeIndex:
    base = datetime(1901, 1, 1)
    return pd.DatetimeIndex([base + timedelta(days=int(day)) for day in raw_time])


def sample_pointdata_monthly(metadata: pd.DataFrame) -> pd.DataFrame:
    """Sample extracted POINTDATA inflow/demand at nearest grid cells.

    The extracted daily POINTDATA files currently cover the western/central US
    grid, so many global GloLakes reservoirs will not be mappable. Those are
    simply omitted and recorded through missing covariate values.
    """
    inflow_path = POINTDATA_DIR / "lake_and_reservoir_inflow_dailyTot_output.nc"
    demand_path = POINTDATA_DIR / "sosreduction_demand_dailyTot_output.nc"
    if not inflow_path.exists() or not demand_path.exists():
        return pd.DataFrame(columns=["dam_id", "timestamp", "pointdata_inflow_mcm_day", "pointdata_demand_proxy"])

    from scipy.io import netcdf_file

    rows: list[pd.DataFrame] = []
    with netcdf_file(str(inflow_path), "r", mmap=False) as inflow_handle, netcdf_file(str(demand_path), "r", mmap=False) as demand_handle:
        lat = inflow_handle.variables["lat"].data.copy().astype(float)
        lon = inflow_handle.variables["lon"].data.copy().astype(float)
        dates = pointdata_dates(inflow_handle.variables["time"].data.copy())
        inflow_var = inflow_handle.variables["lake_and_reservoir_inflow"]
        demand_var = demand_handle.variables["soswater_RF_demand"]
        lat_min, lat_max = float(np.nanmin(lat)), float(np.nanmax(lat))
        lon_min, lon_max = float(np.nanmin(lon)), float(np.nanmax(lon))

        for row in metadata.itertuples(index=False):
            dam_id = int(row.dam_id)
            latitude = safe_numeric(getattr(row, "latitude", np.nan), default=np.nan)
            longitude = safe_numeric(getattr(row, "longitude", np.nan), default=np.nan)
            if not (np.isfinite(latitude) and np.isfinite(longitude)):
                continue
            if latitude < lat_min or latitude > lat_max or longitude < lon_min or longitude > lon_max:
                continue
            y = int(np.argmin(np.abs(lat - latitude)))
            x = int(np.argmin(np.abs(lon - longitude)))
            inflow = np.asarray(inflow_var[:, y, x], dtype=float).copy()
            demand = np.asarray(demand_var[:, y, x], dtype=float).copy()
            inflow[~np.isfinite(inflow) | (inflow >= 1e19)] = np.nan
            demand[~np.isfinite(demand) | (demand >= 1e19)] = np.nan
            frame = pd.DataFrame(
                {
                    "dam_id": dam_id,
                    "timestamp": dates,
                    "pointdata_inflow_mcm_day": inflow * 86_400 / 1_000_000,
                    "pointdata_demand_proxy": demand,
                }
            )
            monthly = frame.set_index("timestamp").resample("MS").mean(numeric_only=True).reset_index()
            monthly["dam_id"] = dam_id
            rows.append(monthly)
    if not rows:
        return pd.DataFrame(columns=["dam_id", "timestamp", "pointdata_inflow_mcm_day", "pointdata_demand_proxy"])
    return pd.concat(rows, ignore_index=True)


def merge_optional_pointdata(frame: pd.DataFrame, pointdata: pd.DataFrame) -> pd.DataFrame:
    if pointdata.empty:
        return frame
    result = frame.merge(pointdata, on=["dam_id", "timestamp"], how="left")
    return result


def build_glolakes_dataset(
    product: str,
    max_reservoirs: int | None,
    context_length: int | None,
    include_pointdata: bool,
    end_date: str = "2020-12-31",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    metadata = glolakes_test_metadata(product, max_reservoirs)
    ids = metadata["dam_id"].astype(int).tolist()
    storage = load_glolakes_storage_long(product, ids, start_date="1984-01-01", end_date=end_date)
    pointdata = sample_pointdata_monthly(metadata) if include_pointdata else pd.DataFrame()

    context_frames: list[pd.DataFrame] = []
    future_frames: list[pd.DataFrame] = []
    skipped: list[dict[str, object]] = []
    for row in metadata.itertuples(index=False):
        row_series = pd.Series(row._asdict())
        dam_id = int(row_series["dam_id"])
        capacity = safe_numeric(row_series.get("capacity_mcm"), default=np.nan)
        if not np.isfinite(capacity) or capacity <= 0:
            skipped.append({"dam_id": dam_id, "reason": "missing_capacity"})
            continue

        series = storage[storage["hydrolakes_id"] == dam_id].set_index("date")["storage_mcm"].sort_index()
        if series.dropna().shape[0] < 24:
            skipped.append({"dam_id": dam_id, "reason": "insufficient_glolakes_storage"})
            continue
        monthly_index = pd.date_range(series.dropna().index.min(), series.dropna().index.max(), freq="MS")
        monthly = series.resample("MS").mean().reindex(monthly_index).interpolate(limit_direction="both")
        if context_length is not None:
            monthly = monthly.tail(context_length)
        context = pd.DataFrame(
            {
                "dam_id": dam_id,
                "timestamp": monthly.index,
                "target_storage_pct": (monthly.to_numpy(dtype=float) / capacity * 100).clip(0, 100),
            }
        )
        context = merge_optional_pointdata(context, pointdata)
        context = attach_static(add_calendar(context), row_series)
        context_frames.append(context)

        future_index = pd.date_range(monthly.index.max() + pd.offsets.MonthBegin(1), periods=12, freq="MS")
        future = pd.DataFrame({"dam_id": dam_id, "timestamp": future_index})
        future = merge_optional_pointdata(future, pointdata)
        future = attach_static(add_calendar(future), row_series)
        future_frames.append(future)

    if not context_frames:
        raise RuntimeError("No GloLakes reservoirs produced Chronos context rows.")
    settings = {
        "scope": "glolakes",
        "product": product,
        "frequency": "MS",
        "prediction_length": 12,
        "source": GLOLAKES_DOI,
        "context_end_date": end_date,
        "pointdata_covariates": bool(include_pointdata),
        "pointdata_mapped_reservoirs": int(pointdata["dam_id"].nunique()) if not pointdata.empty else 0,
    }
    return pd.concat(context_frames, ignore_index=True), pd.concat(future_frames, ignore_index=True), pd.DataFrame(skipped), settings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=["resopsus", "glolakes"], required=True)
    parser.add_argument("--product", choices=["sentinel2", "icesat2"], default="sentinel2")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--max-reservoirs", type=int, default=None)
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--include-pointdata", action="store_true", help="For GloLakes, add sampled POINTDATA inflow/demand covariates where reservoirs map onto the extracted grid.")
    parser.add_argument("--glolakes-end-date", default="2020-12-31", help="For GloLakes, last storage date allowed in the Chronos context.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_id = args.run_id or f"{args.scope}_{args.product}"
    output_dir = OUTPUT_ROOT / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.scope == "resopsus":
        context, future, skipped, settings = build_resopsus_dataset(args.max_reservoirs, args.context_length)
    else:
        context, future, skipped, settings = build_glolakes_dataset(
            args.product,
            args.max_reservoirs,
            args.context_length,
            args.include_pointdata,
            args.glolakes_end_date,
        )

    context.to_csv(output_dir / "chronos2_context_covariates.csv.gz", index=False)
    future.to_csv(output_dir / "chronos2_future_covariates.csv.gz", index=False)
    skipped.to_csv(output_dir / "chronos2_covariate_skipped.csv", index=False)

    manifest = {
        **settings,
        "context_rows": int(len(context)),
        "future_rows": int(len(future)),
        "reservoirs": int(context["dam_id"].nunique()),
        "skipped_reservoirs": int(len(skipped)),
        "context_file": "chronos2_context_covariates.csv.gz",
        "future_file": "chronos2_future_covariates.csv.gz",
        "target_column": "target_storage_pct",
        "leakage_policy": "future covariates never include target_storage_pct or observed release",
    }
    (output_dir / "chronos2_covariate_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Chronos covariates written to: {output_dir}")
    print(f"Reservoirs: {manifest['reservoirs']}; context rows: {manifest['context_rows']}; skipped: {manifest['skipped_reservoirs']}")


if __name__ == "__main__":
    main()
