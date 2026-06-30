"""Compare current Turner and Daan point models on observed STARFIT bounds."""

from __future__ import annotations

import argparse
import gzip
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from .bounds import bounds_for_model, load_observed_starfit_bounds
from .catalog import build_candidate_catalog
from .daan_starfit import simulate_reservoir_daan
from .metrics import build_model_summary, build_paired_deltas, compute_metric_row
from .observations import read_resopsus_observations, validation_context
from .paths import DEFAULT_CUTOFF_DATE, OUTPUT_ROOT, RANDOM_STATE
from .simulation import SIMULATION_MODES, simulate_reservoir


DEFAULT_DAM_IDS = [610, 144, 597, 541, 542, 148]
DAM_TYPE_METRICS = {
    "release_nrmse": False,
    "release_transformed_nrmse": False,
    "release_kge": True,
    "storage_fraction_rmse": False,
    "within_bound_fraction": True,
}


def _parse_dam_ids(value: str | None) -> list[int] | None:
    if not value:
        return None
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def _select_catalog(
    catalog: pd.DataFrame,
    max_reservoirs: int | None,
    dam_ids: list[int] | None,
) -> pd.DataFrame:
    if dam_ids:
        keep = {int(value) for value in dam_ids}
        selected = catalog[catalog["DAM_ID"].astype(int).isin(keep)].copy()
        order = {value: idx for idx, value in enumerate(dam_ids)}
        selected["_requested_order"] = selected["DAM_ID"].astype(int).map(order)
        return selected.sort_values("_requested_order").drop(columns=["_requested_order"]).reset_index(drop=True)

    selected = catalog[catalog["cohort_strong_resopsus_all"]].copy()
    selected = selected.sort_values(["selection_score", "DAM_ID"], ascending=[False, True])
    if max_reservoirs is not None:
        selected = selected.head(max_reservoirs).copy()
    return selected.reset_index(drop=True)


def _append_daily(handle, sim: pd.DataFrame, point_model_name: str, write_header: bool) -> bool:
    frame = sim.copy()
    frame.insert(3, "point_model_name", point_model_name)
    frame.to_csv(handle, index=False, header=write_header)
    return False


def _truthy_numeric(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").fillna(0.0)
    return values > 0


def _grouped_metrics_frame(metrics: pd.DataFrame, selected: pd.DataFrame) -> pd.DataFrame:
    catalog_cols = [
        "DAM_ID",
        "DAM_NAME",
        "use_Flood Control",
        "use_Hydroelectricity",
        "use_Irrigation",
        "use_Water Supply",
    ]
    return metrics.merge(
        selected[catalog_cols],
        left_on="dam_id",
        right_on="DAM_ID",
        how="left",
        suffixes=("", "_catalog"),
    )


def _dam_type_masks(frame: pd.DataFrame) -> list[tuple[str, pd.Series]]:
    return [
        ("all_scored", frame["dam_id"].notna()),
        ("model_hydropower_like", frame["use_category"].eq("hydropower_like")),
        ("model_irrigation_like", frame["use_category"].eq("irrigation_like")),
        ("declared_hydropower", _truthy_numeric(frame["use_Hydroelectricity"])),
        ("declared_irrigation", _truthy_numeric(frame["use_Irrigation"])),
        ("declared_flood_control", _truthy_numeric(frame["use_Flood Control"])),
    ]


def build_dam_type_summaries(
    metrics: pd.DataFrame,
    selected: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build overlapping dam-type summaries for plotting and diagnosis."""
    if metrics.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    frame = _grouped_metrics_frame(metrics, selected)
    summary_rows: list[dict[str, object]] = []
    for group_name, mask in _dam_type_masks(frame):
        subset = frame.loc[mask].copy()
        for (mode, model_name), group in subset.groupby(["simulation_mode", "point_model_name"]):
            summary_rows.append(
                {
                    "dam_type_group": group_name,
                    "simulation_mode": mode,
                    "point_model_name": model_name,
                    "reservoirs": int(group["dam_id"].nunique()),
                    "median_release_nrmse": group["release_nrmse"].median(),
                    "median_release_transformed_nrmse": group["release_transformed_nrmse"].median(),
                    "median_release_kge": group["release_kge"].median(),
                    "median_storage_fraction_rmse": group["storage_fraction_rmse"].median(),
                    "median_within_bound_fraction": group["within_bound_fraction"].median(),
                }
            )

    paired_rows: list[dict[str, object]] = []
    for group_name, mask in _dam_type_masks(frame):
        dam_ids = set(frame.loc[mask, "dam_id"].dropna().astype(int))
        subset = frame[frame["dam_id"].astype(int).isin(dam_ids)].copy()
        for mode, mode_frame in subset.groupby("simulation_mode"):
            for metric_name, higher_is_better in DAM_TYPE_METRICS.items():
                pivot = mode_frame.pivot_table(
                    index="dam_id",
                    columns="point_model_name",
                    values=metric_name,
                    aggfunc="first",
                )
                required = {"turner_pointdata_current", "daan_starfit_refactor"}
                if required - set(pivot.columns):
                    continue
                paired = pivot[["turner_pointdata_current", "daan_starfit_refactor"]].dropna()
                if paired.empty:
                    continue
                delta = paired["daan_starfit_refactor"] - paired["turner_pointdata_current"]
                if higher_is_better:
                    wins = int((delta > 0).sum())
                    losses = int((delta < 0).sum())
                else:
                    wins = int((delta < 0).sum())
                    losses = int((delta > 0).sum())
                paired_rows.append(
                    {
                        "dam_type_group": group_name,
                        "simulation_mode": mode,
                        "metric": metric_name,
                        "paired_reservoirs": int(len(paired)),
                        "median_delta_daan_minus_turner": delta.median(),
                        "mean_delta_daan_minus_turner": delta.mean(),
                        "daan_wins": wins,
                        "daan_losses": losses,
                        "higher_is_better": higher_is_better,
                    }
                )

    dam_rows: list[dict[str, object]] = []
    selected_indexed = selected.set_index(selected["DAM_ID"].astype(int), drop=False)
    for mode, mode_frame in frame.groupby("simulation_mode"):
        pivot = mode_frame.pivot_table(
            index="dam_id",
            columns="point_model_name",
            values=list(DAM_TYPE_METRICS.keys()),
            aggfunc="first",
        )
        for dam_id in pivot.index:
            dam_id_int = int(dam_id)
            if dam_id_int not in selected_indexed.index:
                continue
            selected_row = selected_indexed.loc[dam_id_int]
            record: dict[str, object] = {
                "dam_id": dam_id_int,
                "simulation_mode": mode,
                "dam_name": selected_row.get("DAM_NAME", ""),
                "use_category": selected_row.get("use_category", ""),
                "declared_flood_control": int(float(selected_row.get("use_Flood Control", 0) or 0) > 0),
                "declared_hydropower": int(float(selected_row.get("use_Hydroelectricity", 0) or 0) > 0),
                "declared_irrigation": int(float(selected_row.get("use_Irrigation", 0) or 0) > 0),
            }
            for metric_name in DAM_TYPE_METRICS:
                for model_name in ["turner_pointdata_current", "daan_starfit_refactor"]:
                    column = (metric_name, model_name)
                    record[f"{model_name}_{metric_name}"] = (
                        pivot.loc[dam_id, column] if column in pivot.columns else pd.NA
                    )
            if pd.notna(record["daan_starfit_refactor_release_nrmse"]) and pd.notna(
                record["turner_pointdata_current_release_nrmse"]
            ):
                record["delta_release_nrmse_daan_minus_turner"] = (
                    record["daan_starfit_refactor_release_nrmse"]
                    - record["turner_pointdata_current_release_nrmse"]
                )
                record["delta_release_kge_daan_minus_turner"] = (
                    record["daan_starfit_refactor_release_kge"]
                    - record["turner_pointdata_current_release_kge"]
                )
            else:
                record["delta_release_nrmse_daan_minus_turner"] = pd.NA
                record["delta_release_kge_daan_minus_turner"] = pd.NA
            dam_rows.append(record)

    summary = pd.DataFrame(summary_rows).sort_values(
        ["dam_type_group", "simulation_mode", "point_model_name"]
    )
    paired = pd.DataFrame(paired_rows).sort_values(["dam_type_group", "simulation_mode", "metric"])
    dam_level = pd.DataFrame(dam_rows).sort_values(["simulation_mode", "dam_id"])
    return summary, paired, dam_level


def run_comparison(
    *,
    run_id: str | None = None,
    output_dir: Path | None = None,
    dam_ids: list[int] | None = None,
    max_reservoirs: int | None = None,
    cutoff_date: str = DEFAULT_CUTOFF_DATE,
    min_training_days: int = 365,
    min_validation_days: int = 365,
    no_daily_output: bool = False,
) -> Path:
    """Run observed-STARFIT point-model comparison and return output directory."""
    run_id = run_id or datetime.now().strftime("point_model_compare_%Y%m%d_%H%M%S")
    output = output_dir or (OUTPUT_ROOT / "point_model_comparison" / run_id)
    output.mkdir(parents=True, exist_ok=True)

    requested_dam_ids = dam_ids
    if requested_dam_ids is None and max_reservoirs is None:
        requested_dam_ids = DEFAULT_DAM_IDS
    catalog_all = build_candidate_catalog(min_post2010_days=0, cutoff_date=cutoff_date)
    selected = _select_catalog(catalog_all, max_reservoirs=max_reservoirs, dam_ids=requested_dam_ids)
    selected.to_csv(output / "candidate_reservoirs.csv", index=False)

    bounds = load_observed_starfit_bounds(selected["DAM_ID"].astype(int))
    bounds.to_csv(output / "observed_starfit_weekly_bounds.csv", index=False)

    metrics_rows: list[dict[str, object]] = []
    skipped_rows: list[dict[str, object]] = []
    context_rows: list[dict[str, object]] = []
    daily_path = output / "daily_simulations.csv.gz"
    write_header = True
    daily_handle = gzip.open(daily_path, "wt", newline="") if not no_daily_output else None

    try:
        for row in selected.itertuples(index=False):
            dam_id = int(row.DAM_ID)
            try:
                observations = read_resopsus_observations(dam_id)
                context, reason = validation_context(
                    observations,
                    cutoff_date=cutoff_date,
                    min_training_days=min_training_days,
                    min_validation_days=min_validation_days,
                )
            except Exception as exc:
                skipped_rows.append(
                    {
                        "dam_id": dam_id,
                        "dam_name": getattr(row, "DAM_NAME", ""),
                        "point_model_name": "",
                        "simulation_mode": "",
                        "reason": str(exc),
                    }
                )
                continue
            if reason is not None or context is None:
                skipped_rows.append(
                    {
                        "dam_id": dam_id,
                        "dam_name": getattr(row, "DAM_NAME", ""),
                        "point_model_name": "",
                        "simulation_mode": "",
                        "reason": reason,
                    }
                )
                continue

            weekly_bounds = bounds_for_model(bounds, dam_id, "observed_starfit")
            if len(weekly_bounds) != 52:
                skipped_rows.append(
                    {
                        "dam_id": dam_id,
                        "dam_name": getattr(row, "DAM_NAME", ""),
                        "point_model_name": "",
                        "simulation_mode": "",
                        "reason": f"missing_observed_starfit_bounds:{len(weekly_bounds)}",
                    }
                )
                continue

            capacity_m3 = float(row.capacity_m3)
            use_category = str(row.use_category)
            context_rows.append(
                {
                    "dam_id": dam_id,
                    "dam_name": getattr(row, "DAM_NAME", ""),
                    "use_category": use_category,
                    "capacity_m3": capacity_m3,
                    "training_days": context.training_days,
                    "validation_days": context.validation_days,
                    "average_outflow_m3_day": context.average_outflow_m3_day,
                    "average_inflow_m3_day": context.average_inflow_m3_day,
                    "cutoff_date": context.cutoff_date.date().isoformat(),
                }
            )

            for mode in SIMULATION_MODES:
                model_calls = [
                    (
                        "turner_pointdata_current",
                        lambda: simulate_reservoir(
                            context.validation,
                            weekly_bounds,
                            context,
                            dam_id=dam_id,
                            capacity_m3=capacity_m3,
                            use_code=int(row.use_code),
                            model_name="turner_pointdata_current",
                            mode=mode,
                        ),
                    ),
                    (
                        "daan_starfit_refactor",
                        lambda: simulate_reservoir_daan(
                            context.validation,
                            weekly_bounds,
                            context,
                            dam_id=dam_id,
                            capacity_m3=capacity_m3,
                            use_category=use_category,
                            model_name="daan_starfit_refactor",
                            mode=mode,
                        ),
                    ),
                ]
                for point_model_name, model_call in model_calls:
                    try:
                        sim = model_call()
                    except Exception as exc:
                        skipped_rows.append(
                            {
                                "dam_id": dam_id,
                                "dam_name": getattr(row, "DAM_NAME", ""),
                                "point_model_name": point_model_name,
                                "simulation_mode": mode,
                                "reason": str(exc),
                            }
                        )
                        continue
                    metric = compute_metric_row(
                        sim,
                        cohort="observed_starfit_point_model_comparison",
                        split_name="post_cutoff",
                        training_days=context.training_days,
                        validation_days=context.validation_days,
                        average_outflow_m3_day=context.average_outflow_m3_day,
                        average_inflow_m3_day=context.average_inflow_m3_day,
                        use_category=use_category,
                    )
                    metric["bound_model_name"] = "observed_starfit"
                    metric["point_model_name"] = point_model_name
                    metric["dam_name"] = getattr(row, "DAM_NAME", "")
                    metrics_rows.append(metric)
                    if daily_handle is not None:
                        write_header = _append_daily(daily_handle, sim, point_model_name, write_header)
    finally:
        if daily_handle is not None:
            daily_handle.close()

    metrics = pd.DataFrame(metrics_rows)
    skipped = pd.DataFrame(
        skipped_rows,
        columns=["dam_id", "dam_name", "point_model_name", "simulation_mode", "reason"],
    )
    contexts = pd.DataFrame(context_rows)
    summary = build_model_summary(metrics)
    paired = build_paired_deltas(metrics, baselines=("turner_pointdata_current",))
    dam_type_summary, dam_type_paired, dam_level = build_dam_type_summaries(metrics, selected)

    metrics.to_csv(output / "point_model_metrics.csv", index=False)
    summary.to_csv(output / "point_model_summary.csv", index=False)
    paired.to_csv(output / "paired_deltas_vs_turner.csv", index=False)
    dam_type_summary.to_csv(output / "dam_type_model_summary.csv", index=False)
    dam_type_paired.to_csv(output / "dam_type_paired_deltas.csv", index=False)
    dam_level.to_csv(output / "dam_level_point_model_metrics.csv", index=False)
    skipped.to_csv(output / "skipped_reservoirs.csv", index=False)
    contexts.to_csv(output / "validation_context_summary.csv", index=False)
    manifest = {
        "run_id": run_id,
        "purpose": "Compare point model variants with observed STARFIT bounds only.",
        "random_state": RANDOM_STATE,
        "cutoff_date": cutoff_date,
        "min_training_days": min_training_days,
        "min_validation_days": min_validation_days,
        "requested_dam_ids": requested_dam_ids or [],
        "max_reservoirs": max_reservoirs,
        "selected_reservoirs": int(selected["DAM_ID"].nunique()),
        "scored_reservoirs": int(metrics["dam_id"].nunique()) if not metrics.empty else 0,
        "scored_reservoirs_by_point_model": (
            metrics.groupby("point_model_name")["dam_id"].nunique().astype(int).to_dict()
            if not metrics.empty
            else {}
        ),
        "metric_rows": int(len(metrics)),
        "skipped_rows": int(len(skipped)),
        "bound_model": "observed_starfit",
        "point_models": ["turner_pointdata_current", "daan_starfit_refactor"],
        "daily_simulations_written": not no_daily_output,
    }
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--dam-ids",
        default=None,
        help=(
            "Comma-separated ResOpsUS DAM_ID list. Defaults to Hoover plus five "
            "scorable comparison dams."
        ),
    )
    parser.add_argument("--max-reservoirs", type=int, default=None)
    parser.add_argument("--cutoff-date", default=DEFAULT_CUTOFF_DATE)
    parser.add_argument("--min-training-days", type=int, default=365)
    parser.add_argument("--min-validation-days", type=int, default=365)
    parser.add_argument("--no-daily-output", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = run_comparison(
        run_id=args.run_id,
        output_dir=args.output_dir,
        dam_ids=_parse_dam_ids(args.dam_ids),
        max_reservoirs=args.max_reservoirs,
        cutoff_date=args.cutoff_date,
        min_training_days=args.min_training_days,
        min_validation_days=args.min_validation_days,
        no_daily_output=args.no_daily_output,
    )
    print(f"Point-model comparison written to: {output}")


if __name__ == "__main__":
    main()
