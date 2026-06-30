"""Run the ResOpsUS observed-outflow validation benchmark."""

from __future__ import annotations

import argparse
import gzip
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from .bounds import bounds_for_model, build_weekly_bounds
from .catalog import build_candidate_catalog
from .metrics import build_model_summary, build_paired_deltas, compute_metric_row
from .observations import read_resopsus_observations, validation_context
from .paths import DEFAULT_CUTOFF_DATE, OUTPUT_ROOT, RANDOM_STATE
from .simulation import SIMULATION_MODES, simulate_reservoir


DEFAULT_MODEL_ORDER = ["observed_starfit", "glolakes_sentinel2_starfit", "generic_10_75"]


def _select_catalog(
    catalog: pd.DataFrame,
    cohort: str,
    max_reservoirs: int | None,
    dam_ids: list[int] | None,
) -> pd.DataFrame:
    if cohort == "strong_resopsus_all":
        selected = catalog[catalog["cohort_strong_resopsus_all"]].copy()
    elif cohort == "glolakes_sentinel2_overlap":
        selected = catalog[catalog["cohort_glolakes_sentinel2_overlap"]].copy()
    elif cohort == "verified_stored_glolakes_overlap":
        selected = catalog[catalog["cohort_verified_stored_glolakes_overlap"]].copy()
    elif cohort == "all":
        selected = catalog.copy()
    else:
        raise ValueError(f"Unknown cohort: {cohort}")
    if dam_ids:
        keep = {int(value) for value in dam_ids}
        selected = selected[selected["DAM_ID"].astype(int).isin(keep)].copy()
    selected = selected.sort_values(["selection_score", "DAM_ID"], ascending=[False, True])
    if max_reservoirs is not None:
        selected = selected.head(max_reservoirs).copy()
    return selected.reset_index(drop=True)


def _write_daily_observations(path: Path, observations_by_dam: dict[int, pd.DataFrame]) -> None:
    write_header = True
    with gzip.open(path, "wt", newline="") as handle:
        for frame in observations_by_dam.values():
            frame.to_csv(handle, index=False, header=write_header)
            write_header = False


def _model_order(bounds: pd.DataFrame, requested: str | None) -> list[str]:
    if requested:
        return [item.strip() for item in requested.split(",") if item.strip()]
    available = set(bounds["model_name"].dropna().unique())
    ordered = [name for name in DEFAULT_MODEL_ORDER if name in available]
    ordered.extend(name for name in sorted(available) if name not in DEFAULT_MODEL_ORDER)
    return ordered


def run_benchmark(
    *,
    run_id: str | None = None,
    output_dir: Path | None = None,
    cohort: str = "strong_resopsus_all",
    max_reservoirs: int | None = None,
    dam_ids: list[int] | None = None,
    extra_bounds_csv: list[str] | None = None,
    include_glolakes_sentinel2_starfit: bool = False,
    model_order: str | None = None,
    cutoff_date: str = DEFAULT_CUTOFF_DATE,
    min_post2010_days: int = 3650,
    min_training_days: int = 365,
    no_daily_output: bool = False,
) -> Path:
    """Execute the v1 benchmark and return its output directory."""
    run_id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    output = output_dir or (OUTPUT_ROOT / run_id)
    output.mkdir(parents=True, exist_ok=True)

    catalog_all = build_candidate_catalog(min_post2010_days=min_post2010_days, cutoff_date=cutoff_date)
    selected = _select_catalog(catalog_all, cohort=cohort, max_reservoirs=max_reservoirs, dam_ids=dam_ids)
    selected.to_csv(output / "candidate_reservoirs.csv", index=False)

    bounds = build_weekly_bounds(
        selected,
        extra_bounds_csv=extra_bounds_csv or [],
        include_glolakes_sentinel2_starfit=include_glolakes_sentinel2_starfit,
    )
    bounds.to_csv(output / "weekly_bounds.csv", index=False)
    models = _model_order(bounds, model_order)

    observations_by_dam: dict[int, pd.DataFrame] = {}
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
            except Exception as exc:
                skipped_rows.append({"dam_id": dam_id, "model_name": "", "simulation_mode": "", "reason": str(exc)})
                continue
            observations_by_dam[dam_id] = observations
            context, reason = validation_context(
                observations,
                cutoff_date=cutoff_date,
                min_training_days=min_training_days,
                min_validation_days=min_post2010_days,
            )
            if reason is not None or context is None:
                skipped_rows.append({"dam_id": dam_id, "model_name": "", "simulation_mode": "", "reason": reason})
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
            capacity_m3 = float(row.capacity_m3)
            use_code = int(row.use_code)
            use_category = str(row.use_category)
            for model_name in models:
                weekly_bounds = bounds_for_model(bounds, dam_id, model_name)
                if len(weekly_bounds) != 52:
                    skipped_rows.append(
                        {
                            "dam_id": dam_id,
                            "model_name": model_name,
                            "simulation_mode": "",
                            "reason": f"missing_52_week_bounds:{len(weekly_bounds)}",
                        }
                    )
                    continue
                for mode in SIMULATION_MODES:
                    try:
                        sim = simulate_reservoir(
                            context.validation,
                            weekly_bounds,
                            context,
                            dam_id=dam_id,
                            capacity_m3=capacity_m3,
                            use_code=use_code,
                            model_name=model_name,
                            mode=mode,
                        )
                    except Exception as exc:
                        skipped_rows.append(
                            {
                                "dam_id": dam_id,
                                "model_name": model_name,
                                "simulation_mode": mode,
                                "reason": str(exc),
                            }
                        )
                        continue
                    metrics_rows.append(
                        compute_metric_row(
                            sim,
                            cohort=cohort,
                            split_name="post2010",
                            training_days=context.training_days,
                            validation_days=context.validation_days,
                            average_outflow_m3_day=context.average_outflow_m3_day,
                            average_inflow_m3_day=context.average_inflow_m3_day,
                            use_category=use_category,
                        )
                    )
                    if daily_handle is not None:
                        sim.to_csv(daily_handle, index=False, header=write_header)
                        write_header = False
    finally:
        if daily_handle is not None:
            daily_handle.close()

    _write_daily_observations(output / "daily_observations.csv.gz", observations_by_dam)
    metrics = pd.DataFrame(metrics_rows)
    skipped = pd.DataFrame(skipped_rows, columns=["dam_id", "model_name", "simulation_mode", "reason"])
    contexts = pd.DataFrame(context_rows)
    summary = build_model_summary(metrics)
    paired = build_paired_deltas(metrics)
    metrics.to_csv(output / "reservoir_metrics.csv", index=False)
    summary.to_csv(output / "model_summary.csv", index=False)
    paired.to_csv(output / "paired_model_deltas.csv", index=False)
    skipped.to_csv(output / "skipped_reservoirs.csv", index=False)
    contexts.to_csv(output / "validation_context_summary.csv", index=False)
    manifest = {
        "run_id": run_id,
        "cohort": cohort,
        "random_state": RANDOM_STATE,
        "cutoff_date": cutoff_date,
        "min_post2010_days": min_post2010_days,
        "min_training_days": min_training_days,
        "max_reservoirs": max_reservoirs,
        "dam_ids": dam_ids or [],
        "extra_bounds_csv": extra_bounds_csv or [],
        "include_glolakes_sentinel2_starfit": include_glolakes_sentinel2_starfit,
        "model_order": models,
        "selected_reservoirs": int(selected["DAM_ID"].nunique()),
        "metric_rows": int(len(metrics)),
        "skipped_rows": int(len(skipped)),
        "daily_simulations_written": not no_daily_output,
    }
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return output


def _parse_dam_ids(value: str | None) -> list[int] | None:
    if not value:
        return None
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--cohort",
        default="strong_resopsus_all",
        choices=["strong_resopsus_all", "glolakes_sentinel2_overlap", "verified_stored_glolakes_overlap", "all"],
    )
    parser.add_argument("--max-reservoirs", type=int, default=None)
    parser.add_argument("--dam-ids", default=None, help="Comma-separated ResOpsUS DAM_ID list.")
    parser.add_argument("--extra-bounds-csv", action="append", default=[])
    parser.add_argument(
        "--include-glolakes-sentinel2-starfit",
        action="store_true",
        help="Include STARFIT bounds fitted from the local GloLakes/Sentinel-2 storage parameter export.",
    )
    parser.add_argument("--model-order", default=None, help="Comma-separated model names to run.")
    parser.add_argument("--cutoff-date", default=DEFAULT_CUTOFF_DATE)
    parser.add_argument("--min-post2010-days", type=int, default=3650)
    parser.add_argument("--min-training-days", type=int, default=365)
    parser.add_argument("--no-daily-output", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = run_benchmark(
        run_id=args.run_id,
        output_dir=args.output_dir,
        cohort=args.cohort,
        max_reservoirs=args.max_reservoirs,
        dam_ids=_parse_dam_ids(args.dam_ids),
        extra_bounds_csv=args.extra_bounds_csv,
        include_glolakes_sentinel2_starfit=args.include_glolakes_sentinel2_starfit,
        model_order=args.model_order,
        cutoff_date=args.cutoff_date,
        min_post2010_days=args.min_post2010_days,
        min_training_days=args.min_training_days,
        no_daily_output=args.no_daily_output,
    )
    print(f"ResOpsUS outflow validation outputs written to: {output}")


if __name__ == "__main__":
    main()
