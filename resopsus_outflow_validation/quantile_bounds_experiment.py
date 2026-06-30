"""Small historical-quantile bound experiment for ResOpsUS.

This is intentionally a lightweight thesis exploration, not a replacement for
the main validation pipeline. It asks whether simple seasonal storage quantile
bounds can produce better end-to-end pointmodel release scores than STARFIT,
RF, Chronos, or fixed generic bounds.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from validation_layer import metric_summary

from .catalog import build_candidate_catalog
from .bounds import bounds_for_model, build_weekly_bounds
from .metrics import build_model_summary, compute_metric_row
from .observations import read_resopsus_observations, validation_context
from .paths import DEFAULT_CUTOFF_DATE, OUTPUT_ROOT, PROJECT_DIR
from .runner import _select_catalog
from .simulation import SIMULATION_MODES, simulate_reservoir


RF_HELDOUT_BOUNDS = (
    PROJECT_DIR
    / "validation_outputs"
    / "thesis_dossier_inputs"
    / "resopsus_58"
    / "rf_resopsus_cohort_heldout_weekly_bounds.csv"
)
CHRONOS_BOUNDS = (
    PROJECT_DIR
    / "validation_outputs"
    / "thesis_dossier_inputs"
    / "resopsus_58"
    / "chronos_resops_pre2010_weekly_bounds.csv"
)

DEFAULT_PAIRS = [
    (5, 70),
    (5, 75),
    (5, 80),
    (5, 85),
    (5, 90),
    (5, 95),
    (10, 70),
    (10, 75),
    (10, 80),
    (10, 85),
    (10, 90),
    (10, 95),
    (15, 70),
    (15, 75),
    (15, 80),
    (15, 85),
    (15, 90),
    (15, 95),
    (20, 70),
    (20, 75),
    (20, 80),
    (20, 85),
    (20, 90),
    (20, 95),
    (25, 70),
    (25, 75),
    (25, 80),
    (25, 85),
    (25, 90),
    (25, 95),
    (30, 70),
    (30, 75),
    (30, 80),
    (30, 85),
    (30, 90),
    (30, 95),
]

BASELINE_MODELS = [
    "observed_starfit",
    "rf_resopsus_cohort_heldout",
    "chronos_resops_calendar",
    "chronos_resops_storage_only",
    "chronos_resops_no_future_inflow",
    "generic_10_75",
]

INK = "#111827"
MUTED = "#475467"
GRID = "#D0D5DD"
PALE = "#F2F4F7"
GREEN = "#087F5B"
RED = "#C83C37"
BLUE = "#2563EB"
GRAY = "#98A2B3"
AMBER = "#B54708"

FONT_REGULAR = Path("C:/Windows/Fonts/segoeui.ttf")
FONT_SEMIBOLD = Path("C:/Windows/Fonts/seguisb.ttf")
FONT_BOLD = Path("C:/Windows/Fonts/segoeuib.ttf")


def _font(path: Path, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return ImageFont.truetype(str(path), size=size) if path.exists() else ImageFont.load_default()


R20 = _font(FONT_REGULAR, 20)
R23 = _font(FONT_REGULAR, 23)
R25 = _font(FONT_REGULAR, 25)
SB22 = _font(FONT_SEMIBOLD, 22)
SB25 = _font(FONT_SEMIBOLD, 25)
B38 = _font(FONT_BOLD, 38)


def _rgb(color: str) -> tuple[int, int, int]:
    value = color.removeprefix("#")
    return tuple(int(value[position : position + 2], 16) for position in (0, 2, 4))


def _text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], value: str, font, color: str = INK) -> None:
    draw.text(xy, value, font=font, fill=_rgb(color))


def _parse_pairs(value: str | None) -> list[tuple[int, int]]:
    if not value:
        return DEFAULT_PAIRS
    pairs: list[tuple[int, int]] = []
    for item in value.split(","):
        low, high = item.strip().split("/")
        pairs.append((int(low), int(high)))
    return pairs


def _model_name(low: int, high: int) -> str:
    return f"hist_q{low:02d}_{high:02d}"


def select_reservoirs(
    *,
    cohort: str,
    max_reservoirs: int,
    cutoff_date: str,
    min_post2010_days: int,
    min_training_days: int,
) -> pd.DataFrame:
    catalog = build_candidate_catalog(min_post2010_days=min_post2010_days, cutoff_date=cutoff_date)
    selected = _select_catalog(catalog, cohort=cohort, max_reservoirs=max_reservoirs, dam_ids=None)
    usable_ids: list[int] = []
    for dam_id in selected["DAM_ID"].astype(int):
        observations = read_resopsus_observations(dam_id)
        context, reason = validation_context(
            observations,
            cutoff_date=cutoff_date,
            min_training_days=min_training_days,
            min_validation_days=min_post2010_days,
        )
        if context is not None and reason is None:
            usable_ids.append(int(dam_id))
        if len(usable_ids) == max_reservoirs:
            break
    return selected[selected["DAM_ID"].astype(int).isin(usable_ids)].copy().reset_index(drop=True)


def historical_quantile_bounds(
    selected: pd.DataFrame,
    *,
    pairs: list[tuple[int, int]],
    cutoff_date: str,
    min_training_days: int,
    min_post2010_days: int,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    capacity_by_dam = selected.set_index(selected["DAM_ID"].astype(int))["capacity_m3"].astype(float).to_dict()
    for dam_id in selected["DAM_ID"].astype(int):
        observations = read_resopsus_observations(int(dam_id))
        context, reason = validation_context(
            observations,
            cutoff_date=cutoff_date,
            min_training_days=min_training_days,
            min_validation_days=min_post2010_days,
        )
        if context is None:
            raise RuntimeError(f"Cannot build training context for dam {dam_id}: {reason}")
        training = context.training.copy()
        capacity = capacity_by_dam[int(dam_id)]
        training["storage_pct"] = 100.0 * training["storage_m3"] / capacity
        training["storage_pct"] = training["storage_pct"].clip(lower=0.0)
        for low, high in pairs:
            if not (0 <= low < high <= 100):
                raise ValueError(f"Invalid quantile pair: {low}/{high}")
            by_week = training.groupby("epiweek")["storage_pct"]
            low_by_week = by_week.quantile(low / 100.0)
            high_by_week = by_week.quantile(high / 100.0)
            low_fallback = float(training["storage_pct"].quantile(low / 100.0))
            high_fallback = float(training["storage_pct"].quantile(high / 100.0))
            for epiweek in range(1, 53):
                conservation = float(low_by_week.get(epiweek, low_fallback))
                flood = float(high_by_week.get(epiweek, high_fallback))
                if not np.isfinite(conservation):
                    conservation = low_fallback
                if not np.isfinite(flood):
                    flood = high_fallback
                if conservation > flood:
                    conservation, flood = flood, conservation
                rows.append(
                    {
                        "model_name": _model_name(low, high),
                        "dam_id": int(dam_id),
                        "epiweek": epiweek,
                        "flood_pct": float(np.clip(flood, 0.0, None)),
                        "conservation_pct": float(np.clip(conservation, 0.0, None)),
                        "bound_source": f"pre_{cutoff_date}_storage_quantile_{low}_{high}",
                    }
                )
    return pd.DataFrame(rows)


def split_metric_rows(daily: pd.DataFrame, *, split_date: str = "2017-01-01") -> pd.DataFrame:
    daily = daily.copy()
    daily["date"] = pd.to_datetime(daily["date"], errors="coerce")
    rows: list[dict[str, object]] = []
    splits = {
        "calibration_2010_2016": daily[daily["date"] < pd.Timestamp(split_date)],
        "test_2017_onward": daily[daily["date"] >= pd.Timestamp(split_date)],
    }
    for split_name, frame in splits.items():
        for keys, group in frame.groupby(["dam_id", "model_name", "simulation_mode"], dropna=False):
            dam_id, model_name, mode = keys
            if len(group) < 30:
                continue
            release = metric_summary(group["observed_release_m3_day"], group["simulated_release_m3_day"])
            storage_fraction = metric_summary(
                group["observed_storage_fraction"],
                group["simulated_storage_fraction"],
            )
            rows.append(
                {
                    "split_name": split_name,
                    "dam_id": int(dam_id),
                    "model_name": model_name,
                    "simulation_mode": mode,
                    "days": int(len(group)),
                    "release_nrmse": release["nrmse"],
                    "release_kge": release["kge"],
                    "storage_fraction_rmse": storage_fraction["rmse"],
                    "storage_fraction_kge": storage_fraction["kge"],
                    "max_abs_mass_balance_residual_m3": float(group["mass_balance_residual_m3"].abs().max()),
                    "negative_simulated_storage_days": int(group["negative_simulated_storage"].sum()),
                    "negative_simulated_release_days": int(group["negative_simulated_release"].sum()),
                }
            )
    return pd.DataFrame(rows)


def split_metric_rows_from_sim(sim: pd.DataFrame, *, split_date: str = "2017-01-01") -> list[dict[str, object]]:
    """Compute calibration/test metrics for one simulated dam-model-mode frame."""
    sim = sim.copy()
    sim["date"] = pd.to_datetime(sim["date"], errors="coerce")
    rows: list[dict[str, object]] = []
    splits = {
        "calibration_2010_2016": sim[sim["date"] < pd.Timestamp(split_date)],
        "test_2017_onward": sim[sim["date"] >= pd.Timestamp(split_date)],
    }
    for split_name, group in splits.items():
        if len(group) < 30:
            continue
        release = metric_summary(group["observed_release_m3_day"], group["simulated_release_m3_day"])
        storage_fraction = metric_summary(
            group["observed_storage_fraction"],
            group["simulated_storage_fraction"],
        )
        rows.append(
            {
                "split_name": split_name,
                "dam_id": int(group["dam_id"].iloc[0]),
                "model_name": str(group["model_name"].iloc[0]),
                "simulation_mode": str(group["simulation_mode"].iloc[0]),
                "days": int(len(group)),
                "release_nrmse": release["nrmse"],
                "release_kge": release["kge"],
                "storage_fraction_rmse": storage_fraction["rmse"],
                "storage_fraction_kge": storage_fraction["kge"],
                "max_abs_mass_balance_residual_m3": float(group["mass_balance_residual_m3"].abs().max()),
                "negative_simulated_storage_days": int(group["negative_simulated_storage"].sum()),
                "negative_simulated_release_days": int(group["negative_simulated_release"].sum()),
            }
        )
    return rows


def summarize_split_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    if metrics.empty:
        return pd.DataFrame()
    rows: list[dict[str, object]] = []
    for keys, group in metrics.groupby(["split_name", "model_name", "simulation_mode"], dropna=False):
        split_name, model_name, mode = keys
        rows.append(
            {
                "split_name": split_name,
                "model_name": model_name,
                "simulation_mode": mode,
                "reservoirs": int(group["dam_id"].nunique()),
                "median_release_nrmse": float(group["release_nrmse"].median()),
                "median_release_kge": float(group["release_kge"].median()),
                "median_storage_fraction_rmse": float(group["storage_fraction_rmse"].median()),
                "median_storage_fraction_kge": float(group["storage_fraction_kge"].median()),
                "negative_simulated_storage_days": int(group["negative_simulated_storage_days"].sum()),
                "negative_simulated_release_days": int(group["negative_simulated_release_days"].sum()),
                "max_abs_mass_balance_residual_m3": float(group["max_abs_mass_balance_residual_m3"].max()),
            }
        )
    return pd.DataFrame(rows).sort_values(["split_name", "simulation_mode", "median_release_nrmse", "model_name"])


def choose_best_quantile(summary: pd.DataFrame, *, mode: str = "RS_SIM") -> str:
    calibration = summary[
        (summary["split_name"] == "calibration_2010_2016")
        & (summary["simulation_mode"] == mode)
        & (summary["model_name"].str.startswith("hist_q"))
    ].copy()
    if calibration.empty:
        raise RuntimeError("No historical quantile models found in calibration summary.")
    calibration = calibration.sort_values(["median_release_nrmse", "median_storage_fraction_rmse", "model_name"])
    return str(calibration.iloc[0]["model_name"])


def run_streaming_benchmark(
    *,
    output_dir: Path,
    selected: pd.DataFrame,
    quantile_bounds_path: Path,
    cohort: str,
    model_order: list[str],
    cutoff_date: str,
    split_date: str,
    min_training_days: int,
    min_post2010_days: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run the pointmodel and compute metrics without writing daily simulations."""
    output_dir.mkdir(parents=True, exist_ok=True)
    bounds = build_weekly_bounds(
        selected,
        extra_bounds_csv=[str(RF_HELDOUT_BOUNDS), str(CHRONOS_BOUNDS), str(quantile_bounds_path)],
        include_glolakes_sentinel2_starfit=False,
    )
    bounds.to_csv(output_dir / "weekly_bounds.csv", index=False)

    observations_by_dam: dict[int, pd.DataFrame] = {}
    full_metric_rows: list[dict[str, object]] = []
    split_rows: list[dict[str, object]] = []
    skipped_rows: list[dict[str, object]] = []
    context_rows: list[dict[str, object]] = []

    for row in selected.itertuples(index=False):
        dam_id = int(row.DAM_ID)
        try:
            observations = read_resopsus_observations(dam_id)
            observations_by_dam[dam_id] = observations
            context, reason = validation_context(
                observations,
                cutoff_date=cutoff_date,
                min_training_days=min_training_days,
                min_validation_days=min_post2010_days,
            )
        except Exception as exc:
            skipped_rows.append({"dam_id": dam_id, "model_name": "", "simulation_mode": "", "reason": str(exc)})
            continue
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
        for model_name in model_order:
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
                        capacity_m3=float(row.capacity_m3),
                        use_code=int(row.use_code),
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
                full_metric_rows.append(
                    compute_metric_row(
                        sim,
                        cohort=cohort,
                        split_name="post2010",
                        training_days=context.training_days,
                        validation_days=context.validation_days,
                        average_outflow_m3_day=context.average_outflow_m3_day,
                        average_inflow_m3_day=context.average_inflow_m3_day,
                        use_category=str(row.use_category),
                    )
                )
                split_rows.extend(split_metric_rows_from_sim(sim, split_date=split_date))

    full_metrics = pd.DataFrame(full_metric_rows)
    split_metrics = pd.DataFrame(split_rows)
    skipped = pd.DataFrame(skipped_rows, columns=["dam_id", "model_name", "simulation_mode", "reason"])
    contexts = pd.DataFrame(context_rows)
    full_summary = build_model_summary(full_metrics)
    split_summary = summarize_split_metrics(split_metrics)

    selected.to_csv(output_dir / "candidate_reservoirs.csv", index=False)
    full_metrics.to_csv(output_dir / "reservoir_metrics.csv", index=False)
    full_summary.to_csv(output_dir / "model_summary.csv", index=False)
    split_metrics.to_csv(output_dir / "split_reservoir_metrics.csv", index=False)
    split_summary.to_csv(output_dir / "split_model_summary.csv", index=False)
    skipped.to_csv(output_dir / "skipped_reservoirs.csv", index=False)
    contexts.to_csv(output_dir / "validation_context_summary.csv", index=False)
    return full_summary, split_summary, skipped


def _label_for_model(model_name: str, selected_model: str) -> tuple[str, str]:
    if model_name == selected_model:
        return f"{model_name.replace('hist_', 'Historical ')}\n(chosen on 2010-2016)", AMBER
    labels = {
        "chronos_resops_calendar": ("Chronos calendar", GREEN),
        "rf_resopsus_cohort_heldout": ("RF held-out", RED),
        "observed_starfit": ("Observed STARFIT", BLUE),
        "generic_10_75": ("Generic 10/75", GRAY),
    }
    return labels.get(model_name, (model_name, MUTED))


def draw_release_bar_figure(
    summary: pd.DataFrame,
    selected_model: str,
    output_dir: Path,
    *,
    mode: str = "RS_SIM",
) -> Path:
    test = summary[
        (summary["split_name"] == "test_2017_onward")
        & (summary["simulation_mode"] == mode)
        & (
            summary["model_name"].isin(
                [
                    selected_model,
                    "chronos_resops_calendar",
                    "rf_resopsus_cohort_heldout",
                    "observed_starfit",
                    "generic_10_75",
                ]
            )
        )
    ].copy()
    test = test.sort_values("median_release_nrmse")
    x_max = max(1.0, float(test["median_release_nrmse"].max()) * 1.12)

    image = Image.new("RGB", (1740, 690), _rgb("#FFFFFF"))
    draw = ImageDraw.Draw(image)
    _text(draw, (58, 40), "10-dam ResOpsUS quantile-bound test", B38)
    _text(
        draw,
        (58, 95),
        f"2017+ {mode} release nRMSE after routing through the Turner point model; lower is better",
        R23,
        MUTED,
    )
    x_left, x_right = 500, 1600
    chart_width = x_right - x_left
    top = 165
    row_height = 76
    for tick in range(6):
        value = x_max * tick / 5
        x = x_left + int(chart_width * value / x_max)
        draw.line((x, top - 18, x, top + row_height * len(test) - 24), fill=_rgb(GRID), width=2)
        _text(draw, (x - 16, top + row_height * len(test) - 4), f"{value:.1f}", R20, MUTED)
    for row, result in enumerate(test.itertuples(index=False)):
        label, color = _label_for_model(str(result.model_name), selected_model)
        y = top + row * row_height
        for line_index, line in enumerate(label.split("\n")):
            _text(draw, (58, y + 2 + line_index * 27), line, R25 if line_index == 0 else R20, INK if line_index == 0 else MUTED)
        value = float(result.median_release_nrmse)
        bar_width = max(4, int(chart_width * value / x_max))
        draw.rounded_rectangle((x_left, y + 6, x_right, y + 45), radius=7, fill=_rgb(PALE))
        draw.rounded_rectangle((x_left, y + 6, x_left + bar_width, y + 45), radius=7, fill=_rgb(color))
        _text(draw, (min(x_left + bar_width + 12, x_right - 65), y + 10), f"{value:.3f}", SB22)
    _text(
        draw,
        (58, 625),
        "The historical quantile pair is selected only on 2010-2016, then shown here on 2017+.",
        SB25,
        MUTED,
    )
    path = output_dir / f"quantile_release_nrmse_{mode.lower()}_test.png"
    image.save(path, format="PNG", optimize=True, dpi=(180, 180))
    return path


def run_experiment(
    *,
    run_id: str,
    cohort: str,
    max_reservoirs: int,
    pairs: list[tuple[int, int]],
    cutoff_date: str,
    split_date: str,
    min_post2010_days: int,
    min_training_days: int,
) -> Path:
    output_dir = OUTPUT_ROOT / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = select_reservoirs(
        cohort=cohort,
        max_reservoirs=max_reservoirs,
        cutoff_date=cutoff_date,
        min_post2010_days=min_post2010_days,
        min_training_days=min_training_days,
    )
    selected.to_csv(output_dir / "selected_reservoirs_for_quantile_test.csv", index=False)
    quantile_bounds = historical_quantile_bounds(
        selected,
        pairs=pairs,
        cutoff_date=cutoff_date,
        min_training_days=min_training_days,
        min_post2010_days=min_post2010_days,
    )
    quantile_path = output_dir / "historical_quantile_weekly_bounds.csv"
    quantile_bounds.to_csv(quantile_path, index=False)

    quantile_models = [_model_name(low, high) for low, high in pairs]
    model_order = BASELINE_MODELS + quantile_models
    full_summary, split_summary, skipped = run_streaming_benchmark(
        output_dir=output_dir,
        selected=selected,
        quantile_bounds_path=quantile_path,
        cohort=cohort,
        model_order=model_order,
        cutoff_date=cutoff_date,
        split_date=split_date,
        min_training_days=min_training_days,
        min_post2010_days=min_post2010_days,
    )

    selected_model = choose_best_quantile(split_summary, mode="RS_SIM")
    figure_rs_sim = draw_release_bar_figure(split_summary, selected_model, output_dir, mode="RS_SIM")
    figure_rs_obs = draw_release_bar_figure(split_summary, selected_model, output_dir, mode="RS_OBS")

    best_rows = split_summary[
        split_summary["model_name"].isin(
            [
                selected_model,
                "chronos_resops_calendar",
                "rf_resopsus_cohort_heldout",
                "observed_starfit",
                "generic_10_75",
            ]
        )
    ].copy()
    best_rows.to_csv(output_dir / "selected_model_comparison.csv", index=False)

    manifest = {
        "run_id": run_id,
        "cohort": cohort,
        "dam_ids": selected["DAM_ID"].astype(int).tolist(),
        "cutoff_date_for_bound_history": cutoff_date,
        "calibration_period": f"{cutoff_date} to {pd.Timestamp(split_date) - pd.Timedelta(days=1):%Y-%m-%d}",
        "test_period": f"{split_date} onward",
        "quantile_pairs": pairs,
        "selected_quantile_model_by_calibration_rs_sim_release_nrmse": selected_model,
        "benchmark_output_dir": str(output_dir),
        "full_model_summary_rows": int(len(full_summary)),
        "split_model_summary_rows": int(len(split_summary)),
        "skipped_rows": int(len(skipped)),
        "figure_rs_sim": str(figure_rs_sim),
        "figure_rs_obs": str(figure_rs_obs),
    }
    (output_dir / "quantile_experiment_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="resopsus_quantile_bounds_10_20260528")
    parser.add_argument("--cohort", default="glolakes_sentinel2_overlap")
    parser.add_argument("--max-reservoirs", type=int, default=10)
    parser.add_argument("--pairs", default=None, help="Comma-separated quantile pairs, e.g. 5/95,10/90.")
    parser.add_argument("--cutoff-date", default=DEFAULT_CUTOFF_DATE)
    parser.add_argument("--split-date", default="2017-01-01")
    parser.add_argument("--min-post2010-days", type=int, default=3650)
    parser.add_argument("--min-training-days", type=int, default=365)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = run_experiment(
        run_id=args.run_id,
        cohort=args.cohort,
        max_reservoirs=args.max_reservoirs,
        pairs=_parse_pairs(args.pairs),
        cutoff_date=args.cutoff_date,
        split_date=args.split_date,
        min_post2010_days=args.min_post2010_days,
        min_training_days=args.min_training_days,
    )
    print(f"Quantile-bound experiment written to: {output}")


if __name__ == "__main__":
    main()
