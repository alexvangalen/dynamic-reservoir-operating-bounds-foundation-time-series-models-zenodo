"""Chronos static-feature ablation for ResOpsUS end-to-end outflow validation.

The experiment keeps the setup deliberately simple: one 52-week Chronos forecast
is generated from pre-2010 storage context for each reservoir, converted to
q20/q95 weekly bounds, and routed through the Turner pointmodel. Variants differ
only in whether they receive static reservoir features and whether Chronos
cross-learning is enabled.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from chronos2.bound_utils import calendar_covariates, chronos_forecast_to_weekly_bounds, sanitize_covariate_name
from run_rf_validation import prepare_resopsus_rf_data

from .observations import read_resopsus_observations, validation_context
from .paths import DEFAULT_CUTOFF_DATE, OUTPUT_ROOT
from .quantile_bounds_experiment import (
    CHRONOS_BOUNDS,
    RF_HELDOUT_BOUNDS,
    run_streaming_benchmark,
    select_reservoirs,
)


LOWER_QUANTILE = 0.20
UPPER_QUANTILE = 0.95
RANDOM_STATE = 42
HISTORICAL_QUANTILE_BOUNDS = OUTPUT_ROOT / "resopsus_quantile_sweep_58_20260528" / "historical_quantile_weekly_bounds.csv"

MINIMAL_STATIC_SOURCE_COLUMNS = [
    "cap",
    "area",
    "dem_m",
    "use_Flood Control",
    "use_Hydroelectricity",
    "use_Irrigation",
    "use_Navigation",
    "use_Water Supply",
]

BASELINE_MODELS = [
    "chronos_calendar_q20_95",
    "chronos_minimal_static_q20_95",
    "chronos_full_static_q20_95",
    "chronos_full_static_shuffled_q20_95",
    "chronos_calendar_cross_q20_95",
    "chronos_minimal_static_cross_q20_95",
    "chronos_full_static_cross_q20_95",
    "hist_q30_75",
    "chronos_resops_calendar",
    "rf_resopsus_cohort_heldout",
    "observed_starfit",
    "generic_10_75",
]

INK = "#111827"
MUTED = "#475467"
GRID = "#D0D5DD"
PALE = "#F8FAFC"
GREEN = "#087F5B"
TEAL = "#0E7490"
AMBER = "#B54708"
PURPLE = "#7C3AED"
RED = "#C83C37"
BLUE = "#2563EB"
GRAY = "#667085"

FONT_REGULAR = Path("C:/Windows/Fonts/segoeui.ttf")
FONT_SEMIBOLD = Path("C:/Windows/Fonts/seguisb.ttf")
FONT_BOLD = Path("C:/Windows/Fonts/segoeuib.ttf")


def _font(path: Path, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return ImageFont.truetype(str(path), size=size) if path.exists() else ImageFont.load_default()


R17 = _font(FONT_REGULAR, 17)
R19 = _font(FONT_REGULAR, 19)
R22 = _font(FONT_REGULAR, 22)
R24 = _font(FONT_REGULAR, 24)
SB19 = _font(FONT_SEMIBOLD, 19)
SB21 = _font(FONT_SEMIBOLD, 21)
SB24 = _font(FONT_SEMIBOLD, 24)
B36 = _font(FONT_BOLD, 36)


@dataclass(frozen=True)
class ChronosVariant:
    model_name: str
    label: str
    covariate_group: str
    covariate_columns: list[str]
    cross_learning: bool


def _rgb(color: str) -> tuple[int, int, int]:
    value = color.removeprefix("#")
    return tuple(int(value[position : position + 2], 16) for position in (0, 2, 4))


def _text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], value: str, font, color: str = INK) -> None:
    draw.text(xy, value, font=font, fill=_rgb(color))


def _data_uri(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _format_number(value: float, decimals: int = 3) -> str:
    return "" if pd.isna(value) else f"{float(value):.{decimals}f}"


def _model_label(model_name: str) -> str:
    labels = {
        "chronos_calendar_q20_95": "Chronos calendar",
        "chronos_minimal_static_q20_95": "Chronos minimal static",
        "chronos_full_static_q20_95": "Chronos full static",
        "chronos_full_static_shuffled_q20_95": "Full static shuffled",
        "chronos_calendar_cross_q20_95": "Calendar + cross-learning",
        "chronos_minimal_static_cross_q20_95": "Minimal static + cross-learning",
        "chronos_full_static_cross_q20_95": "Full static + cross-learning",
        "hist_q30_75": "Historical q30/q75",
        "chronos_resops_calendar": "Old Chronos q10/q90",
        "rf_resopsus_cohort_heldout": "RF held-out",
        "observed_starfit": "Observed STARFIT",
        "generic_10_75": "Generic 10/75",
    }
    return labels.get(model_name, model_name)


def _model_color(model_name: str) -> str:
    if model_name == "chronos_calendar_q20_95":
        return GREEN
    if "minimal_static" in model_name:
        return TEAL
    if "full_static" in model_name and "shuffled" not in model_name:
        return AMBER
    if "shuffled" in model_name:
        return "#A855F7"
    if "cross" in model_name:
        return "#0F766E"
    colors = {
        "hist_q30_75": PURPLE,
        "chronos_resops_calendar": "#15803D",
        "rf_resopsus_cohort_heldout": RED,
        "observed_starfit": BLUE,
        "generic_10_75": GRAY,
    }
    return colors.get(model_name, INK)


def _safe_name(name: str) -> str:
    return re.sub(r"_+", "_", sanitize_covariate_name(name)).strip("_")


def standardized_rf_features() -> tuple[pd.DataFrame, list[str], list[str]]:
    """Return RF static features keyed by ResOpsUS DAM_ID and z-scored globally."""
    features, _, ids = prepare_resopsus_rf_data()
    raw = features.copy()
    raw.insert(0, "dam_id", ids.astype(int).to_numpy())
    feature_cols = [col for col in raw.columns if col != "dam_id"]
    means = raw[feature_cols].mean()
    stds = raw[feature_cols].std(ddof=0).replace(0, 1)
    z = (raw[feature_cols] - means) / stds
    rename = {col: f"static_rf_{_safe_name(col)}" for col in feature_cols}
    z = z.rename(columns=rename)
    z.insert(0, "dam_id", raw["dam_id"].astype(int).to_numpy())
    minimal = [rename[col] for col in MINIMAL_STATIC_SOURCE_COLUMNS if col in rename]
    full = [rename[col] for col in feature_cols]
    return z.drop_duplicates("dam_id"), minimal, full


def _add_calendar(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.reset_index(drop=True).copy()
    calendar = calendar_covariates(result["timestamp"])
    for column in ["epiweek", "epiweek_sin", "epiweek_cos", "month", "month_sin", "month_cos"]:
        result[column] = calendar[column].to_numpy()
    return result


def build_static_covariate_dataset(
    *,
    selected: pd.DataFrame,
    context_length: int,
    cutoff_date: str,
    min_training_days: int,
    min_post2010_days: int,
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    rf_static, minimal_cols, full_cols = standardized_rf_features()
    selected_ids = selected["DAM_ID"].astype(int).tolist()
    missing = sorted(set(selected_ids).difference(set(rf_static["dam_id"].astype(int))))
    if missing:
        raise RuntimeError(f"Missing RF static features for selected DAM_IDs: {missing[:10]}")

    shuffle = rf_static[["dam_id"] + full_cols].copy()
    shuffled_values = shuffle[full_cols].sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    shuffled_values = shuffled_values.rename(columns={col: f"shuffled_{col}" for col in full_cols})
    shuffle = pd.concat([shuffle[["dam_id"]].reset_index(drop=True), shuffled_values], axis=1)

    static = rf_static.merge(shuffle, on="dam_id", how="left")
    static_by_dam = static.set_index("dam_id")
    context_frames: list[pd.DataFrame] = []
    future_frames: list[pd.DataFrame] = []
    skipped: list[dict[str, object]] = []

    for row in selected.itertuples(index=False):
        dam_id = int(row.DAM_ID)
        capacity_mcm = float(row.capacity_mcm)
        observations = read_resopsus_observations(dam_id)
        context, reason = validation_context(
            observations,
            cutoff_date=cutoff_date,
            min_training_days=min_training_days,
            min_validation_days=min_post2010_days,
        )
        if reason is not None or context is None:
            skipped.append({"dam_id": dam_id, "reason": reason})
            continue
        weekly_storage = context.training.set_index("date")["storage_mcm"].resample("W-SUN").mean().dropna()
        if len(weekly_storage) < 52:
            skipped.append({"dam_id": dam_id, "reason": "insufficient_pre2010_weekly_storage"})
            continue
        weekly_index = pd.date_range(weekly_storage.index.min(), weekly_storage.index.max(), freq="W-SUN")
        weekly_storage = weekly_storage.reindex(weekly_index).interpolate(limit_direction="both")
        if context_length is not None:
            weekly_storage = weekly_storage.tail(context_length)

        context_frame = pd.DataFrame(
            {
                "dam_id": dam_id,
                "timestamp": weekly_storage.index,
                "target_storage_pct": (weekly_storage.to_numpy(dtype=float) / capacity_mcm * 100.0).clip(0, 100),
            }
        )
        future_index = pd.date_range(weekly_storage.index.max() + pd.offsets.Week(weekday=6), periods=52, freq="W-SUN")
        future_frame = pd.DataFrame({"dam_id": dam_id, "timestamp": future_index})

        static_values = static_by_dam.loc[dam_id]
        for column in full_cols:
            context_frame[column] = float(static_values[column])
            future_frame[column] = float(static_values[column])
            shuffled_col = f"shuffled_{column}"
            context_frame[shuffled_col] = float(static_values[shuffled_col])
            future_frame[shuffled_col] = float(static_values[shuffled_col])

        context_frames.append(_add_calendar(context_frame))
        future_frames.append(_add_calendar(future_frame))

    if not context_frames:
        raise RuntimeError("No Chronos static-feature context rows were created.")
    context_all = pd.concat(context_frames, ignore_index=True)
    future_all = pd.concat(future_frames, ignore_index=True)
    skipped_df = pd.DataFrame(skipped, columns=["dam_id", "reason"])
    context_all.to_csv(output_dir / "static_chronos_context.csv.gz", index=False)
    future_all.to_csv(output_dir / "static_chronos_future.csv.gz", index=False)
    skipped_df.to_csv(output_dir / "static_chronos_skipped.csv", index=False)
    (output_dir / "static_feature_columns.json").write_text(
        json.dumps(
            {
                "minimal_static_columns": minimal_cols,
                "full_static_columns": full_cols,
                "shuffled_static_columns": [f"shuffled_{col}" for col in full_cols],
                "normalization": "z_score_over_prepare_resopsus_rf_data_features",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return context_all, future_all, skipped_df, minimal_cols, full_cols


def variant_specs(minimal_cols: list[str], full_cols: list[str]) -> list[ChronosVariant]:
    calendar = ["epiweek_sin", "epiweek_cos", "month_sin", "month_cos"]
    shuffled_full = [f"shuffled_{col}" for col in full_cols]
    return [
        ChronosVariant("chronos_calendar_q20_95", "Chronos calendar", "calendar", calendar, False),
        ChronosVariant(
            "chronos_minimal_static_q20_95",
            "Chronos minimal static",
            "minimal_static",
            calendar + minimal_cols,
            False,
        ),
        ChronosVariant(
            "chronos_full_static_q20_95",
            "Chronos full static",
            "full_static",
            calendar + full_cols,
            False,
        ),
        ChronosVariant(
            "chronos_full_static_shuffled_q20_95",
            "Full static shuffled",
            "full_static_shuffled",
            calendar + shuffled_full,
            False,
        ),
        ChronosVariant(
            "chronos_calendar_cross_q20_95",
            "Calendar + cross-learning",
            "calendar",
            calendar,
            True,
        ),
        ChronosVariant(
            "chronos_minimal_static_cross_q20_95",
            "Minimal static + cross-learning",
            "minimal_static",
            calendar + minimal_cols,
            True,
        ),
        ChronosVariant(
            "chronos_full_static_cross_q20_95",
            "Full static + cross-learning",
            "full_static",
            calendar + full_cols,
            True,
        ),
    ]


def _clean_model_frame(frame: pd.DataFrame, columns: list[str], *, include_target: bool) -> pd.DataFrame:
    base = ["dam_id", "timestamp"]
    if include_target:
        base.append("target_storage_pct")
    result = frame[base + columns].copy()
    for column in columns:
        result[column] = pd.to_numeric(result[column], errors="coerce").fillna(0)
    if include_target:
        result["target_storage_pct"] = pd.to_numeric(result["target_storage_pct"], errors="coerce")
        result = result.dropna(subset=["target_storage_pct"]).copy()
    return result


def run_chronos_variants(
    *,
    context: pd.DataFrame,
    future: pd.DataFrame,
    variants: list[ChronosVariant],
    batch_size: int,
    output_dir: Path,
    reuse_predictions: bool,
) -> pd.DataFrame:
    from chronos import Chronos2Pipeline

    output_dir.mkdir(parents=True, exist_ok=True)
    pipeline = None
    bounds_frames: list[pd.DataFrame] = []
    for variant in variants:
        raw_path = output_dir / f"{variant.model_name}_raw_predictions.csv.gz"
        bounds_path = output_dir / f"{variant.model_name}_weekly_bounds.csv"
        if reuse_predictions and raw_path.exists() and bounds_path.exists():
            pred = pd.read_csv(raw_path, parse_dates=["timestamp"])
            bounds = pd.read_csv(bounds_path)
            bounds_frames.append(bounds)
            continue
        if pipeline is None:
            pipeline = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
        print(f"Running {variant.model_name}...")
        model_context = _clean_model_frame(context, variant.covariate_columns, include_target=True)
        model_future = _clean_model_frame(future, variant.covariate_columns, include_target=False)
        pred = pipeline.predict_df(
            model_context,
            future_df=model_future,
            prediction_length=52,
            quantile_levels=[LOWER_QUANTILE, 0.5, UPPER_QUANTILE],
            id_column="dam_id",
            timestamp_column="timestamp",
            target="target_storage_pct",
            batch_size=batch_size,
            context_length=None,
            cross_learning=variant.cross_learning,
        )
        pred.to_csv(raw_path, index=False)
        bounds = chronos_forecast_to_weekly_bounds(
            pred,
            model_name=variant.model_name,
            lower_quantile=LOWER_QUANTILE,
            upper_quantile=UPPER_QUANTILE,
        )
        bounds["bound_source"] = f"{variant.model_name}_raw_q20_q95"
        bounds.to_csv(bounds_path, index=False)
        bounds_frames.append(bounds)
    combined = pd.concat(bounds_frames, ignore_index=True)
    if HISTORICAL_QUANTILE_BOUNDS.exists():
        historical = pd.read_csv(HISTORICAL_QUANTILE_BOUNDS)
        historical = historical[historical["model_name"] == "hist_q30_75"].copy()
        combined = pd.concat([combined, historical], ignore_index=True)
    combined.to_csv(output_dir / "static_chronos_combined_weekly_bounds.csv", index=False)
    return combined


def selected_test_summary(split_summary: pd.DataFrame) -> pd.DataFrame:
    rows = split_summary[
        (split_summary["split_name"] == "test_2017_onward")
        & (split_summary["simulation_mode"] == "RS_SIM")
        & (split_summary["model_name"].isin(BASELINE_MODELS))
    ].copy()
    rows["model_label"] = rows["model_name"].map(_model_label)
    return rows.sort_values("median_release_nrmse").reset_index(drop=True)


def _save(image: Image.Image, path: Path) -> Path:
    image.save(path, format="PNG", optimize=True, dpi=(180, 180))
    return path


def draw_bar_figure(rows: pd.DataFrame, output_dir: Path) -> Path:
    data = rows.copy().sort_values("median_release_nrmse")
    image = Image.new("RGB", (1740, 1120), _rgb("#FFFFFF"))
    draw = ImageDraw.Draw(image)
    _text(draw, (58, 40), "Static-feature Chronos ablation", B36)
    _text(draw, (58, 92), "2017+ RS_SIM median release nRMSE after Turner pointmodel routing; lower is better", R22, MUTED)
    left, right = 640, 1580
    top = 160
    row_h = 66
    x_max = max(1.0, float(data["median_release_nrmse"].max()) * 1.12)
    for tick in range(6):
        value = x_max * tick / 5
        x = left + int(value / x_max * (right - left))
        draw.line((x, top - 18, x, top + row_h * len(data) - 22), fill=_rgb(GRID), width=2)
        _text(draw, (x - 18, top + row_h * len(data) - 2), _format_number(value, 1), R17, MUTED)
    for row_index, row in enumerate(data.itertuples(index=False)):
        y = top + row_index * row_h
        label = str(row.model_label)
        _text(draw, (58, y + 5), f"{label} (n={int(row.reservoirs)})", R22)
        value = float(row.median_release_nrmse)
        width = max(4, int(value / x_max * (right - left)))
        color = _model_color(str(row.model_name))
        draw.rounded_rectangle((left, y + 4, right, y + 39), radius=7, fill=_rgb(PALE))
        draw.rounded_rectangle((left, y + 4, left + width, y + 39), radius=7, fill=_rgb(color))
        _text(draw, (min(left + width + 12, right - 72), y + 9), _format_number(value), SB21)
    path = output_dir / "figure_1_static_feature_release_nrmse.png"
    return _save(image, path)


def draw_delta_figure(rows: pd.DataFrame, output_dir: Path) -> Path:
    base = rows[rows["model_name"] == "chronos_calendar_q20_95"]
    if base.empty:
        return draw_bar_figure(rows, output_dir)
    base_value = float(base.iloc[0]["median_release_nrmse"])
    chronos_variant_models = set(BASELINE_MODELS[:7])
    chronos = rows[rows["model_name"].isin(chronos_variant_models)].copy()
    chronos["delta_vs_calendar"] = chronos["median_release_nrmse"] - base_value
    chronos = chronos.sort_values("delta_vs_calendar")

    image = Image.new("RGB", (1740, 760), _rgb("#FFFFFF"))
    draw = ImageDraw.Draw(image)
    _text(draw, (58, 40), "Does static metadata help Chronos?", B36)
    _text(draw, (58, 92), "Delta release nRMSE versus calendar-only q20/q95; negative is better", R22, MUTED)
    left, right = 660, 1580
    top = 160
    row_h = 70
    max_abs = max(0.02, float(chronos["delta_vs_calendar"].abs().max()) * 1.25)
    zero = left + (right - left) // 2
    draw.line((zero, top - 15, zero, top + row_h * len(chronos) - 20), fill=_rgb(INK), width=2)
    for tick in [-1, -0.5, 0, 0.5, 1]:
        value = tick * max_abs
        x = zero + int(value / max_abs * ((right - left) / 2))
        draw.line((x, top - 12, x, top + row_h * len(chronos) - 24), fill=_rgb(GRID), width=1)
        _text(draw, (x - 28, top + row_h * len(chronos) - 2), _format_number(value, 2), R17, MUTED)
    for row_index, row in enumerate(chronos.itertuples(index=False)):
        y = top + row_index * row_h
        label = str(row.model_label)
        value = float(row.delta_vs_calendar)
        x_value = zero + int(value / max_abs * ((right - left) / 2))
        x0, x1 = sorted([zero, x_value])
        color = GREEN if value < 0 else RED if value > 0 else GRAY
        _text(draw, (58, y + 8), label, R22)
        draw.rounded_rectangle((x0, y + 8, x1, y + 45), radius=6, fill=_rgb(color))
        _text(draw, (x1 + 12 if value >= 0 else x0 - 72, y + 12), _format_number(value, 3), SB21)
    path = output_dir / "figure_2_static_delta_vs_calendar.png"
    return _save(image, path)


def html_table(frame: pd.DataFrame, columns: list[str]) -> str:
    shown = frame[columns].copy()
    for column in shown.columns:
        if pd.api.types.is_float_dtype(shown[column]):
            shown[column] = shown[column].map(lambda value: _format_number(value))
    return shown.to_html(index=False, border=0, classes="data-table", escape=False)


def write_report(
    *,
    output_dir: Path,
    comparison: pd.DataFrame,
    split_summary: pd.DataFrame,
    variants: list[ChronosVariant],
    feature_info: dict[str, object],
    manifest: dict[str, object],
    bar_path: Path,
    delta_path: Path,
) -> Path:
    best = comparison.iloc[0]
    calendar = comparison[comparison["model_name"] == "chronos_calendar_q20_95"]
    full_static = comparison[comparison["model_name"] == "chronos_full_static_q20_95"]
    shuffled = comparison[comparison["model_name"] == "chronos_full_static_shuffled_q20_95"]
    calendar_value = float(calendar.iloc[0]["median_release_nrmse"]) if not calendar.empty else np.nan
    full_value = float(full_static.iloc[0]["median_release_nrmse"]) if not full_static.empty else np.nan
    shuffled_value = float(shuffled.iloc[0]["median_release_nrmse"]) if not shuffled.empty else np.nan

    rs_obs = split_summary[
        (split_summary["split_name"] == "test_2017_onward")
        & (split_summary["simulation_mode"] == "RS_OBS")
        & (split_summary["model_name"].isin(BASELINE_MODELS))
    ].copy()
    rs_obs["model_label"] = rs_obs["model_name"].map(_model_label)
    rs_obs = rs_obs.sort_values("median_release_nrmse")

    variant_table = pd.DataFrame(
        [
            {
                "model_name": variant.model_name,
                "label": variant.label,
                "covariate_group": variant.covariate_group,
                "covariates": len(variant.covariate_columns),
                "cross_learning": variant.cross_learning,
            }
            for variant in variants
        ]
    )

    html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Chronos Static Feature Ablation</title>
<style>
body {{ font-family: Segoe UI, Arial, sans-serif; color: #111827; margin: 0; background: #ffffff; }}
main {{ max-width: 1000px; margin: 0 auto; padding: 32px 24px 56px; }}
h1 {{ font-size: 34px; margin: 0 0 8px; }}
h2 {{ font-size: 23px; margin: 32px 0 8px; }}
p, li {{ font-size: 15px; line-height: 1.55; }}
.lead {{ color: #475467; font-size: 17px; }}
.callout {{ background: #f8fafc; border-left: 4px solid #087f5b; padding: 14px 16px; margin: 18px 0; }}
.warn {{ border-left-color: #b54708; }}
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
<h1>Chronos static-feature ablation</h1>
<p class="lead">This test asks whether static reservoir metadata improves Chronos bound prediction beyond storage history plus calendar features. All Chronos variants use q20/q95 bounds and are validated end-to-end through the Turner pointmodel.</p>

<div class="callout">
<strong>Main result.</strong> The best model is <code>{best['model_label']}</code> with 2017+ RS_SIM release nRMSE <strong>{_format_number(float(best['median_release_nrmse']))}</strong>. Calendar-only is <strong>{_format_number(calendar_value)}</strong>, full static without cross-learning is <strong>{_format_number(full_value)}</strong>, and shuffled full static is <strong>{_format_number(shuffled_value)}</strong>.
</div>

<h2>Protocol</h2>
<p>Cohort: <code>{manifest['cohort']}</code>; reservoirs: <code>{manifest['reservoir_count']}</code>; context: pre-2010 weekly storage, max <code>{manifest['context_length']}</code> weeks; test period: 2017 onward. Static features are the existing RF input features, z-scored over the ResOpsUS RF feature table and repeated for every timestep of the dam.</p>
<p>Minimal static uses <code>{len(feature_info['minimal_static_columns'])}</code> columns: capacity, area, elevation and main use flags. Full static uses all <code>{len(feature_info['full_static_columns'])}</code> RF static columns. The shuffled variant preserves the same feature distribution but assigns features to the wrong dam as a sanity check.</p>
<p>Cross-learning is tested as an inference setting only: reservoirs are passed together in a larger Chronos batch, but no Chronos weights are fine-tuned on this cohort.</p>

<h2>End-to-End Result</h2>
<img src="{_data_uri(bar_path)}" alt="Static feature ablation release nRMSE">
<p class="caption">Figure 1. All models are evaluated through the same Turner pointmodel in RS_SIM mode.</p>

<h2>Static Feature Effect</h2>
<img src="{_data_uri(delta_path)}" alt="Static feature delta versus calendar-only">
<p class="caption">Figure 2. Negative values mean the variant improved on Chronos calendar-only q20/q95.</p>

<h2>RS_SIM Selected-Test Scores</h2>
{html_table(comparison, ['model_label', 'reservoirs', 'median_release_nrmse', 'median_release_kge', 'median_storage_fraction_rmse', 'median_storage_fraction_kge'])}

<h2>RS_OBS Diagnostic Scores</h2>
{html_table(rs_obs, ['model_label', 'reservoirs', 'median_release_nrmse', 'median_release_kge', 'median_storage_fraction_rmse', 'median_storage_fraction_kge'])}

<h2>Chronos Variants</h2>
{html_table(variant_table, ['label', 'covariate_group', 'covariates', 'cross_learning'])}

<h2>Interpretation</h2>
<div class="callout warn">
Static features should be treated as an ablation, not as the main thesis claim. If full static does not beat calendar-only, the cleaner story remains: Chronos gains most from storage-history context and a better q20/q95 bound mapping. If shuffled static performs similarly to true static, the metadata signal is weak or Chronos is mostly ignoring it in this setup.
</div>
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
    context_length: int,
    batch_size: int,
    cutoff_date: str,
    split_date: str,
    min_post2010_days: int,
    min_training_days: int,
    reuse_predictions: bool,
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
    selected.to_csv(output_dir / "selected_reservoirs.csv", index=False)
    context, future, skipped, minimal_cols, full_cols = build_static_covariate_dataset(
        selected=selected,
        context_length=context_length,
        cutoff_date=cutoff_date,
        min_training_days=min_training_days,
        min_post2010_days=min_post2010_days,
        output_dir=output_dir,
    )
    variants = variant_specs(minimal_cols, full_cols)
    combined_bounds = run_chronos_variants(
        context=context,
        future=future,
        variants=variants,
        batch_size=batch_size,
        output_dir=output_dir,
        reuse_predictions=reuse_predictions,
    )
    combined_path = output_dir / "static_chronos_combined_weekly_bounds.csv"
    combined_bounds.to_csv(combined_path, index=False)
    model_order = BASELINE_MODELS
    _, split_summary, skipped_validation = run_streaming_benchmark(
        output_dir=output_dir / "validation",
        selected=selected,
        quantile_bounds_path=combined_path,
        cohort=cohort,
        model_order=model_order,
        cutoff_date=cutoff_date,
        split_date=split_date,
        min_training_days=min_training_days,
        min_post2010_days=min_post2010_days,
    )
    comparison = selected_test_summary(split_summary)
    comparison.to_csv(output_dir / "selected_test_comparison.csv", index=False)
    split_summary.to_csv(output_dir / "split_model_summary.csv", index=False)
    bar_path = draw_bar_figure(comparison, output_dir)
    delta_path = draw_delta_figure(comparison, output_dir)
    feature_info = {
        "minimal_static_columns": minimal_cols,
        "full_static_columns": full_cols,
        "normalization": "z_score_over_prepare_resopsus_rf_data_features",
    }
    manifest = {
        "run_id": run_id,
        "cohort": cohort,
        "reservoir_count": int(selected["DAM_ID"].nunique()),
        "context_length": context_length,
        "cutoff_date": cutoff_date,
        "calibration_period": f"{cutoff_date} to {pd.Timestamp(split_date) - pd.Timedelta(days=1):%Y-%m-%d}",
        "test_period": f"{split_date} onward",
        "lower_quantile": LOWER_QUANTILE,
        "upper_quantile": UPPER_QUANTILE,
        "batch_size": batch_size,
        "variants": [variant.__dict__ for variant in variants],
        "minimal_static_columns": minimal_cols,
        "full_static_columns": full_cols,
        "covariate_skipped_rows": int(len(skipped)),
        "validation_skipped_rows": int(len(skipped_validation)),
        "combined_bounds": str(combined_path),
        "report": str(output_dir / "index.html"),
    }
    (output_dir / "static_feature_experiment_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_report(
        output_dir=output_dir,
        comparison=comparison,
        split_summary=split_summary,
        variants=variants,
        feature_info=feature_info,
        manifest=manifest,
        bar_path=bar_path,
        delta_path=delta_path,
    )
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="resopsus_static_feature_ablation_58_20260528")
    parser.add_argument("--cohort", default="glolakes_sentinel2_overlap")
    parser.add_argument("--max-reservoirs", type=int, default=58)
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--cutoff-date", default=DEFAULT_CUTOFF_DATE)
    parser.add_argument("--split-date", default="2017-01-01")
    parser.add_argument("--min-post2010-days", type=int, default=3650)
    parser.add_argument("--min-training-days", type=int, default=365)
    parser.add_argument("--reuse-predictions", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = run_experiment(
        run_id=args.run_id,
        cohort=args.cohort,
        max_reservoirs=args.max_reservoirs,
        context_length=args.context_length,
        batch_size=args.batch_size,
        cutoff_date=args.cutoff_date,
        split_date=args.split_date,
        min_post2010_days=args.min_post2010_days,
        min_training_days=args.min_training_days,
        reuse_predictions=args.reuse_predictions,
    )
    print(f"Static-feature Chronos experiment written to: {output}")


if __name__ == "__main__":
    main()
