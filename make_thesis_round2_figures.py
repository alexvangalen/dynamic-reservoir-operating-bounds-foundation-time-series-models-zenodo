"""Build the two figures added in the June-13 thesis revision round.

1. figures/point_model_mode_comparison.png — Turner vs alternative adapter
   release error by simulation mode (raw and Box-Cox transformed nRMSE).
2. figures/bounds_example_comparison.png — operating bounds of the three
   providers against observed satellite storage for two example reservoirs.

Run from the resevoir_study directory:  py make_thesis_round2_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from resopsus_outflow_validation.catalog import build_candidate_catalog
from resopsus_outflow_validation.combined_satellite_validation import (
    CUTOFF,
    RF_DIRECT,
    SPLIT,
    rebase,
    selected_pair,
)
from resopsus_outflow_validation.glolakes_monthly_resopsus_validation import (
    load_glolakes_monthly_storage,
)
from resopsus_outflow_validation.sentinel2_effcap_closure import (
    PARAMS_BY_PRODUCT,
    PRED_BY_PRODUCT,
    product_starfit_by_hylak,
)
from chronos2.bound_utils import chronos_forecast_to_weekly_bounds

PROJECT_DIR = Path(__file__).resolve().parent
FIG_DIR = PROJECT_DIR / "thesis_quarto" / "figures"
POINT_MODEL_SUMMARY = (
    PROJECT_DIR
    / "validation_outputs"
    / "resopsus_outflow_validation"
    / "point_model_comparison"
    / "daan_vs_turner_starfit_monthly_daily_full_20260530"
    / "point_model_summary.csv"
)

TURNER_COLOR = "#2563eb"
ALT_COLOR = "#9333ea"
CHRONOS_COLOR = "#2563eb"
STARFIT_COLOR = "#374151"
RF_COLOR = "#dc2626"

EXAMPLES = [(416, "icesat2"), (536, "sentinel2")]


def point_model_figure() -> None:
    df = pd.read_csv(POINT_MODEL_SUMMARY)
    modes = ["RS_OBS", "RS_MONTHLY", "RS_SIM"]
    labels = ["Daily\nre-anchoring", "Monthly\nre-anchoring", "Free-running"]
    models = {"turner_pointdata_current": "Turner", "daan_starfit_refactor": "Alternative adapter"}
    colors = {"turner_pointdata_current": TURNER_COLOR, "daan_starfit_refactor": ALT_COLOR}

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=150)
    metrics = [
        ("median_release_nrmse", "Median release nRMSE"),
        ("median_release_transformed_nrmse", "Median transformed release nRMSE (Box-Cox)"),
    ]
    width = 0.36
    x = np.arange(len(modes))
    for ax, (col, title) in zip(axes, metrics):
        for k, (model, label) in enumerate(models.items()):
            vals = [
                float(df[(df.model_name == model) & (df.simulation_mode == m)][col].iloc[0])
                for m in modes
            ]
            offset = (k - 0.5) * width
            bars = ax.bar(x + offset, vals, width, label=label, color=colors[model])
            ax.bar_label(bars, fmt="%.2f", fontsize=9, padding=2)
        ax.set_xticks(x, labels)
        ax.set_title(title, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(0, 4.0)
        ax.grid(axis="y", color="#e5e7eb", linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("nRMSE (lower is better)")
    axes[0].legend(frameon=False, fontsize=10, loc="upper right")
    fig.tight_layout()
    out = FIG_DIR / "point_model_mode_comparison.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def _epiweek(dates: pd.Series) -> pd.Series:
    week = pd.to_datetime(dates).dt.isocalendar().week.astype(int)
    return week.clip(upper=52)


def bounds_example_figure() -> None:
    cat = build_candidate_catalog(min_post2010_days=1825, cutoff_date=CUTOFF)
    cat = cat[cat["cohort_strong_resopsus_all"]].copy()
    cat["Hylak_id"] = pd.to_numeric(cat["Hylak_id"], errors="coerce")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=150)
    for ax, (dam_id, product) in zip(axes, EXAMPLES):
        row = cat[cat["DAM_ID"].astype(int) == dam_id].iloc[0]
        hyl = int(row["Hylak_id"])
        cap_meta = float(row["capacity_m3"])
        name = None
        for c in ("DAM_NAME", "dam_name", "Name", "Lake_name"):
            if c in cat.columns and isinstance(row.get(c), str) and row.get(c).strip():
                name = row[c].strip().title()
                break

        lo, hi = selected_pair(product)
        preds = pd.read_csv(PRED_BY_PRODUCT[product], parse_dates=["timestamp"])
        chronos = chronos_forecast_to_weekly_bounds(
            preds, model_name=f"q{lo}_{hi}", lower_quantile=lo / 100, upper_quantile=hi / 100
        )
        chronos = chronos[chronos["dam_id"].astype(int) == hyl]
        starfit = product_starfit_by_hylak(PARAMS_BY_PRODUCT[product])
        starfit = starfit[starfit["dam_id"].astype(int) == hyl]
        rfb = pd.read_csv(RF_DIRECT[product])
        if "model_name" in rfb.columns:
            rfb = rfb[rfb["model_name"] == "rf_starfit"]
        rfb = rfb[rfb["dam_id"].astype(int) == hyl]

        mon = load_glolakes_monthly_storage(product, [hyl], start_date=CUTOFF)
        mon = mon[mon["hydrolakes_id"] == hyl].copy()
        mon["date"] = pd.to_datetime(mon["date"])
        mon["storage_m3"] = mon["glolakes_storage_mcm"] * 1e6
        pre = mon[mon["date"] < SPLIT]["storage_m3"].to_numpy()
        pre = pre[np.isfinite(pre) & (pre >= 0)]
        cap_eff = max(float(np.percentile(pre, 99)), 1.0)

        test = mon[mon["date"] >= SPLIT].copy()
        test = test[np.isfinite(test["storage_m3"]) & (test["storage_m3"] >= 0)]
        test["pct"] = test["storage_m3"] / cap_eff * 100
        test["epiweek"] = _epiweek(test["date"])
        grouped = test.groupby("epiweek")["pct"]
        stats = grouped.agg(median="median", p10=lambda s: s.quantile(0.1), p90=lambda s: s.quantile(0.9))
        stats = stats.reindex(range(1, 53)).interpolate(limit_direction="both")
        # the altimetry record samples each epiweek only a few times in the test
        # window; a light rolling mean keeps the seasonal shape readable
        stats = stats.rolling(5, center=True, min_periods=1).mean()

        ax.fill_between(stats.index, stats["p10"], stats["p90"], color="#cbd5e1", alpha=0.6,
                        label="Observed storage p10–p90")
        ax.plot(stats.index, stats["median"], color="#111827", linewidth=1.6, label="Observed storage median")

        for bounds, color, label in (
            (chronos, CHRONOS_COLOR, "Chronos-2"),
            (starfit, STARFIT_COLOR, "Observed STARFIT"),
            (rfb, RF_COLOR, "RF held-out"),
        ):
            if len(bounds) != 52:
                continue
            wb = rebase(bounds, cap_meta, cap_eff).sort_values("epiweek")
            ax.plot(wb["epiweek"], wb["flood_pct"], color=color, linewidth=1.8, label=f"{label} flood")
            ax.plot(wb["epiweek"], wb["conservation_pct"], color=color, linewidth=1.8,
                    linestyle="--", label=f"{label} conservation")

        title = name or f"DAM_ID {dam_id}"
        ax.set_title(f"{title} ({product_label(product)})", fontsize=11)
        ax.set_xlabel("Epiweek")
        ax.set_xlim(1, 52)
        ax.set_ylim(0, 115)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e7eb", linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Storage (% of P99 effective capacity)")
    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="lower center", ncol=4, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    out = FIG_DIR / "bounds_example_comparison.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def product_label(product: str) -> str:
    return "ICESat-2" if product == "icesat2" else "Sentinel-2"


STATIC_ABLATION = (
    PROJECT_DIR
    / "validation_outputs"
    / "resopsus_outflow_validation"
    / "resopsus_static_feature_ablation_58_20260528"
    / "selected_test_comparison.csv"
)

# one colour per model family, shared with the bounds-example figure
CHRONOS_SHADE = "#93c5fd"   # non-calendar Chronos-2 variants
HIST_COLOR = "#0d9488"
GENERIC_COLOR = "#9ca3af"

STATIC_LABELS = {
    "chronos_calendar_q20_95": ("Chronos-2 calendar", CHRONOS_COLOR),
    "hist_q30_75": ("Historical q30/q75", HIST_COLOR),
    "chronos_minimal_static_q20_95": ("Chronos-2 minimal static", CHRONOS_SHADE),
    "chronos_full_static_q20_95": ("Chronos-2 full static", CHRONOS_SHADE),
    "chronos_full_static_shuffled_q20_95": ("Chronos-2 full static, shuffled", CHRONOS_SHADE),
    "chronos_full_static_cross_q20_95": ("Chronos-2 full static + cross-learning", CHRONOS_SHADE),
    "chronos_minimal_static_cross_q20_95": ("Chronos-2 minimal static + cross-learning", CHRONOS_SHADE),
    "chronos_calendar_cross_q20_95": ("Chronos-2 calendar + cross-learning", CHRONOS_SHADE),
    "observed_starfit": ("Observed STARFIT", STARFIT_COLOR),
    "rf_resopsus_cohort_heldout": ("RF held-out", RF_COLOR),
    "generic_10_75": ("Generic 10/75", GENERIC_COLOR),
}


def static_feature_figures() -> None:
    df = pd.read_csv(STATIC_ABLATION)
    df = df[df["model_name"].isin(STATIC_LABELS)].copy()
    df["label"] = df["model_name"].map(lambda m: STATIC_LABELS[m][0])
    df["color"] = df["model_name"].map(lambda m: STATIC_LABELS[m][1])
    df = df.sort_values("median_release_nrmse")

    fig, ax = plt.subplots(figsize=(9.5, 5.6), dpi=150)
    y = np.arange(len(df))[::-1]
    bars = ax.barh(y, df["median_release_nrmse"], color=df["color"], height=0.62)
    ax.bar_label(bars, fmt="%.3f", fontsize=9, padding=3)
    ax.set_yticks(y, df["label"], fontsize=9.5)
    ax.set_xlabel("Median release nRMSE (RS_SIM, 2017-onward test; lower is better)")
    ax.set_xlim(0, 2.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e5e7eb", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    out = FIG_DIR / "static_feature_release_nrmse.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")

    base = float(df.loc[df["model_name"] == "chronos_calendar_q20_95", "median_release_nrmse"].iloc[0])
    delta = df[df["model_name"].str.startswith("chronos_") & (df["model_name"] != "chronos_calendar_q20_95")].copy()
    delta["delta"] = delta["median_release_nrmse"] - base
    delta = delta.sort_values("delta")

    fig, ax = plt.subplots(figsize=(9.5, 4.0), dpi=150)
    y = np.arange(len(delta))[::-1]
    bars = ax.barh(y, delta["delta"], color=CHRONOS_SHADE, height=0.6)
    ax.bar_label(bars, fmt="%+.3f", fontsize=9, padding=3)
    ax.set_yticks(y, delta["label"], fontsize=9.5)
    ax.axvline(0, color=CHRONOS_COLOR, linewidth=1.4)
    ax.set_xlabel("Δ median release nRMSE vs calendar-only Chronos-2 (positive = worse)")
    ax.set_xlim(-0.005, 0.035)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e5e7eb", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    out = FIG_DIR / "static_feature_delta_vs_calendar.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    point_model_figure()
    bounds_example_figure()
    static_feature_figures()
