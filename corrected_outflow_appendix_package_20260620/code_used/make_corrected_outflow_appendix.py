"""Build appendix-ready corrected-outflow figures and tables.

This package is intentionally separate from the thesis and from the main
Steyaert rerun package. It reads the already generated diagnostic outputs for
the beta/release-multiplier experiments and writes a compact evidence bundle:

  - tables/*.csv and tables/*.md
  - figures/*.png
  - CORRECTED_OUTFLOW_APPENDIX.html
  - README.md and manifest.json

Run from the repository root with:
  py corrected_outflow_appendix_package_20260620/code_used/make_corrected_outflow_appendix.py
"""
from __future__ import annotations

import base64
import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PACKAGE_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = PACKAGE_DIR.parent
ROOT = PROJECT_DIR / "validation_outputs" / "resopsus_outflow_validation"

TABLE_DIR = PACKAGE_DIR / "tables"
FIG_DIR = PACKAGE_DIR / "figures"
SOURCE_DIR = PACKAGE_DIR / "source_outputs"
SNAPSHOT_DIR = PACKAGE_DIR / "code_used" / "source_scripts_snapshot"

UNCORRECTED = ROOT / "combined_satellite_validation_5yr_steyaert"
BETA075 = ROOT / "combined_satellite_validation_5yr_steyaert_b75"
BETA_SWEEP = ROOT / "steyaert_bias_multiplier_experiment_20260613"
HOLDOUT = ROOT / "steyaert_global_beta_holdout_20260613"
RELEASE_REDUCTION = ROOT / "release_reduction_experiment_20260613"
INFLOW_BIAS = ROOT / "inflow_bias_experiment_20260613"
BRIEF = ROOT / "steyaert_supervisor_brief_20260613" / "chronos_bounds_brief.html"
WATER_BALANCE = ROOT / "water_balance_closure_20260616"
SOURCE_MISMATCH = ROOT / "storage_source_mismatch_20260616"

MODEL_LABELS = {
    "chronos_routed": "Chronos routed",
    "chronos": "Chronos routed",
    "starfit": "STARFIT",
    "rf_starfit": "RF-STARFIT",
}

GENERATED: list[dict] = []


def ensure_dirs() -> None:
    for path in [TABLE_DIR, FIG_DIR, SOURCE_DIR, SNAPSHOT_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Required input not found: {path}")
    return path


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(require(path))


def label_model(value: str) -> str:
    return MODEL_LABELS.get(value, str(value).replace("_", " ").title())


def rel(path: Path) -> str:
    return path.resolve().relative_to(PACKAGE_DIR.resolve()).as_posix()


def record(kind: str, name: str, path: Path, caption: str, source: str, use: str) -> None:
    GENERATED.append(
        {
            "kind": kind,
            "name": name,
            "file": rel(path),
            "caption": caption,
            "source": source,
            "suggested_use": use,
        }
    )


def fmt_value(value) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, (np.integer, int)):
        return str(int(value))
    if isinstance(value, (np.floating, float)):
        av = abs(float(value))
        if av == 0:
            return "0"
        if av < 0.01:
            return f"{float(value):.4f}"
        if av < 10:
            return f"{float(value):.2f}"
        if av < 1000:
            return f"{float(value):.1f}"
        return f"{float(value):.0f}"
    return str(value)


def markdown_table(df: pd.DataFrame) -> str:
    display = df.copy()
    for col in display.columns:
        display[col] = display[col].map(fmt_value)
    widths = {
        col: max(len(str(col)), *(len(str(v)) for v in display[col].astype(str).tolist()))
        for col in display.columns
    }
    header = "| " + " | ".join(str(col).ljust(widths[col]) for col in display.columns) + " |"
    sep = "| " + " | ".join("-" * widths[col] for col in display.columns) + " |"
    rows = [
        "| " + " | ".join(str(row[col]).ljust(widths[col]) for col in display.columns) + " |"
        for _, row in display.iterrows()
    ]
    return "\n".join([header, sep, *rows])


def write_table(df: pd.DataFrame, stem: str, title: str, note: str, source: str, use: str) -> None:
    csv_path = TABLE_DIR / f"{stem}.csv"
    md_path = TABLE_DIR / f"{stem}.md"
    df.to_csv(csv_path, index=False)
    md_path.write_text(f"# {title}\n\n{note}\n\n{markdown_table(df)}\n", encoding="utf-8")
    record("table", title, csv_path, note, source, use)
    record("table-md", f"{title} (Markdown)", md_path, note, source, use)


def copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(require(src), dst)


def copy_inputs_and_scripts() -> None:
    sources = {
        UNCORRECTED / "combined_summary.csv": SOURCE_DIR / "combined_summary_uncorrected_beta1.csv",
        UNCORRECTED / "combined_per_reservoir.csv": SOURCE_DIR / "combined_per_reservoir_uncorrected_beta1.csv",
        UNCORRECTED / "manifest.json": SOURCE_DIR / "combined_uncorrected_manifest.json",
        BETA075 / "combined_summary.csv": SOURCE_DIR / "combined_summary_beta075_reselected.csv",
        BETA075 / "combined_per_reservoir.csv": SOURCE_DIR / "combined_per_reservoir_beta075_reselected.csv",
        BETA075 / "manifest.json": SOURCE_DIR / "combined_beta075_manifest.json",
        BETA_SWEEP / "per_dam_beta.csv": SOURCE_DIR / "steyaert_per_dam_beta_sweep.csv",
        BETA_SWEEP / "summary.json": SOURCE_DIR / "steyaert_beta_sweep_summary.json",
        HOLDOUT / "global_beta_holdout.csv": SOURCE_DIR / "steyaert_global_beta_holdout.csv",
        HOLDOUT / "summary.json": SOURCE_DIR / "steyaert_global_beta_holdout_summary.json",
        RELEASE_REDUCTION / "beta_quantile_surface.csv": SOURCE_DIR / "legacy_release_reduction_beta_quantile_surface.csv",
        RELEASE_REDUCTION / "manifest.json": SOURCE_DIR / "legacy_release_reduction_manifest.json",
        INFLOW_BIAS / "variant_summary.csv": SOURCE_DIR / "legacy_inflow_bias_variant_summary.csv",
        INFLOW_BIAS / "manifest.json": SOURCE_DIR / "legacy_inflow_bias_manifest.json",
        WATER_BALANCE / "summary.json": SOURCE_DIR / "water_balance_closure_summary.json",
        WATER_BALANCE / "per_dam_balance.csv": SOURCE_DIR / "water_balance_per_dam_balance.csv",
        SOURCE_MISMATCH / "summary.json": SOURCE_DIR / "storage_source_mismatch_summary.json",
        SOURCE_MISMATCH / "mismatch_by_storage_source.csv": SOURCE_DIR / "storage_source_mismatch_by_source.csv",
        BRIEF: SOURCE_DIR / "chronos_bounds_brief_source.html",
    }
    for src, dst in sources.items():
        if src.exists():
            copy_file(src, dst)

    script_paths = [
        "steyaert_bias_multiplier_experiment.py",
        "steyaert_global_beta_holdout.py",
        "steyaert_supervisor_brief.py",
        "release_reduction_experiment.py",
        "inflow_bias_experiment.py",
        "inflow_up_experiment.py",
        "resopsus_outflow_validation/combined_satellite_validation.py",
        "resopsus_outflow_validation/glolakes_monthly_resopsus_validation.py",
        "resopsus_outflow_validation/pointdata_steyaert.py",
        "resopsus_outflow_validation/sentinel2_effcap_closure.py",
    ]
    for script in script_paths:
        src = PROJECT_DIR / script
        if src.exists():
            copy_file(src, SNAPSHOT_DIR / script)


def table_beta075_summary() -> pd.DataFrame:
    base = read_csv(UNCORRECTED / "combined_summary.csv")
    corr = read_csv(BETA075 / "combined_summary.csv")
    merged = base.merge(corr, on="model", suffixes=("_beta1", "_beta075"))
    rows = []
    for _, row in merged.iterrows():
        rmse_base = float(row["median_rmse_pctcap_beta1"])
        rmse_corr = float(row["median_rmse_pctcap_beta075"])
        bias_base = float(row["median_bias_pctcap_beta1"])
        bias_corr = float(row["median_bias_pctcap_beta075"])
        rows.append(
            {
                "model": label_model(row["model"]),
                "n_dams": int(row["n_dams_beta075"]),
                "rmse_beta1_pctcap": rmse_base,
                "rmse_beta075_pctcap": rmse_corr,
                "rmse_delta_pctcap": rmse_corr - rmse_base,
                "rmse_change_pct": (rmse_corr / rmse_base - 1.0) * 100,
                "mae_beta1_pctcap": float(row["median_mae_pctcap_beta1"]),
                "mae_beta075_pctcap": float(row["median_mae_pctcap_beta075"]),
                "bias_beta1_pctcap": bias_base,
                "bias_beta075_pctcap": bias_corr,
                "abs_bias_delta_pctcap": abs(bias_corr) - abs(bias_base),
                "mean_bias_beta1_pctcap": float(row["mean_bias_pctcap_beta1"]),
                "mean_bias_beta075_pctcap": float(row["mean_bias_pctcap_beta075"]),
            }
        )
    out = pd.DataFrame(rows)
    write_table(
        out,
        "table_01_beta075_reselected_bounds_summary",
        "Beta 0.75 Re-Selected Bounds Summary",
        (
            "Comparison of the faithful Steyaert point model with no release correction "
            "(beta=1) versus a beta=0.75 release multiplier with the operating bounds re-selected. "
            "Metrics are median 2017+ monthly closure errors in percent of capacity."
        ),
        "combined_satellite_validation_5yr_steyaert and combined_satellite_validation_5yr_steyaert_b75",
        "Main appendix table for the corrected-outflow discussion.",
    )
    return out


def table_global_holdout() -> pd.DataFrame:
    holdout = read_csv(HOLDOUT / "global_beta_holdout.csv")
    rows = []
    for _, row in holdout.iterrows():
        rmse_base = float(row["test_rmse_base_mean"])
        rmse_corr = float(row["test_rmse_corr_mean"])
        bias_base = float(row["test_bias_base_mean"])
        bias_corr = float(row["test_bias_corr_mean"])
        rows.append(
            {
                "model": label_model(row["bound"]),
                "modal_beta": float(row["beta_modal"]),
                "mean_beta": float(row["beta_mean"]),
                "beta_equals_1_share_pct": float(row["beta_frac_eq_1"]) * 100,
                "holdout_rmse_beta1_mean": rmse_base,
                "holdout_rmse_beta1_sd": float(row["test_rmse_base_std"]),
                "holdout_rmse_corrected_mean": rmse_corr,
                "holdout_rmse_corrected_sd": float(row["test_rmse_corr_std"]),
                "rmse_delta_pctcap": rmse_corr - rmse_base,
                "rmse_change_pct": (rmse_corr / rmse_base - 1.0) * 100,
                "holdout_bias_beta1_mean": bias_base,
                "holdout_bias_beta1_sd": float(row["test_bias_base_std"]),
                "holdout_bias_corrected_mean": bias_corr,
                "holdout_bias_corrected_sd": float(row["test_bias_corr_std"]),
                "abs_bias_delta_pctcap": abs(bias_corr) - abs(bias_base),
            }
        )
    out = pd.DataFrame(rows)
    write_table(
        out,
        "table_02_global_beta_holdout",
        "Global Beta Holdout Summary",
        (
            "A single global beta is learned on 80% of dams using only pre-2017 bias, "
            "then evaluated on held-out dams in 2017+. This is the cleanest non-leaky "
            "diagnostic for whether a release multiplier generalises."
        ),
        "steyaert_global_beta_holdout_20260613",
        "Use when explaining that beta is a fitted diagnostic, not a per-dam test-period calibration.",
    )
    return out


def selected_train_calibration(df: pd.DataFrame, bound: str) -> pd.DataFrame:
    rows = []
    sub = df[df["bound"] == bound].copy()
    for _, group in sub.groupby("dam_id"):
        g = group.dropna(subset=["train_bias"])
        if len(g):
            rows.append(g.loc[g["train_bias"].abs().idxmin()])
    return pd.DataFrame(rows)


def oracle_test_calibration(df: pd.DataFrame, bound: str) -> pd.DataFrame:
    rows = []
    sub = df[df["bound"] == bound].copy()
    for _, group in sub.groupby("dam_id"):
        rows.append(group.loc[group["test_bias"].abs().idxmin()])
    return pd.DataFrame(rows)


def modal(series: pd.Series) -> float:
    modes = series.mode()
    return float(modes.iloc[0]) if len(modes) else float("nan")


def table_per_dam_beta_variants() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = read_csv(BETA_SWEEP / "per_dam_beta.csv")
    sweep = (
        df.groupby(["bound", "beta"], as_index=False)
        .agg(
            n_dams=("dam_id", "nunique"),
            median_train_bias_pctcap=("train_bias", "median"),
            median_test_rmse_pctcap=("test_rmse", "median"),
            median_test_bias_pctcap=("test_bias", "median"),
            median_abs_test_bias_pctcap=("test_bias", lambda x: float(np.nanmedian(np.abs(x)))),
            mean_test_rmse_pctcap=("test_rmse", "mean"),
            mean_test_bias_pctcap=("test_bias", "mean"),
        )
        .sort_values(["bound", "beta"])
    )
    sweep["model"] = sweep["bound"].map(label_model)
    sweep = sweep[
        [
            "model",
            "bound",
            "beta",
            "n_dams",
            "median_train_bias_pctcap",
            "median_test_rmse_pctcap",
            "median_test_bias_pctcap",
            "median_abs_test_bias_pctcap",
            "mean_test_rmse_pctcap",
            "mean_test_bias_pctcap",
        ]
    ]
    write_table(
        sweep,
        "table_04_beta_sweep_surface",
        "Beta Sweep Surface",
        (
            "Median train bias and 2017+ test closure metrics for each tested release multiplier. "
            "The beta multiplier scales average outflow, weekly demand, and environmental flow together."
        ),
        "steyaert_bias_multiplier_experiment_20260613/per_dam_beta.csv",
        "Use for a detailed appendix table or to regenerate the beta-sweep figures.",
    )

    rows = []
    for bound in ["chronos", "starfit"]:
        sub = df[df["bound"] == bound].copy()
        base = sub[np.isclose(sub["beta"], 1.0)]
        train_cal = selected_train_calibration(df, bound)
        oracle = oracle_test_calibration(df, bound)
        gtab = sub.dropna(subset=["train_bias"]).groupby("beta", as_index=False)["train_bias"].median()
        global_beta = float(gtab.loc[gtab["train_bias"].abs().idxmin(), "beta"])
        global_sel = sub[np.isclose(sub["beta"], global_beta)]
        variants = [
            ("baseline_beta1", base, "No correction."),
            ("train_cal_per_dam", train_cal, "Per-dam beta chosen from pre-2017 bias only."),
            (
                "global_beta_all_dams_train_period",
                global_sel,
                "Single beta chosen from all available dams' pre-2017 median bias; useful diagnostic, not the clean holdout claim.",
            ),
            ("oracle_test_period", oracle, "Per-dam beta chosen from 2017+ test bias; leakage upper bound."),
        ]
        base_rmse = float(base["test_rmse"].median())
        base_abs_bias = float(np.nanmedian(np.abs(base["test_bias"])))
        for variant, sel, note in variants:
            if not len(sel):
                continue
            betas = sel["beta"].astype(float)
            rmse = float(sel["test_rmse"].median())
            bias = float(sel["test_bias"].median())
            abs_bias = float(np.nanmedian(np.abs(sel["test_bias"])))
            rows.append(
                {
                    "model": label_model(bound),
                    "variant": variant,
                    "n_dams": int(sel["dam_id"].nunique()),
                    "beta_modal": modal(betas),
                    "beta_median": float(betas.median()),
                    "beta_q25": float(betas.quantile(0.25)),
                    "beta_q75": float(betas.quantile(0.75)),
                    "median_test_rmse_pctcap": rmse,
                    "median_test_bias_pctcap": bias,
                    "median_abs_test_bias_pctcap": abs_bias,
                    "rmse_delta_vs_beta1_pctcap": rmse - base_rmse,
                    "abs_bias_delta_vs_beta1_pctcap": abs_bias - base_abs_bias,
                    "note": note,
                }
            )
    variants = pd.DataFrame(rows)
    write_table(
        variants,
        "table_03_per_dam_beta_variant_summary",
        "Per-Dam Beta Variant Summary",
        (
            "Diagnostic variants from the dam-level beta sweep. The oracle row is intentionally "
            "marked as leakage and should be described only as an upper bound on bias-removable error."
        ),
        "steyaert_bias_multiplier_experiment_20260613/per_dam_beta.csv",
        "Use for appendix detail on beta selection and leakage-safe versus leakage variants.",
    )
    return sweep, variants


def table_legacy_supporting() -> tuple[pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame]:
    release = None
    inflow = None
    if (RELEASE_REDUCTION / "beta_quantile_surface.csv").exists():
        release = read_csv(RELEASE_REDUCTION / "beta_quantile_surface.csv")
        write_table(
            release,
            "table_05_legacy_release_reduction_quantile_surface",
            "Legacy Release-Reduction Quantile Surface",
            (
                "Older diagnostic surface showing median RMSE percent capacity for combinations "
                "of Chronos quantile bounds and release multiplier beta."
            ),
            "release_reduction_experiment_20260613",
            "Use only as supporting/historical appendix evidence; the Steyaert beta outputs are cleaner.",
        )
    if (INFLOW_BIAS / "variant_summary.csv").exists():
        raw = read_csv(INFLOW_BIAS / "variant_summary.csv")
        rows = []
        for _, row in raw.iterrows():
            baseline = float(row["baseline"])
            perdam = float(row["perdam_alpha"])
            global_alpha = float(row["global_alpha"])
            rows.append(
                {
                    "bounds": row["bounds"],
                    "n_dams": int(row["n"]),
                    "baseline_rmse_pctcap": baseline,
                    "perdam_alpha_rmse_pctcap": perdam,
                    "global_alpha_rmse_pctcap": global_alpha,
                    "perdam_alpha_delta_pctcap": perdam - baseline,
                    "global_alpha_delta_pctcap": global_alpha - baseline,
                }
            )
        inflow = pd.DataFrame(rows)
        write_table(
            inflow,
            "table_06_legacy_inflow_bias_summary",
            "Legacy Inflow-Bias Summary",
            (
                "Earlier alpha/inflow-bias correction check. In these outputs, alpha variants "
                "generally did not improve RMSE, so they are useful mainly as negative evidence."
            ),
            "inflow_bias_experiment_20260613",
            "Use when noting that the outflow/loss correction was more promising than inflow scaling.",
        )

    balance_rows = []
    if (WATER_BALANCE / "summary.json").exists():
        data = json.loads((WATER_BALANCE / "summary.json").read_text(encoding="utf-8"))
        balance_rows.extend(
            [
                {
                    "metric": "n_dams_total",
                    "value": data["n_dams_total"],
                    "unit": "dams",
                    "interpretation": "Dams used for the ResOpsUS water-balance check.",
                },
                {
                    "metric": "median_IO_residual",
                    "value": data["balance_close_IO_median_pct_mo"],
                    "unit": "% capacity per month",
                    "interpretation": "(inflow - outflow) minus storage change; near zero means the observed fluxes mostly close.",
                },
                {
                    "metric": "mean_IO_residual",
                    "value": data["balance_close_IO_mean_pct_mo"],
                    "unit": "% capacity per month",
                    "interpretation": "Mean water-balance residual across dams.",
                },
                {
                    "metric": "dams_with_evaporation",
                    "value": data["n_dams_with_evaporation"],
                    "unit": "dams",
                    "interpretation": "Subset with reported evaporation.",
                },
                {
                    "metric": "evap_subset_IO_residual",
                    "value": data["evap_dams_resid_IO_median_pct_mo"],
                    "unit": "% capacity per month",
                    "interpretation": "Residual before adding reported evaporation.",
                },
                {
                    "metric": "evap_subset_IOE_residual",
                    "value": data["evap_dams_resid_IOE_median_pct_mo"],
                    "unit": "% capacity per month",
                    "interpretation": "Residual after adding reported evaporation; supports the loss-term explanation.",
                },
            ]
        )
    if (SOURCE_MISMATCH / "summary.json").exists():
        rows = json.loads((SOURCE_MISMATCH / "summary.json").read_text(encoding="utf-8"))
        for row in rows:
            balance_rows.append(
                {
                    "metric": f"storage_mismatch_{row['storage_record']}",
                    "value": row["median_dam_pct_mo"],
                    "unit": "% capacity per month",
                    "interpretation": f"Median monthly mismatch using {row['storage_record']} storage anchors; n={row['n_dams']} dams.",
                }
            )
    balance = pd.DataFrame(balance_rows)
    write_table(
        balance,
        "table_07_water_balance_context",
        "Water-Balance Context",
        (
            "Context for why beta is discussed as an omitted-loss/release diagnostic rather than "
            "as a replacement main model: ResOpsUS inflow-outflow mostly closes, and evaporation "
            "reduces the residual where it is reported."
        ),
        "water_balance_closure_20260616 and storage_source_mismatch_20260616",
        "Use in the short chapter discussion to motivate why beta belongs in limitations/appendix.",
    )
    return release, inflow, balance


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 160,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def save_fig(fig: plt.Figure, stem: str, caption: str, source: str, use: str) -> Path:
    path = FIG_DIR / f"{stem}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    record("figure", stem, path, caption, source, use)
    return path


def fig_beta075_before_after(summary: pd.DataFrame) -> None:
    labels = summary["model"].tolist()
    x = np.arange(len(labels))
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    colors = ["#64748B", "#2563EB"]
    axes[0].bar(x - width / 2, summary["rmse_beta1_pctcap"], width, label="beta=1", color=colors[0])
    axes[0].bar(x + width / 2, summary["rmse_beta075_pctcap"], width, label="beta=0.75 + reselected bounds", color=colors[1])
    axes[0].set_ylabel("median RMSE (% capacity)")
    axes[0].set_title("Closure RMSE")
    axes[0].set_xticks(x, labels, rotation=20, ha="right")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False)

    axes[1].bar(x - width / 2, summary["bias_beta1_pctcap"], width, label="beta=1", color=colors[0])
    axes[1].bar(x + width / 2, summary["bias_beta075_pctcap"], width, label="beta=0.75 + reselected bounds", color=colors[1])
    axes[1].axhline(0, color="#111827", lw=0.8)
    axes[1].set_ylabel("median signed bias (% capacity)")
    axes[1].set_title("Closure Bias")
    axes[1].set_xticks(x, labels, rotation=20, ha="right")
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("Corrected Outflow Diagnostic: Beta 0.75 With Bounds Re-Selected", y=1.04, fontsize=11)
    save_fig(
        fig,
        "fig_01_beta075_before_after_rmse_bias",
        "Before/after comparison for beta=0.75 with bounds re-selected under the faithful Steyaert rule.",
        "combined_satellite_validation_5yr_steyaert(_b75)",
        "Good first figure for the appendix or discussion chapter.",
    )


def fig_global_holdout(holdout: pd.DataFrame) -> None:
    labels = holdout["model"].tolist()
    x = np.arange(len(labels))
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))
    colors = ["#64748B", "#059669"]
    axes[0].bar(
        x - width / 2,
        holdout["holdout_rmse_beta1_mean"],
        width,
        yerr=holdout["holdout_rmse_beta1_sd"],
        capsize=3,
        label="held-out beta=1",
        color=colors[0],
    )
    axes[0].bar(
        x + width / 2,
        holdout["holdout_rmse_corrected_mean"],
        width,
        yerr=holdout["holdout_rmse_corrected_sd"],
        capsize=3,
        label="held-out corrected",
        color=colors[1],
    )
    axes[0].set_ylabel("mean split median RMSE (% capacity)")
    axes[0].set_title("Held-Out RMSE")
    axes[0].set_xticks(x, labels)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False)

    axes[1].bar(
        x - width / 2,
        holdout["holdout_bias_beta1_mean"],
        width,
        yerr=holdout["holdout_bias_beta1_sd"],
        capsize=3,
        label="held-out beta=1",
        color=colors[0],
    )
    axes[1].bar(
        x + width / 2,
        holdout["holdout_bias_corrected_mean"],
        width,
        yerr=holdout["holdout_bias_corrected_sd"],
        capsize=3,
        label="held-out corrected",
        color=colors[1],
    )
    axes[1].axhline(0, color="#111827", lw=0.8)
    axes[1].set_ylabel("mean split median bias (% capacity)")
    axes[1].set_title("Held-Out Bias")
    axes[1].set_xticks(x, labels)
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("Single Global Beta: 80/20 Dam Holdout", y=1.04, fontsize=11)
    save_fig(
        fig,
        "fig_02_global_beta_holdout",
        "Leakage-safe 80/20 dam holdout for a single global beta learned on pre-2017 bias.",
        "steyaert_global_beta_holdout_20260613",
        "Use to support claims about beta generalisation.",
    )


def fig_beta_sweep(sweep: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8), sharex=True)
    colors = {"chronos": "#2563EB", "starfit": "#DC2626"}
    for bound, group in sweep.groupby("bound"):
        group = group.sort_values("beta")
        label = label_model(bound)
        axes[0].plot(group["beta"], group["median_test_rmse_pctcap"], marker="o", label=label, color=colors.get(bound))
        axes[1].plot(group["beta"], group["median_test_bias_pctcap"], marker="o", label=label, color=colors.get(bound))
    axes[0].set_title("Median Test RMSE")
    axes[0].set_ylabel("% capacity")
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False)
    axes[1].set_title("Median Test Bias")
    axes[1].set_ylabel("% capacity")
    axes[1].axhline(0, color="#111827", lw=0.8)
    axes[1].grid(alpha=0.25)
    for ax in axes:
        ax.set_xlabel("release multiplier beta")
    fig.suptitle("Beta Sweep Trade-Off", y=1.04, fontsize=11)
    save_fig(
        fig,
        "fig_03_beta_sweep_tradeoff",
        "Trade-off between release multiplier beta, 2017+ RMSE, and signed storage-closure bias.",
        "steyaert_bias_multiplier_experiment_20260613/per_dam_beta.csv",
        "Useful appendix figure for showing the shape of the correction rather than only the chosen beta.",
    )


def fig_train_beta_distribution(variants: pd.DataFrame, per_dam: pd.DataFrame) -> None:
    train_rows = []
    for bound in ["chronos", "starfit"]:
        sel = selected_train_calibration(per_dam, bound)
        sel = sel.assign(model=label_model(bound))
        train_rows.append(sel)
    train = pd.concat(train_rows, ignore_index=True)
    betas = sorted(train["beta"].dropna().unique())
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    width = 0.018
    offsets = {"Chronos routed": -0.012, "STARFIT": 0.012}
    colors = {"Chronos routed": "#2563EB", "STARFIT": "#DC2626"}
    for model, group in train.groupby("model"):
        counts = group["beta"].value_counts().reindex(betas, fill_value=0).sort_index()
        ax.bar(np.array(betas) + offsets.get(model, 0), counts.values, width=width, label=model, color=colors.get(model))
    ax.set_xlabel("pre-2017 train-calibrated beta")
    ax.set_ylabel("number of dams")
    ax.set_title("Per-Dam Beta Selected From Training Bias")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    save_fig(
        fig,
        "fig_04_train_calibrated_beta_distribution",
        "Distribution of per-dam beta values selected using only pre-2017 closure bias.",
        "steyaert_bias_multiplier_experiment_20260613/per_dam_beta.csv",
        "Use if you want to show that beta is not naturally one fixed physical constant per reservoir.",
    )


def fig_per_reservoir_change_distribution() -> None:
    base = read_csv(UNCORRECTED / "combined_per_reservoir.csv")
    corr = read_csv(BETA075 / "combined_per_reservoir.csv")
    merged = base.merge(corr, on=["dam_id", "product"], suffixes=("_beta1", "_beta075"))
    rows = []
    for key in ["chronos_routed", "starfit", "rf_starfit"]:
        c0 = f"{key}_rmse_pctcap_beta1"
        c1 = f"{key}_rmse_pctcap_beta075"
        b0 = f"{key}_bias_pctcap_beta1"
        b1 = f"{key}_bias_pctcap_beta075"
        valid = merged[[c0, c1, b0, b1]].apply(pd.to_numeric, errors="coerce")
        valid = valid.dropna()
        for _, row in valid.iterrows():
            rows.append(
                {
                    "model": label_model(key),
                    "rmse_delta_pctcap": row[c1] - row[c0],
                    "abs_bias_delta_pctcap": abs(row[b1]) - abs(row[b0]),
                }
            )
    change = pd.DataFrame(rows)
    write_table(
        change.groupby("model", as_index=False).agg(
            n_dams=("rmse_delta_pctcap", "size"),
            median_rmse_delta_pctcap=("rmse_delta_pctcap", "median"),
            q25_rmse_delta_pctcap=("rmse_delta_pctcap", lambda x: float(np.quantile(x, 0.25))),
            q75_rmse_delta_pctcap=("rmse_delta_pctcap", lambda x: float(np.quantile(x, 0.75))),
            median_abs_bias_delta_pctcap=("abs_bias_delta_pctcap", "median"),
            share_rmse_improved=("rmse_delta_pctcap", lambda x: float(np.mean(np.array(x) < 0))),
        ),
        "table_08_per_reservoir_beta075_change_distribution",
        "Per-Reservoir Beta 0.75 Change Distribution",
        (
            "Distribution summary of per-reservoir RMSE and absolute-bias changes after beta=0.75 "
            "and bound re-selection. Negative deltas mean improvement."
        ),
        "combined_per_reservoir.csv from beta=1 and beta=0.75 runs",
        "Use if you want to discuss whether gains are broad or driven by a few dams.",
    )

    models = ["Chronos routed", "STARFIT", "RF-STARFIT"]
    data = [change[change["model"] == m]["rmse_delta_pctcap"].to_numpy() for m in models]
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    bp = ax.boxplot(data, tick_labels=models, showfliers=False, patch_artist=True)
    for patch, color in zip(bp["boxes"], ["#2563EB", "#DC2626", "#7C3AED"]):
        patch.set(facecolor=color, alpha=0.35)
    ax.axhline(0, color="#111827", lw=0.8)
    ax.set_ylabel("RMSE delta (% capacity), beta0.75 - beta1")
    ax.set_title("Per-Reservoir RMSE Change After Corrected Outflow")
    ax.grid(axis="y", alpha=0.25)
    save_fig(
        fig,
        "fig_05_per_reservoir_rmse_change_distribution",
        "Per-reservoir distribution of RMSE changes after beta=0.75 and bound re-selection; negative is better.",
        "combined_per_reservoir.csv from beta=1 and beta=0.75 runs",
        "Useful for selecting appendix evidence about robustness across reservoirs.",
    )


def fig_legacy_release_surface(release: pd.DataFrame | None) -> None:
    if release is None:
        return
    df = release.copy()
    beta_cols = [c for c in df.columns if c != "bounds"]
    matrix = df[beta_cols].apply(pd.to_numeric, errors="coerce").to_numpy()
    fig, ax = plt.subplots(figsize=(7.8, 4.5))
    im = ax.imshow(matrix, aspect="auto", cmap="viridis_r")
    ax.set_xticks(np.arange(len(beta_cols)), beta_cols)
    ax.set_yticks(np.arange(len(df)), df["bounds"].tolist())
    ax.set_xlabel("release multiplier beta")
    ax.set_title("Legacy Release-Reduction Surface: Median RMSE (% capacity)")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i, j]:.1f}", ha="center", va="center", color="white" if matrix[i, j] > np.nanmedian(matrix) else "#111827", fontsize=7)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("RMSE % capacity")
    save_fig(
        fig,
        "fig_06_legacy_release_reduction_surface",
        "Earlier beta-by-quantile surface; lower values indicate better monthly closure.",
        "release_reduction_experiment_20260613",
        "Optional supporting appendix figure; superseded by the cleaner Steyaert beta package.",
    )


def fig_legacy_inflow(inflow: pd.DataFrame | None) -> None:
    if inflow is None:
        return
    df = inflow.copy()
    keep = df[df["bounds"].isin(["chronos_q95_97", "starfit", "chronos_q80_99", "chronos_q90_97"])].copy()
    labels = keep["bounds"].tolist()
    x = np.arange(len(labels))
    width = 0.25
    fig, ax = plt.subplots(figsize=(8.3, 3.9))
    ax.bar(x - width, keep["baseline_rmse_pctcap"], width, label="baseline", color="#64748B")
    ax.bar(x, keep["perdam_alpha_rmse_pctcap"], width, label="per-dam alpha", color="#F97316")
    ax.bar(x + width, keep["global_alpha_rmse_pctcap"], width, label="global alpha", color="#059669")
    ax.set_xticks(x, labels, rotation=25, ha="right")
    ax.set_ylabel("median RMSE (% capacity)")
    ax.set_title("Legacy Inflow-Bias Check")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    save_fig(
        fig,
        "fig_07_legacy_inflow_bias_variants",
        "Earlier inflow-bias alpha variants generally did not improve RMSE.",
        "inflow_bias_experiment_20260613",
        "Optional negative-evidence figure for the appendix.",
    )


def fig_extract_brief_example() -> None:
    if not BRIEF.exists():
        return
    text = BRIEF.read_text(encoding="utf-8", errors="ignore")
    match = re.search(r"<img src='data:image/png;base64,([^']+)' alt='example reservoir operating bounds", text)
    if not match:
        return
    data = base64.b64decode(match.group(1))
    out = FIG_DIR / "fig_08_bounds_shift_example_from_brief.png"
    out.write_bytes(data)
    record(
        "figure",
        "fig_08_bounds_shift_example_from_brief",
        out,
        "Example reservoir operating band before and after the beta=0.75 correction, extracted from the supervisor brief.",
        "steyaert_supervisor_brief_20260613/chronos_bounds_brief.html",
        "Use as an intuitive appendix figure showing why the correction changes the selected Chronos bound.",
    )


def html_table(df: pd.DataFrame, max_rows: int | None = None) -> str:
    show = df if max_rows is None else df.head(max_rows)
    display = show.copy()
    for col in display.columns:
        display[col] = display[col].map(fmt_value)
    return display.to_html(index=False, escape=False, classes="data")


def write_html(tables: dict[str, pd.DataFrame]) -> None:
    figures = [entry for entry in GENERATED if entry["kind"] == "figure"]
    table_csvs = [entry for entry in GENERATED if entry["kind"] == "table"]
    figure_cards = "\n".join(
        f"""
        <section class="asset">
          <h3>{entry['name']}</h3>
          <a href="{entry['file']}"><img src="{entry['file']}" alt="{entry['caption']}"></a>
          <p>{entry['caption']}</p>
          <p class="meta"><b>Source:</b> {entry['source']}<br><b>Suggested use:</b> {entry['suggested_use']}</p>
        </section>
        """
        for entry in figures
    )
    table_list = "\n".join(
        f"<li><a href='{entry['file']}'>{entry['name']}</a> - {entry['caption']}</li>"
        for entry in table_csvs
    )
    css = """
    body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif;max-width:1120px;margin:28px auto;
    padding:0 24px;color:#172033;line-height:1.55;background:#fff}
    h1{font-size:28px;margin-bottom:8px} h2{margin-top:34px;border-bottom:1px solid #dbe3ef;padding-bottom:6px}
    h3{font-size:17px;margin-bottom:8px}.note{background:#f6f8fb;border-left:4px solid #2563eb;padding:12px 14px;margin:18px 0}
    table.data{border-collapse:collapse;width:100%;font-size:13px;margin:12px 0 22px}
    table.data th{background:#1f3b73;color:white;text-align:left;padding:7px 8px}
    table.data td{border:1px solid #d9e2ef;padding:6px 8px;vertical-align:top}
    table.data tr:nth-child(even){background:#f8fafc}
    .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(430px,1fr));gap:24px}
    .asset{border:1px solid #d9e2ef;border-radius:6px;padding:14px;background:#fff}
    .asset img{width:100%;height:auto;border:1px solid #e6edf7}
    .meta{font-size:12.5px;color:#536174}.small{font-size:13px;color:#536174}
    code{background:#eef2f7;padding:1px 4px;border-radius:3px}
    """
    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Corrected Outflow Appendix Package</title>
  <style>{css}</style>
</head>
<body>
  <h1>Corrected Outflow / Beta Appendix Package</h1>
  <p class="small">Generated {datetime.now().strftime('%Y-%m-%d %H:%M')} from existing validation outputs. This folder is separate from the thesis and from the main rerun package.</p>

  <div class="note">
    <b>Interpretation:</b> beta is a diagnostic release/loss multiplier. In the Steyaert runs it scales average outflow,
    weekly demand, and environmental flow together. The cleanest evidence is the 80/20 dam holdout; the beta=0.75
    re-selected-bounds run is the easiest before/after result to show in the appendix.
  </div>

  <h2>Short Chapter Use</h2>
  <p>A compact structure would be: (1) the scalar point model lacks evaporation/seepage while the full PCR-GLOBWB water
  balance contains loss terms, (2) ResOpsUS inflow-outflow nearly closes but small residual losses can push Chronos bounds
  high, (3) beta=0.75 or a learned global beta improves RMSE modestly and changes the selected bounds, especially for
  Sentinel-2, and (4) because beta is fitted, keep it as a discussion/appendix diagnostic rather than the headline model.</p>

  <h2>Main Tables</h2>
  <h3>Beta 0.75 With Bounds Re-Selected</h3>
  {html_table(tables['beta075'])}
  <h3>Global Beta Holdout</h3>
  {html_table(tables['holdout'])}
  <h3>Water-Balance Context</h3>
  {html_table(tables['balance'])}

  <h2>Figures</h2>
  <div class="grid">
  {figure_cards}
  </div>

  <h2>All Table Files</h2>
  <ul>{table_list}</ul>

  <h2>Reproducibility</h2>
  <p>Run <code>py corrected_outflow_appendix_package_20260620/code_used/make_corrected_outflow_appendix.py</code>
  from <code>{PROJECT_DIR}</code>. Source CSV/JSON outputs are copied into <code>source_outputs/</code>, and source
  scripts are copied into <code>code_used/source_scripts_snapshot/</code>.</p>
</body>
</html>
"""
    out = PACKAGE_DIR / "CORRECTED_OUTFLOW_APPENDIX.html"
    out.write_text(html, encoding="utf-8")
    record(
        "html",
        "Corrected Outflow Appendix HTML",
        out,
        "Browseable index of the corrected-outflow/beta figures, tables, and provenance.",
        "generated from this package",
        "Open this first when deciding which appendix materials to paste into the report.",
    )


def write_readme() -> None:
    lines = [
        "# Corrected Outflow Appendix Package",
        "",
        "This folder is a separate evidence bundle for the beta/corrected-outflow diagnostics.",
        "It does not modify the thesis or the main Steyaert rerun package.",
        "",
        "## What Is Here",
        "",
        "- `CORRECTED_OUTFLOW_APPENDIX.html`: browseable overview with the main tables and all figures.",
        "- `tables/`: CSV and Markdown versions of the appendix-ready tables.",
        "- `figures/`: PNG figures for the corrected-outflow discussion and optional appendix.",
        "- `source_outputs/`: copied source CSV/JSON/HTML outputs used to generate the package.",
        "- `code_used/make_corrected_outflow_appendix.py`: reproducible generator for this folder.",
        "- `code_used/source_scripts_snapshot/`: source script snapshots for the upstream experiments.",
        "",
        "## Main Interpretation",
        "",
        "Beta is a diagnostic release/loss multiplier. In the Steyaert beta experiment it scales",
        "average outflow, weekly demand, and environmental flow together. It should be described",
        "as an omitted-loss/release-scaling sensitivity test, not as the headline model.",
        "",
        "Best figures to consider first:",
        "",
        "- `figures/fig_01_beta075_before_after_rmse_bias.png` for the simple beta=0.75 before/after result.",
        "- `figures/fig_02_global_beta_holdout.png` for the leakage-safe global-beta evidence.",
        "- `figures/fig_08_bounds_shift_example_from_brief.png` for an intuitive bound-shift example.",
        "",
        "Best tables to consider first:",
        "",
        "- `tables/table_01_beta075_reselected_bounds_summary.csv`",
        "- `tables/table_02_global_beta_holdout.csv`",
        "- `tables/table_07_water_balance_context.csv`",
        "",
        "## Regenerate",
        "",
        "From the repository root:",
        "",
        "```powershell",
        "py corrected_outflow_appendix_package_20260620/code_used/make_corrected_outflow_appendix.py",
        "```",
        "",
        "The script uses existing validation outputs; it does not rerun the heavy simulation experiments.",
        "",
    ]
    (PACKAGE_DIR / "README.md").write_text("\n".join(lines), encoding="utf-8")
    record(
        "readme",
        "Package README",
        PACKAGE_DIR / "README.md",
        "Human-readable overview of the corrected-outflow appendix package.",
        "generated from this package",
        "Start here for folder contents and recommended assets.",
    )


def write_manifest() -> None:
    index_path = PACKAGE_DIR / "TABLE_FIGURE_INDEX.csv"
    record(
        "index",
        "Table/Figure Index",
        index_path,
        "CSV index of every generated table, figure, and overview file.",
        "generated from this package",
        "Use for quickly referencing code/result files from the report appendix.",
    )
    manifest_path = PACKAGE_DIR / "manifest.json"
    record(
        "manifest",
        "Package Manifest",
        manifest_path,
        "JSON manifest listing package inputs and generated assets.",
        "generated from this package",
        "Use for reproducibility notes if you publish the appendix package.",
    )
    index = pd.DataFrame(GENERATED)
    index.to_csv(index_path, index=False)
    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "package_dir": str(PACKAGE_DIR),
        "project_dir": str(PROJECT_DIR),
        "source_outputs": {
            "uncorrected": str(UNCORRECTED),
            "beta075_reselected": str(BETA075),
            "beta_sweep": str(BETA_SWEEP),
            "global_holdout": str(HOLDOUT),
            "release_reduction_legacy": str(RELEASE_REDUCTION),
            "inflow_bias_legacy": str(INFLOW_BIAS),
            "brief": str(BRIEF),
            "water_balance": str(WATER_BALANCE),
            "source_mismatch": str(SOURCE_MISMATCH),
        },
        "generated_assets": GENERATED,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    ensure_dirs()
    setup_style()
    copy_inputs_and_scripts()
    beta075 = table_beta075_summary()
    holdout = table_global_holdout()
    sweep, variants = table_per_dam_beta_variants()
    release, inflow, balance = table_legacy_supporting()

    per_dam = read_csv(BETA_SWEEP / "per_dam_beta.csv")
    fig_beta075_before_after(beta075)
    fig_global_holdout(holdout)
    fig_beta_sweep(sweep)
    fig_train_beta_distribution(variants, per_dam)
    fig_per_reservoir_change_distribution()
    fig_legacy_release_surface(release)
    fig_legacy_inflow(inflow)
    fig_extract_brief_example()

    write_html({"beta075": beta075, "holdout": holdout, "balance": balance})
    write_readme()
    write_manifest()
    print(f"Wrote corrected-outflow appendix package to {PACKAGE_DIR}")


if __name__ == "__main__":
    main()
