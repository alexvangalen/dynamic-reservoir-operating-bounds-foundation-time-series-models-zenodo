"""Build figures for the foundation-model screening report.

Reads the outputs of foundation_model_screening.py and writes PNGs into the
same run directory. Usage:

  py chronos2/build_screening_figures.py --run-id foundation_model_screening_20260609
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]

MODEL_ORDER = ["chronos2", "bolt", "moirai", "climatology"]
MODEL_COLORS = {
    "chronos2": "#1f77b4",
    "bolt": "#e8821a",
    "moirai": "#2ca02c",
    "climatology": "#7f7f7f",
}

plt.rcParams.update({
    "figure.dpi": 130,
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
})


def model_label(manifest: dict, model: str) -> str:
    return manifest.get("model_labels", {}).get(model, model)


def fig_wql_by_model(per_dam: pd.DataFrame, manifest: dict, out: Path) -> None:
    models = [m for m in MODEL_ORDER if m in per_dam["model"].unique()]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    rng = np.random.default_rng(42)
    for i, model in enumerate(models):
        vals = per_dam.loc[per_dam["model"] == model, "wql"]
        ax.barh(i, vals.median(), color=MODEL_COLORS[model], alpha=0.85, height=0.6, zorder=2)
        jitter = rng.uniform(-0.16, 0.16, len(vals))
        ax.scatter(vals, np.full(len(vals), i) + jitter, color="black", s=14, alpha=0.55, zorder=3)
        ax.text(vals.median() + 0.002, i, f" {vals.median():.3f}", va="center", fontsize=9, fontweight="bold")
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([model_label(manifest, m) for m in models])
    ax.invert_yaxis()
    ax.set_xlabel("Weighted quantile loss (lower is better)")
    ax.set_title("Zero-shot probabilistic skill on weekly storage fraction\n"
                 "(bar = median across dams, dots = individual dams)")
    fig.tight_layout()
    fig.savefig(out / "fig_wql_by_model.png", bbox_inches="tight")
    plt.close(fig)


def fig_skill_vs_climatology(per_dam: pd.DataFrame, manifest: dict, out: Path) -> None:
    pivot = per_dam.pivot_table(index="dam_name", columns="model", values="wql")
    if "climatology" not in pivot.columns:
        return
    models = [m for m in MODEL_ORDER if m in pivot.columns and m != "climatology"]
    skill = pd.DataFrame({m: 1.0 - pivot[m] / pivot["climatology"] for m in models})
    skill = skill.sort_values(models[0], ascending=False)
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    x = np.arange(len(skill))
    width = 0.8 / len(models)
    for k, model in enumerate(models):
        ax.bar(x + (k - (len(models) - 1) / 2) * width, skill[model] * 100, width,
               label=model_label(manifest, model), color=MODEL_COLORS[model], alpha=0.9)
    ax.axhline(0, color="black", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(skill.index, rotation=35, ha="right", fontsize=8.5)
    ax.set_ylabel("WQL skill vs seasonal climatology (%)")
    ax.set_title("Per-reservoir skill relative to the seasonal-climatology baseline\n"
                 "(positive = model beats per-epiweek historical quantiles)")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig_skill_vs_climatology.png", bbox_inches="tight")
    plt.close(fig)


def fig_horizon_curves(window_metrics: pd.DataFrame, manifest: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    for model in [m for m in MODEL_ORDER if m in window_metrics["model"].unique()]:
        rows = window_metrics[window_metrics["model"] == model]
        curves = np.stack([json.loads(s) for s in rows["ql_by_horizon"]])
        mean_curve = curves.mean(axis=0)
        ax.plot(np.arange(1, len(mean_curve) + 1), mean_curve,
                label=model_label(manifest, model), color=MODEL_COLORS[model], lw=2)
    ax.set_xlabel("Forecast horizon (weeks ahead)")
    ax.set_ylabel("Mean quantile loss (storage % points)")
    ax.set_title("Error growth with lead time")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig_horizon_curves.png", bbox_inches="tight")
    plt.close(fig)


def fig_coverage_width(per_dam: pd.DataFrame, manifest: dict, out: Path) -> None:
    models = [m for m in MODEL_ORDER if m in per_dam["model"].unique()]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    cov = [per_dam.loc[per_dam["model"] == m, "coverage_80"].median() for m in models]
    wid = [per_dam.loc[per_dam["model"] == m, "width_80_pct"].median() for m in models]
    labels = [model_label(manifest, m) for m in models]
    colors = [MODEL_COLORS[m] for m in models]
    axes[0].bar(labels, np.array(cov) * 100, color=colors, alpha=0.9)
    axes[0].axhline(80, color="black", ls="--", lw=1.2, label="nominal 80%")
    axes[0].set_ylabel("Empirical coverage of q10–q90 (%)")
    axes[0].set_title("Interval calibration")
    axes[0].legend(frameon=False, fontsize=9)
    axes[0].tick_params(axis="x", rotation=20)
    axes[1].bar(labels, wid, color=colors, alpha=0.9)
    axes[1].set_ylabel("Mean q10–q90 width (storage % points)")
    axes[1].set_title("Interval sharpness (narrower = sharper)")
    axes[1].tick_params(axis="x", rotation=20)
    for ax in axes:
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out / "fig_coverage_width.png", bbox_inches="tight")
    plt.close(fig)


def fig_fan_charts(fans: pd.DataFrame, manifest: dict, out: Path) -> None:
    for dam_id, dam_frame in fans.groupby("dam_id"):
        models = [m for m in MODEL_ORDER if m in dam_frame["model"].unique()]
        fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.2), sharex=True, sharey=True)
        dam_name = dam_frame["dam_name"].iloc[0]
        for ax, model in zip(axes.ravel(), models):
            rows = dam_frame[dam_frame["model"] == model].sort_values("date")
            dates = pd.to_datetime(rows["date"])
            ax.fill_between(dates, rows["q10"], rows["q90"], color=MODEL_COLORS[model],
                            alpha=0.25, label="q10–q90")
            ax.fill_between(dates, rows["q30"], rows["q70"], color=MODEL_COLORS[model], alpha=0.40)
            ax.plot(dates, rows["q50"], color=MODEL_COLORS[model], lw=1.8, label="median")
            ax.plot(dates, rows["observed"], color="black", lw=1.4, ls="--", label="observed")
            ax.set_title(model_label(manifest, model), fontsize=10)
            ax.tick_params(axis="x", rotation=30, labelsize=8)
        axes[0, 0].set_ylabel("Storage (% capacity)")
        axes[1, 0].set_ylabel("Storage (% capacity)")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
        fig.suptitle(f"52-week zero-shot storage forecast — {dam_name} (first 2010 origin)",
                     fontsize=12)
        fig.tight_layout(rect=[0, 0.05, 1, 1])
        fig.savefig(out / f"fig_fan_{dam_id}.png", bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="foundation_model_screening_20260609")
    args = parser.parse_args()
    run_dir = PROJECT_DIR / "validation_outputs" / args.run_id
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    window_metrics = pd.read_csv(run_dir / "window_metrics.csv")
    per_dam = pd.read_csv(run_dir / "per_dam_metrics.csv")
    fans = pd.read_csv(run_dir / "example_forecasts.csv")

    fig_wql_by_model(per_dam, manifest, run_dir)
    fig_skill_vs_climatology(per_dam, manifest, run_dir)
    fig_horizon_curves(window_metrics, manifest, run_dir)
    fig_coverage_width(per_dam, manifest, run_dir)
    fig_fan_charts(fans, manifest, run_dir)
    print(f"Figures written to {run_dir}")


if __name__ == "__main__":
    main()
