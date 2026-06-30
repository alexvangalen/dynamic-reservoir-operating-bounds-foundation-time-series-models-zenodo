"""Evaluate static-feature Chronos bounds with monthly satellite closure.

The original static-feature ablation was scored with the ResOpsUS outflow
validation metrics. This script reuses those already generated weekly bounds
and scores them with the corrected-outflow appendix's monthly setting:
simulated storage just before each monthly GloLakes reset versus the observed
monthly satellite storage.

Two release settings are written separately:
  - beta = 1.00
  - beta = 0.75

Outputs:
  corrected_outflow_appendix_package_20260620/static_feature_monthly_screening/

Run from the repository root:
  py corrected_outflow_appendix_package_20260620/code_used/make_static_feature_monthly_screening.py
"""
from __future__ import annotations

import dataclasses
import html
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PACKAGE_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = PACKAGE_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from resopsus_outflow_validation.combined_satellite_validation import rebase
from resopsus_outflow_validation.glolakes_monthly_resopsus_validation import (
    load_glolakes_monthly_storage,
    simulate_reservoir_with_glolakes_monthly_storage,
)
from resopsus_outflow_validation.observations import read_resopsus_observations, validation_context
from resopsus_outflow_validation.paths import OUTPUT_ROOT, RF_DIR
from resopsus_outflow_validation.sentinel2_effcap_closure import PARAMS_BY_PRODUCT


STATIC_RUN = OUTPUT_ROOT / "resopsus_static_feature_ablation_58_20260528"
OUT_DIR = PACKAGE_DIR / "static_feature_monthly_screening"
FIG_DIR = OUT_DIR / "figures"
TABLE_DIR = OUT_DIR / "tables"
HTML_PATH = PACKAGE_DIR / "CORRECTED_OUTFLOW_APPENDIX.html"
INDEX_PATH = PACKAGE_DIR / "TABLE_FIGURE_INDEX.csv"
README_PATH = PACKAGE_DIR / "README.md"

CUTOFF = "2010-01-01"
SPLIT = pd.Timestamp("2017-01-01")
BETAS = [1.0, 0.75]
MIN_VALIDATION_DAYS = 3650
POINT_MODEL = "steyaert"

MODEL_ORDER = [
    "chronos_calendar_q20_95",
    "chronos_minimal_static_q20_95",
    "chronos_full_static_q20_95",
    "chronos_full_static_shuffled_q20_95",
    "chronos_calendar_cross_q20_95",
    "chronos_minimal_static_cross_q20_95",
    "chronos_full_static_cross_q20_95",
    "hist_q30_75",
]
MODEL_LABELS = {
    "chronos_calendar_q20_95": "Calendar only",
    "chronos_minimal_static_q20_95": "Minimal static",
    "chronos_full_static_q20_95": "Full static",
    "chronos_full_static_shuffled_q20_95": "Full static shuffled",
    "chronos_calendar_cross_q20_95": "Calendar + cross-learning",
    "chronos_minimal_static_cross_q20_95": "Minimal static + cross-learning",
    "chronos_full_static_cross_q20_95": "Full static + cross-learning",
    "hist_q30_75": "Historical q30/q75",
}
MODEL_COLORS = {
    "chronos_calendar_q20_95": "#087F5B",
    "chronos_minimal_static_q20_95": "#0E7490",
    "chronos_full_static_q20_95": "#B54708",
    "chronos_full_static_shuffled_q20_95": "#A855F7",
    "chronos_calendar_cross_q20_95": "#2563EB",
    "chronos_minimal_static_cross_q20_95": "#3B82F6",
    "chronos_full_static_cross_q20_95": "#7C3AED",
    "hist_q30_75": "#667085",
}


def ensure_dirs() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)


def rel(path: Path) -> str:
    return path.resolve().relative_to(PACKAGE_DIR.resolve()).as_posix()


def beta_tag(beta: float) -> str:
    return f"beta{int(round(beta * 100)):03d}"


def fmt(value: float, decimals: int = 2) -> str:
    if pd.isna(value):
        return ""
    return f"{float(value):.{decimals}f}"


def model_label(model_name: str) -> str:
    return MODEL_LABELS.get(model_name, str(model_name).replace("_", " ").title())


def load_product_ids() -> dict[str, set[int]]:
    ids: dict[str, set[int]] = {}
    for product, params_file in PARAMS_BY_PRODUCT.items():
        params = pd.read_csv(RF_DIR / params_file)
        hydro_col = [col for col in params.columns if "hydro" in col.lower()][0]
        ids[product] = set(pd.to_numeric(params[hydro_col], errors="coerce").dropna().astype(int))
    return ids


def choose_product(hylak_id: int, product_ids: dict[str, set[int]]) -> str:
    if int(hylak_id) in product_ids.get("icesat2", set()):
        return "icesat2"
    return "sentinel2"


def load_monthly_cache(selected: pd.DataFrame, product_ids: dict[str, set[int]]) -> dict[str, pd.DataFrame]:
    hylaks = selected["Hylak_id"].astype(int).tolist()
    cache: dict[str, pd.DataFrame] = {}
    for product in ["sentinel2", "icesat2"]:
        product_hylaks = [h for h in hylaks if h in product_ids.get(product, set())]
        if not product_hylaks:
            cache[product] = pd.DataFrame(columns=["hydrolakes_id", "date", "glolakes_storage_mcm", "glolakes_storage_m3"])
            continue
        monthly = load_glolakes_monthly_storage(product, product_hylaks, start_date=CUTOFF)
        monthly["date"] = pd.to_datetime(monthly["date"])
        monthly["glolakes_storage_m3"] = monthly["glolakes_storage_mcm"] * 1e6
        cache[product] = monthly
    return cache


def adjusted_context(context, beta: float):
    if np.isclose(beta, 1.0):
        return context
    return dataclasses.replace(
        context,
        average_outflow_m3_day=context.average_outflow_m3_day * beta,
        demand_by_week_m3_day=context.demand_by_week_m3_day * beta,
    )


def evaluate_beta(
    *,
    selected: pd.DataFrame,
    bounds: pd.DataFrame,
    monthly_cache: dict[str, pd.DataFrame],
    product_ids: dict[str, set[int]],
    beta: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    skipped: list[dict[str, object]] = []

    for row_index, row in enumerate(selected.itertuples(index=False), 1):
        dam_id = int(row.DAM_ID)
        hylak_id = int(row.Hylak_id)
        cap_meta = float(row.capacity_m3)
        product = choose_product(hylak_id, product_ids)
        monthly = monthly_cache[product]
        monthly = monthly[monthly["hydrolakes_id"].astype(int) == hylak_id][
            ["date", "glolakes_storage_m3", "glolakes_storage_mcm"]
        ].copy()
        if monthly.empty:
            skipped.append({"dam_id": dam_id, "product": product, "model_name": "", "reason": "missing_monthly_storage"})
            continue
        pre = monthly.loc[monthly["date"] < SPLIT, "glolakes_storage_m3"].to_numpy(dtype=float)
        pre = pre[np.isfinite(pre) & (pre >= 0)]
        if pre.size < 12:
            skipped.append({"dam_id": dam_id, "product": product, "model_name": "", "reason": "insufficient_pre2017_months"})
            continue
        cap_eff = max(float(np.percentile(pre, 99)), 1.0)

        obs = read_resopsus_observations(dam_id)
        context, reason = validation_context(
            obs,
            cutoff_date=CUTOFF,
            min_training_days=365,
            min_validation_days=MIN_VALIDATION_DAYS,
        )
        if context is None:
            skipped.append({"dam_id": dam_id, "product": product, "model_name": "", "reason": reason or "missing_context"})
            continue
        context = adjusted_context(context, beta)

        for model_name in MODEL_ORDER:
            model_bounds = bounds[
                (bounds["model_name"] == model_name)
                & (bounds["dam_id"].astype(int) == dam_id)
            ].copy()
            if len(model_bounds) != 52:
                skipped.append(
                    {
                        "dam_id": dam_id,
                        "product": product,
                        "model_name": model_name,
                        "reason": f"missing_52_bounds:{len(model_bounds)}",
                    }
                )
                continue
            weekly = rebase(model_bounds, cap_meta=cap_meta, cap_eff=cap_eff)
            sim = simulate_reservoir_with_glolakes_monthly_storage(
                context.validation,
                weekly,
                monthly,
                context,
                dam_id=dam_id,
                capacity_m3=cap_eff,
                use_code=int(row.use_code),
                model_name=model_name,
                point_model=POINT_MODEL,
                use_category=str(row.use_category),
            )
            if sim.empty:
                skipped.append({"dam_id": dam_id, "product": product, "model_name": model_name, "reason": "empty_simulation"})
                continue
            sim["date"] = pd.to_datetime(sim["date"])
            checks = sim[
                (sim["storage_state_source"] == "glolakes_monthly")
                & sim["simulated_storage_before_reset_m3"].notna()
                & sim["glolakes_reset_storage_m3"].notna()
                & (sim["date"] >= SPLIT)
            ].copy()
            if len(checks) < 3:
                skipped.append({"dam_id": dam_id, "product": product, "model_name": model_name, "reason": "too_few_reset_checks"})
                continue
            err = (
                checks["simulated_storage_before_reset_m3"].to_numpy(dtype=float)
                - checks["glolakes_reset_storage_m3"].to_numpy(dtype=float)
            )
            err_pct = err / cap_meta * 100.0
            rows.append(
                {
                    "beta": beta,
                    "dam_id": dam_id,
                    "dam_name": str(row.DAM_NAME),
                    "hylak_id": hylak_id,
                    "product": product,
                    "model_name": model_name,
                    "model_label": model_label(model_name),
                    "cap_eff_mcm": cap_eff / 1e6,
                    "monthly_checks": int(len(checks)),
                    "rmse_pctcap": float(np.sqrt(np.mean(err_pct**2))),
                    "mae_pctcap": float(np.mean(np.abs(err_pct))),
                    "bias_pctcap": float(np.mean(err_pct)),
                    "median_abs_error_pctcap": float(np.median(np.abs(err_pct))),
                    "p90_abs_error_pctcap": float(np.percentile(np.abs(err_pct), 90)),
                }
            )
        if row_index % 20 == 0:
            print(f"  beta={beta:.2f}: {row_index}/{len(selected)} dams")

    per_dam = pd.DataFrame(rows)
    skipped_df = pd.DataFrame(skipped, columns=["dam_id", "product", "model_name", "reason"])
    if per_dam.empty:
        return per_dam, pd.DataFrame(), skipped_df

    calendar = per_dam[per_dam["model_name"] == "chronos_calendar_q20_95"][
        ["dam_id", "rmse_pctcap"]
    ].rename(columns={"rmse_pctcap": "calendar_rmse_pctcap"})
    with_delta = per_dam.merge(calendar, on="dam_id", how="left")
    with_delta["paired_delta_vs_calendar_pctcap"] = with_delta["rmse_pctcap"] - with_delta["calendar_rmse_pctcap"]

    summary_rows: list[dict[str, object]] = []
    for model_name in MODEL_ORDER:
        group = with_delta[with_delta["model_name"] == model_name].copy()
        if group.empty:
            continue
        summary_rows.append(
            {
                "beta": beta,
                "model_name": model_name,
                "model_label": model_label(model_name),
                "n_dams": int(group["dam_id"].nunique()),
                "median_rmse_pctcap": float(group["rmse_pctcap"].median()),
                "mean_rmse_pctcap": float(group["rmse_pctcap"].mean()),
                "median_mae_pctcap": float(group["mae_pctcap"].median()),
                "median_bias_pctcap": float(group["bias_pctcap"].median()),
                "mean_bias_pctcap": float(group["bias_pctcap"].mean()),
                "median_abs_error_pctcap": float(group["median_abs_error_pctcap"].median()),
                "median_p90_abs_error_pctcap": float(group["p90_abs_error_pctcap"].median()),
                "median_paired_delta_vs_calendar_pctcap": float(group["paired_delta_vs_calendar_pctcap"].median()),
                "dams_better_than_calendar": int((group["paired_delta_vs_calendar_pctcap"] < 0).sum()),
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values("median_rmse_pctcap").reset_index(drop=True)
    summary = add_summary_deltas(summary)
    return with_delta, summary, skipped_df


def add_summary_deltas(summary: pd.DataFrame) -> pd.DataFrame:
    frame = summary.copy()
    calendar = frame[frame["model_name"] == "chronos_calendar_q20_95"]
    if not calendar.empty:
        calendar_value = float(calendar.iloc[0]["median_rmse_pctcap"])
        frame["median_rmse_delta_vs_calendar_pctcap"] = frame["median_rmse_pctcap"] - calendar_value
    elif "median_rmse_delta_vs_calendar_pctcap" not in frame.columns:
        frame["median_rmse_delta_vs_calendar_pctcap"] = np.nan
    return frame.sort_values("median_rmse_pctcap").reset_index(drop=True)


def draw_bar(summary: pd.DataFrame, *, beta: float) -> Path:
    data = summary.sort_values("median_rmse_pctcap", ascending=True).copy()
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    colors = [MODEL_COLORS.get(name, "#667085") for name in data["model_name"]]
    ax.barh(data["model_label"], data["median_rmse_pctcap"], color=colors)
    ax.invert_yaxis()
    ax.set_xlabel("Median monthly closure RMSE (% metadata capacity)")
    ax.set_title(f"Static-feature screening on monthly closure error, beta={beta:.2f}")
    ax.grid(axis="x", alpha=0.25)
    for idx, value in enumerate(data["median_rmse_pctcap"]):
        ax.text(value + 0.08, idx, f"{value:.2f}", va="center", fontsize=8)
    fig.subplots_adjust(left=0.33, right=0.96, top=0.88, bottom=0.14)
    path = FIG_DIR / f"static_feature_monthly_rmse_{beta_tag(beta)}.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def draw_delta(summary: pd.DataFrame, *, beta: float) -> Path:
    data = summary[summary["model_name"].str.startswith("chronos_")].copy()
    if "median_rmse_delta_vs_calendar_pctcap" not in data.columns:
        calendar = summary[summary["model_name"] == "chronos_calendar_q20_95"]
        calendar_value = float(calendar.iloc[0]["median_rmse_pctcap"]) if not calendar.empty else np.nan
        data["median_rmse_delta_vs_calendar_pctcap"] = data["median_rmse_pctcap"] - calendar_value
    data = data.sort_values("median_rmse_delta_vs_calendar_pctcap")
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    values = data["median_rmse_delta_vs_calendar_pctcap"].to_numpy(dtype=float)
    colors = ["#087F5B" if value < 0 else "#C83C37" if value > 0 else "#667085" for value in values]
    ax.barh(data["model_label"], values, color=colors)
    ax.axvline(0, color="#111827", lw=1)
    ax.invert_yaxis()
    ax.set_xlabel("Median RMSE delta vs calendar-only (% capacity)")
    ax.set_title(f"Static feature effect on monthly closure, beta={beta:.2f}")
    ax.grid(axis="x", alpha=0.25)
    max_abs = max(0.05, float(np.nanmax(np.abs(values))) * 1.2)
    ax.set_xlim(-max_abs, max_abs)
    for idx, value in enumerate(values):
        label_x = value + (max_abs * 0.03 if value >= 0 else -max_abs * 0.03)
        ha = "left" if value >= 0 else "right"
        ax.text(label_x, idx, f"{value:.2f}", va="center", ha=ha, fontsize=8)
    fig.subplots_adjust(left=0.38, right=0.95, top=0.88, bottom=0.15)
    path = FIG_DIR / f"static_feature_monthly_delta_{beta_tag(beta)}.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def write_markdown_table(df: pd.DataFrame, path: Path, title: str, note: str) -> None:
    display = df.copy()
    for column in display.columns:
        if pd.api.types.is_float_dtype(display[column]):
            display[column] = display[column].map(lambda value: fmt(value, 3))
    display = display.astype(str)
    widths = {
        column: max(len(str(column)), *(len(value) for value in display[column].tolist()))
        for column in display.columns
    }
    header = "| " + " | ".join(str(column).ljust(widths[column]) for column in display.columns) + " |"
    sep = "| " + " | ".join("-" * widths[column] for column in display.columns) + " |"
    rows = [
        "| " + " | ".join(row[column].ljust(widths[column]) for column in display.columns) + " |"
        for _, row in display.iterrows()
    ]
    path.write_text(f"# {title}\n\n{note}\n\n" + "\n".join([header, sep, *rows]) + "\n", encoding="utf-8")


def write_outputs(results: dict[float, dict[str, object]]) -> None:
    index_rows = []
    for beta, result in results.items():
        tag = beta_tag(beta)
        per_dam = result["per_dam"]
        summary = result["summary"]
        skipped = result["skipped"]
        per_dam_path = TABLE_DIR / f"static_feature_monthly_per_dam_{tag}.csv"
        summary_path = TABLE_DIR / f"static_feature_monthly_summary_{tag}.csv"
        skipped_path = TABLE_DIR / f"static_feature_monthly_skipped_{tag}.csv"
        summary_md_path = TABLE_DIR / f"static_feature_monthly_summary_{tag}.md"
        per_dam.to_csv(per_dam_path, index=False)
        summary.to_csv(summary_path, index=False)
        skipped.to_csv(skipped_path, index=False)
        write_markdown_table(
            summary,
            summary_md_path,
            f"Static Feature Monthly Screening, beta={beta:.2f}",
            "Monthly closure error on 2017+ satellite reset dates using the Steyaert point model.",
        )
        result["per_dam_path"] = per_dam_path
        result["summary_path"] = summary_path
        result["skipped_path"] = skipped_path
        result["summary_md_path"] = summary_md_path
        index_rows.extend(
            [
                {
                    "kind": "table",
                    "name": f"Static Feature Monthly Summary beta={beta:.2f}",
                    "file": rel(summary_path),
                    "caption": "Static-feature Chronos variants scored only by 2017+ monthly satellite storage closure error.",
                    "source": "make_static_feature_monthly_screening.py",
                    "suggested_use": "Use this instead of the old release-nRMSE static-feature screening when discussing the monthly setting.",
                },
                {
                    "kind": "table-md",
                    "name": f"Static Feature Monthly Summary beta={beta:.2f} (Markdown)",
                    "file": rel(summary_md_path),
                    "caption": "Markdown version of the monthly static-feature screening summary.",
                    "source": "make_static_feature_monthly_screening.py",
                    "suggested_use": "Paste into notes or appendix draft if needed.",
                },
                {
                    "kind": "table",
                    "name": f"Static Feature Monthly Per-Dam beta={beta:.2f}",
                    "file": rel(per_dam_path),
                    "caption": "Per-reservoir monthly closure errors for every static-feature variant.",
                    "source": "make_static_feature_monthly_screening.py",
                    "suggested_use": "Use for auditing outliers or making dam-level examples.",
                },
                {
                    "kind": "figure",
                    "name": f"Static Feature Monthly RMSE beta={beta:.2f}",
                    "file": rel(result["bar_path"]),
                    "caption": "Median monthly closure RMSE for static-feature Chronos variants.",
                    "source": "make_static_feature_monthly_screening.py",
                    "suggested_use": "Main replacement figure for the static-feature screening under this beta.",
                },
                {
                    "kind": "figure",
                    "name": f"Static Feature Monthly Delta beta={beta:.2f}",
                    "file": rel(result["delta_path"]),
                    "caption": "Median monthly RMSE delta versus calendar-only Chronos.",
                    "source": "make_static_feature_monthly_screening.py",
                    "suggested_use": "Use to explain whether static metadata helped beyond calendar-only.",
                },
            ]
        )
    index_path = TABLE_DIR / "static_feature_monthly_index.csv"
    pd.DataFrame(index_rows).to_csv(index_path, index=False)

    if INDEX_PATH.exists():
        existing = pd.read_csv(INDEX_PATH)
    else:
        existing = pd.DataFrame(columns=["kind", "name", "file", "caption", "source", "suggested_use"])
    names = {row["name"] for row in index_rows}
    existing = existing[~existing["name"].isin(names)].copy()
    pd.concat([existing, pd.DataFrame(index_rows)], ignore_index=True).to_csv(INDEX_PATH, index=False)


def html_table(df: pd.DataFrame) -> str:
    columns = [
        "model_label",
        "n_dams",
        "median_rmse_pctcap",
        "median_rmse_delta_vs_calendar_pctcap",
        "mean_rmse_pctcap",
        "median_mae_pctcap",
        "median_bias_pctcap",
        "median_paired_delta_vs_calendar_pctcap",
        "dams_better_than_calendar",
    ]
    shown = df[columns].copy()
    shown = shown.rename(
        columns={
            "model_label": "model",
            "n_dams": "n",
            "median_rmse_pctcap": "median RMSE",
            "median_rmse_delta_vs_calendar_pctcap": "median RMSE delta",
            "mean_rmse_pctcap": "mean RMSE",
            "median_mae_pctcap": "median MAE",
            "median_bias_pctcap": "median bias",
            "median_paired_delta_vs_calendar_pctcap": "paired delta vs calendar",
            "dams_better_than_calendar": "dams better",
        }
    )
    for column in shown.columns:
        if pd.api.types.is_float_dtype(shown[column]):
            shown[column] = shown[column].map(lambda value: fmt(value, 2))
    return shown.to_html(index=False, border=1, classes="data", escape=False)


def update_html(results: dict[float, dict[str, object]]) -> None:
    if not HTML_PATH.exists():
        return
    start = "<!-- STATIC_FEATURE_MONTHLY_SCREENING_START -->"
    end = "<!-- STATIC_FEATURE_MONTHLY_SCREENING_END -->"
    blocks = [
        f"""
  <h2>Static Feature Screening - Monthly Closure Metric</h2>
  <div class="note">
    This replaces the old static-feature screening lens for the appendix. The original static-feature ablation was scored on routed release nRMSE; the tables and figures below score the same static-feature Chronos bounds on the 2017+ monthly satellite-storage closure error used by the corrected-outflow headline results. The point model is Steyaert, and beta is shown separately for 1.00 and 0.75.
  </div>
"""
    ]
    for beta in BETAS:
        result = results[beta]
        summary = result["summary"]
        best = summary.iloc[0]
        blocks.append(
            f"""
  <h3>Beta {beta:.2f}</h3>
  <p class="small">Best median monthly closure RMSE: <b>{html.escape(str(best['model_label']))}</b>
  at <b>{float(best['median_rmse_pctcap']):.2f}%</b> metadata capacity. Negative median-RMSE deltas mean the variant improved over calendar-only Chronos in the summary ranking; the table also keeps the paired per-dam median delta for audit.</p>
  <div class="grid">
    <section class="asset">
      <h3>Monthly RMSE ranking, beta {beta:.2f}</h3>
      <a href="{html.escape(rel(result['bar_path']))}"><img src="{html.escape(rel(result['bar_path']))}" alt="Static feature monthly RMSE beta {beta:.2f}"></a>
    </section>
    <section class="asset">
      <h3>Feature effect vs calendar-only, beta {beta:.2f}</h3>
      <a href="{html.escape(rel(result['delta_path']))}"><img src="{html.escape(rel(result['delta_path']))}" alt="Static feature monthly delta beta {beta:.2f}"></a>
    </section>
  </div>
  {html_table(summary)}
  <p class="meta">Tables: <a href="{html.escape(rel(result['summary_path']))}">summary CSV</a>,
  <a href="{html.escape(rel(result['per_dam_path']))}">per-dam CSV</a>,
  <a href="{html.escape(rel(result['skipped_path']))}">skipped rows</a>.</p>
"""
        )
    section = "\n".join([f"  {start}", *blocks, f"  {end}"])
    text = HTML_PATH.read_text(encoding="utf-8")
    if start in text and end in text:
        before = text.split(start, 1)[0]
        after = text.split(end, 1)[1]
        text = before + section + after
    else:
        marker = "<!-- ROLLING_SHORT_HORIZON_EXAMPLE_START -->"
        if marker in text:
            text = text.replace(marker, section + "\n\n  " + marker, 1)
        else:
            text = text.replace("</body>", section + "\n</body>", 1)
    HTML_PATH.write_text(text, encoding="utf-8")


def update_readme(results: dict[float, dict[str, object]]) -> None:
    if not README_PATH.exists():
        return
    start = "<!-- STATIC_FEATURE_MONTHLY_SCREENING_START -->"
    end = "<!-- STATIC_FEATURE_MONTHLY_SCREENING_END -->"
    lines = [
        start,
        "## Static Feature Monthly Screening",
        "",
        "This section re-scores the previous static-feature Chronos bounds using only the",
        "2017+ monthly satellite-storage closure error. Separate outputs are provided for",
        "beta `1.00` and beta `0.75`.",
        "",
    ]
    for beta in BETAS:
        result = results[beta]
        best = result["summary"].iloc[0]
        lines.extend(
            [
                f"- beta `{beta:.2f}` best median RMSE: `{best['model_label']}` at `{float(best['median_rmse_pctcap']):.2f}%` capacity",
                f"  - summary: `{rel(result['summary_path'])}`",
                f"  - per-dam: `{rel(result['per_dam_path'])}`",
                f"  - figures: `{rel(result['bar_path'])}`, `{rel(result['delta_path'])}`",
            ]
        )
    lines.extend(["", end])
    block = "\n".join(lines)
    text = README_PATH.read_text(encoding="utf-8")
    if start in text and end in text:
        before = text.split(start, 1)[0]
        after = text.split(end, 1)[1]
        text = before + block + after
    else:
        text = text.rstrip() + "\n\n" + block + "\n"
    README_PATH.write_text(text, encoding="utf-8")


def main() -> None:
    ensure_dirs()
    selected = pd.read_csv(STATIC_RUN / "selected_reservoirs.csv")
    selected["DAM_ID"] = selected["DAM_ID"].astype(int)
    selected["Hylak_id"] = pd.to_numeric(selected["Hylak_id"], errors="coerce").astype(int)
    bounds = pd.read_csv(STATIC_RUN / "static_chronos_combined_weekly_bounds.csv")
    bounds["dam_id"] = bounds["dam_id"].astype(int)
    product_ids = load_product_ids()
    monthly_cache = load_monthly_cache(selected, product_ids)

    results: dict[float, dict[str, object]] = {}
    for beta in BETAS:
        tag = beta_tag(beta)
        per_dam_path = TABLE_DIR / f"static_feature_monthly_per_dam_{tag}.csv"
        summary_path = TABLE_DIR / f"static_feature_monthly_summary_{tag}.csv"
        skipped_path = TABLE_DIR / f"static_feature_monthly_skipped_{tag}.csv"
        if per_dam_path.exists() and summary_path.exists() and skipped_path.exists():
            print(f"Reusing existing monthly static-feature tables for beta={beta:.2f}")
            per_dam = pd.read_csv(per_dam_path)
            summary = pd.read_csv(summary_path)
            skipped = pd.read_csv(skipped_path)
        else:
            print(f"Evaluating static-feature monthly screening beta={beta:.2f}")
            per_dam, summary, skipped = evaluate_beta(
                selected=selected,
                bounds=bounds,
                monthly_cache=monthly_cache,
                product_ids=product_ids,
                beta=beta,
            )
        if summary.empty:
            raise RuntimeError(f"No summary rows produced for beta={beta:.2f}")
        summary = add_summary_deltas(summary)
        bar_path = draw_bar(summary, beta=beta)
        delta_path = draw_delta(summary, beta=beta)
        results[beta] = {
            "per_dam": per_dam,
            "summary": summary,
            "skipped": skipped,
            "bar_path": bar_path,
            "delta_path": delta_path,
        }

    write_outputs(results)
    update_html(results)
    update_readme(results)
    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_static_feature_run": str(STATIC_RUN),
        "point_model": POINT_MODEL,
        "cutoff": CUTOFF,
        "test_start": SPLIT.date().isoformat(),
        "metric": "monthly reset closure: simulated_storage_before_reset - glolakes_reset_storage, percent metadata capacity",
        "betas": BETAS,
        "outputs": {
            str(beta): {
                "summary": rel(results[beta]["summary_path"]),
                "per_dam": rel(results[beta]["per_dam_path"]),
                "rmse_figure": rel(results[beta]["bar_path"]),
                "delta_figure": rel(results[beta]["delta_path"]),
            }
            for beta in BETAS
        },
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote monthly static-feature screening to {OUT_DIR}")
    for beta in BETAS:
        print(f"\nBeta {beta:.2f}")
        print(results[beta]["summary"][["model_label", "n_dams", "median_rmse_pctcap", "median_paired_delta_vs_calendar_pctcap"]].to_string(index=False))


if __name__ == "__main__":
    main()
