"""Run lower-beta sensitivity checks for the corrected-outflow discussion.

This is a diagnostic add-on to the corrected outflow appendix package. It does
not overwrite the original validation outputs. It writes:

  corrected_outflow_appendix_package_20260620/lower_beta_sensitivity/

Two checks are included:

1. Legacy heatmap extension: reproduces the release-reduction surface that used
   betas 0.80..1.00, but extends the grid down to 0.50 and adds signed bias.
   This answers the screenshot question directly.

2. Faithful Steyaert selected-bound sweep: reruns the current Steyaert point
   model for Chronos and STARFIT selected bounds over beta 0.50..1.10, then
   computes train-calibrated, global, oracle, and 80/20 holdout summaries.

Run from the repository root:
  py corrected_outflow_appendix_package_20260620/code_used/run_lower_beta_sensitivity.py
"""
from __future__ import annotations

import dataclasses
import json
import sys
from dataclasses import replace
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

import resopsus_outflow_validation.glolakes_monthly_resopsus_validation as gmrv
from chronos2.bound_utils import chronos_forecast_to_weekly_bounds
from resopsus_outflow_validation.catalog import build_candidate_catalog
from resopsus_outflow_validation.combined_satellite_validation import CUTOFF, SPLIT, rebase, selected_pair
from resopsus_outflow_validation.observations import read_resopsus_observations, validation_context
from resopsus_outflow_validation.paths import OUTPUT_ROOT, RF_DIR
from resopsus_outflow_validation.pointdata_turner import pointdata_turner_step
from resopsus_outflow_validation.sentinel2_effcap_closure import (
    PARAMS_BY_PRODUCT,
    PRED_BY_PRODUCT,
    product_starfit_by_hylak,
)


OUT_DIR = PACKAGE_DIR / "lower_beta_sensitivity"
TABLE_DIR = OUT_DIR / "tables"
FIG_DIR = OUT_DIR / "figures"

LEGACY_BETAS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00]
STEYAERT_BETAS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10]
LEGACY_PAIRS = [(30, 90), (50, 95), (70, 97), (80, 99), (90, 97), (95, 97)]
MAX_DAMS_PER_PRODUCT = {"icesat2": 40, "sentinel2": 20}
ORIGINAL_TURNER_STEP = pointdata_turner_step
N_HOLDOUT_SPLITS = 200
HOLDOUT_FRAC = 0.20


def ensure_dirs() -> None:
    for path in [OUT_DIR, TABLE_DIR, FIG_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def model_label(value: str) -> str:
    labels = {"chronos": "Chronos routed", "starfit": "STARFIT"}
    return labels.get(value, value.replace("_", " ").title())


def beta_cols(df: pd.DataFrame) -> list[float]:
    return sorted(float(c) for c in df.columns if str(c) != "bounds")


def beta_step_factory(beta: float):
    def step(**kwargs):
        result = ORIGINAL_TURNER_STEP(**kwargs)
        if beta == 1.0:
            return result
        current = result.current_storage_before_release_m3
        new_release = min(result.release_m3_day * beta, current)
        new_storage = max(current - new_release, 0.0)
        return replace(
            result,
            release_m3_day=new_release,
            storage_after_m3=new_storage,
            raw_release_m3_day=new_release,
        )

    return step


def split_scores(sim: pd.DataFrame, cap: float) -> tuple[float, float] | None:
    sim = sim.copy()
    sim["date"] = pd.to_datetime(sim["date"])
    chk = sim[
        (sim["storage_state_source"] == "glolakes_monthly")
        & sim["simulated_storage_before_reset_m3"].notna()
        & sim["glolakes_reset_storage_m3"].notna()
        & (sim["date"] >= SPLIT)
    ].copy()
    if len(chk) < 3:
        return None
    err = (chk["simulated_storage_before_reset_m3"] - chk["glolakes_reset_storage_m3"]).to_numpy() / cap
    return float(np.sqrt(np.mean(err**2)) * 100), float(np.mean(err) * 100)


def steyaert_split_scores(sim: pd.DataFrame, cap_meta: float) -> tuple[float, float, float] | None:
    sim = sim.copy()
    sim["date"] = pd.to_datetime(sim["date"])
    chk = sim[
        (sim["storage_state_source"] == "glolakes_monthly")
        & sim["simulated_storage_before_reset_m3"].notna()
        & sim["glolakes_reset_storage_m3"].notna()
    ].copy()
    err = (chk["simulated_storage_before_reset_m3"] - chk["glolakes_reset_storage_m3"]) / cap_meta
    train = err[chk["date"] < SPLIT].to_numpy()
    test = err[chk["date"] >= SPLIT].to_numpy()
    if test.size < 3:
        return None
    train_bias = float(np.mean(train) * 100) if train.size >= 3 else np.nan
    test_rmse = float(np.sqrt(np.mean(test**2)) * 100)
    test_bias = float(np.mean(test) * 100)
    return train_bias, test_rmse, test_bias


def catalog_and_products() -> tuple[pd.DataFrame, dict[str, set[int]]]:
    prod_ids: dict[str, set[int]] = {}
    for product, params_file in PARAMS_BY_PRODUCT.items():
        params = pd.read_csv(RF_DIR / params_file)
        hydro_col = [c for c in params.columns if "hydro" in c.lower()][0]
        prod_ids[product] = set(pd.to_numeric(params[hydro_col], errors="coerce").dropna().astype(int))

    catalog = build_candidate_catalog(min_post2010_days=1825, cutoff_date=CUTOFF)
    strong = catalog[catalog["cohort_strong_resopsus_all"]].copy()
    strong["Hylak_id"] = pd.to_numeric(strong["Hylak_id"], errors="coerce")
    union = prod_ids["sentinel2"] | prod_ids["icesat2"]
    strong = strong[strong["Hylak_id"].isin(union)].copy()
    strong["Hylak_id"] = strong["Hylak_id"].astype(int)
    strong["product"] = np.where(strong["Hylak_id"].isin(prod_ids["icesat2"]), "icesat2", "sentinel2")
    return strong, prod_ids


def load_monthly(products: list[str], hydrolakes_ids: list[int]) -> dict[str, pd.DataFrame]:
    monthly = {p: gmrv.load_glolakes_monthly_storage(p, hydrolakes_ids, start_date=CUTOFF) for p in products}
    for product, frame in monthly.items():
        frame["date"] = pd.to_datetime(frame["date"])
        frame["glolakes_storage_m3"] = frame["glolakes_storage_mcm"] * 1e6
    return monthly


def run_legacy_surface(strong: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    print("\n[1/2] Running legacy lower-beta heatmap extension...")
    sample = (
        strong.sort_values("DAM_ID")
        .groupby("product", group_keys=False)
        .apply(lambda g: g.head(MAX_DAMS_PER_PRODUCT[g.name]))
        .reset_index(drop=True)
    )
    monthly_cache = load_monthly(list(PARAMS_BY_PRODUCT), sample["Hylak_id"].tolist())

    chronos_by_pair: dict[tuple[str, int, int], pd.DataFrame] = {}
    starfit: dict[str, pd.DataFrame] = {}
    for product, params_file in PARAMS_BY_PRODUCT.items():
        preds = pd.read_csv(PRED_BY_PRODUCT[product], parse_dates=["timestamp"])
        for lo, hi in LEGACY_PAIRS:
            chronos_by_pair[(product, lo, hi)] = chronos_forecast_to_weekly_bounds(
                preds,
                model_name=f"q{lo}_{hi}",
                lower_quantile=lo / 100,
                upper_quantile=hi / 100,
            )[["dam_id", "epiweek", "flood_pct", "conservation_pct"]]
        starfit[product] = product_starfit_by_hylak(params_file)

    rows: list[dict] = []
    for i, row in enumerate(sample.itertuples(index=False), 1):
        dam = int(row.DAM_ID)
        hyl = int(row.Hylak_id)
        product = str(row.product)
        cap_meta = float(row.capacity_m3)
        try:
            obs = read_resopsus_observations(dam)
            ctx, _ = validation_context(obs, cutoff_date=CUTOFF, min_training_days=365, min_validation_days=1825)
            if ctx is None:
                continue
            mon = monthly_cache[product]
            monthly = mon[mon["hydrolakes_id"] == hyl][["date", "glolakes_storage_m3", "glolakes_storage_mcm"]].copy()
            pre = monthly[monthly["date"] < SPLIT]["glolakes_storage_m3"].to_numpy()
            pre = pre[np.isfinite(pre) & (pre >= 0)]
            if pre.size < 12:
                continue
            cap_eff = max(float(np.percentile(pre, 99)), 1.0)
            bound_sets = {
                f"chronos_q{lo}_{hi}": chronos_by_pair[(product, lo, hi)][
                    chronos_by_pair[(product, lo, hi)]["dam_id"].astype(int) == hyl
                ]
                for lo, hi in LEGACY_PAIRS
            }
            bound_sets["starfit"] = starfit[product][starfit[product]["dam_id"].astype(int) == hyl]

            for beta in LEGACY_BETAS:
                gmrv.pointdata_turner_step = beta_step_factory(beta)
                for name, bounds in bound_sets.items():
                    if len(bounds) != 52:
                        continue
                    weekly_bounds = rebase(bounds, cap_meta, cap_eff)
                    sim = gmrv.simulate_reservoir_with_glolakes_monthly_storage(
                        ctx.validation,
                        weekly_bounds,
                        monthly,
                        ctx,
                        dam_id=dam,
                        capacity_m3=cap_eff,
                        use_code=int(row.use_code),
                        model_name=name,
                        point_model="turner",
                        use_category=str(row.use_category),
                    )
                    if sim.empty:
                        continue
                    score = split_scores(sim, cap_eff)
                    if score is None:
                        continue
                    rmse, bias = score
                    rows.append(
                        {
                            "dam_id": dam,
                            "product": product,
                            "beta": beta,
                            "bounds": name,
                            "rmse_pctcap": rmse,
                            "bias_pctcap": bias,
                        }
                    )
            if i % 10 == 0:
                print(f"  legacy {i}/{len(sample)} dams")
        except Exception as exc:
            print(f"  legacy dam {dam} ERROR: {exc}")
        finally:
            gmrv.pointdata_turner_step = ORIGINAL_TURNER_STEP

    df = pd.DataFrame(rows)
    df.to_csv(TABLE_DIR / "legacy_extended_per_dam_scores.csv", index=False)
    rmse_surface = (
        df.groupby(["bounds", "beta"])["rmse_pctcap"].median().unstack("beta").reindex(
            [f"chronos_q{lo}_{hi}" for lo, hi in LEGACY_PAIRS] + ["starfit"]
        )
    )
    bias_surface = (
        df.groupby(["bounds", "beta"])["bias_pctcap"].median().unstack("beta").reindex(
            [f"chronos_q{lo}_{hi}" for lo, hi in LEGACY_PAIRS] + ["starfit"]
        )
    )
    rmse_surface.to_csv(TABLE_DIR / "legacy_extended_rmse_surface.csv")
    bias_surface.to_csv(TABLE_DIR / "legacy_extended_bias_surface.csv")
    best_by_beta = []
    chronos = df[df["bounds"].str.startswith("chronos")]
    for beta in LEGACY_BETAS:
        grouped = chronos[chronos["beta"] == beta].groupby("bounds")["rmse_pctcap"].median().sort_values()
        if len(grouped):
            best_by_beta.append({"beta": beta, "best_chronos_bounds": grouped.index[0], "median_rmse_pctcap": grouped.iloc[0]})
    best = pd.DataFrame(best_by_beta)
    best.to_csv(TABLE_DIR / "legacy_extended_best_chronos_by_beta.csv", index=False)
    return df, rmse_surface, bias_surface


def run_steyaert_selected_sweep(strong: pd.DataFrame, prod_ids: dict[str, set[int]]) -> pd.DataFrame:
    print("\n[2/2] Running faithful Steyaert selected-bound lower-beta sweep...")
    gmrv.pointdata_turner_step = gmrv.pointdata_steyaert_step
    pairs = {p: selected_pair(p, "_steyaert") for p in PRED_BY_PRODUCT}

    chronos: dict[str, pd.DataFrame] = {}
    starfit: dict[str, pd.DataFrame] = {}
    for product, params_file in PARAMS_BY_PRODUCT.items():
        preds = pd.read_csv(PRED_BY_PRODUCT[product], parse_dates=["timestamp"])
        lo, hi = pairs[product]
        chronos[product] = chronos_forecast_to_weekly_bounds(
            preds,
            model_name=f"q{lo}_{hi}",
            lower_quantile=lo / 100,
            upper_quantile=hi / 100,
        )[["dam_id", "epiweek", "flood_pct", "conservation_pct"]]
        starfit[product] = product_starfit_by_hylak(params_file)

    monthly_cache = load_monthly(list(PRED_BY_PRODUCT), strong["Hylak_id"].tolist())
    rows: list[dict] = []
    for i, row in enumerate(strong.itertuples(index=False), 1):
        dam = int(row.DAM_ID)
        hyl = int(row.Hylak_id)
        cap_meta = float(row.capacity_m3)
        product = "icesat2" if hyl in prod_ids["icesat2"] else "sentinel2"
        try:
            obs = read_resopsus_observations(dam)
            ctx, _ = validation_context(obs, cutoff_date=CUTOFF, min_training_days=365, min_validation_days=1825)
            if ctx is None:
                continue
            mon = monthly_cache[product]
            monthly = mon[mon["hydrolakes_id"] == hyl][["date", "glolakes_storage_m3", "glolakes_storage_mcm"]].copy()
            pre = monthly[monthly["date"] < SPLIT]["glolakes_storage_m3"].to_numpy()
            pre = pre[np.isfinite(pre) & (pre >= 0)]
            if pre.size < 12:
                continue
            cap_eff = max(float(np.percentile(pre, 99)), 1.0)
            bound_sets = {
                "chronos": chronos[product][chronos[product]["dam_id"].astype(int) == hyl],
                "starfit": starfit[product][starfit[product]["dam_id"].astype(int) == hyl],
            }
            for bound_name, bounds in bound_sets.items():
                if len(bounds) != 52:
                    continue
                weekly_bounds = rebase(bounds, cap_meta, cap_eff)
                for beta in STEYAERT_BETAS:
                    ctx_beta = dataclasses.replace(
                        ctx,
                        average_outflow_m3_day=ctx.average_outflow_m3_day * beta,
                        demand_by_week_m3_day=ctx.demand_by_week_m3_day * beta,
                    )
                    sim = gmrv.simulate_reservoir_with_glolakes_monthly_storage(
                        ctx_beta.validation,
                        weekly_bounds,
                        monthly,
                        ctx_beta,
                        dam_id=dam,
                        capacity_m3=cap_eff,
                        use_code=int(row.use_code),
                        model_name=bound_name,
                        point_model="turner",
                        use_category=str(row.use_category),
                    )
                    if sim.empty:
                        continue
                    score = steyaert_split_scores(sim, cap_meta)
                    if score is None:
                        continue
                    train_bias, test_rmse, test_bias = score
                    rows.append(
                        {
                            "dam_id": dam,
                            "product": product,
                            "bound": bound_name,
                            "beta": beta,
                            "train_bias": train_bias,
                            "test_rmse": test_rmse,
                            "test_bias": test_bias,
                        }
                    )
            if i % 25 == 0:
                print(f"  Steyaert {i}/{len(strong)} dams")
        except Exception as exc:
            print(f"  Steyaert dam {dam} ERROR: {exc}")

    gmrv.pointdata_turner_step = ORIGINAL_TURNER_STEP
    df = pd.DataFrame(rows)
    df.to_csv(TABLE_DIR / "steyaert_extended_per_dam_beta.csv", index=False)
    return df


def modal(series: pd.Series) -> float:
    modes = series.mode()
    return float(modes.iloc[0]) if len(modes) else float("nan")


def holdout_global_beta(df: pd.DataFrame, *, agg: str = "mean") -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    for bound in ["chronos", "starfit"]:
        sub = df[df["bound"] == bound].copy()
        dams = np.array(sorted(sub["dam_id"].unique()))
        n_test = max(1, round(len(dams) * HOLDOUT_FRAC))
        base_rmse: list[float] = []
        base_bias: list[float] = []
        corr_rmse: list[float] = []
        corr_bias: list[float] = []
        chosen_betas: list[float] = []
        for _ in range(N_HOLDOUT_SPLITS):
            perm = rng.permutation(dams)
            test_dams = set(int(x) for x in perm[:n_test])
            train_dams = set(int(x) for x in perm[n_test:])
            train = sub[sub["dam_id"].isin(train_dams)]
            test = sub[sub["dam_id"].isin(test_dams)]
            aggregate = train.dropna(subset=["train_bias"]).groupby("beta")["train_bias"].agg(agg).reset_index()
            if not len(aggregate):
                continue
            beta = float(aggregate.loc[aggregate["train_bias"].abs().idxmin(), "beta"])
            test_corr = test[np.isclose(test["beta"], beta)]
            test_base = test[np.isclose(test["beta"], 1.0)]
            if not len(test_corr) or not len(test_base):
                continue
            chosen_betas.append(beta)
            base_rmse.append(float(test_base["test_rmse"].median()))
            base_bias.append(float(test_base["test_bias"].median()))
            corr_rmse.append(float(test_corr["test_rmse"].median()))
            corr_bias.append(float(test_corr["test_bias"].median()))

        def mean_sd(values: list[float]) -> tuple[float, float]:
            arr = np.array(values, dtype=float)
            return float(arr.mean()), float(arr.std())

        br_m, br_s = mean_sd(base_rmse)
        bb_m, bb_s = mean_sd(base_bias)
        cr_m, cr_s = mean_sd(corr_rmse)
        cb_m, cb_s = mean_sd(corr_bias)
        beta_arr = np.array(chosen_betas, dtype=float)
        rows.append(
            {
                "bound": bound,
                "beta_modal": float(pd.Series(beta_arr).mode().iloc[0]),
                "beta_mean": float(beta_arr.mean()),
                "beta_min": float(beta_arr.min()),
                "beta_max": float(beta_arr.max()),
                "beta_frac_at_0_5": float(np.mean(np.isclose(beta_arr, 0.5))),
                "test_rmse_base_mean": br_m,
                "test_rmse_base_std": br_s,
                "test_rmse_corr_mean": cr_m,
                "test_rmse_corr_std": cr_s,
                "test_bias_base_mean": bb_m,
                "test_bias_base_std": bb_s,
                "test_bias_corr_mean": cb_m,
                "test_bias_corr_std": cb_s,
            }
        )
    return pd.DataFrame(rows)


def summarize_steyaert(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    surface = (
        df.groupby(["bound", "beta"], as_index=False)
        .agg(
            n_dams=("dam_id", "nunique"),
            median_train_bias=("train_bias", "median"),
            mean_train_bias=("train_bias", "mean"),
            median_test_rmse=("test_rmse", "median"),
            median_test_bias=("test_bias", "median"),
            median_abs_test_bias=("test_bias", lambda x: float(np.nanmedian(np.abs(x)))),
            mean_test_rmse=("test_rmse", "mean"),
            mean_test_bias=("test_bias", "mean"),
        )
        .sort_values(["bound", "beta"])
    )
    surface.to_csv(TABLE_DIR / "steyaert_extended_beta_surface.csv", index=False)

    variant_rows = []
    count_rows = []
    for bound in ["chronos", "starfit"]:
        sub = df[df["bound"] == bound].copy()
        base = sub[np.isclose(sub["beta"], 1.0)]
        base_rmse = float(base["test_rmse"].median())
        base_abs_bias = float(np.nanmedian(np.abs(base["test_bias"])))

        train_selected = []
        oracle_selected = []
        for _, group in sub.groupby("dam_id"):
            clean = group.dropna(subset=["train_bias"])
            if len(clean):
                train_selected.append(clean.loc[clean["train_bias"].abs().idxmin()])
            oracle_selected.append(group.loc[group["test_bias"].abs().idxmin()])
        train_df = pd.DataFrame(train_selected)
        oracle_df = pd.DataFrame(oracle_selected)
        counts = train_df["beta"].value_counts().sort_index().reset_index()
        counts.columns = ["beta", "n_dams"]
        counts["bound"] = bound
        count_rows.append(counts)

        beta_by_median_train = float(
            sub.dropna(subset=["train_bias"])
            .groupby("beta")["train_bias"]
            .median()
            .abs()
            .idxmin()
        )
        beta_by_mean_train = float(
            sub.dropna(subset=["train_bias"])
            .groupby("beta")["train_bias"]
            .mean()
            .abs()
            .idxmin()
        )
        beta_by_test_rmse = float(sub.groupby("beta")["test_rmse"].median().idxmin())
        variants = [
            ("baseline_beta1", base, 1.0, "No correction."),
            ("train_cal_per_dam", train_df, np.nan, "Per-dam beta chosen from pre-2017 bias only."),
            (
                "global_median_train_bias",
                sub[np.isclose(sub["beta"], beta_by_median_train)],
                beta_by_median_train,
                "Single beta chosen from all dams' median pre-2017 bias.",
            ),
            (
                "global_mean_train_bias",
                sub[np.isclose(sub["beta"], beta_by_mean_train)],
                beta_by_mean_train,
                "Single beta chosen from all dams' mean pre-2017 bias.",
            ),
            (
                "best_test_rmse_exploratory",
                sub[np.isclose(sub["beta"], beta_by_test_rmse)],
                beta_by_test_rmse,
                "Uses test RMSE; exploratory/leaky, not a calibration rule.",
            ),
            ("oracle_test_bias_per_dam", oracle_df, np.nan, "Per-dam beta chosen from test bias; leakage upper bound."),
        ]
        for name, selected, chosen_beta, note in variants:
            if not len(selected):
                continue
            betas = selected["beta"].astype(float)
            rmse = float(selected["test_rmse"].median())
            bias = float(selected["test_bias"].median())
            abs_bias = float(np.nanmedian(np.abs(selected["test_bias"])))
            variant_rows.append(
                {
                    "bound": bound,
                    "variant": name,
                    "n_dams": int(selected["dam_id"].nunique()),
                    "chosen_global_beta": chosen_beta,
                    "beta_modal": modal(betas),
                    "beta_median": float(betas.median()),
                    "beta_at_0_5_share": float(np.mean(np.isclose(betas, 0.5))),
                    "median_test_rmse": rmse,
                    "median_test_bias": bias,
                    "median_abs_test_bias": abs_bias,
                    "rmse_delta_vs_beta1": rmse - base_rmse,
                    "abs_bias_delta_vs_beta1": abs_bias - base_abs_bias,
                    "note": note,
                }
            )

    variants = pd.DataFrame(variant_rows)
    counts = pd.concat(count_rows, ignore_index=True)
    holdout = holdout_global_beta(df, agg="mean")
    variants.to_csv(TABLE_DIR / "steyaert_extended_variant_summary.csv", index=False)
    counts.to_csv(TABLE_DIR / "steyaert_extended_train_cal_beta_counts.csv", index=False)
    holdout.to_csv(TABLE_DIR / "steyaert_extended_global_beta_holdout.csv", index=False)
    return {"surface": surface, "variants": variants, "counts": counts, "holdout": holdout}


def plot_heatmap(surface: pd.DataFrame, path: Path, title: str, cmap: str, label: str) -> None:
    plot = surface.copy()
    cols = [c for c in plot.columns]
    values = plot.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(11.2, 5.1))
    im = ax.imshow(values, aspect="auto", cmap=cmap)
    ax.set_xticks(np.arange(len(cols)), [f"{float(c):.2g}" for c in cols])
    ax.set_yticks(np.arange(len(plot.index)), plot.index.tolist())
    ax.set_xlabel("release multiplier beta")
    ax.set_title(title)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            if np.isfinite(values[i, j]):
                color = "white" if values[i, j] > np.nanmedian(values) else "#111827"
                ax.text(j, i, f"{values[i, j]:.1f}", ha="center", va="center", fontsize=7.5, color=color)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(label)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_steyaert_lines(surface: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharex=True)
    colors = {"chronos": "#2563EB", "starfit": "#DC2626"}
    for bound, group in surface.groupby("bound"):
        group = group.sort_values("beta")
        axes[0].plot(group["beta"], group["median_test_rmse"], marker="o", label=model_label(bound), color=colors[bound])
        axes[1].plot(group["beta"], group["median_test_bias"], marker="o", label=model_label(bound), color=colors[bound])
    axes[0].set_title("Median Test RMSE")
    axes[0].set_ylabel("% metadata capacity")
    axes[1].set_title("Median Test Bias")
    axes[1].set_ylabel("% metadata capacity")
    axes[1].axhline(0, color="#111827", lw=0.8)
    for ax in axes:
        ax.set_xlabel("release multiplier beta")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
    fig.suptitle("Faithful Steyaert Lower-Beta Sweep", y=1.03)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "steyaert_extended_beta_sweep_rmse_bias.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_train_counts(counts: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    betas = sorted(counts["beta"].unique())
    width = 0.018
    offsets = {"chronos": -0.011, "starfit": 0.011}
    colors = {"chronos": "#2563EB", "starfit": "#DC2626"}
    for bound, group in counts.groupby("bound"):
        series = group.set_index("beta")["n_dams"].reindex(betas, fill_value=0)
        ax.bar(np.array(betas) + offsets[bound], series.values, width=width, label=model_label(bound), color=colors[bound])
    ax.set_xlabel("per-dam beta selected from pre-2017 bias")
    ax.set_ylabel("number of dams")
    ax.set_title("Training-Calibrated Beta Distribution With Lower Grid")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "steyaert_extended_train_cal_beta_counts.png", dpi=160)
    plt.close(fig)


def plot_holdout(holdout: pd.DataFrame) -> None:
    labels = [model_label(v) for v in holdout["bound"]]
    x = np.arange(len(labels))
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 3.8))
    axes[0].bar(
        x - width / 2,
        holdout["test_rmse_base_mean"],
        width,
        yerr=holdout["test_rmse_base_std"],
        capsize=3,
        color="#64748B",
        label="beta=1",
    )
    axes[0].bar(
        x + width / 2,
        holdout["test_rmse_corr_mean"],
        width,
        yerr=holdout["test_rmse_corr_std"],
        capsize=3,
        color="#059669",
        label="global beta",
    )
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("mean split median RMSE")
    axes[0].set_title("Held-Out RMSE")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False)

    axes[1].bar(
        x - width / 2,
        holdout["test_bias_base_mean"],
        width,
        yerr=holdout["test_bias_base_std"],
        capsize=3,
        color="#64748B",
        label="beta=1",
    )
    axes[1].bar(
        x + width / 2,
        holdout["test_bias_corr_mean"],
        width,
        yerr=holdout["test_bias_corr_std"],
        capsize=3,
        color="#059669",
        label="global beta",
    )
    axes[1].axhline(0, color="#111827", lw=0.8)
    axes[1].set_xticks(x, labels)
    axes[1].set_ylabel("mean split median bias")
    axes[1].set_title("Held-Out Bias")
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("Extended Lower-Beta Grid: 80/20 Global-Beta Holdout", y=1.03)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "steyaert_extended_global_beta_holdout.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def write_findings(
    legacy_rmse: pd.DataFrame,
    legacy_bias: pd.DataFrame,
    steyaert_summary: dict[str, pd.DataFrame],
) -> None:
    legacy_stack = legacy_rmse.stack().rename("rmse").reset_index()
    legacy_stack.columns = ["bounds", "beta", "rmse"]
    legacy_best = legacy_stack.loc[legacy_stack["rmse"].idxmin()]
    legacy_ch = legacy_stack[legacy_stack["bounds"].astype(str).str.startswith("chronos")]
    legacy_ch_best = legacy_ch.loc[legacy_ch["rmse"].idxmin()]

    surface = steyaert_summary["surface"]
    variants = steyaert_summary["variants"]
    holdout = steyaert_summary["holdout"]

    lines = [
        "# Lower-Beta Sensitivity Findings",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "## Bottom Line",
        "",
        "Lower beta values are informative as a sensitivity test, but beta=0.5 is too aggressive to present as a physically realistic corrected-outflow value. The extended grid mostly shows that RMSE can keep improving when releases are reduced strongly, while the signed bias shifts toward over-storage. That means the correction is absorbing omitted losses/model mismatch, not cleanly estimating true outflow.",
        "",
        "## Legacy Heatmap Extension",
        "",
        f"- Overall best legacy cell: `{legacy_best['bounds']}` at beta `{float(legacy_best['beta']):.2f}` with median RMSE `{float(legacy_best['rmse']):.2f}` % capacity.",
        f"- Best Chronos-only legacy cell: `{legacy_ch_best['bounds']}` at beta `{float(legacy_ch_best['beta']):.2f}` with median RMSE `{float(legacy_ch_best['rmse']):.2f}` % capacity.",
        "- This answers the screenshot directly: yes, the old heatmap was still descending at beta 0.80 for several rows, so extending below 0.80 was worth doing.",
        "",
        "## Faithful Steyaert Selected-Bound Sweep",
        "",
    ]
    for bound in ["chronos", "starfit"]:
        sub = surface[surface["bound"] == bound].copy()
        best_rmse = sub.loc[sub["median_test_rmse"].idxmin()]
        clean_median = variants[(variants["bound"] == bound) & (variants["variant"] == "global_median_train_bias")].iloc[0]
        clean_mean = variants[(variants["bound"] == bound) & (variants["variant"] == "global_mean_train_bias")].iloc[0]
        train = variants[(variants["bound"] == bound) & (variants["variant"] == "train_cal_per_dam")].iloc[0]
        hold = holdout[holdout["bound"] == bound].iloc[0]
        lines.extend(
            [
                f"### {model_label(bound)}",
                "",
                f"- Exploratory best test-RMSE beta: `{float(best_rmse['beta']):.2f}` with median RMSE `{float(best_rmse['median_test_rmse']):.2f}` and median bias `{float(best_rmse['median_test_bias']):+.2f}` % capacity.",
                f"- Global beta by median pre-2017 bias: `{float(clean_median['chosen_global_beta']):.2f}`, test RMSE `{float(clean_median['median_test_rmse']):.2f}`, test bias `{float(clean_median['median_test_bias']):+.2f}`.",
                f"- Global beta by mean pre-2017 bias: `{float(clean_mean['chosen_global_beta']):.2f}`, test RMSE `{float(clean_mean['median_test_rmse']):.2f}`, test bias `{float(clean_mean['median_test_bias']):+.2f}`.",
                f"- Per-dam train-calibrated beta hits the lower boundary 0.50 for `{float(train['beta_at_0_5_share']) * 100:.0f}%` of dams.",
                f"- 80/20 global holdout chooses modal beta `{float(hold['beta_modal']):.2f}` (mean `{float(hold['beta_mean']):.2f}`); held-out RMSE changes from `{float(hold['test_rmse_base_mean']):.2f}` to `{float(hold['test_rmse_corr_mean']):.2f}`, and bias from `{float(hold['test_bias_base_mean']):+.2f}` to `{float(hold['test_bias_corr_mean']):+.2f}`.",
                "",
            ]
        )
    lines.extend(
        [
            "## Interpretation",
            "",
            "- I would not use beta=0.5 as the main corrected-outflow value. It implies cutting the release/demand lever by half, which is hard to defend physically without independent evidence.",
            "- The defensible write-up is: lower beta improves closure in a diagnostic sense, but the improvement is probably compensating for omitted evaporation/seepage/storage-source mismatch and model simplification.",
            "- For the report, keep beta 0.75 as the presentable sensitivity value, and mention that the lower-beta stress test shows the objective can keep favouring stronger correction, which is exactly why it belongs in discussion/appendix rather than the main method.",
            "",
        ]
    )
    (OUT_DIR / "LOWER_BETA_FINDINGS.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ensure_dirs()
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    strong, prod_ids = catalog_and_products()
    legacy_df, legacy_rmse, legacy_bias = run_legacy_surface(strong)
    steyaert_df = run_steyaert_selected_sweep(strong, prod_ids)
    steyaert_summary = summarize_steyaert(steyaert_df)

    plot_heatmap(
        legacy_rmse,
        FIG_DIR / "legacy_extended_rmse_heatmap_beta050_100.png",
        "Legacy Release-Reduction Surface Extended to Beta 0.50: Median RMSE",
        "viridis_r",
        "RMSE % capacity",
    )
    plot_heatmap(
        legacy_bias,
        FIG_DIR / "legacy_extended_bias_heatmap_beta050_100.png",
        "Legacy Release-Reduction Surface Extended to Beta 0.50: Median Bias",
        "coolwarm",
        "bias % capacity",
    )
    plot_steyaert_lines(steyaert_summary["surface"])
    plot_train_counts(steyaert_summary["counts"])
    plot_holdout(steyaert_summary["holdout"])
    write_findings(legacy_rmse, legacy_bias, steyaert_summary)

    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "legacy_betas": LEGACY_BETAS,
        "steyaert_betas": STEYAERT_BETAS,
        "n_legacy_rows": int(len(legacy_df)),
        "n_steyaert_rows": int(len(steyaert_df)),
        "output_dir": str(OUT_DIR),
        "note": "Diagnostic sensitivity only; does not overwrite thesis or original validation outputs.",
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nWrote lower-beta sensitivity package to {OUT_DIR}")


if __name__ == "__main__":
    main()
