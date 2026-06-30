"""Daily reservoir-simulation check on ResOpsUS in-situ data.

Complements the monthly satellite closure: here storage and release are checked
daily against ResOpsUS. Two modes:
  - RS_OBS: observed storage supplied each day -> isolates the release decision
    (daily release nRMSE / KGE vs observed outflow).
  - RS_SIM: storage evolves forward day-by-day from one initial state -> end-to-end
    daily storage-fraction error.

Bounds: the product-routed Chronos policy (ICESat-2 if available else Sentinel-2,
each with its own quantile pair selected in the 80/20 sweep), capped at 100% of
P99 effective capacity (here P99 of pre-2017 *ResOpsUS* storage). Baselines:
observed ResOpsUS STARFIT and the existing RF held-out bounds (no retraining).
Test window 2017+.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .catalog import build_candidate_catalog
from .bounds import load_observed_starfit_bounds
from .observations import read_resopsus_observations, validation_context, complete_observation_rows
from .simulation import simulate_reservoir
from .metrics import metric_summary
from .paths import OUTPUT_ROOT, RF_DIR
from chronos2.bound_utils import chronos_forecast_to_weekly_bounds

PRED_DIR = Path("validation_outputs/chronos2_bound_predictions")
PRED_BY_PRODUCT = {
    "sentinel2": PRED_DIR / "glolakes_sentinel2_resops_5yr_context2016_bounds" / "chronos2_calendar_raw_predictions.csv.gz",
    "icesat2": PRED_DIR / "glolakes_icesat2_resops_5yr_context2016_bounds" / "chronos2_calendar_raw_predictions.csv.gz",
}
SWEEP_DIR = OUTPUT_ROOT  # sentinel2_effcap_closure_5yr / icesat2_effcap_closure_5yr live here
RF_HELDOUT = Path("validation_outputs/thesis_dossier_inputs/resopsus_58/rf_resopsus_cohort_heldout_weekly_bounds.csv")
PARAMS_BY_PRODUCT = {"sentinel2": "params_glolakes_no_inf.csv", "icesat2": "params_glolakes_no_inf_iceSAT.csv"}
CUTOFF = "2010-01-01"
SPLIT = pd.Timestamp("2017-01-01")


def selected_pair(product: str) -> tuple[int, int]:
    """Read the 80/20-selected best pair for this product from the sweep summary."""
    summ = pd.read_csv(SWEEP_DIR / f"{product}_effcap_closure_5yr" / "summary.csv")
    row = summ[(summ.cap_def == "p99") & (summ.kind == "best_chronos_train")].iloc[0]
    lo, hi = str(row["model"]).replace("q", "").split("_")
    return int(lo), int(hi)


def rebase(b52: pd.DataFrame, cap_meta: float, cap_eff: float) -> pd.DataFrame:
    r = cap_meta / cap_eff
    wb = b52[["epiweek", "flood_pct", "conservation_pct"]].copy()
    wb["flood_pct"] = np.clip(pd.to_numeric(wb["flood_pct"]) * r, 0, 100)
    wb["conservation_pct"] = np.clip(pd.to_numeric(wb["conservation_pct"]) * r, 0, 100)
    wb["flood_pct"] = np.maximum(wb["flood_pct"], wb["conservation_pct"])
    return wb


def daily_metrics(sim: pd.DataFrame, cap_meta: float) -> dict:
    s = sim.copy(); s["date"] = pd.to_datetime(s["date"]); s = s[s["date"] >= SPLIT]
    if len(s) < 60:
        return {}
    rel = metric_summary(s["observed_release_m3_day"], s["simulated_release_m3_day"])
    stor_err = (s["simulated_storage_m3"] - s["observed_storage_m3"]).to_numpy() / cap_meta
    return {"release_nrmse": float(rel["nrmse"]), "release_kge": float(rel["kge"]),
            "storage_frac_rmse": float(np.sqrt(np.mean(stor_err ** 2)))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="daily_sim_check_5yr")
    ap.add_argument("--min-post2010-days", type=int, default=1825)
    args = ap.parse_args()
    out = OUTPUT_ROOT / args.run_id
    out.mkdir(parents=True, exist_ok=True)

    pairs = {p: selected_pair(p) for p in PRED_BY_PRODUCT}
    print("Selected pairs:", pairs)

    # product STARFIT-param ids for routing
    prod_ids = {}
    for p, pf in PARAMS_BY_PRODUCT.items():
        pa = pd.read_csv(RF_DIR / pf)
        pc = [c for c in pa.columns if "hydro" in c.lower()][0]
        prod_ids[p] = set(pd.to_numeric(pa[pc], errors="coerce").dropna().astype(int))

    # routed chronos bounds per product (selected pair), keyed by hylak
    chronos = {}
    for p in PRED_BY_PRODUCT:
        preds = pd.read_csv(PRED_BY_PRODUCT[p], parse_dates=["timestamp"])
        lo, hi = pairs[p]
        chronos[p] = chronos_forecast_to_weekly_bounds(preds, model_name=f"q{lo}_{hi}",
                                                       lower_quantile=lo/100, upper_quantile=hi/100)[
            ["dam_id", "epiweek", "flood_pct", "conservation_pct"]]

    cat = build_candidate_catalog(min_post2010_days=args.min_post2010_days, cutoff_date=CUTOFF)
    strong = cat[cat["cohort_strong_resopsus_all"]].copy()
    strong["Hylak_id"] = pd.to_numeric(strong["Hylak_id"], errors="coerce")
    union_ids = prod_ids["sentinel2"] | prod_ids["icesat2"]
    strong = strong[strong["Hylak_id"].isin(union_ids)].copy()
    strong["Hylak_id"] = strong["Hylak_id"].astype(int)
    print(f"Union cohort (routed): {len(strong)} dams")

    starfit = load_observed_starfit_bounds(strong["DAM_ID"].astype(int).tolist())
    rf = pd.read_csv(RF_HELDOUT) if RF_HELDOUT.exists() else pd.DataFrame()

    rows = []
    for i, row in enumerate(strong.itertuples(index=False), 1):
        dam = int(row.DAM_ID); hyl = int(row.Hylak_id); cap_meta = float(row.capacity_m3)
        product = "icesat2" if hyl in prod_ids["icesat2"] else "sentinel2"
        try:
            obs = read_resopsus_observations(dam)
            ctx, reason = validation_context(obs, cutoff_date=CUTOFF, min_training_days=365, min_validation_days=args.min_post2010_days)
            if ctx is None:
                continue
            pre = complete_observation_rows(obs); pre = pre[pre["date"] < SPLIT]["storage_m3"].to_numpy()
            pre = pre[np.isfinite(pre) & (pre >= 0)]
            if pre.size < 60:
                continue
            cap_eff = max(float(np.percentile(pre, 99)), 1.0)
            rec = {"dam_id": dam, "product": product, "cap_eff_mcm": cap_eff / 1e6}

            cb = chronos[product][chronos[product]["dam_id"].astype(int) == hyl]
            sb = starfit[starfit["dam_id"].astype(int) == dam]
            rb = rf[rf["dam_id"].astype(int) == dam] if len(rf) else pd.DataFrame()
            models = {"chronos_routed": cb, "starfit": sb}
            if len(rb) == 52:
                models["rf_heldout"] = rb
            for name, b in models.items():
                if len(b) != 52:
                    continue
                wb = rebase(b, cap_meta, cap_eff)
                obsm = daily_metrics(simulate_reservoir(ctx.validation, wb, ctx, dam_id=dam, capacity_m3=cap_eff,
                                     use_code=int(row.use_code), model_name=name, mode="RS_OBS"), cap_meta)
                simm = daily_metrics(simulate_reservoir(ctx.validation, wb, ctx, dam_id=dam, capacity_m3=cap_eff,
                                     use_code=int(row.use_code), model_name=name, mode="RS_SIM"), cap_meta)
                if obsm:
                    rec[f"{name}_release_nrmse"] = obsm["release_nrmse"]
                    rec[f"{name}_release_kge"] = obsm["release_kge"]
                if simm:
                    rec[f"{name}_sim_storage_frac_rmse"] = simm["storage_frac_rmse"]
            rows.append(rec)
            if i % 25 == 0:
                print(f"  {i}/{len(strong)} done")
        except Exception as exc:
            print(f"  dam {dam} ERROR: {exc}")

    df = pd.DataFrame(rows)
    df.to_csv(out / "daily_per_reservoir.csv", index=False)

    def med(c):
        return float(df[c].median()) if c in df.columns and df[c].notna().any() else float("nan")
    summary = []
    for name in ["chronos_routed", "starfit", "rf_heldout"]:
        summary.append({"model": name,
                        "release_nrmse_median": med(f"{name}_release_nrmse"),
                        "release_kge_median": med(f"{name}_release_kge"),
                        "sim_storage_frac_rmse_median": med(f"{name}_sim_storage_frac_rmse"),
                        "n_dams": int(df[f"{name}_release_nrmse"].notna().sum()) if f"{name}_release_nrmse" in df.columns else 0})
    sumdf = pd.DataFrame(summary)
    sumdf.to_csv(out / "daily_summary.csv", index=False)
    json.dump({"run_id": args.run_id, "selected_pairs": {p: f"q{a}_{b}" for p, (a, b) in pairs.items()},
               "n_dams": int(len(df)), "split": str(SPLIT.date())}, open(out / "manifest.json", "w"), indent=2)

    pd.set_option("display.width", 200)
    print(f"\n==== DAILY CHECK (ResOpsUS, {len(df)} dams, 2017+) ====")
    print("RS_OBS daily release + RS_SIM daily storage:")
    print(sumdf.to_string(index=False))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
