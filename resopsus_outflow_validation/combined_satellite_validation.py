"""Combined product-routed satellite monthly-closure validation (headline).

Deployment policy: each reservoir uses ONE satellite product -- ICESat-2 if it has
ICESat-2 coverage (it closes slightly better), else Sentinel-2 -- with that
product's own quantile pair (selected in the 80/20 dam-holdout sweep) and capacity
= P99 of pre-2017 satellite storage, bounds capped at 100% of P99.

Validates the routed Chronos policy against the existing per-product RF-STARFIT
(direct) and GloLakes STARFIT bounds (no retraining). Monthly satellite storage
closure, 2017+ test, error as % of metadata capacity.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .catalog import build_candidate_catalog
from .observations import read_resopsus_observations, validation_context
from .glolakes_monthly_resopsus_validation import (
    load_glolakes_monthly_storage, simulate_reservoir_with_glolakes_monthly_storage,
)
from .sentinel2_effcap_closure import product_starfit_by_hylak, PRED_BY_PRODUCT, PARAMS_BY_PRODUCT, pair_label
from .paths import OUTPUT_ROOT, RF_DIR
from chronos2.bound_utils import chronos_forecast_to_weekly_bounds

RF_DIRECT = {
    "sentinel2": Path("validation_outputs/glolakes_bound_validation/glolakes_sentinel2_full_direct_bounds_postfix_20260513/weekly_bound_predictions.csv"),
    "icesat2": Path("validation_outputs/glolakes_bound_validation/glolakes_icesat2_full_direct_bounds_postfix_20260513/weekly_bound_predictions.csv"),
}
CUTOFF = "2010-01-01"
SPLIT = pd.Timestamp("2017-01-01")


def selected_pair(product: str, sweep_suffix: str = "") -> tuple[int, int]:
    summ = pd.read_csv(OUTPUT_ROOT / f"{product}_effcap_closure_5yr{sweep_suffix}" / "summary.csv")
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--min-post2010-days", type=int, default=1825)
    ap.add_argument("--point-model", default="turner", choices=["turner", "steyaert"],
                    help="reservoir release rule (turner=current scalar extraction, steyaert=faithful PCR-GLOBWB)")
    ap.add_argument("--release-multiplier", type=float, default=1.0,
                    help="scale avg outflow + weekly demand by this factor (bias correction; <1 = less outflow)")
    args = ap.parse_args()
    sweep_suffix = "" if args.point_model == "turner" else f"_{args.point_model}"
    if not np.isclose(args.release_multiplier, 1.0):
        sweep_suffix += f"_b{round(args.release_multiplier * 100):d}"
    run_id = args.run_id or f"combined_satellite_validation_5yr{sweep_suffix}"
    out = OUTPUT_ROOT / run_id
    out.mkdir(parents=True, exist_ok=True)

    pairs = {p: selected_pair(p, sweep_suffix) for p in PRED_BY_PRODUCT}
    print("Selected pairs:", {p: f"q{a}_{b}" for p, (a, b) in pairs.items()})

    prod_ids, chronos, starfit, rf = {}, {}, {}, {}
    for p, pf in PARAMS_BY_PRODUCT.items():
        pa = pd.read_csv(RF_DIR / pf); pc = [c for c in pa.columns if "hydro" in c.lower()][0]
        prod_ids[p] = set(pd.to_numeric(pa[pc], errors="coerce").dropna().astype(int))
        preds = pd.read_csv(PRED_BY_PRODUCT[p], parse_dates=["timestamp"]); lo, hi = pairs[p]
        chronos[p] = chronos_forecast_to_weekly_bounds(preds, model_name=f"q{lo}_{hi}",
                                                       lower_quantile=lo/100, upper_quantile=hi/100)[
            ["dam_id", "epiweek", "flood_pct", "conservation_pct"]]
        starfit[p] = product_starfit_by_hylak(pf)
        if RF_DIRECT[p].exists():
            rfb = pd.read_csv(RF_DIRECT[p])
            rfb = rfb[rfb["model_name"] == "rf_starfit"] if "model_name" in rfb.columns else rfb
            rf[p] = rfb

    cat = build_candidate_catalog(min_post2010_days=args.min_post2010_days, cutoff_date=CUTOFF)
    strong = cat[cat["cohort_strong_resopsus_all"]].copy()
    strong["Hylak_id"] = pd.to_numeric(strong["Hylak_id"], errors="coerce")
    union_ids = prod_ids["sentinel2"] | prod_ids["icesat2"]
    strong = strong[strong["Hylak_id"].isin(union_ids)].copy(); strong["Hylak_id"] = strong["Hylak_id"].astype(int)
    print(f"Union cohort: {len(strong)} dams")

    monthly_cache = {p: load_glolakes_monthly_storage(p, strong["Hylak_id"].tolist(), start_date=CUTOFF) for p in PRED_BY_PRODUCT}
    for p in monthly_cache:
        monthly_cache[p]["date"] = pd.to_datetime(monthly_cache[p]["date"])
        monthly_cache[p]["glolakes_storage_m3"] = monthly_cache[p]["glolakes_storage_mcm"] * 1e6

    rows = []
    for i, row in enumerate(strong.itertuples(index=False), 1):
        dam = int(row.DAM_ID); hyl = int(row.Hylak_id); cap_meta = float(row.capacity_m3)
        product = "icesat2" if hyl in prod_ids["icesat2"] else "sentinel2"
        try:
            obs = read_resopsus_observations(dam)
            ctx, reason = validation_context(obs, cutoff_date=CUTOFF, min_training_days=365, min_validation_days=args.min_post2010_days)
            if ctx is None:
                continue
            if not np.isclose(args.release_multiplier, 1.0):
                ctx = dataclasses.replace(
                    ctx, average_outflow_m3_day=ctx.average_outflow_m3_day * args.release_multiplier,
                    demand_by_week_m3_day=ctx.demand_by_week_m3_day * args.release_multiplier)
            mon = monthly_cache[product]
            m = mon[mon["hydrolakes_id"] == hyl][["date", "glolakes_storage_m3", "glolakes_storage_mcm"]].copy()
            pre = m[m["date"] < SPLIT]["glolakes_storage_m3"].to_numpy(); pre = pre[np.isfinite(pre) & (pre >= 0)]
            if pre.size < 12:
                continue
            cap_eff = max(float(np.percentile(pre, 99)), 1.0)
            rec = {"dam_id": dam, "product": product, "cap_eff_mcm": cap_eff / 1e6}
            models = {"chronos_routed": chronos[product][chronos[product]["dam_id"].astype(int) == hyl],
                      "starfit": starfit[product][starfit[product]["dam_id"].astype(int) == hyl]}
            if product in rf:
                models["rf_starfit"] = rf[product][rf[product]["dam_id"].astype(int) == hyl]
            for name, b in models.items():
                if len(b) != 52:
                    continue
                wb = rebase(b, cap_meta, cap_eff)
                sim = simulate_reservoir_with_glolakes_monthly_storage(
                    ctx.validation, wb, m, ctx, dam_id=dam, capacity_m3=cap_eff,
                    use_code=int(row.use_code), model_name=name, point_model=args.point_model, use_category=str(row.use_category))
                if sim.empty:
                    continue
                sim["date"] = pd.to_datetime(sim["date"])
                chk = sim[(sim["storage_state_source"] == "glolakes_monthly")
                          & sim["simulated_storage_before_reset_m3"].notna()
                          & sim["glolakes_reset_storage_m3"].notna()]
                chk = chk[chk["date"] >= SPLIT]
                if len(chk) < 3:
                    continue
                err = (chk["simulated_storage_before_reset_m3"] - chk["glolakes_reset_storage_m3"]).to_numpy()
                rec[f"{name}_rmse_pctcap"] = float(np.sqrt(np.mean((err / cap_meta) ** 2)) * 100)
                rec[f"{name}_mae_pctcap"] = float(np.mean(np.abs(err / cap_meta)) * 100)
                rec[f"{name}_bias_pctcap"] = float(np.mean(err / cap_meta) * 100)  # signed: neg = sim too low
            rows.append(rec)
            if i % 25 == 0:
                print(f"  {i}/{len(strong)} done")
        except Exception as exc:
            print(f"  dam {dam} ERROR: {exc}")

    df = pd.DataFrame(rows)
    df.to_csv(out / "combined_per_reservoir.csv", index=False)

    def stat(c, f):
        return float(f(df[c].dropna())) if c in df.columns and df[c].notna().any() else float("nan")
    summary = []
    for name in ["chronos_routed", "starfit", "rf_starfit"]:
        c = f"{name}_rmse_pctcap"
        summary.append({"model": name, "median_rmse_pctcap": stat(c, np.median), "mean_rmse_pctcap": stat(c, np.mean),
                        "median_mae_pctcap": stat(f"{name}_mae_pctcap", np.median),
                        "median_bias_pctcap": stat(f"{name}_bias_pctcap", np.median),
                        "mean_bias_pctcap": stat(f"{name}_bias_pctcap", np.mean),
                        "n_dams": int(df[c].notna().sum()) if c in df.columns else 0})
    sumdf = pd.DataFrame(summary)
    sumdf.to_csv(out / "combined_summary.csv", index=False)
    # product split counts
    routing = df["product"].value_counts().to_dict()
    json.dump({"run_id": run_id, "point_model": args.point_model,
               "selected_pairs": {p: f"q{a}_{b}" for p, (a, b) in pairs.items()},
               "n_dams": int(len(df)), "routing": routing, "split": str(SPLIT.date())},
              open(out / "manifest.json", "w"), indent=2)

    pd.set_option("display.width", 200)
    print(f"\n==== COMBINED ROUTED SATELLITE CLOSURE ({len(df)} dams: {routing}) 2017+ ====")
    print(sumdf.to_string(index=False))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
