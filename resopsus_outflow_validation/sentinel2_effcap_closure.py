"""Sentinel-2 monthly storage closure on all 58, with P99 effective capacity.

This does what we actually agreed: define each reservoir's max storage as the
P99 of its pre-2017 observed (Sentinel-2) storage, re-base the bounds to that
reference (preserving absolute m3 levels), cap them at 100% of the P99 line, set
the point-model capacity to the P99 line, and run the Turner closure.

`meta` (metadata capacity, cap 100%) is scored alongside `p99` on an identical
2017+ yardstick so the comparison is apples-to-apples. Closure error is reported
as a fraction of metadata capacity (fixed across variants) and of effective
capacity, plus MCM.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .catalog import build_candidate_catalog
from .bounds import load_glolakes_sentinel2_starfit_bounds
from .observations import read_resopsus_observations, validation_context
from .glolakes_monthly_resopsus_validation import (
    load_glolakes_monthly_storage,
    simulate_reservoir_with_glolakes_monthly_storage,
)
from .paths import OUTPUT_ROOT, RF_DIR
from .bounds import starfit_parameters_to_weekly_bounds
from chronos2.bound_utils import chronos_forecast_to_weekly_bounds

PRED_DIR = Path("validation_outputs/chronos2_bound_predictions")
PRED_BY_PRODUCT = {
    "sentinel2": PRED_DIR / "glolakes_sentinel2_resops_5yr_context2016_bounds" / "chronos2_calendar_raw_predictions.csv.gz",
    "icesat2": PRED_DIR / "glolakes_icesat2_resops_5yr_context2016_bounds" / "chronos2_calendar_raw_predictions.csv.gz",
}
PARAMS_BY_PRODUCT = {"sentinel2": "params_glolakes_no_inf.csv", "icesat2": "params_glolakes_no_inf_iceSAT.csv"}
CUTOFF = "2010-01-01"
SPLIT = pd.Timestamp("2017-01-01")
# fuller grid so the best pair is well resolved
PAIRS = [(lo, hi) for lo in (30, 50, 70, 80, 85, 90, 95) for hi in (90, 95, 97, 99) if lo < hi]
CAP_DEFS = ["meta", "p99"]


def pair_label(lo, hi):
    return f"q{lo}_{hi}"


def product_starfit_by_hylak(params_file: str) -> pd.DataFrame:
    """STARFIT weekly bounds keyed by HydroLAKES id (dam_id column == hylak)."""
    pa = pd.read_csv(RF_DIR / params_file)
    pcol = [c for c in pa.columns if "hydro" in c.lower()][0]
    pa = pa.rename(columns={pcol: "dam_id"})
    pa["dam_id"] = pd.to_numeric(pa["dam_id"], errors="coerce")
    pa = pa.dropna(subset=["dam_id"]); pa["dam_id"] = pa["dam_id"].astype(int)
    return starfit_parameters_to_weekly_bounds(pa, id_col="dam_id", model_name="starfit")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--product", choices=["sentinel2", "icesat2"], default="sentinel2")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--min-post2010-days", type=int, default=1825)
    ap.add_argument("--holdout-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--predictions", type=Path, default=None, help="override prediction file (robustness variants)")
    ap.add_argument("--pairs", default=None, help="restrict to these pairs, e.g. 80/99,95/97")
    ap.add_argument("--point-model", default="turner", choices=["turner", "steyaert"],
                    help="reservoir release rule (turner=current scalar extraction, steyaert=faithful PCR-GLOBWB)")
    ap.add_argument("--release-multiplier", type=float, default=1.0,
                    help="scale avg outflow + weekly demand by this factor (bias correction; <1 = less outflow)")
    args = ap.parse_args()
    product = args.product
    years = round(args.min_post2010_days / 365)
    pm_suffix = "" if args.point_model == "turner" else f"_{args.point_model}"
    if not np.isclose(args.release_multiplier, 1.0):
        pm_suffix += f"_b{round(args.release_multiplier * 100):d}"
    run_id = args.run_id or f"{product}_effcap_closure_{years}yr{pm_suffix}"
    out = OUTPUT_ROOT / run_id
    out.mkdir(parents=True, exist_ok=True)

    global PAIRS
    if args.pairs:
        PAIRS = [tuple(int(x) for x in p.split("/")) for p in args.pairs.split(",")]
    pred_path = args.predictions or PRED_BY_PRODUCT[product]
    preds = pd.read_csv(pred_path, parse_dates=["timestamp"])
    chronos = {pair_label(lo, hi): chronos_forecast_to_weekly_bounds(
        preds, model_name=pair_label(lo, hi), lower_quantile=lo / 100, upper_quantile=hi / 100
    )[["dam_id", "epiweek", "flood_pct", "conservation_pct"]] for lo, hi in PAIRS}

    cat = build_candidate_catalog(min_post2010_days=args.min_post2010_days, cutoff_date=CUTOFF)
    params_ids = set(chronos[pair_label(*PAIRS[0])]["dam_id"].astype(int))  # hylak ids covered by this product
    s2 = cat[cat["cohort_strong_resopsus_all"]].copy()
    s2["Hylak_id"] = pd.to_numeric(s2["Hylak_id"], errors="coerce")
    s2 = s2.dropna(subset=["Hylak_id"]); s2["Hylak_id"] = s2["Hylak_id"].astype(int)
    s2 = s2[s2["Hylak_id"].isin(params_ids)].copy()
    starfit = product_starfit_by_hylak(PARAMS_BY_PRODUCT[product])  # keyed by hylak (dam_id col == hylak)
    print(f"[{product}] cohort: {len(s2)} reservoirs")

    monthly_all = load_glolakes_monthly_storage(product, s2["Hylak_id"].tolist(), start_date=CUTOFF)
    idc = "hydrolakes_id"
    monthly_all["glolakes_storage_m3"] = monthly_all["glolakes_storage_mcm"] * 1e6

    rows = []
    for i, row in enumerate(s2.itertuples(index=False), 1):
        dam = int(row.DAM_ID); hyl = int(row.Hylak_id); cap_meta = float(row.capacity_m3)
        try:
            obs = read_resopsus_observations(dam)
            ctx, reason = validation_context(obs, cutoff_date=CUTOFF, min_training_days=365, min_validation_days=args.min_post2010_days)
            if ctx is None:
                print(f"  [{i}] dam {dam} skip ctx: {reason}"); continue
            if not np.isclose(args.release_multiplier, 1.0):
                ctx = dataclasses.replace(
                    ctx, average_outflow_m3_day=ctx.average_outflow_m3_day * args.release_multiplier,
                    demand_by_week_m3_day=ctx.demand_by_week_m3_day * args.release_multiplier)
            mon = monthly_all[monthly_all[idc] == hyl][["date", "glolakes_storage_m3", "glolakes_storage_mcm"]].copy()
            mon["date"] = pd.to_datetime(mon["date"])
            pre = mon[mon["date"] < SPLIT]["glolakes_storage_m3"].to_numpy()
            pre = pre[np.isfinite(pre) & (pre >= 0)]
            if pre.size < 12:
                print(f"  [{i}] dam {dam} skip: few pre-split S2 months"); continue
            caps = {"meta": cap_meta, "p99": max(float(np.percentile(pre, 99)), 1.0)}

            models = {f"chronos_{k}": v[v["dam_id"].astype(int) == hyl][["epiweek", "flood_pct", "conservation_pct"]]
                      for k, v in chronos.items()}
            sb = starfit[starfit["dam_id"].astype(int) == hyl][["epiweek", "flood_pct", "conservation_pct"]]
            if len(sb) == 52:
                models["starfit"] = sb

            for cdef in CAP_DEFS:
                cap_eff = caps[cdef]
                r = cap_meta / cap_eff
                for mdl, b in models.items():
                    if len(b) != 52:
                        continue
                    wb = b.copy()
                    wb["flood_pct"] = np.clip(pd.to_numeric(wb["flood_pct"]) * r, 0, 100)
                    wb["conservation_pct"] = np.clip(pd.to_numeric(wb["conservation_pct"]) * r, 0, 100)
                    wb["flood_pct"] = np.maximum(wb["flood_pct"], wb["conservation_pct"])
                    sim = simulate_reservoir_with_glolakes_monthly_storage(
                        ctx.validation, wb, mon, ctx, dam_id=dam, capacity_m3=cap_eff,
                        use_code=int(row.use_code), model_name=mdl, point_model=args.point_model,
                        use_category=str(row.use_category),
                    )
                    if sim.empty:
                        continue
                    chk = sim[(sim["storage_state_source"] == "glolakes_monthly")
                              & sim["simulated_storage_before_reset_m3"].notna()
                              & sim["glolakes_reset_storage_m3"].notna()].copy()
                    chk["date"] = pd.to_datetime(chk["date"])
                    chk = chk[chk["date"] >= SPLIT]
                    if len(chk) < 3:
                        continue
                    err_m3 = (chk["simulated_storage_before_reset_m3"] - chk["glolakes_reset_storage_m3"]).to_numpy()
                    rows.append({
                        "dam_id": dam, "cap_def": cdef, "model": mdl,
                        "checkpoints": int(len(chk)),
                        "rmse_frac_metacap": float(np.sqrt(np.mean((err_m3 / cap_meta) ** 2))),
                        "mae_frac_metacap": float(np.mean(np.abs(err_m3 / cap_meta))),
                        "rmse_frac_effcap": float(np.sqrt(np.mean((err_m3 / cap_eff) ** 2))),
                        "median_abs_mcm": float(np.median(np.abs(err_m3)) / 1e6),
                        "obs_max_over_meta": float(pre.max() / cap_meta),
                    })
            print(f"  [{i}/{len(s2)}] dam {dam} done (P99={caps['p99']/1e6:.0f} MCM, meta={cap_meta/1e6:.0f}, obs max={pre.max()/cap_meta*100:.0f}%)")
        except Exception as exc:
            print(f"  [{i}] dam {dam} ERROR: {exc}")

    df = pd.DataFrame(rows)
    df.to_csv(out / "per_reservoir_closure.csv", index=False)

    # ---- 80/20 dam holdout: select best chronos pair on TRAIN dams, report on TEST dams ----
    all_dams = sorted(df["dam_id"].unique())
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(all_dams)
    n_test = max(1, round(len(perm) * args.holdout_frac))
    test_dams = set(int(x) for x in perm[:n_test])
    train_dams = set(int(x) for x in perm[n_test:])
    df["split"] = df["dam_id"].apply(lambda d: "test" if int(d) in test_dams else "train")
    df.to_csv(out / "per_reservoir_closure.csv", index=False)

    summ = []
    for cdef in CAP_DEFS:
        sub = df[df.cap_def == cdef]
        chr = sub[sub.model.str.startswith("chronos_")]
        train_chr = chr[chr.split == "train"]
        by_train = train_chr.groupby("model")["rmse_frac_metacap"].median().sort_values()
        if not len(by_train):
            continue
        bp = by_train.index[0]  # selected on TRAIN only
        for grp, name in [("train", bp), ("test", bp)]:
            t = chr[(chr.model == bp) & (chr.split == grp)]
            summ.append({"cap_def": cdef, "kind": f"best_chronos_{grp}", "model": bp.replace("chronos_", ""),
                         "median_rmse_pct_metacap": float(t.rmse_frac_metacap.median() * 100),
                         "mean_rmse_pct_metacap": float(t.rmse_frac_metacap.mean() * 100),
                         "median_mae_pct_metacap": float(t.mae_frac_metacap.median() * 100),
                         "dams": int(t.dam_id.nunique())})
        for grp in ["train", "test"]:
            sf = sub[(sub.model == "starfit") & (sub.split == grp)]
            if len(sf):
                summ.append({"cap_def": cdef, "kind": f"starfit_{grp}", "model": "starfit",
                             "median_rmse_pct_metacap": float(sf.rmse_frac_metacap.median() * 100),
                             "mean_rmse_pct_metacap": float(sf.rmse_frac_metacap.mean() * 100),
                             "median_mae_pct_metacap": float(sf.mae_frac_metacap.median() * 100),
                             "dams": int(sf.dam_id.nunique())})
    summary = pd.DataFrame(summ)
    summary.to_csv(out / "summary.csv", index=False)
    # full chronos grid per cap_def, TRAIN-median (selection basis)
    grid = (df[df.model.str.startswith("chronos_") & (df.split == "train")]
            .groupby(["cap_def", "model"])["rmse_frac_metacap"]
            .median().mul(100).reset_index(name="train_median_rmse_pct_metacap")
            .sort_values(["cap_def", "train_median_rmse_pct_metacap"]))
    grid.to_csv(out / "chronos_grid.csv", index=False)
    json.dump({"run_id": run_id, "product": product, "min_post2010_days": args.min_post2010_days,
               "n_dams": len(all_dams), "n_train": len(train_dams), "n_test": len(test_dams), "seed": args.seed,
               "pairs": [pair_label(*p) for p in PAIRS], "cap_defs": CAP_DEFS,
               "split": str(SPLIT.date()), "yardstick": "closure err / metadata cap, 2017+ test; pair selected on 80% train dams"},
              open(out / "manifest.json", "w"), indent=2)

    pd.set_option("display.width", 200)
    print(f"\n==== {product} closure | {len(all_dams)} dams ({len(train_dams)} train / {len(test_dams)} test) | 2017+ ====")
    print(summary.to_string(index=False))
    print("\n==== Chronos grid TRAIN-median RMSE %% metadata cap (selection basis) ====")
    for cdef in CAP_DEFS:
        print(f"\n[{cdef}]")
        print(grid[grid.cap_def == cdef].head(6).to_string(index=False))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
