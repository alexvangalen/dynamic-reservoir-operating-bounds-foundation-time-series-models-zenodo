"""Zero-shot foundation-model screening on ResOpsUS weekly storage.

Compares probabilistic storage-fraction forecasts from candidate foundation
time series models on a representative subset of the 58-reservoir overlap
cohort. This is a forecast-quality screening only (Sub-question 1): no bound
conversion and no point-model routing.

Design mirrors the main Chronos pipeline (run_storage_only_bounds.py):
weekly W-SUN mean storage fraction, 512-week context, post-2010 evaluation.
Rolling origins every 26 weeks, 52-week horizon, quantiles 0.1..0.9.

Models:
  chronos2     amazon/chronos-2 (multivariate, covariate-capable)
  bolt         amazon/chronos-bolt-base (univariate, no covariates)
  moirai       Salesforce/moirai-1.1-R-base via uni2ts (optional)
  climatology  per-epiweek empirical quantiles of the context window

Usage:
  py chronos2/foundation_model_screening.py --smoke
  py chronos2/foundation_model_screening.py --models chronos2,bolt,climatology
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from resopsus_outflow_validation.observations import read_resopsus_observations
from resopsus_outflow_validation.paths import DEFAULT_CUTOFF_DATE, OUTPUT_ROOT

COHORT_CSV = (
    OUTPUT_ROOT / "turner_sentinel2_resops58_cap200_context2016" / "candidate_reservoirs.csv"
)
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
CONTEXT_WEEKS = 512
HORIZON_WEEKS = 52
ORIGIN_STEP_WEEKS = 26
SEASON_WEEKS = 52


def select_dams(n_per_category: int) -> pd.DataFrame:
    """Stratified pick: top-scoring dams from each use category of the 58-cohort."""
    cohort = pd.read_csv(COHORT_CSV)
    keep_cols = ["DAM_ID", "DAM_NAME", "STATE", "capacity_mcm", "use_category", "selection_score"]
    cohort = cohort[keep_cols].sort_values("selection_score", ascending=False)
    parts = [
        group.head(n_per_category)
        for _, group in cohort.groupby("use_category", sort=False)
    ]
    return pd.concat(parts).sort_values("selection_score", ascending=False).reset_index(drop=True)


def weekly_storage_series(dam_id: int, capacity_mcm: float) -> pd.Series | None:
    """Full weekly storage-fraction series (percent of capacity), gap-interpolated."""
    daily = read_resopsus_observations(dam_id)
    daily = daily[daily["storage_mcm"].notna()]
    if daily.empty or capacity_mcm <= 0:
        return None
    weekly = daily.set_index("date")["storage_mcm"].resample("W-SUN").mean()
    if weekly.dropna().shape[0] < CONTEXT_WEEKS // 2:
        return None
    full_index = pd.date_range(weekly.dropna().index.min(), weekly.dropna().index.max(), freq="W-SUN")
    weekly = weekly.reindex(full_index).interpolate(limit_direction="both")
    return (weekly / capacity_mcm * 100.0).clip(lower=0.0).rename("storage_pct")


def build_windows(series: pd.Series, cutoff: pd.Timestamp) -> list[dict]:
    """Rolling-origin (context, target) windows over the post-cutoff period."""
    windows = []
    test_index = series.index[series.index >= cutoff]
    if len(test_index) < HORIZON_WEEKS:
        return windows
    origin_pos = series.index.get_indexer([test_index[0]])[0]
    while origin_pos + HORIZON_WEEKS <= len(series):
        context = series.iloc[max(0, origin_pos - CONTEXT_WEEKS):origin_pos]
        target = series.iloc[origin_pos:origin_pos + HORIZON_WEEKS]
        if len(context) >= 104 and target.notna().all():
            windows.append({"origin": series.index[origin_pos], "context": context, "target": target})
        origin_pos += ORIGIN_STEP_WEEKS
    return windows


def epiweek_of(index: pd.DatetimeIndex) -> np.ndarray:
    week = index.isocalendar().week.to_numpy().astype(int)
    return np.clip(week, 1, 52)


# ---------------------------------------------------------------- forecasters
# Each forecaster maps a list of jobs (dicts with context/target) to an array
# of shape (n_jobs, len(QUANTILES), HORIZON_WEEKS).


def forecast_climatology(jobs: list[dict]) -> np.ndarray:
    out = np.empty((len(jobs), len(QUANTILES), HORIZON_WEEKS))
    for i, job in enumerate(jobs):
        ctx = job["context"]
        ctx_week = epiweek_of(ctx.index)
        tgt_week = epiweek_of(job["target"].index)
        frame = pd.DataFrame({"week": ctx_week, "value": ctx.to_numpy()})
        q_by_week = frame.groupby("week")["value"].quantile(QUANTILES).unstack()
        q_global = frame["value"].quantile(QUANTILES)
        for h, week in enumerate(tgt_week):
            row = q_by_week.loc[week] if week in q_by_week.index else q_global
            out[i, :, h] = row.to_numpy()
    return out


def forecast_chronos2(jobs: list[dict]) -> np.ndarray:
    from chronos import Chronos2Pipeline

    pipeline = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
    frames = []
    for i, job in enumerate(jobs):
        ctx = job["context"]
        frames.append(pd.DataFrame({"item_id": str(i), "timestamp": ctx.index, "target": ctx.to_numpy()}))
    context_df = pd.concat(frames, ignore_index=True)
    pred = pipeline.predict_df(
        context_df,
        prediction_length=HORIZON_WEEKS,
        quantile_levels=QUANTILES,
        id_column="item_id",
        timestamp_column="timestamp",
        target="target",
        batch_size=16,
    )
    out = np.empty((len(jobs), len(QUANTILES), HORIZON_WEEKS))
    cols = [str(q) if str(q) in pred.columns else q for q in QUANTILES]
    for i in range(len(jobs)):
        rows = pred[pred["item_id"] == str(i)].sort_values("timestamp")
        out[i] = rows[cols].to_numpy().T
    return out


def forecast_bolt(jobs: list[dict]) -> np.ndarray:
    import torch
    from chronos import BaseChronosPipeline

    pipeline = BaseChronosPipeline.from_pretrained(
        "amazon/chronos-bolt-base", device_map="cpu", torch_dtype=torch.float32
    )
    contexts = [torch.tensor(job["context"].to_numpy(), dtype=torch.float32) for job in jobs]
    out = np.empty((len(jobs), len(QUANTILES), HORIZON_WEEKS))
    batch = 32
    for start in range(0, len(contexts), batch):
        chunk = contexts[start:start + batch]
        quantiles, _ = pipeline.predict_quantiles(
            inputs=chunk, prediction_length=HORIZON_WEEKS, quantile_levels=QUANTILES
        )
        out[start:start + len(chunk)] = quantiles.numpy().transpose(0, 2, 1)
    return out


def forecast_moirai(jobs: list[dict]) -> np.ndarray:
    import torch
    from gluonts.dataset.pandas import PandasDataset
    from uni2ts.model.moirai import MoiraiForecast, MoiraiModule

    model = MoiraiForecast(
        module=MoiraiModule.from_pretrained("Salesforce/moirai-1.1-R-base"),
        prediction_length=HORIZON_WEEKS,
        context_length=CONTEXT_WEEKS,
        patch_size="auto",
        num_samples=200,
        target_dim=1,
        feat_dynamic_real_dim=0,
        past_feat_dynamic_real_dim=0,
    )
    predictor = model.create_predictor(batch_size=8)
    frames = {}
    for i, job in enumerate(jobs):
        ctx = job["context"]
        frames[str(i)] = pd.DataFrame({"target": ctx.to_numpy()}, index=ctx.index)
    dataset = PandasDataset(frames, target="target", freq="W-SUN")
    out = np.empty((len(jobs), len(QUANTILES), HORIZON_WEEKS))
    for forecast in predictor.predict(dataset):
        i = int(forecast.item_id)
        samples = forecast.samples  # (num_samples, horizon)
        out[i] = np.quantile(samples, QUANTILES, axis=0)
    return out


FORECASTERS = {
    "chronos2": forecast_chronos2,
    "bolt": forecast_bolt,
    "moirai": forecast_moirai,
    "climatology": forecast_climatology,
}

MODEL_LABELS = {
    "chronos2": "Chronos-2 (120M)",
    "bolt": "Chronos-Bolt base (205M)",
    "moirai": "Moirai-1.1-R base (91M)",
    "climatology": "Seasonal climatology",
}


# ------------------------------------------------------------------- metrics


def quantile_loss(y: np.ndarray, pred: np.ndarray, q: float) -> np.ndarray:
    diff = y - pred
    return np.maximum(q * diff, (q - 1) * diff)


def score_window(target: pd.Series, context: pd.Series, qpred: np.ndarray) -> dict:
    """Metrics for one (window, model) forecast. qpred: (n_quantiles, horizon)."""
    y = target.to_numpy()
    ql = np.stack([quantile_loss(y, qpred[k], q) for k, q in enumerate(QUANTILES)])
    denom = max(np.abs(y).mean(), 1e-9)
    median = qpred[QUANTILES.index(0.5)]
    # seasonal-naive reference: value 52 weeks earlier (context guaranteed >= 104)
    joined = np.concatenate([context.to_numpy(), y])
    naive = joined[len(context) - SEASON_WEEKS + np.arange(len(y))]
    naive_mae = max(np.abs(y - naive).mean(), 1e-9)
    lo, hi = qpred[QUANTILES.index(0.1)], qpred[QUANTILES.index(0.9)]
    return {
        "wql": float(2.0 * ql.mean() / denom),
        "mae_pct": float(np.abs(y - median).mean()),
        "rmae_vs_seasonal_naive": float(np.abs(y - median).mean() / naive_mae),
        "coverage_80": float(((y >= lo) & (y <= hi)).mean()),
        "width_80_pct": float((hi - lo).mean()),
        "ql_by_horizon": ql.mean(axis=0).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default="chronos2,bolt,moirai,climatology")
    parser.add_argument("--dams-per-category", type=int, default=6)
    parser.add_argument("--smoke", action="store_true", help="2 dams, 3 origins")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()

    run_id = args.run_id or datetime.now().strftime("foundation_model_screening_%Y%m%d")
    output = PROJECT_DIR / "validation_outputs" / run_id
    output.mkdir(parents=True, exist_ok=True)
    cutoff = pd.Timestamp(DEFAULT_CUTOFF_DATE)
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    dams = select_dams(2 if args.smoke else args.dams_per_category)
    if args.smoke:
        dams = dams.head(2)
    dams.to_csv(output / "screening_dams.csv", index=False)
    print(f"Selected {len(dams)} dams: {dams['DAM_NAME'].tolist()}")

    jobs: list[dict] = []
    for dam in dams.itertuples(index=False):
        series = weekly_storage_series(int(dam.DAM_ID), float(dam.capacity_mcm))
        if series is None:
            print(f"  skipping dam {dam.DAM_ID} ({dam.DAM_NAME}): insufficient weekly storage")
            continue
        windows = build_windows(series, cutoff)
        if args.smoke:
            windows = windows[:3]
        for window in windows:
            jobs.append({
                "dam_id": int(dam.DAM_ID), "dam_name": dam.DAM_NAME,
                "use_category": dam.use_category, **window,
            })
    print(f"Built {len(jobs)} forecast windows "
          f"({len(jobs) // max(dams['DAM_ID'].nunique(), 1)} per dam avg)")

    rows, fan_store, runtimes = [], {}, {}
    for model in models:
        if model not in FORECASTERS:
            print(f"  unknown model '{model}', skipping"); continue
        print(f"Running {model} on {len(jobs)} windows ...")
        t0 = time.time()
        try:
            qpreds = FORECASTERS[model](jobs)
        except Exception as exc:
            print(f"  {model} FAILED: {type(exc).__name__}: {exc}")
            runtimes[model] = {"status": f"failed: {type(exc).__name__}: {exc}"}
            continue
        runtimes[model] = {"status": "ok", "seconds": round(time.time() - t0, 1)}
        print(f"  done in {runtimes[model]['seconds']}s")
        for i, job in enumerate(jobs):
            metrics = score_window(job["target"], job["context"], qpreds[i])
            rows.append({
                "model": model, "dam_id": job["dam_id"], "dam_name": job["dam_name"],
                "use_category": job["use_category"],
                "origin": job["origin"].date().isoformat(), **metrics,
            })
        fan_store[model] = qpreds

    results = pd.DataFrame(rows)
    results.to_csv(output / "window_metrics.csv", index=False)

    agg_cols = ["wql", "mae_pct", "rmae_vs_seasonal_naive", "coverage_80", "width_80_pct"]
    per_dam = results.groupby(["model", "dam_id", "dam_name", "use_category"])[agg_cols].mean().reset_index()
    per_dam.to_csv(output / "per_dam_metrics.csv", index=False)
    summary = per_dam.groupby("model")[agg_cols].median().reset_index()
    summary["windows"] = results.groupby("model").size().reindex(summary["model"]).to_numpy()
    summary.to_csv(output / "model_summary.csv", index=False)
    print(summary.to_string(index=False))

    # persist fan-chart inputs for the report (first origin of two example dams)
    example_dams = dams["DAM_ID"].head(2).tolist()
    fans = []
    for i, job in enumerate(jobs):
        if job["dam_id"] not in example_dams:
            continue
        if job["origin"] != min(j["origin"] for j in jobs if j["dam_id"] == job["dam_id"]):
            continue
        for model, qpreds in fan_store.items():
            for h in range(HORIZON_WEEKS):
                fans.append({
                    "dam_id": job["dam_id"], "dam_name": job["dam_name"], "model": model,
                    "date": job["target"].index[h].date().isoformat(),
                    "observed": float(job["target"].iloc[h]),
                    **{f"q{int(q * 100)}": float(qpreds[i][k, h]) for k, q in enumerate(QUANTILES)},
                })
    pd.DataFrame(fans).to_csv(output / "example_forecasts.csv", index=False)

    manifest = {
        "run_id": run_id, "models": models, "model_labels": MODEL_LABELS,
        "quantiles": QUANTILES, "context_weeks": CONTEXT_WEEKS,
        "horizon_weeks": HORIZON_WEEKS, "origin_step_weeks": ORIGIN_STEP_WEEKS,
        "cutoff_date": DEFAULT_CUTOFF_DATE, "cohort_csv": str(COHORT_CSV),
        "dams": dams["DAM_ID"].tolist(), "n_windows": len(jobs),
        "runtimes": runtimes, "smoke": args.smoke,
    }
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Outputs written to: {output}")


if __name__ == "__main__":
    main()
