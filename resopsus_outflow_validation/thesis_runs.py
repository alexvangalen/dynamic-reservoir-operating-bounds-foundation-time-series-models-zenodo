"""Build the defensible comparison runs used in the thesis results dossier.

The module does not train Chronos again. It rescales and scores existing
Chronos-2 weekly-bound predictions through the same POINTDATA-compatible
Turner wrapper as all other bound providers. A new random-forest baseline is
trained for the ResOpsUS cohort with every evaluated dam removed from training.

Two experiments are generated:

``resopsus_58``
    Complete post-2010 ResOpsUS outflow/storage validation for the 58 strong
    dams that also have GloLakes/Sentinel-2 STARFIT bounds.

``glolakes_bridge_15``
    The subset of those dams that was held out in the global GloLakes/
    Sentinel-2 RF split. This routes globally derived bounds through the local
    pointmodel and scores them against observed ResOpsUS outflow/storage.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from run_rf_validation import RANDOM_STATE as RF_RANDOM_STATE
from run_rf_validation import VALIDATION_LABEL_COLUMNS, prepare_resopsus_rf_data

from .bounds import starfit_parameters_to_weekly_bounds
from .catalog import build_candidate_catalog
from .paths import OUTPUT_ROOT, PROJECT_DIR, RANDOM_STATE
from .runner import run_benchmark


if RANDOM_STATE != RF_RANDOM_STATE:
    raise RuntimeError("RF and pointmodel validation seeds must agree.")

VALIDATION_OUTPUTS = PROJECT_DIR / "validation_outputs"
INPUT_ROOT = VALIDATION_OUTPUTS / "thesis_dossier_inputs"
RESOPS_INPUT_DIR = INPUT_ROOT / "resopsus_58"
BRIDGE_INPUT_DIR = INPUT_ROOT / "glolakes_bridge_15"

RESOPS_CHRONOS_SOURCE = (
    VALIDATION_OUTPUTS
    / "chronos2_bound_predictions"
    / "hess_rf_overlap_chronos_bounds_20260521"
    / "chronos2_weekly_bound_predictions.csv"
)
RESOPS_CHRONOS_CONTEXT = (
    VALIDATION_OUTPUTS
    / "chronos2_covariates"
    / "hess_rf_overlap_chronos_covariates_20260521"
    / "chronos2_covariate_manifest.json"
)
GLOLAKES_CHRONOS_SOURCE = (
    VALIDATION_OUTPUTS
    / "chronos2_bound_predictions"
    / "glolakes_sentinel2_full_chronos2_bounds_postfix_20260513"
    / "chronos2_weekly_bound_predictions.csv"
)
GLOLAKES_RF_PREDICTIONS = (
    VALIDATION_OUTPUTS
    / "rf_starfit_validation"
    / "glolakes_sentinel2"
    / "rf_parameter_predictions.csv"
)
GLOLAKES_RF_SPLIT = (
    VALIDATION_OUTPUTS / "rf_starfit_validation" / "glolakes_sentinel2" / "rf_split_manifest.csv"
)

RESOPS_MODELS = [
    "observed_starfit",
    "rf_resopsus_cohort_heldout",
    "chronos_resops_calendar",
    "chronos_resops_storage_only",
    "chronos_resops_no_future_inflow",
    "glolakes_sentinel2_starfit",
    "generic_10_75",
]
BRIDGE_MODELS = [
    "observed_starfit",
    "glolakes_sentinel2_starfit",
    "rf_glolakes_s2_heldout",
    "chronos_glolakes_s2_calendar",
    "chronos_glolakes_s2_storage_only",
    "generic_10_75",
]

RESOPS_RUN_ID = "thesis_resopsus_chronos_rf_58_20260526"
RESOPS_EXAMPLE_RUN_ID = "thesis_resopsus_chronos_rf_examples_5_20260526"
BRIDGE_RUN_ID = "thesis_glolakes_bridge_15_20260526"
BRIDGE_EXAMPLE_RUN_ID = "thesis_glolakes_bridge_examples_5_20260526"


def _write_json(path: Path, data: dict[str, object]) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def selected_resopsus_catalog() -> pd.DataFrame:
    """Return the fixed, complete-observation GloLakes-overlap cohort."""
    catalog = build_candidate_catalog()
    selected = catalog[catalog["cohort_glolakes_sentinel2_overlap"]].copy()
    selected["DAM_ID"] = selected["DAM_ID"].astype(int)
    selected["Hylak_id"] = pd.to_numeric(selected["Hylak_id"], errors="coerce").astype("Int64")
    selected = selected.sort_values("DAM_ID").reset_index(drop=True)
    if selected["DAM_ID"].nunique() != 58:
        raise RuntimeError(f"Expected 58 strict GloLakes-overlap dams, found {selected['DAM_ID'].nunique()}.")
    return selected


def build_resopsus_rf_bounds(selected: pd.DataFrame) -> Path:
    """Train RF without the 58 evaluated dams and export their predicted bounds."""
    RESOPS_INPUT_DIR.mkdir(parents=True, exist_ok=True)
    features, labels, dam_ids = prepare_resopsus_rf_data()
    ids = pd.to_numeric(dam_ids, errors="coerce").astype(int)
    evaluation_ids = set(selected["DAM_ID"].astype(int))
    evaluation_mask = ids.isin(evaluation_ids)
    available_ids = set(ids[evaluation_mask])
    missing = sorted(evaluation_ids.difference(available_ids))
    if missing:
        raise RuntimeError(f"Strict ResOpsUS dams absent from RF feature table: {missing}")

    train_features = features.loc[~evaluation_mask].copy()
    train_labels = labels.loc[~evaluation_mask].copy()
    evaluation_features = features.loc[evaluation_mask].copy()
    evaluation_row_ids = ids.loc[evaluation_mask].reset_index(drop=True)

    model = RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE, oob_score=True)
    model.fit(train_features, train_labels)
    predicted = pd.DataFrame(model.predict(evaluation_features), columns=VALIDATION_LABEL_COLUMNS)
    predicted.insert(0, "dam_id", evaluation_row_ids)
    predicted = predicted.sort_values("dam_id").drop_duplicates("dam_id")
    predicted.to_csv(RESOPS_INPUT_DIR / "rf_resopsus_cohort_heldout_parameters.csv", index=False)

    bounds = starfit_parameters_to_weekly_bounds(
        predicted,
        model_name="rf_resopsus_cohort_heldout",
        bound_source="retrained_resopsus_RF_excluding_all_58_evaluation_dams_seed42",
    )
    output = RESOPS_INPUT_DIR / "rf_resopsus_cohort_heldout_weekly_bounds.csv"
    bounds.to_csv(output, index=False)

    split = pd.DataFrame({"dam_id": ids, "split": evaluation_mask.map({True: "evaluation", False: "train"})})
    split["random_state"] = RANDOM_STATE
    split.to_csv(RESOPS_INPUT_DIR / "rf_resopsus_cohort_heldout_split_manifest.csv", index=False)
    _write_json(
        RESOPS_INPUT_DIR / "rf_resopsus_cohort_heldout_manifest.json",
        {
            "model_name": "rf_resopsus_cohort_heldout",
            "description": "Reproducibly retrained ResOpsUS RF; all 58 evaluated dams excluded from training.",
            "not_hess_saved_output": True,
            "random_state": RANDOM_STATE,
            "n_estimators": 100,
            "training_reservoirs": int((~evaluation_mask).sum()),
            "evaluation_reservoirs": int(evaluation_mask.sum()),
            "features": int(train_features.shape[1]),
            "oob_score": float(model.oob_score_),
            "evaluation_ids": sorted(evaluation_ids),
        },
    )
    return output


def build_resopsus_chronos_bounds(selected: pd.DataFrame) -> Path:
    """Select the leakage-safe saved Chronos variants for the 58-dam run."""
    if not RESOPS_CHRONOS_SOURCE.exists():
        raise FileNotFoundError(RESOPS_CHRONOS_SOURCE)
    RESOPS_INPUT_DIR.mkdir(parents=True, exist_ok=True)
    source = pd.read_csv(RESOPS_CHRONOS_SOURCE)
    rename = {
        "chronos2_calendar": "chronos_resops_calendar",
        "chronos2_storage_only": "chronos_resops_storage_only",
        "chronos2_inflow_demand_no_future_inflow": "chronos_resops_no_future_inflow",
    }
    source = source[source["model_name"].isin(rename)].copy()
    source["model_name"] = source["model_name"].map(rename)
    source["dam_id"] = source["dam_id"].astype(int)
    source = source[source["dam_id"].isin(set(selected["DAM_ID"]))].copy()
    counts = source.groupby(["model_name", "dam_id"]).size()
    if len(counts) != 3 * 58 or not counts.eq(52).all():
        raise RuntimeError("Saved ResOpsUS Chronos bounds do not contain 52 weeks for all 58 dams and variants.")
    source["bound_source"] = "Chronos2_saved_bounds_pre2010_context"
    output = RESOPS_INPUT_DIR / "chronos_resops_pre2010_weekly_bounds.csv"
    source.to_csv(output, index=False)

    context = {}
    if RESOPS_CHRONOS_CONTEXT.exists():
        context = json.loads(RESOPS_CHRONOS_CONTEXT.read_text(encoding="utf-8"))
    _write_json(
        RESOPS_INPUT_DIR / "chronos_resops_pre2010_manifest.json",
        {
            "source_file": str(RESOPS_CHRONOS_SOURCE),
            "source_folder_note": "The legacy hess_rf_overlap name predates the audit; it is the 58-dam GloLakes overlap cohort and does not make these RF bounds.",
            "selected_variants": rename,
            "primary_leakage_rule": "Post-2010 storage and release are not Chronos inputs; no future observed inflow variant is included in the primary comparison.",
            "upstream_context_manifest": context,
        },
    )
    return output


def global_bridge_catalog(selected: pd.DataFrame) -> pd.DataFrame:
    """Return strict ResOpsUS dams held out in the GloLakes RF experiment."""
    split = pd.read_csv(GLOLAKES_RF_SPLIT)
    heldout = set(pd.to_numeric(split.loc[split["split"] == "test", "source_id"], errors="coerce").dropna().astype(int))
    bridge = selected[selected["Hylak_id"].astype(int).isin(heldout)].copy()
    bridge = bridge.sort_values("DAM_ID").reset_index(drop=True)
    if bridge["DAM_ID"].nunique() != 15:
        raise RuntimeError(f"Expected 15 global-heldout bridge reservoirs, found {bridge['DAM_ID'].nunique()}.")
    return bridge


def build_glolakes_bridge_bounds(bridge: pd.DataFrame) -> tuple[Path, Path]:
    """Map globally generated RF and Chronos bounds into ResOpsUS dam IDs."""
    BRIDGE_INPUT_DIR.mkdir(parents=True, exist_ok=True)
    mapping = bridge[["DAM_ID", "Hylak_id"]].copy()
    mapping["Hylak_id"] = mapping["Hylak_id"].astype(int)

    rf = pd.read_csv(GLOLAKES_RF_PREDICTIONS)
    rf["source_id"] = pd.to_numeric(rf["source_id"], errors="coerce").astype("Int64")
    rf = mapping.merge(rf, left_on="Hylak_id", right_on="source_id", how="inner")
    rf["dam_id"] = rf["DAM_ID"].astype(int)
    if rf["dam_id"].nunique() != 15:
        raise RuntimeError("Not all 15 bridge dams have global held-out RF predictions.")
    rf_bounds = starfit_parameters_to_weekly_bounds(
        rf,
        model_name="rf_glolakes_s2_heldout",
        bound_source="GloLakes_Sentinel2_RF_heldout_predictions_seed42",
    )
    rf_output = BRIDGE_INPUT_DIR / "rf_glolakes_s2_heldout_weekly_bounds.csv"
    rf_bounds.to_csv(rf_output, index=False)

    chronos = pd.read_csv(GLOLAKES_CHRONOS_SOURCE)
    chronos = chronos[chronos["model_name"].isin(["chronos2_storage_only", "chronos2_calendar"])].copy()
    chronos["dam_id"] = pd.to_numeric(chronos["dam_id"], errors="coerce").astype("Int64")
    chronos = mapping.merge(chronos, left_on="Hylak_id", right_on="dam_id", how="inner")
    chronos["dam_id"] = chronos["DAM_ID"].astype(int)
    chronos["model_name"] = chronos["model_name"].replace(
        {
            "chronos2_storage_only": "chronos_glolakes_s2_storage_only",
            "chronos2_calendar": "chronos_glolakes_s2_calendar",
        }
    )
    counts = chronos.groupby(["model_name", "dam_id"]).size()
    if len(counts) != 2 * 15 or not counts.eq(52).all():
        raise RuntimeError("Mapped GloLakes Chronos bounds are incomplete for the bridge reservoirs.")
    chronos["bound_source"] = "Chronos2_GloLakes_Sentinel2_history"
    chronos_output = BRIDGE_INPUT_DIR / "chronos_glolakes_s2_weekly_bounds.csv"
    chronos[
        ["model_name", "dam_id", "epiweek", "flood_pct", "conservation_pct", "bound_source"]
    ].to_csv(chronos_output, index=False)
    _write_json(
        BRIDGE_INPUT_DIR / "glolakes_bridge_manifest.json",
        {
            "description": "Globally derived bounds routed through the POINTDATA-compatible wrapper and evaluated with observed ResOpsUS output.",
            "reservoirs": int(bridge["DAM_ID"].nunique()),
            "dam_ids": bridge["DAM_ID"].astype(int).tolist(),
            "hydrolakes_ids": bridge["Hylak_id"].astype(int).tolist(),
            "rf_source": str(GLOLAKES_RF_PREDICTIONS),
            "chronos_source": str(GLOLAKES_CHRONOS_SOURCE),
            "interpretation_limit": "This is a global-bound to observed-outflow bridge, not a temporally held-out PCR-GLOBWB run. GloLakes contains storage, not observed inflow/outflow.",
        },
    )
    return rf_output, chronos_output


def select_example_dams(metrics_path: Path, comparison_model: str, baseline_model: str, count: int = 5) -> list[int]:
    """Choose wins, middle cases and losses using RS_SIM release nRMSE delta."""
    metrics = pd.read_csv(metrics_path)
    relevant = metrics[
        (metrics["simulation_mode"] == "RS_SIM") & metrics["model_name"].isin([comparison_model, baseline_model])
    ]
    pivot = relevant.pivot(index="dam_id", columns="model_name", values="release_nrmse").dropna()
    pivot["delta_release_nrmse"] = pivot[comparison_model] - pivot[baseline_model]
    ordered = pivot.sort_values("delta_release_nrmse")
    positions = [0, len(ordered) // 4, len(ordered) // 2, (3 * len(ordered)) // 4, len(ordered) - 1]
    chosen: list[int] = []
    for position in positions:
        dam_id = int(ordered.iloc[position].name)
        if dam_id not in chosen:
            chosen.append(dam_id)
    for dam_id in ordered.index:
        if len(chosen) >= count:
            break
        if int(dam_id) not in chosen:
            chosen.append(int(dam_id))
    return chosen[:count]


def run_dossier_benchmarks(write_examples: bool = True) -> dict[str, str | list[int]]:
    """Prepare inputs and execute both comparable pointmodel experiments."""
    selected = selected_resopsus_catalog()
    rf_resops = build_resopsus_rf_bounds(selected)
    chronos_resops = build_resopsus_chronos_bounds(selected)

    resops_dir = run_benchmark(
        run_id=RESOPS_RUN_ID,
        cohort="glolakes_sentinel2_overlap",
        extra_bounds_csv=[str(rf_resops), str(chronos_resops)],
        include_glolakes_sentinel2_starfit=True,
        model_order=",".join(RESOPS_MODELS),
        no_daily_output=True,
    )
    resops_examples = select_example_dams(
        resops_dir / "reservoir_metrics.csv",
        comparison_model="chronos_resops_calendar",
        baseline_model="rf_resopsus_cohort_heldout",
    )

    bridge = global_bridge_catalog(selected)
    rf_bridge, chronos_bridge = build_glolakes_bridge_bounds(bridge)
    bridge_dir = run_benchmark(
        run_id=BRIDGE_RUN_ID,
        cohort="glolakes_sentinel2_overlap",
        dam_ids=bridge["DAM_ID"].astype(int).tolist(),
        extra_bounds_csv=[str(rf_bridge), str(chronos_bridge)],
        include_glolakes_sentinel2_starfit=True,
        model_order=",".join(BRIDGE_MODELS),
        no_daily_output=True,
    )
    bridge_examples = select_example_dams(
        bridge_dir / "reservoir_metrics.csv",
        comparison_model="chronos_glolakes_s2_calendar",
        baseline_model="rf_glolakes_s2_heldout",
    )

    if write_examples:
        run_benchmark(
            run_id=RESOPS_EXAMPLE_RUN_ID,
            cohort="glolakes_sentinel2_overlap",
            dam_ids=resops_examples,
            extra_bounds_csv=[str(rf_resops), str(chronos_resops)],
            include_glolakes_sentinel2_starfit=True,
            model_order=",".join(RESOPS_MODELS),
        )
        run_benchmark(
            run_id=BRIDGE_EXAMPLE_RUN_ID,
            cohort="glolakes_sentinel2_overlap",
            dam_ids=bridge_examples,
            extra_bounds_csv=[str(rf_bridge), str(chronos_bridge)],
            include_glolakes_sentinel2_starfit=True,
            model_order=",".join(BRIDGE_MODELS),
        )

    manifest: dict[str, str | list[int]] = {
        "resopsus_summary_run": str(resops_dir),
        "resopsus_example_run": str(OUTPUT_ROOT / RESOPS_EXAMPLE_RUN_ID),
        "resopsus_example_dam_ids": resops_examples,
        "glolakes_bridge_summary_run": str(bridge_dir),
        "glolakes_bridge_example_run": str(OUTPUT_ROOT / BRIDGE_EXAMPLE_RUN_ID),
        "glolakes_bridge_example_dam_ids": bridge_examples,
    }
    INPUT_ROOT.mkdir(parents=True, exist_ok=True)
    _write_json(INPUT_ROOT / "thesis_dossier_run_manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-examples", action="store_true", help="Skip the small daily-output example runs.")
    args = parser.parse_args()
    manifest = run_dossier_benchmarks(write_examples=not args.no_examples)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
