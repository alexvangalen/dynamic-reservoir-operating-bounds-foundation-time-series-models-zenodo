"""Reservoir candidate catalogue and coverage QA for ResOpsUS."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .observations import complete_observation_rows, read_resopsus_observations
from .paths import (
    DEFAULT_CUTOFF_DATE,
    GLOLAKES_SENTINEL2_STARFIT_PARAMS,
    RESOPSUS_DIR,
    RF_DIR,
    STORED_TURNER_RESULTS_DIR,
)


def classify_use_category(row: pd.Series) -> str:
    """Map GeoDAR use flags to the two POINTDATA/Turner scalar use classes."""
    irrigation_like = float(row.get("use_Irrigation", 0) or 0) > 0
    water_supply_like = float(row.get("use_Water Supply", 0) or 0) > 0
    return "irrigation_like" if irrigation_like or water_supply_like else "hydropower_like"


def use_code_for_category(use_category: str) -> int:
    """Return POINTDATA-style use code: 1 non-hydropower, 0 hydropower-like."""
    return 1 if use_category == "irrigation_like" else 0


def load_resopsus_feature_metadata(rf_dir: Path = RF_DIR) -> pd.DataFrame:
    """Load capacity and use features mapped from GeoDAR to ResOpsUS DAM_ID."""
    feature_cols = [
        "geodar_id",
        "cap",
        "use_Flood Control",
        "use_Hydroelectricity",
        "use_Irrigation",
        "use_Navigation",
        "use_Water Supply",
    ]
    features = pd.read_csv(rf_dir / "random_forest_inputs_geodar_all.csv", usecols=feature_cols)
    linkage = pd.read_csv(rf_dir / "geodar_hydrolakes.csv", usecols=["id_v11", "id_grd_v13", "Hylak_id"])
    linkage = linkage.rename(columns={"id_v11": "geodar_id", "id_grd_v13": "DAM_ID"})
    mapped = linkage.merge(features, on="geodar_id", how="inner")
    mapped = mapped.dropna(subset=["DAM_ID"]).copy()
    mapped = mapped[mapped["DAM_ID"] != -999]
    mapped["DAM_ID"] = mapped["DAM_ID"].astype(int)
    mapped["capacity_mcm"] = pd.to_numeric(mapped["cap"], errors="coerce")
    mapped["capacity_m3"] = mapped["capacity_mcm"] * 1_000_000.0
    mapped["use_category"] = mapped.apply(classify_use_category, axis=1)
    mapped["use_code"] = mapped["use_category"].map(use_code_for_category).astype(int)
    mapped = mapped.sort_values(["DAM_ID", "geodar_id"]).drop_duplicates("DAM_ID")
    return mapped[
        [
            "DAM_ID",
            "geodar_id",
            "Hylak_id",
            "capacity_mcm",
            "capacity_m3",
            "use_category",
            "use_code",
            "use_Flood Control",
            "use_Hydroelectricity",
            "use_Irrigation",
            "use_Navigation",
            "use_Water Supply",
        ]
    ]


def stored_turner_results_mapping(
    rf_dir: Path = RF_DIR,
    bounds_dir: Path = STORED_TURNER_RESULTS_DIR,
) -> pd.DataFrame:
    """Map stored Turner curve files from HydroLAKES IDs to ResOpsUS DAM_ID.

    Local auditing shows these files equal the raw GloLakes/Sentinel-2 STARFIT
    curves for overlapping reservoirs; they are not labeled as RF predictions.
    """
    if not bounds_dir.exists():
        return pd.DataFrame(columns=["DAM_ID", "stored_turner_hylak_id", "stored_turner_results_file"])
    available = {int(path.stem): path for path in bounds_dir.glob("*.csv") if path.stem.isdigit()}
    linkage = pd.read_csv(rf_dir / "geodar_hydrolakes.csv", usecols=["id_v11", "id_grd_v13", "Hylak_id", "Lake_name"])
    linkage["stored_turner_hylak_id"] = pd.to_numeric(linkage["Hylak_id"], errors="coerce")
    linkage["DAM_ID"] = pd.to_numeric(linkage["id_grd_v13"], errors="coerce")
    mapped = linkage[linkage["stored_turner_hylak_id"].isin(available.keys())].dropna(subset=["DAM_ID"]).copy()
    mapped = mapped[(mapped["DAM_ID"] != -999) & np.isfinite(mapped["DAM_ID"])]
    mapped["DAM_ID"] = mapped["DAM_ID"].astype(int)
    mapped["stored_turner_hylak_id"] = mapped["stored_turner_hylak_id"].astype(int)
    mapped["stored_turner_results_file"] = mapped["stored_turner_hylak_id"].map(lambda value: str(available[int(value)]))
    mapped = mapped.sort_values(["DAM_ID", "stored_turner_hylak_id"]).drop_duplicates("DAM_ID")
    return mapped[["DAM_ID", "stored_turner_hylak_id", "stored_turner_results_file", "Lake_name"]]


def glolakes_sentinel2_starfit_ids(params_path: Path = GLOLAKES_SENTINEL2_STARFIT_PARAMS) -> set[int]:
    """Return HydroLAKES IDs with stored GloLakes/Sentinel-2 STARFIT parameters."""
    if not params_path.exists():
        return set()
    params = pd.read_csv(params_path, usecols=["hydrolakes_id"])
    ids = pd.to_numeric(params["hydrolakes_id"], errors="coerce").dropna().astype(int)
    return set(ids)


def _coverage_for_file(path: Path, cutoff_date: pd.Timestamp) -> dict[str, object]:
    dam_id = int(path.stem.split("_")[-1])
    try:
        obs = read_resopsus_observations(dam_id, resopsus_dir=path.parents[1])
    except Exception as exc:
        return {"DAM_ID": dam_id, "coverage_error": str(exc)}
    complete = complete_observation_rows(obs)
    pre = complete[complete["date"] < cutoff_date]
    post = complete[complete["date"] >= cutoff_date]
    if len(complete):
        span_days = int((complete["date"].max() - complete["date"].min()).days + 1)
        ratio = len(complete) / span_days if span_days > 0 else 0.0
        start = complete["date"].min().date().isoformat()
        end = complete["date"].max().date().isoformat()
    else:
        span_days = 0
        ratio = 0.0
        start = ""
        end = ""
    return {
        "DAM_ID": dam_id,
        "complete_days": int(len(complete)),
        "complete_start": start,
        "complete_end": end,
        "complete_span_days": span_days,
        "complete_ratio_in_span": float(ratio),
        "pre_cutoff_complete_days": int(len(pre)),
        "post2010_complete_days": int(len(post)),
        "post2010_start": post["date"].min().date().isoformat() if len(post) else "",
        "post2010_end": post["date"].max().date().isoformat() if len(post) else "",
        "file_rows": int(len(obs)),
        "coverage_error": "",
    }


def _wide_variable_path(resopsus_dir: Path, name: str) -> Path:
    return resopsus_dir / "time_series_single_variable_table" / name


def _build_coverage_table_from_wide(resopsus_dir: Path, cutoff_date: pd.Timestamp) -> pd.DataFrame | None:
    """Fast coverage scan from ResOpsUS single-variable wide tables."""
    paths = {
        "storage": _wide_variable_path(resopsus_dir, "DAILY_AV_STORAGE_MCM.csv"),
        "inflow": _wide_variable_path(resopsus_dir, "DAILY_AV_INFLOW_CUMECS.csv"),
        "outflow": _wide_variable_path(resopsus_dir, "DAILY_AV_OUTFLOW_CUMECS.csv"),
    }
    if not all(path.exists() for path in paths.values()):
        return None

    tables = {}
    for name, path in paths.items():
        table = pd.read_csv(path, na_values=["NA", ""], low_memory=False)
        table["date"] = pd.to_datetime(table["date"], errors="coerce")
        tables[name] = table.set_index("date")

    dam_ids = sorted(set(tables["storage"].columns) | set(tables["inflow"].columns) | set(tables["outflow"].columns), key=int)
    rows: list[dict[str, object]] = []
    for dam_col in dam_ids:
        series = {}
        for name, table in tables.items():
            if dam_col in table.columns:
                series[name] = pd.to_numeric(table[dam_col], errors="coerce")
            else:
                series[name] = pd.Series(index=table.index, dtype=float)
        frame = pd.concat(series, axis=1)
        complete = frame.dropna(subset=["storage", "inflow", "outflow"])
        complete = complete[(complete["storage"] >= 0) & (complete["inflow"] >= 0) & (complete["outflow"] >= 0)]
        pre = complete[complete.index < cutoff_date]
        post = complete[complete.index >= cutoff_date]
        if len(complete):
            span_days = int((complete.index.max() - complete.index.min()).days + 1)
            ratio = len(complete) / span_days if span_days > 0 else 0.0
            start = complete.index.min().date().isoformat()
            end = complete.index.max().date().isoformat()
        else:
            span_days = 0
            ratio = 0.0
            start = ""
            end = ""
        rows.append(
            {
                "DAM_ID": int(dam_col),
                "complete_days": int(len(complete)),
                "complete_start": start,
                "complete_end": end,
                "complete_span_days": span_days,
                "complete_ratio_in_span": float(ratio),
                "pre_cutoff_complete_days": int(len(pre)),
                "post2010_complete_days": int(len(post)),
                "post2010_start": post.index.min().date().isoformat() if len(post) else "",
                "post2010_end": post.index.max().date().isoformat() if len(post) else "",
                "file_rows": int(len(frame)),
                "coverage_error": "",
            }
        )
    return pd.DataFrame(rows)


@lru_cache(maxsize=8)
def _build_coverage_table_cached(resopsus_dir_value: str, cutoff_date_value: str) -> pd.DataFrame:
    resopsus_dir = Path(resopsus_dir_value)
    cutoff = pd.Timestamp(cutoff_date_value)
    wide = _build_coverage_table_from_wide(resopsus_dir, cutoff)
    if wide is not None:
        return wide
    rows = [_coverage_for_file(path, cutoff) for path in sorted((resopsus_dir / "time_series_all").glob("ResOpsUS_*.csv"))]
    return pd.DataFrame(rows)


def build_coverage_table(
    resopsus_dir: Path = RESOPSUS_DIR,
    cutoff_date: str | pd.Timestamp = DEFAULT_CUTOFF_DATE,
) -> pd.DataFrame:
    """Scan ResOpsUS daily files and compute complete-row coverage."""
    return _build_coverage_table_cached(str(Path(resopsus_dir)), str(pd.Timestamp(cutoff_date).date())).copy()


@lru_cache(maxsize=8)
def _build_candidate_catalog_cached(
    resopsus_dir_value: str,
    rf_dir_value: str,
    min_post2010_days: int,
    cutoff_date_value: str,
) -> pd.DataFrame:
    resopsus_dir = Path(resopsus_dir_value)
    rf_dir = Path(rf_dir_value)
    cutoff_date = cutoff_date_value
    attrs = pd.read_csv(resopsus_dir / "attributes" / "reservoir_attributes.csv")
    inventory = pd.read_csv(resopsus_dir / "attributes" / "time_series_inventory.csv")
    coverage = build_coverage_table(resopsus_dir=resopsus_dir, cutoff_date=cutoff_date)
    features = load_resopsus_feature_metadata(rf_dir=rf_dir)
    stored_turner = stored_turner_results_mapping(rf_dir=rf_dir, bounds_dir=rf_dir / "Turner_resultsResOps")

    catalog = (
        attrs.merge(inventory, on="DAM_ID", how="right")
        .merge(coverage, on="DAM_ID", how="right")
        .merge(features, on="DAM_ID", how="left")
        .merge(stored_turner, on="DAM_ID", how="left", suffixes=("", "_stored_turner"))
    )
    for col in ["STORAGE", "INFLOW", "OUTFLOW"]:
        catalog[col] = pd.to_numeric(catalog[col], errors="coerce").fillna(0).astype(int)
    catalog["has_complete_resopsus_variables"] = (
        (catalog["STORAGE"] == 1) & (catalog["INFLOW"] == 1) & (catalog["OUTFLOW"] == 1)
    )
    catalog["has_valid_capacity"] = pd.to_numeric(catalog["capacity_m3"], errors="coerce").gt(0)
    catalog["stored_turner_results_available"] = catalog["stored_turner_results_file"].notna()
    sentinel_ids = glolakes_sentinel2_starfit_ids(rf_dir / "params_glolakes_no_inf.csv")
    catalog["glolakes_sentinel2_starfit_available"] = (
        pd.to_numeric(catalog["Hylak_id"], errors="coerce").isin(sentinel_ids)
    )
    catalog["chronos_bounds_available"] = False
    catalog["cohort_strong_resopsus_all"] = (
        catalog["has_complete_resopsus_variables"]
        & catalog["has_valid_capacity"]
        & (pd.to_numeric(catalog["post2010_complete_days"], errors="coerce") >= min_post2010_days)
    )
    catalog["cohort_glolakes_sentinel2_overlap"] = (
        catalog["cohort_strong_resopsus_all"] & catalog["glolakes_sentinel2_starfit_available"]
    )
    catalog["cohort_verified_stored_glolakes_overlap"] = (
        catalog["cohort_glolakes_sentinel2_overlap"] & catalog["stored_turner_results_available"]
    )
    catalog["selection_score"] = (
        pd.to_numeric(catalog["post2010_complete_days"], errors="coerce").fillna(0)
        + 0.25 * pd.to_numeric(catalog["complete_days"], errors="coerce").fillna(0)
        + 365.0 * pd.to_numeric(catalog["complete_ratio_in_span"], errors="coerce").fillna(0)
    )
    return catalog.sort_values(["selection_score", "DAM_ID"], ascending=[False, True]).reset_index(drop=True)


def build_candidate_catalog(
    resopsus_dir: Path = RESOPSUS_DIR,
    rf_dir: Path = RF_DIR,
    min_post2010_days: int = 3650,
    cutoff_date: str | pd.Timestamp = DEFAULT_CUTOFF_DATE,
) -> pd.DataFrame:
    """Build the fixed candidate table used by the validation runner."""
    return _build_candidate_catalog_cached(
        str(Path(resopsus_dir)),
        str(Path(rf_dir)),
        int(min_post2010_days),
        str(pd.Timestamp(cutoff_date).date()),
    ).copy()
