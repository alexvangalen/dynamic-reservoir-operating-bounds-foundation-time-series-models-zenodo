"""Bound importers for observed STARFIT, GloLakes STARFIT, and generic bounds."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import GLOLAKES_SENTINEL2_STARFIT_PARAMS, RF_DIR

STARFIT_PARAM_COLUMNS = [
    "flood_p1",
    "flood_p2",
    "flood_p3",
    "flood_max",
    "flood_min",
    "conserve_p1",
    "conserve_p2",
    "conserve_p3",
    "conserve_max",
    "conserve_min",
]


def _sinusoidal_curve(alpha: float, beta: float, mu: float, upper: float, lower: float) -> np.ndarray:
    weeks = np.arange(1, 53, dtype=float)
    upper = 100.0 if not np.isfinite(upper) else float(upper)
    lower = 0.0 if not np.isfinite(lower) else float(lower)
    upper = max(upper, 0.0)
    lower = max(lower, 0.0)
    if lower > upper:
        lower, upper = upper, lower
    values = alpha + beta * np.sin(2 * math.pi * weeks / 52) + mu * np.cos(2 * math.pi * weeks / 52)
    return np.clip(values, lower, upper)


def starfit_parameters_to_weekly_bounds(
    params: pd.DataFrame,
    id_col: str = "dam_id",
    model_name: str = "observed_starfit",
    bound_source: str = "Turner_ResOpsUS_params",
    min_active_zone_pct: float | None = None,
) -> pd.DataFrame:
    """Convert STARFIT's ten seasonal parameters into 52 weekly bounds.

    Bounds are raw by default so the common Turner wrapper can record any
    ordering or dead-storage corrections consistently across bound sources.
    """
    rename = {"max_flood": "flood_max", "min_flood": "flood_min"}
    frame = params.rename(columns=rename).copy()
    rows: list[dict[str, object]] = []
    for row in frame.itertuples(index=False):
        row_map = row._asdict()
        dam_id = int(row_map[id_col])
        flood = _sinusoidal_curve(
            float(row_map["flood_p1"]),
            float(row_map["flood_p2"]),
            float(row_map["flood_p3"]),
            float(row_map["flood_max"]),
            float(row_map["flood_min"]),
        )
        conservation = _sinusoidal_curve(
            float(row_map["conserve_p1"]),
            float(row_map["conserve_p2"]),
            float(row_map["conserve_p3"]),
            float(row_map["conserve_max"]),
            float(row_map["conserve_min"]),
        )
        if min_active_zone_pct is not None:
            conservation = np.minimum(conservation, flood - float(min_active_zone_pct))
            conservation = np.clip(conservation, 0.0, None)
        for epiweek, flood_pct, conservation_pct in zip(range(1, 53), flood, conservation):
            rows.append(
                {
                    "model_name": model_name,
                    "dam_id": dam_id,
                    "epiweek": epiweek,
                    "flood_pct": float(flood_pct),
                    "conservation_pct": float(conservation_pct),
                    "bound_source": bound_source,
                }
            )
    return pd.DataFrame(rows)


def load_observed_starfit_bounds(dam_ids: pd.Series | list[int], rf_dir: Path = RF_DIR) -> pd.DataFrame:
    """Load observed ResOpsUS STARFIT labels and convert them to weekly bounds."""
    params = pd.read_csv(rf_dir / "Turner_ResOpsUS_params.csv")
    params = params.rename(columns={"grand_id": "dam_id"})
    keep = {int(value) for value in dam_ids}
    params["dam_id"] = pd.to_numeric(params["dam_id"], errors="coerce")
    params = params.dropna(subset=["dam_id"]).copy()
    params["dam_id"] = params["dam_id"].astype(int)
    params = params[params["dam_id"].isin(keep)].copy()
    if params.empty:
        return pd.DataFrame(columns=["model_name", "dam_id", "epiweek", "flood_pct", "conservation_pct", "bound_source"])
    return starfit_parameters_to_weekly_bounds(params, id_col="dam_id")


def load_stored_turner_results_bounds(catalog: pd.DataFrame) -> pd.DataFrame:
    """Load stored Turner curves used only for GloLakes identity verification.

    These local files match raw GloLakes/Sentinel-2 STARFIT curves exactly for
    the overlap cohort and are therefore not an independent RF bound source.
    """
    rows: list[pd.DataFrame] = []
    for row in catalog.dropna(subset=["stored_turner_results_file"]).itertuples(index=False):
        path = Path(row.stored_turner_results_file)
        if not path.exists():
            continue
        bounds = pd.read_csv(path)
        required = {"epiweek", "flood", "conservation"}
        if not required.issubset(bounds.columns):
            continue
        frame = bounds[["epiweek", "flood", "conservation"]].copy()
        frame.insert(0, "model_name", "stored_glolakes_sentinel2_starfit_copy")
        frame.insert(1, "dam_id", int(row.DAM_ID))
        frame = frame.rename(columns={"flood": "flood_pct", "conservation": "conservation_pct"})
        frame["bound_source"] = f"Turner_resultsResOps/{path.name}"
        rows.append(frame[["model_name", "dam_id", "epiweek", "flood_pct", "conservation_pct", "bound_source"]])
    if not rows:
        return pd.DataFrame(columns=["model_name", "dam_id", "epiweek", "flood_pct", "conservation_pct", "bound_source"])
    return pd.concat(rows, ignore_index=True)


def load_glolakes_sentinel2_starfit_bounds(
    catalog: pd.DataFrame,
    params_path: Path = GLOLAKES_SENTINEL2_STARFIT_PARAMS,
) -> pd.DataFrame:
    """Map stored GloLakes/Sentinel-2 STARFIT parameters to ResOpsUS dam IDs.

    The bounds are fitted from satellite storage records, but their downstream
    release/storage performance is evaluated with ResOpsUS observations.
    """
    if not params_path.exists():
        return pd.DataFrame(
            columns=["model_name", "dam_id", "epiweek", "flood_pct", "conservation_pct", "bound_source"]
        )
    params = pd.read_csv(params_path)
    params["hydrolakes_id"] = pd.to_numeric(params["hydrolakes_id"], errors="coerce")
    params = params.dropna(subset=["hydrolakes_id"]).copy()
    params["hydrolakes_id"] = params["hydrolakes_id"].astype(int)
    params = params.sort_values("hydrolakes_id").drop_duplicates("hydrolakes_id")
    mapped = catalog[["DAM_ID", "Hylak_id"]].dropna().copy()
    mapped["Hylak_id"] = pd.to_numeric(mapped["Hylak_id"], errors="coerce")
    mapped = mapped.dropna(subset=["Hylak_id"]).copy()
    mapped["Hylak_id"] = mapped["Hylak_id"].astype(int)
    mapped = mapped.merge(params, left_on="Hylak_id", right_on="hydrolakes_id", how="inner")
    if mapped.empty:
        return pd.DataFrame(
            columns=["model_name", "dam_id", "epiweek", "flood_pct", "conservation_pct", "bound_source"]
        )
    mapped["dam_id"] = mapped["DAM_ID"].astype(int)
    return starfit_parameters_to_weekly_bounds(
        mapped,
        id_col="dam_id",
        model_name="glolakes_sentinel2_starfit",
        bound_source="params_glolakes_no_inf.csv",
    )


def generic_bounds(dam_ids: pd.Series | list[int], flood_pct: float = 75.0, conservation_pct: float = 10.0) -> pd.DataFrame:
    """Create PCR-GLOBWB-style fixed weekly 10/75 storage bounds."""
    rows: list[dict[str, object]] = []
    for dam_id in sorted({int(value) for value in dam_ids}):
        for epiweek in range(1, 53):
            rows.append(
                {
                    "model_name": "generic_10_75",
                    "dam_id": dam_id,
                    "epiweek": epiweek,
                    "flood_pct": float(flood_pct),
                    "conservation_pct": float(conservation_pct),
                    "bound_source": "fixed_10_75",
                }
            )
    return pd.DataFrame(rows)


def load_extra_bounds(paths: list[str] | tuple[str, ...]) -> pd.DataFrame:
    """Load Chronos or other direct weekly-bound CSVs using the common schema."""
    frames: list[pd.DataFrame] = []
    required = {"model_name", "dam_id", "epiweek", "flood_pct", "conservation_pct"}
    for csv_path in paths:
        path = Path(csv_path)
        frame = pd.read_csv(path)
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
        frame = frame[list(required)].copy()
        frame["bound_source"] = str(path)
        frames.append(frame[["model_name", "dam_id", "epiweek", "flood_pct", "conservation_pct", "bound_source"]])
    if not frames:
        return pd.DataFrame(columns=["model_name", "dam_id", "epiweek", "flood_pct", "conservation_pct", "bound_source"])
    return pd.concat(frames, ignore_index=True)


def build_weekly_bounds(
    catalog: pd.DataFrame,
    extra_bounds_csv: list[str] | None = None,
    include_glolakes_sentinel2_starfit: bool = False,
) -> pd.DataFrame:
    """Build all v1 bound sources for a selected candidate catalog."""
    dam_ids = catalog["DAM_ID"].astype(int)
    parts = [
        load_observed_starfit_bounds(dam_ids),
        generic_bounds(dam_ids),
    ]
    if include_glolakes_sentinel2_starfit:
        parts.append(load_glolakes_sentinel2_starfit_bounds(catalog))
    if extra_bounds_csv:
        parts.append(load_extra_bounds(extra_bounds_csv))
    bounds = pd.concat([part for part in parts if not part.empty], ignore_index=True)
    if bounds.empty:
        return bounds
    bounds["dam_id"] = bounds["dam_id"].astype(int)
    bounds["epiweek"] = bounds["epiweek"].astype(int)
    bounds["flood_pct"] = pd.to_numeric(bounds["flood_pct"], errors="coerce")
    bounds["conservation_pct"] = pd.to_numeric(bounds["conservation_pct"], errors="coerce")
    keep = set(dam_ids.astype(int))
    bounds = bounds[bounds["dam_id"].isin(keep)].dropna(subset=["flood_pct", "conservation_pct"])
    return bounds.sort_values(["model_name", "dam_id", "epiweek"]).reset_index(drop=True)


def bounds_for_model(bounds: pd.DataFrame, dam_id: int, model_name: str) -> pd.DataFrame:
    """Return one dam/model weekly bound frame if it has all 52 epiweeks."""
    one = bounds[(bounds["dam_id"].astype(int) == int(dam_id)) & (bounds["model_name"] == model_name)].copy()
    if one.empty:
        return one
    one = one.groupby("epiweek", as_index=False).agg({"flood_pct": "mean", "conservation_pct": "mean"})
    return one.sort_values("epiweek")
