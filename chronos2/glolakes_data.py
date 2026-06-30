"""Utilities for reading local GloLakes satellite storage products."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np
import pandas as pd


PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent
RF_DIR = PROJECT_DIR / "Data" / "RF"
GLOLAKES_RAW_DIR = PROJECT_DIR / "Data" / "GloLakes" / "raw"
GLOLAKES_DOI = "https://doi.org/10.25914/K8ZF-6G46"

PRODUCT_FILES = {
    "sentinel2": "Global_Lake_Absolute_Storage_LandsatPlusSentinel2 (1984-present).nc",
    "icesat2": "Global_Lake_Absolute_Storage_LandsatPlusICESat2 (1984-present).nc",
}


@dataclass(frozen=True)
class GloLakesProductInfo:
    product: str
    path: Path
    size_mb: float
    n_lakes: int
    n_times: int
    first_date: pd.Timestamp
    last_date: pd.Timestamp


def glolakes_path(product: str) -> Path:
    if product not in PRODUCT_FILES:
        raise ValueError(f"Unknown GloLakes product {product!r}; expected one of {sorted(PRODUCT_FILES)}")
    return GLOLAKES_RAW_DIR / PRODUCT_FILES[product]


def _decode_scalar(value) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return str(value)


def _decode_text_array(values: np.ndarray) -> list[str]:
    return [_decode_scalar(value) for value in values]


def glolakes_dates(raw_time: np.ndarray) -> pd.DatetimeIndex:
    base = datetime(1984, 1, 1)
    dates = [base + timedelta(days=int(day)) for day in raw_time]
    return pd.DatetimeIndex(dates)


def inspect_glolakes_product(product: str) -> GloLakesProductInfo:
    path = glolakes_path(product)
    if not path.exists():
        raise FileNotFoundError(path)
    with h5py.File(path, "r") as handle:
        dates = glolakes_dates(handle["time"][:])
        return GloLakesProductInfo(
            product=product,
            path=path,
            size_mb=path.stat().st_size / 1024 / 1024,
            n_lakes=int(handle["ID"].shape[0]),
            n_times=int(handle["time"].shape[0]),
            first_date=pd.Timestamp(dates[0]),
            last_date=pd.Timestamp(dates[-1]),
        )


def load_glolakes_metadata(product: str) -> pd.DataFrame:
    """Load reservoir metadata, treating GloLakes ID as HydroLAKES ID."""
    path = glolakes_path(product)
    if not path.exists():
        raise FileNotFoundError(path)
    with h5py.File(path, "r") as handle:
        data = {
            "hydrolakes_id": handle["ID"][:].astype(int),
            "latitude": handle["latitude"][:].astype(float),
            "longitude": handle["longitude"][:].astype(float),
        }
        for name in ["lake_name", "country_name", "state_name", "basin_name", "catchment_name"]:
            if name in handle:
                data[name] = _decode_text_array(handle[name][:])
    return pd.DataFrame(data)


def load_glolakes_storage_long(
    product: str,
    hydrolakes_ids: Iterable[int] | None = None,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    dropna: bool = True,
) -> pd.DataFrame:
    """Load selected GloLakes storage series in long format.

    The ICESat2 product is modest but still large enough that selective reads are
    useful. This function reads one reservoir column at a time when IDs are
    provided, which keeps memory predictable for smoke tests and full RF splits.
    """
    path = glolakes_path(product)
    if not path.exists():
        raise FileNotFoundError(path)
    with h5py.File(path, "r") as handle:
        ids = handle["ID"][:].astype(int)
        dates = glolakes_dates(handle["time"][:])
        time_mask = np.ones(len(dates), dtype=bool)
        if start_date is not None:
            time_mask &= dates >= pd.Timestamp(start_date)
        if end_date is not None:
            time_mask &= dates <= pd.Timestamp(end_date)
        time_positions = np.flatnonzero(time_mask)
        selected_dates = dates[time_positions]

        if hydrolakes_ids is None:
            selected = [(int(hydrolakes_id), idx) for idx, hydrolakes_id in enumerate(ids)]
        else:
            index = {int(hydrolakes_id): idx for idx, hydrolakes_id in enumerate(ids)}
            selected = [(int(hydrolakes_id), index[int(hydrolakes_id)]) for hydrolakes_id in hydrolakes_ids if int(hydrolakes_id) in index]

        storage = handle["lake_storage"]
        frames: list[pd.DataFrame] = []
        for hydrolakes_id, column_idx in selected:
            values = storage[time_positions, column_idx].astype(float)
            frame = pd.DataFrame(
                {
                    "hydrolakes_id": hydrolakes_id,
                    "date": selected_dates,
                    "storage_mcm": values,
                }
            )
            if dropna:
                frame = frame[np.isfinite(frame["storage_mcm"])]
            if not frame.empty:
                frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=["hydrolakes_id", "date", "storage_mcm"])
    return pd.concat(frames, ignore_index=True)


def load_geodar_hydrolakes_link() -> pd.DataFrame:
    link = pd.read_csv(RF_DIR / "geodar_hydrolakes.csv", usecols=["id_v11", "Hylak_id", "lat", "lon"])
    link = link.rename(columns={"id_v11": "geodar_id", "Hylak_id": "hydrolakes_id", "lat": "geodar_lat", "lon": "geodar_lon"})
    link = link.dropna(subset=["hydrolakes_id", "geodar_id"])
    link["hydrolakes_id"] = link["hydrolakes_id"].astype(int)
    link["geodar_id"] = link["geodar_id"].astype(int)
    return link.sort_values("geodar_id").drop_duplicates("hydrolakes_id")


def load_glolakes_static_features(product: str, hydrolakes_ids: Iterable[int] | None = None) -> pd.DataFrame:
    """Return GloLakes metadata linked to GeoDAR/RF static predictor features."""
    metadata = load_glolakes_metadata(product)
    if hydrolakes_ids is not None:
        keep = {int(value) for value in hydrolakes_ids}
        metadata = metadata[metadata["hydrolakes_id"].astype(int).isin(keep)].copy()

    link = load_geodar_hydrolakes_link()
    rf_features = pd.read_csv(RF_DIR / "random_forest_inputs_geodar_all.csv")
    rf_features["geodar_id"] = pd.to_numeric(rf_features["geodar_id"], errors="coerce")
    rf_features = rf_features.dropna(subset=["geodar_id"]).copy()
    rf_features["geodar_id"] = rf_features["geodar_id"].astype(int)

    linked = metadata.merge(link, on="hydrolakes_id", how="left")
    linked = linked.merge(rf_features, on="geodar_id", how="left", suffixes=("", "_rf"))
    return linked
