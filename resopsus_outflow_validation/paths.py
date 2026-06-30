"""Shared paths and constants for the ResOpsUS outflow validation package."""

from __future__ import annotations

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
SCRIPTIE_DIR = PROJECT_DIR.parent
RESOPSUS_DIR = SCRIPTIE_DIR / "ResOpsUS"
POINTDATA_DIR = SCRIPTIE_DIR / "POINTDATA"
POINTDATA_MODEL = POINTDATA_DIR / "PointModel.py"
RF_DIR = PROJECT_DIR / "Data" / "RF"
STORED_TURNER_RESULTS_DIR = RF_DIR / "Turner_resultsResOps"
GLOLAKES_SENTINEL2_STARFIT_PARAMS = RF_DIR / "params_glolakes_no_inf.csv"
OUTPUT_ROOT = PROJECT_DIR / "validation_outputs" / "resopsus_outflow_validation"

SECONDS_PER_DAY = 86_400.0
M3_PER_MCM = 1_000_000.0
DEFAULT_CUTOFF_DATE = "2010-01-01"
RANDOM_STATE = 42
