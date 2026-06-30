# Dynamic Reservoir Operating Bounds - Compact Script Bundle

This repository is the compact software bundle for the thesis:

**Dynamic Reservoir Operating Bounds With Foundation Time Series Models**

It contains only the Python scripts cited in Appendix A of the thesis draft,
plus the small local support modules needed for those scripts to import. It
excludes larger data files: ResOpsUS files, GloLakes NetCDF files, and
POINTDATA files.

## Contents

- `SCRIPT_MANIFEST.csv` lists every included file and marks whether it is an
  Appendix/preprocessing entry script or a support module.
- `chronos2/` contains Chronos-2 preprocessing, forecasting, screening, and
  GloLakes/RF validation scripts.
- `resopsus_outflow_validation/` contains the selected closure, daily release,
  point-model, static-feature, rolling-context, and RF retraining scripts.
- `corrected_outflow_appendix_package_20260620/code_used/` contains the
  selected beta/outflow-correction and static-feature appendix scripts.
- Root-level helpers are included only where imported by the selected scripts
  or cited directly by Appendix A.

## Data

The larger data files are not bundled here. The scripts expect the same local
project layout used during the thesis work:

- `../ResOpsUS/`
- `Data/GloLakes/raw/`
- `../POINTDATA/`

Large datasets should be obtained from their original providers and placed in
those locations before rerunning the analyses.

## Running

The main preprocessing step for Chronos-2 covariate experiments is:

```powershell
py -m chronos2.build_covariates --help
py -m chronos2.run_covariate_bounds --help
```

Most ResOpsUS/GloLakes validation scripts can be inspected with:

```powershell
py -m resopsus_outflow_validation.sentinel2_effcap_closure --help
py -m resopsus_outflow_validation.combined_satellite_validation --help
py -m resopsus_outflow_validation.daily_sim_check --help
```

Some runs require Chronos-2, Torch, and the local data files listed above.

## Citation

Please cite the Zenodo DOI for the exact release used. Version `v1.0.0` is the
compact script-only release.
