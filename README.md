# moisturemodes

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24957984.svg)](https://doi.org/10.5281/zenodo.24957984)

This repository contains the analysis code used by Rios-Berrios and Rotunno (2026) in which they analyze advective disturbances (ADs) and find evidence of synoptic-scale moisture modes.

## Contents

### Budget scripts
These scripts read MPAS output on isobaric levels (`uzonal_isobaric`, `umeridional_isobaric`, `omg_isobaric`, `qv_isobaric`), compute budget terms, and save them to netCDF.

| Script | Description |
|---|---|
| `save_vorticity_budget_and_residual.py` | Vorticity budget terms and residual |
| `save_vorticity_budget_flux_form.py` | Vorticity budget in flux form |
| `save_qv_budget_and_residual.py` | Water vapor (qv) budget terms and residual |

### Notebooks
| Notebook | Description |
|---|---|
| `ADs-analysis-filtered+eddy_fields.ipynb` | Analysis of ADs using wave-filtered and total eddy fields; non-AD eddies (e.g., Kelvin waves) taken as the difference |
| `diagnosing_eddy_meridional_vorticity_advection.ipynb` | Diagnosis of the eddy meridional vorticity advection term |
| `counting_overlap_ADs+KelvinWaves.ipynb` | Matching ADs with nearby Kelvin waves |
| `plot_base_state.ipynb` | Base state of the aquaplanet simulation, compared with Fig. 3 of Adames Corraliza and Mayta (2024; ACM24) |

### Helper modules
| Module | Description |
|---|---|
| `functions_mpas_aqua.py` | General utilities for the MPAS aquaplanet analysis (wave filtering of fields, ITCZ diagnostics, Hovmöller plots, etc.) |
| `waveFilter.py` | Wavenumber–frequency filter (`kf_filter`), written by Jared Rennie based on NCL code by Carl Schreck |
| `kf_filter_plus_PCF_projection.py` | Space–time filter with PCF projection, adapted by Rosimar Rios-Berrios from the code above |
| `defineColormaps.py` | Custom colormaps used in the figures |
| `cpt_convert.py` | Reads GMT `.cpt` color palette files; required by `defineColormaps.py` |

## Requirements
Python 3 with `numpy`, `scipy`, `xarray`, `pandas`, `matplotlib`, and PyNGL (`Ngl`, needed by `functions_mpas_aqua.py`).

## Data
The scripts and notebooks expect MPAS aquaplanet output that is not included here. To point the code to your data, create a file named `local_paths.py` in the same folder as the code, containing:

```python
pth = '/your/data/dir/'
```

If this file is missing, the code uses the placeholder `/path/to/MPAS/output/`. The scripts should work on any latitude-longitude data interpolated to isobaric surfaces, though the user might need to change coordinate and variable names.

## Citation
If you use this code, please cite the paper and the archived code:

Rios-Berrios, R., and R. Rotunno, 2026: Evidence of Synoptic-Scale Moisture Modes in a Convection-Permitting Aquaplanet Experiment. J. Atmos. Sci., e260054, https://doi.org/10.1175/JAS-D-26-0054.1

Rios-Berrios, R., 2026: moisturemodes: Analysis code for Rios-Berrios and Rotunno (2026) (v1.0.1). Zenodo, https://doi.org/10.5281/zenodo.24957984

## References
Adames Corraliza, Á. F., and V. C. Mayta, 2024: The Stirring Tropics: Theory of Moisture Mode–Hadley Cell Interactions. J. Climate, 37, 1383–1401, https://doi.org/10.1175/JCLI-D-23-0147.1

## License
This code is released under the [MIT License](LICENSE).
