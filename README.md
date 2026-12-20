# Kibi Area MPM: sampled versus assumed negatives (reproducibility code)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25441228.svg)](https://doi.org/10.5281/zenodo.25441228)

Modelling code for the study

> **Sampled versus assumed negatives in gold prospectivity mapping from airborne magnetic and radiometric data in the Kibi Area, Ghana**

The code compares one-class (OC-SVM, Gaussian mixture), positive-unlabelled (Bagging-PU, Elkan-Noto random forest), presence-background (MaxEnt) and unsupervised (Isolation Forest, autoencoder) models with the DT, KNN and RF benchmarks of the earlier Kibi study. All models are evaluated under spatially blocked cross-validation. The benchmarks are then retrained under six negative strategies to measure what the choice of negatives does to accuracy and to the maps.

> **Data.** The airborne magnetic and radiometric grids belong to the **Ghana Geological Survey Authority** and the soil geochemical data to **Kibi Gold Fields**. They are **not** distributed here. They are available from the corresponding author on reasonable request and with the permission of the data owners. This repository reproduces the **workflow** and can generate a **synthetic** dataset for demonstration (see below).

## Files
- `aux_func.py`: core code. It holds the study settings, every function and model class, and the analysis as numbered stage functions (`stage_1_1_load_evidential_layers` to `stage_9_3_where_are_my_outputs`) that run in order.
- `kibi_mpm.py`: top-level workflow, with `reproduce_all()`, `check_against_published()`, `summary_statistics()` and `make_synthetic()`.
- `synthetic.py`: writes a synthetic dataset with the same file layout as the real inputs.
- `.env.example`: paths and settings for the real data. `.env.synthetic` does the same for the demonstration.
- `requirements.txt`: package versions of the manuscript run.

`aux_func.py` is a clarity refactor of the Jupyter notebook that produced the manuscript. The logic, settings and random seeds are unchanged, and the stages run in the notebook order. On the same inputs, the refactored code and the notebook give identical output. This was checked file by file on the synthetic dataset: every table, raster, target polygon and figure matched.

## Install
```bash
pip install -r requirements.txt
```

## Configure
Copy `.env.example` to `.env` and edit the paths:
```bash
cp .env.example .env
```
A `.env` file **must** exist in the working directory before running. Any setting listed at the top of `aux_func.py` can be changed in `.env`. Settings that are not listed keep the values used for the manuscript.

Expected inputs (names as in `.env.example`):

| Setting | Content |
|---|---|
| `RASTER_DIR` | the eight evidential layers (AS, RTE_Inv, LD, K, eTh, eU, K/eTh, eU/eTh) as GeoTIFFs, UTM zone 30N |
| `POSITIVE_FILE` | the 112 known gold occurrences (point shapefile) |
| `GEOCHEM_FILE` | all soil samples, with gold in ppb in the field `Au_Ave__pp` |
| `STERILE_FILE` | labels of the published DT and KNN run (`Target` = 1 or 0) |
| `GEOLOGY_FILE` | geological polygons with unit codes in `GEO_SYMBOL` |

## Reproduce the published results
```bash
python kibi_mpm.py                 # every table, raster and figure, then the check
python kibi_mpm.py --no-figures    # tables and rasters only
```
or in Python
```python
import kibi_mpm as mpm
mpm.reproduce_all()
```
At the end, `check_against_published()` lists the key quantities beside the values in the manuscript and marks each one OK or REVIEW. These quantities are the cell counts, the spatial cross-validation AUC of all eleven models (Table 3), the three baselines (Table 4), the Elkan-Noto label frequency, the MESS extrapolation share, Cramér's V and the target tiers. The check is also written to `tables/check_against_published.csv`. The full run took about 75 min on a desktop computer.

To run part of the workflow:
```python
import aux_func as A
A.run_analysis()          # stages 0 to 7 (tables and rasters)
A.make_figures()          # stage 8 (figures at 600 dpi and manuscript-numbered TIFFs)
A.perf                    # results stay available, e.g. the performance table
```

## Where each manuscript item comes from

| Manuscript item | Stage | Output file (in `OUT_DIR`) |
|---|---|---|
| Table 1 (data and point sets) | 1.1 to 1.3 | `tables/T0_predictor_summary.csv`, `run_summary.json` |
| Table 2 (models and settings) | 2.1, 3.1, 3.2 | `tables/T2_nested_selected_hyperparameters.csv`, `T2a`, `T2b` |
| Table 3 (accuracy against three references) | 3.3a, 6.2 | `tables/T3_performance_spatialCV.csv`, `T17_validation_held_out_negatives.csv` |
| Table 4 (footprint, geology-only and within-unit tests) | 6.3 to 6.5 | `tables/T26b_sampling_footprint_baseline.csv`, `T26_geology_only_null.csv`, `T27_within_unit_AUC.csv` |
| Table 5 (benchmarks under six negative strategies) | 7.1, 7.2 | `tables/T22_negative_strategy_summary.csv`, `T23_negative_contamination.csv`, `T24_map_stability_by_strategy.csv` |
| Table 6 (geology of the high and very high classes) | 4.7a | `tables/T10_geology_vs_prospectivity.csv` |
| Table 7 and Table S2 (targets) | 5.1 | `tables/T14_exploration_targets.csv`, `targets/kibi_targets.gpkg` |
| Table S1 (paired differences) | 3.3a, 3.3b | `tables/T4_paired_vs_benchmarks.csv` |
| Figs 3 to 16 and S1 to S5 | 8.1 to 8.4 | `figures_tiff_submission/Fig_3.tif` ... `Fig_S5.tif` |
| Prospectivity, agreement, uncertainty and MESS maps | 4.1, 4.6, 7.2 | `rasters/*.tif` |

Figs 1 and 2 (location map and workflow) are not produced by the code.

## Demonstration without the restricted data
```bash
python synthetic.py                # writes ./synthetic_demo
cp .env.synthetic .env
python kibi_mpm.py
```
`.env.synthetic` reduces the tuning grids, repeats and bootstrap replicates, so the demonstration runs in a few minutes. **The synthetic data are randomly generated and are NOT representative of the real data.** They reproduce the pipeline, not the results, so the final check reports REVIEW rows.

## Summary statistics
```bash
python kibi_mpm.py --summary
```
This writes per-layer summary statistics (n, min, max, mean, standard deviation and median) to `tables/summary_stats_grid.csv` and `tables/summary_stats_point_sets.csv`. They cover the whole grid and the occurrence, published-negative and sampled-low cells, without disclosing any individual confidential value.

## How to cite
If you use this code, please cite it as

> Forson, E.D., Amponsah, P.O., Darkwa, A., Bokor, R.D., Otabil, B.K., Adjabah, D.E., Domotey, C.A., 2026. kibi_mpm: reproducibility code for sampled versus assumed negatives in gold prospectivity mapping, Kibi Area, Ghana (version 1.0.0) [Software]. Zenodo. https://doi.org/10.5281/zenodo.25441228

## Tested environment
Python 3.10.20 with the versions pinned in `requirements.txt` (numpy 2.2.6, pandas 2.3.3, scikit-learn 1.5.2, scipy 1.15.2, rasterio 1.4.3, geopandas 1.1.4, matplotlib 3.10.9, elapid 1.0.3). MaxEnt uses elapid. Without elapid, it falls back to an infinitely weighted logistic regression, which does not reproduce the published MaxEnt numbers.
