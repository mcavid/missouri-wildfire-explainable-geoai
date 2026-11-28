# Missouri wildfire susceptibility study, revised analyses

The [figures](figures/) directory contains the eight main figures and ten supplementary figures embedded in the revised paper. Model scores rank Missouri 5-km cells by recorded wildfire occurrence during 2021–2025. A zero means that no eligible incident report was assigned to the cell.

| Paper result | Scripts, inputs and tables |
|---|---|
| Study area and inventory | [NLCD areas from the 250-m export](land_cover/), [inventory selection](inventory/), [grid footprint](grid_coverage/), [1-km recount](grid_resolution/), [reporting systems](reporting/), [fire sizes](fire_sizes/) |
| Figures 3 and 6, Tables 2–4 | [Fold scores and plotting code](discrimination/), [100 repeated partitions](repeated_validation/), [fixed-budget screening](screening/), [class comparisons](class_uncertainty/), [cutpoints](class_boundaries/) |
| Table S1 | [Coordinate-only and ridge benchmarks](model_benchmarks/) |
| Figure S10 and Table S2 | [Ecoregion holdouts, buffers and spatial autocorrelation](spatial_transfer/) |
| Table S3 | [Predictor sets and reported fire-size thresholds](size_sensitivity/) |
| Supplementary Tables S4–S7 | [Correlations and VIFs](correlations/), [outer-fold coverage](fold_coverage/), [signed and absolute SHAP values](shap/) |
| Figures 5, 7 and 8 and Figures S6–S9 | [Ecoregions](ecoregions/), [block errors](block_errors/), [paired predictor and SHAP maps](predictor_attributions/), [predictor maps](predictors/), [vegetation contributions](vegetation/), [Ozark vegetation summaries](ozark_vegetation/) |
| Count regression and external comparisons | [Negative-binomial model](count_model/), [held-out count errors](count_errors/), [Forest Service county ranks and MTBS perimeters](external_benchmarks/) |

## Verify the published results

From the repository root, use the Python environment in the [root requirements](../requirements.txt) and run:

```sh
python revision/verify_results.py
```

This checks the fold scores against 30 sets of discrimination metrics and checks the partition gaps, fire-size labels, regional holdouts, statewide land-cover percentages and figure files. Saved outer-fold predictions and summaries are provided so readers can inspect the comparisons without training new models.

## Reproduce selected analyses

Run these commands from the repository root in a working copy. Analysis scripts write regenerated outputs to their topic directories. The model scripts use the processed predictors and fold assignments in the original repository. Figure 5 and the statewide SHAP analysis use the separately fitted statewide RF.

```sh
python revision/land_cover/analyze_missouri_land_cover.py
python revision/spatial_transfer/spatial_diagnostics.py
python revision/correlations/predictor_diagnostics.py
python revision/discrimination/make_figures.py
Rscript revision/count_model/check_count_inversion.R
```

The count regression uses R and MASS. For full refits, use `revision/repeated_validation/run_repeated_cv.py`, `revision/size_sensitivity/run_nested_rf.py`, `revision/model_benchmarks/run_nested_baselines.py` and `revision/spatial_transfer/regional_validation.py`. The size sensitivity uses archived cell-level threshold labels. The 1-km diagnostic recounts the existing reports over the same footprint. Predictive models were evaluated at 5 km.

## Source inputs

The land-cover directory includes the retained 250-m NLCD 2021 export and a geometry-only copy of the Missouri state boundary from MSDIS. These support the published area calculation, including fractional boundary pixels. See the [source descriptions](../docs/data_sources.md) and [data attribution](../DATA_LICENSE.md). The full native-resolution NLCD product would represent a different calculation.

Cell-level results can be used directly. Repeating the incident-level audit or identifier match requires the historical Missouri InFORM GeoPackage with the Incidents layer at `data/InFORM_FireOccurrence_MO.gpkg`. Run `revision/inventory/audit_inform_inventory.py` first to regenerate the incident assignments, then `revision/size_sensitivity/prepare_labels.py` to rebuild the threshold labels. A later download can differ from the study snapshot.

Run `python revision/ecoregions/fetch_sources.py` to retrieve and checksum the EPA boundary inputs for rebuilding the regional overlays. Run `python revision/external_benchmarks/prepare_sources.py` to retrieve the Census, USDA Forest Service and MTBS source extracts for the external comparison. The source URLs and hashes are recorded in the respective directories. Online providers may update their datasets. The perimeter comparison includes 15 fires, 14 of which shared an identifier with InFORM.

Project-owned analysis code uses the root MIT license. Provider terms and attribution apply to source data and their derivatives. SHA-256 hashes and sizes for the release files are recorded in the root package manifest.
