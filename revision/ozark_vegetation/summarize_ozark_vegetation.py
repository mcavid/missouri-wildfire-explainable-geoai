"""Reproduce the vegetation comparisons for the Missouri Ozark Highlands.

Run this file with NumPy and pandas in the project environment. The cell-to-region
table is reproducible from the EPA polygons with revision/ecoregions/reproduce_analysis.py.
The mapped classes and signed SHAP values come from the final full-data Random Forest.
The quartile counts use the original binary incident labels. Each cell has equal weight.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def load_cells(root):
    predictors = ["canopy", "ndvi"]
    model = pd.read_csv(
        root / "data/missouri_wildfire_model_encoded.csv",
        usecols=["grid_id", "fire_count", "fire_presence", *predictors],
    ).set_index("grid_id").sort_index()
    regions = pd.read_csv(
        root / "revision/ecoregions/cell_geographical_context.csv",
        usecols=["grid_id", "ecoregion_name", "susceptibility_class", "rf_susc", *predictors],
    ).set_index("grid_id").sort_index()
    if not model.index.is_unique or not regions.index.is_unique:
        raise ValueError("Each model and ecoregion row must have a unique grid ID.")
    pd.testing.assert_index_equal(model.index, regions.index)
    np.testing.assert_array_equal(model[predictors], regions[predictors])
    np.testing.assert_array_equal(model.fire_count.gt(0), model.fire_presence)
    cells = model.join(regions[["ecoregion_name", "susceptibility_class"]])
    if cells.isna().any().any():
        raise ValueError("The model and ecoregion tables must cover every cell.")

    with np.load(root / "results/reproducibility/rf_shap_values.npz", allow_pickle=False) as cache:
        ids = pd.Index(cache["grid_id"], name="grid_id")
        pd.testing.assert_index_equal(ids.sort_values(), model.index)
        np.testing.assert_allclose(cache["class1_prediction"], regions.loc[ids, "rf_susc"], atol=1e-12, rtol=0)
        names = cache["feature_names"].tolist()
        for name in predictors:
            column = names.index(name)
            np.testing.assert_allclose(cache["X"][:, column], cells.loc[ids, name], atol=1e-12, rtol=0)
            values = cache["shap_class1"][:, column]
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite SHAP values for {name}.")
            cells[name + "_shap"] = pd.Series(values, index=ids)
    return cells


def summarize(cells):
    ozarks = cells.ecoregion_name.eq("Ozark Highlands")
    if not ozarks.any() or ozarks.all():
        raise ValueError("Both the Ozark Highlands and comparison region must contain cells.")
    groups = [
        ("Missouri model grid", cells),
        ("Ozark Highlands", cells[ozarks]),
        ("Other Missouri ecoregions combined", cells[~ozarks]),
    ]
    rows = []
    for region, group in groups:
        for predictor in ["canopy", "ndvi"]:
            low, high = group[predictor].quantile([0.25, 0.75], interpolation="linear")
            if low >= high:
                raise ValueError(f"Quartiles overlap for {predictor} in {region}.")
            # Thresholds are calculated separately in each group. Include ties at the cutoffs.
            lower = group.loc[group[predictor] <= low, "fire_presence"]
            upper = group.loc[group[predictor] >= high, "fire_presence"]
            rows.append({
                "region": region, "predictor": predictor, "cells": len(group),
                "cells_with_report": int(group.fire_presence.sum()),
                "very_high_map_cells": int(group.susceptibility_class.eq("Very High").sum()),
                "mean_signed_shap": group[predictor + "_shap"].mean(),
                "q25_predictor": low, "lower_quartile_cells": len(lower),
                "lower_quartile_cells_with_report": int(lower.sum()),
                "lower_quartile_percent_with_report": 100 * lower.mean(),
                "q75_predictor": high, "upper_quartile_cells": len(upper),
                "upper_quartile_cells_with_report": int(upper.sum()),
                "upper_quartile_percent_with_report": 100 * upper.mean(),
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("ozark_vegetation_comparison.csv"))
    args = parser.parse_args()
    summarize(load_cells(args.project_root)).to_csv(args.output, index=False, float_format="%.10g")
