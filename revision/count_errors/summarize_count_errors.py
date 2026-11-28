"""Compare held-out five-year count predictions with a training-only area reference.

The negative-binomial predictions come from check_count_inversion.R in
revision/count_model. Each reference prediction
is the test cell's clipped area times its training set's reports per km².
The pooled errors give each cell equal weight.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def read_cells(path, columns):
    data = pd.read_csv(path, usecols=["grid_id", *columns]).set_index("grid_id").sort_index()
    if not data.index.is_unique or data.isna().any().any():
        raise ValueError(f"Duplicate cell IDs or missing values in {path}.")
    return data


def summarize(root):
    reviews = root / "revision"
    predictions = read_cells(
        reviews / "count_model/held_out_counts.csv",
        ["block_id", "outer_fold", "observed", "expected"],
    )
    folds = read_cells(root / "results/reproducibility/outer_fold_assignments.csv", ["block_id", "outer_fold"])
    counts = read_cells(root / "data/missouri_wildfire_model_encoded.csv", ["fire_count"])
    areas = read_cells(
        reviews / "ecoregions/cell_geographical_context.csv",
        ["cell_area_km2"],
    ).cell_area_km2
    pd.testing.assert_frame_equal(predictions[["block_id", "outer_fold"]], folds[["block_id", "outer_fold"]])
    pd.testing.assert_series_equal(predictions.observed, counts.fire_count, check_names=False)
    pd.testing.assert_index_equal(predictions.index, areas.index)
    if (areas <= 0).any() or not np.isfinite(areas).all():
        raise ValueError("Clipped areas must be finite and positive.")
    if not folds.groupby("block_id").outer_fold.nunique().eq(1).all():
        raise ValueError("A spatial block belongs to more than one test fold.")

    parts = list(predictions.groupby("outer_fold").groups.items())
    for _, test_ids in parts:
        training_counts = counts.fire_count.drop(index=test_ids)
        training_rate = training_counts.sum() / areas.loc[training_counts.index].sum()
        predictions.loc[test_ids, "area_only"] = areas.loc[test_ids] * training_rate
    if not np.isfinite(predictions[["expected", "area_only"]]).all().all():
        raise ValueError("Nonfinite held-out prediction.")

    rows = []
    for label, ids in [*parts, ("Pooled", predictions.index)]:
        group = predictions.loc[ids]
        row = {"partition": label, "test_cells": len(group), "observed_reports": int(group.observed.sum())}
        for method, column in [("negative_binomial", "expected"), ("area_only", "area_only")]:
            error = group[column] - group.observed
            row[method + "_expected_reports"] = group[column].sum()
            row[method + "_mae"] = error.abs().mean()
            row[method + "_rmse"] = np.sqrt(error.pow(2).mean())
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("spatial_count_errors.csv"))
    args = parser.parse_args()
    summarize(args.project_root).to_csv(args.output, index=False, float_format="%.10g")
