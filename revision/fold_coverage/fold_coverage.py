"""Measure the held-out Missouri footprint of each saved nested spatial fold."""

import sys
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

import geopandas as gpd
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REVIEWS = HERE.parent
ROOT = REVIEWS.parent
def coverage_by_fold():
    folds = pd.read_csv(ROOT / "results/reproducibility/outer_fold_assignments.csv",
                        usecols=["grid_id", "block_id", "outer_fold"])
    grid = gpd.read_file(ROOT / "data/Missouri_Wildfire_Susceptibility_5km.gpkg",
                         layer="wildfire_susceptibility", columns=["grid_id"])
    assert grid.crs.to_epsg() == 5070 and grid.geometry.is_valid.all() and not grid.geometry.is_empty.any()
    assert len(grid) == len(folds) == 7229 and set(grid.grid_id) == set(folds.grid_id)
    cells = grid.merge(folds, on="grid_id", validate="one_to_one")
    assert set(cells.outer_fold) == set(range(1, 6)) and cells.block_id.nunique() == 94
    assert cells.groupby("block_id").outer_fold.nunique().eq(1).all()

    boundary = gpd.read_file(ROOT / "revision/land_cover/missouri_boundary.gpkg")
    state = boundary.to_crs(grid.crs).geometry.union_all()
    assert state.is_valid

    def measure(label, subset):
        footprint = subset.geometry.union_all()
        with np.errstate(invalid="ignore"):
            in_state = footprint.intersection(state)
        assert in_state.is_valid and 0 < in_state.area <= footprint.area
        return {"outer_test_fold": label, "test_blocks": subset.block_id.nunique(),
                "test_cells": len(subset), "in_state_area_km2": in_state.area / 1_000_000}

    rows = [measure(str(fold), subset) for fold, subset in cells.groupby("outer_fold", sort=True)]
    total = measure("Total", cells)
    assert sum(row["test_cells"] for row in rows) == total["test_cells"]
    assert sum(row["test_blocks"] for row in rows) == total["test_blocks"]
    np.testing.assert_allclose(sum(row["in_state_area_km2"] for row in rows),
                               total["in_state_area_km2"], rtol=0, atol=1e-6)
    summary = pd.DataFrame([*rows, total])
    summary["share_of_modeled_area_pct"] = 100 * summary.in_state_area_km2 / total["in_state_area_km2"]
    return summary


if __name__ == "__main__":
    coverage_by_fold().to_csv(HERE / "outer_fold_coverage.csv", index=False)
