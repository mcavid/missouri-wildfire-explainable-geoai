"""Measure the Missouri grid footprint and check the nominal-area comparison."""

import csv
import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import shapely

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
SIDE_M = 5_000
# Missouri total area, including water, in the 2010 U.S. Census state-area table.
# https://www.census.gov/geographies/reference-files/2010/geo/state-area.html
CENSUS_KM2 = 180_540


def km2(geometry):
    assert geometry.is_valid and not geometry.is_empty and math.isfinite(geometry.area)
    return geometry.area / 1_000_000


def main():
    boundary = gpd.read_file(HERE.parent / "land_cover/missouri_boundary.gpkg").to_crs(5070)
    state = boundary.geometry.union_all()
    grid = gpd.read_file(DATA / "Missouri_Wildfire_Susceptibility_5km.gpkg",
                         layer="wildfire_susceptibility", columns=["grid_id"])
    assert grid.crs.to_epsg() == 5070 and grid.geometry.is_valid.all()
    with (DATA / "missouri_wildfire_model_encoded.csv").open(newline="") as f:
        model_ids = [int(r["grid_id"]) for r in csv.DictReader(f)]
    assert len(grid) == len(set(model_ids)) == len(model_ids) == 7_229
    assert set(grid.grid_id) == set(model_ids)
    footprint = grid.geometry.union_all()
    area = km2(state)
    nominal = len(grid) * (SIDE_M / 1_000) ** 2
    with np.errstate(invalid="ignore"):
        covered = km2(state.intersection(footprint))
        missed = km2(state.difference(footprint))
        saved_outside = km2(footprint.difference(state))

    # Notebook cell 68 generates full squares from the state bounds and retains
    # a square if its center lies strictly inside the state.
    xmin, ymin, xmax, ymax = state.bounds
    x, y = np.meshgrid(np.arange(xmin, xmax, SIDE_M), np.arange(ymin, ymax, SIDE_M), indexing="ij")
    x, y = x.ravel(), y.ravel()
    squares = shapely.box(x, y, x + SIDE_M, y + SIDE_M)
    keep = shapely.contains_xy(state, x + SIDE_M / 2, y + SIDE_M / 2)
    assert keep.sum() == len(grid)
    retained = shapely.union_all(squares[keep])
    rejected = shapely.union_all(squares[~keep])
    with np.errstate(invalid="ignore"):
        kept_inside = km2(retained.intersection(state))
        kept_outside = km2(retained.difference(state))
        rejected_inside = km2(rejected.intersection(state))

    # All area identities below are in km² and must close to within 1 m².
    observed = [grid.area.sum() / 1e6, covered + missed, covered + saved_outside,
                km2(retained), kept_inside + kept_outside, kept_inside + rejected_inside,
                kept_outside - rejected_inside]
    expected = [km2(footprint), area, km2(footprint), nominal, nominal, area, nominal - area]
    np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-6)
    # The archived map and the reconstructed counting lattice have a small
    # positional difference. Both give the same whole-km² areas and two-decimal coverage.
    assert round(covered) == round(kept_inside) and round(missed) == round(rejected_inside)
    assert round(covered * 100 / area, 2) == round(kept_inside * 100 / area, 2)

    state_ref = "Study boundary"
    census_ref = "2010 Census total"
    denominators = {state_ref: area, census_ref: CENSUS_KM2}
    measures = [
        ("2010 Census total including water", CENSUS_KM2, ""),
        ("Study boundary including water", area, ""),
        ("Nominal total of retained full squares", nominal, ""),
        ("Nominal excess over 2010 Census total", nominal - CENSUS_KM2, census_ref),
        ("Nominal excess over study boundary", nominal - area, state_ref),
        ("Union of saved map polygons before intersection with study boundary", km2(footprint), ""),
        ("Saved mapped footprint inside study boundary", covered, state_ref),
        ("Study boundary outside saved mapped footprint", missed, state_ref),
        ("Saved mapped footprint outside study boundary", saved_outside, ""),
        ("Reconstructed retained full squares inside state", kept_inside, state_ref),
        ("Reconstructed retained full squares outside state", kept_outside, ""),
        ("State inside squares rejected by centroid rule", rejected_inside, state_ref),
    ]
    path = HERE / "grid_area_comparison.csv"
    with path.with_suffix(".tmp").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["quantity", "area_km2", "percent_denominator", "percent"])
        for name, value, reference in measures:
            percent = f"{100 * value / denominators[reference]:.6f}" if reference else ""
            writer.writerow([name, f"{value:.6f}", reference, percent])
    path.with_suffix(".tmp").replace(path)
    print(f"{len(grid):,} cells cover {covered:,.3f} of {area:,.3f} km² ({100 * covered / area:.2f}%).")


if __name__ == "__main__":
    main()
