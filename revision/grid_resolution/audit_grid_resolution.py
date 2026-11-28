#!/usr/bin/env python3
"""Resolution evidence and inventory-only 1-km diagnostic.

Subdivide the reconstructed historical counting grid while preserving a common
clipped footprint and all baseline-assigned records. Do not fit any models.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
from zipfile import ZipFile
import xml.etree.ElementTree as ET

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def check(condition, message):
    if not bool(condition):
        raise RuntimeError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.project_root or next((p for p in Path(__file__).resolve().parents
                                     if (p / "data/InFORM_FireOccurrence_MO.gpkg").exists()), None)
    if root is None:
        parser.error("Provide --project-root /path/to/analysis")
    root = root.resolve()
    out = (args.output or root / "revision/grid_resolution").resolve()
    out.mkdir(parents=True, exist_ok=True)
    names = ["data/InFORM_FireOccurrence_MO.gpkg", "data/Missouri_Wildfire_Susceptibility_5km.gpkg",
             "data/missouri_wildfire_model_encoded.csv", "revision/land_cover/missouri_boundary.gpkg",
             "revision/land_cover/dominant_5km_aggregated_comparison.csv"]
    hashes = {name: digest(root / name) for name in names}
    metadata = {"input_sha256": hashes}
    grid = gpd.read_file(root / "data/Missouri_Wildfire_Susceptibility_5km.gpkg", layer="wildfire_susceptibility")
    grid = grid.set_index("grid_id").sort_index()
    model = pd.read_csv(root / "data/missouri_wildfire_model_encoded.csv").set_index("grid_id").sort_index()
    check(len(grid) == len(model) == 7229 and grid.index.equals(model.index), "Grid IDs do not agree")
    boundary = gpd.read_file(root / "revision/land_cover/missouri_boundary.gpkg").to_crs(5070).geometry.union_all()
    minx, miny, maxx, maxy = boundary.bounds
    xs, ys = np.arange(minx, maxx, 5000), np.arange(miny, maxy, 5000)
    gx = np.repeat(xs, len(ys))
    gy = np.tile(ys, len(xs))
    square = gpd.GeoDataFrame({"x0": gx, "y0": gy}, geometry=shapely.box(gx, gy, gx + 5000, gy + 5000), crs=5070)
    square = square.loc[square.geometry.centroid.within(boundary)].copy()
    square["grid_id"] = range(1, len(square) + 1)
    square = square.set_index("grid_id").sort_index()
    check(square.index.equals(grid.index), "Original centroid-based grid reconstruction differs")
    # Diagnose the small serialization/projection difference of the saved mapping
    # lattice, but retain the historical counting lattice that exactly reproduces
    # ALL saved response counts. Do not translate incident coordinates or labels.
    complete = grid.geometry.area.sub(25000000).abs().lt(.1)
    check(complete.sum() > 1000, "Insufficient complete cells to recover the saved lattice")
    bounds = grid.geometry.bounds
    delta_x = bounds.loc[complete, "minx"] - square.loc[complete, "x0"]
    delta_y = bounds.loc[complete, "miny"] - square.loc[complete, "y0"]
    offset_x, offset_y = float(delta_x.median()), float(delta_y.median())
    check(delta_x.sub(offset_x).abs().max() < 1e-6 and delta_y.sub(offset_y).abs().max() < 1e-6,
          "Saved grid is not a uniformly translated regular lattice")
    translated_squares = shapely.box(square.x0 + offset_x, square.y0 + offset_y,
                                     square.x0 + offset_x + 5000, square.y0 + offset_y + 5000)
    with np.errstate(invalid="ignore"):
        outside_square_area = shapely.area(shapely.difference(grid.geometry.array, translated_squares))
    check(np.all(outside_square_area < .01), "Saved geometry exceeds recovered full squares")
    saved_geometry_area_km2 = float(grid.geometry.area.sum() / 1e6)
    # Reconstruct cell 79's state clipping of the counting lattice. This defines
    # an identical comparison footprint for the two diagnostic resolutions.
    with np.errstate(invalid="ignore"):
        grid["geometry"] = square.geometry.intersection(boundary)
    check(grid.geometry.is_valid.all() and ~grid.geometry.is_empty.any(), "Invalid reconstructed counting footprint")

    fires = gpd.read_file(root / "data/InFORM_FireOccurrence_MO.gpkg", layer="Incidents", columns=["CalendarYear"], fid_as_index=True)
    fires.index.name = "OBJECTID"
    fires = fires.loc[fires.geometry.notna() & ~fires.geometry.is_empty & fires.CalendarYear.between(2021, 2025)].to_crs(5070)
    assigned = gpd.sjoin(fires, square[["geometry"]].reset_index(), how="inner", predicate="within")
    check(len(fires) == 11434 and len(assigned) == 11369 and assigned.index.is_unique, "Unexpected original incident assignment")
    counts5 = assigned.groupby("grid_id").size().reindex(grid.index, fill_value=0)
    check(np.array_equal(counts5, model.fire_count) and np.array_equal(counts5, grid.fire_count), "Saved 5-km counts differ")
    check(np.all(shapely.within(assigned.geometry.array, grid.geometry.reindex(assigned.grid_id).array)),
          "Baseline point falls outside the common clipped footprint")

    # Each full retained square is subdivided into 25 aligned 1-km squares.
    # Positive-area intersections with its reconstructed clipped polygon partition
    # the SAME footprint in the 5-km and 1-km diagnostic rows.
    dx, dy = np.repeat(np.arange(5), 5), np.tile(np.arange(5), 5)
    child_x = np.repeat(square.x0.to_numpy(), 25) + np.tile(dx * 1000, len(square))
    child_y = np.repeat(square.y0.to_numpy(), 25) + np.tile(dy * 1000, len(square))
    parent = np.repeat(square.index.to_numpy(), 25)
    rectangles = shapely.box(child_x, child_y, child_x + 1000, child_y + 1000)
    with np.errstate(invalid="ignore"):
        pieces = shapely.intersection(rectangles, np.repeat(grid.geometry.to_numpy(), 25))
    area = shapely.area(pieces)
    check(np.isfinite(area).all(), "Nonfinite refined intersection area")
    keep = area > 0
    child_col = np.rint((child_x - minx) / 1000).astype(int)
    child_row = np.rint((child_y - miny) / 1000).astype(int)
    stride = len(ys) * 5
    key = child_col * stride + child_row
    child = gpd.GeoDataFrame({"parent_grid_id": parent[keep], "child_key": key[keep],
                              "child_col": child_col[keep], "child_row": child_row[keep], "area_m2": area[keep]},
                             geometry=pieces[keep], crs=5070).set_index("child_key")
    check(child.index.is_unique and child.geometry.is_valid.all(), "Invalid or duplicate refined cells")
    check(abs(child.area_m2.sum() - grid.geometry.area.sum()) < .1, "Refined footprint area differs")
    fire_col = np.floor((assigned.geometry.x - minx) / 1000).astype(int)
    fire_row = np.floor((assigned.geometry.y - miny) / 1000).astype(int)
    assigned["child_key"] = fire_col * stride + fire_row
    check(assigned.child_key.isin(child.index).all(), "Incident falls outside refined cells")
    check(np.array_equal(child.parent_grid_id.reindex(assigned.child_key), assigned.grid_id), "Refined parent assignment differs")
    strict_within = shapely.within(assigned.geometry.array, child.geometry.reindex(assigned.child_key).array)
    check(np.all(shapely.covers(child.geometry.reindex(assigned.child_key).array, assigned.geometry.array)), "Refined cell does not cover point")
    child_counts = assigned.groupby("child_key").size().reindex(child.index, fill_value=0)
    child["fire_count"] = child_counts
    aggregate = child.groupby("parent_grid_id").agg(child_records=("fire_count", "sum"), child_area_m2=("area_m2", "sum"), children=("fire_count", "size"))
    aggregate["saved_parent_records"] = counts5
    check(aggregate.child_records.equals(counts5.rename("child_records")), "Refined records do not sum to parent counts")
    check(np.max(np.abs(aggregate.child_area_m2 - grid.geometry.area)) < .01, "Parent areas do not reconcile")
    aggregate.reset_index().to_csv(out / "parent_cell_reconciliation.csv", index=False)
    record_output = pd.DataFrame({"OBJECTID": assigned.index, "CalendarYear": assigned.CalendarYear.to_numpy(),
                                  "original_5km_grid_id": assigned.grid_id.to_numpy(),
                                  "diagnostic_1km_cell_key": assigned.child_key.to_numpy()})
    record_output.to_csv(out / "inventory_resolution_assignments.csv", index=False)
    comparisons, histogram = [], []
    for label, counts, areas in [("reconstructed_5km_counting_grid", counts5, grid.geometry.area), ("aligned_1km_inventory_diagnostic", child_counts, child.area_m2)]:
        comparisons.append(dict(support=label, retained_cells=len(counts), positive_cells=int(counts.gt(0).sum()),
                                zero_cells=int(counts.eq(0).sum()), positive_percent=float(counts.gt(0).mean() * 100),
                                assigned_records=int(counts.sum()), mean_records_per_cell=float(counts.mean()),
                                maximum_records_in_cell=int(counts.max()), represented_area_km2=float(areas.sum() / 1e6),
                                minimum_clipped_cell_area_m2=float(areas.min()), nominal_full_cell_area_km2=25 if label == "reconstructed_5km_counting_grid" else 1,
                                fitted_models=0))
        for n, value in counts.value_counts().sort_index().items():
            histogram.append(dict(support=label, fire_records_per_cell=int(n), cells=int(value)))
    pd.DataFrame(comparisons).to_csv(out / "response_support_comparison.csv", index=False)
    pd.DataFrame(histogram).to_csv(out / "record_count_histograms.csv", index=False)

    earlier_landcover = pd.read_csv(root / "revision/land_cover/dominant_5km_aggregated_comparison.csv")
    earlier_landcover[["aggregated_category", "raster_area_within_model_domain_km2", "percent_model_domain_raster_area",
                       "percent_model_domain_assigned_mode", "mode_minus_raster_same_domain_percentage_points"]].to_csv(
        out / "existing_landcover_generalization_evidence.csv", index=False)
    for name, original_hash in hashes.items():
        check(digest(root / name) == original_hash, f"Input changed: {name}")
    metadata.update(diagnostic=dict(footprint="original counting lattice reconstructed from notebook cells 68/70, clipped to the supplied state boundary as in cell 79; identical at both diagnostic resolutions",
                                    refinement="25 aligned 1-km subcells per full retained 5-km square; retain positive-area clipped intersections",
                                    points="same 11,369 baseline-assigned records; no new event filter or deduplication",
                                    boundary_assignment="arithmetic floor: deterministic half-open child squares; point coverage checked",
                                    child_boundary_points=int((~strict_within).sum()), counting_grid_origin_5070_m=[minx, miny],
                                    saved_mapping_lattice_offset_from_reconstructed_counting_lattice_m=[offset_x, offset_y],
                                    saved_mapping_geometry_area_km2=saved_geometry_area_km2,
                                    incident_coordinates_translated=False,
                                    complete_saved_cells_used_to_recover_lattice=int(complete.sum()),
                                    child_cells_with_area_below_one_m2=int(child.area_m2.lt(1).sum()),
                                    counts=comparisons, new_predictor_extraction_performed=False, fitted_models=0),
                    checks=dict(all_parent_record_totals_match=True, all_parent_areas_match=True, input_hashes_unchanged=True),
                    environment={"python": platform.python_version(), **{name: importlib.metadata.version(name)
                                 for name in ["geopandas", "numpy", "pandas", "shapely", "rasterio", "pyproj", "pyogrio"]}})
    (out / "resolution_audit_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(pd.DataFrame(comparisons).to_string(index=False))
    print(f"No models fitted. Outputs: {out}")


if __name__ == "__main__":
    main()
