"""Area-weighted NLCD composition and comparison with saved 5-km modal labels.

The default raster is the preserved 250-m project export, NOT native 30-m NLCD.
Pixel rectangles are intersected with the supplied state polygon in EPSG:5070.
No raster reprojection, resampling, filling, or model fitting is performed.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import platform
import shutil

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.windows import Window, transform as window_transform
import shapely
from shapely.geometry import mapping, box

CLASSES = {
    11: "Open water", 12: "Perennial ice/snow",
    21: "Developed, open space", 22: "Developed, low intensity",
    23: "Developed, medium intensity", 24: "Developed, high intensity",
    31: "Barren land (rock/sand/clay)", 41: "Deciduous forest",
    42: "Evergreen forest", 43: "Mixed forest", 52: "Shrub/scrub",
    71: "Grassland/herbaceous", 81: "Pasture/hay", 82: "Cultivated crops",
    90: "Woody wetlands", 95: "Emergent herbaceous wetlands",
}
GROUPS = {
    "Forest": [41, 42, 43], "Grassland/herbaceous": [71],
    "Pasture/hay": [81], "Cultivated crops": [82],
    "Developed land": [21, 22, 23, 24], "Wetlands": [90, 95],
    "Open water": [11], "Other (barren, shrub/scrub, ice/snow)": [31, 52, 12],
}
LEGEND_URL = "https://www.mrlc.gov/data/legends/national-land-cover-database-class-legend-and-description"
PRODUCT_URL = "https://www.usgs.gov/data/national-land-cover-database-nlcd-2021-products-ver-20-june-2026"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(2**20), b""):
            h.update(data)
    return h.hexdigest()


def class_areas(path, state, stripe_rows):
    """Count full interior pixels and exactly intersect all boundary pixels."""
    area = np.zeros(256, dtype=np.float64)
    touched = np.zeros(256, dtype=np.int64)
    center_counts = np.zeros(256, dtype=np.int64)
    edge_count = 0
    with rasterio.open(path) as src:
        if src.crs != rasterio.crs.CRS.from_epsg(5070):
            raise ValueError("Supply an EPSG:5070 raster; categorical reprojection is intentionally not automatic.")
        a = src.transform
        assert a.b == 0 and a.d == 0 and a.a > 0 and a.e < 0
        assert src.count == 1 and src.dtypes[0] == "uint8"
        pixel_area = abs(a.a * a.e)
        footprint = box(*src.bounds)
        for row in range(0, src.height, stripe_rows):
            win = Window(0, row, src.width, min(stripe_rows, src.height-row))
            array = src.read(1, window=win, masked=True).filled(0)
            shape = array.shape
            affine = window_transform(win, a)
            inside = rasterize([(mapping(state), 1)], out_shape=shape, transform=affine,
                               all_touched=True, dtype="uint8").astype(bool)
            edge = rasterize([(mapping(state.boundary), 1)], out_shape=shape,
                             transform=affine, all_touched=True, dtype="uint8").astype(bool)
            # Edge cells must be computed individually, even for narrow fragments.
            interior = inside & ~edge
            area += np.bincount(array[interior], minlength=256) * pixel_area
            touched += np.bincount(array[interior], minlength=256)
            center = rasterize([(mapping(state), 1)], out_shape=shape, transform=affine,
                               all_touched=False, dtype="uint8").astype(bool)
            center_counts += np.bincount(array[center], minlength=256)
            rr, cc = np.nonzero(edge)
            if len(rr):
                xs = affine.c + cc * affine.a
                ys = affine.f + rr * affine.e
                cells = shapely.box(xs, ys+affine.e, xs+affine.a, ys)
                # GEOS can set NumPy's invalid flag for empty intersections.
                # Validate every returned area instead of accepting NaN results.
                with np.errstate(invalid="ignore"):
                    weights = shapely.area(shapely.intersection(cells, state))
                assert np.isfinite(weights).all() and (weights >= 0).all()
                positive = weights > 0
                codes = array[rr[positive], cc[positive]]
                area += np.bincount(codes, weights=weights[positive], minlength=256)
                touched += np.bincount(codes, minlength=256)
                edge_count += int(positive.sum())
            print(f"Processed raster rows {row+1}–{row+shape[0]} of {src.height}", flush=True)
        expected = state.intersection(footprint).area
        assert abs(area.sum()-expected) < max(0.1, expected*1e-10), (area.sum(),expected)
        outside = max(0.0, state.area-expected)
        unknown = [i for i in range(1,256) if area[i] > 0 and i not in CLASSES]
        assert not unknown, f"Unexpected class codes: {unknown}"
        meta = {"path":str(path), "crs":src.crs.to_string(),
                "resolution_m":list(src.res), "transform":list(src.transform)[:6],
                "shape_rows_columns":[src.height,src.width], "declared_nodata":src.nodata,
                "dataset_tags":src.tags(), "band_description":src.descriptions[0],
                "pixel_area_m2":pixel_area, "fractional_boundary_pixels":edge_count,
                "area_outside_raster_footprint_km2":outside/1e6}
    return area, touched, center_counts*pixel_area, outside, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path)
    parser.add_argument("--raster", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stripe-rows", type=int, default=512)
    args = parser.parse_args()
    root = args.project_root
    if root is None:
        root = next((p for p in Path(__file__).resolve().parents if (p/"data/missouri_wildfire_model_encoded.csv").exists()), None)
    if root is None:
        parser.error("Use --project-root to identify the existing analysis workspace.")
    root = root.resolve()
    raster = args.raster or root/"revision/land_cover/Missouri_NLCD_2021_250m.tif"
    out = args.output or root/"revision/land_cover"
    out.mkdir(parents=True, exist_ok=True)
    assert args.stripe_rows > 0
    boundary_path = root/"revision/land_cover/missouri_boundary.gpkg"
    grid_path = root/"data/Missouri_Wildfire_Susceptibility_5km.gpkg"
    encoded_path = root/"data/missouri_wildfire_model_encoded.csv"
    paths = [raster, grid_path, encoded_path, boundary_path]
    hashes = {p: digest(p) for p in paths}
    boundary = gpd.read_file(boundary_path)
    assert boundary.geometry.is_valid.all()
    original_crs = boundary.crs.to_string()
    state = shapely.union_all(boundary.to_crs(5070).geometry.to_numpy())
    state_area = state.area
    areas, counts, centers, outside, raster_meta = class_areas(raster, state, args.stripe_rows)
    valid_area = sum(areas[c] for c in CLASSES)
    unclassified = areas[0] + outside
    assert abs(valid_area+unclassified-state_area) < max(.1,state_area*1e-10)
    group_of = {code:name for name,codes in GROUPS.items() for code in codes}
    rows = [{"row_type":"NLCD class", "nlcd_code":code, "land_cover_class":name,
             "aggregated_category":group_of[code], "area_km2":areas[code]/1e6,
             "percent_missouri_area":areas[code]/state_area*100,
             "percent_classified_area":areas[code]/valid_area*100,
             "intersecting_raster_pixels":int(counts[code])}
            for code,name in CLASSES.items()]
    rows.append({"row_type":"Coverage accounting", "nlcd_code":0,
                 "land_cover_class":"Unclassified/background or NoData (not an NLCD class)",
                 "aggregated_category":"Unclassified/NoData", "area_km2":unclassified/1e6,
                 "percent_missouri_area":unclassified/state_area*100,
                 "percent_classified_area":np.nan,"intersecting_raster_pixels":int(counts[0])})
    individual = pd.DataFrame(rows)
    aggregated = individual.groupby("aggregated_category",sort=False).agg(
        area_km2=("area_km2","sum"), percent_missouri_area=("percent_missouri_area","sum"))
    aggregated = aggregated.reindex([*GROUPS,"Unclassified/NoData"]).reset_index()
    aggregated["nlcd_codes"] = [",".join(map(str,GROUPS[n])) if n in GROUPS else "0/NoData/outside footprint" for n in aggregated.aggregated_category]
    aggregated["percent_classified_area"] = np.where(aggregated.aggregated_category=="Unclassified/NoData",np.nan,aggregated.area_km2/(valid_area/1e6)*100)

    # Use final one-hot labels, including the notebook's one corrected class-0 cell.
    frame = pd.read_csv(encoded_path, float_precision="round_trip")
    lc = [c for c in frame if c.startswith("lc_")]
    assert frame.grid_id.is_unique and len(frame)==7229
    assert set(np.unique(frame[lc].to_numpy())) <= {0,1} and (frame[lc].sum(axis=1)==1).all()
    frame["dominant_nlcd_code"] = frame[lc].idxmax(axis=1).str.replace("lc_","",regex=False).astype(int)
    grid = gpd.read_file(grid_path,layer="wildfire_susceptibility").to_crs(5070)
    assert grid.grid_id.is_unique and len(grid)==7229
    grid = grid[["grid_id","geometry"]].merge(frame[["grid_id","dominant_nlcd_code"]],validate="one_to_one",on="grid_id")
    assert len(grid)==len(frame)==7229
    raw_grid_area = grid.geometry.area.sum()/1e6
    with np.errstate(invalid="ignore"):
        grid["geometry"] = shapely.intersection(grid.geometry.to_numpy(),state)
    assert grid.geometry.notna().all() and grid.geometry.is_valid.all()
    grid["clipped_area_km2"] = grid.geometry.area/1e6
    assert np.isfinite(grid.clipped_area_km2).all()
    union = shapely.union_all(grid.geometry.to_numpy())
    sum_area = grid.clipped_area_km2.sum()
    union_area = union.area/1e6
    with np.errstate(invalid="ignore"):
        unmodeled_area = state.difference(union).area/1e6
    assert abs(sum_area-union_area) < 1e-5, "Overlapping modeling cell areas"
    print("Calculating raster composition over the same modeled footprint", flush=True)
    matched, _, _, matched_outside, _ = class_areas(raster, union, args.stripe_rows)
    assert matched_outside < 0.1
    assert np.isclose(matched.sum()/1e6,union_area,atol=1e-5,rtol=0)
    mode = grid.groupby("dominant_nlcd_code").agg(modeling_cell_count=("grid_id","size"),dominant_cell_area_km2=("clipped_area_km2","sum"))
    comparison = individual.loc[individual.row_type=="NLCD class",["nlcd_code","land_cover_class","aggregated_category","area_km2","percent_missouri_area"]].copy()
    comparison = comparison.merge(mode,left_on="nlcd_code",right_index=True,how="left").fillna({"modeling_cell_count":0,"dominant_cell_area_km2":0})
    comparison["modeling_cell_count"] = comparison.modeling_cell_count.astype(int)
    comparison["percent_modeling_cells"] = comparison.modeling_cell_count/len(grid)*100
    comparison["percent_missouri_area_assigned_dominant_class"] = comparison.dominant_cell_area_km2/(state_area/1e6)*100
    comparison["dominant_area_minus_raster_percentage_points"] = comparison.percent_missouri_area_assigned_dominant_class-comparison.percent_missouri_area
    comparison["raster_area_within_model_domain_km2"] = [matched[c]/1e6 for c in comparison.nlcd_code]
    comparison["percent_model_domain_raster_area"] = comparison.raster_area_within_model_domain_km2/union_area*100
    comparison["percent_model_domain_assigned_mode"] = comparison.dominant_cell_area_km2/union_area*100
    comparison["mode_minus_raster_same_domain_percentage_points"] = comparison.percent_model_domain_assigned_mode-comparison.percent_model_domain_raster_area
    cmp_groups = comparison.groupby("aggregated_category",sort=False)[["area_km2","percent_missouri_area","modeling_cell_count","dominant_cell_area_km2","percent_modeling_cells","percent_missouri_area_assigned_dominant_class","dominant_area_minus_raster_percentage_points","raster_area_within_model_domain_km2","percent_model_domain_raster_area","percent_model_domain_assigned_mode","mode_minus_raster_same_domain_percentage_points"]].sum().reindex(GROUPS).reset_index()
    sensitivity = individual.loc[individual.row_type=="NLCD class",["nlcd_code","land_cover_class","area_km2","percent_missouri_area"]].copy()
    sensitivity["pixel_center_area_km2"] = [centers[c]/1e6 for c in CLASSES]
    sensitivity["pixel_center_minus_fractional_km2"] = sensitivity.pixel_center_area_km2-sensitivity.area_km2
    for name, table in [("nlcd_class_areas.csv",individual),("nlcd_aggregated_areas.csv",aggregated),
                        ("dominant_5km_class_comparison.csv",comparison),("dominant_5km_aggregated_comparison.csv",cmp_groups),
                        ("boundary_pixel_sensitivity.csv",sensitivity)]:
        table.to_csv(out/name,index=False,float_format="%.10f")
    assert np.isclose(individual.percent_missouri_area.sum(),100,atol=1e-8,rtol=0)
    assert np.isclose(aggregated.percent_missouri_area.sum(),100,atol=1e-8,rtol=0)
    assert np.isclose(individual.percent_classified_area.sum(),100,atol=1e-8,rtol=0)
    assert comparison.modeling_cell_count.sum()==len(grid)
    assert np.isclose(comparison.percent_modeling_cells.sum(),100,atol=1e-8,rtol=0)
    assert np.isclose(comparison.percent_model_domain_assigned_mode.sum(),100,atol=1e-8,rtol=0)
    assert np.isclose(comparison.raster_area_within_model_domain_km2.sum()+matched[0]/1e6,union_area,atol=1e-5,rtol=0)
    assert all(digest(p)==value for p,value in hashes.items())
    metadata = {"status":"passed", "analysis_date":"2026-11-17", "raster":raster_meta,
                "boundary_path":str(boundary_path.relative_to(root)),"boundary_original_crs":original_crs,
                "boundary_area_km2":state_area/1e6,"classified_area_km2":valid_area/1e6,
                "unclassified_area_km2":unclassified/1e6,"unclassified_percent":unclassified/state_area*100,
                "modeling_cells":len(grid),"modeling_cell_area_sum_km2":sum_area,"modeling_cell_union_km2":union_area,
                "original_modeling_grid_area_km2":raw_grid_area,
                "state_area_not_covered_by_modeling_cells_km2":unmodeled_area,
                "modeled_grid_coverage_percent":union_area/(state_area/1e6)*100,
                "classified_percent_of_state":valid_area/state_area*100,
                "unclassified_within_model_domain_km2":matched[0]/1e6,
                "percentage_denominators":"percent_missouri_area: complete supplied state polygon including open water and unclassified area; percent_classified_area: recognized NLCD classes only; percent_modeling_cells: 7229 cells",
                "zero_treatment":"0 and masked NoData count as unclassified, never open water or a vegetation class; not filled",
                "native_30m_raster_present":False if raster_meta["resolution_m"] != [30,30] else True,
                "source_year_release_note":"Preserved project raster is labeled NLCD 2021; exact upstream export asset/release is not encoded in its tags.",
                "input_sha256":{str(p.relative_to(root)):v for p,v in hashes.items()},
                "environment":{"python":platform.python_version(),**{n:importlib.metadata.version(n) for n in ["rasterio","geopandas","shapely","numpy","pandas","pyproj"]}},
                "verification":{"fractional_pixel_sum_matches_polygon_footprint":True,"all_class_and_coverage_areas_sum_to_state":True,"class_percentages_sum_to_100_including_coverage":True,"aggregate_percentages_sum_to_100_including_coverage":True,"all_saved_modeling_cells_accounted_for":True,"modeling_cell_overlap_check_passed":True,"input_files_unchanged":True}}
    (out/"analysis_metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print(aggregated.to_string(index=False),flush=True)
    print("STATE / CLASSIFIED / UNCLASSIFIED (km²)",state_area/1e6,valid_area/1e6,unclassified/1e6,flush=True)
    print("MODE-DOMINANT COMPARISON",cmp_groups.to_string(index=False),flush=True)


if __name__ == "__main__":
    main()
