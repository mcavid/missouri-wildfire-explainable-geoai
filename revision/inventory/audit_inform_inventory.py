#!/usr/bin/env python3
"""Audit the preserved InFORM inventory and reproduce its historical grid counts.

Read-only inputs; no network access, deduplication, label changes, or model fitting.
Run with the project's geospatial environment. See the accompanying QC report.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import re
import sqlite3
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check(condition, message):
    if not bool(condition):
        raise RuntimeError(message)


def save(frame, path):
    frame.to_csv(path, index=False, float_format="%.10g")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.project_root.resolve()
    out = (args.output or root / "revision/inventory").resolve()
    out.mkdir(parents=True, exist_ok=True)
    source = root / "data/InFORM_FireOccurrence_MO.gpkg"
    boundary_path = root / "revision/land_cover/missouri_boundary.gpkg"
    saved_grid_path = root / "data/Missouri_Wildfire_Susceptibility_5km.gpkg"
    model_path = root / "data/missouri_wildfire_model_encoded.csv"
    folds_path = root / "results/reproducibility/outer_fold_assignments.csv"
    input_paths = [source, saved_grid_path, model_path, folds_path, boundary_path]
    hashes = {str(path.relative_to(root)): sha256(path) for path in input_paths}

    # SQLite preserves attribute nulls and original OBJECTIDs without GDAL date coercion.
    with sqlite3.connect(source.as_uri() + "?mode=ro", uri=True) as connection:
        schema = pd.read_sql_query("PRAGMA table_info(Incidents)", connection)
        names = [name for name in schema["name"] if name != "SHAPE"]
        attributes = pd.read_sql_query(
            'SELECT ' + ','.join('"' + name + '"' for name in names) + ' FROM Incidents ORDER BY OBJECTID',
            connection,
        ).set_index("OBJECTID", drop=False)
        sql_selected = connection.execute(
            "SELECT count(*) FROM Incidents WHERE CalendarYear BETWEEN 2021 AND 2025"
        ).fetchone()[0]
        sql_years = dict(connection.execute("SELECT CalendarYear,count(*) FROM Incidents GROUP BY CalendarYear"))
    geometry = gpd.read_file(source, layer="Incidents", columns=[], fid_as_index=True)
    check(geometry.index.is_unique and attributes.index.is_unique, "Nonunique OBJECTID")
    check(set(geometry.index) == set(attributes.index), "Geometry/attribute ID mismatch")
    raw = gpd.GeoDataFrame(attributes.join(geometry.geometry), geometry="geometry", crs=geometry.crs)
    raw.index.name = "source_row_id"  # Keep OBJECTID as an explicit column through spatial joins.
    boundary_native = gpd.read_file(boundary_path).to_crs(raw.crs).geometry.union_all()
    valid_geometry = raw.geometry.notna() & ~raw.geometry.is_empty
    usable = raw.loc[valid_geometry].copy()  # The actual cell-49 exclusion rule.
    inside_native = usable.geometry.intersects(boundary_native)  # Historical diagnostic, NOT an additional filter.
    check(raw.geometry.is_valid.all(), "Invalid geometry needs separate investigation")
    check(raw.geom_type.eq("Point").all(), "Non-point inventory geometry")
    selected_native = usable.loc[usable.CalendarYear.between(2021, 2025)].copy()
    check(len(selected_native) == sql_selected, "SQL/dataframe date counts differ")
    selected = selected_native.to_crs("EPSG:5070")

    # Reproduce cell 68 exactly: x-major square order, boundary-bounds origin,
    # retain a FULL 5-km square if its centroid is strictly within the state.
    state = gpd.GeoSeries([boundary_native], crs=raw.crs).to_crs("EPSG:5070").iloc[0]
    minx, miny, maxx, maxy = state.bounds
    xs, ys = np.arange(minx, maxx, 5000), np.arange(miny, maxy, 5000)
    candidates = gpd.GeoDataFrame(
        [(ix, iy, box(x, y, x + 5000, y + 5000))
         for ix, x in enumerate(xs) for iy, y in enumerate(ys)],
        columns=["candidate_col", "candidate_row", "geometry"], crs="EPSG:5070")
    candidates["centroid_inside_missouri"] = candidates.geometry.centroid.within(state)
    grid = candidates.loc[candidates.centroid_inside_missouri].copy()
    grid["grid_id"] = np.arange(1, len(grid) + 1)
    joined = gpd.sjoin(selected, grid[["grid_id", "geometry"]], how="left", predicate="within")
    check(len(joined) == len(selected) and joined.index.is_unique, "A point has multiple grid assignments")
    assigned_mask = joined.grid_id.notna()
    assigned = joined.loc[assigned_mask].copy()
    assigned["grid_id"] = assigned.grid_id.astype(int)
    unassigned = joined.loc[~assigned_mask].copy()
    actual_counts = assigned.groupby("grid_id").size().reindex(grid.grid_id, fill_value=0)
    actual_counts.index.name = "grid_id"
    saved_grid = gpd.read_file(saved_grid_path, layer="wildfire_susceptibility").set_index("grid_id")
    model = pd.read_csv(model_path).set_index("grid_id")
    check(set(grid.grid_id) == set(saved_grid.index) == set(model.index), "Grid IDs differ")
    check(np.array_equal(actual_counts.values, saved_grid.loc[actual_counts.index, "fire_count"].values),
          "Reconstructed counts do not equal saved geospatial counts")
    check(np.array_equal(actual_counts.values, model.loc[actual_counts.index, "fire_count"].values),
          "Reconstructed counts do not equal encoded modeling counts")
    check(np.array_equal((actual_counts.values > 0).astype(int), model.loc[actual_counts.index, "fire_presence"].values),
          "Reconstructed presence labels differ from modeling labels")

    # Independent arithmetic grid lookup verifies the spatial-join result.
    col = np.floor((selected.geometry.x - minx) / 5000).astype(int)
    row = np.floor((selected.geometry.y - miny) / 5000).astype(int)
    lookup = {(r.candidate_col, r.candidate_row): r.grid_id for r in grid.itertuples()}
    arithmetic_ids = pd.Series([lookup.get(key, np.nan) for key in zip(col, row)], index=selected.index)
    check(np.array_equal(arithmetic_ids.fillna(-1).values, joined.grid_id.fillna(-1).values),
          "Arithmetic and spatial grid assignments disagree (inspect boundary points)")
    assignment = selected[["OBJECTID", "GlobalID", "UniqueFireIdentifier", "FORID", "CalendarYear",
                           "IncidentTypeCategory", "POOState", "IncidentSize", "CreatedBySystem", "Status"]].copy()
    assignment = pd.DataFrame(assignment)
    assignment["x_5070_m"] = selected.geometry.x
    assignment["y_5070_m"] = selected.geometry.y
    assignment["grid_id"] = joined.grid_id.astype("Int64")
    assignment["assignment_reason"] = np.where(assigned_mask, "assigned_to_retained_cell",
                                                "candidate_cell_centroid_outside_missouri")
    save(assignment, out / "selected_record_assignments.csv")
    remaining = unassigned[["OBJECTID", "GlobalID", "UniqueFireIdentifier", "CalendarYear"]].copy()
    remaining = pd.DataFrame(remaining)
    remaining["x_5070_m"] = unassigned.geometry.x
    remaining["y_5070_m"] = unassigned.geometry.y
    remaining["candidate_col"] = col.loc[remaining.index]
    remaining["candidate_row"] = row.loc[remaining.index]
    remaining["candidate_centroid_x_5070_m"] = minx + (remaining.candidate_col + .5) * 5000
    remaining["candidate_centroid_y_5070_m"] = miny + (remaining.candidate_row + .5) * 5000
    rejected_join = gpd.sjoin(unassigned.drop(columns=["index_right", "grid_id"]),
                             candidates.loc[~candidates.centroid_inside_missouri, ["geometry"]],
                             how="left", predicate="within")
    check(len(rejected_join) == len(unassigned) and rejected_join.index_right.notna().all(),
          "Unassigned point does not lie in a rejected candidate square")
    retained_union = grid.geometry.union_all()
    remaining["point_inside_missouri_native"] = selected_native.loc[remaining.index].geometry.within(boundary_native)
    remaining["point_inside_missouri_5070"] = unassigned.geometry.within(state)
    remaining["touches_any_retained_square"] = unassigned.geometry.intersects(retained_union)
    remaining["distance_to_retained_grid_m"] = unassigned.geometry.distance(retained_union)
    remaining["reason"] = "candidate_cell_centroid_outside_missouri"
    check(remaining.point_inside_missouri_native.all() and remaining.point_inside_missouri_5070.all(),
          "Some omitted points are not inside the state")
    check(~remaining.touches_any_retained_square.any(), "Omission includes a retained-square boundary case")
    save(remaining, out / "unassigned_65_records.csv")
    per_cell = pd.DataFrame({"grid_id": actual_counts.index, "reconstructed_fire_count": actual_counts.values,
                             "saved_fire_count": model.loc[actual_counts.index, "fire_count"].values,
                             "fire_presence": (actual_counts.values > 0).astype(int)})
    save(per_cell, out / "grid_count_verification.csv")

    # Missingness: null and blank strings remain distinct. Absent fields are N/A.
    populations = {"original": raw, "selected": selected, "assigned": assigned}
    field_rows = []
    for item in schema.itertuples():
        if item.name == "SHAPE":
            continue
        for population, frame in populations.items():
            series = frame[item.name]
            missing = series.isna()
            blank = series.notna() & series.astype("string").str.strip().eq("").fillna(False)
            field_rows.append(dict(field=item.name, sqlite_type=item.type, population=population,
                                   denominator=len(frame), null_count=int(missing.sum()),
                                   null_percent=float(missing.mean() * 100), blank_count=int(blank.sum()),
                                   nonnull_count=int(series.notna().sum()), distinct_nonnull=int(series.nunique())))
    catalog = pd.DataFrame(field_rows)
    save(catalog, out / "inventory_field_catalog.csv")
    critical = {"IncidentSize": ("acres", "Reported incident size; not necessarily final burned area"),
                "CalculatedAcres": ("acres", "Perimeter-derived area; not interchangeable with reported incident size"),
                "DiscoveryAcres": ("acres", "Reported size at discovery"),
                "FinalAcres": ("acres", "Reported final area"),
                "FireBehaviorGeneral": ("categorical; no physical unit", "General behavior, not a numerical intensity measurement"),
                "FireMgmtComplexity": ("categorical; no physical unit", "Management complexity, not fire intensity")}
    critical.update({name: ("acres", "Area attributed to an ownership/agency category, not intensity")
                     for name in names if name.startswith("Acres")})
    size_rows = []
    for name, (units, interpretation) in critical.items():
        for population, frame in populations.items():
            s = frame[name]
            numeric = units == "acres"
            if numeric:
                s = pd.to_numeric(s, errors="raise")
            size_rows.append(dict(field=name, present_in_original=True, units=units, population=population,
                                  denominator=len(frame), null_count=int(s.isna().sum()),
                                  null_percent=float(s.isna().mean() * 100),
                                  zero_count=int(s.eq(0).sum()) if numeric else None,
                                  negative_count=int(s.lt(0).sum()) if numeric else None,
                                  minimum=s.min() if numeric and s.notna().any() else None,
                                  maximum=s.max() if numeric and s.notna().any() else None,
                                  analyst_threshold_used=False, interpretation=interpretation))
    for construct in ["satellite_detection_confidence", "fire_radiative_power_FRP", "quantitative_fire_intensity"]:
        size_rows.append(dict(field=construct, present_in_original=False, units="N/A: no such field",
                              population="original", denominator=len(raw), analyst_threshold_used=False,
                              interpretation="No corresponding attribute in the preserved inventory; missingness N/A"))
    save(pd.DataFrame(size_rows), out / "size_intensity_confidence_fields.csv")
    size_quality = selected.assign(
        missing_IncidentSize=selected.IncidentSize.isna(),
        zero_IncidentSize=selected.IncidentSize.eq(0),
        positive_IncidentSize=selected.IncidentSize.gt(0),
    ).groupby(["CalendarYear", "CreatedBySystem"], dropna=False).agg(
        records=("OBJECTID", "size"), missing_IncidentSize=("missing_IncidentSize", "sum"),
        zero_IncidentSize=("zero_IncidentSize", "sum"), positive_IncidentSize=("positive_IncidentSize", "sum"))
    save(size_quality.reset_index(), out / "size_availability_by_year_and_system.csv")
    suspicious_names = [name for name in names if re.search(r"confidence|radiative|(^|_)frp($|_)|intensity|brightness|flame", name, re.I)]
    check(not suspicious_names, "Unexpected confidence/intensity/FRP field; inspect before reporting")

    # Identifier repetition is not equivalent to duplicate removal or unique incidents.
    duplicate_stats, candidate_rows = [], []
    keys = ["OBJECTID", "GlobalID", "FORID", "UniqueFireIdentifier", "LocalIncidentIdentifier"]
    for population, frame in populations.items():
        for key in keys:
            normalized = frame[key].astype("string").str.strip()
            nonblank = normalized.notna() & normalized.ne("")
            counts = normalized.loc[nonblank].value_counts()
            repeated = counts.loc[counts > 1]
            duplicate_stats.append(dict(population=population, field=key, denominator=len(frame),
                                        null_count=int(normalized.isna().sum()),
                                        blank_count=int(normalized.eq("").sum()),
                                        repeated_nonblank_groups=len(repeated),
                                        rows_in_repeated_nonblank_groups=int(repeated.sum()),
                                        nonblank_duplicate_excess=int((repeated - 1).sum()),
                                        pandas_duplicated_excess_including_blank=int(frame[key].duplicated().sum()),
                                        records_removed_by_historical_pipeline=0))
    save(pd.DataFrame(duplicate_stats), out / "duplicate_identifier_audit.csv")
    for key in ["UniqueFireIdentifier", "FORID"]:
        nonblank = selected[key].notna() & selected[key].astype("string").str.strip().ne("")
        for value, group in selected.loc[nonblank & selected[key].duplicated(keep=False)].groupby(key):
            same_geometry = bool(group.geometry.apply(lambda geom: geom.equals(group.geometry.iloc[0])).all())
            for idx, r in group.iterrows():
                candidate_rows.append({"repeated_key": key, "repeated_value": value, "OBJECTID": r.OBJECTID,
                                       "GlobalID": r.GlobalID, "UniqueFireIdentifier": r.UniqueFireIdentifier,
                                       "FORID": r.FORID, "CalendarYear": r.CalendarYear,
                                       "FireDiscoveryDateTime": r.FireDiscoveryDateTime, "IncidentSize_acres": r.IncidentSize,
                                       "Status": r.Status, "grid_id": joined.loc[idx, "grid_id"],
                                       "same_geometry_in_group": same_geometry,
                                       "same_discovery_time_in_group": group.FireDiscoveryDateTime.nunique(dropna=False) == 1,
                                       "same_size_in_group": group.IncidentSize.nunique(dropna=False) == 1,
                                       "removed_by_historical_pipeline": False})
    save(pd.DataFrame(candidate_rows), out / "duplicate_candidate_records.csv")

    # Date handling: the historical filter used CalendarYear, not UTC timestamps.
    discovered = pd.to_datetime(raw.FireDiscoveryDateTime, format="ISO8601", utc=True, errors="coerce")
    central_year = discovered.dt.tz_convert("America/Chicago").dt.year
    utc_mismatch = raw.CalendarYear.ne(discovered.dt.year)
    year_edge = raw.loc[utc_mismatch, ["OBJECTID", "CalendarYear", "FireDiscoveryDateTime"]].copy()
    year_edge["discovery_year_UTC"] = discovered.loc[year_edge.index].dt.year
    year_edge["discovery_year_America_Chicago"] = central_year.loc[year_edge.index]
    year_edge["selected_by_administrative_year"] = year_edge.CalendarYear.between(2021, 2025)
    save(year_edge, out / "administrative_year_utc_differences.csv")
    annual = pd.DataFrame({"original_records": raw.groupby("CalendarYear").size(),
                           "selected_records": selected.groupby("CalendarYear").size(),
                           "assigned_records": assigned.groupby("CalendarYear").size(),
                           "unassigned_records": unassigned.groupby("CalendarYear").size()}).fillna(0).astype(int)
    check(annual.original_records.to_dict() == sql_years, "SQL annual totals differ")
    save(annual.reset_index(), out / "annual_record_counts.csv")
    save(selected.groupby(["CalendarYear", "CreatedBySystem"], dropna=False).size().rename("records").reset_index(),
         out / "reporting_system_by_year.csv")
    for field, filename in [("Status", "record_status_counts.csv"), ("POOCounty", "county_record_counts.csv")]:
        save(selected.groupby(field, dropna=False).size().rename("records").reset_index(), out / filename)

    # Inventory-only scenarios: counts and label availability, with NO trained models.
    folds = pd.read_csv(folds_path).set_index("grid_id")
    check(folds.index.is_unique and set(folds.index) == set(model.index), "Outer folds have different grid IDs")
    check(folds.block_id.reindex(model.index).equals(model.block_id), "Outer-fold block IDs differ from model")
    threshold_rows, threshold_fold_rows = [], []
    for threshold in [None, .1, 1, 10, 100, 1000]:
        size_ok = pd.Series(True, index=selected.index) if threshold is None else selected.IncidentSize.ge(threshold)
        qualifying_assigned = assigned.loc[size_ok.reindex(assigned.index)]
        ids = qualifying_assigned.grid_id.unique()
        label_table = model[["block_id"]].copy()
        label_table["positive"] = label_table.index.isin(ids)
        block_counts = label_table.groupby("block_id").positive.sum()
        scenario = "baseline_all_sizes" if threshold is None else f"IncidentSize_ge_{threshold:g}_acres"
        fold_table = folds[["outer_fold"]].join(label_table[["positive"]])
        for fold_number, group in fold_table.groupby("outer_fold"):
            threshold_fold_rows.append(dict(scenario=scenario, outer_fold=int(fold_number),
                                            test_cells=len(group), test_positive_cells=int(group.positive.sum()),
                                            test_zero_cells=int((~group.positive).sum()),
                                            train_positive_cells=len(ids) - int(group.positive.sum()),
                                            train_zero_cells=(len(grid) - len(ids)) - int((~group.positive).sum()),
                                            models_fitted=0))
        threshold_rows.append(dict(scenario=scenario,
                                   minimum_IncidentSize_acres=threshold,
                                   selected_records_retained=int(size_ok.sum()),
                                   assigned_records_retained=len(qualifying_assigned),
                                   assigned_records_excluded=len(assigned) - len(qualifying_assigned),
                                   positive_grid_cells=len(ids), zero_grid_cells=len(grid) - len(ids),
                                   spatial_blocks_with_positive_cells=int(block_counts.gt(0).sum()),
                                   total_spatial_blocks=len(block_counts),
                                   missing_size_selected_excluded=0 if threshold is None else int(selected.IncidentSize.isna().sum()),
                                   zero_size_selected_excluded=0 if threshold is None else int(selected.IncidentSize.eq(0).sum()),
                                   models_fitted=0))
    save(pd.DataFrame(threshold_rows), out / "fire_size_threshold_feasibility.csv")
    save(pd.DataFrame(threshold_fold_rows), out / "fire_size_threshold_fold_counts.csv")

    stages = [
        (1, "Preserved local inventory", len(raw), 0, "Original GPKG layer Incidents; upstream export exclusions not recoverable"),
        (2, "Non-null, non-empty geometry", len(usable), len(raw) - len(usable), "Actual geometry filter, original notebook cell 49"),
        (3, "CalendarYear 2021 through 2025 inclusive", len(selected), len(usable) - len(selected), "Actual date filter, cell 69"),
        (4, "Within retained centroid-selected 5-km squares", len(assigned), len(unassigned), "Inner within join, cell 70; all omissions in rejected edge squares"),
    ]
    save(pd.DataFrame(stages, columns=["stage", "criterion", "records_remaining", "records_excluded_at_stage", "evidence"]),
         out / "filtering_stage_counts.csv")
    criteria = []
    def criterion(name, role, population, n, affected, removed, comment):
        criteria.append(dict(criterion=name, role=role, population=population, denominator=n,
                             affected_records=affected, records_removed_locally=removed, explanation=comment))
    criterion("IncidentTypeCategory = WF", "observed source scope", "original", len(raw), int(raw.IncidentTypeCategory.ne("WF").sum()), 0,
              "All local records are WF; no explicit incident-type filtering step in the preserved notebook; upstream count unknown")
    criterion("Prescribed fire RX", "not represented in local source", "original", len(raw), int(raw.IncidentTypeCategory.eq("RX").sum()), 0,
              "RX is not included in the analysis; number omitted before the local export cannot be counted")
    criterion("POOState = US-MO", "observed source scope", "original", len(raw), int(raw.POOState.ne("US-MO").sum()), 0,
              "All local records carry US-MO; upstream other-state exclusion count unknown")
    criterion("Non-null, non-empty point geometry", "applied filter", "original", len(raw), int((~valid_geometry).sum()), int((~valid_geometry).sum()), "Cell 49")
    criterion("Intersects Missouri boundary", "diagnostic only", "usable original", len(usable), int((~inside_native).sum()), 0,
              "Cell 50 computes a flag but never subsets by it; all geometries intersect the supplied boundary")
    criterion("CalendarYear < 2021", "applied date exclusion", "usable original", len(usable), int(usable.CalendarYear.lt(2021).sum()), int(usable.CalendarYear.lt(2021).sum()), "Administrative year, not a UTC-date filter")
    criterion("CalendarYear > 2025", "applied date exclusion", "usable original", len(usable), int(usable.CalendarYear.gt(2025).sum()), int(usable.CalendarYear.gt(2025).sum()), "128 records from 2026")
    criterion("Missing CalendarYear", "date inclusion requirement", "usable original", len(usable), int(usable.CalendarYear.isna().sum()), int(usable.CalendarYear.isna().sum()), "between(2021,2025) would exclude nulls; none observed")
    criterion("Missing InitialLatitude or InitialLongitude", "diagnostic; no attribute-based exclusion", "selected", len(selected), int(selected[["InitialLatitude", "InitialLongitude"]].isna().any(axis=1).sum()), 0,
              "Usable stored point geometry retained; 66 such rows in the full inventory")
    criterion("Missing IncidentSize", "no size exclusion", "selected", len(selected), int(selected.IncidentSize.isna().sum()), 0, "Size is not required for baseline labels")
    criterion("IncidentSize = 0", "no size exclusion", "selected", len(selected), int(selected.IncidentSize.eq(0).sum()), 0, "Positive-size subsetting in cell 19 was only for a histogram")
    criterion("Status = Incomplete", "no certification/status exclusion", "selected", len(selected), int(selected.Status.eq("Incomplete").sum()), 0,
              "Provider workflow status; not equivalent to a missing location or a false detection")
    repeated_uid = selected.UniqueFireIdentifier.duplicated(keep=False)
    criterion("Repeated nonblank UniqueFireIdentifier", "inspected; not removed", "selected", len(selected), int(repeated_uid.sum()), 0,
              "Two groups of two rows; two excess records if collapsed by this identifier, but no such rule was applied")
    criterion("Quantitative intensity, confidence or FRP", "no field and no threshold", "selected", len(selected), None, 0,
              "Not satellite active-fire detections; affected count N/A because the attributes do not exist")
    criterion("Not within any retained 5-km square", "applied spatial-join exclusion", "selected", len(selected), len(unassigned), len(unassigned),
              "65 valid in-state points in squares rejected by the centroid rule; 0 are retained-cell boundary cases")
    save(pd.DataFrame(criteria), out / "inclusion_exclusion_criteria.csv")

    summary = dict(
        original_records=len(raw), geometry_usable=len(usable), selected_records=len(selected), assigned_records=len(assigned),
        unassigned_records=len(unassigned), native_crs=str(raw.crs), analysis_crs="EPSG:5070",
        candidate_grid_cells=len(candidates), retained_grid_cells=len(grid), positive_grid_cells=int((actual_counts > 0).sum()),
        zero_grid_cells=int(actual_counts.eq(0).sum()), maximum_cell_fire_count=int(actual_counts.max()),
        original_geometry_invalid=int((~raw.geometry.is_valid).sum()), outside_state_original=int((~inside_native).sum()),
        missing_initial_coordinates_original=int(raw[["InitialLatitude", "InitialLongitude"]].isna().any(axis=1).sum()),
        missing_initial_coordinates_selected=int(selected[["InitialLatitude", "InitialLongitude"]].isna().any(axis=1).sum()),
        missing_initial_coordinates_assigned=int(assigned[["InitialLatitude", "InitialLongitude"]].isna().any(axis=1).sum()),
        size_missing_selected=int(selected.IncidentSize.isna().sum()), size_zero_selected=int(selected.IncidentSize.eq(0).sum()),
        size_missing_assigned=int(assigned.IncidentSize.isna().sum()), size_zero_assigned=int(assigned.IncidentSize.eq(0).sum()),
        invalid_or_missing_discovery_date_original=int(discovered.isna().sum()),
        administrative_vs_utc_year_differences=int(utc_mismatch.sum()),
        administrative_vs_chicago_year_differences=int(raw.CalendarYear.ne(central_year).sum()),
        utc_year_difference_selected=int(utc_mismatch.reindex(selected.index).sum()),
        unassigned_distance_to_retained_grid_m={"min": float(remaining.distance_to_retained_grid_m.min()),
                                               "median": float(remaining.distance_to_retained_grid_m.median()),
                                               "max": float(remaining.distance_to_retained_grid_m.max())},
        selected_county_labels=int(selected.POOCounty.nunique()),
        verification=dict(sql_pandas_counts_agree=True, arithmetic_spatial_grid_assignments_agree=True,
                          all_saved_grid_counts_match=True, all_encoded_counts_and_labels_match=True,
                          all_65_in_rejected_centroid_squares=True, retained_square_boundary_omissions=0,
                          model_fits_performed=0),
        input_sha256=hashes,
        environment={"python": platform.python_version(), **{name: importlib.metadata.version(name)
                     for name in ["geopandas", "numpy", "pandas", "shapely", "pyproj", "pyogrio"]}},
    )
    for name, original_hash in hashes.items():
        check(sha256(root / name) == original_hash, f"Input changed during audit: {name}")
    summary["verification"]["all_inputs_unchanged"] = True
    (out / "audit_metadata.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: summary[key] for key in ["original_records", "selected_records", "assigned_records",
                                                  "unassigned_records", "positive_grid_cells", "zero_grid_cells", "verification"]}, indent=2))
    print(f"Output: {out}")


if __name__ == "__main__":
    main()
