"""Describe the saved Missouri susceptibility map.

Uses saved map classes, predictors, and SHAP arrays; never loads or fits a model.
EPA Level III regions are descriptive reporting units, not model covariates.
The preserved EPA download is used offline; no network access is performed.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform

import geopandas as gpd
import numpy as np
import pandas as pd


OUTPUT = "revision/ecoregions"
CLASSES = ["Very Low", "Low", "Moderate", "High", "Very High"]
CONTINUOUS = ["elevation", "slope", "northness", "eastness", "canopy", "ndvi",
              "temperature", "precipitation", "pdsi", "wind", "road_distance", "population"]
LC = {11: "Open water", 22: "Developed, low intensity", 23: "Developed, medium intensity",
      24: "Developed, high intensity", 41: "Deciduous forest", 42: "Evergreen forest",
      43: "Mixed forest", 81: "Pasture/hay", 82: "Cultivated crops",
      90: "Woody wetlands", 95: "Emergent herbaceous wetlands"}
FUEL = {102: "GR2: Low-load, dry-climate grass",
        103: "GR3: Low-load, very coarse, humid-climate grass",
        182: "TL2: Low-load broadleaf litter", 185: "TL5: High-load conifer litter",
        186: "TL6: Moderate-load broadleaf litter", 188: "TL8: Long-needle litter",
        189: "TL9: Very-high-load broadleaf litter", 91: "NB1: Urban/developed",
        93: "NB3: Agricultural", 98: "NB8: Open water"}
GROUPS = {
    "Vegetation, land cover, and fuel": ["canopy", "ndvi"] + [f"lc_{n}" for n in LC] + [f"fuel_{n}" for n in FUEL],
    "Terrain": ["elevation", "slope", "northness", "eastness"],
    "Climate and drought": ["temperature", "precipitation", "pdsi", "wind"],
    "Population and road accessibility": ["population", "road_distance"],
}


def check(condition, message):
    if not bool(condition):
        raise ValueError(message)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def discover_root():
    for candidate in Path(__file__).resolve().parents:
        if (candidate / "data/Missouri_Wildfire_Susceptibility_5km.gpkg").is_file():
            return candidate
    raise ValueError("Specify --project-root.")


def context_map(frame, regions, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "pdf.fonttype": 42, "savefig.facecolor": "white"})
    fig = plt.figure(figsize=(10, 6.8))
    axes = [fig.add_axes([.025, .23, .46, .69]), fig.add_axes([.515, .23, .46, .69])]
    class_colors = ["#ffffb2", "#fecc5c", "#fd8d3c", "#e31a1c", "#800026"]
    region_colors = {39: "#aad1a6", 40: "#edcd92", 47: "#d4a9cd",
                     72: "#b1cedb", 73: "#dfb3a2", 74: "#ccc4df"}
    for label, color in zip(CLASSES, class_colors):
        frame.loc[frame.susceptibility_class == label].plot(
            ax=axes[0], color=color, edgecolor="none", linewidth=0)
    regions.boundary.plot(ax=axes[0], color="#28313b", linewidth=.55)
    regions.plot(ax=axes[1], color=regions.ecoregion_code.map(region_colors),
                 edgecolor="#28313b", linewidth=.55)
    for row in regions.itertuples():
        point = row.geometry.representative_point()
        axes[1].text(point.x, point.y, str(row.ecoregion_code), ha="center", va="center",
                     fontsize=10, fontweight="bold", color="#202c34",
                     bbox={"facecolor": "white", "alpha": .8, "edgecolor": "none", "pad": 1.3})
    x0, y0, x1, y1 = frame.total_bounds
    for ax in axes:
        ax.set_xlim(x0 - 20000, x1 + 20000)
        ax.set_ylim(y0 - 18000, y1 + 18000)
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.annotate("N", xy=(.94, .91), xytext=(.94, .81), xycoords="axes fraction",
                    ha="center", va="center", fontsize=8,
                    arrowprops={"arrowstyle": "-|>", "color": "#28313b", "lw": .8})
        ax.plot([x0 + 12000, x0 + 112000], [y0 + 12000, y0 + 12000], color="#28313b", lw=2)
        ax.text(x0 + 62000, y0 + 20000, "100 km", ha="center", fontsize=7)
    axes[0].set_title("(a) Saved full-data RF susceptibility", loc="left", fontsize=10, pad=7)
    axes[1].set_title("(b) EPA Level III ecoregions", loc="left", fontsize=10, pad=7)
    fig.legend([Patch(facecolor=c, edgecolor="#777777", linewidth=.3) for c in class_colors],
               CLASSES, loc="upper center", bbox_to_anchor=(.255, .222), ncol=3,
               frameon=False, fontsize=7.8, columnspacing=1, handlelength=1.2)
    fig.legend([Patch(facecolor=region_colors[int(row.ecoregion_code)], edgecolor="#777777", linewidth=.3)
                for row in regions.itertuples()],
               [f"{int(row.ecoregion_code)}  {row.ecoregion_name}" for row in regions.itertuples()],
               loc="upper left", bbox_to_anchor=(.52, .225), frameon=False,
               fontsize=7.8, labelspacing=.5, handlelength=1.2)
    fig.text(.025, .051, "Regional context for geographical interpretation; original scores and classes unchanged.", fontsize=8)
    fig.text(.025, .027, "NAD83 / Conus Albers (EPSG:5070)  |  Regional summaries use the largest cell–region area overlap.", fontsize=7.5)
    fig.savefig(output / "Geographical_Context.png", dpi=400)
    fig.savefig(output / "Geographical_Context.pdf",
                metadata={"Title": "Missouri susceptibility and EPA ecoregional context",
                          "Author": "Mehdi Javid; Reda Amer", "CreationDate": None, "ModDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--skip-figure", action="store_true")
    args = parser.parse_args()
    root = (args.project_root or discover_root()).resolve()
    output = (args.output_dir or root / OUTPUT).resolve()
    source = root / OUTPUT / "sources"
    paths = [root / "data/Missouri_Wildfire_Susceptibility_5km.gpkg",
             root / "data/missouri_wildfire_model_encoded.csv",
             root / "results/reproducibility/rf_shap_values.npz",
             root / "results/reproducibility/rf_shap_metadata.json",
             source / "mo_eco_l3.zip", source / "mo_eco_l3.htm", source / "source_provenance.json"]
    before = {str(p.relative_to(root)): sha256(p) for p in paths}
    source_record = json.loads(paths[-1].read_text())
    for record in source_record["files"]:
        check(sha256(source / record["file"]) == record["sha256"], "EPA source checksum differs.")
    cache_meta = json.loads(paths[3].read_text())
    check(before[str(paths[1].relative_to(root))] == cache_meta["input_sha256"][str(paths[1].relative_to(root))],
          "Encoded data checksum differs from cache provenance.")
    check(before[str(paths[2].relative_to(root))] == cache_meta["output_sha256"], "SHAP cache checksum differs.")
    check(before[str(paths[0].relative_to(root))] == "5aeeb4301e10b5fb7fb1fec25f4f6414e88e63909ed9f9ddc17a2892bca3adde",
          "Saved map differs from the map checked for Comment 8.")
    grid = gpd.read_file(paths[0], layer="wildfire_susceptibility").sort_values("grid_id").reset_index(drop=True)
    check(grid.crs.to_epsg() == 5070, "Unexpected saved grid CRS.")
    check(len(grid) == 7229 and grid.grid_id.is_unique, "Unexpected grid IDs/count.")
    regions = gpd.read_file(paths[4]).to_crs(5070).rename(
        columns={"US_L3CODE": "ecoregion_code", "US_L3NAME": "ecoregion_name"})
    regions = regions[["ecoregion_code", "ecoregion_name", "geometry"]].copy()
    regions.ecoregion_code = regions.ecoregion_code.astype(int)
    regions.ecoregion_name = regions.ecoregion_name.str.strip()
    regions = regions.sort_values("ecoregion_code").reset_index(drop=True)
    check(len(regions) == 6 and regions.ecoregion_code.is_unique, "Unexpected EPA region set.")
    with np.errstate(invalid="ignore"):
        check(grid.geometry.is_valid.all() and regions.geometry.is_valid.all(), "Invalid source geometry.")
        pieces = gpd.overlay(grid[["grid_id", "geometry"]], regions, how="intersection",
                             keep_geom_type=True, make_valid=False)
        pieces["intersection_area_km2"] = pieces.geometry.area / 1e6
    pieces = pieces.loc[pieces.intersection_area_km2 > 0].copy()
    check(pieces.geometry.is_valid.all(), "Invalid intersection geometry.")
    assignment = pieces.sort_values(["grid_id", "intersection_area_km2", "ecoregion_code"],
                                    ascending=[True, False, True]).drop_duplicates("grid_id")
    check(len(assignment) == 7229, "Some modeling cells have no positive-area EPA overlap.")
    frame = pd.read_csv(paths[1])
    check(frame.grid_id.is_unique and len(frame) == 7229, "Unexpected predictor IDs/count.")
    check(set(frame.grid_id) == set(grid.grid_id), "Map/predictor cell sets differ.")
    ordered = frame.set_index("grid_id").loc[grid.grid_id].reset_index()
    check(np.array_equal(grid.fire_count.to_numpy(), ordered.fire_count.to_numpy()), "Fire counts differ.")
    check(ordered.fire_count.sum() == 11369 and ordered.fire_presence.sum() == 2988,
          "Modeling inventory count differs.")
    with np.load(paths[2], allow_pickle=False) as cache:
        names = cache["feature_names"].tolist()
        check(names == cache_meta["features"], "Cache predictor names differ.")
        check(np.array_equal(cache["grid_id"], ordered.grid_id), "Cache cell order differs.")
        check(np.array_equal(cache["X"], ordered[names].to_numpy()), "Cached predictors differ.")
        values = cache["shap_class1"].copy()
        base = float(cache["expected_value"][1])
        scores = cache["class1_prediction"].copy()
    check(values.shape == (7229, 33) and np.isfinite(values).all(), "Unexpected SHAP array.")
    check(cache_meta["interpreted_class"] == 1, "Unexpected explained class.")
    check(np.max(np.abs(scores - grid.rf_susc.to_numpy())) < 1e-12, "Cache scores differ from map.")
    reconstructed = base + values.sum(axis=1)
    additivity_error = float(np.max(np.abs(reconstructed - grid.rf_susc.to_numpy())))
    check(additivity_error < 1e-10, "SHAP reconstruction differs from map scores.")
    reconstructed_classes, edges = pd.qcut(grid.rf_susc, 5, labels=CLASSES, retbins=True)
    check(np.array_equal(reconstructed_classes.astype(str), grid.susceptibility_class), "Saved quintiles differ.")
    lc_names = [f"lc_{n}" for n in LC]
    fuel_names = [f"fuel_{n}" for n in FUEL]
    for selected in [lc_names, fuel_names]:
        check(np.isin(ordered[selected], [0, 1]).all() and
              (ordered[selected].sum(axis=1) == 1).all(), "Categorical encoding differs.")
    check(sorted(n for group in GROUPS.values() for n in group) == sorted(names),
          "SHAP feature groups do not partition the feature set.")
    data = grid.merge(ordered.drop(columns="fire_count"), on="grid_id", validate="one_to_one")
    data = data.merge(assignment[["grid_id", "ecoregion_code", "ecoregion_name", "intersection_area_km2"]],
                      on="grid_id", validate="one_to_one")
    data = data.sort_values("grid_id").reset_index(drop=True)
    data["cell_area_km2"] = data.geometry.area / 1e6
    coverage = pieces.groupby("grid_id").intersection_area_km2.sum()
    data["epa_covered_area_km2"] = data.grid_id.map(coverage)
    data["winning_overlap_fraction"] = data.intersection_area_km2 / data.cell_area_km2
    data["epa_coverage_fraction"] = data.epa_covered_area_km2 / data.cell_area_km2
    check(data.epa_coverage_fraction.min() > 0 and data.epa_coverage_fraction.max() < 1 + 1e-8,
          "Unexpected coverage or overlapping EPA source polygons.")
    data["overlapping_ecoregions"] = data.grid_id.map(pieces.groupby("grid_id").size())
    data["landcover_code"] = ordered[lc_names].idxmax(axis=1).str.removeprefix("lc_").astype(int).to_numpy()
    data["fuel_code"] = ordered[fuel_names].idxmax(axis=1).str.removeprefix("fuel_").astype(int).to_numpy()
    shap = pd.DataFrame(values, columns=names)
    for group, selected in GROUPS.items():
        data[f"shap_group: {group}"] = shap[selected].sum(axis=1)
    output.mkdir(parents=True, exist_ok=True)
    output_tables = []

    def save(table, name):
        table.to_csv(output / name, index=False, float_format="%.15g")
        output_tables.append(name)

    save(data[["grid_id", "ecoregion_code", "ecoregion_name", "susceptibility_class", "rf_susc",
               "cell_area_km2", "intersection_area_km2", "epa_covered_area_km2",
               "winning_overlap_fraction", "epa_coverage_fraction", "overlapping_ecoregions",
               "landcover_code", "fuel_code"] + CONTINUOUS], "cell_geographical_context.csv")
    save(pd.DataFrame({"quantile": [0, .2, .4, .6, .8, 1], "saved_map_score_boundary": edges}),
         "saved_map_cutpoints.csv")
    summary, class_table = [], []
    for row in regions.itertuples():
        part = data.loc[data.ecoregion_code == row.ecoregion_code]
        n = len(part)
        check(n > 0, "Empty reporting region.")
        summary.append({"ecoregion_code": row.ecoregion_code, "ecoregion_name": row.ecoregion_name,
                        "cells": n, "percent_state_modeling_cells": 100 * n / 7229,
                        "mean_full_data_score": part.rf_susc.mean(), "median_full_data_score": part.rf_susc.median(),
                        "high_or_very_high_cells": int(part.susceptibility_class.isin(CLASSES[3:]).sum()),
                        "percent_high_or_very_high": 100 * part.susceptibility_class.isin(CLASSES[3:]).mean(),
                        "low_or_very_low_cells": int(part.susceptibility_class.isin(CLASSES[:2]).sum()),
                        "percent_low_or_very_low": 100 * part.susceptibility_class.isin(CLASSES[:2]).mean()})
        for label in CLASSES:
            count = int((part.susceptibility_class == label).sum())
            class_table.append({"ecoregion_code": row.ecoregion_code, "ecoregion_name": row.ecoregion_name,
                                "susceptibility_class": label, "cells": count, "region_cells": n,
                                "percent_within_region": 100 * count / n,
                                "percent_of_state_class_cells": 100 * count / int((data.susceptibility_class == label).sum())})
    save(pd.DataFrame(summary), "regional_susceptibility_summary.csv")
    counts = pd.DataFrame(class_table)
    check(counts.cells.sum() == 7229, "Regional class counts do not partition cells.")
    check(np.allclose(counts.groupby("ecoregion_code").percent_within_region.sum(), 100), "Regional percentages differ.")
    check(np.allclose(counts.groupby("susceptibility_class").percent_of_state_class_cells.sum(), 100), "Class percentages differ.")
    save(counts, "regional_class_distribution.csv")

    for group_column, prefix, group_values in [("ecoregion_code", "regional", regions.ecoregion_code),
                                               ("susceptibility_class", "class", CLASSES)]:
        stats, categorical, fuel_stats, shap_stats, contribution_stats = [], [], [], [], []
        for group_value in group_values:
            mask = data[group_column] == group_value
            part = data.loc[mask]
            group_key = {group_column: group_value}
            if group_column == "ecoregion_code":
                group_key["ecoregion_name"] = part.ecoregion_name.iloc[0]
            for name in CONTINUOUS:
                v = part[name]
                stats.append({**group_key, "feature": name, "cells": len(v), "mean": v.mean(),
                              "median": v.median(), "q25": v.quantile(.25), "q75": v.quantile(.75),
                              "minimum": v.min(), "maximum": v.max()})
            for key, labels, rows in [("landcover_code", LC, categorical), ("fuel_code", FUEL, fuel_stats)]:
                for code, label in labels.items():
                    count = int((part[key] == code).sum())
                    rows.append({**group_key, "category_code": code, "category_name": label,
                                 "cells": count, "group_cells": len(part), "percent_cells": 100 * count / len(part)})
            for name in names:
                v = shap.loc[mask, name]
                shap_stats.append({**group_key, "feature": name, "cells": len(v),
                                   "mean_signed_shap": v.mean(), "mean_absolute_shap": v.abs().mean(),
                                   "percent_positive_shap": 100 * (v > 0).mean()})
            record = {**group_key, "cells": len(part), "base_value": base,
                      "mean_full_data_score": part.rf_susc.mean()}
            for label in GROUPS:
                record[label] = part[f"shap_group: {label}"].mean()
            record["reconstructed_mean_score"] = base + sum(record[k] for k in GROUPS)
            record["absolute_reconstruction_error"] = abs(record["reconstructed_mean_score"] - record["mean_full_data_score"])
            check(record["absolute_reconstruction_error"] < 1e-10, "Grouped attribution reconstruction differs.")
            contribution_stats.append(record)
        for rows, suffix in [(stats, "predictor_summary"), (categorical, "landcover_composition"),
                              (fuel_stats, "fuel_composition"), (shap_stats, "shap_summary"),
                              (contribution_stats, "grouped_contributions")]:
            save(pd.DataFrame(rows), f"{prefix}_{suffix}.csv")
    if not args.skip_figure:
        context_map(data, regions, output)
    after = {str(p.relative_to(root)): sha256(p) for p in paths}
    check(before == after, "A research or geographical input changed.")
    area = float(data.cell_area_km2.sum())
    covered = float(pieces.intersection_area_km2.sum())
    report = {
        "reviewer": 1, "comment": 13, "analysis_date": "2026-11-19",
        "model_fitted": False, "model_loaded": False, "shap_recomputed": False,
        "prediction_surface": "Saved final full-data RF scores and saved statewide quintile classes; descriptive, not held-out assessment",
        "regions": "EPA Level III ecoregions, metadata publication 2010-05-01; used only for post hoc description",
        "projection": "NAD83 / Conus Albers (EPSG:5070)",
        "assignment": "Largest positive area intersection of each saved cell polygon with an EPA region; ties resolved by ascending region code",
        "boundary_handling": "Saved clipped model-cell polygons retained; all cell counts assigned once; no points or polygons extrapolated across gaps",
        "percentage_denominators": {"regional_class_percent": "All assigned cells in the region",
                                    "state_class_share": "All statewide cells of the same saved map class",
                                    "regional_landcover_or_fuel_percent": "All assigned cells in that region; dominant categories, not raster area",
                                    "class_landcover_or_fuel_percent": "All statewide cells in that saved map class"},
        "predictor_units": "Stored modeling values; no new physical-unit conversions",
        "shap_grouping": "Arithmetic sums of existing individual attributions in four exhaustive disjoint groups; not recomputed grouped/causal SHAP",
        "cells": len(data), "regions_count": len(regions), "positive_area_intersections": len(pieces),
        "cells_intersecting_multiple_regions": int((data.overlapping_ecoregions > 1).sum()),
        "saved_grid_area_km2": area, "epa_covered_grid_area_km2": covered,
        "uncovered_grid_area_km2": area - covered, "percent_grid_area_uncovered": 100 * (area - covered) / area,
        "minimum_cell_epa_coverage_fraction": float(data.epa_coverage_fraction.min()),
        "maximum_cell_epa_coverage_fraction": float(data.epa_coverage_fraction.max()),
        "minimum_winning_region_fraction_of_cell": float(data.winning_overlap_fraction.min()),
        "maximum_cache_vs_saved_map_score_difference": float(np.max(np.abs(scores - grid.rf_susc.to_numpy()))),
        "maximum_shap_reconstruction_error": additivity_error,
        "checks": {"all_7229_cells_assigned_once": data.grid_id.is_unique and len(data) == 7229,
                   "valid_source_and_intersection_geometries": True,
                   "saved_quintile_classes_reproduced_exactly": True,
                   "cache_predictors_and_ids_match": True,
                   "class_and_region_percentages_sum_to_100": True,
                   "categorical_encodings_onehot": True,
                   "grouped_attributions_reconstruct_mean_scores": True,
                   "all_inputs_unchanged": before == after},
        "source_record": source_record,
        "input_sha256": before, "analysis_script_sha256": sha256(Path(__file__)),
        "output_csv_sha256": {name: sha256(output / name) for name in output_tables},
        "environment": {"python": platform.python_version(), **{
            name: importlib.metadata.version(name) for name in
            ["numpy", "pandas", "geopandas", "shapely", "pyproj", "pyogrio", "matplotlib"]}},
    }
    (output / "geography_analysis_metadata.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"output": str(output), "csv_tables": len(output_tables),
                      "cells": len(data), "regions": len(regions),
                      "uncovered_grid_area_km2": area - covered,
                      "percent_grid_area_uncovered": 100 * (area - covered) / area,
                      "inputs_unchanged": True}, indent=2))


if __name__ == "__main__":
    main()
