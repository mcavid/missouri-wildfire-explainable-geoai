#!/usr/bin/env python3
"""Prepare supplementary predictor maps from the final modeling checkpoint.

No fitting, resampling, interpolation, imputation, or source-data modification.
Outputs: four 600-dpi PNGs, vector PDFs, a combined PDF, a Word addendum,
captions, map values, feature coverage, statistics, and provenance checks.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import textwrap
from xml.sax.saxutils import escape
from zipfile import ZipFile, ZIP_DEFLATED

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, TwoSlopeNorm, FuncNorm
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd
from PIL import Image


CONTINUOUS = ["elevation", "slope", "northness", "eastness", "canopy", "ndvi",
              "temperature", "precipitation", "pdsi", "wind", "road_distance", "population"]
LC_FEATURES = ["lc_11", "lc_22", "lc_23", "lc_24", "lc_41", "lc_42", "lc_43",
               "lc_81", "lc_82", "lc_90", "lc_95"]
FUEL_FEATURES = ["fuel_102", "fuel_103", "fuel_182", "fuel_185", "fuel_186", "fuel_188",
                 "fuel_189", "fuel_91", "fuel_93", "fuel_98"]
FEATURES = CONTINUOUS + LC_FEATURES + FUEL_FEATURES
INK, MUTED, OUTSIDE = "#243340", "#606d78", "#e9ecef"
NLCD_URL = "https://www.mrlc.gov/data/legends/annual-nlcd-land-cover-legend"
FUEL_URL = "https://iftdss.firenet.gov/firenetHelp/help/pageHelp/content/00-concepts/fbfm/fbfmsummaries.htm"
NLCD = {
    11: ("Open water", "#466b9f"),
    22: ("Developed, low intensity", "#d99282"),
    23: ("Developed, medium intensity", "#eb0000"),
    24: ("Developed, high intensity", "#ab0000"),
    41: ("Deciduous forest", "#68ab5f"),
    42: ("Evergreen forest", "#1c5f2c"),
    43: ("Mixed forest", "#b5c58f"),
    81: ("Pasture/hay", "#dcd939"),
    82: ("Cultivated crops", "#ab6c28"),
    90: ("Woody wetlands", "#b8d9eb"),
    95: ("Emergent herbaceous wetlands", "#6c9fb8"),
}
FUEL = {
    91: ("NB1 · Urban/developed", "#747b82"),
    93: ("NB3 · Agricultural", "#e2c044"),
    98: ("NB8 · Open water", "#4a90c2"),
    102: ("GR2 · Low-load, dry-climate grass", "#b4d672"),
    103: ("GR3 · Low-load, very coarse, humid-climate grass", "#78b8a0"),
    182: ("TL2 · Low-load broadleaf litter", "#c5b598"),
    185: ("TL5 · High-load conifer litter", "#8064a2"),
    186: ("TL6 · Moderate-load broadleaf litter", "#7aa06f"),
    188: ("TL8 · Long-needle litter", "#b87e50"),
    189: ("TL9 · Very-high-load broadleaf litter", "#215a3c"),
}

# Color limits include all saved values; none are clipped to percentiles.
# Units are not newly inferred from undocumented exported-raster scale factors.
SPECS = {
    "elevation": dict(label="Elevation", cmap="terrain", limits=(70, 500), ticks=[100, 200, 300, 400, 500]),
    "slope": dict(label="Slope", cmap="YlOrBr", limits=(0, 9), ticks=[0, 3, 6, 9]),
    "northness": dict(label="Northness", cmap="RdBu_r", limits=(-1, 1), ticks=[-1, -.5, 0, .5, 1], center=0),
    "eastness": dict(label="Eastness", cmap="PuOr_r", limits=(-1, 1), ticks=[-1, -.5, 0, .5, 1], center=0),
    "canopy": dict(label="Tree canopy cover", cmap="YlGn", limits=(0, 90), ticks=[0, 30, 60, 90]),
    "ndvi": dict(label="NDVI", cmap="YlGn", limits=(.25, .85), ticks=[.3, .45, .6, .75]),
    "temperature": dict(label="Temperature", cmap="YlOrRd", limits=(10, 17), ticks=[10, 12, 14, 16]),
    "precipitation": dict(label="Precipitation", cmap="YlGnBu", limits=(750, 1500), ticks=[750, 1000, 1250, 1500]),
    "pdsi": dict(label="PDSI", cmap="BrBG", limits=(-3.5, 3.5), ticks=[-3, -1.5, 0, 1.5, 3], center=0),
    "wind": dict(label="Wind speed", cmap="cividis", limits=(3.3, 5), ticks=[3.5, 4, 4.5, 5]),
    "road_distance": dict(label="Distance to roads", cmap="magma_r", limits=(0, 2250), ticks=[0, 750, 1500, 2250]),
    "population": dict(label="Population (cell sum; log colors)", cmap="magma_r", limits=(0, 45000),
                       ticks=[0, 10, 100, 1000, 10000, 40000], log1p=True),
}
FIGURES = {
    6: ("Topographic predictors", ["elevation", "slope", "northness", "eastness"]),
    7: ("Vegetation and human-related predictors", ["canopy", "ndvi", "road_distance", "population"]),
    8: ("Climate and drought predictors", ["temperature", "precipitation", "pdsi", "wind"]),
    9: ("Categorical predictors", ["landcover", "fbfm40"]),
}
CAPTIONS = {
    6: "Figure S6. Spatial distributions of the topographic predictors across Missouri's 7,229 retained 5-km modeling cells: "
       "(a) elevation, (b) slope, (c) northness, and (d) eastness. Values are the final within-cell predictors used in the modeling checkpoint, "
       "including the original preprocessing. Northness and eastness use diverging scales centered on zero. "
       "Color bars show retained predictor values; source-product conventions are described in Table 1 and Supplementary Section S6. "
       "The black outline is the state boundary; light gray within the state marks areas outside the retained modeling grid. "
       "All panels use NAD83 / Conus Albers (EPSG:5070), the same extent, and a 100-km projected-coordinate scale bar; arrows indicate grid north.",
    7: "Figure S7. Spatial distributions of vegetation and human-related predictors: (a) tree canopy cover, (b) NDVI, "
       "(c) distance to roads, and (d) the population predictor, calculated as the sum of retained population-raster values within each cell. "
       "Maps show the final predictors used for the same 7,229 modeling cells as Figure S6. Color bars show retained predictor values. "
       "Population uses log(1 + value) color spacing to display its skewed distribution; its numeric legend ticks remain on the original scale. "
       "This display transformation does not alter the predictor or model. Population is not divided by cell area. "
       "Boundary, coverage shading, projection, scale bars, and orientation follow Figure S6.",
    8: "Figure S8. Spatial distributions of the climate and drought predictors: (a) temperature, (b) precipitation, "
       "(c) Palmer Drought Severity Index (PDSI), and (d) wind speed. Maps show the final cell-level predictors for the same 7,229 cells as Figure S6. "
       "The study records describe these variables as 2021-2025 summaries. Color bars show retained predictor values, and the PDSI scale is centered on zero. "
       "Source-product conventions are described in Table 1 and Supplementary Section S6. Boundary, coverage shading, projection, scale bars, and orientation follow Figure S6.",
    9: "Figure S9. Spatial distributions of categorical predictors: (a) dominant NLCD land-cover class and (b) dominant LANDFIRE "
       "LF2024 FBFM40 fuel-model class for each retained modeling cell. Classes were reconstructed exactly from the final one-hot encoded predictors "
       "and are displayed using discrete colors. The legends include all 11 land-cover and 10 fuel classes represented in the final modeling matrix, "
       "including nonburnable fuel codes NB1, NB3, and NB8. Each cell carries one dominant category; the maps do not show within-cell cover proportions "
       "or the full set of source-raster categories. Boundary, coverage shading, projection, scale bars, and orientation follow Figure S6.",
}


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def check(condition, message):
    if not bool(condition):
        raise RuntimeError(message)


def normalizer(spec):
    lo, hi = spec["limits"]
    if spec.get("log1p"):
        return FuncNorm((np.log1p, np.expm1), vmin=lo, vmax=hi, clip=False)
    if "center" in spec:
        return TwoSlopeNorm(vcenter=spec["center"], vmin=lo, vmax=hi)
    return Normalize(vmin=lo, vmax=hi, clip=False)


def finish_map(ax, boundary, extent):
    x0, y0, x1, y1 = boundary.total_bounds
    boundary.boundary.plot(ax=ax, color=INK, linewidth=.48, zorder=3)
    ax.set_xlim(extent[:2])
    ax.set_ylim(extent[2:])
    ax.set_aspect("equal")
    ax.set_axis_off()
    bx, by, height = x0 + 12000, y0 - 34000, 3400
    for i, color in enumerate([INK, "white"]):
        ax.add_patch(Rectangle((bx + i * 50000, by), 50000, height,
                               facecolor=color, edgecolor=INK, linewidth=.45, zorder=5))
    for distance in [0, 50, 100]:
        ax.text(bx + distance * 1000, by + 6400, str(distance), fontsize=6.1,
                ha="center", va="bottom", color=INK)
    ax.text(bx + 112000, by + 1600, "km", fontsize=6.1, va="center", color=INK)
    ax.text(.94, .95, "Grid N", transform=ax.transAxes, ha="center", va="center", fontsize=6.2)
    ax.annotate("", xy=(.94, .925), xytext=(.94, .84), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", lw=.65, color=INK), zorder=5)


def setup_figure(title, category=False):
    fig = plt.figure(figsize=(7.5, 7.8))
    fig.text(.5, .981, title, fontsize=13, fontweight="semibold", ha="center", va="top")
    fig.text(.5, .935, "Missouri  |  5-km modeling cells", fontsize=8.3, color=MUTED, ha="center")
    fig.text(.5, .019, "NAD83 / Conus Albers (EPSG:5070)  ·  Gray: outside retained grid", fontsize=7, color=MUTED, ha="center")
    if not category:
        fig.text(.5, .044, "Color bars show retained predictor values", fontsize=7.5, color=MUTED, ha="center")
    return fig


def continuous_figure(number, frame, boundary, extent):
    title, names = FIGURES[number]
    fig = setup_figure(title)
    for i, name in enumerate(names):
        col, row = i % 2, i // 2
        left, bottom = .045 + col * .495, .57 - row * .425
        ax = fig.add_axes([left, bottom, .415, .31])
        spec = SPECS[name]
        boundary.plot(ax=ax, facecolor=OUTSIDE, edgecolor="none", zorder=0)
        frame.plot(ax=ax, column=name, cmap=spec["cmap"], norm=normalizer(spec),
                   edgecolor="none", linewidth=0, antialiased=False, zorder=1)
        finish_map(ax, boundary, extent)
        ax.set_title(f"({chr(97 + i)})  {spec['label']}", fontsize=10, fontweight="semibold", loc="left", pad=5)
        cbax = fig.add_axes([left + .035, bottom - .031, .345, .012])
        scalar = ScalarMappable(norm=normalizer(spec), cmap=spec["cmap"])
        colorbar = fig.colorbar(scalar, cax=cbax, orientation="horizontal", ticks=spec["ticks"])
        cbax.tick_params(labelsize=7, length=2, width=.4, pad=2)
        colorbar.outline.set_linewidth(.4)
        if name == "population":
            cbax.set_xticklabels(["0", "10", "100", "1,000", "10,000", "40,000"])
            cbax.get_xticklabels()[-1].set_ha("left")
    return fig


def categorical_figure(frame, boundary, extent):
    fig = setup_figure(FIGURES[9][0], category=True)
    for i, (name, title, legend, legend_title) in enumerate([
        ("landcover", "Dominant land cover", NLCD, "NLCD code · class"),
        ("fbfm40", "Dominant fuel model", FUEL, "LANDFIRE code / model · class"),
    ]):
        left = .045 + i * .495
        ax = fig.add_axes([left, .49, .415, .40])
        boundary.plot(ax=ax, facecolor=OUTSIDE, edgecolor="none", zorder=0)
        frame.plot(ax=ax, color=frame[name].map({key: value[1] for key, value in legend.items()}),
                   edgecolor="none", linewidth=0, antialiased=False, zorder=1)
        finish_map(ax, boundary, extent)
        ax.set_title(f"({chr(97 + i)})  {title}", fontsize=10, fontweight="semibold", loc="left", pad=6)
        legend_ax = fig.add_axes([left + .012, .085, .415, .37])
        legend_ax.set_axis_off()
        handles = [Patch(facecolor=color, edgecolor="#76808a", linewidth=.25,
                         label=textwrap.fill(f"{code}  {label}", width=43, subsequent_indent="      "))
                   for code, (label, color) in legend.items()]
        legend_ax.legend(handles=handles, loc="upper left", frameon=False, borderaxespad=0,
                         fontsize=7.5, title=legend_title, title_fontsize=8.1,
                         labelspacing=.65, handlelength=1.2, handletextpad=.6)
    fig.text(.5, .049, "One dominant category per cell; all modeled categories shown", fontsize=7.4, color=MUTED, ha="center")
    return fig


def check_text_layout(fig):
    """Check headings, colorbar tick labels and footnotes for overlap/clipping."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    artists = list(fig.texts)
    legends = []
    for ax in fig.axes:
        artists.extend([ax.title, ax._left_title, ax._right_title])
        if ax.axison:
            artists.extend(ax.get_xticklabels())
        if ax.get_legend() is not None:
            legends.append(ax.get_legend())
    boxes = [(artist.get_text(), artist.get_window_extent(renderer)) for artist in artists
             if artist.get_visible() and artist.get_text()]
    for i, (label, bounds) in enumerate(boxes):
        check(bounds.x0 >= 0 and bounds.y0 >= 0 and bounds.x1 <= fig.bbox.width and bounds.y1 <= fig.bbox.height,
              f"Text outside figure: {label}")
        for other_label, other_bounds in boxes[i + 1:]:
            check(not bounds.overlaps(other_bounds), f"Overlapping text: {label!r}, {other_label!r}")
    for legend in legends:
        bounds = legend.get_window_extent(renderer)
        check(bounds.x0 >= 0 and bounds.y0 >= 0 and bounds.x1 <= fig.bbox.width and bounds.y1 <= fig.bbox.height,
              "Categorical legend extends outside figure")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.project_root or next((path for path in Path(__file__).resolve().parents
                                     if (path / "data/missouri_wildfire_model_encoded.csv").exists()), None)
    if root is None:
        parser.error("Supply --project-root /path/to/analysis")
    root = root.resolve()
    out = (args.output or root / "revision/predictors").resolve()
    out.mkdir(parents=True, exist_ok=True)
    paths = [root / "data/missouri_wildfire_model_encoded.csv",
             root / "data/Missouri_Wildfire_Susceptibility_5km.gpkg",
             root / "scripts/project.py", root / "revision/land_cover/missouri_boundary.gpkg"]
    hashes = {str(path.relative_to(root)): sha256(path) for path in paths}
    # Independently check the project's original whitelist, excluding saved predictions.
    tree = ast.parse((root / "scripts/project.py").read_text())
    original_features = next(ast.literal_eval(node.value) for node in tree.body
                             if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "FEATURES" for t in node.targets))
    check(FEATURES == original_features, "Feature list differs from the original model")
    model = pd.read_csv(paths[0], float_precision="round_trip").set_index("grid_id")
    grid = gpd.read_file(paths[1], layer="wildfire_susceptibility")[["grid_id", "geometry"]].set_index("grid_id")
    check(len(model) == len(grid) == 7229 and model.index.is_unique and grid.index.is_unique, "Unexpected grid IDs/count")
    check(set(model.index) == set(grid.index), "Input grid IDs differ")
    check(grid.crs.to_epsg() == 5070 and grid.geometry.is_valid.all(), "Invalid saved geometry/CRS")
    check(np.isfinite(model[FEATURES].to_numpy()).all(), "Nonfinite predictor")
    values = model[CONTINUOUS].copy()
    feature_coverage = []
    for name in CONTINUOUS:
        number = next(number for number, (_, names) in FIGURES.items() if name in names)
        feature_coverage.append(dict(model_feature=name, mapped_variable=name, figure=f"S{number}", representation="continuous cell value"))
        lo, hi = SPECS[name]["limits"]
        check(values[name].min() >= lo and values[name].max() <= hi, f"Color scale clips {name}")
    for name, columns, prefix, legend in [("landcover", LC_FEATURES, "lc_", NLCD), ("fbfm40", FUEL_FEATURES, "fuel_", FUEL)]:
        matrix = model[columns]
        check(matrix.isin([0, 1]).all().all() and matrix.sum(axis=1).eq(1).all(), f"Invalid one-hot encoding: {name}")
        decoded = matrix.idxmax(axis=1).str.removeprefix(prefix).astype(int)
        check(set(decoded.unique()) == set(legend), f"Legend categories differ: {name}")
        values[name] = decoded
        for column in columns:
            check(np.array_equal(decoded.eq(int(column.removeprefix(prefix))).astype(int), matrix[column]), f"Decode round trip failed: {column}")
            feature_coverage.append(dict(model_feature=column, mapped_variable=name, figure="S9", representation="decoded dominant category"))
    check(len(feature_coverage) == 33, "Incomplete feature coverage")
    values.to_csv(out / "predictor_map_values.csv", float_format="%.17g")
    pd.DataFrame(feature_coverage).to_csv(out / "feature_map_coverage.csv", index=False)
    frame = grid.join(values, validate="one_to_one")
    boundary = gpd.read_file(root / "revision/land_cover/missouri_boundary.gpkg").to_crs(grid.crs)[["geometry"]]
    check(boundary.geometry.is_valid.all(), "Invalid state boundary")
    x0, y0, x1, y1 = boundary.total_bounds
    extent = (x0 - 35000, x1 + 35000, y0 - 48000, y1 + 24000)
    stats = values[CONTINUOUS].describe().T.reset_index(names="predictor")
    stats.to_csv(out / "continuous_predictor_statistics.csv", index=False)
    category_rows = []
    for name, legend in [("landcover", NLCD), ("fbfm40", FUEL)]:
        for code, (label, color) in legend.items():
            count = int(values[name].eq(code).sum())
            category_rows.append(dict(predictor=name, code=code, label=label, color=color,
                                      modeling_cells=count, percent_modeling_cells=count / len(values) * 100))
    pd.DataFrame(category_rows).to_csv(out / "categorical_predictor_legends.csv", index=False)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
                         "axes.labelcolor": INK, "axes.edgecolor": MUTED, "xtick.color": MUTED,
                         "ytick.color": MUTED, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "savefig.facecolor": "white", "figure.facecolor": "white"})
    output_figures, image_checks = [], []
    with PdfPages(out / "Predictor_Maps_S6-S9.pdf", metadata={"Title": "Missouri wildfire susceptibility: all predictor maps", "Author": "Mehdi Javid; Reda Amer"}) as combined:
        for number in FIGURES:
            fig = categorical_figure(frame, boundary, extent) if number == 9 else continuous_figure(number, frame, boundary, extent)
            check_text_layout(fig)
            stem = f"Figure_S{number}_" + {6: "topographic_predictors", 7: "vegetation_human_predictors", 8: "climate_drought_predictors", 9: "categorical_predictors"}[number]
            filename = stem + ".png"
            fig.savefig(out / filename, dpi=600, facecolor="white")
            fig.savefig(out / (stem + ".pdf"), metadata={"Title": f"Figure S{number}. {FIGURES[number][0]}", "Author": "Mehdi Javid; Reda Amer"})
            combined.savefig(fig)
            with Image.open(out / filename) as image:
                check(image.width >= 1100 and min(image.info.get("dpi", (0, 0))) >= 300, "Insufficient image dimensions/DPI")
                image_checks.append(dict(filename=filename, width=image.width, height=image.height, dpi=list(image.info["dpi"])))
            output_figures.append((number, filename))
            plt.close(fig)
            print(f"Prepared Figure S{number}", flush=True)


if __name__ == "__main__":
    main()
