"""Rebuild manuscript Figure 5 with the project's geoai Python."""

import json
from pathlib import Path
import sys
from xml.dom.minidom import parseString
from zipfile import ZIP_DEFLATED, ZipFile

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from PIL import Image
import shapely
from shapely.ops import polylabel
from shapely.plotting import patch_from_polygon

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_publication_figures import CLASS_COLORS, CLASS_ORDER
from review_common import INK, OUT, finish_map, load_boundary, load_grid, read_csv, sha256

GEOGRAPHY = HERE
SOURCE = GEOGRAPHY / "sources"
STEM = "Figure_5_Ecoregions"
BORDER = "#254755"
BOUNDARY_EFFECT = [pe.Stroke(linewidth=1.45, foreground="white"), pe.Normal()]


def inputs():
    grid = load_grid().set_index("grid_id").sort_index()
    regional_cells = read_csv(GEOGRAPHY / "cell_geographical_context.csv").set_index("grid_id").sort_index()
    if not grid.susceptibility_class.equals(regional_cells.susceptibility_class):
        raise ValueError("The saved map and the Section 3.4 cell assignments differ.")
    np.testing.assert_allclose(grid.rf_susc, regional_cells.rf_susc, rtol=0, atol=1e-14)

    record = json.loads((SOURCE / "source_provenance.json").read_text())
    layer = next(item for item in record["files"] if item["file"] == "mo_eco_l3.zip")
    path = SOURCE / layer["file"]
    if sha256(path) != layer["sha256"]:
        raise ValueError("The EPA file differs from the layer used for Section 3.4.")
    regions = gpd.read_file(path).to_crs(grid.crs)
    regions["code"] = regions.US_L3CODE.astype(int)
    regions = regions.set_index("code").sort_index()
    reported = regional_cells.groupby("ecoregion_code").ecoregion_name.unique()
    if not regions.index.is_unique or set(regions.index) != set(reported.index) or any(
        list(reported.loc[code]) != [name] for code, name in regions.US_L3NAME.items()
    ):
        raise ValueError("The EPA map key and Section 3.4 ecoregion names differ.")
    return grid, load_boundary(), regions


def draw_map(grid, state, regions):
    fig = plt.figure(figsize=(7.2, 7.35))
    ax = fig.add_axes([.105, .275, .87, .71])
    for label, color in zip(CLASS_ORDER, CLASS_COLORS):
        cells = grid.loc[grid.susceptibility_class == label]
        cells.plot(ax=ax, color=color, edgecolor="none", linewidth=0, antialiased=False)

    # The EPA and study state perimeters differ slightly. Draw only shared EPA
    # edges, once, and use the original Figure 5 perimeter as the display clip.
    polygons = shapely.set_precision(regions.geometry.to_numpy(), .1)
    edges = shapely.union_all(shapely.boundary(polygons))
    exterior = shapely.boundary(shapely.union_all(polygons))
    interior = shapely.line_merge(shapely.difference(edges, exterior))
    if interior.is_empty or not interior.is_valid:
        raise ValueError("Could not derive the internal ecoregion boundaries.")
    gpd.GeoSeries([interior], crs=grid.crs).plot(ax=ax, color=BORDER, linewidth=.65, zorder=3)
    linework = ax.collections[-1]
    linework.set_path_effects(BOUNDARY_EFFECT)
    linework.set_clip_path(patch_from_polygon(state.geometry.union_all()).get_path(), ax.transData)
    state.boundary.plot(ax=ax, color=INK, linewidth=.7, zorder=4)
    finish_map(ax, state)

    label_style = dict(ha="center", va="center", fontsize=10, fontweight="bold",
                       color=BORDER, zorder=8,
                       path_effects=[pe.withStroke(linewidth=2.7, foreground="white")])
    for code, geometry in regions.geometry.items():
        parts = sorted(shapely.get_parts(geometry), key=lambda part: -part.area)
        # Central Irregular Plains has two large, disconnected Missouri portions.
        pieces = [part for part in parts if part.area > .15 * geometry.area] if code == 40 else parts[:1]
        for part in pieces:
            point = polylabel(part, tolerance=400)
            if code == 74:  # A leader keeps the narrow Loess Plains strip visible.
                ax.annotate(str(code), xy=(point.x, point.y), xytext=(496000, 1488000),
                            arrowprops=dict(arrowstyle="-", color=BORDER, lw=.8,
                                            shrinkA=1.5, shrinkB=0, path_effects=BOUNDARY_EFFECT),
                            **label_style)
                ax.plot(point.x, point.y, "o", ms=3.4, mfc=BORDER, mec="white", mew=.65, zorder=7)
            else:
                ax.text(point.x, point.y, str(code), **label_style)

    fig.legend(handles=[Patch(facecolor=c, edgecolor="#666666", linewidth=.4, label=label)
                        for label, c in zip(CLASS_ORDER, CLASS_COLORS)],
               loc="center", bbox_to_anchor=(.54, .183), ncol=5, frameon=False,
               title="Relative susceptibility", title_fontsize=10, fontsize=9,
               columnspacing=1.25, handlelength=1.2, handletextpad=.45)
    line = Line2D([.337, .383], [.126, .126], color=BORDER, linewidth=.8,
                  transform=fig.transFigure)
    fig.add_artist(line)
    fig.text(.397, .126, "EPA Level III ecoregions", va="center", fontsize=10)
    for i, (code, name) in enumerate(regions.US_L3NAME.items()):
        x = .116 if i < 3 else .524
        y = .094 - .031 * (i % 3)
        fig.text(x, y, str(code), fontsize=9, weight="bold", va="center", color=BORDER)
        fig.text(x + .044, y, name, fontsize=9, va="center")
    fig.savefig(HERE / f"{STEM}.pdf", metadata={"Title": "Figure 5. Missouri wildfire susceptibility by EPA ecoregion"})
    fig.savefig(HERE / f"{STEM}.png", dpi=600)
    plt.close(fig)



if __name__ == "__main__":
    draw_map(*inputs())
