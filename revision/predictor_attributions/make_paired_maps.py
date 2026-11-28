"""Rebuild the paired predictor/SHAP maps.

Run with the project's geoai Python environment. The saved Figure 8 SHAP
values and Supplementary Figure S7 predictor values are checked by grid ID.
"""

from copy import copy
import json
from pathlib import Path
import sys
from xml.dom.minidom import parseString
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
REVIEWS = HERE.parent
sys.path.insert(0, str(REVIEWS.parent / "scripts"))
sys.path.insert(0, str(REVIEWS / "predictors"))
from make_predictor_maps import SPECS, OUTSIDE, finish_map, normalizer
from review_common import INK, DATA, OUT, load_boundary, load_grid, read_csv
from review_spatial import SHAP_NAMES, shap_inputs

PREDICTOR_MAPS = REVIEWS / "predictors"
GEOGRAPHY = REVIEWS / "ecoregions"
STEM = "Figure_8_Predictors_and_SHAP"


def load_pairs():
    values = read_csv(HERE / "paired_map_values.csv").set_index("grid_id")
    grid = load_grid().set_index("grid_id")
    if len(values) != 7229 or not values.index.sort_values().equals(grid.index.sort_values()):
        raise ValueError("The paired values must cover the full modeling grid.")
    return grid[["geometry"]].join(values, validate="one_to_one")


def draw_figure(grid):
    boundary = load_boundary()
    extent = [-16058.175112883382, 643228.8222601159, 1405098.776028826, 1987771.780584361]
    scale = [-0.13, 0.13]
    shap_norm = Normalize(*scale, clip=False)
    shap_cmap = "RdBu_r"
    fig = plt.figure(figsize=(6.8, 7.7))
    for x, title in [(.045, "Predictor value"), (.526, "Signed SHAP contribution")]:
        fig.text(x, .985, title, va="top", fontsize=13.2, fontweight="semibold", color=INK)
    rows = [("population", "Population sum", "Population"), ("ndvi", "Mean NDVI", "NDVI"),
            ("canopy", "Mean canopy cover", "Tree canopy cover")]
    for row, (name, input_label, shap_label) in enumerate(rows):
        top = .912 - .305 * row
        spec = SPECS[name]
        raw_norm = normalizer(spec)
        panels = [(.028, name, input_label, spec["cmap"], raw_norm),
                  (.509, f"shap_{name}", shap_label, shap_cmap, shap_norm)]
        for col, (left, field, label, cmap, norm) in enumerate(panels):
            if grid[field].min() < norm.vmin or grid[field].max() > norm.vmax:
                raise ValueError(f"Color limits exclude values of {field}.")
            ax = fig.add_axes([left, top - .275, .376, .275])
            boundary.plot(ax=ax, color=OUTSIDE, edgecolor="none")
            grid.plot(ax=ax, column=field, cmap=cmap, norm=norm, edgecolor="none",
                      linewidth=0, antialiased=False, rasterized=False)
            if row == col == 0:
                finish_map(ax, boundary, extent)
            else:
                boundary.boundary.plot(ax=ax, color=INK, linewidth=.48)
                ax.set(xlim=extent[:2], ylim=extent[2:], aspect="equal")
                ax.set_axis_off()
            letter = "abcdef"[2 * row + col]
            fig.text(left + .017, top + .001, f"({letter})  {label}", fontsize=10,
                     fontweight="semibold", va="bottom", color=INK)
        raw_bar = fig.colorbar(ScalarMappable(norm=raw_norm, cmap=spec["cmap"]),
                               cax=fig.add_axes([.408, top - .226, .011, .18]))
        raw_bar.set_ticks(spec["ticks"], labels=[f"{tick:,g}" for tick in spec["ticks"]])
        style_bar(raw_bar)
    common = fig.colorbar(ScalarMappable(norm=shap_norm, cmap=shap_cmap),
                          cax=fig.add_axes([.883, .33, .014, .35]))
    ticks = [shap_norm.vmin, -.05, 0, .05, shap_norm.vmax]
    common.set_ticks(ticks, labels=[f"{tick:+.2f}".replace("-", "−") if tick else "0" for tick in ticks])
    common.set_label("SHAP contribution on the class-1 probability scale", fontsize=9.2, labelpad=4)
    style_bar(common)
    fig.savefig(HERE / f"{STEM}.pdf", metadata={"Title": "Missouri model inputs and signed SHAP contributions",
                                                "CreationDate": None})
    fig.savefig(HERE / f"{STEM}.png", dpi=600)
    plt.close(fig)


def style_bar(colorbar):
    colorbar.minorticks_off()
    colorbar.outline.set_linewidth(.5)
    colorbar.ax.tick_params(labelsize=7.9, length=2.5, width=.6, pad=2.5)
    colorbar.solids.set_rasterized(False)



if __name__ == "__main__":
    draw_figure(load_pairs())
