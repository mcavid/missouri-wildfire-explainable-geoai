"""Rebuild the Figure 7 false-negative funnel from saved nested RF predictions.

Run with the project's geoai Python environment. All outputs go beside this
script. The inference conditions on the observed block denominators and, for
the Monte Carlo tests, the observed number of missed positive cells.
"""

from io import BytesIO
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import binom

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from review_common import DATA, INK, MUTED, OUT, load_nested, read_csv
from review_diagnostics import SUPPORT_MINIMUM, block_errors

LEVELS = {"95": .95, "99_8": .998}
SIMULATIONS = 99_999
SEED = 20261122
DPI = 600


def load_block_counts():
    cells = load_nested()
    if not cells.fire_presence.eq(cells.fire_count.gt(0)).all():
        raise ValueError("Recorded-fire labels differ from the original incident counts.")
    if cells.groupby("block_id").outer_fold.nunique().ne(1).any():
        raise ValueError("A test block occurs in more than one outer fold.")
    columns = ["block_id", "outer_fold", "cells", "recorded_fire_cells", "rf_false_negative"]
    blocks = block_errors(cells)[columns].copy()
    blocks["rf_true_positive"] = blocks.recorded_fire_cells - blocks.rf_false_negative
    return blocks


def add_funnel_limits(blocks, pooled_rate):
    n = blocks.recorded_fire_cells
    positive_n = n.where(n > 0)
    blocks["rf_false_negative_rate"] = blocks.rf_false_negative / positive_n
    for name, level in LEVELS.items():
        low, high = binom.interval(level, n, pooled_rate)
        blocks[f"lower_{name}"] = low / positive_n
        blocks[f"upper_{name}"] = high / positive_n
        # Compare integer counts so an observation exactly on a limit is inside.
        blocks[f"position_{name}"] = np.select(
            [n.eq(0), blocks.rf_false_negative < low, blocks.rf_false_negative > high],
            ["undefined", "below", "above"], default="within",
        )


def conditional_test(strata, name, seed):
    """Condition on total misses statewide, or separately within each outer fold."""
    observed = 0.0
    simulated = np.zeros(SIMULATIONS)
    rng = np.random.default_rng(seed)
    for group in strata:
        n = group.recorded_fire_cells.to_numpy(int)
        misses = group.rf_false_negative.to_numpy(int)
        total_missed = int(misses.sum())
        p = total_missed / n.sum()
        expected = n * p
        variance = n * p * (1 - p)
        observed += np.sum((misses - expected) ** 2 / variance)
        # Each draw assigns the observed number of misses uniformly to the positive
        # cells, counting how many fall in each block with its actual capacity n.
        for start in range(0, SIMULATIONS, 2000):
            stop = min(start + 2000, SIMULATIONS)
            draw = rng.multivariate_hypergeometric(n, total_missed, size=stop - start, method="marginals")
            simulated[start:stop] += np.sum((draw - expected) ** 2 / variance, axis=1)
    exceedances = int(np.count_nonzero(simulated >= observed - 1e-10))
    n_blocks = sum(len(group) for group in strata)
    return {
        "reference": name, "blocks": n_blocks, "strata": len(strata), "pearson_x2": observed,
        "nominal_df": n_blocks - len(strata), "simulated_95th_percentile": np.quantile(simulated, .95),
        "simulations": SIMULATIONS, "at_least_observed": exceedances,
        "p_mc": (exceedances + 1) / (SIMULATIONS + 1), "seed": seed,
    }


def draw_figure(eligible, pooled_rate):
    maps_path = ROOT / "figures/paper/Figure_07.png"
    fig = plt.figure(figsize=(7.2, 3.45))
    ax = fig.add_axes([.11, .18, .85, .58])
    fig.text(.073, .962, "(c)  Block false-negative rates and binomial limits", va="top",
             color=INK, fontsize=10, fontweight="semibold")
    x = np.arange(1, eligible.recorded_fire_cells.max() + 1)
    outer_color, inner_color = "#edf1f4", "#ccdfe9"
    for level, face, edge, linestyle in [(.998, outer_color, "#8595a0", "--"),
                                         (.95, inner_color, "#627e8f", "-")]:
        low, high = binom.interval(level, x, pooled_rate) / x
        ax.fill_between(x, low, high, color=face, linewidth=0, zorder=1)
        for limit in (low, high):
            ax.plot(x, limit, color=edge, linewidth=.7, linestyle=linestyle, zorder=2)
    line = ax.hlines(pooled_rate, x[0], x[-1], colors="#9a4519", linestyles="--", linewidth=1.5,
                     label=f"Pooled rate ({pooled_rate:.1%})", zorder=3)
    # All plotted coordinates remain exact. Marker area reflects coincident blocks.
    positions = eligible.value_counts(["recorded_fire_cells", "rf_false_negative"]).rename("blocks").reset_index()
    for sparse in [False, True]:
        pts = positions[positions.recorded_fire_cells.lt(SUPPORT_MINIMUM) == sparse]
        ax.scatter(pts.recorded_fire_cells, pts.rf_false_negative / pts.recorded_fire_cells,
                   s=18 * pts.blocks, facecolor="white" if sparse else INK, edgecolor=INK,
                   linewidth=.85 if sparse else .45, zorder=4)
    ax.set(xlim=(0, x[-1] + 2), ylim=(-.045, 1.055),
           xlabel="5-km cells with at least one reported wildfire per block",
           ylabel="False-negative rate")
    ax.set_xticks(np.arange(0, x[-1] + 1, 10))
    ax.set_yticks(np.linspace(0, 1, 5))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dadfe2", linewidth=.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    handles = [Line2D([], [], color=INK, marker="o", markersize=4.5, linestyle="none", label="≥10 cells"),
               Line2D([], [], color=INK, marker="o", markerfacecolor="white", markersize=4.5,
                      linestyle="none", label="1–9 cells"),
               line, Patch(facecolor=inner_color, edgecolor="#627e8f", label="95% limits"),
               Patch(facecolor=outer_color, edgecolor="#8595a0", linestyle="--", label="99.8% limits")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.515, .877), ncol=5,
               handlelength=1.65, columnspacing=1.25, fontsize=7.8, frameon=False)
    fig.savefig(HERE / "Figure_7c_False_Negative_Funnel.pdf",
                metadata={"Title": "Block false-negative rates and binomial limits", "CreationDate": None})
    with BytesIO() as buffer, Image.open(maps_path) as maps:
        fig.savefig(buffer, format="png", dpi=DPI)
        buffer.seek(0)
        with Image.open(buffer) as funnel:
            if maps.width != funnel.width or not np.allclose(maps.info["dpi"], DPI, atol=.05):
                raise ValueError("The original Figure 7 maps and the new panel must share a width and resolution.")
            combined = Image.new("RGB", (maps.width, maps.height + funnel.height), "white")
            combined.paste(maps.convert("RGB"), (0, 0))
            combined.paste(funnel.convert("RGB"), (0, maps.height))
            combined.save(HERE / "Figure_7_Spatial_Errors_and_Funnel.png", dpi=(DPI, DPI))
    plt.close(fig)


def main():
    blocks = load_block_counts()
    pooled_rate = blocks.rf_false_negative.sum() / blocks.recorded_fire_cells.sum()
    add_funnel_limits(blocks, pooled_rate)
    eligible = blocks.loc[blocks.recorded_fire_cells > 0]
    tests = [conditional_test([eligible], "common_statewide_rate", SEED),
             conditional_test([group for _, group in eligible.groupby("outer_fold")], "rates_within_outer_folds", SEED + 1)]
    blocks.to_csv(HERE / "block_false_negative_rates.csv", index=False)
    pd.DataFrame(tests).to_csv(HERE / "heterogeneity_tests.csv", index=False)
    draw_figure(eligible, pooled_rate)


if __name__ == "__main__":
    main()
