"""Redraw manuscript Figures 3 and 6 from the archived test-fold results."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
METRICS = ROOT / "revision/discrimination/all_fold_metrics.csv"
QUINTILES = ROOT / "revision/class_uncertainty/quintiles_by_fold.csv"
CLASSES = ["Very Low", "Low", "Moderate", "High", "Very High"]
TRACKS = {
    "rf_random": "RF · Random",
    "rf_grouped": "RF · Spatial",
    "rf_tuned": "RF · Tuned spatial",
    "xgb_tuned": "XGBoost · Tuned spatial",
    "rf_nested": "RF · Nested spatial",
    "xgb_nested": "XGBoost · Nested spatial",
}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#506070", "text.color": "#243544",
    "axes.labelcolor": "#243544", "xtick.color": "#324758", "ytick.color": "#324758",
})


def discrimination():
    folds = pd.read_csv(METRICS)
    assert set(folds.track) == set(TRACKS)
    assert not folds.duplicated(["track", "fold"]).any()
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 4.225), sharey=True)
    fig.subplots_adjust(left=.255, right=.98, bottom=.17, top=.89, wspace=.19)
    for ax, (metric, title) in zip(axes, [
        ("roc_auc", "(a)  ROC-AUC"), ("pr_auc_trapezoidal", "(b)  PR-AUC")
    ]):
        ax.set_title(title, fontsize=12, loc="left", fontweight="bold", pad=8)
        ax.axhspan(3.5, 5.5, color="#eaf1f5", zorder=0)
        ax.grid(axis="x", color="#d3dde2", linewidth=.65)
        for row, (track, label) in enumerate(TRACKS.items()):
            data = folds.loc[folds.track == track].sort_values("fold")
            assert data.fold.tolist() == [1, 2, 3, 4, 5]
            values = data[metric].to_numpy()
            mean, sd = values.mean(), values.std(ddof=1)
            color = "#1d6386" if track.startswith("rf") else "#a44521"
            ax.scatter(values, row + np.linspace(-.18, .18, 5), s=23,
                       facecolor="white", edgecolor=color, linewidth=.95, zorder=3)
            ax.errorbar(mean, row, xerr=sd, fmt="D", color=color, markersize=4.6,
                        elinewidth=1.25, capsize=2.9, zorder=4)
        ax.set_xlim(.40, .83)
        ax.set_xticks([.4, .5, .6, .7, .8])
        ax.set_ylim(5.52, -.55)
        ax.set_yticks(range(len(TRACKS)), list(TRACKS.values()))
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", labelsize=9)
    legend = [Line2D([], [], marker="o", linestyle="", color="#344655",
                     markerfacecolor="white", markersize=5, label="One test fold"),
              Line2D([], [], marker="D", color="#344655", markersize=4.5,
                     label="Mean ± 1 SD")]
    fig.legend(handles=legend, loc="lower center", ncols=2, frameon=False,
               fontsize=9, bbox_to_anchor=(.61, .004))
    fig.savefig(HERE / "Figure_03.png", dpi=400)
    plt.close(fig)


def class_rates():
    counts = pd.read_csv(QUINTILES)
    assert len(counts) == 25 and not counts.duplicated(["outer_fold", "quintile"]).any()
    pooled = counts.groupby("quintile")[["cells", "positive", "records"]].sum().loc[CLASSES]
    table = pd.read_csv(ROOT / "results/table4_nested_oof_susceptibility_validation.csv")
    table = table.set_index("nested_oof_class").loc[CLASSES]
    np.testing.assert_array_equal(pooled, table[["Cells", "Fire_Positive_Cells", "Total_Fires"]])
    assert pooled.cells.sum() == 7229 and pooled.positive.sum() == 2988
    assert (counts.cells > 0).all()
    rates = (100 * counts.positive / counts.cells).to_numpy()
    np.testing.assert_allclose(rates, counts.positive_pct)
    fig, ax = plt.subplots(figsize=(6.9, 3.94))
    fig.subplots_adjust(left=.13, bottom=.23, right=.97, top=.96)
    colors = ["#0072b2", "#bd4b00", "#007656", "#90679a", "#48515a"]
    markers = ["o", "s", "^", "D", "v"]
    for fold, (color, marker) in enumerate(zip(colors, markers), start=1):
        row = counts.loc[counts.outer_fold == fold].set_index("quintile").loc[CLASSES]
        ax.plot(CLASSES, row.positive_pct, lw=1.55, color=color, marker=marker,
                markersize=5, label=f"Fold {fold}")
    ax.set_ylim(0, 73)
    ax.set_yticks(range(0, 71, 10))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.set_ylabel("Cells with a wildfire report")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d3dde2", linewidth=.7)
    ax.tick_params(axis="x", length=0, pad=7)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, -.32), ncols=5, frameon=False,
              handlelength=1.7, columnspacing=1.2, fontsize=9)
    fig.savefig(HERE / "Figure_06.png", dpi=400)
    plt.close(fig)


if __name__ == "__main__":
    discrimination()
    class_rates()
