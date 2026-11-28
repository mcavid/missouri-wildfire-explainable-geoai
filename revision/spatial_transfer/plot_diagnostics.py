"""Plot measured train–test distances and distance-banded Moran's I."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def main():
    distances = pd.read_csv(HERE / "cell_distances.csv")
    correlations = pd.read_csv(HERE / "moran_distance_bands.csv")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#68737a", "pdf.fonttype": 42})
    fig, (left, right) = plt.subplots(1, 2, figsize=(8, 3.45), layout="constrained")
    for design, label, color, style in [
        ("rf_random", "Random baseline", "#586674", ":"),
        ("rf_grouped_baseline", "Blocked baseline", "#bd580c", "--"),
        ("nested_spatial", "Nested spatial folds", "#146582", "-"),
    ]:
        d = distances.loc[distances.design == design, "nearest_train_centroid_km"]
        x, count = np.unique(d.to_numpy(), return_counts=True)
        fraction = count.cumsum() / count.sum()
        left.step(np.r_[0, x, 60], np.r_[0, fraction, 1], where="post", color=color,
                  linestyle=style, linewidth=1.7, label=label)
    left.axvline(50, color="#8f969a", linewidth=.8, zorder=0)
    left.text(49, .55, "50-km block width", rotation=90, ha="right", va="center",
              fontsize=7, color="#586168")
    left.set(xlim=(0, 60), ylim=(0, 1.04), xlabel="Distance to nearest training centroid (km)",
             ylabel="Cumulative share of test cells")
    left.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    left.set_title("(a)  Train–test separation", loc="left", fontsize=10, fontweight="bold")
    left.legend(loc="lower left", bbox_to_anchor=(.24, .03), frameon=False, fontsize=7.5)

    for field, label, color, marker, line in [
        ("recorded_presence", "Recorded-fire label", "#11647e", "o", "-"),
        ("rf_oof_residual", "RF residual", "#bd580c", "s", "--"),
        ("xgb_oof_residual", "XGBoost residual", "#70578a", "^", ":"),
    ]:
        sequence = correlations[correlations.field == field]
        x = (sequence.lower_km_exclusive + sequence.upper_km_inclusive) / 2
        right.plot(x, sequence.moran_i, color=color, marker=marker, linestyle=line,
                   linewidth=1.5, markersize=4.5, markerfacecolor="white", label=label)
    right.axhline(0, color="#677076", linewidth=.8)
    right.set(xlim=(0, 100), ylim=(-.055, .45), xlabel="Distance between cell centroids (km)",
              ylabel="Moran’s I")
    right.set_title("(b)  Spatial autocorrelation", loc="left", fontsize=10, fontweight="bold")
    right.legend(loc="upper right", frameon=False, fontsize=7.5)
    for ax in (left, right):
        ax.grid(axis="y", color="#e1e5e7", linewidth=.6)
        ax.set_axisbelow(True)
    fig.savefig(HERE / "Spatial_Separation_and_Autocorrelation.pdf")
    fig.savefig(HERE / "Spatial_Separation_and_Autocorrelation.png", dpi=360)
    plt.close(fig)


if __name__ == "__main__":
    main()
