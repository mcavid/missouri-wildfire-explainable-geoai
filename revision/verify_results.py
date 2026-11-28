"""Check the revision tables against saved outputs without refitting models."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "discrimination"))
from metrics import calculate


def table(path):
    return pd.read_csv(HERE / path, float_precision="round_trip")


def main():
    scores = table("discrimination/figure_input_scores.csv")
    folds = table("discrimination/all_fold_metrics.csv").set_index(["track", "fold"])
    assert len(folds) == 30 and len(scores) == 6 * 7229
    assert not scores.duplicated(["track", "grid_id"]).any()
    for key, group in scores.groupby(["track", "fold"]):
        computed = calculate(group.fire_presence, group.oof_score)
        for metric in ("roc_auc", "pr_auc_trapezoidal", "average_precision"):
            np.testing.assert_allclose(computed[metric], folds.loc[key, metric], atol=1e-12, rtol=0)

    repeats = table("repeated_validation/seed_results.csv")
    gap = repeats.random_cells - repeats.shuffled_blocks
    assert repeats.seed.nunique() == 100 and (gap > 0).all()
    np.testing.assert_allclose(gap, repeats.gap_random_minus_shuffled_blocks, atol=1e-12)
    assert round(gap.mean(), 4) == 0.1010
    counts = table("size_sensitivity/cell_size_labels.csv").set_index("grid_id")
    assert counts.index.is_unique and len(counts) == 7229
    assert counts.sum().to_dict() == dict(any_size=2988, ge1_acre=2447, ge10_acres=1259,
                                         ge10_lower_duplicate_size=1258)
    regional = table("spatial_transfer/regional_validation.csv")
    buffered = regional.loc[regional.design == "region_50km_buffer"]
    assert len(buffered) == 6 and buffered.test_cells.sum() == 7229
    assert (buffered.min_polygon_gap_km >= 50 - 1e-8).all()
    np.testing.assert_array_equal(np.round([buffered.roc_auc.min(), buffered.roc_auc.max()], 3),
                                  [0.518, 0.579])
    area = table("land_cover/nlcd_aggregated_areas.csv")
    assert abs(area.percent_missouri_area.sum() - 100) < 1e-7
    for prefix, n in (("", 8), ("S", 10)):
        for i in range(1, n + 1):
            with Image.open(HERE / "figures" / f"Figure_{prefix}{i}.png") as image:
                image.verify()
    print("Verified fold metrics, partition gaps, size labels, regional tests, land-cover totals and 18 figures.")


if __name__ == "__main__":
    main()
