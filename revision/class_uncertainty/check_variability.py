"""Compare fixed nested out-of-fold predictions across test folds and block resamples."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from review_common import load_nested

CLASSES = ["Very Low", "Low", "Moderate", "High", "Very High"]
CLASS_PAIRS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)]
DRAWS = 5000
SEED = 20261120


def discrimination(labels, scores, weights=None):
    precision, recall, _ = precision_recall_curve(labels, scores, sample_weight=weights)
    return np.array([roc_auc_score(labels, scores, sample_weight=weights), auc(recall, precision)])


def main():
    cells = load_nested()
    assert cells.groupby("block_id").outer_fold.nunique().eq(1).all()
    cells["quintile"] = pd.qcut(cells.rf_score, 5, labels=CLASSES)
    rates = cells.groupby(["outer_fold", "quintile"], observed=True).agg(
        cells=("grid_id", "size"), positive=("fire_presence", "sum"), records=("fire_count", "sum")
    ).reset_index()
    rates["positive_pct"] = 100 * rates.positive / rates.cells
    assert len(rates) == 25
    pooled = rates.groupby("quintile", observed=True)[["cells", "positive", "records"]].sum()
    published = pd.read_csv(ROOT / "results/table4_nested_oof_susceptibility_validation.csv")
    published = published.set_index("nested_oof_class").loc[CLASSES]
    np.testing.assert_array_equal(pooled.to_numpy(), published[["Cells", "Fire_Positive_Cells", "Total_Fires"]].to_numpy())

    rng = np.random.default_rng(SEED)
    fold_rows = []
    sampled_differences = np.zeros((DRAWS, 2))
    sampled_cells = np.zeros((DRAWS, len(CLASSES)), dtype=int)
    sampled_positive = np.zeros_like(sampled_cells)
    for fold, group in cells.groupby("outer_fold", sort=True):
        labels = group.fire_presence.to_numpy()
        rf_scores = group.rf_score.to_numpy()
        xgb_scores = group.xgb_score.to_numpy()
        rf = discrimination(labels, rf_scores)
        xgb = discrimination(labels, xgb_scores)
        block_ids, block_index = np.unique(group.block_id, return_inverse=True)
        n_blocks = len(block_ids)
        fold_rows.append(dict(outer_fold=fold, blocks=n_blocks, test_cells=len(group),
                              rf_roc_auc=rf[0], xgb_roc_auc=xgb[0], roc_difference=rf[0]-xgb[0],
                              rf_pr_auc=rf[1], xgb_pr_auc=xgb[1], pr_difference=rf[1]-xgb[1]))

        # Each row draws n_blocks whole test blocks with replacement inside this fold.
        draws = rng.multinomial(n_blocks, np.full(n_blocks, 1 / n_blocks), size=DRAWS)
        counts = np.zeros((n_blocks, len(CLASSES)), dtype=int)
        positives = np.zeros_like(counts)
        class_index = group.quintile.cat.codes.to_numpy()
        np.add.at(counts, (block_index, class_index), 1)
        np.add.at(positives, (block_index, class_index), labels)
        sampled_cells += draws @ counts
        sampled_positive += draws @ positives
        for i, multiplicities in enumerate(draws):
            weights = multiplicities[block_index]
            sampled_differences[i] += (discrimination(labels, rf_scores, weights)
                                       - discrimination(labels, xgb_scores, weights))

    folds = pd.DataFrame(fold_rows)
    sampled_differences /= len(folds)  # The paper weights the five fold AUCs equally.
    assert np.isfinite(sampled_differences).all() and sampled_cells.min() > 0
    assert len(folds) == 5 and folds.blocks.sum() == 94
    reference = pd.read_csv(ROOT / "revision/discrimination/nested_paired_fold_differences.csv")
    reference = reference.set_index("outer_fold").loc[folds.outer_fold]
    np.testing.assert_allclose(folds[["roc_difference", "pr_difference"]],
                               reference[["RF_minus_XGBoost_roc_auc", "RF_minus_XGBoost_pr_auc_trapezoidal"]],
                               rtol=0, atol=1e-12)

    def summarize(name, units, estimate, by_fold, resampled):
        low, high = np.quantile(resampled, [0.025, 0.975])
        return dict(contrast=name, units=units, observed=estimate,
                    positive_folds=int(np.count_nonzero(by_fold > 0)),
                    fold_min=by_fold.min(), fold_max=by_fold.max(),
                    resampled_p025=low, resampled_p975=high)

    summary = [
        summarize("RF minus XGBoost ROC-AUC", "AUC", folds.roc_difference.mean(),
                  folds.roc_difference, sampled_differences[:, 0]),
        summarize("RF minus XGBoost trapezoidal PR-AUC", "AUC", folds.pr_difference.mean(),
                  folds.pr_difference, sampled_differences[:, 1])
    ]
    sampled_rates = sampled_positive / sampled_cells * 100
    pooled_rates = pooled.positive / pooled.cells * 100
    fold_rates = rates.pivot(index="outer_fold", columns="quintile", values="positive_pct")
    for low, high in CLASS_PAIRS:
        lower, upper = CLASSES[low], CLASSES[high]
        summary.append(summarize(f"{upper} minus {lower}", "percentage points",
                                 pooled_rates[upper] - pooled_rates[lower],
                                 fold_rates[upper] - fold_rates[lower],
                                 sampled_rates[:, high] - sampled_rates[:, low]))
    folds.to_csv(HERE / "paired_model_results.csv", index=False)
    rates.to_csv(HERE / "quintiles_by_fold.csv", index=False)
    pd.DataFrame(summary).to_csv(HERE / "contrast_summary.csv", index=False)


if __name__ == "__main__":
    main()
