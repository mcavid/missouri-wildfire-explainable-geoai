"""Verify held-out metrics and compare RF predictor sets on paired test blocks."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score

HERE = Path(__file__).resolve().parent
DRAWS = 5000
SEED = 20261121
PAIRS = [("full", "access"), ("full", "biophysical"), ("full", "landscape_without_access"),
         ("biophysical", "access")]


def resampled_roc(y, score, block, draws):
    """Count correctly ordered positive/negative pairs by block. Ties earn half a pair."""
    n = draws.shape[1]
    positive = y == 1
    pos_block = block[positive]
    concordance = np.zeros((n, n))
    for j in range(n):
        negatives = np.sort(score[(~positive) & (block == j)])
        below = np.searchsorted(negatives, score[positive], side="left")
        below_or_tied = np.searchsorted(negatives, score[positive], side="right")
        concordance[:, j] = np.bincount(pos_block, weights=(below + below_or_tied) / 2, minlength=n)
    pos_counts = np.bincount(pos_block, minlength=n)
    neg_counts = np.bincount(block[~positive], minlength=n)
    denominator = (draws @ pos_counts) * (draws @ neg_counts)
    assert denominator.min() > 0
    numerator = ((draws @ concordance) * draws).sum(axis=1)
    values = numerator / denominator
    # Check the optimized weighted-pair calculation, including ties, against sklearn.
    for i in [0, 1, len(draws) - 1]:
        expected = roc_auc_score(y, score, sample_weight=draws[i, block])
        np.testing.assert_allclose(values[i], expected, rtol=0, atol=1e-12)
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE, help="Directory of run_nested_rf.py outputs")
    args = parser.parse_args()
    d = args.output
    folds = pd.read_csv(d / "fold_results.csv", float_precision="round_trip")
    cells = pd.read_csv(d / "oof_predictions.csv", float_precision="round_trip")
    counts = pd.read_csv(d / "label_counts.csv").set_index("outcome")
    assert cells.grid_id.is_unique and len(cells) == 7229
    assert cells.block_id.nunique() == 94 and cells.groupby("block_id").outer_fold.nunique().eq(1).all()
    assert len(folds) == 65 and not folds.duplicated(["outcome", "predictor_set", "outer_fold"]).any()
    rng = np.random.default_rng(SEED)
    indices = {}
    for fold, part in cells.groupby("outer_fold", sort=True):
        blocks, block = np.unique(part.block_id, return_inverse=True)
        draws = rng.multinomial(len(blocks), np.full(len(blocks), 1 / len(blocks)), size=DRAWS)
        indices[fold] = (part, block, draws)

    summary, bootstrap = [], {}
    for (outcome, group), stats in folds.groupby(["outcome", "predictor_set"], sort=False):
        stats = stats.set_index("outer_fold").sort_index()
        assert stats.index.tolist() == list(range(1, 6))
        column = f"{outcome}__{group}"
        target = f"label_{outcome}"
        simulated, rank_agreement = [], []
        for fold, (part, block, draws) in indices.items():
            y = part[target].to_numpy()
            score = part[column].to_numpy()
            p, r, _ = precision_recall_curve(y, score)
            assert len(y) == stats.at[fold, "test_cells"] and y.sum() == stats.at[fold, "test_positive"]
            np.testing.assert_allclose([roc_auc_score(y, score), auc(r, p), np.mean((y - score) ** 2)],
                                       stats.loc[fold, ["roc_auc", "pr_auc", "brier"]].to_numpy(float),
                                       rtol=0, atol=1e-12)
            simulated.append(resampled_roc(y, score, block, draws))
            rank_agreement.append(part[column].corr(part[f"any_size__{group}"], method="spearman"))
        bootstrap[outcome, group] = np.mean(simulated, axis=0)
        n_pos = counts.at[outcome, "positive_cells"]
        assert n_pos == cells[target].sum() == stats.test_positive.sum()
        lo, hi = np.quantile(bootstrap[outcome, group], [.025, .975])
        summary.append({"outcome": outcome, "predictor_set": group, "predictors": stats.predictors.iloc[0],
                        "test_cells": len(cells), "positive_cells": n_pos, "prevalence": n_pos / len(cells),
                        "roc_auc_mean": stats.roc_auc.mean(), "roc_auc_fold_sd": stats.roc_auc.std(),
                        "roc_auc_block_p025": lo, "roc_auc_block_p975": hi, "pr_auc_mean": stats.pr_auc.mean(),
                        "pr_auc_fold_sd": stats.pr_auc.std(), "brier_mean": stats.brier.mean(),
                        "mean_oof_score": cells[column].mean(), "mean_fold_spearman_vs_any_size": np.mean(rank_agreement)})
    differences = []
    for outcome in ["any_size", "ge1_acre", "ge10_acres"]:
        table = folds[folds.outcome == outcome].pivot(index="outer_fold", columns="predictor_set", values="roc_auc")
        for left, right in PAIRS:
            delta = table[left] - table[right]
            sampled = bootstrap[outcome, left] - bootstrap[outcome, right]
            lo, hi = np.quantile(sampled, [.025, .975])
            differences.append({"outcome": outcome, "model_a": left, "model_b": right,
                                "mean_paired_roc_difference": delta.mean(), "fold_sd": delta.std(),
                                "fold_min": delta.min(), "fold_max": delta.max(), "positive_folds": (delta > 0).sum(),
                                "paired_block_p025": lo, "paired_block_p975": hi,
                                **{f"fold_{i}": v for i, v in delta.items()}})
    metrics = pd.DataFrame(summary)
    reference = pd.read_csv(HERE.parent / "discrimination/fold_mean_sd_comparison.csv")
    baseline = metrics.query("outcome == 'any_size' and predictor_set == 'full'").iloc[0]
    published = reference.set_index("track").loc["rf_nested"]
    np.testing.assert_allclose(baseline[["roc_auc_mean", "roc_auc_fold_sd", "pr_auc_mean", "pr_auc_fold_sd"]].astype(float),
                               published[["roc_auc_mean", "roc_auc_sd", "pr_auc_trapezoidal_mean",
                                          "pr_auc_trapezoidal_sd"]].astype(float), rtol=0, atol=1e-12)
    for name, data in [("model_summary", metrics), ("paired_contrasts", pd.DataFrame(differences))]:
        target_path = d / f"{name}.csv"
        tmp = target_path.with_suffix(".tmp")
        data.to_csv(tmp, index=False)
        tmp.replace(target_path)
    print(f"Checked {len(folds)} outer folds and {len(differences)} paired contrasts.")


if __name__ == "__main__":
    main()
