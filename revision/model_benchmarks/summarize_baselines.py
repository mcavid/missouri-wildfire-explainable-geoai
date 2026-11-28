"""Compare out-of-fold discrimination on the same test cells and 50-km blocks."""

import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from run_nested_baselines import HERE, ROOT, write_csv

sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(HERE.parent / "size_sensitivity"))
sys.path.insert(0, str(HERE.parent / "discrimination"))
from metrics import calculate
from review_common import load_nested
from summarize_results import DRAWS, SEED, resampled_roc

MODELS = {"full_rf": 33, "full_xgb": 33, "ridge_logit": 33, "location_rf": 2, "location_rf_original_grid": 2}
METRICS = ["roc_auc", "pr_auc_trapezoidal", "average_precision"]
PAIRS = [("full_rf", "ridge_logit"), ("full_rf", "location_rf"), ("full_xgb", "ridge_logit"),
         ("full_xgb", "location_rf"), ("ridge_logit", "location_rf"), ("full_rf", "location_rf_original_grid")]


def main():
    cells = pd.read_csv(HERE / "oof_predictions.csv", float_precision="round_trip")
    assert len(cells) == cells.grid_id.nunique() == 7229 and cells.fire_presence.sum() == 2988
    assert cells.block_id.nunique() == 94 and cells.groupby("block_id").outer_fold.nunique().eq(1).all()
    archived = load_nested().rename(columns={"rf_score": "full_rf", "xgb_score": "full_xgb"})
    index_and_scores = ["grid_id", "block_id", "outer_fold", "fire_presence", "full_rf", "full_xgb"]
    pd.testing.assert_frame_equal(cells[index_and_scores], archived[index_and_scores], check_exact=True)
    rng = np.random.default_rng(SEED)
    fold_rows = []
    boot = {name: [] for name in MODELS}
    for fold, part in cells.groupby("outer_fold", sort=True):
        y = part.fire_presence.to_numpy()
        ids, block = np.unique(part.block_id, return_inverse=True)
        draws = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=DRAWS)
        train_prevalence = cells.loc[cells.outer_fold != fold, "fire_presence"].mean()
        constant_score = np.full(len(y), train_prevalence)
        np.testing.assert_allclose([roc_auc_score(y, constant_score), average_precision_score(y, constant_score)],
                                   [.5, y.mean()], rtol=0, atol=1e-12)
        for name in MODELS:
            scores = part[name].to_numpy()
            assert np.isfinite(scores).all() and scores.min() >= 0 and scores.max() <= 1
            measured = calculate(y, scores)  # independently checks ranks and all distinct thresholds, including ties
            fold_rows.append({"model": name, "outer_fold": fold, "test_cells": len(y), "test_blocks": len(ids),
                              "test_positive": int(y.sum()), "positive_fraction": y.mean(),
                              **{metric: measured[metric] for metric in METRICS}})
            boot[name].append(resampled_roc(y, scores, block, draws))
    folds = pd.DataFrame(fold_rows)
    means = []
    for name, predictors in MODELS.items():
        group = folds.loc[folds.model == name]
        assert len(group) == 5 and group.test_cells.sum() == 7229 and group.test_positive.sum() == 2988
        summary = {"model": name, "predictors": predictors, "folds": len(group), "test_cells": len(cells),
                   "positive_cells": int(cells.fire_presence.sum()), "positive_fraction": cells.fire_presence.mean()}
        for metric in METRICS:
            summary[f"{metric}_mean"] = group[metric].mean()
            summary[f"{metric}_fold_sd"] = group[metric].std(ddof=1)
        means.append(summary)
    summary = pd.DataFrame(means).set_index("model")
    figure = pd.read_csv(HERE.parent / "discrimination/fold_mean_sd_comparison.csv",
                         float_precision="round_trip").set_index("track")
    for model, track in [("full_rf", "rf_nested"), ("full_xgb", "xgb_nested")]:
        for metric in METRICS:
            for col, ref in [("mean", "mean"), ("fold_sd", "sd")]:
                np.testing.assert_allclose(summary.loc[model, f"{metric}_{col}"], figure.loc[track, f"{metric}_{ref}"],
                                           atol=1e-12, rtol=0)
    contrast_rows = []
    by_fold = folds.pivot(index="outer_fold", columns="model", values="roc_auc")
    for left, right in PAIRS:
        delta = by_fold[left] - by_fold[right]
        resampled_differences = np.mean(boot[left], axis=0) - np.mean(boot[right], axis=0)
        lo, hi = np.quantile(resampled_differences, [.025, .975])
        contrast_rows.append({"model_a": left, "model_b": right, "mean_roc_auc_difference_a_minus_b": delta.mean(),
                              "fold_sd": delta.std(ddof=1), "positive_folds": int((delta > 0).sum()),
                              "paired_block_p025": lo, "paired_block_p975": hi,
                              **{f"fold_{k}": value for k, value in delta.items()}})
    contrasts = pd.DataFrame(contrast_rows)
    write_csv(folds, "fold_results.csv")
    write_csv(summary.reset_index(), "model_summary.csv")
    write_csv(contrasts, "paired_contrasts.csv")
    print(summary[["roc_auc_mean", "roc_auc_fold_sd", "pr_auc_trapezoidal_mean",
                   "pr_auc_trapezoidal_fold_sd", "average_precision_mean"]].round(6).to_string())
    print(contrasts.iloc[:, :7].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
