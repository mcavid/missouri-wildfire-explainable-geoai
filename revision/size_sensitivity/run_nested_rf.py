"""Refit the manuscript's nested spatial RF for reporting and fire-size sensitivities."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from joblib import Memory, Parallel, delayed, parallel_config
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import auc, brier_score_loss, precision_recall_curve, roc_auc_score
from sklearn.model_selection import GridSearchCV

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from project import FEATURES, REPRO, load_model_data

AUDIT = ROOT / "revision/inventory"
ACCESS = ["road_distance", "population"]
BIOPHYSICAL = ["elevation", "slope", "northness", "eastness", "canopy", "ndvi",
               "temperature", "precipitation", "pdsi", "wind"]
FEATURE_SETS = {
    "access": ACCESS,
    "biophysical": BIOPHYSICAL,
    "landscape_without_access": [name for name in FEATURES if name not in ACCESS],
    "full": FEATURES,
}
GRID = {"n_estimators": [300, 500], "max_depth": [8, 10, None], "min_samples_leaf": [1, 3]}


def outcomes(frame):
    source = pd.read_csv(HERE / "cell_size_labels.csv").set_index("grid_id")
    assert source.index.is_unique and set(source.index) == set(frame.grid_id)
    source = source.loc[frame.grid_id]
    labels = {name: source[name].to_numpy(dtype=int) for name in source}
    totals = pd.read_csv(HERE / "label_counts.csv")
    np.testing.assert_array_equal(labels["any_size"], frame.fire_presence)
    for row in totals.itertuples():
        assert labels[row.outcome].sum() == row.positive_cells
    return labels, totals


def fixed_splits(frame, labels):
    outer = pd.read_csv(REPRO / "outer_fold_assignments.csv").sort_values("row_index")
    inner = pd.read_csv(REPRO / "inner_fold_assignments.csv")
    assert len(outer) == len(frame) and len(inner) == 4 * len(frame)
    np.testing.assert_array_equal(outer.row_index, np.arange(len(frame)))
    np.testing.assert_array_equal(outer[["grid_id", "block_id"]], frame[["grid_id", "block_id"]])
    assert outer.groupby("block_id").outer_fold.nunique().eq(1).all()
    plans = []
    for fold in range(1, 6):
        train = np.flatnonzero(outer.outer_fold != fold)
        test = np.flatnonzero(outer.outer_fold == fold)
        part = inner[inner.outer_fold == fold].sort_values("outer_train_row_position")
        np.testing.assert_array_equal(part.row_index, train)
        np.testing.assert_array_equal(part.outer_train_row_position, np.arange(len(train)))
        np.testing.assert_array_equal(part[["grid_id", "block_id"]], frame.iloc[train][["grid_id", "block_id"]])
        assert set(part.inner_validation_fold) == set(range(1, 5))
        assert part.groupby("block_id").inner_validation_fold.nunique().eq(1).all()
        splits = [(np.flatnonzero(part.inner_validation_fold != k), np.flatnonzero(part.inner_validation_fold == k))
                  for k in range(1, 5)]
        for y in labels.values():
            assert np.unique(y[test]).size == 2
            for tr, va in splits:
                assert np.unique(y[train[tr]]).size == np.unique(y[train[va]]).size == 2
        plans.append((fold, train, test, splits))
    return outer.outer_fold.to_numpy(), plans


def fit_fold(outcome, feature_set, X, y, plan, grid):
    fold, train, test, inner = plan
    model = RandomForestClassifier(random_state=42, n_jobs=1, class_weight="balanced", max_features="sqrt")
    search = GridSearchCV(model, grid, cv=inner, scoring="roc_auc", refit=True, n_jobs=1, error_score="raise")
    search.fit(X[train], y[train])
    score = search.predict_proba(X[test])[:, 1]
    precision, recall, _ = precision_recall_curve(y[test], score)
    stats = {"outcome": outcome, "predictor_set": feature_set, "outer_fold": fold,
             "predictors": X.shape[1], "test_cells": len(test), "test_positive": int(y[test].sum()),
             "positive_fraction": y[test].mean(), "roc_auc": roc_auc_score(y[test], score),
             "pr_auc": auc(recall, precision), "brier": brier_score_loss(y[test], score),
             "mean_score": score.mean(), "inner_best_auc": search.best_score_, **search.best_params_}
    return stats, test, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4, help="Concurrent outer-fold fits; one core per fit")
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--cache-dir", type=Path, help="Optional local cache for restarting the same fits")
    args = parser.parse_args()
    frame, X, _, _ = load_model_data()
    labels, totals = outcomes(frame)
    outer, plans = fixed_splits(frame, labels)
    matrices = {name: X[columns].to_numpy(dtype=np.float32) for name, columns in FEATURE_SETS.items()}
    jobs = [(outcome, group, matrices[group], labels[outcome], plan)
            for outcome in labels for group in matrices for plan in plans
            if outcome != "ge10_lower_duplicate_size" or group == "full"]
    predictions = frame[["grid_id", "block_id"]].assign(outer_fold=outer)
    for outcome, target in labels.items():
        predictions[f"label_{outcome}"] = target
    count = {}
    rows = []
    print(f"All labels and fold assignments checked. Fitting {len(jobs)} outer models.", flush=True)
    fit = fit_fold
    if args.cache_dir:
        # Process workers need the same importable name for the optional on-disk cache.
        from run_nested_rf import fit_fold as cacheable_fold
        fit = Memory(args.cache_dir / sklearn.__version__, verbose=0).cache(cacheable_fold)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=args.jobs, return_as="generator_unordered")(delayed(fit)(*job, GRID) for job in jobs)
        for stats, test, score in results:
            key = f"{stats['outcome']}__{stats['predictor_set']}"
            predictions.loc[test, key] = score
            rows.append(stats)
            count[key] = count.get(key, 0) + 1
            if count[key] == 5:
                print(f"{len(rows)}/{len(jobs)} folds finished; all five complete for {key}", flush=True)
    assert predictions.notna().all().all() and set(count.values()) == {5}
    folds = pd.DataFrame(rows).sort_values(["outcome", "predictor_set", "outer_fold"])
    # Full-model positive scores and tuning selections must reproduce the archived analysis.
    full = folds.query("outcome == 'any_size' and predictor_set == 'full'")
    ref = pd.read_csv(ROOT / "results/rf_nested_best_params.csv").sort_values("fold")
    np.testing.assert_allclose(predictions["any_size__full"], frame.rf_nested_oof_prob, atol=1e-12, rtol=0)
    np.testing.assert_allclose(full.inner_best_auc, ref.inner_best_auc, atol=1e-12, rtol=0)
    for parameter in GRID:
        np.testing.assert_allclose(full[parameter].astype(float), ref[parameter].astype(float), equal_nan=True)
    args.output.mkdir(parents=True, exist_ok=True)
    ordered = ["grid_id", "block_id", "outer_fold"]
    for name, table in [("label_counts", totals), ("fold_results", folds),
                        ("oof_predictions", predictions[ordered + sorted(set(predictions.columns) - set(ordered))])]:
        target = args.output / f"{name}.csv"
        temp = target.with_suffix(".tmp")
        table.to_csv(temp, index=False)
        temp.replace(target)
    print("Full-model replication passed. Results saved.", flush=True)


if __name__ == "__main__":
    main()
