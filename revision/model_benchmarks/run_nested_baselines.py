"""Fit the two reviewer-requested baselines on the manuscript's saved nested folds."""

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import parallel_config
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(HERE.parent / "size_sensitivity"))
from project import FEATURES, load_model_data
from review_common import load_grid, load_nested
from run_nested_rf import GRID as ORIGINAL_RF_GRID, fixed_splits

C_VALUES = [10.0**exponent for exponent in range(-5, 5)]
SMOOTHER_RF_GRID = {"n_estimators": [300, 500], "max_depth": [2, 4, 6, None],
                    "min_samples_leaf": [15, 60]}


def cell_coordinates(frame):
    grid = load_grid().set_index("grid_id")
    assert set(grid.index) == set(frame.grid_id)
    centers = grid.loc[frame.grid_id].geometry.centroid
    xy = pd.DataFrame({"easting_m": centers.x.to_numpy(), "northing_m": centers.y.to_numpy()},
                      index=frame.index)
    assert np.isfinite(xy.to_numpy()).all() and not xy.duplicated().any()
    blocks = np.floor(xy.to_numpy() / 50_000).astype(int)
    np.testing.assert_array_equal([f"{x}_{y}" for x, y in blocks], frame.block_id)
    return xy


def logistic_pipeline(X):
    indicators = [col for col in FEATURES if col.startswith(("lc_", "fuel_"))]
    continuous = [col for col in FEATURES if col not in indicators]
    assert continuous + indicators == list(X.columns)
    assert len(continuous) == 12 and len(indicators) == 21
    assert X[indicators].isin([0, 1]).all().all()
    preprocessing = ColumnTransformer([("continuous", StandardScaler(), continuous),
                                       ("indicators", "passthrough", indicators)])
    logit = LogisticRegression(solver="newton-cholesky", l1_ratio=0.0, max_iter=200, tol=1e-8)
    return Pipeline([("preprocess", preprocessing), ("logit", logit)])


def write_csv(table, filename):
    destination = HERE / filename
    temp = destination.with_suffix(".tmp")
    table.to_csv(temp, index=False)
    temp.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4, help="Parallel RF inner fits; each uses one thread")
    args = parser.parse_args()
    frame, X, labels, groups = load_model_data()
    y = labels.to_numpy()
    outer, plans = fixed_splits(frame, {"fire_presence": y})
    xy = cell_coordinates(frame)
    archived = load_nested()
    np.testing.assert_array_equal(archived[["grid_id", "block_id", "fire_presence"]],
                                  frame[["grid_id", "block_id", "fire_presence"]])
    np.testing.assert_array_equal(archived.outer_fold, outer)
    predictions = archived[["grid_id", "block_id", "outer_fold", "fire_presence", "rf_score", "xgb_score"]].rename(
        columns={"rf_score": "full_rf", "xgb_score": "full_xgb"}).join(xy)

    original = list(ParameterGrid(ORIGINAL_RF_GRID))
    rf_grids = [ORIGINAL_RF_GRID, SMOOTHER_RF_GRID]
    assert len(original) == 12 and len(ParameterGrid(rf_grids)) == 28
    assert list(ParameterGrid(rf_grids))[:len(original)] == original
    logit = logistic_pipeline(X)
    rf = RandomForestClassifier(class_weight="balanced", max_features="sqrt", random_state=42, n_jobs=1)
    candidates = []
    print("Matched 7,229 cells and all original outer and inner block assignments.", flush=True)
    for fold, train, test, inner in plans:
        assert set(groups.iloc[train]).isdisjoint(groups.iloc[test])
        for itr, iva in inner:
            assert set(groups.iloc[train[itr]]).isdisjoint(groups.iloc[train[iva]])
        for name, estimator, matrix, grid in (
                ("ridge_logit", logit, X, {"logit__C": C_VALUES}),
                ("location_rf", rf, xy, rf_grids)):
            search = GridSearchCV(estimator, grid, scoring="roc_auc", cv=inner, refit=True,
                                  error_score="raise", n_jobs=1 if name == "ridge_logit" else args.jobs)
            # The logistic fits run in the calling process so that convergence warnings from
            # any inner fit also fail the run. Spatial RF parallelism is across candidate fits.
            with parallel_config(backend="loky", inner_max_num_threads=1), warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                search.fit(matrix.iloc[train], y[train])
            results = search.cv_results_
            inner_auc = np.stack([results[f"split{i}_test_score"] for i in range(4)], axis=1)
            np.testing.assert_allclose(inner_auc.mean(axis=1), results["mean_test_score"], atol=1e-14, rtol=0)
            best = int(np.argmax(inner_auc.mean(axis=1)))
            assert best == search.best_index_ and np.isfinite(inner_auc).all()
            scores = search.predict_proba(matrix.iloc[test])[:, 1]
            predictions.loc[test, name] = scores
            original_best = None
            if name == "ridge_logit":
                preprocessing = search.best_estimator_.named_steps["preprocess"]
                columns = preprocessing.transformers_[0][2]
                scaler = preprocessing.named_transformers_["continuous"]
                np.testing.assert_allclose(scaler.mean_, X.iloc[train][columns].mean(), rtol=1e-12, atol=1e-12)
                assert scaler.n_samples_seen_ == len(train)
            else:
                assert results["params"][:len(original)] == original
                original_best = int(np.argmax(results["mean_test_score"][:len(original)]))
                if original_best == best:
                    original_scores = scores
                else:
                    restricted = clone(rf).set_params(**results["params"][original_best])
                    restricted.fit(xy.iloc[train], y[train])
                    original_scores = restricted.predict_proba(xy.iloc[test])[:, 1]
                predictions.loc[test, "location_rf_original_grid"] = original_scores
            for i, params in enumerate(results["params"]):
                candidates.append({"model": name, "outer_fold": fold, "candidate": i + 1,
                                   "parameters": json.dumps(params, sort_keys=True), "mean_inner_roc_auc":
                                   results["mean_test_score"][i], "inner_rank": int(results["rank_test_score"][i]),
                                   **{f"inner_fold_{j + 1}_roc_auc": v for j, v in enumerate(inner_auc[i])},
                                   "selected": i == best, "selected_in_original_rf_grid": i == original_best})
        print(f"Completed both baselines for outer fold {fold}/5.", flush=True)
    for col in ("full_rf", "full_xgb", "ridge_logit", "location_rf", "location_rf_original_grid"):
        assert predictions[col].between(0, 1).all()
    tuning = pd.DataFrame(candidates)
    assert len(tuning) == 190 and tuning.selected.sum() == 10 and tuning.selected_in_original_rf_grid.sum() == 5
    write_csv(predictions, "oof_predictions.csv")
    write_csv(tuning, "inner_tuning.csv")
    print("Wrote one held-out score per model and cell, with inner-fold scores for every candidate.", flush=True)


if __name__ == "__main__":
    main()
