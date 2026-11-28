"""Hold out each Missouri EPA Level III ecoregion, with and without a 50-km edge buffer."""

import argparse
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from spatial_diagnostics import HERE, load_cells, metric_polygons, nearest_edges
from project import load_model_data

sys.path.insert(0, str(HERE.parent / "size_sensitivity"))
from run_nested_rf import GRID, fit_fold
from summarize_results import resampled_roc


def region_fit(code, name, design, X, y, blocks, train, test, seed, metadata):
    groups = blocks[train]
    cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
    splits = list(cv.split(X[train], y[train], groups))
    assert not np.intersect1d(groups, blocks[test]).size
    for inner_train, inner_test in splits:
        assert not np.intersect1d(groups[inner_train], groups[inner_test]).size
        assert np.unique(y[train[inner_train]]).size == np.unique(y[train[inner_test]]).size == 2
    fit, _, scores = fit_fold("any_size", "full", X, y, (code, train, test, splits), GRID)
    metrics = {**metadata, "ecoregion_code": code, "ecoregion_name": name, "design": design,
               "train_cells": len(train), "train_positive": int(y[train].sum()),
               "train_blocks": len(np.unique(groups)), "inner_seed": seed,
               **{k: fit[k] for k in ["roc_auc", "pr_auc", "inner_best_auc", *GRID]}}
    return metrics, test, scores


def regional_uncertainty(predictions, cells):
    """Resample both models' scores on the same observed test blocks in each ecoregion."""
    aligned = predictions.merge(cells[["grid_id", "block_id", "ecoregion_name"]], on="grid_id", validate="one_to_one")
    rng = np.random.default_rng(20261121)
    result = []
    for (code, name), part in aligned.groupby(["ecoregion_code", "ecoregion_name"]):
        blocks, block = np.unique(part.block_id, return_inverse=True)
        n = len(blocks)
        y = part.fire_presence.to_numpy()
        ref, new = part.ordinary_nested_oof.to_numpy(), part.region_50km_buffer.to_numpy()
        base_auc, buffered_auc = roc_auc_score(y, ref), roc_auc_score(y, new)
        row = {"ecoregion_code": code, "ecoregion_name": name, "test_blocks": n,
               "buffered_auc": buffered_auc, "paired_difference_vs_ordinary": buffered_auc - base_auc}
        if n > 2:
            draws = rng.multinomial(n, np.full(n, 1 / n), size=5000)
            pos = np.bincount(block[y == 1], minlength=n)
            neg = np.bincount(block[y == 0], minlength=n)
            draws = draws[((draws @ pos) > 0) & ((draws @ neg) > 0)]
            b = resampled_roc(y, new, block, draws)
            diff = b - resampled_roc(y, ref, block, draws)
            row.update(valid_draws=len(draws), buffered_p025=np.quantile(b, .025), buffered_p975=np.quantile(b, .975),
                       difference_p025=np.quantile(diff, .025), difference_p975=np.quantile(diff, .975))
        else:
            row["valid_draws"] = 0  # Two test blocks are insufficient for a useful percentile interval.
        result.append(row)
    return pd.DataFrame(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    jobs = parser.parse_args().jobs
    cells = load_cells()
    data, X, y, groups = load_model_data()
    np.testing.assert_array_equal(cells.grid_id, data.grid_id)
    X, y, blocks = X.to_numpy(dtype=np.float32), y.to_numpy(), groups.to_numpy()
    polygons = metric_polygons(cells)
    plans, rows = [], []
    predictions = cells[["grid_id", "ecoregion_code", "fire_presence", "rf_score"]].copy()
    predictions.rename(columns={"rf_score": "ordinary_nested_oof"}, inplace=True)
    for fold, ((code, name), region) in enumerate(cells.groupby(["ecoregion_code", "ecoregion_name"]), 1):
        test = region.index.to_numpy()
        other = np.flatnonzero(cells.ecoregion_code.ne(code))
        # Remove out-of-region cells in any block containing test cells, in both designs.
        eligible = other[~np.isin(blocks[other], blocks[test])]
        distances = np.round(nearest_edges(polygons[eligible], polygons[test]), 3)
        meta = {"test_cells": len(test), "test_positive": int(y[test].sum()),
                "test_prevalence": y[test].mean(), "test_blocks": len(np.unique(blocks[test]))}
        reference = cells.rf_score.to_numpy()[test]
        precision, recall, _ = precision_recall_curve(y[test], reference)
        rows.append({**meta, "ecoregion_code": code, "ecoregion_name": name,
                     "design": "ordinary_nested_oof", "roc_auc": roc_auc_score(y[test], reference),
                     "pr_auc": auc(recall, precision)})
        # The primary buffer keeps cells exactly 50 km away. Check the competing
        # convention explicitly because many distances are tied on a regular grid.
        masks = {"region_block_disjoint": np.ones(len(eligible), dtype=bool),
                 "region_50km_buffer": distances >= 50000, "region_strictly_over_50km": distances > 50000}
        for design, keep in masks.items():
            train = eligible[keep]
            assert np.unique(y[train]).size == np.unique(y[test]).size == 2
            assert cells.ecoregion_code.iloc[train].ne(code).all()
            assert len(train) + len(test) + (len(other) - len(eligible)) + (~keep).sum() == len(cells)
            meta_split = {**meta, "excluded_shared_block": len(other) - len(eligible),
                          "excluded_additional_buffer": (~keep).sum(), "eligible_at_exactly_50km": (distances == 50000).sum(),
                          "min_polygon_gap_km": distances[keep].min() / 1000}
            plans.append((code, name, design, X, y, blocks, train, test, 42 + fold, meta_split))
    print(f"Training and testing populations verified for {len(plans)} regional RF fits.", flush=True)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        for metrics, test, score in Parallel(n_jobs=jobs, return_as="generator_unordered")(
                delayed(region_fit)(*p) for p in plans):
            rows.append(metrics)
            predictions.loc[test, metrics["design"]] = score
            print(f"{metrics['ecoregion_name']} / {metrics['design']} completed.", flush=True)
    assert predictions.notna().all().all()
    summary = pd.DataFrame(rows).sort_values(["ecoregion_code", "design"])
    assert len(summary) == 24 and not summary.duplicated(["ecoregion_code", "design"]).any()
    for r in summary.itertuples():
        region = predictions[predictions.ecoregion_code == r.ecoregion_code]
        precision, recall, _ = precision_recall_curve(region.fire_presence, region[r.design])
        np.testing.assert_allclose([roc_auc_score(region.fire_presence, region[r.design]), auc(recall, precision)],
                                   [r.roc_auc, r.pr_auc], rtol=0, atol=1e-12)
    uncertainty = regional_uncertainty(predictions, cells)
    for name, table in [("regional_validation", summary), ("regional_predictions", predictions),
                        ("regional_uncertainty", uncertainty)]:
        target = HERE / f"{name}.csv"
        tmp = target.with_suffix(".tmp")
        table.to_csv(tmp, index=False)
        tmp.replace(target)


if __name__ == "__main__":
    main()
