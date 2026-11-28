"""Repeat the fixed Missouri random-forest baseline under alternative five-fold partitions."""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from joblib import Memory, Parallel, delayed, parallel_config
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from project import REPRO, load_model_data

SEEDS = np.arange(100)
DESIGNS = ("random_cells", "shuffled_blocks", "size_matched_blocks")
N_FOLDS = 5


def fold_ids(splits, n):
    assigned = np.zeros(n, dtype=np.uint8)
    for k, (tr, te) in enumerate(splits, 1):
        assert not assigned[te].any() and len(tr) + len(te) == n
        assert not np.intersect1d(tr, te).size
        assigned[te] = k
    assert np.array_equal(np.unique(assigned), np.arange(1, N_FOLDS + 1))
    return assigned


def signature(folds):
    """Identify a partition even if fold numbers have been exchanged."""
    labels, first = np.unique(folds, return_index=True)
    lookup = np.zeros(N_FOLDS + 1, dtype=np.uint8)
    lookup[labels[np.argsort(first)]] = np.arange(N_FOLDS)
    return hashlib.sha256(lookup[folds].tobytes()).hexdigest()


def prepare_folds(y, groups):
    n = len(y)
    placeholder = np.zeros(n, dtype=np.uint8)
    original = fold_ids(GroupKFold(N_FOLDS).split(placeholder, y, groups), n)
    _, first, inverse, sizes = np.unique(groups, return_index=True, return_inverse=True, return_counts=True)
    original_slot = original[first]
    np.testing.assert_array_equal(original_slot[inverse], original)
    sizes_with_ties = [np.flatnonzero(sizes == s) for s in np.unique(sizes) if (sizes == s).sum() > 1]
    folds = np.empty((len(DESIGNS), len(SEEDS), n), dtype=np.uint8)
    for index, seed in enumerate(SEEDS):
        random_split = StratifiedKFold(N_FOLDS, shuffle=True, random_state=int(seed))
        folds[0, index] = fold_ids(random_split.split(placeholder, y), n)
        group_split = GroupKFold(N_FOLDS, shuffle=True, random_state=int(seed))
        folds[1, index] = fold_ids(group_split.split(placeholder, y, groups), n)
        # Keep each original fold's exact block-size profile. Only equal-size
        # blocks exchange geographical identities; outcomes play no role.
        rng = np.random.default_rng(seed)
        slots = original_slot.copy()
        for ids in sizes_with_ties:
            slots[ids] = rng.permutation(original_slot[ids])
        folds[2, index] = slots[inverse]
        for k in range(1, N_FOLDS + 1):
            np.testing.assert_array_equal(np.sort(sizes[slots == k]), np.sort(sizes[original_slot == k]))
        for group_design in folds[1:, index]:
            np.testing.assert_array_equal(group_design[first][inverse], group_design)
        assert sorted(np.bincount(folds[1, index, first])[1:]) == [18, 19, 19, 19, 19]
    for d, design in enumerate(DESIGNS):
        assert len({signature(f) for f in folds[d]}) == len(SEEDS), f"Repeated {design} partition"
    assert signature(original) not in {signature(f) for f in folds[1:].reshape(-1, n)}
    return original, folds


def fit_partition(X, y, folds):
    """Train an independent baseline RF for each held-out fold."""
    scores = np.full(len(y), np.nan)
    for k in range(1, N_FOLDS + 1):
        test = folds == k
        assert np.unique(y[test]).size == np.unique(y[~test]).size == 2
        model = RandomForestClassifier(n_estimators=500, random_state=42, n_jobs=1)
        model.fit(X[~test], y[~test])
        scores[test] = model.predict_proba(X[test])[:, 1]
    assert np.isfinite(scores).all() and scores.min() >= 0 and scores.max() <= 1
    return scores


def fit_case(fit, design, seed_index, X, y, folds):
    return design, seed_index, fit(X, y, folds)


def confirm_original(name, frame, folds, scores):
    prior = pd.read_csv(REPRO / f"{name}_oof_predictions.csv", float_precision="round_trip").sort_values("grid_id")
    np.testing.assert_array_equal(prior[["grid_id", "block_id", "fire_presence"]],
                                  frame[["grid_id", "block_id", "fire_presence"]])
    np.testing.assert_array_equal(prior.fold, folds)
    np.testing.assert_allclose(prior.oof_probability, scores, atol=1e-12, rtol=0)
    aucs = [roc_auc_score(prior.fire_presence[folds == k], scores[folds == k]) for k in range(1, N_FOLDS + 1)]
    saved = pd.read_csv(REPRO / f"{name}_fold_results.csv").sort_values("fold")
    np.testing.assert_allclose(aucs, saved.roc_auc, atol=1e-12, rtol=0)
    return np.mean(aucs)


def save_summaries(y, groups, folds, scores, original_gap):
    rows = []
    for d, design in enumerate(DESIGNS):
        for index, seed in enumerate(SEEDS):
            assigned = folds[d, index]
            for k in range(1, N_FOLDS + 1):
                test = assigned == k
                truth, prediction = y[test], scores[d, index, test]
                pos, neg = truth.sum(), (truth == 0).sum()
                auc = roc_auc_score(truth, prediction)
                # Independent pair-ranking definition, including half credit for ties.
                via_ranks = (rankdata(prediction)[truth == 1].sum() - pos*(pos+1)/2) / (pos*neg)
                np.testing.assert_allclose(auc, via_ranks, atol=1e-12, rtol=0)
                rows.append({"design": design, "seed": seed, "fold": k, "test_cells": len(truth),
                             "test_positive": pos, "test_blocks": len(np.unique(groups[test])), "roc_auc": auc})
    fold_table = pd.DataFrame(rows)
    repeats = fold_table.groupby(["seed", "design"]).roc_auc.mean().unstack().loc[SEEDS, list(DESIGNS)]
    for design in DESIGNS[1:]:
        repeats[f"gap_random_minus_{design}"] = repeats["random_cells"] - repeats[design]
    summary = []
    for metric, values in repeats.items():
        lo, hi = np.quantile(values, [.025, .975], method="linear")
        item = {"metric": metric, "seeds": len(values), "mean": values.mean(), "seed_sd": values.std(ddof=1),
                "p025": lo, "p975": hi, "minimum": values.min(), "maximum": values.max()}
        if metric.startswith("gap_"):
            item.update(positive_gaps=(values > 0).sum(), original_gap=original_gap)
        summary.append(item)
    assert (fold_table.groupby(["design", "seed"]).test_cells.sum() == len(y)).all()
    assert (fold_table.groupby(["design", "seed"]).test_positive.sum() == y.sum()).all()
    for path, table in [("fold_results", fold_table), ("seed_results", repeats.reset_index()),
                        ("partition_summary", pd.DataFrame(summary))]:
        dest = HERE / f"{path}.csv"
        temp = dest.with_suffix(".tmp")
        table.to_csv(temp, index=False)
        temp.replace(dest)
    return pd.DataFrame(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4, help="Concurrent partition fits with one RF thread each")
    parser.add_argument("--cache-dir", type=Path, help="Optional temporary directory to resume completed partitions")
    args = parser.parse_args()
    frame, X, y, groups = load_model_data()
    X, y, groups = X.to_numpy(dtype=np.float32), y.to_numpy(), groups.to_numpy(dtype=str)
    original, folds = prepare_folds(y, groups)
    print("Verified 100 distinct partitions per design and intact blocks in both spatial designs.", flush=True)
    fit = fit_partition
    if args.cache_dir:
        from run_repeated_cv import fit_partition as cacheable_fit
        fit = Memory(args.cache_dir / sklearn.__version__, verbose=0).cache(cacheable_fit)
    scores = np.full(folds.shape, np.nan)
    index42 = int(np.flatnonzero(SEEDS == 42)[0])
    with parallel_config(backend="loky", inner_max_num_threads=1):
        ref_random, ref_group = Parallel(n_jobs=min(2, args.jobs))(
            delayed(fit)(X, y, f) for f in (folds[0, index42], original))
        rand_auc = confirm_original("rf_random", frame, folds[0, index42], ref_random)
        group_auc = confirm_original("rf_grouped_baseline", frame, original, ref_group)
        scores[0, index42] = ref_random
        print(f"Archived baseline folds and all scores reproduced. Original gap {rand_auc-group_auc:.9f}.", flush=True)
        tasks = (delayed(fit_case)(fit, d, i, X, y, folds[d, i])
                 for i in range(len(SEEDS)) for d in range(len(DESIGNS)) if (d, i) != (0, index42))
        completed = 1
        for d, i, held_out in Parallel(n_jobs=args.jobs, return_as="generator_unordered")(tasks):
            scores[d, i] = held_out
            completed += 1
            if completed % 25 == 0:
                print(f"{completed}/{len(SEEDS)*len(DESIGNS)} five-fold evaluations complete.", flush=True)
    assert np.isfinite(scores).all()
    temp = HERE / "held_out_scores.tmp.npz"
    np.savez_compressed(temp, seeds=SEEDS, designs=np.array(DESIGNS), grid_id=frame.grid_id.to_numpy(),
                        block_id=groups, fire_presence=y, fold=folds, score=scores,
                        original_grouped_fold=original, original_grouped_score=ref_group)
    temp.replace(HERE / "held_out_scores.npz")
    summary = save_summaries(y, groups, folds, scores, rand_auc-group_auc)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
