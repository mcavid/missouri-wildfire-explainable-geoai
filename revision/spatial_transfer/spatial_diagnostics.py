"""Audit actual fold geometry and Moran's I for recorded occurrence and held-out residuals."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from review_common import load_grid, load_nested

REGIONS = ROOT / "revision/ecoregions/cell_geographical_context.csv"
REPRO = ROOT / "results/reproducibility"


def load_cells():
    cells = load_grid()[["grid_id", "geometry", "fire_count"]].rename(columns={"fire_count": "polygon_fire_count"}).merge(
        load_nested(), on="grid_id", validate="one_to_one")
    regions = pd.read_csv(REGIONS, usecols=["grid_id", "ecoregion_code", "ecoregion_name", "cell_area_km2"])
    cells = cells.merge(regions, on="grid_id", validate="one_to_one").sort_values("grid_id").reset_index(drop=True)
    assert len(cells) == 7229 and cells.ecoregion_code.nunique() == 6
    np.testing.assert_array_equal(cells.polygon_fire_count, cells.fire_count)
    np.testing.assert_array_equal(cells.fire_count.gt(0), cells.fire_presence)
    np.testing.assert_allclose(cells.geometry.area / 1e6, cells.cell_area_km2, rtol=0, atol=1e-8)
    centers = cells.geometry.centroid
    cells["x_m"], cells["y_m"] = centers.x, centers.y
    block_xy = np.floor(cells[["x_m", "y_m"]].to_numpy() / 50000).astype(int)
    np.testing.assert_array_equal([f"{x}_{y}" for x, y in block_xy], cells.block_id)
    return cells


def metric_polygons(cells):
    # Common millimetre precision removes numerical slivers at shared grid edges.
    polys = shapely.set_precision(cells.geometry.array, grid_size=.001)
    assert shapely.is_valid(polys).all() and not shapely.is_empty(polys).any()
    return polys


def nearest_edges(queries, candidates):
    indices, distances = shapely.STRtree(candidates).query_nearest(queries, all_matches=False, return_distance=True)
    assert len(indices[0]) == len(queries) and len(np.unique(indices[0])) == len(queries)
    result = np.empty(len(queries))
    result[indices[0]] = distances
    return result


def rook_pairs(polygons):
    tree = shapely.STRtree(polygons)
    i, j = tree.query(polygons, predicate="touches")
    upper = i < j
    i, j = i[upper], j[upper]
    side = shapely.relate_pattern(polygons[i], polygons[j], "F***1****")
    common_length = shapely.length(shapely.intersection(polygons[i], polygons[j]))
    np.testing.assert_array_equal(side, common_length > 0)
    assert tree.query(polygons, predicate="overlaps").shape[1] == 0
    return i[side], j[side]


def geometry_audit(cells, polygons, rook):
    coordinates = cells[["x_m", "y_m"]].to_numpy()
    nested = cells.outer_fold.to_numpy()
    designs = {}
    for design in ["rf_random", "rf_grouped_baseline"]:
        table = pd.read_csv(REPRO / f"{design}_oof_predictions.csv").sort_values("grid_id")
        np.testing.assert_array_equal(table[["grid_id", "block_id", "fire_presence"]],
                                      cells[["grid_id", "block_id", "fire_presence"]])
        designs[design] = table.fold.to_numpy()
    designs["nested_spatial"] = nested
    rows, cell_tables = [], []
    i, j = rook
    for design, fold_id in designs.items():
        crosses = fold_id[i] != fold_id[j]
        with_train_rook = np.zeros(len(cells), dtype=bool)
        with_train_rook[np.r_[i[crosses], j[crosses]]] = True
        table = cells[["grid_id", "block_id", "cell_area_km2", "fire_presence"]].assign(
            design=design, fold=fold_id, has_train_rook_neighbor=with_train_rook)
        for fold in range(1, 6):
            test = np.flatnonzero(fold_id == fold)
            train = np.flatnonzero(fold_id != fold)
            distances, _ = cKDTree(coordinates[train]).query(coordinates[test])
            table.loc[test, "nearest_train_centroid_km"] = np.round(distances, 3) / 1000
            gaps = nearest_edges(polygons[test], polygons[train])
            table.loc[test, "nearest_train_polygon_km"] = gaps / 1000
        assert table.notna().all().all()
        assert table.loc[with_train_rook, "nearest_train_polygon_km"].eq(0).all()
        if design != "rf_random":
            assert table.groupby("block_id").fold.nunique().eq(1).all()
        for fold, part in [*table.groupby("fold"), ("all", table)]:
            c, g = part.nearest_train_centroid_km, part.nearest_train_polygon_km
            rows.append({"design": design, "fold": fold, "test_blocks": part.block_id.nunique(),
                         "test_cells": len(part), "test_area_km2": part.cell_area_km2.sum(),
                         "test_positive": part.fire_presence.sum(), "min_edge_km": g.min(),
                         "median_edge_km": g.median(), "touch_edge_or_corner": int(g.eq(0).sum()),
                         "share_side_with_train": int(part.has_train_rook_neighbor.sum()),
                         "min_centroid_km": c.min(), "p25_centroid_km": c.quantile(.25),
                         "median_centroid_km": c.median(), "p75_centroid_km": c.quantile(.75),
                         "p95_centroid_km": c.quantile(.95), "max_centroid_km": c.max(),
                         "centroid_within_10km": c.le(10).sum(), "centroid_within_25km": c.le(25).sum(),
                         "centroid_at_least_50km": c.ge(50).sum()})
        cell_tables.append(table)

    blocks = cells[["block_id", "outer_fold"]].drop_duplicates().set_index("block_id").outer_fold.to_dict()
    crossing_cells = set(cells.block_id.iloc[np.r_[i[nested[i] != nested[j]], j[nested[i] != nested[j]]]])
    adjacent = []
    for block, fold in sorted(blocks.items()):
        col, row = map(int, block.split("_"))
        around = [f"{col + dx}_{row + dy}" for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]]
        neighbors = [b for b in around if b in blocks]
        training = sum(blocks[b] != fold for b in neighbors)
        adjacent.append({"block_id": block, "outer_fold": fold, "occupied_side_neighbors": len(neighbors),
                         "training_side_neighbors": training, "test_side_neighbors": len(neighbors) - training,
                         "training_on_all_four_sides": training == 4,
                         "actual_shared_cell_side_with_training": block in crossing_cells})
    coverage = []
    for (code, name), region in cells.groupby(["ecoregion_code", "ecoregion_name"]):
        for fold in range(1, 6):
            test = region.outer_fold == fold
            coverage.append({"ecoregion_code": code, "ecoregion_name": name, "outer_fold": fold,
                             "test_cells": test.sum(), "training_cells": (~test).sum(),
                             "test_positive": region.loc[test, "fire_presence"].sum(),
                             "training_positive": region.loc[~test, "fire_presence"].sum()})
    return {"fold_distances": pd.DataFrame(rows), "cell_distances": pd.concat(cell_tables, ignore_index=True),
            "block_adjacency": pd.DataFrame(adjacent), "ecoregion_fold_coverage": pd.DataFrame(coverage)}


def moran(z, i, j):
    # One entry per undirected pair. Both directions cancel in the numerator and S0.
    return len(z) * np.mean(z[i] * z[j]) / np.dot(z, z)


def autocorrelation(cells, rook, permutations=9999):
    values = {"recorded_presence": cells.fire_presence.to_numpy(),
              "rf_oof_residual": (cells.fire_presence - cells.rf_score).to_numpy(),
              "xgb_oof_residual": (cells.fire_presence - cells.xgb_score).to_numpy()}
    labels = cells.outer_fold.to_numpy()
    by_fold = [np.flatnonzero(labels == fold) for fold in range(1, 6)]
    i, j = rook
    n = len(cells)
    degree = np.bincount(np.r_[i, j], minlength=n)
    active = np.flatnonzero(degree > 0)
    ai, aj = np.searchsorted(active, i), np.searchsorted(active, j)
    nr = len(active)
    W = coo_matrix((np.ones(len(i) * 2), (np.r_[ai, aj], np.r_[aj, ai])), shape=(nr, nr)).tocsr()
    coords = cells[["x_m", "y_m"]].to_numpy()
    upper = np.arange(10000, 100001, 10000)
    pairs = cKDTree(coords).query_pairs(upper[-1] + .001, output_type="ndarray")
    delta = coords[pairs[:, 0]] - coords[pairs[:, 1]]
    distance = np.round(np.hypot(delta[:, 0], delta[:, 1]), 3)
    bin_id = np.searchsorted(upper, distance, side="left")
    keep = bin_id < len(upper)
    pairs, distance, bin_id = pairs[keep], distance[keep], bin_id[keep]
    counts = np.bincount(bin_id, minlength=len(upper))
    avg_km = np.bincount(bin_id, weights=distance / 1000) / counts
    assert counts.min() > 0
    primary, lags, within = [], [], []
    for field, raw in values.items():
        rook_z = raw[active] - raw[active].mean()
        observed = moran(rook_z, ai, aj)
        matrix_value = nr / W.sum() * ((rook_z @ (W @ rook_z)) / (rook_z @ rook_z))
        np.testing.assert_allclose(observed, matrix_value, rtol=0, atol=1e-12)
        random = np.random.default_rng(20261121)
        null = np.empty(permutations)
        partitions = ([np.arange(nr)] if field == "recorded_presence"
                      else [np.flatnonzero(labels[active] == k) for k in range(1, 6)])
        shuffled = np.empty_like(rook_z)
        for k in range(permutations):
            for ids in partitions:
                shuffled[ids] = random.permutation(rook_z[ids])
            null[k] = moran(shuffled, ai, aj)
        exceeds = np.count_nonzero(null >= observed)
        primary.append({"field": field, "cells": nr, "rook_pairs": len(i), "isolates": n - nr,
                        "moran_i": observed, "exchangeability": "statewide" if len(partitions) == 1 else "within_outer_fold",
                        "permutations": permutations, "exceedances": exceeds, "p_positive": (1+exceeds)/(permutations+1),
                        "permuted_mean": null.mean(), "permuted_p025": np.quantile(null, .025),
                        "permuted_p975": np.quantile(null, .975)})
        z = raw - raw.mean()
        products = np.bincount(bin_id, weights=z[pairs[:, 0]] * z[pairs[:, 1]], minlength=len(upper))
        for b, high in enumerate(upper):
            lags.append({"field": field, "lower_km_exclusive": high/1000-10, "upper_km_inclusive": high/1000,
                         "mean_pair_distance_km": avg_km[b], "unique_pairs": counts[b],
                         "moran_i": (n / (z @ z)) * products[b] / counts[b]})
        for fold, ids in enumerate(by_fold, 1):
            keep_pair = (labels[i] == fold) & (labels[j] == fold)
            endpoints = np.unique(np.r_[i[keep_pair], j[keep_pair]])
            local_i = np.searchsorted(endpoints, i[keep_pair])
            local_j = np.searchsorted(endpoints, j[keep_pair])
            centered = raw[endpoints] - raw[endpoints].mean()
            within.append({"field": field, "outer_fold": fold, "fold_cells": len(ids), "connected_cells": len(endpoints),
                           "rook_pairs": len(local_i), "moran_i": moran(centered, local_i, local_j)})
    return {"moran_rook": pd.DataFrame(primary), "moran_distance_bands": pd.DataFrame(lags),
            "moran_within_fold": pd.DataFrame(within)}


def main():
    cells = load_cells()
    polygons = metric_polygons(cells)
    edges = rook_pairs(polygons)
    tables = geometry_audit(cells, polygons, edges)
    tables.update(autocorrelation(cells, edges))
    for name, table in tables.items():
        p = HERE / f"{name}.csv"
        tmp = p.with_suffix(".tmp")
        table.to_csv(tmp, index=False)
        tmp.replace(p)
    print(tables["moran_rook"][["field", "moran_i", "p_positive"]].to_string(index=False))
    print(tables["fold_distances"].query("fold == 'all'").to_string(index=False))


if __name__ == "__main__":
    main()
