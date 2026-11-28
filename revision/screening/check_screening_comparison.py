"""Compare a fixed screening budget within each saved baseline RF test fold."""

import csv
from collections import defaultdict
from pathlib import Path


OUT = Path(__file__).resolve().parent
INPUTS = OUT.parents[1] / "results" / "reproducibility"


def summarize_fold(design, fold, cells):
    ranked = sorted(cells, key=lambda row: (-row[0], row[1]))
    budget = round(len(ranked) / 5)
    cutoff = ranked[budget - 1][0]
    above = [label for score, _, label in ranked if score > cutoff]
    tied = [label for score, _, label in ranked if score == cutoff]
    remaining = budget - len(above)
    return {
        "design": design,
        "fold": fold,
        "test_cells": len(ranked),
        "test_positive": sum(x[2] for x in ranked),
        "selected": budget,
        "score_cutoff": cutoff,
        "selected_positive": sum(x[2] for x in ranked[:budget]),
        "min_positive_over_ties": sum(above) + max(0, remaining - tied.count(0)),
        "max_positive_over_ties": sum(above) + min(remaining, sum(tied)),
    }


def main():
    results = []
    inventories = []
    for design in ("rf_random", "rf_grouped_baseline"):
        folds = defaultdict(list)
        labels = {}
        with (INPUTS / f"{design}_oof_predictions.csv").open() as source:
            for row in csv.DictReader(source):
                grid_id, label = int(row["grid_id"]), int(row["fire_presence"])
                assert grid_id not in labels and label in (0, 1)
                labels[grid_id] = label
                folds[int(row["fold"])].append((float(row["oof_probability"]), grid_id, label))
        assert len(folds) == 5 and len(labels) == 7229 and sum(labels.values()) == 2988
        inventories.append(labels)
        results.extend(summarize_fold(design, fold, cells) for fold, cells in sorted(folds.items()))
    assert inventories[0] == inventories[1]
    with (OUT / "screening_by_fold.csv").open("w", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
