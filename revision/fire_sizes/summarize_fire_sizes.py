"""Reproduce Section 3.1 fire counts per cell and incident sizes per report."""
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ASSIGNMENTS = ROOT / "revision/inventory/selected_record_assignments.csv"
SIZE_BANDS = ["0 < acres < 1", "1 <= acres < 10", "10 <= acres < 100",
              "100 <= acres < 1000", "acres >= 1000"]


def distribution(population, unit, all_values, summarized):
    quantiles = summarized.quantile([0.25, 0.50, 0.75, 0.90, 0.95, 0.99],
                                   interpolation="linear")
    return {
        "population": population, "unit": unit, "population_n": len(all_values),
        "n_summarized": len(summarized), "zeros_in_population": all_values.eq(0).sum(),
        "missing_in_population": all_values.isna().sum(), "minimum": summarized.min(),
        "p25": quantiles[0.25], "median": quantiles[0.50], "p75": quantiles[0.75],
        "p90": quantiles[0.90], "p95": quantiles[0.95], "p99": quantiles[0.99],
        "maximum": summarized.max(), "mean": summarized.mean(),
    }


def size_frequencies(population, sizes, positive):
    bands = pd.cut(positive, [0, 1, 10, 100, 1000, np.inf], right=False, labels=SIZE_BANDS)
    counts = bands.value_counts(sort=False)
    assert counts.sum() == len(positive)
    rows = []
    for band, count in [("missing", sizes.isna().sum()), ("zero", sizes.eq(0).sum()), *counts.items()]:
        rows.append({
            "population": population, "reported_size_band": band, "reports": count,
            "percent_of_all_reports": 100 * count / len(sizes),
            "percent_of_positive_sizes": 100 * count / len(positive) if band in SIZE_BANDS else None,
        })
    assert sum(row["reports"] for row in rows) == len(sizes)
    return rows


def main():
    inventory = ROOT / "data/InFORM_FireOccurrence_MO.gpkg"
    with sqlite3.connect(inventory.as_uri() + "?mode=ro", uri=True) as db:
        records = pd.read_sql_query(
            """SELECT OBJECTID, IncidentSize, FinalAcres FROM Incidents
               WHERE IncidentTypeCategory = 'WF' AND POOState = 'US-MO'
                 AND CalendarYear BETWEEN 2021 AND 2025""", db)
    assignments = pd.read_csv(ASSIGNMENTS, usecols=["OBJECTID", "grid_id", "IncidentSize"],
                              dtype={"grid_id": "Int64"}, float_precision="round_trip")
    linked = records.merge(assignments.rename(columns={"IncidentSize": "audited_size"}),
                           on="OBJECTID", how="outer", validate="one_to_one", indicator=True)
    assert len(linked) == 11_434 and linked["_merge"].eq("both").all()
    np.testing.assert_allclose(linked.IncidentSize, linked.audited_size, rtol=0, atol=0, equal_nan=True)
    known_sizes = linked.IncidentSize.dropna()
    assert np.isfinite(known_sizes).all() and known_sizes.ge(0).all()
    assert linked.FinalAcres.isna().all()

    assigned = linked.dropna(subset=["grid_id"])
    grid = pd.read_csv(ROOT / "data/missouri_wildfire_model_encoded.csv",
                       usecols=["grid_id", "fire_count", "fire_presence"]).set_index("grid_id")
    assert len(assigned) == 11_369 and grid.index.is_unique and len(grid) == 7_229
    assert assigned.grid_id.isin(grid.index).all()
    counts = assigned.groupby("grid_id").size().reindex(grid.index, fill_value=0)
    np.testing.assert_array_equal(counts, grid.fire_count)
    np.testing.assert_array_equal(counts.gt(0), grid.fire_presence)

    summaries = [distribution("retained_grid_cells", "wildfire reports per 5-km cell", counts, counts)]
    frequencies = []
    for population, sizes in [("grid_assigned_reports", assigned.IncidentSize),
                              ("all_selected_reports", linked.IncidentSize)]:
        positive = sizes[sizes.gt(0)]
        summaries.append(distribution(population, "acres per positive-size report", sizes, positive))
        frequencies.extend(size_frequencies(population, sizes, positive))

    pd.DataFrame(summaries).to_csv(HERE / "occurrence_distribution_summary.csv",
                                   index=False, float_format="%.12g")
    pd.DataFrame(frequencies).to_csv(HERE / "reported_size_frequencies.csv",
                                     index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
