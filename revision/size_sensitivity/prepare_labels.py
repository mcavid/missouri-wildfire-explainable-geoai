"""Rebuild cell labels from the source InFORM extract and its spatial audit."""
import sqlite3
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from project import load_model_data

AUDIT = HERE.parent / "inventory"

def outcomes(frame):
    # Use original GeoPackage acreages and the previously verified spatial join.
    database = (ROOT / "data/InFORM_FireOccurrence_MO.gpkg").as_uri() + "?mode=ro"
    with sqlite3.connect(database, uri=True) as connection:
        records = pd.read_sql_query(
            """SELECT OBJECTID, UniqueFireIdentifier, IncidentSize FROM Incidents
               WHERE CalendarYear BETWEEN 2021 AND 2025
                 AND IncidentTypeCategory = 'WF' AND POOState = 'US-MO'""", connection)
    assignments = pd.read_csv(AUDIT / "selected_record_assignments.csv",
                              usecols=["OBJECTID", "grid_id"], dtype={"grid_id": "Int64"})
    records = records.merge(assignments, on="OBJECTID", how="outer", validate="one_to_one",
                            indicator=True)
    assert len(records) == 11434 and records._merge.eq("both").all()
    assigned = records.dropna(subset=["grid_id"])
    assert len(assigned) == 11369 and assigned.grid_id.isin(frame.grid_id).all()
    per_cell = assigned.groupby("grid_id").size().reindex(frame.grid_id, fill_value=0)
    np.testing.assert_array_equal(per_cell, frame.fire_count)

    size = records.IncidentSize
    assert not size.lt(0).any()
    all_records = pd.Series(True, index=records.index)
    masks = {"any_size": all_records, "ge1_acre": size.ge(1), "ge10_acres": size.ge(10)}
    repeats = records[records.UniqueFireIdentifier.notna() &
                      records.UniqueFireIdentifier.duplicated(keep=False)]
    # For the conservative check use the smaller size only within audited repeated IDs.
    assert repeats.groupby("UniqueFireIdentifier").size().to_dict() == {
        "2024-MOMOS-000037": 2, "2025-MOMTF-000429": 2}
    assert repeats.groupby("UniqueFireIdentifier").grid_id.nunique().eq(1).all()
    lower_size = size.copy()
    lower_size.loc[repeats.index] = repeats.groupby("UniqueFireIdentifier").IncidentSize.transform("min")
    masks["ge10_lower_duplicate_size"] = lower_size.ge(10)

    labels, totals = {}, []
    expected = pd.read_csv(AUDIT / "fire_size_threshold_feasibility.csv").set_index("scenario")
    audit_names = {"any_size": "baseline_all_sizes", "ge1_acre": "IncidentSize_ge_1_acres",
                   "ge10_acres": "IncidentSize_ge_10_acres"}
    missing_cells = frame.grid_id.isin(assigned[assigned.IncidentSize.isna()].grid_id)
    for name, eligible in masks.items():
        selected = records.loc[eligible]
        mapped = selected.dropna(subset=["grid_id"])
        present = frame.grid_id.isin(mapped.grid_id).to_numpy()
        labels[name] = present.astype(int)
        if name in audit_names:
            row = expected.loc[audit_names[name]]
            np.testing.assert_array_equal([len(selected), len(mapped), present.sum()],
                                          row[["selected_records_retained", "assigned_records_retained",
                                               "positive_grid_cells"]].to_numpy(int))
        totals.append({"outcome": name, "eligible_records": len(selected), "assigned_records": len(mapped),
                       "positive_cells": present.sum(), "no_qualifying_report_cells": (~present).sum(),
                       "positive_fraction": present.mean(), "positive_blocks": frame.loc[present, "block_id"].nunique(),
                       "size_null_selected": size.isna().sum(), "size_zero_selected": size.eq(0).sum(),
                       "additional_positive_cells_if_all_null_sizes_qualify": (missing_cells & ~present).sum()})
    np.testing.assert_array_equal(labels["any_size"], frame.fire_presence)
    return labels, pd.DataFrame(totals)


if __name__ == "__main__":
    frame, _, _, _ = load_model_data()
    labels, totals = outcomes(frame)
    pd.DataFrame({"grid_id": frame.grid_id, **labels}).to_csv(HERE / "cell_size_labels.csv", index=False)
    totals.to_csv(HERE / "label_counts.csv", index=False)
