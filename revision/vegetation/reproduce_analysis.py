"""Summarize preserved RF SHAP attributions.

Reads the existing cache only: no model loading, fitting, prediction, or SHAP
recalculation. Run from any directory; --project-root may override discovery.
Dependencies: numpy and pandas. CSVs and metadata are deterministic.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd


NLCD = {
    11: "Open water", 12: "Perennial ice/snow", 21: "Developed, open space",
    22: "Developed, low intensity", 23: "Developed, medium intensity",
    24: "Developed, high intensity", 31: "Barren land (rock/sand/clay)",
    41: "Deciduous forest", 42: "Evergreen forest", 43: "Mixed forest",
    52: "Shrub/scrub", 71: "Grassland/herbaceous", 81: "Pasture/hay",
    82: "Cultivated crops", 90: "Woody wetlands",
    95: "Emergent herbaceous wetlands",
}
FUEL = {
    91: "NB1: Urban/developed", 93: "NB3: Agricultural", 98: "NB8: Open water",
    102: "GR2: Low-load, dry-climate grass",
    103: "GR3: Low-load, very coarse, humid-climate grass",
    182: "TL2: Low-load broadleaf litter", 185: "TL5: High-load conifer litter",
    186: "TL6: Moderate-load broadleaf litter", 188: "TL8: Long-needle litter",
    189: "TL9: Very-high-load broadleaf litter",
}
DEFAULT_OUTPUT = "revision/vegetation"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def discover_root() -> Path:
    for candidate in Path(__file__).resolve().parents:
        if (candidate / "results/reproducibility/rf_shap_values.npz").is_file():
            return candidate
    raise ValueError("Use --project-root to specify the analysis directory.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    root = (args.project_root or discover_root()).resolve()
    output = (args.output_dir or root / DEFAULT_OUTPUT).resolve()
    paths = {
        "cache": root / "results/reproducibility/rf_shap_values.npz",
        "cache_metadata": root / "results/reproducibility/rf_shap_metadata.json",
        "encoded": root / "data/missouri_wildfire_model_encoded.csv",
        "importance": root / "results/rf_shap_importance.csv",
        "model_checksum_only": root / "models/random_forest_wildfire_5km.joblib",
        "landcover": root / "revision/land_cover/nlcd_class_areas.csv",
        "monthly": root / "results/monthly_wildfire_distribution_2021_2025.csv",
    }
    before = {str(p.relative_to(root)): sha256(p) for p in paths.values()}
    metadata = json.loads(paths["cache_metadata"].read_text())
    for name, expected in metadata["input_sha256"].items():
        require(before[name] == expected, f"Input hash changed: {name}")
    require(before[str(paths["cache"].relative_to(root))] == metadata["output_sha256"],
            "SHAP cache checksum differs from recorded checksum.")
    require(metadata["classes"] == [0, 1] and metadata["interpreted_class"] == 1,
            "Unexpected interpreted class.")

    frame = pd.read_csv(paths["encoded"])
    original_importance = pd.read_csv(paths["importance"]).set_index("feature")
    with np.load(paths["cache"], allow_pickle=False) as cache:
        names = cache["feature_names"].tolist()
        X, values = cache["X"].copy(), cache["shap_class1"].copy()
        require(names == metadata["features"], "Predictor order differs from metadata.")
        require(X.shape == values.shape == (7229, 33), "Unexpected array dimensions.")
        require(np.array_equal(frame[names].to_numpy(), X), "Encoded values differ.")
        require(np.array_equal(frame.grid_id.to_numpy(), cache["grid_id"]),
                "Grid ID order differs.")
        require(np.array_equal(values, cache["shap_values"][:, :, 1]),
                "Class-1 arrays differ.")
        require(np.array_equal(cache["expected_value"],
                               metadata["resolved_explainer"]["expected_value"]),
                "Base values differ.")
        residual = cache["expected_value"][1] + values.sum(axis=1) - cache["class1_prediction"]
    require(np.isfinite(X).all() and np.isfinite(values).all(), "Nonfinite entries.")
    require(frame.grid_id.is_unique, "Duplicate modeling IDs.")
    additivity_error = float(np.abs(residual).max())
    require(additivity_error < 1e-10, "SHAP does not reconstruct cached RF scores.")
    importance = np.abs(values).mean(axis=0)
    importance_error = float(np.max(np.abs(
        importance - original_importance.loc[names, "mean_abs_shap"].to_numpy())))
    require(importance_error < 1e-10, "Importance differs from preserved results.")
    ranks = pd.Series(importance, index=names).rank(ascending=False, method="min")
    data = pd.DataFrame(X, columns=names)
    shap = pd.DataFrame(values, columns=names)
    output.mkdir(parents=True, exist_ok=True)
    csv_names = []

    def save(table: pd.DataFrame, name: str, index: bool = False) -> None:
        table.to_csv(output / name, index=index, float_format="%.15g")
        csv_names.append(name)

    summary = pd.DataFrame({
        "feature": names, "global_mean_abs_shap": importance,
        "global_importance_rank": [int(ranks[n]) for n in names],
        "global_mean_signed_shap": values.mean(axis=0),
        "minimum_shap": values.min(axis=0), "maximum_shap": values.max(axis=0),
        "spearman_predictor_vs_own_shap": [
            data[n].rank().corr(shap[n].rank()) for n in names],
    })
    save(summary.sort_values("global_importance_rank"), "feature_shap_summary.csv")

    def indicators(prefix: str, labels: dict) -> pd.DataFrame:
        selected = [n for n in names if n.startswith(prefix)]
        array = data[selected].to_numpy()
        require(np.isin(array, [0, 1]).all(), f"Nonbinary {prefix} indicators.")
        require(np.all(array.sum(axis=1) == 1), f"{prefix} one-hot row sums differ from 1.")
        rows = []
        for n in selected:
            present = data[n] == 1
            v = shap.loc[present, n]
            rows.append({
                "feature": n, "code": int(n.split("_")[1]),
                "class_name": labels[int(n.split("_")[1])],
                "cells_present": int(present.sum()),
                "percent_modeling_cells": float(100 * present.mean()),
                "mean_shap_when_present": v.mean(),
                "median_shap_when_present": v.median(),
                "q25_shap_when_present": v.quantile(.25),
                "q75_shap_when_present": v.quantile(.75),
                "percent_positive_shap_when_present": float(100 * (v > 0).mean()),
                "mean_shap_when_absent": shap.loc[~present, n].mean(),
                "global_mean_abs_shap": float(importance[names.index(n)]),
                "global_importance_rank": int(ranks[n]),
            })
        return pd.DataFrame(rows)

    lc = indicators("lc_", NLCD)
    save(lc, "landcover_indicator_shap.csv")
    save(indicators("fuel_", FUEL), "fuel_indicator_shap.csv")
    bins = pd.qcut(data.canopy, 10, labels=False)
    deciles = []
    for decile in sorted(bins.unique()):
        mask = bins == decile
        v = shap.loc[mask, "canopy"]
        deciles.append({
            "canopy_decile": int(decile + 1), "cells": int(mask.sum()),
            "canopy_minimum_stored_value": data.loc[mask, "canopy"].min(),
            "canopy_maximum_stored_value": data.loc[mask, "canopy"].max(),
            "mean_shap": v.mean(), "median_shap": v.median(),
            "q25_shap": v.quantile(.25), "q75_shap": v.quantile(.75),
            "percent_positive_shap": float(100 * (v > 0).mean()),
        })
    require(sum(d["cells"] for d in deciles) == len(frame), "Decile counts differ.")
    save(pd.DataFrame(deciles), "canopy_decile_summaries.csv")

    # Rank correlation avoids an extra SciPy dependency; ties receive average ranks.
    save(data.rank().corr(method="pearson"), "predictor_spearman_correlations.csv", index=True)
    areas = pd.read_csv(paths["landcover"])
    classes = areas.loc[areas.row_type == "NLCD class",
                        ["nlcd_code", "land_cover_class", "area_km2", "percent_missouri_area"]].copy()
    classes["dominant_5km_cells"] = classes.nlcd_code.map(lc.set_index("code").cells_present).fillna(0).astype(int)
    classes["percent_modeling_cells"] = 100 * classes.dominant_5km_cells / len(frame)
    classes["represented_as_model_indicator"] = classes.nlcd_code.isin(lc.code)
    require(classes.dominant_5km_cells.sum() == len(frame), "Land-cover totals differ.")
    require(np.isclose(areas.percent_missouri_area.sum(), 100, atol=1e-7),
            "Statewide area percentages, including coverage accounting, do not sum to 100.")
    require(int(classes.loc[classes.nlcd_code == 71, "dominant_5km_cells"].iloc[0]) == 0,
            "Grassland is present as a dominant class; revise interpretation.")
    save(classes, "landcover_representation.csv")

    monthly = pd.read_csv(paths["monthly"])
    require(sorted(monthly.month.tolist()) == list(range(1, 13)), "Unexpected months.")
    require(int(monthly.fires.sum()) == 11434, "Selected inventory total differs.")
    seasons = []
    for label, month_set in [("January–March", [1, 2, 3]),
                             ("April–October", list(range(4, 11))),
                             ("November–December", [11, 12])]:
        count = int(monthly.loc[monthly.month.isin(month_set), "fires"].sum())
        seasons.append({"period": label, "selected_inventory_records": count,
                        "denominator_selected_records": 11434,
                        "percent_selected_inventory": 100 * count / 11434})
    require(sum(s["selected_inventory_records"] for s in seasons) == 11434,
            "Seasonal totals differ.")
    save(pd.DataFrame(seasons), "seasonality_summary.csv")

    after = {str(p.relative_to(root)): sha256(p) for p in paths.values()}
    require(before == after, "A research input changed during the audit.")
    audit = {
        "reviewer": 1, "comment": 12,
        "method": "Descriptive summaries of preserved class-1 full-data RF SHAP cache",
        "model_fitted": False, "model_loaded": False, "shap_recomputed": False,
        "rows": len(frame), "features": len(names),
        "class_definition": metadata["class_definition"],
        "shap_settings_from_cache_metadata": metadata["resolved_explainer"],
        "attribution_units": "Additive contributions to RF class-1 score; calibration is not asserted",
        "canopy_units": "Preserved predictor scale; no unit conversion or ecological threshold inference",
        "maximum_cached_additivity_error": additivity_error,
        "maximum_original_importance_difference": importance_error,
        "checks": {
            "recorded_input_and_cache_hashes_match": True,
            "encoded_values_ids_and_feature_order_match": True,
            "arrays_finite": True, "model_ids_unique": True,
            "landcover_and_fuel_onehot_each_sum_to_one": True,
            "canopy_deciles_partition_all_cells": True,
            "landcover_counts_sum_to_7229": True,
            "state_area_percentages_including_nodata_sum_to_100": True,
            "monthly_counts_sum_to_11434": True,
            "research_inputs_unchanged": before == after,
        },
        "input_sha256": before,
        "analysis_script_sha256": sha256(Path(__file__)),
        "output_csv_sha256": {name: sha256(output / name) for name in csv_names},
        "environment": {"python": platform.python_version(),
                        "numpy": np.__version__, "pandas": pd.__version__},
    }
    (output / "attribution_audit_metadata.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({"output": str(output), "csv_tables": len(csv_names),
                      "rows": len(frame), "features": len(names),
                      "maximum_cached_additivity_error": additivity_error,
                      "maximum_original_importance_difference": importance_error,
                      "research_inputs_unchanged": True}, indent=2))


if __name__ == "__main__":
    main()
