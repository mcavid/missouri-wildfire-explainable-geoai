"""Prepare the Section 3.3 table from the final Random Forest's saved class-1 SHAP values."""
import sys
from decimal import Decimal
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REVIEWS = HERE.parent
ROOT = REVIEWS.parent
sys.path.insert(0, str(ROOT / "scripts"))
from make_publication_figures import checked_shap

LABELS = REVIEWS / "correlations/variance_inflation_factors.csv"
AUDIT = REVIEWS / "vegetation/feature_shap_summary.csv"


def predictor_label(key, label):
    if key.startswith("lc_"):
        return f"{label} (NLCD {key[3:]})"
    if key.startswith("fuel_"):
        abbreviation, description = label.split(" · ")
        return f"{description} ({abbreviation}, fuel {key[5:]})"
    return label


def summary():
    # Use the Figure 4 inputs and its integrity checks. This table needs only the saved explanation.
    for name in ("rf_shap_values.npz", "rf_shap_metadata.json"):
        path = ROOT / "results/reproducibility" / name
        if not path.is_file():
            raise FileNotFoundError(path)
    predictors, values, metadata, cache_path, _ = checked_shap()
    with np.load(cache_path, allow_pickle=False) as cache:
        np.testing.assert_array_equal(values, cache["shap_values"][:, :, 1])
        base = cache["expected_value"][1]
        np.testing.assert_allclose(base + values.sum(axis=1), cache["class1_prediction"],
                                   atol=1e-10, rtol=0)
    assert metadata["interpreted_class"] == 1 and np.isfinite(values).all()
    labels = pd.read_csv(LABELS).set_index("predictor")["label"]
    assert labels.index.is_unique and set(labels.index) == set(predictors.columns)
    stats = pd.DataFrame({
        "feature": predictors.columns,
        "predictor": [predictor_label(key, labels.loc[key]) for key in predictors.columns],
        "n_cells": len(values),
        "mean_abs_shap": np.abs(values).mean(axis=0),
        "mean_signed_shap": values.mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False, kind="stable", ignore_index=True)
    stats.insert(0, "rank", np.arange(1, len(stats) + 1))

    original = pd.read_csv(ROOT / "results/rf_shap_importance.csv", float_precision="round_trip")
    prior = pd.read_csv(AUDIT, float_precision="round_trip").set_index("feature").loc[stats.feature]
    np.testing.assert_array_equal(stats.feature, original.feature)
    np.testing.assert_array_equal(stats["rank"], prior.global_importance_rank)
    np.testing.assert_allclose(stats.mean_abs_shap, original.mean_abs_shap, atol=1e-14, rtol=0)
    np.testing.assert_allclose(stats.mean_signed_shap, prior.global_mean_signed_shap, atol=1e-14, rtol=0)
    return stats


if __name__ == "__main__":
    summary().to_csv(HERE / "mean_shap_contributions.csv", index=False, float_format="%.17g")
