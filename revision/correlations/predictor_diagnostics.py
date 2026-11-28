"""Reproduce the Pearson screen and calculate VIFs on the Missouri modeling cells."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from project import load_model_data


CONTINUOUS = {
    "elevation": "Elevation", "slope": "Slope", "northness": "Northness",
    "eastness": "Eastness", "canopy": "Canopy cover", "ndvi": "NDVI",
    "temperature": "Temperature", "precipitation": "Precipitation",
    "pdsi": "PDSI", "wind": "Wind speed", "road_distance": "Distance to roads",
    "population": "Population",
}
LEGEND = HERE.parent / "predictors/categorical_predictor_legends.csv"


def variance_inflation_factors(predictors):
    # Centering and scaling improve conditioning and preserve the intercept-based R².
    values = predictors.to_numpy(dtype=float)
    scaled = (values - values.mean(axis=0)) / values.std(axis=0)
    design = np.column_stack((np.ones(len(scaled)), scaled))
    if np.linalg.matrix_rank(design) != design.shape[1]:
        raise ValueError("The auxiliary regression design is rank deficient.")

    vifs = []
    for j in range(scaled.shape[1]):
        response = scaled[:, j]
        others = np.delete(design, j + 1, axis=1)
        coefficients = np.linalg.lstsq(others, response, rcond=None)[0]
        residual = response - others @ coefficients
        vifs.append((response @ response) / (residual @ residual))

    # For a full-rank, intercept-based design the inverse correlation matrix
    # provides a second calculation of every ordinary VIF.
    np.testing.assert_allclose(vifs, np.diag(np.linalg.inv(predictors.corr())), rtol=1e-10)
    return pd.Series(vifs, index=predictors.columns)


def main():
    _, predictors, _, _ = load_model_data()
    continuous = predictors[list(CONTINUOUS)]
    indicator_groups = {
        "landcover": predictors.filter(regex="^lc_"),
        "fbfm40": predictors.filter(regex="^fuel_"),
    }
    assert list(predictors) == list(continuous) + list(indicator_groups["landcover"]) + list(indicator_groups["fbfm40"])
    assert np.isfinite(predictors.to_numpy()).all() and (predictors.nunique() > 1).all()

    correlations = predictors.corr(method="pearson")
    np.testing.assert_allclose(correlations, np.corrcoef(predictors, rowvar=False), atol=1e-12)
    # These are the four pairs printed to three decimals by notebook cell 93.
    original = {
        ("slope", "canopy"): .831, ("canopy", "ndvi"): .801,
        ("temperature", "precipitation"): .808, ("precipitation", "pdsi"): .859,
    }
    screened = {}
    for i, left in enumerate(continuous):
        for right in continuous.columns[i + 1:]:
            r = correlations.loc[left, right]
            if abs(r) >= .80:
                screened[left, right] = round(r, 3)
    assert screened == original

    labels = dict(CONTINUOUS)
    counts = {}
    reference = []
    legend = pd.read_csv(LEGEND).set_index(["predictor", "code"])
    for group_name, indicators in indicator_groups.items():
        assert indicators.isin([0, 1]).all().all() and indicators.sum(axis=1).eq(1).all()
        frequency = indicators.sum()
        reference.append(frequency.idxmax())
        for feature, count in frequency.items():
            code = int(feature.split("_")[1])
            entry = legend.loc[(group_name, code)]
            assert int(entry.modeling_cells) == count
            labels[feature] = entry.label
            counts[feature] = int(count)

    vifs = pd.DataFrame(index=predictors.columns)
    vifs["label"] = pd.Series(labels)
    vifs["cells_in_class"] = pd.Series(counts, dtype="Int64")
    vifs["reference_for_vif"] = vifs.index.isin(reference)
    vifs["vif_continuous_only"] = variance_inflation_factors(continuous)
    vifs["vif_with_class_indicators"] = variance_inflation_factors(predictors.drop(columns=reference))
    correlations.to_csv(HERE / "pearson_correlations.csv", index_label="predictor", float_format="%.17g")
    vifs.to_csv(HERE / "variance_inflation_factors.csv", index_label="predictor", float_format="%.17g")
    print(f"{len(predictors):,} cells, {len(correlations)} predictors. VIF reference levels: {', '.join(reference)}.")


if __name__ == "__main__":
    main()
