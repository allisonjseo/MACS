import numpy as np
import pandas as pd
import pytest

from plot_combined_tradeoff import IMPORTED, load_baselines, verify_aggregate
from task_plots import quantile_sweep


def baseline_inputs():
    population = {
        "samples": [
            {"id": "dish-a", "target": {"calories_kcal": 100.0}},
            {"id": "dish-b", "target": {"calories_kcal": 200.0}},
        ]
    }
    data = pd.DataFrame(
        {"image_id": ["dish-b", "dish-a"], "true_calories_kcal": [200.0, 100.0]}
    )
    for prefix in IMPORTED:
        data[f"{prefix}_mean_kcal"] = [180.0, 120.0]
        data[f"{prefix}_sigma_kcal"] = [30.0, 10.0]
    return population, data


def test_import_matches_by_id_in_manifest_order(tmp_path):
    population, data = baseline_inputs()
    path = tmp_path / "predictions.csv"
    data.to_csv(path, index=False)
    loaded = load_baselines(path, population)
    assert loaded.index.tolist() == ["dish-a", "dish-b"]
    assert loaded.resnet_mean_kcal.tolist() == [120.0, 180.0]


@pytest.mark.parametrize("error", ["id", "duplicate", "truth", "zero_std", "nan"])
def test_import_rejects_incompatible_predictions(tmp_path, error):
    population, data = baseline_inputs()
    column, value = {
        "id": ("image_id", "unknown-dish"),
        "duplicate": ("image_id", "dish-a"),
        "truth": ("true_calories_kcal", 201.0),
        "zero_std": ("resnet_sigma_kcal", 0.0),
        "nan": ("sift_mean_kcal", np.nan),
    }[error]
    data.loc[0, column] = value
    path = tmp_path / "predictions.csv"
    data.to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_baselines(path, population)


def test_aggregate_check_detects_uncertainty_convention_mismatch(tmp_path):
    _, data = baseline_inputs()
    curves = []
    for prefix, (_, model) in IMPORTED.items():
        curve = quantile_sweep(
            data[f"{prefix}_mean_kcal"],
            data[f"{prefix}_sigma_kcal"],
            data.true_calories_kcal,
            np.array([0.5, 0.95]),
        ).rename(columns={"q": "quantile"})
        curve["model"] = model
        curves.append(curve)
    path = tmp_path / "curves.csv"
    pd.concat(curves).to_csv(path, index=False)
    checks = verify_aggregate(data, path)
    assert len(checks) == 4
    assert all(check["max_p_under_error"] == 0 for check in checks.values())
    data["resnet_sigma_kcal"] *= 1.959963984540054
    with pytest.raises(ValueError, match="as stds"):
        verify_aggregate(data, path)
