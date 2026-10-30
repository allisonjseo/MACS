"""Shared test-population identity and Luna interval interpretation."""

import hashlib
import json

import numpy as np
import pytest

pytest.importorskip("plotnine")
from plot_recipe_luna import NORMAL_95_Z, luna_gaussian_std, matched_luna
from task_plots import quantile_sweep


def test_luna_half_width_is_not_used_as_a_standard_deviation():
    std = luna_gaussian_std([NORMAL_95_Z * 10])
    assert np.allclose(std, [10])
    point = quantile_sweep([100], std, [0], [0.95])
    assert point.iloc[0]["mean_over_kcal"] == pytest.approx(116.4485362695)


@pytest.mark.parametrize("value", [0, -1, float("nan")])
def test_degenerate_luna_gaussian_approximation_is_rejected(value):
    with pytest.raises(ValueError, match="positive interval"):
        luna_gaussian_std([value])


def test_shared_cohort_preserves_clean_order_and_requires_same_pixels_and_labels(
    tmp_path,
):
    def sample(key, calories):
        return {
            "id": key,
            "image_sha256": key * 64,
            "target": {"calories_kcal": calories},
        }

    samples = [sample("a", 10), sample("b", 20), sample("c", 30)]
    source = tmp_path / "source.json"
    source.write_text(
        json.dumps({"n": 3, "samples": samples, "missing_overhead_images": []})
    )
    clean = tmp_path / "clean.json"
    selected = [samples[2], samples[1], sample("d", 40)]
    clean.write_text(json.dumps({"n": 3, "samples": selected}))
    run = tmp_path / "luna"
    run.mkdir()
    (run / "config.json").write_text(
        json.dumps(
            {
                "manifest_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "predictor": {},
            }
        )
    )
    (run / "predictions.json").write_text(
        json.dumps(
            [
                {
                    "id": s["id"],
                    "target": s["target"],
                    "status": "ok",
                    "prediction": {
                        "mean": {"calories_kcal": 25},
                        "sigma": {"calories_kcal": 10},
                    },
                }
                for s in samples
            ]
        )
    )
    ids, labels, means, half_widths, _ = matched_luna(clean, source, run)
    assert ids == ["c", "b"]
    assert labels.tolist() == [30, 20]
    assert means.tolist() == [25, 25] and half_widths.tolist() == [10, 10]
    selected[0] = {**selected[0], "image_sha256": "0" * 64}
    clean.write_text(json.dumps({"n": 3, "samples": selected}))
    with pytest.raises(ValueError, match="identity or labels"):
        matched_luna(clean, source, run)
