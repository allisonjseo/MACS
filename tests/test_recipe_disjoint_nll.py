"""Physical-unit calorie likelihood and raw Gaussian semantics."""

import math

import numpy as np
import pytest

pytest.importorskip("plotnine")
from score_recipe_disjoint import gaussian_nll


def test_full_gaussian_nll_uses_raw_mean_and_true_standard_deviation():
    expected = 0.5 * math.log(2 * math.pi) + math.log(2) + 0.125
    assert gaussian_nll([-1], [2], [0])[0] == pytest.approx(expected)
    assert gaussian_nll([0], [1], [0])[0] == pytest.approx(0.9189385332)


def test_physical_unit_change_adds_log_scale_jacobian():
    original = gaussian_nll([1, -2], [0.5, 3], [0, 5])
    rescaled = gaussian_nll([10, -20], [5, 30], [0, 50])
    assert np.allclose(rescaled, original + math.log(10))


@pytest.mark.parametrize(
    "mu,std,y",
    [
        ([], [], []),
        ([0], [0], [1]),
        ([0], [-1], [1]),
        ([0], [1], [float("nan")]),
        ([0, 1], [1], [1]),
    ],
)
def test_invalid_or_misaligned_gaussians_rejected(mu, std, y):
    with pytest.raises(ValueError):
        gaussian_nll(mu, std, y)
