"""Validation-only empirical risk constraints for the CLIPSeg export evaluation."""

import numpy as np
import pytest

from evaluate_clipseg_exports import select_quantile


def test_empirical_ten_percent_constraint():
    truth = np.arange(1, 11, dtype=float)
    result = select_quantile(truth, np.zeros(10), np.full(10, 10.0))
    estimates = np.maximum(0, 10 * result["z"])
    assert result["allowed_underestimates"] == 1
    assert (estimates < truth).sum() == result["underestimates"] == 1
    assert 0 < result["q"] < 1


def test_ties_can_make_underestimation_strictly_less_than_the_limit():
    truth = np.array([10, 10, 20, 20], dtype=float)
    result = select_quantile(truth, np.zeros(4), np.full(4, 100.0), 0.25)
    assert result["allowed_underestimates"] == 1
    assert result["underestimates"] == 0


def test_zero_calorie_dishes_are_not_dropped_from_the_denominator():
    result = select_quantile([0, 0, 1, 2, 3], [0] * 5, [10] * 5, 0.2)
    assert result["allowed_underestimates"] == 1
    assert result["underestimates"] == 1


@pytest.mark.parametrize("bad_std", [0, -1, float("nan")])
def test_invalid_standard_deviations_are_rejected(bad_std):
    with pytest.raises(ValueError):
        select_quantile([1], [1], [bad_std])
