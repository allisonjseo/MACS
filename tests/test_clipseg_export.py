"""Check that export fallbacks preserve strict failures and restore segmentation."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from export_clipseg_predictions import flat_record, infer
from vision import TARGETS


def test_success_keeps_the_original_pipeline():
    metadata = {"gaussian_mean": {"calories_kcal": -2.0}}
    backend = SimpleNamespace(
        segmenter=object(), last_metadata=None, last_interval=None
    )

    def predict(image):
        backend.last_metadata = metadata
        return "prediction"

    backend.predict = Mock(side_effect=predict)
    segmenter = backend.segmenter
    assert infer(backend, "image") == ("prediction", metadata, None, False)
    assert backend.segmenter is segmenter
    backend.predict.assert_called_once_with("image")


def test_empty_mask_is_the_only_authorized_fallback():
    backend = SimpleNamespace(
        segmenter=object(), last_metadata=None, last_interval=None
    )
    segmenter = backend.segmenter

    def predict(image):
        if backend.segmenter is not None:
            raise ValueError("Empty food mask")
        backend.last_metadata = {"gaussian_std": {"calories_kcal": 3.0}}
        return "unmasked prediction"

    backend.predict = Mock(side_effect=predict)
    prediction, metadata, error, used_fallback = infer(backend, "image")
    assert prediction == "unmasked prediction"
    assert metadata["gaussian_std"]["calories_kcal"] == 3
    assert error == "Empty food mask" and used_fallback
    assert backend.segmenter is segmenter
    assert backend.predict.call_count == 2


@pytest.mark.parametrize("message", ["Invalid image", "Nonfinite logits"])
def test_other_errors_are_not_silently_bypassed(message):
    backend = SimpleNamespace(
        segmenter=object(), predict=Mock(side_effect=ValueError(message))
    )
    segmenter = backend.segmenter
    with pytest.raises(ValueError, match=message):
        infer(backend, "image")
    assert backend.segmenter is segmenter
    assert backend.predict.call_count == 1


def test_failed_unmasked_inference_still_restores_the_segmenter():
    backend = SimpleNamespace(
        segmenter=object(),
        predict=Mock(side_effect=[ValueError("Empty food mask"), RuntimeError("CUDA")]),
    )
    segmenter = backend.segmenter
    with pytest.raises(RuntimeError, match="CUDA"):
        infer(backend, "image")
    assert backend.segmenter is segmenter


def test_failed_rows_have_missing_parameters_rather_than_fake_zero_predictions():
    row = {
        "id": "dish_failed",
        "status": "error",
        "used_unmasked_fallback": False,
        "error": "Empty food mask",
        "target": dict.fromkeys(TARGETS, 1.0),
        "gaussian_mean": None,
        "gaussian_std": None,
    }
    flat = flat_record("dino", 15, "validation551", row)
    assert flat["status"] == "error"
    for target in TARGETS:
        assert flat[f"gaussian_mean_{target}"] is None
        assert flat[f"gaussian_std_{target}"] is None
