"""Export the original CLIPSeg checkpoints on all test and validation images."""

import argparse
import csv
import gc
import hashlib
import json
import math
import platform
import time
import zipfile
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import torch

from determinism import configure_determinism
from schemas import ImageInput
from vision import TARGETS, VisionPredictor

PROJECT = Path(__file__).resolve().parent
CHECKPOINTS = {"resnet": 5, "swin": 8, "dino": 15}


def save_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def infer(backend, image):
    """Use only image bytes and distinguish the authorized empty-mask fallback."""
    backend.last_metadata = None
    backend.last_interval = None
    try:
        prediction = backend.predict(image)
        return prediction, backend.last_metadata, None, False
    except ValueError as error:
        if str(error) != "Empty food mask":
            raise
        # Reuse precisely the same weights and preprocessing; bypass only masking.
        segmenter = backend.segmenter
        backend.segmenter = None
        try:
            prediction = backend.predict(image)
            return prediction, backend.last_metadata, str(error), True
        finally:
            backend.segmenter = segmenter


def load_inputs():
    test_path = PROJECT / "data/nutrition5k-sift-full/manifest.json"
    validation_path = PROJECT / "data/nutrition5k-training/manifest.json"
    test = json.loads(test_path.read_text())
    validation = json.loads(validation_path.read_text())
    assert len(test["samples"]) == 507
    assert len(validation["validation"]) == 551
    mass = {}
    for cafe in (1, 2):
        path = PROJECT / f"data/nutrition5k/metadata/dish_metadata_cafe{cafe}.csv"
        with path.open() as stream:
            for row in csv.reader(stream):
                if row and row[0].startswith("dish_"):
                    mass[row[0]] = float(row[2])
    populations: dict[str, dict[str, Any]] = {}
    for name, path, samples in (
        ("test507", test_path, test["samples"]),
        ("validation551", validation_path, validation["validation"]),
    ):
        prepared = []
        for sample in samples:
            image = (path.parent / sample["image"]).resolve()
            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            if digest != sample["image_sha256"]:
                raise ValueError(f"Image checksum mismatch: {sample['id']}")
            target = dict(sample["target"], mass_g=mass[sample["id"]])
            assert set(target) == set(TARGETS)
            prepared.append({**sample, "image": str(image), "target": target})
        assert len({row["id"] for row in prepared}) == len(prepared)
        populations[name] = {
            "source_manifest": str(path.resolve()),
            "source_manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "samples": prepared,
        }
    assert not {s["id"] for s in populations["test507"]["samples"]} & {
        s["id"] for s in populations["validation551"]["samples"]
    }
    return populations


def flat_record(model, epoch, split, row):
    result = {
        "model": model,
        "checkpoint_epoch": epoch,
        "split": split,
        "id": row["id"],
        "status": row["status"],
        "used_unmasked_fallback": row["used_unmasked_fallback"],
        "error": row["error"],
    }
    for target in TARGETS:
        result[f"target_{target}"] = row["target"][target]
        for key in ("gaussian_mean", "gaussian_std"):
            result[f"{key}_{target}"] = row[key][target] if row[key] else None
    return result


def run_export(output, device):
    output.mkdir(parents=True, exist_ok=False)
    populations = load_inputs()
    payload = output / "share"
    payload.mkdir()
    provenance = {
        "created_at": datetime.now(UTC).isoformat(),
        "hostname": platform.node(),
        "device": device,
        "gpu_name": torch.cuda.get_device_name() if device.startswith("cuda") else None,
        "exporter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "dependencies": {
            name: version(name)
            for name in ("torch", "torchvision", "timm", "transformers", "pillow")
        },
        "populations": {
            name: {key: value for key, value in data.items() if key != "samples"}
            | {
                "n": len(data["samples"]),
                "sample_ids": [s["id"] for s in data["samples"]],
            }
            for name, data in populations.items()
        },
        "checkpoint_selection": "Original five-target standardized validation NLL; not the non-segmented Optuna sweep winners",
        "fallback_policy": "Explicitly authorized unmasked inference only when the original mask is empty; original strict failures also retained",
        "quantile_selection": "Not performed; teammate will select quantiles on validation",
        "checkpoints": {},
    }
    all_strict, all_fallback, summaries = [], [], []
    for model, expected_epoch in CHECKPOINTS.items():
        configure_determinism(42)
        training = PROJECT / f"runs/90709-{model}-clipseg-gaussian-exclude43"
        checkpoint = (training / "best.pt").resolve()
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert saved["epoch"] == expected_epoch
        assert saved["train_config"]["loss"] == "gaussian_nll"
        assert saved["train_config"]["segmentation"]["threshold"] == 0.05
        del saved
        training_config = json.loads((training / "config.json").read_text())
        training_ids = set(training_config["train_ids"])
        for data in populations.values():
            assert not training_ids & {sample["id"] for sample in data["samples"]}
        backend = VisionPredictor(checkpoint, device=device)
        provenance["checkpoints"][model] = {
            "path": str(checkpoint),
            "sha256": backend.config.checkpoint_sha256,
            "epoch": expected_epoch,
            "config": backend.config.model_dump(mode="json"),
            "training_manifest_sha256": training_config["manifest_sha256"],
            "training_count": training_config["train_count"],
            "training_validation_count": training_config["validation_count"],
            "validation_ids_excluded_at_training": sorted(
                {s["id"] for s in populations["validation551"]["samples"]}
                - set(training_config["validation_ids"])
            ),
        }
        for split, data in populations.items():
            folder = payload / model / split
            folder.mkdir(parents=True)
            strict, fallback = [], []
            started = time.monotonic()
            for index, sample in enumerate(data["samples"], 1):
                row = {
                    "id": sample["id"],
                    "image_sha256": sample["image_sha256"],
                    "target": sample["target"],
                    "status": "error",
                    "error": None,
                    "gaussian_mean": None,
                    "gaussian_std": None,
                    "used_unmasked_fallback": False,
                    "backend_metadata": None,
                }
                try:
                    _, metadata, mask_error, used_fallback = infer(
                        backend,
                        ImageInput(
                            data=Path(sample["image"]).read_bytes(),
                            media_type="image/png",
                        ),
                    )
                    for key in ("gaussian_mean", "gaussian_std"):
                        assert set(metadata[key]) == set(TARGETS)
                        assert all(
                            math.isfinite(value) for value in metadata[key].values()
                        )
                    assert all(value > 0 for value in metadata["gaussian_std"].values())
                    success = dict(
                        row,
                        status="ok",
                        gaussian_mean=metadata["gaussian_mean"],
                        gaussian_std=metadata["gaussian_std"],
                        backend_metadata=metadata,
                        used_unmasked_fallback=used_fallback,
                        strict_error=mask_error,
                    )
                    fallback.append(success)
                    strict.append(
                        dict(row, error=mask_error) if used_fallback else success
                    )
                except Exception as error:
                    failed = dict(row, error=f"{type(error).__name__}: {error}")
                    strict.append(failed)
                    fallback.append(failed)
                    print(f"ERROR {model}/{split}/{sample['id']}: {error}", flush=True)
                if index % 50 == 0 or index == len(data["samples"]):
                    save_json(folder / "predictions.json", strict)
                    save_json(folder / "predictions_with_fallback.json", fallback)
                    print(
                        f"{model}/{split}: {index}/{len(data['samples'])}", flush=True
                    )
            summary = {
                "model": model,
                "checkpoint_epoch": expected_epoch,
                "split": split,
                "n": len(strict),
                "strict_successes": sum(row["status"] == "ok" for row in strict),
                "strict_failures": sum(row["status"] != "ok" for row in strict),
                "unmasked_fallbacks": sum(
                    row["used_unmasked_fallback"] for row in fallback
                ),
                "successes_with_fallback": sum(
                    row["status"] == "ok" for row in fallback
                ),
                "failures_with_fallback": sum(
                    row["status"] != "ok" for row in fallback
                ),
                "seconds": time.monotonic() - started,
                "strict_failure_ids": [
                    row["id"] for row in strict if row["status"] != "ok"
                ],
            }
            save_json(folder / "summary.json", summary)
            summaries.append(summary)
            all_strict.extend(
                flat_record(model, expected_epoch, split, row) for row in strict
            )
            all_fallback.extend(
                flat_record(model, expected_epoch, split, row) for row in fallback
            )
            save_json(payload / "export-summary.json", summaries)
            print(json.dumps(summary), flush=True)
        del backend
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    assert len(all_strict) == len(all_fallback) == 3 * (507 + 551)
    for name, rows in (("strict", all_strict), ("with-fallback", all_fallback)):
        with (payload / f"all-gaussians-{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    save_json(payload / "checkpoint-provenance.json", provenance)
    (payload / "README.txt").write_text(
        "CLIPSeg prediction exports: original selected checkpoints\n"
        "ResNet epoch 5; Swin epoch 8; DINOv3 epoch 15.\n\n"
        "Each model has test507 and validation551 folders, preserving original manifest order.\n"
        "No 393-image or recipe-disjoint test filtering was applied. IDs and image hashes\n"
        "allow your own filtering. Test and validation contain no fitted training IDs.\n\n"
        "predictions.json: unchanged checkpoint behavior, with explicit error rows when\n"
        "CLIPSeg finds an empty food mask. Gaussian parameters are null for those rows.\n"
        "predictions_with_fallback.json: same outputs, except empty-mask cases use the\n"
        "original unmasked photo with the same encoder/heads/preprocessing. These are\n"
        "marked used_unmasked_fallback=true and retain strict_error. This changes the\n"
        "inference policy for those images; it is not the original strict pipeline.\n\n"
        "gaussian_mean and gaussian_std contain raw physical-unit parameters for calories,\n"
        "protein, carbs, fat, and mass. Std is ONE standard deviation, not variance or a\n"
        "95% half-width. Gaussian means may be negative. For deployed quantiles use\n"
        "max(0, mean + std * Normal.ppf(q)), consistent with the earlier task plots.\n\n"
        "The original training validation set was 545 images, excluding 6 empty-mask\n"
        "images from the original 551. All 551 IDs are included here; check summary\n"
        "files and fallback flags before validation quantile selection. No quantile was\n"
        "selected here. Do not silently drop failures or mix inference policies.\n\n"
        "These checkpoints used minimum five-target standardized validation NLL. They\n"
        "are the original CLIPSeg references, not the non-segmented Optuna winners.\n"
        "checkpoint-provenance.json records exact epochs, hashes, settings, populations,\n"
        "and excluded validation IDs. A Part 6 table's evaluation population cannot\n"
        "be inferred from checkpoint identity alone. No day-based re-split was performed.\n"
    )
    archive = output / "clipseg-test507-validation551.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(payload.rglob("*")):
            if path.is_file():
                bundle.write(path, arcname=path.relative_to(payload))
    with zipfile.ZipFile(archive) as bundle:
        assert bundle.testzip() is None
    if any(summary["failures_with_fallback"] for summary in summaries):
        raise RuntimeError(
            "Unexpected failures remain even with fallback; inspect export-summary.json"
        )
    print(f"COMPLETE: {archive}", flush=True)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run_export(args.output.resolve(), args.device)


if __name__ == "__main__":
    main()
