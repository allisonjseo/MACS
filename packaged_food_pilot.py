"""Prepare a portable nine-image pilot and evaluate existing SIFT/CLIPSeg models."""

import argparse
import csv
import gc
import hashlib
import json
import math
import shutil
import socket
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean

PROJECT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = PROJECT / "pilot/packaged-meals-20261119-corrected-servings"
DISHES = [
    (
        "mac-and-cheese",
        "mac and cheese",
        "Macaroni and cheese",
        "B005ECO3H0",
        220,
        7,
        43,
        2.5,
    ),
    ("chicken-pot-pie", "pot pie", "Chicken pot pie", "B000YG3GYW", 610, 17, 57, 34),
    (
        "general-tsos-chicken",
        "general tso",
        "General Tso's chicken",
        "B08VZP7LMY",
        240,
        14,
        12,
        8,
    ),
]
FIELDS = ("calories_kcal", "protein_g", "carbs_g", "fat_g")
EPOCHS = {"resnet": 5, "swin": 8, "dino": 15}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def archive(folder, path):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for file in sorted(folder.rglob("*")):
            if file.is_file():
                bundle.write(file, file.relative_to(folder))
    with zipfile.ZipFile(path) as bundle:
        assert bundle.testzip() is None


def portion_nutrition_text(servings):
    lines = [
        "NUTRITION TOTALS FOR THE COMPLETE PICTURED PORTION",
        "These are the evaluation labels to use for each photo.",
        "General Tso's contains four servings; the other foods contain one.",
        "",
    ]
    for group, _, name, asin, *values in DISHES:
        lines.extend(
            [
                name,
                f"Source: https://www.amazon.com/dp/{asin}",
                f"Servings pictured: {servings[group]}",
            ]
        )
        for field, value in zip(FIELDS, values, strict=True):
            lines.append(f"{field}: {value * servings[group]:g}")
        lines.append("")
    lines.extend(
        [
            "Units: calories_kcal in kcal; protein_g, carbs_g and fat_g in grams.",
            "General Tso's source transcription implies 52 g sugars but 48 g total carbs",
            "for the pictured portion; this source inconsistency has not been corrected.",
            "The complete original label transcription is retained in raw_data/metadata.txt",
            "in the repository. This shared file contains pictured-portion totals only.",
        ]
    )
    return "\n".join(lines) + "\n"


def prepare(output):
    from PIL import Image

    share = output / "share"
    share.mkdir(parents=True, exist_ok=False)
    source = PROJECT / "raw_data"
    shutil.copy2(source / "servings.json", share / "servings.json")
    servings_info = json.loads((source / "servings.json").read_text())
    servings = servings_info["servings_per_photo"]
    assert set(servings) == {dish[0] for dish in DISHES}
    (share / "nutrition-source.txt").write_text(portion_nutrition_text(servings))
    samples, mappings, dishes = [], [], []
    for group, directory, name, asin, *values in DISHES:
        per_serving = dict(zip(FIELDS, map(float, values), strict=True))
        assert servings[group] > 0
        target = {key: value * servings[group] for key, value in per_serving.items()}
        files = sorted((source / directory).glob("*.jpg"))
        assert len(files) == 3, (directory, len(files))
        dishes.append(
            {
                "group_id": group,
                "dish_name": name,
                "amazon_url": f"https://www.amazon.com/dp/{asin}",
                **target,
                "target_status": "user_supplied_portion_totals",
                "serving_size_g": "not_supplied",
                "pictured_servings": servings[group],
                "notes": "Portion source transcription implies 48 g total carbs but 52 g sugars; values preserved."
                if group == "general-tsos-chicken"
                else "User confirmed one serving per photo.",
            }
        )
        for index, file in enumerate(files, 1):
            sample_id = f"{group}-{index:02}"
            relative = Path("images") / group / f"{sample_id}.jpg"
            destination = share / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file, destination)
            assert digest(file) == digest(destination)
            with Image.open(destination) as image:
                image.verify()
            with Image.open(destination) as image:
                width, height = image.size
            samples.append(
                {
                    "id": sample_id,
                    "group_id": group,
                    "image": str(relative),
                    "image_sha256": digest(destination),
                    "media_type": "image/jpeg",
                    "target": target,
                }
            )
            mappings.append(
                {
                    "id": sample_id,
                    "group_id": group,
                    "image": str(relative),
                    "original_path": str(file.relative_to(PROJECT)),
                    "image_sha256": digest(destination),
                    "width": width,
                    "height": height,
                }
            )
    assert len(samples) == len({s["image_sha256"] for s in samples}) == 9
    manifest = {
        "dataset": "Packaged-food external pilot",
        "source": "User-collected Amazon product/review photos; see dishes.csv",
        "license": "Third-party photos; permissions not established",
        "split": "external_pilot",
        "seed": 42,
        "n": len(samples),
        "samples": samples,
        "references": [],
        "preparation": {
            "adapter": "packaged-food-pilot-v2-corrected-servings",
            "image_policy": "Original bytes copied without re-encoding or cropping",
            "label_status": "User-confirmed servings: macaroni and cheese 1, pot pie 1, General Tso's 4; labels are pictured portion totals",
            "servings_per_photo": servings,
            "servings_source_sha256": digest(source / "servings.json"),
            "independent_food_categories": 3,
            "photos_per_category": 3,
            "nutrition_source_sha256": digest(source / "metadata.txt"),
        },
    }
    save(share / "manifest.json", manifest)
    write_csv(
        share / "labels.csv",
        [
            {
                "id": s["id"],
                "image": s["image"],
                "group_id": s["group_id"],
                **s["target"],
            }
            for s in samples
        ],
    )
    write_csv(share / "dishes.csv", dishes)
    write_csv(share / "source-mapping.csv", mappings)
    save(
        share / "label-quality.json",
        {
            "status": "user_supplied_portion_totals",
            "portion_totals_confirmed": True,
            "confirmation_source": servings_info["source"],
            "calorie_targets_authorized_by_user": True,
            "unverified_macro_labels": True,
            "issues": [
                "General Tso's pictured portion: sugars 52 g exceeds listed total carbohydrates 48 g.",
                "Photos are grouped by product category; do not assume all three are the same physical meal or nine independent dishes.",
            ],
        },
    )
    (share / "README.txt").write_text(
        "PACKAGED-FOOD PILOT: 3 food categories, 9 photos\n\n"
        "Use manifest.json or labels.csv to join predictions by id. All paths are relative\n"
        "to this folder. images/ contains byte-identical copies with stable names.\n"
        "dishes.csv contains the three product URLs and supplied nutrition values.\n"
        "source-mapping.csv maps every renamed image to its original filename and SHA-256.\n"
        "nutrition-source.txt provides nutrition totals for each pictured portion.\n\n"
        "CORRECTED PORTION LABELS: supplied nutrition is per serving. The user confirmed\n"
        "one serving per mac-and-cheese photo (220 kcal), one per pot-pie photo (610 kcal),\n"
        "and FOUR per General Tso's photo (960 kcal total). All General Tso's nutrient\n"
        "targets are multiplied by four: protein 56 g, carbs 48 g, fat 32 g. dishes.csv\n"
        "contains pictured-portion totals; servings.json records the serving counts.\n"
        "These labels supersede the earlier incorrectly scaled General Tso's targets.\n"
        "Macros are transcribed, not independently verified; the General Tso's source\n"
        "implies 48 g carbs and 52 g sugars for the pictured portion. That inconsistency is retained.\n"
        "This convenience sample replaced the earlier random food categories. It is a small\n"
        "offline feasibility pilot, not a randomized user trial or representative test set.\n\n"
        "EVALUATION OUTPUTS (when present under results/)\n"
        "SIFT uses the previous 2,755 Nutrition5k references, five neighbors, ratio 0.75,\n"
        "500 features, and the same heuristic Gaussian variance. CLIPSeg checkpoints:\n"
        "ResNet epoch 5; Swin epoch 8; DINOv3 epoch 15; food threshold 0.05.\n"
        "Each model's predictions.json preserves strict behavior. predictions_with_fallback.json\n"
        "adds explicitly flagged unmasked inference for empty masks only. Models see only\n"
        "image bytes: filenames, product URLs and pilot labels are not inference inputs.\n"
        "gaussian_std is ONE standard deviation; Prediction.sigma is a 95% half-width.\n"
        "all-models-per-image-gaussians.csv exports raw mean/std for every image.\n"
        "summary.csv and per-dish-summary.csv use corrected portion calorie targets and means\n"
        "floored at zero, matching existing prediction behavior. Underestimation uses\n"
        "the point mean; these are not validation-calibrated deployment quantiles.\n"
        "Strict and fallback policies are reported separately, with attempted/success/failure\n"
        "counts. No hyperparameter fitting or checkpoint/quantile selection uses these photos.\n"
    )
    archive(share, output / "packaged-meals-inputs.zip")
    print(f"INPUT BUNDLE READY: {output / 'packaged-meals-inputs.zip'}", flush=True)


def evaluate(output, method, device):
    import numpy as np
    import torch

    from determinism import configure_determinism
    from export_clipseg_predictions import infer
    from predictors import SiftPredictor
    from schemas import ImageInput, Manifest, Nutrition
    from vision import VisionPredictor

    configure_determinism(42)
    torch.set_num_threads(4)
    share = output / "share"
    manifest = Manifest.model_validate_json((share / "manifest.json").read_bytes())
    for sample in manifest.samples:
        assert digest(share / sample.image) == sample.image_sha256
    result = share / "results" / method
    result.mkdir(parents=True, exist_ok=False)
    provenance = {
        "created_at": datetime.now(UTC).isoformat(),
        "hostname": socket.gethostname(),
        "device": device,
        "script_sha256": digest(Path(__file__)),
        "manifest_sha256": digest(share / "manifest.json"),
        "seed": 42,
    }
    if method == "sift":
        reference_path = PROJECT / "data/nutrition5k-sift-full/manifest.json"
        references = Manifest.model_validate_json(reference_path.read_bytes())
        assert len(references.references) == 2755
        if references.training_mean is None:
            raise ValueError("The SIFT reference manifest is missing its training mean")
        cache = reference_path.parent / "sift-features"

        class CachedSift(SiftPredictor):
            def _descriptors(self, image):
                key = hashlib.sha256(image.data).hexdigest()
                path = cache / f"{key}-f{self.max_features}.npy"
                if path.exists():
                    descriptors = np.load(path, allow_pickle=False)
                    return descriptors if len(descriptors) else None
                return super()._descriptors(image)

        def training_inputs():
            for sample in references.references:
                photo = reference_path.parent / sample.image
                assert digest(photo) == sample.image_sha256
                yield (
                    sample.id,
                    ImageInput(data=photo.read_bytes(), media_type="image/png"),
                    Nutrition.model_validate(sample.target.model_dump()),
                )

        backend = CachedSift(
            training_inputs(),
            references.training_mean,
            feature_cache=output / "runtime/sift-features",
        )
        previous = json.loads(
            (
                PROJECT
                / "runs/90709-sift-gaussian-recipe-disjoint-253/sift/config.json"
            ).read_text()
        )["predictor"]
        assert backend.config.model_dump() == previous, (
            "SIFT settings differ from previous evaluation"
        )
        provenance["reference_manifest_sha256"] = digest(reference_path)
        provenance["reference_ids"] = [sample.id for sample in references.references]
    else:
        checkpoint = PROJECT / f"runs/90709-{method}-clipseg-gaussian-exclude43/best.pt"
        previous = json.loads(
            (
                PROJECT
                / "runs/clipseg-full-predictions-20261119/share/checkpoint-provenance.json"
            ).read_text()
        )["checkpoints"][method]
        assert digest(checkpoint) == previous["sha256"]
        checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert checkpoint_data["epoch"] == EPOCHS[method]
        del checkpoint_data
        backend = VisionPredictor(checkpoint, device=device)
        provenance["checkpoint_epoch"] = EPOCHS[method]
    provenance["config"] = backend.config.model_dump(mode="json")
    save(result / "provenance.json", provenance)
    strict, fallback = [], []
    for sample in manifest.samples:
        started = time.monotonic()
        row = {
            "id": sample.id,
            "group_id": sample.group_id,
            "image_sha256": sample.image_sha256,
            "target": sample.target.model_dump(),
            "target_status": "user_supplied_portion_totals",
            "status": "error",
            "error": None,
            "strict_error": None,
            "used_unmasked_fallback": False,
            "gaussian_mean": None,
            "gaussian_std": None,
            "prediction": None,
            "backend_metadata": None,
        }
        try:
            image = ImageInput(
                data=(share / sample.image).read_bytes(), media_type="image/jpeg"
            )
            if method == "sift":
                prediction = backend.predict(image)
                metadata, error, used_fallback = backend.last_metadata, None, False
            else:
                prediction, metadata, error, used_fallback = infer(backend, image)
            assert all(
                math.isfinite(v)
                for k in ("gaussian_mean", "gaussian_std")
                for v in metadata[k].values()
            )
            assert all(v > 0 for v in metadata["gaussian_std"].values())
            success = dict(
                row,
                status="ok",
                gaussian_mean=metadata["gaussian_mean"],
                gaussian_std=metadata["gaussian_std"],
                backend_metadata=metadata,
                prediction=prediction.model_dump(mode="json"),
                used_unmasked_fallback=used_fallback,
                strict_error=error,
            )
            fallback.append(success)
            strict.append(dict(row, error=error) if used_fallback else success)
        except Exception as error:
            row["error"] = f"{type(error).__name__}: {error}"
            strict.append(row)
            fallback.append(row.copy())
        for record in (strict[-1], fallback[-1]):
            record["latency_seconds"] = time.monotonic() - started
        save(result / "predictions.json", strict)
        save(result / "predictions_with_fallback.json", fallback)
        print(
            f"{method} {sample.id}: {fallback[-1]['status']} fallback={fallback[-1]['used_unmasked_fallback']} {fallback[-1]['error'] or ''}",
            flush=True,
        )
    del backend
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    assert len(strict) == len(fallback) == 9
    if any(row["status"] != "ok" for row in fallback):
        raise RuntimeError(f"{method}: unexpected inference failures; see {result}")


def summarize(output):
    share = output / "share"
    results = share / "results"
    summaries, groups, flat = [], [], []
    for folder in sorted(results.iterdir()):
        if not folder.is_dir() or folder.name not in ("sift", *EPOCHS):
            continue
        for policy, filename in (
            ("strict", "predictions.json"),
            ("with_fallback", "predictions_with_fallback.json"),
        ):
            rows = json.loads((folder / filename).read_text())
            for group in (None, *(dish[0] for dish in DISHES)):
                attempted = [
                    row for row in rows if group is None or row["group_id"] == group
                ]
                ok = [row for row in attempted if row["status"] == "ok"]
                errors = [
                    max(0.0, row["gaussian_mean"]["calories_kcal"])
                    - row["target"]["calories_kcal"]
                    for row in ok
                ]
                summary = {
                    "model": folder.name,
                    "policy": policy,
                    "group_id": group or "all",
                    "attempted": len(attempted),
                    "succeeded": len(ok),
                    "failed": len(attempted) - len(ok),
                    "unmasked_fallbacks": sum(
                        row["used_unmasked_fallback"] for row in ok
                    ),
                    "calorie_mae_kcal": fmean(map(abs, errors)) if errors else None,
                    "calorie_mape_pct": fmean(
                        [
                            100 * abs(e) / row["target"]["calories_kcal"]
                            for e, row in zip(errors, ok, strict=True)
                        ]
                    )
                    if errors
                    else None,
                    "mean_underestimation_pct": 100
                    * sum(e < 0 for e in errors)
                    / len(errors)
                    if errors
                    else None,
                    "mean_excess_when_overestimating_kcal": fmean(
                        [e for e in errors if e > 0]
                    )
                    if any(e > 0 for e in errors)
                    else None,
                }
                (summaries if group is None else groups).append(summary)
            for row in rows:
                record = {
                    "model": folder.name,
                    "policy": policy,
                    "id": row["id"],
                    "group_id": row["group_id"],
                    "status": row["status"],
                    "used_unmasked_fallback": row["used_unmasked_fallback"],
                    "target_status": row["target_status"],
                    "error": row["error"],
                }
                for field in (*FIELDS, "mass_g"):
                    record[f"target_{field}"] = row["target"].get(field)
                    for parameter in ("gaussian_mean", "gaussian_std"):
                        record[f"{parameter}_{field}"] = (
                            row[parameter].get(field) if row[parameter] else None
                        )
                # One canonical row per model/image; strict failures remain in JSON.
                if policy == "with_fallback":
                    flat.append(record)
    write_csv(results / "summary.csv", summaries)
    write_csv(results / "per-dish-summary.csv", groups)
    write_csv(results / "all-models-per-image-gaussians.csv", flat)
    save(results / "summary.json", summaries)
    archive(share, output / "packaged-meals-with-results.zip")
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "evaluate", "summarize"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--method", choices=("sift", "resnet", "swin", "dino", "all"), default="all"
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.output)
    elif args.action == "evaluate":
        for method in (
            ("sift", "resnet", "swin", "dino")
            if args.method == "all"
            else (args.method,)
        ):
            evaluate(args.output, method, args.device)
    else:
        summarize(args.output)
