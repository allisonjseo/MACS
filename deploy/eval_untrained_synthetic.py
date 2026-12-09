"""Score a seeded, untrained calorie head on cached held-out synthetic features."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    repo = args.plan.resolve().parents[2]

    def path(key: str) -> Path:
        value = Path(plan[key])
        return value if value.is_absolute() else repo / value

    for name, sha_key in (
        ("checkpoint", "checkpoint_sha256"),
        ("synthetic_manifest", "synthetic_manifest_sha256"),
        ("split_file", "split_sha256"),
    ):
        if digest(path(name)) != plan[sha_key]:
            raise ValueError(f"{name} checksum mismatch")
    cache = torch.load(path("feature_cache"), map_location="cpu", weights_only=True)
    if (
        cache["checkpoint_sha256"] != plan["checkpoint_sha256"]
        or cache["manifest_sha256"] != plan["synthetic_manifest_sha256"]
    ):
        raise ValueError("Feature cache does not match checkpoint and manifest")
    saved = torch.load(path("checkpoint"), map_location="cpu", weights_only=True)
    config = saved["train_config"]
    if not (
        config["backbone"] == "dino"
        and config["pretrained"]
        and config["freeze_backbone"]
        and config["hidden_dim"] == 256
        and config["dropout"] == 0.1
        and config["loss"] == "gaussian_nll"
    ):
        raise ValueError("Unexpected selected model architecture")
    weights = saved["model"]
    if tuple(weights["heads.calories_kcal.0.weight"].shape) != (256, 768) or tuple(
        weights["heads.calories_kcal.3.weight"].shape
    ) != (2, 256):
        raise ValueError("Unexpected calorie head shape")
    mean = float(weights["target_mean"][0])
    std = float(weights["target_std"][0])
    split = json.loads(path("split_file").read_text())
    test_ids = split["test"]
    if len(test_ids) != 68:
        raise ValueError("Unexpected test set size")
    samples = {
        row["id"]: row
        for row in json.loads(path("synthetic_manifest").read_text())["samples"]
    }
    features = cache["features"]
    if any(scene not in features or scene not in samples for scene in test_ids):
        raise ValueError("Missing held-out scene")

    torch.manual_seed(plan["head_seed"])
    torch.use_deterministic_algorithms(True)
    head = nn.Sequential(
        nn.Linear(768, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 2)
    )
    head.eval()
    with torch.no_grad():
        x = torch.stack([features[scene] for scene in test_ids]).float()
        predictions = (head(x)[:, 0] * std + mean).clamp_min(0).numpy()
    targets = np.array(
        [samples[scene]["target"]["calories_kcal"] for scene in test_ids]
    )
    errors = np.abs(predictions - targets)
    rows = [
        {
            "id": scene,
            "population": "synthetic",
            "model": "untrained_head",
            "target_calories_kcal": float(target),
            "predicted_calories_kcal": float(prediction),
            "absolute_error_kcal": float(error),
        }
        for scene, target, prediction, error in zip(
            test_ids, targets, predictions, errors, strict=True
        )
    ]
    existing = {
        row["id"]: row
        for row in csv.DictReader(
            (
                repo
                / "runs/synthetic-food-eval-20261202/adaptation/heldout-predictions.csv"
            ).open()
        )
        if row["population"] == "synthetic" and row["model"] == "baseline"
    }
    if len(existing) != 68 or any(
        float(existing[row["id"]]["target_calories_kcal"])
        != row["target_calories_kcal"]
        for row in rows
    ):
        raise ValueError("Untrained and adaptation evaluations use different targets")
    output = path("output")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    draws = np.random.default_rng(42).integers(0, len(errors), size=(5000, len(errors)))
    report = {
        "definition": "pretrained frozen DINOv3 features plus a seeded random calorie head; no nutrition training",
        "n": len(rows),
        "calorie_mae": float(errors.mean()),
        "mae_ci95": [
            float(v) for v in np.quantile(errors[draws].mean(axis=1), [0.025, 0.975])
        ],
        "calories_within_20pct": float(100 * np.mean(errors <= 0.2 * targets)),
        "head_seed": plan["head_seed"],
        "target_mean_kcal": mean,
        "target_std_kcal": std,
        "plan_sha256": digest(args.plan),
        "label_status": plan["label_status"],
    }
    path("report").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
