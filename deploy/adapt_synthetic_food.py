"""Compare synthetic and source-only calorie-head adaptation on a held-out split."""

import argparse
import copy
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from determinism import configure_determinism
from vision import NutritionRegressor, TrainConfig, create_transform


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def get_features(
    population: str,
    plan: dict,
    samples: dict,
    model: NutritionRegressor,
    transform,
    output: Path,
) -> dict[str, torch.Tensor]:
    cache = output / f"{population}-features.pt"
    manifest_hash = plan[f"{population}_manifest_sha256"]
    if cache.exists():
        saved = torch.load(cache, map_location="cpu", weights_only=True)
        if (
            saved["checkpoint_sha256"] == plan["checkpoint_sha256"]
            and saved["manifest_sha256"] == manifest_hash
        ):
            print(f"Loaded {population} feature cache", flush=True)
            return saved["features"]
    root = Path(plan["image_root"]) / population
    ids = sorted(samples)
    features = {}
    batch_size = plan["feature_extraction"]["batch_size"]
    started = time.perf_counter()
    for offset in range(0, len(ids), batch_size):
        part = ids[offset : offset + batch_size]
        images = []
        for scene in part:
            sample = samples[scene]
            path = root / sample["image"]
            if digest(path) != sample["image_sha256"]:
                raise ValueError(f"Image checksum mismatch: {scene}")
            with Image.open(path) as image:
                images.append(transform(image.convert("RGB")))
        with torch.no_grad():
            values = model.backbone(torch.stack(images)).detach().cpu()
        for scene, value in zip(part, values, strict=True):
            features[scene] = value
        print(
            f"{population} features {min(offset + batch_size, len(ids))}/{len(ids)} "
            f"in {time.perf_counter() - started:.1f}s",
            flush=True,
        )
    torch.save(
        {
            "features": features,
            "checkpoint_sha256": plan["checkpoint_sha256"],
            "manifest_sha256": manifest_hash,
        },
        cache,
    )
    return features


def predict(
    head: nn.Module, features: torch.Tensor, mean: float, std: float
) -> torch.Tensor:
    head.eval()
    with torch.no_grad():
        normalized = head(features)[:, 0]
        return (normalized * std + mean).clamp_min(0)


def train_arm(
    arm: str,
    plan: dict,
    base_head: nn.Module,
    features: dict[str, torch.Tensor],
    labels: dict[str, float],
    split: dict,
    mean: float,
    std: float,
    output: Path,
) -> tuple[nn.Module, dict]:
    config = plan["head_training"]
    configure_determinism(config["seed"])
    head = copy.deepcopy(base_head)
    train_ids = split["train"]
    validation_ids = split["validation"]
    train_x = torch.stack([features[scene] for scene in train_ids])
    train_y = torch.tensor([(labels[scene] - mean) / std for scene in train_ids])
    val_x = torch.stack([features[scene] for scene in validation_ids])
    val_y = torch.tensor([labels[scene] for scene in validation_ids])
    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
        betas=tuple(config["betas"]),
        eps=config["eps"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["max_epochs"]
    )
    generator = torch.Generator().manual_seed(config["seed"])
    best_mae = float("inf")
    best_state = None
    best_epoch = None
    stalled = 0
    history = []
    started = time.perf_counter()
    for epoch in range(1, config["max_epochs"] + 1):
        head.train()
        order = torch.randperm(len(train_ids), generator=generator)
        batch_losses = []
        for indexes in order.split(config["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            estimate = head(train_x[indexes])[:, 0]
            loss = nn.functional.smooth_l1_loss(
                estimate, train_y[indexes], beta=config["huber_beta"]
            )
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite adaptation loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), config["grad_clip"])
            optimizer.step()
            batch_losses.append(float(loss.detach()))
        scheduler.step()
        val_prediction = predict(head, val_x, mean, std)
        val_mae = float((val_prediction - val_y).abs().mean())
        item = {
            "epoch": epoch,
            "train_loss": float(np.mean(batch_losses)),
            "validation_calorie_mae": val_mae,
            "learning_rate": scheduler.get_last_lr()[0],
            "elapsed_seconds": time.perf_counter() - started,
        }
        history.append(item)
        if val_mae < best_mae - config["minimum_improvement_kcal"]:
            best_mae = val_mae
            best_state = copy.deepcopy(head.state_dict())
            best_epoch = epoch
            stalled = 0
        else:
            stalled += 1
        print(
            f"{arm} epoch {epoch}: val MAE {val_mae:.2f} kcal; best {best_mae:.2f}",
            flush=True,
        )
        if stalled >= config["patience"]:
            break
    assert best_state is not None and best_epoch is not None
    head.load_state_dict(best_state)
    arm_output = output / arm
    arm_output.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "head_state": best_state,
            "source_checkpoint_sha256": plan["checkpoint_sha256"],
            "plan_sha256": digest(Path(plan["_plan_file"])),
            "best_epoch": best_epoch,
        },
        arm_output / "best-calorie-head.pt",
    )
    write_json(
        arm_output / "history.json",
        {"epochs": history, "best_epoch": best_epoch, "best_validation_mae": best_mae},
    )
    return head, {
        "best_epoch": best_epoch,
        "best_validation_mae": best_mae,
        "epochs_run": len(history),
    }


def bootstrap_difference(first: np.ndarray, second: np.ndarray) -> dict:
    difference = first - second
    generator = np.random.default_rng(42)
    indexes = generator.integers(0, len(difference), size=(5000, len(difference)))
    draws = difference[indexes].mean(axis=1)
    return {
        "mae_difference_first_minus_second": float(difference.mean()),
        "ci95": [float(x) for x in np.quantile(draws, [0.025, 0.975])],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    plan["_plan_file"] = str(args.plan)
    for population in ("synthetic", "reference"):
        if (
            digest(Path(plan[f"{population}_manifest"]))
            != plan[f"{population}_manifest_sha256"]
        ):
            raise ValueError(f"{population} manifest changed")
    if digest(Path(plan["split_file"])) != plan["split_sha256"]:
        raise ValueError("Split changed")
    if digest(Path(plan["checkpoint"])) != plan["checkpoint_sha256"]:
        raise ValueError("Checkpoint changed")
    split = json.loads(Path(plan["split_file"]).read_text())
    assert split["counts"] == {
        key: len(split[key]) for key in ("train", "validation", "test")
    }
    assert split["counts"] == {
        key: plan["split"][key] for key in ("train", "validation", "test")
    }
    assert not (
        {split["id_to_group"][x] for x in split["train"]}
        & {split["id_to_group"][x] for x in split["test"] + split["validation"]}
    )
    source_manifest = json.loads(Path(plan["reference_manifest"]).read_text())
    synthetic_manifest = json.loads(Path(plan["synthetic_manifest"]).read_text())
    samples = {
        "synthetic": {s["id"]: s for s in synthetic_manifest["samples"]},
        "reference": {s["id"]: s for s in source_manifest["samples"]},
    }
    assert samples["synthetic"].keys() == samples["reference"].keys()
    labels = {
        scene: row["target"]["calories_kcal"]
        for scene, row in samples["synthetic"].items()
    }
    assert all(
        labels[scene] == row["target"]["calories_kcal"]
        for scene, row in samples["reference"].items()
    )

    configure_determinism(plan["head_training"]["seed"])
    saved = torch.load(plan["checkpoint"], map_location="cpu", weights_only=True)
    settings = TrainConfig.model_validate(saved["train_config"])
    if saved["epoch"] != plan["checkpoint_epoch"] or settings.backbone != "dino":
        raise ValueError("Unexpected selected checkpoint")
    model = NutritionRegressor(settings, load_pretrained=False)
    model.load_state_dict(saved["model"])
    model.eval()
    transform = create_transform(saved["data_config"])
    mean = float(model.target_mean[0])
    std = float(model.target_std[0])
    base_head = copy.deepcopy(model.heads["calories_kcal"])
    output = Path(plan["output"])
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "resolved-plan.json", plan)
    features = {
        population: get_features(
            population, plan, samples[population], model, transform, output
        )
        for population in ("synthetic", "reference")
    }
    del model, saved
    heads = {"baseline": base_head}
    training = {}
    for arm in plan["arms"]:
        population = "reference" if arm == "source_only" else "synthetic"
        heads[arm], training[arm] = train_arm(
            arm, plan, base_head, features[population], labels, split, mean, std, output
        )
    clean_ids = set(
        json.loads(
            (
                Path(plan["synthetic_manifest"]).parent.parent / "pairing.json"
            ).read_text()
        )["no_framing_flags_ids"]
    )
    test_ids = split["test"]
    rows = []
    results = {}
    for population in ("synthetic", "reference"):
        x = torch.stack([features[population][scene] for scene in test_ids])
        y = np.array([labels[scene] for scene in test_ids])
        results[population] = {}
        for name, head in heads.items():
            estimates = predict(head, x, mean, std).numpy()
            errors = np.abs(estimates - y)
            eligible = y > 0
            clean_mask = np.array([scene in clean_ids for scene in test_ids])
            results[population][name] = {
                "n": len(test_ids),
                "calorie_mae": float(errors.mean()),
                "calories_within_20pct": float(
                    100 * np.mean(errors[eligible] <= 0.2 * y[eligible])
                ),
                "no_framing_flags_n": int(clean_mask.sum()),
                "no_framing_flags_calorie_mae": float(errors[clean_mask].mean()),
            }
            for scene, target, estimate, error in zip(
                test_ids, y, estimates, errors, strict=True
            ):
                rows.append(
                    {
                        "id": scene,
                        "population": population,
                        "model": name,
                        "target_calories_kcal": float(target),
                        "predicted_calories_kcal": float(estimate),
                        "absolute_error_kcal": float(error),
                        "framing_flag": scene not in clean_ids,
                    }
                )
    by_key = {(r["population"], r["model"], r["id"]): r for r in rows}
    paired = {}
    for first, second in (("synthetic", "baseline"), ("synthetic", "source_only")):
        a = np.array(
            [
                by_key["synthetic", first, scene]["absolute_error_kcal"]
                for scene in test_ids
            ]
        )
        b = np.array(
            [
                by_key["synthetic", second, scene]["absolute_error_kcal"]
                for scene in test_ids
            ]
        )
        paired[f"{first}_minus_{second}"] = bootstrap_difference(a, b)
    with (output / "heldout-predictions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "split_counts": split["counts"],
        "training": training,
        "heldout_metrics": results,
        "synthetic_test_paired_differences": paired,
        "test_labels_used_for_training_or_selection": False,
        "label_status": plan["label_status"],
    }
    write_json(output / "report.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
