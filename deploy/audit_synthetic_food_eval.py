"""Audit existing DINOv3 predictions on paired source and synthetic food scenes."""

import argparse
import csv
import io
import json
import os
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/macs-matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BINS = (
    (0, 50, "<50"),
    (50, 200, "50–199"),
    (200, 500, "200–499"),
    (500, float("inf"), "≥500"),
)


def stats(rows: list[dict]) -> dict:
    target = np.array([row["target_kcal"] for row in rows])
    source = np.array([row["source_kcal"] for row in rows])
    synthetic = np.array([row["synthetic_kcal"] for row in rows])
    source_error = np.abs(source - target)
    synthetic_error = np.abs(synthetic - target)
    excess = synthetic_error - source_error
    draws = np.random.default_rng(42).integers(0, len(rows), size=(5000, len(rows)))
    return {
        "n": len(rows),
        "target_mean_kcal": float(target.mean()),
        "source_mae_kcal": float(source_error.mean()),
        "synthetic_mae_kcal": float(synthetic_error.mean()),
        "synthetic_minus_source_mae_kcal": float(excess.mean()),
        "paired_gap_ci95_kcal": [
            float(value)
            for value in np.quantile(excess[draws].mean(axis=1), [0.025, 0.975])
        ],
        "synthetic_worse_count": int(np.sum(excess > 0)),
        "synthetic_signed_bias_kcal": float((synthetic - target).mean()),
        "synthetic_overprediction_count": int(np.sum(synthetic > target)),
        "source_target_slope": float(np.polyfit(target, source, 1)[0]),
        "synthetic_target_slope": float(np.polyfit(target, synthetic, 1)[0]),
        "top_5_error_share_pct": float(
            100 * sum(sorted(synthetic_error, reverse=True)[:5]) / synthetic_error.sum()
        ),
        "top_10_error_share_pct": float(
            100
            * sum(sorted(synthetic_error, reverse=True)[:10])
            / synthetic_error.sum()
        ),
    }


def group_bootstrap_gap(rows: list[dict], group_of: dict[str, int]) -> list[float]:
    by_group: dict[int, list[float]] = {}
    for row in rows:
        by_group.setdefault(group_of[row["id"]], []).append(
            row["synthetic_minus_source_absolute_error_kcal"]
        )
    groups = list(by_group.values())
    sums = np.array([sum(group) for group in groups])
    counts = np.array([len(group) for group in groups])
    draws = np.random.default_rng(42).integers(0, len(groups), size=(5000, len(groups)))
    values = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return [float(value) for value in np.quantile(values, [0.025, 0.975])]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    repo = args.repo.resolve()
    work = repo / "runs/synthetic-food-eval-20261202"
    vision = {
        row["id"]: row
        for row in csv.DictReader((work / "all-models-per-image.csv").open())
        if row["model"] == "dino"
    }
    luna = {
        row["id"]: row
        for row in csv.DictReader((work / "luna/per-image-comparison.csv").open())
    }
    clean_ids = set(
        json.loads((work / "pairing.json").read_text())["no_framing_flags_ids"]
    )
    split = json.loads((work / "split.json").read_text())
    test_ids = set(split["test"])
    rows: list[dict[str, Any]] = []
    for scene, prediction in sorted(vision.items()):
        target = float(prediction["calories_kcal"])
        source = float(prediction["source_calories_kcal"])
        synthetic = float(prediction["synthetic_calories_kcal"])
        assert target == float(luna[scene]["target_kcal"])
        rows.append(
            {
                "id": scene,
                "dish_id": prediction["dish_id"],
                "heldout_test": scene in test_ids,
                "framing_flag": scene not in clean_ids,
                "target_kcal": target,
                "source_kcal": source,
                "synthetic_kcal": synthetic,
                "luna_synthetic_kcal": float(luna[scene]["luna_kcal"]),
                "source_absolute_error_kcal": abs(source - target),
                "synthetic_absolute_error_kcal": abs(synthetic - target),
                "synthetic_minus_source_absolute_error_kcal": abs(synthetic - target)
                - abs(source - target),
            }
        )
    if len(rows) != 319 or len(test_ids) != 68 or len(clean_ids) != 267:
        raise ValueError("Unexpected evaluation population")
    subsets = {
        "all_319": rows,
        "unflagged_267": [row for row in rows if not row["framing_flag"]],
        "framing_flagged_52": [row for row in rows if row["framing_flag"]],
        "heldout_68": [row for row in rows if row["heldout_test"]],
    }
    report = {
        "subsets": {name: stats(part) for name, part in subsets.items()},
        "calorie_bands_all_319": {
            label: stats([row for row in rows if lower <= row["target_kcal"] < upper])
            for lower, upper, label in BINS
        },
        "heldout_top_10": [
            {
                key: row[key]
                for key in (
                    "id",
                    "target_kcal",
                    "source_kcal",
                    "synthetic_kcal",
                    "luna_synthetic_kcal",
                    "synthetic_absolute_error_kcal",
                    "synthetic_minus_source_absolute_error_kcal",
                    "framing_flag",
                )
            }
            for row in sorted(
                subsets["heldout_68"],
                key=lambda item: item["synthetic_absolute_error_kcal"],
                reverse=True,
            )[:10]
        ],
        "label_status": "Nutrition5k source-food proxy; generated portions and food identity were not individually verified",
    }
    for name, part in subsets.items():
        report["subsets"][name]["group_bootstrap_paired_gap_ci95_kcal"] = (
            group_bootstrap_gap(part, split["id_to_group"])
        )
    output = repo / "docs/results/food-scene-eval-v1"
    output.mkdir(parents=True, exist_ok=True)
    (output / "error-audit.json").write_text(json.dumps(report, indent=2) + "\n")
    for filename, selected in (
        ("error-audit-all-scenes.csv", rows),
        ("error-audit-heldout.csv", subsets["heldout_68"]),
    ):
        with (output / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(selected)

    labels = [label for _, _, label in BINS]
    source_values = [
        report["calorie_bands_all_319"][label]["source_mae_kcal"] for label in labels
    ]
    synthetic_values = [
        report["calorie_bands_all_319"][label]["synthetic_mae_kcal"] for label in labels
    ]
    counts = [report["calorie_bands_all_319"][label]["n"] for label in labels]
    fig, axis = plt.subplots(figsize=(6.8, 4.4))
    locations = np.arange(len(labels))
    axis.barh(
        locations - 0.18,
        source_values,
        height=0.34,
        color="#aeb8c4",
        label="Nutrition5k source",
    )
    axis.barh(
        locations + 0.18,
        synthetic_values,
        height=0.34,
        color="#166d83",
        label="Synthetic scene",
    )
    axis.set_yticks(
        locations,
        [
            f"{label} kcal  (n={count})"
            for label, count in zip(labels, counts, strict=True)
        ],
    )
    axis.invert_yaxis()
    axis.set_xlim(0, 300)
    axis.set_xlabel("DINOv3 calorie MAE (kcal; lower is better)")
    axis.set_title("Error by source-food calorie range · 319 pairs")
    axis.grid(axis="x", alpha=0.2)
    axis.set_axisbelow(True)
    axis.legend(loc="upper right", frameon=False)
    fig.text(
        0.5,
        0.02,
        "Synthetic labels assume the edited food kept its Nutrition5k serving size.",
        ha="center",
        fontsize=8,
        color="#4a5561",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    figures = repo / "docs/figures"
    figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures / "food-scene-error-by-calorie-band.png", dpi=200)
    fig.savefig(figures / "food-scene-error-by-calorie-band.svg")
    plt.close(fig)
    if args.archive:
        with zipfile.ZipFile(args.archive) as archive:
            entries = {
                item["id"]: item
                for item in json.loads(
                    archive.read("food_scene_eval_v1/manifest.json")
                )["entries"]
            }
            for scene in ("scene_029", "scene_103"):
                entry = entries[scene]
                fig, axes = plt.subplots(1, 3, figsize=(8.2, 3.1))
                for axis, file_key, title in zip(
                    axes,
                    ("original_crop", "synthetic_image", "nutrition5k_reference"),
                    (
                        "Original scene crop",
                        "Generated scene",
                        "Nutrition5k source food",
                    ),
                    strict=True,
                ):
                    data = archive.read(
                        "food_scene_eval_v1/" + entry["files"][file_key]
                    )
                    with Image.open(io.BytesIO(data)) as image:
                        axis.imshow(image.convert("RGB"))
                    axis.set_title(title, fontsize=9)
                    axis.axis("off")
                fig.suptitle(scene.replace("_", " "), fontsize=11)
                fig.tight_layout()
                fig.savefig(figures / f"food-scene-audit-{scene}.png", dpi=200)
                fig.savefig(figures / f"food-scene-audit-{scene}.svg")
                plt.close(fig)
    print(
        json.dumps(
            {
                "subsets": report["subsets"],
                "calorie_bands_all_319": report["calorie_bands_all_319"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
