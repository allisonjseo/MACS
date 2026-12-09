"""Rescore existing predictions on the screened synthetic-scene subset."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/macs-matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

LABELS = {
    "dino": "Selected DINOv3",
    "gaussian-dino": "Earlier DINO Gaussian",
    "point-dino": "Earlier DINO point",
    "resnet": "Selected ResNet-152",
    "gaussian-resnet": "Earlier ResNet Gaussian",
    "point-resnet": "Earlier ResNet point",
    "swin": "Selected Swin V2",
    "gaussian-swin": "Earlier Swin Gaussian",
    "point-swin": "Earlier Swin point",
    "mean": "Training mean",
    "luna": "Luna / low*",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(truth: np.ndarray, prediction: np.ndarray) -> dict:
    error = np.abs(prediction - truth)
    draws = np.random.default_rng(42).integers(0, len(error), size=(5000, len(error)))
    eligible = truth > 0
    return {
        "n": len(error),
        "calorie_mae_kcal": float(error.mean()),
        "mae_ci95_kcal": [
            float(value)
            for value in np.quantile(error[draws].mean(axis=1), [0.025, 0.975])
        ],
        "within_20pct": float(100 * np.mean(error[eligible] <= 0.2 * truth[eligible])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    plan = json.loads(args.plan.read_text())
    for key, sha_key in (
        ("vision_predictions", "vision_predictions_sha256"),
        ("luna_predictions", "luna_predictions_sha256"),
        ("pairing", "pairing_sha256"),
        ("synthetic_manifest", "synthetic_manifest_sha256"),
    ):
        if sha256(repo / plan[key]) != plan[sha_key]:
            raise ValueError(f"{key} checksum mismatch")
    if (plan["bootstrap_resamples"], plan["bootstrap_seed"]) != (5000, 42):
        raise ValueError("Unexpected bootstrap settings")
    pairing_path = repo / plan["pairing"]
    pairing = json.loads(pairing_path.read_text())
    if not plan["exclude_recorded_framing_flags"]:
        raise ValueError("This analysis requires the recorded framing exclusions")
    ids = sorted(set(pairing["no_framing_flags_ids"]) - set(plan["exclude_ids"]))
    if plan.get("test_only", False):
        split_path = repo / plan["split_file"]
        if sha256(split_path) != plan["split_sha256"]:
            raise ValueError("Held-out split checksum mismatch")
        test_ids = set(json.loads(split_path.read_text())["test"])
        ids = sorted(set(ids) & test_ids)
    if len(ids) != plan["expected_n"] or "scene_029" not in plan["exclude_ids"]:
        raise ValueError("Unexpected screened subset")
    manifest_path = repo / plan["synthetic_manifest"]
    manifest = {
        row["id"]: row for row in json.loads(manifest_path.read_text())["samples"]
    }
    vision = {
        (row["id"], row["model"]): row
        for row in csv.DictReader((repo / plan["vision_predictions"]).open())
    }
    luna = {
        row["id"]: row
        for row in csv.DictReader((repo / plan["luna_predictions"]).open())
    }
    for scene in ids:
        if scene not in manifest or scene not in luna:
            raise ValueError(f"Missing scene {scene}")
    target = np.array([manifest[scene]["target"]["calories_kcal"] for scene in ids])
    results = {}
    for model in LABELS:
        if model == "luna":
            assert all(
                float(luna[scene]["target_kcal"]) == target[index]
                for index, scene in enumerate(ids)
            )
            prediction = np.array([float(luna[scene]["luna_kcal"]) for scene in ids])
            results[model] = {"synthetic": score(target, prediction)}
        else:
            selected = [vision[scene, model] for scene in ids]
            assert all(
                float(row["calories_kcal"]) == target[index]
                for index, row in enumerate(selected)
            )
            results[model] = {
                population: score(
                    target,
                    np.array(
                        [float(row[f"{population}_calories_kcal"]) for row in selected]
                    ),
                )
                for population in ("source", "synthetic")
            }
    dino_errors = np.array(
        [
            abs(float(vision[scene, "dino"]["synthetic_calories_kcal"]) - target[index])
            for index, scene in enumerate(ids)
        ]
    )
    luna_errors = np.array(
        [
            abs(float(luna[scene]["luna_kcal"]) - target[index])
            for index, scene in enumerate(ids)
        ]
    )
    difference = luna_errors - dino_errors
    draws = np.random.default_rng(42).integers(0, len(ids), size=(5000, len(ids)))
    order = sorted(
        LABELS, key=lambda name: results[name]["synthetic"]["calorie_mae_kcal"]
    )
    report = {
        "subset": plan["subset"],
        "n": len(ids),
        "excluded": {
            "recorded_framing_flags": sorted(
                set(pairing["all_ids"]) - set(pairing["no_framing_flags_ids"])
            ),
            "visually_confirmed_original_food_carryover": plan["exclude_ids"],
        },
        "source_manifest_sha256": sha256(manifest_path),
        "pairing_sha256": sha256(pairing_path),
        "plan_sha256": sha256(args.plan),
        "sample_ids": ids,
        "model_order_by_synthetic_mae": order,
        "metrics": results,
        "luna_minus_selected_dino_paired_error_kcal": {
            "mean": float(difference.mean()),
            "ci95": [
                float(value)
                for value in np.quantile(difference[draws].mean(axis=1), [0.025, 0.975])
            ],
        },
        "label_status": "Nutrition5k source-food proxies; remaining portions have not been individually verified",
        "selection_status": "Post hoc quality screening; exploratory comparison, not an untouched benchmark",
    }
    report_path = repo / plan["output_report"]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    summary_path = report_path.with_name(
        report_path.name.replace("-report.json", "-summary.csv")
    )
    with summary_path.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("model", "label", "n", "source_mae_kcal", "synthetic_mae_kcal"),
        )
        writer.writeheader()
        for model in order:
            writer.writerow(
                {
                    "model": model,
                    "label": LABELS[model],
                    "n": len(ids),
                    "source_mae_kcal": results[model]
                    .get("source", {})
                    .get("calorie_mae_kcal"),
                    "synthetic_mae_kcal": results[model]["synthetic"][
                        "calorie_mae_kcal"
                    ],
                }
            )

    fig, axis = plt.subplots(figsize=(10, 6.7))
    y = np.arange(len(order))
    source_values = [
        results[model].get("source", {}).get("calorie_mae_kcal", 0) for model in order
    ]
    synthetic_values = [
        results[model]["synthetic"]["calorie_mae_kcal"] for model in order
    ]
    axis.barh(y - 0.16, source_values, height=0.31, color="#28617a")
    axis.barh(y + 0.16, synthetic_values, height=0.31, color="#c96d3a")
    axis.set_yticks(y, [LABELS[model] for model in order])
    axis.invert_yaxis()
    axis.set_xlim(0, 215)
    axis.set_xlabel("Calorie mean absolute error (kcal)  ·  lower is better")
    population_label = "held-out test pairs" if plan.get("test_only") else "food pairs"
    axis.set_title(f"Calorie error on {len(ids)} screened {population_label}", pad=18)
    axis.grid(axis="x", alpha=0.2)
    axis.set_axisbelow(True)
    for index, model in enumerate(order):
        if model != "luna":
            axis.text(
                source_values[index] + 2,
                y[index] - 0.16,
                f"{source_values[index]:.1f}",
                va="center",
                fontsize=8,
            )
        axis.text(
            synthetic_values[index] + 2,
            y[index] + 0.16,
            f"{synthetic_values[index]:.1f}",
            va="center",
            fontsize=8,
        )
    axis.legend(
        handles=(
            Patch(color="#28617a", label="Original Nutrition5k photo"),
            Patch(color="#c96d3a", label="Synthetic scene"),
        ),
        loc="upper right",
        frameon=False,
    )
    footnote = (
        "54 held-out test pairs from the 266-scene screen. *Luna synthetic only. Remaining labels are unverified proxies."
        if plan.get("test_only")
        else "266 matched scenes; 52 framing flags and scene 029 excluded. *Luna synthetic only. Remaining labels are unverified proxies."
    )
    fig.text(
        0.5,
        0.015,
        footnote,
        ha="center",
        fontsize=8,
        color="#4a5561",
    )
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    figure_path = repo / plan["output_figure"]
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, dpi=200)
    fig.savefig(figure_path.with_suffix(".svg"))
    plt.close(fig)
    print(
        json.dumps(
            {
                "n": len(ids),
                "order": order,
                "luna_minus_dino": report["luna_minus_selected_dino_paired_error_kcal"],
                "summary": {
                    model: {
                        key: value["calorie_mae_kcal"] for key, value in scores.items()
                    }
                    for model, scores in results.items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
