"""Compare Luna and frozen vision models on the same synthetic food scenes."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/macs-matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


def bootstrap(values: np.ndarray) -> list[float]:
    draws = np.random.default_rng(42).integers(0, len(values), size=(5000, len(values)))
    return [float(x) for x in np.quantile(values[draws].mean(axis=1), [0.025, 0.975])]


def score(rows: list[dict], name: str) -> dict:
    errors = np.array([abs(row[f"{name}_kcal"] - row["target_kcal"]) for row in rows])
    targets = np.array([row["target_kcal"] for row in rows])
    eligible = targets > 0
    return {
        "n": len(rows),
        "calorie_mae": float(errors.mean()),
        "mae_ci95": bootstrap(errors),
        "calories_within_20pct": float(
            100 * np.mean(errors[eligible] <= 0.2 * targets[eligible])
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    args = parser.parse_args()
    repo = args.repo
    work = repo / "runs/synthetic-food-eval-20261202"
    full_manifest = json.loads((work / "synthetic/manifest.json").read_text())
    manifest = {row["id"]: row for row in full_manifest["samples"]}
    pairing = json.loads((work / "pairing.json").read_text())
    clean_ids = set(pairing["no_framing_flags_ids"])
    luna_dir = work / "luna"
    luna = json.loads((luna_dir / "predictions.json").read_text())
    summary = json.loads((luna_dir / "summary.json").read_text())
    assert (summary["attempted"], summary["succeeded"], summary["failed"]) == (
        319,
        319,
        0,
    )
    assert [row["id"] for row in luna] == [
        row["id"] for row in full_manifest["samples"]
    ]
    prior_dir = repo / "runs/nutrition5k-200-gpt-6-luna-low-95pct"
    source_luna = {
        row["id"]: row
        for row in json.loads((prior_dir / "predictions.json").read_text())
        if row["status"] == "ok"
    }
    prior_config = json.loads((prior_dir / "config.json").read_text())
    new_config = json.loads((luna_dir / "config.json").read_text())
    assert prior_config["predictor"]["model"] == {
        "id": new_config["model"],
        "reasoning_effort": new_config["reasoning_effort"],
    }
    assert prior_config["predictor"]["prompt"] == new_config["prompt"]
    prior_manifest_path = repo / "data/nutrition5k-200/manifest.json"
    assert (
        hashlib.sha256(prior_manifest_path.read_bytes()).hexdigest()
        == prior_config["manifest_sha256"]
    )
    prior_samples = {
        row["id"]: row for row in json.loads(prior_manifest_path.read_text())["samples"]
    }
    reference_samples = {
        row["group_id"]: row
        for row in json.loads((work / "reference/manifest.json").read_text())["samples"]
    }
    for dish in source_luna.keys() & reference_samples.keys():
        assert (
            prior_samples[dish]["image_sha256"]
            == reference_samples[dish]["image_sha256"]
        )
        assert prior_samples[dish]["target"] == reference_samples[dish]["target"]
    vision_rows = list(csv.DictReader((work / "all-models-per-image.csv").open()))
    vision = {
        (row["id"], row["model"]): row
        for row in vision_rows
        if row["model"] in ("dino", "resnet", "swin")
    }
    rows: list[dict[str, Any]] = []
    for prediction in luna:
        scene = prediction["id"]
        sample = manifest[scene]
        dish = sample["group_id"]
        target = sample["target"]["calories_kcal"]
        assert prediction["target"] == sample["target"]
        source = source_luna.get(dish)
        row = {
            "id": scene,
            "dish_id": dish,
            "target_kcal": target,
            "luna_kcal": prediction["prediction"]["mean"]["calories_kcal"],
            "luna_sigma_95_kcal": prediction["prediction"]["sigma"]["calories_kcal"],
            "source_luna_kcal": source["prediction"]["mean"]["calories_kcal"]
            if source
            else None,
            "dino_kcal": float(vision[scene, "dino"]["synthetic_calories_kcal"]),
            "resnet_kcal": float(vision[scene, "resnet"]["synthetic_calories_kcal"]),
            "swin_kcal": float(vision[scene, "swin"]["synthetic_calories_kcal"]),
            "source_dino_kcal": float(vision[scene, "dino"]["source_calories_kcal"]),
            "framing_flag": scene not in clean_ids,
        }
        rows.append(row)
    assert len(rows) == 319
    with (luna_dir / "per-image-comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    all_scores = {
        name: score(rows, name) for name in ("luna", "dino", "resnet", "swin")
    }
    clean = [row for row in rows if not row["framing_flag"]]
    clean_scores = {
        name: score(clean, name) for name in ("luna", "dino", "resnet", "swin")
    }
    matched = [row for row in rows if row["source_luna_kcal"] is not None]
    assert len(matched) == 123
    matched_scores = {
        name: score(matched, name)
        for name in ("luna", "dino", "source_luna", "source_dino")
    }
    matched_shift = {}
    for name in ("luna", "dino"):
        differences = np.array(
            [
                abs(row[f"{name}_kcal"] - row["target_kcal"])
                - abs(row[f"source_{name}_kcal"] - row["target_kcal"])
                for row in matched
            ]
        )
        matched_shift[name] = {
            "synthetic_minus_source_mae_kcal": float(differences.mean()),
            "ci95": bootstrap(differences),
        }
    paired = {}
    for name in ("dino", "resnet", "swin"):
        difference = np.array(
            [
                abs(row["luna_kcal"] - row["target_kcal"])
                - abs(row[f"{name}_kcal"] - row["target_kcal"])
                for row in rows
            ]
        )
        paired[f"luna_minus_{name}"] = {
            "mean_kcal": float(difference.mean()),
            "ci95": bootstrap(difference),
        }
    report = {
        "full_319": all_scores,
        "no_framing_flags_267": clean_scores,
        "matched_cached_source_123": matched_scores,
        "matched_source_to_synthetic_change_123": matched_shift,
        "paired_differences_full_319": paired,
        "luna_interval_coverage_pct": summary["metrics"]["calories_kcal"][
            "interval_coverage_pct"
        ],
        "source_luna_run": str(prior_dir),
        "synthetic_luna_run": str(luna_dir),
        "label_status": "Nutrition5k source-food proxy; synthetic portions not individually validated",
    }
    (luna_dir / "comparison-report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )

    names = sorted(all_scores, key=lambda name: all_scores[name]["calorie_mae"])
    labels = {
        "luna": "Luna / low",
        "dino": "Selected DINOv3",
        "resnet": "Selected ResNet-152",
        "swin": "Selected Swin V2",
    }
    means = [all_scores[name]["calorie_mae"] for name in names]
    intervals = [all_scores[name]["mae_ci95"] for name in names]
    fig, axis = plt.subplots(figsize=(8.8, 4.7))
    locations = np.arange(len(names))
    axis.barh(
        locations,
        means,
        color=["#7853a4" if name == "luna" else "#166d83" for name in names],
    )
    axis.errorbar(
        means,
        locations,
        xerr=[
            [value - low for value, (low, _) in zip(means, intervals, strict=True)],
            [high - value for value, (_, high) in zip(means, intervals, strict=True)],
        ],
        fmt="none",
        ecolor="#27313d",
        capsize=4,
    )
    axis.set_yticks(locations, [labels[name] for name in names])
    axis.invert_yaxis()
    axis.set_xlabel("Synthetic calorie MAE (kcal; lower is better)")
    axis.set_title("Luna and selected vision models on 319 synthetic scenes")
    axis.grid(axis="x", alpha=0.2)
    axis.set_axisbelow(True)
    for location, (mean, (_, high)) in enumerate(zip(means, intervals, strict=True)):
        axis.text(high + 3, location, f"{mean:.1f}", va="center", fontsize=9)
    axis.set_xlim(0, max(high for _, high in intervals) + 20)
    fig.text(
        0.5,
        0.02,
        "Labels assume source food portions were preserved; generated edits were not individually verified. Whiskers: bootstrap 95% CI.",
        ha="center",
        fontsize=8,
        color="#4a5561",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(luna_dir / "luna-vs-selected.png", dpi=200)
    fig.savefig(luna_dir / "luna-vs-selected.svg")
    plt.close(fig)

    names = ("luna", "dino")
    locations = np.arange(2)
    source_values = [matched_scores[f"source_{name}"]["calorie_mae"] for name in names]
    synthetic_values = [matched_scores[name]["calorie_mae"] for name in names]
    fig, axis = plt.subplots(figsize=(8.5, 3.6))
    axis.barh(locations - 0.18, source_values, height=0.34, color="#aeb8c4")
    axis.barh(
        locations + 0.18,
        synthetic_values,
        height=0.34,
        color=("#7853a4", "#166d83"),
    )
    axis.set_yticks(locations, ("Luna / low", "Selected DINOv3"))
    axis.invert_yaxis()
    axis.set_xlabel("Calorie MAE (kcal; lower is better)")
    axis.set_title("Matched 123 foods with prior Luna source predictions")
    axis.grid(axis="x", alpha=0.2)
    axis.set_axisbelow(True)
    for location, (source_value, synthetic_value) in enumerate(
        zip(source_values, synthetic_values, strict=True)
    ):
        axis.text(
            source_value + 2,
            location - 0.18,
            f"{source_value:.1f}",
            va="center",
            fontsize=9,
        )
        axis.text(
            synthetic_value + 2,
            location + 0.18,
            f"{synthetic_value:.1f}",
            va="center",
            fontsize=9,
        )
    axis.set_xlim(0, max(synthetic_values) + 20)
    fig.legend(
        handles=(
            Patch(color="#aeb8c4", label="Nutrition5k source"),
            Patch(color="#7853a4", label="Synthetic · Luna"),
            Patch(color="#166d83", label="Synthetic · DINOv3"),
        ),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.09),
        ncol=3,
        frameon=False,
    )
    fig.text(
        0.5,
        0.03,
        "Same food IDs and source image bytes; Luna source predictions are cached from the earlier Luna/low run. Synthetic labels are proxies.",
        ha="center",
        fontsize=8,
        color="#4a5561",
    )
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    fig.savefig(luna_dir / "luna-matched-source-vs-synthetic.png", dpi=200)
    fig.savefig(luna_dir / "luna-matched-source-vs-synthetic.svg")
    plt.close(fig)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
