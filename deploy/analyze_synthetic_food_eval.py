"""Score paired source/synthetic predictions and draw model-comparison figures."""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/macs-matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

FIELDS = ("calories_kcal", "protein_g", "carbs_g", "fat_g")
SELECTED = ("resnet", "swin", "dino")
LEGACY = (
    "point-resnet",
    "point-swin",
    "point-dino",
    "gaussian-resnet",
    "gaussian-swin",
    "gaussian-dino",
)
LABELS = {
    "resnet": "Selected ResNet-152",
    "swin": "Selected Swin V2",
    "dino": "Selected DINOv3",
    "point-resnet": "Earlier ResNet point",
    "point-swin": "Earlier Swin point",
    "point-dino": "Earlier DINO point",
    "gaussian-resnet": "Earlier ResNet Gaussian",
    "gaussian-swin": "Earlier Swin Gaussian",
    "gaussian-dino": "Earlier DINO Gaussian",
    "mean": "Training mean",
}


def records(path: Path) -> dict:
    data = json.loads(path.read_text())
    assert len(data) == 507 or len(data) == 319, path
    result = {row["id"]: row for row in data}
    assert len(result) == len(data) and all(row["status"] == "ok" for row in data)
    return result


def score(rows: list[dict], subset: set[str], model: str, population: str) -> dict:
    relevant = [row for row in rows if row["id"] in subset and row["model"] == model]
    assert len(relevant) == len(subset), (model, population, len(relevant))
    truth = np.array([row["calories_kcal"] for row in relevant])
    prediction = np.array([row[f"{population}_calories_kcal"] for row in relevant])
    errors = np.abs(prediction - truth)
    eligible = truth > 0
    within = np.abs(prediction[eligible] - truth[eligible]) <= 0.2 * truth[eligible]
    rng = np.random.default_rng(42)
    draws = rng.integers(0, len(errors), size=(5000, len(errors)))
    bootstrap = errors[draws].mean(axis=1)
    out = {
        "model": model,
        "label": LABELS[model],
        "population": population,
        "n": len(errors),
        "calorie_mae": float(errors.mean()),
        "calorie_mae_ci95": [float(x) for x in np.quantile(bootstrap, [0.025, 0.975])],
        "calories_within_20pct": float(100 * within.mean()),
    }
    for field in FIELDS[1:]:
        target = np.array([row[field] for row in relevant])
        pred = np.array([row[f"{population}_{field}"] for row in relevant])
        out[field.replace("_g", "_mae_g")] = float(np.abs(pred - target).mean())
    return out


def paired_difference(
    rows: list[dict], subset: set[str], first: str, second: str
) -> dict:
    by_key = {(r["id"], r["model"]): r for r in rows}
    diff = []
    for scene in sorted(subset):
        a = by_key[scene, first]
        b = by_key[scene, second]
        y = a["calories_kcal"]
        diff.append(
            abs(a["synthetic_calories_kcal"] - y)
            - abs(b["synthetic_calories_kcal"] - y)
        )
    diff = np.array(diff)
    rng = np.random.default_rng(42)
    draws = rng.integers(0, len(diff), size=(5000, len(diff)))
    return {
        "first": first,
        "second": second,
        "mean_mae_difference_first_minus_second": float(diff.mean()),
        "ci95": [
            float(x) for x in np.quantile(diff[draws].mean(axis=1), [0.025, 0.975])
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    args = parser.parse_args()
    repo = args.repo
    work = repo / "runs/synthetic-food-eval-20261202"
    manifest = json.loads((work / "synthetic/manifest.json").read_text())
    pairing = json.loads((work / "pairing.json").read_text())
    source_manifest = json.loads(
        (repo / "data/nutrition5k-test-full/manifest.json").read_text()
    )
    source_by_id = {s["id"]: s for s in source_manifest["samples"]}
    source = {}
    synthetic = {}
    for name in (*SELECTED, *LEGACY):
        if name in SELECTED:
            source_path = work / f"results/reference/{name}/predictions.json"
            synthetic_path = work / f"results/synthetic/{name}/predictions.json"
        else:
            source_path = work / f"results/legacy-reference/{name}/predictions.json"
            synthetic_path = work / f"results/legacy-synthetic/{name}/predictions.json"
        source[name] = records(source_path)
        synthetic[name] = records(synthetic_path)
    rows = []
    for sample in manifest["samples"]:
        scene = sample["id"]
        dish = sample["group_id"]
        assert sample["target"] == source_by_id[dish]["target"]
        for name in (*SELECTED, *LEGACY, "mean"):
            source_prediction = (
                source_manifest["training_mean"]
                if name == "mean"
                else source[name][scene]["prediction"]["mean"]
            )
            synthetic_prediction = (
                source_manifest["training_mean"]
                if name == "mean"
                else synthetic[name][scene]["prediction"]["mean"]
            )
            row = {"id": scene, "dish_id": dish, "model": name, **sample["target"]}
            for field in FIELDS:
                row[f"source_{field}"] = source_prediction[field]
                row[f"synthetic_{field}"] = synthetic_prediction[field]
            rows.append(row)
    with (work / "all-models-per-image.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    subsets = {
        "all_319": set(pairing["all_ids"]),
        "no_framing_flags_267": set(pairing["no_framing_flags_ids"]),
    }
    report = {
        "subsets": {},
        "caveat": "Synthetic labels are Nutrition5k source-food proxies; edited portions were not individually validated.",
    }
    for subset_name, ids in subsets.items():
        metrics = [
            score(rows, ids, model, population)
            for model in (*SELECTED, *LEGACY, "mean")
            for population in ("source", "synthetic")
        ]
        synthetic_rank = sorted(
            (metric for metric in metrics if metric["population"] == "synthetic"),
            key=lambda metric: metric["calorie_mae"],
        )
        selected_rank = [r for r in synthetic_rank if r["model"] in SELECTED]
        report["subsets"][subset_name] = {
            "metrics": metrics,
            "synthetic_ranking": [r["model"] for r in synthetic_rank],
            "selected_ranking": [r["model"] for r in selected_rank],
            "selected_top_vs_second": paired_difference(
                rows, ids, selected_rank[0]["model"], selected_rank[1]["model"]
            ),
        }
    (work / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    metrics = report["subsets"]["all_319"]["metrics"]
    by_key = {(m["model"], m["population"]): m for m in metrics}
    order = report["subsets"]["all_319"]["synthetic_ranking"]
    fig, ax = plt.subplots(figsize=(11, 6.9))
    yy = np.arange(len(order))
    ax.barh(
        yy - 0.18,
        [by_key[m, "source"]["calorie_mae"] for m in order],
        height=0.34,
        color="#aeb8c4",
    )
    ax.barh(
        yy + 0.18,
        [by_key[m, "synthetic"]["calorie_mae"] for m in order],
        height=0.34,
        color=["#166d83" if m in SELECTED else "#d5894d" for m in order],
    )
    ax.set_yticks(yy, [LABELS[m] for m in order])
    ax.invert_yaxis()
    ax.set_xlabel("Calorie mean absolute error (kcal; lower is better)")
    ax.set_title("Same 319 Nutrition5k target foods, two camera contexts")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    fig.legend(
        handles=[
            Patch(color="#aeb8c4", label="Nutrition5k source"),
            Patch(color="#166d83", label="Synthetic · selected"),
            Patch(color="#d5894d", label="Synthetic · earlier / mean"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.035),
        ncol=3,
        frameon=False,
    )
    fig.text(
        0.5,
        0.015,
        "Synthetic calorie labels assume the edit preserved the source portion; portions were not individually verified.",
        ha="center",
        fontsize=8,
        color="#4a5561",
    )
    fig.tight_layout(rect=(0, 0.085, 1, 1))
    fig.savefig(work / "all_models_source_vs_synthetic.png", dpi=200)
    fig.savefig(work / "all_models_source_vs_synthetic.svg")
    plt.close(fig)

    order = report["subsets"]["all_319"]["selected_ranking"]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    values = [by_key[m, "synthetic"]["calorie_mae"] for m in order]
    intervals = [by_key[m, "synthetic"]["calorie_mae_ci95"] for m in order]
    ax.barh(np.arange(3), values, color="#166d83")
    ax.errorbar(
        values,
        np.arange(3),
        xerr=[
            [v - lo for v, (lo, hi) in zip(values, intervals, strict=True)],
            [hi - v for v, (lo, hi) in zip(values, intervals, strict=True)],
        ],
        fmt="none",
        ecolor="#1d2730",
        capsize=4,
    )
    ax.set_yticks(np.arange(3), [LABELS[m] for m in order])
    ax.invert_yaxis()
    ax.set_xlabel("Synthetic calorie MAE (kcal; bootstrap 95% CI)")
    ax.set_title("Current selected models on synthetic scenes")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    for location, (value, (_, high)) in enumerate(zip(values, intervals, strict=True)):
        ax.text(high + 3, location, f"{value:.1f}", va="center", fontsize=9)
    ax.set_xlim(0, max(high for _, high in intervals) + 20)
    fig.text(
        0.5,
        0.02,
        "Synthetic labels assume source portions were preserved; edits were not individually verified.",
        ha="center",
        fontsize=8,
        color="#4a5561",
    )
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    fig.savefig(work / "selected_models_synthetic_ranking.png", dpi=200)
    fig.savefig(work / "selected_models_synthetic_ranking.svg")
    plt.close(fig)
    print(
        json.dumps(
            {
                "all_ranking": report["subsets"]["all_319"]["synthetic_ranking"],
                "selected_ranking": report["subsets"]["all_319"]["selected_ranking"],
                "clean_selected_ranking": report["subsets"]["no_framing_flags_267"][
                    "selected_ranking"
                ],
                "selected_top_vs_second": report["subsets"]["all_319"][
                    "selected_top_vs_second"
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
