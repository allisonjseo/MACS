"""Draw the held-out synthetic adaptation comparison with an untrained head."""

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

MODELS = ("untrained_head", "baseline", "source_only", "synthetic")
LABELS = (
    "Untrained calorie head",
    "Original checkpoint",
    "Source-photo tuned branch",
    "Synthetic-scene tuned branch",
)
COLORS = ("#d2d7df", "#8999ac", "#d5894d", "#166d83")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--untrained", type=Path, required=True)
    parser.add_argument("--screened-report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = list(csv.DictReader(args.input.open())) + list(
        csv.DictReader(args.untrained.open())
    )
    allowed = (
        set(json.loads(args.screened_report.read_text())["sample_ids"])
        if args.screened_report
        else None
    )
    expected_n = 54 if allowed is not None else 68
    scores = {}
    ids = {}
    for model in MODELS:
        relevant = [
            row
            for row in rows
            if row["population"] == "synthetic"
            and row["model"] == model
            and (allowed is None or row["id"] in allowed)
        ]
        if len(relevant) != expected_n:
            raise ValueError(f"Expected {expected_n} synthetic predictions for {model}")
        ids[model] = {row["id"] for row in relevant}
        scores[model] = np.array(
            [float(row["absolute_error_kcal"]) for row in relevant]
        )
    if any(ids[model] != ids[MODELS[0]] for model in MODELS[1:]):
        raise ValueError("Compared models have different held-out scenes")

    means = []
    lows = []
    highs = []
    for model in MODELS:
        errors = scores[model]
        draws = np.random.default_rng(42).integers(
            0, len(errors), size=(5000, len(errors))
        )
        low, high = np.quantile(errors[draws].mean(axis=1), [0.025, 0.975])
        means.append(float(errors.mean()))
        lows.append(float(low))
        highs.append(float(high))
    fig, axis = plt.subplots(figsize=(7.2, 4.2))
    locations = np.arange(len(MODELS))
    axis.barh(locations, means, color=COLORS, height=0.62)
    axis.errorbar(
        means,
        locations,
        xerr=[
            [value - low for value, low in zip(means, lows, strict=True)],
            [high - value for value, high in zip(means, highs, strict=True)],
        ],
        fmt="none",
        ecolor="#27313d",
        capsize=4,
    )
    axis.set_yticks(locations, LABELS)
    axis.invert_yaxis()
    title = f"DINOv3 on {expected_n} held-out synthetic scenes"
    if allowed is not None:
        title = "DINOv3: 54 held-out scenes"
    axis.set_title(title)
    axis.set_xlabel("Calorie MAE (kcal; lower is better)")
    axis.grid(axis="x", alpha=0.2)
    axis.set_axisbelow(True)
    axis.set_xlim(0, max(highs) + 20)
    for location, (value, high) in enumerate(zip(means, highs, strict=True)):
        axis.text(high + 3, location, f"{value:.1f}", va="center", fontsize=9)
    fig.text(
        0.5,
        0.015,
        "Both tuned branches start from the original checkpoint; neither follows the other.\n"
        "Synthetic labels assume source portions were preserved. Whiskers: 95% CI.",
        ha="center",
        fontsize=8,
        color="#4a5561",
    )
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200)
    fig.savefig(args.output.with_suffix(".svg"))
    plt.close(fig)
    args.output.with_suffix(".json").write_text(
        json.dumps(
            {
                "n": expected_n,
                "sample_ids": sorted(ids[MODELS[0]]),
                "calorie_mae_kcal": dict(zip(MODELS, means, strict=True)),
                "mae_ci95_kcal": {
                    model: [low, high]
                    for model, low, high in zip(MODELS, lows, highs, strict=True)
                },
                "screened_report": str(args.screened_report)
                if args.screened_report
                else None,
                "label_status": "Nutrition5k source-food proxies; portions not individually verified",
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
