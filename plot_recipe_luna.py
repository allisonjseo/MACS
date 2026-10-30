"""Matched-population task plots with cached GPT-Luna predictions."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import typer

from task_plots import (
    PALETTE,
    load_population,
    make_plots,
    nondominated,
    quantile_sweep,
    read_predictions,
    save_figures,
    task_metrics,
)

app = typer.Typer()
ROOT = Path(__file__).resolve().parent
NORMAL_95_Z = 1.959963984540054


def matched_luna(clean_manifest, luna_manifest, luna_run):
    clean = json.loads(clean_manifest.read_bytes())
    source = json.loads(luna_manifest.read_bytes())
    records, provenance = read_predictions(luna_run, load_population(luna_manifest))
    indexed = {record["id"]: record for record in records}
    images = {sample["id"]: sample for sample in source["samples"]}
    samples = [sample for sample in clean["samples"] if sample["id"] in indexed]
    if not samples:
        raise ValueError("No shared cleaned-test predictions")
    for sample in samples:
        if (
            sample["image_sha256"] != images[sample["id"]]["image_sha256"]
            or sample["target"] != indexed[sample["id"]]["target"]
        ):
            raise ValueError(
                "Cached Luna image identity or labels differ from cleaned test"
            )
    ids = [sample["id"] for sample in samples]
    labels = np.array([sample["target"]["calories_kcal"] for sample in samples])
    means = np.array(
        [indexed[key]["prediction"]["mean"]["calories_kcal"] for key in ids]
    )
    half_widths = np.array(
        [indexed[key]["prediction"]["sigma"]["calories_kcal"] for key in ids]
    )
    return ids, labels, means, half_widths, provenance


def luna_gaussian_std(half_widths):
    half_widths = np.asarray(half_widths, dtype=float)
    if not np.isfinite(half_widths).all() or (half_widths <= 0).any():
        raise ValueError(
            "A Gaussian approximation needs finite positive interval half-widths"
        )
    return half_widths / NORMAL_95_Z


def mark_frontier(curve, point):
    combined = pd.concat([curve, point], ignore_index=True)
    efficient = nondominated(combined)
    curve = curve.copy()
    point = point.copy()
    curve["pooled_nondominated"] = efficient[: len(curve)]
    point["pooled_nondominated"] = efficient[len(curve) :]
    return curve, point


@app.command()
def build(
    scores: Path = Path("runs/babel/recipe-disjoint-scores"),
    output: Path = Path("runs/babel/recipe-disjoint-luna-shared96"),
):
    os.environ.setdefault(
        "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "macs-plotnine")
    )
    os.environ.setdefault(
        "XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "macs-plotnine-cache")
    )
    import matplotlib

    matplotlib.use("Agg")
    from plotnine import labs

    clean_manifest = ROOT / "data/nutrition5k-test-recipe-disjoint/manifest.json"
    luna_manifest = ROOT / "data/nutrition5k-200/manifest.json"
    luna_run = ROOT / "runs/nutrition5k-200-gpt-6-luna-low-95pct"
    ids, labels, means, half_widths, provenance = matched_luna(
        clean_manifest, luna_manifest, luna_run
    )
    report = json.loads((scores / "report.json").read_text())
    data = pd.read_csv(scores / "per-example.csv", float_precision="round_trip")
    qs = np.array(report["task_metrics"]["quantiles"])
    curves = []
    selected = []
    for model, group in data.groupby("model", sort=False):
        group = group.set_index("id")
        if group.index.duplicated().any() or not set(ids).issubset(group.index):
            raise ValueError(
                "A model is missing shared images or has duplicate predictions"
            )
        group = group.loc[ids]
        if not np.array_equal(group["target_kcal"].to_numpy(), labels):
            raise ValueError("Model labels differ from the common cleaned-test labels")
        selected.append(group.reset_index())
        frame = quantile_sweep(
            group["mean_kcal"], group["std_kcal"], labels, qs, clip_zero=True
        )
        frame["model"] = str(model)
        frame["series"] = "Gaussian " + str(model)
        curves.append(frame)
    curve = pd.concat(curves, ignore_index=True)
    point = pd.DataFrame(
        [
            {
                "model": "Training Gaussian",
                "series": "Training mean",
                "estimate": "Training mean",
                **task_metrics(
                    np.full(len(ids), report["baseline"]["mean_kcal"]), labels
                ),
            },
            {
                "model": "Luna/low",
                "series": "Luna mean",
                "estimate": "Saved Luna/low",
                **task_metrics(means, labels),
            },
        ]
    )
    curve, point = mark_frontier(curve, point)
    PALETTE["Training Gaussian"] = "#444444"
    output.mkdir(parents=True, exist_ok=False)
    figures, _ = make_plots(curve, point, len(ids), clip_zero=True)
    figures = {
        name: plot
        + labs(
            subtitle=f"{len(ids)} shared recipe-disjoint images · GPT-6-Luna/low shown as a point"
        )
        for name, plot in figures.items()
        if name != "quantile_calibration"
    }
    save_figures(figures, output)
    curve.to_csv(output / "quantile_sweep.csv", index=False)
    point.to_csv(output / "point_operating_points.csv", index=False)
    pd.concat(selected, ignore_index=True).to_csv(
        output / "matched_model_predictions.csv", index=False
    )
    pd.DataFrame(
        {
            "id": ids,
            "target_kcal": labels,
            "mean_kcal": means,
            "interval_half_width_95_kcal": half_widths,
        }
    ).to_csv(output / "matched_luna_predictions.csv", index=False)
    approximate = quantile_sweep(
        means, luna_gaussian_std(half_widths), labels, qs, clip_zero=True
    )
    approximate["model"] = "Luna/low"
    approximate["series"] = "Luna assumed Gaussian"
    all_curves, approximate_points = mark_frontier(
        pd.concat([curve, approximate], ignore_index=True), point
    )
    figures, _ = make_plots(all_curves, approximate_points, len(ids), clip_zero=True)
    assumption = "Luna curve assumes a Gaussian: std = reported 95% interval half-width / 1.960.\nIt is an approximation to prompted uncertainty, not a learned Gaussian likelihood."
    approximate_figures = {}
    for name, plot in figures.items():
        if name == "quantile_calibration":
            continue
        approximate_figures[name + "_luna_gaussian_approx"] = plot + labs(
            title="Calorie trade-off: Luna Gaussian approximation"
            if name == "task_tradeoff"
            else "Low-risk trade-off: Luna Gaussian approximation",
            subtitle=f"{len(ids)} shared recipe-disjoint images · lower is better on both axes",
            caption=assumption,
        )
    save_figures(approximate_figures, output)
    all_curves.to_csv(output / "quantile_sweep_luna_gaussian_approx.csv", index=False)
    all_curves[np.isclose(all_curves["q"], 0.95)].to_csv(
        output / "q95_luna_gaussian_approx.csv", index=False
    )
    identity = {
        "n": len(ids),
        "full_cleaned_n": len(report["population"]["ids"]),
        "ids": ids,
        "ids_sha256": hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest(),
        "population": "intersection of cleaned test IDs and saved successful GPT-6-Luna/low predictions; identical IDs/labels/images for every plotted model",
        "luna": provenance,
        "model_source_report_sha256": hashlib.sha256(
            (scores / "report.json").read_bytes()
        ).hexdigest(),
        "mean_point": point.to_dict(orient="records"),
        "quantiles": qs.tolist(),
        "clip_zero": True,
        "gaussian_approximation": "optional separate figure; std = 95% interval half-width / 1.959963984540054; no Gaussian shape or coverage guarantee claimed for Luna",
        "new_inference": False,
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (output / "report.json").write_text(
        json.dumps(identity, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {
                "output": str(output.resolve()),
                "n": len(ids),
                "luna_mean": point[point.model == "Luna/low"].to_dict(orient="records"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    app()
