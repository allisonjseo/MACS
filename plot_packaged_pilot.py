"""Plot the corrected packaged-food pilot using the repository's task metrics."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from packaged_food_pilot import DEFAULT_OUTPUT, archive, digest, save
from task_plots import make_plots, nondominated, quantile_sweep, save_figures

NAMES = {"resnet": "ResNet-152", "swin": "Swin V2", "dino": "DINOv3", "sift": "SIFT"}


def build(root):
    cache = root / "runtime" / "plot-cache"
    os.environ.setdefault("MPLCONFIGDIR", str(cache / "matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache))
    import matplotlib

    matplotlib.use("Agg")
    from plotnine import labs

    share = root / "share"
    output = share / "results/task-plots"
    output.mkdir(parents=True, exist_ok=False)
    manifest_path = share / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    ids = [sample["id"] for sample in manifest["samples"]]
    truth = np.array(
        [sample["target"]["calories_kcal"] for sample in manifest["samples"]]
    )
    assert len(ids) == len(set(ids)) == 9
    assert sorted(set(truth)) == [220, 610, 960]
    quantiles = np.unique(
        np.round(
            np.r_[
                np.linspace(0.01, 0.99, 197),
                0.5,
                0.75,
                0.9,
                0.95,
                0.975,
                0.995,
                0.999,
                0.9999,
            ],
            8,
        )
    )
    curves, sources = [], []
    for method, name in NAMES.items():
        folder = share / "results" / method
        path = folder / "predictions.json"
        rows = json.loads(path.read_text())
        provenance = json.loads((folder / "provenance.json").read_text())
        assert provenance["manifest_sha256"] == digest(manifest_path)
        assert [row["id"] for row in rows] == ids
        assert all(row["status"] == "ok" for row in rows)
        assert np.array_equal([row["target"]["calories_kcal"] for row in rows], truth)
        mean = np.array([row["gaussian_mean"]["calories_kcal"] for row in rows])
        std = np.array([row["gaussian_std"]["calories_kcal"] for row in rows])
        frame = quantile_sweep(mean, std, truth, quantiles, clip_zero=True)
        frame["model"] = name
        frame["series"] = "Gaussian " + name
        frame["method"] = method
        frame["underestimation_rate_pct"] = frame["p_under"] * 100
        shortfalls = []
        for q in quantiles:
            error = np.maximum(0, mean + std * norm.ppf(q)) - truth
            shortfalls.append(
                float((-error[error < 0]).mean()) if (error < 0).any() else None
            )
        frame["mean_shortfall_given_underestimation_kcal"] = shortfalls
        frame["within_model_nondominated"] = nondominated(frame)
        curves.append(frame)
        sources.append(
            {
                "method": method,
                "predictions_sha256": digest(path),
                "checkpoint_epoch": provenance.get("checkpoint_epoch"),
                "checkpoint_sha256": provenance["config"].get("checkpoint_sha256"),
            }
        )
    curve = pd.concat(curves, ignore_index=True)
    curve["pooled_nondominated"] = nondominated(curve)
    curve.to_csv(output / "quantile_sweep.csv", index=False)
    curve[curve["pooled_nondominated"]].to_csv(
        output / "pareto_frontier.csv", index=False
    )
    curve[curve["within_model_nondominated"]].to_csv(
        output / "per-model-frontiers.csv", index=False
    )
    operating = curve[
        curve["q"].isin([0.5, 0.75, 0.9, 0.95, 0.99, 0.995, 0.999])
    ].copy()
    operating.to_csv(output / "operating_points.csv", index=False)
    figures, _ = make_plots(curve, pd.DataFrame(), n=9, clip_zero=True)
    subtitle = "9 photos across 3 food categories · portion labels: 220, 610, 960 kcal"
    for key, figure in figures.items():
        figures[key] = figure + labs(subtitle=subtitle)
    save_figures(figures, output)
    save(
        output / "metadata.json",
        {
            "n_images": 9,
            "n_food_categories": 3,
            "manifest_sha256": digest(manifest_path),
            "plot_script_sha256": digest(Path(__file__)),
            "task_metrics_code_sha256": digest(Path(__file__).parent / "task_plots.py"),
            "quantiles": quantiles.tolist(),
            "clip_zero": True,
            "sources": sources,
            "p_under": "count(X < Y) / 9",
            "mean_over_kcal": "mean(X - Y | X >= Y); ties count, undefined if no overestimates",
            "mean_shortfall_given_underestimation_kcal": "mean(Y - X | X < Y); undefined if no underestimates",
            "estimate": "X(q) = max(0, gaussian_mean + gaussian_std * Normal.ppf(q))",
            "selection": "Descriptive quantile sweep; no pilot-based deployment quantile selection",
            "frontier": "Non-dominated sampled operating points pooled over the four methods; lower is better on both axes",
        },
    )
    (output / "README.txt").write_text(
        "Corrected packaged-food pilot: 9 photos in 3 food categories.\n"
        "General Tso's is FOUR servings = 960 kcal per photo.\n"
        "All three CLIPSeg curves and SIFT use the same nine photos and labels.\n\n"
        "Horizontal axis: fraction of photos underestimated. Vertical axis: mean kcal\n"
        "excess only among photos overestimated, including exact ties with zero excess.\n"
        "Lower is better on both axes. If there are no overestimates, excess is undefined\n"
        "and the point is omitted from the graph. Rates change in steps of 1/9 = 11.1%.\n"
        "Lines show the sampled quantile sweeps; circles mark the pooled sampled Pareto\n"
        "frontier. Stars are the nominal 95th-percentile settings, not guaranteed 95%\n"
        "empirical coverage. The estimate is max(0, mean + std * Normal.ppf(q));\n"
        "q=0.95 uses 1.645 standard deviations and q=0.5 uses the predicted mean.\n"
        "The models labeled ResNet-152, Swin V2 and DINOv3 all include CLIPSeg.\n"
        "No quantile was selected for deployment using these pilot labels.\n\n"
        "operating_points.csv includes mean shortfall among underestimates, the counts\n"
        "under/over, and the usual conditional excess and underestimation rate.\n"
        "PNG, PDF and SVG versions of each graph are supplied along with full CSVs.\n"
    )
    archive(output, root / "packaged-meals-pareto.zip")
    archive(share, root / "packaged-meals-with-results.zip")
    print(
        operating[operating["q"].isin([0.5, 0.95])][
            [
                "model",
                "q",
                "underestimation_rate_pct",
                "mean_over_kcal",
                "mean_shortfall_given_underestimation_kcal",
                "n_under",
                "n_over",
            ]
        ].to_string(index=False)
    )
    print(
        "Pooled frontier points:",
        curve[curve["pooled_nondominated"]][
            ["model", "q", "underestimation_rate_pct", "mean_over_kcal"]
        ].to_string(index=False),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=DEFAULT_OUTPUT)
    build(parser.parse_args().pilot)
