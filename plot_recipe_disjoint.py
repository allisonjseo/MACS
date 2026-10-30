"""Plot final calorie task trade-offs from cached filtered-test Gaussian outputs."""

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import typer

from task_plots import (
    PALETTE,
    make_plots,
    nondominated,
    quantile_sweep,
    save_figures,
    task_metrics,
)

app = typer.Typer()


@app.command()
def build(output: Path = Path("runs/babel/recipe-disjoint-scores")):
    started = time.perf_counter()
    os.environ.setdefault(
        "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "macs-plotnine")
    )
    os.environ.setdefault(
        "XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "macs-plotnine-cache")
    )
    import matplotlib

    matplotlib.use("Agg")
    from plotnine import labs

    report = json.loads((output / "report.json").read_text())
    data = pd.read_csv(output / "per-example.csv")
    ids = report["population"]["ids"]
    qs = np.unique(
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
    curves = []
    reference_labels = None
    for model, group in data.groupby("model", sort=False):
        model = str(model)
        if (
            len(group) != len(ids)
            or group["id"].duplicated().any()
            or set(group["id"]) != set(ids)
        ):
            raise ValueError(
                "All curves must use the complete identical filtered population"
            )
        group = group.set_index("id").loc[ids]
        labels = group["target_kcal"].to_numpy()
        if reference_labels is not None and not np.array_equal(
            labels, reference_labels
        ):
            raise ValueError("Labels differ between models")
        reference_labels = labels
        frame = quantile_sweep(
            group["mean_kcal"], group["std_kcal"], labels, qs, clip_zero=True
        )
        frame["model"] = model
        frame["series"] = "Gaussian " + model
        curves.append(frame)
    curve = pd.concat(curves, ignore_index=True)
    assert reference_labels is not None
    center = report["baseline"]["mean_kcal"]
    point = pd.DataFrame(
        [
            {
                "model": "Training Gaussian",
                "series": "Training mean",
                "estimate": "Training mean",
                **task_metrics(np.full(len(ids), center), reference_labels),
            }
        ]
    )
    pooled = pd.concat([curve, point], ignore_index=True)
    efficient = nondominated(pooled)
    curve["pooled_nondominated"] = efficient[: len(curve)]
    point["pooled_nondominated"] = efficient[len(curve) :]
    pooled["pooled_nondominated"] = efficient
    PALETTE["Training Gaussian"] = "#444444"
    figures, _ = make_plots(curve, point, len(ids), clip_zero=True)
    for name in figures:
        figures[name] += labs(
            subtitle=f"{len(ids)} recipe-disjoint test dishes · "
            + (
                "dashed line: nominal coverage"
                if name == "quantile_calibration"
                else "lower is better on both axes"
            )
        )
    save_figures(figures, output)
    curve.to_csv(output / "quantile_sweep.csv", index=False)
    curve[curve["q"].isin([0.5, 0.75, 0.9, 0.95, 0.99, 0.995, 0.999])].to_csv(
        output / "operating_points.csv", index=False
    )
    pooled[pooled["pooled_nondominated"]].to_csv(
        output / "pareto_frontier.csv", index=False
    )
    point.to_csv(output / "point_baseline.csv", index=False)
    report["primary_evaluation"] = (
        "test P(X<Y) versus E[X-Y | X>=Y], swept over model quantiles; NLL selects checkpoints on validation only"
    )
    report["task_metrics"] = {
        "p_under": "count(X<Y)/N",
        "mean_over_kcal": "conditional mean of X-Y over X>=Y, including ties; undefined if no overestimates",
        "estimate": "X(q)=max(0, mu + std*Normal.ppf(q))",
        "quantiles": qs.tolist(),
        "no_test_quantile_selection": True,
    }
    report["plot_code_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report["timing"]["task_plot_seconds"] = time.perf_counter() - started
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(
        curve[np.isclose(curve["q"], 0.95)][
            ["model", "p_under", "mean_over_kcal", "n"]
        ].to_json(orient="records", indent=2)
    )


if __name__ == "__main__":
    app()
