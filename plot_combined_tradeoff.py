"""Matched-image comparison of tuned heads, CLIPSeg references, Luna and SIFT."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import typer

from plot_recipe_luna import luna_gaussian_std
from task_plots import nondominated, quantile_sweep

app = typer.Typer()
IMPORTED = {
    "resnet": ("ResNet + CLIPSeg", "ResNet-152 + CLIPSeg (untuned)"),
    "swin": ("Swin + CLIPSeg", "Swin V2 + CLIPSeg (untuned)"),
    "dinov3": ("DINO + CLIPSeg", "DINOv3 + CLIPSeg (untuned)"),
    "sift": ("SIFT", "SIFT (heuristic Gaussian)"),
}
ORDER = [
    "DINOv3",
    "Swin V2",
    "ResNet-152",
    "DINO + CLIPSeg",
    "Swin + CLIPSeg",
    "ResNet + CLIPSeg",
    "GPT-Luna",
    "SIFT",
    "Training Gaussian",
]
COLORS = {
    "DINOv3": "#009E73",
    "DINO + CLIPSeg": "#009E73",
    "Swin V2": "#D55E00",
    "Swin + CLIPSeg": "#D55E00",
    "ResNet-152": "#0072B2",
    "ResNet + CLIPSeg": "#0072B2",
    "GPT-Luna": "#AA4499",
    "SIFT": "#B08B00",
    "Training Gaussian": "#68737D",
}
LINES = {name: "dashed" if "CLIPSeg" in name else "solid" for name in ORDER}
LINES.update({"GPT-Luna": "dashdot", "SIFT": "dashdot", "Training Gaussian": "dotted"})


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_baselines(path, population):
    numeric = [
        "true_calories_kcal",
        *[
            f"{prefix}_{field}_kcal"
            for prefix in IMPORTED
            for field in ("mean", "sigma")
        ],
    ]
    data = pd.read_csv(path, converters=dict.fromkeys(numeric, float))
    required = {"image_id", *numeric}
    if not required.issubset(data.columns):
        raise ValueError("Baseline CSV is missing required per-image Gaussian columns")
    ids = [sample["id"] for sample in population["samples"]]
    if (
        data.image_id.duplicated().any()
        or len(data) != len(ids)
        or set(data.image_id) != set(ids)
    ):
        raise ValueError(
            "Baseline CSV must cover the complete unique cleaned-test ID set"
        )
    data = data.set_index("image_id").loc[ids]
    y = np.array(
        [sample["target"]["calories_kcal"] for sample in population["samples"]]
    )
    if not np.allclose(data.true_calories_kcal, y, rtol=0, atol=1e-9):
        raise ValueError("Imported truth labels differ from the cleaned test labels")
    if not np.isfinite(data[numeric].to_numpy()).all():
        raise ValueError("Imported Gaussian parameters and labels must be finite")
    for prefix in IMPORTED:
        if (data[f"{prefix}_sigma_kcal"] <= 0).any():
            raise ValueError("Imported sigma must be a positive standard deviation")
    return data


def verify_aggregate(data, path):
    aggregate = pd.read_csv(path)
    checks = {}
    for prefix, (_, source_name) in IMPORTED.items():
        original = aggregate[aggregate.model == source_name].sort_values("quantile")
        if original.empty or original["quantile"].duplicated().any():
            raise ValueError(
                "Missing or duplicate quantiles in supplied aggregate curves"
            )
        recomputed = quantile_sweep(
            data[f"{prefix}_mean_kcal"],
            data[f"{prefix}_sigma_kcal"],
            data.true_calories_kcal,
            original["quantile"].to_numpy(),
        )
        p_error = np.abs(recomputed.p_under.to_numpy() - original.p_under.to_numpy())
        y = recomputed.mean_over_kcal.to_numpy(dtype=float)
        supplied = original.mean_over_kcal.to_numpy(dtype=float)
        if not np.allclose(p_error, 0, rtol=0, atol=1e-12) or not np.allclose(
            y, supplied, rtol=1e-10, atol=1e-8, equal_nan=True
        ):
            raise ValueError(
                f"Per-image sigmas do not reproduce the supplied {source_name} curve as stds"
            )
        checks[source_name] = {
            "max_p_under_error": float(p_error.max()),
            "max_mean_over_kcal_error": float(np.nanmax(np.abs(y - supplied))),
        }
    return checks


def make_figure(curve, n, *, focus=False):
    from mizani.formatters import percent_format
    from plotnine import (
        aes,
        coord_cartesian,
        element_blank,
        element_line,
        element_text,
        geom_path,
        geom_point,
        ggplot,
        guide_legend,
        guides,
        labs,
        scale_color_manual,
        scale_linetype_manual,
        scale_x_continuous,
        theme,
        theme_minimal,
    )

    finite = curve[curve.mean_over_kcal.notna()].copy()
    stars = finite[np.isclose(finite.q, 0.95)]
    frontier = finite[finite.pooled_nondominated]
    figure = (
        ggplot(
            finite,
            aes(
                "p_under",
                "mean_over_kcal",
                color="model",
                linetype="model",
                group="model",
            ),
        )
        + geom_path(size=0.95, alpha=0.92)
        + geom_point(data=frontier, size=1.35, show_legend=False)
        + geom_point(data=stars, shape="*", size=3.0, show_legend=False)
        + scale_color_manual(values=COLORS, breaks=ORDER, name="Model")
        + scale_linetype_manual(values=LINES, breaks=ORDER, name="Model")
        + guides(
            color=guide_legend(ncol=3, byrow=True),
            linetype=guide_legend(ncol=3, byrow=True),
        )
        + scale_x_continuous(
            breaks=[0, 0.05, 0.1, 0.15, 0.2] if focus else [0, 0.2, 0.4, 0.6, 0.8, 1],
            labels=percent_format(accuracy=1),
        )
        + coord_cartesian(xlim=(0, 0.2) if focus else (0, 1), ylim=(0, None))
        + labs(
            title="Calorie trade-offs at low underestimation risk"
            if focus
            else "Calorie prediction trade-offs",
            subtitle=f"{n} shared recipe-disjoint test images · lower is better on both axes",
            x="Probability of underestimating calories",
            y="Mean excess when overestimating (kcal)",
            caption="Solid: validation-NLL winners; dashed: untuned CLIPSeg references. Stars mark q = 0.95.\nGPT-Luna uses a Gaussian approximation to reported intervals; SIFT uncertainty is heuristic.\nEstimates are floored at 0 kcal. Small circles mark pooled non-dominated sampled operating points.",
        )
        + theme_minimal(base_size=12, base_family="DejaVu Sans")
        + theme(
            figure_size=(11, 7.2),
            plot_title=element_text(size=18, weight="bold", color="#172B4D"),
            plot_subtitle=element_text(size=11, color="#596579"),
            plot_caption=element_text(size=9, ha="left", color="#596579"),
            legend_position="bottom",
            legend_title=element_blank(),
            legend_text=element_text(size=10.5),
            legend_key_width=32,
            panel_grid_minor=element_blank(),
            panel_grid_major=element_line(color="#E3E7EB", size=0.45),
        )
    )
    return figure


@app.command()
def build(
    baselines: Path = Path(
        "runs/imported/segmentation-253/per-image-calorie-gaussians.csv"
    ),
    aggregate: Path = Path("runs/imported/segmentation-253/plot-data.csv"),
    source: Path = Path("runs/babel/recipe-disjoint-luna-shared96"),
    manifest: Path = Path("data/nutrition5k-test-recipe-disjoint/manifest.json"),
    output: Path = Path("runs/babel/combined-tradeoff-shared96"),
):
    os.environ.setdefault(
        "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "macs-plotnine")
    )
    os.environ.setdefault(
        "XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "macs-plotnine-cache")
    )
    import matplotlib

    matplotlib.use("Agg")
    population = json.loads(manifest.read_text())
    imported = load_baselines(baselines, population)
    aggregate_checks = verify_aggregate(imported, aggregate)
    prior = json.loads((source / "report.json").read_text())
    ids = prior["ids"]
    if len(ids) != len(set(ids)) or not set(ids).issubset(imported.index):
        raise ValueError(
            "Shared Luna IDs must be unique and available for every baseline"
        )
    shared = imported.loc[ids]
    y = shared.true_calories_kcal.to_numpy()
    qs = np.array(prior["quantiles"])
    predictions = pd.read_csv(
        source / "matched_model_predictions.csv",
        converters=dict.fromkeys(["target_kcal", "mean_kcal", "std_kcal"], float),
    )
    groups = []
    for model, group in predictions.groupby("model", sort=False):
        if group.id.duplicated().any() or set(group.id) != set(ids):
            raise ValueError(
                "Local model predictions do not exactly match the shared population"
            )
        group = group.set_index("id").loc[ids]
        if not np.allclose(group.target_kcal, y, rtol=0, atol=1e-9):
            raise ValueError("Local model labels disagree with imported labels")
        groups.append(
            (
                str(model),
                group.mean_kcal.to_numpy(),
                group.std_kcal.to_numpy(),
                "learned Gaussian"
                if model != "Training Gaussian"
                else "training-only Gaussian moments",
            )
        )
    for prefix, (name, _) in IMPORTED.items():
        groups.append(
            (
                name,
                shared[f"{prefix}_mean_kcal"].to_numpy(),
                shared[f"{prefix}_sigma_kcal"].to_numpy(),
                "heuristic Gaussian"
                if prefix == "sift"
                else "untuned CLIPSeg Gaussian reference",
            )
        )
    luna = pd.read_csv(
        source / "matched_luna_predictions.csv",
        converters=dict.fromkeys(
            ["target_kcal", "mean_kcal", "interval_half_width_95_kcal"], float
        ),
    )
    if luna.id.duplicated().any() or set(luna.id) != set(ids):
        raise ValueError("Luna predictions do not exactly match the shared population")
    luna = luna.set_index("id").loc[ids]
    if not np.allclose(luna.target_kcal, y, rtol=0, atol=1e-9):
        raise ValueError("Luna labels differ from imported labels")
    groups.append(
        (
            "GPT-Luna",
            luna.mean_kcal.to_numpy(),
            luna_gaussian_std(luna.interval_half_width_95_kcal),
            "Gaussian approximation of prompted 95% half-width",
        )
    )
    if {group[0] for group in groups} != set(ORDER) or len(groups) != len(ORDER):
        raise ValueError("Expected exactly the nine declared model series")
    curves, raw = [], []
    for model, mean, std, convention in groups:
        curve = quantile_sweep(mean, std, y, qs, clip_zero=True)
        curve["model"] = model
        curve["uncertainty_convention"] = convention
        curves.append(curve)
        raw.extend(
            {
                "id": key,
                "model": model,
                "true_calories_kcal": float(truth),
                "mean_kcal": float(mu),
                "std_kcal": float(sigma),
                "uncertainty_convention": convention,
            }
            for key, truth, mu, sigma in zip(ids, y, mean, std, strict=True)
        )
    curves = pd.concat(curves, ignore_index=True)
    curves["pooled_nondominated"] = nondominated(curves)
    curves["model"] = pd.Categorical(curves.model, categories=ORDER, ordered=True)
    output.mkdir(parents=True, exist_ok=False)
    for focus, name in [
        (False, "combined_tradeoff"),
        (True, "combined_tradeoff_low_risk"),
    ]:
        fig = make_figure(curves, len(ids), focus=focus)
        for extension in ("png", "pdf", "svg"):
            fig.save(
                output / f"{name}.{extension}",
                width=11,
                height=7.2,
                dpi=220,
                verbose=False,
            )
    curves.to_csv(output / "quantile_sweep.csv", index=False)
    curves[np.isclose(curves.q, 0.95)].to_csv(
        output / "q95_operating_points.csv", index=False
    )
    curves[curves.pooled_nondominated].to_csv(
        output / "pareto_frontier.csv", index=False
    )
    pd.DataFrame(raw).to_csv(output / "per-image-predictions.csv", index=False)
    (output / "shared_test_ids.txt").write_text("".join(key + "\n" for key in ids))
    report = {
        "n": len(ids),
        "ids": ids,
        "ids_sha256": hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest(),
        "models": ORDER,
        "quantiles": qs.tolist(),
        "clip_zero": True,
        "metrics": {
            "p_under": "count(X<Y)/N",
            "mean_over_kcal": "mean(X-Y | X>=Y), including ties; undefined if no overestimates",
        },
        "validation": {
            "imported_ids_and_targets": "match all 253 cleaned test images before subsetting",
            "aggregate_curve_reproduction": aggregate_checks,
        },
        "inputs": {
            str(path): sha256(path)
            for path in [
                baselines,
                aggregate,
                manifest,
                source / "report.json",
                source / "matched_model_predictions.csv",
                source / "matched_luna_predictions.csv",
            ]
        },
        "caveats": [
            "CLIPSeg references are untuned and selected by five-target standardized validation NLL; unmasked models are calorie-validation-NLL winners.",
            "Luna curve assumes Gaussian shape; SIFT uncertainty is heuristic. Quantiles do not guarantee empirical coverage.",
        ],
        "new_inference": False,
        "code_sha256": sha256(__file__),
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(
        curves[np.isclose(curves.q, 0.95)][
            ["model", "p_under", "mean_over_kcal", "n"]
        ].to_json(orient="records", indent=2)
    )


if __name__ == "__main__":
    app()
