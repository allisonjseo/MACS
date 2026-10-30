"""Score fixed validation-selected Gaussian predictions on a filtered test population."""

import hashlib
import json
import math
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import typer

from task_plots import load_population, read_predictions

app = typer.Typer()
ROOT = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gaussian_nll(mean, std, labels):
    mu, sigma, y = (np.asarray(value, dtype=float) for value in (mean, std, labels))
    if mu.ndim != 1 or mu.shape != sigma.shape or mu.shape != y.shape or not len(mu):
        raise ValueError("Gaussian parameters and labels must be nonempty and aligned")
    if (
        not all(np.isfinite(value).all() for value in (mu, sigma, y))
        or (sigma <= 0).any()
    ):
        raise ValueError(
            "Gaussian parameters/labels must be finite; std must be positive"
        )
    return 0.5 * math.log(2 * math.pi) + np.log(sigma) + 0.5 * ((y - mu) / sigma) ** 2


@app.command()
def score(
    spec: Path = Path("configs/recipe-disjoint-eval.toml"),
    output: Path = Path("runs/babel/recipe-disjoint-scores"),
):
    started = time.perf_counter()
    settings = tomllib.loads(spec.read_text())
    population = load_population(ROOT / settings["population_manifest"])
    if population.sha256 != settings["manifest_sha256"]:
        raise ValueError("Filtered population differs from reviewed manifest")
    audit = json.loads((ROOT / settings["filter_report"]).read_text())
    if tuple(audit["retained_test_ids"]) != population.ids or audit[
        "retained_test_dishes"
    ] != len(population.ids):
        raise ValueError("Filter audit and scored population disagree")
    metrics, examples, sources = [], [], []
    baseline_moments = None
    train_fingerprint, validation_ids = None, None
    for model in settings["models"]:
        training = ROOT / model["training_run"]
        config = json.loads((training / "config.json").read_text())
        summary = json.loads((training / "summary.json").read_text())
        study = json.loads((training.parent / "study-summary.json").read_text())
        if study["best_trial"] != model["trial"] or not math.isclose(
            study["best_calorie_nll"], summary["best_selection_score"], abs_tol=1e-12
        ):
            raise ValueError(
                "Model is not the validation-NLL winner recorded by its study"
            )
        if (
            summary["epochs"] != 30
            or summary["stopped_early"]
            or summary["selection_metric"] != "calorie_nll"
        ):
            raise ValueError(
                "Winner must be a full-budget validation-calorie-NLL-selected checkpoint"
            )
        if train_fingerprint is None:
            train_fingerprint = config["manifest_sha256"]
            validation_ids = config["validation_ids"]
        if (
            config["manifest_sha256"] != train_fingerprint
            or config["validation_ids"] != validation_ids
        ):
            raise ValueError("Model selection populations differ")
        moments = (config["target_mean"][0], config["target_std"][0])
        if baseline_moments is not None and moments != baseline_moments:
            raise ValueError("Training-only normalization moments differ")
        baseline_moments = moments
        directory = ROOT / model["prediction_run"]
        records, provenance = read_predictions(directory, population)
        inference = json.loads((directory / "config.json").read_text())
        if str(Path(inference["predictor"]["checkpoint"]).parent) != config["output"]:
            raise ValueError("Predictions came from a different training run")
        mu = np.array(
            [r["backend_metadata"]["gaussian_mean"]["calories_kcal"] for r in records]
        )
        std = np.array(
            [r["backend_metadata"]["gaussian_std"]["calories_kcal"] for r in records]
        )
        losses = gaussian_nll(mu, std, population.labels)
        metrics.append(
            {
                "model": model["name"],
                "n": len(losses),
                "test_calorie_nll": float(losses.mean()),
                "validation_calorie_nll": summary["best_selection_score"],
                "selected_epoch": summary["best_epoch"],
                "trial": model["trial"],
            }
        )
        examples.extend(
            {
                "id": key,
                "model": model["name"],
                "target_kcal": float(y),
                "mean_kcal": float(m),
                "std_kcal": float(s),
                "nll_nats": float(loss),
            }
            for key, y, m, s, loss in zip(
                population.ids, population.labels, mu, std, losses, strict=True
            )
        )
        sources.append(
            {
                "model": model["name"],
                "training_run": str(training),
                "training_config_sha256": digest(training / "config.json"),
                "selected_epoch": summary["best_epoch"],
                **provenance,
            }
        )
    assert baseline_moments is not None
    mu = np.full(len(population.ids), baseline_moments[0])
    std = np.full(len(population.ids), baseline_moments[1])
    losses = gaussian_nll(mu, std, population.labels)
    metrics.append(
        {
            "model": "Training Gaussian",
            "n": len(losses),
            "test_calorie_nll": float(losses.mean()),
            "validation_calorie_nll": None,
            "selected_epoch": None,
            "trial": None,
        }
    )
    examples.extend(
        {
            "id": key,
            "model": "Training Gaussian",
            "target_kcal": float(y),
            "mean_kcal": float(m),
            "std_kcal": float(s),
            "nll_nats": float(loss),
        }
        for key, y, m, s, loss in zip(
            population.ids, population.labels, mu, std, losses, strict=True
        )
    )
    output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(metrics).to_csv(output / "scores.csv", index=False)
    pd.DataFrame(examples).to_csv(output / "per-example.csv", index=False)
    report = {
        "population": {
            "n": len(population.ids),
            "manifest_sha256": population.sha256,
            "original_test_n": audit["input_test_dishes"],
            "removed_n": audit["removed_test_dishes"],
            "ids": list(population.ids),
        },
        "filter_rule": audit["rule"],
        "filter_report_sha256": digest(ROOT / settings["filter_report"]),
        "selection": "minimum calorie-only validation NLL among completed full-budget Optuna trials; test labels never select checkpoint",
        "metric": "calorie-only full Gaussian test NLL in physical kcal units, nats/example; raw untruncated means and actual std, not 95% half-widths",
        "baseline": {
            "distribution": "constant untruncated Gaussian",
            "fit": "saved training-only population moments",
            "mean_kcal": baseline_moments[0],
            "std_kcal": baseline_moments[1],
        },
        "scores": metrics,
        "sources": sources,
        "spec_sha256": digest(spec),
        "code_sha256": digest(__file__),
        "timing": {"analysis_seconds": time.perf_counter() - started},
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    app()
