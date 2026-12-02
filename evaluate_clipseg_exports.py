"""Choose CLIPSeg calorie quantiles on validation, then evaluate fixed test policies."""

import argparse
import csv
import json
import math
import zipfile
from pathlib import Path

import numpy as np
from scipy.stats import norm

from vision import TARGETS


def select_quantile(truth, mean, std, maximum_underestimation=0.1):
    """Empirical validation constraint, including zero-calorie dishes and ties."""
    truth, mean, std = (np.asarray(array, dtype=float) for array in (truth, mean, std))
    if not len(truth) or truth.shape != mean.shape or truth.shape != std.shape:
        raise ValueError("Need nonempty aligned arrays")
    if not 0 <= maximum_underestimation < 1:
        raise ValueError("Underestimation limit must lie in [0, 1)")
    if not all(np.isfinite(array).all() for array in (truth, mean, std)):
        raise ValueError("Inputs must be finite")
    if (std <= 0).any() or (truth < 0).any():
        raise ValueError("Standard deviations must be positive and labels nonnegative")
    allowed = math.floor(maximum_underestimation * len(truth))
    critical = np.where(truth > 0, (truth - mean) / std, -np.inf)
    boundary = float(np.sort(critical)[len(truth) - allowed - 1])
    if not math.isfinite(boundary):
        raise ValueError("No finite lower quantile boundary; too few positive labels")
    q = float(norm.cdf(boundary))
    for _ in range(100):
        if not 0 < q < 1:
            raise ValueError(
                "Required quantile cannot be represented strictly inside (0, 1)"
            )
        z = float(norm.ppf(q))
        under = int((np.maximum(0, mean + std * z) < truth).sum())
        if under <= allowed:
            return {
                "q": q,
                "z": z,
                "allowed_underestimates": allowed,
                "underestimates": under,
            }
        q = float(np.nextafter(q, 1.0))
    raise RuntimeError("Could not satisfy the empirical constraint after rounding")


def read_rows(path, expected_count):
    rows = json.loads(path.read_text())
    assert len(rows) == len({row["id"] for row in rows}) == expected_count
    if any(row["status"] != "ok" for row in rows):
        raise ValueError(
            f"All images must have predictions; do not silently drop failures: {path}"
        )
    return rows


def evaluate(exports):
    share = exports / "share"
    output = share / "evaluation"
    output.mkdir(exist_ok=False)
    provenance = json.loads((share / "checkpoint-provenance.json").read_text())
    selections, detailed, summary_rows, decisions = {}, [], [], []
    for model in ("resnet", "swin", "dino"):
        populations = {
            split: read_rows(
                share / model / split / "predictions_with_fallback.json", n
            )
            for split, n in (("validation551", 551), ("test507", 507))
        }
        validation = populations["validation551"]
        selection = select_quantile(
            [row["target"]["calories_kcal"] for row in validation],
            [row["gaussian_mean"]["calories_kcal"] for row in validation],
            [row["gaussian_std"]["calories_kcal"] for row in validation],
        )
        selection.update(
            model=model, validation_n=551, maximum_validation_underestimation=0.1
        )
        selections[model] = selection
        for split, rows in populations.items():
            truth = np.array([row["target"]["calories_kcal"] for row in rows])
            mean = np.array([row["gaussian_mean"]["calories_kcal"] for row in rows])
            std = np.array([row["gaussian_std"]["calories_kcal"] for row in rows])
            estimates = np.maximum(0, mean + std * selection["z"])
            errors = estimates - truth
            over = errors >= 0
            result = {
                "model": model,
                "checkpoint_epoch": provenance["checkpoints"][model]["epoch"],
                "split": split,
                "n": len(rows),
                "quantile_selected_on_validation": selection["q"],
                "underestimates": int((errors < 0).sum()),
                "underestimation_rate_pct": float(100 * (errors < 0).mean()),
                "overestimates_including_ties": int(over.sum()),
                "mean_excess_given_overestimation_kcal": float(errors[over].mean())
                if over.any()
                else None,
                "calorie_mae_of_clamped_mean": float(
                    np.abs(np.maximum(mean, 0) - truth).mean()
                ),
                "unmasked_fallbacks": sum(
                    row["used_unmasked_fallback"] for row in rows
                ),
            }
            summary_rows.append(result)
            metrics = {}
            for target in TARGETS:
                y = np.array([row["target"][target] for row in rows])
                mu = np.array([row["gaussian_mean"][target] for row in rows])
                sigma = np.array([row["gaussian_std"][target] for row in rows])
                half_width = norm.ppf(0.975) * sigma
                metrics[target] = {
                    "mae_of_clamped_mean": float(np.abs(np.maximum(mu, 0) - y).mean()),
                    "gaussian_nll_nats": float(
                        (
                            0.5 * np.log(2 * np.pi)
                            + np.log(sigma)
                            + 0.5 * ((y - mu) / sigma) ** 2
                        ).mean()
                    ),
                    "nominal_95_interval_coverage_pct": float(
                        100 * (np.abs(y - mu) <= half_width).mean()
                    ),
                    "mean_95_interval_width": float((2 * half_width).mean()),
                }
            detailed.append({**result, "metrics": metrics})
            for row, estimate, error in zip(rows, estimates, errors, strict=True):
                decisions.append(
                    {
                        "model": model,
                        "split": split,
                        "id": row["id"],
                        "true_calories_kcal": row["target"]["calories_kcal"],
                        "selected_quantile": selection["q"],
                        "calorie_estimate": float(estimate),
                        "error_kcal": float(error),
                        "underestimated": bool(error < 0),
                        "used_unmasked_fallback": row["used_unmasked_fallback"],
                    }
                )
    for name, data in (
        ("evaluation-summary.csv", summary_rows),
        ("per-image-decisions.csv", decisions),
    ):
        with (output / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    for name, data in (
        ("validation-selected-quantiles.json", selections),
        ("evaluation-summary.json", detailed),
    ):
        (output / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    (output / "README.txt").write_text(
        "Inference policy: predictions_with_fallback.json consistently for validation and test.\n"
        "For each fixed checkpoint, choose a continuous Gaussian quantile using only the\n"
        "551 validation labels. The empirical boundary permits floor(0.10*551)=55\n"
        "underestimates. Predictions are max(0, mean + std*Normal.ppf(q)); ties are\n"
        "not underestimates. A zero-calorie label cannot be underestimated. The q value\n"
        "is rounded upward as needed to satisfy the actual floating-point calculation.\n"
        "Apply that same q unchanged to all 507 test images. No test-label optimization,\n"
        "393-image filtering, checkpoint reselection, or retraining occurs.\n\n"
        "This implements the stated empirical validation <=10% constraint; the post did\n"
        "not specify a quantile grid or finite-sample conformal correction, so neither\n"
        "is added here. This does not guarantee <=10% on test or new dishes. Existing\n"
        "day/session leakage and repeated checkpoint selection on validation remain.\n"
        "Mean excess conditions on estimates >= truth, including zero-excess ties.\n"
        "Point MAE is for max(0, Gaussian mean), separately from the selected quantile.\n"
    )
    (output / "evaluator_source.py").write_bytes(Path(__file__).read_bytes())
    archive = exports / "clipseg-test507-validation551.zip"
    temp = archive.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(share.rglob("*")):
            if path.is_file():
                bundle.write(path, arcname=path.relative_to(share))
    with zipfile.ZipFile(temp) as bundle:
        assert bundle.testzip() is None
    temp.replace(archive)
    for result in summary_rows:
        print(json.dumps(result), flush=True)
    return summary_rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exports", type=Path, required=True)
    evaluate(parser.parse_args().exports.resolve())
