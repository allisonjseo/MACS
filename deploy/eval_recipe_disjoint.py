"""Evaluate a validation-NLL-selected checkpoint on the fixed filtered test set."""

import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

import typer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval as evaluation
import vision


class CompiledPredictor(vision.VisionPredictor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        vision.compile_for_training(self.model, self.model.config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["resnet", "swin", "dino"])
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args()
    root = args.workspace
    study = root / "optuna-pilot" / args.model
    chosen = json.loads((study / "study-summary.json").read_text())
    trial = study / f"trial-{chosen['best_trial']:03d}"
    summary = json.loads((trial / "summary.json").read_text())
    config = json.loads((trial / "config.json").read_text())["train_config"]
    assert summary["epochs"] == 30 and not summary["stopped_early"]
    assert (
        config["loss"] == "gaussian_nll" and config["selection_metric"] == "calorie_nll"
    )
    assert config["freeze_backbone"] and config["compile_model"]
    output = root / "recipe-disjoint-evaluations" / args.model
    print(
        json.dumps(
            {
                "model": args.model,
                "trial": chosen["best_trial"],
                "epoch": summary["best_epoch"],
                "selection": "validation calorie NLL",
                "checkpoint": str(trial / "best.pt"),
                "inference": "float32, batch1, eval, no augmentation, compiled Inductor/default/fullgraph/dynamic",
                "manifest": str(root / "data/test-recipe-disjoint/manifest.json"),
            },
            indent=2,
        ),
        flush=True,
    )
    with patch.object(vision, "VisionPredictor", CompiledPredictor):
        try:
            evaluation.run(
                data_dir=root / "data/test-recipe-disjoint",
                predictor=evaluation.Backend.vision,
                checkpoint=trial / "best.pt",
                device="cuda",
                output=output,
                timeout=300,
                limit=None,
            )
        except typer.Exit as error:
            if error.exit_code != 0:
                raise
    result = json.loads((output / "summary.json").read_text())
    if result["attempted"] != 253 or result["succeeded"] != 253 or result["failed"]:
        raise RuntimeError(
            "Filtered evaluation must contain 253 successful predictions"
        )
    (output / "execution.json").write_text(
        json.dumps(
            {
                "compiled": True,
                "compile_backend": "inductor",
                "compile_mode": "default",
                "compile_fullgraph": True,
                "compile_dynamic": True,
                "training": False,
                "precision": "float32",
                "batch_size": 1,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
