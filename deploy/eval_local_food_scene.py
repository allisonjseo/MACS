"""Run one verified frozen synthetic-food checkpoint on local CPU."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import typer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval as evaluation
import vision


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    chosen = plan["models"][args.model]
    if digest(args.data_dir / "manifest.json") != plan["manifest_sha256"]:
        raise ValueError("Manifest fingerprint mismatch")
    if digest(args.checkpoint) != chosen["checkpoint_sha256"]:
        raise ValueError("Checkpoint fingerprint mismatch")
    saved = vision.torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    settings = vision.TrainConfig.model_validate(saved["train_config"])
    if saved["epoch"] != chosen["epoch"]:
        raise ValueError("Checkpoint epoch mismatch")
    if settings.precision != "float32" or settings.augmentation != "none":
        raise ValueError("Unexpected saved training setting")
    if "train_config" in chosen:
        if settings.model_dump(mode="json") != chosen["train_config"]:
            raise ValueError("Selected checkpoint training configuration mismatch")
    elif settings.loss != chosen["loss"] or settings.backbone != chosen["backbone"]:
        raise ValueError("Earlier checkpoint identity mismatch")
    del saved
    try:
        evaluation.run(
            data_dir=args.data_dir,
            predictor=evaluation.Backend.vision,
            checkpoint=args.checkpoint,
            device="cpu",
            output=args.output,
            timeout=300,
            limit=None,
        )
    except typer.Exit as error:
        if error.exit_code != 0:
            raise
    summary = json.loads((args.output / "summary.json").read_text())
    if summary["attempted"] != 319 or summary["succeeded"] != 319 or summary["failed"]:
        raise ValueError("Incomplete evaluation")
    (args.output / "execution.json").write_text(
        json.dumps(
            {
                "plan_sha256": digest(args.plan),
                "checkpoint_sha256": digest(args.checkpoint),
                "manifest_sha256": digest(args.data_dir / "manifest.json"),
                "device": "cpu",
                "precision": "float32",
                "batch_size": 1,
                "compiled_inference": False,
                "training": False,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
