"""Prepare and merge parallel Luna evaluations of the 319 food scenes."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from eval import score
from predictors import PROMPT
from schemas import EvaluationRecord, Manifest


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def check_config(config: dict, *, expected_manifest: str, ids: list[str]) -> None:
    predictor = config["predictor"]
    assert predictor["backend"] == "codex"
    assert predictor["model"] == {"id": "gpt-6-luna", "reasoning_effort": "low"}
    assert predictor["prompt"] == PROMPT
    assert predictor["sdk_version"] == "0.160.0"
    assert predictor["runtime_version"] == "0.160.0"
    assert config["manifest_sha256"] == expected_manifest
    assert config["sample_ids"] == ids
    assert config["timeout_seconds"] == 300


def prepare(args: argparse.Namespace) -> None:
    full_path = args.data_root / "synthetic/manifest.json"
    full = json.loads(full_path.read_text())
    Manifest.model_validate(full)
    samples = full["samples"]
    pilot_dir = args.output.parent / "luna-pilot"
    pilot_config = json.loads((pilot_dir / "config.json").read_text())
    pilot_summary = json.loads((pilot_dir / "summary.json").read_text())
    pilot_ids = [item["id"] for item in samples[:3]]
    check_config(pilot_config, expected_manifest=digest(full_path), ids=pilot_ids)
    assert pilot_summary["attempted"] == pilot_summary["succeeded"] == 3
    assert pilot_summary["failed"] == 0
    assert len(samples) == 319
    shards: list[dict[str, Any]] = []
    remaining = samples[3:]
    for index in range(4):
        selected = remaining[index::4]
        assert len(selected) == 79
        data_dir = args.data_root / f"luna-shard-{index:02d}"
        manifest = {
            **full,
            "n": len(selected),
            "samples": selected,
            "preparation": {
                **full.get("preparation", {}),
                "luna_shard": {
                    "index": index,
                    "shards": 4,
                    "source_manifest_sha256": digest(full_path),
                    "pilot_ids": pilot_ids,
                },
            },
        }
        Manifest.model_validate(manifest)
        manifest_path = data_dir / "manifest.json"
        write_json(manifest_path, manifest)
        shards.append(
            {
                "index": index,
                "data_dir": str(data_dir),
                "manifest_sha256": digest(manifest_path),
                "ids": [item["id"] for item in selected],
                "output": str(args.output / f"shard-{index:02d}"),
            }
        )
    all_ids = pilot_ids + [scene for shard in shards for scene in shard["ids"]]
    assert len(all_ids) == len(set(all_ids)) == 319
    assert set(all_ids) == {item["id"] for item in samples}
    plan = {
        "source_manifest": str(full_path),
        "source_manifest_sha256": digest(full_path),
        "model": "gpt-6-luna",
        "reasoning_effort": "low",
        "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(),
        "sdk_version": "0.160.0",
        "runtime_version": "0.160.0",
        "timeout_seconds_per_image": 300,
        "seed": 42,
        "model_sampling_seed": "not exposed",
        "execution": "fresh ephemeral read-only thread per image; tools and web disabled",
        "concurrent_shards": 4,
        "pilot": {"output": str(pilot_dir), "ids": pilot_ids},
        "shards": shards,
        "output": str(args.output),
        "expected_images": 319,
        "label_status": "Nutrition5k source-food proxy; synthetic portions not individually validated",
    }
    write_json(args.output / "plan.json", plan)
    print(
        json.dumps(
            {"pilot": pilot_ids, "shard_sizes": [79] * 4, "total": 319}, indent=2
        )
    )


def combine(args: argparse.Namespace) -> None:
    plan_path = args.output / "plan.json"
    plan = json.loads(plan_path.read_text())
    full_path = Path(plan["source_manifest"])
    assert digest(full_path) == plan["source_manifest_sha256"]
    full = json.loads(full_path.read_text())
    by_id = {item["id"]: item for item in full["samples"]}
    specs = [
        {
            "output": plan["pilot"]["output"],
            "ids": plan["pilot"]["ids"],
            "manifest_sha256": plan["source_manifest_sha256"],
        },
        *plan["shards"],
    ]
    records = {}
    for spec in specs:
        directory = Path(spec["output"])
        config = json.loads((directory / "config.json").read_text())
        check_config(config, expected_manifest=spec["manifest_sha256"], ids=spec["ids"])
        if "data_dir" in spec:
            assert (
                digest(Path(spec["data_dir"]) / "manifest.json")
                == spec["manifest_sha256"]
            )
        rows = json.loads((directory / "predictions.json").read_text())
        assert [row["id"] for row in rows] == spec["ids"]
        for raw in rows:
            row = EvaluationRecord.model_validate(raw)
            assert row.id not in records
            assert row.target.model_dump() == by_id[row.id]["target"]
            records[row.id] = row
    ordered = [records[item["id"]] for item in full["samples"]]
    assert len(ordered) == plan["expected_images"] == 319
    summary = score(ordered)
    assert summary.attempted == summary.succeeded == 319 and summary.failed == 0
    write_json(args.output / "manifest.json", full)
    write_json(
        args.output / "config.json",
        {
            "model": plan["model"],
            "reasoning_effort": plan["reasoning_effort"],
            "prompt": PROMPT,
            "source_manifest_sha256": plan["source_manifest_sha256"],
            "plan_sha256": digest(plan_path),
            "shard_outputs": [spec["output"] for spec in specs],
            "sample_ids": [item["id"] for item in full["samples"]],
        },
    )
    write_json(
        args.output / "predictions.json",
        [row.model_dump(mode="json") for row in ordered],
    )
    write_json(args.output / "summary.json", summary.model_dump(mode="json"))
    print(summary.model_dump_json(indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "combine"))
    parser.add_argument(
        "--data-root", type=Path, default=Path("/private/tmp/macs-food-full")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    (prepare if args.action == "prepare" else combine)(args)


if __name__ == "__main__":
    main()
