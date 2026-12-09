"""Build paired evaluation manifests for the published food-scene dataset."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from schemas import Manifest


def write_json(path: Path, value: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--selected-plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--babel-root", type=Path, default=Path("/home/cyrils/macs"))
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive) as archive:
        published = json.loads(archive.read("food_scene_eval_v1/manifest.json"))
    source = json.loads(args.source_manifest.read_text())
    by_id = {sample["id"]: sample for sample in source["samples"]}
    selected = json.loads(args.selected_plan.read_text())
    assert len(published["entries"]) == published["counts"]["triplets"] == 319
    assert len({entry["nutrition5k_id"] for entry in published["entries"]}) == 319
    assert all(entry["review_decision"] == "pass" for entry in published["entries"])
    output = args.output
    archive_hash = hashlib.sha256(args.archive.read_bytes()).hexdigest()
    source_hash = hashlib.sha256(args.source_manifest.read_bytes()).hexdigest()
    full_ids = []
    clean_ids = []
    for population in ("synthetic", "reference"):
        samples = []
        for entry in published["entries"]:
            dish = by_id[entry["nutrition5k_id"]]
            if population == "reference":
                image = entry["files"]["nutrition5k_reference"]
                digest = entry["sha256"]["nutrition5k_reference"]
                assert digest == dish["image_sha256"]
            else:
                image = entry["files"]["synthetic_image"]
                digest = entry["sha256"]["synthetic_image"]
            assert (
                abs(
                    entry["nutrition5k_reference_calories_kcal"]
                    - dish["target"]["calories_kcal"]
                )
                < 1e-5
            )
            samples.append(
                {
                    "id": entry["id"],
                    "image": "../food_scene_eval_v1/" + image,
                    "image_sha256": digest,
                    "target": dish["target"],
                    "group_id": entry["nutrition5k_id"],
                }
            )
            if population == "synthetic":
                full_ids.append(entry["id"])
                if not entry["quality_flags"]:
                    clean_ids.append(entry["id"])
        manifest = {
            "dataset": "food_scene_eval_v1",
            "source": "Published food_scene_eval_v1 archive and Nutrition5k RGB test manifest",
            "license": source["license"],
            "split": population,
            "seed": 42,
            "n": len(samples),
            "training_mean": source["training_mean"],
            "training_label_count": source["training_label_count"],
            "preparation": {
                "archive_sha256": archive_hash,
                "source_manifest_sha256": source_hash,
                "source_validation": published["validation_status"],
                "synthetic_label_status": "Nutrition5k source-food proxy; portion not individually validated",
                "paired": True,
            },
            "samples": samples,
        }
        Manifest.model_validate(manifest)
        manifest_hash = write_json(output / population / "manifest.json", manifest)
        plan = {
            "dataset_babel": str(
                args.babel_root / "data/food-scene-eval-v1" / population
            ),
            "manifest_sha256": manifest_hash,
            "output_babel": str(
                args.babel_root / "synthetic-food-eval-20261202" / population
            ),
            "expected_images": 319,
            "inference": selected["inference"],
            "scheduler": selected["scheduler"],
            "models": {
                name: {
                    **model,
                    "changes_from_previous_inference": {
                        "population": population + " paired 319 scenes",
                        "output": str(
                            args.babel_root
                            / "synthetic-food-eval-20261202"
                            / population
                        ),
                        "compiler_cache": "fresh per Slurm job",
                    },
                }
                for name, model in selected["models"].items()
            },
        }
        write_json(output / f"{population}-plan.json", plan)
    write_json(
        output / "pairing.json",
        {
            "all_ids": full_ids,
            "no_framing_flags_ids": clean_ids,
            "counts": {"all": len(full_ids), "no_framing_flags": len(clean_ids)},
            "archive_sha256": archive_hash,
            "source_manifest_sha256": source_hash,
        },
    )
    print(
        json.dumps(
            {
                "counts": {"all": len(full_ids), "no_framing_flags": len(clean_ids)},
                "archive_sha256": archive_hash,
                "source_manifest_sha256": source_hash,
                "manifests": {
                    population: hashlib.sha256(
                        (output / population / "manifest.json").read_bytes()
                    ).hexdigest()
                    for population in ("synthetic", "reference")
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
