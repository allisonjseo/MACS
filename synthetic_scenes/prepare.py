"""Crop base phone photos and pair each with a held-out Nutrition5k dish.

Writes a new scene directory (never overwrites) containing ``original_crops/``,
``source_items/``, and ``config.json`` with every pair marked
``pending_generation``. Edit prompts or pairings in the config if needed, then
run ``synthetic_scenes.generate``.

Without ``--plan``, every photo in ``--photos`` is used uncropped and dishes are
assigned by a seeded shuffle of the Nutrition5k manifest. A plan is a JSON list
of ``{"id", "photo", "crop_fraction_xyxy", "nutrition5k_id"}`` objects; omit
``crop_fraction_xyxy`` for the full frame or ``nutrition5k_id`` to draw the next
unused dish. Use crops to remove faces and non-food regions; drop photos without
a usable food scene from the plan.

Example::

    uv run --extra vision python -m synthetic_scenes.prepare \\
        --photos ~/food_pics \\
        --nutrition5k-manifest data/nutrition5k-test-full/manifest.json \\
        --output data/food-scenes-v2
"""

import argparse
import json
import random
import shutil
from pathlib import Path
from typing import Any

from synthetic_scenes.scenes import (
    CONFIG_NAME,
    PHOTO_SUFFIXES,
    PROMPT,
    crop_fraction,
    open_upright,
    save_config,
    sha256,
)


def default_plan(photos: Path) -> list[dict[str, Any]]:
    names = sorted(
        (p.name for p in photos.iterdir() if p.suffix.lower() in PHOTO_SUFFIXES),
        key=str.lower,
    )
    return [{"id": f"scene_{i:03d}", "photo": name} for i, name in enumerate(names, 1)]


def prepare(
    photos: Path,
    nutrition5k_manifest: Path,
    output: Path,
    plan: list[dict[str, Any]] | None = None,
    seed: int = 20261201,
    max_edge: int = 1600,
) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(f"{output} exists; choose a new output directory")
    plan = plan if plan is not None else default_plan(photos)
    ids = [item["id"] for item in plan]
    if len(set(ids)) != len(ids):
        raise ValueError("Plan scene IDs must be unique")
    manifest = json.loads(nutrition5k_manifest.read_text())
    dishes = {sample["id"]: sample for sample in manifest["samples"]}
    fixed = [item["nutrition5k_id"] for item in plan if item.get("nutrition5k_id")]
    if len(set(fixed)) != len(fixed) or not set(fixed) <= dishes.keys():
        raise ValueError("Plan dishes must be unique and present in the manifest")
    pool = sorted(dishes.keys() - set(fixed))
    random.Random(seed).shuffle(pool)
    if len(pool) < len(plan) - len(fixed):
        raise ValueError("Not enough unused Nutrition5k dishes for this plan")

    for folder in ("original_crops", "source_items", "synthetic"):
        (output / folder).mkdir(parents=True)
    pairs = []
    for item in plan:
        scene_id, photo = item["id"], photos / item["photo"]
        box = item.get("crop_fraction_xyxy", [0.0, 0.0, 1.0, 1.0])
        crop, pixels = crop_fraction(open_upright(photo), box, max_edge)
        crop_path = output / "original_crops" / f"{scene_id}.jpg"
        crop.save(crop_path, quality=94)

        dish_id = item.get("nutrition5k_id") or pool.pop()
        dish = dishes[dish_id]
        source_path = output / "source_items" / f"{dish_id}.png"
        shutil.copy2(nutrition5k_manifest.parent / dish["image"], source_path)
        if dish.get("image_sha256") and sha256(source_path) != dish["image_sha256"]:
            raise ValueError(f"{dish_id}: image hash does not match the manifest")
        pairs.append(
            {
                "id": scene_id,
                "original_file": photo.name,
                "original_crop_fraction_xyxy": box,
                "original_crop_xyxy": pixels,
                "crop_output_size": list(crop.size),
                "original_crop": f"original_crops/{scene_id}.jpg",
                "nutrition5k_id": dish_id,
                "source_item": f"source_items/{dish_id}.png",
                "nutrition5k_reference_calories_kcal": dish["target"]["calories_kcal"],
                "nutrition5k_target": dish["target"],
                "synthetic_output": f"synthetic/{scene_id}.png",
                "status": "pending_generation",
                "review_status": "pending",
                "prompt": item.get("prompt", PROMPT),
                "sha256": {
                    "original_crop": sha256(crop_path),
                    "source_item": sha256(source_path),
                },
            }
        )
    config = {
        "version": 1,
        "purpose": "synthetic phone-photo food scenes with Nutrition5k proxy labels",
        "nutrition5k_manifest": str(nutrition5k_manifest),
        "nutrition5k_manifest_sha256": sha256(nutrition5k_manifest),
        "nutrition5k_split": manifest.get("split"),
        "source_assignment_seed": seed,
        "max_crop_edge": max_edge,
        "labels_status": "Nutrition5k labels are proxies until each scene is reviewed",
        "pairs": pairs,
    }
    save_config(output / CONFIG_NAME, config)
    return config


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--nutrition5k-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan", type=Path, help="JSON list of scene plans")
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--max-edge", type=int, default=1600)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text()) if args.plan else None
    config = prepare(
        args.photos.expanduser(),
        args.nutrition5k_manifest,
        args.output,
        plan=plan,
        seed=args.seed,
        max_edge=args.max_edge,
    )
    print(f"Prepared {len(config['pairs'])} scenes in {args.output}")


if __name__ == "__main__":
    main()
