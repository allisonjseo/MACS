"""Generate synthetic scenes with the OpenAI image-edit API.

For every pair still ``pending_generation``, sends the original crop (Input 1)
and Nutrition5k reference (Input 2) with the pair's prompt, saves the result to
``synthetic/<id>.png``, and records the hash, size, and settings in the config.
The config is saved after each scene, so an interrupted run can be resumed.

Requires ``OPENAI_API_KEY``. Example::

    uv run --extra vision --with openai python -m synthetic_scenes.generate \\
        --scenes data/food-scenes-v2 --limit 3

food_scene_eval_v1 was generated interactively with Codex's built-in image
tool, not with this script. Regenerated scenes will differ and need fresh review.
"""

import argparse
import base64
import io
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PIL import Image

from synthetic_scenes.scenes import (
    CONFIG_NAME,
    choose_size,
    load_config,
    save_config,
    sha256,
)


def generate(
    scenes: Path,
    client: Any,
    model: str = "gpt-image-2",
    quality: str = "high",
    ids: set[str] | None = None,
    limit: int | None = None,
    force: bool = False,
    dry_run: bool = False,
) -> list[str]:
    config_path = scenes / CONFIG_NAME
    config = load_config(config_path)
    todo = [
        pair
        for pair in config["pairs"]
        if (ids is None or pair["id"] in ids)
        and (force or pair["status"] == "pending_generation")
    ]
    if limit is not None:
        todo = todo[:limit]
    done = []
    for pair in todo:
        crop_path = scenes / pair["original_crop"]
        source_path = scenes / pair["source_item"]
        for path, key in ((crop_path, "original_crop"), (source_path, "source_item")):
            if sha256(path) != pair["sha256"][key]:
                raise ValueError(f"{pair['id']}: {key} changed since preparation")
        width, height = pair["crop_output_size"]
        size = choose_size(width, height) if model == "gpt-image-2" else "auto"
        if dry_run:
            print(f"{pair['id']}: would request {model} {size} ({quality})")
            continue
        with crop_path.open("rb") as crop, source_path.open("rb") as source:
            response = client.images.edit(
                model=model,
                image=[crop, source],
                prompt=pair["prompt"],
                size=size,
                quality=quality,
                n=1,
            )
        output = scenes / pair["synthetic_output"]
        output.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(
            io.BytesIO(base64.b64decode(response.data[0].b64_json))
        ) as image:
            image.save(output)
            out_width, out_height = image.size
        pair.update(
            {
                "status": "generated_pending_review",
                "review_status": "pending",
                "output_size": [out_width, out_height],
                "aspect_ratio_delta": round(
                    abs(out_width / out_height - width / height) / (width / height), 4
                ),
                "generation": {
                    "backend": "openai_images_edit",
                    "model": model,
                    "quality": quality,
                    "size": size,
                    "created_utc": datetime.now(UTC).isoformat(),
                },
            }
        )
        pair["sha256"]["synthetic_output"] = sha256(output)
        save_config(config_path, config)
        done.append(pair["id"])
        print(f"{pair['id']}: saved {output.relative_to(scenes)}")
    return done


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--scenes", type=Path, required=True, help="scene directory")
    parser.add_argument("--model", default="gpt-image-2")
    parser.add_argument(
        "--quality", default="high", choices=["low", "medium", "high", "auto"]
    )
    parser.add_argument("--ids", nargs="+", help="only these scene IDs")
    parser.add_argument("--limit", type=int, help="generate at most N scenes")
    parser.add_argument(
        "--force", action="store_true", help="regenerate finished scenes"
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    client = None
    if not args.dry_run:
        from openai import OpenAI  # ty: ignore[unresolved-import]

        client = OpenAI()
    done = generate(
        args.scenes,
        client,
        model=args.model,
        quality=args.quality,
        ids=set(args.ids) if args.ids else None,
        limit=args.limit,
        force=args.force,
        dry_run=args.dry_run,
    )
    if not args.dry_run:
        print(
            f"Generated {len(done)} scenes; review them with synthetic_scenes.gallery"
        )


if __name__ == "__main__":
    main()
