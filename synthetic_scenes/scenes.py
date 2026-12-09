"""Shared helpers for preparing, generating, and reviewing synthetic food scenes.

A scene directory holds ``config.json`` plus three image folders:

- ``original_crops/``: the base phone photo cropped to its food (faces removed)
- ``source_items/``: the Nutrition5k overhead photo whose food is transplanted
- ``synthetic/``: the generated scene (original setting, Nutrition5k food)

Each generated scene inherits its Nutrition5k dish's nutrition label. Those
labels are proxies until a reviewer confirms the food and portion transferred.
"""

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

CONFIG_NAME = "config.json"
PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp"}

# Final generic prompt used for food_scene_eval_v1 scenes 010-319. Input 1 is
# the original crop and Input 2 is the Nutrition5k reference photo.
PROMPT = (
    "Input 1 is the face-free original scene crop. Input 2 is the Nutrition5k "
    "food reference. Create one photorealistic image with exactly Input 1's "
    "framing and aspect ratio. FIRST remove ALL food originally visible "
    "anywhere in Input 1, including every original ingredient, sauce, "
    "dressing, topping, garnish, crumb, grease drip, and smear on every plate, "
    "container, paper, utensil, or nearby surface. Reconstruct the empty "
    "vessels and exposed surfaces naturally. THEN place ONLY the food visible "
    "in Input 2 in the most prominent food-bearing vessel in Input 1. If the "
    "base has multiple dishes, leave all other vessels empty. Match the "
    "Nutrition5k reference serving size, relative amount of every component, "
    "and number of pieces as closely as possible. No original base food or "
    "residue may remain. Do not duplicate, enlarge, omit, or invent reference "
    "food. Preserve Input 1's plates, containers, paper, table, nonfood "
    "objects, camera view, lighting, shadows, depth of field, and any existing "
    "hands or clothing. Do not copy the Nutrition5k plate, scanner, or "
    "backdrop. Do not add faces, people, dishes, or text; preserve any "
    "existing text unchanged. Leave natural empty space if the reference "
    "serving is smaller. The result is a candid photograph, not a collage."
)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_config(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def save_config(path: Path, config: dict[str, Any]) -> None:
    """Write atomically so an interrupted generation run keeps a valid config."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(config, indent=2) + "\n")
    os.replace(temporary, path)


def open_upright(path: Path) -> Image.Image:
    """Open a photo as upright RGB, decoding HEIC with pillow-heif or macOS sips."""
    if path.suffix.lower() in {".heic", ".heif"}:
        try:
            from pillow_heif import (  # ty: ignore[unresolved-import]
                register_heif_opener,
            )
        except ImportError:
            return _open_heic_with_sips(path)
        register_heif_opener()
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def _open_heic_with_sips(path: Path) -> Image.Image:
    if shutil.which("sips") is None:
        raise RuntimeError(
            f"{path.name}: HEIC needs pillow-heif (uv run --with pillow-heif ...) "
            "or macOS sips"
        )
    with tempfile.TemporaryDirectory() as folder:
        converted = Path(folder) / "photo.jpg"
        subprocess.run(
            ["sips", "-s", "format", "jpeg", str(path), "--out", str(converted)],
            check=True,
            capture_output=True,
        )
        with Image.open(converted) as image:
            return ImageOps.exif_transpose(image).convert("RGB")


def crop_fraction(
    image: Image.Image, box: list[float], max_edge: int
) -> tuple[Image.Image, list[int]]:
    """Crop by fractional ``[x0, y0, x1, y1]`` and shrink to ``max_edge``."""
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError(f"Crop fractions must satisfy 0 <= x0 < x1 <= 1: {box}")
    width, height = image.size
    pixels = [
        round(x0 * width),
        round(y0 * height),
        round(x1 * width),
        round(y1 * height),
    ]
    crop = image.crop((pixels[0], pixels[1], pixels[2], pixels[3]))
    crop.thumbnail((max_edge, max_edge))
    return crop, pixels


def choose_size(width: int, height: int, long_edge: int = 1536) -> str:
    """Pick a gpt-image-2 ``WIDTHxHEIGHT`` close to the crop's aspect ratio.

    Constraints: edges are multiples of 16, the long edge is at most 3840, the
    aspect ratio is at most 3:1, and the total is 655,360-8,294,400 pixels.
    """
    ratio = max(1 / 3, min(3.0, width / height))

    def fit(edge: int) -> tuple[int, int]:
        w, h = (edge, edge / ratio) if ratio >= 1 else (edge * ratio, edge)
        return max(16, round(w / 16) * 16), max(16, round(h / 16) * 16)

    edge = max(16, min(3840, round(long_edge / 16) * 16))
    w, h = fit(edge)
    while w * h < 655_360 and edge < 3840:
        edge += 16
        w, h = fit(edge)
    while w * h > 8_294_400:
        edge -= 16
        w, h = fit(edge)
    return f"{w}x{h}"


def scene_rows(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize pairs from a scene config or a published dataset manifest."""
    if "entries" in config:  # published food_scene_eval_v1/manifest.json
        return [
            {
                "id": entry["id"],
                "original_crop": entry["files"]["original_crop"],
                "synthetic": entry["files"]["synthetic_image"],
                "source_item": entry["files"]["nutrition5k_reference"],
                "nutrition5k_id": entry["nutrition5k_id"],
                "reference_kcal": entry.get("nutrition5k_reference_calories_kcal"),
                "review_status": entry.get("review_decision", "pending"),
                "flags": entry.get("quality_flags", []),
                "prompt": entry.get("generation_prompt", ""),
            }
            for entry in config["entries"]
        ]
    return [
        {
            "id": pair["id"],
            "original_crop": pair["original_crop"],
            "synthetic": pair["synthetic_output"],
            "source_item": pair["source_item"],
            "nutrition5k_id": pair["nutrition5k_id"],
            "reference_kcal": pair.get("nutrition5k_reference_calories_kcal"),
            "review_status": pair.get("review_status", "pending"),
            "flags": (
                ["canvas padding"] if pair.get("aspect_ratio_delta", 0) > 0.1 else []
            ),
            "prompt": pair.get("prompt", ""),
        }
        for pair in config["pairs"]
    ]
