"""Create a fixed, near-duplicate-grouped synthetic train/val/test split."""

import argparse
import hashlib
import io
import json
import math
import random
import re
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import dctn


def phash(data: bytes) -> int:
    image = Image.open(io.BytesIO(data)).convert("L").resize((32, 32))
    values = dctn(np.asarray(image, dtype=float), norm="ortho")[:8, :8]
    bits = (values > np.median(values[1:])).ravel()
    return sum(int(value) << index for index, value in enumerate(bits))


def image_number(name: str) -> int | None:
    match = re.fullmatch(r"IMG_(\d+)\.[^.]+", name, flags=re.IGNORECASE)
    return int(match.group(1)) if match else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    with zipfile.ZipFile(args.archive) as archive:
        published = json.loads(archive.read("food_scene_eval_v1/manifest.json"))
        entries = published["entries"]
        hashes = [
            phash(archive.read("food_scene_eval_v1/" + item["files"]["original_crop"]))
            for item in entries
        ]
    assert [item["id"] for item in entries] == [s["id"] for s in manifest["samples"]]
    parents = list(range(len(entries)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for first in range(len(entries)):
        for second in range(first + 1, len(entries)):
            distance = (hashes[first] ^ hashes[second]).bit_count()
            a = image_number(entries[first]["source_photo_filename"])
            b = image_number(entries[second]["source_photo_filename"])
            nearby_filenames = a is not None and b is not None and abs(a - b) <= 3
            if distance <= 8 or (nearby_filenames and distance <= 16):
                parents[find(first)] = find(second)
    groups = {}
    for index, entry in enumerate(entries):
        groups.setdefault(find(index), []).append(entry["id"])
    by_id = {sample["id"]: sample for sample in manifest["samples"]}
    entry_by_id = {entry["id"]: entry for entry in entries}
    calories = [sample["target"]["calories_kcal"] for sample in manifest["samples"]]
    low, high = np.quantile(calories, [1 / 3, 2 / 3])
    strata = {}
    for group in sorted(groups.values(), key=lambda scenes: scenes[0]):
        flagged = any(entry_by_id[scene]["quality_flags"] for scene in group)
        group_calories = float(
            np.median([by_id[scene]["target"]["calories_kcal"] for scene in group])
        )
        bin_index = int(group_calories > low) + int(group_calories > high)
        strata.setdefault((flagged, bin_index), []).append(group)
    rng = random.Random(42)
    split = {"train": [], "validation": [], "test": []}
    for key in sorted(strata):
        ordered = strata[key]
        rng.shuffle(ordered)
        size = sum(len(group) for group in ordered)
        test_target = math.ceil(size * 0.2)
        val_target = math.ceil(size * 0.1)
        stratum_counts = {"test": 0, "validation": 0}
        for group in ordered:
            if stratum_counts["test"] < test_target:
                bucket = "test"
            elif stratum_counts["validation"] < val_target:
                bucket = "validation"
            else:
                bucket = "train"
            split[bucket].extend(group)
            if bucket in stratum_counts:
                stratum_counts[bucket] += len(group)
    for ids in split.values():
        ids.sort()
    assert len(set().union(*[set(ids) for ids in split.values()])) == 319
    assert not (set(split["train"]) & set(split["validation"]))
    assert not (set(split["train"]) & set(split["test"]))
    assert not (set(split["validation"]) & set(split["test"]))
    id_to_group = {
        scene: index
        for index, group in enumerate(sorted(groups.values()))
        for scene in group
    }
    out = {
        "seed": 42,
        "fractions_requested": {"train": 0.7, "validation": 0.1, "test": 0.2},
        "counts": {key: len(ids) for key, ids in split.items()},
        "grouping": "Original-crop 64-bit pHash Hamming <=8, or IMG filename difference <=3 and pHash Hamming <=16; transitive closure",
        "stratification": "Any framing flag in group x Nutrition5k calorie tertile; seed-42 shuffle within six strata",
        "group_count": len(groups),
        "group_sizes": dict(Counter(len(group) for group in groups.values())),
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "archive_sha256": manifest["preparation"]["archive_sha256"],
        "id_to_group": id_to_group,
        **split,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    print(
        json.dumps(
            {key: out[key] for key in ("counts", "group_count", "group_sizes")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
