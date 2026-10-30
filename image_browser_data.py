"""Read-only dataset adapters and separate, fingerprint-bound human review notes.

Only source images, manifests, labels and data-quality audits are loaded. Model
predictions and model errors never enter the review queue or automatic flags.
"""

import csv
import hashlib
import json
import math
import re
import threading
import tomllib
from collections import Counter, defaultdict
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
FIELDS = ("calories_kcal", "protein_g", "carbs_g", "fat_g")
STATUSES = {"unreviewed", "reviewed", "flagged", "excluded"}


def read_json(path):
    return json.loads(Path(path).read_text())


def number(value):
    if value is None or value in ("", "NA", "N/A"):
        return None
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Non-finite source label")
    return result


def flag(item, code, message, severity="review"):
    item["flags"].append({"code": code, "message": message, "severity": severity})


def nutrition_labels(source):
    result = {}
    for path in sorted((source / "metadata").glob("dish_metadata_cafe*.csv")):
        with path.open(newline="") as stream:
            for row in csv.reader(stream):
                if not row or not row[0].startswith("dish_"):
                    continue
                result[row[0]] = {
                    "mass_g": number(row[2]),
                    "target": dict(
                        zip(
                            FIELDS,
                            map(number, (row[1], row[5], row[4], row[3])),
                            strict=True,
                        )
                    ),
                    "ingredients": [
                        {
                            "id": row[i],
                            "name": row[i + 1],
                            "grams": number(row[i + 2]),
                            "calories_kcal": number(row[i + 3]),
                            "fat_g": number(row[i + 4]),
                            "carbs_g": number(row[i + 5]),
                            "protein_g": number(row[i + 6]),
                        }
                        for i in range(6, len(row) - 6, 7)
                        if row[i].startswith("ingr_")
                    ],
                }
    return result


def _csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def native_labels(spec):
    kind = spec.get("kind", "manifest")
    source = Path(spec.get("source_dir", ROOT))
    if kind == "nutrition5k":
        return nutrition_labels(source)
    if not spec.get("native_labels"):
        return {}
    rows = _csv(Path(spec["native_labels"]))
    result = {}
    if kind == "snapme":
        groups = defaultdict(list)
        for row in rows:
            if row["filename"].strip().endswith(".jpeg"):
                groups[row["filename"].strip()].append(row)
        for name, parts in groups.items():
            ingredients = [
                {
                    "id": r["FoodCode"],
                    "name": r["Food_Description"],
                    "grams": number(r["FoodAmt"]),
                    "calories_kcal": number(r["KCAL"]),
                    "protein_g": number(r["PROT"]),
                    "carbs_g": number(r["CARB"]),
                    "fat_g": number(r["TFAT"]),
                    "packaged_food": r["packaged_food"],
                    "used_in_target": r["packaged_food"] == "0",
                }
                for r in parts
            ]
            result[Path(name).stem] = {
                "ingredients": ingredients,
                "mass_g": math.fsum(r["grams"] for r in ingredients)
                if all(r["grams"] is not None for r in ingredients)
                else None,
                "target": {
                    field: math.fsum(r[field] for r in ingredients) for field in FIELDS
                },
                "subject_id": parts[0]["subject_id"],
                "source_note": "Each row is a linked ASA24 food record; amounts represent reported intake. The evaluation import used packaged_food=0 records only; all linked records are shown here for auditing.",
            }
    elif kind == "simplefood45":
        for row in rows:
            result[Path(row["image"]).stem] = {
                "mass_g": number(row["weight"]),
                "volume_ml": number(row["volume"]),
                "target": {"calories_kcal": number(row["energy"])},
                "ingredients": [
                    {
                        "name": row["label"],
                        "grams": number(row["weight"]),
                        "calories_kcal": number(row["energy"]),
                    }
                ],
            }
    elif kind == "nutritionverse":
        for row in rows:
            result[f"dish_{row['dish_id']}"] = {
                "mass_g": number(row["total_food_weight"]),
                "target": {
                    field: number(row[source])
                    for field, source in zip(
                        FIELDS,
                        (
                            "total_calories",
                            "total_protein",
                            "total_carbohydrates",
                            "total_fats",
                        ),
                        strict=True,
                    )
                },
                "ingredients": [
                    {
                        "name": row[f"food_item_type_{i}"],
                        "grams": number(row[f"food_weight_g_{i}"]),
                        "calories_kcal": number(row.get(f"calories(kCal)_{i}")),
                        "protein_g": number(row.get(f"protein(g)_{i}")),
                        "carbs_g": number(row.get(f"carbohydrates(g)_{i}")),
                        "fat_g": number(row.get(f"fat(g)_{i}")),
                    }
                    for i in range(1, 8)
                    if row.get(f"food_item_type_{i}")
                ],
            }
    return result


@lru_cache(maxsize=20000)
def _image_digest(path, mtime_ns, size):
    with Path(path).open("rb") as stream:
        header = stream.read(32)
        stream.seek(0)
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        media = "image/png"
    elif header.startswith(b"\xff\xd8\xff"):
        media = "image/jpeg"
    elif header.startswith((b"GIF87a", b"GIF89a")):
        media = "image/gif"
    elif header.startswith(b"RIFF") and header[8:12] == b"WEBP":
        media = "image/webp"
    else:
        media = None
    return digest, media


def inspect_image(item, path):
    item["has_image"] = path.is_file()
    item["image_path"] = str(path)
    if not item["has_image"]:
        flag(item, "missing-image", "Indexed image is missing locally.", "issue")
        return
    stat = path.stat()
    actual, media = _image_digest(str(path), stat.st_mtime_ns, stat.st_size)
    expected = item.get("image_sha256")
    item["actual_sha256"] = actual
    item["checksum"] = (
        "verified"
        if expected == actual
        else "unrecorded"
        if not expected
        else "mismatch"
    )
    item["media_type"] = media
    if expected and expected != actual:
        flag(
            item,
            "checksum-mismatch",
            "Image bytes do not match the evaluation manifest.",
            "issue",
        )
    if media is None:
        flag(
            item,
            "unsupported-image",
            "File signature is not a browser-supported image.",
            "issue",
        )
    declared = item.pop("declared_media_type", None)
    if declared and media and declared != media:
        flag(
            item,
            "media-mismatch",
            "Declared image format differs from its file signature.",
            "issue",
        )


def _samples(raw, root, membership, reason):
    result = []
    for sample in raw["samples"]:
        result.append(
            {
                "id": sample["id"],
                "group_id": sample.get("group_id"),
                "target": {field: sample["target"].get(field) for field in FIELDS},
                "image_sha256": sample["image_sha256"],
                "declared_media_type": sample.get("media_type"),
                "membership": membership,
                "exclusion_reason": reason,
                "ingredients": [],
                "flags": [],
                "_path": (root / sample["image"]).resolve(),
            }
        )
    return result


def load_review_dataset(spec):
    manifest_path = Path(spec["manifest"])
    raw_bytes = manifest_path.read_bytes()
    raw = json.loads(raw_bytes)
    items = _samples(raw, manifest_path.parent, "included", "")
    included = {item["id"]: item for item in items}
    if len(items) != len(included) or raw["n"] != len(items):
        raise ValueError("Manifest count or sample IDs are inconsistent")
    parent_path = spec.get("parent_manifest")
    notices = []
    if parent_path and Path(parent_path).exists():
        parent = read_json(parent_path)
        reason = (
            "Exact ingredient-set match with official training."
            if spec.get("kind") == "nutrition5k"
            else "Alternate view; not selected in the current evaluation."
        )
        for item in _samples(parent, Path(parent_path).parent, "excluded", reason):
            if item["id"] not in included:
                items.append(item)
            elif (
                item["target"] != included[item["id"]]["target"]
                or item["image_sha256"] != included[item["id"]]["image_sha256"]
            ):
                flag(
                    included[item["id"]],
                    "parent-mismatch",
                    "Target or checksum differs from the parent population.",
                    "issue",
                )
            elif (
                not included[item["id"]]["_path"].is_file() and item["_path"].is_file()
            ):
                # A copied manifest may retain paths from the remote checkout.
                # Only a matching ID, target AND expected checksum permits this
                # read-only resolution through the supplied parent manifest.
                included[item["id"]]["_path"] = item["_path"]
                included[item["id"]]["path_resolution"] = (
                    "Matching parent manifest (same ID, targets and expected image checksum)."
                )
                if (
                    "Images resolved through the matching parent manifest."
                    not in notices
                ):
                    notices.append(
                        "Images resolved through the matching parent manifest."
                    )
        if not included.keys() <= {s["id"] for s in parent["samples"]}:
            notices.append("Some selected samples are absent from the parent manifest.")
    elif parent_path:
        notices.append(
            "Parent population is unavailable; excluded/alternate images cannot be inspected."
        )
    provenance = read_json(spec["provenance"]) if spec.get("provenance") else {}
    kind = spec.get("kind", "manifest")
    if kind == "simplefood45":
        for image in provenance.get("unlabeled_images", []):
            items.append(
                {
                    "id": Path(image).stem,
                    "group_id": None,
                    "target": {field: None for field in FIELDS},
                    "image_sha256": None,
                    "membership": "excluded",
                    "exclusion_reason": "No nutrition row in the source archive.",
                    "ingredients": [],
                    "flags": [],
                    "_path": (Path(spec["source_dir"]) / image).resolve(),
                }
            )
    if len({item["id"] for item in items}) != len(items):
        raise ValueError("Duplicate IDs in review population")
    native = native_labels(spec)
    if kind == "snapme":
        for image in provenance.get("before_photos_without_nonpackaged_labels", []):
            sample_id = Path(image).stem
            if sample_id in included or sample_id not in native:
                continue
            source = native[sample_id]
            items.append(
                {
                    "id": sample_id,
                    "group_id": source.get("subject_id"),
                    "target": {field: source["target"].get(field) for field in FIELDS},
                    "image_sha256": None,
                    "membership": "excluded",
                    "exclusion_reason": "Indexed before photo has packaged_food=1 source records; excluded by the non-packaged protocol.",
                    "ingredients": [],
                    "flags": [],
                    "_path": (Path(spec["source_dir"]) / "images" / image).resolve(),
                }
            )
    report = read_json(spec["filter_report"]) if spec.get("filter_report") else {}
    removed = {r["id"]: r for r in report.get("removed", [])}
    audit = read_json(spec["audit"]) if spec.get("audit") else {}
    conflicts = {f"dish_{row['dish_id']}": row for row in audit.get("no_overlap", [])}
    train_recipes = defaultdict(list)
    if kind == "nutrition5k":
        split_file = Path(spec["source_dir"]) / "dish_ids/splits/rgb_train_ids.txt"
        for dish in split_file.read_text().split():
            if dish in native:
                train_recipes[
                    frozenset(i["id"] for i in native[dish]["ingredients"])
                ].append(dish)
    groups = Counter(item["group_id"] for item in items if item.get("group_id"))
    digests = defaultdict(list)
    for item in items:
        key = item.get("group_id") if kind == "nutritionverse" else item["id"]
        source = native.get(key, {})
        item.update({k: v for k, v in source.items() if k != "target"})
        item["source_target"] = source.get("target", {})
        item["group_size"] = groups.get(item.get("group_id"), 1)
        inspect_image(item, item.pop("_path"))
        if item.get("actual_sha256"):
            digests[item["actual_sha256"]].append(item["id"])
        values = item["target"]
        if not any(v is not None for v in values.values()):
            flag(
                item,
                "no-labels",
                "No observed nutrition target; this image cannot enter evaluation.",
                "issue",
            )
        for field, value in values.items():
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                flag(item, "invalid-label", f"Invalid {field} value.", "issue")
            original = source.get("target", {}).get(field)
            if (
                value is not None
                and original is not None
                and not math.isclose(value, original, rel_tol=1e-8, abs_tol=1e-6)
            ):
                flag(
                    item,
                    "source-label-mismatch",
                    f"{field}: evaluation target {value:g}, native source total {original:g}. Inspect aggregation and excluded records.",
                    "issue",
                )
        if (
            isinstance(values.get("calories_kcal"), (int, float))
            and values["calories_kcal"] > 2000
        ):
            flag(
                item,
                "high-calories",
                "More than 2,000 kcal: inspect the pictured portion and source units.",
            )
        if any((part.get("grams") or 0) > 500 for part in item["ingredients"]):
            flag(
                item,
                "large-ingredient",
                "An ingredient exceeds 500 g: verify that its weight describes the pictured portion.",
            )
        if key in conflicts:
            c = conflicts[key]
            flag(
                item,
                "ingredient-conflict",
                f"Source ingredient names ({', '.join(c['expected'])}) have no overlap with image annotations ({', '.join(c['observed'])}).",
            )
        conversion = (
            provenance.get("format_normalization", {}).get("files", {}).get(item["id"])
        )
        if conversion:
            item["conversion"] = conversion
            flag(
                item,
                "format-converted",
                "Original HEIC decoded to PNG with macOS ImageIO; original retained.",
                "info",
            )
        if item["id"] in removed:
            item["matching_train_ids"] = removed[item["id"]]["matching_train_ids"]
        if kind == "nutrition5k":
            signature = frozenset(p["id"] for p in item["ingredients"])
            matches = sorted(train_recipes.get(signature, [])) if signature else []
            item["matching_train_ids"] = matches
            if matches:
                flag(
                    item,
                    "exact-training-recipe",
                    f"Exact ingredient-ID set occurs in {len(matches)} official training dishes.",
                    "info" if item["membership"] == "excluded" else "review",
                )
            if (
                raw["split"] == "rgb_test_exact_recipe_disjoint"
                and item["membership"] == "included"
                and matches
            ):
                flag(
                    item,
                    "filter-violation",
                    "Included dish violates the declared exact-recipe-disjoint rule.",
                    "issue",
                )
    for item in items:
        duplicate_ids = digests.get(item.get("actual_sha256"), [])
        if len(duplicate_ids) > 1:
            item["duplicate_ids"] = [s for s in duplicate_ids if s != item["id"]]
            flag(
                item,
                "duplicate-image",
                f"Identical image bytes occur under {len(duplicate_ids)} sample IDs.",
            )
    summary = {
        "id": spec["id"],
        "name": spec["name"],
        "available": True,
        "dataset": raw["dataset"],
        "split": raw["split"],
        "source": raw["source"],
        "license": raw["license"],
        "manifest_path": str(manifest_path),
        "manifest_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "label_scope": spec.get("label_scope", "Labels as provided in the manifest."),
        "included": len(included),
        "excluded": len(items) - len(included),
        "total": len(items),
        "images_available": sum(i["has_image"] for i in items),
        "attention": sum(
            any(f["severity"] != "info" for f in i["flags"]) for i in items
        ),
        "included_issues": sum(
            any(f["severity"] == "issue" for f in i["flags"])
            for i in items
            if i["membership"] == "included"
        ),
        "flag_counts": dict(Counter(f["code"] for i in items for f in i["flags"])),
        "notices": notices,
        "filter_rule": report.get("rule"),
        "provenance": provenance,
    }
    return {"summary": summary, "items": items}


def load_library(config_path):
    config = tomllib.loads(Path(config_path).read_text())
    datasets = {}
    path_fields = (
        "manifest",
        "parent_manifest",
        "source_dir",
        "native_labels",
        "provenance",
        "audit",
        "filter_report",
    )
    for source_spec in config["datasets"]:
        spec = dict(source_spec)
        key = spec["id"]
        if not re.fullmatch(r"[a-z0-9-]+", key) or key in datasets:
            raise ValueError("Dataset IDs must be unique lowercase slugs")
        for name in path_fields:
            if spec.get(name):
                spec[name] = (ROOT / spec[name]).resolve()
        try:
            datasets[key] = load_review_dataset(spec)
        except (OSError, ValueError, KeyError, TypeError) as error:
            datasets[key] = {
                "summary": {
                    "id": key,
                    "name": spec["name"],
                    "available": False,
                    "error": str(error),
                },
                "items": [],
            }
    return datasets, (
        ROOT / config.get("review_file", "runs/dataset-review/reviews.json")
    ).resolve()


class ReviewStore:
    """Human decisions never edit labels, images, manifests or exclusions."""

    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.RLock()
        self.data: dict[str, Any] = (
            read_json(self.path)
            if self.path.exists()
            else {"version": 1, "reviews": {}}
        )
        if self.data.get("version") != 1 or not isinstance(
            self.data.get("reviews"), dict
        ):
            raise ValueError("Invalid review file")

    def get(self, dataset):
        key = dataset["summary"]["id"] + ":" + dataset["summary"]["manifest_sha256"]
        items = {item["id"]: item for item in dataset["items"]}
        with self.lock:
            return {
                sample_id: value
                for sample_id, value in self.data["reviews"].get(key, {}).items()
                if sample_id in items
                and value.get("target") == items[sample_id]["target"]
                and value.get("image_sha256") == items[sample_id].get("actual_sha256")
            }

    def save(self, dataset, body):
        summary = dataset["summary"]
        if body.get("manifest_sha256") != summary["manifest_sha256"]:
            raise ValueError(
                "Manifest fingerprint changed; reload this dataset before reviewing"
            )
        current = hashlib.sha256(
            Path(summary["manifest_path"]).read_bytes()
        ).hexdigest()
        if current != summary["manifest_sha256"]:
            raise ValueError(
                "Source manifest changed; restart the viewer before reviewing"
            )
        item = next((i for i in dataset["items"] if i["id"] == body.get("id")), None)
        if item is None:
            raise ValueError("Unknown sample ID")
        if item["has_image"]:
            with Path(item["image_path"]).open("rb") as stream:
                current_image = hashlib.file_digest(stream, "sha256").hexdigest()
            if current_image != item.get("actual_sha256"):
                raise ValueError("Image changed; restart the viewer before reviewing")
        status, note = body.get("status"), body.get("note", "")
        if status not in STATUSES or not isinstance(note, str) or len(note) > 4000:
            raise ValueError("Invalid review status or note")
        if status == "excluded" and not note.strip():
            raise ValueError("An exclusion proposal needs a reason")
        value = {
            "status": status,
            "note": note,
            "updated_at": datetime.now(UTC).isoformat(),
            "image_sha256": item.get("actual_sha256"),
            "expected_image_sha256": item.get("image_sha256"),
            "target": item["target"],
        }
        key = summary["id"] + ":" + summary["manifest_sha256"]
        with self.lock:
            updated = json.loads(json.dumps(self.data))
            updated["reviews"].setdefault(key, {})[item["id"]] = value
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_suffix(".tmp")
            temporary.write_text(json.dumps(updated, indent=2, allow_nan=False) + "\n")
            temporary.replace(self.path)
            self.data = updated
        return value
