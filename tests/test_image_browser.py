"""Review datasets without changing benchmark membership, labels or image bytes."""

import csv
import hashlib
import json
import struct
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

import pytest

from image_browser import make_handler
from image_browser_data import ReviewStore, load_library, load_review_dataset


def png(value=80):
    def chunk(kind, data):
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data))
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(b"\0" + bytes([value] * 3)))
        + chunk(b"IEND", b"")
    )


def sample(root, id="a", target=None, group=None, value=80):
    image = root / (id.replace("/", "_") + ".png")
    image.parent.mkdir(parents=True, exist_ok=True)
    image.write_bytes(png(value))
    return {
        "id": id,
        "image": str(image),
        "image_sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
        "target": target or {"calories_kcal": 100.0},
        "group_id": group,
    }


def manifest(root, samples, name="manifest.json", split="test"):
    p = root / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(
            {
                "dataset": "Example",
                "source": "https://example.org/data",
                "license": "test",
                "split": split,
                "seed": 42,
                "n": len(samples),
                "samples": samples,
            }
        )
    )
    return p


def spec(path, **overrides):
    return {"id": "example", "name": "Example", "manifest": path, **overrides}


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


def test_partial_targets_are_unobserved_not_issues(tmp_path):
    path = manifest(tmp_path, [sample(tmp_path)])
    before = path.read_bytes()
    data = load_review_dataset(spec(path))
    assert data["summary"]["included"] == 1
    assert data["summary"]["included_issues"] == 0
    item = data["items"][0]
    assert item["target"]["protein_g"] is None
    assert item["checksum"] == "verified"
    assert item["media_type"] == "image/png"
    assert item["flags"] == []
    assert path.read_bytes() == before


def test_parent_populations_keep_exclusions_and_resolve_matching_remote_paths(tmp_path):
    a, b = sample(tmp_path, "a"), sample(tmp_path, "b", value=120)
    parent = manifest(tmp_path, [a, b], name="parent.json")
    copied = {**a, "image": "/missing-remote-checkout/a.png"}
    main = manifest(tmp_path, [copied])
    data = load_review_dataset(spec(main, parent_manifest=parent))
    assert data["summary"]["included"] == 1
    assert data["summary"]["excluded"] == 1
    assert data["summary"]["images_available"] == 2
    assert data["items"][0]["image_path"] == a["image"]
    assert data["items"][0]["checksum"] == "verified"
    assert data["items"][1]["membership"] == "excluded"
    assert json.loads(main.read_text())["samples"][0]["image"] == copied["image"]


def test_parent_with_different_target_cannot_substitute_an_image(tmp_path):
    a = sample(tmp_path)
    parent = manifest(tmp_path, [a], name="parent.json")
    main = manifest(
        tmp_path, [{**a, "image": "/missing/a.png", "target": {"calories_kcal": 999}}]
    )
    data = load_review_dataset(spec(main, parent_manifest=parent))
    codes = {f["code"] for f in data["items"][0]["flags"]}
    assert {"parent-mismatch", "missing-image"} <= codes
    assert not data["items"][0]["has_image"]


def test_checksums_actual_media_and_duplicates_are_audited(tmp_path):
    a, b = sample(tmp_path, "a"), sample(tmp_path, "b")
    a["media_type"] = "image/jpeg"
    a["image_sha256"] = "0" * 64
    data = load_review_dataset(spec(manifest(tmp_path, [a, b])))
    codes = {f["code"] for f in data["items"][0]["flags"]}
    assert {"checksum-mismatch", "media-mismatch", "duplicate-image"} <= codes
    assert data["items"][0]["media_type"] == "image/png"
    assert data["items"][0]["duplicate_ids"] == ["b"]
    assert data["summary"]["included_issues"] == 1


def test_unavailable_dataset_is_visible_and_does_not_break_other_datasets(tmp_path):
    path = manifest(tmp_path, [sample(tmp_path)])
    config = tmp_path / "catalog.toml"
    config.write_text(
        f'[[datasets]]\nid="missing"\nname="Missing"\nmanifest={json.dumps(str(tmp_path / "absent.json"))}\n[[datasets]]\nid="available"\nname="Available"\nmanifest={json.dumps(str(path))}\n'
    )
    library, _ = load_library(config)
    assert not library["missing"]["summary"]["available"]
    assert "error" in library["missing"]["summary"]
    assert library["available"]["summary"]["available"]


def test_simplefood_unlabeled_images_remain_excluded(tmp_path):
    a = sample(tmp_path, "a")
    b = sample(tmp_path, "b", value=120)
    labels = write_csv(
        tmp_path / "labels.csv",
        [
            {
                "image": "a.png",
                "label": "bagel",
                "weight": 50,
                "volume": 75,
                "energy": 100,
            }
        ],
    )
    provenance = tmp_path / "provenance.json"
    provenance.write_text(json.dumps({"unlabeled_images": ["b.png"]}))
    data = load_review_dataset(
        spec(
            manifest(tmp_path, [a]),
            kind="simplefood45",
            source_dir=tmp_path,
            native_labels=labels,
            provenance=provenance,
        )
    )
    assert data["summary"]["included"] == 1
    assert data["summary"]["excluded"] == 1
    excluded = next(i for i in data["items"] if i["id"] == b["id"])
    assert excluded["target"]["calories_kcal"] is None
    assert excluded["has_image"]
    assert excluded["membership"] == "excluded"
    assert any(f["code"] == "no-labels" for f in excluded["flags"])
    assert data["summary"]["included_issues"] == 0


def test_snapme_mixed_packaging_rows_show_aggregation_discrepancy(tmp_path):
    a = sample(
        tmp_path,
        target={"calories_kcal": 100.0, "protein_g": 1.0, "carbs_g": 2.0, "fat_g": 3.0},
    )
    labels = write_csv(
        tmp_path / "source.csv",
        [
            {
                "filename": "a.jpeg",
                "FoodCode": "1",
                "Food_Description": "Meal",
                "FoodAmt": 50,
                "KCAL": 100,
                "PROT": 1,
                "CARB": 2,
                "TFAT": 3,
                "subject_id": "person",
                "packaged_food": "0",
            },
            {
                "filename": "a.jpeg",
                "FoodCode": "2",
                "Food_Description": "Packaged side",
                "FoodAmt": 30,
                "KCAL": 250,
                "PROT": 4,
                "CARB": 5,
                "TFAT": 6,
                "subject_id": "person",
                "packaged_food": "1",
            },
        ],
    )
    data = load_review_dataset(
        spec(manifest(tmp_path, [a]), kind="snapme", native_labels=labels)
    )
    item = data["items"][0]
    assert item["target"]["calories_kcal"] == 100
    assert item["source_target"]["calories_kcal"] == 350
    assert item["ingredients"][1]["used_in_target"] is False
    assert sum(f["code"] == "source-label-mismatch" for f in item["flags"]) == 4
    assert data["summary"]["included_issues"] == 1


def test_exact_recipe_disjoint_violation_is_not_called_clean(tmp_path):
    (tmp_path / "metadata").mkdir()
    (tmp_path / "metadata/dish_metadata_cafe1.csv").write_text(
        "dish_train,100,50,1,2,3,ingr_1,rice,50,100,1,2,3\ndish_test,100,50,1,2,3,ingr_1,rice,50,100,1,2,3\n"
    )
    (tmp_path / "dish_ids/splits").mkdir(parents=True)
    (tmp_path / "dish_ids/splits/rgb_train_ids.txt").write_text("dish_train\n")
    a = sample(tmp_path, "dish_test")
    data = load_review_dataset(
        spec(
            manifest(tmp_path, [a], split="rgb_test_exact_recipe_disjoint"),
            kind="nutrition5k",
            source_dir=tmp_path,
        )
    )
    assert data["summary"]["included_issues"] == 1
    assert any(f["code"] == "filter-violation" for f in data["items"][0]["flags"])
    assert data["items"][0]["matching_train_ids"] == ["dish_train"]


def test_review_persistence_is_separate_and_bound_to_manifest(tmp_path):
    source = manifest(tmp_path, [sample(tmp_path)])
    data = load_review_dataset(spec(source))
    original = source.read_bytes()
    store = ReviewStore(tmp_path / "notes/reviews.json")
    body = {
        "id": "a",
        "manifest_sha256": data["summary"]["manifest_sha256"],
        "status": "excluded",
        "note": "Portion label needs confirmation",
        "target": {"calories_kcal": 999},
    }
    store.save(data, body)
    saved = ReviewStore(store.path).get(data)["a"]
    assert saved["status"] == "excluded"
    assert saved["target"]["calories_kcal"] == 100
    assert source.read_bytes() == original
    assert data["items"][0]["membership"] == "included"
    source.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="Source manifest changed"):
        store.save(data, body)
    changed = load_review_dataset(spec(source))
    assert store.get(changed) == {}


@pytest.mark.parametrize(
    "override",
    [
        {"status": "excluded", "note": ""},
        {"status": "unknown"},
        {"manifest_sha256": "bad"},
        {"id": "unknown"},
        {"note": "x" * 4001},
    ],
)
def test_invalid_review_cannot_create_a_notes_file(tmp_path, override):
    data = load_review_dataset(spec(manifest(tmp_path, [sample(tmp_path)])))
    store = ReviewStore(tmp_path / "reviews.json")
    body = {
        "id": "a",
        "manifest_sha256": data["summary"]["manifest_sha256"],
        "status": "reviewed",
        "note": "ok",
        **override,
    }
    with pytest.raises(ValueError):
        store.save(data, body)
    assert not store.path.exists()


def test_concurrent_reviews_do_not_lose_samples(tmp_path):
    data = load_review_dataset(
        spec(manifest(tmp_path, [sample(tmp_path, "a"), sample(tmp_path, "b")]))
    )
    store = ReviewStore(tmp_path / "reviews.json")

    def save(id):
        store.save(
            data,
            {
                "id": id,
                "manifest_sha256": data["summary"]["manifest_sha256"],
                "status": "flagged",
                "note": id,
            },
        )

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(save, ["a", "b"]))
    assert set(ReviewStore(store.path).get(data)) == {"a", "b"}


@pytest.fixture
def browser_server(tmp_path):
    a = sample(tmp_path, "image/with-slash")
    data = load_review_dataset(spec(manifest(tmp_path, [a])))
    store = ReviewStore(tmp_path / "reviews.json")
    handler = make_handler(
        {"items": [], "counts": {}, "id_overlap": []}, {}, {"example": data}, store
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", data, store
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_http_routes_serve_only_indexed_images_and_actual_mime(browser_server):
    base, data, _ = browser_server
    with urlopen(base + "/api/datasets") as r:
        assert json.load(r)[0]["included"] == 1
    image_path = "/image/example/" + quote(data["items"][0]["id"], safe="")
    with urlopen(base + image_path) as r:
        assert r.headers.get_content_type() == "image/png"
        assert r.read() == png()
        etag = r.headers["ETag"]
    with pytest.raises(HTTPError) as not_modified:
        urlopen(Request(base + image_path, headers={"If-None-Match": etag}))
    assert not_modified.value.code == 304
    for path in [
        "/image/example/../../.git/config",
        "/.git/config",
        "/image/example/not-indexed",
    ]:
        with pytest.raises(HTTPError) as missing:
            urlopen(base + path)
        assert missing.value.code == 404
    for path in ["/", "/review.js", "/review.css", "/overlap"]:
        with urlopen(base + path) as response:
            assert response.status == 200


def test_http_review_rejects_foreign_origins_and_round_trips(browser_server):
    base, data, store = browser_server
    body = json.dumps(
        {
            "dataset_id": "example",
            "id": data["items"][0]["id"],
            "manifest_sha256": data["summary"]["manifest_sha256"],
            "status": "flagged",
            "note": "<script>not executed</script>",
        }
    ).encode()
    request = Request(
        base + "/api/review",
        body,
        {"Content-Type": "application/json", "Origin": "https://unrelated.example"},
    )
    with pytest.raises(HTTPError) as forbidden:
        urlopen(request)
    assert forbidden.value.code == 403
    assert not store.path.exists()
    request = Request(
        base + "/api/review", body, {"Content-Type": "application/json", "Origin": base}
    )
    with urlopen(request) as response:
        assert json.load(response)["status"] == "flagged"
    with urlopen(base + "/api/datasets/example") as response:
        returned = json.load(response)
        assert (
            returned["reviews"][data["items"][0]["id"]]["note"]
            == "<script>not executed</script>"
        )


def test_changed_image_rejects_save_and_invalidates_previous_review(tmp_path):
    a = sample(tmp_path)
    path = manifest(tmp_path, [a])
    data = load_review_dataset(spec(path))
    store = ReviewStore(tmp_path / "reviews.json")
    body = {
        "id": "a",
        "manifest_sha256": data["summary"]["manifest_sha256"],
        "status": "reviewed",
        "note": "",
    }
    store.save(data, body)
    Path(a["image"]).write_bytes(png(140))
    with pytest.raises(ValueError, match="Image changed"):
        store.save(data, body)
    reloaded = load_review_dataset(spec(path))
    assert store.get(reloaded) == {}
