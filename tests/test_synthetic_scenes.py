import base64
import io
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from synthetic_scenes.gallery import apply_review, build
from synthetic_scenes.generate import generate
from synthetic_scenes.prepare import prepare
from synthetic_scenes.scenes import PROMPT, choose_size, scene_rows


@pytest.mark.parametrize(
    ("width", "height"),
    [(1600, 1212), (900, 1200), (1600, 300), (300, 1600), (1000, 1000)],
)
def test_choose_size_meets_gpt_image_2_constraints(width, height):
    w, h = map(int, choose_size(width, height).split("x"))
    assert w % 16 == 0 and h % 16 == 0
    assert max(w, h) <= 3840 and max(w, h) / min(w, h) <= 3
    assert 655_360 <= w * h <= 8_294_400
    if 1 / 3 <= width / height <= 3:
        assert abs(w / h - width / height) / (width / height) < 0.03


def make_inputs(tmp_path, photos=3, dishes=5):
    photo_dir = tmp_path / "photos"
    photo_dir.mkdir()
    for index in range(photos):
        Image.new("RGB", (400, 300), (index * 40, 90, 30)).save(
            photo_dir / f"IMG_{index}.jpg"
        )
    data = tmp_path / "n5k"
    (data / "images").mkdir(parents=True)
    samples = []
    for index in range(dishes):
        dish = f"dish_{index}"
        Image.new("RGB", (64, 64), (10, index * 30, 10)).save(
            data / "images" / f"{dish}.png"
        )
        samples.append(
            {
                "id": dish,
                "image": f"images/{dish}.png",
                "target": {"calories_kcal": 100.0 + index},
            }
        )
    manifest = data / "manifest.json"
    manifest.write_text(json.dumps({"split": "rgb_test", "samples": samples}))
    return photo_dir, manifest


def test_prepare_pairs_crops_and_refuses_overwrite(tmp_path):
    photos, manifest = make_inputs(tmp_path)
    plan = [
        {"id": "scene_a", "photo": "IMG_0.jpg", "crop_fraction_xyxy": [0, 0.5, 1, 1]},
        {"id": "scene_b", "photo": "IMG_1.jpg", "nutrition5k_id": "dish_3"},
    ]
    output = tmp_path / "scenes"
    config = prepare(photos, manifest, output, plan=plan)
    first, second = config["pairs"]
    assert first["crop_output_size"] == [400, 150]
    assert first["prompt"] == PROMPT
    assert second["nutrition5k_id"] == "dish_3"
    assert first["nutrition5k_id"] != "dish_3"
    assert (output / first["original_crop"]).exists()
    assert (output / second["source_item"]).exists()
    again = prepare(photos, manifest, tmp_path / "again", plan=plan)
    assert again["pairs"][0]["nutrition5k_id"] == first["nutrition5k_id"]
    with pytest.raises(FileExistsError):
        prepare(photos, manifest, output, plan=plan)


def test_prepare_defaults_to_all_photos(tmp_path):
    photos, manifest = make_inputs(tmp_path)
    config = prepare(photos, manifest, tmp_path / "scenes")
    assert [p["id"] for p in config["pairs"]] == ["scene_001", "scene_002", "scene_003"]
    assert len({p["nutrition5k_id"] for p in config["pairs"]}) == 3


class FakeImages:
    def __init__(self):
        self.calls = []

    def edit(self, **kwargs):
        self.calls.append(kwargs)
        buffer = io.BytesIO()
        Image.new("RGB", (1536, 1152), "white").save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode()
        return SimpleNamespace(data=[SimpleNamespace(b64_json=encoded)])


def test_generate_records_outputs_and_resumes(tmp_path):
    photos, manifest = make_inputs(tmp_path)
    scenes = tmp_path / "scenes"
    prepare(photos, manifest, scenes)
    client = SimpleNamespace(images=FakeImages())
    assert generate(scenes, client, limit=2) == ["scene_001", "scene_002"]
    assert generate(scenes, client) == ["scene_003"]
    assert len(client.images.calls) == 3
    assert client.images.calls[0]["size"] == "1536x1152"
    assert client.images.calls[0]["prompt"] == PROMPT
    config = json.loads((scenes / "config.json").read_text())
    pair = config["pairs"][0]
    assert pair["status"] == "generated_pending_review"
    assert pair["output_size"] == [1536, 1152]
    assert len(pair["sha256"]["synthetic_output"]) == 64

    (scenes / "review.json").write_text(
        json.dumps(
            {"reviews": {"scene_001": {"decision": "drop", "note": "leftovers"}}}
        )
    )
    assert apply_review(scenes, scenes / "review.json") == 1
    rows = scene_rows(json.loads((scenes / "config.json").read_text()))
    assert rows[0]["review_status"] == "drop"
    assert "scene_003" in build(scenes).read_text()
