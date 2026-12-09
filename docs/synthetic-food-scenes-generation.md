# Generating synthetic food scenes

Our models train on Nutrition5k's overhead cafeteria photos, but users take
phone photos. To measure that distribution shift, we place Nutrition5k food
(which has known nutrition) into real phone-photo scenes. Each generated scene
is paired with its Nutrition5k source photo and inherits that dish's label.
Evaluation results are in [synthetic-food-scenes-evaluation.md](synthetic-food-scenes-evaluation.md).

Code lives in [`synthetic_scenes/`](../synthetic_scenes/):

| Step | Command | Output |
| --- | --- | --- |
| 1. Crop and pair | `python -m synthetic_scenes.prepare` | `original_crops/`, `source_items/`, `config.json` |
| 2. Generate | `python -m synthetic_scenes.generate` | `synthetic/`, hashes and settings in `config.json` |
| 3. Review | `python -m synthetic_scenes.gallery` | `gallery.html`, then `review.json` |

## Quick start

```sh
# 1. Crop each photo and assign a unique held-out Nutrition5k test dish.
uv run --extra vision python -m synthetic_scenes.prepare \
  --photos ~/my_food_photos \
  --nutrition5k-manifest data/nutrition5k-test-full/manifest.json \
  --output data/food-scenes-v2 \
  --plan my_plan.json            # optional; see below

# 2. Generate (needs OPENAI_API_KEY). Try a few first; rerun to resume.
uv run --extra vision --with openai python -m synthetic_scenes.generate \
  --scenes data/food-scenes-v2 --limit 3
uv run --extra vision --with openai python -m synthetic_scenes.generate \
  --scenes data/food-scenes-v2

# 3. Review every triplet, then record the decisions in config.json.
uv run --extra vision python -m synthetic_scenes.gallery data/food-scenes-v2
uv run --extra vision python -m synthetic_scenes.gallery data/food-scenes-v2 \
  --apply-review ~/Downloads/review.json
```

`prepare` never overwrites an existing output directory. HEIC photos are
decoded with `pillow-heif` if installed (`--with pillow-heif`), otherwise with
macOS `sips`.

**Plans.** By default every photo is used uncropped and dishes come from a
seeded shuffle (`--seed`, default 20261201). A plan is a JSON list that
controls crops and pairings:

```json
[
  {"id": "scene_001", "photo": "IMG_3916.jpg",
   "crop_fraction_xyxy": [0.1066, 0.2513, 0.8433, 0.9954],
   "nutrition5k_id": "dish_1566502573"},
  {"id": "scene_002", "photo": "IMG_3982.JPG", "crop_fraction_xyxy": [0, 0.6, 1, 1]}
]
```

Crop fractions apply to the upright (EXIF-rotated) photo. Use them to cut out
faces and non-food areas, and leave photos with no usable food scene out of the
plan. A missing `nutrition5k_id` draws the next unused dish, and an optional
`prompt` overrides the default.

**Prompt.** The default prompt (`PROMPT` in
[`scenes.py`](../synthetic_scenes/scenes.py)) has the model first erase *all*
original food and residue, then place only the Nutrition5k food in the main
vessel. It must match the source serving size, component amounts and piece
counts, and keep the original plates, camera view and lighting. Earlier drafts
let original sauce leak through and loosely matched portions, so keep the
stricter wording.

**Review checklist.** For each triplet, confirm that no original food or
residue remains, that the Nutrition5k food is recognizable in the scene, and
that the serving size and piece counts match the reference. Also check for
faces, added text, and padding. Drop or regenerate failures with
`generate --ids scene_042 --force`. Until scenes are individually reviewed,
treat their labels as proxies.

## How food_scene_eval_v1 was made

The published [v1 archive](https://pub-4f36a9f79f334f84ac8fc2f124585ca5.r2.dev/datasets/food_scene_eval_v1/food_scene_eval_v1.zip)
(319 triplets, ~950 MB) contains the crops, generated scenes, Nutrition5k
references, prompts, hashes, and a standalone viewer. To browse it with this
gallery, extract it and run
`python -m synthetic_scenes.gallery path/to/food_scene_eval_v1`.

- **Base photos.** 364 of our own phone photos; 45 had no usable food scene
  (screenshots, drinks only, portraits) and were excluded
  ([`excluded_photos.json`](../synthetic_scenes/food_scene_eval_v1/excluded_photos.json)).
  The original photos are private and not in the repo or archive.
- **Crops.** Faces were removed by cropping to the lower part of the frame;
  a few scenes use hand-picked boxes. Most crops were taken from 1200 px
  gallery previews, so `prepare` on the full photos gives the same framing at
  higher resolution.
- **Pairing.** Nine hand-picked pilot pairs, then a seeded shuffle (20261201)
  of unused dishes from the Nutrition5k RGB **test** split, so no scene food
  appears in training.
- **Generation.** Done interactively with Codex's built-in image tool, one call
  per scene with the crop and Nutrition5k photo as inputs. The tool exposes no
  seed or model version, so v1 images cannot be regenerated exactly.
  `synthetic_scenes.generate` reimplements the same step with the OpenAI
  image-edit API; its outputs will differ and need fresh review.
- **Review.** All 319 were bulk approved for release without per-scene
  verification of food identity or portion. 52 carry a framing flag. A later
  audit found at least one scene that kept original food
  ([error audit](synthetic-food-scenes-error-audit.md)).

[`synthetic_scenes/food_scene_eval_v1/`](../synthetic_scenes/food_scene_eval_v1/)
keeps the record:

- `plan.json`: the 319 crops, pairings and non-default pilot prompts, usable
  with `prepare --plan` by anyone who has the original photos.
- `generation_config.json`: the full generation configuration, including
  earlier prompt versions and retries.
- `excluded_photos.json`: the excluded frames.
