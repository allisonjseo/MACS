# Evaluation dataset review

Run the existing local viewer with the repository's Python environment:

```sh
.venv/bin/python image_browser.py --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000/**. The default dataset is Nutrition5k's exact-recipe-disjoint
subset. The original ingredient comparison remains at **/overlap?photos=all**,
linked from the header and individual Nutrition5k samples.

This is data inspection, with no inference, segmentation or training. Automatic
checks and human notes never change labels, image files or evaluation manifests.
No model predictions or model errors are loaded into the review queue.

## One library, four datasets

`configs/image-browser.toml` declares manifests, optional parent populations,
native label tables and provenance. Paths are relative to the repository root.
Unavailable datasets stay visible with an explanation instead of disappearing
or preventing other datasets from loading.

| Dataset | Evaluation population | Additional source images available for review |
| --- | --- | --- |
| Nutrition5k | 253 exact-recipe-disjoint samples | 254 test images excluded for exact ingredient-ID matches with official training |
| SimpleFood45 | 420 labeled images | 93 unlabeled images from the source archive |
| SNAPMe | 1,477 matched non-packaged before-meal photos | The indexed packaged-food exclusion; after-meal and package-label collections are outside this review protocol |
| NutritionVerse-Real | One predetermined view of each of 225 available dishes | 664 alternate views; 26 nutrition metadata rows have no images in the release |

The viewer reads the actual configured files; the counts above describe the
current local preparation. It does not download missing images. Nutrition5k's
filtered manifest and its source checksum must be inspected together with
`filter_report.json`. See [the filter's precise rule](recipe-disjoint-test.md).
If a copied filtered manifest retains remote paths, a supplied parent manifest
can resolve images only when sample ID, target values and expected image
checksum agree. This resolution is displayed and does not rewrite either file.

SNAPMe labels are reported intake, which can differ from the visible serving.
Four mixed-coded photos have evaluation targets that omit linked packaged-food
records. The ingredient table shows those omitted records and the difference
between the evaluation target and full native sum. Two files have a format that
differs from the manifest MIME type; images are served using their actual format.
The 14 original HEIC-to-PNG conversions remain recorded in provenance. These
issues are displayed for review, not silently corrected.

## Review workflow

Choose a dataset, then inspect full, uncropped images and their nutrition labels.
Missing nutrient labels appear as **—**, never zero. The detail panel includes
source ingredient weights/nutrients, group identity, source exclusions, checksum
evidence and available training recipe matches.

Filters include evaluation membership, human review status, automatic flags,
calorie range, and text search across IDs, groups and food names. Sort by calories,
mass or flags to inspect unusual portions. Use the group button to inspect other
views of a dish or other photographs from the same participant. Groups inferred
from SimpleFood45 annotations are not verified physical object IDs.

- **Reviewed** records a human decision for that sample/version.
- **Flag** records a concern and note.
- **Propose exclusion** requires a reason. It does not exclude the sample from
  the benchmark; the original membership remains visible separately.
- **Save note** retains the current review status. Draft notes survive navigation
  within the browser tab; completed saves are written to the review file.
- **Export review** downloads source identity, membership, flags and human notes.
  Unsaved browser notes are explicitly marked as drafts in the export.

Keyboard shortcuts: **J/K** or arrow keys navigate samples; **R** marks reviewed;
**F** flags; **Ctrl/Command + Enter** saves the note. Text fields keep normal typing.

Human notes are saved atomically to `runs/dataset-review/reviews.json`, separately
from source data. They are bound to the dataset manifest SHA-256, viewed image
checksum and target values. Changed manifests or images invalidate/reject stale
reviews; restart the server after modifying source data. Concurrent HTTP saves
preserve separate samples. Keep the review file if restarting the viewer.

## What automatic checks mean

The viewer verifies image presence, SHA-256 and file signatures, detects duplicate
image bytes within a review population, compares manifest targets with native
labels, and checks the declared Nutrition5k recipe-disjoint rule. NutritionVerse's
existing ingredient-name audit is displayed for affected views.

Calories above 2,000 kcal and individual ingredients above 500 g are **inspection
heuristics**, not confirmed errors or automatic exclusions. They intentionally
surface suspicious portion labels such as NutritionVerse's meatloaf weights.
A successful checksum proves file identity, not the correctness of a serving
weight. A "Reviewed" note is a human annotation, not an automated guarantee of
label accuracy or freedom from every form of train/test contamination.

## Add another manifest

No predictor or model-specific code is required:

```toml
[[datasets]]
id = "another-dataset"
name = "Another dataset"
manifest = "data/another-dataset/manifest.json"
label_scope = "Explain how targets were obtained and what portion they describe."
```

Optional `parent_manifest` adds unselected/excluded source samples. Native
adapters (`kind`) enrich the common manifest with Nutrition5k, SimpleFood45,
SNAPMe or NutritionVerse ingredient labels; a plain manifest works on its own.
The server uses only Python's standard library (Python 3.12+ for this repository).

## Network access and the original inspector

The default binds to loopback. For a remote checkout, forward port 8000 through
your normal SSH connection and open `http://localhost:8000` locally. An explicit
`--host 0.0.0.0` makes the viewer reachable on the host's network interfaces;
there is no user authentication. The server serves only declared images, fixed
UI assets and review APIs, and rejects cross-origin note writes.

The original Nutrition5k inspector still compares all official RGB train/test
metadata, including dishes without photos. Ingredient overlap is Jaccard
similarity of official IDs; quantity overlap uses minimum/maximum grams. Exact
sets may have different quantities. All exact pairs, the 12 nearest overall
matches and the 12 nearest matches with training photos remain available. Recipe
overlap is evidence for inspection, not proof that dishes share a physical origin.
