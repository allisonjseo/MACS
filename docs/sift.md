# SIFT image retrieval baseline

## Purpose and inputs

The `sift` backend is a classical computer-vision baseline. It extracts local
SIFT descriptors from a test food image, finds visually similar labeled training
images, and predicts nutrition from those images' labels. It trains no model
weights and never uses test labels to make predictions.

The manifest must contain labeled training references. `prepare --reference-n N`
selects `N` images from the official RGB training split that have overhead
photos and labels; preparation errors if fewer than `N` are available. In the
full Nutrition5k manifest used for this evaluation, all 2,755 available training
overhead photos are references and all 507 available test overhead photos are
evaluated. Other split IDs lack those overhead photos.

## Feature extraction

OpenCV decodes each image as grayscale. If its longest side exceeds 512 pixels,
it is resized proportionally to a 512-pixel longest side. OpenCV's SIFT detector
then extracts at most 500 descriptors by default; each SIFT descriptor has 128
components. Descriptors are cached as `.npy` files keyed by the image-content
SHA-256 and feature limit, so repeated runs can skip extraction.

Images with fewer than two descriptors cannot participate in matching. Invalid
image bytes raise an error and cause that sample's prediction to be recorded as
failed.

## Matching and neighbor ranking

The evaluator concatenates descriptors from all eligible reference images into a
single index. PyTorch calculates Euclidean (L2) distances from each query
descriptor to that full pool. It uses CUDA when `torch.cuda.is_available()` and
otherwise CPU. Query descriptors are processed in chunks of 64 to bound the
temporary distance matrix. Descriptor matching uses the Lowe ratio test with a
default threshold of 0.75: a query descriptor is accepted when its nearest
reference descriptor is less than 0.75 times as far away as its second-nearest
reference descriptor.

This ratio test is applied across the combined training pool. Each accepted
query descriptor votes for the reference image containing its nearest descriptor.
For a reference image `i`, the vote count is normalized as:

```text
similarity_i = accepted_votes_i / sqrt(query_descriptor_count * reference_descriptor_count_i)
```

Images with no accepted votes are discarded. The remaining references are sorted
by similarity, and up to five are retained. Thus, the method can use fewer than
five neighbors when fewer than five references receive accepted votes.

## Point prediction

For each nutrient, the predicted value is the similarity-weighted mean of the
retained neighbors' training labels:

```text
prediction = sum(similarity_i * nutrient_label_i) / sum(similarity_i)
```

The predictor records the selected reference IDs and their similarity values in
each result's `backend_metadata.neighbors` field.

## Heuristic Gaussian uncertainty

For each nutrient, SIFT returns an independent untruncated Gaussian
`Normal(mu, std²)`. The mean `mu` is the same similarity-weighted prediction as
before. This is an added uncertainty heuristic; SIFT itself does not estimate a
probability distribution, and these Gaussians are not calibrated.

Let `w_i` be normalized neighbor similarities, `v_local` their weighted
population label variance around `mu`, and `v_reference` the population variance
across all training references. Define:

```text
n_effective = 1 / sum(w_i²)
v_regularized = (n_effective * v_local + v_reference) / (n_effective + 1)
std = max(sqrt(v_regularized), 0.25 * mu, minimum_std)
variance = std²
```

The fixed prior strength is one effective neighbor. It prevents a single match
or several agreeing neighbors from implying zero uncertainty. This variance is
for a new dish's nutrient total, not the standard error of the neighbor mean.
No test labels are used to choose or calibrate this rule. The minimum standard
deviations are:

| Nutrient | Minimum std |
|---|---:|
| Calories | 50 kcal |
| Protein | 3 g |
| Carbohydrates | 5 g |
| Fat | 3 g |

Each result saves `gaussian_mean`, `gaussian_std`, `gaussian_variance`, and
`effective_neighbors` in `backend_metadata`. The config records the method,
reference standard deviations, prior strength, fraction, and floors.

For compatibility with the shared prediction contract, `Prediction.sigma` is
the **two-sided nominal 95% half-width**, `1.959964 * std`; it is neither the
variance nor the actual standard deviation. Explicit interval bounds are
`mu ± 1.959964 * std`, with negative endpoints allowed. The Gaussian distribution
is not truncated. Quantile decision plots may floor deployed estimates at zero,
using the same policy as the learned Gaussian models.

## Fallbacks

If an image has fewer than two query descriptors, or no reference image passes
the matching process, the point prediction is the training-label mean saved in
the manifest. With no neighbors, `n_effective = 0`, so the Gaussian uses the
training-reference variance, subject to the same 25% rule and minimum std.

## Evaluation metrics

The shared evaluator reports per-nutrient MAE for the point predictions. For
each nutrient, it also reports interval coverage (the percentage of successful
predictions whose range contains the ground truth), mean interval width (upper
minus lower endpoint), and the number of intervals scored. The calorie-specific
within-20%-of-truth percentage is reported as a separate metric. Nominal 95%
coverage is measured rather than assumed. Failed predictions are excluded from
accuracy and interval metrics. `task_plots.py` can consume SIFT's actual Gaussian
means/stds for quantile trade-offs; SIFT entries in a plot spec omit
`training_run`, since no weights or training epochs exist.

## Reproduce

Extract the prepared archive into `data/` to run the commands below with all
2,755 labeled training references, 507 test images, and cached descriptors.
[Download the Nutrition5k SIFT bundle](https://pub-4f36a9f79f334f84ac8fc2f124585ca5.r2.dev/babble/sift/nutrition5k-sift-full.zip).

To prepare from an existing raw Nutrition5k tree at `./data/nutrition5k`, run
the following command. Preparation refuses to overwrite an existing manifest,
so use another data directory when starting over.

```sh
uv run eval.py prepare \
  --source-dir ./data/nutrition5k \
  --data-dir ./data/nutrition5k-sift-full \
  --n 507 \
  --reference-n 2755 \
  --seed 42
```

Then smoke-test two images and evaluate the full test set. These commands put
results under the ignored `runs/` directory. Set `--output` to a disk-backed
scratch path on a shared machine.

```sh
uv run eval.py run \
  --data-dir ./data/nutrition5k-sift-full \
  --predictor sift \
  --limit 2 \
  --output runs/sift-smoke-results

uv run eval.py run \
  --data-dir ./data/nutrition5k-sift-full \
  --predictor sift \
  --output runs/sift-full-results
```

The `--limit 2` invocation is a smoke test. `prepare` needs the raw metadata,
RGB split lists, and overhead images; the `run` commands need the resulting
manifest, reference/test images, and can reuse the `sift-features` cache. The
same manifest, seed, and SIFT options make the evaluation inputs reproducible.
