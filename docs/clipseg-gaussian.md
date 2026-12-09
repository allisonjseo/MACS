# Pretrained food masking with Gaussian nutrition heads

This variant keeps every detected food region in one mask, including disconnected
foods on the same plate. It predicts one independent Gaussian per **whole-dish**
quantity: calories, protein, carbohydrates, fat, and mass. It does not identify
ingredients or predict separate nutrition values for individual foods.

```text
RGB image -> frozen CLIPSeg (prompt: food) -> black background
          -> frozen pretrained ResNet-152 -> five Gaussian mean/std heads
```

Only the regression heads train. The segmenter is
`CIDAS/clipseg-rd64-refined`, from the CVPR 2022 paper
[Image Segmentation Using Text and Image Prompts](https://github.com/timojl/clipseg).
It has an established [Transformers implementation](https://huggingface.co/docs/transformers/model_doc/clipseg).
This uses the segmentation-before-regression idea from
[Zhao et al.](https://www.frontiersin.org/journals/nutrition/articles/10.3389/fnut.2024.1469878/full),
but replaces their trained U-Net with a fully pretrained general segmenter.
Food-mask quality on Nutrition5k is an experimental question: the model can omit
food or include plates. Inspect overlays before launching a long run.

## Install and preview

```sh
uv sync --locked --extra vision --extra segmentation

# Uses only training images; writes original / mask overlay / masked RGB panels.
.venv/bin/python train.py segment-preview \
  --config configs/resnet-clipseg-gaussian.toml \
  --manifest data/nutrition5k-training/manifest.json \
  --output previews/clipseg --limit 32 --device cuda
```

The preview directory must be new. `segmentation.json` records the immutable model
revision, foreground fractions, cache hits, and wall times. Use `--device cpu`
for a CPU preview. The first uncached image's time includes loading the model.

## Train and evaluate

```sh
.venv/bin/python train.py fit \
  --config configs/resnet-clipseg-gaussian.toml \
  --manifest data/nutrition5k-training/manifest.json \
  --output runs/resnet-clipseg-gaussian --dry-run

.venv/bin/python train.py fit \
  --config configs/resnet-clipseg-gaussian.toml \
  --manifest data/nutrition5k-training/manifest.json \
  --output runs/resnet-clipseg-gaussian

.venv/bin/python eval.py run --predictor vision \
  --checkpoint runs/resnet-clipseg-gaussian/best.pt --device cuda \
  --data-dir data/nutrition5k-test --output runs/clipseg-evaluation
```

Training resolves the requested Hub revision to an immutable commit and caches
binary PNG masks under `segmentation-masks/` beside the training manifest. Each
cache namespace includes the pinned revision, prompt, threshold, Transformers
version, and masking policy; filenames contain the original image checksum.
Changed images or settings cannot reuse incompatible masks. DataLoader workers
read those masks without loading CLIPSeg. The segmenter is released before the
regression model is loaded, and no segmentation training is performed.

CLIPSeg logits are resized to the original image dimensions, passed through
sigmoid, and thresholded at 0.05. Every retained region stays at its original
location and scale, with background pixels set to black. Existing ResNet
preprocessing follows. Empty masks stop preparation or fail that evaluation
sample explicitly; there is no unmasked fallback.

The threshold is intentionally below 0.5: in a check on the first 32 sorted
available training-reference images, the fixed `food` prompt gave five empty
masks at 0.5 and none at 0.05. These scores are not calibrated probabilities.
This is a starting setting, not a segmentation-accuracy claim; inspect overlays
and validate downstream performance before relying on it.
Visual inspection of that sample found coarse boundaries and plate pixels around
mixed foods, and missed some isolated olives even at 0.05. Retaining multiple
regions does not guarantee that every food item was detected.

The checkpoint records the pinned segmentation settings and library version.
Inference loads those same pretrained weights, computes a fresh mask for each
new image, and records its foreground fraction in backend metadata. Evaluation
latency includes segmentation. Model weights use the normal Hugging Face cache;
offline inference requires both processor and weights to be cached first (set
`HF_HUB_OFFLINE=1`). Gaussian checkpoints are therefore not standalone bundles
of segmenter weights. Existing checkpoints without segmentation work as before.

Matched backbone variants are available as `configs/dino-clipseg-gaussian.toml`
and `configs/swin-clipseg-gaussian.toml`. They differ from the ResNet configuration
only in `backbone`, and use the same segmentation and Gaussian-head settings.
Each encoder retains its native pretrained image preprocessing. Use the same
training manifest and pinned CLIPSeg revision for a matched comparison.

The [Gaussian output conventions](gaussian-heads.md) remain unchanged: actual
standard deviations live in `backend_metadata.gaussian_std`, while
`Prediction.sigma` is the 95% interval half-width. Compare against
`configs/resnet-gaussian.toml` on identical splits and seeds using validation NLL,
MAE, coverage, interval width, and runtime. Do not tune prompts or thresholds on
the official test partition. No accuracy or calibration improvement is assumed.

## Tune the Gaussian heads with Optuna

The [CLIPSeg sweep spec](../configs/sweep-clipseg-gaussian.toml) uses the
[Optuna pilot protocol](optuna-sweep.md) to tune head learning rate, weight decay,
hidden width, and dropout on CLIPSeg-masked images. All trials use the same frozen
CLIPSeg revision, `food` prompt, and 0.05 threshold. The spec fingerprints the
`exclude43` manifest from the original CLIPSeg reference runs, which has 2,167
training images and 545 validation images.

```sh
uv sync --locked --extra vision --extra segmentation --extra sweep
.venv/bin/python sweep.py plan --spec configs/sweep-clipseg-gaussian.toml \
  --output runs/optuna-clipseg-plan.json
.venv/bin/python sweep.py run runs/optuna-clipseg-plan.json resnet \
  data/nutrition5k-training-clipseg005-exclude43/manifest.json \
  runs/optuna-clipseg/resnet
```

Use `swin` and `dino` with their own output directories to run the other studies.

## Download selected checkpoints

Each archive contains the original `best.pt`, its SHA-256, and the backbone
license. Extract `best.pt` and pass its path to `eval.py run --predictor vision
--checkpoint`. The pinned CLIPSeg segmenter loads separately during inference.

- [ResNet-152, epoch 5](https://pub-4f36a9f79f334f84ac8fc2f124585ca5.r2.dev/babble/runs/90709-resnet-clipseg-gaussian-exclude43/90709-resnet-clipseg-gaussian-exclude43.zip)
- [Swin V2, epoch 8](https://pub-4f36a9f79f334f84ac8fc2f124585ca5.r2.dev/babble/runs/90709-swin-clipseg-gaussian-exclude43/90709-swin-clipseg-gaussian-exclude43.zip)
- [DINOv3, epoch 15](https://pub-4f36a9f79f334f84ac8fc2f124585ca5.r2.dev/babble/runs/90709-dino-clipseg-gaussian-exclude43/90709-dino-clipseg-gaussian-exclude43.zip)

## Full prediction exports

`export_clipseg_predictions.py --output runs/clipseg-full-export --device cuda`
exports the original selected CLIPSeg checkpoints (ResNet epoch 5, Swin epoch 8,
DINOv3 epoch 15) on all 507 available official test images and the original 551
validation images. It records image IDs, ground truth, raw `gaussian_mean` and
`gaussian_std` for all five targets, and checkpoint/source fingerprints. No
recipe filtering, quantile selection, training, or day-based re-splitting occurs.

Both inference policies are exported separately. `predictions.json` preserves
the saved segmentation policy and includes explicit error rows for empty masks.
`predictions_with_fallback.json` uses the unmasked original image only for those
empty-mask cases, retaining `used_unmasked_fallback` and `strict_error` flags.
This fallback policy was explicitly authorized for the November 19 export; it
changes inference for those images and must not be confused with the original
strict pipeline. The original training validation population contained only 545
images after six mask failures were excluded; the export includes all original
551 IDs. Choose one inference policy consistently for validation and test.
