# MACS: calorie estimates from a meal photo

10-718 course project (Team MACS). Given one photo of a meal, frozen pretrained image encoders with Gaussian regression heads predict calories, protein, carbs, fat, and mass. The app logs a conservative quantile of the calorie distribution, tuned so that at most 10% of validation meals are undercounted. Models are trained on [Nutrition5k](https://github.com/google-research-datasets/Nutrition5k) and also evaluated on phone-style synthetic scenes and in a small user pilot.

## Installation

Requires Python 3.12+ (3.13 pinned) and [`uv`](https://docs.astral.sh/uv/). Exact versions are in `uv.lock`.

```sh
git clone https://github.com/allisonjseo/MACS && cd MACS
uv sync --locked --extra vision --extra analysis --extra sweep   # add --extra segmentation for CLIPSeg
```

Training uses one CUDA GPU. Evaluation and the web app run on CPU. Nutrition5k data is downloaded by the `prepare` commands below.

## Model checkpoints

The selected checkpoints are public. No account or keys are needed.

| Model | Optuna trial / epoch | Validation NLL | Logging quantile | Leak-free test MAE |
| --- | --- | --- | --- | --- |
| DINOv3 ViT-B/16 (selected) | 0 / 18 | 5.423 | 0.916 | 53.2 kcal |
| Swin V2 Base | 3 / 12 | 5.468 | 0.917 | 58.9 kcal |
| ResNet-152 | 3 / 12 | 5.652 | 0.936 | 75.0 kcal |

```sh
B=https://pub-4f36a9f79f334f84ac8fc2f124585ca5.r2.dev/babble/optuna-pilot
for k in dino/trial-000 swin/trial-003 resnet/trial-003; do
  mkdir -p runs/optuna-pilot/$k
  curl -fL "$B/$k/best.pt" -o runs/optuna-pilot/$k/best.pt
  curl -fL "$B/$k/config.json" -o runs/optuna-pilot/$k/config.json
done
```

## Reproducing the experiments

Run from the repo root. Each step links to a doc with full details.

**1. Prepare data.** Download the official test split and build the seed-42 train/validation split (2,204 / 551 photos).

```sh
uv run eval.py prepare --all --data-dir data/nutrition5k-test
uv run --extra vision train.py prepare --source-dir data/nutrition5k \
  --output data/nutrition5k-training/manifest.json --seed 42 --validation-fraction 0.2
```

**2. Baselines** ([mean](docs/mean.md), [SIFT](docs/sift.md), [GPT-6-Luna](docs/codex.md)).

```sh
uv run eval.py run --data-dir data/nutrition5k-test --predictor mean
uv run eval.py prepare --data-dir data/nutrition5k-sift --all --reference-n 500 --seed 42
uv run eval.py run --data-dir data/nutrition5k-sift --predictor sift
uv run eval.py run --data-dir data/nutrition5k-test --predictor codex --model gpt-6-luna --reasoning-effort low
```

**3. Train and select models** ([Gaussian heads](docs/gaussian-heads.md), [Optuna sweep](docs/optuna-sweep.md)). The sweep runs 12 trials per backbone and keeps the checkpoint with the lowest calorie validation NLL.

```sh
uv run sweep.py plan --spec configs/sweep-gaussian.toml --output runs/optuna-pilot-plan.json
uv run sweep.py run runs/optuna-pilot-plan.json dino data/nutrition5k-training/manifest.json runs/optuna-pilot/dino
# or a single run:  uv run train.py fit --config configs/dino-gaussian.toml \
#   --manifest data/nutrition5k-training/manifest.json --output runs/dino-gaussian
```

CLIPSeg variants: [docs/clipseg-gaussian.md](docs/clipseg-gaussian.md). Cluster launchers: [deploy/README.md](deploy/README.md).

**4. Evaluate a checkpoint on the test set.**

```sh
uv run eval.py run --predictor vision --checkpoint runs/optuna-pilot/dino/trial-000/best.pt \
  --data-dir data/nutrition5k-test --output runs/dino-test
```

**5. Leakage audit and task metric** ([docs/leakage-audit.md](docs/leakage-audit.md)). The audit flags 114 test photos that share a cooking session with training and keeps 393. The task metric is mean overestimation at a 10% underestimation budget. Per-image predictions for all models are in `all-models-per-image-gaussians.csv`.

```sh
bash analysis/leakage/fetch_metadata.sh /tmp/n5k-meta
python3 -I analysis/leakage/same_plate.py /tmp/n5k-meta
python3 -I analysis/leakage/task_metric.py all-models-per-image-gaussians.csv /tmp/n5k-meta
uv run task_plots.py --spec configs/task-plots.toml --output runs/task-plots   # figures
```

**6. Distribution shift (Module 2).** The 319 synthetic phone-style scenes are a [public archive](https://pub-4f36a9f79f334f84ac8fc2f124585ca5.r2.dev/datasets/food_scene_eval_v1/food_scene_eval_v1.zip). [docs/synthetic-food-scenes-generation.md](docs/synthetic-food-scenes-generation.md) covers how they were made, and [docs/synthetic-food-scenes-evaluation.md](docs/synthetic-food-scenes-evaluation.md) covers results, the fine-tuning experiment, and the scripts in `deploy/`.

**7. Field pilot.** Participants rank three calorie estimates per meal on the [study page](analysis/pilot_study/page/index.html). Anonymized responses are in `analysis/pilot_study/responses.json`.

```sh
uv run python analysis/pilot_study/analyze_pilot.py analysis/pilot_study/responses.json
```

**8. Web app.** Upload a photo to get a "Log this" estimate ([webapp/README.md](webapp/README.md)). First download the checkpoints (see [Model checkpoints](#model-checkpoints)), then run:

```sh
uv run --extra vision --with fastapi --with "uvicorn[standard]" --with python-multipart --with pillow-heif \
  uvicorn webapp.app:app --port 8000
```

Open http://localhost:8000, drop in a meal photo, choose a model (DINOv3 by default), and click **Estimate calories**. It runs on CPU; the first request per model takes a few seconds to load. Add `--host 0.0.0.0` to open it from a phone on the same Wi-Fi.

## Code layout

| Path | Purpose |
| --- | --- |
| `eval.py`, `run.py`, `predictors.py`, `schemas.py` | Evaluation CLI, run provenance, baseline interface, data contracts ([reference](docs/evaluation-harness.md)) |
| `train.py`, `vision.py`, `vision_data.py`, `segmentation.py` | Data split, frozen-encoder Gaussian heads, CLIPSeg masking |
| `sweep.py`, `configs/` | Optuna search and all training/eval configs |
| `task_plots.py`, `score_recipe_disjoint.py`, `plot_*.py` | Task-metric scoring and figures |
| `analysis/leakage/` | Leakage audit and task metric on the leak-free test set |
| `synthetic_scenes/`, `deploy/*synthetic*` | Synthetic scene generation and Module 2 evaluation |
| `analysis/pilot_study/` | Field pilot page, responses, and analysis |
| `webapp/` | FastAPI app serving the selected checkpoints |
| `deploy/` | Cluster launch, sync, and checkpoint scripts |
| `docs/` | Method notes and results for each component |
| `tests/` | Offline test suite: `uv run pytest` |

Nutrition5k is released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (Thames et al., CVPR 2021). Downloaded data and run outputs are gitignored.
