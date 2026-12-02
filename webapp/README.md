# Meal Nutrition Assistant (web app)

Upload a meal photo and get a calorie estimate from our selected checkpoints.

The page shows:
- **Log this**: the conservative estimate at each model's tuned quantile. The quantile was chosen on validation so that at most 10% of meals are underestimated.
- **Best guess**: the predicted mean.
- **95% range**: the 95% prediction interval.
- **Macros and portion**: protein, carbs, fat and portion mass, all predicted means.

| Model | Checkpoint | Quantile | Test underestimation (393 leak-free) |
| --- | --- | --- | --- |
| DINOv3 (default) | `runs/optuna-pilot/dino/trial-000/best.pt` (epoch 18) | 0.916 | 13.7% |
| Swin V2 | `runs/optuna-pilot/swin/trial-003/best.pt` (epoch 12) | 0.917 | 13.7% |
| ResNet-152 | `runs/optuna-pilot/resnet/trial-003/best.pt` (epoch 12) | 0.936 | 17.6% |

## Setup

```sh
# Checkpoints (public; no R2 keys needed)
B=https://pub-4f36a9f79f334f84ac8fc2f124585ca5.r2.dev/babble/optuna-pilot
for k in resnet/trial-003 swin/trial-003 dino/trial-000; do
  mkdir -p runs/optuna-pilot/$k && curl -fL "$B/$k/best.pt" -o runs/optuna-pilot/$k/best.pt
done

python3.13 -m venv .venv
.venv/bin/pip install torch torchvision "timm>=1.0.20,<2" pillow pillow-heif pydantic fastapi "uvicorn[standard]" python-multipart
```

## Run

```sh
.venv/bin/uvicorn webapp.app:app --port 8000
```

Then open http://localhost:8000. To reach it from a phone on the same Wi-Fi network, add `--host 0.0.0.0`.

- **Loading:** each model loads on its first request, which takes a few seconds. After that an estimate takes about 0.1 s on CPU.
- **Apple GPU:** MPS is disabled because torch's MPS backend crashes on macOS 14.
- **Smoke test:** `.venv/bin/python webapp/model.py PHOTO.jpg` prints all three models' estimates.

## API

`POST /api/estimate` takes multipart form fields `photo` (an image, up to 20 MB) and `model` (`dino`, `swin` or `resnet`). It returns JSON with:
- `log_kcal`, `best_guess_kcal`, `range_95_kcal`
- `macros_g`, `mass_g`
- `quantile`, `test_underestimation`

`GET /api/models` lists the models and whether each checkpoint is present.

## Caveats

The models were trained on overhead Nutrition5k cafeteria photos. In our 9-photo phone pilot they were often far off, and DINOv3 did worse than people's own guesses. The CLIPSeg variants are not included because their checkpoints are not in the shared bucket.
