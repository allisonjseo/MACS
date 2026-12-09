# Audit of synthetic food-scene error

3 December 2026. This audit reuses the saved predictions; it launches no new model inference or training. Every source-versus-synthetic comparison below uses the **same frozen selected DINOv3 checkpoint** on paired images. The primary question is whether its error on the [319-scene synthetic dataset](synthetic-food-scenes-evaluation.md) reflects a model weakness on phone-like scenes, incorrect synthetic labels, or both.

## What the numbers show

| Population | Pairs | Nutrition5k source MAE | Synthetic MAE | Increase |
| --- | ---: | ---: | ---: | ---: |
| Held-out adaptation test | 68 | 51.9 kcal | 115.5 kcal | +63.6 kcal |
| All paired scenes | 319 | 54.7 kcal | 123.1 kcal | +68.4 kcal |
| No recorded framing flag | 267 | 55.8 kcal | 117.7 kcal | +61.9 kcal |
| Framing flagged | 52 | 49.2 kcal | 150.7 kcal | +101.5 kcal |

For the same 68 foods, synthetic absolute error exceeds source-photo absolute error in **54/68** cases. A paired 5,000-resample bootstrap puts the 68-scene mean increase at **+41.0 to +88.9 kcal** (95% interval). Resampling the 61 near-duplicate groups in that test instead of individual scenes gives a similar **+40.7 to +90.1 kcal** interval. Across all 319 pairs, it is worse in **250/319** cases, with a mean increase of **+68.4 kcal** (95% interval **+57.3 to +79.9**). The 52 framing-flagged scenes contribute about **24% of the total net error increase** despite being 16% of the dataset. Excluding them still leaves a **+61.9 kcal** increase (95% interval **+49.6 to +74.4**). These comparisons assume the generated food has exactly the source dish's calories.

The 68-scene test is sensitive to a few misses: its five largest DINO errors supply **24.8%** of total absolute error, and the largest ten supply **39.7%**. The biggest outlier, `scene_029`, has a 328 kcal proxy label but a 983 kcal DINO prediction. Removing this one scene as a *diagnostic only* changes the 68-scene synthetic MAE from 115.5 to **107.4 kcal**; the source-to-synthetic gap remains **+54.9 kcal**. Removing it and the 13 flagged test scenes leaves a **+48.1 kcal** gap on 54 scenes. These are post hoc checks, not replacement benchmark scores.

## Error pattern by calorie range

![DINOv3 source and synthetic error by source-food calorie range](figures/food-scene-error-by-calorie-band.png)

The model's synthetic predictions are compressed toward middle values. For **all 47 foods below 50 kcal**, it overpredicts; synthetic MAE is 94.1 kcal versus 18.1 kcal on the source photos. For the **43 foods at or above 500 kcal**, it underpredicts 40 of them; mean signed error is −246.9 kcal and synthetic MAE is 259.7 versus 116.2 kcal on the source photos. A descriptive linear fit of prediction against target has slope **0.47** on synthetic scenes versus **0.82** on source photos. The calorie bands were chosen for this audit after seeing the results; they are descriptive, not a preregistered test.

This pattern is at least partly model-specific. Luna's synthetic MAE is 38.3 kcal for the 47 foods below 50 kcal, versus DINO's 94.1. On the 123 foods with earlier matched Luna source predictions, Luna's source-to-synthetic change is **+13.3 kcal** (95% interval −3.1 to +33.6), while DINO's on those same 123 foods is **+67.0 kcal** (95% interval +49.1 to +86.2). Luna is a different type of model, so this comparison does not isolate a single cause; it does show that the proxy-label dataset does not force every model to incur the same increase.

## Visual review of the largest errors

I inspected the original crop, generated scene, and Nutrition5k food for the 12 largest DINO errors in the 68-scene test. This is a targeted review of failures, not an estimate of defect prevalence.

**Definite synthetic transfer failure:** `scene_029` leaves a chocolate tart and pizza visible while placing the Nutrition5k chicken-and-vegetable meal on top. The 328 kcal Nutrition5k label cannot describe all food visible in the generated scene. The scene had **no recorded quality flag**. It accounts for about **15% of the net source-to-synthetic error increase** in the 68-scene test. Its DINO estimate is 983 kcal and Luna's is 510 kcal.

![Original scene, generated scene, and Nutrition5k reference for scene 029](figures/food-scene-audit-scene_029.png)

**Plausible model miss:** In `scene_103`, the generated plate looks broadly similar in food type and amount to the Nutrition5k source, though exact portions remain unverified. The proxy label is 531 kcal; DINO estimates 292 kcal on the generated scene, while Luna estimates 510 kcal. This supports a DINO-specific failure on at least some apparently plausible transfers.

![Original scene, generated scene, and Nutrition5k reference for scene 103](figures/food-scene-audit-scene_103.png)

`scene_049` also retains a drink from the original scene next to the substituted small serving, and a partial face remains visible despite the intended face-free crop. It has a framing flag and a 13 kcal food label; DINO predicts 255 kcal and Luna 35 kcal. The drink makes the target ambiguous for an instruction to estimate *all* visible food. This scene needs removal or a new crop and generation before reuse. Other large-error scenes may have less obvious portion changes that cannot be confirmed from images alone.

## Interpretation and next check

**Both dataset defects and model behavior contribute.** We found an unflagged, high-impact transfer failure. At the same time, the large error increase survives removal of recorded framing flags and that clear outlier, and DINO shows a strong low/high-calorie bias that another model does not share to the same extent. We cannot allocate exact percentages of error to dataset versus model because synthetic portions were bulk approved, not weighed or individually validated. Nor can these generated scenes establish DINO's error on genuine user phone photos.

The most useful next measurement is a manually checked subset that rejects retained food and verifies transferred food and serving size, followed by **real phone photos of weighed meals**. Score the frozen models on both. If DINO retains the same bias on verified synthetic and real photos, that would support a genuine deployment shift; if the gap collapses after label validation, the dataset was driving much of it.

## Audit files

- [Full numeric breakdown](results/food-scene-eval-v1/error-audit.json), [all 319 per-image rows](results/food-scene-eval-v1/error-audit-all-scenes.csv), and [68 held-out per-image rows](results/food-scene-eval-v1/error-audit-heldout.csv).
- Editable [calorie-band chart](figures/food-scene-error-by-calorie-band.svg) and [scene 029](figures/food-scene-audit-scene_029.svg) / [scene 103](figures/food-scene-audit-scene_103.svg) comparisons.
- Reproduce the aggregate analysis with `deploy/audit_synthetic_food_eval.py` using the published [dataset archive](https://pub-4f36a9f79f334f84ac8fc2f124585ca5.r2.dev/datasets/food_scene_eval_v1/food_scene_eval_v1.zip) as `--archive`. The code reads existing local predictions under `runs/synthetic-food-eval-20261202/`.
