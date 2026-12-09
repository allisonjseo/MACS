# Synthetic food scenes: model comparison and adaptation

2–3 December 2026. The [food scene evaluation archive](https://pub-4f36a9f79f334f84ac8fc2f124585ca5.r2.dev/datasets/food_scene_eval_v1/food_scene_eval_v1.zip) pairs 319 generated phone-like food scenes with 319 distinct Nutrition5k source-food photos. Each pair uses the source dish's nutrition record as its target. The generated portions were bulk approved for release, **not individually checked for exact food identity or serving size**, so synthetic scores use proxy labels. Fifty-two scenes carry a framing flag. How the scenes were built, and the code to make new ones, is in [synthetic-food-scenes-generation.md](synthetic-food-scenes-generation.md).

## Frozen model comparison

All nine available trained vision checkpoints and the training-mean baseline were scored on the same 319 pairs. Each checkpoint was verified by SHA-256 and epoch. Source and synthetic inference both used frozen float32 CPU, batch size 1, the checkpoint's saved preprocessing, and no augmentation or compilation. All 18 model runs completed 319/319 predictions without failures. The mean baseline was computed from the stored training-only mean.

![Calorie error for all models on paired source and synthetic food images](figures/food-scene-all-models.png)

| Model | Source MAE (kcal) | Synthetic MAE (kcal) | Change (kcal) | Synthetic within ±20% |
| --- | ---: | ---: | ---: | ---: |
| Selected DINOv3 | 54.7 | **123.1** | +68.4 | 21.1% |
| Earlier DINO Gaussian | 55.3 | 124.5 | +69.3 | 21.4% |
| Earlier DINO point | 55.2 | 129.5 | +74.3 | 21.7% |
| Selected ResNet-152 | 79.6 | 131.4 | +51.8 | 22.0% |
| Earlier ResNet Gaussian | 82.1 | 132.4 | +50.4 | 20.4% |
| Earlier ResNet point | 79.5 | 140.2 | +60.7 | 20.8% |
| Earlier Swin Gaussian | 66.3 | 168.3 | +102.0 | 18.6% |
| Selected Swin V2 | 64.3 | 173.3 | +109.0 | 20.8% |
| Earlier Swin point | 66.6 | 173.3 | +106.6 | 22.3% |
| Training mean | 174.5 | 174.5 | +0.0 | 14.5% |

![Synthetic calorie error and bootstrap intervals for the three selected models](figures/food-scene-selected-ranking.png)

**Observed checkpoint leader:** selected DINOv3 has the lowest synthetic calorie MAE of the compared frozen vision checkpoints. Its paired MAE advantage over selected ResNet is 8.4 kcal; a 5,000-resample paired bootstrap gives a 95% interval of −19.4 to +3.0 kcal for DINO minus ResNet. Against the earlier DINO Gaussian checkpoint, the difference is −1.5 kcal (95% interval −3.2 to +0.3). These intervals include zero, so the dataset does not establish a decisive checkpoint winner. On the 267 scenes without framing flags, selected DINO remains first at 117.7 kcal, followed by ResNet at 124.8 and Swin at 156.4.

The synthetic scenes change the ordering of the other selected models: Swin beats ResNet on the source photos (64.3 versus 79.6 kcal MAE), while ResNet beats Swin on the synthetic scenes (131.4 versus 173.3). This is a concrete reason to include a phone-scene validation signal when comparing candidates.

The increase from source to synthetic error is consistent with a scene/camera distribution shift, but the generated portion and identity may also differ from the Nutrition5k target. The chart does not isolate those causes.

A [separate error audit](synthetic-food-scenes-error-audit.md) breaks down the misses by calorie range and framing flag, and documents a high-impact generated scene that retained original food.

A [screened held-out test comparison](synthetic-food-scenes-screened-evaluation.md) excludes the 52 framing-flagged scenes and that confirmed food-carryover scene, then redraws both the all-model and adaptation charts on the same 54 remaining test pairs from saved predictions.

## Luna comparison

We also evaluated GPT-6-Luna with low reasoning on the same 319 synthetic scenes. It used the existing image-only nutrition prompt, one fresh read-only inference per image, a 300-second timeout, and the same nutrition targets as the vision models. Three pilot predictions and four concurrent 79-image batches covered all 319 scenes; every prediction completed. The prompt, model, reasoning setting, SDK version, and sample IDs were checked when combining the batches.

![Luna and selected vision models on 319 synthetic scenes](figures/food-scene-luna-vs-selected.png)

| Model | Synthetic calorie MAE (kcal) | Within ±20% |
| --- | ---: | ---: |
| Luna / low | **108.9** | **30.2%** |
| Selected DINOv3 | 123.1 | 21.1% |
| Selected ResNet-152 | 131.4 | 22.0% |
| Selected Swin V2 | 173.3 | 20.8% |

Luna is the **observed leader across these evaluated models**. Its paired difference in absolute error versus selected DINO is −14.2 kcal, with a 5,000-resample 95% interval of **−30.4 to +1.8 kcal**. That interval includes zero, so the margin over DINO is not conclusive. On the 267 scenes without framing flags, Luna scores 106.9 versus DINO's 117.7 kcal. Luna's requested 95% calorie intervals cover only **55.2%** of the proxy targets, so they should not be treated as calibrated.

For 123 of these foods, a prior Luna/low source-photo run had cached predictions using the same prompt and model settings. We verified the source image hashes and nutrition targets match before comparing them with the synthetic scenes. Luna's MAE goes from 97.5 kcal on those source photos to 110.8 on the matching synthetic scenes, a paired +13.3 kcal change (95% interval −3.1 to +33.6). Selected DINO goes from 60.2 to 127.2 kcal on the same 123 foods, a paired +67.0 change (95% interval +49.1 to +86.2). These source-to-synthetic changes combine scene changes with possible errors in the generated food and portion size.

![Matched source and synthetic error for Luna and DINOv3](figures/food-scene-luna-matched-source-vs-synthetic.png)

## Held-out adaptation check

To test whether synthetic training helps, we fixed a seed-42 split of **215 train, 36 validation, and 68 test scenes**. Original crops with similar perceptual hashes, or nearby `IMG_` filenames and moderately similar hashes, were grouped before splitting. The split was stratified by framing flag and source calorie tertile. Distinct Nutrition5k dish IDs and scene groups do not cross the three parts.

The **original checkpoint** was already trained on the Nutrition5k training split. We then started two additional training arms from that same checkpoint. One fine-tuned its calorie head on the 215 synthetic scenes; the other fine-tuned the same head on their 215 matching Nutrition5k source photos from the original test split. Thus, the source-photo arm received extra training on these selected foods and is a distinct model from the original checkpoint. The backbone and all other heads stayed frozen. Both used the same 36-photo domain-matched validation set for epoch selection and were tested only once on the same 68 held-out pairs. The original checkpoint was also scored on those pairs without additional training. Training used float32 CPU, saved preprocessing, no augmentation, normalized calorie-mean Smooth L1 loss (beta 1), AdamW at `0.0003`, weight decay `0.01`, batch size 32, cosine schedule, gradient clip 1, at most 50 epochs, and patience 10. The source-photo arm selected epoch 4; the synthetic arm selected epoch 39.

![DINOv3 calorie error on 68 held-out synthetic scenes, including an untrained calorie-head reference](figures/food-scene-adaptation.png)

| DINOv3 setup | Held-out synthetic MAE (kcal) |
| --- | ---: |
| Pretrained backbone + untrained calorie head | 157.9 |
| Original nutrition-trained checkpoint; no additional training | 115.5 |
| Original checkpoint + source-photo tuning | 117.6 |
| Original checkpoint + synthetic-scene tuning | **111.1** |

The untrained reference uses the same pretrained, frozen DINOv3 image backbone, a newly initialized calorie head with seed 42, and the original Nutrition5k training-set target mean and standard deviation. It receives no nutrition-training steps. It is **not** a fully random image model, and its single random initialization is a reference rather than a stable estimate of untrained performance.

The three nutrition-trained variants cluster between 111.1 and 117.6 kcal, well below the 157.9 kcal untrained-head reference. Synthetic tuning improves held-out synthetic MAE by **4.3 kcal** versus the original checkpoint. The paired bootstrap 95% interval for that difference is **−21.8 to +14.7 kcal** (synthetic-tuned minus original), so this small split does not establish that extra tuning breaks through the apparent performance plateau. It is 6.4 kcal lower than the source-photo-tuned control (95% interval −23.5 to +11.1). On the matched source-photo test, synthetic training raises MAE from 51.9 to **92.4 kcal** (paired 95% interval for the +40.5 kcal change: +22.0 to +59.2). Among the 55 held-out scenes without framing flags, synthetic tuning scores 100.3 versus 111.8 kcal for the original checkpoint; the 13 flagged scenes move in the opposite direction, 157.0 versus 130.8 kcal.

**Conclusion:** This small, exploratory experiment does not yet show that synthetic training reliably corrects the shift. It suggests a possible gain on cleaner synthetic scenes alongside a substantial loss on source photos. A labeled set of genuine user phone photos and individually checked synthetic portions would be needed to validate real-world improvement.

If these 319 scenes influence model selection, treat their scores as **synthetic validation** results and reserve a fresh set for a final test. The 68-scene adaptation split was made after the full-set model comparison, so it is an exploratory held-out check rather than an independent confirmatory benchmark.

## Files and scope

- Editable vector graphics: [all-model comparison](figures/food-scene-all-models.svg), [selected-model ranking](figures/food-scene-selected-ranking.svg), [Luna comparison](figures/food-scene-luna-vs-selected.svg), [Luna matched source comparison](figures/food-scene-luna-matched-source-vs-synthetic.svg), and [adaptation comparison](figures/food-scene-adaptation.svg).
- [Per-image model predictions](results/food-scene-eval-v1/all-models-per-image.csv), [model summary with bootstrap intervals](results/food-scene-eval-v1/model-report.json), [held-out split](results/food-scene-eval-v1/split.json), [adaptation predictions](results/food-scene-eval-v1/heldout-predictions.csv), and [adaptation report](results/food-scene-eval-v1/adaptation-report.json).
- Untrained-head reference: [per-image predictions](results/food-scene-eval-v1/untrained-heldout-predictions.csv), [metric report](results/food-scene-eval-v1/untrained-report.json), and [run configuration](results/food-scene-eval-v1/untrained-reference-plan.json).
- Luna: [per-image comparison](results/food-scene-eval-v1/luna-per-image-comparison.csv), [paired comparison report](results/food-scene-eval-v1/luna-comparison-report.json), [full metric summary](results/food-scene-eval-v1/luna-summary.json), and [run plan](results/food-scene-eval-v1/luna-plan.json).
- [Synthetic evaluation manifest](results/food-scene-eval-v1/synthetic-evaluation-manifest.json) and [paired source manifest](results/food-scene-eval-v1/reference-evaluation-manifest.json) carry the image hashes and four Nutrition5k nutrition targets.
- Reproduction code: `deploy/prepare_synthetic_food_eval.py`, `deploy/eval_local_food_scene.py`, `deploy/analyze_synthetic_food_eval.py`, `deploy/eval_luna_synthetic.py`, `deploy/analyze_luna_synthetic.py`, `deploy/split_synthetic_food_eval.py`, `deploy/adapt_synthetic_food.py`, `deploy/eval_untrained_synthetic.py`, and `deploy/plot_synthetic_adaptation.py`. Exact local run plans, 18 vision execution records, Luna batch records and predictions, feature caches, head weights, and full logs are under `runs/synthetic-food-eval-20261202/`.

The frozen-model comparison covers the nine available ResNet, Swin, and DINO vision checkpoints; Luna is evaluated separately above. The prior CLIPSeg checkpoints were unavailable, so those models could not be scored on these scenes. The SIFT baseline was outside this comparison.
