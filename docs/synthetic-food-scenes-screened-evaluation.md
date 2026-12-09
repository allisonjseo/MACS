# Screened synthetic-scene evaluation

3 December 2026. This is a **post hoc sensitivity check**, calculated from previously saved predictions. It does not change the published dataset or rerun any model. We retained the 267 scenes without a recorded framing flag, then excluded `scene_029` because the generated image visibly retained the original chocolate tart and pizza. Of those 266 screened scenes, **54 belong to the original held-out test split**. Both charts below use exactly these 54 food IDs and the same Nutrition5k source-food targets. Their generated portions have not all been individually verified.

![All-model comparison on 54 screened held-out test scenes](figures/food-scene-screened-test-54-comparison.png)

| Model | Source-photo MAE | Synthetic-scene MAE |
| --- | ---: | ---: |
| Selected DINOv3 | 53.7 kcal | **101.8 kcal** |
| Selected ResNet-152 | 78.3 kcal | 108.4 kcal |
| Luna / low | — | 117.6 kcal |
| Selected Swin V2 | 60.3 kcal | 156.1 kcal |
| Training mean | 162.4 kcal | 162.4 kcal |

On this common 54-scene test subset, selected DINOv3 has the lowest observed synthetic MAE among the evaluated models. Luna's paired absolute-error difference from DINO is +15.9 kcal (95% bootstrap interval −28.6 to +68.1), so the margin is inconclusive. DINO's source-to-synthetic gap is **+48.1 kcal** on these same 54 pairs. [All 11 model scores](results/food-scene-eval-v1/screened-test-54-summary.csv) are available.

Filtering the existing adaptation predictions to those exact 54 test scenes gives:

![DINOv3 adaptation on 54 screened held-out scenes](figures/food-scene-adaptation-screened-54.png)

| DINOv3 setup | Synthetic MAE on 54 scenes |
| --- | ---: |
| Pretrained backbone + untrained calorie head | 162.4 kcal |
| Original nutrition-trained checkpoint | 101.8 kcal |
| Original checkpoint, then source-photo tuning | 103.7 kcal |
| Original checkpoint, then synthetic-scene tuning | **89.1 kcal** |

The last two rows are separate branches from the same original checkpoint. The synthetic-scene branch receives only synthetic-scene *additional* tuning, not the additional source-photo tuning. The original checkpoint was already trained on Nutrition5k photos.

Synthetic tuning is 12.6 kcal lower than the original checkpoint on these 54 scenes, but the paired 95% bootstrap interval for the difference is **−32.7 to +9.1 kcal**. This remains inconclusive. The selection of these scenes happened after the errors and visual defects were inspected, so the scores are exploratory and should not replace an independently validated test set.

The broader [266-scene screened summary](results/food-scene-eval-v1/screened-266-summary.csv) is a separate analysis that includes the adaptation training and validation scenes; it should not be compared directly with the 54-scene chart. On that broader set Luna scores 106.7 and original DINOv3 115.6 kcal MAE.

Files: [test-set configuration](../runs/synthetic-food-eval-20261202/screened-test-54-plan.json), [54-scene all-model report with IDs and intervals](results/food-scene-eval-v1/screened-test-54-report.json), [54-scene adaptation report](results/food-scene-eval-v1/screened-54-adaptation-report.json), and editable [all-model](figures/food-scene-screened-test-54-comparison.svg) / [adaptation](figures/food-scene-adaptation-screened-54.svg) figures.
