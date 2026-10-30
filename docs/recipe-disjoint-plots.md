# Recipe-disjoint task comparisons

Checkpoint selection and final task evaluation use different metrics. The
completed Optuna trial with the lowest **validation calorie NLL** is selected
for each backbone. The final plots show test-set probability of underestimating
against mean calorie excess conditional on overestimating. No test quantile or
checkpoint is fitted by these plotting commands.

## The 253-image comparison

`configs/recipe-disjoint-eval.toml` identifies the filtered population and the
validation-selected checkpoints: ResNet trial 3 at epoch 12, Swin trial 3 at epoch 12,
and DINO trial 0 at epoch 18. It points to saved prediction directories rather than
rerunning inference when calculating metrics.

On Babel, `deploy/eval_recipe_disjoint.py MODEL --workspace /home/cyrils/macs`
loads the selected checkpoint and runs frozen, compiled float32 inference with
the saved preprocessing. `deploy/recipe_disjoint.sbatch` wraps that command;
scheduler resources are supplied explicitly at submission. Fetch the results
into the directories declared in the TOML before scoring locally.

```sh
uv sync --locked --extra vision --extra analysis --extra sweep --extra segmentation
.venv/bin/python score_recipe_disjoint.py --spec configs/recipe-disjoint-eval.toml \
  --output runs/babel/recipe-disjoint-scores
.venv/bin/python plot_recipe_disjoint.py --output runs/babel/recipe-disjoint-scores
```

The scorer requires complete successful predictions for the exact manifest,
matching labels, the selected training-run identity, and compatible training /
validation populations. It exports per-image raw calorie means and true standard
deviations, descriptive test NLL, and source fingerprints. Raw Gaussian means are
used for NLL, including negative means; legacy `Prediction.sigma` interval
half-widths are never substituted for standard deviations.

For each quantile `q`, the plotted estimate is `max(0, mu + std * Normal.ppf(q))`.
The two coordinates are `count(X < Y) / N` and `mean(X - Y | X >= Y)`. Ties
belong to the conditional excess population. An empty conditional population is
undefined and omitted. Paths follow quantile order without smoothing; pooled
nondominated sampled points are marked. The low-risk plot zooms to probabilities
0–0.2 without changing the population or metric denominators.

The training Gaussian baseline uses the stored training-partition mean and
population standard deviation (2,204 examples) for every image. Its mean is
also shown as a point. This differs from the older official-training-label mean
baseline, which averages all 4,059 official training dish labels. Both are
image-independent; their fitting populations must be stated when comparing them.

Outputs include PNG/PDF/SVG trade-off and calibration plots, `quantile_sweep.csv`,
`operating_points.csv`, `pareto_frontier.csv`, `per-example.csv`, and `report.json`.
Timing fields remain under `timing`. Generated results and source images are
gitignored.

## Cached Luna comparison

```sh
.venv/bin/python plot_recipe_luna.py \
  --scores runs/babel/recipe-disjoint-scores \
  --output runs/babel/recipe-disjoint-luna-shared96
```

The saved GPT-6-Luna/low run covers 96 of the 253 cleaned test images. Every
plotted model is restricted to those same IDs. The comparison verifies cached
image checksums and labels and records the exact shared ID list. No new inference
is launched. The original 253-image figures remain separate.

The main figure shows Luna's mean as one operating point. A separately labeled
approximation figure assumes a Gaussian shape and divides Luna's prompted 95%
interval half-width by `1.959963984540054` to obtain an assumed std. Its 95th
percentile then uses `mu + 1.64485 * assumed_std`. This does not establish that
Luna's uncertainty is Gaussian or calibrated. The plots distinguish this
approximation from the trained Gaussian heads.

## Additional baseline exports

To add SIFT or segmentation results on the shared 96-image population, obtain
per-image data with `dish_id`, model identity, true calories, predicted mean and
uncertainty, including the uncertainty convention. Per-image estimates at every
quantile also suffice. Verify matching IDs and targets before recomputing curves.

An aggregate CSV containing only `model`, `quantile`, `p_under`, and
`mean_over_kcal` cannot be restricted from 253 images to 96. Do not overlay such
curves with the matched Luna results as if they shared one evaluation population.
Keep full curves when combining compatible sources and recompute their pooled
Pareto frontier; previously computed frontiers can change when models are added.

## Combined nine-model comparison

The friend's `per-image-calorie-gaussians.csv` now supplies means and standard
deviations for ResNet/Swin/DINO + CLIPSeg and SIFT. The importer verifies all 253
IDs and calorie labels against our cleaned manifest, then reproduces all four
original aggregate curves using those sigmas as standard deviations. Only after
these checks does it subset every model to the same 96 cached Luna images.

```sh
.venv/bin/python plot_combined_tradeoff.py \
  --baselines runs/imported/segmentation-253/per-image-calorie-gaussians.csv \
  --aggregate runs/imported/segmentation-253/plot-data.csv \
  --source runs/babel/recipe-disjoint-luna-shared96 \
  --output runs/babel/combined-tradeoff-shared96
```

The plot pairs backbone colors, using solid lines for our validation-calorie-NLL
winners and dashed lines for the untuned CLIPSeg references. The latter used a
frozen food segmenter with threshold 0.05, excluded 43 train/validation mask
failures, and selected checkpoints by five-target standardized validation NLL
(ResNet epoch 5, Swin epoch 8, DINO epoch 15). These different training and
selection settings mean the curves do not isolate a causal segmentation effect.

Luna uses the Gaussian interval approximation described above; SIFT uncertainty
is heuristic. The training Gaussian uses the original 2,204-example training
partition moments. All nine curves share the existing 200 quantiles and zero
floor. Stars mark nominal q=0.95, which need not yield 95% empirical coverage.
The pooled sampled frontier is recomputed across all nine curves. No inference,
refitting, test-driven checkpoint selection, or quantile optimization is run.

Outputs include full-range and low-risk PNG/PDF/SVG plots, the 864 matched
per-image predictions, all 1,800 sampled operating points, q=0.95 metrics, the
pooled frontier, and a report recording source hashes, ID list, and validation
results. The imported source files and generated results remain gitignored.
