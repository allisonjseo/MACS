#!/usr/bin/env bash
set -euo pipefail
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export TORCHINDUCTOR_CACHE_DIR="/home/cyrils/macs/cache/inductor/recipe-eval-$SLURM_JOB_ID"
exec .venv/bin/python deploy/eval_recipe_disjoint.py "$1" --workspace /home/cyrils/macs
