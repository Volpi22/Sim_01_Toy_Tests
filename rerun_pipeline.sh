#!/usr/bin/env bash
# Full rerun for one cancer profile, in the experiment container, in the order of
# the review document. Each step's output goes to rerun_logs/<cancer>/.
#
#   ./rerun_pipeline.sh Glioblastoma
#   ./rerun_pipeline.sh Renal_Cell_Carcinoma
#   SKIP_OPTIMIZE=1 ./rerun_pipeline.sh Glioblastoma   # reuse config/<cancer>_best_params.json
#   SEED=7 ./rerun_pipeline.sh Glioblastoma            # base seed (default 0)
#
# After both profiles are done, build the paper's Figs. 4 and 7 from the CSVs:
#   ./run_container.sh python paper_figures.py
#
# Training and the hyperparameter search are seeded, so the same SEED gives the
# same models and results (with run_container.sh's default of 1 thread).
set -euo pipefail
CANCER="$1"
SEED="${SEED:-0}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOGS="$REPO/rerun_logs/$CANCER"
mkdir -p "$LOGS"
cd "$REPO"

step() {
  local name="$1"; shift
  echo "[$(date -Is)] START $name: $*" | tee -a "$LOGS/pipeline.log"
  ./run_container.sh "$@" > "$LOGS/$name.log" 2>&1
  echo "[$(date -Is)] DONE  $name" | tee -a "$LOGS/pipeline.log"
}

[[ -n "${SKIP_OPTIMIZE:-}" ]] || step 1_optimize       python train.py --cancer "$CANCER" --optimize --seed "$SEED"
step 2_stability_check python train.py --cancer "$CANCER" --stability_check --seed "$SEED"
step 3_frozen_eval     python evaluate.py --cancer "$CANCER" --frozen
step 4_dashboard       python evaluate.py --cancer "$CANCER"
step 5_baselines       python baselines.py --cancer "$CANCER"
step 6_model_study     python model_study.py "$CANCER"
step 7_spatial         python spatial_expansion.py --cancer "$CANCER" --seed "$SEED"
echo "[$(date -Is)] ALL DONE" | tee -a "$LOGS/pipeline.log"
