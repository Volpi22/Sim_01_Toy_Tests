#!/usr/bin/env bash
# Run a command inside the experiment container with the repo mounted at /work.
#
#   ./run_container.sh python train.py --cancer Glioblastoma --stability_check
#   GPU=1 ./run_container.sh python evaluate.py --cancer Glioblastoma --frozen
#
# CPU-only by default: the code picks CUDA automatically whenever a GPU is
# visible, so GPUs are exposed only with GPU=1 (all) or GPU=<index>.
# THREADS sets the per-process CPU threads (default 1, for many parallel runs).
set -euo pipefail

IMAGE="${IMAGE:-iobnt-dosing:py310-torch2.9.1}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
THREADS="${THREADS:-1}"

gpu_args=()
if [[ -n "${GPU:-}" ]]; then
  if [[ "$GPU" == "1" || "$GPU" == "all" ]]; then
    gpu_args=(--gpus all)
  else
    gpu_args=(--gpus "device=${GPU}")
  fi
fi

tty_args=()
[[ -t 0 && -t 1 ]] && tty_args=(-it)

exec docker run --rm "${tty_args[@]}" "${gpu_args[@]}" \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -e OMP_NUM_THREADS="$THREADS" -e MKL_NUM_THREADS="$THREADS" \
  -e OPENBLAS_NUM_THREADS="$THREADS" -e TORCH_NUM_THREADS="$THREADS" \
  -v "$REPO":/work -w /work \
  "$IMAGE" "$@"
