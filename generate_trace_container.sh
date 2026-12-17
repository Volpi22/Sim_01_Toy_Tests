#!/usr/bin/env bash
# Regenerates the raw NS-3 trace in the NS-3 container.
#
#   ./generate_trace_container.sh                              # full week -> raw_ns3_traces/
#   OUT=/some/dir ./generate_trace_container.sh --simulationDuration=600
set -euo pipefail
IMAGE="${IMAGE:-iobnt-ns3:3.36.1-bvs}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${OUT:-$REPO/raw_ns3_traces}"
mkdir -p "$OUT"
exec docker run --rm --user "$(id -u):$(id -g)" -v "$OUT":/out "$IMAGE" "$@"
