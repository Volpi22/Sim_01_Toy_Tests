#!/usr/bin/env bash
# Entrypoint of the NS-3 image: runs toy_simulation in /out and leaves
# 1_week_trace.csv and ns3_1_week_log.txt there. Extra arguments are passed to
# toy_simulation (e.g. --simulationDuration=600 for a quick test).
set -euo pipefail
NS3=/opt/ns-3.36.1
OUT=/out
BIN=$(ls "$NS3"/build/scratch/ns3.36.1-toy_simulation-*)

cd "$OUT"
cp "$NS3/vasculature.csv" .
rm -f csvNano.csv
LD_LIBRARY_PATH="$NS3/build/lib" "$BIN" "$@" > ns3_1_week_log.txt 2>&1
mv csvNano.csv 1_week_trace.csv
rm -f vasculature.csv
tail -2 ns3_1_week_log.txt
