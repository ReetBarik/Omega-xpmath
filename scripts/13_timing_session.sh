#!/bin/bash
# Interleaved nsys timing of the QU240 60-step run: baseline, ff, ff_fast, repeated for ROUNDS rounds,
# in one session, with GPU clocks / temperature / power logged every ~0.5 s. Run on the GPU node with
# nothing else running (no builds). Output: $OUT (default $RESULTS_OUT/eos_timing), one sqlite + text
# step breakdown per run, and gpu_log.csv.
#   scripts/13_timing_session.sh [rounds=3]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/../env/gb300.sh"
rounds=${1:-3}
OUT=${OUT:-$RESULTS_OUT/eos_timing}; mkdir -p "$OUT"
declare -A B=( [baseline]=$WORK/build-gb300-release [ff]=$WORK/build-patched-ff [ff_fast]=$WORK/build-patched-ff_fast )
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,clocks.max.sm,temperature.gpu,power.draw,utilization.gpu,clocks_throttle_reasons.active \
  --format=csv -lms 500 > "$OUT/gpu_log.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null || true' EXIT
for r in $(seq 1 "$rounds"); do
  for v in baseline ff ff_fast; do
    tag=${v}_r$r
    echo "== $tag $(date +%T)"
    bash "$here/11_run_variant.sh" "${B[$v]}" "$here/../configs/qu240_omega.yml" "$RUNS/nsys_$tag" -- \
      "$CUDA_ROOT/bin/nsys" profile --trace=cuda --export=sqlite --force-overwrite=true -o "$OUT/prof_$tag" > /dev/null
    # anchor: a kernel launched once per step (60 launches); skip the first 10 steps -> 49 steady-state windows
    python3 "$here/../analysis/analyze_prof.py" "$OUT/prof_$tag.sqlite" 60 10 40 > "$OUT/breakdown_$tag.txt"
    sleep 5
  done
done
echo "session done $(date +%T)"
