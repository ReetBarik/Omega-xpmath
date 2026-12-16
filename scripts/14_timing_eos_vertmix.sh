#!/bin/bash
# Interleaved nsys timing of the QU240 60-step run (EOS + VertMix patched):
# baseline, ff, ff_fast, repeated for ROUNDS=3 rounds in one session on GB300
# with nothing else running. Analyzes with nsteps=60, skip=9 (50 steady-state windows).
# Saves breakdowns + gpu_log.csv under results/GB300/omega_patched_eos_vertmix/nsys/.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/.." && pwd)
source "$here/../env/gb300.sh"

rounds=${1:-3}
OUT=${OUT:-$RESULTS_OUT/eos_vertmix_timing}
DEST="$repo/results/GB300/omega_patched_eos_vertmix/nsys"
mkdir -p "$OUT" "$DEST"

declare -A B=(
  [baseline]=$WORK/build-gb300-release
  [ff]=$WORK/build-patched-ff
  [ff_fast]=$WORK/build-patched-ff_fast
)

nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,clocks.max.sm,temperature.gpu,power.draw,utilization.gpu,clocks_throttle_reasons.active \
  --format=csv -lms 500 > "$OUT/gpu_log.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null || true' EXIT

for r in $(seq 1 "$rounds"); do
  for v in baseline ff ff_fast; do
    tag=${v}_r$r
    echo "== $tag $(date +%T)"
    bash "$here/11_run_variant.sh" "${B[$v]}" "$repo/configs/qu240_omega.yml" "$RUNS/nsys_ev_$tag" -- \
      "$CUDA_ROOT/bin/nsys" profile --trace=cuda --export=sqlite --force-overwrite=true -o "$OUT/prof_$tag" > /dev/null
    # nsteps=60, skip=9 -> 50 steady-state windows; top 50 functions
    python3 "$repo/analysis/analyze_prof.py" "$OUT/prof_$tag.sqlite" 60 9 50 > "$OUT/breakdown_$tag.txt"
    cp "$OUT/breakdown_$tag.txt" "$DEST/breakdown_$tag.txt"
    sleep 5
  done
done

kill $SMI 2>/dev/null || true
trap - EXIT
cp "$OUT/gpu_log.csv" "$DEST/gpu_log.csv"
python3 "$repo/analysis/summarize_eos_vertmix_nsys.py" "$DEST" "$OUT" > "$DEST/summary.txt"
cat "$DEST/summary.txt"
echo "session done $(date +%T)"
