#!/bin/bash
# Interleaved nsys timing of the QU240 60-step run (EOS + VertMix + Tendencies + AuxiliaryState + VertAdv + PressureGrad patched):
# baseline (all OFF), ff (all 6 families ff), ff_fast (all 6 families ff_fast),
# repeated for ROUNDS=3 rounds in one session with nothing else running.
# Analyzes with nsteps=60, skip=9 (50 steady-state windows).
# Saves breakdowns + gpu_log.csv + summary.txt under
# results/GB300/ or results/GB200/omega_patched_pgrad/nsys/ (from MACHINE).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/.." && pwd)
# MACHINE comes from config.sh (gb300 | gb200) via common.sh.
source "$here/../env/common.sh"
source_gpu_env

rounds=${1:-3}
OUT=${OUT:-$RESULTS_OUT/pgrad_timing}
arch_tag=$(echo "$MACHINE" | tr '[:lower:]' '[:upper:]')
DEST="${DEST:-$repo/results/${arch_tag}/omega_patched_pgrad/nsys}"
mkdir -p "$OUT" "$DEST"
# Same protocol as GB300 story timing: 1 rank, 1 GPU.
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
# B200 nodes deny writes under /tmp/nvidia; keep nsys scratch under $WORK.
export TMPDIR=${TMPDIR:-$WORK/tmp}
mkdir -p "$TMPDIR"

declare -A B=(
  [baseline]=$WORK/build-patched-off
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
    echo "== $tag $(date +%T) on $(hostname)"
    bash "$here/11_run_variant.sh" "${B[$v]}" "$repo/configs/qu240_omega.yml" "$RUNS/nsys_pgrad_$tag" -- \
      "$CUDA_ROOT/bin/nsys" profile --trace=cuda --export=sqlite --force-overwrite=true -o "$OUT/prof_$tag" > /dev/null
    # nsteps=60, skip=9 -> 50 steady-state windows; top 60 functions
    python3 "$repo/analysis/analyze_prof.py" "$OUT/prof_$tag.sqlite" 60 9 60 > "$OUT/breakdown_$tag.txt"
    cp "$OUT/breakdown_$tag.txt" "$DEST/breakdown_$tag.txt"
    sleep 5
  done
done

kill $SMI 2>/dev/null || true
trap - EXIT
cp "$OUT/gpu_log.csv" "$DEST/gpu_log.csv"
python3 "$repo/analysis/summarize_pgrad_nsys.py" "$DEST" "$OUT" "$(hostname)" "$arch_tag" > "$DEST/summary.txt"
cat "$DEST/summary.txt"
echo "session done $(date +%T)"
