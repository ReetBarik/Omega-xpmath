#!/bin/bash
# Run the GPU studies on the GB300 node and store raw output under $RESULTS_OUT (not in results/).
# Mirrors the reported protocol: 3 independent process launches per configuration, 20 timed
# repetitions each after warm-up, a Kokkos::fence around every launch.
#   scripts/run_studies_gpu.sh smoke|eos|pgf|all
# Check you are on a GB300 node first; this does not ssh or submit anything.
#
# STATUS: RECONSTRUCTED, UNTESTED. The N values, repetitions and 3-launch protocol come from the
# study reports and studies/pgf_gpu/README.md; the exact driver scripts used originally were not
# saved. In particular the per-edge accuracy invocation for pgf_bench (last block) is a best guess
# at how acc_N32.txt / acc_N60.txt were produced. Compare the output with results/ before use.
set -euo pipefail
source "$(dirname "$0")/../env/gb300.sh"
what=${1:-all}
nvidia-smi --query-gpu=name,driver_version,clocks.sm,clocks.max.sm --format=csv   # record hardware state
B=$WORK/build-studies; O=$RESULTS_OUT; mkdir -p "$O"
nvidia-smi --query-gpu=name,driver_version,clocks.sm,clocks.max.sm --format=csv > "$O/gpu_state_before.csv"

if [ "$what" = smoke ] || [ "$what" = all ]; then
  "$B/smoke/xp_smoke" | tee "$O/smoke.txt"     # first line must read "execution space: Cuda"
fi
if [ "$what" = eos ] || [ "$what" = all ]; then
  : > "$O/eos_timings.txt"
  for run in 1 2 3; do
    for N in 100000 1000000 10000000 100000000; do
      "$B/gpu_bench/bench" "$N" 20 0 | sed "s/^/run=$run /" >> "$O/eos_timings.txt"
    done
  done
  # accuracy at N=1e7 (also compares against the binary128 host reference for a subset)
  "$B/gpu_bench/bench" 10000000 20 1 | grep ACC > "$O/eos_accuracy_1e7.txt" || true
fi
if [ "$what" = pgf ] || [ "$what" = all ]; then
  mkdir -p "$O/pgf"
  for N in 32 60; do
    for run in 1 2 3; do
      PGF_PEAK=1 "$B/pgf_gpu/pgf_bench" "$N" 4096 20 3,24,73,244 "" 1 > "$O/pgf/perf_N${N}_run${run}.txt"
    done
    # per-edge errors for the accuracy tables
    "$B/pgf_gpu/pgf_bench" "$N" 4096 20 244 "$O/pgf/acc_N${N}.txt" 0 > /dev/null
  done
fi
nvidia-smi --query-gpu=name,driver_version,clocks.sm,clocks.max.sm --format=csv > "$O/gpu_state_after.csv"
echo "raw output in $O"
