#!/bin/bash
# Nsight Compute on selected Omega kernels (QU240 run, 1 rank / 1 GPU).
#   scripts/10_ncu_omega_kernel.sh <tag> <kernel-regex> <launch-skip> <launch-count> [set|duration_all|duration_none]
# e.g. scripts/10_ncu_omega_kernel.sh eos_svd 'Eos::computeSpecVolAndDerivs' 40 2
#
#   set            --set full plus the metrics in results/GB300/ncu/extra_metrics.txt -> $RESULTS_OUT/ncu/reps/<tag>.ncu-rep
#   duration_all   gpu__time_duration only, --cache-control all  (CSV to stdout)
#   duration_none  gpu__time_duration only, --cache-control none (CSV to stdout)
# --clock-control none: ncu's default of locking clocks to base would change durations relative to
# nsys and to the benchmarks. ncu needs access to GPU performance counters on the node.
# ncu spends a shared GPU allocation: ask before running on someone else's allocation.
set -euo pipefail
source "$(dirname "$0")/../env/gb300.sh"
TAG=$1; RE=$2; SKIP=$3; CNT=$4; MODE=${5:-set}
O=$RESULTS_OUT/ncu; mkdir -p "$O/reps"
rundir=$O/run_$TAG
COMMON="--clock-control none --kernel-name-base demangled -k regex:$RE --launch-skip $SKIP --launch-count $CNT"
case $MODE in
  set)           ARGS="$COMMON --set full --metrics $(tr -d '\n' < "$REPO_ROOT/results/GB300/ncu/extra_metrics.txt") -f -o $O/reps/$TAG" ;;
  duration_all)  ARGS="$COMMON --cache-control all  --metrics gpu__time_duration.sum --csv --page raw" ;;
  duration_none) ARGS="$COMMON --cache-control none --metrics gpu__time_duration.sum --csv --page raw" ;;
  *) echo "unknown mode $MODE" >&2; exit 2 ;;
esac
# shellcheck disable=SC2086
bash "$REPO_ROOT/scripts/08_run_qu240.sh" "$rundir" -- "$CUDA_ROOT/bin/ncu" $ARGS
