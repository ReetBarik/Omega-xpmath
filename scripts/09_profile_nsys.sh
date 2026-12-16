#!/bin/bash
# Profile the QU240 run with Nsight Systems and break the steady-state step into kernel families.
#
# STATUS: RECONSTRUCTED, NOT VERBATIM (2nd arg of analyze_prof.py fixed to the anchor launch count = nsteps; verified: reproduces 233.7/167.8/107.8 us and 9.10 ms). The original nsys command line was not saved (only its
# output). This uses the same trace scope that evidently was used (CUDA kernels, no NVTX ranges
# were available) and the same analysis script; check the numbers it prints against
# results/GB300/omega_qu240/ before relying on it.
#
#   scripts/09_profile_nsys.sh [nsteps=60] [skip=10]
set -euo pipefail
source "$(dirname "$0")/../env/gb300.sh"
nsteps=${1:-60}; skip=${2:-10}
out=$RESULTS_OUT/nsys_qu240; mkdir -p "$out"
cd "$out"
bash "$REPO_ROOT/scripts/08_run_qu240.sh" "$RUNS/qu240_nsys" -- \
  "$CUDA_ROOT/bin/nsys" profile --trace=cuda --stats=true --force-overwrite=true -o "$out/prof_qu240" \
  > "$out/nsys.out" 2>&1
# --stats=true writes prof_qu240.sqlite next to the .nsys-rep
python3 "$REPO_ROOT/analysis/analyze_prof.py" "$out/prof_qu240.sqlite" "$nsteps" "$skip" 40 | tee "$out/step_breakdown.txt"
