#!/bin/bash
# Run QU240 (1 rank, 1 GPU) with a given omega.exe and config, in a fresh run directory.
#   scripts/11_run_variant.sh <build-dir> <config.yml> <rundir> [-- wrapper cmd ...]
# e.g. scripts/11_run_variant.sh $WORK/build-patched-ff configs/qu240_final_state_60steps.yml $RUNS/ff60
set -euo pipefail
# MACHINE comes from config.sh (gb300 | gb200) via common.sh.
source "$(dirname "$0")/../env/common.sh"
source_gpu_env
b=$1; cfg=$2; rundir=$3; shift 3 || true
[ "${1:-}" = "--" ] && shift
rm -rf "$rundir"; mkdir -p "$rundir"
cp "$cfg" "$rundir/omega.yml"
ln -sf "${MESH_FILE:-$MESH_DIR/OmegaMesh.nc}" "$rundir/OmegaMesh.nc"   # MESH_FILE: optional alternative mesh/initial state
source "$b/omega_env.sh"
strip_gcc_ld
cd "$rundir"
"$@" "$DEPS/bin/mpiexec" -n 1 "$b/src/omega.exe" > run.out 2>&1
echo "ran $b -> $rundir (exit $?)"
