#!/bin/bash
# Run the QU240 case on 1 rank / 1 GPU. usage: scripts/08_run_qu240.sh [rundir] [-- wrapper cmd ...]
#   scripts/08_run_qu240.sh                      # plain run in $RUNS/qu240
#   scripts/08_run_qu240.sh $RUNS/x -- nsys ...  # run under a wrapper (nsys, ncu, ...)
# Config: configs/qu240_omega.yml (= Omega's Default.yml with StopCriterion 0001-01-01_10:00:00,
# i.e. 60 ten-minute steps; TEOS-10 EOS, FiniteVolume pressure gradient, analysis disabled).
set -euo pipefail
source "$(dirname "$0")/../env/gb300.sh"
rundir=${1:-$RUNS/qu240}; shift || true
[ "${1:-}" = "--" ] && shift
mkdir -p "$rundir"
cp "$REPO_ROOT/configs/qu240_omega.yml" "$rundir/omega.yml"
ln -sf "$MESH_DIR/OmegaMesh.nc" "$rundir/OmegaMesh.nc"

source "$OMEGA_BUILD/omega_env.sh"
strip_gcc_ld
cd "$rundir"
"$@" "$DEPS/bin/mpiexec" -n 1 "$OMEGA_BUILD/src/omega.exe"
