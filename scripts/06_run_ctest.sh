#!/bin/bash
# Run Omega's CTests on the GPU node. usage: scripts/06_run_ctest.sh [ctest args...]
# Reported result (GB300): 62/62 passed (~165 s) with the default Release build. Needs the meshes
# linked into the build tree: run scripts/07_get_meshes.sh first.
set -euo pipefail
source "$(dirname "$0")/../env/common.sh"
source_gpu_env
cd "$OMEGA_BUILD"
source ./omega_env.sh
strip_gcc_ld
rm -f test/logs/*.log
ctest_bin="${CMAKE_BIN}/ctest"
[ -x "$ctest_bin" ] || ctest_bin=ctest
"$ctest_bin" --output-on-failure --timeout 900 "$@"
