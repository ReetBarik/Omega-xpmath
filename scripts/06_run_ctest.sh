#!/bin/bash
# Run Omega's CTests on the GPU node. usage: scripts/06_run_ctest.sh [ctest args...]
# Reported result: 62/62 passed (~165 s) with the default Release build. Needs the meshes
# linked into the build tree: run scripts/07_get_meshes.sh first.
set -euo pipefail
source "$(dirname "$0")/../env/gb300.sh"
cd "$OMEGA_BUILD"
source ./omega_env.sh
strip_gcc_ld
rm -f test/logs/*.log
/soft/buildtools/cmake/4.4.3/bin/ctest --output-on-failure --timeout 900 "$@"
