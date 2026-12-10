#!/bin/bash
# Configure + build the patched Omega worktree for one variant, in its own build directory under $WORK.
#   scripts/12_build_patched.sh off|ff|ff_fast
# off     : patched source, OMEGA_ENABLE_XPMATH=OFF  -> $WORK/build-patched-off
# ff      : OMEGA_ENABLE_XPMATH=ON, tier ff          -> $WORK/build-patched-ff
# ff_fast : OMEGA_ENABLE_XPMATH=ON, tier ff_fast     -> $WORK/build-patched-ff_fast
# Uses 04_configure_omega.sh / 05_build_omega.sh with OMEGA_SRC / OMEGA_BUILD overridden from the
# environment. PATCHED_SRC defaults to the worktree /vast/projects/pepper_hep/Omega-wt-xpmath.
# The log goes to $WORK/build-patched-<variant>.log. Run on the GPU node.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
v=${1:?off|ff|ff_fast}
source "$here/../env/common.sh"
export OMEGA_SRC=${PATCHED_SRC:-/vast/projects/pepper_hep/Omega-wt-xpmath}
export OMEGA_BUILD=$WORK/build-patched-$v
export BUILD_JOBS=${BUILD_JOBS:-32}
case $v in
  off)     export OMEGA_EXTRA_CMAKE_ARGS="-DOMEGA_ENABLE_XPMATH=OFF" ;;
  ff)      export OMEGA_EXTRA_CMAKE_ARGS="-DOMEGA_ENABLE_XPMATH=ON -DOMEGA_XPMATH_ROOT=$XPMATH_ROOT -DOMEGA_XPMATH_TIER=ff" ;;
  ff_fast) export OMEGA_EXTRA_CMAKE_ARGS="-DOMEGA_ENABLE_XPMATH=ON -DOMEGA_XPMATH_ROOT=$XPMATH_ROOT -DOMEGA_XPMATH_TIER=ff_fast" ;;
  *) echo "unknown variant $v" >&2; exit 2 ;;
esac
{
  echo "== $v: configure $(date)"; bash "$here/04_configure_omega.sh"
  echo "== $v: build $(date)";     bash "$here/05_build_omega.sh"
  echo "== $v: done $(date)"
} > "$WORK/build-patched-$v.log" 2>&1
