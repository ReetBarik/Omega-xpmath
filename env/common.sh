# Source this from every script: loads pins.env and config.sh and derives paths.
# shellcheck shell=bash
_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export REPO_ROOT="$(cd "$_here/.." && pwd)"

# OMEGA_SRC / OMEGA_BUILD from the calling environment win over config.sh and the default below,
# so several source trees / build directories can coexist (e.g. OMEGA_BUILD=$WORK/build-patched-ff).
_omega_src_env=${OMEGA_SRC:-}; _omega_build_env=${OMEGA_BUILD:-}

# shellcheck source=/dev/null
source "$REPO_ROOT/pins.env"
if [ -f "$REPO_ROOT/config.sh" ]; then
  # shellcheck source=/dev/null
  source "$REPO_ROOT/config.sh"
else
  echo "env/common.sh: $REPO_ROOT/config.sh not found; copy config.sh.example to config.sh and edit it" >&2
  return 1 2>/dev/null || exit 1
fi

export OMEGA_SRC="${_omega_src_env:-${OMEGA_SRC:-$REPO_ROOT/omega}}"

# Derived locations (all under $WORK except the source checkout and installs)
export DEPS="$WORK/deps/install"           # MPICH, PnetCDF, HDF5, NetCDF-C, ParMETIS (aarch64)
export DEPS_SRC="$WORK/deps/src"
export DEPS_BUILD="$WORK/deps/build"
export PYSHIM="$WORK/pyshim"               # python3 >= 3.9, mpiexec_nodash, cmake_nold
export CIME_USER="$WORK/cime_user"         # machine definition for the GB300 node
export OMEGA_BUILD="${_omega_build_env:-$WORK/build-gb300-release}"
export MESH_DIR="$WORK/meshes"
export RUNS="$WORK/runs"
export RESULTS_OUT="$WORK/results_out"     # fresh measurements go here, not into results/

# CUDA toolkit root for ncu/nsys (the module puts nvcc on PATH but not always these)
export CUDA_ROOT=${CUDA_ROOT:-/soft/compilers/cuda/cuda-13.3.1}

# Remove gcc/11.2.0's lib64 from LD_LIBRARY_PATH. cmake 4.4.3 and several binaries on this
# system need the (newer) system libstdc++; the gcc module's older one breaks them.
strip_gcc_ld() {
  LD_LIBRARY_PATH="$(echo "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | grep -v '/gcc/11.2.0' | paste -sd:)"
  export LD_LIBRARY_PATH
}
