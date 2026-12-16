# Environment for the JLSE Blackwell B200 nodes (x86_64 + sm_100). Source on the GPU node.
# shellcheck shell=bash
_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -z "${_OMEGA_XPMATH_COMMON_LOADED:-}" ]; then
  # shellcheck source=/dev/null
  source "$_here/common.sh" || return 1
fi

# Module pins for this machine (scripts that re-load modules use these).
export GCC_MODULE=${GCC_MODULE:-gcc/11.1.0}
export CUDA_MODULE=${CUDA_MODULE:-cuda/13.3.1}
export CMAKE_MODULE=${CMAKE_MODULE:-cmake/4.5.0}
export CIME_MACHINE=${CIME_MACHINE:-gb200}
export KOKKOS_ARCH=${KOKKOS_ARCH:-BLACKWELL100}
export CMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES:-100}
export CUDA_ROOT=${CUDA_ROOT:-/soft/compilers/cuda/cuda-13.3.1}
export CMAKE_BIN=${CMAKE_BIN:-/soft/buildtools/cmake/4.5.0/bin}

source /usr/share/Modules/init/bash
module use /soft/modulefiles
# Prefer our own MPICH in $DEPS (same protocol as GB300). System mpich CUDA modules vary by node.
module load "$GCC_MODULE" "$CUDA_MODULE"

export MPI_ROOT="$DEPS"
export PATH="$PYSHIM:$DEPS/bin:$CUDA_ROOT/bin:$PATH"
export LD_LIBRARY_PATH="$DEPS/lib:${LD_LIBRARY_PATH:-}"

if [ "$(uname -m)" != "x86_64" ]; then
  echo "env/gb200.sh: warning: this is $(uname -m), not x86_64; B200 builds/runs here will not work" >&2
fi
