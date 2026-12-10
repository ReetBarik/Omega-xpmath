# Environment for the JLSE GB300 nodes (aarch64 Grace + Blackwell sm_103). Source on the GPU node.
# shellcheck shell=bash
_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "$_here/common.sh" || return 1

source /usr/share/Modules/init/bash
module use /soft/modulefiles
# NOTE: do not load mpich/4.3.0-cuda-gcc: on the nodes we used it needs libsframe.so.1 and
# libcudart.so.12, which are not present. We build our own MPICH 4.3.0 (non-CUDA) into $DEPS.
module load gcc/11.2.0 cuda/13.3.1

export MPI_ROOT="$DEPS"
export PATH="$PYSHIM:$DEPS/bin:$CUDA_ROOT/bin:$PATH"   # python3 shim first: CIME needs Python >= 3.9
export LD_LIBRARY_PATH="$DEPS/lib:${LD_LIBRARY_PATH:-}"

if [ "$(uname -m)" != "aarch64" ]; then
  echo "env/gb300.sh: warning: this is $(uname -m), not aarch64; GPU builds/runs here will not work" >&2
fi
