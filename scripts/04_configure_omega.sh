#!/bin/bash
# Configure standalone Omega for the active MACHINE (CUDA + Kokkos arch from the machine macro).
# Mirrors the configure command that was used for the reported results.
#
# -DOMEGA_MPI_ON_DEVICE=OFF  : our MPICH is not CUDA-aware; Omega's default of passing GPU pointers
#                              to MPI segfaulted EOS_TEST with 2 ranks.
# -DPIO_ENABLE_FORTRAN=OFF   : no NetCDF-Fortran / PnetCDF-Fortran here; Omega only needs C++ I/O.
# -DCMAKE_POLICY_VERSION_MINIMUM=3.5 : needed for the bundled third-party projects with cmake 4.x.
set -euo pipefail
source "$(dirname "$0")/../env/common.sh"
source_gpu_env
module load "$CMAKE_MODULE"
mkdir -p "$OMEGA_BUILD"

# cmake 4.x breaks with the gcc module's libstdc++: run it without that LD_LIBRARY_PATH entry.
env -u LD_LIBRARY_PATH bash -c "
  source /usr/share/Modules/init/bash; module use /soft/modulefiles
  module load '$GCC_MODULE' '$CUDA_MODULE' '$CMAKE_MODULE'
  export PATH='$PYSHIM':'$DEPS/bin':\$PATH
  cmake -S '$OMEGA_SRC/components/omega' -B '$OMEGA_BUILD' \
    -DOMEGA_BUILD_TYPE=Release -DOMEGA_ARCH=CUDA \
    -DOMEGA_CIME_MACHINE='$CIME_MACHINE' -DOMEGA_CIME_COMPILER=gnugpu \
    -DOMEGA_METIS_ROOT='$DEPS' -DOMEGA_PARMETIS_ROOT='$DEPS' \
    -DOMEGA_BUILD_TEST=ON -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DPIO_ENABLE_FORTRAN=OFF -DOMEGA_MPI_ON_DEVICE=OFF ${OMEGA_EXTRA_CMAKE_ARGS:-} -Wno-dev"
