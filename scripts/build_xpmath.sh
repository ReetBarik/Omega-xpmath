#!/bin/bash
# Clone xpmath-kokkos at the pinned commit and install it into $XPMATH_ROOT.
#
# STATUS: RECONSTRUCTED. The reported results used an existing install of this commit
# (v0.4.0). xpmath is header-only, so the install is only the headers plus CMake config files;
# check xpmath-kokkos's own README for its current install options (tests/benchmarks may need to
# be switched off). Its CMake config requires Kokkos >= 5.1 (find_dependency(Kokkos 5.1)), so
# KOKKOS_ROOT must point at a Kokkos install: run scripts/build_kokkos.sh first.
set -euo pipefail
source "$(dirname "$0")/../env/common.sh"
source_gpu_env
module load "$CMAKE_MODULE"
mkdir -p "$WORK/src" && cd "$WORK/src"
[ -d xpmath-kokkos/.git ] || git clone "$XPMATH_REPO_URL" xpmath-kokkos
cd xpmath-kokkos
git fetch origin 2>/dev/null || true
git checkout --detach "$XPMATH_COMMIT"
env -u LD_LIBRARY_PATH bash -c "
  source /usr/share/Modules/init/bash; module use /soft/modulefiles
  module load '$GCC_MODULE' '$CUDA_MODULE' '$CMAKE_MODULE'
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH='$KOKKOS_ROOT' \
        -DCMAKE_CXX_COMPILER='$KOKKOS_ROOT/bin/nvcc_wrapper' -DCMAKE_INSTALL_PREFIX='$XPMATH_ROOT'
  cmake --build build -j$BUILD_JOBS && cmake --install build"
