#!/bin/bash
# Build and install the Kokkos used by the standalone studies (NOT the in-tree one omega.exe uses).
#
# STATUS: RECONSTRUCTED, UNTESTED. The Kokkos install used for the reported results
# (kokkos-5.1.0, BLACKWELL103, CUDA 13.3.73, Serial+CUDA) was built earlier in another project and
# its configure line was not kept. The options below are inferred from its installed
# KokkosConfigCommon.cmake. If you already have a Kokkos 5.1 install for your GPU, skip this and
# set KOKKOS_ROOT in config.sh. For another GPU change KOKKOS_ARCH (e.g. AMPERE80, BLACKWELL100).
set -euo pipefail
source "$(dirname "$0")/../env/gb300.sh"
module load cmake/4.4.3
KOKKOS_ARCH=${KOKKOS_ARCH:-BLACKWELL103}
mkdir -p "$WORK/src" && cd "$WORK/src"
[ -f "kokkos-$KOKKOS_VERSION.tar.gz" ] || curl -fsSL -o "kokkos-$KOKKOS_VERSION.tar.gz" "$KOKKOS_URL"
rm -rf "kokkos-$KOKKOS_VERSION"; tar xzf "kokkos-$KOKKOS_VERSION.tar.gz"
cd "kokkos-$KOKKOS_VERSION"
env -u LD_LIBRARY_PATH bash -c "
  source /usr/share/Modules/init/bash; module use /soft/modulefiles; module load gcc/11.2.0 cuda/13.3.1 cmake/4.4.3
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=20 \
    -DCMAKE_CXX_COMPILER=\$PWD/bin/nvcc_wrapper -DCMAKE_INSTALL_PREFIX='$KOKKOS_ROOT' \
    -DKokkos_ENABLE_CUDA=ON -DKokkos_ENABLE_CUDA_LAMBDA=ON -DKokkos_ENABLE_SERIAL=ON \
    -DKokkos_ARCH_${KOKKOS_ARCH}=ON
  cmake --build build -j$BUILD_JOBS && cmake --install build"
