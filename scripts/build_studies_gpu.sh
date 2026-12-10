#!/bin/bash
# Build the GPU studies (smoke test, EOS benchmark, pressure-gradient benchmark) natively on the
# GB300 node, against KOKKOS_ROOT (Kokkos 5.1, CUDA) and XPMATH_ROOT.
#   scripts/build_studies_gpu.sh [smoke|gpu_bench|pgf_gpu ...]     (default: all three)
# Mirrors the cmake lines used for the reported results.
#   * the C++ compiler is Kokkos's nvcc_wrapper; gcc is passed explicitly (default gcc is 7.5)
#   * cmake 4.4.3 runs with LD_LIBRARY_PATH unset (gcc/11.2.0's libstdc++ breaks it)
#   * aarch64 has no quadmath.h: the host references use 'long double', which is IEEE binary128 there
set -euo pipefail
source "$(dirname "$0")/../env/gb300.sh"
module load cmake/4.4.3
which=("$@"); [ ${#which[@]} -gt 0 ] || which=(smoke gpu_bench pgf_gpu)
GCC=$(command -v gcc); GXX=$(command -v g++)
for s in "${which[@]}"; do
  src=$REPO_ROOT/studies/$s; bld=$WORK/build-studies/$s
  extra=()
  [ "$s" != smoke ] && extra=(-DHOST_CXX="$GXX")
  env -u LD_LIBRARY_PATH "$(command -v cmake)" -S "$src" -B "$bld" -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER="$GCC" -DCMAKE_CXX_COMPILER="$KOKKOS_ROOT/bin/nvcc_wrapper" \
      "${extra[@]}" -DCMAKE_PREFIX_PATH="$KOKKOS_ROOT;$XPMATH_ROOT"
  env -u LD_LIBRARY_PATH "$(command -v cmake)" --build "$bld" -j"$BUILD_JOBS"
  echo "built $s -> $bld"
done
