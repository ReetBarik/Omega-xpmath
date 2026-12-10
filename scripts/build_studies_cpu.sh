#!/bin/bash
# Build the CPU-only accuracy studies (no Kokkos, no GPU): eos_study and pgf_study, plus the host
# reference test of the GPU pressure-gradient code. Uses only the xp/ headers of XPMATH_ROOT.
# Run on x86_64 (login node, env/login_x86.sh) or aarch64; on aarch64 there is no quadmath.h.
#
# eos_study needs GSW-C (in the Omega checkout, for the cross-check) and libquadmath.
# STATUS: eos_study/pgf_study compile lines follow studies/pgf_study/README.md (g++, -std=c++20,
# -ffp-contract=off, -lquadmath); the eos_study line is reconstructed (it was built as
# 'g++ -std=c++17 -lquadmath' with GSW-C compiled as plain C).
set -euo pipefail
source "$(dirname "$0")/../env/common.sh"
if [ "$(uname -m)" = x86_64 ]; then source "$REPO_ROOT/env/login_x86.sh"; fi
out=$WORK/build-studies/cpu; mkdir -p "$out"
XPINC=$XPMATH_ROOT/include
GSW=$OMEGA_SRC/components/omega/external/GSW-C

# --- pgf_study: two-column FV pressure-gradient model, types double/float/ff/dd/quad -----------
g++ -std=c++20 -O2 -ffp-contract=off -I"$XPINC" "$REPO_ROOT/studies/pgf_study/pgf_study.cpp" \
    -o "$out/pgf_study" -lquadmath
echo "built $out/pgf_study"

# --- eos_study: TEOS-10 polynomial in double/float/ff/dd/quad, cross-checked with GSW-C ---------
mkdir -p "$out/gsw"
for f in gsw_oceanographic_toolbox gsw_saar; do
  gcc -O2 -I"$GSW" -c "$GSW/$f.c" -o "$out/gsw/$f.o"
done
g++ -std=c++17 -O2 -ffp-contract=off -I"$XPINC" -I"$GSW" -I"$REPO_ROOT/studies/eos_study" \
    "$REPO_ROOT/studies/eos_study/eos_study.cpp" "$out/gsw/"*.o -o "$out/eos_study" -lquadmath -lm
echo "built $out/eos_study"
