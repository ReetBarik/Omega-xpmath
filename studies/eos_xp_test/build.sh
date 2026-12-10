#!/bin/bash
# Build and run the host test of EosXpmath.h (login node, g++ 13.3 with libquadmath; x86_64 is fine, no GPU).
#   studies/eos_xp_test/build.sh [Omega worktree] [out dir]
# Headers come from the Omega worktree (EosXpmath.h, Eos.h) and XPMATH_ROOT; nothing is copied.
set -euo pipefail
source "$(dirname "$0")/../../env/login_x86.sh"
here=$(cd "$(dirname "$0")" && pwd)
wt=${1:-/vast/projects/pepper_hep/Omega-wt-xpmath}
out=${2:-$WORK/eos_xp_test}
ocn=$wt/components/omega/src/ocn
mkdir -p "$out"
python3 "$here/extract_eos_ref.py" "$ocn/Eos.h" "$out/eos_ref.hpp"
# -ffp-contract=off: the Real reference and the quad reference must not be fused differently
g++ -std=gnu++17 -O2 -ffp-contract=off -DXPMATH_ENABLE_DIAGNOSTICS=0 -DOMEGA_XPMATH_TIER_FF=1 \
    -I"$out" -I"$ocn" -I"$XPMATH_ROOT/include" "$here/test.cpp" -o "$out/eos_xp_test" -lquadmath
"$out/eos_xp_test" | tee "$out/eos_xp_test.txt"
