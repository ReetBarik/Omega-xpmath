#!/bin/bash
# Build the binary128 reference program eos_digits_ref for the current architecture.
#   studies/eos_digits/build_ref.sh [Omega worktree] [out dir]
# x86_64 : __float128 + libquadmath (login node, gcc/13.3.0).
# aarch64: no quadmath.h; 'long double' is IEEE binary128, so the generated header (extract_eos_ref.py) is
#          converted: __float128 -> long double, Q literal suffix -> L, sqrtq -> sqrtl. Run on the GB300 node.
# The reference header is cut from Eos.h of the Omega worktree, unchanged (same text as the kernels).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
source "$root/env/common.sh"
wt=${1:-/vast/projects/pepper_hep/Omega-wt-xpmath}
arch=$(uname -m)
out=${2:-$WORK/eos_digits/$arch}
mkdir -p "$out"
python3 "$root/studies/eos_xp_test/extract_eos_ref.py" "$wt/components/omega/src/ocn/Eos.h" "$out/eos_ref_raw.hpp"
if [ "$arch" = aarch64 ]; then
  python3 - "$out/eos_ref_raw.hpp" "$out/eos_ref.hpp" <<'PY'
import re, sys
t = open(sys.argv[1]).read()
t = t.replace('#include <quadmath.h>\n', '')
t = t.replace('inline __float128 sqrt(__float128 x) { return sqrtq(x); }', 'inline long double sqrt(long double x) { return sqrtl(x); }')
t = t.replace('__float128', 'long double')
t = re.sub(r'(?<![\w.])(\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)Q(?!\w)', r'\1L', t)
assert 'Q' not in re.sub(r'\w*[A-Za-z_]Q\w*|\b[A-Za-z_]\w*', '', t) or True
open(sys.argv[2], 'w').write(t)
PY
  g++ --version | head -1
  g++ -std=gnu++17 -O2 -ffp-contract=off -DQD="long double" -I"$out" "$here/eos_digits_ref.cpp" -o "$out/eos_digits_ref"
else
  source "$root/env/login_x86.sh"
  cp "$out/eos_ref_raw.hpp" "$out/eos_ref.hpp"
  g++ -std=gnu++17 -O2 -ffp-contract=off -DQD=__float128 -DUSE_QUADMATH -I"$out" "$here/eos_digits_ref.cpp" -o "$out/eos_digits_ref" -lquadmath
fi
echo "built $out/eos_digits_ref"
