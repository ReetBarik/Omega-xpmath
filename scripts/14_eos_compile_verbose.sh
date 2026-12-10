#!/bin/bash
# Show the exact nvcc command for Eos.cpp in a build directory and re-run it with -Xptxas -v
# (per-kernel registers / spills) into a scratch object. usage: 14_eos_compile_verbose.sh <build-dir> <out-prefix>
# Run on the GPU node. Does not modify the build directory's outputs (touching Eos.cpp only forces a rebuild
# of that one object; the object is rebuilt identically).
set -euo pipefail
source "$(dirname "$0")/../env/gb300.sh"
b=$1; out=$2
cd "$b"; source ./omega_env.sh; strip_gcc_ld
src=$(grep '^CMAKE_HOME_DIRECTORY' CMakeCache.txt | cut -d= -f2)/src/ocn/Eos.cpp
touch "$src"
make -C src VERBOSE=1 ocn/Eos.cpp.o > "$out.make.log" 2>&1 || { tail "$out.make.log"; exit 1; }
grep -m1 -E "nvcc.* -c .*ocn/Eos.cpp" "$out.make.log" | sed 's/^ *//' > "$out.cmd"
echo "command line saved to $out.cmd:"; cat "$out.cmd"
