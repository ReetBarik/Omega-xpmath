#!/bin/bash
# Recompile Eos.cpp of a build directory with -Xptxas -v into a scratch object and save the per-kernel
# register / spill report (demangled) plus the exact flags nvcc_wrapper passes to nvcc.
# usage: 15_eos_ptxas.sh <variant-tag> <build-dir> <out-dir>      (needs 14_eos_compile_verbose.sh first, for <out-dir>/<tag>.cmd)
set -euo pipefail
source "$(dirname "$0")/../env/gb300.sh"
tag=$1; b=$2; out=$3
cd "$b"; source ./omega_env.sh; strip_gcc_ld
cmd=$(cat "$out/$tag.cmd")
cmd=$(echo "$cmd" | sed -E 's/ -MD -MT [^ ]+ -MF [^ ]+//; s# -o [^ ]+Eos.cpp.o # -o '"$out/$tag"'_scratch.o #; s# -O -std=c\+\+20# -Xptxas -v -O -std=c++20#')
NVCC_WRAPPER_SHOW_COMMANDS_BEING_RUN=1 bash -c "$cmd" > "$out/$tag.ptxas.raw" 2>&1
grep -E "^nvcc|nvcc " "$out/$tag.ptxas.raw" | grep -v "^ptxas" | head -3 > "$out/$tag.nvcc_final.txt" || true
# pair each "Compiling entry function" with its Used N registers / spill lines
python3 - "$out/$tag.ptxas.raw" > "$out/$tag.ptxas.txt" <<'PY'
import re, subprocess, sys
txt = open(sys.argv[1]).read().split("\n")
cur = None
for l in txt:
    m = re.search(r"Compiling entry function '([^']+)'", l)
    if m: cur = m.group(1); continue
    m = re.search(r"Used (\d+) registers", l)
    if m and cur:
        dem = subprocess.run(["c++filt", cur], capture_output=True, text=True).stdout.strip()
        sp = next((x for x in txt[txt.index(l) - 3: txt.index(l) + 1] if "spill" in x), "")
        print("%s regs | %s | %s" % (m.group(1), sp.strip().replace("ptxas info    : ", ""), dem[:200]))
        cur = None
PY
rm -f "$out/${tag}_scratch.o"
echo "$tag: $(wc -l < "$out/$tag.ptxas.txt") entry functions"
