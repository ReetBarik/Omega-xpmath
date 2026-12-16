#!/bin/bash
# Run all six family digits audits on blackwell00 (B200 / GB200).
# Prerequisites: $WORK builds build-patched-{off,ff,ff_fast}, meshes, xpmath-install.
# Usage (on blackwell00): bash scripts/run_gb200_digits_all.sh
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/.." && pwd)
cd "$repo"
source env/common.sh
source_gpu_env
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export TMPDIR=${TMPDIR:-$WORK/tmp}
mkdir -p "$TMPDIR" "$WORK/logs" "$RUNS" \
  "$WORK/eos_digits/x86_64" \
  "$WORK/vertmix_digits" "$WORK/aux_digits" "$WORK/tendencies_digits" \
  "$WORK/vertadv_digits" "$WORK/pgrad_digits" \
  "$repo/results/GB200/"{eos,vertmix,tendencies,aux,vertadv,pgrad}_digits

LOG=$WORK/logs/digits_all_$(date +%Y%m%d_%H%M%S).log
exec > >(tee -a "$LOG") 2>&1
echo "HOST=$(hostname) ARCH=$(uname -m) WORK=$WORK MACHINE=$MACHINE"
echo "LOG=$LOG"
echo "REPO=$repo CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

# --- GPU FinalState runs ----------------------------------------------------
# EOS: 0-step pressmid for double/ff/ff_fast (GB200 builds).
cfg_eos=$repo/configs/qu240_final_state_0steps_pressmid.yml
for v in base ff ff_fast; do
  case $v in
    base)    b=$WORK/build-patched-off ;;
    ff)      b=$WORK/build-patched-ff ;;
    ff_fast) b=$WORK/build-patched-ff_fast ;;
  esac
  d=$RUNS/xd_${v}0
  if [ -e "$d/final_state.nc" ]; then
    echo "reuse $d"
  else
    echo "run EOS FinalState -> $d"
    bash "$here/11_run_variant.sh" "$b" "$cfg_eos" "$d"
  fi
done

# Other families: vertmix_digits 5-step baseline (same state policy as GB300).
cfg_vm=$repo/configs/qu240_final_state_vertmix_5steps.yml
d_vm=$RUNS/vertmix_digits_base5
if [ -e "$d_vm/final_state.nc" ]; then
  echo "reuse $d_vm"
else
  echo "run vertmix 5-step FinalState -> $d_vm"
  bash "$here/11_run_variant.sh" "$WORK/build-patched-off" "$cfg_vm" "$d_vm"
fi

# --- Build binary128 refs on this x86_64 node --------------------------------
# Prefer a gcc that supports -mlong-double-128 (IEEE binary128 long double).
# source_gpu_env may have loaded gcc/11.1.0; unload before switching.
source /usr/share/Modules/init/bash
module use /soft/modulefiles
module unload gcc 2>/dev/null || true
module load gcc/13.3.0 || module load gcc/13.1.0 || module load gcc/12.2.0
echo "g++ for refs: $(which g++) $(g++ --version | head -1)"
if ! echo 'int main(){return 0;}' | g++ -mlong-double-128 -x c++ - -o /tmp/t128_$$ 2>/dev/null; then
  echo "ERROR: g++ does not accept -mlong-double-128" >&2
  exit 1
fi
rm -f /tmp/t128_$$
# Sanity: long double must be binary128 (digits==113)
cat > /tmp/digits_check_$$.cpp <<'EOF'
#include <limits>
#include <cstdio>
int main() {
  int d = (int)std::numeric_limits<long double>::digits;
  std::printf("long_double_digits=%d\n", d);
  return d == 113 ? 0 : 1;
}
EOF
g++ -O0 -std=c++17 -mlong-double-128 /tmp/digits_check_$$.cpp -o /tmp/digits_check_$$
/tmp/digits_check_$$ || { echo "ERROR: -mlong-double-128 did not yield digits==113" >&2; exit 1; }
rm -f /tmp/digits_check_$$ /tmp/digits_check_$$.cpp

# EOS: __float128 + libquadmath (build_ref.sh loads login_x86.sh for x86_64)
bash "$repo/studies/eos_digits/build_ref.sh" "$OMEGA_SRC" "$WORK/eos_digits/x86_64"

INC="-I$XPMATH_ROOT/include -I$OMEGA_SRC/components/omega/src/ocn"
CXXFLAGS="-O3 -std=c++17 -ffp-contract=off -mlong-double-128"
for fam in vertmix aux tendencies vertadv pgrad; do
  out=$WORK/${fam}_digits/${fam}_digits_ref
  if [ -x "$out" ]; then
    echo "reuse ref $out"
  else
    echo "build $out"
    g++ $CXXFLAGS $INC "$repo/studies/${fam}_digits/${fam}_digits_ref.cpp" -o "$out"
  fi
done

# --- Python venv with netCDF4 -----------------------------------------------
VENV=${VENV:-$WORK/venv_digits}
if [ ! -x "$VENV/bin/python" ]; then
  python3 -m venv "$VENV"
  "$VENV/bin/pip" install -U pip wheel
  "$VENV/bin/pip" install numpy netCDF4
fi
PY=$VENV/bin/python
$PY -c 'import netCDF4,numpy; print("netCDF4",netCDF4.__version__,"numpy",numpy.__version__)'

MESH=${MESH_FILE:-$MESH_DIR/OmegaMesh.nc}
STATE=$d_vm/final_state.nc
export REPO_ROOT="$repo"

# --- stage1: EOS -------------------------------------------------------------
echo "==== stage1 eos ===="
if [ -f "$WORK/eos_digits/eos_digits.npz" ]; then
  echo "reuse $WORK/eos_digits/eos_digits.npz"
else
  $PY "$repo/studies/eos_digits/stage1_eos_digits.py" \
    --runs double=$RUNS/xd_base0 ff=$RUNS/xd_ff0 ff_fast=$RUNS/xd_ff_fast0 \
    --mesh "$MESH" --ref "$WORK/eos_digits/x86_64/eos_digits_ref" \
    --out "$WORK/eos_digits/eos_digits.npz"
fi
$PY "$repo/studies/eos_digits/eos_digits_report.py" \
  --npz "$WORK/eos_digits/eos_digits.npz" \
  --outdir "$repo/results/GB200/eos_digits"
# Compact summary table from CSV
$PY - <<'PY'
import csv, os
repo = os.environ["REPO_ROOT"]
csv_path = os.path.join(repo, "results/GB200/eos_digits/eos_digits_summary.csv")
out = os.path.join(repo, "results/GB200/eos_digits/summary.txt")
rows = list(csv.DictReader(open(csv_path)))
by_q = {}
for r in rows:
    by_q.setdefault(r["quantity"], {})[r["type"]] = r
lines = [
    f"npz: {os.environ['WORK']}/eos_digits/eos_digits.npz",
    "Quantity                     | FP64 med |   ff med | ff_fast med | nonfin",
]
total_nf = 0
for q, tiers in by_q.items():
    nf = sum(int(tiers[t]["n_nonfinite"]) for t in ("double", "ff", "ff_fast"))
    total_nf += nf
    lines.append(
        f"{q:28s} | {float(tiers['double']['median']):8.2f} | "
        f"{float(tiers['ff']['median']):8.2f} | {float(tiers['ff_fast']['median']):11.2f} | {nf:6d}"
    )
lines.insert(1, f"total_nonfinite={total_nf}")
text = "\n".join(lines) + "\n"
open(out, "w").write(text)
print(text)
PY

# --- stage1: vertmix ---------------------------------------------------------
echo "==== stage1 vertmix ===="
if [ -f "$WORK/vertmix_digits/vertmix_digits.npz" ]; then
  echo "reuse $WORK/vertmix_digits/vertmix_digits.npz"
else
  $PY "$repo/studies/vertmix_digits/stage1_vertmix_digits.py" \
    --state "$STATE" --mesh "$MESH" \
    --ref "$WORK/vertmix_digits/vertmix_digits_ref" \
    --out "$WORK/vertmix_digits/vertmix_digits.npz"
fi
$PY "$repo/studies/vertmix_digits/vertmix_digits_report.py" \
  --npz "$WORK/vertmix_digits/vertmix_digits.npz" \
  --outdir "$repo/results/GB200/vertmix_digits"
# Copy meta next to npz into results (report writes checks.json + csv)
cp -f "$WORK/vertmix_digits/vertmix_digits_meta.json" "$repo/results/GB200/vertmix_digits/"
$PY - <<'PY'
import csv, os
repo = os.environ["REPO_ROOT"]
csv_path = os.path.join(repo, "results/GB200/vertmix_digits/vertmix_digits_summary.csv")
out = os.path.join(repo, "results/GB200/vertmix_digits/summary.txt")
rows = list(csv.DictReader(open(csv_path)))
by_q = {}
for r in rows:
    by_q.setdefault(r["quantity"], {})[r["type"]] = r
lines = [
    f"npz: {os.environ['WORK']}/vertmix_digits/vertmix_digits.npz",
    "Quantity                     | FP64 med |   ff med | ff_fast med | nonfin",
]
total_nf = 0
for q, tiers in by_q.items():
    nf = sum(int(tiers[t]["n_nonfinite"]) for t in ("double", "ff", "ff_fast"))
    total_nf += nf
    lines.append(
        f"{q:28s} | {float(tiers['double']['median']):8.2f} | "
        f"{float(tiers['ff']['median']):8.2f} | {float(tiers['ff_fast']['median']):11.2f} | {nf:6d}"
    )
lines.insert(1, f"total_nonfinite={total_nf}")
text = "\n".join(lines) + "\n"
open(out, "w").write(text)
print(text)
PY

# --- stage1: aux / tendencies / vertadv / pgrad ------------------------------
# CLI differs: aux/vertadv/pgrad use --npz-path + --out-dir;
# tendencies writes npz into --out-dir (gitignored name; keep under $WORK).
run_family_npz_path() {
  local fam=$1
  echo "==== stage1 $fam ===="
  local out_dir=$repo/results/GB200/${fam}_digits
  local work_dir=$WORK/${fam}_digits
  mkdir -p "$out_dir" "$work_dir/scratch"
  if [ -f "$work_dir/${fam}_digits.npz" ] && [ -f "$out_dir/${fam}_digits_meta.json" ]; then
    echo "reuse $work_dir/${fam}_digits.npz"
    return 0
  fi
  $PY "$repo/studies/${fam}_digits/stage1_${fam}_digits.py" \
    --state "$STATE" --mesh "$MESH" \
    --ref "$work_dir/${fam}_digits_ref" \
    --scratch "$work_dir/scratch" \
    --out-dir "$out_dir" \
    --npz-path "$work_dir/${fam}_digits.npz" \
    | tee "$out_dir/summary.txt"
}

run_family_tendencies() {
  local fam=tendencies
  echo "==== stage1 $fam ===="
  local work_dir=$WORK/${fam}_digits
  local out_dir=$repo/results/GB200/${fam}_digits
  mkdir -p "$out_dir" "$work_dir/scratch"
  if [ -f "$work_dir/${fam}_digits.npz" ] && [ -f "$out_dir/${fam}_digits_meta.json" ]; then
    echo "reuse $work_dir/${fam}_digits.npz"
    return 0
  fi
  # stage1 writes both npz and meta into --out-dir; use $WORK then copy meta/summary
  $PY "$repo/studies/${fam}_digits/stage1_${fam}_digits.py" \
    --state "$STATE" --mesh "$MESH" \
    --ref "$work_dir/${fam}_digits_ref" \
    --scratch "$work_dir/scratch" \
    --out-dir "$work_dir" \
    | tee "$out_dir/summary.txt"
  cp -f "$work_dir/${fam}_digits_meta.json" "$out_dir/"
}

run_family_npz_path aux
run_family_tendencies
run_family_npz_path vertadv
run_family_npz_path pgrad

# --- Pass check: 0 non-finite across families --------------------------------
$PY - <<'PY'
import csv, json, os, sys
repo = os.environ["REPO_ROOT"]
work = os.environ["WORK"]
failures = []

def nf_from_csv(path):
    rows = list(csv.DictReader(open(path)))
    return sum(int(r["n_nonfinite"]) for r in rows)

def nf_from_meta_tiers(path, key="tiers"):
    meta = json.load(open(path))
    total = 0
    for q, info in meta.get("quantities", {}).items():
        buckets = info.get(key) or info.get("types") or {}
        for t, tt in buckets.items():
            total += int(tt.get("non_finite") or tt.get("nonfinite") or 0)
    return total

checks = [
    ("eos", nf_from_csv(os.path.join(repo, "results/GB200/eos_digits/eos_digits_summary.csv"))),
    ("vertmix", nf_from_csv(os.path.join(repo, "results/GB200/vertmix_digits/vertmix_digits_summary.csv"))),
    ("aux", nf_from_meta_tiers(os.path.join(repo, "results/GB200/aux_digits/aux_digits_meta.json"), "tiers")),
    ("tendencies", nf_from_meta_tiers(os.path.join(repo, "results/GB200/tendencies_digits/tendencies_digits_meta.json"), "tiers")),
    ("vertadv", nf_from_meta_tiers(os.path.join(repo, "results/GB200/vertadv_digits/vertadv_digits_meta.json"), "types")),
    ("pgrad", nf_from_meta_tiers(os.path.join(repo, "results/GB200/pgrad_digits/pgrad_digits_meta.json"), "types")),
]
print("\n===== PASS CHECK =====")
for fam, nf in checks:
    status = "PASS" if nf == 0 else "FAIL"
    print(f"{fam:12s} total_nonfinite={nf}  {status}")
    if nf != 0:
        failures.append(fam)
npz_paths = {
    "eos": f"{work}/eos_digits/eos_digits.npz",
    "vertmix": f"{work}/vertmix_digits/vertmix_digits.npz",
    "aux": f"{work}/aux_digits/aux_digits.npz",
    "tendencies": f"{work}/tendencies_digits/tendencies_digits.npz",
    "vertadv": f"{work}/vertadv_digits/vertadv_digits.npz",
    "pgrad": f"{work}/pgrad_digits/pgrad_digits.npz",
}
print("npz paths:")
for fam, p in npz_paths.items():
    print(f"  {fam}: {p} exists={os.path.isfile(p)}")
if failures:
    print("FAIL families:", failures)
    sys.exit(1)
print("ALL FAMILIES: 0 non-finite")
PY

echo "DONE LOG=$LOG"
