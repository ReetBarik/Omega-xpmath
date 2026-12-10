#!/bin/bash
# Three 0-step QU240 runs (baseline, ff, ff_fast) with PressureMid added to the FinalState stream, for the
# precise-digits study (studies/eos_digits). Run on the GPU node (seconds each, 1 rank / 1 GPU).
#   scripts/16_run_eos_digits_0steps.sh
# New run directories $RUNS/xd_base0, xd_ff0, xd_ff_fast0 (existing runs are not touched).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/../env/gb300.sh"
cfg="$REPO_ROOT/configs/qu240_final_state_0steps_pressmid.yml"
for v in base ff ff_fast; do
  case $v in
    base)    b=$WORK/build-gb300-release ;;
    ff)      b=$WORK/build-patched-ff ;;
    ff_fast) b=$WORK/build-patched-ff_fast ;;
  esac
  d=$RUNS/xd_${v}0
  [ ! -e "$d" ] || { echo "refusing to overwrite $d" >&2; exit 1; }
  bash "$here/11_run_variant.sh" "$b" "$cfg" "$d"
done
