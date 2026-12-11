#!/bin/bash
# Initialize all pinned submodules under omega/ (including EKAT's nested Kokkos)
# over HTTPS and verify every SHA against pins.env.
set -euo pipefail
source "$(dirname "$0")/../env/common.sh"

cd "$REPO_ROOT"

git -c url."https://github.com/".insteadOf=git@github.com: \
    submodule update --init --recursive

fail=0
for e in "${OMEGA_SUBMODULES[@]}"; do
  p=${e%%:*}; want=${e##*:}; got=$(git -C "$p" rev-parse HEAD)
  if [ "$got" != "$want" ]; then
    echo "MISMATCH $p: have $got want $want" >&2
    fail=1
  fi
done
got=$(git -C "$EKAT_KOKKOS_PATH" rev-parse HEAD)
if [ "$got" != "$EKAT_KOKKOS_SHA" ]; then
  echo "MISMATCH $EKAT_KOKKOS_PATH: have $got want $EKAT_KOKKOS_SHA" >&2
  fail=1
fi
[ "$fail" = 0 ] || exit 1
echo "All 8 pinned submodules under omega/ verified against pins.env"
