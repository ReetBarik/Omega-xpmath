#!/bin/bash
# Clone upstream Omega at the pinned commit, check out only the submodules Omega needs,
# verify every SHA against pins.env, and (optionally) apply patches/*.patch.
#
#   APPLY_PATCH=1 scripts/00_fetch_omega.sh     # apply patches/*.patch after checkout
#
# Uses HTTPS for all submodules (the URLs in .gitmodules are SSH). Does not touch any other
# E3SM submodule. Needs network access.
set -euo pipefail
source "$(dirname "$0")/../env/common.sh"

if [ ! -d "$OMEGA_SRC/.git" ]; then
  mkdir -p "$(dirname "$OMEGA_SRC")"
  git clone "$OMEGA_REPO_URL" "$OMEGA_SRC"
fi
cd "$OMEGA_SRC"

cur=$(git rev-parse HEAD)
if [ "$cur" != "$OMEGA_SHA" ]; then
  if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "00_fetch_omega: $OMEGA_SRC has tracked modifications and is at $cur, not $OMEGA_SHA; refusing to move it" >&2
    exit 1
  fi
  git fetch origin "$OMEGA_SHA" 2>/dev/null || git fetch origin
  git checkout --detach "$OMEGA_SHA"
fi

paths=()
for e in "${OMEGA_SUBMODULES[@]}"; do paths+=("${e%%:*}"); done
git -c url."https://github.com/".insteadOf=git@github.com: \
    -c protocol.file.allow=never \
    submodule update --init --depth=1 "${paths[@]}"
# EKAT's nested Kokkos
git -C externals/ekat -c url."https://github.com/".insteadOf=git@github.com: \
    submodule update --init --depth=1 extern/kokkos

fail=0
for e in "${OMEGA_SUBMODULES[@]}"; do
  p=${e%%:*}; want=${e##*:}; got=$(git -C "$p" rev-parse HEAD)
  if [ "$got" != "$want" ]; then echo "MISMATCH $p: have $got want $want" >&2; fail=1; fi
done
got=$(git -C "$EKAT_KOKKOS_PATH" rev-parse HEAD)
[ "$got" = "$EKAT_KOKKOS_SHA" ] || { echo "MISMATCH $EKAT_KOKKOS_PATH: have $got want $EKAT_KOKKOS_SHA" >&2; fail=1; }
[ "$fail" = 0 ] || exit 1
echo "Omega $OMEGA_SHA and all pinned submodules verified in $OMEGA_SRC"

if [ "${APPLY_PATCH:-0}" = 1 ]; then
  shopt -s nullglob
  for p in "$REPO_ROOT"/patches/*.patch; do
    echo "applying $p"
    git apply --check "$p" && git apply "$p"
  done
fi
