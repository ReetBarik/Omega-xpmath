#!/bin/bash
# Download source tarballs for the libraries built by 02_build_deps.sh and verify their sha256
# against pins.env. Existing, correct tarballs are kept. Needs network access.
#
# ParMETIS 4.0.3: no working public URL was found when this repo was assembled (the obvious
# GitHub-tag and glaros.dtc.umn.edu URLs returned 404). Place parmetis-4.0.3.tar.gz in
# $DEPS_SRC yourself (e.g. from the Karypis Lab site); it is checked against PARMETIS_SHA256.
set -euo pipefail
source "$(dirname "$0")/../env/common.sh"
mkdir -p "$DEPS_SRC"; cd "$DEPS_SRC"

fetch() { # file url sha256
  local f=$1 u=$2 s=$3
  if [ -f "$f" ] && [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$s" ]; then echo "ok   $f"; return; fi
  if [ -z "$u" ]; then echo "MISSING $f (no URL; place it in $DEPS_SRC)" >&2; return 1; fi
  curl -fsSL --retry 4 -o "$f.part" "$u" && mv "$f.part" "$f"
  [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$s" ] || { echo "BAD CHECKSUM $f" >&2; return 1; }
  echo "got  $f"
}
rc=0
fetch "mpich-$MPICH_VERSION.tar.gz"     "$MPICH_URL"   "$MPICH_SHA256"   || rc=1
fetch "pnetcdf-$PNETCDF_VERSION.tar.gz" "$PNETCDF_URL" "$PNETCDF_SHA256" || rc=1
fetch "hdf5-$HDF5_VERSION.tar.gz"       "$HDF5_URL"    "$HDF5_SHA256"    || rc=1
# The GitHub archive is named v4.9.2.tar.gz and unpacks to netcdf-c-4.9.2/
fetch "netcdf-c-$NETCDF_VERSION.tar.gz" "$NETCDF_URL"  "$NETCDF_SHA256"  || rc=1
fetch "parmetis-$PARMETIS_VERSION.tar.gz" ""           "$PARMETIS_SHA256" || rc=1
exit $rc
