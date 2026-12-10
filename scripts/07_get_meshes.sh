#!/bin/bash
# Download Omega's three test meshes into $MESH_DIR (via Omega's own helper) and link them
# into the build tree's test/ directory, which is where the CTests look for them.
#   OmegaMesh.nc       = QU240 (7153 cells, 60 layers): the only mesh with a real initial state
#                        that we used for profiling
#   OmegaSphereMesh.nc, OmegaPlanarMesh.nc = test meshes (2562 cells / 2304 cells)
# No larger Omega-format mesh was available from the same server when this was assembled.
set -euo pipefail
source "$(dirname "$0")/../env/common.sh"
bash "$OMEGA_SRC/components/omega/ci/get-meshes.sh" "$MESH_DIR"
if [ -d "$OMEGA_BUILD/test" ]; then
  for m in OmegaMesh.nc OmegaSphereMesh.nc OmegaPlanarMesh.nc; do
    ln -sf "$MESH_DIR/$m" "$OMEGA_BUILD/test/$m"
  done
  echo "linked meshes into $OMEGA_BUILD/test"
fi
