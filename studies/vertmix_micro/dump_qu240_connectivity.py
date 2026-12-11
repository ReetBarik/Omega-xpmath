#!/usr/bin/env python3
"""Dump QU240 connectivity arrays from OmegaMesh.nc to a flat binary file
for studies/vertmix_micro/bench.cpp.

Binary format (little-endian int32):
  Header (4 x int32): NCells, NEdges, MaxEdges, MaxEdges2
  nEdgesOnCell  [NCells]            (int32)
  EdgesOnCell   [NCells * MaxEdges] (int32, 0-based; inactive slots = 0)
  nEdgesOnEdge  [NEdges]            (int32)
  EdgesOnEdge   [NEdges * MaxEdges2](int32, 0-based; inactive slots = 0)
  CellsOnEdge   [NEdges * 2]        (int32, 0-based; boundary slot = -1)
"""
import struct
import sys
from pathlib import Path
import netCDF4 as nc
import numpy as np


def main():
    in_nc = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
        "/vast/projects/pepper_hep/rbarik_omega_run/meshes/OmegaMesh.nc"
    )
    out_bin = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(
        "/vast/projects/pepper_hep/rbarik_omega_run/vertmix_micro_mesh.bin"
    )

    ds = nc.Dataset(in_nc)
    nCells = len(ds.dimensions["NCells"])
    nEdges = len(ds.dimensions["NEdges"])
    maxEdges = len(ds.dimensions["MaxEdges"])
    maxEdges2 = len(ds.dimensions["MaxEdges2"])

    nEOC = np.asarray(ds.variables["nEdgesOnCell"][:], dtype=np.int32)
    eoc = np.asarray(ds.variables["EdgesOnCell"][:], dtype=np.int32) - 1
    nEOE = np.asarray(ds.variables["nEdgesOnEdge"][:], dtype=np.int32)
    eoe = np.asarray(ds.variables["EdgesOnEdge"][:], dtype=np.int32) - 1
    coe = np.asarray(ds.variables["CellsOnEdge"][:], dtype=np.int32) - 1

    # Validate active entries and zero-out inactive sentinel slots
    for c in range(nCells):
        k = int(nEOC[c])
        assert 1 <= k <= maxEdges
        active = eoc[c, :k]
        assert np.all((active >= 0) & (active < nEdges)), f"bad eoc at cell {c}"
        if k < maxEdges:
            eoc[c, k:] = 0

    for e in range(nEdges):
        k = int(nEOE[e])
        assert 0 <= k <= maxEdges2
        if k > 0:
            active = eoe[e, :k]
            # Handle any sentinel >= nEdges or < 0 (boundary edges in MPAS)
            bad = (active < 0) | (active >= nEdges)
            if np.any(bad):
                # Compact valid entries
                valid = active[~bad]
                nEOE[e] = len(valid)
                eoe[e, :len(valid)] = valid
                eoe[e, len(valid):] = 0
        if nEOE[e] < maxEdges2:
            eoe[e, nEOE[e]:] = 0

    # CellsOnEdge: 0 in NetCDF means boundary -> -1 after subtracting 1
    coe = np.where((coe >= 0) & (coe < nCells), coe, -1).astype(np.int32)

    out_bin.parent.mkdir(parents=True, exist_ok=True)
    with open(out_bin, "wb") as f:
        f.write(struct.pack("<4i", nCells, nEdges, maxEdges, maxEdges2))
        f.write(nEOC.tobytes())
        f.write(eoc.tobytes())
        f.write(nEOE.tobytes())
        f.write(eoe.tobytes())
        f.write(coe.tobytes())

    print(
        f"wrote {out_bin}: NCells={nCells}, NEdges={nEdges}, "
        f"MaxEdges={maxEdges}, MaxEdges2={maxEdges2}, "
        f"mean(nEOC)={nEOC.mean():.2f}, mean(nEOE)={nEOE.mean():.2f}"
    )


if __name__ == "__main__":
    main()
