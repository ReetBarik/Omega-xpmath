# Standalone VertMix::VertMixImplicit GPU Microbenchmark (Real QU240 Connectivity)

Standalone Kokkos/CUDA microbenchmark timing Omega's full `VertMix::VertMixImplicit`
two-launch sequence across problem sizes `N = 1e5, 1e6, 1e7, 1e8` cell-layer
points (60 vertical layers) in `double`, `xp::FloatFloat` (`ff`), and
`xp::FloatFloatFast` (`ff_fast`), using the real QU240 unstructured connectivity
from `OmegaMesh.nc`.

## Kernel

Calls the exact `Scalar`-templated helpers from
`omega/components/omega/src/ocn/VertMixXpmath.h`:

1. **Launch 1 (`VertMixImplicit_TanRecon`)**: Tangential velocity
   reconstruction on `NEdges` edges (`VertMixXp::tanReconAccum<Scalar>`,
   variable `NEdgesOnEdge` up to `MaxEdges2 = 12`, mean 9.75 on QU240).
2. **Launch 2 (`computeKineticAuxForBottomDrag`)**: Kinetic energy and velocity
   divergence refresh on `NCells` cells (`VertMixXp::kineticAuxInvArea<Scalar>`,
   `VertMixXp::kineticAuxEdgeFactors<Scalar>`,
   `VertMixXp::kineticAuxAccum<Scalar>`, variable `NEdgesOnCell` up to
   `MaxEdges = 6`, mean 6.00 on QU240). This is the bottom-drag kinetic-aux
   refresh inside `VertMix::VertMixImplicit` (`VertMix.cpp` lines 1089–1164);
   both launches have `Scalar`-templated xpmath implementations in
   `VertMixXpmath.h` and together account for the 2 launches/step reported in
   the nsys breakdown for `OMEGA::VertMix::VertMixImplicit`.

All views use Omega's `Kokkos::LayoutRight` and `double` storage (`int` for
connectivity). Team launches use `OMEGA_TEAMSIZE = 64` with
`Kokkos::TeamThreadRange(team, 60)`, matching `OmegaKokkosHiPar.h` on GPU.
A diagnostic `omega_baseline_scratch` timing also measures Omega's `#else`
FP64 `KineticAuxVars::computeVarsOnCell` path (which uses `TeamScratch` and
loops `J` outside `TeamThreadRange`).

## Real QU240 Connectivity & Synthetic Fields

`dump_qu240_connectivity.py` reads `nEdgesOnCell`, `EdgesOnCell`,
`nEdgesOnEdge`, `EdgesOnEdge`, and `CellsOnEdge` from `OmegaMesh.nc`
(`NCells = 7153`, `NEdges = 22403`, ratio `NEdges/NCells = 3.132`,
`MaxEdges = 6`, `MaxEdges2 = 12`) and writes a 0-based flat binary file
(`$WORK/vertmix_micro_mesh.bin`).

For each target `N` (`columns = llround(N_target / 60.0)`, `N = columns * 60`):
- `NCells = columns`, `NEdges = llround(NCells * 22403.0 / 7153.0)`:
  - `1e5` -> `NCells = 1667`, `NEdges = 5221`, `N = 100020`
  - `1e6` -> `NCells = 16667`, `NEdges = 52201`, `N = 1000020`
  - `1e7` -> `NCells = 166667`, `NEdges = 521996`, `N = 10000020`
  - `1e8` -> `NCells = 1666667`, `NEdges = 5219955`, `N = 100000020`
- Connectivity is tiled in exact 7,153-cell / 22,403-edge QU240 blocks
  (`tile * 22403 + baseIdx`, modulo `NEdges` only on the partial trailing tile
  or when `NCells < 7153`).
- Field values (`normalVel`, `weightsOnEdge`, `edgeSignOnCell`, `areaCell`,
  `dcEdge`, `dvEdge`) remain deterministic smooth synthetic profiles with fixed
  seed `12345` and no fill values.

## Regular-Stencil Ablation Mode (`--regular` / `--edge-ratio`)

To separate the effect of the edge-to-cell ratio (`NEdges/NCells = 3.132`) from
irregular QU240 connectivity (Arm C vs. Arm B), pass `--regular` (default
`--edge-ratio 22403/7153 ~= 3.132`, or a custom ratio via `--edge-ratio <r>`):

- `NCells = llround(N_target / 60.0)`, `N = NCells * 60` (same `N` definition
  across Arms A, B, and C).
- `NEdges = llround(NCells * edgeRatio)` (with default `22403/7153`, exact same
  `NEdges` as QU240 mode: `5221`, `52201`, `521996`, `5219955`).
- Fixed stencil widths matching a hexagonal mesh: `NEdgesOnEdge(e) = 10` for all
  `e`, `NEdgesOnCell(c) = 6` for all `c`.
- **Edge-to-edge indices (`edgesOnEdge`)**: for each edge `e in [0, NEdges)` and
  neighbor `j in [0, 10)` with `off10 = {-5, -4, -3, -2, -1, 1, 2, 3, 4, 5}`:
  `je = ((e + off10[j]) % NEdges + NEdges) % NEdges`.
- **Cell-to-edge indices (`edgesOnCell`)**: each cell `c in [0, NCells)` maps
  proportionally into the edge array at `base_e = (c * NEdges) / NCells`, and
  for `j in [0, 6)` with `off6 = {-3, -2, -1, 0, 1, 2}`:
  `je = ((base_e + off6[j]) % NEdges + NEdges) % NEdges`. When `edgeRatio = 1`,
  `base_e = c` and both stencils reduce identically to Arm A.
- Field profiles (`areaCell`, `dcEdge`, `dvEdge`, `weightsOnEdge`,
  `edgeSignOnCell`, `normalVel`) use the exact same deterministic formulas as
  QU240 mode.

## Build & Run (on `graceblackwell01`)

```bash
source /vast/projects/pepper_hep/rbarik_omega_run/env_omega.sh
export PATH=/soft/buildtools/cmake/3.22.1/bin:$PATH
KOKKOS=/home/rbarik/qcdl_gb300/kokkos/install/kokkos-5.1.0-gb300/Release
XPMATH=/home/rbarik/xpmath-kokkos-install-v0.4.0

/vast/projects/pepper_hep/rbarik_omega_run/venv/bin/python3 \
  studies/vertmix_micro/dump_qu240_connectivity.py

cmake -S studies/vertmix_micro -B /vast/projects/pepper_hep/rbarik_omega_run/build-vertmix-micro \
  -DCMAKE_CXX_COMPILER=$KOKKOS/bin/nvcc_wrapper \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$KOKKOS;$XPMATH"
cmake --build /vast/projects/pepper_hep/rbarik_omega_run/build-vertmix-micro -j
```

Run `./bench <targetN> <reps> <do_acc> [mesh.bin]` for real QU240 connectivity,
or `./bench <targetN> <reps> <do_acc> --regular [--edge-ratio <ratio>]` for
regular-stencil ablation mode (default ratio `22403/7153 ~= 3.132`).
