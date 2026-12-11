# Standalone VertMix::VertMixImplicit GPU Microbenchmark

Standalone Kokkos/CUDA microbenchmark timing Omega's `VertMix::VertMixImplicit`
two-launch sequence across problem sizes `N = 1e5, 1e6, 1e7, 1e8` cell-layer
points (60 vertical layers) in `double`, `xp::FloatFloat` (`ff`), and
`xp::FloatFloatFast` (`ff_fast`).

## Kernel

Calls the exact `Scalar`-templated helpers from
`omega/components/omega/src/ocn/VertMixXpmath.h`:

1. **Launch 1a (`VertMixImplicit_TanRecon`)**: Tangential velocity
   reconstruction on edges (`VertMixXp::tanReconAccum<Scalar>`, 10 stencil
   edges per edge, matching a hexagonal MPAS/QU240 mesh).
2. **Launch 1b (`VertMixImplicit_KineticAux`)**: Kinetic energy and velocity
   divergence refresh on cells (`VertMixXp::kineticAuxInvArea<Scalar>`,
   `VertMixXp::kineticAuxEdgeFactors<Scalar>`,
   `VertMixXp::kineticAuxAccum<Scalar>`, 6 edges per cell).

All input and output views are stored as `double` (`Kokkos::LayoutRight`);
only the compute type changes. Each GPU team processes one column with
`Kokkos::TeamThreadRange(team, 60)` across the 60 vertical layers, matching
Omega's `parallelForOuter` / `parallelForInner` (`VecLength = 1` on GPU).

## Synthetic Input Generator

Deterministic smooth profiles with fixed seed `12345` (implemented on-device
in `build_state()`):

- `columns = llround(N_target / 60.0)`, actual `N = columns * 60`:
  - `1e5` -> `1667 * 60 = 100020`
  - `1e6` -> `16667 * 60 = 1000020`
  - `1e7` -> `166667 * 60 = 10000020`
  - `1e8` -> `1666667 * 60 = 100000020`
- Positive mesh metrics centered on QU240 scales:
  - `dcEdge(c) = 2.4e5 * (1 + 0.08 * sin(phi))`
  - `dvEdge(c) = 1.38564e5 * (1 + 0.08 * cos(1.13 * phi))`
  - `areaCell(c) = 4.9883e10 * (1 + 0.06 * sin(0.77 * phi))`
  - where `phi = 0.013 * c + 0.12345`.
- Periodic stencil connectivity:
  - `edgesOnEdge`: 10 neighbors at offsets `{-5, -4, -3, -2, -1, 1, 2, 3, 4, 5}` mod `columns`.
  - `edgesOnCell`: 6 neighbors at offsets `{-3, -2, -1, 0, 1, 2}` mod `columns`.
- Bounded weights and velocities (no fill values):
  - `weightsOnEdge(c, j) = (-1)^j * (0.12 + 0.05 * sin(phi + 0.41 * j))`
  - `edgeSignOnCell(c, j) = +1` for `j < 3`, `-1` for `j >= 3`
  - `normalVel(c, k) = 0.85 * sin(phi + 0.17 * k) * (1 - 0.5 * k/59) + 0.30 * cos(0.007 * c - 0.09 * k + 0.54321)`

## Build & Run (on `graceblackwell01`)

```bash
source /vast/projects/pepper_hep/rbarik_omega_run/env_omega.sh
KOKKOS=/home/rbarik/qcdl_gb300/kokkos/install/kokkos-5.1.0-gb300/Release
XPMATH=/home/rbarik/xpmath-kokkos-install-v0.4.0
cmake -S studies/vertmix_micro -B /vast/projects/pepper_hep/rbarik_omega_run/build-vertmix-micro \
  -DCMAKE_CXX_COMPILER=$KOKKOS/bin/nvcc_wrapper \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$KOKKOS;$XPMATH"
cmake --build /vast/projects/pepper_hep/rbarik_omega_run/build-vertmix-micro -j
```

Run `./bench <targetN> <reps> <do_acc>` (e.g. `./bench 1000000 20 1`).
