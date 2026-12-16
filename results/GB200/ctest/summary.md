# GB200 / blackwell00 CTest (Omega patched builds)

- Node: `blackwell00` (x86_64), 8× NVIDIA B200, compute capability 10.0 (`sm_100`)
- Modules: `gcc/11.1.0`, `cuda/13.3.1`, `cmake/4.5.0`
- Kokkos arch: `BLACKWELL100` / `CMAKE_CUDA_ARCHITECTURES=100`
- Work tree: `/vast/projects/pepper_hep/rbarik_omega_run_gb200`
- Builds: `build-patched-off`, `build-patched-ff`, `build-patched-ff_fast`
- Protocol: 1 MPI rank = 1 GPU (same as GB300)

| Variant | Result | Notes |
|---|---|---|
| off | 62/62 pass | full pass |
| ff | 58/62 | same 4 known FP64-exact failures as GB300 |
| ff_fast | 58/62 | same 4 known FP64-exact failures as GB300 |

Known failures (ff / ff_fast): `TEND_PLANE_TEST`, `TEND_SPHERE_TEST`, `TENDENCIES_TEST`, `PGRAD_TEST`.
`PGRAD_SINGLE_PRECISION_TEST` passes.
