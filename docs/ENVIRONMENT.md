# Environment notes (JLSE, as measured)

## Machines
| Role | Node | Notes |
|---|---|---|
| CPU-only studies, edits | `jlselogin7` (x86_64) | no GPU, no `nvcc` on PATH. A binary built here does **not** run on the GB300 (`Exec format error`). |
| GPU runs (GB300) | `graceblackwell01` (aarch64, 72 cores, 1x GB300, compute capability 10.3 = sm_103, 252 GB, driver 615.71) | reported GB300 GPU numbers. `graceblackwell00` refused ssh when first tried. |
| GPU runs (B200) | `blackwell00` (x86_64, 8x NVIDIA B200, compute capability 10.0 = sm_100) | `MACHINE=gb200` in `config.sh`; separate `$WORK` tree from GB300. Use 1 MPI rank = 1 GPU. |

Set `MACHINE=gb300` or `MACHINE=gb200` in `config.sh`; scripts load `env/${MACHINE}.sh`.

## Toolchain actually used on the GB300
- `gcc/11.2.0`, `cuda/13.3.1` (nvcc 13.3.73), `cmake/4.4.3` via `module use /soft/modulefiles`.
- Kokkos 5.1.0: Omega's in-tree copy (EKAT's `extern/kokkos`, pinned in `pins.env`) and a separate
  install for the standalone studies. Both target `BLACKWELL103`.
- xpmath-kokkos at the commit in `pins.env`.

## Toolchain on blackwell00 (B200)
- `gcc/11.1.0` (11.2.0 is not on this node), `cuda/13.3.1` (nvcc 13.3.73), `cmake/4.5.0`
  (4.4.3 is not on this node) via `module use /soft/modulefiles`.
- Kokkos arch: `BLACKWELL100` / `CMAKE_CUDA_ARCHITECTURES=100` (sm_100). Confirmed present in
  Kokkos 5.1.0 (`Kokkos_ARCH_BLACKWELL100`).
- Same pinned Omega / xpmath / dep versions as GB300; rebuild deps under the B200 `$WORK` (x86_64).

## Things that broke, and the workaround kept in the scripts
| Problem | Workaround |
|---|---|
| `module load mpich/4.3.0-cuda-gcc` fails at run time (needs `libsframe.so.1`, `libcudart.so.12`) | build our own MPICH 4.3.0 (non-CUDA) into `$DEPS` (`scripts/02_build_deps.sh`) |
| Omega's default passes GPU pointers to MPI; our MPICH is not CUDA-aware, EOS test segfaulted on 2 ranks | configure with `-DOMEGA_MPI_ON_DEVICE=OFF` |
| default `gcc` is 7.5 and picks no C++20; CMake silently selects `/usr/bin/c++` | pass the compilers explicitly |
| cmake 4.4.3 fails with `gcc/11.2.0`'s `libstdc++` on `LD_LIBRARY_PATH` | `env -u LD_LIBRARY_PATH cmake ...` / `strip_gcc_ld` |
| CIME needs Python >= 3.9, system `python` is 3.6 | `python3` shim to `/usr/bin/python3.12` (`scripts/03_setup_machine.sh`) |
| Omega's run/CTest scripts pass `--` to `mpiexec`; hydra rejects it | `mpiexec_nodash` shim |
| NetCDF failed to link PnetCDF | build PnetCDF with `-fPIC` |
| ParMETIS install omits `libmetis.a`, `metis.h` | copied by hand in `02_build_deps.sh` |
| no NetCDF-Fortran / PnetCDF Fortran bindings | `-DPIO_ENABLE_FORTRAN=OFF` (Omega's I/O is C++) |
| no `quadmath.h` on aarch64 | host references use `long double`, which is IEEE binary128 on aarch64 |

## Side effects to know about
- `scripts/03_setup_machine.sh` links `~/.cime` to `$WORK/cime_user` if `~/.cime` does not exist.
  That affects any other CIME work you do from the same account.
- Nothing in these scripts submits batch jobs or ssh-es; run them on a node you hold.
- The vendored `omega/` source tree is never modified by the build/run scripts; all builds go out-of-source under `$WORK`.
- Machine definitions live in `machines/` (`config_machines.xml.in`, `gb300_gnugpu.cmake`,
  `gb200_gnugpu.cmake`) and are templated into `$WORK/cime_user` by `scripts/03_setup_machine.sh`.
- Submodules under `omega/` are initialized and SHA-verified over HTTPS by `scripts/00_init_submodules.sh`.

## Meshes
Only three Omega-format meshes were available from the server `ci/get-meshes.sh` uses:
QU240 (7153 cells x 60 layers), a 2562-cell sphere (1 layer) and a 2304-cell planar mesh. All
profiling used QU240. Larger MPAS meshes exist but are grid-only; converting them to Omega format
needs Polaris' `convert_mpaso_ic_to_omega.py`, which was not available.
