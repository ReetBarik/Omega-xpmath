# Omega + xpmath: reproducibility artifact

Scripts, standalone studies and raw results for a case study of
[xpmath-kokkos](https://github.com/ReetBarik/xpmath-kokkos) (float-float `ff`, double-double `dd`,
...) applied to kernels of [Omega](https://github.com/E3SM-Project/Omega), the Kokkos-based ocean
component of E3SM, on JLSE (NVIDIA GB300, aarch64).

This repository is **self-contained**: a minimal standalone subset of upstream Omega (pinned at
`d70bcaa` in `pins.env`) is vendored directly under `omega/`, with the optional float-float
TEOS-10 EOS, VertMix, Tendencies, AuxiliaryState, VertAdv, and PressureGrad xpmath kernel commits
applied directly to `omega/components/omega/`
(controlled by `-DOMEGA_ENABLE_XPMATH=ON|OFF` and `-DOMEGA_XPMATH_TIER=ff|ff_fast`).
Run `scripts/00_init_submodules.sh` after cloning to initialize and verify the pinned submodules
under `omega/`.

## Status: what has and has not been shown

| Claim | Evidence | Kind |
|---|---|---|
| TEOS-10 specific volume in float-float has relative error ~2e-15 (max 1.5e-14); double ~1e-16; float ~5e-8 | `studies/eos_study`, `results/GB300/eos_cpu`, `results/GB300/eos_gpu` | measured |
| On small specific-volume *differences* float loses 2-100% of the answer, float-float is 20-25x worse than double | `results/GB300/eos_cpu/results.md` | measured |
| EOS kernel on GB300: float-float 2.4x, fast tier 3.3x faster than double; float 29x (memory-bound) | `studies/gpu_bench`, `results/GB300/eos_gpu/timings.txt` | measured, isolated kernel, synthetic inputs |
| Float pressure-gradient error is dominated by rounding of stored heights/pressures, not by the anchor arithmetic; a wider-type anchor alone does not help | `studies/pgf_study`, `results/GB300/pgf_cpu` | measured, two-column model |
| Whole-chain float-float pressure gradient reaches ~1e-15..1e-13 m/s^2 and is 1.5-1.9x faster than double on GB300 | `studies/pgf_gpu`, `results/GB300/pgf_gpu` | measured, isolated kernel; inputs are exact values rounded once, not Omega's accumulations |
| Omega QU240 step on GB300: EOS ~26% of the step, pressure gradient ~5% | `results/GB300/omega_qu240`, `analysis/analyze_prof.py` | measured (nsys, 1 rank, 50 steady-state steps) |
| In-repo `omega/` build, all 6 converted families in float-float (storage stays double; 24 functions, 83 launches/step, 89.5% of GPU busy / 78.8% of FP64 step): converted kernels 1.556x (`ff`) / 1.733x (`ff_fast`) faster cumulatively (EOS 2.08x/2.95x, VertMix 2.86x/3.06x, Tendencies 0.943x/0.960x, AuxiliaryState 1.305x/1.356x, VertAdv 1.407x/1.469x, PressureGrad 1.004x/1.087x); step 9.07 -> 6.51 ms (1.393x) and 6.05 ms (1.500x) | `results/GB300/omega_patched_pgrad/nsys`, `omega/components/omega/src/ocn/{Eos,VertMix,Tendencies,AuxiliaryState,VertAdv,PGrad}Xpmath.h` | **measured**: QU240, 1 rank, 1 GB300, nsys, 50 steady-state steps x 3 interleaved rounds |
| In-repo `omega/` build with all 6 families in float-float: OFF passes 62/62 CTests and reproduces the earlier baseline final state bitwise (1, 2, 3, 5, and 60 steps); `ff` and `ff_fast` pass 58/62 CTests (3 documented Tendencies failures + 2 waived tight FP64-epsilon tolerances in `PGRAD_TEST`; `PGRAD_SINGLE_PRECISION_TEST` passes) | `results/GB300/pgrad_xpmath/ctest_status.txt`, `results/GB300/pgrad_accuracy/off_vs_earlier_baseline.txt` | measured |
| Whole-model 60-step QU240 accuracy (all 6 families): 0 NaNs/Infs in valid ocean points; `ff` sits strictly inside the FP64 `1e-13`–`1e-12` noise-control envelope on every metric (`15 / 1 / 1.665e-03 K / 1 flip`), and `ff_fast` (`37 / 4 / 1.761e-02 K / 3 flips`) matches `noise 1e-12` on max `|dT|` (`1.761e-02 K`) with fewer columns > `1e-6 K` than `noise 1e-12` (37 vs 41) | `results/GB300/pgrad_accuracy/summary.md`, `results/GB300/omega_patched_eos/diagnosis` | measured; what it means for longer / real science runs is **not evaluated** |
| Binary128 arithmetic precision audit across all 59 output quantities of the 24 converted functions: 0 non-finite outputs across FP64, `ff`, and `ff_fast` | `results/GB300/{eos,vertmix,tendencies,aux,vertadv,pgrad}_digits`, `figures/GB300/digits_boxplot.png` | measured vs IEEE binary128 (`long double` on aarch64) |
| ... on a GPU with full-rate FP64 | - | **not done**; the float-float advantage exists because GB300 FP64 is ~1 TFLOP/s vs ~65 TFLOP/s FP32 |

Not covered: any mesh larger than QU240, more than one rank, a longer integration than 60 steps, a GPU other than GB300 (7153 cells), reductions in double-double, real-ocean
states (only a resting profile with a 0.01 K contrast was used for the pressure gradient).
Results marked "ncu" in `results/GB300/ncu` came from an agent-driven run and have not been reviewed.

## Layout

```
omega/                vendored minimal standalone Omega tree (base d70bcaa + EOS and VertMix xpmath commits) and pinned submodules
pins.env              pinned versions: Omega base SHA, submodule SHAs, xpmath commit, dependency checksums
config.sh.example     copy to config.sh (git-ignored): WORK, OMEGA_SRC (defaults to $REPO_ROOT/omega), XPMATH_ROOT, KOKKOS_ROOT
env/                  common.sh (paths), gb300.sh / gb200.sh (modules), login_x86.sh
scripts/              numbered pipeline for Omega (00..16) + study build/run scripts; MACHINE selects platform
machines/, shim/      CIME machine definitions (gb300 + gb200) and shims, templated by scripts/03
configs/              omega.yml used for the QU240 profiling run
studies/              standalone re-implementations of Omega kernels:
                        smoke, eos_study (CPU), gpu_bench (GPU EOS), pgf_study (CPU), pgf_gpu (GPU)
analysis/             analyze_prof.py (nsys sqlite -> step breakdown by kernel family)
results/GB300/        GB300 raw outputs (results/GB200/ placeholder; see docs/FIGURES.md)
figures/GB300/        regenerated GB300 figures (figures/GB200/ placeholder)
docs/                 ENVIRONMENT.md (what broke and why), FIGURES.md (planned figures and data)
```

## Reproducing

All steps assume you hold the node you run on; nothing here submits jobs or ssh-es.

```bash
cp config.sh.example config.sh && $EDITOR config.sh

# CPU-only studies (login node, no GPU)
scripts/build_studies_cpu.sh                    # eos_study, pgf_study -> $WORK/build-studies/cpu

# GPU studies (on a GB300 node)
scripts/build_kokkos.sh; scripts/build_xpmath.sh   # or point KOKKOS_ROOT/XPMATH_ROOT at existing installs
scripts/build_studies_gpu.sh                    # smoke, gpu_bench, pgf_gpu
scripts/run_studies_gpu.sh all                  # raw output -> $RESULTS_OUT

# Real Omega on the GB300 (vendored under omega/; EOS + VertMix xpmath optional via CMake)
scripts/00_init_submodules.sh
scripts/01_fetch_dep_sources.sh                 # ParMETIS tarball must be supplied by hand
scripts/02_build_deps.sh
scripts/03_setup_machine.sh
scripts/04_configure_omega.sh && scripts/05_build_omega.sh
scripts/07_get_meshes.sh && scripts/06_run_ctest.sh
scripts/08_run_qu240.sh && scripts/09_profile_nsys.sh
# Or build OFF / ff / ff_fast variants directly:
scripts/12_build_patched.sh off && scripts/12_build_patched.sh ff && scripts/12_build_patched.sh ff_fast
```

Fresh measurements are written to `$RESULTS_OUT` (default `$WORK/results_out`), never over `results/`.

## What was actually verified when this repository was assembled

| Item | Verification |
|---|---|
| Pinned Omega SHA, 7 submodule SHAs, EKAT's Kokkos SHA | checked against the existing checkout: all match |
| Dependency tarball checksums | recomputed from the tarballs used for the build: all match |
| `machines/config_machines.xml.in`, macro, shims | templating reproduces the files used for the reported build byte for byte |
| `scripts/build_studies_cpu.sh` | **ran** on the login node; rebuilt `eos_study` and `pgf_study`; `pgf_study` output identical to `results/GB300/pgf_cpu/out_built.txt`; `eos_study` table rows identical to `results/GB300/eos_cpu/results.md` |
| `scripts/00`, `01` | syntax-checked; `01` verified the five tarballs; `00` not run (checkout already existed) |
| `scripts/02..08` | syntax-checked only. They are mirrors of the commands that were run for the reported build, with paths parameterised. **Not re-run end to end.** |
| `scripts/09_profile_nsys.sh`, `build_kokkos.sh`, `build_xpmath.sh`, `run_studies_gpu.sh` | syntax-checked only. **Reconstructed**, not the original command lines (see the header of each file) |
| `scripts/build_studies_gpu.sh` | syntax-checked only; mirrors the cmake lines used for the reported builds |
| `scripts/10_ncu_omega_kernel.sh` | syntax-checked only; adapted from the script that produced `results/GB300/ncu` |

## Performance figures (no GPU needed)

```bash
python3 analysis/make_perf_figures.py --results results/GB300 --out figures/GB300
# numpy + matplotlib only; reads results/GB300 only
```

Writes `figures/GB300/perfA_kernel_speedup`, `perfB_step_breakdown`, `perfC_speedup_vs_size` (`.png` at
300 dpi and `.pdf`) and `figures/GB300/data/perf_summary.csv` (every plotted value with its source file).
Inputs: `results/GB300/omega_patched_pgrad/nsys/breakdown_*_r{1,2,3}.txt`, `results/GB300/eos_gpu/timings.txt`,
`results/GB300/vertmix_micro/timings.txt`. The microbenchmarks in figure C are isolated kernels (GB300),
not Omega; the Omega numbers are QU240, 1 rank, 1 GB300, 50 steady-state steps, 3 interleaved rounds.

## Licensing

Not decided yet. Before publishing:
- add a license for the scripts and studies in this repository;
- `omega/` contains vendored Omega/E3SM code and must carry E3SM's license notice;
- xpmath itself has two licenses, per its SPDX headers: the Kokkos wrappers
  (`include/Kokkos_xpmath/`) are Apache-2.0 WITH LLVM-exception, and the `xp/` numerics are ports of
  DDFUN under the DHB-License (modified BSD-3-Clause with a grant-back clause, section 3). This
  repository only references xpmath by commit and does not redistribute it, but the paper should
  state both. The DHB grant-back clause matters if any of this is ever proposed upstream to E3SM.
