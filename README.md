# Omega + xpmath: reproducibility artifact

Scripts, standalone studies and raw results for a case study of
[xpmath-kokkos](https://github.com/ReetBarik/xpmath-kokkos) (float-float `ff`, double-double `dd`,
...) applied to kernels of [Omega](https://github.com/E3SM-Project/Omega), the Kokkos-based ocean
component of E3SM, on JLSE (NVIDIA GB300, aarch64).

This repository is **self-contained**: a minimal standalone subset of upstream Omega (pinned at
`d70bcaa` in `pins.env`) is vendored directly under `omega/`, with the optional float-float
TEOS-10 EOS, VertMix, and Tendencies xpmath kernel commits applied directly to `omega/components/omega/`
(controlled by `-DOMEGA_ENABLE_XPMATH=ON|OFF` and `-DOMEGA_XPMATH_TIER=ff|ff_fast`).
Run `scripts/00_init_submodules.sh` after cloning to initialize and verify the pinned submodules
under `omega/`.

## Status: what has and has not been shown

| Claim | Evidence | Kind |
|---|---|---|
| TEOS-10 specific volume in float-float has relative error ~2e-15 (max 1.5e-14); double ~1e-16; float ~5e-8 | `studies/eos_study`, `results/eos_cpu`, `results/eos_gpu` | measured |
| On small specific-volume *differences* float loses 2-100% of the answer, float-float is 20-25x worse than double | `results/eos_cpu/results.md` | measured |
| EOS kernel on GB300: float-float 2.4x, fast tier 3.3x faster than double; float 29x (memory-bound) | `studies/gpu_bench`, `results/eos_gpu/timings.txt` | measured, isolated kernel, synthetic inputs |
| Float pressure-gradient error is dominated by rounding of stored heights/pressures, not by the anchor arithmetic; a wider-type anchor alone does not help | `studies/pgf_study`, `results/pgf_cpu` | measured, two-column model |
| Whole-chain float-float pressure gradient reaches ~1e-15..1e-13 m/s^2 and is 1.5-1.9x faster than double on GB300 | `studies/pgf_gpu`, `results/pgf_gpu` | measured, isolated kernel; inputs are exact values rounded once, not Omega's accumulations |
| Omega QU240 step on GB300: EOS ~26% of the step, pressure gradient ~5% | `results/omega_qu240`, `analysis/analyze_prof.py` | measured (nsys, 1 rank, 50 steady-state steps) |
| In-repo `omega/` build, EOS + VertMix + Tendencies kernels in float-float (storage stays double; 10 kernels, 52 launches/step, 59.0% of FP64 step): converted kernels 1.705x (`ff`) / 1.952x (`ff_fast`) faster cumulatively (EOS 2.08x/2.95x, VertMix 2.86x/3.05x, Tendencies 0.943x/0.961x); step 9.07 -> 6.84 ms (1.327x) and 6.46 ms (1.404x) | `results/omega_patched_tendencies/nsys`, `omega/components/omega/src/ocn/{Eos,VertMix,Tendencies}Xpmath.h` | **measured**: QU240, 1 rank, 1 GB300, nsys, 50 steady-state steps x 3 interleaved rounds |
| In-repo `omega/` build with EOS, VertMix, and Tendencies float-float kernels: OFF passes 62/62 CTests and reproduces the earlier baseline final state bitwise (1, 2, 3, 5, and 60 steps); `ff` and `ff_fast` pass 59/62 CTests (3 documented expected failures on exact-FP64-zero / `1e-12` tolerance tests) | `results/tendencies_xpmath/ctest_status.txt`, `results/tendencies_accuracy/off_vs_earlier_baseline.txt` | measured |
| Whole-model 60-step QU240 accuracy (EOS + VertMix + Tendencies): 0 NaNs/Infs in valid ocean points; `ff` sits strictly inside the FP64 `1e-13`–`1e-12` noise-control envelope on every metric, and `ff_fast` matches `noise 1e-12` on max `|dT|` (`1.761e-02 K`) and columns with `|dT| > 1e-6 K` (39 vs 41) with the same near-zero-`N2` convective-threshold sensitivity seen in EOS-only | `results/tendencies_accuracy/summary.md`, `results/omega_patched_eos/diagnosis` | measured; what it means for real science runs is **not evaluated** |
| End-to-end effect of a float-float *pressure gradient* inside Omega | Amdahl from the `studies/pgf_gpu` row | **projection, not measured** (in-repo `omega/` converts EOS, VertMix, and Tendencies kernels) |
| ... on a GPU with full-rate FP64 | - | **not done**; the float-float advantage exists because GB300 FP64 is ~1 TFLOP/s vs ~65 TFLOP/s FP32 |

Not covered: any mesh larger than QU240, more than one rank, a longer integration than 60 steps, a GPU other than GB300 (7153 cells), reductions in double-double, real-ocean
states (only a resting profile with a 0.01 K contrast was used for the pressure gradient).
Results marked "ncu" in `results/ncu` came from an agent-driven run and have not been reviewed.

## Layout

```
omega/                vendored minimal standalone Omega tree (base d70bcaa + EOS and VertMix xpmath commits) and pinned submodules
pins.env              pinned versions: Omega base SHA, submodule SHAs, xpmath commit, dependency checksums
config.sh.example     copy to config.sh (git-ignored): WORK, OMEGA_SRC (defaults to $REPO_ROOT/omega), XPMATH_ROOT, KOKKOS_ROOT
env/                  common.sh (paths), gb300.sh (modules), login_x86.sh
scripts/              numbered pipeline for Omega on the GB300 (00..16) + study build/run scripts
machines/, shim/      CIME machine definition and shims for the GB300, templated by scripts/03
configs/              omega.yml used for the QU240 profiling run
studies/              standalone re-implementations of Omega kernels:
                        smoke, eos_study (CPU), gpu_bench (GPU EOS), pgf_study (CPU), pgf_gpu (GPU)
analysis/             analyze_prof.py (nsys sqlite -> step breakdown by kernel family)
results/              raw outputs from the runs reported above (see docs/FIGURES.md)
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
| `scripts/build_studies_cpu.sh` | **ran** on the login node; rebuilt `eos_study` and `pgf_study`; `pgf_study` output identical to `results/pgf_cpu/out_built.txt`; `eos_study` table rows identical to `results/eos_cpu/results.md` |
| `scripts/00`, `01` | syntax-checked; `01` verified the five tarballs; `00` not run (checkout already existed) |
| `scripts/02..08` | syntax-checked only. They are mirrors of the commands that were run for the reported build, with paths parameterised. **Not re-run end to end.** |
| `scripts/09_profile_nsys.sh`, `build_kokkos.sh`, `build_xpmath.sh`, `run_studies_gpu.sh` | syntax-checked only. **Reconstructed**, not the original command lines (see the header of each file) |
| `scripts/build_studies_gpu.sh` | syntax-checked only; mirrors the cmake lines used for the reported builds |
| `scripts/10_ncu_omega_kernel.sh` | syntax-checked only; adapted from the script that produced `results/ncu` |

## Performance figures (no GPU needed)

```bash
python3 analysis/make_perf_figures.py        # numpy + matplotlib only; reads results/ only
```

Writes `figures/perfA_kernel_speedup`, `perfB_step_breakdown`, `perfC_speedup_vs_size` (`.png` at
300 dpi and `.pdf`) and `figures/data/perf_summary.csv` (every plotted value with its source file).
Inputs: `results/omega_patched_eos/nsys/breakdown_*_r{1,2,3}.txt`, `results/eos_gpu/timings.txt`,
`results/ncu/omegasize_micro_summary.txt`. The microbenchmark in figure C is the specific-volume
polynomial only (GB300), not Omega; the Omega numbers are QU240, 1 rank, 1 GB300, 50 steady-state
steps, 3 interleaved rounds.

## Licensing

Not decided yet. Before publishing:
- add a license for the scripts and studies in this repository;
- `omega/` contains vendored Omega/E3SM code and must carry E3SM's license notice;
- xpmath itself has two licenses, per its SPDX headers: the Kokkos wrappers
  (`include/Kokkos_xpmath/`) are Apache-2.0 WITH LLVM-exception, and the `xp/` numerics are ports of
  DDFUN under the DHB-License (modified BSD-3-Clause with a grant-back clause, section 3). This
  repository only references xpmath by commit and does not redistribute it, but the paper should
  state both. The DHB grant-back clause matters if any of this is ever proposed upstream to E3SM.
