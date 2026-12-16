# Planned figures and the data behind them

`results/GB300/` holds the raw GB300 outputs measured so far (`results/GB200/` is a
placeholder). A figure should be a script in `analysis/` that reads only files under
`results/GB300/` (so it runs without a GPU) and writes into `figures/GB300/`.

| # | Figure | Data | State |
|---|---|---|---|
| F1 | EOS specific-volume error by precision (double, float, float-float, double-double), distribution and max | `results/GB300/eos_cpu/results.md` (CPU, 203k points); `results/GB300/eos_gpu/accuracy_1e7.txt` (GPU) | data exists |
| F2 | EOS error on small specific-volume *differences* (the quantity the pressure gradient uses) | `results/GB300/eos_cpu/results.md` | data exists |
| F3 | EOS kernel time per point vs N on the GB300, by variant; speedup vs double | `results/GB300/eos_gpu/timings.txt` | data exists |
| F4 | Float error vs depth and floor gradient in the pressure-gradient model; stored-state vs arithmetic error | `results/GB300/pgf_cpu/`, `results/GB300/pgf_gpu/acc_*` | data exists |
| F5 | Pressure-gradient scan time per edge vs size, by variant; speedup vs double | `results/GB300/pgf_gpu/perf_*` | data exists |
| F6 | Omega QU240 step breakdown by kernel family (stacked bar) | `results/GB300/omega_qu240/` and an nsys run (`scripts/09_profile_nsys.sh`) | partial: nsys database was not kept |
| F7 | Amdahl bound on end-to-end step speedup from converting the EOS (1 vs 3 kernels), the pressure gradient, both | derived from F3, F5, F6 | **projection only** |
| F8 | ncu: limiter per EOS / pressure-gradient kernel, Omega vs microbenchmark | `results/GB300/ncu/` | data produced by an unreviewed agent run; check before use |
| F9 | Measured step time of an xpmath-enabled `omega.exe` (built from `omega/`, all 6 families) vs the projection in F7 | `results/GB300/omega_patched_pgrad/nsys/`, `analysis/make_perf_figures.py` | data exists |
| F10 | Same kernels on an FP64-rich GPU (A100) showing where float-float loses | needs an A100 run | **not started** |

Label F7 as a projection wherever it appears: it assumes the real Omega kernels behave like the
microbenchmarks, and that the two EOS kernels not covered by the microbenchmark speed up as much as
the one that is.
