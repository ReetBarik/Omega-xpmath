# Whole-chain float-float PGF column scan on GB300 (graceblackwell01)

Nothing under the Omega checkout was modified.

Files
- `pgf_scan.hpp`   per-edge scan, ONE type `T` for storage and arithmetic; same body is instantiated on GPU (float, double, xp::FloatFloat, xp::FloatFloatFast) and on host (binary128 `long double`) for the reference.
- `teos_full.hpp`  TEOS-10 SV + 3 analytic derivatives (Eos.h `calcSpecVolAndDerivsAtPoint`), templated; `teos10_ab_coeffs.inc` generated from Eos.h.
- `host_ref.cpp`   plain g++: quad synthetic states, quad reference tendencies, round-once export (double, float hi/lo).
- `pgf_bench.cpp`  Kokkos CUDA driver (accuracy, timing, probes). `analyze_acc.py`, `analyze_perf.py`, `sass_stats.py` post-process `out/`.
- Build: `ssh graceblackwell01 bash build_gpu.sh` (cmake needs `LD_LIBRARY_PATH=` after loading gcc/11.2.0).
- Run: `PGF_PEAK=1 ./build/pgf_bench N M reps mults accfile doProbe [variant]`; e.g. `./build/pgf_bench 32 4096 20 3,24,73,244 "" 1`.
- Raw results: `out/acc_N*.txt` (per-edge errors), `out/perf_N*_run*.txt` (3 launches each), `out/*_tables.txt`, `out/pgf_bench.sass`, `out/resource_usage.txt`, `out/sass_stats.txt`.
