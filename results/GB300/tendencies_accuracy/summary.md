# Whole-Model Accuracy Check: EOS + VertMix + Tendencies (QU240)

- **Repo / commit:** `dev/xpmath-kernels` at `4a883a0` (last `omega/` source commit `7b22f56`)
- **Compute node:** `graceblackwell00` (NVIDIA GB300, aarch64)
- **Builds verified:**
  - `$WORK/build-patched-off` (`OMEGA_ENABLE_XPMATH=OFF`, built `2026-12-11 18:05:23 UTC`)
  - `$WORK/build-patched-ff` (`OMEGA_ENABLE_XPMATH=ON`, `OMEGA_XPMATH_TIER=ff`, built `2026-12-11 18:06:14 UTC`)
  - `$WORK/build-patched-ff_fast` (`OMEGA_ENABLE_XPMATH=ON`, `OMEGA_XPMATH_TIER=ff_fast`, built `2026-12-11 18:06:54 UTC`)
- **NetCDF outputs:** stored under `$RUNS/tend_accuracy/` (not tracked in git).

## Direct Answer

At 60 steps, `ff` sits strictly inside the FP64 `1e-13`–`1e-12` noise-control envelope on every metric, and `ff_fast` matches the `1e-12` noise-control envelope in `max |dT|` (`1.761e-02 K` vs `1.761e-02 K`) and columns with `|dT| > 1e-6 K` (`39` vs `41`), while exceeding `noise 1e-12` by one column above `1e-3 K` (`4` vs `3`) and one `BruntVaisalaFreqSq` sign flip (`3` vs `2`)—an effect already present in the earlier EOS-only `ff_fast` run rather than added by Tendencies.

## Bitwise Verification of OFF Build

`$WORK/build-patched-off` reproduced the earlier baseline final states (`$RUNS/base{1,2,3,5,60}/final_state.nc`) **bitwise identically (`YES`, `0.000e+00`) across all 12 fields** at 1, 2, 3, 5, and 60 steps. See `off_vs_earlier_baseline.txt`.

## Summary Tables by Step Count

Metric definitions (matching `analysis/locate_diffs.py`):
- `cols |dT| > 1e-6 K` / `cols |dT| > 1e-3 K`: count of ocean columns (out of 7,153) with at least one layer exceeding the threshold.
- `max |dT| (K)`: maximum absolute Temperature difference across all finite points.
- `N2 sign flips`: count of finite `BruntVaisalaFreqSq` points where `sign(base) != sign(variant)`.

### 1 step

| Comparison | cols \|dT\| > 1e-6 K | cols \|dT\| > 1e-3 K | max \|dT\| (K) | N2 sign flips |
|---|---:|---:|---:|---:|
| `ff` vs baseline | 3 | 3 | 1.114e-02 | 0 |
| `ff_fast` vs baseline | 6 | 6 | 5.369e-02 | 0 |
| `noise 1e-13` vs baseline | 2 | 2 | 1.100e-02 | 0 |
| `noise 1e-12` vs baseline | 7 | 7 | 5.369e-02 | 0 |
| `noise 1e-11` vs baseline (ref) | 16 | 16 | 1.703e-01 | 2 |

### 2 steps

| Comparison | cols \|dT\| > 1e-6 K | cols \|dT\| > 1e-3 K | max \|dT\| (K) | N2 sign flips |
|---|---:|---:|---:|---:|
| `ff` vs baseline | 3 | 3 | 1.113e-02 | 0 |
| `ff_fast` vs baseline | 6 | 5 | 1.738e-02 | 0 |
| `noise 1e-13` vs baseline | 2 | 2 | 1.099e-02 | 0 |
| `noise 1e-12` vs baseline | 7 | 6 | 1.738e-02 | 0 |

### 3 steps

| Comparison | cols \|dT\| > 1e-6 K | cols \|dT\| > 1e-3 K | max \|dT\| (K) | N2 sign flips |
|---|---:|---:|---:|---:|
| `ff` vs baseline | 3 | 3 | 1.113e-02 | 1 |
| `ff_fast` vs baseline | 6 | 5 | 1.737e-02 | 2 |
| `noise 1e-13` vs baseline | 2 | 2 | 1.099e-02 | 0 |
| `noise 1e-12` vs baseline | 7 | 5 | 1.737e-02 | 2 |

### 5 steps

| Comparison | cols \|dT\| > 1e-6 K | cols \|dT\| > 1e-3 K | max \|dT\| (K) | N2 sign flips |
|---|---:|---:|---:|---:|
| `ff` vs baseline | 3 | 3 | 1.113e-02 | 1 |
| `ff_fast` vs baseline | 6 | 5 | 1.737e-02 | 2 |
| `noise 1e-13` vs baseline | 2 | 2 | 1.099e-02 | 0 |
| `noise 1e-12` vs baseline | 7 | 5 | 1.737e-02 | 2 |

### 60 steps

| Comparison | cols \|dT\| > 1e-6 K | cols \|dT\| > 1e-3 K | max \|dT\| (K) | N2 sign flips |
|---|---:|---:|---:|---:|
| `ff` vs baseline | 15 | 1 | 1.665e-03 | 1 |
| `ff_fast` vs baseline | 39 | 4 | 1.761e-02 | 3 |
| `noise 1e-13` vs baseline | 13 | 1 | 1.110e-02 | 1 |
| `noise 1e-12` vs baseline | 41 | 3 | 1.761e-02 | 2 |

### Comparison Against Earlier EOS-Only Runs

Relative to the earlier EOS-only runs (`results/GB300/omega_patched_eos/on_vs_baseline_by_steps.txt`):
- At 1, 2, 3, and 5 steps, all four table metrics for both `ff` and `ff_fast` are identical to EOS-only.
- At 60 steps, `cols |dT| > 1e-3 K`, `max |dT|`, and `N2 sign flips` are identical to EOS-only for both `ff` (`1`, `1.665e-03 K`, `1`) and `ff_fast` (`4`, `1.761e-02 K`, `3`).
- At 60 steps, `cols |dT| > 1e-6 K` increased by 2 columns for both tiers (`ff`: 13 -> 15; `ff_fast`: 37 -> 39), remaining below `noise 1e-12` (41).
- At 60 steps, `NormalVelocity` `max_abs` increased from `1.069e-05` (`ff`) and `2.731e-05` (`ff_fast`) in EOS-only to `6.308e-05` in both tiers, still well below `noise 1e-12` (`4.577e-04`).

## 60-Step NaN and Bounds Checks

All five 60-step runs have **0 NaNs** and **0 Infs** in all unmasked (valid) ocean points (masked below-bottom fill counts: 67,168 for `Temperature`/`Salinity`, 193,771 for `NormalVelocity`, 0 for `SshCell`; identical across all runs). Global bounds match to 7 significant digits across all runs:

| Run | NaN (valid) | Temperature [min, max] | Salinity [min, max] | SshCell [min, max] | max \|NormalVelocity\| |
|---|---:|---|---|---|---:|
| `off` (baseline) | 0 | [-1.734060, 29.84776] | [8.783926, 37.23460] | [-2.197416, 1.805236] | 1.039241 |
| `ff` | 0 | [-1.734060, 29.84776] | [8.783926, 37.23460] | [-2.197416, 1.805236] | 1.039241 |
| `ff_fast` | 0 | [-1.734060, 29.84776] | [8.783926, 37.23460] | [-2.197416, 1.805236] | 1.039241 |
| `noise 1e-13` | 0 | [-1.734060, 29.84776] | [8.783926, 37.23460] | [-2.197416, 1.805236] | 1.039241 |
| `noise 1e-12` | 0 | [-1.734060, 29.84776] | [8.783926, 37.23460] | [-2.197416, 1.805236] | 1.039241 |

## Files in This Directory

- `summary.md` — this report and summary tables
- `off_vs_earlier_baseline.txt` — bitwise verification of `build-patched-off` against `$RUNS/base{1,2,3,5,60}/final_state.nc`
- `compare_ff_vs_baseline.txt` — `analysis/compare_final_state.py` output for `ff` and `ff_fast` at 1, 2, 3, 5, 60 steps
- `compare_noise_vs_baseline.txt` — `analysis/compare_final_state.py` output for `noise 1e-13`, `noise 1e-12` (1, 2, 3, 5, 60 steps) and `noise 1e-11` (1 step)
- `locate_diffs.txt` — `analysis/locate_diffs.py` output for `ff` and `ff_fast` at 1, 5, and 60 steps
