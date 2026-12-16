# Whole-Model Accuracy Check: EOS + VertMix + Tendencies + AuxiliaryState + VertAdv + PressureGrad (QU240)

- **Repo / branch:** `dev/xpmath-kernels` (uncommitted PressureGrad conversion on top of `253e2b5`)
- **Compute node:** `graceblackwell00` (NVIDIA GB300, aarch64)
- **Builds verified:**
  - `$WORK/build-patched-off` (`OMEGA_ENABLE_XPMATH=OFF`)
  - `$WORK/build-patched-ff` (`OMEGA_ENABLE_XPMATH=ON`, `OMEGA_XPMATH_TIER=ff`)
  - `$WORK/build-patched-ff_fast` (`OMEGA_ENABLE_XPMATH=ON`, `OMEGA_XPMATH_TIER=ff_fast`)
- **NetCDF outputs:** stored under `$WORK/runs/pgrad_accuracy/` (not tracked in git).

## Direct Answer

Both `ff` and `ff_fast` are clean through 60 steps with 0 NaN/Inf on all valid ocean points and identical 60-step global physical bounds to 7 significant digits. At 60 steps, `ff` (`15 / 1 / 1.665e-03 K / 1 flip`) sits strictly inside the FP64 `1e-13`–`1e-12` noise-control envelope and is unchanged on all four headline metrics relative to VertAdv, while `ff_fast` (`37 / 4 / 1.761e-02 K / 3 flips`) matches the `1e-12` noise-control `max |dT|` (`1.761e-02 K`) with fewer columns exceeding `1e-6 K` than both `noise 1e-12` (`41`) and VertAdv `ff_fast` (`39`). The rebuilt `OFF` build is 100% bitwise identical to the earlier FP64 baselines at all 5 step counts (`1, 2, 3, 5, 60`).

## Bitwise Verification of OFF Build

`$WORK/build-patched-off` reproduced the earlier baseline final states (`$WORK/runs/base{1,2,3,5,60}/final_state.nc`) **bitwise identically (`YES`, `0.000e+00`) across all 12 fields** at 1, 2, 3, 5, and 60 steps. See `off_vs_earlier_baseline.txt`.

| Steps | Reference | Variant | Fields Bitwise Identical | Max `|diff|` (all fields) |
|---:|---|---|---:|---:|
| 1 | `base1/final_state.nc` | `final_off_1steps.nc` | 12 / 12 (`YES`) | `0.000e+00` |
| 2 | `base2/final_state.nc` | `final_off_2steps.nc` | 12 / 12 (`YES`) | `0.000e+00` |
| 3 | `base3/final_state.nc` | `final_off_3steps.nc` | 12 / 12 (`YES`) | `0.000e+00` |
| 5 | `base5/final_state.nc` | `final_off_5steps.nc` | 12 / 12 (`YES`) | `0.000e+00` |
| 60 | `base60/final_state.nc` | `final_off_60steps.nc` | 12 / 12 (`YES`) | `0.000e+00` |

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
| `ff_fast` vs baseline | 37 | 4 | 1.761e-02 | 3 |
| `noise 1e-13` vs baseline | 13 | 1 | 1.110e-02 | 1 |
| `noise 1e-12` vs baseline | 41 | 3 | 1.761e-02 | 2 |

## Comparison Against Previous (VertAdv) 60-Step Runs & Execution Cross-Check

Relative to `results/GB300/vertadv_accuracy/summary.md` at 60 steps:
- **`ff`:** `15 / 1 / 1.665e-03 K / 1 flip` -> `15 / 1 / 1.665e-03 K / 1 flip` (0 change on all four headline metrics; sub-threshold `T diff > 1e-10` points moved from 6,016 to 6,297).
- **`ff_fast`:** `39 / 4 / 1.761e-02 K / 3 flips` -> `37 / 4 / 1.761e-02 K / 3 flips` (2 fewer columns with `|dT| > 1e-6 K`; identical on the other three metrics).
- **`noise 1e-12`:** `41 / 3 / 1.761e-02 K / 2 flips` -> `41 / 3 / 1.761e-02 K / 2 flips` (unchanged).

**Execution cross-check (`vertadv_accuracy` `ff` vs `pgrad_accuracy` `ff`):**
- **1 step:** differs across all 12 fields (`Temperature` `max_abs = 4.695e-11`, `NormalVelocity` `max_abs = 8.255e-13`, `PseudoThickness` `max_abs = 1.702e-11`, `SshCell` `max_abs = 2.092e-11`).
- **60 steps:** differs across all 12 fields (`Temperature` `max_abs = 1.105e-09`, `NormalVelocity` `max_abs = 4.728e-06`, `PseudoThickness` `max_abs = 1.681e-10`, `SshCell` `max_abs = 1.455e-10`).
- Confirms the PressureGrad xpmath kernels executed in the patched `ff` / `ff_fast` builds.

## 60-Step NaN/Inf and Physical Bounds Checks

All five 60-step runs have **0 NaNs** and **0 Infs** in all unmasked (valid) ocean points across all 13 output fields (`PseudoThickness` is the `final_state.nc` layer-thickness field; `SshCell` is SSH). Global bounds match to 6 decimal places across all runs:

| Run | NaN/Inf (valid) | Temperature [min, max] | Salinity [min, max] | LayerThickness (`PseudoThickness`) [min, max] | NormalVelocity [min, max] (`max \|U\|`) | SSH (`SshCell`) [min, max] |
|---|---:|---|---|---|---|---|
| `off` (baseline) | 0 | [-1.734060, 29.847758] | [8.783926, 37.234602] | [0.970775, 253.529485] | [-1.039241, 0.711419] (1.039241) | [-2.197416, 1.805236] |
| `ff` | 0 | [-1.734060, 29.847758] | [8.783926, 37.234602] | [0.970775, 253.529485] | [-1.039241, 0.711419] (1.039241) | [-2.197416, 1.805236] |
| `ff_fast` | 0 | [-1.734060, 29.847758] | [8.783926, 37.234602] | [0.970775, 253.529485] | [-1.039241, 0.711419] (1.039241) | [-2.197416, 1.805236] |
| `noise 1e-13` | 0 | [-1.734060, 29.847758] | [8.783926, 37.234602] | [0.970775, 253.529485] | [-1.039241, 0.711419] (1.039241) | [-2.197416, 1.805236] |
| `noise 1e-12` | 0 | [-1.734060, 29.847758] | [8.783926, 37.234602] | [0.970775, 253.529485] | [-1.039241, 0.711419] (1.039241) | [-2.197416, 1.805236] |

## Files in This Directory

- `summary.md` — this report and summary tables
- `off_vs_earlier_baseline.txt` — bitwise verification of `build-patched-off` against `$WORK/runs/base{1,2,3,5,60}/final_state.nc`
- `compare_ff_vs_baseline.txt` — `analysis/compare_final_state.py` output for `ff` and `ff_fast` at 1, 2, 3, 5, 60 steps
- `compare_noise_vs_baseline.txt` — `analysis/compare_final_state.py` output for `noise 1e-13`, `noise 1e-12` (1, 2, 3, 5, 60 steps) and `noise 1e-11` (1 step)
- `locate_diffs.txt` — `analysis/locate_diffs.py` output for `ff`, `ff_fast`, `noise 1e-13`, `noise 1e-12`, and `noise 1e-11`
- `bounds_60steps.txt` — 60-step NaN/Inf and min/max bounds summary
