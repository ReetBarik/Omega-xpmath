# Long Multi-Step Stability Study on QU240 (1,000 Steps / 41.67 Days and 5,000 Steps / 208.33 Days)

- **Repo / branch:** `/vast/projects/pepper_hep/Omega-xpmath`, branch `dev/xpmath-kernels` (HEAD `36d9115`, uncommitted stability configs/analysis/results)
- **Compute node:** `graceblackwell00` (NVIDIA GB300, aarch64)
- **Builds tested (six converted families: EOS, VertMix, Tendencies, AuxiliaryState, VertAdv, PressureGrad):**
  - `$WORK/build-patched-off` (`OMEGA_ENABLE_XPMATH=OFF`, pure FP64 baseline)
  - `$WORK/build-patched-ff` (`OMEGA_ENABLE_XPMATH=ON`, `OMEGA_XPMATH_TIER=ff`)
  - `$WORK/build-patched-ff_fast` (`OMEGA_ENABLE_XPMATH=ON`, `OMEGA_XPMATH_TIER=ff_fast`)
- **Perturbed FP64 noise controls (run with `build-patched-off`):**
  - `noise_1e-13_s1`: initial `Temperature` & `Salinity` multiplied by `1 + 1e-13 * U(-1, 1)`, seed `12345`
  - `noise_1e-12_s1`: initial `Temperature` & `Salinity` multiplied by `1 + 1e-12 * U(-1, 1)`, seed `12345`
  - `noise_1e-12_s2`: initial `Temperature` & `Salinity` multiplied by `1 + 1e-12 * U(-1, 1)`, seed `67890`
- **Model configuration:** Omega's official `oQU240` configuration from `omega/components/omega/cime_config/omega_buildnml/data/config_overrides.yaml` (unforced closed ocean, `CalendarType: No Leap`, `TimeStepper: SplitExplicitRK2`, `TimeStep: 0000_01:00:00` [24 steps/day], `BtrTimeStep: 0000_00:03:00`, `ViscDel4: 2.0e14`, `VelDiffTendencyEnable: false`, `MeshScalingEnable: false`).
  - Phase 1 (`configs/qu240_stability_1000steps.yml`): 1,000 steps (41.67 days, `0001-01-01_00:00:00` to `0001-02-11_16:00:00`), 100 checkpoints every 10 steps (`Freq: 10 hours`).
  - Phase 2 (`configs/qu240_stability_5000steps.yml`): 5,000 steps (208.33 days, `0001-01-01_00:00:00` to `0001-07-28_08:00:00`), 100 checkpoints every 50 steps (`Freq: 50 hours`).
- **Artifacts on disk:** NetCDF outputs, logs, and perturbed meshes stored under `$WORK/runs/stability/` (37 GB total, outside git); CSVs and JSON summaries under `results/GB300/stability/`; figures under `figures/GB300/stability_{headline,diagnostics}.{png,pdf,txt}`.

---

## 1. Direct Verdict on the Four Pass Criteria

| Gate | Criterion | Phase 1 (1,000 steps / 41.67 d) | Phase 2 (5,000 steps / 208.33 d) | Summary |
|---|---|---|---|---|
| **Gate 1** | At **each** checkpoint, `ff` and `ff_fast` stay within the FP64 `1e-12` noise envelope (`max(s1 vs FP64 baseline, s2 vs FP64 baseline, s1 vs s2)`) | **FAIL** (strict per-checkpoint) | **FAIL** (strict per-checkpoint) | See full per-metric exceedance counts below. Intermittent convective-flip exceedances occur on individual snapshots (`ff` max ratio `1.74x` at step 640 in P1, `3.37x` at step 3,100 in P2; `ff_fast` max ratio `1.10x` / `1.86x`). At step 5,000, both `ff` and `ff_fast` sit strictly *inside* the `1e-12` envelope on all 5 accuracy metrics. |
| **Gate 2** | No monotonic divergence of `ff` or `ff_fast` beyond the FP64 noise envelope over time | **PASS** | **PASS** | Neither `ff` nor `ff_fast` diverges from the FP64 chaotic perturbation spread over 5,000 steps (208.3 days). At step 5,000, `ff / env` is `0.73x` (`max \|dT\|`), `0.83x` (`RMS dT`), `0.98x` (`cols > 1e-3 K`), `0.83x` (`N2` flips); `ff_fast / env` is `0.62x`, `0.82x`, `0.97x`, `0.97x`. |
| **Gate 3** | Global conservation drift from step 0 (`V`, `T_mean`, `S_mean`, `H`, `M_S`) comparable to FP64's noise-run drift | **FAIL** (Volume **PASS**; Heat/Salt **FAIL**) | **FAIL** (Volume **PASS**; Heat/Salt **FAIL**) | Total ocean volume `V(t)` matches FP64 to machine precision (`peak \|rel_dV\| = 1.91e-16` in all 6 variants). However, `ff` and `ff_fast` exhibit a **strictly linear negative tracer drift**: `-2.24e-15 K/step` (`ff`) and `-2.01e-15 K/step` (`ff_fast`), reaching `-1.12e-11 K` / `-1.23e-10 PSU` (`rel_dH = -3.15e-12`, `rel_dMS = -3.52e-12`) at step 5,000 — physically negligible, but ~3,500–6,000x larger than FP64's heat drift (`~3e-15 K`) and ~720x larger than FP64's salt drift (`1.7e-13 PSU`). |
| **Gate 4** | Zero NaN/Inf on valid ocean points at every checkpoint AND global min/max bounds match the FP64 baseline to 6 decimal places | **FAIL** (0 NaN/Inf **PASS**; 6-dp bounds **FAIL**) | **FAIL** (0 NaN/Inf **PASS**; 6-dp bounds **FAIL**) | **0 NaN/Inf** across all 1,200 snapshots (all 6 variants, all 6 fields) and **0 critical OOB/NaN log warnings**. However, chaotic trajectory differences shift instantaneous global extrema beyond 6 dp starting at step 350–390 in **all** runs — including all three pure FP64 noise controls (`ff`/`ff_fast` max diff at step 1,000 is `1.1e-5` vs `2.1e-5` for `noise_1e-13`; across 5,000 steps `U` extrema shift by `0.03–0.06 m/s` in both `ff`/`ff_fast` and all FP64 noise controls). |

### Gate 1 — Full Checkpoint Exceedance Counts (from `pass_check_*.json`)

Envelope at each checkpoint = `max(noise_1e-12_s1 vs FP64 baseline, noise_1e-12_s2 vs FP64 baseline, noise_1e-12_s1 vs noise_1e-12_s2)`. Counts are checkpoints exceeded out of 100 (not just the single worst-case ratio).

| Phase | Variant | `max \|dT\|` | `RMS dT` | `cols > 1e-6` | `cols > 1e-3` | `N2` flips |
|---|---|---:|---:|---:|---:|---:|
| **1,000 steps** | `ff` | 46/100 | 36/100 | 0/100 | 31/100 | 12/100 |
| **1,000 steps** | `ff_fast` | 54/100 | 77/100 | 58/100 | 92/100 | 10/100 |
| **5,000 steps** | `ff` | 22/100 | 12/100 | 4/100 | 25/100 | 14/100 |
| **5,000 steps** | `ff_fast` | 33/100 | 45/100 | 34/100 | 35/100 | 14/100 |

**Two-seed envelope caveat:** the FP64 sensitivity band is formed from only two independent `1e-12` seeds. Pure FP64 `noise_1e-13_s1` also exceeds this finite envelope by up to **35.7×** on `max \|dT\|` at step 550, so intermittent exceedances are not unique to xpmath. Early `cols > 1e-3` ratios also reflect tiny integer counts (e.g., 2 vs 1 columns), which inflate ratios without implying a large absolute discrepancy.

---

## 2. Why Long Runs Use Official `oQU240` (`SplitExplicitRK2`) Instead of `Forward-Backward`

Before switching to Omega's official `oQU240` configuration, we ran `build-patched-off` (pure FP64) with the original `qu240_final_state_60steps.yml` settings (`TimeStepper: Forward-Backward`, `TimeStep: 0000_00:10:00`, `ViscDel4: 1.2e11`, `VelDiffTendencyEnable: true`, `MeshScalingEnable: true`):

- **Step-60 bitwise sanity check (`results/GB300/stability/off_step60_bitwise.txt`):** Frame 5 (`time = 36000 s`) of `Forward-Backward` `build-patched-off` was **100% bitwise identical (`YES`, `0.000e+00`)** to `$WORK/runs/base60/final_state.nc` across all 6 saved fields (`Temperature`, `Salinity`, `PseudoThickness`, `NormalVelocity`, `SshCell`, `BruntVaisalaFreqSq`).
- **Upstream FP64 `Forward-Backward` blow-up at step 429:** Under `Forward-Backward` (which is unsplit and ignores `BtrTimeStep`) with `Default.yml` hyperviscosity (`ViscDel4 = 1.2e11`, 3 orders of magnitude below QU240's `2.0e14`), `build-patched-off` hit its first Salinity OOB (`[-2, 60]`) at **step 362** (`0001-01-03_12:30:00`, day 2.51), grew to `T_max = 94.83`, `S_max = 164.65` by step 420, and aborted at **step 429** (`0001-01-03_23:40:00`, day 2.98) with **538 NaNs** (`418` `KineticEnergyCell`, `60` `Temperature`, `60` `Salinity`) and 44 OOBs.
- **Confirmed upstream behavior:** Running the completely unpatched upstream Omega binary (`$WORK/build-gb300-release`) produced the **exact same step-429 abort** (538 NaNs, 44 OOBs).
- Switching to Omega's official `oQU240` settings (`SplitExplicitRK2`, `dt = 1 h`, `BtrTimeStep = 3 m`, `ViscDel4 = 2.0e14`, `VelDiffTendencyEnable: false`, `MeshScalingEnable: false`) eliminated the instability completely (0 OOBs, 0 NaNs across all 5,000 steps / 208.33 days).

---

## 3. Verification Details

### Active Ocean Mask Verification (`OmegaMesh.nc`)
- `MinLayerCell` is absent in `OmegaMesh.nc` (Omega logs `using MinLayerCell = 0`).
- `MaxLayerCell` is 1-based (`min = 2`, `max = 60`, `NCells = 7,153`, `NLayers = 60`, `NEdges = 22,403`).
- Mesh-derived active masks match Omega's unmasked NetCDF output **100% identically (`exact_match = True`)** for every field:
  - `Temperature`, `Salinity`, `PseudoThickness`: `k < MaxLayerCell` -> **362,012** valid `(cell, layer)` points.
  - `BruntVaisalaFreqSq`: `k <= MaxLayerCell` -> **369,165** valid `(cell, interface)` points.
  - `NormalVelocity`: `k < max(MaxLayerCell[c0], MaxLayerCell[c1])` -> **1,150,409** valid `(edge, layer)` points.
  - `SshCell`: **7,153** valid cells.

### Step-0 Note & Execution Cross-Check
- In Omega's standalone driver (`OceanDriver.cpp` / `OceanRun.cpp`), `EndAlarm` is only evaluated after advancing the clock, so `StopCriterion == StartTime` (`0001-01-01_00:00:00`) executes 1 step (`time = 3600 s`). All 6 `step0` runs were captured under `$WORK/runs/stability/step0/<variant>/`, while true step-0 (`t = 0.0 s`) baselines for conservation and accuracy are computed directly from each variant's initial mesh (`OmegaMesh.nc` or `mesh_noise_*.nc`) on the verified 362,012-point active ocean mask.
- **Execution cross-check under `SplitExplicitRK2`:** At the first checkpoint of Phase 1 (step 10, 0.42 days), `ff` vs FP64 baseline has `max |dT| = 1.251e-02 K` (`24` columns `> 1e-6 K`) and `ff_fast` vs FP64 baseline has `max |dT| = 1.251e-02 K` (`29` columns `> 1e-6 K`), confirming the six converted xpmath kernel families executed under `SplitExplicitRK2`.

### Run Completion, Wall Time, Compute Speedup, and Disk Usage

| Phase | Variant | Final Log Step | Final Clock Time | Frames | Critical Logs | Total Wall (s) | Compute `doStep` (s) | Compute Speedup vs FP64 baseline |
|---|---|---:|---|---:|---:|---:|---:|---:|
| **Phase 1 (1k)** | FP64 baseline (`off`) | 999 (1,000 steps) | `0001-02-11-16:00:00` | 100 | 0 | 101.40 | 17.13 | 1.000x |
| **Phase 1 (1k)** | `ff` | 999 (1,000 steps) | `0001-02-11-16:00:00` | 100 | 0 | 95.86 | 14.15 | **1.210x** |
| **Phase 1 (1k)** | `ff_fast` | 999 (1,000 steps) | `0001-02-11-16:00:00` | 100 | 0 | 96.10 | 13.51 | **1.268x** |
| **Phase 1 (1k)** | `noise_1e-13_s1` | 999 (1,000 steps) | `0001-02-11-16:00:00` | 100 | 0 | 98.11 | 17.07 | 1.003x |
| **Phase 1 (1k)** | `noise_1e-12_s1` | 999 (1,000 steps) | `0001-02-11-16:00:00` | 100 | 0 | 98.92 | 17.04 | 1.005x |
| **Phase 1 (1k)** | `noise_1e-12_s2` | 999 (1,000 steps) | `0001-02-11-16:00:00` | 100 | 0 | 99.66 | 17.07 | 1.003x |
| **Phase 2 (5k)** | FP64 baseline (`off`) | 4999 (5,000 steps) | `0001-07-28-08:00:00` | 100 | 0 | 177.08 | 85.83 | 1.000x |
| **Phase 2 (5k)** | `ff` | 4999 (5,000 steps) | `0001-07-28-08:00:00` | 100 | 0 | 154.25 | 71.23 | **1.205x** |
| **Phase 2 (5k)** | `ff_fast` | 4999 (5,000 steps) | `0001-07-28-08:00:00` | 100 | 0 | 151.22 | 68.02 | **1.262x** |
| **Phase 2 (5k)** | `noise_1e-13_s1` | 4999 (5,000 steps) | `0001-07-28-08:00:00` | 100 | 0 | 169.34 | 85.89 | 0.999x |
| **Phase 2 (5k)** | `noise_1e-12_s1` | 4999 (5,000 steps) | `0001-07-28-08:00:00` | 100 | 0 | 168.46 | 86.25 | 0.995x |
| **Phase 2 (5k)** | `noise_1e-12_s2` | 4999 (5,000 steps) | `0001-07-28-08:00:00` | 100 | 0 | 170.88 | 85.85 | 1.000x |

- Note on `SplitExplicitRK2` compute speedup (`1.21x` `ff`, `1.26x` `ff_fast` vs `1.39x`/`1.50x` in `Forward-Backward`): `SplitExplicitRK2` adds unconverted barotropic subcycling (`SE-RK2:stage2BtrPC`, ~22% of `doStep`) and baroclinic Coriolis iterations, reducing the converted fraction per Amdahl's law. ~80–82 s of each run's total wall time is NetCDF `IfExists: append` I/O for the 100 checkpoints.
- **Total disk usage under `$WORK/runs/stability/`:** **37 GB** (`1000steps`: 14 GB, `5000steps`: 14 GB, diagnostics `diag_*`: 8.9 GB, `step0`: 142 MB, `meshes`: 127 MB, `smoke20`: 48 MB).

---

## 4. Accuracy vs. FP64 Baseline at Representative Checkpoints

CSV pair names retain the `*_vs_off` / `off` build label; prose and table comparison labels use **FP64 baseline**.

### Phase 1 (1,000 steps / 41.67 days)

| Step (Days) | Comparison | `cols \|dT\| > 1e-6 K` | `cols \|dT\| > 1e-3 K` | `max \|dT\|` (K) | `RMS dT` (K) | `N2` sign flips |
|---|---|---:|---:|---:|---:|---:|
| **60 (2.50 d)** | `ff` vs FP64 baseline | 121 | 2 | 1.167e-02 | 2.759e-05 | 4 |
| | `ff_fast` vs FP64 baseline | 94 | 3 | 1.166e-02 | 3.703e-05 | 2 |
| | `noise_1e-13_s1` vs FP64 baseline | 56 | 0 | 1.420e-04 | 3.184e-07 | 0 |
| | `noise_1e-12_s1` vs FP64 baseline | 135 | 2 | 1.070e-02 | 2.523e-05 | 1 |
| | `noise_1e-12_s2` vs FP64 baseline | 73 | 2 | 1.070e-02 | 2.526e-05 | 2 |
| | `noise_1e-12_s1` vs `s2` | 123 | 2 | 1.061e-03 | 3.519e-06 | 1 |
| **250 (10.42 d)** | `ff` vs FP64 baseline | 453 | 2 | 8.975e-03 | 2.144e-05 | 3 |
| | `ff_fast` vs FP64 baseline | 640 | 3 | 8.970e-03 | 2.932e-05 | 7 |
| | `noise_1e-13_s1` vs FP64 baseline | 66 | 0 | 1.137e-04 | 3.034e-07 | 2 |
| | `noise_1e-12_s1` vs FP64 baseline | 573 | 2 | 8.538e-03 | 2.058e-05 | 7 |
| | `noise_1e-12_s2` vs FP64 baseline | 407 | 2 | 8.538e-03 | 2.077e-05 | 2 |
| | `noise_1e-12_s1` vs `s2` | 541 | 2 | 2.274e-03 | 6.991e-06 | 5 |
| **500 (20.83 d)** | `ff` vs FP64 baseline | 953 | 8 | 6.403e-03 | 1.986e-05 | 16 |
| | `ff_fast` vs FP64 baseline | 1,303 | 16 | 6.453e-03 | 3.103e-05 | 15 |
| | `noise_1e-13_s1` vs FP64 baseline | 647 | 7 | 2.468e-03 | 1.245e-05 | 15 |
| | `noise_1e-12_s1` vs FP64 baseline | 1,179 | 12 | 6.453e-03 | 2.671e-05 | 15 |
| | `noise_1e-12_s2` vs FP64 baseline | 1,114 | 12 | 8.685e-03 | 3.089e-05 | 20 |
| | `noise_1e-12_s1` vs `s2` | 996 | 7 | 8.184e-03 | 2.317e-05 | 13 |
| **1,000 (41.67 d)** | `ff` vs FP64 baseline | 3,308 | 86 | 1.681e-02 | 8.095e-05 | 64 |
| | `ff_fast` vs FP64 baseline | 5,265 | 124 | 4.165e-02 | 1.941e-04 | 116 |
| | `noise_1e-13_s1` vs FP64 baseline | 5,232 | 113 | 2.903e-01 | 8.368e-04 | 105 |
| | `noise_1e-12_s1` vs FP64 baseline | 5,243 | 117 | 4.165e-02 | 1.937e-04 | 118 |
| | `noise_1e-12_s2` vs FP64 baseline | 5,414 | 84 | 3.151e-02 | 1.056e-04 | 94 |
| | `noise_1e-12_s1` vs `s2` | 5,064 | 111 | 4.617e-02 | 1.700e-04 | 118 |

### Phase 2 (5,000 steps / 208.33 days)

| Step (Days) | Comparison | `cols \|dT\| > 1e-6 K` | `cols \|dT\| > 1e-3 K` | `max \|dT\|` (K) | `RMS dT` (K) | `N2` sign flips |
|---|---|---:|---:|---:|---:|---:|
| **1,000 (41.67 d)** | `ff` vs FP64 baseline | 3,308 | 86 | 1.681e-02 | 8.095e-05 | 64 |
| | `ff_fast` vs FP64 baseline | 5,265 | 124 | 4.165e-02 | 1.941e-04 | 116 |
| | `noise_1e-13_s1` vs FP64 baseline | 5,232 | 113 | 2.903e-01 | 8.368e-04 | 105 |
| | `noise_1e-12_s1` vs FP64 baseline | 5,243 | 117 | 4.165e-02 | 1.937e-04 | 118 |
| | `noise_1e-12_s2` vs FP64 baseline | 5,414 | 84 | 3.151e-02 | 1.056e-04 | 94 |
| | `noise_1e-12_s1` vs `s2` | 5,064 | 111 | 4.617e-02 | 1.700e-04 | 118 |
| **2,500 (104.17 d)** | `ff` vs FP64 baseline | 7,029 | 994 | 3.178e-01 | 1.677e-03 | 225 |
| | `ff_fast` vs FP64 baseline | 7,071 | 956 | 7.585e-01 | 2.274e-03 | 216 |
| | `noise_1e-13_s1` vs FP64 baseline | 7,047 | 875 | 7.356e-01 | 1.769e-03 | 199 |
| | `noise_1e-12_s1` vs FP64 baseline | 7,061 | 974 | 7.136e-01 | 2.156e-03 | 207 |
| | `noise_1e-12_s2` vs FP64 baseline | 7,033 | 950 | 2.656e-01 | 1.579e-03 | 214 |
| | `noise_1e-12_s1` vs `s2` | 7,022 | 881 | 6.338e-01 | 1.719e-03 | 207 |
| **4,000 (166.67 d)** | `ff` vs FP64 baseline | 7,131 | 1,559 | 2.872e-01 | 2.376e-03 | 270 |
| | `ff_fast` vs FP64 baseline | 7,136 | 1,579 | 6.692e-01 | 3.141e-03 | 280 |
| | `noise_1e-13_s1` vs FP64 baseline | 7,136 | 1,469 | 6.033e-01 | 3.130e-03 | 285 |
| | `noise_1e-12_s1` vs FP64 baseline | 7,136 | 1,609 | 2.798e-01 | 2.297e-03 | 304 |
| | `noise_1e-12_s2` vs FP64 baseline | 7,138 | 1,603 | 4.943e-01 | 2.530e-03 | 297 |
| | `noise_1e-12_s1` vs `s2` | 7,132 | 1,471 | 4.917e-01 | 2.250e-03 | 269 |
| **5,000 (208.33 d)** | `ff` vs FP64 baseline | 7,145 | 1,889 | 8.355e-01 | 4.494e-03 | 283 |
| | `ff_fast` vs FP64 baseline | 7,146 | 1,872 | 7.049e-01 | 4.448e-03 | 330 |
| | `noise_1e-13_s1` vs FP64 baseline | 7,145 | 1,749 | 6.320e-01 | 3.638e-03 | 281 |
| | `noise_1e-12_s1` vs FP64 baseline | 7,143 | 1,915 | 5.410e-01 | 3.418e-03 | 340 |
| | `noise_1e-12_s2` vs FP64 baseline | 7,148 | 1,927 | 1.092e+00 | 5.398e-03 | 340 |
| | `noise_1e-12_s1` vs `s2` | 7,146 | 1,864 | 1.140e+00 | 4.692e-03 | 316 |

### Per-Checkpoint Noise-Envelope Exceedance Summary (out of 100 checkpoints)

| Phase | Variant | `max \|dT\|` exceed (max ratio) | `RMS dT` exceed (max ratio) | `cols > 1e-6` exceed (max ratio) | `cols > 1e-3` exceed (max ratio) | `N2` flips exceed (max ratio) |
|---|---|---:|---:|---:|---:|---:|
| **Phase 1 (1k)** | `ff` | 46/100 (1.74x @ 640) | 36/100 (1.34x @ 640) | 0/100 (0.97x @ 190) | 31/100 (2.33x @ 340) | 12/100 (2.00x @ 60) |
| **Phase 1 (1k)** | `ff_fast` | 54/100 (1.10x @ 50) | 77/100 (1.47x @ 50) | 58/100 (1.13x @ 220) | 92/100 (2.33x @ 350) | 10/100 (2.00x @ 150) |
| **Phase 1 (1k)** | `noise_1e-13_s1` (ref) | 21/100 (**35.70x** @ 550) | 21/100 (**15.09x** @ 550) | 5/100 (1.02x @ 890) | 8/100 (1.08x @ 970) | 23/100 (1.68x @ 940) |
| **Phase 2 (5k)** | `ff` | 22/100 (3.37x @ 3100) | 12/100 (1.48x @ 1950) | 4/100 (1.001x @ 4700) | 25/100 (2.00x @ 100) | 14/100 (2.00x @ 150) |
| **Phase 2 (5k)** | `ff_fast` | 33/100 (1.86x @ 2800) | 45/100 (1.47x @ 50) | 34/100 (1.12x @ 400) | 35/100 (2.33x @ 350) | 14/100 (2.00x @ 150) |
| **Phase 2 (5k)** | `noise_1e-13_s1` (ref) | 16/100 (**35.70x** @ 550) | 13/100 (**15.09x** @ 550) | 12/100 (1.01x @ 900) | 1/100 (1.06x @ 950) | 9/100 (1.34x @ 750) |

---

## 5. Global Conservation Drift from Step 0

Computed in `float64` over all 362,012 active ocean `(cell, layer)` points with `rho0 = 1026.0 kg/m^3` and `cp = 3996.0 J/(kg K)`. Salt content `M_S = rho0 * sum(A * h * S)` is in `kg * PSU` (equivalently `kg * (g/kg) = 10^-3 kg` salt). Step-0 unperturbed totals: `V(0) = 1.337201160828244e+18 m^3`, `T_mean(0) = 3.552468398545291 degC`, `S_mean(0) = 34.888839233501706 PSU`, `H(0) = 1.947503179725461e+25 J`, `M_S(0) = 4.786644465001915e+22 kg*PSU`.

### Phase 1 (1,000 steps / 41.67 days) — Final (and Peak `|...|` across run)

| Variant | `(V-V0)/V0` final (peak) | `T_mean - T0` [K] final (peak) | `S_mean - S0` [PSU] final (peak) | `(H-H0)/H0` final (peak) | `(M_S-M_S0)/M_S0` final (peak) |
|---|---:|---:|---:|---:|---:|
| FP64 baseline (`off`) | `-1.91e-16` (`1.91e-16`) | `+8.88e-16` (`2.22e-15`) | `+4.26e-14` (`4.26e-14`) | `+0.00e+00` (`4.41e-16`) | `+8.76e-16` (`8.76e-16`) |
| `ff` | `+0.00e+00` (`1.91e-16`) | **`-2.24e-12`** (`2.24e-12`) | **`-2.46e-11`** (`2.46e-11`) | **`-6.31e-13`** (`6.31e-13`) | **`-7.05e-13`** (`7.05e-13`) |
| `ff_fast` | `+0.00e+00` (`1.91e-16`) | **`-2.02e-12`** (`2.02e-12`) | **`-2.21e-11`** (`2.21e-11`) | **`-5.68e-13`** (`5.68e-13`) | **`-6.33e-13`** (`6.33e-13`) |
| `noise_1e-13_s1` | `+0.00e+00` (`1.91e-16`) | `+1.33e-15` (`2.22e-15`) | `+2.84e-14` (`3.55e-14`) | `+4.41e-16` (`4.41e-16`) | `+8.76e-16` (`1.05e-15`) |
| `noise_1e-12_s1` | `+0.00e+00` (`1.91e-16`) | `+8.88e-16` (`1.33e-15`) | `+3.55e-14` (`4.26e-14`) | `+2.21e-16` (`4.41e-16`) | `+1.05e-15` (`1.05e-15`) |
| `noise_1e-12_s2` | `-1.91e-16` (`1.91e-16`) | `+1.33e-15` (`1.33e-15`) | `+4.26e-14` (`4.26e-14`) | `+2.21e-16` (`2.21e-16`) | `+1.05e-15` (`1.05e-15`) |

### Phase 2 (5,000 steps / 208.33 days) — Final (and Peak `|...|` across run)

| Variant | `(V-V0)/V0` final (peak) | `T_mean - T0` [K] final (peak) | `S_mean - S0` [PSU] final (peak) | `(H-H0)/H0` final (peak) | `(M_S-M_S0)/M_S0` final (peak) |
|---|---:|---:|---:|---:|---:|
| FP64 baseline (`off`) | `-1.91e-16` (`1.91e-16`) | `+1.78e-15` (`2.22e-15`) | `+1.71e-13` (`1.71e-13`) | `+2.21e-16` (`4.41e-16`) | `+4.56e-15` (`4.56e-15`) |
| `ff` | `+1.91e-16` (`1.91e-16`) | **`-1.12e-11`** (`1.12e-11`) | **`-1.23e-10`** (`1.23e-10`) | **`-3.15e-12`** (`3.15e-12`) | **`-3.52e-12`** (`3.52e-12`) |
| `ff_fast` | `+0.00e+00` (`1.91e-16`) | **`-1.01e-11`** (`1.01e-11`) | **`-1.10e-10`** (`1.10e-10`) | **`-2.83e-12`** (`2.83e-12`) | **`-3.16e-12`** (`3.16e-12`) |
| `noise_1e-13_s1` | `+0.00e+00` (`1.91e-16`) | `+3.11e-15` (`3.55e-15`) | `+1.63e-13` (`1.63e-13`) | `+8.82e-16` (`8.82e-16`) | `+4.73e-15` (`4.73e-15`) |
| `noise_1e-12_s1` | `+0.00e+00` (`1.91e-16`) | `+1.33e-15` (`3.11e-15`) | `+1.71e-13` (`1.71e-13`) | `+4.41e-16` (`6.62e-16`) | `+4.73e-15` (`4.73e-15`) |
| `noise_1e-12_s2` | `-1.91e-16` (`1.91e-16`) | `+3.11e-15` (`3.11e-15`) | `+1.71e-13` (`1.71e-13`) | `+6.62e-16` (`6.62e-16`) | `+4.73e-15` (`4.73e-15`) |

- **Linearity of tracer drift in `ff` and `ff_fast`:** The 5,000-step drift is **4.995x** (`ff`) and **4.991x** (`ff_fast`) the 1,000-step drift — strictly linear at `-6.31e-16 / step` (heat) and `-7.05e-16 / step` (salt) for `ff`, and `-5.67e-16 / step` (heat) and `-6.32e-16 / step` (salt) for `ff_fast` (with zero acceleration over 208 days). Even at 100 model years (`876,000` steps at `dt = 1 h`), this linear rate projects to only `-2.0e-9 K` and `-2.2e-8 PSU` (`~6e-10` relative), yet it is a clear ~3-order-of-magnitude departure from FP64's round-to-nearest-even tracer conservation and warrants flagging if strict multi-millennial bit-budget conservation is required.

---

## 6. Final-Step Physical Bounds and Total Non-Finite Counts

Across **all 100 checkpoints of Phase 1** and **all 100 checkpoints of Phase 2** (1,200 snapshots total), **every variant had 0 NaN/Inf on valid ocean points across all 6 saved fields**.

### Phase 1 Final Step (Step 1,000 / 41.67 days)

| Variant | Total NaN/Inf (all 100 ckpts) | Temperature [min, max] | Salinity [min, max] | PseudoThickness [min, max] | NormalVelocity [min, max] (`max \|U\|`) | SshCell [min, max] |
|---|---:|---|---|---|---|---|
| FP64 baseline (`off`) | 0 | [-1.735488, 29.768656] | [8.940635, 37.451178] | [0.969570, 253.472374] | [-1.065641, 1.070900] (1.070900) | [-1.794354, 0.900257] |
| `ff` | 0 | [-1.735488, 29.768656] | [8.940636, 37.451176] | [0.969570, 253.472374] | [-1.065641, 1.070900] (1.070900) | [-1.794346, 0.900256] |
| `ff_fast` | 0 | [-1.735488, 29.768656] | [8.940625, 37.451174] | [0.969570, 253.472374] | [-1.065641, 1.070900] (1.070900) | [-1.794347, 0.900258] |
| `noise_1e-13_s1` | 0 | [-1.735488, 29.768656] | [8.940634, 37.451177] | [0.969571, 253.472374] | [-1.065641, 1.070900] (1.070900) | [-1.794333, 0.900260] |
| `noise_1e-12_s1` | 0 | [-1.735488, 29.768656] | [8.940626, 37.451174] | [0.969569, 253.472374] | [-1.065641, 1.070900] (1.070900) | [-1.794347, 0.900256] |
| `noise_1e-12_s2` | 0 | [-1.735488, 29.768656] | [8.940630, 37.451180] | [0.969570, 253.472374] | [-1.065641, 1.070900] (1.070900) | [-1.794355, 0.900254] |

### Phase 2 Final Step (Step 5,000 / 208.33 days)

| Variant | Total NaN/Inf (all 100 ckpts) | Temperature [min, max] | Salinity [min, max] | PseudoThickness [min, max] | NormalVelocity [min, max] (`max \|U\|`) | SshCell [min, max] |
|---|---:|---|---|---|---|---|
| FP64 baseline (`off`) | 0 | [-1.722885, 29.651806] | [9.042257, 37.440300] | [0.976122, 253.471647] | [-0.680039, 0.674548] (0.680039) | [-1.812599, 0.980718] |
| `ff` | 0 | [-1.722884, 29.651957] | [9.042291, 37.440301] | [0.976148, 253.471646] | [-0.652384, 0.676257] (0.676257) | [-1.812690, 0.980596] |
| `ff_fast` | 0 | [-1.722885, 29.651748] | [9.042294, 37.440300] | [0.976149, 253.471647] | [-0.676236, 0.691580] (0.691580) | [-1.812801, 0.980871] |
| `noise_1e-13_s1` | 0 | [-1.722885, 29.651809] | [9.042328, 37.440301] | [0.976169, 253.471648] | [-0.684596, 0.686511] (0.686511) | [-1.812837, 0.981066] |
| `noise_1e-12_s1` | 0 | [-1.722885, 29.651804] | [9.042330, 37.440302] | [0.976107, 253.471649] | [-0.685721, 0.658059] (0.685721) | [-1.812919, 0.979947] |
| `noise_1e-12_s2` | 0 | [-1.722885, 29.651835] | [9.042434, 37.440301] | [0.976100, 253.471649] | [-0.701188, 0.675475] (0.701188) | [-1.812735, 0.980028] |

---

## 7. Files Generated

- `results/GB300/stability/accuracy_1000steps.csv`, `conservation_1000steps.csv`, `bounds_1000steps.csv`, `pass_check_1000steps.json`
- `results/GB300/stability/accuracy_5000steps.csv`, `conservation_5000steps.csv`, `bounds_5000steps.csv`, `pass_check_5000steps.json`
- `results/GB300/stability/off_step60_bitwise.txt`
- `results/GB300/stability/summary.md`
- `figures/GB300/stability_headline.{png,pdf,txt}` (main 3-panel paper figure)
- `figures/GB300/stability_diagnostics.{png,pdf,txt}` (optional 2×2 appendix / diagnostic figure)
