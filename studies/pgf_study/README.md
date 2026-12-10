# PGF sea-floor-anchor accuracy study (CPU, standalone)

Nothing under the Omega checkout was modified (read only).

Files
- `pgf_core.hpp`   two-column model of Omega's FV scan, `PressureGradCentered`, `VertCoord::computePressure/computeGeomZHeight`, and the `PGradTest.cpp` state builders; templated on arithmetic type `S`.
- `pgf_study.cpp`  driver (all tables below). `chk.cpp` small sanity check of stored pressure/height rounding.
- `out_built.txt` (main run) and `out_round.txt` (`--round`) are the raw outputs. Run time: 17 s / 17 s.
- Build: use `scripts/build_studies_cpu.sh` (g++ -std=c++20 -O2 -ffp-contract=off -I$XPMATH_ROOT/include pgf_study.cpp -lquadmath; the original run used g++-14, the scripted build uses gcc/13.3.0 and reproduces the stored output exactly)
  (x86-64, no FMA, no fast-math, so `float` is true binary32 and `double` true binary64.)

## What was modelled

Two columns (the edge's cells 0 and 1), N = 32 layers, DC = 4 km, equal-pressure layers per column, T = 12 - 2e-7 p, S = 34 + 2.5e-8 p
(the profile of `PGradTest`), EOS = Teos10 75-term polynomial (`teos10_poly.hpp`, Eos.h coefficients).
Floor step = gradient x DC, expressed as an extra bottom pressure of the deeper column (1e4 Pa/m, like the test: 200 m/km -> 8e6 Pa).
Operation order is copied from `PGrad.cpp computeColumnScan` (pass one increments and moments, the anchor with its
`KDeep != KBot` floor correction, the upward recurrence), `PressureGradFiniteVolume::operator()`, `PGradRecon.h`, `PGradFiniteVolume.h`.
`g = 9.80665`, `rho0 = 1026`, 2-point Gauss, linear reconstruction.

Three quantities are compared for every case (all "max over the 32 layers of |Tend|", m/s2):
- `Etot`   = T-arithmetic on the T-built state vs quad arithmetic on the exact (quad-built) state. This is the real error of a T build.
- `Ein`    = quad arithmetic on the T-built state vs quad on the exact state. Error from the *stored* state only (heights, pressures, EOS fields).
- `Earith` = T arithmetic vs quad arithmetic on the *same* T-held inputs. Error from the scan arithmetic only (anchor + recurrence + rest).
`EinZ`, `EinP`, `EinTSE` = like `Ein` but only the heights `GeomZInterface`, only the pressures (interface+mid), only (T,S,SV,dSV/dCt,dSa,dP) taken from the T-built state.
(They are not additive: Z and p errors are correlated through the same layer thicknesses.)
Two ways of making the "T state": `built` (default; pressure, bathymetry D=sum(rho0*alpha*h), Z accumulated, EOS specific volume all in T arithmetic as Omega's VertCoord/EOS do) and `--round` (every stored field is the exact value rounded once to T).

Mixed anchors: the whole anchor block (Z difference, the two short integrals, and the floor-carry integral when `KDeep != KBot`) is evaluated in W from the T-stored inputs
(including T-stored reconstruction slopes), rounded to T, and the recurrence continues in T. W = dd for double builds; W = double, ff, dd, quad for float builds.

## (a) Did I reproduce the doc's anchor numbers?  Partly; see below. The float gate numbers: yes, to 2 digits.

Exactness gate (`PGradTest` group one; flat 4000 m floor, same top and bottom pressure, bulge 7.5e6 Pa), `out_built.txt` section E:

| | FV max\|Tend\| double | FV float | Centered double | Centered float |
|---|---|---|---|---|
| doc 3.7.5 | 3.1e-18 | 3.0e-9 | 3.5e-5 | 3.4e-5 |
| this model | 3.115e-18 (0.052 eps) | 3.031e-9 (0.094 eps) | 3.521e-5 | 3.435e-5 |

So the scan, EOS, builders and arithmetic are faithful: the doc's gate is reproduced (doc: 0.05 / 0.09 eps; here 0.052 / 0.094).

Stepped-floor anchor (`out_built.txt` A0/A1; 4000 m, 32 layers, double, resting state):

| floor grad | doc: formed / left | mine: raw \|dZ*\| | mine: residual (natural floors) | mine: residual (consistent floors) | double-vs-quad |
|---|---|---|---|---|---|
| 1 m/km   | 4.0 m / 1.9e-12   | 3.90 m  | 6.0e-8 (quad value 6.0e-8)  | -7.6e-13 | 5.5e-13 |
| 25 m/km  | 100 m / 2.6e-8    | 97.5 m  | 7.8e-6 (quad 7.8e-6)        | 3.9e-13  | 3.9e-13 |
| 200 m/km | 205.6 m / 1.7e-7  | 48.8 m  | 9.9e-5 (quad 9.9e-5)        | -2.6e-13 | 3.1e-13 |

- Formed magnitude: matches at 1 and 25 m/km (within 2.5 percent, which is alpha*dp/g vs "step = gradient x DC"). It does NOT match at 200 m/km (48.8 m vs 205.6 m).
  I cannot tell which state the doc used there; with `setupSlopingFloorState` at FloorPressDiff = 8e6 Pa (6.4 layers) the within-one-layer rule pairs col-0's floor with col-1's interface 27 and the two heights differ by 48.8 m.
- Residual: not reproduced with the `PGradTest` state. With that state (floors = each column's own midpoint-rule bathymetry) the residual in *exact* quad arithmetic is already 6e-8 ... 1e-4 m.
  It is the difference of the two columns' `VertCoord` midpoint truncations (the doc's own section 3.5.1/5.2 point), not round-off; double reproduces it to 1e-13.
  The doc's 1.9e-12 at 1 m/km is the same size as the double round-off floor of a height near 4000 m (ulp 4.5e-13), and is reproduced in size (7.6e-13) only on a "consistent-floor" state where I prescribe the column-1 depth so the exact anchor is zero. The doc's 25 and 200 m/km values (2.6e-8, 1.7e-7) are far above any round-off and look like truncation of a different state. I could not explain them; they are not a measurement of round-off.
- Consequence for the doc's "nine to twelve digits consumed" sentence: in double, the *arithmetic* error of the anchor against quad on the same inputs is 1e-16 ... 1e-14 m (section D), i.e. 12-15 digits retained of a 4-120 m quantity. The 1e-12 residual is the stored height, not the arithmetic.

## (b) Error vs type vs floor gradient vs depth (resting state, `built`, max-layer |Tend| error, m/s2)

Depth 4000 m (`out_built.txt` B0; single realisation, so noisy, see the jitter table for medians):

| grad m/km | \|dZ*\| m | float Etot | float Ein | float Earith | double Etot | double Earith | Centered (quad) | Centered float err | Centered double err |
|---|---|---|---|---|---|---|---|---|---|
| 1   | 3.90 | 3.0e-7 | 2.9e-7 | 1.8e-9 | 1.4e-15 | 2.4e-18 | 4.7e-8 | 3.1e-6 | 3.2e-15 |
| 5   | 19.5 | 7.7e-7 | 7.7e-7 | 2.0e-9 | 1.1e-16 | 9.1e-18 | 2.3e-7 | 3.5e-6 | 1.7e-15 |
| 25  | 97.5 | 1.1e-6 | 1.1e-6 | 1.1e-8 | 9.5e-16 | 1.3e-17 | 1.2e-6 | 1.9e-6 | 1.7e-15 |
| 100 | 121.9 | 2.1e-6 | 2.1e-6 | 1.2e-8 | 1.7e-15 | 1.9e-17 | 5.5e-6 | 3.5e-6 | 2.0e-15 |
| 200 | 48.8 | 5.5e-7 | 5.5e-7 | 4.1e-9 | 7.7e-16 | 2.0e-18 | 1.7e-5 | 1.8e-6 | 1.9e-15 |

Median / max over 64 jittered depths (`out_built.txt` F; float; `built` | `--round`), 25 m/km:

| depth | float Etot median / max (built) | float Etot median / max (--round) | double Etot median (built) | float Earith median / max |
|---|---|---|---|---|
| 500 m  | 1.1e-7 / 3.5e-7 | 4.3e-8 / 1.1e-7 | 1.8e-16 | 5.0e-10 / 2.5e-9 |
| 1000 m | 2.4e-7 / 1.8e-6 | 7.2e-8 / 2.4e-7 | 5.2e-16 | 1.4e-9 / 7.6e-9 |
| 2000 m | 4.1e-7 / 2.3e-6 | 1.7e-7 / 5.8e-7 | 8.9e-16 | 2.9e-9 / 9.3e-9 |
| 4000 m | 2.2e-6 / 8.2e-6 | 2.1e-7 / 9.1e-7 | 1.6e-15 | 7.8e-9 / 3.0e-8 |
| 5000 m | 5.0e-6 / 1.1e-5 | 3.1e-7 / 1.0e-6 | 2.4e-15 | 7.6e-9 / 2.7e-8 |

Depth dependence is roughly linear in depth (as ulp of Z and p); gradient dependence of Etot is weak (1 vs 200 m/km: same order). Baroclinic variant (B1, column 1 0.01 K warmer): max|Tend| about 1e-5 m/s2, errors unchanged, so relative error in float is roughly 10-30 percent (median) at 4000 m and about 1 percent at 500 m; double is 1e-10 relative.
Anchor quantity formed and cancelled: 4-122 m (table B0, column |dZ*|). Float anchor result error vs quad on same inputs: 1e-7 ... 5e-6 m; double: 1e-16 ... 1e-14 m.

## (c) Verdict

Float Omega over steep topography, in this two-column resting-state model, is limited by **stored-state rounding (GeomZInterface and PressureInterface, plus the EOS noise in specific volume that builds D)**, not by the anchor arithmetic and not by the remainder of the scan.
- Etot is within a few percent of Ein in every float case: nearly all of the error is already present when the inputs are rounded, with quad arithmetic.
  Z only: 1e-7 ... 3e-6 m/s2 (height error 1e-4 ... 4e-3 m); pressure only: up to 5e-6 (floor pressure off by 8 Pa); T,S,EOS fields: 1e-9 ... 2e-8.
  Anchor arithmetic in float contributes 1e-9 ... 3e-8, i.e. 100 to 1000 times less, and the rest of the scan about 1e-9.
- It is not a slope effect. A 4 m step (1 m/km) already gives 3e-7 ... 9e-6 m/s2 at 4000 m. The error scales with depth, not with gradient.
- Double is limited the same way, 7 orders lower (1e-15, ulp of 4000 m); its arithmetic error is 1e-17.
- "Neither": float FV is still 2-10 times better than the centered scheme in float (Centered float error 2e-6 ... 4e-6 m/s2 at every gradient, because it forms ~4e4 J/kg Montgomery terms and cancels them; FV float 3e-7 ... 2e-6 at 4000 m). So float FV is not catastrophic, but at 4000 m the stored-state error is roughly 10-30 percent of a 0.01 K / 4 km baroclinic PGF (about 1e-5 m/s2), and about 1 percent at 500 m.

## (d) How much does a wider-type anchor help?

Computing only the anchor block in W (D0/D1 and F2):
- float -> double/ff/dd/quad (identical results): anchor arithmetic error 1e-6 ... 5e-6 m drops to 1e-13 ... 7e-10 m. `Earith` (scan arithmetic error) falls 8e-9 -> 1e-9 (median, 25 m/km, 4000 m), 6e-9 -> 1e-9 (100 m/km), 4e-9 -> 1.1e-9 (200 m/km); at 1 m/km no change (1.6e-9 -> 1.5e-9). The floor 1e-9 is the rest of the scan (float p and T lookup rounding).
  **`Etot` does not change at all** (2.2e-6 -> 2.2e-6): the stored Z and p still carry the rounding. ff is as good as double or dd here, because only the arithmetic is widened.
- double -> dd: `Earith` 1.3e-17 -> 2.6e-18 (25 m/km). `Etot` unchanged at 1.6e-15.
- Is the anchor the only problem spot in the arithmetic? Almost: with an ideal (quad) anchor the remaining arithmetic error is flat at about 1e-9 m/s2 (float) / 2e-18 (double) at every gradient, so the anchor is the part that grows with the step; the rest of the scan limits next.
- Widening the anchor can only pay off if the heights and pressures it reads are stored wider than T (e.g. GeomZInterface and floor pressures in double in a float build). I did not construct that variant (see assumptions).

## (e) Assumptions and unclear/contradictory items

Measured here (this model, this state): everything in the tables. Inferred: statements about a real Omega float run, about the sigma instability, and about the doc's missing state.

Assumptions
1. Two columns, N = 32, DC = 4 km, resting profile linear in pressure (the `PGradTest` state), equal-pressure layers per column, 2-point Gauss, TEOS-10 EOS. No partial cells, no tracer limiter, no time stepping, no mesh with many edges. Only one edge, one error "max over layers" per state.
2. `built` mode evaluates specific volume with `Teos10<T>::specVol` (Decimal coefficients, operation order from Eos.h) but the three derivatives are the exact-polynomial derivatives (quad central differences, error < 1e-20) at the T-held inputs, rounded once to T. Omega would evaluate them in T arithmetic; their error multiplies a horizontal contrast that is zero on this state, so I expect this to matter little, but it is not measured.
3. Model constants (g, rho0, profile coefficients, floor pressure offset) are first rounded to T and then used exactly by the quad oracle, so "error" never contains a different value of g or of the profile.
4. Oracle = same algorithm in `__float128` on a quad-built state. Its own value on the natural-floor state is the scheme's truncation residual (1e-8 ... 1e-4 m in the anchor); it is subtracted out of every error, as it should be, and is reported as "resid quad".
5. Gauss nodes: the 20-digit literals of Omega parsed to T, and parsed to quad for the oracle.
6. The scan is evaluated in serial layer order (`parallelScanInner` on a GPU can group the sum differently); no FMA contraction (a GPU build contracts; that changes rounding, not the order of magnitude).
7. The mixed anchor reads the T-stored slopes (recomputing them in W would cost more but would not change the conclusion that stored inputs dominate).
8. "Stored heights wider than T" hypothetical was not built. An attempt (heights from the exact state with pressures left in float) mixes inconsistent fields and mostly measured pressure rounding, so I removed it.
9. Float pressure accumulation: `VertCoord::computePressure` sums 32 increments of 1.25e6 Pa in float, giving floor pressures that are off by 0 or 8 Pa (ulp 4 Pa at 4e7); the exact error depends on rounding luck, which is why a jitter table is given.

Unclear or contradictory in the doc/code
- The doc's anchor numbers (sec 3.5.1: 4.0 m -> 1.9e-12, 100 m -> 2.6e-8, 205.6 m -> 1.7e-7) are given for "a two-column state with a stepped floor and a profile linear in pressure" without specifying N, layer thickness, whether the floors were prescribed or derived, or the precision. With the `PGradTest` state the formed magnitudes at 1 and 25 m/km agree but 200 m/km (205.6 m) does not, and the residuals do not (they are truncation, 6e-8 .. 1e-4).
  The doc also calls those residuals "digits consumed" by cancellation; in my model they are not round-off (double arithmetic vs quad: 1e-16 ... 1e-14 m). Treat that sentence as unverified.
- 3.7.5 "a single-precision build passes the exactness gate ... the scheme forms no large quantities" is true for the gate state and is reproduced here (3.0e-9). But it does not extend to stepped floors: the gate gives both columns the same floor depth and pressure, so the height difference at the anchor is identically zero and the stored-height rounding cancels exactly. The same gate code with a 4 m floor step (E, "gate+bulge, floor step 4 m") returns 2.2e-6 in float (69 eps), against 3.4e-7 in double/quad (that part is truncation). 5.2's remark that a sloping-floor float test needs a looser (0.15 vs 0.05) gate "since floor heights near 4000 m carry round-off of order 1e-4 m" is the correct diagnosis, and it contradicts the sentence in 3.7.5 that the reduced precision "costs it nothing beyond epsilon itself"; the two statements are about different states, not a true conflict.
- "1 m/km: 4.0 m" appears to be gradient x DC; with the model's rho0*alpha it is 3.90 m. Not important.

## 5. Single-precision exactness gate

Reproduced (`out_built.txt` E): float 3.03e-9 m/s2 (0.094 eps of the cancelling terms), double 3.1e-18 (0.052 eps); Centered 3.4e-5 / 3.5e-5.
Float result next to the stepped-floor result (same builders): float FV = 3.0e-9 on the flat-floor gate, 2.2e-6 (4 m step), 3.1e-7 (100 m step; lucky) , 3.0e-7 (1 m/km sloping), 1.0e-6 (25 m/km), 8.0e-7 (200 m/km). The gate passes in float because it never tests a stepped floor.

## 6. (Optional) Does the sigma-coordinate FV instability have a round-off component?

Not run (needs a full model run). What the numbers here say: the anchor's round-off in double is 1e-17 m/s2 arithmetic and 1e-15 stored-height, both tiny against an instability that reaches static instability in one to three days, so a round-off *seed* alone is unlikely to decide it, but a seed can still be amplified. Experiment that would settle it, on the existing Polaris sigma seamount (the same run that shows the instability): (i) repeat the run with the initial `GeomZInterface`/`PressureInterface` perturbed by 1e-12 relative, and again with a float build; if the onset time (static-instability pair count vs time) and growth rate are unchanged, the growth is deterministic (truncation/discretization); if the onset moves with the perturbation size, there is a round-off component. (ii) Swap in the dd anchor (or `Real=double` with the anchor in quad on host) and see whether the onset changes. (iii) Zero the anchor residual by prescribing the sigma floor consistently (as in A1) and see whether the bottom-layer instability disappears: it removes the truncation part of the anchor residual that the doc says does not vanish on sloping sigma layers.
