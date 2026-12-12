# `xpmath` arithmetic in Omega: performance and numerical behavior

*All numbers below are measured on NVIDIA GB300 (JLSE), one MPI rank, on Omega’s QU240 mesh — not projections.*

## What Omega is, and what we studied

**Omega** is the Kokkos-based ocean component of E3SM (Energy Exascale Earth System Model). It advances temperature, salinity, layer thickness, and velocity on an unstructured mesh of ocean columns. A **kernel family** here means a group of related GPU kernels that do one physical job (equation of state, vertical mixing, tracer/velocity tendencies, and so on).

**[xpmath-kokkos](https://github.com/ReetBarik/xpmath-kokkos)** is a Kokkos-friendly library of extended-precision number types (including float-float and double-double). This study characterizes Omega when selected kernels use xpmath float-float in place of native double arithmetic. Two float-float tiers appear below:

- **`xp::ff`** — standard float-float
- **`xp::ff_fast`** — a faster, slightly looser float-float variant

**Grid used throughout.** Everything here uses Omega’s built-in **QU240** configuration: 7,153 ocean columns, 60 vertical layers (~362k active cell–layer points). Performance figures use a short profiled run; the stability section uses Omega’s official `oQU240` time-stepping (`SplitExplicitRK2`, 1-hour baroclinic step) for **5,000 steps ≈ 208 days**.

Storage stays in double; only the converted arithmetic paths use float-float.

---

## Where the time goes (Perf B)

![Step breakdown by kernel family](../figures/perfB_step_breakdown.png)

*Figure: Omega timestep wall time on QU240, split by converted kernel family, other GPU work, and host/launch idle. Medians over 3 interleaved nsys rounds (50 steady-state steps).*

On the FP64 baseline, the six converted families are **~79% of the step** (~90% of GPU-busy time). The colored bands are:

| Family | Role | FP64 share of step (order) | Behavior under `xp::ff` / `xp::ff_fast` |
|---|---|---|---|
| **EOS** | Seawater density / buoyancy from T, S, pressure | Largest converted slice | Shrinks sharply (≈2.1× / ≈3.0× family speedup) |
| **VertMix** | Vertical mixing of tracers and velocity | Large | Shrinks sharply (≈2.9× / ≈3.1×) |
| **Tendencies** | Main tracer/velocity tendency updates | Large | Nearly flat / slightly slower (memory-bound) |
| **AuxiliaryState** | Derived fields (KE, vorticity, …) | Medium | Modest win (≈1.3× / ≈1.4×) |
| **VertAdv** | Vertical advection | Smaller | Clear win (≈1.4× / ≈1.5×) |
| **PressureGrad** | Horizontal pressure-gradient force | Smaller | Near parity / small win (≈1.00× / ≈1.09×) |

Grey bands (other GPU kernels + launch idle) barely move — they were not converted. End-to-end, the profiled step goes from **~9.07 ms → 6.51 ms (`xp::ff`, 1.39×)** and **6.05 ms (`xp::ff_fast`, 1.50×)**.

---

## Per-kernel speedups (Perf A)

![Per-kernel speedup vs FP64](../figures/perfA_kernel_speedup.png)

*Figure: Speedup of each converted function vs FP64. Bar height = baseline time / patched time; error bars = min–max over 3 rounds.*

Reading the figure by family:

- **Compute-heavy families (EOS, VertMix)** deliver the large wins (often **2–4×** on individual kernels).
- **AuxiliaryState** and **VertAdv** are consistently above 1×.
- **PressureGrad** is mixed: the force kernels speed up; the column scan is near parity.
- A few kernels are **slightly slower than FP64** (notably some Tendencies paths, one VertMix wrapper, one AuxiliaryState helper, one VertAdv helper). Those slowdowns are small and sit on **memory-bound** kernels: float-float does not help much when the GPU is waiting on loads/stores rather than arithmetic. They do not erase the family-level or step-level gains above.

Cumulatively, all converted kernels together are **1.56× (`xp::ff`) / 1.73× (`xp::ff_fast`)** faster than FP64.

---

## Do the answers still look like double? (Digits boxplot)

![Precise decimal digits of converted outputs](../figures/digits_boxplot.png)

*Figure: Precise decimal digits for all 59 quantities written by the 24 converted functions, vs a binary128 reference of the same algorithm on the same double inputs (arithmetic error, not model error). Cap = 16 digits. This audit had 0 non-finite outputs.*

Most quantities keep **~12–15 matching decimal digits** under both float-float tiers — close to double’s own floor on many fields. The **worst tails** (medians down near ~10–12 digits on a few derived quantities such as some tracer Laplacians, dense-mixing depth, and fixed-pressure height increments) are still far above what the chaotic ocean model itself can “feel” over days to months: those quantities are intermediate diagnostics or increments that are dominated by grid-scale physics and trajectory sensitivity long before the 10th digit matters. Zero NaNs/Infs in this audit is the hard pass/fail; the tails are not a stability cliff.

---

## Multi-month stability

Over **208 model days** (5,000 steps) under official `oQU240` settings, the figures below compare `xp::ff` and `xp::ff_fast` trajectories to an FP64 baseline, alongside the spread among pure-FP64 runs that start from microscopically different initial conditions.

![Multi-step stability headline](../figures/stability_headline.png)

*Figure: Difference from the FP64 baseline over 208 days. Gray band = min–max envelope of three pure-FP64 comparisons among two independent 1e-12 relative initial T/S perturbations. (a) worst single-point temperature difference; (b) typical (RMS) difference; (c) map cells differing by > 0.001 °C; (d) vertical interfaces that disagree with FP64 on stable vs. mixing.*

The gray band is not “error of size 1e-12.” The 1e-12 relative nudge to initial temperature and salinity is only a seed (~12 trailing mantissa bits). Ocean dynamics are chaotic: a column that mixes one step earlier or later can create local temperature differences of **tenths to ~1 K**, and those differences spread. After ~7 months the band is roughly **0.5–1.1 K** at the worst point and **~0.003–0.005 K** in the global RMS — that is FP64 disagreeing with FP64, not the size of the seed. Full ocean and climate runs are similarly not bit-reproducible over months; tiny restart, compiler, or parallel-decomposition differences amplify in the same way, and groups treat that as ensemble or chaos sensitivity. The band here uses only two seeds, so its width is a lower bound on the full sensitivity cloud.

Over 208 days, `xp::ff` and `xp::ff_fast` disagree with FP64 by about as much as FP64 already disagrees with a microscopically nudged copy of itself: they behave like additional members of that FP64 sensitivity ensemble rather than like corrupted or runaway physics. Individual snapshots can briefly poke outside a two-seed envelope — pure FP64 noise does too — but there is no monotonic growth away from the band, and at day 208 both tiers sit inside it on all headline metrics.

**Heat and salt.** Total ocean volume matches FP64 to machine precision (`|ΔV/V₀| ≤ 1.9×10⁻¹⁶`). Global mean temperature and salinity show a tiny **linear** drift under float-float, peaking near **`−1.1×10⁻¹¹ K`** and **`−1.2×10⁻¹⁰ PSU`** over 208 days (a few parts in `10¹²` relative to the ocean mean). FP64’s own tracer drift over the same period remains closer to roundoff (`~10⁻¹⁵ K`, `~10⁻¹³ PSU`).

**Compute time over the same 208 days.** On the long `SplitExplicitRK2` runs (same node), measured **`doStep` compute** time improved by **1.21× (`xp::ff`)** and **1.26× (`xp::ff_fast`)** versus the FP64 baseline.

---

## Bottom line

On QU240 / GB300, most of the 24 converted kernels sped up — typically in the **~1.3–4×** range, with a few memory-bound kernels near parity or slightly slower — which reduced profiled timestep wall time by about **28% (`xp::ff`)** and **33% (`xp::ff_fast`)**. Over 208 model days, the `xp::ff` and `xp::ff_fast` trajectories stayed inside the model’s own FP64 chaos envelope, with only a microscopically small linear heat/salt drift.
