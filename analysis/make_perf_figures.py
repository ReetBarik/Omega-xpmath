#!/usr/bin/env python3
"""Performance figures for the xpmath-patched Omega EOS kernels (F-A, F-B, F-C).

Reads ONLY files under results/ (no GPU needed). Writes figures/*.png (300 dpi), figures/*.pdf
and figures/data/perf_summary.csv (every plotted number + its source file).

    python3 analysis/make_perf_figures.py [--results results] [--out figures]

Needs python3 with numpy and matplotlib (tested numpy 1.19, matplotlib 3.3).

Style reused from error_analysis/float/plot_kokkos_fp64_speedup.py: default matplotlib font
and sizes (axis titles 10-12 pt), horizontal grid only (alpha 0.35, axisbelow), grouped bars with
width 0.82/n_bars, framed legend, suptitle 12 pt, argparse CLI. Colours are fixed here so that
double / ff / ff_fast are identical in all figures.

Time convention: F-A and F-B report CUMULATIVE GPU/step time over NSTEPS profiled steps
(per-step mean from analyze_prof.py times NSTEPS). Speedups are ratios and are unaffected.
"""
import argparse
import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COL = {"double": "#7f7f7f", "ff": "#1f77b4", "ff_fast": "#d95f02"}
LABEL = {"double": "FP64 (baseline)", "ff": "xp::ff", "ff_fast": "xp::ff_fast"}
VARIANTS = ["baseline", "ff", "ff_fast"]
KEY = {"baseline": "double", "ff": "ff", "ff_fast": "ff_fast"}
KERNELS = ["computeSpecVolAndDerivs", "computeBruntVaisalaFreqSq", "computeSpecVolDisp"]
NSTEPS = 50  # profiled steady-state steps per nsys round (60 run, 9 warm-up, 50 windows)
CONTEXT = "Omega QU240, 1 rank, 1 GB300, %d steady-state steps, 3 interleaved rounds (nsys)" % NSTEPS
STEP_LABEL = "Profiled steps = %d" % NSTEPS

ROWS = []  # (figure, quantity, series, value, err_lo, err_hi, unit, source)


def rec(fig, qty, series, val, lo, hi, unit, src):
    ROWS.append((fig, qty, series, "%.6g" % val, "" if lo is None else "%.6g" % lo,
                 "" if hi is None else "%.6g" % hi, unit, src))


def cum_ms(us_per_step):
    """per-step microseconds -> cumulative milliseconds over NSTEPS profiled steps"""
    return us_per_step * NSTEPS / 1e3


def steps_legend(ax, **kw):
    """legend with an extra text-only entry 'Profiled steps = N' (no bars overlapped)"""
    handles, labels = ax.get_legend_handles_labels()
    handles.append(matplotlib.lines.Line2D([], [], linestyle="none", marker=None))
    labels.append(STEP_LABEL)
    return ax.legend(handles, labels, **kw)


# ---------------------------------------------------------------- parsers
def parse_breakdown(path):
    txt = path.read_text()
    d = {}
    d["wall"] = float(re.search(r"mean step wall = ([\d.]+) us", txt).group(1))
    d["busy"] = float(re.search(r"GPU busy \(kernel union\) = ([\d.]+) us/step", txt).group(1))
    d["nwin"] = int(re.search(r"steady-state windows: (\d+)", txt).group(1))
    d["eos_family"] = float(re.search(r"^Eos\s+([\d.]+)", txt, re.M).group(1))
    for k in KERNELS:
        m = re.search(r"^OMEGA::Eos::%s\s+([\d.]+)\s+[\d.]+\s+([\d.]+)\s+([\d.]+)" % k, txt, re.M)
        d[k] = {"us_step": float(m.group(1)), "n": float(m.group(2)), "avg": float(m.group(3))}
    return d


def load_nsys(res):
    out = {}
    for v in VARIANTS:
        out[v] = [parse_breakdown(res / ("omega_patched_eos/nsys/breakdown_%s_r%d.txt" % (v, r)))
                  for r in (1, 2, 3)]
        assert all(x["nwin"] == NSTEPS for x in out[v])
    return out


def load_timings(res):
    t = {}
    pat = re.compile(r"run=(\d+) RESULT variant=(\S+) N=(\d+) .*?med_ms=([\d.]+)")
    for line in (res / "eos_gpu/timings.txt").read_text().splitlines():
        m = pat.search(line)
        if m:
            t.setdefault((m.group(2), int(m.group(3))), {})[int(m.group(1))] = float(m.group(4))
    return t


def save(fig, out, name, caption=None):
    for ext in ("png", "pdf"):
        fig.savefig(str(out / ("%s.%s" % (name, ext))), dpi=300, bbox_inches="tight")
    plt.close(fig)
    if caption:
        (out / ("%s.txt" % name)).write_text(caption.strip() + "\n")
    print("wrote", out / (name + ".png"))


# ---------------------------------------------------------------- F-A
def kernel_speedups(nsys):
    """sp[kernel][tier] = (speedup, min, max); tm[kernel][variant] = cumulative NSTEPS-step
    kernel time in ms (median over rounds); us[kernel][variant] = per-launch median us"""
    sp, tm, us = {}, {}, {}
    for k in KERNELS:
        base = np.array([x[k]["us_step"] for x in nsys["baseline"]])
        bmed = float(np.median(base))
        tm[k] = {"baseline": cum_ms(bmed)}
        us[k] = {"baseline": float(np.median([x[k]["avg"] for x in nsys["baseline"]]))}
        sp[k] = {}
        for v in ("ff", "ff_fast"):
            p = np.array([x[k]["us_step"] for x in nsys[v]])
            pmed = float(np.median(p))
            tm[k][v] = cum_ms(pmed)
            us[k][v] = float(np.median([x[k]["avg"] for x in nsys[v]]))
            # value: median baseline / median patched; spread: median baseline / each patched round
            r = bmed / p
            sp[k][v] = (bmed / pmed, float(r.min()), float(r.max()))
    return sp, tm, us


def fig_a(nsys, out):
    sp, tm, us = kernel_speedups(nsys)
    src = "results/omega_patched_eos/nsys/breakdown_{baseline,ff,ff_fast}_r{1,2,3}.txt"
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    x = np.arange(len(KERNELS), dtype=float)
    bw = 0.82 / 2
    for j, v in enumerate(("ff", "ff_fast")):
        off = (j - 0.5) * bw
        y = np.array([sp[k][v][0] for k in KERNELS])
        lo = np.array([sp[k][v][1] for k in KERNELS])
        hi = np.array([sp[k][v][2] for k in KERNELS])
        ax.bar(x + off, y, bw, color=COL[v], label=LABEL[v], edgecolor="k", linewidth=0.5,
               yerr=[y - lo, hi - y], capsize=4, error_kw={"elinewidth": 1})
        for i, k in enumerate(KERNELS):
            ax.text(x[i] + off, hi[i] + 0.05, "%.2fx" % y[i], ha="center", va="bottom",
                    fontsize=9, fontweight="bold")
            ax.text(x[i] + off, 0.08, "%.1f ms" % tm[k][v], ha="center", va="bottom",
                    fontsize=9, color="white", rotation=90)
            rec("F-A", "speedup_vs_double", "%s/%s" % (k, v), y[i], lo[i], hi[i], "x", src)
            rec("F-A", "cumulative_time_%dsteps" % NSTEPS, "%s/%s" % (k, v), tm[k][v], None, None,
                "ms", src)
            rec("F-A", "time_per_launch", "%s/%s" % (k, v), us[k][v], None, None, "us", src)
    for k in KERNELS:
        rec("F-A", "cumulative_time_%dsteps" % NSTEPS, "%s/double" % k, tm[k]["baseline"], None,
            None, "ms", src)
        rec("F-A", "time_per_launch", "%s/double" % k, us[k]["baseline"], None, None, "us", src)
    ax.axhline(1.0, color="k", ls="--", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(["Eos::%s\n(FP64: %.1f ms)" % (k, tm[k]["baseline"])
                        for k in KERNELS], fontsize=9)
    ax.set_xlabel("Omega EOS Kernels", fontsize=11)
    ax.set_ylabel("Speedup vs. FP64", fontsize=11)
    ax.set_ylim(0, 4.3)
    ax.grid(axis="y", alpha=0.35)
    ax.set_axisbelow(True)
    steps_legend(ax, loc="upper center", ncol=3, frameon=True)
    ax.set_title("Omega EOS Kernels: Speedup of xp::ff and xp::ff_fast over FP64", fontsize=12)
    fig.tight_layout()
    caption = (
        "Speedup of xp::ff and xp::ff_fast over FP64 (double) for the three converted Omega "
        "TEOS-10 EOS kernels (" + CONTEXT + "). Bar height is median-of-rounds baseline time "
        "divided by median-of-rounds patched time; error bars show min to max across the 3 "
        "rounds. Times inside bars are the cumulative GPU time of that kernel over the %d "
        "profiled steps; baseline FP64 cumulative times are in the x-axis tick labels. "
        "Measured, not projected." % NSTEPS
    )
    save(fig, out, "perfA_kernel_speedup", caption)
    return sp, tm


# ---------------------------------------------------------------- F-B
def fig_b(nsys, out):
    src = "results/omega_patched_eos/nsys/breakdown_{baseline,ff,ff_fast}_r{1,2,3}.txt"
    med = lambda v, f: float(np.median([f(x) for x in nsys[v]]))
    wall = {v: cum_ms(med(v, lambda x: x["wall"])) for v in VARIANTS}
    eos = {v: cum_ms(med(v, lambda x: x["eos_family"])) for v in VARIANTS}
    other = {v: wall[v] - eos[v] for v in VARIANTS}
    fig, ax = plt.subplots(figsize=(7.5, 5.6))
    x = np.arange(3)
    ax.bar(x, [other[v] for v in VARIANTS], 0.6, bottom=[eos[v] for v in VARIANTS],
           color="#d9d9d9", edgecolor="k", linewidth=0.5, label="everything else")
    ymax = 1.2 * wall["baseline"]
    for i, v in enumerate(VARIANTS):
        ax.bar(x[i], eos[v], 0.6, color=COL[KEY[v]], edgecolor="k", linewidth=0.5,
               label="EOS kernels (all Eos:: launches)" if i == 0 else "_nolegend_")
        share = 100 * eos[v] / wall[v]
        spd = wall["baseline"] / wall[v]
        wr = [cum_ms(x_["wall"]) for x_ in nsys[v]]
        er = [cum_ms(x_["eos_family"]) for x_ in nsys[v]]
        ax.text(x[i], eos[v] / 2, "EOS %.1f ms\n%.1f%% of step" % (eos[v], share),
                ha="center", va="center", fontsize=9, color="white", fontweight="bold")
        ax.text(x[i], eos[v] + other[v] / 2, "%.1f ms" % other[v], ha="center",
                va="center", fontsize=9)
        ax.text(x[i], wall[v] + 0.015 * ymax,
                "%.1f ms" % wall[v] + ("" if v == "baseline" else "\n%.3fx" % spd),
                ha="center", va="bottom", fontsize=9, fontweight="bold")
        s = KEY[v]
        rec("F-B", "step_wall_cumulative_%dsteps" % NSTEPS, s, wall[v], min(wr), max(wr), "ms",
            src)
        rec("F-B", "step_wall_per_step", s, wall[v] / NSTEPS, min(wr) / NSTEPS, max(wr) / NSTEPS,
            "ms", src)
        rec("F-B", "eos_family_cumulative_%dsteps" % NSTEPS, s, eos[v], min(er), max(er), "ms",
            src)
        rec("F-B", "everything_else_cumulative_%dsteps" % NSTEPS, s, other[v], None, None, "ms",
            src + " (step wall - EOS family; includes GPU idle gaps)")
        rec("F-B", "eos_share_of_step", s, share, None, None, "%", src)
        rec("F-B", "step_speedup", s, spd, wall["baseline"] / max(wr), wall["baseline"] / min(wr),
            "x", src + " (min/max: median baseline wall / each patched round)")
    ax.set_ylim(0, ymax)
    ax.set_xticks(x)
    ax.set_xticklabels(["FP64\n(baseline)", "xp::ff", "xp::ff_fast"])
    ax.set_ylabel("Cumulative step time over %d steps (ms)" % NSTEPS, fontsize=11)
    ax.grid(axis="y", alpha=0.35)
    ax.set_axisbelow(True)
    steps_legend(ax, loc="upper center", frameon=True, fontsize=9, ncol=2)
    ax.set_title("Omega Whole-Step Time: EOS Kernels vs. Everything Else", fontsize=12)
    fig.tight_layout()
    caption = (
        "Cumulative Omega timestep wall time (" + CONTEXT + "), split into GPU time of all Eos:: kernels and everything else (step wall minus EOS, "
        "including GPU idle gaps). Bars are medians over the 3 rounds. Step speedups are measured."
    )
    save(fig, out, "perfB_step_breakdown", caption)
    return wall, eos


# ---------------------------------------------------------------- F-C
def fig_c(res, out):
    t = load_timings(res)
    srcT = "results/eos_gpu/timings.txt"
    Ns = sorted({n for (_, n) in t})
    fig, ax = plt.subplots(figsize=(8.5, 5.6))
    micro = {}
    for v in ("ff", "ff_fast"):
        y, lo, hi = [], [], []
        for n in Ns:
            runs = sorted(t[("double", n)])
            assert len(runs) == 3 and len(t[(v, n)]) == 3
            # median over launches; error bars = min/max of per-run (paired) ratios
            ratios = np.array([t[("double", n)][r] / t[(v, n)][r] for r in runs])
            val = float(np.median([t[("double", n)][r] for r in runs]) /
                        np.median([t[(v, n)][r] for r in runs]))
            y.append(val)
            lo.append(float(ratios.min()))
            hi.append(float(ratios.max()))
            rec("F-C", "microbench_speedup", "%s/N=%d" % (v, n), val, ratios.min(), ratios.max(),
                "x", srcT + " (med_ms; value=median double/median variant over 3 runs; "
                "min/max of paired per-run ratios)")
        y, lo, hi = map(np.array, (y, lo, hi))
        micro[v] = y
        ax.errorbar(Ns, y, yerr=[y - lo, hi - y], color=COL[v], marker="o", capsize=3,
                    label=LABEL[v])
    ax.axhline(1.0, color="k", ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_ylim(0.8, 3.8)
    ax.set_xlabel("Number of points (N)", fontsize=11)
    ax.set_ylabel("Speedup vs. FP64", fontsize=11)
    ax.grid(axis="y", alpha=0.35)
    ax.grid(axis="x", alpha=0.15)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=True, fontsize=9)
    ax.set_title("EOS Microbenchmark: Speedup of xp::ff and xp::ff_fast vs. Problem Size",
                 fontsize=12)
    fig.tight_layout()
    caption = (
        "Speedup of xp::ff and xp::ff_fast over FP64 (double) as a function of problem size N "
        "for the standalone TEOS-10 specific-volume polynomial microbenchmark on a GB300 "
        "(3 launches per N; median with min..max error bars)."
    )
    save(fig, out, "perfC_speedup_vs_size", caption)
    return micro, Ns, None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    root = Path(__file__).resolve().parent.parent
    ap.add_argument("--results", type=Path, default=root / "results")
    ap.add_argument("--out", type=Path, default=root / "figures")
    a = ap.parse_args()
    (a.out / "data").mkdir(parents=True, exist_ok=True)
    nsys = load_nsys(a.results)
    sp, tm = fig_a(nsys, a.out)
    fig_b(nsys, a.out)
    fig_c(a.results, a.out)
    with open(str(a.out / "data/perf_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["figure", "quantity", "series", "value", "err_lo", "err_hi", "unit", "source"])
        w.writerows(ROWS)
    print("wrote", a.out / "data/perf_summary.csv")


if __name__ == "__main__":
    main()
