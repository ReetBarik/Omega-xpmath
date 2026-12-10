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
LABEL = {"double": "double (baseline)", "ff": "ff", "ff_fast": "ff_fast"}
VARIANTS = ["baseline", "ff", "ff_fast"]
KEY = {"baseline": "double", "ff": "ff", "ff_fast": "ff_fast"}
KERNELS = ["computeSpecVolAndDerivs", "computeBruntVaisalaFreqSq", "computeSpecVolDisp"]
KMARK = {"computeSpecVolAndDerivs": "o", "computeBruntVaisalaFreqSq": "s",
         "computeSpecVolDisp": "^"}
QU240_N = 7153 * 60
CONTEXT = "Omega QU240, 1 rank, 1 GB300, 49 steady-state steps, 3 interleaved rounds (nsys)"

ROWS = []  # (figure, quantity, series, value, err_lo, err_hi, unit, source)


def rec(fig, qty, series, val, lo, hi, unit, src):
    ROWS.append((fig, qty, series, "%.6g" % val, "" if lo is None else "%.6g" % lo,
                 "" if hi is None else "%.6g" % hi, unit, src))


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
        assert all(x["nwin"] == 49 for x in out[v])
    return out


def load_timings(res):
    t = {}
    pat = re.compile(r"run=(\d+) RESULT variant=(\S+) N=(\d+) .*?med_ms=([\d.]+)")
    for line in (res / "eos_gpu/timings.txt").read_text().splitlines():
        m = pat.search(line)
        if m:
            t.setdefault((m.group(2), int(m.group(3))), {})[int(m.group(1))] = float(m.group(4))
    return t


def load_omegasize(res):
    txt = (res / "ncu/omegasize_micro_summary.txt").read_text()
    dur = {}
    for m in re.finditer(r"^eos_(\w+)\s+n=\d+ dur\s+([\d.]+) us", txt, re.M):
        dur[m.group(1)] = float(m.group(2))
    return dur, txt


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(str(out / ("%s.%s" % (name, ext))), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out / (name + ".png"))


# ---------------------------------------------------------------- F-A
def kernel_speedups(nsys):
    """returns sp[kernel][tier] = (value, lo, hi), tm[kernel][variant] = median us/launch"""
    sp, tm = {}, {}
    for k in KERNELS:
        base = np.array([x[k]["avg"] for x in nsys["baseline"]])
        bmed = float(np.median(base))
        tm[k] = {"baseline": bmed}
        sp[k] = {}
        for v in ("ff", "ff_fast"):
            p = np.array([x[k]["avg"] for x in nsys[v]])
            tm[k][v] = float(np.median(p))
            # value: median baseline / median patched; spread: median baseline / each patched round
            r = bmed / p
            sp[k][v] = (bmed / float(np.median(p)), float(r.min()), float(r.max()))
    return sp, tm


def fig_a(nsys, out):
    sp, tm = kernel_speedups(nsys)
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
            ax.text(x[i] + off, 0.08, "%.1f \u00b5s" % tm[k][v], ha="center", va="bottom",
                    fontsize=9, color="white", rotation=90)
            rec("F-A", "speedup_vs_double", "%s/%s" % (k, v), y[i], lo[i], hi[i], "x", src)
            rec("F-A", "time_per_launch", "%s/%s" % (k, v), tm[k][v], None, None, "us", src)
    for i, k in enumerate(KERNELS):
        rec("F-A", "time_per_launch", "%s/double" % k, tm[k]["baseline"], None, None, "us", src)
    ax.axhline(1.0, color="k", ls="--", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(["Eos::%s\n(double: %.1f \u00b5s/launch)" % (k, tm[k]["baseline"])
                        for k in KERNELS], fontsize=9)
    ax.set_ylabel("Speedup vs double (per kernel launch)")
    ax.set_ylim(0, 3.7)
    ax.grid(axis="y", alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=True)
    fig.suptitle("Omega EOS kernels: per-launch speedup of float-float over double", fontsize=12)
    ax.set_title(CONTEXT + ".\nBar = median-of-rounds baseline / median-of-rounds patched; "
                 "error bar = min..max over the 3 rounds.\nTime inside bars = patched \u00b5s per "
                 "launch. Measured, not projected.", fontsize=8)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save(fig, out, "perfA_kernel_speedup")
    return sp, tm


# ---------------------------------------------------------------- F-B
def fig_b(nsys, out):
    src = "results/omega_patched_eos/nsys/breakdown_{baseline,ff,ff_fast}_r{1,2,3}.txt"
    med = lambda v, f: float(np.median([f(x) for x in nsys[v]]))
    wall = {v: med(v, lambda x: x["wall"]) for v in VARIANTS}
    eos = {v: med(v, lambda x: x["eos_family"]) for v in VARIANTS}
    other = {v: wall[v] - eos[v] for v in VARIANTS}
    fig, ax = plt.subplots(figsize=(7.5, 5.6))
    x = np.arange(3)
    ax.bar(x, [other[v] / 1e3 for v in VARIANTS], 0.6, bottom=[eos[v] / 1e3 for v in VARIANTS],
           color="#d9d9d9", edgecolor="k", linewidth=0.5, label="everything else")
    for i, v in enumerate(VARIANTS):
        ax.bar(x[i], eos[v] / 1e3, 0.6, color=COL[KEY[v]], edgecolor="k", linewidth=0.5,
               label="EOS kernels (all Eos:: launches)" if i == 0 else "_nolegend_")
        share = 100 * eos[v] / wall[v]
        spd = wall["baseline"] / wall[v]
        wr = [x_["wall"] for x_ in nsys[v]]
        ax.text(x[i], eos[v] / 2e3, "EOS %.2f ms\n%.1f%% of step" % (eos[v] / 1e3, share),
                ha="center", va="center", fontsize=9, color="white", fontweight="bold")
        ax.text(x[i], eos[v] / 1e3 + other[v] / 2e3, "%.2f ms" % (other[v] / 1e3), ha="center",
                va="center", fontsize=9)
        ax.text(x[i], wall[v] / 1e3 + 0.12,
                "%.2f ms" % (wall[v] / 1e3) + ("" if v == "baseline" else "\n%.3fx" % spd),
                ha="center", va="bottom", fontsize=9, fontweight="bold")
        s = KEY[v]
        rec("F-B", "step_wall", s, wall[v] / 1e3, min(wr) / 1e3, max(wr) / 1e3, "ms", src)
        rec("F-B", "eos_family_time", s, eos[v] / 1e3,
            min(x_["eos_family"] for x_ in nsys[v]) / 1e3,
            max(x_["eos_family"] for x_ in nsys[v]) / 1e3, "ms", src)
        rec("F-B", "everything_else", s, other[v] / 1e3, None, None, "ms",
            src + " (step wall - EOS family; includes GPU idle gaps)")
        rec("F-B", "eos_share_of_step", s, share, None, None, "%", src)
        rec("F-B", "step_speedup", s, spd, wall["baseline"] / max(wr), wall["baseline"] / min(wr),
            "x", src + " (min/max: median baseline wall / each patched round)")
    ax.set_xticks(x)
    ax.set_xticklabels(["double\n(baseline)", "ff", "ff_fast"])
    ax.set_ylabel("Steady-state step time (ms)")
    ax.set_ylim(0, 11.8)
    ax.grid(axis="y", alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", frameon=True, fontsize=9, ncol=2)
    fig.suptitle("Omega whole-step time: EOS kernels vs the rest", fontsize=12)
    ax.set_title(CONTEXT + ".\nStep time = mean step wall (median of rounds); EOS = GPU time of all "
                 "Eos:: kernels;\n'everything else' = step wall minus EOS (includes idle gaps). "
                 "Step speedups are measured.", fontsize=8)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save(fig, out, "perfB_step_breakdown")
    return wall, eos


# ---------------------------------------------------------------- F-C
def fig_c(res, sp, out):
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
                    label="microbenchmark %s (specific volume only)" % v)
    ax.axhline(1.0, color="k", ls="--", lw=1)
    ax.axvline(QU240_N, color="k", ls="--", lw=1)
    ax.text(QU240_N * 1.08, 3.62, "QU240: 7153 cells x 60 layers\n= 429,180 points / launch",
            fontsize=8, va="top")
    rec("F-C", "qu240_points_per_launch", "QU240", QU240_N, None, None, "points",
        "7153 cells x 60 layers (README / nsys launch grid in results/omega_patched_eos/nsys/summary.txt)")
    # measured Omega kernels (offset in x by +-8% only so markers do not overlap)
    srcA = "results/omega_patched_eos/nsys/breakdown_*_r{1,2,3}.txt"
    xo = {KERNELS[0]: 0.88, KERNELS[1]: 1.0, KERNELS[2]: 1.13}
    for k in KERNELS:
        for v in ("ff", "ff_fast"):
            val, lo, hi = sp[k][v]
            ax.errorbar([QU240_N * xo[k]], [val], yerr=[[val - lo], [hi - val]], color=COL[v],
                        marker=KMARK[k], mec="k", ms=8, capsize=2, ls="none")
            rec("F-C", "omega_kernel_speedup", "%s/%s" % (k, v), val, lo, hi, "x", srcA)
    # Omega-size microbenchmark (ncu)
    dur, _ = load_omegasize(res)
    srcN = "results/ncu/omegasize_micro_summary.txt (copied from /home/rbarik/omega-xpmath-eos/omega_run/ncu)"
    for v in ("ff", "ff_fast"):
        val = dur["double"] / dur[v]
        ax.plot([QU240_N], [val], marker="*", ms=15, color=COL[v], mec="k", ls="none")
        rec("F-C", "omegasize_microbench_speedup", "%s/N=%d" % (v, QU240_N), val, None, None, "x",
            srcN + "; ncu duration, mean of 5 launches: double %.1f us, %s %.1f us"
            % (dur["double"], v, dur[v]))
    ax.set_xscale("log")
    ax.set_ylim(0.6, 3.8)
    ax.set_xlabel("Number of points N per EOS launch")
    ax.set_ylabel("Speedup vs double")
    ax.grid(axis="y", alpha=0.35)
    ax.grid(axis="x", alpha=0.15)
    ax.set_axisbelow(True)
    # legend: colours + marker key
    from matplotlib.lines import Line2D
    h, l = ax.get_legend_handles_labels()
    for k in KERNELS:
        h.append(Line2D([], [], marker=KMARK[k], color="w", mfc="#bbbbbb", mec="k", ms=8))
        l.append("Omega Eos::%s (measured, QU240)" % k)
    h.append(Line2D([], [], marker="*", color="w", mfc="#bbbbbb", mec="k", ms=14))
    l.append("microbenchmark at N=429,180 (ncu)")
    ax.legend(h, l, loc="lower right", frameon=True, fontsize=7.5, bbox_to_anchor=(1.0, 0.07))
    fig.suptitle("Does QU240 saturate the GPU? EOS speedup vs problem size", fontsize=12)
    ax.set_title("Curves: standalone microbenchmark = specific-volume polynomial ONLY, GB300 "
                 "(not Omega); 3 launches/N, median, bars = min/max.\nMarkers at the dashed line: "
                 "real Omega kernels (" + CONTEXT + "); x-offsets of +-10% are only for "
                 "legibility.", fontsize=8)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save(fig, out, "perfC_speedup_vs_size")
    return micro, Ns, dur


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
    fig_c(a.results, sp, a.out)
    with open(str(a.out / "data/perf_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["figure", "quantity", "series", "value", "err_lo", "err_hi", "unit", "source"])
        w.writerows(ROWS)
    print("wrote", a.out / "data/perf_summary.csv")


if __name__ == "__main__":
    main()
