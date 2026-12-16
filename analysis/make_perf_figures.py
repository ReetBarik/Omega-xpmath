#!/usr/bin/env python3
"""Performance figures for the xpmath-converted Omega kernels (perf A, perf B, perf C).

Reads ONLY files under results/GB300/ (no GPU needed). Writes figures/GB300/*.png (300 dpi),
figures/GB300/*.pdf and figures/GB300/data/perf_summary.csv (every plotted number + its source
file).

    python3 analysis/make_perf_figures.py [--results results/GB300] [--out figures/GB300]

Needs python3 with numpy and matplotlib (tested numpy 1.19, matplotlib 3.3).

Converted kernels (24 functions, 83 launches/step): three TEOS-10 EOS kernels, four VertMix
kernels, three Tendencies kernels, six AuxiliaryState functions, five VertAdv functions, and three
PressureGrad functions. All step breakdowns come from ONE nsys run per variant
(results/GB300/omega_patched_pgrad/nsys), so every converted family and the rest of the step are
measured in the same runs.

Style reused from error_analysis/float/plot_kokkos_fp64_speedup.py: default matplotlib font
and sizes (axis titles 10-12 pt), horizontal grid only (alpha 0.35, axisbelow), grouped bars with
width 0.82/n_bars, framed legend, suptitle 12 pt, argparse CLI. Colours are fixed here so that
double / ff / ff_fast are identical in all figures.

Time convention: F-A and F-B report CUMULATIVE GPU/step time over NSTEPS profiled steps
(per-step median from the breakdown files times NSTEPS). Speedups are ratios and are unaffected.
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
FAM_COL = {"EOS": "#1b9e77", "VertMix": "#7570b3", "Tendencies": "#e7298a", "AuxiliaryState": "#e6ab02",
            "VertAdv": "#a6761d", "PressureGrad": "#386cb0"}
OTHER_COL = "#e0e0e0"
GAP_COL = "#8c8c8c"
LABEL = {"double": "FP64 (baseline)", "ff": "xp::ff", "ff_fast": "xp::ff_fast"}
VARIANTS = ["baseline", "ff", "ff_fast"]
KEY = {"baseline": "double", "ff": "ff", "ff_fast": "ff_fast"}
# (Omega function name as printed in the nsys breakdown, family). Order = figure order.
CONVERTED = [
    ("Eos::computeSpecVolAndDerivs", "EOS"),
    ("Eos::computeBruntVaisalaFreqSq", "EOS"),
    ("Eos::computeSpecVolDisp", "EOS"),
    ("VertMix::applyVelVertMixImplicit", "VertMix"),
    ("VertMix::applyTracerVertMixImplicit", "VertMix"),
    ("VertMix::computeVertMix", "VertMix"),
    ("VertMix::VertMixImplicit", "VertMix"),
    ("Tendencies::computeTracerTendenciesOnly", "Tendencies"),
    ("Tendencies::computeVelocityTendenciesOnly", "Tendencies"),
    ("Tendencies::computePseudoThicknessTendenciesOnly", "Tendencies"),
    ("AuxiliaryState::computeMomVertAux", "AuxiliaryState"),
    ("AuxiliaryState::computeMomAux", "AuxiliaryState"),
    ("AuxiliaryState::computeTracerAux", "AuxiliaryState"),
    ("AuxiliaryState::computeAll", "AuxiliaryState"),
    ("AuxiliaryState::computeTransportVelocity", "AuxiliaryState"),
    ("AuxiliaryState::computePseudoThicknessAux", "AuxiliaryState"),
    ("VertAdv::computeVerticalPseudoVelocityImp", "VertAdv"),
    ("VertAdv::computeFCTVAdvTend", "VertAdv"),
    ("VertAdv::computeVelocityVAdvTend", "VertAdv"),
    ("VertAdv::computeVerticalFluxes", "VertAdv"),
    ("VertAdv::computePseudoThicknessVAdvTend", "VertAdv"),
    ("PressureGrad::computeColumnScan", "PressureGrad"),
    ("PressureGrad::computePressureGrad", "PressureGrad"),
    ("PressureGrad::computeReconSlopes", "PressureGrad"),
]
KNAMES = [k for k, _ in CONVERTED]
NSTEPS = 50  # profiled steady-state steps per nsys round (60 run, 9 warm-up, 50 windows)
RUN = "omega_patched_pgrad/nsys"
STEP_LABEL = "Profiled steps = %d" % NSTEPS

# Filled in main() from --results/--out (GB200 vs GB300). Defaults match GB300 story.
SRC = "results/GB300/omega_patched_pgrad/nsys/breakdown_{baseline,ff,ff_fast}_r{1,2,3}.txt"
CONTEXT = "Omega QU240, 1 rank, 1 GB300, %d steady-state steps, 3 interleaved rounds (nsys)" % NSTEPS
PLATFORM = "GB300"

ROWS = []  # (figure, quantity, series, value, err_lo, err_hi, unit, source)


def detect_platform(results, out):
    """Return (platform_tag, context_gpu_phrase) from results/out paths."""
    blob = "%s %s" % (results, out)
    if "GB200" in blob:
        return "GB200", "B200/blackwell00"
    return "GB300", "GB300"


def configure_platform(results, out):
    global SRC, CONTEXT, PLATFORM
    PLATFORM, gpu = detect_platform(results, out)
    tag = PLATFORM
    SRC = "results/%s/omega_patched_pgrad/nsys/breakdown_{baseline,ff,ff_fast}_r{1,2,3}.txt" % tag
    CONTEXT = ("Omega QU240, 1 rank, 1 %s, %d steady-state steps, 3 interleaved rounds (nsys)"
               % (gpu, NSTEPS))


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
    d["k"] = {}
    for k in KNAMES:
        # Breakdown table truncates function names to 48 chars (e.g. OMEGA::Tendencies::computePseudoThicknessTendenc)
        tag = ("OMEGA::" + k)[:48]
        m = re.search(r"^%s\s+([\d.]+)\s+[\d.]+\s+([\d.]+)\s+([\d.]+)\s*$" % re.escape(tag),
                      txt, re.M)
        if m is None:
            raise SystemExit("%s: no line for %s" % (path, tag))
        d["k"][k] = {"us_step": float(m.group(1)), "n": float(m.group(2)),
                     "avg": float(m.group(3))}
    return d


def conv_us(x, fam=None):
    """per-step us of the converted kernels in one round (optionally one family)"""
    return sum(x["k"][k]["us_step"] for k, f in CONVERTED if fam is None or f == fam)


def load_nsys(res):
    out = {}
    for v in VARIANTS:
        out[v] = [parse_breakdown(res / (RUN + "/breakdown_%s_r%d.txt" % (v, r)))
                  for r in (1, 2, 3)]
        assert all(x["nwin"] == NSTEPS for x in out[v]), v
    return out


def load_timings(path):
    t = {}
    pat = re.compile(r"run=(\d+) RESULT variant=(\S+) N=(\d+) .*?med_ms=([\d.]+)")
    for line in Path(path).read_text().splitlines():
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
    for k in KNAMES:
        base = np.array([x["k"][k]["us_step"] for x in nsys["baseline"]])
        bmed = float(np.median(base))
        tm[k] = {"baseline": cum_ms(bmed)}
        us[k] = {"baseline": float(np.median([x["k"][k]["avg"] for x in nsys["baseline"]]))}
        sp[k] = {}
        for v in ("ff", "ff_fast"):
            p = np.array([x["k"][k]["us_step"] for x in nsys[v]])
            pmed = float(np.median(p))
            tm[k][v] = cum_ms(pmed)
            us[k][v] = float(np.median([x["k"][k]["avg"] for x in nsys[v]]))
            # value: median baseline / median patched; spread: median baseline / each patched round
            r = bmed / p
            sp[k][v] = (bmed / pmed, float(r.min()), float(r.max()))
    return sp, tm, us


def fig_a(nsys, out):
    sp, tm, us = kernel_speedups(nsys)
    fam_order = [
        ("EOS", "TEOS-10 EOS (3 kernels)"),
        ("VertMix", "VertMix (4 kernels)"),
        ("Tendencies", "Tendencies (3 kernels)"),
        ("AuxiliaryState", "AuxiliaryState (6 functions)"),
        ("VertAdv", "VertAdv (5 functions)"),
        ("PressureGrad", "PressureGrad (3 functions)"),
    ]
    fam_kernels = {f: [k for k, fam in CONVERTED if fam == f] for f, _ in fam_order}
    max_n = max(len(ks) for ks in fam_kernels.values())
    # GB200: all converted kernels are <=~1x; keep bars readable (labels above bars).
    # GB300: keep the original log range that fits ~4x speedups.
    if PLATFORM == "GB200":
        y0, y1, yticks = 0.08, 1.5, [0.1, 0.25, 0.5, 1.0]
    else:
        y0, y1, yticks = 0.4, 6.5, [0.5, 1, 2, 4]
    short_fn = {
        "computeSpecVolAndDerivs": "computeSpecVolAndDerivs",
        "computeBruntVaisalaFreqSq": "computeBruntVaisalaFreqSq",
        "computePseudoThicknessTendenciesOnly": "computePseudoThickness\nTendenciesOnly",
        "computeTracerTendenciesOnly": "computeTracerTendenciesOnly",
        "computeVelocityTendenciesOnly": "computeVelocityTendenciesOnly",
        "applyVelVertMixImplicit": "applyVelVertMixImplicit",
        "applyTracerVertMixImplicit": "applyTracerVertMixImplicit",
        "computeMomVertAux": "computeMomVertAux",
        "computeMomAux": "computeMomAux",
        "computeTracerAux": "computeTracerAux",
        "computeAll": "computeAll",
        "computeTransportVelocity": "computeTransportVelocity",
        "computePseudoThicknessAux": "computePseudoThicknessAux",
        "computeVerticalPseudoVelocityImp": "computeVerticalPseudo\nVelocityImp",
        "computeFCTVAdvTend": "computeFCT\nVAdvTend",
        "computeVelocityVAdvTend": "computeVelocity\nVAdvTend",
        "computeVerticalFluxes": "computeVertical\nFluxes",
        "computePseudoThicknessVAdvTend": "computePseudoThickness\nVAdvTend",
        "computeColumnScan": "computeColumnScan",
        "computePressureGrad": "computePressureGrad",
        "computeReconSlopes": "computeReconSlopes",
    }

    fig, axes = plt.subplots(len(fam_order), 1, figsize=(12.0, 16.5), sharey=True)
    bw = 0.78 / 2
    for row_idx, (fam, fam_title) in enumerate(fam_order):
        ax = axes[row_idx]
        ks = fam_kernels[fam]
        x = np.arange(len(ks), dtype=float)
        for j, v in enumerate(("ff", "ff_fast")):
            off = (j - 0.5) * bw
            y = np.array([sp[k][v][0] for k in ks])
            lo = np.array([sp[k][v][1] for k in ks])
            hi = np.array([sp[k][v][2] for k in ks])
            ax.bar(x + off, y - y0, bw, bottom=y0, color=COL[v], label=LABEL[v], edgecolor="k",
                   linewidth=0.5, yerr=[y - lo, hi - y], capsize=4, error_kw={"elinewidth": 1})
            for i, k in enumerate(ks):
                ax.text(x[i] + off, hi[i] * 1.05, "%.2fx" % y[i], ha="center", va="bottom",
                        fontsize=8.5, fontweight="bold")
                # Interior ms label only when the bar is tall enough to hold it.
                if y[i] >= max(0.85, 2.2 * y0):
                    ax.text(x[i] + off, y0 * 1.1, "%.1f ms" % tm[k][v], ha="center", va="bottom",
                            fontsize=7.5, color="white", rotation=90)
                rec("F-A", "speedup_vs_double", "%s/%s" % (k, v), y[i], lo[i], hi[i], "x", SRC)
                rec("F-A", "cumulative_time_%dsteps" % NSTEPS, "%s/%s" % (k, v), tm[k][v], None,
                    None, "ms", SRC)
                rec("F-A", "time_per_launch", "%s/%s" % (k, v), us[k][v], None, None, "us", SRC)
        for k in ks:
            rec("F-A", "cumulative_time_%dsteps" % NSTEPS, "%s/double" % k, tm[k]["baseline"], None,
                None, "ms", SRC)
            rec("F-A", "time_per_launch", "%s/double" % k, us[k]["baseline"], None, None, "us", SRC)
        ax.axhline(1.0, color="k", ls="--", lw=1)
        ax.set_xlim(-0.55, max_n - 0.45)
        ax.set_yscale("log")
        ax.set_ylim(y0, y1)
        ax.set_yticks(yticks)
        ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xticks(x)
        ax.set_xticklabels(["%s\n(FP64: %.1f ms)" % (
            short_fn.get(k.split("::")[1], k.split("::")[1]), tm[k]["baseline"])
            for k in ks], fontsize=8.5)
        ax.set_ylabel("Speedup vs. FP64", fontsize=9.5)
        ax.set_title(fam_title, fontsize=10.5, fontweight="bold", loc="left")
        ax.grid(axis="y", alpha=0.35)
        ax.set_axisbelow(True)
    steps_legend(axes[0], loc="upper right", ncol=3, frameon=True, fontsize=9)
    fig.suptitle("Omega Converted Kernels: Speedup of xp::ff and xp::ff_fast over FP64",
                 fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    # Note kernels that are slower than FP64 (median speedup < 1) without baking in
    # GB300-specific numeric callouts that would be wrong on B200.
    slow = []
    for k in KNAMES:
        ff_s, ff_fast_s = sp[k]["ff"][0], sp[k]["ff_fast"][0]
        if ff_s < 1.0 and ff_fast_s < 1.0:
            slow.append("%s (%.2fx / %.2fx)" % (k, ff_s, ff_fast_s))
        elif ff_s < 1.0 or ff_fast_s < 1.0:
            slow.append("%s (ff %.2fx, ff_fast %.2fx)" % (k, ff_s, ff_fast_s))
    slow_note = (" Kernels slower than FP64 in at least one tier: %s."
                 % "; ".join(slow)) if slow else ""
    caption = (
        "Speedup of xp::ff and xp::ff_fast over FP64 (double) for the 24 converted Omega "
        "functions grouped by kernel family: three TEOS-10 EOS kernels, four VertMix kernels, "
        "three Tendencies kernels, six AuxiliaryState functions, five VertAdv functions, and three "
        "PressureGrad functions (" + CONTEXT + "). Bar height is median-of-rounds baseline time "
        "divided by median-of-rounds patched time; error bars show min to max across the 3 rounds. "
        "Times inside bars are the cumulative GPU time of that kernel over the %d profiled steps; "
        "baseline FP64 cumulative times are in the x-axis tick labels. Measured, not projected."
        % NSTEPS
    ) + slow_note
    save(fig, out, "perfA_kernel_speedup", caption)
    return sp, tm


# ---------------------------------------------------------------- F-B
def fig_b(nsys, out):
    med = lambda v, f: float(np.median([f(x) for x in nsys[v]]))
    wall = {v: cum_ms(med(v, lambda x: x["wall"])) for v in VARIANTS}
    busy = {v: cum_ms(med(v, lambda x: x["busy"])) for v in VARIANTS}
    eos = {v: cum_ms(med(v, lambda x: conv_us(x, "EOS"))) for v in VARIANTS}
    vmx = {v: cum_ms(med(v, lambda x: conv_us(x, "VertMix"))) for v in VARIANTS}
    tnd = {v: cum_ms(med(v, lambda x: conv_us(x, "Tendencies"))) for v in VARIANTS}
    aux = {v: cum_ms(med(v, lambda x: conv_us(x, "AuxiliaryState"))) for v in VARIANTS}
    vad = {v: cum_ms(med(v, lambda x: conv_us(x, "VertAdv"))) for v in VARIANTS}
    pgr = {v: cum_ms(med(v, lambda x: conv_us(x, "PressureGrad"))) for v in VARIANTS}
    other = {v: busy[v] - eos[v] - vmx[v] - tnd[v] - aux[v] - vad[v] - pgr[v] for v in VARIANTS}
    gap = {v: wall[v] - busy[v] for v in VARIANTS}
    colored = {v: 100 * (eos[v] + vmx[v] + tnd[v] + aux[v] + vad[v] + pgr[v]) / wall[v] for v in VARIANTS}

    fig, ax = plt.subplots(figsize=(9.6, 6.8))
    x = np.arange(3)
    segs = [("EOS", eos, FAM_COL["EOS"], "converted EOS kernels (3)"),
            ("VertMix", vmx, FAM_COL["VertMix"], "converted VertMix kernels (4)"),
            ("Tendencies", tnd, FAM_COL["Tendencies"], "converted Tendencies kernels (3)"),
            ("AuxiliaryState", aux, FAM_COL["AuxiliaryState"], "converted AuxiliaryState functions (6)"),
            ("VertAdv", vad, FAM_COL["VertAdv"], "converted VertAdv functions (5)"),
            ("PressureGrad", pgr, FAM_COL["PressureGrad"], "converted PressureGrad functions (3)"),
            ("other", other, OTHER_COL, "other GPU kernels (not converted)"),
            ("gap", gap, GAP_COL, "launch/idle gap")]
    # On GB200, xpmath is slower than FP64, so scale to the tallest bar (not baseline).
    ymax = 1.38 * max(wall.values())
    bottom = np.zeros(3)
    for name, d, color, lab in segs:
        h = np.array([d[v] for v in VARIANTS])
        ax.bar(x, h, 0.6, bottom=bottom, color=color, edgecolor="k", linewidth=0.5, label=lab)
        for i, v in enumerate(VARIANTS):
            txt_color = "white" if name in ("EOS", "VertMix", "Tendencies", "VertAdv", "PressureGrad", "gap") else "black"
            disp_name = name if name != "other" else "other"
            lbl = ("%s %.1f ms (%.1f%%)" if h[i] < 32.0 else "%s %.1f ms\n%.1f%%") % (
                disp_name, h[i], 100 * h[i] / wall[v])
            ax.text(x[i], bottom[i] + h[i] / 2, lbl,
                    ha="center", va="center", fontsize=7.5, color=txt_color,
                    fontweight="bold" if name in ("EOS", "VertMix", "Tendencies", "AuxiliaryState", "VertAdv", "PressureGrad") else "normal")
            rec("F-B", "segment_cumulative_%dsteps" % NSTEPS, "%s/%s" % (name, KEY[v]), h[i],
                None, None, "ms", SRC)
        bottom += h
    for i, v in enumerate(VARIANTS):
        wr = [cum_ms(x_["wall"]) for x_ in nsys[v]]
        spd = wall["baseline"] / wall[v]
        ax.text(x[i], wall[v] + 0.015 * ymax,
                "%.1f ms" % wall[v] + ("" if v == "baseline" else "\n%.3fx" % spd),
                ha="center", va="bottom", fontsize=9, fontweight="bold")
        s = KEY[v]
        rec("F-B", "step_wall_cumulative_%dsteps" % NSTEPS, s, wall[v], min(wr), max(wr), "ms", SRC)
        rec("F-B", "step_wall_per_step", s, wall[v] / NSTEPS, min(wr) / NSTEPS, max(wr) / NSTEPS,
            "ms", SRC)
        rec("F-B", "converted_share_of_step", s, colored[v], None, None, "%", SRC)
        rec("F-B", "other_gpu_kernels_cumulative_%dsteps" % NSTEPS, s, other[v], None, None, "ms",
            SRC)
        rec("F-B", "launch_idle_gap_cumulative_%dsteps" % NSTEPS, s, gap[v], None, None, "ms", SRC)
        rec("F-B", "step_speedup", s, spd, wall["baseline"] / max(wr), wall["baseline"] / min(wr),
            "x", SRC + " (min/max: median baseline wall / each patched round)")
    ax.set_ylim(0, ymax)
    ax.set_xticks(x)
    ax.set_xticklabels(["FP64\n(baseline)", "xp::ff", "xp::ff_fast"])
    ax.set_ylabel("Cumulative step time over %d steps (ms)" % NSTEPS, fontsize=11)
    ax.grid(axis="y", alpha=0.35)
    ax.set_axisbelow(True)
    steps_legend(ax, loc="upper center", frameon=True, fontsize=8.5, ncol=2)
    ax.set_title("Omega Whole-Step Time: Converted Kernels vs. Everything Else", fontsize=12)
    fig.tight_layout()
    caption = (
        "Cumulative Omega timestep wall time (" + CONTEXT + "), split into the converted kernels "
        "(green: three TEOS-10 EOS kernels; purple: four VertMix kernels; magenta: three Tendencies "
        "kernels; yellow: six AuxiliaryState functions; brown: five VertAdv functions; blue: three "
        "PressureGrad functions), other GPU kernels that are not converted (light grey), and the "
        "launch/idle gap (dark grey: step wall minus GPU busy time). Converted kernels make up "
        "%.1f%% of the FP64 step and %.1f%% of the xp::ff_fast step. Bars are medians over the 3 "
        "rounds. Step speedups are measured."
        % (colored["baseline"], colored["ff_fast"])
    )
    save(fig, out, "perfB_step_breakdown", caption)
    return wall


# ---------------------------------------------------------------- F-C
def fig_c(res, out):
    families = [
        ("EOS", "eos_gpu/timings.txt", "-", "o"),
        ("VertMix", "vertmix_micro/timings.txt", "--", "s"),
    ]
    missing = [rel for _, rel, _, _ in families if not (res / rel).is_file()]
    if missing:
        print("skipping perfC_speedup_vs_size (missing microbench data: %s)" %
              ", ".join(missing))
        return None, None, None
    _, gpu = detect_platform(res, out)
    fig, ax = plt.subplots(figsize=(8.5, 5.6))
    micro = {}
    all_ns = {}
    for fam, rel, ls, marker in families:
        t = load_timings(res / rel)
        srcT = "results/%s/" % PLATFORM + rel
        Ns = sorted({n for (_, n) in t})
        all_ns[fam] = Ns
        micro[fam] = {}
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
                rec("F-C", "microbench_speedup", "%s/%s/N=%d" % (fam, v, n), val,
                    ratios.min(), ratios.max(), "x",
                    srcT + " (med_ms; value=median double/median variant over 3 runs; "
                    "min/max of paired per-run ratios)")
            y, lo, hi = map(np.array, (y, lo, hi))
            micro[fam][v] = y
            ax.errorbar(Ns, y, yerr=[y - lo, hi - y], color=COL[v], ls=ls, marker=marker,
                        capsize=3, label="%s %s" % (fam, v))
    ax.axhline(1.0, color="k", ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_ylim(0.6, 3.8)
    ax.set_xlabel("Number of points (N)", fontsize=11)
    ax.set_ylabel("Speedup vs. FP64", fontsize=11)
    ax.grid(axis="y", alpha=0.35)
    ax.grid(axis="x", alpha=0.15)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", ncol=2, frameon=True, fontsize=9)
    ax.set_title("Microbenchmarks: Speedup of xp::ff and xp::ff_fast vs. Problem Size",
                 fontsize=12)
    fig.tight_layout()
    caption = (
        "Speedup of xp::ff and xp::ff_fast over FP64 (double) as a function of problem size N "
        "(cell-layer points, 60 layers) on a %s, standalone microbenchmarks (median with "
        "min..max error bars). Solid lines (circles): EOS TEOS-10 specific-volume polynomial "
        "(one kernel launch per N). Dashed lines (squares): full VertMix::VertMixImplicit (tangential "
        "velocity reconstruction plus kinetic energy and bottom-drag aux, real QU240 connectivity, "
        "2 launches per call). The VertMix curves are below 1 at large N, consistent with the "
        "in-situ VertMixImplicit result in perfA; they are not in-situ measurements."
        % gpu
    )
    save(fig, out, "perfC_speedup_vs_size", caption)
    return micro, all_ns, None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    root = Path(__file__).resolve().parent.parent
    ap.add_argument("--results", type=Path, default=root / "results" / "GB300")
    ap.add_argument("--out", type=Path, default=root / "figures" / "GB300")
    a = ap.parse_args()
    configure_platform(a.results, a.out)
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
