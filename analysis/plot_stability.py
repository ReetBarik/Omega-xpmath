#!/usr/bin/env python3
"""Stability figures for long multi-step Omega QU240 runs.

Reads ONLY CSV files under results/GB300/stability/ (no GPU or netCDF4; login-node
Python 3.6 + numpy + matplotlib). Writes 300 dpi .png, vector .pdf, and .txt
captions under figures/GB300/:
  - figures/GB300/stability_headline.{png,pdf,txt}   (main 2x2 paper figure)
  - figures/GB300/stability_diagnostics.{png,pdf,txt} (optional 1x2 heat/salt appendix)

Usage:
    MPLCONFIGDIR=/tmp/mpl python3 analysis/plot_stability.py \\
        [--results results/GB300/stability] [--out figures/GB300] [--tag auto]
"""
from __future__ import print_function

import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import numpy as np

COL = {
    "baseline": "#7f7f7f",
    "ff": "#1f77b4",
    "ff_fast": "#d95f02",
    "noise_1e-13": "#2ca02c",
    "env_fill": "#bdbdbd",
    "env_edge": "#4d4d4d",
    "marker": "#444444",
}

# Axis tick scale factors (absolute drift panels; avoid overlapping 1e-xx offsets).
SCALE_TMEAN = 1e11
SCALE_SMEAN = 1e10

PLATFORM_GPU = "GB300"
RESULTS_PREFIX = "results/GB300/stability"


def platform_label(results_dir, out_dir):
    """GPU phrase for captions: GB200 -> B200/blackwell00; else GB300."""
    blob = "%s %s" % (results_dir, out_dir)
    if "GB200" in blob:
        return "B200/blackwell00", "results/GB200/stability"
    return "GB300", "results/GB300/stability"


def read_csv(path):
    rows = []
    with open(path, "r") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def pick_tag(res_dir, req_tag):
    if req_tag != "auto":
        return req_tag
    if os.path.exists(os.path.join(res_dir, "accuracy_5000steps.csv")):
        return "5000steps"
    return "1000steps"


def add_top_step_axis(ax, steps_per_day):
    ax_top = ax.twiny()
    lo, hi = ax.get_xlim()
    ax_top.set_xlim(lo * steps_per_day, hi * steps_per_day)
    ax_top.set_xlabel("Steps", fontsize=9)
    ax_top.tick_params(axis="x", labelsize=8.5)
    return ax_top


def save_fig(fig, out_dir, stem, caption):
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("png", "pdf"):
        p = os.path.join(out_dir, "%s.%s" % (stem, ext))
        fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    txt_path = os.path.join(out_dir, "%s.txt" % stem)
    with open(txt_path, "w") as f:
        f.write(caption.strip() + "\n")
    print("wrote %s.{png,pdf,txt}" % os.path.join(out_dir, stem))


def group_accuracy(acc_rows):
    by_pair = {}
    for r in acc_rows:
        st = int(r["step"])
        if st == 0:
            continue
        by_pair.setdefault(r["pair"], []).append(r)
    for k in by_pair:
        by_pair[k].sort(key=lambda r: int(r["step"]))
    return by_pair


def group_conservation(cons_rows):
    by_var = {}
    for r in cons_rows:
        by_var.setdefault(r["variant"], []).append(r)
    for k in by_var:
        by_var[k].sort(key=lambda r: int(r["step"]))
    return by_var


def vec_pair(by_pair, pair, col):
    return np.array([float(r[col]) for r in by_pair[pair]], dtype=float)


def vec_var(by_var, variant, col):
    return np.array([float(r[col]) for r in by_var[variant]], dtype=float)


def noise_band(by_pair, col):
    """True min-to-max band over the three FP64 1e-12 sensitivity pairs."""
    y_s1 = vec_pair(by_pair, "noise_1e-12_s1_vs_off", col)
    y_s2 = vec_pair(by_pair, "noise_1e-12_s2_vs_off", col)
    y_s12 = vec_pair(by_pair, "noise_1e-12_s1_vs_s2", col)
    stacked = np.vstack([y_s1, y_s2, y_s12])
    return stacked.min(axis=0), stacked.max(axis=0)


def mark_1k(ax, extra_1k_days, max_days, annotate=False):
    if extra_1k_days is None or extra_1k_days >= max_days:
        return
    ax.axvline(extra_1k_days, color=COL["marker"], ls=":", lw=1.0, alpha=0.75, zorder=1)
    if annotate:
        ax.text(
            extra_1k_days * 1.015,
            0.02,
            "1,000 steps\n(41.7 d)",
            transform=ax.get_xaxis_transform(),
            fontsize=7.0,
            color=COL["marker"],
            va="bottom",
            ha="left",
        )


def plot_headline(acc_rows, cons_rows, out_dir, tag, extra_1k_days=None):
    by_pair = group_accuracy(acc_rows)
    by_var = group_conservation(cons_rows)

    steps = np.array([int(r["step"]) for r in by_pair["ff_vs_off"]], dtype=float)
    days = np.array([float(r["days"]) for r in by_pair["ff_vs_off"]], dtype=float)
    steps_per_day = float(steps[-1] / days[-1])
    max_step = int(steps[-1])
    max_days = float(days[-1])

    # 2x2 headline: magnitude, typical error, map spread, mixing disagreement.
    # Heat/salt conservation stays in the diagnostics figure.
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2), sharex="col")

    log_panels = [
        (axes[0, 0], "max_abs_dT",
         r"(a) Worst single-point temperature difference",
         r"Maximum $|dT|$ (K)"),
        (axes[0, 1], "rms_dT",
         r"(b) Typical temperature difference (RMS)",
         r"Global RMS $dT$ (K)"),
    ]
    count_panels = [
        (axes[1, 0], "cols_gt_1e-3",
         r"(c) Map cells differing by more than $0.001\,^\circ$C",
         r"Ocean columns with $|dT| > 10^{-3}$ K (of 7,153)"),
        (axes[1, 1], "n2_sign_flips",
         r"(d) Layers that disagree on stable vs. mixing",
         r"Interfaces with opposite $N^2$ sign vs. FP64"),
    ]
    final_stats = {}

    for ax, col, title, ylabel in log_panels:
        y_ff = vec_pair(by_pair, "ff_vs_off", col)
        y_ff_fast = vec_pair(by_pair, "ff_fast_vs_off", col)
        env_min, env_max = noise_band(by_pair, col)

        ax.fill_between(
            days, env_min, env_max,
            color=COL["env_fill"], alpha=0.55, linewidth=0,
            label="FP64 sensitivity (1e-12 pert.)", zorder=1,
        )
        ax.plot(days, env_max, color=COL["env_edge"], lw=0.9, alpha=0.95, zorder=2)
        ax.plot(days, y_ff, color=COL["ff"], lw=2.0, solid_capstyle="round",
                label="xp::ff", zorder=3)
        ax.plot(days, y_ff_fast, color=COL["ff_fast"], lw=1.9, ls="--",
                label="xp::ff_fast", zorder=3)

        floor = float(np.min(np.concatenate([y_ff, y_ff_fast, env_min])))
        floor = max(1e-16, floor * 0.4)
        ax.set_yscale("log")
        ax.set_ylim(bottom=floor)
        ax.set_xlim(0.0, max_days * 1.01)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=10.5, fontweight="bold", loc="left", pad=8)
        ax.grid(True, which="major", alpha=0.35)
        ax.set_axisbelow(True)
        mark_1k(ax, extra_1k_days, max_days, annotate=(ax is axes[0, 0]))
        add_top_step_axis(ax, steps_per_day)
        final_stats[col] = (float(y_ff[-1]), float(y_ff_fast[-1]),
                            float(env_min[-1]), float(env_max[-1]))

    for ax, col, title, ylabel in count_panels:
        y_ff = vec_pair(by_pair, "ff_vs_off", col)
        y_ff_fast = vec_pair(by_pair, "ff_fast_vs_off", col)
        env_min, env_max = noise_band(by_pair, col)

        ax.fill_between(
            days, env_min, env_max,
            color=COL["env_fill"], alpha=0.55, linewidth=0, zorder=1,
        )
        ax.plot(days, env_max, color=COL["env_edge"], lw=0.9, alpha=0.95, zorder=2)
        ax.plot(days, y_ff, color=COL["ff"], lw=2.0, label="xp::ff", zorder=3)
        ax.plot(days, y_ff_fast, color=COL["ff_fast"], lw=1.9, ls="--",
                label="xp::ff_fast", zorder=3)

        ax.set_ylim(bottom=0.0)
        ax.set_xlim(0.0, max_days * 1.01)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_title(title, fontsize=10.5, fontweight="bold", loc="left", pad=8)
        ax.set_xlabel("Model time (days)", fontsize=10)
        ax.grid(True, alpha=0.35)
        ax.set_axisbelow(True)
        mark_1k(ax, extra_1k_days, max_days, annotate=False)
        add_top_step_axis(ax, steps_per_day)
        final_stats[col] = (float(y_ff[-1]), float(y_ff_fast[-1]),
                            float(env_min[-1]), float(env_max[-1]))

    legend_handles = [
        Line2D([0], [0], color=COL["ff"], lw=2.0, label="xp::ff"),
        Line2D([0], [0], color=COL["ff_fast"], lw=1.9, ls="--", label="xp::ff_fast"),
        Patch(facecolor=COL["env_fill"], edgecolor=COL["env_edge"],
              alpha=0.55, label="FP64 sensitivity (1e-12 pert.)"),
    ]
    fig.legend(
        handles=legend_handles, loc="upper center",
        bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=True, fontsize=9.0,
    )
    fig.suptitle(
        "Omega QU240 Multi-Step Stability (%d steps / %.1f days, SplitExplicitRK2)"
        % (max_step, max_days),
        fontsize=12.5, fontweight="bold", y=1.04,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    peak_dH = {v: float(np.max(np.abs(vec_var(by_var, v, "rel_dH"))))
               for v in ("off", "ff", "ff_fast")}
    peak_dMS = {v: float(np.max(np.abs(vec_var(by_var, v, "rel_dMS"))))
                for v in ("off", "ff", "ff_fast")}
    peak_dT = {v: float(np.max(np.abs(vec_var(by_var, v, "dT_mean_K"))))
               for v in ("off", "ff", "ff_fast")}
    peak_dS = {v: float(np.max(np.abs(vec_var(by_var, v, "dS_mean_PSU"))))
               for v in ("off", "ff", "ff_fast")}
    peak_dV = float(np.max([
        np.max(np.abs(vec_var(by_var, v, "rel_dV")))
        for v in ("off", "ff", "ff_fast",
                  "noise_1e-13_s1", "noise_1e-12_s1", "noise_1e-12_s2")
    ]))

    caption = (
        "Main stability headline figure for the six-family float-float Omega model on QU240 "
        "(official oQU240 SplitExplicitRK2: dt = 1 hour, BtrTimeStep = 3 min, ViscDel4 = 2.0e14; "
        "%d steps / %.2f days; %d checkpoints from %s/accuracy_%s.csv; %s). "
        "All panels compare xp::ff (solid blue) and xp::ff_fast (dashed orange) to the FP64 "
        "baseline; the gray band is the true min-to-max envelope of the three FP64 1e-12 "
        "sensitivity pairs {noise_1e-12_s1 vs FP64 baseline, noise_1e-12_s2 vs FP64 baseline, "
        "noise_1e-12_s1 vs noise_1e-12_s2} at each checkpoint (two independent 1e-12 seeds; "
        "upper edge traced in dark gray). Panel (a) worst single-point |dT|; (b) global RMS "
        "dT; (c) count of ocean columns with |dT| > 1e-3 K (of 7,153); (d) count of vertical "
        "interfaces whose BruntVaisalaFreqSq (N^2) sign disagrees with FP64. Heat/salt "
        "conservation is shown only in the diagnostics figure. Total ocean volume is "
        "conserved to |Delta V/V0| <= %.1e in all runs. Vertical dotted line marks 1,000 "
        "steps (41.7 d). At the final step: max|dT| = %.3e K (xp::ff), %.3e K (xp::ff_fast), "
        "band [%.3e, %.3e] K; RMS dT = %.3e K (xp::ff), %.3e K (xp::ff_fast), "
        "band [%.3e, %.3e] K; cols>|dT|>1e-3 = %d (xp::ff), %d (xp::ff_fast), "
        "band [%d, %d]; N2 flips = %d (xp::ff), %d (xp::ff_fast), band [%d, %d]. "
        "Peak conservation (diagnostics): |dT_mean| = %.2e / %.2e / %.2e K; "
        "|dS_mean| = %.2e / %.2e / %.2e PSU; |rel_dH| = %.2e / %.2e / %.2e; "
        "|rel_dMS| = %.2e / %.2e / %.2e (FP64 baseline / xp::ff / xp::ff_fast)."
        % (
            max_step, max_days, len(steps), RESULTS_PREFIX, tag, PLATFORM_GPU, peak_dV,
            final_stats["max_abs_dT"][0], final_stats["max_abs_dT"][1],
            final_stats["max_abs_dT"][2], final_stats["max_abs_dT"][3],
            final_stats["rms_dT"][0], final_stats["rms_dT"][1],
            final_stats["rms_dT"][2], final_stats["rms_dT"][3],
            int(final_stats["cols_gt_1e-3"][0]), int(final_stats["cols_gt_1e-3"][1]),
            int(final_stats["cols_gt_1e-3"][2]), int(final_stats["cols_gt_1e-3"][3]),
            int(final_stats["n2_sign_flips"][0]), int(final_stats["n2_sign_flips"][1]),
            int(final_stats["n2_sign_flips"][2]), int(final_stats["n2_sign_flips"][3]),
            peak_dT["off"], peak_dT["ff"], peak_dT["ff_fast"],
            peak_dS["off"], peak_dS["ff"], peak_dS["ff_fast"],
            peak_dH["off"], peak_dH["ff"], peak_dH["ff_fast"],
            peak_dMS["off"], peak_dMS["ff"], peak_dMS["ff_fast"],
        )
    )
    save_fig(fig, out_dir, "stability_headline", caption)


def plot_diagnostics(acc_rows, cons_rows, out_dir, tag, extra_1k_days=None):
    by_var = group_conservation(cons_rows)

    cons_steps = np.array([int(r["step"]) for r in by_var["off"]], dtype=float)
    cons_days = np.array([float(r["days"]) for r in by_var["off"]], dtype=float)
    max_step = int(cons_steps[-1])
    max_days = float(cons_days[-1])
    steps_per_day = float(cons_steps[-1] / cons_days[-1])

    # Map-spread / mixing panels live on the headline; diagnostics is heat/salt only.
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    mean_styles = [
        ("off", COL["baseline"], "-", 2.1, "FP64 baseline"),
        ("ff", COL["ff"], "-", 1.9, "xp::ff"),
        ("ff_fast", COL["ff_fast"], "--", 1.9, "xp::ff_fast"),
    ]
    t0 = float(by_var["off"][0]["T_mean_K"])
    s0 = float(by_var["off"][0]["S_mean_PSU"])
    peak_dT = {v: float(np.max(np.abs(vec_var(by_var, v, "dT_mean_K"))))
               for v in ("off", "ff", "ff_fast")}
    peak_dS = {v: float(np.max(np.abs(vec_var(by_var, v, "dS_mean_PSU"))))
               for v in ("off", "ff", "ff_fast")}

    ax_a = axes[0]
    for v, color, ls, lw, lab in mean_styles:
        ax_a.plot(
            cons_days, vec_var(by_var, v, "dT_mean_K"),
            color=color, ls=ls, lw=lw, label=lab,
        )
    ax_a.axhline(0.0, color="k", lw=0.7, ls=":", alpha=0.6)
    mark_1k(ax_a, extra_1k_days, max_days, annotate=True)
    ax_a.set_xlim(0.0, max_days * 1.01)
    ax_a.set_ylim(-2.0e-11, 0.5e-11)
    ax_a.yaxis.set_major_formatter(
        FuncFormatter(lambda y, _: r"$%.1f$" % (y * SCALE_TMEAN))
    )
    ax_a.set_xlabel("Model time (days)", fontsize=10)
    ax_a.set_ylabel(r"Mean $T$ drift ($10^{-11}$ K)", fontsize=10)
    ax_a.set_title(r"(a) Absolute volume-mean temperature drift",
                   fontsize=10.5, fontweight="bold", loc="left", pad=8)
    ax_a.grid(True, alpha=0.35)
    ax_a.set_axisbelow(True)
    add_top_step_axis(ax_a, steps_per_day)
    ax_a.text(
        0.03, 0.05,
        ("peak xp::ff  = %.2e K\n"
         "peak xp::ff_fast = %.2e K\n"
         r"(~%.0e of mean ocean $T$; $|\Delta V/V_0|\leq 1.9\times 10^{-16}$)")
        % (float(np.min(vec_var(by_var, "ff", "dT_mean_K"))),
           float(np.min(vec_var(by_var, "ff_fast", "dT_mean_K"))),
           peak_dT["ff"] / t0),
        transform=ax_a.transAxes, fontsize=7.5, va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                  alpha=0.9, edgecolor="#cccccc"),
    )

    ax_b = axes[1]
    for v, color, ls, lw, lab in mean_styles:
        ax_b.plot(
            cons_days, vec_var(by_var, v, "dS_mean_PSU"),
            color=color, ls=ls, lw=lw, label=lab,
        )
    ax_b.axhline(0.0, color="k", lw=0.7, ls=":", alpha=0.6)
    mark_1k(ax_b, extra_1k_days, max_days, annotate=False)
    ax_b.set_xlim(0.0, max_days * 1.01)
    ax_b.set_ylim(-2.0e-10, 0.5e-10)
    ax_b.yaxis.set_major_formatter(
        FuncFormatter(lambda y, _: r"$%.1f$" % (y * SCALE_SMEAN))
    )
    ax_b.set_xlabel("Model time (days)", fontsize=10)
    ax_b.set_ylabel(r"Mean $S$ drift ($10^{-10}$ PSU)", fontsize=10)
    ax_b.set_title(r"(b) Absolute volume-mean salinity drift",
                   fontsize=10.5, fontweight="bold", loc="left", pad=8)
    ax_b.grid(True, alpha=0.35)
    ax_b.set_axisbelow(True)
    add_top_step_axis(ax_b, steps_per_day)
    ax_b.text(
        0.03, 0.05,
        ("peak xp::ff  = %.2e PSU\n"
         "peak xp::ff_fast = %.2e PSU\n"
         r"(~%.0e of mean ocean $S$)")
        % (float(np.min(vec_var(by_var, "ff", "dS_mean_PSU"))),
           float(np.min(vec_var(by_var, "ff_fast", "dS_mean_PSU"))),
           peak_dS["ff"] / s0),
        transform=ax_b.transAxes, fontsize=7.5, va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                  alpha=0.9, edgecolor="#cccccc"),
    )

    legend_handles = [
        Line2D([0], [0], color=COL["ff"], lw=2.0, label="xp::ff"),
        Line2D([0], [0], color=COL["ff_fast"], lw=1.9, ls="--", label="xp::ff_fast"),
        Line2D([0], [0], color=COL["baseline"], lw=2.1, label="FP64 baseline"),
    ]
    fig.legend(
        handles=legend_handles, loc="upper center",
        bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=True, fontsize=9.0,
    )
    fig.suptitle(
        "Omega QU240 Stability Diagnostics (%d steps / %.1f days, SplitExplicitRK2)"
        % (max_step, max_days),
        fontsize=12.5, fontweight="bold", y=1.08,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    peak_dV = float(np.max([
        np.max(np.abs(vec_var(by_var, v, "rel_dV")))
        for v in ("off", "ff", "ff_fast",
                  "noise_1e-13_s1", "noise_1e-12_s1", "noise_1e-12_s2")
    ]))

    caption = (
        "Optional appendix heat/salt conservation diagnostics for the six-family "
        "float-float Omega model on QU240 (%d steps / %.2f days; data from "
        "%s/conservation_%s.csv; %s). Panels (a) and (b) show absolute "
        "volume-weighted mean temperature and salinity drift for FP64 baseline, xp::ff, "
        "and xp::ff_fast, with on-panel peak callouts in K and PSU (and as a fraction of "
        "the global mean). Map-spread and N^2 mixing-disagreement counts are on the "
        "headline figure. The noisy +/-1-ULP volume zigzag is omitted because total ocean "
        "volume remains |Delta V/V0| <= %.1e in all runs. Vertical dotted line marks "
        "1,000 steps (41.7 d). Peak |dT_mean| = %.2e / %.2e / %.2e K; "
        "peak |dS_mean| = %.2e / %.2e / %.2e PSU "
        "(FP64 baseline / xp::ff / xp::ff_fast)."
        % (
            max_step, max_days, RESULTS_PREFIX, tag, PLATFORM_GPU, peak_dV,
            peak_dT["off"], peak_dT["ff"], peak_dT["ff_fast"],
            peak_dS["off"], peak_dS["ff"], peak_dS["ff_fast"],
        )
    )
    save_fig(fig, out_dir, "stability_diagnostics", caption)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--results", default=os.path.join(root, "results", "GB300", "stability"))
    ap.add_argument("--out", default=os.path.join(root, "figures", "GB300"))
    ap.add_argument("--tag", default="auto", help="auto | 1000steps | 5000steps")
    args = ap.parse_args()

    global PLATFORM_GPU, RESULTS_PREFIX
    PLATFORM_GPU, RESULTS_PREFIX = platform_label(args.results, args.out)
    tag = pick_tag(args.results, args.tag)
    acc_rows = read_csv(os.path.join(args.results, "accuracy_%s.csv" % tag))
    cons_rows = read_csv(os.path.join(args.results, "conservation_%s.csv" % tag))
    extra_1k = 1000.0 / 24.0 if tag == "5000steps" else None

    # Remove superseded draft figures if present.
    for stem in ("stability_error", "stability_conservation"):
        for ext in ("png", "pdf", "txt"):
            p = os.path.join(args.out, "%s.%s" % (stem, ext))
            if os.path.exists(p):
                os.remove(p)
                print("removed %s" % p)

    plot_headline(acc_rows, cons_rows, args.out, tag, extra_1k_days=extra_1k)
    plot_diagnostics(acc_rows, cons_rows, args.out, tag, extra_1k_days=extra_1k)


if __name__ == "__main__":
    main()
