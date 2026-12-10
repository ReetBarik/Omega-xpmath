#!/usr/bin/env python3
"""Summarize scripts/13_timing_session.sh output: per-variant medians (min..max over rounds) of the EOS kernels,
EOS family and step time, speedups vs baseline, registers/thread, and the GPU clock/temperature log.
usage: summarize_timing.py <timing dir>"""
import glob, re, sqlite3, statistics as st, sys, os, csv
d = sys.argv[1]
V = ["baseline", "ff", "ff_fast"]
K = ["computeSpecVolAndDerivs", "computeBruntVaisalaFreqSq", "computeSpecVolDisp"]
R = {v: [] for v in V}
for v in V:
    for f in sorted(glob.glob("%s/breakdown_%s_r*.txt" % (d, v))):
        t = open(f).read()
        r = {"step": float(re.search(r"mean step wall = ([\d.]+) us", t).group(1)),
             "busy": float(re.search(r"GPU busy \(kernel union\) = ([\d.]+) us/step", t).group(1)),
             "eos": float(re.search(r"^Eos\s+([\d.]+)", t, re.M).group(1))}
        for k in K:
            m = re.search(r"OMEGA::Eos::%s\s+([\d.]+)\s+[\d.]+\s+([\d.]+)\s+([\d.]+)" % k, t)
            r[k] = float(m.group(3)); r[k + "_n"] = float(m.group(2)); r[k + "_us"] = float(m.group(1))
        R[v].append(r)
def fmt(v, key):
    x = [r[key] for r in R[v]]
    return "%8.1f (%.1f..%.1f)" % (st.median(x), min(x), max(x))
regs = {}
for v in V:
    db = sorted(glob.glob("%s/prof_%s_r1.sqlite" % (d, v)))[0]
    c = sqlite3.connect(db)
    for k in K:
        q = c.execute("select distinct k.registersPerThread from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.demangledName where s.value like ?", ("%Eos::" + k + "%",)).fetchall()
        regs[(v, k)] = ",".join(str(x[0]) for x in sorted(q))
print("rounds per variant:", {v: len(R[v]) for v in V}, "(medians; min..max over rounds in parentheses)\n")
print("%-28s %-6s | %-24s | %-24s | %-24s" % ("per-launch duration [us]", "regs", "baseline", "ff", "ff_fast"))
for k in K:
    print("%-28s %-6s | %-24s | %-24s | %-24s" % (k, "/".join(regs[(v, k)] for v in V), fmt("baseline", k), fmt("ff", k), fmt("ff_fast", k)))
print("\nspeedup vs baseline (median of per-launch durations):")
for k in K:
    b = st.median(r[k] for r in R["baseline"])
    print("  %-28s ff %.2fx   ff_fast %.2fx   (launches/step %.0f)" % (k, b / st.median(r[k] for r in R["ff"]), b / st.median(r[k] for r in R["ff_fast"]), R["baseline"][0][k + "_n"]))
print("\nper step [us]:")
for key, name in (("step", "step wall"), ("busy", "GPU busy"), ("eos", "EOS family (all Eos:: kernels)")):
    b = st.median(r[key] for r in R["baseline"])
    print("  %-32s baseline %s | ff %s | ff_fast %s   speedup ff %.3fx ff_fast %.3fx" % (name, fmt("baseline", key), fmt("ff", key), fmt("ff_fast", key), b / st.median(r[key] for r in R["ff"]), b / st.median(r[key] for r in R["ff_fast"])))
tri = {k: st.median(r[k + "_us"] for r in R["baseline"]) for k in K}
print("  three TEOS-10 EOS kernels/step    baseline %.1f | ff %.1f | ff_fast %.1f" % (sum(tri.values()), sum(st.median(r[k + "_us"] for r in R["ff"]) for k in K), sum(st.median(r[k + "_us"] for r in R["ff_fast"]) for k in K)))
print("  EOS share of step                 baseline %.1f%% | ff %.1f%% | ff_fast %.1f%%" % tuple(100 * st.median(r["eos"] for r in R[v]) / st.median(r["step"] for r in R[v]) for v in V))
g = os.path.join(d, "gpu_log.csv")
if os.path.exists(g):
    rows = list(csv.reader(open(g)))[1:]
    num = lambda s: float(re.sub(r"[^\d.]", "", s) or 0)
    sm = [num(r[1]) for r in rows if len(r) > 5]; tmp = [num(r[4]) for r in rows if len(r) > 5]; pw = [num(r[5]) for r in rows if len(r) > 5]
    act = [r for r in rows if len(r) > 7 and num(r[6]) > 0]
    print("\nGPU log: %d samples; sm clock MHz min/median/max while busy: %.0f/%.0f/%.0f; temp C min/max %.0f/%.0f; power W max %.0f; throttle-reason values seen: %s" % (
        len(rows), min([num(r[1]) for r in act] or [0]), st.median([num(r[1]) for r in act] or [0]), max([num(r[1]) for r in act] or [0]), min(tmp), max(tmp), max(pw), sorted({r[7].strip() for r in rows if len(r) > 7})))
