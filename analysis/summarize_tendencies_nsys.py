#!/usr/bin/env python3
"""Summarize 3-round interleaved nsys breakdowns for Tendencies (+ EOS + VertMix) on GB300.

Usage:
    python3 analysis/summarize_tendencies_nsys.py <nsys_dir> [sqlite_dir] [hostname]
"""
import bisect
import collections
import glob
import os
import re
import sqlite3
import statistics
import sys

nsys_dir = sys.argv[1]
sqlite_dir = sys.argv[2] if len(sys.argv) > 2 else None
node_name = sys.argv[3] if len(sys.argv) > 3 else os.uname().nodename
variants = ('baseline', 'ff', 'ff_fast')

TEND_FUNCS = (
    'OMEGA::Tendencies::computePseudoThicknessTendenc',
    'OMEGA::Tendencies::computeVelocityTendenciesOnly',
    'OMEGA::Tendencies::computeTracerTendenciesOnly',
)
TEND_FULL = (
    'OMEGA::Tendencies::computePseudoThicknessTendenciesOnly',
    'OMEGA::Tendencies::computeVelocityTendenciesOnly',
    'OMEGA::Tendencies::computeTracerTendenciesOnly',
)
EOS_FUNCS = (
    'OMEGA::Eos::computeSpecVolAndDerivs',
    'OMEGA::Eos::computeBruntVaisalaFreqSq',
    'OMEGA::Eos::computeSpecVolDisp',
)
VERTMIX_FUNCS = (
    'OMEGA::VertMix::applyVelVertMixImplicit',
    'OMEGA::VertMix::applyTracerVertMixImplicit',
    'OMEGA::VertMix::computeVertMix',
    'OMEGA::VertMix::VertMixImplicit',
)

# Exact per-step launch labels inside the 3 Tendencies functions on QU240:
LAUNCH_LABELS = {
    'OMEGA::Tendencies::computePseudoThicknessTendenciesOnly': [
        'PseudoThick:zeroInit',
        'PseudoThick:FluxDivOnCell',
    ],
    'OMEGA::Tendencies::computeVelocityTendenciesOnly': [
        'Vel:PotentialVortHAdvOnEdge',
        'Vel:KEGradOnEdge',
        'Vel:VelocityDiffusionOnEdge',
        'Vel:VelocityHyperDiffOnEdge',
    ],
    'OMEGA::Tendencies::computeTracerTendenciesOnly': [
        'Tracer:zeroInit',
        'Tracer:FCTProvLayerThick',
        'Tracer:FCTTracerCurFill[T]',
        'Tracer:FCTTracerMinMax[T]',
        'Tracer:FCTHighLowOrderFlux[T]',
        'Tracer:FCTFluxInOut[T]',
        'Tracer:FCTRescaleHighOrderFlux[T]',
        'Tracer:FCTAccumHighOrderFlux[T]',
        'Tracer:FCTTracerCurFill[S]',
        'Tracer:FCTTracerMinMax[S]',
        'Tracer:FCTHighLowOrderFlux[S]',
        'Tracer:FCTFluxInOut[S]',
        'Tracer:FCTRescaleHighOrderFlux[S]',
        'Tracer:FCTAccumHighOrderFlux[S]',
        'Tracer:ProvTracers',
        'Tracer:TracerDiffOnCell',
        'Tracer:TracerHyperDiffOnCell',
    ],
}


def parse_breakdown(path):
    txt = open(path).read()
    m_nw = re.search(r'steady-state windows:\s+(\d+).*?mean step wall\s*=\s*([\d.]+)\s*us', txt)
    m_busy = re.search(r'GPU busy \(kernel union\)\s*=\s*([\d.]+)\s*us/step', txt)
    nw = int(m_nw.group(1))
    wall = float(m_nw.group(2))
    busy = float(m_busy.group(1))

    fam = {}
    in_fam = False
    in_fn = False
    fn = {}
    for line in txt.splitlines():
        if line.startswith('FAMILY (class)'):
            in_fam, in_fn = True, False
            continue
        if line.startswith('FUNCTION'):
            in_fam, in_fn = False, True
            continue
        if line.startswith('SM count:'):
            in_fam = in_fn = False
            continue
        if in_fam and line.strip():
            p = line.split()
            if len(p) >= 5:
                fam[p[0]] = (float(p[1]), float(p[4]))
        elif in_fn and line.strip():
            p = line.split()
            if len(p) >= 5:
                fn[p[0]] = (float(p[1]), float(p[3]), float(p[4]))
    return {'nw': nw, 'wall': wall, 'busy': busy, 'fam': fam, 'fn': fn}


def func_of_kernel(n):
    m = re.search(r'parallelFor\w*<\(int\)\d+, (?:void )?([A-Za-z_0-9:]+)\(', n)
    if m:
        return m.group(1)
    m = re.search(r'ParallelFor<(?:void )?(OMEGA::[A-Za-z_0-9:]+)', n)
    if m:
        return m.group(1)
    m = re.search(r'(OMEGA::[A-Za-z_0-9:]+)', n)
    return m.group(1) if m else n[:60]


def parse_per_kernel_sqlite(db_path, nsteps=60, skip=9):
    c = sqlite3.connect(db_path)
    rows = c.execute(
        """SELECT k.start, k.end, s.value
           FROM CUPTI_ACTIVITY_KIND_KERNEL k
           JOIN StringIds s ON s.id = k.demangledName
           ORDER BY k.start"""
    ).fetchall()
    c.close()
    cnt = collections.defaultdict(list)
    for k in rows:
        cnt[func_of_kernel(k[2])].append(k)
    cands = [(sum(x[1] - x[0] for x in v), f) for f, v in cnt.items() if len(v) == nsteps]
    anchor = max(cands)[1]
    A = [k[0] for k in cnt[anchor]]
    W = [(A[i], A[i + 1]) for i in range(skip, len(A) - 1)]
    nw = len(W)
    starts = [k[0] for k in rows]

    # Accumulate per-step duration [us] by (enclosing_func, launch_idx_within_step)
    totals = collections.defaultdict(float)
    for a, b in W:
        i0 = bisect.bisect_left(starts, a)
        i1 = bisect.bisect_left(starts, b)
        idx_map = collections.defaultdict(int)
        for s, e, name in rows[i0:i1]:
            f = func_of_kernel(name)
            if f in LAUNCH_LABELS:
                d = max(0, min(e, b) - max(s, a))
                li = idx_map[f]
                idx_map[f] += 1
                labels = LAUNCH_LABELS[f]
                lbl = labels[li] if li < len(labels) else f'{f}#{li}'
                totals[lbl] += d / 1e3
    return {k: v / nw for k, v in totals.items()}


def stats(vals):
    return statistics.median(vals), min(vals), max(vals)


def fmt_rng(vals, decimals=1):
    med, lo, hi = stats(vals)
    f = f'%.{decimals}f'
    return f'{f % med} [{f % lo}..{f % hi}]'


def speedup_rng(base_vals, cand_vals):
    ratios = [b / c for b, c in zip(base_vals, cand_vals)]
    med = statistics.median(base_vals) / statistics.median(cand_vals)
    return med, min(ratios), max(ratios)


data = {v: [] for v in variants}
for v in variants:
    for f in sorted(glob.glob(os.path.join(nsys_dir, f'breakdown_{v}_r*.txt'))):
        data[v].append(parse_breakdown(f))

nrounds = {v: len(data[v]) for v in variants}
nw = data['baseline'][0]['nw']

print(f'Node: {node_name} (NVIDIA GB300)')
print('Enabled xpmath families in ff / ff_fast builds: EOS + VertMix + Tendencies (all OFF in baseline)')
print(f'Rounds per variant: {nrounds} (medians; [min..max] over rounds)')
print(f'Profiled steps per round: {nw} (60-step QU240 run, first 9 steps skipped as warm-up)')
print()

print('=== Tendencies functions: per-step time [us/step] ===')
print(f'{"function":50s} {"lnch/st":>7s} | {"baseline":>22s} | {"ff":>22s} | {"ff_fast":>22s}')
for f in TEND_FUNCS:
    lnch = data['baseline'][0]['fn'][f][1]
    b = [d['fn'][f][0] for d in data['baseline']]
    ff = [d['fn'][f][0] for d in data['ff']]
    fff = [d['fn'][f][0] for d in data['ff_fast']]
    print(f'{f:50s} {lnch:7.1f} | {fmt_rng(b):>22s} | {fmt_rng(ff):>22s} | {fmt_rng(fff):>22s}')

print()
print('=== Tendencies functions: speedup vs baseline FP64 ===')
for f in TEND_FUNCS:
    b = [d['fn'][f][0] for d in data['baseline']]
    ff = [d['fn'][f][0] for d in data['ff']]
    fff = [d['fn'][f][0] for d in data['ff_fast']]
    m1, lo1, hi1 = speedup_rng(b, ff)
    m2, lo2, hi2 = speedup_rng(b, fff)
    print(f'  {f:50s}  ff {m1:5.2f}x [{lo1:.2f}..{hi1:.2f}x]   ff_fast {m2:5.2f}x [{lo2:.2f}..{hi2:.2f}x]')

if sqlite_dir and os.path.isdir(sqlite_dir):
    kdata = {v: [] for v in variants}
    for v in variants:
        for f in sorted(glob.glob(os.path.join(sqlite_dir, f'prof_{v}_r*.sqlite'))):
            kdata[v].append(parse_per_kernel_sqlite(f, 60, 9))
    if all(len(kdata[v]) > 0 for v in variants):
        print()
        print('=== Per-kernel breakdown inside Tendencies (all 23 launches/step) [us/step] ===')
        print(f'{"kernel":34s} | {"baseline":>18s} | {"ff":>18s} | {"ff_fast":>18s} | {"ff spd":>8s} | {"fff spd":>8s}')
        all_labels = []
        for fn_name in TEND_FULL:
            all_labels.extend(LAUNCH_LABELS[fn_name])
        for lbl in all_labels:
            if lbl not in kdata['baseline'][0]:
                continue
            b = [d[lbl] for d in kdata['baseline']]
            ff = [d[lbl] for d in kdata['ff']]
            fff = [d[lbl] for d in kdata['ff_fast']]
            m1, _, _ = speedup_rng(b, ff)
            m2, _, _ = speedup_rng(b, fff)
            flag = '  <-- SLOWER' if (m1 < 1.0 or m2 < 1.0) else ''
            print(f'{lbl:34s} | {fmt_rng(b, 2):>18s} | {fmt_rng(ff, 2):>18s} | {fmt_rng(fff, 2):>18s} | {m1:7.2f}x | {m2:7.2f}x{flag}')

print()
print('=== Family & whole-step summary (EOS + VertMix + Tendencies cumulative) ===')


def get_series(v, key):
    if key == 'wall':
        return [d['wall'] for d in data[v]]
    if key == 'busy':
        return [d['busy'] for d in data[v]]
    if key in ('Eos', 'VertMix', 'Tendencies'):
        return [d['fam'][key][0] for d in data[v]]
    if key == 'Converted':
        return [d['fam']['Eos'][0] + d['fam']['VertMix'][0] + d['fam']['Tendencies'][0] for d in data[v]]
    if key == 'OtherGPU':
        return [d['busy'] - (d['fam']['Eos'][0] + d['fam']['VertMix'][0] + d['fam']['Tendencies'][0]) for d in data[v]]
    if key == 'IdleGap':
        return [d['wall'] - d['busy'] for d in data[v]]


for label, key in (
    ('Step wall (total)', 'wall'),
    ('GPU busy (all kernels)', 'busy'),
    ('EOS family (18 launches/step)', 'Eos'),
    ('VertMix family (11 launches/step)', 'VertMix'),
    ('Tendencies family (23 launches/step)', 'Tendencies'),
    ('EOS+VertMix+Tendencies (52 lnch/st)', 'Converted'),
    ('Other GPU kernels', 'OtherGPU'),
    ('Host/launch idle gap', 'IdleGap'),
):
    b = get_series('baseline', key)
    ff = get_series('ff', key)
    fff = get_series('ff_fast', key)
    m1, lo1, hi1 = speedup_rng(b, ff)
    m2, lo2, hi2 = speedup_rng(b, fff)
    print(f'  {label:38s} [us/step]: base {fmt_rng(b):>22s} | ff {fmt_rng(ff):>22s} | ff_fast {fmt_rng(fff):>22s}')
    if key in ('wall', 'busy', 'Eos', 'VertMix', 'Tendencies', 'Converted'):
        print(f'  {"":38s} speedup : ff {m1:.3f}x [{lo1:.3f}..{hi1:.3f}x] | ff_fast {m2:.3f}x [{lo2:.3f}..{hi2:.3f}x]')

base_wall_med = statistics.median(get_series('baseline', 'wall'))
base_busy_med = statistics.median(get_series('baseline', 'busy'))
base_conv_med = statistics.median(get_series('baseline', 'Converted'))
print()
print(f'Converted share of baseline FP64: {100.0 * base_conv_med / base_busy_med:.1f}% of GPU busy, '
      f'{100.0 * base_conv_med / base_wall_med:.1f}% of step wall')
