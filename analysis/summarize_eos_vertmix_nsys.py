#!/usr/bin/env python3
"""Summarize 3-round interleaved nsys breakdowns for EOS + VertMix on GB300.

Usage:
    python3 analysis/summarize_eos_vertmix_nsys.py <nsys_dir> [sqlite_dir]
"""
import glob
import os
import re
import statistics
import sys

nsys_dir = sys.argv[1]
variants = ('baseline', 'ff', 'ff_fast')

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
ALL_TARGET_FUNCS = VERTMIX_FUNCS + EOS_FUNCS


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
                fam[p[0]] = (float(p[1]), float(p[4]))  # (us/step, kernels/step)
        elif in_fn and line.strip():
            p = line.split()
            if len(p) >= 5:
                # function name is p[0], us/step p[1], %step p[2], launches p[3], avg p[4]
                fn[p[0]] = (float(p[1]), float(p[3]), float(p[4]))
    return {'nw': nw, 'wall': wall, 'busy': busy, 'fam': fam, 'fn': fn}


data = {v: [] for v in variants}
for v in variants:
    files = sorted(glob.glob(os.path.join(nsys_dir, f'breakdown_{v}_r*.txt')))
    for f in files:
        data[v].append(parse_breakdown(f))

nrounds = {v: len(data[v]) for v in variants}
nw = data['baseline'][0]['nw']


def stats(vals):
    return statistics.median(vals), min(vals), max(vals)


def fmt_rng(vals, decimals=1):
    med, lo, hi = stats(vals)
    f = f'%.{decimals}f'
    return f'{f % med} ({f % lo}..{f % hi})'


def speedup_rng(base_vals, cand_vals):
    # per-round ratios as well as median ratio
    ratios = [b / c for b, c in zip(base_vals, cand_vals)]
    med = statistics.median(base_vals) / statistics.median(cand_vals)
    return med, min(ratios), max(ratios)


print(f'rounds per variant: {nrounds} (medians; min..max over rounds in parentheses)')
print(f'profiled steps per round: {nw} (60-step run, first 9 steps skipped as warm-up)')
print()

print('=== VertMix & EOS kernels: per-launch duration [us] ===')
print(f'{"kernel":44s} {"lnch/st":>7s} | {"baseline":>22s} | {"ff":>22s} | {"ff_fast":>22s}')
for f in ALL_TARGET_FUNCS:
    lnch = data['baseline'][0]['fn'][f][1]
    b = [d['fn'][f][2] for d in data['baseline']]
    ff = [d['fn'][f][2] for d in data['ff']]
    fff = [d['fn'][f][2] for d in data['ff_fast']]
    print(f'{f:44s} {lnch:7.1f} | {fmt_rng(b):>22s} | {fmt_rng(ff):>22s} | {fmt_rng(fff):>22s}')

print()
print(f'=== VertMix & EOS kernels: cumulative {nw}-step time [ms] ===')
print(f'{"kernel":44s} | {"baseline":>22s} | {"ff":>22s} | {"ff_fast":>22s}')
for f in ALL_TARGET_FUNCS:
    b = [d['fn'][f][0] * nw / 1e3 for d in data['baseline']]
    ff = [d['fn'][f][0] * nw / 1e3 for d in data['ff']]
    fff = [d['fn'][f][0] * nw / 1e3 for d in data['ff_fast']]
    print(f'{f:44s} | {fmt_rng(b, 2):>22s} | {fmt_rng(ff, 2):>22s} | {fmt_rng(fff, 2):>22s}')

print()
print('=== Per-kernel speedup vs baseline FP64 (median; min..max across 3 rounds) ===')
for f in ALL_TARGET_FUNCS:
    b = [d['fn'][f][0] for d in data['baseline']]
    ff = [d['fn'][f][0] for d in data['ff']]
    fff = [d['fn'][f][0] for d in data['ff_fast']]
    m1, lo1, hi1 = speedup_rng(b, ff)
    m2, lo2, hi2 = speedup_rng(b, fff)
    print(f'  {f:44s}  ff {m1:5.2f}x ({lo1:.2f}..{hi1:.2f}x)   ff_fast {m2:5.2f}x ({lo2:.2f}..{hi2:.2f}x)')

print()
print('=== Family & whole-step summary (per step [us] and cumulative 50-step [ms]) ===')
def get_series(v, key):
    if key == 'wall':
        return [d['wall'] for d in data[v]]
    if key == 'busy':
        return [d['busy'] for d in data[v]]
    if key == 'VertMix':
        return [d['fam']['VertMix'][0] for d in data[v]]
    if key == 'Eos':
        return [d['fam']['Eos'][0] for d in data[v]]
    if key == 'Eos+VertMix':
        return [d['fam']['Eos'][0] + d['fam']['VertMix'][0] for d in data[v]]
    if key == 'OtherGPU':
        return [d['busy'] - (d['fam']['Eos'][0] + d['fam']['VertMix'][0]) for d in data[v]]
    if key == 'IdleGap':
        return [d['wall'] - d['busy'] for d in data[v]]
    if key == 'OtherAll':
        return [d['wall'] - (d['fam']['Eos'][0] + d['fam']['VertMix'][0]) for d in data[v]]

for label, key in (
    ('Step wall (total)', 'wall'),
    ('GPU busy (all kernels)', 'busy'),
    ('EOS family (18 launches/step)', 'Eos'),
    ('VertMix family (11 launches/step)', 'VertMix'),
    ('EOS + VertMix (29 launches/step)', 'Eos+VertMix'),
    ('Other GPU kernels (95 launches/step)', 'OtherGPU'),
    ('Host/launch idle gap', 'IdleGap'),
    ('Everything else (wall - EOS - VertMix)', 'OtherAll'),
):
    b = get_series('baseline', key)
    ff = get_series('ff', key)
    fff = get_series('ff_fast', key)
    m1, lo1, hi1 = speedup_rng(b, ff)
    m2, lo2, hi2 = speedup_rng(b, fff)
    print(f'  {label:38s} [us/step]: base {fmt_rng(b):>22s} | ff {fmt_rng(ff):>22s} | ff_fast {fmt_rng(fff):>22s}')
    print(f'  {"":38s} [ms/{nw}st]: base {fmt_rng([x*nw/1e3 for x in b], 2):>22s} | ff {fmt_rng([x*nw/1e3 for x in ff], 2):>22s} | ff_fast {fmt_rng([x*nw/1e3 for x in fff], 2):>22s}')
    if key in ('wall', 'busy', 'Eos', 'VertMix', 'Eos+VertMix'):
        print(f'  {"":38s} speedup : ff {m1:.3f}x ({lo1:.3f}..{hi1:.3f}x) | ff_fast {m2:.3f}x ({lo2:.3f}..{hi2:.3f}x)')
