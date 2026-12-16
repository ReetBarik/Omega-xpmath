#!/usr/bin/env python3
"""STAGE 2a (any node, numpy only): summary CSV, lowest-digit points, comparison with the host test.

    python3 studies/eos_digits/eos_digits_report.py --npz $WORK/eos_digits/eos_digits.npz --outdir results/GB300/eos_digits
"""
import argparse
import csv
import json
import os
import re
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eos_digits_common import QUANTITIES, TYPES, TYPE_LABEL, cap_for  # noqa: E402

_REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
HOST_TEST = os.path.join(_REPO, 'results', 'GB300', 'omega_patched_eos', 'host_test', 'eos_xp_test.txt')
if not os.path.isfile(HOST_TEST):
    HOST_TEST = os.path.join(_REPO, 'results', 'omega_patched_eos', 'host_test', 'eos_xp_test.txt')
HOST_NAME = {'SpecVol': 'SpecVol', 'SpecVolDCt': 'SpecVolDCt', 'SpecVolDSa': 'SpecVolDSa', 'SpecVolDP': 'SpecVolDP',
             'BruntVaisalaFreqSq': 'N2'}
NWORST = 10


def summary_rows(z, meta):
    rows = []
    for t in TYPES:
        for q in QUANTITIES:
            k = '%s/%s/' % (t, q)
            d = z[k + 'digits']
            re_ = z[k + 'rel_err']
            cap = cap_for(t)
            p = np.percentile(d, [0, 5, 25, 50, 75, 95, 100])
            rows.append({
                'type': t, 'quantity': q, 'n_scored': len(d), 'cap': '%.4f' % cap,
                'min': p[0], 'p5': p[1], 'p25': p[2], 'median': p[3], 'p75': p[4], 'p95': p[5], 'max': p[6],
                'n_scored_zero': int((d == 0.0).sum()),
                'n_nonfinite': int(meta[k + 'n_nonfinite']),
                'n_at_cap': int((d >= cap).sum()),
                'median_rel_err': float(np.median(re_[np.isfinite(re_)])),
                'max_rel_err': float(np.max(re_[np.isfinite(re_)])),
            })
    return rows


def classify(z, t, q, idx, med_abs):
    """Text describing why a point has low digits."""
    k = '%s/%s/' % (t, q)
    c, l = int(z[k + 'cell'][idx]), int(z[k + 'layer'][idx])
    ref = float(z[k + 'ref_hi'][idx]) + float(z[k + 'ref_lo'][idx])
    ratio = abs(ref) / med_abs
    f = lambda n: float(z['%s/field/%s' % (t, n)][c, l])
    info = 'T=%.3f S=%.3f P=%.3e |ref|/median|ref|=%.2e' % (f('Temperature'), f('Salinity'), f('PressureMid'), ratio)
    why = []
    if q == 'BruntVaisalaFreqSq':
        g = lambda n, kk: float(z['%s/field/%s' % (t, n)][c, kk])
        dCt = g('Temperature', l) - g('Temperature', l - 1)
        dSa = g('Salinity', l) - g('Salinity', l - 1)
        t1 = 0.5 * (g('SpecVolDSa', l) + g('SpecVolDSa', l - 1)) * dSa
        t2 = 0.5 * (g('SpecVolDCt', l) + g('SpecVolDCt', l - 1)) * dCt
        den = abs(t1) + abs(t2)
        canc = abs(t1 + t2) / den if den > 0 else float('nan')
        info += ' dCt=%.3e dSa=%.3e cancel=|t1+t2|/(|t1|+|t2|)=%.2e (layer-averaged derivatives, approximate)' % (dCt, dSa, canc)
        if canc < 1e-2 or ratio < 0.1:
            why.append('near a zero crossing of N2 (density-compensated T/S jump: the two terms cancel)')
    elif ratio < 0.1:
        why.append('|ref| is small against the typical value: close to a zero of the quantity, where the '
                   'polynomial terms cancel')
    if not why:
        why.append('no cancellation: tail of the ordinary rounding-error distribution')
    return c, l, ref, info, '; '.join(why)


def write_worst(z, outdir):
    lines = ['# %d lowest-digit points per (type, quantity). cell/layer are 0-based; for BruntVaisalaFreqSq layer K is the'
             % NWORST,
             '# interface between layers K-1 and K. value = kernel output, reference = binary128 reference (as double).', '']
    for q in QUANTITIES:
        for t in TYPES:
            k = '%s/%s/' % (t, q)
            d = z[k + 'digits']
            med_abs = float(np.median(np.abs(z[k + 'ref_hi'])))
            order = np.argsort(d, kind='stable')[:NWORST]
            lines.append('== %s  %s  (cap %.2f, median |ref| %.3e)' % (q, t, cap_for(t), med_abs))
            for i in order:
                c, l, ref, info, why = classify(z, t, q, int(i), med_abs)
                lines.append('  digits %6.3f  cell %5d layer %2d  value %+.17e  reference %+.17e  relerr %.2e' % (
                    d[i], c, l, z[k + 'cand'][i], ref, z[k + 'rel_err'][i]))
                lines.append('      %s' % info)
                lines.append('      -> %s' % why)
            lines.append('')
    with open(os.path.join(outdir, 'lowest_digit_points.txt'), 'w') as h:
        h.write('\n'.join(lines) + '\n')


def parse_host(path):
    """medians (ff vs quad, Real vs quad) per tier and function, ARBITRARY DOUBLE section only."""
    out = {}
    tier = None
    for line in open(path):
        if line.startswith('######## FLOAT-REPRESENTABLE'):
            break
        m = re.match(r'== tier (\w+)', line)
        if m:
            tier = m.group(1)
            continue
        if tier and '|' in line and not line.startswith('function') and 'operator()' not in line:
            parts = [p.split() for p in line.split('|')]
            name = parts[0][0]
            out[(tier, name)] = (float(parts[1][1]), float(parts[3][1]))   # ff vs quad median, Real vs quad median
    return out


def write_host_comparison(rows, outdir):
    if not os.path.isfile(HOST_TEST):
        print('skip host_test_comparison: missing', HOST_TEST)
        return
    host = parse_host(HOST_TEST)
    med = {(r['type'], r['quantity']): r['median_rel_err'] for r in rows}
    lines = ['# Median relative error vs binary128: QU240 state (this study) vs the host test grid',
             '# (results/GB300/omega_patched_eos/host_test/eos_xp_test.txt, ARBITRARY DOUBLE section: 20900 synthetic states,',
             '# Ct -2..36, Sa 0.5..41, P 0..1e8 Pa; N2 on adjacent-level pairs with large dCt/dSa/dP).',
             '# The input distributions differ, so agreement within a small factor is what to expect.',
             '%-20s %-8s %12s %12s %8s' % ('quantity', 'type', 'QU240 med', 'host med', 'ratio')]
    for q in QUANTITIES:
        if q not in HOST_NAME:
            continue
        for t, tier, col in (('double', 'ff', 1), ('ff', 'ff', 0), ('ff_fast', 'ff_fast', 0)):
            h = host.get((tier, HOST_NAME[q]))
            if h is None:
                continue
            hv = h[col]
            mv = med[(t, q)]
            lines.append('%-20s %-8s %12.2e %12.2e %8.2f' % (q, t, mv, hv, mv / hv if hv else float('nan')))
    # displaced volume = SpecVol at another pressure
    for t in TYPES:
        lines.append('%-20s %-8s %12.2e %12s %8s' % ('SpecVolDisplaced', t, med[(t, 'SpecVolDisplaced')], '(as SpecVol)', ''))
    lines.append('')
    lines.append('# Digits before the cap, from the median relative error: -log10(median rel err)')
    for t in TYPES:
        lines.append('%-8s ' % t + '  '.join('%s %.2f' % (q, -np.log10(med[(t, q)])) for q in QUANTITIES))
    with open(os.path.join(outdir, 'host_test_comparison.txt'), 'w') as h:
        h.write('\n'.join(lines) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', required=True)
    ap.add_argument('--outdir', required=True)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    z = np.load(a.npz)
    meta = json.load(open(os.path.splitext(a.npz)[0] + '_meta.json'))
    rows = summary_rows(z, meta)
    with open(os.path.join(a.outdir, 'eos_digits_summary.csv'), 'w', newline='') as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: ('%.6g' % v if isinstance(v, float) else v) for k, v in r.items()})
    write_worst(z, a.outdir)
    write_host_comparison(rows, a.outdir)
    with open(os.path.join(a.outdir, 'checks.json'), 'w') as h:
        json.dump(meta['checks'], h, indent=1, sort_keys=True)
    print('wrote summary, lowest_digit_points, host_test_comparison, checks in', a.outdir)


if __name__ == '__main__':
    main()
