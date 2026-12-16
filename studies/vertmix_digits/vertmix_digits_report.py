#!/usr/bin/env python3
"""STAGE 2 (any node, numpy only): summary CSV, lowest-digit points, and checks for VertMix digits.

    python3 studies/vertmix_digits/vertmix_digits_report.py \
        --npz $WORK/vertmix_digits/vertmix_digits.npz \
        --outdir results/GB300/vertmix_digits
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vertmix_digits_common import (  # noqa: E402
    KERNEL_OF,
    QUANTITIES,
    TYPES,
    UNIFORM_CAP,
)

NWORST = 10


def summary_rows(z, meta):
    rows = []
    for t in TYPES:
        for q in QUANTITIES:
            k = '%s/%s/' % (t, q)
            d = z[k + 'digits']
            re_ = z[k + 'rel_err']
            fin_re = re_[np.isfinite(re_)]
            p = np.percentile(d, [0, 5, 25, 50, 75, 95, 100])
            rows.append({
                'type': t,
                'kernel': KERNEL_OF[q],
                'quantity': q,
                'n_scored': len(d),
                'cap': '%.1f' % UNIFORM_CAP,
                'min': p[0],
                'p5': p[1],
                'p25': p[2],
                'median': p[3],
                'p75': p[4],
                'p95': p[5],
                'max': p[6],
                'n_scored_zero': int((d == 0.0).sum()),
                'n_nonfinite': int(meta[k + 'n_nonfinite']),
                'n_at_cap': int((d >= UNIFORM_CAP).sum()),
                'median_rel_err': float(np.median(fin_re)) if len(fin_re) else float('nan'),
                'max_rel_err': float(np.max(fin_re)) if len(fin_re) else float('nan'),
            })
    return rows


def write_worst(z, outdir):
    lines = [
        '# %d lowest-digit points per (quantity, type). elem = cell or edge (0-based), layer = K (0-based).' % NWORST,
        '# cap = %.1f (uniform). value = stored double output, reference = binary128 reference.' % UNIFORM_CAP,
        '',
    ]
    for q in QUANTITIES:
        for t in TYPES:
            k = '%s/%s/' % (t, q)
            d = z[k + 'digits']
            med_abs = float(np.median(np.abs(z[k + 'ref_hi'])))
            order = np.argsort(d, kind='stable')[:NWORST]
            lines.append('== %s (%s)  %s  (cap %.1f, median |ref| %.3e)' % (q, KERNEL_OF[q], t, UNIFORM_CAP, med_abs))
            for i in order:
                idx = int(i)
                ref = float(z[k + 'ref_hi'][idx]) + float(z[k + 'ref_lo'][idx])
                lines.append('  digits %6.3f  elem %5d layer %2d  value %+.17e  reference %+.17e  relerr %.2e' % (
                    d[idx], int(z[k + 'elem'][idx]), int(z[k + 'layer'][idx]),
                    z[k + 'cand'][idx], ref, z[k + 'rel_err'][idx]))
            lines.append('')
    with open(os.path.join(outdir, 'lowest_digit_points.txt'), 'w') as h:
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
    csv_path = os.path.join(a.outdir, 'vertmix_digits_summary.csv')
    with open(csv_path, 'w', newline='') as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: ('%.6g' % v if isinstance(v, float) else v) for k, v in r.items()})
    write_worst(z, a.outdir)
    with open(os.path.join(a.outdir, 'checks.json'), 'w') as h:
        json.dump(meta['checks'], h, indent=1, sort_keys=True)
    print('wrote', csv_path)
    print('\n%-22s %-8s %7s %7s %7s %7s %7s %10s %10s' % (
        'quantity', 'type', 'min', 'p5', 'p25', 'median', 'p95', 'med_re', 'max_re'))
    for r in rows:
        print('%-22s %-8s %7.2f %7.2f %7.2f %7.2f %7.2f %10.2e %10.2e' % (
            r['quantity'], r['type'], r['min'], r['p5'], r['p25'], r['median'], r['p95'],
            r['median_rel_err'], r['max_rel_err']))


if __name__ == '__main__':
    main()
