#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""STAGE 2b (any node, numpy + matplotlib): box plots of precise decimal digits of the Omega EOS kernels.

One figure, one row of three panels (FP64 baseline, xp::ff, xp::ff_fast), x = output quantity,
y = precise decimal digits (shared). Same style as ~/qcdloop/error_analysis/float/plot_xpmath_coeff1_real.py:
yellow boxes with black edge, red median, dark-orange outliers, dashed grid, 300 dpi PNG with a tight bbox.
Reads only the npz written by stage1_eos_digits.py and recomputes digits with a uniform cap (default 16.0).

    python3 studies/eos_digits/plot_eos_digits.py --npz $WORK/eos_digits/eos_digits.npz --out figures/GB300/eos_digits_boxplot
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eos_digits_common import QUANTITIES, TYPES, TYPE_LABEL, digits_vec  # noqa: E402

XLABEL = {'SpecVol': 'SpecVol', 'SpecVolDCt': 'SpecVolDCt', 'SpecVolDSa': 'SpecVolDSa', 'SpecVolDP': 'SpecVolDP',
          'BruntVaisalaFreqSq': 'BruntVaisalaFreqSq', 'SpecVolDisplaced': 'SpecVolDisplaced'}
UNIFORM_CAP = 16.0
Y_MAX = 17.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', required=True)
    ap.add_argument('--out', required=True, help='output path without extension; .png (300 dpi), .pdf, and .txt are written')
    ap.add_argument('--cap', type=float, default=UNIFORM_CAP, help='uniform digit cap across all panels (default 16.0)')
    a = ap.parse_args()
    z = np.load(a.npz)
    meta = json.load(open(os.path.splitext(a.npz)[0] + '_meta.json'))
    cap = a.cap

    series = {}
    for t in TYPES:
        series[t] = []
        for q in QUANTITIES:
            pfx = '%s/%s' % (t, q)
            d = digits_vec(z[pfx + '/ref_hi'], z[pfx + '/abs_err'], z[pfx + '/rel_err'],
                           np.isfinite(z[pfx + '/cand']), cap)
            series[t].append(d)

    nonfin = sum(meta['%s/%s/n_nonfinite' % (t, q)] for t in TYPES for q in QUANTITIES)
    zeros = sum(int((s == 0).sum()) for t in TYPES for s in series[t])
    y_min = 0.0
    npts = int(z['mask'].sum())

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharex=True, sharey=True)
    for ax, t in zip(axes, TYPES):
        bp = ax.boxplot(
            series[t], positions=range(1, len(QUANTITIES) + 1), patch_artist=True, widths=0.6,
            flierprops=dict(marker='o', markerfacecolor='darkorange', markeredgecolor='darkorange',
                            markersize=3, linestyle='none', markeredgewidth=0.3))
        for patch in bp['boxes']:
            patch.set_facecolor('yellow')
            patch.set_edgecolor('black')
        for median in bp['medians']:
            median.set_color('red')
            median.set_linewidth(1.5)
        for fl in bp['fliers']:
            fl.set_rasterized(True)   # hundreds of thousands of outliers: keep the PDF small
        ax.axhline(cap, color='gray', linestyle=':', linewidth=1.0)
        ax.text(0.5, cap + 0.08, 'cap %g' % cap, fontsize=7, color='gray', va='bottom')
        ax.set_title(TYPE_LABEL[t], fontsize=11, fontweight='bold')
        ax.set_ylim(y_min, Y_MAX)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_xticks(range(1, len(QUANTITIES) + 1))
        ax.set_xticklabels([XLABEL[q] for q in QUANTITIES], rotation=45, ha='right', fontsize=8)
        ax.set_xlabel('Output quantity', fontsize=10)
    axes[0].set_ylabel('Precise Decimal Digits', fontsize=10)
    fig.suptitle('Omega TEOS-10 EOS Kernels: Precise Decimal Digits vs. Binary128 Reference',
                 fontsize=12, y=1.0)
    fig.tight_layout()

    d = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(d, exist_ok=True)
    fig.savefig(a.out + '.png', dpi=300, bbox_inches='tight')
    fig.savefig(a.out + '.pdf', bbox_inches='tight')
    plt.close(fig)

    caption = (
        'Precise decimal digits of the six outputs produced by the three converted Omega TEOS-10 EOS kernels '
        'on the QU240 state (%d active cell-layer points per quantity; %d interior interfaces for '
        'BruntVaisalaFreqSq), comparing FP64 (baseline), xp::ff, and xp::ff_fast against a binary128 '
        'evaluation of the same algorithm on the same stored double inputs (arithmetic error, not model error). '
        'Digits are defined as -log10(|x - ref| / |ref|), uniformly capped at %g across all panels; exact '
        'agreement scores the cap. Non-finite outputs score 0 digits (%d non-finite values, %d points scored 0 '
        'in total over all panels).'
        % (npts, meta['double/BruntVaisalaFreqSq/n_scored'], cap, nonfin, zeros)
    )
    with open(a.out + '.txt', 'w') as f:
        f.write(caption + '\n')
    print('saved %s.png, %s.pdf, and %s.txt' % (a.out, a.out, a.out))


if __name__ == '__main__':
    main()
