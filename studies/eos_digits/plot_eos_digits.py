#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""STAGE 2b (any node, numpy + matplotlib): box plots of precise decimal digits of the Omega EOS kernels.

One figure, one row of three panels (Double baseline, FloatFloat ff, FloatFloat fast ff_fast), x = output quantity,
y = precise decimal digits (shared). Same style as ~/qcdloop/error_analysis/float/plot_xpmath_coeff1_real.py:
yellow boxes with black edge, red median, dark-orange outliers, dashed grid, 300 dpi PNG with a tight bbox.
Reads only the npz written by stage1_eos_digits.py.

    python3 studies/eos_digits/plot_eos_digits.py --npz $WORK/eos_digits/eos_digits.npz --out figures/eos_digits_boxplot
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
from eos_digits_common import QUANTITIES, TYPES, TYPE_LABEL, cap_for  # noqa: E402

XLABEL = {'SpecVol': 'SpecVol', 'SpecVolDCt': 'SpecVolDCt', 'SpecVolDSa': 'SpecVolDSa', 'SpecVolDP': 'SpecVolDP',
          'BruntVaisalaFreqSq': 'BruntVaisalaFreqSq', 'SpecVolDisplaced': 'SpecVolDisplaced'}
Y_MAX = 17.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', required=True)
    ap.add_argument('--out', required=True, help='output path without extension; .png (300 dpi) and .pdf are written')
    a = ap.parse_args()
    z = np.load(a.npz)
    meta = json.load(open(os.path.splitext(a.npz)[0] + '_meta.json'))
    series = {t: [z['%s/%s/digits' % (t, q)] for q in QUANTITIES] for t in TYPES}
    nonfin = sum(meta['%s/%s/n_nonfinite' % (t, q)] for t in TYPES for q in QUANTITIES)
    zeros = sum(int((z['%s/%s/digits' % (t, q)] == 0).sum()) for t in TYPES for q in QUANTITIES)
    y_min = max(0.0, np.floor(min(s.min() for t in TYPES for s in series[t])) - 1.0)
    npts = int(z['mask'].sum())

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6), sharex=True, sharey=True)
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
        ax.axhline(cap_for(t), color='gray', linestyle=':', linewidth=1.0)
        ax.text(0.5, cap_for(t) + 0.08, 'cap %.2f' % cap_for(t), fontsize=7, color='gray', va='bottom')
        ax.set_title(TYPE_LABEL[t], fontsize=11, fontweight='bold')
        ax.set_ylim(y_min, Y_MAX)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_xticks(range(1, len(QUANTITIES) + 1))
        ax.set_xticklabels([XLABEL[q] for q in QUANTITIES], rotation=45, ha='right', fontsize=8)
        ax.set_xlabel('Output quantity', fontsize=10)
    axes[0].set_ylabel('Precise Decimal Digits', fontsize=10)
    fig.suptitle('Omega TEOS-10 EOS kernels, QU240 state: arithmetic error vs binary128 evaluation of the same '
                 'algorithm on the same stored double inputs (not model error)',
                 fontsize=11, y=1.0)
    fig.tight_layout()
    fig.text(0.5, -0.07,
             'QU240: %d active (cell, layer) points per quantity (%d interior interfaces for BruntVaisalaFreqSq). '
             'digits = -log10(|x - ref| / |ref|), capped at 15.95 (double, 53 bits) and 14.45 (ff, ff_fast, 48 bits); '
             'exact agreement scores the cap.\nNon-finite outputs score 0 digits: %d non-finite values, %d points '
             'scored 0 in total over all panels. Reference: binary128 (same algorithm, exact quad coefficients).'
             % (npts, meta['double/BruntVaisalaFreqSq/n_scored'], nonfin, zeros),
             ha='center', va='top', fontsize=8)
    d = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(d, exist_ok=True)
    fig.savefig(a.out + '.png', dpi=300, bbox_inches='tight')
    fig.savefig(a.out + '.pdf', bbox_inches='tight')
    plt.close(fig)
    print('saved %s.png and %s.pdf' % (a.out, a.out))


if __name__ == '__main__':
    main()
