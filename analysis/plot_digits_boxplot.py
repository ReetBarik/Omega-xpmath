#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Box plots of precise decimal digits for ALL quantities written by the converted Omega kernels.

28 quantities = 6 from the three TEOS-10 EOS kernels (studies/eos_digits) + 10 from the four VertMix
kernels (studies/vertmix_digits) + 12 from the three Tendencies kernels (studies/tendencies_digits).
One figure, three panels (FP64 baseline, xp::ff, xp::ff_fast), x = output quantity, y = precise
decimal digits (shared, 0 to 17). Uniform digit cap 16.0.

Digits are recomputed from the stored binary128-reference errors with the same digits_vec() rule as
each study (see the docstrings there). Reads only the three npz files written by the studies.

    python3 analysis/plot_digits_boxplot.py \
        --eos-npz $WORK/eos_digits/eos_digits.npz --vertmix-npz $WORK/vertmix_digits/vertmix_digits.npz \
        --tendencies-npz $WORK/tendencies_digits/tendencies_digits.npz \
        --out figures/digits_boxplot
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'studies', 'eos_digits'))
sys.path.insert(0, os.path.join(ROOT, 'studies', 'vertmix_digits'))
sys.path.insert(0, os.path.join(ROOT, 'studies', 'tendencies_digits'))
import eos_digits_common as E  # noqa: E402
import vertmix_digits_common as V  # noqa: E402
import tendencies_digits_common as T  # noqa: E402

UNIFORM_CAP = 16.0
Y_MAX = 17.0
TYPES = ('double', 'ff', 'ff_fast')
TYPE_LABEL = {'double': 'FP64 (baseline)', 'ff': 'xp::ff', 'ff_fast': 'xp::ff_fast'}
# (family, quantity name in the npz, kernel label on the x axis)
EOS_Q = [(q, q) for q in E.QUANTITIES]
VM_Q = [(q, q) for q in V.QUANTITIES]
TEND_Q = [(q, q) for q in T.QUANTITIES]


def load_series(npz_path, quantities, digits_fn, extra_kw):
    """series[t][i] = digits array for quantity i of type t; also n_points and n_nonfinite"""
    z = np.load(npz_path)
    meta_path = os.path.splitext(npz_path)[0] + '_meta.json'
    if not os.path.exists(meta_path):
        stem = os.path.splitext(os.path.basename(npz_path))[0]
        meta_path = os.path.join(ROOT, 'results', stem, stem + '_meta.json')
    meta = json.load(open(meta_path))
    series = {t: [] for t in TYPES}
    npts = {}
    nonfin = 0
    for t in TYPES:
        for q, _ in quantities:
            pfx = '%s/%s' % (t, q)
            if pfx + '/cand' in z:
                fin = np.isfinite(z[pfx + '/cand'])
                d = digits_fn(z[pfx + '/ref_hi'], z[pfx + '/abs_err'], z[pfx + '/rel_err'],
                              fin, **extra_kw)
                nonfin += int(meta['%s/%s/n_nonfinite' % (t, q)])
            else:
                d = np.minimum(z['%s__%s' % (q, t)], extra_kw.get('cap', UNIFORM_CAP))
                nonfin += int(meta['quantities'][q]['tiers'][t]['non_finite'])
            series[t].append(d)
            npts[(t, q)] = int(d.size)
    return series, npts, nonfin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eos-npz', required=True)
    ap.add_argument('--vertmix-npz', required=True)
    ap.add_argument('--tendencies-npz', required=True)
    ap.add_argument('--out', required=True,
                    help='output path without extension; .png (300 dpi), .pdf and .txt are written')
    ap.add_argument('--cap', type=float, default=UNIFORM_CAP)
    a = ap.parse_args()
    cap = a.cap

    s_eos, n_eos, nf_eos = load_series(a.eos_npz, EOS_Q, E.digits_vec, {'cap': cap})
    s_vm, n_vm, nf_vm = load_series(a.vertmix_npz, VM_Q, V.digits_vec, {'cap': cap})
    s_tend, n_tend, nf_tend = load_series(a.tendencies_npz, TEND_Q, T.digits_vec, {'cap': cap})
    quantities = [q for q, _ in EOS_Q] + [q for q, _ in VM_Q] + [q for q, _ in TEND_Q]
    labels = quantities  # names are unique across the three families
    series = {t: s_eos[t] + s_vm[t] + s_tend[t] for t in TYPES}
    nq = len(quantities)
    n_eos_q = len(EOS_Q)
    n_vm_q = len(VM_Q)

    fig, axes = plt.subplots(1, 3, figsize=(24, 6.2), sharex=True, sharey=True)
    for ax, t in zip(axes, TYPES):
        bp = ax.boxplot(
            series[t], positions=range(1, nq + 1), patch_artist=True, widths=0.6,
            flierprops=dict(marker='o', markerfacecolor='darkorange', markeredgecolor='darkorange',
                            markersize=3, linestyle='none', markeredgewidth=0.3))
        for patch in bp['boxes']:
            patch.set_facecolor('yellow')
            patch.set_edgecolor('black')
        for median in bp['medians']:
            median.set_color('red')
            median.set_linewidth(1.5)
        for fl in bp['fliers']:
            fl.set_rasterized(True)  # hundreds of thousands of outliers: keep the PDF small
        ax.axhline(cap, color='gray', linestyle=':', linewidth=1.0)
        ax.text(0.6, cap + 0.12, 'cap %g' % cap, fontsize=7, color='gray', va='bottom')
        ax.axvline(n_eos_q + 0.5, color='gray', linestyle='-', linewidth=0.8, alpha=0.6)
        ax.axvline(n_eos_q + n_vm_q + 0.5, color='gray', linestyle='-', linewidth=0.8, alpha=0.6)
        ax.set_title(TYPE_LABEL[t], fontsize=11, fontweight='bold')
        ax.set_ylim(0.0, Y_MAX)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_xticks(range(1, nq + 1))
        ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=7.5)
        ax.set_xlabel('Output quantity', fontsize=10)
        ax.text((1 + n_eos_q) / 2.0, Y_MAX - 0.35, 'EOS (3)', ha='center',
                va='top', fontsize=8, style='italic')
        ax.text((n_eos_q + 1 + n_eos_q + n_vm_q) / 2.0, Y_MAX - 0.35, 'VertMix (4)', ha='center',
                va='top', fontsize=8, style='italic')
        ax.text((n_eos_q + n_vm_q + 1 + nq) / 2.0, Y_MAX - 0.35, 'Tendencies (3)', ha='center',
                va='top', fontsize=8, style='italic')
    axes[0].set_ylabel('Precise Decimal Digits', fontsize=10)
    fig.suptitle('Omega Converted Kernels: Precise Decimal Digits vs. Binary128 Reference '
                 '(%d quantities)' % nq, fontsize=12, y=1.0)
    fig.tight_layout()

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out + '.png', dpi=300, bbox_inches='tight')
    fig.savefig(a.out + '.pdf', bbox_inches='tight')
    plt.close(fig)

    # per-quantity medians for the report (printed, and in the caption file as a sanity check)
    lines = []
    for i, q in enumerate(quantities):
        meds = ' / '.join('%s %.2f' % (t, float(np.median(series[t][i]))) for t in TYPES)
        lines.append('%-22s median digits: %s' % (q, meds))
    print('\n'.join(lines))

    n_points_eos = n_eos[('double', 'SpecVol')]
    n_bvf = n_eos[('double', 'BruntVaisalaFreqSq')]
    n_vm_cell = n_vm[('double', 'Temperature')]
    n_vm_edge = n_vm[('double', 'NormalVelocity')]
    n_vm_iface = n_vm[('double', 'GradRichNum')]
    n_tend_cell = n_tend[('double', 'PseudoThicknessTend')]
    n_tend_edge = n_tend[('double', 'NormalVelocityTend')]
    caption = (
        'Precise decimal digits of all %d quantities written by the ten converted Omega kernels '
        '(%d TEOS-10 EOS quantities on the EOS QU240 state: %d active cell-layer points each, '
        '%d interior interfaces for BruntVaisalaFreqSq; %d VertMix quantities on the 5-step QU240 '
        'state: %d cell-layer, %d edge-layer and %d interface points, by quantity; %d Tendencies '
        'quantities on the 5-step QU240 state: %d cell-layer and %d edge-layer points, by quantity). '
        'The FP64 baseline, xp::ff, and xp::ff_fast values are compared with a binary128 evaluation '
        'of the same algorithm on the same stored double inputs (arithmetic error, not model error). '
        'Digits are defined as -log10(|x - ref| / |ref|), uniformly capped at %g in all panels; '
        'exact agreement scores the cap. Non-finite outputs score 0 digits; this run had %d '
        'non-finite outputs in total.'
        % (nq, n_eos_q, n_points_eos, n_bvf, len(VM_Q), n_vm_cell, n_vm_edge, n_vm_iface,
           len(TEND_Q), n_tend_cell, n_tend_edge, cap, nf_eos + nf_vm + nf_tend)
    )
    with open(a.out + '.txt', 'w') as f:
        f.write(caption + '\n')
    print('saved %s.png, %s.pdf, and %s.txt' % (a.out, a.out, a.out))


if __name__ == '__main__':
    main()
