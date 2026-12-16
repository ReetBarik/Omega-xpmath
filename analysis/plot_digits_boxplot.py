#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Box plots of precise decimal digits for ALL quantities written by the converted Omega kernels.

59 quantities = 6 from the three TEOS-10 EOS kernels (studies/eos_digits) + 10 from the four VertMix
kernels (studies/vertmix_digits) + 12 from the three Tendencies kernels (studies/tendencies_digits)
+ 15 from the AuxiliaryState functions (studies/aux_digits) + 10 from the five VertAdv functions
(studies/vertadv_digits) + 6 from the three PressureGrad functions (studies/pgrad_digits).
One figure, three panels (FP64 baseline, xp::ff, xp::ff_fast), x = output quantity, y = precise
decimal digits (shared, 0 to 17). Uniform digit cap 16.0.

Digits are recomputed from the stored binary128-reference errors with the same digits_vec() rule as
each study (see the docstrings there). Reads only the six npz files written by the studies.

    python3 analysis/plot_digits_boxplot.py \
        --eos-npz $WORK/eos_digits/eos_digits.npz --vertmix-npz $WORK/vertmix_digits/vertmix_digits.npz \
        --tendencies-npz $WORK/tendencies_digits/tendencies_digits.npz \
        --aux-npz $WORK/aux_digits/aux_digits.npz \
        --vertadv-npz $WORK/vertadv_digits/vertadv_digits.npz \
        --pgrad-npz $WORK/pgrad_digits/pgrad_digits.npz \
        --out figures/GB300/digits_boxplot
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
sys.path.insert(0, os.path.join(ROOT, 'studies', 'aux_digits'))
sys.path.insert(0, os.path.join(ROOT, 'studies', 'vertadv_digits'))
sys.path.insert(0, os.path.join(ROOT, 'studies', 'pgrad_digits'))
import eos_digits_common as E  # noqa: E402
import vertmix_digits_common as V  # noqa: E402
import tendencies_digits_common as T  # noqa: E402
import aux_digits_common as A  # noqa: E402
import vertadv_digits_common as D  # noqa: E402
import pgrad_digits_common as P  # noqa: E402

UNIFORM_CAP = 16.0
Y_MAX = 17.0
TYPES = ('double', 'ff', 'ff_fast')
TYPE_LABEL = {'double': 'FP64 (baseline)', 'ff': 'xp::ff', 'ff_fast': 'xp::ff_fast'}
# (family, quantity name in the npz, kernel label on the x axis)
EOS_Q = [(q, q) for q in E.QUANTITIES]
VM_Q = [(q, q) for q in V.QUANTITIES]
TEND_Q = [(q, q) for q in T.QUANTITIES]
AUX_Q = [(q, q) for q in A.QUANTITIES]
VA_Q = [(q, q) for q in D.QUANTITIES]
PG_Q = [(q, q) for q in P.QUANTITIES]


def resolve_meta(npz_path, stem=None):
    """Find *_meta.json next to the npz, or under results/GB{200,300}/<stem>/."""
    if stem is None:
        stem = os.path.splitext(os.path.basename(npz_path))[0]
    candidates = [
        os.path.splitext(npz_path)[0] + '_meta.json',
        os.path.join(ROOT, 'results', 'GB200', stem, stem + '_meta.json'),
        os.path.join(ROOT, 'results', 'GB300', stem, stem + '_meta.json'),
        os.path.join(ROOT, 'results', stem, stem + '_meta.json'),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise SystemExit('meta not found for %s; tried:\n  %s' % (npz_path, '\n  '.join(candidates)))


def load_series_precomputed(npz_path, meta_path, quantities, cap):
    """VertAdv npz stores finished digit arrays under '<Quantity>_<tier>_digits'."""
    z = np.load(npz_path)
    meta = json.load(open(meta_path))
    series = {t: [] for t in TYPES}
    npts = {}
    nonfin = 0
    for t in TYPES:
        for q, _ in quantities:
            d = np.minimum(z['%s_%s_digits' % (q, t)], cap)
            series[t].append(d)
            npts[(t, q)] = int(d.size)
            nonfin += int(meta['quantities'][q]['types'][t]['nonfinite'])
    return series, npts, nonfin


def load_series(npz_path, quantities, digits_fn, extra_kw):
    """series[t][i] = digits array for quantity i of type t; also n_points and n_nonfinite"""
    z = np.load(npz_path)
    meta_path = resolve_meta(npz_path)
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
    ap.add_argument('--aux-npz', required=True)
    ap.add_argument('--vertadv-npz', required=True)
    ap.add_argument('--pgrad-npz', required=True)
    ap.add_argument('--out', required=True,
                    help='output path without extension; .png (300 dpi), .pdf and .txt are written')
    ap.add_argument('--cap', type=float, default=UNIFORM_CAP)
    a = ap.parse_args()
    cap = a.cap

    s_eos, n_eos, nf_eos = load_series(a.eos_npz, EOS_Q, E.digits_vec, {'cap': cap})
    s_vm, n_vm, nf_vm = load_series(a.vertmix_npz, VM_Q, V.digits_vec, {'cap': cap})
    s_tend, n_tend, nf_tend = load_series(a.tendencies_npz, TEND_Q, T.digits_vec, {'cap': cap})
    s_aux, n_aux, nf_aux = load_series(a.aux_npz, AUX_Q, A.digits_vec, {'cap': cap})
    s_va, n_va, nf_va = load_series_precomputed(
        a.vertadv_npz, resolve_meta(a.vertadv_npz, 'vertadv_digits'), VA_Q, cap)
    s_pg, n_pg, nf_pg = load_series_precomputed(
        a.pgrad_npz, resolve_meta(a.pgrad_npz, 'pgrad_digits'), PG_Q, cap)
    quantities = ([q for q, _ in EOS_Q] + [q for q, _ in VM_Q] + [q for q, _ in TEND_Q]
                  + [q for q, _ in AUX_Q] + [q for q, _ in VA_Q] + [q for q, _ in PG_Q])
    labels = quantities  # names are unique across the six families
    series = {t: s_eos[t] + s_vm[t] + s_tend[t] + s_aux[t] + s_va[t] + s_pg[t] for t in TYPES}
    nq = len(quantities)
    n_eos_q = len(EOS_Q)
    n_vm_q = len(VM_Q)
    n_tend_q = len(TEND_Q)
    n_aux_q = len(AUX_Q)
    b1 = n_eos_q                 # last EOS index
    b2 = b1 + n_vm_q             # last VertMix index
    b3 = b2 + n_tend_q           # last Tendencies index

    fam_rows = [
        ('TEOS-10 EOS (3 kernels)', [q for q, _ in EOS_Q], s_eos),
        ('VertMix (4 kernels)', [q for q, _ in VM_Q], s_vm),
        ('Tendencies (3 kernels)', [q for q, _ in TEND_Q], s_tend),
        ('AuxiliaryState (6 functions)', [q for q, _ in AUX_Q], s_aux),
        ('VertAdv (5 functions)', [q for q, _ in VA_Q], s_va),
        ('PressureGrad (3 functions)', [q for q, _ in PG_Q], s_pg),
    ]

    fig, axes = plt.subplots(len(fam_rows), 3, figsize=(20, 22.5), sharey=True)
    for row_idx, (fam_title, row_labels, row_series) in enumerate(fam_rows):
        nr = len(row_labels)
        for col_idx, t in enumerate(TYPES):
            ax = axes[row_idx, col_idx]
            bp = ax.boxplot(
                row_series[t], positions=range(1, nr + 1), patch_artist=True, widths=0.58,
                flierprops=dict(marker='o', markerfacecolor='darkorange',
                                markeredgecolor='darkorange', markersize=3,
                                linestyle='none', markeredgewidth=0.3))
            for patch in bp['boxes']:
                patch.set_facecolor('yellow')
                patch.set_edgecolor('black')
            for median in bp['medians']:
                median.set_color('red')
                median.set_linewidth(1.5)
            for fl in bp['fliers']:
                fl.set_rasterized(True)  # hundreds of thousands of outliers: keep the PDF small
            ax.axhline(cap, color='gray', linestyle=':', linewidth=1.0)
            ax.text(0.55, cap + 0.12, 'cap %g' % cap, fontsize=7.5, color='gray', va='bottom')
            if row_idx == 0:
                ax.set_title(TYPE_LABEL[t], fontsize=12, fontweight='bold', pad=8)
            ax.set_ylim(0.0, Y_MAX)
            ax.grid(True, alpha=0.3, linestyle='--')
            ax.set_xticks(range(1, nr + 1))
            ax.set_xticklabels(row_labels, rotation=40, ha='right', fontsize=8.5)
            if col_idx == 0:
                ax.set_ylabel('%s\nPrecise Decimal Digits' % fam_title, fontsize=9.5,
                              fontweight='bold')
            if row_idx == len(fam_rows) - 1:
                ax.set_xlabel('Output quantity', fontsize=10)
    fig.suptitle('Omega Converted Kernels: Precise Decimal Digits vs. Binary128 Reference '
                 '(%d quantities)' % nq, fontsize=14, fontweight='bold', y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.985])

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
    n_aux_cell = n_aux[('double', 'KineticEnergyCell')]
    n_aux_edge = n_aux[('double', 'MeanPseudoThickEdge')]
    n_aux_vert = n_aux[('double', 'RelVortVertex')]
    n_va_iface = n_va[('double', 'VerticalPseudoVelocity')]
    n_va_edge = n_va[('double', 'VelocityVAdvTend')]
    n_pg_cell = n_pg[('double', 'ReconSlopeCt')]
    n_pg_edge = n_pg[('double', 'FiniteVolumeTend')]
    n_pg_iface = n_pg[('double', 'DeltaZFixedP')]
    if 'GB200' in os.path.abspath(a.out):
        platform_note = ' Measured on B200/blackwell00.'
    elif 'GB300' in os.path.abspath(a.out):
        platform_note = ' Measured on GB300.'
    else:
        platform_note = ''
    caption = (
        'Precise decimal digits of all %d quantities written by the 24 converted Omega '
        'functions. TEOS-10 EOS (%d quantities on the EOS QU240 state: %d active cell-layer points '
        'each, %d interior interfaces for BruntVaisalaFreqSq); VertMix (%d quantities on the 5-step '
        'QU240 state: %d cell-layer, %d edge-layer and %d interface points, by quantity); '
        'Tendencies (%d quantities on the 5-step QU240 state: %d cell-layer and %d edge-layer points, '
        'by quantity); AuxiliaryState (%d quantities on the 5-step QU240 state: %d edge-layer, %d '
        'cell-layer and %d vertex-layer points, by quantity); VertAdv (%d quantities on the 5-step '
        'QU240 state: %d interface and %d edge-layer points, by quantity); PressureGrad (%d '
        'quantities on the 5-step QU240 state: %d cell-layer, %d edge-layer and %d edge-interface '
        'points, by quantity). '
        'The FP64 baseline, xp::ff, and xp::ff_fast values are compared with a binary128 evaluation '
        'of the same algorithm on the same stored double inputs (arithmetic error, not model error). '
        'Digits are defined as -log10(|x - ref| / |ref|), uniformly capped at %g in all panels; '
        'exact agreement scores the cap. Non-finite outputs score 0 digits; this run had %d '
        'non-finite outputs in total.'
        % (nq, n_eos_q, n_points_eos, n_bvf, len(VM_Q), n_vm_cell, n_vm_edge, n_vm_iface,
           len(TEND_Q), n_tend_cell, n_tend_edge, n_aux_q, n_aux_edge, n_aux_cell, n_aux_vert,
           len(VA_Q), n_va_iface, n_va_edge, len(PG_Q), n_pg_cell, n_pg_edge, n_pg_iface,
           cap, nf_eos + nf_vm + nf_tend + nf_aux + nf_va + nf_pg)
    ) + platform_note
    with open(a.out + '.txt', 'w') as f:
        f.write(caption + '\n')
    print('saved %s.png, %s.pdf, and %s.txt' % (a.out, a.out, a.out))


if __name__ == '__main__':
    main()
