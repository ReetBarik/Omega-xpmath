#!/usr/bin/env python3
"""STAGE 1 (GB300 node, aarch64 venv with netCDF4): per-point precise digits of the Omega EOS kernels.

For each run (double baseline, ff, ff_fast), read the FinalState file (T, S, PressureMid and the kernel outputs
SpecVol, SpecVolDCt, SpecVolDSa, SpecVolDP, BruntVaisalaFreqSq, SpecVolDisplaced), write the stored double inputs
and candidate outputs to raw binaries, run the binary128 reference (eos_digits_ref), and compute the digits.
Results go to one compressed npz under $WORK (not into git) plus a JSON of the checks.

    venv/bin/python studies/eos_digits/stage1_eos_digits.py \
        --runs double=$RUNS/xd_base0 ff=$RUNS/xd_ff0 ff_fast=$RUNS/xd_ff_fast0 \
        --mesh $WORK/meshes/OmegaMesh.nc --ref $WORK/eos_digits/aarch64/eos_digits_ref \
        --old-base $RUNS/base0 --old-ff $RUNS/ff0 --out $WORK/eos_digits/eos_digits.npz
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np
import netCDF4 as nc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eos_digits_common import QUANTITIES, cap_for, digits_vec  # noqa: E402

FILL = 9.969209968386869e+36
# order of the six quantities in ref.bin
REF_ORDER = ('SpecVol', 'SpecVolDCt', 'SpecVolDSa', 'SpecVolDP', 'BruntVaisalaFreqSq', 'SpecVolDisplaced')
BIN = {'T': 'T.bin', 'S': 'S.bin', 'P': 'P.bin'}
CAND = {'SpecVol': 'SV.bin', 'SpecVolDCt': 'DCT.bin', 'SpecVolDSa': 'DSA.bin', 'SpecVolDP': 'DP.bin',
        'SpecVolDisplaced': 'DISP.bin', 'BruntVaisalaFreqSq': 'N2.bin'}


def read_run(d):
    f = nc.Dataset(os.path.join(d, 'final_state.nc'))
    f.set_auto_mask(False)
    out = {k: np.array(v[:]) for k, v in f.variables.items()}
    f.close()
    return out


def bits_equal(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype == np.float64:
        return bool(np.array_equal(a.view(np.uint64), b.view(np.uint64)))
    return bool(np.array_equal(a, b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs=3, required=True, help='double=DIR ff=DIR ff_fast=DIR')
    ap.add_argument('--mesh', required=True)
    ap.add_argument('--ref', required=True, help='eos_digits_ref built for this architecture')
    ap.add_argument('--old-base', default=None, help='existing base0 run (bitwise comparison)')
    ap.add_argument('--old-ff', default=None, help='existing ff0 run (bitwise comparison)')
    ap.add_argument('--kdisp', type=int, default=0)
    ap.add_argument('--scratch', default=None, help='dir for the raw binaries (default: next to --out)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    runs = dict(r.split('=', 1) for r in a.runs)
    scratch = a.scratch or os.path.join(os.path.dirname(a.out), 'scratch')
    os.makedirs(scratch, exist_ok=True)
    checks = {}

    mesh = nc.Dataset(a.mesh)
    maxl = np.array(mesh['MaxLayerCell'][:]).astype(np.int64)   # 1-based last active layer
    has_min = 'MinLayerCell' in mesh.variables
    minl = np.array(mesh['MinLayerCell'][:]).astype(np.int64) if has_min else np.ones_like(maxl)
    mesh.close()
    kmax = (maxl - 1).astype(np.int32)   # Omega subtracts 1 on read (VertCoord.cpp); MinLayerCell defaults to 1 -> 0
    kmin = (minl - 1).astype(np.int32)
    ncell = len(kmax)
    data = {t: read_run(d) for t, d in runs.items()}
    nlay = data['double']['Temperature'].shape[-1]
    layer = np.arange(nlay)[None, :]
    active = (layer >= kmin[:, None]) & (layer <= kmax[:, None])
    checks['MinLayerCell_in_mesh'] = bool(has_min)
    checks['n_cells'] = int(ncell)
    checks['n_layers'] = int(nlay)
    checks['n_active_points'] = int(active.sum())
    checks['n_interior_interfaces'] = int((kmax - kmin).sum())
    checks['n_active_points_if_all_layers'] = int(ncell * nlay)

    # --- the mesh mask must equal the fill pattern of every kernel output of every run
    for t, dd in data.items():
        for q in ('SpecVol', 'SpecVolDCt', 'SpecVolDSa', 'SpecVolDP', 'SpecVolDisplaced'):
            v = dd[q][0]
            isfill = v > 1.0e30
            checks['fill_equals_inactive_%s_%s' % (t, q)] = bool(np.array_equal(isfill, ~active))
        n2 = dd['BruntVaisalaFreqSq'][0]
        act_if = np.zeros(n2.shape, dtype=bool)
        for c in range(ncell):
            act_if[c, kmin[c]:kmax[c] + 2] = True      # interior + the two copied boundary interfaces
        checks['fill_equals_inactive_%s_BruntVaisalaFreqSq' % t] = bool(np.array_equal(n2 > 1.0e30, ~act_if))

    # --- the three runs are 1-step runs ("0 steps" still executes one step, see omega.log): each run's final
    # T, S and PressureMid differ slightly because the arithmetic differs. The reference uses each run's OWN inputs.
    for v in ('Temperature', 'Salinity', 'PressureMid', 'PseudoThickness'):
        for t in ('ff', 'ff_fast'):
            x, y = data['double'][v][0][active], data[t][v][0][active]
            checks['inputs_%s_%s_vs_double_active_n_differ' % (v, t)] = int((x.view(np.uint64) != y.view(np.uint64)).sum())
            checks['inputs_%s_%s_vs_double_active_max_abs_diff' % (v, t)] = float(np.abs(x - y).max())
            checks['inputs_%s_%s_vs_double_active_max_rel_diff' % (v, t)] = float((np.abs(x - y) / np.maximum(np.abs(x), 1e-300)).max())
    checks['SurfacePressure_all_zero'] = bool(all((data[t]['SurfacePressure'] == 0).all() for t in data))

    # --- bitwise identity of the new baseline / ff runs vs the existing base0 / ff0 outputs
    for label, old, new in (('base0', a.old_base, 'double'), ('ff0', a.old_ff, 'ff')):
        if not old:
            continue
        od = read_run(old)
        shared = sorted(set(od) & set(data[new]) - {'time'})
        res = {v: bits_equal(od[v], data[new][v]) for v in shared}
        checks['bitwise_new_vs_existing_%s' % label] = res
        checks['bitwise_new_vs_existing_%s_all' % label] = bool(all(res.values()))
        checks['bitwise_new_vs_existing_%s_only_in_new' % label] = sorted(set(data[new]) - set(od))
        checks['bitwise_new_vs_existing_%s_only_in_old' % label] = sorted(set(od) - set(data[new]))

    T = data['double']['Temperature'][0]
    S = data['double']['Salinity'][0]
    P = data['double']['PressureMid'][0]
    out = {'mask': active, 'kmin': kmin, 'kmax': kmax}
    meta = {'kdisp': a.kdisp, 'ncell': ncell, 'nlay': nlay}
    ref_dtype = np.float64

    for t, dd in data.items():
        rd = os.path.join(scratch, t)
        os.makedirs(rd, exist_ok=True)
        T, S, P = dd['Temperature'][0], dd['Salinity'][0], dd['PressureMid'][0]
        for k, arr in (('T', T), ('S', S), ('P', P)):
            np.ascontiguousarray(arr, dtype='<f8').tofile(os.path.join(rd, BIN[k]))
        for q, fn in CAND.items():
            np.ascontiguousarray(dd[q][0], dtype='<f8').tofile(os.path.join(rd, fn))
        # SpecVolDisplaced: the last writer in the step is KPPMix (computeRefPressure: RefPressure(ICell,K) =
        # SurfacePressure(ICell)), KDisp = 0
        pdisp = np.broadcast_to(dd['SurfacePressure'][0][:, None], (ncell, nlay))
        np.ascontiguousarray(pdisp, dtype='<f8').tofile(os.path.join(rd, 'PDISP.bin'))
        kmin.astype('<i4').tofile(os.path.join(rd, 'KMIN.bin'))
        kmax.astype('<i4').tofile(os.path.join(rd, 'KMAX.bin'))
        r = subprocess.run([a.ref, rd, str(ncell), str(nlay), str(a.kdisp)])
        if r.returncode != 0:
            sys.exit('reference program failed for %s' % t)
        raw = np.fromfile(os.path.join(rd, 'ref.bin'), dtype='<f8')
        off = 0
        cap = cap_for(t)
        for q in REF_ORDER:
            n1 = nlay + 1 if q == 'BruntVaisalaFreqSq' else nlay
            n = ncell * n1
            hi, ae, re_, lo = (raw[off + i * n: off + (i + 1) * n].reshape(ncell, n1) for i in range(4))
            off += 4 * n
            cand = dd[q][0]
            # points scored: active (cell, layer); N2: interior interfaces KMin+1..KMax only
            if q == 'BruntVaisalaFreqSq':
                sel = np.zeros((ncell, n1), dtype=bool)
                for c in range(ncell):
                    sel[c, kmin[c] + 1:kmax[c] + 1] = True
            else:
                sel = active
            cell, lay = np.nonzero(sel)
            c_ = cand[sel]
            fin = np.isfinite(c_)
            dig = digits_vec(hi[sel], ae[sel], re_[sel], fin, cap)
            key = '%s/%s/' % (t, q)
            out[key + 'digits'] = dig
            out[key + 'cand'] = c_
            out[key + 'ref_hi'] = hi[sel]
            out[key + 'ref_lo'] = lo[sel]
            out[key + 'abs_err'] = ae[sel]
            out[key + 'rel_err'] = re_[sel]
            out[key + 'cell'] = cell.astype(np.int32)
            out[key + 'layer'] = lay.astype(np.int16)
            meta[key + 'n_nonfinite'] = int((~fin).sum())
            meta[key + 'n_scored'] = int(sel.sum())
            meta[key + 'cap'] = cap
            if q == 'BruntVaisalaFreqSq':
                # the two boundary interfaces hold copies of the neighbouring interior value; check, don't score
                top = np.array([cand[c, kmin[c]] == cand[c, kmin[c] + 1] for c in range(ncell) if kmax[c] > kmin[c]])
                bot = np.array([cand[c, kmax[c] + 1] == cand[c, kmax[c]] for c in range(ncell) if kmax[c] > kmin[c]])
                checks['n2_boundary_copies_equal_neighbour_%s' % t] = bool(top.all() and bot.all())
        # full fields of this run, for the diagnosis of the lowest-digit points (stage 2 report)
        for q in ('Temperature', 'Salinity', 'PressureMid', 'SpecVol', 'SpecVolDCt', 'SpecVolDSa', 'BruntVaisalaFreqSq'):
            out['%s/field/%s' % (t, q)] = dd[q][0]
        print('%s: done' % t, flush=True)

    # evidence for which pressure SpecVolDisplaced saw (double run): constant 1e5 Pa (AuxiliaryState call,
    # MixedLayerAux.ReferencePressure) vs SurfacePressure (KPPMix call, the later one in the step)
    for tag, val in (('1e5', 1.0e5),):
        ed = os.path.join(scratch, 'double_pdisp_%s' % tag)
        os.makedirs(ed, exist_ok=True)
        for fn in os.listdir(os.path.join(scratch, 'double')):
            if fn in ('ref.bin', 'PDISP.bin'):
                continue
            dst = os.path.join(ed, fn)
            if os.path.lexists(dst):
                os.remove(dst)
            os.symlink(os.path.join(scratch, 'double', fn), dst)
        np.full((ncell, nlay), val, dtype='<f8').tofile(os.path.join(ed, 'PDISP.bin'))
        if subprocess.run([a.ref, ed, str(ncell), str(nlay), str(a.kdisp)]).returncode != 0:
            sys.exit('reference failed (evidence run)')
        raw = np.fromfile(os.path.join(ed, 'ref.bin'), dtype='<f8')
        n = ncell * nlay
        off = 4 * 4 * n + 4 * ncell * (nlay + 1)
        hi, ae, re_ = (raw[off + i * n: off + (i + 1) * n].reshape(ncell, nlay) for i in range(3))
        dg = digits_vec(hi[active], ae[active], re_[active], np.ones(int(active.sum()), bool), cap_for('double'))
        checks['median_digits_double_SpecVolDisplaced_if_pressure_%s' % tag] = float(np.median(dg))
    checks['median_digits_double_SpecVolDisplaced_with_SurfacePressure'] = float(np.median(out['double/SpecVolDisplaced/digits']))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez_compressed(a.out, **out)
    meta['checks'] = checks
    with open(os.path.splitext(a.out)[0] + '_meta.json', 'w') as h:
        json.dump(meta, h, indent=1, sort_keys=True)
    print(json.dumps(checks, indent=1, sort_keys=True))
    print('wrote', a.out)


if __name__ == '__main__':
    main()
