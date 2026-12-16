#!/usr/bin/env python3
"""Binary128 precision study for Omega's PressureGrad kernels on the saved 5-step QU240 state.

Reads baseline QU240 5-step final_state.nc + OmegaMesh.nc, constructs the exact HorzMesh /
VertCoord masks, PressureInterface, PressureMid, GeomZInterface, and stored-double EOS inputs
matching Omega, invokes pgrad_digits_ref (binary128 long double vs double, xp::ff, xp::ff_fast),
and writes pgrad_digits.npz (to --npz-path outside git) and pgrad_digits_meta.json (to --out-dir).
"""
import argparse
import json
import os
import subprocess
import sys

import netCDF4 as nc
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pgrad_digits_common import (  # noqa: E402
    KERNEL_OF,
    LOC_OF,
    QUANTITIES,
    TYPES,
    UNIFORM_CAP,
    digits_vec,
)

GRAVITY = 9.80665
RHO_SW = 1026.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--state', required=True, help='5-step QU240 final_state.nc')
    ap.add_argument('--mesh', required=True, help='OmegaMesh.nc')
    ap.add_argument('--ref', required=True, help='pgrad_digits_ref binary')
    ap.add_argument('--scratch', required=True, help='scratch dir for raw binaries')
    ap.add_argument('--out-dir', required=True, help='output dir for meta JSON (results/GB300/pgrad_digits)')
    ap.add_argument('--npz-path', required=True, help='output path for pgrad_digits.npz (outside git)')
    a = ap.parse_args()

    os.makedirs(a.scratch, exist_ok=True)
    os.makedirs(a.out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.npz_path)), exist_ok=True)

    mesh = nc.Dataset(a.mesh)
    mesh.set_auto_mask(False)
    ncell = int(len(mesh.dimensions['NCells']))
    nedge = int(len(mesh.dimensions['NEdges']))

    cells_on_edge = np.array(mesh['CellsOnEdge'][:], dtype=np.int32) - 1
    dc_edge = np.array(mesh['DcEdge'][:], dtype=np.float64)
    bottom_depth = np.array(mesh['BottomGeomDepth'][:], dtype=np.float64)
    if 'SurfacePressure' in mesh.variables:
        sfc_press = np.array(mesh['SurfacePressure'][-1], dtype=np.float64)
    else:
        sfc_press = np.zeros(ncell, dtype=np.float64)
    maxl_cell = np.array(mesh['MaxLayerCell'][:], dtype=np.int32)
    has_min = 'MinLayerCell' in mesh.variables
    minl_cell = np.array(mesh['MinLayerCell'][:], dtype=np.int32) if has_min else np.ones_like(maxl_cell)
    mesh.close()

    st = nc.Dataset(a.state)
    st.set_auto_mask(False)
    nlay = int(st['Temperature'].shape[-1])
    pthick_raw = np.array(st['PseudoThickness'][-1], dtype=np.float64)
    temp_raw = np.array(st['Temperature'][-1], dtype=np.float64)
    salt_raw = np.array(st['Salinity'][-1], dtype=np.float64)
    sv_raw = np.array(st['SpecVol'][-1], dtype=np.float64)
    sv_dct_raw = np.array(st['SpecVolDCt'][-1], dtype=np.float64)
    sv_dsa_raw = np.array(st['SpecVolDSa'][-1], dtype=np.float64)
    sv_dp_raw = np.array(st['SpecVolDP'][-1], dtype=np.float64)
    st.close()

    coe = np.where((cells_on_edge < 0) | (cells_on_edge >= ncell), ncell, cells_on_edge).astype(np.int32)

    min_layer_cell = np.full(ncell + 1, nlay + 1, dtype=np.int32)
    max_layer_cell = np.full(ncell + 1, -1, dtype=np.int32)
    min_layer_cell[:ncell] = minl_cell - 1
    max_layer_cell[:ncell] = maxl_cell - 1

    min_layer_edge_bot = np.full(nedge + 1, nlay + 1, dtype=np.int32)
    max_layer_edge_top = np.full(nedge + 1, -1, dtype=np.int32)
    for e in range(nedge):
        c0, c1 = int(coe[e, 0]), int(coe[e, 1])
        l1_bot = 0 if max_layer_cell[c0] == -1 else min_layer_cell[c0]
        l2_bot = 0 if max_layer_cell[c1] == -1 else min_layer_cell[c1]
        min_layer_edge_bot[e] = max(l1_bot, l2_bot)
        max_layer_edge_top[e] = min(max_layer_cell[c0], max_layer_cell[c1])

    # Masks matching Omega's VertCoord
    kk = np.arange(nlay)[None, :]
    cell_mask = (kk >= min_layer_cell[:ncell, None]) & (kk <= max_layer_cell[:ncell, None])
    edge_mask_bool = (kk >= min_layer_edge_bot[:nedge, None]) & (kk <= max_layer_edge_top[:nedge, None])
    edge_mask = edge_mask_bool.astype(np.float64)

    kki = np.arange(nlay + 1)[None, :]
    # Active edge interfaces [MinLayerEdgeBot, MaxLayerEdgeTop + 1] where edge has >= 1 active layer
    edge_active = (max_layer_edge_top[:nedge] >= min_layer_edge_bot[:nedge])[:, None]
    edge_iface_mask = edge_active & (kki >= min_layer_edge_bot[:nedge, None]) & (kki <= (max_layer_edge_top[:nedge, None] + 1))

    # Sanitize below-bottom fill values to 0.0
    pthick = np.where(cell_mask, pthick_raw, 0.0)
    temp = np.where(cell_mask, temp_raw, 0.0)
    salt = np.where(cell_mask, salt_raw, 0.0)
    sv = np.where(cell_mask, sv_raw, 0.0)
    sv_dct = np.where(cell_mask, sv_dct_raw, 0.0)
    sv_dsa = np.where(cell_mask, sv_dsa_raw, 0.0)
    sv_dp = np.where(cell_mask, sv_dp_raw, 0.0)

    # Reconstruct PressureInterface, PressureMid, and GeomZInterface matching VertCoord.cpp
    press_iface = np.zeros((ncell, nlay + 1), dtype=np.float64)
    press_mid = np.zeros((ncell, nlay), dtype=np.float64)
    geomz_iface = np.zeros((ncell, nlay + 1), dtype=np.float64)

    for c in range(ncell):
        kmin = int(min_layer_cell[c])
        kmax = int(max_layer_cell[c])
        if kmax < kmin:
            continue
        p0 = float(sfc_press[c])
        press_iface[c, kmin] = p0
        acc = 0.0
        for k in range(kmin, kmax + 1):
            inc = GRAVITY * RHO_SW * pthick[c, k]
            acc += inc
            press_iface[c, k + 1] = p0 + acc
            press_mid[c, k] = p0 + acc - 0.5 * inc

        zbot = -float(bottom_depth[c])
        geomz_iface[c, kmax + 1] = zbot
        zacc = 0.0
        for k in range(kmax, kmin - 1, -1):
            dz = RHO_SW * sv[c, k] * pthick[c, k]
            zacc += dz
            geomz_iface[c, k] = zbot + zacc

    def dump(name, arr):
        np.ascontiguousarray(arr).tofile(os.path.join(a.scratch, name))

    dump('CellsOnEdge.bin', coe.astype(np.int32))
    dump('MinLayerCell.bin', min_layer_cell.astype(np.int32))
    dump('MaxLayerCell.bin', max_layer_cell.astype(np.int32))
    dump('MinLayerEdgeBot.bin', min_layer_edge_bot.astype(np.int32))
    dump('MaxLayerEdgeTop.bin', max_layer_edge_top.astype(np.int32))
    dump('DcEdge.bin', dc_edge.astype(np.float64))
    dump('EdgeMask.bin', edge_mask.astype(np.float64))
    dump('PressureMid.bin', press_mid.astype(np.float64))
    dump('PressureInterface.bin', press_iface.astype(np.float64))
    dump('GeomZInterface.bin', geomz_iface.astype(np.float64))
    dump('Temperature.bin', temp.astype(np.float64))
    dump('Salinity.bin', salt.astype(np.float64))
    dump('SpecVol.bin', sv.astype(np.float64))
    dump('SpecVolDCt.bin', sv_dct.astype(np.float64))
    dump('SpecVolDSa.bin', sv_dsa.astype(np.float64))
    dump('SpecVolDP.bin', sv_dp.astype(np.float64))

    subprocess.run(
        [a.ref, a.scratch, str(ncell), str(nedge), str(nlay)],
        check=True,
    )

    masks = {
        'cell_layer': cell_mask,
        'edge_layer': edge_mask_bool,
        'edge_interface': edge_iface_mask,
    }
    shapes = {
        'cell_layer': (ncell, nlay),
        'edge_layer': (nedge, nlay),
        'edge_interface': (nedge, nlay + 1),
    }

    npz_dict = {}
    meta = {'uniform_cap': UNIFORM_CAP, 'quantities': {}}
    rows = []
    for q in QUANTITIES:
        loc = LOC_OF[q]
        m = masks[loc]
        shp = shapes[loc]
        ref_hi = np.fromfile(os.path.join(a.scratch, f'ref_hi_{q}.bin'), dtype=np.float64).reshape(shp)[m]
        npz_dict[f'{q}_ref'] = ref_hi
        qmeta = {'kernel': KERNEL_OF[q], 'loc': loc, 'n_valid': int(m.sum()), 'types': {}}
        meds = {}
        nonfin_tot = 0
        for t in TYPES:
            ae = np.fromfile(os.path.join(a.scratch, f'abs_{q}_{t}.bin'), dtype=np.float64).reshape(shp)[m]
            re = np.fromfile(os.path.join(a.scratch, f'rel_{q}_{t}.bin'), dtype=np.float64).reshape(shp)[m]
            fin = np.fromfile(os.path.join(a.scratch, f'fin_{q}_{t}.bin'), dtype=np.uint8).reshape(shp)[m].astype(bool)
            d = digits_vec(ref_hi, ae, re, fin)
            npz_dict[f'{q}_{t}_digits'] = d.astype(np.float32)
            nf = int((~fin).sum())
            nonfin_tot += nf
            med = float(np.median(d))
            p05 = float(np.percentile(d, 5))
            p01 = float(np.percentile(d, 1))
            mn = float(np.min(d))
            qmeta['types'][t] = {'median': med, 'p05': p05, 'p01': p01, 'min': mn, 'nonfinite': nf}
            meds[t] = med
        meta['quantities'][q] = qmeta
        rows.append((q, meds['double'], meds['ff'], meds['ff_fast'], nonfin_tot))

    np.savez_compressed(a.npz_path, **npz_dict)
    meta_path = os.path.join(a.out_dir, 'pgrad_digits_meta.json')
    with open(meta_path, 'w') as fp:
        json.dump(meta, fp, indent=2)

    sz_mb = os.path.getsize(a.npz_path) / (1024 * 1024)
    print(f'Saved {os.path.basename(a.npz_path)} ({sz_mb:.1f} MB, kept outside git at {os.path.dirname(a.npz_path)}/) and {meta_path}')
    print(f'{"Quantity":28s} | {"FP64 med":>8s} | {"ff med":>8s} | {"ff_fast med":>11s} | {"nonfin":>6s}')
    for q, md, mf, mff, nf in rows:
        print(f'{q:28s} | {md:8.2f} | {mf:8.2f} | {mff:11.2f} | {nf:6d}')


if __name__ == '__main__':
    main()
