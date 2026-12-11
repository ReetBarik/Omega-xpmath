#!/usr/bin/env python3
"""STAGE 1 (GB300 aarch64 node): per-point precise digits of Omega's 4 VertMix kernels.

Reads a dumped baseline QU240 FinalState NetCDF file + OmegaMesh.nc, builds the exact
mesh/layer arrays matching Omega's HorzMesh/VertCoord, writes raw binary inputs, invokes
vertmix_digits_ref (which runs double, xp::ff, xp::ff_fast, and IEEE binary128 long double
via VertMixXpmath.h on the exact same stored double inputs), and saves one compressed npz
plus meta JSON under $WORK/vertmix_digits/.
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np
import netCDF4 as nc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vertmix_digits_common import (  # noqa: E402
    LOC_OF,
    QUANTITIES,
    TYPES,
    UNIFORM_CAP,
    digits_vec,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--state', required=True, help='Baseline QU240 final_state.nc with VertMix/KPPMix/GeomZMid/Aux')
    ap.add_argument('--mesh', required=True, help='OmegaMesh.nc')
    ap.add_argument('--ref', required=True, help='vertmix_digits_ref binary (aarch64 binary128)')
    ap.add_argument('--scratch', default=None)
    ap.add_argument('--out', required=True, help='Output npz path under $WORK/vertmix_digits/')
    a = ap.parse_args()

    scratch = a.scratch or os.path.join(os.path.dirname(a.out), 'scratch')
    os.makedirs(scratch, exist_ok=True)
    checks = {}

    mesh = nc.Dataset(a.mesh)
    mesh.set_auto_mask(False)
    ncell = int(len(mesh.dimensions['NCells']))
    nedge = int(len(mesh.dimensions['NEdges']))
    max_edges = int(len(mesh.dimensions['MaxEdges']))
    max_edges2 = int(len(mesh.dimensions['MaxEdges2']))

    n_edges_on_cell = np.array(mesh['nEdgesOnCell'][:], dtype=np.int32)
    edges_on_cell = np.array(mesh['EdgesOnCell'][:], dtype=np.int32) - 1
    cells_on_cell = np.array(mesh['CellsOnCell'][:], dtype=np.int32) - 1
    cells_on_edge = np.array(mesh['CellsOnEdge'][:], dtype=np.int32) - 1
    n_edges_on_edge = np.array(mesh['nEdgesOnEdge'][:], dtype=np.int32)
    edges_on_edge = np.array(mesh['EdgesOnEdge'][:], dtype=np.int32) - 1
    weights_on_edge = np.array(mesh['WeightsOnEdge'][:], dtype=np.float64)
    area_cell = np.array(mesh['AreaCell'][:], dtype=np.float64)
    dc_edge = np.array(mesh['DcEdge'][:], dtype=np.float64)
    dv_edge = np.array(mesh['DvEdge'][:], dtype=np.float64)

    maxl_cell = np.array(mesh['MaxLayerCell'][:], dtype=np.int32)
    has_min = 'MinLayerCell' in mesh.variables
    minl_cell = np.array(mesh['MinLayerCell'][:], dtype=np.int32) if has_min else np.ones_like(maxl_cell)
    mesh.close()

    # Clamp invalid 0-based indices (-1) safely for unused trailing stencil entries
    edges_on_cell_safe = np.where(edges_on_cell < 0, 0, edges_on_cell)
    cells_on_cell_safe = np.where(cells_on_cell < 0, 0, cells_on_cell)
    edges_on_edge_safe = np.where(edges_on_edge < 0, 0, edges_on_edge)

    kmin_cell = (minl_cell - 1).astype(np.int32)
    kmax_cell = (maxl_cell - 1).astype(np.int32)

    # EdgeSignOnCell matching HorzMesh::computeEdgeSign()
    edge_sign_on_cell = np.zeros((ncell, max_edges), dtype=np.float64)
    for c in range(ncell):
        for j in range(n_edges_on_cell[c]):
            e = edges_on_cell[c, j]
            edge_sign_on_cell[c, j] = -1.0 if (cells_on_edge[e, 0] == c) else 1.0

    # MinLayerEdgeBot / MaxLayerEdgeTop matching VertCoord::setMinMaxLayerEdge()
    st = nc.Dataset(a.state)
    st.set_auto_mask(False)
    nlay = int(st['Temperature'].shape[-1])
    nlp = nlay + 1

    kmin_edge = np.full(nedge, nlp, dtype=np.int32)
    kmax_edge = np.full(nedge, -1, dtype=np.int32)
    for e in range(nedge):
        c0, c1 = int(cells_on_edge[e, 0]), int(cells_on_edge[e, 1])
        if c0 < 0 or c1 < 0 or c0 >= ncell or c1 >= ncell:
            continue
        l1 = 0 if kmax_cell[c0] == -1 else kmin_cell[c0]
        l2 = 0 if kmax_cell[c1] == -1 else kmin_cell[c1]
        kmin_edge[e] = max(l1, l2)
        kmax_edge[e] = min(kmax_cell[c0], kmax_cell[c1])

    cells_on_edge_safe = np.where(cells_on_edge < 0, 0, cells_on_edge)

    # Read stored double state from final_state.nc (last time index -1)
    def rd_var(name):
        arr = np.array(st[name][:])
        if arr.ndim == 3 or (arr.ndim == 2 and arr.shape[0] == 1):
            arr = arr[-1]
        return arr

    norm_vel = rd_var('NormalVelocity').astype(np.float64)
    pthick = rd_var('PseudoThickness').astype(np.float64)
    temp = rd_var('Temperature').astype(np.float64)
    sal = rd_var('Salinity').astype(np.float64)
    spec_vol = rd_var('SpecVol').astype(np.float64)
    bvf = rd_var('BruntVaisalaFreqSq').astype(np.float64)
    zmid = rd_var('GeomZMid').astype(np.float64)
    ke_omega = rd_var('KineticEnergyCell').astype(np.float64)
    div_omega = rd_var('VelocityDivCell').astype(np.float64)
    vdiff_omega = rd_var('VertDiff').astype(np.float64)
    vvisc_omega = rd_var('VertVisc').astype(np.float64)
    ri_omega = rd_var('GradRichNum').astype(np.float64)
    rism_omega = rd_var('GradRichNumSmoothed').astype(np.float64)
    osbl_idx = rd_var('OSBLDepthIndex').astype(np.int32) if 'OSBLDepthIndex' in st.variables else np.full(ncell, -1, dtype=np.int32)
    st.close()

    # Active masks
    lay = np.arange(nlay)[None, :]
    active_cell = (lay >= kmin_cell[:, None]) & (lay <= kmax_cell[:, None])
    active_edge = (lay >= kmin_edge[:, None]) & (lay <= kmax_edge[:, None])
    active_iface = np.zeros((ncell, nlp), dtype=bool)
    for c in range(ncell):
        if kmax_cell[c] >= kmin_cell[c] + 1:
            active_iface[c, kmin_cell[c] + 1:kmax_cell[c] + 1] = True

    # Verify fill patterns match our masks:
    # - SpecVol fill pattern equals ~active_cell
    # - Every active_edge point is non-fill (Omega masks NormalVelocity fill on MaxLayerEdgeBot,
    #   setting [MaxLayerEdgeTop+1..MaxLayerEdgeBot] to 0.0; VertMix operates on [MinLayerEdgeBot..MaxLayerEdgeTop])
    checks['n_cells'] = ncell
    checks['n_edges'] = nedge
    checks['n_layers'] = nlay
    checks['n_active_cell_layers'] = int(active_cell.sum())
    checks['n_active_edge_layers'] = int(active_edge.sum())
    checks['n_interior_interfaces'] = int(active_iface.sum())
    checks['fill_match_SpecVol'] = bool(np.array_equal(spec_vol > 1e30, ~active_cell))
    checks['no_fill_in_active_NormalVelocity'] = bool(not ((norm_vel > 1e30) & active_edge).any())

    # Replace fill values in inactive slots with 0.0 so they cannot contaminate any unused load
    norm_vel_c = np.where(active_edge, norm_vel, 0.0)
    pthick_c = np.where(active_cell, pthick, 0.0)
    temp_c = np.where(active_cell, temp, 0.0)
    sal_c = np.where(active_cell, sal, 0.0)
    spec_vol_c = np.where(active_cell, spec_vol, 0.0)
    zmid_c = np.where(active_cell, zmid, 0.0)
    ke_c = np.where(active_cell, ke_omega, 0.0)

    act_bvf = np.zeros((ncell, nlp), dtype=bool)
    for c in range(ncell):
        act_bvf[c, kmin_cell[c]:kmax_cell[c] + 2] = True
    bvf_c = np.where(act_bvf, bvf, 0.0)

    # Compute baseline TangentialVelocity on stored double NormalVelocity (for GradRichNum input)
    base_tanvel = np.zeros((nedge, nlay), dtype=np.float64)
    for e in range(nedge):
        if kmax_edge[e] < kmin_edge[e]:
            continue
        k0, k1 = kmin_edge[e], kmax_edge[e] + 1
        acc = np.zeros(k1 - k0, dtype=np.float64)
        for j in range(n_edges_on_edge[e]):
            je = edges_on_edge[e, j]
            acc += weights_on_edge[e, j] * norm_vel_c[je, k0:k1]
        base_tanvel[e, k0:k1] = acc

    # KPP VertDiff / VertVisc: in QU240 standalone (SfcStress/SfcTracer forcing disabled),
    # SurfaceFrictionVelocity == 0 and SurfaceBuoyancyFlux == 0, so KPP SimpleShapes profiles are 0.
    ri_sm_c = np.where(act_bvf, rism_omega, 100.0)
    ri_c = np.where(act_bvf, ri_omega, 100.0)
    vdiff_c = np.where(active_iface, vdiff_omega, 0.0)
    vvisc_c = np.where(active_iface, vvisc_omega, 0.0)

    m_le0 = active_iface & (ri_sm_c <= 0.0)
    m_mid = active_iface & (ri_sm_c > 0.0) & (ri_sm_c < 0.7)
    n_conv = 0
    for c in range(ncell):
        if kmax_cell[c] >= kmin_cell[c] + 1:
            for k in range(kmin_cell[c] + 1, kmax_cell[c] + 1):
                if (k > osbl_idx[c] + 1) and (bvf_c[c, k] < 0.0):
                    n_conv += 1

    kpp_vdiff = np.zeros((ncell, nlp), dtype=np.float64)
    kpp_vvisc = np.zeros((ncell, nlp), dtype=np.float64)

    checks['n_shear_active_le0'] = int(m_le0.sum())
    checks['n_shear_active_mid'] = int(m_mid.sum())
    checks['n_conv_active'] = int(n_conv)
    checks['max_abs_NormalVelocity'] = float(np.abs(norm_vel_c[active_edge]).max())

    # Write all binary inputs for vertmix_digits_ref
    def wbin(name, arr, dtype):
        np.ascontiguousarray(arr, dtype=dtype).tofile(os.path.join(scratch, name))

    wbin('NEdgesOnCell.bin', n_edges_on_cell, '<i4')
    wbin('EdgesOnCell.bin', edges_on_cell_safe, '<i4')
    wbin('CellsOnCell.bin', cells_on_cell_safe, '<i4')
    wbin('CellsOnEdge.bin', cells_on_edge_safe, '<i4')
    wbin('NEdgesOnEdge.bin', n_edges_on_edge, '<i4')
    wbin('EdgesOnEdge.bin', edges_on_edge_safe, '<i4')
    wbin('KMinCell.bin', kmin_cell, '<i4')
    wbin('KMaxCell.bin', kmax_cell, '<i4')
    wbin('KMinEdge.bin', kmin_edge, '<i4')
    wbin('KMaxEdge.bin', kmax_edge, '<i4')
    wbin('OSBLDepthIndex.bin', osbl_idx, '<i4')
    wbin('WeightsOnEdge.bin', weights_on_edge, '<f8')
    wbin('AreaCell.bin', area_cell, '<f8')
    wbin('DcEdge.bin', dc_edge, '<f8')
    wbin('DvEdge.bin', dv_edge, '<f8')
    wbin('EdgeSignOnCell.bin', edge_sign_on_cell, '<f8')
    wbin('NormalVelocity.bin', norm_vel_c, '<f8')
    wbin('PseudoThickness.bin', pthick_c, '<f8')
    wbin('Temperature.bin', temp_c, '<f8')
    wbin('Salinity.bin', sal_c, '<f8')
    wbin('SpecVol.bin', spec_vol_c, '<f8')
    wbin('BruntVaisalaFreqSq.bin', bvf_c, '<f8')
    wbin('GeomZMid.bin', zmid_c, '<f8')
    wbin('KPPVertDiff.bin', kpp_vdiff, '<f8')
    wbin('KPPVertVisc.bin', kpp_vvisc, '<f8')
    wbin('BaseTanVel.bin', base_tanvel, '<f8')
    wbin('BaseKE.bin', ke_c, '<f8')
    wbin('BaseGradRichNum.bin', ri_c, '<f8')
    wbin('BaseGradRichNumSmoothed.bin', ri_sm_c, '<f8')
    wbin('BaseVertVisc.bin', vvisc_c, '<f8')
    wbin('BaseVertDiff.bin', vdiff_c, '<f8')

    cmd = [a.ref, scratch, str(ncell), str(nedge), str(nlay), str(max_edges), str(max_edges2)]
    print('Running:', ' '.join(cmd), flush=True)
    r = subprocess.run(cmd)
    if r.returncode != 0:
        sys.exit('vertmix_digits_ref failed with code %d' % r.returncode)

    shapes = {
        'edge_layer': (nedge, nlay),
        'cell_layer': (ncell, nlay),
        'cell_iface': (ncell, nlp),
    }
    masks = {
        'edge_layer': active_edge,
        'cell_layer': active_cell,
        'cell_iface': active_iface,
    }

    out = {
        'mask_cell': active_cell,
        'mask_edge': active_edge,
        'mask_iface': active_iface,
        'kmin_cell': kmin_cell,
        'kmax_cell': kmax_cell,
        'kmin_edge': kmin_edge,
        'kmax_edge': kmax_edge,
    }
    meta = {
        'ncell': ncell,
        'nedge': nedge,
        'nlay': nlay,
        'cap': UNIFORM_CAP,
        'state_file': a.state,
        'mesh_file': a.mesh,
    }

    for t in TYPES:
        raw = np.fromfile(os.path.join(scratch, 'eval_%s.bin' % t), dtype='<f8')
        off = 0
        for q in QUANTITIES:
            loc = LOC_OF[q]
            shp = shapes[loc]
            n = shp[0] * shp[1]
            hi, ae, re_, lo, cv = (raw[off + i * n: off + (i + 1) * n].reshape(shp) for i in range(5))
            off += 5 * n
            sel = masks[loc]
            idx0, idx1 = np.nonzero(sel)
            c_ = cv[sel]
            fin = np.isfinite(c_)
            dig = digits_vec(hi[sel], ae[sel], re_[sel], fin, cap=UNIFORM_CAP)
            key = '%s/%s/' % (t, q)
            out[key + 'digits'] = dig
            out[key + 'cand'] = c_
            out[key + 'ref_hi'] = hi[sel]
            out[key + 'ref_lo'] = lo[sel]
            out[key + 'abs_err'] = ae[sel]
            out[key + 'rel_err'] = re_[sel]
            out[key + 'elem'] = idx0.astype(np.int32)
            out[key + 'layer'] = idx1.astype(np.int16)
            meta[key + 'n_nonfinite'] = int((~fin).sum())
            meta[key + 'n_scored'] = int(sel.sum())
            meta[key + 'cap'] = UNIFORM_CAP

            # Sanity cross-check of standalone double vs Omega GPU final_state for KineticEnergyCell,
            # VelocityDivCell, GradRichNumSmoothed, VertDiff, VertVisc
            if t == 'double':
                omega_map = {
                    'GradRichNumSmoothed': rism_omega,
                    'VertDiff': vdiff_omega,
                    'VertVisc': vvisc_omega,
                }
                if q in omega_map:
                    ow = omega_map[q][sel]
                    diff = np.abs(c_ - ow)
                    denom = np.maximum(np.abs(ow), 1e-300)
                    checks['crosscheck_double_vs_omega_%s_max_abs' % q] = float(diff.max())
                    checks['crosscheck_double_vs_omega_%s_max_rel' % q] = float((diff / denom).max())
        assert off == len(raw), 'size mismatch reading eval_%s.bin: %d vs %d' % (t, off, len(raw))
        print('%s: done' % t, flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez_compressed(a.out, **out)
    meta['checks'] = checks
    meta_path = os.path.splitext(a.out)[0] + '_meta.json'
    with open(meta_path, 'w') as h:
        json.dump(meta, h, indent=1, sort_keys=True)
    print(json.dumps(checks, indent=1, sort_keys=True))
    print('wrote', a.out)


if __name__ == '__main__':
    main()
