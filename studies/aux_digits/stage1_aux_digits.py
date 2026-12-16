#!/usr/bin/env python3
"""Binary128 precision study for Omega's AuxiliaryState kernels on the saved 5-step QU240 state.

Reads baseline QU240 5-step final_state.nc + OmegaMesh.nc, constructs the exact HorzMesh /
VertCoord masks and stored-double inputs matching Omega, invokes aux_digits_ref (binary128
long double vs double, xp::ff, xp::ff_fast), and writes aux_digits.npz (to --npz-path outside git)
and aux_digits_meta.json (to --out-dir).
"""
import argparse
import json
import os
import subprocess
import sys

import netCDF4 as nc
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aux_digits_common import (  # noqa: E402
    KERNEL_OF,
    LOC_OF,
    QUANTITIES,
    TYPES,
    UNIFORM_CAP,
    digits_vec,
)

RHO_SW = 1026.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--state', required=True, help='5-step QU240 final_state.nc')
    ap.add_argument('--mesh', required=True, help='OmegaMesh.nc')
    ap.add_argument('--ref', required=True, help='aux_digits_ref binary')
    ap.add_argument('--scratch', required=True, help='scratch dir for raw binaries')
    ap.add_argument('--out-dir', required=True, help='output dir for meta JSON (results/GB300/aux_digits)')
    ap.add_argument('--npz-path', required=True, help='output path for aux_digits.npz (outside git)')
    a = ap.parse_args()

    os.makedirs(a.scratch, exist_ok=True)
    os.makedirs(a.out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.npz_path)), exist_ok=True)

    mesh = nc.Dataset(a.mesh)
    mesh.set_auto_mask(False)
    ncell = int(len(mesh.dimensions['NCells']))
    nedge = int(len(mesh.dimensions['NEdges']))
    nvert = int(len(mesh.dimensions['NVertices']))
    max_edges = int(len(mesh.dimensions['MaxEdges']))
    vdeg = int(len(mesh.dimensions['VertexDegree']))

    n_edges_on_cell = np.array(mesh['nEdgesOnCell'][:], dtype=np.int32)
    edges_on_cell = np.array(mesh['EdgesOnCell'][:], dtype=np.int32) - 1
    cells_on_edge = np.array(mesh['CellsOnEdge'][:], dtype=np.int32) - 1
    verts_on_edge = np.array(mesh['VerticesOnEdge'][:], dtype=np.int32) - 1
    cells_on_vert = np.array(mesh['CellsOnVertex'][:], dtype=np.int32) - 1
    edges_on_vert = np.array(mesh['EdgesOnVertex'][:], dtype=np.int32) - 1

    area_cell = np.array(mesh['AreaCell'][:], dtype=np.float64)
    area_tri = np.array(mesh['AreaTriangle'][:], dtype=np.float64)
    dc_edge_raw = np.array(mesh['DcEdge'][:], dtype=np.float64)
    dv_edge_raw = np.array(mesh['DvEdge'][:], dtype=np.float64)
    kite_areas = np.array(mesh['KiteAreasOnVertex'][:], dtype=np.float64)
    f_vert = np.array(mesh['FVertex'][:], dtype=np.float64)
    bot_geom_depth = np.array(mesh['BottomGeomDepth'][:], dtype=np.float64)
    maxl_cell = np.array(mesh['MaxLayerCell'][:], dtype=np.int32)
    has_min = 'MinLayerCell' in mesh.variables
    minl_cell = np.array(mesh['MinLayerCell'][:], dtype=np.int32) if has_min else np.ones_like(maxl_cell)
    mesh.close()

    st = nc.Dataset(a.state)
    st.set_auto_mask(False)
    nlay = int(st['Temperature'].shape[-1])
    norm_vel_raw = np.array(st['NormalVelocity'][-1], dtype=np.float64)
    pthick_raw = np.array(st['PseudoThickness'][-1], dtype=np.float64)
    temp_raw = np.array(st['Temperature'][-1], dtype=np.float64)
    salt_raw = np.array(st['Salinity'][-1], dtype=np.float64)
    spec_vol_raw = np.array(st['SpecVol'][-1], dtype=np.float64)
    spec_vol_disp = np.array(st['SpecVolDisplaced'][-1], dtype=np.float64)
    geom_z_mid = np.array(st['GeomZMid'][-1], dtype=np.float64)
    st.close()

    # Sentinel-padded index tables matching Omega's HorzMesh/VertCoord:
    # invalid cell -> ncell, invalid edge -> nedge, invalid vertex -> nvert
    eoc = np.where((edges_on_cell < 0) | (edges_on_cell >= nedge), nedge, edges_on_cell).astype(np.int32)
    coe = np.where((cells_on_edge < 0) | (cells_on_edge >= ncell), ncell, cells_on_edge).astype(np.int32)
    voe = np.where((verts_on_edge < 0) | (verts_on_edge >= nvert), nvert, verts_on_edge).astype(np.int32)
    cov = np.where((cells_on_vert < 0) | (cells_on_vert >= ncell), ncell, cells_on_vert).astype(np.int32)
    eov = np.where((edges_on_vert < 0) | (edges_on_vert >= nedge), nedge, edges_on_vert).astype(np.int32)

    # VertCoord cell bounds (length ncell + 1)
    min_layer_cell = np.full(ncell + 1, nlay + 1, dtype=np.int32)
    max_layer_cell = np.full(ncell + 1, -1, dtype=np.int32)
    min_layer_cell[:ncell] = minl_cell - 1
    max_layer_cell[:ncell] = maxl_cell - 1

    # VertCoord edge bounds (length nedge + 1), matching VertCoord::minMaxLayerEdge
    min_layer_edge_top = np.full(nedge + 1, nlay + 1, dtype=np.int32)
    min_layer_edge_bot = np.full(nedge + 1, nlay + 1, dtype=np.int32)
    max_layer_edge_top = np.full(nedge + 1, -1, dtype=np.int32)
    max_layer_edge_bot = np.full(nedge + 1, -1, dtype=np.int32)
    for e in range(nedge):
        c0, c1 = int(coe[e, 0]), int(coe[e, 1])
        l1_top = (nlay + 1) if max_layer_cell[c0] == -1 else min_layer_cell[c0]
        l2_top = (nlay + 1) if max_layer_cell[c1] == -1 else min_layer_cell[c1]
        min_layer_edge_top[e] = min(l1_top, l2_top)

        l1_bot = 0 if max_layer_cell[c0] == -1 else min_layer_cell[c0]
        l2_bot = 0 if max_layer_cell[c1] == -1 else min_layer_cell[c1]
        min_layer_edge_bot[e] = max(l1_bot, l2_bot)

        max_layer_edge_top[e] = min(max_layer_cell[c0], max_layer_cell[c1])
        max_layer_edge_bot[e] = max(max_layer_cell[c0], max_layer_cell[c1])

    # VertCoord vertex bounds (length nvert + 1), matching VertCoord::minMaxLayerVertex
    min_layer_vert_top = np.full(nvert + 1, nlay + 1, dtype=np.int32)
    max_layer_vert_bot = np.full(nvert + 1, -1, dtype=np.int32)
    for v in range(nvert):
        l_top = nlay + 1
        l_bot = -1
        for j in range(vdeg):
            c = int(cov[v, j])
            lt = (nlay + 1) if max_layer_cell[c] == -1 else min_layer_cell[c]
            l_top = min(l_top, lt)
            l_bot = max(l_bot, int(max_layer_cell[c]))
        min_layer_vert_top[v] = l_top
        max_layer_vert_bot[v] = l_bot

    # Edge signs matching HorzMesh::computeEdgeSign
    edge_sign_on_cell = np.zeros((ncell, max_edges), dtype=np.float64)
    for c in range(ncell):
        for j in range(n_edges_on_cell[c]):
            e = int(eoc[c, j])
            edge_sign_on_cell[c, j] = -1.0 if (coe[e, 0] == c) else 1.0

    edge_sign_on_vert = np.zeros((nvert, vdeg), dtype=np.float64)
    for v in range(nvert):
        for j in range(vdeg):
            e = int(eov[v, j])
            if e < nedge:
                edge_sign_on_vert[v, j] = -1.0 if (voe[e, 0] == v) else 1.0

    # Active masks matching Omega's VertCoord
    cell_active = np.zeros((ncell, nlay), dtype=bool)
    cell_1d_active = np.zeros(ncell, dtype=bool)
    for c in range(ncell):
        if max_layer_cell[c] >= min_layer_cell[c]:
            cell_active[c, min_layer_cell[c]:max_layer_cell[c] + 1] = True
            cell_1d_active[c] = True

    edge_active = np.zeros((nedge, nlay), dtype=bool)
    edge_active_full = np.zeros((nedge, nlay), dtype=bool)
    for e in range(nedge):
        if max_layer_edge_top[e] >= min_layer_edge_bot[e]:
            edge_active[e, min_layer_edge_bot[e]:max_layer_edge_top[e] + 1] = True
        if max_layer_edge_bot[e] >= min_layer_edge_top[e]:
            edge_active_full[e, min_layer_edge_top[e]:max_layer_edge_bot[e] + 1] = True

    vert_active = np.zeros((nvert, nlay), dtype=bool)
    for v in range(nvert):
        if max_layer_vert_bot[v] >= min_layer_vert_top[v]:
            vert_active[v, min_layer_vert_top[v]:max_layer_vert_bot[v] + 1] = True

    # Pad arrays with sentinel row at index ncell / nedge / nvert
    dc_edge = np.zeros(nedge + 1, dtype=np.float64)
    dv_edge = np.zeros(nedge + 1, dtype=np.float64)
    dc_edge[:nedge] = dc_edge_raw
    dv_edge[:nedge] = dv_edge_raw

    norm_vel = np.zeros((nedge + 1, nlay), dtype=np.float64)
    norm_vel[:nedge] = np.where(edge_active, norm_vel_raw, 0.0)

    pthick = np.zeros((ncell + 1, nlay), dtype=np.float64)
    pthick[:ncell] = np.where(cell_active, pthick_raw, 0.0)

    temp = np.zeros((ncell + 1, nlay), dtype=np.float64)
    temp[:ncell] = np.where(cell_active, temp_raw, 0.0)

    salt = np.zeros((ncell + 1, nlay), dtype=np.float64)
    salt[:ncell] = np.where(cell_active, salt_raw, 0.0)

    edge_mask = np.zeros((nedge + 1, nlay), dtype=np.float64)
    edge_mask[:nedge] = np.where(edge_active, 1.0, 0.0)

    # Reconstruct GeomZInterface exactly matching VertCoord::computeGeomZHeight
    geom_z_interf = np.zeros((ncell, nlay + 1), dtype=np.float64)
    for c in range(ncell):
        kmin, kmax = int(min_layer_cell[c]), int(max_layer_cell[c])
        if kmin > kmax:
            continue
        geom_z_interf[c, kmax + 1] = -bot_geom_depth[c]
        accum = 0.0
        for k in range(kmax, kmin - 1, -1):
            dz = RHO_SW * spec_vol_raw[c, k] * pthick_raw[c, k]
            accum += dz
            geom_z_interf[c, k] = -bot_geom_depth[c] + accum

    # Stored-double intermediate inputs for chained kernels (computed in FP64
    # matching Omega's stored double arrays between kernel launches)
    mean_thick_in = np.zeros((nedge + 1, nlay), dtype=np.float64)
    for e in range(nedge):
        kmin, kmax = int(min_layer_edge_bot[e]), int(max_layer_edge_top[e])
        if kmin <= kmax:
            c0, c1 = int(coe[e, 0]), int(coe[e, 1])
            mean_thick_in[e, kmin:kmax + 1] = 0.5 * (
                pthick[c0, kmin:kmax + 1] + pthick[c1, kmin:kmax + 1]
            )
    flux_thick_in = mean_thick_in.copy()

    # VelocityDivCell (from KineticAuxVars in FP64)
    vel_div_in = np.zeros((ncell + 1, nlay), dtype=np.float64)
    for c in range(ncell):
        kmin, kmax = int(min_layer_cell[c]), int(max_layer_cell[c])
        inv_a = 1.0 / area_cell[c]
        for j in range(n_edges_on_cell[c]):
            e = int(eoc[c, j])
            vel_div_in[c, kmin:kmax + 1] -= (
                dv_edge[e] * inv_a * edge_sign_on_cell[c, j] * norm_vel[e, kmin:kmax + 1]
            )

    # RelVortVertex, NormRelVortVertex, NormPlanetVortVertex (from VorticityAuxVars in FP64)
    rvort_vert_in = np.zeros((nvert + 1, nlay), dtype=np.float64)
    nrv_vert_in = np.zeros((nvert + 1, nlay), dtype=np.float64)
    npv_vert_in = np.zeros((nvert + 1, nlay), dtype=np.float64)
    for v in range(nvert):
        kmin, kmax = int(min_layer_vert_top[v]), int(max_layer_vert_bot[v])
        if kmin > kmax:
            continue
        inv_at = 1.0 / area_tri[v]
        h_v = np.zeros(nlay, dtype=np.float64)
        rv = np.zeros(nlay, dtype=np.float64)
        for j in range(vdeg):
            c = int(cov[v, j])
            c0, c1 = int(min_layer_cell[c]), int(max_layer_cell[c])
            if c0 <= c1:
                h_v[c0:c1 + 1] += inv_at * kite_areas[v, j] * pthick[c, c0:c1 + 1]
            e = int(eov[v, j])
            e0, e1 = int(min_layer_edge_top[e]), int(max_layer_edge_bot[e])
            if e0 <= e1:
                rv[e0:e1 + 1] += inv_at * dc_edge[e] * edge_sign_on_vert[v, j] * norm_vel[e, e0:e1 + 1]
        inv_h = 1.0 / h_v[kmin:kmax + 1]
        rvort_vert_in[v, kmin:kmax + 1] = rv[kmin:kmax + 1]
        nrv_vert_in[v, kmin:kmax + 1] = rv[kmin:kmax + 1] * inv_h
        npv_vert_in[v, kmin:kmax + 1] = f_vert[v] * inv_h

    # Del2Edge (zeroed on [MinLayerEdgeTop, MaxLayerEdgeBot], filled on [MinLayerEdgeBot, MaxLayerEdgeTop])
    del2_edge_in = np.zeros((nedge + 1, nlay), dtype=np.float64)
    for e in range(nedge):
        kmin, kmax = int(min_layer_edge_bot[e]), int(max_layer_edge_top[e])
        if kmin > kmax:
            continue
        c0, c1 = int(coe[e, 0]), int(coe[e, 1])
        v0, v1 = int(voe[e, 0]), int(voe[e, 1])
        inv_dc = 1.0 / dc_edge[e]
        inv_dv = 1.0 / max(dv_edge[e], 0.25 * dc_edge[e])
        sl = slice(kmin, kmax + 1)
        grad_div = (vel_div_in[c1, sl] - vel_div_in[c0, sl]) * inv_dc
        curl_vort = -(rvort_vert_in[v1, sl] - rvort_vert_in[v0, sl]) * inv_dv
        del2_edge_in[e, sl] = edge_mask[e, sl] * grad_div + curl_vort

    def wr_bin(name, arr):
        np.ascontiguousarray(arr).tofile(os.path.join(a.scratch, name))

    wr_bin('NEdgesOnCell.bin', n_edges_on_cell.astype(np.int32))
    wr_bin('EdgesOnCell.bin', eoc)
    wr_bin('CellsOnEdge.bin', coe)
    wr_bin('VerticesOnEdge.bin', voe)
    wr_bin('CellsOnVertex.bin', cov)
    wr_bin('EdgesOnVertex.bin', eov)
    wr_bin('MinLayerCell.bin', min_layer_cell)
    wr_bin('MaxLayerCell.bin', max_layer_cell)
    wr_bin('MinLayerEdgeBot.bin', min_layer_edge_bot)
    wr_bin('MaxLayerEdgeTop.bin', max_layer_edge_top)
    wr_bin('MinLayerEdgeTop.bin', min_layer_edge_top)
    wr_bin('MaxLayerEdgeBot.bin', max_layer_edge_bot)
    wr_bin('MinLayerVertexTop.bin', min_layer_vert_top)
    wr_bin('MaxLayerVertexBot.bin', max_layer_vert_bot)

    wr_bin('AreaCell.bin', area_cell)
    wr_bin('AreaTriangle.bin', area_tri)
    wr_bin('DcEdge.bin', dc_edge)
    wr_bin('DvEdge.bin', dv_edge)
    wr_bin('EdgeSignOnCell.bin', edge_sign_on_cell)
    wr_bin('EdgeSignOnVertex.bin', edge_sign_on_vert)
    wr_bin('KiteAreasOnVertex.bin', kite_areas)
    wr_bin('FVertex.bin', f_vert)
    wr_bin('EdgeMask.bin', edge_mask)

    wr_bin('NormalVelocity.bin', norm_vel)
    wr_bin('PseudoThickness.bin', pthick)
    wr_bin('Temperature.bin', temp)
    wr_bin('Salinity.bin', salt)
    wr_bin('SpecVolDisplaced.bin', spec_vol_disp)
    wr_bin('GeomZInterface.bin', geom_z_interf)
    wr_bin('GeomZMid.bin', geom_z_mid)
    wr_bin('MeanPseudoThickEdgeIn.bin', mean_thick_in)
    wr_bin('FluxPseudoThickEdgeIn.bin', flux_thick_in)
    wr_bin('VelocityDivCellIn.bin', vel_div_in)
    wr_bin('RelVortVertexIn.bin', rvort_vert_in)
    wr_bin('NormRelVortVertexIn.bin', nrv_vert_in)
    wr_bin('NormPlanetVortVertexIn.bin', npv_vert_in)
    wr_bin('Del2EdgeIn.bin', del2_edge_in)

    subprocess.run(
        [a.ref, a.scratch, str(ncell), str(nedge), str(nvert), str(nlay), str(max_edges), str(vdeg)],
        check=True,
    )

    masks = {
        'cell': cell_1d_active,
        'cell_layer': cell_active,
        'edge_layer': edge_active,
        'edge_layer_full': edge_active_full,
        'vertex_layer': vert_active,
    }

    npz_dict = {}
    meta = {
        'state_file': a.state,
        'mesh_file': a.mesh,
        'cap': UNIFORM_CAP,
        'n_cells': ncell,
        'n_edges': nedge,
        'n_vertices': nvert,
        'n_layers': nlay,
        'n_active_cells': int(cell_1d_active.sum()),
        'n_active_cell_layers': int(cell_active.sum()),
        'n_active_edge_layers': int(edge_active.sum()),
        'n_active_edge_layers_full': int(edge_active_full.sum()),
        'n_active_vertex_layers': int(vert_active.sum()),
        'quantities': {},
    }

    for q in QUANTITIES:
        mask = masks[LOC_OF[q]]
        shape = mask.shape
        ref_hi = np.fromfile(os.path.join(a.scratch, f'{q}_ref_hi.bin'), dtype=np.float64).reshape(shape)[mask]
        q_meta = {'kernel': KERNEL_OF[q], 'loc': LOC_OF[q], 'n': int(mask.sum()), 'tiers': {}}
        for t in TYPES:
            abs_e = np.fromfile(os.path.join(a.scratch, f'{q}_{t}_abs.bin'), dtype=np.float64).reshape(shape)[mask]
            rel_e = np.fromfile(os.path.join(a.scratch, f'{q}_{t}_rel.bin'), dtype=np.float64).reshape(shape)[mask]
            fin = np.fromfile(os.path.join(a.scratch, f'{q}_{t}_fin.bin'), dtype=np.uint8).reshape(shape)[mask].astype(bool)
            d = digits_vec(ref_hi, abs_e, rel_e, fin, cap=UNIFORM_CAP)
            npz_dict[f'{q}__{t}'] = d.astype(np.float32)
            nonfin = int((~fin).sum())
            q_meta['tiers'][t] = {
                'median': float(np.median(d)),
                'p05': float(np.percentile(d, 5)),
                'p01': float(np.percentile(d, 1)),
                'min': float(np.min(d)),
                'non_finite': nonfin,
            }
        meta['quantities'][q] = q_meta

    meta_path = os.path.join(a.out_dir, 'aux_digits_meta.json')
    np.savez_compressed(a.npz_path, **npz_dict)
    with open(meta_path, 'w') as fp:
        json.dump(meta, fp, indent=2)

    print(f'Saved aux_digits.npz ({os.path.getsize(a.npz_path)/1e6:.1f} MB, kept outside git at {os.path.dirname(os.path.abspath(a.npz_path))}/) and {meta_path}')
    print(f'{"Quantity":22s} | {"FP64 med":>8s} | {"ff med":>8s} | {"ff_fast med":>11s} | {"nonfin":>6s}')
    for q in QUANTITIES:
        qm = meta['quantities'][q]['tiers']
        nf = sum(qm[t]['non_finite'] for t in TYPES)
        print(f'{q:22s} | {qm["double"]["median"]:8.2f} | {qm["ff"]["median"]:8.2f} | {qm["ff_fast"]["median"]:11.2f} | {nf:6d}')


if __name__ == '__main__':
    main()
