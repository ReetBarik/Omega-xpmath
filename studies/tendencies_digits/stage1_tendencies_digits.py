#!/usr/bin/env python3
"""Binary128 precision study for Omega's Tendencies kernels on the saved 5-step QU240 state.

Reads baseline QU240 5-step final_state.nc + OmegaMesh.nc, constructs the stored double
auxiliary fields matching Omega's HorzMesh/VertCoord/AuxiliaryState, invokes
tendencies_digits_ref (binary128 long double vs double, xp::ff, xp::ff_fast), and writes
results/GB300/tendencies_digits/tendencies_digits.npz and tendencies_digits_meta.json.
"""
import argparse
import json
import os
import subprocess
import sys

import netCDF4 as nc
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tendencies_digits_common import (  # noqa: E402
    KERNEL_OF,
    LOC_OF,
    QUANTITIES,
    TYPES,
    UNIFORM_CAP,
    digits_vec,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--state', required=True, help='5-step QU240 final_state.nc')
    ap.add_argument('--mesh', required=True, help='OmegaMesh.nc')
    ap.add_argument('--ref', required=True, help='tendencies_digits_ref binary')
    ap.add_argument('--scratch', required=True, help='scratch dir for raw binaries')
    ap.add_argument('--out-dir', required=True, help='output dir (results/GB300/tendencies_digits)')
    a = ap.parse_args()

    os.makedirs(a.scratch, exist_ok=True)
    os.makedirs(a.out_dir, exist_ok=True)

    mesh = nc.Dataset(a.mesh)
    mesh.set_auto_mask(False)
    ncell = int(len(mesh.dimensions['NCells']))
    nedge = int(len(mesh.dimensions['NEdges']))
    nvert = int(len(mesh.dimensions['NVertices']))
    max_edges = int(len(mesh.dimensions['MaxEdges']))
    max_edges2 = int(len(mesh.dimensions['MaxEdges2']))

    n_edges_on_cell = np.array(mesh['nEdgesOnCell'][:], dtype=np.int32)
    edges_on_cell = np.array(mesh['EdgesOnCell'][:], dtype=np.int32) - 1
    cells_on_cell = np.array(mesh['CellsOnCell'][:], dtype=np.int32) - 1
    cells_on_edge = np.array(mesh['CellsOnEdge'][:], dtype=np.int32) - 1
    verts_on_edge = np.array(mesh['VerticesOnEdge'][:], dtype=np.int32) - 1
    n_edges_on_edge = np.array(mesh['nEdgesOnEdge'][:], dtype=np.int32)
    edges_on_edge = np.array(mesh['EdgesOnEdge'][:], dtype=np.int32) - 1
    edges_on_vert = np.array(mesh['EdgesOnVertex'][:], dtype=np.int32) - 1
    weights_on_edge = np.array(mesh['WeightsOnEdge'][:], dtype=np.float64)
    area_cell = np.array(mesh['AreaCell'][:], dtype=np.float64)
    area_tri = np.array(mesh['AreaTriangle'][:], dtype=np.float64)
    dc_edge = np.array(mesh['DcEdge'][:], dtype=np.float64)
    dv_edge = np.array(mesh['DvEdge'][:], dtype=np.float64)
    f_edge = np.array(mesh['FEdge'][:], dtype=np.float64)
    maxl_cell = np.array(mesh['MaxLayerCell'][:], dtype=np.int32)
    has_min = 'MinLayerCell' in mesh.variables
    minl_cell = np.array(mesh['MinLayerCell'][:], dtype=np.int32) if has_min else np.ones_like(maxl_cell)
    mesh.close()

    kmin_cell = (minl_cell - 1).astype(np.int32)
    kmax_cell = (maxl_cell - 1).astype(np.int32)

    st = nc.Dataset(a.state)
    st.set_auto_mask(False)
    nlay = int(st['Temperature'].shape[-1])
    norm_vel = np.array(st['NormalVelocity'][-1], dtype=np.float64)
    pthick = np.array(st['PseudoThickness'][-1], dtype=np.float64)
    temp = np.array(st['Temperature'][-1], dtype=np.float64)
    salt = np.array(st['Salinity'][-1], dtype=np.float64)
    st.close()

    edge_sign_on_cell = np.zeros((ncell, max_edges), dtype=np.float64)
    for c in range(ncell):
        for j in range(n_edges_on_cell[c]):
            e = edges_on_cell[c, j]
            edge_sign_on_cell[c, j] = -1.0 if (cells_on_edge[e, 0] == c) else 1.0

    kmin_edge = np.full(nedge, nlay + 1, dtype=np.int32)
    kmax_edge = np.full(nedge, -1, dtype=np.int32)
    for e in range(nedge):
        c0, c1 = int(cells_on_edge[e, 0]), int(cells_on_edge[e, 1])
        if c0 < 0 or c1 < 0 or c0 >= ncell or c1 >= ncell:
            continue
        l1 = 0 if kmax_cell[c0] == -1 else kmin_cell[c0]
        l2 = 0 if kmax_cell[c1] == -1 else kmin_cell[c1]
        kmin_edge[e] = max(l1, l2)
        kmax_edge[e] = min(kmax_cell[c0], kmax_cell[c1])

    eoc_s = np.where(edges_on_cell < 0, 0, edges_on_cell)
    coc_s = np.where(cells_on_cell < 0, 0, cells_on_cell)
    coe_s = np.where(cells_on_edge < 0, 0, cells_on_edge)
    voe_s = np.where(verts_on_edge < 0, 0, verts_on_edge)
    eoe_s = np.where(edges_on_edge < 0, 0, edges_on_edge)

    # Mesh scaling matching HorzMesh (MeshScalingEnable=true)
    med_dc = float(np.median(dc_edge))
    mesh_scale_del2 = dc_edge / med_dc
    mesh_scale_del4 = (dc_edge / med_dc) ** 3

    # Build stored-double auxiliary fields matching Omega's AuxiliaryState
    c0 = coe_s[:, 0]
    c1 = coe_s[:, 1]
    mean_thick_edge = 0.5 * (pthick[c0] + pthick[c1])
    flux_thick_edge = mean_thick_edge.copy()

    # Zero inactive layers in state/aux to prevent FillValue contamination
    cell_active = np.zeros((ncell, nlay), dtype=bool)
    for c in range(ncell):
        if kmax_cell[c] >= kmin_cell[c]:
            cell_active[c, kmin_cell[c]:kmax_cell[c] + 1] = True
    edge_active = np.zeros((nedge, nlay), dtype=bool)
    for e in range(nedge):
        if kmax_edge[e] >= kmin_edge[e]:
            edge_active[e, kmin_edge[e]:kmax_edge[e] + 1] = True

    norm_vel = np.where(edge_active, norm_vel, 0.0)
    pthick = np.where(cell_active, pthick, 1.0)
    temp = np.where(cell_active, temp, 0.0)
    salt = np.where(cell_active, salt, 0.0)
    flux_thick_edge = np.where(edge_active, flux_thick_edge, 0.0)
    mean_thick_edge = np.where(edge_active, mean_thick_edge, 0.0)
    # Match Omega's VertCoord::EdgeMask (1.0 on active edge layers, 0.0 otherwise)
    edge_mask = np.where(edge_active, 1.0, 0.0)

    # KineticEnergyCell and VelocityDivCell
    ke_cell = np.zeros((ncell, nlay), dtype=np.float64)
    div_cell = np.zeros((ncell, nlay), dtype=np.float64)
    for c in range(ncell):
        inv_a = 1.0 / area_cell[c]
        for j in range(n_edges_on_cell[c]):
            e = edges_on_cell[c, j]
            if kmax_edge[e] < kmin_edge[e]:
                continue
            k0, k1 = kmin_edge[e], kmax_edge[e] + 1
            v = norm_vel[e, k0:k1]
            ke_cell[c, k0:k1] += 0.25 * dv_edge[e] * dc_edge[e] * inv_a * v * v
            div_cell[c, k0:k1] -= dv_edge[e] * edge_sign_on_cell[c, j] * inv_a * v

    # RelVortVertex (curl of velocity on vertices)
    rvort_vert = np.zeros((nvert, nlay), dtype=np.float64)
    for v in range(nvert):
        inv_at = 1.0 / area_tri[v]
        for j in range(edges_on_vert.shape[1]):
            e = edges_on_vert[v, j]
            if e < 0 or e >= nedge or kmax_edge[e] < kmin_edge[e]:
                continue
            sgn = 1.0 if verts_on_edge[e, 0] == v else -1.0
            k0, k1 = kmin_edge[e], kmax_edge[e] + 1
            rvort_vert[v, k0:k1] += sgn * dc_edge[e] * inv_at * norm_vel[e, k0:k1]

    v0 = voe_s[:, 0]
    v1 = voe_s[:, 1]
    inv_h = np.where(flux_thick_edge > 0.0, 1.0 / np.where(flux_thick_edge > 0.0, flux_thick_edge, 1.0), 0.0)
    norm_rvort_edge = 0.5 * (rvort_vert[v0] + rvort_vert[v1]) * inv_h
    norm_f_edge = f_edge[:, None] * inv_h

    # Del2DivCell, Del2RelVortVertex, Del2TempCell, Del2SaltCell
    del2_div = np.zeros((ncell, nlay), dtype=np.float64)
    del2_temp = np.zeros((ncell, nlay), dtype=np.float64)
    del2_salt = np.zeros((ncell, nlay), dtype=np.float64)
    for c in range(ncell):
        inv_a = 1.0 / area_cell[c]
        for j in range(n_edges_on_cell[c]):
            e = edges_on_cell[c, j]
            if kmax_edge[e] < kmin_edge[e]:
                continue
            k0, k1 = kmin_edge[e], kmax_edge[e] + 1
            ec0, ec1 = coe_s[e, 0], coe_s[e, 1]
            fac = edge_sign_on_cell[c, j] * dv_edge[e] / dc_edge[e] * inv_a
            del2_div[c, k0:k1] += fac * (div_cell[ec1, k0:k1] - div_cell[ec0, k0:k1])
            del2_temp[c, k0:k1] += fac * (temp[ec1, k0:k1] - temp[ec0, k0:k1])
            del2_salt[c, k0:k1] += fac * (salt[ec1, k0:k1] - salt[ec0, k0:k1])

    del2_rvort = np.zeros((nvert, nlay), dtype=np.float64)
    for v in range(nvert):
        inv_at = 1.0 / area_tri[v]
        for j in range(edges_on_vert.shape[1]):
            e = edges_on_vert[v, j]
            if e < 0 or e >= nedge or kmax_edge[e] < kmin_edge[e]:
                continue
            k0, k1 = kmin_edge[e], kmax_edge[e] + 1
            ev0, ev1 = voe_s[e, 0], voe_s[e, 1]
            sgn = 1.0 if ev0 == v else -1.0
            del2_rvort[v, k0:k1] += sgn * dc_edge[e] / dv_edge[e] * inv_at * (
                rvort_vert[ev1, k0:k1] - rvort_vert[ev0, k0:k1]
            )

    vert_trans_vel = np.zeros((ncell, nlay + 1), dtype=np.float64)

    def wr_bin(name, arr):
        np.ascontiguousarray(arr).tofile(os.path.join(a.scratch, name))

    wr_bin('NEdgesOnCell.bin', n_edges_on_cell.astype(np.int32))
    wr_bin('EdgesOnCell.bin', eoc_s.astype(np.int32))
    wr_bin('CellsOnCell.bin', coc_s.astype(np.int32))
    wr_bin('CellsOnEdge.bin', coe_s.astype(np.int32))
    wr_bin('VerticesOnEdge.bin', voe_s.astype(np.int32))
    wr_bin('NEdgesOnEdge.bin', n_edges_on_edge.astype(np.int32))
    wr_bin('EdgesOnEdge.bin', eoe_s.astype(np.int32))
    wr_bin('KMinCell.bin', kmin_cell.astype(np.int32))
    wr_bin('KMaxCell.bin', kmax_cell.astype(np.int32))
    wr_bin('KMinEdge.bin', kmin_edge.astype(np.int32))
    wr_bin('KMaxEdge.bin', kmax_edge.astype(np.int32))
    wr_bin('WeightsOnEdge.bin', weights_on_edge)
    wr_bin('AreaCell.bin', area_cell)
    wr_bin('DcEdge.bin', dc_edge)
    wr_bin('DvEdge.bin', dv_edge)
    wr_bin('EdgeSignOnCell.bin', edge_sign_on_cell)
    wr_bin('MeshScalingDel2.bin', mesh_scale_del2)
    wr_bin('MeshScalingDel4.bin', mesh_scale_del4)
    wr_bin('EdgeMask.bin', edge_mask)
    wr_bin('NormalVelocity.bin', norm_vel)
    wr_bin('PseudoThickness.bin', pthick)
    wr_bin('Temperature.bin', temp)
    wr_bin('Salinity.bin', salt)
    wr_bin('FluxPseudoThickEdge.bin', flux_thick_edge)
    wr_bin('MeanPseudoThickEdge.bin', mean_thick_edge)
    wr_bin('KineticEnergyCell.bin', ke_cell)
    wr_bin('VelocityDivCell.bin', div_cell)
    wr_bin('RelVortVertex.bin', rvort_vert)
    wr_bin('NormRelVortEdge.bin', norm_rvort_edge)
    wr_bin('NormPlanetVortEdge.bin', norm_f_edge)
    wr_bin('Del2DivCell.bin', del2_div)
    wr_bin('Del2RelVortVertex.bin', del2_rvort)
    wr_bin('Del2TempCell.bin', del2_temp)
    wr_bin('Del2SaltCell.bin', del2_salt)
    wr_bin('VertTransVel.bin', vert_trans_vel)

    subprocess.run(
        [a.ref, a.scratch, str(ncell), str(nedge), str(nvert), str(nlay), str(max_edges), str(max_edges2)],
        check=True,
    )

    npz_dict = {}
    meta = {
        'state_file': a.state,
        'mesh_file': a.mesh,
        'cap': UNIFORM_CAP,
        'n_cells': ncell,
        'n_edges': nedge,
        'n_layers': nlay,
        'n_active_cell_layers': int(cell_active.sum()),
        'n_active_edge_layers': int(edge_active.sum()),
        'quantities': {},
    }

    for q in QUANTITIES:
        mask = cell_active if LOC_OF[q] == 'cell_layer' else edge_active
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

    npz_path = os.path.join(a.out_dir, 'tendencies_digits.npz')
    meta_path = os.path.join(a.out_dir, 'tendencies_digits_meta.json')
    np.savez_compressed(npz_path, **npz_dict)
    with open(meta_path, 'w') as fp:
        json.dump(meta, fp, indent=2)

    print(f'Saved {npz_path} ({os.path.getsize(npz_path)/1e6:.1f} MB) and {meta_path}')
    print(f'{"Quantity":22s} | {"FP64 med":>8s} | {"ff med":>8s} | {"ff_fast med":>11s} | {"nonfin":>6s}')
    for q in QUANTITIES:
        qm = meta['quantities'][q]['tiers']
        nf = sum(qm[t]['non_finite'] for t in TYPES)
        print(f'{q:22s} | {qm["double"]["median"]:8.2f} | {qm["ff"]["median"]:8.2f} | {qm["ff_fast"]["median"]:11.2f} | {nf:6d}')


if __name__ == '__main__':
    main()
