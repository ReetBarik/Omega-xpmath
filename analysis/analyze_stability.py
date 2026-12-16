#!/usr/bin/env python3
"""Analyze long multi-step QU240 stability runs (accuracy, global conservation, physical health).

Run on graceblackwell00 with $WORK/venv/bin/python3 (needs netCDF4 and numpy):

    $WORK/venv/bin/python3 analysis/analyze_stability.py \
        --run-root $WORK/runs/stability/1000steps \
        --mesh $WORK/meshes/OmegaMesh.nc \
        --pert-dir $WORK/runs/stability/meshes \
        --out-dir results/GB300/stability \
        --tag 1000steps \
        --dt-seconds 3600

Computes at step 0 (from the initial mesh files on the verified active ocean mask) and at every
checkpoint frame in stability_series.nc (or snap.*.nc if per-checkpoint fallback was used):
  1. Active ocean mask verification (1-based MaxLayerCell vs unmasked Temperature/PseudoThickness,
     BruntVaisalaFreqSq interface mask, and edge NormalVelocity mask).
  2. Headline accuracy vs `off` for `ff`, `ff_fast`, `noise_1e-13_s1`, `noise_1e-12_s1`,
     `noise_1e-12_s2`, PLUS pairwise `noise_1e-12_s1` vs `noise_1e-12_s2`:
       - cols_gt_1e-6, cols_gt_1e-3 (out of 7,153 columns)
       - max_abs_dT (K), rms_dT (K) over valid ocean points
       - n2_sign_flips on valid finite BruntVaisalaFreqSq points
     And evaluates the FP64 1e-12 noise envelope at every checkpoint.
  3. Global conservation in float64 over valid ocean (cell, layer) points:
       - Total ocean volume V(t) [m^3] and relative drift (V(t) - V(0)) / V(0)
       - Volume-weighted mean Temperature T_mean(t) [degC/K] and drift T_mean(t) - T_mean(0) [K]
       - Volume-weighted mean Salinity S_mean(t) [PSU or g/kg] and drift S_mean(t) - S_mean(0)
       - Total heat content H(t) = rho0 * cp * sum(A * h * T) [J] and (H(t) - H(0)) / H(0)
       - Total salt content M_S(t) = rho0 * sum(A * h * S) [kg * PSU] and (M_S(t) - M_S(0)) / M_S(0)
       - Plus |drift(variant) - drift(off)| for all 5 drift metrics.
  4. Physical health at every checkpoint for all 6 variants:
       - Non-finite (NaN/Inf or unexpected FillValue) counts across all 6 saved fields on valid points
       - [min, max] of Temperature, Salinity, PseudoThickness, NormalVelocity, SshCell, and max|U|
       - 6-decimal-place bounds match check vs `off`.

Writes:
  - <out-dir>/accuracy_<tag>.csv
  - <out-dir>/conservation_<tag>.csv
  - <out-dir>/bounds_<tag>.csv
  - <out-dir>/pass_check_<tag>.json
"""
import argparse
import csv
import glob
import json
import os
from pathlib import Path

import netCDF4 as nc
import numpy as np

RHO0 = 1026.0  # kg / m^3
CP = 3996.0    # J / (kg K)

VARIANTS = [
    "off",
    "ff",
    "ff_fast",
    "noise_1e-13_s1",
    "noise_1e-12_s1",
    "noise_1e-12_s2",
]

ACCURACY_PAIRS = [
    ("ff_vs_off", "ff", "off"),
    ("ff_fast_vs_off", "ff_fast", "off"),
    ("noise_1e-13_s1_vs_off", "noise_1e-13_s1", "off"),
    ("noise_1e-12_s1_vs_off", "noise_1e-12_s1", "off"),
    ("noise_1e-12_s2_vs_off", "noise_1e-12_s2", "off"),
    ("noise_1e-12_s1_vs_s2", "noise_1e-12_s1", "noise_1e-12_s2"),
]

SAVED_FIELDS = [
    "Temperature",
    "Salinity",
    "PseudoThickness",
    "NormalVelocity",
    "SshCell",
    "BruntVaisalaFreqSq",
]


def build_masks(mesh_path):
    """Build and return verified active ocean masks from OmegaMesh.nc."""
    with nc.Dataset(mesh_path) as m:
        area = np.asarray(m["AreaCell"][:], dtype=np.float64)
        max_layer = np.asarray(m["MaxLayerCell"][:], dtype=np.int32)
        min_layer = (
            np.asarray(m["MinLayerCell"][:], dtype=np.int32)
            if "MinLayerCell" in m.variables
            else np.zeros_like(max_layer)
        )
        cells_on_edge = np.asarray(m["CellsOnEdge"][:], dtype=np.int32)
        n_cells = area.shape[0]
        n_layers = m["Temperature"].shape[-1]
        n_edges = cells_on_edge.shape[0]

    # MaxLayerCell is 1-based in OmegaMesh.nc (2..60); Omega uses 0-based [MinLayerCell, MaxLayerCell)
    k = np.arange(n_layers, dtype=np.int32)[None, :]
    cell_mask = (k >= min_layer[:, None]) & (k < max_layer[:, None])

    k_p1 = np.arange(n_layers + 1, dtype=np.int32)[None, :]
    bvf_mask = (k_p1 >= min_layer[:, None]) & (k_p1 <= max_layer[:, None])

    c0 = cells_on_edge[:, 0] - 1
    c1 = cells_on_edge[:, 1] - 1
    l0 = np.where(cells_on_edge[:, 0] > 0, max_layer[np.maximum(c0, 0)], 0)
    l1 = np.where(cells_on_edge[:, 1] > 0, max_layer[np.maximum(c1, 0)], 0)
    edge_max_layer = np.maximum(l0, l1)
    edge_mask = k < edge_max_layer[:, None]

    ssh_mask = np.ones(n_cells, dtype=bool)
    return {
        "area": area,
        "min_layer": min_layer,
        "max_layer": max_layer,
        "n_cells": n_cells,
        "n_layers": n_layers,
        "n_edges": n_edges,
        "cell_mask": cell_mask,
        "bvf_mask": bvf_mask,
        "edge_mask": edge_mask,
        "ssh_mask": ssh_mask,
    }


def variant_mesh_path(variant, base_mesh, pert_dir):
    if variant in ("off", "ff", "ff_fast"):
        return str(base_mesh)
    return str(Path(pert_dir) / ("mesh_%s.nc" % variant))


class SeriesReader:
    """Uniform frame reader for either a single appended stability_series.nc or snap.*.nc files."""

    def __init__(self, rundir):
        self.rundir = Path(rundir)
        series_path = self.rundir / "stability_series.nc"
        if series_path.exists():
            self.mode = "series"
            self.ds = nc.Dataset(str(series_path))
            self.ds.set_auto_mask(False)
            self.times = np.asarray(self.ds["time"][:], dtype=np.float64)
            self.n_frames = len(self.times)
            self.fill_values = {
                f: float(getattr(self.ds[f], "_FillValue", 9.969209968386869e36))
                for f in SAVED_FIELDS
            }
            self.files = [str(series_path)]
        else:
            snaps = sorted(glob.glob(str(self.rundir / "snap.*.nc")))
            if not snaps:
                raise FileNotFoundError(
                    "Neither stability_series.nc nor snap.*.nc found in %s" % rundir
                )
            self.mode = "snaps"
            self.ds = None
            self.files = snaps
            times = []
            for p in snaps:
                with nc.Dataset(p) as d:
                    times.append(float(d["time"][0]))
            self.times = np.asarray(times, dtype=np.float64)
            self.n_frames = len(self.times)
            with nc.Dataset(snaps[0]) as d:
                self.fill_values = {
                    f: float(getattr(d[f], "_FillValue", 9.969209968386869e36))
                    for f in SAVED_FIELDS
                }

    def get_frame(self, idx):
        out = {}
        if self.mode == "series":
            for f in SAVED_FIELDS:
                out[f] = np.asarray(self.ds[f][idx], dtype=np.float64)
        else:
            with nc.Dataset(self.files[idx]) as d:
                d.set_auto_mask(False)
                for f in SAVED_FIELDS:
                    out[f] = np.asarray(d[f][0], dtype=np.float64)
        return out

    def close(self):
        if self.ds is not None:
            self.ds.close()


def read_step0_from_mesh(mesh_path, masks):
    """Read true step-0 (t=0) Temperature, Salinity, PseudoThickness, NormalVelocity from mesh."""
    with nc.Dataset(mesh_path) as d:
        d.set_auto_mask(False)
        T = np.asarray(d["Temperature"][0], dtype=np.float64)
        S = np.asarray(d["Salinity"][0], dtype=np.float64)
        H = np.asarray(d["PseudoThickness"][0], dtype=np.float64)
        U = np.asarray(d["NormalVelocity"][0], dtype=np.float64)
        if "RefPseudoThickness" in d.variables:
            Href = np.asarray(d["RefPseudoThickness"][:], dtype=np.float64)
            if Href.ndim == 3:
                Href = Href[0]
            ssh = np.sum(np.where(masks["cell_mask"], H - Href, 0.0), axis=1)
        else:
            ssh = np.zeros(masks["n_cells"], dtype=np.float64)
    return {
        "Temperature": T,
        "Salinity": S,
        "PseudoThickness": H,
        "NormalVelocity": U,
        "SshCell": ssh,
        "BruntVaisalaFreqSq": None,
    }


def verify_masks_against_frame(frame, fill_values, masks):
    """Cross-check mesh-derived ocean masks against actual Omega NetCDF _FillValue layout."""
    report = {}
    for field, expected_mask in [
        ("Temperature", masks["cell_mask"]),
        ("Salinity", masks["cell_mask"]),
        ("PseudoThickness", masks["cell_mask"]),
        ("NormalVelocity", masks["edge_mask"]),
        ("SshCell", masks["ssh_mask"]),
        ("BruntVaisalaFreqSq", masks["bvf_mask"]),
    ]:
        arr = frame[field]
        fv = fill_values[field]
        unmasked = (arr != fv) & np.isfinite(arr)
        exact = bool(np.array_equal(unmasked, expected_mask))
        report[field] = {
            "expected_valid": int(expected_mask.sum()),
            "actual_unmasked_finite": int(unmasked.sum()),
            "exact_match": exact,
        }
    return report


def compute_conservation(frame, masks):
    area = masks["area"]
    cmask = masks["cell_mask"]
    H = frame["PseudoThickness"]
    T = frame["Temperature"]
    S = frame["Salinity"]
    vol_ck = area[:, None] * H
    v_valid = vol_ck[cmask]
    V = float(np.sum(v_valid, dtype=np.float64))
    sum_ahT = float(np.sum(v_valid * T[cmask], dtype=np.float64))
    sum_ahS = float(np.sum(v_valid * S[cmask], dtype=np.float64))
    T_mean = sum_ahT / V
    S_mean = sum_ahS / V
    H_tot = RHO0 * CP * sum_ahT
    M_S = RHO0 * sum_ahS
    return {
        "V": V,
        "T_mean": T_mean,
        "S_mean": S_mean,
        "H_tot": H_tot,
        "M_S": M_S,
    }


def compute_accuracy(frame_a, frame_b, masks):
    cmask = masks["cell_mask"]
    Ta = frame_a["Temperature"]
    Tb = frame_b["Temperature"]
    dT_all = np.where(cmask, np.abs(Ta - Tb), 0.0)
    dT_valid = np.abs(Ta[cmask] - Tb[cmask])
    cols_gt_1e6 = int(np.any(dT_all > 1e-6, axis=1).sum())
    cols_gt_1e3 = int(np.any(dT_all > 1e-3, axis=1).sum())
    max_abs_dT = float(np.max(dT_valid))
    rms_dT = float(np.sqrt(np.mean(dT_valid ** 2, dtype=np.float64)))

    if frame_a["BruntVaisalaFreqSq"] is None or frame_b["BruntVaisalaFreqSq"] is None:
        n2_flips = 0
    else:
        bmask = masks["bvf_mask"]
        Na = frame_a["BruntVaisalaFreqSq"][bmask]
        Nb = frame_b["BruntVaisalaFreqSq"][bmask]
        fin = np.isfinite(Na) & np.isfinite(Nb)
        n2_flips = int((np.sign(Na[fin]) != np.sign(Nb[fin])).sum())

    return {
        "cols_gt_1e-6": cols_gt_1e6,
        "cols_gt_1e-3": cols_gt_1e3,
        "max_abs_dT": max_abs_dT,
        "rms_dT": rms_dT,
        "n2_sign_flips": n2_flips,
    }


def compute_bounds(frame, fill_values, masks):
    field_masks = {
        "Temperature": masks["cell_mask"],
        "Salinity": masks["cell_mask"],
        "PseudoThickness": masks["cell_mask"],
        "NormalVelocity": masks["edge_mask"],
        "SshCell": masks["ssh_mask"],
        "BruntVaisalaFreqSq": masks["bvf_mask"],
    }
    nonfin_total = 0
    nonfin_by_field = {}
    stats = {}
    for f in SAVED_FIELDS:
        arr = frame[f]
        if arr is None:
            nonfin_by_field[f] = 0
            continue
        m = field_masks[f]
        vals = arr[m]
        fv = fill_values.get(f, 9.969209968386869e36)
        bad = (~np.isfinite(vals)) | (vals == fv)
        nbad = int(bad.sum())
        nonfin_by_field[f] = nbad
        nonfin_total += nbad
        good = vals[~bad]
        if good.size > 0:
            stats[f] = (float(np.min(good)), float(np.max(good)), float(np.max(np.abs(good))))
        else:
            stats[f] = (float("nan"), float("nan"), float("nan"))
    return nonfin_total, nonfin_by_field, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-root", required=True, help="Directory containing <variant>/ subdirs")
    ap.add_argument("--mesh", required=True, help="Unperturbed OmegaMesh.nc")
    ap.add_argument("--pert-dir", required=True, help="Directory with mesh_noise_*.nc")
    ap.add_argument("--out-dir", required=True, help="Output directory for CSVs and summary JSON")
    ap.add_argument("--tag", required=True, help="Phase tag (e.g. 1000steps or 5000steps)")
    ap.add_argument("--dt-seconds", type=float, default=3600.0, help="Model timestep in seconds")
    ap.add_argument("--step0-dir", default=None, help="Optional step0/<variant> dir for cross-check")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_root = Path(args.run_root)

    masks = build_masks(args.mesh)
    print(
        "[mask] NCells=%d NLayers=%d NEdges=%d | MaxLayerCell min=%d max=%d (1-based) | "
        "cell_valid=%d bvf_valid=%d edge_valid=%d"
        % (
            masks["n_cells"],
            masks["n_layers"],
            masks["n_edges"],
            int(masks["max_layer"].min()),
            int(masks["max_layer"].max()),
            int(masks["cell_mask"].sum()),
            int(masks["bvf_mask"].sum()),
            int(masks["edge_mask"].sum()),
        )
    )

    readers = {v: SeriesReader(run_root / v) for v in VARIANTS}
    n_frames = readers["off"].n_frames
    times = readers["off"].times
    for v in VARIANTS:
        assert readers[v].n_frames == n_frames, "Frame count mismatch for %s" % v
        assert np.allclose(readers[v].times, times), "Time axis mismatch for %s" % v

    # Cross-check mask on frame 0 of `off`
    off_f0 = readers["off"].get_frame(0)
    mask_check = verify_masks_against_frame(off_f0, readers["off"].fill_values, masks)
    print("[mask-check] frame 0 of off vs mesh-derived masks:")
    for fld, info in mask_check.items():
        print(
            "  %-20s expected=%7d actual=%7d exact_match=%s"
            % (fld, info["expected_valid"], info["actual_unmasked_finite"], info["exact_match"])
        )
        assert info["exact_match"], "Mask mismatch on %s!" % fld

    # Optional cross-check of step0/ (note: StopCriterion==StartTime runs 1 step in Omega)
    step0_info = {}
    if args.step0_dir:
        for v in VARIANTS:
            p = Path(args.step0_dir) / v / "final_state.nc"
            if p.exists():
                with nc.Dataset(str(p)) as d:
                    t0_s = float(d["time"][0])
                step0_info[v] = {"file": str(p), "time_sec": t0_s}

    # Step-0 states from initial meshes (true t = 0)
    step0_frames = {
        v: read_step0_from_mesh(variant_mesh_path(v, args.mesh, args.pert_dir), masks)
        for v in VARIANTS
    }
    cons0 = {v: compute_conservation(step0_frames[v], masks) for v in VARIANTS}

    acc_rows = []
    cons_rows = []
    bounds_rows = []

    def process_step(step, days, frames):
        # 1. Accuracy
        for pair_name, va, vb in ACCURACY_PAIRS:
            m = compute_accuracy(frames[va], frames[vb], masks)
            acc_rows.append(
                {
                    "step": step,
                    "days": "%.6f" % days,
                    "pair": pair_name,
                    "cols_gt_1e-6": m["cols_gt_1e-6"],
                    "cols_gt_1e-3": m["cols_gt_1e-3"],
                    "max_abs_dT": "%.12e" % m["max_abs_dT"],
                    "rms_dT": "%.12e" % m["rms_dT"],
                    "n2_sign_flips": m["n2_sign_flips"],
                }
            )

        # 2. Conservation
        c_now = {v: compute_conservation(frames[v], masks) for v in VARIANTS}
        drifts = {}
        for v in VARIANTS:
            c0 = cons0[v]
            cn = c_now[v]
            drifts[v] = {
                "rel_dV": (cn["V"] - c0["V"]) / c0["V"],
                "dT_mean": cn["T_mean"] - c0["T_mean"],
                "dS_mean": cn["S_mean"] - c0["S_mean"],
                "rel_dH": (cn["H_tot"] - c0["H_tot"]) / c0["H_tot"],
                "rel_dMS": (cn["M_S"] - c0["M_S"]) / c0["M_S"],
            }
        doff = drifts["off"]
        for v in VARIANTS:
            cn = c_now[v]
            dv = drifts[v]
            cons_rows.append(
                {
                    "step": step,
                    "days": "%.6f" % days,
                    "variant": v,
                    "V_m3": "%.15e" % cn["V"],
                    "rel_dV": "%.12e" % dv["rel_dV"],
                    "T_mean_K": "%.15f" % cn["T_mean"],
                    "dT_mean_K": "%.12e" % dv["dT_mean"],
                    "S_mean_PSU": "%.15f" % cn["S_mean"],
                    "dS_mean_PSU": "%.12e" % dv["dS_mean"],
                    "H_J": "%.15e" % cn["H_tot"],
                    "rel_dH": "%.12e" % dv["rel_dH"],
                    "M_S_kgPSU": "%.15e" % cn["M_S"],
                    "rel_dMS": "%.12e" % dv["rel_dMS"],
                    "abs_diff_rel_dV": "%.12e" % abs(dv["rel_dV"] - doff["rel_dV"]),
                    "abs_diff_dT_mean_K": "%.12e" % abs(dv["dT_mean"] - doff["dT_mean"]),
                    "abs_diff_dS_mean_PSU": "%.12e" % abs(dv["dS_mean"] - doff["dS_mean"]),
                    "abs_diff_rel_dH": "%.12e" % abs(dv["rel_dH"] - doff["rel_dH"]),
                    "abs_diff_rel_dMS": "%.12e" % abs(dv["rel_dMS"] - doff["rel_dMS"]),
                }
            )

        # 3. Physical health / bounds
        for v in VARIANTS:
            nonfin, _, st = compute_bounds(frames[v], readers[v].fill_values, masks)
            bounds_rows.append(
                {
                    "step": step,
                    "days": "%.6f" % days,
                    "variant": v,
                    "nonfin_valid": nonfin,
                    "T_min": "%.9f" % st["Temperature"][0],
                    "T_max": "%.9f" % st["Temperature"][1],
                    "S_min": "%.9f" % st["Salinity"][0],
                    "S_max": "%.9f" % st["Salinity"][1],
                    "H_min": "%.9f" % st["PseudoThickness"][0],
                    "H_max": "%.9f" % st["PseudoThickness"][1],
                    "U_min": "%.9f" % st["NormalVelocity"][0],
                    "U_max": "%.9f" % st["NormalVelocity"][1],
                    "U_max_abs": "%.9f" % st["NormalVelocity"][2],
                    "SSH_min": "%.9f" % st["SshCell"][0],
                    "SSH_max": "%.9f" % st["SshCell"][1],
                }
            )

    # Step 0
    process_step(0, 0.0, step0_frames)

    # All checkpoints
    for idx in range(n_frames):
        t_sec = float(times[idx])
        step = int(round(t_sec / args.dt_seconds))
        days = t_sec / 86400.0
        frames = {v: readers[v].get_frame(idx) for v in VARIANTS}
        process_step(step, days, frames)

    for r in readers.values():
        r.close()

    # Write CSVs
    def write_csv(path, rows):
        with open(str(path), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print("[wrote]", path, "(%d rows)" % len(rows))

    write_csv(out_dir / ("accuracy_%s.csv" % args.tag), acc_rows)
    write_csv(out_dir / ("conservation_%s.csv" % args.tag), cons_rows)
    write_csv(out_dir / ("bounds_%s.csv" % args.tag), bounds_rows)

    # Evaluate the 4 pass/fail gates across all checkpoints (step > 0)
    by_step_acc = {}
    for r in acc_rows:
        st = int(r["step"])
        if st == 0:
            continue
        by_step_acc.setdefault(st, {})[r["pair"]] = r

    envelope_exceedances = {v: {} for v in ("ff", "ff_fast")}
    for v, pair in [("ff", "ff_vs_off"), ("ff_fast", "ff_fast_vs_off")]:
        for metric in ("max_abs_dT", "rms_dT", "cols_gt_1e-6", "cols_gt_1e-3", "n2_sign_flips"):
            exc = []
            max_ratio = 0.0
            max_ratio_step = None
            for st in sorted(by_step_acc):
                row_v = float(by_step_acc[st][pair][metric])
                env = max(
                    float(by_step_acc[st]["noise_1e-12_s1_vs_off"][metric]),
                    float(by_step_acc[st]["noise_1e-12_s2_vs_off"][metric]),
                    float(by_step_acc[st]["noise_1e-12_s1_vs_s2"][metric]),
                )
                if env > 0:
                    ratio = row_v / env
                elif row_v > 0:
                    ratio = float("inf")
                else:
                    ratio = 0.0
                if ratio > max_ratio:
                    max_ratio = ratio
                    max_ratio_step = st
                if row_v > env:
                    exc.append({"step": st, "val": row_v, "env": env, "ratio": ratio})
            envelope_exceedances[v][metric] = {
                "n_exceed": len(exc),
                "n_checkpoints": len(by_step_acc),
                "max_ratio": max_ratio,
                "max_ratio_step": max_ratio_step,
                "first_5": exc[:5],
                "worst": max(exc, key=lambda e: e["ratio"]) if exc else None,
            }

    # Execution cross-check: ff vs off at first checkpoint (step 10 or 50)
    first_st = min(by_step_acc.keys())
    exec_crosscheck = {
        "first_checkpoint_step": first_st,
        "ff_max_abs_dT": float(by_step_acc[first_st]["ff_vs_off"]["max_abs_dT"]),
        "ff_fast_max_abs_dT": float(by_step_acc[first_st]["ff_fast_vs_off"]["max_abs_dT"]),
    }

    # Conservation peak & final drift per variant
    cons_summary = {}
    for v in VARIANTS:
        vrows = [r for r in cons_rows if r["variant"] == v and int(r["step"]) > 0]
        last = vrows[-1]
        cons_summary[v] = {
            "final_step": int(last["step"]),
            "final_days": float(last["days"]),
            "final_rel_dV": float(last["rel_dV"]),
            "peak_abs_rel_dV": max(abs(float(r["rel_dV"])) for r in vrows),
            "final_dT_mean_K": float(last["dT_mean_K"]),
            "peak_abs_dT_mean_K": max(abs(float(r["dT_mean_K"])) for r in vrows),
            "final_dS_mean_PSU": float(last["dS_mean_PSU"]),
            "peak_abs_dS_mean_PSU": max(abs(float(r["dS_mean_PSU"])) for r in vrows),
            "final_rel_dH": float(last["rel_dH"]),
            "peak_abs_rel_dH": max(abs(float(r["rel_dH"])) for r in vrows),
            "final_rel_dMS": float(last["rel_dMS"]),
            "peak_abs_rel_dMS": max(abs(float(r["rel_dMS"])) for r in vrows),
            "peak_abs_diff_rel_dV": max(float(r["abs_diff_rel_dV"]) for r in vrows),
            "peak_abs_diff_dT_mean_K": max(float(r["abs_diff_dT_mean_K"]) for r in vrows),
            "peak_abs_diff_dS_mean_PSU": max(float(r["abs_diff_dS_mean_PSU"]) for r in vrows),
            "peak_abs_diff_rel_dH": max(float(r["abs_diff_rel_dH"]) for r in vrows),
            "peak_abs_diff_rel_dMS": max(float(r["abs_diff_rel_dMS"]) for r in vrows),
        }

    # Physical health: NaN/Inf total & 6-decimal bounds match vs off across all checkpoints (step > 0)
    by_step_b = {}
    for r in bounds_rows:
        st = int(r["step"])
        if st == 0:
            continue
        by_step_b.setdefault(st, {})[r["variant"]] = r
    total_nonfin = {v: sum(int(by_step_b[st][v]["nonfin_valid"]) for st in by_step_b) for v in VARIANTS}
    bound_cols = ["T_min", "T_max", "S_min", "S_max", "H_min", "H_max", "U_min", "U_max", "SSH_min", "SSH_max"]
    bounds_6dp_mismatches = {}
    bounds_max_diff = {}
    for v in VARIANTS:
        if v == "off":
            continue
        mism = []
        maxd = {c: 0.0 for c in bound_cols}
        for st in sorted(by_step_b):
            ro = by_step_b[st]["off"]
            rv = by_step_b[st][v]
            for c in bound_cols:
                vo = float(ro[c])
                vv = float(rv[c])
                diff = abs(vv - vo)
                if diff > maxd[c]:
                    maxd[c] = diff
                if ("%.6f" % vv) != ("%.6f" % vo):
                    mism.append({"step": st, "col": c, "off": vo, "var": vv, "diff": diff})
        bounds_6dp_mismatches[v] = {"count": len(mism), "first_5": mism[:5], "worst": max(mism, key=lambda x: x["diff"]) if mism else None}
        bounds_max_diff[v] = maxd

    summary = {
        "tag": args.tag,
        "dt_seconds": args.dt_seconds,
        "n_checkpoints": n_frames,
        "final_step": int(round(times[-1] / args.dt_seconds)),
        "final_days": float(times[-1] / 86400.0),
        "mask_check": mask_check,
        "step0_runs": step0_info,
        "exec_crosscheck": exec_crosscheck,
        "envelope_exceedances": envelope_exceedances,
        "conservation_summary": cons_summary,
        "total_nonfin": total_nonfin,
        "bounds_6dp_mismatches": bounds_6dp_mismatches,
        "bounds_max_diff": bounds_max_diff,
    }
    json_path = out_dir / ("pass_check_%s.json" % args.tag)
    json_path.write_text(json.dumps(summary, indent=2) + "\n")
    print("[wrote]", json_path)

    # Concise console summary
    print("\n=== PASS CHECK SUMMARY (%s, final step=%d, %.2f days) ===" % (args.tag, summary["final_step"], summary["final_days"]))
    print("Exec cross-check at step %d: ff max|dT|=%.3e K, ff_fast max|dT|=%.3e K" % (
        exec_crosscheck["first_checkpoint_step"], exec_crosscheck["ff_max_abs_dT"], exec_crosscheck["ff_fast_max_abs_dT"]))
    for v in ("ff", "ff_fast"):
        print("Noise-envelope exceedances (%s):" % v)
        for m in ("max_abs_dT", "rms_dT", "cols_gt_1e-6", "cols_gt_1e-3", "n2_sign_flips"):
            e = envelope_exceedances[v][m]
            print("  %-14s: %3d/%3d checkpoints exceed | max ratio=%.3f (at step %s)" % (
                m, e["n_exceed"], e["n_checkpoints"], e["max_ratio"], str(e["max_ratio_step"])))
    print("Total NaN/Inf on valid points:", total_nonfin)
    for v in ("ff", "ff_fast", "noise_1e-13_s1", "noise_1e-12_s1", "noise_1e-12_s2"):
        mm = bounds_6dp_mismatches[v]
        print("Bounds 6-dp mismatches vs off (%-14s): %d (worst=%s)" % (v, mm["count"], mm["worst"]))


if __name__ == "__main__":
    main()
