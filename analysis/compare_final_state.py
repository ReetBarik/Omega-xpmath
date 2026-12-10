#!/usr/bin/env python3
"""Compare the fields of two Omega final_state.nc files.
usage: compare_final_state.py A.nc B.nc [label]      (needs netCDF4 + numpy: run on the aarch64 node, venv in $WORK/venv)
Per field: bitwise equal?, max |A-B|, rms |A-B|, max and rms of the relative difference.
  rel_max = max |A-B| / |A| over points with |A| > 1e-12 * max|A|   (points where A is ~0 are excluded)
  rel_rms = rms(A-B) / rms(A)                                      (normwise)
A is the reference (baseline). Exit status 0 always; read the table."""
import sys
import numpy as np
import netCDF4 as nc

a, b = nc.Dataset(sys.argv[1]), nc.Dataset(sys.argv[2])
label = sys.argv[3] if len(sys.argv) > 3 else ""
fields = ["Temperature", "Salinity", "PseudoThickness", "NormalVelocity", "SshCell", "SpecVol", "BruntVaisalaFreqSq",
          "SpecVolDCt", "SpecVolDSa", "SpecVolDP", "SpecVolDisplaced", "DepthMeanSpecificVolume"]
print("# %s  (A=%s  B=%s)" % (label, sys.argv[1], sys.argv[2]))
print("%-24s %-8s %-10s %-10s %-10s %-10s %s" % ("field", "bitwise", "max_abs", "rms_abs", "rel_max", "rel_rms", "nNaN"))
for f in fields:
    x = np.ma.filled(a[f][:], np.nan).astype(np.float64).ravel()
    y = np.ma.filled(b[f][:], np.nan).astype(np.float64).ravel()
    nn = int(np.isnan(x).sum() + np.isnan(y).sum())
    same = bool(np.array_equal(x.view(np.int64), y.view(np.int64)))
    d = np.nan_to_num(x) - np.nan_to_num(y)
    xs = np.nan_to_num(x)
    m = np.abs(xs) > 1e-12 * max(np.abs(xs).max(), 1e-300)
    rel_max = float(np.max(np.abs(d[m]) / np.abs(xs[m]))) if m.any() else 0.0
    rms_x = float(np.sqrt(np.mean(xs ** 2)))
    print("%-24s %-8s %-10.3e %-10.3e %-10.3e %-10.3e %d" % (
        f, "YES" if same else "no", np.abs(d).max(), np.sqrt(np.mean(d ** 2)), rel_max,
        float(np.sqrt(np.mean(d ** 2))) / rms_x if rms_x > 0 else 0.0, nn))
