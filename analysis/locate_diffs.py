#!/usr/bin/env python3
"""Where do two final states differ, and what does BruntVaisalaFreqSq look like there?
usage: locate_diffs.py A.nc B.nc     (run on the aarch64 node: venv python)"""
import sys
import numpy as np
import netCDF4 as nc
a, b = nc.Dataset(sys.argv[1]), nc.Dataset(sys.argv[2])
g = lambda d, f: np.ma.filled(d[f][0], np.nan).astype(np.float64)
Ta, Tb, Na, Nb = g(a, "Temperature"), g(b, "Temperature"), g(a, "BruntVaisalaFreqSq"), g(b, "BruntVaisalaFreqSq")
dT = np.abs(Ta - Tb)
print("T diff > 1e-6 : %d points; > 1e-3: %d; > 1e-10: %d; (of %d finite)" % ((dT > 1e-6).sum(), (dT > 1e-3).sum(), (dT > 1e-10).sum(), np.isfinite(dT).sum()))
cols = np.unique(np.where(dT > 1e-6)[0])
print("columns with T diff > 1e-6: %d of %d; layers hit: %s" % (len(cols), Ta.shape[0], np.unique(np.where(dT > 1e-6)[1])[:20]))
fin = np.isfinite(Na) & np.isfinite(Nb)
sg = np.sign(Na) != np.sign(Nb)
print("N2 sign differs at %d points (finite %d); |N2| there: base max %.2e, ff max %.2e" % ((sg & fin).sum(), fin.sum(), np.nanmax(np.abs(Na[sg & fin])) if (sg & fin).any() else 0, np.nanmax(np.abs(Nb[sg & fin])) if (sg & fin).any() else 0))
print("N2 < 0: base %d, B %d points ; N2 == 0: base %d, B %d" % ((Na[fin] < 0).sum(), (Nb[fin] < 0).sum(), (Na[fin] == 0).sum(), (Nb[fin] == 0).sum()))
rel = np.abs(Na - Nb) / np.maximum(np.abs(Na), 1e-300)
for thr in (1e-12, 1e-9, 1e-6, 1e-3, 1e-1):
    print("N2 rel diff > %.0e : %d points" % (thr, (rel[fin] > thr).sum()))
print("--- the 5 largest |dT| points: col layer dT  T_a  N2_a(layer,layer+1)  N2_b")
for k in np.argsort(-np.nan_to_num(dT).ravel())[:5]:
    i, j = np.unravel_index(k, dT.shape)
    print(i, j, "%.3e %.4f  N2(j)=%.3e/%.3e  N2(j+1)=%.3e/%.3e" % (dT[i, j], Ta[i, j], Na[i, j], Nb[i, j], Na[i, j + 1], Nb[i, j + 1]))
