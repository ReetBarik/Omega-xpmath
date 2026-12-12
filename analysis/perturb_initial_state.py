#!/usr/bin/env python3
"""Copy OmegaMesh.nc and multiply Temperature and Salinity by (1 + eps*u), u uniform in [-1,1] (fixed seed).
usage: perturb_initial_state.py in.nc out.nc eps [seed=12345]     (aarch64 node venv python). Used to ask: does the BASELINE
double-precision model also jump at the same places when its input changes at the 1e-15 level?"""
import shutil, sys
import numpy as np
import netCDF4 as nc
shutil.copyfile(sys.argv[1], sys.argv[2])
eps = float(sys.argv[3])
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 12345
d = nc.Dataset(sys.argv[2], "r+")
rng = np.random.default_rng(seed)
for f in ("Temperature", "Salinity"):
    v = d[f][:]
    d[f][:] = v * (1.0 + eps * rng.uniform(-1, 1, size=v.shape))
d.close()
