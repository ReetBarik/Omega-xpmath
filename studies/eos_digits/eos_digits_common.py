"""Shared definitions for the EOS precise-digits study (stage 1 writes the npz, stage 2 reads it).

Digits follow ~/qcdloop/error_analysis/float/xpmath_digits_pickle.py (digits_for), vectorised:
    candidate non-finite                          -> 0 digits (counted, never dropped)
    |ref| < 1e-25 and |err| < 1e-25               -> cap   (both ~0: agreement)
    |err| == 0                                     -> cap
    ref == 0 (and err != 0)                        -> 0
    |err|/|ref| >= 1                               -> 0
    otherwise                                      -> min(-log10(|err|/|ref|), cap)
The error and the ratio are formed in binary128 by the reference program; only the final ratio is a double.
cap = bits * log10(2): double 53 bits -> 15.95; ff and ff_fast 48 bits -> 14.45 (the qcdloop scripts use the
same 48-bit cap for the strict and the fast tier, BACKENDS['ff']['bits'] in xpmath_digits_pickle.py).
"""
import math

import numpy as np

TYPES = ('double', 'ff', 'ff_fast')
TYPE_BITS = {'double': 53, 'ff': 48, 'ff_fast': 48}
TYPE_LABEL = {'double': 'Double (baseline)', 'ff': 'FloatFloat (ff)', 'ff_fast': 'FloatFloat fast (ff_fast)'}
# quantity name in the FinalState file -> short label on the x axis
QUANTITIES = ('SpecVol', 'SpecVolDCt', 'SpecVolDSa', 'SpecVolDP', 'BruntVaisalaFreqSq', 'SpecVolDisplaced')
NEAR_ZERO_FLOOR = 1e-25


def cap_for(t):
    return TYPE_BITS[t] * math.log10(2.0)


def digits_vec(ref_hi, abs_err, rel_err, cand_finite, cap):
    """Vectorised digits_for. All arrays float64 of the same shape; cand_finite is bool."""
    ref_hi = np.asarray(ref_hi, dtype=np.float64)
    abs_err = np.asarray(abs_err, dtype=np.float64)
    rel_err = np.asarray(rel_err, dtype=np.float64)
    d = np.empty(ref_hi.shape, dtype=np.float64)
    with np.errstate(divide='ignore', invalid='ignore'):
        lg = -np.log10(rel_err)
    d[:] = np.minimum(lg, cap)                           # general case
    d[~(rel_err < 1.0)] = 0.0                            # ratio >= 1, +inf, NaN
    d[ref_hi == 0.0] = 0.0                               # |ref| == 0, err != 0
    d[abs_err == 0.0] = cap                              # exact agreement
    d[(np.abs(ref_hi) < NEAR_ZERO_FLOOR) & (abs_err < NEAR_ZERO_FLOOR)] = cap
    d[~cand_finite] = 0.0                                # non-finite candidate scores 0
    return d
