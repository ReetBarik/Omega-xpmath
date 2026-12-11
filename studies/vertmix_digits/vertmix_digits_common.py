"""Shared definitions for the VertMix precise-digits study (stage 1 writes npz, stage 2 writes report/CSV).

Digits follow studies/eos_digits/eos_digits_common.py (digits_vec), with a uniform cap of 16.0:
    candidate non-finite                          -> 0 digits (counted, never dropped)
    |ref| < 1e-25 and |err| < 1e-25               -> 16.0 (both ~0: agreement)
    |err| == 0                                     -> 16.0
    ref == 0 (and err != 0)                        -> 0
    |err|/|ref| >= 1                               -> 0
    otherwise                                      -> min(-log10(|err|/|ref|), 16.0)
The error and ratio are formed in binary128 (long double on aarch64) by the reference program;
only the final scalar values are stored as double.
"""
import numpy as np

TYPES = ('double', 'ff', 'ff_fast')
TYPE_LABEL = {'double': 'FP64 (baseline)', 'ff': 'xp::ff', 'ff_fast': 'xp::ff_fast'}

# All 10 distinct output quantities written by the 4 VertMix kernels:
#   (quantity_name, kernel_name, location_kind)
QUANTITY_SPECS = (
    ('TangentialVelocity',  'VertMix::VertMixImplicit',          'edge_layer'),
    ('KineticEnergyCell',   'VertMix::VertMixImplicit',          'cell_layer'),
    ('VelocityDivCell',     'VertMix::VertMixImplicit',          'cell_layer'),
    ('GradRichNum',         'VertMix::computeVertMix',           'cell_iface'),
    ('GradRichNumSmoothed', 'VertMix::computeVertMix',           'cell_iface'),
    ('VertDiff',            'VertMix::computeVertMix',           'cell_iface'),
    ('VertVisc',            'VertMix::computeVertMix',           'cell_iface'),
    ('NormalVelocity',      'VertMix::applyVelVertMixImplicit',  'edge_layer'),
    ('Temperature',         'VertMix::applyTracerVertMixImplicit', 'cell_layer'),
    ('Salinity',            'VertMix::applyTracerVertMixImplicit', 'cell_layer'),
)
QUANTITIES = tuple(q[0] for q in QUANTITY_SPECS)
KERNEL_OF = {q: k for q, k, _ in QUANTITY_SPECS}
LOC_OF = {q: l for q, _, l in QUANTITY_SPECS}

UNIFORM_CAP = 16.0
NEAR_ZERO_FLOOR = 1e-25


def digits_vec(ref_hi, abs_err, rel_err, cand_finite, cap=UNIFORM_CAP):
    """Vectorised precise decimal digits. All arrays float64 of the same shape; cand_finite is bool."""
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
