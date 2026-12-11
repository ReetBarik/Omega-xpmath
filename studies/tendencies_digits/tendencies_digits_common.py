"""Shared definitions for the Tendencies precise-digits study.

Digits follow studies/vertmix_digits/vertmix_digits_common.py, with uniform cap 16.0:
    candidate non-finite                          -> 0 digits (counted, never dropped)
    |ref| < 1e-25 and |err| < 1e-25               -> 16.0 (both ~0: agreement)
    |err| == 0                                     -> 16.0
    ref == 0 (and err != 0)                        -> 0
    |err|/|ref| >= 1                               -> 0
    otherwise                                      -> min(-log10(|err|/|ref|), 16.0)
Error and ratio are formed in binary128 (long double on aarch64) by tendencies_digits_ref.
"""
import numpy as np

TYPES = ('double', 'ff', 'ff_fast')
TYPE_LABEL = {'double': 'FP64 (baseline)', 'ff': 'xp::ff', 'ff_fast': 'xp::ff_fast'}

QUANTITY_SPECS = (
    ('PseudoThicknessTend', 'computePseudoThicknessTendenciesOnly', 'cell_layer'),
    ('VelTend_PVHAdv',      'PotentialVortHAdvOnEdge',              'edge_layer'),
    ('VelTend_KEGrad',      'KEGradOnEdge',                         'edge_layer'),
    ('VelTend_Diff',        'VelocityDiffusionOnEdge',              'edge_layer'),
    ('VelTend_HyperDiff',   'VelocityHyperDiffOnEdge',              'edge_layer'),
    ('NormalVelocityTend',  'computeVelocityTendenciesOnly',        'edge_layer'),
    ('FCT_HProv',           'FCTProvisionaLayerThicknesses',        'cell_layer'),
    ('FCT_HProvInv',        'FCTProvisionaLayerThicknesses',        'cell_layer'),
    ('TracerTend_Temp',     'computeTracerTendenciesOnly',          'cell_layer'),
    ('TracerTend_Salt',     'computeTracerTendenciesOnly',          'cell_layer'),
    ('ProvTracer_Temp',     'Tend:ProvTracers',                     'cell_layer'),
    ('ProvTracer_Salt',     'Tend:ProvTracers',                     'cell_layer'),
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
    d[:] = np.minimum(lg, cap)
    d[~(rel_err < 1.0)] = 0.0
    d[ref_hi == 0.0] = 0.0
    d[abs_err == 0.0] = cap
    d[(np.abs(ref_hi) < NEAR_ZERO_FLOOR) & (abs_err < NEAR_ZERO_FLOOR)] = cap
    d[~cand_finite] = 0.0
    return d
