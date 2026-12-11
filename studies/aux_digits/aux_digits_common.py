"""Shared definitions for the AuxiliaryState precise-digits study.

Digits follow studies/tendencies_digits/tendencies_digits_common.py, with uniform cap 16.0:
    candidate non-finite                          -> 0 digits (counted, never dropped)
    |ref| < 1e-25 and |err| < 1e-25               -> 16.0 (both ~0: agreement)
    |err| == 0                                     -> 16.0
    ref == 0 (and err != 0)                        -> 0
    |err|/|ref| >= 1                               -> 0
    otherwise                                      -> min(-log10(|err|/|ref|), 16.0)
Error and ratio are formed in binary128 (long double on aarch64) by aux_digits_ref.
"""
import numpy as np

TYPES = ('double', 'ff', 'ff_fast')
TYPE_LABEL = {'double': 'FP64 (baseline)', 'ff': 'xp::ff', 'ff_fast': 'xp::ff_fast'}

QUANTITY_SPECS = (
    ('MeanPseudoThickEdge',  'PseudoThicknessAuxVars::computeVarsOnEdge',  'edge_layer'),
    ('ProvPseudoThickness',  'PseudoThicknessAuxVars::computeVarsOnCells', 'cell_layer'),
    ('KineticEnergyCell',    'KineticAuxVars::computeVarsOnCell',          'cell_layer'),
    ('VelocityDivCell',      'KineticAuxVars::computeVarsOnCell',          'cell_layer'),
    ('RelVortVertex',        'VorticityAuxVars::computeVarsOnVertex',      'vertex_layer'),
    ('NormRelVortVertex',    'VorticityAuxVars::computeVarsOnVertex',      'vertex_layer'),
    ('NormPlanetVortVertex', 'VorticityAuxVars::computeVarsOnVertex',      'vertex_layer'),
    ('NormRelVortEdge',      'VorticityAuxVars::computeVarsOnEdge',        'edge_layer_full'),
    ('NormPlanetVortEdge',   'VorticityAuxVars::computeVarsOnEdge',        'edge_layer_full'),
    ('Del2Edge',             'VelocityDel2AuxVars::computeVarsOnEdge',     'edge_layer'),
    ('Del2DivCell',          'VelocityDel2AuxVars::computeVarsOnCell',     'cell_layer'),
    ('Del2RelVortVertex',    'VelocityDel2AuxVars::computeVarsOnVertex',   'vertex_layer'),
    ('Del2Tracer_Temp',      'TracerAuxVars::computeVarsOnCells',          'cell_layer'),
    ('Del2Tracer_Salt',      'TracerAuxVars::computeVarsOnCells',          'cell_layer'),
    ('DenMixLayerDepth',     'MixedLayerAuxVars::computeVarsOnCell',       'cell'),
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
