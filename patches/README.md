# Patches against Omega

Applied on top of upstream Omega at the commit pinned in `../pins.env`
(`APPLY_PATCH=1 scripts/00_fetch_omega.sh`, or `git apply` by hand). Plain `git diff` output.

## 0001-xpmath-kernels.patch

One cumulative patch against Omega `d70bcaa`. It grows as kernel families are added. Today it covers the
TEOS-10 EOS kernels and the VertMix kernels. The earlier EOS-only patch is superseded by this one.

Optional float-float (xpmath `xp::FloatFloat` / `xp::FloatFloatFast`) arithmetic for the three TEOS-10 EOS
kernels (`Teos10Eos::operator()`, `Teos10Eos::calcSpecVolAndDerivsOnCells`,
`Teos10BruntVaisalaFreqSq::operator()`) and for the VertMix kernels (`src/ocn/VertMixXpmath.h` holds the
Scalar-templated helpers). Stored arrays stay double. Linear/Constant EOS, `Eos.cpp`, and the existing `Real`
code paths (used by KPPMix, EosTest, ...) are unchanged; the xpmath paths are compiled only with
`OMEGA_ENABLE_XPMATH=ON`.

```
cmake ... -DOMEGA_ENABLE_XPMATH=ON -DOMEGA_XPMATH_ROOT=<xpmath install> -DOMEGA_XPMATH_TIER=ff|ff_fast
```
Default OFF: the build is then the baseline (bitwise-identical 5- and 60-step QU240 final state, checked).
The xpmath install is an external dependency (only `include/xp/` is used); it is never copied into the tree.
`OMEGA_SINGLE_PRECISION` (and so the `OmegaLib_SP` test library) falls back to `Real`.

`src/ocn/EosXpmathCoeffs.inc` is generated: `scripts/gen_eos_xp_coeffs.py <Eos.h> <out.inc>`; check with
`scripts/gen_eos_xp_coeffs.py --check <Eos.h> <out.inc>`. Host test of the second polynomial copy:
`studies/eos_xp_test/build.sh`.
Licence: contains Omega/E3SM code; see the note in `../README.md`.
