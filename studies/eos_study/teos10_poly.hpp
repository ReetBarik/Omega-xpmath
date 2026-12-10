// Standalone re-implementation of Omega's TEOS-10 75-term specific-volume
// polynomial (Roquet et al. 2015), templated on scalar type T.
//
// Source: components/omega/src/ocn/Eos.h (Omega checkout)
//   class Teos10Eos
//     normalization constants       lines 44-47  (SaNorm, CtNorm, DeltaS, PNorm)
//     Pa2Db                         GlobalConstants.h:119  (= 1.0e-4)
//     SS0                           GlobalConstants.h:107 -> pcd_const.h:89
//                                   (ocean_reference_salinity_teos10 = 35.16504)
//     calcNormPressure              lines 53-55
//     calcPCoeffs                   lines 104-221 (coefficients 110-183)
//     calcDelta                     lines 225-238
//     calcRefProfile                lines 242-253 (coefficients 243-248)
// The operation order is copied verbatim from Eos.h.
//
// Coefficients live in teos10_coeffs.inc as the exact decimal strings printed
// in Eos.h (each carries 11 significant digits), tagged with their Eos.h line.
#pragma once
#include <quadmath.h>
#include <cstdlib>
#include <cmath>
#include <xp/ff_math.hpp>
#include <xp/dd_math.hpp>

#include "teos10_coeffs.inc"

namespace teos {

using quad = __float128;

// ---- conversions ---------------------------------------------------------
// From a quad value (used with strtoflt128 of the printed decimal string, so
// no intermediate rounding to double): nearest representable value in T. For
// FF/DD this is the nearest two-term expansion (hi = RN(q), lo = RN(q-hi)).
template <class T> inline T fromQuad(quad q);
template <> inline float  fromQuad<float>(quad q)  { return (float)q; }
template <> inline double fromQuad<double>(quad q) { return (double)q; }
template <> inline quad   fromQuad<quad>(quad q)   { return q; }
template <> inline xp::FloatFloat fromQuad<xp::FloatFloat>(quad q) {
    float hi = (float)q;
    float lo = (float)(q - (quad)hi);
    return xp::FloatFloat(hi, lo);
}
template <> inline xp::DoubleDouble fromQuad<xp::DoubleDouble>(quad q) {
    double hi = (double)q;
    double lo = (double)(q - (quad)hi);
    return xp::DoubleDouble(hi, lo);
}
// From a double (the coefficient as Omega's `constexpr Real` would hold it
// when Real = double). FF/DD use the xp (double) constructor which splits
// the double exactly (DD: lo = 0).
template <class T> inline T fromDouble(double d) { return T(d); }
template <> inline quad fromDouble<quad>(double d) { return (quad)d; }
template <> inline float fromDouble<float>(double d) { return (float)d; }
template <> inline double fromDouble<double>(double d) { return d; }
template <> inline xp::DoubleDouble fromDouble<xp::DoubleDouble>(double d) {
    return xp::DoubleDouble(d, 0.0);
}

template <class T> inline T xsqrt(T x) { return sqrt(x); }  // ADL: xp::sqrt
template <> inline float  xsqrt<float>(float x)   { return sqrtf(x); }
template <> inline double xsqrt<double>(double x) { return std::sqrt(x); }
template <> inline quad   xsqrt<quad>(quad x)     { return sqrtq(x); }

enum class CoefMode { Decimal, Double };
// Decimal: constants are the nearest T-representable value to the printed
//          decimal string (quad-parsed). Normalization constants are computed
//          exactly in quad, then rounded to T.
// Double : every constant is first rounded to double (as Omega's constexpr
//          Real, Real=double) and then converted to T.

template <class T> struct Teos10 {
    // 3-D polynomial coefficients
#define X(n, s) T n;
    TEOS10_V3D_COEFFS(X)
#undef X
    // reference profile coefficients (named V00..V05, no clash with V000...)
#define X(n, s) T n;
    TEOS10_V1D_COEFFS(X)
#undef X
    T SaNorm, CtNorm, DeltaS, PNorm, Pa2Db;

    explicit Teos10(CoefMode mode) {
        auto mk = [&](const char *s) -> T {
            return mode == CoefMode::Decimal ? fromQuad<T>(strtoflt128(s, nullptr))
                                             : fromDouble<T>(strtod(s, nullptr));
        };
#define X(n, s) n = mk(s);
        TEOS10_V3D_COEFFS(X)
        TEOS10_V1D_COEFFS(X)
#undef X
        if (mode == CoefMode::Decimal) {
            quad ss0 = strtoflt128("35.16504", nullptr);
            SaNorm   = fromQuad<T>(quad(40) * ss0 / quad(35));
        } else {
            constexpr double SS0d = 35.16504;
            SaNorm                = fromDouble<T>(40.0 * SS0d / 35.0);
        }
        CtNorm = mk("4.0e+01");
        DeltaS = mk("2.4e+01");
        PNorm  = mk("1.0e-04");
        Pa2Db  = mk("1.0e-04");
    }

    // Eos.h calcNormPressure (lines 53-55)
    T calcNormPressure(T P) const { return P * Pa2Db * PNorm; }

    // Eos.h calcPCoeffs (lines 104-221)
    void calcPCoeffs(T (&SpecVolPCoeffs)[6], T Ct, T Sa) const {
        T Ss = xsqrt<T>((Sa + DeltaS) / SaNorm);
        T Tt = Ct / CtNorm;

        SpecVolPCoeffs[5] = V005;
        SpecVolPCoeffs[4] = V014 * Tt + V104 * Ss + V004;
        SpecVolPCoeffs[3] =
            (V023 * Tt + V113 * Ss + V013) * Tt + (V203 * Ss + V103) * Ss + V003;
        SpecVolPCoeffs[2] = (((V042 * Tt + V132 * Ss + V032) * Tt +
                              (V222 * Ss + V122) * Ss + V022) *
                                 Tt +
                             ((V312 * Ss + V212) * Ss + V112) * Ss + V012) *
                                Tt +
                            (((V402 * Ss + V302) * Ss + V202) * Ss + V102) * Ss +
                            V002;
        SpecVolPCoeffs[1] =
            ((((V051 * Tt + V141 * Ss + V041) * Tt + (V231 * Ss + V131) * Ss +
               V031) *
                  Tt +
              ((V321 * Ss + V221) * Ss + V121) * Ss + V021) *
                 Tt +
             (((V411 * Ss + V311) * Ss + V211) * Ss + V111) * Ss + V011) *
                Tt +
            ((((V501 * Ss + V401) * Ss + V301) * Ss + V201) * Ss + V101) * Ss +
            V001;
        SpecVolPCoeffs[0] =
            (((((V060 * Tt + V150 * Ss + V050) * Tt + (V240 * Ss + V140) * Ss +
                V040) *
                   Tt +
               ((V330 * Ss + V230) * Ss + V130) * Ss + V030) *
                  Tt +
              (((V420 * Ss + V320) * Ss + V220) * Ss + V120) * Ss + V020) *
                 Tt +
             ((((V510 * Ss + V410) * Ss + V310) * Ss + V210) * Ss + V110) * Ss +
             V010) *
                Tt +
            (((((V600 * Ss + V500) * Ss + V400) * Ss + V300) * Ss + V200) * Ss +
             V100) *
                Ss +
            V000;
    }

    // Eos.h calcDelta (lines 225-238)
    T calcDelta(const T (&SpecVolPCoeffs)[6], T Pp) const {
        T Delta = ((((SpecVolPCoeffs[5] * Pp + SpecVolPCoeffs[4]) * Pp +
                     SpecVolPCoeffs[3]) *
                        Pp +
                    SpecVolPCoeffs[2]) *
                       Pp +
                   SpecVolPCoeffs[1]) *
                      Pp +
                  SpecVolPCoeffs[0];
        return Delta;
    }

    // Eos.h calcRefProfile (lines 242-253)
    T calcRefProfile(T Pp) const {
        T V0 = (((((V05 * Pp + V04) * Pp + V03) * Pp + V02) * Pp + V01) * Pp +
                V00) *
               Pp;
        return V0;
    }

    // Eos.h operator() (lines 88-91): specific volume [m3/kg]
    T specVol(T Ct, T Sa, T P) const {
        T c[6];
        calcPCoeffs(c, Ct, Sa);
        T Pp = calcNormPressure(P);
        return calcRefProfile(Pp) + calcDelta(c, Pp);
    }
};

// to quad for error measurement
inline quad toQuad(float x) { return (quad)x; }
inline quad toQuad(double x) { return (quad)x; }
inline quad toQuad(quad x) { return x; }
inline quad toQuad(xp::FloatFloat x) { return (quad)x.hi + (quad)x.lo; }
inline quad toQuad(xp::DoubleDouble x) { return (quad)x.hi + (quad)x.lo; }

} // namespace teos
