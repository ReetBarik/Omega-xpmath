#ifndef OMEGA_EOS_XPMATH_H
#define OMEGA_EOS_XPMATH_H
//===-- ocn/EosXpmath.h - TEOS-10 in xpmath float-float ---*- C++ -*-===//
//
/// \file
/// \brief TEOS-10 EOS arithmetic in xpmath float-float
///
/// A second copy of the TEOS-10 polynomial helpers of Eos.h (same operation
/// order) that computes in xp::FloatFloat or xp::FloatFloatFast. Inputs are
/// doubles converted once on load, results are rounded back to double once on
/// store; coefficients are float-float pairs from EosXpmathCoeffs.inc. Only
/// the three TEOS-10 kernels call this; the Real helpers in Eos.h are
/// unchanged. Needs only the Kokkos-free xp/ headers and the tier macro
/// OMEGA_XPMATH_TIER_FF or OMEGA_XPMATH_TIER_FF_FAST.
//
//===----------------------------------------------------------------------===//

#include <xp/ff_fast.hpp>
#include <xp/ff_math.hpp>

namespace OMEGA {
namespace EosXp {

#if defined(OMEGA_XPMATH_TIER_FF_FAST)
using EosCompute = xp::FloatFloatFast;
#else
using EosCompute = xp::FloatFloat;
#endif

// Coefficient pairs: V000_h, V000_l, ... (see EosXpmathCoeffs.inc)
#define X(n, h, l)                                                             \
   inline constexpr float n##_h = h;                                           \
   inline constexpr float n##_l = l;
#include "EosXpmathCoeffs.inc"
#undef X
#define XC(n) T(n##_h, n##_l)

/// Convert a double to / from float-float; hi + lo is exact in double
template <class T> XPMATH_INLINE_FUNCTION double toDouble(T F) {
   return static_cast<double>(F.hi) + static_cast<double>(F.lo);
}

template <class T> XPMATH_INLINE_FUNCTION T calcNormPressure(T P) {
   return P * XC(Pa2Db) * XC(PNorm);
}

/// Specific volume pressure-polynomial coefficients (Teos10Eos::calcPCoeffs)
template <class T>
XPMATH_INLINE_FUNCTION void calcPCoeffs(T (&SpecVolPCoeffs)[6], T Ss, T Tt) {
   SpecVolPCoeffs[5] = XC(V005);
   SpecVolPCoeffs[4] = XC(V014) * Tt + XC(V104) * Ss + XC(V004);
   SpecVolPCoeffs[3] = (XC(V023) * Tt + XC(V113) * Ss + XC(V013)) * Tt +
                       (XC(V203) * Ss + XC(V103)) * Ss + XC(V003);
   SpecVolPCoeffs[2] =
       (((XC(V042) * Tt + XC(V132) * Ss + XC(V032)) * Tt +
         (XC(V222) * Ss + XC(V122)) * Ss + XC(V022)) *
            Tt +
        ((XC(V312) * Ss + XC(V212)) * Ss + XC(V112)) * Ss + XC(V012)) *
           Tt +
       (((XC(V402) * Ss + XC(V302)) * Ss + XC(V202)) * Ss + XC(V102)) * Ss +
       XC(V002);
   SpecVolPCoeffs[1] =
       ((((XC(V051) * Tt + XC(V141) * Ss + XC(V041)) * Tt +
          (XC(V231) * Ss + XC(V131)) * Ss + XC(V031)) *
             Tt +
         ((XC(V321) * Ss + XC(V221)) * Ss + XC(V121)) * Ss + XC(V021)) *
            Tt +
        (((XC(V411) * Ss + XC(V311)) * Ss + XC(V211)) * Ss + XC(V111)) * Ss +
        XC(V011)) *
           Tt +
       ((((XC(V501) * Ss + XC(V401)) * Ss + XC(V301)) * Ss + XC(V201)) * Ss +
        XC(V101)) *
           Ss +
       XC(V001);
   SpecVolPCoeffs[0] =
       (((((XC(V060) * Tt + XC(V150) * Ss + XC(V050)) * Tt +
           (XC(V240) * Ss + XC(V140)) * Ss + XC(V040)) *
              Tt +
          ((XC(V330) * Ss + XC(V230)) * Ss + XC(V130)) * Ss + XC(V030)) *
             Tt +
         (((XC(V420) * Ss + XC(V320)) * Ss + XC(V220)) * Ss + XC(V120)) * Ss +
         XC(V020)) *
            Tt +
        ((((XC(V510) * Ss + XC(V410)) * Ss + XC(V310)) * Ss + XC(V210)) * Ss +
         XC(V110)) *
            Ss +
        XC(V010)) *
           Tt +
       (((((XC(V600) * Ss + XC(V500)) * Ss + XC(V400)) * Ss + XC(V300)) * Ss +
         XC(V200)) *
            Ss +
        XC(V100)) *
           Ss +
       XC(V000);
}

/// Teos10Eos::calcPCoeffsDTt
template <class T>
XPMATH_INLINE_FUNCTION void calcPCoeffsDTt(T (&DTtPCoeffs)[5], T Ss, T Tt) {
   DTtPCoeffs[4] = XC(A004);
   DTtPCoeffs[3] = XC(A013) * Tt + XC(A103) * Ss + XC(A003);
   DTtPCoeffs[2] = ((XC(A032) * Tt + XC(A122) * Ss + XC(A022)) * Tt +
                    (XC(A212) * Ss + XC(A112)) * Ss + XC(A012)) *
                       Tt +
                   ((XC(A302) * Ss + XC(A202)) * Ss + XC(A102)) * Ss + XC(A002);
   DTtPCoeffs[1] = (((XC(A041) * Tt + XC(A131) * Ss + XC(A031)) * Tt +
                     (XC(A221) * Ss + XC(A121)) * Ss + XC(A021)) *
                        Tt +
                    ((XC(A311) * Ss + XC(A211)) * Ss + XC(A111)) * Ss + XC(A011)) *
                       Tt +
                   (((XC(A401) * Ss + XC(A301)) * Ss + XC(A201)) * Ss + XC(A101)) *
                       Ss +
                   XC(A001);
   DTtPCoeffs[0] =
       ((((XC(A050) * Tt + XC(A140) * Ss + XC(A040)) * Tt +
          (XC(A230) * Ss + XC(A130)) * Ss + XC(A030)) *
             Tt +
         ((XC(A320) * Ss + XC(A220)) * Ss + XC(A120)) * Ss + XC(A020)) *
            Tt +
        (((XC(A410) * Ss + XC(A310)) * Ss + XC(A210)) * Ss + XC(A110)) * Ss +
        XC(A010)) *
           Tt +
       ((((XC(A500) * Ss + XC(A400)) * Ss + XC(A300)) * Ss + XC(A200)) * Ss +
        XC(A100)) *
           Ss +
       XC(A000);
}

/// Teos10Eos::calcPCoeffsDSs
template <class T>
XPMATH_INLINE_FUNCTION void calcPCoeffsDSs(T (&DSsPCoeffs)[5], T Ss, T Tt) {
   DSsPCoeffs[4] = XC(B004);
   DSsPCoeffs[3] = XC(B013) * Tt + XC(B103) * Ss + XC(B003);
   DSsPCoeffs[2] = ((XC(B032) * Tt + XC(B122) * Ss + XC(B022)) * Tt +
                    (XC(B212) * Ss + XC(B112)) * Ss + XC(B012)) *
                       Tt +
                   ((XC(B302) * Ss + XC(B202)) * Ss + XC(B102)) * Ss + XC(B002);
   DSsPCoeffs[1] = (((XC(B041) * Tt + XC(B131) * Ss + XC(B031)) * Tt +
                     (XC(B221) * Ss + XC(B121)) * Ss + XC(B021)) *
                        Tt +
                    ((XC(B311) * Ss + XC(B211)) * Ss + XC(B111)) * Ss + XC(B011)) *
                       Tt +
                   (((XC(B401) * Ss + XC(B301)) * Ss + XC(B201)) * Ss + XC(B101)) *
                       Ss +
                   XC(B001);
   DSsPCoeffs[0] =
       ((((XC(B050) * Tt + XC(B140) * Ss + XC(B040)) * Tt +
          (XC(B230) * Ss + XC(B130)) * Ss + XC(B030)) *
             Tt +
         ((XC(B320) * Ss + XC(B220)) * Ss + XC(B120)) * Ss + XC(B020)) *
            Tt +
        (((XC(B410) * Ss + XC(B310)) * Ss + XC(B210)) * Ss + XC(B110)) * Ss +
        XC(B010)) *
           Tt +
       ((((XC(B500) * Ss + XC(B400)) * Ss + XC(B300)) * Ss + XC(B200)) * Ss +
        XC(B100)) *
           Ss +
       XC(B000);
}

/// Teos10Eos::calcDelta
template <class T>
XPMATH_INLINE_FUNCTION T calcDelta(const T (&C6)[6], T Pp) {
   return ((((C6[5] * Pp + C6[4]) * Pp + C6[3]) * Pp + C6[2]) * Pp + C6[1]) *
              Pp +
          C6[0];
}

/// Teos10Eos::calcRefProfile
template <class T> XPMATH_INLINE_FUNCTION T calcRefProfile(T Pp) {
   return (((((XC(V05) * Pp + XC(V04)) * Pp + XC(V03)) * Pp + XC(V02)) * Pp +
            XC(V01)) *
               Pp +
           XC(V00)) *
          Pp;
}

/// Teos10Eos::calcDeltaDeriv
template <class T>
XPMATH_INLINE_FUNCTION T calcDeltaDeriv(const T (&C5)[5], T Pp) {
   return (((C5[4] * Pp + C5[3]) * Pp + C5[2]) * Pp + C5[1]) * Pp + C5[0];
}

/// Teos10Eos::calcDeltaDPp
template <class T>
XPMATH_INLINE_FUNCTION T calcDeltaDPp(const T (&C6)[6], T Pp) {
   return (((T(5.0f) * C6[5] * Pp + T(4.0f) * C6[4]) * Pp + T(3.0f) * C6[3]) *
               Pp +
           T(2.0f) * C6[2]) *
              Pp +
          C6[1];
}

/// Teos10Eos::calcRefProfileDPp
template <class T> XPMATH_INLINE_FUNCTION T calcRefProfileDPp(T Pp) {
   return (((((T(6.0f) * XC(V05) * Pp + T(5.0f) * XC(V04)) * Pp +
              T(4.0f) * XC(V03)) *
                 Pp +
             T(3.0f) * XC(V02)) *
                Pp +
            T(2.0f) * XC(V01)) *
               Pp +
           XC(V00));
}

/// Normalized salinity and temperature of the polynomial
template <class T> XPMATH_INLINE_FUNCTION T calcSs(T Sa) {
   return xp::sqrt((Sa + XC(DeltaS)) / XC(SaNorm));
}
template <class T> XPMATH_INLINE_FUNCTION T calcTt(T Ct) {
   return Ct / XC(CtNorm);
}

/// Specific volume at (Ct, Sa, P), all float-float (Teos10Eos::operator())
template <class T> XPMATH_INLINE_FUNCTION T calcSpecVol(T Ct, T Sa, T P) {
   T Coeffs[6];
   calcPCoeffs(Coeffs, calcSs(Sa), calcTt(Ct));
   const T Pp = calcNormPressure(P);
   return calcRefProfile(Pp) + calcDelta(Coeffs, Pp);
}

/// Specific volume and its three derivatives, all float-float
/// (Teos10Eos::calcSpecVolAndDerivsAtPoint)
template <class T>
XPMATH_INLINE_FUNCTION void
calcSpecVolAndDerivs(T Ct, T Sa, T P, T &SpecVol, T &SpecVolDCt, T &SpecVolDSa,
                     T &SpecVolDP) {
   T SpecVolPCoeffs[6];
   T DTtPCoeffs[5];
   T DSsPCoeffs[5];

   const T Ss = calcSs(Sa);
   const T Tt = calcTt(Ct);
   const T Pp = calcNormPressure(P);

   calcPCoeffs(SpecVolPCoeffs, Ss, Tt);
   calcPCoeffsDTt(DTtPCoeffs, Ss, Tt);
   calcPCoeffsDSs(DSsPCoeffs, Ss, Tt);

   SpecVol = calcRefProfile(Pp) + calcDelta(SpecVolPCoeffs, Pp);
   SpecVolDCt = calcDeltaDeriv(DTtPCoeffs, Pp) / XC(CtNorm);
   SpecVolDSa = calcDeltaDeriv(DSsPCoeffs, Pp) * T(0.5f) / (XC(SaNorm) * Ss);
   SpecVolDP  = (calcRefProfileDPp(Pp) * XC(PNorm) +
                calcDeltaDPp(SpecVolPCoeffs, Pp) * XC(PNorm)) *
               XC(Pa2Db);
}

/// Thermal expansion coefficient (Teos10BruntVaisalaFreqSq::calcAlpha)
template <class T>
XPMATH_INLINE_FUNCTION T calcAlpha(T Sa, T Ct, T P, T Sp) {
   T DTtPCoeffs[5];
   calcPCoeffsDTt(DTtPCoeffs, calcSs(Sa), calcTt(Ct));
   return calcDeltaDeriv(DTtPCoeffs, calcNormPressure(P)) / (XC(CtNorm) * Sp);
}

/// Haline contraction coefficient (Teos10BruntVaisalaFreqSq::calcBeta)
template <class T>
XPMATH_INLINE_FUNCTION T calcBeta(T Sa, T Ct, T P, T Sp) {
   T DSsPCoeffs[5];
   const T Ss = calcSs(Sa);
   calcPCoeffsDSs(DSsPCoeffs, Ss, calcTt(Ct));
   return T(-0.5f) * calcDeltaDeriv(DSsPCoeffs, calcNormPressure(P)) /
          (XC(SaNorm) * Ss * Sp);
}

//--- double in / double out entry points used by the kernels in Eos.h -------

/// Specific volume; arguments and result are double
template <class T = EosCompute>
XPMATH_INLINE_FUNCTION double specVol(double Ct, double Sa, double P) {
   return toDouble(calcSpecVol(T(Ct), T(Sa), T(P)));
}

/// Specific volume and derivatives; arguments and results are double
template <class T = EosCompute>
XPMATH_INLINE_FUNCTION void
specVolAndDerivs(double Ct, double Sa, double P, double &SpecVol,
                 double &SpecVolDCt, double &SpecVolDSa, double &SpecVolDP) {
   T Sv, DCt, DSa, DP;
   calcSpecVolAndDerivs(T(Ct), T(Sa), T(P), Sv, DCt, DSa, DP);
   SpecVol    = toDouble(Sv);
   SpecVolDCt = toDouble(DCt);
   SpecVolDSa = toDouble(DSa);
   SpecVolDP  = toDouble(DP);
}

/// Squared Brunt-Vaisala frequency from interface values (averages, and the
/// differences DSa, DCt, DP between the two layers), all given as double
template <class T = EosCompute>
XPMATH_INLINE_FUNCTION double
bruntVaisalaFreqSq(double CtInt, double SaInt, double PInt, double SpInt,
                   double DSa, double DCt, double DP) {
   const T Sp = T(SpInt);
   const T Alpha = calcAlpha(T(SaInt), T(CtInt), T(PInt), Sp);
   const T Beta  = calcBeta(T(SaInt), T(CtInt), T(PInt), Sp);
   return toDouble(XC(GravSq) * (Beta * T(DSa) - Alpha * T(DCt)) /
                   (Sp * T(DP)));
}

#undef XC

} // namespace EosXp
} // namespace OMEGA
#endif
