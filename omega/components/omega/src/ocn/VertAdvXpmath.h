#ifndef OMEGA_VERTADV_XPMATH_H
#define OMEGA_VERTADV_XPMATH_H
//===-- ocn/VertAdvXpmath.h - VertAdv kernels in xpmath ---------*- C++ -*-===//
//
/// \file
/// \brief VertAdv kernel arithmetic templated on Scalar
///
/// Core arithmetic helpers for Omega's VertAdv kernels
/// (computeVerticalPseudoVelocityImpl, computePseudoThicknessVAdvTend,
/// computeVelocityVAdvTend, computeVerticalFluxes, computeStdVAdvTend, and
/// computeFCTVAdvTend), templated on a Scalar type so the exact same algorithm
/// can be instantiated with xp::FloatFloat, xp::FloatFloatFast, double, or
/// long double (IEEE binary128 on aarch64). Inputs are stored doubles converted
/// on load, and outputs are rounded back to double once on store. Needs only
/// the Kokkos-free xp/ headers and the tier macro OMEGA_XPMATH_TIER_FF or
/// OMEGA_XPMATH_TIER_FF_FAST.
//
//===----------------------------------------------------------------------===//

#include <cmath>
#include <cstdint>
#include <cstring>
#include <xp/ff_fast.hpp>
#include <xp/ff_math.hpp>

namespace OMEGA {
namespace VertAdvXp {

#if defined(OMEGA_XPMATH_TIER_FF_FAST)
using VertAdvCompute = xp::FloatFloatFast;
#else
using VertAdvCompute = xp::FloatFloat;
#endif

namespace detail {

XPMATH_INLINE_FUNCTION uint64_t doubleToBits(double D) {
#if defined(__CUDA_ARCH__)
   return static_cast<uint64_t>(__double_as_longlong(D));
#else
   uint64_t U;
   std::memcpy(&U, &D, sizeof(U));
   return U;
#endif
}

XPMATH_INLINE_FUNCTION double bitsToDouble(uint64_t U) {
#if defined(__CUDA_ARCH__)
   return __longlong_as_double(static_cast<long long>(U));
#else
   double D;
   std::memcpy(&D, &U, sizeof(D));
   return D;
#endif
}

XPMATH_INLINE_FUNCTION uint32_t floatToBits(float F) {
#if defined(__CUDA_ARCH__)
   return __float_as_uint(F);
#else
   uint32_t U;
   std::memcpy(&U, &F, sizeof(U));
   return U;
#endif
}

XPMATH_INLINE_FUNCTION float bitsToFloat(uint32_t U) {
#if defined(__CUDA_ARCH__)
   return __uint_as_float(U);
#else
   float F;
   std::memcpy(&F, &U, sizeof(F));
   return F;
#endif
}

/// Bit-exact FP64-free conversion from double to float-float (hi, lo).
template <class FF>
XPMATH_INLINE_FUNCTION FF fromDoubleBitExact(double D) {
   const uint64_t U      = doubleToBits(D);
   const uint32_t Sign32 = static_cast<uint32_t>(U >> 32) & 0x80000000u;
   if ((U << 1) == 0ull) {
      return FF(bitsToFloat(Sign32), 0.0f);
   }
   const uint32_t Exp = static_cast<uint32_t>((U >> 52) & 0x7FFu);
   if (Exp >= 950u && Exp <= 1149u) {
      const uint32_t Rem   = static_cast<uint32_t>(U & 0x1FFFFFFFull);
      const uint32_t Lsb   = static_cast<uint32_t>((U >> 29) & 1ull);
      const uint32_t Carry = (Rem + Lsb > 0x10000000u) ? 1u : 0u;
      const uint32_t HiBits =
          Sign32 | ((((Exp - 896u) << 23) +
                     static_cast<uint32_t>((U >> 29) & 0x7FFFFFu)) +
                    Carry);
      int32_t SRem =
          static_cast<int32_t>(Rem) - static_cast<int32_t>(Carry << 29);
      if (Sign32)
         SRem = -SRem;
      const float Hi = bitsToFloat(HiBits);
      float Lo       = 0.0f;
      if (SRem != 0) {
#if defined(__CUDA_ARCH__)
         const float LoF = __int2float_rn(SRem);
#else
         const float LoF = static_cast<float>(SRem);
#endif
         const uint32_t LoBits =
             floatToBits(LoF) +
             (static_cast<uint32_t>(static_cast<int32_t>(Exp) - 1075) << 23);
         Lo = bitsToFloat(LoBits);
      }
      return FF(Hi, Lo);
   }
   return FF(D);
}

/// Bit-exact FP64-free conversion from canonical float-float (hi, lo) to double.
template <class FF>
XPMATH_INLINE_FUNCTION double toDoubleBitExact(FF F) {
   const uint32_t H  = floatToBits(F.hi);
   const uint32_t L  = floatToBits(F.lo);
   const uint32_t Eh = (H >> 23) & 0xFFu;
   const uint32_t El = (L >> 23) & 0xFFu;
   if ((L << 1) == 0u) {
      if ((H << 1) == 0u) {
         return bitsToDouble(static_cast<uint64_t>(H & L & 0x80000000u) << 32);
      }
      if (Eh != 0u && Eh != 255u) {
         return bitsToDouble((static_cast<uint64_t>(H & 0x80000000u) << 32) |
                             (static_cast<uint64_t>(Eh + 896u) << 52) |
                             (static_cast<uint64_t>(H & 0x7FFFFFu) << 29));
      }
   } else if (Eh != 0u && Eh != 255u && El != 0u && El != 255u) {
      const int32_t DExp = static_cast<int32_t>(Eh) - static_cast<int32_t>(El);
      if (DExp >= 24) {
         const uint64_t Sign64 = static_cast<uint64_t>(H & 0x80000000u) << 32;
         const bool SameSign   = ((H ^ L) & 0x80000000u) == 0u;
         if (DExp <= 29) {
            uint64_t Mh =
                (1ull << 52) | (static_cast<uint64_t>(H & 0x7FFFFFu) << 29);
            const uint64_t Ml =
                ((1ull << 23) | static_cast<uint64_t>(L & 0x7FFFFFu))
                << (29 - DExp);
            uint32_t EOut = Eh + 896u;
            if (SameSign) {
               Mh += Ml;
            } else {
               Mh -= Ml;
               if (Mh < (1ull << 52)) {
                  Mh <<= 1;
                  EOut -= 1u;
               }
            }
            return bitsToDouble(Sign64 | (static_cast<uint64_t>(EOut) << 52) |
                                (Mh & 0xFFFFFFFFFFFFFull));
         } else if (DExp <= 54) {
            const uint32_t Sh = static_cast<uint32_t>(DExp - 29);
            uint64_t Mh =
                (1ull << 52) | (static_cast<uint64_t>(H & 0x7FFFFFu) << 29);
            const uint64_t MlFull =
                (1ull << 23) | static_cast<uint64_t>(L & 0x7FFFFFu);
            uint32_t EOut = Eh + 896u;
            if (SameSign) {
               const uint64_t Q    = MlFull >> Sh;
               const uint64_t R    = MlFull & ((1ull << Sh) - 1ull);
               const uint64_t Half = 1ull << (Sh - 1u);
               const uint64_t Inc =
                   (R > Half || (R == Half && (Q & 1ull))) ? 1ull : 0ull;
               Mh += Q + Inc;
            } else if (Mh == (1ull << 52)) {
               Mh = 1ull << 53;
               EOut -= 1u;
               if (Sh == 1u) {
                  Mh -= MlFull;
               } else {
                  const uint32_t Sh2   = Sh - 1u;
                  const uint64_t Q     = MlFull >> Sh2;
                  const uint64_t R     = MlFull & ((1ull << Sh2) - 1ull);
                  const uint64_t Half2 = 1ull << (Sh2 - 1u);
                  const uint64_t Res   = Mh - Q;
                  const uint64_t Dec =
                      (R > Half2 || (R == Half2 && (Res & 1ull))) ? 1ull : 0ull;
                  Mh = Res - Dec;
                  if (Mh == (1ull << 53)) {
                     Mh >>= 1;
                     EOut += 1u;
                  }
               }
            } else {
               const uint64_t Q    = MlFull >> Sh;
               const uint64_t R    = MlFull & ((1ull << Sh) - 1ull);
               const uint64_t Half = 1ull << (Sh - 1u);
               const uint64_t Res  = Mh - Q;
               const uint64_t Dec =
                   (R > Half || (R == Half && (Res & 1ull))) ? 1ull : 0ull;
               Mh = Res - Dec;
            }
            return bitsToDouble(Sign64 | (static_cast<uint64_t>(EOut) << 52) |
                                (Mh & 0xFFFFFFFFFFFFFull));
         } else {
            return bitsToDouble(Sign64 |
                                (static_cast<uint64_t>(Eh + 896u) << 52) |
                                (static_cast<uint64_t>(H & 0x7FFFFFu) << 29));
         }
      }
   }
   return static_cast<double>(F.hi) + static_cast<double>(F.lo);
}

} // namespace detail

/// Convert stored double to Scalar (FP64-free bit-exact path for float-float)
template <class Scalar> XPMATH_INLINE_FUNCTION Scalar fromDouble(double X) {
   return static_cast<Scalar>(X);
}

template <>
XPMATH_INLINE_FUNCTION xp::FloatFloat fromDouble<xp::FloatFloat>(double X) {
   return detail::fromDoubleBitExact<xp::FloatFloat>(X);
}

template <>
XPMATH_INLINE_FUNCTION xp::FloatFloatFast
fromDouble<xp::FloatFloatFast>(double X) {
   return detail::fromDoubleBitExact<xp::FloatFloatFast>(X);
}

/// Convert Scalar to double (FP64-free bit-exact path for float-float)
template <class Scalar> XPMATH_INLINE_FUNCTION double toDouble(Scalar X) {
   return static_cast<double>(X);
}

template <>
XPMATH_INLINE_FUNCTION double toDouble<xp::FloatFloat>(xp::FloatFloat X) {
   return detail::toDoubleBitExact<xp::FloatFloat>(X);
}

template <>
XPMATH_INLINE_FUNCTION double
toDouble<xp::FloatFloatFast>(xp::FloatFloatFast X) {
   return detail::toDoubleBitExact<xp::FloatFloatFast>(X);
}

/// Exact scaling by a power-of-two float (0.25f, 0.5f, 2.0f, 4.0f)
template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar scalePow2(Scalar X, float P2) {
   return X * Scalar(P2);
}

template <>
XPMATH_INLINE_FUNCTION xp::FloatFloat
scalePow2<xp::FloatFloat>(xp::FloatFloat X, float P2) {
   return xp::FloatFloat(X.hi * P2, X.lo * P2);
}

template <>
XPMATH_INLINE_FUNCTION xp::FloatFloatFast
scalePow2<xp::FloatFloatFast>(xp::FloatFloatFast X, float P2) {
   return xp::FloatFloatFast(X.hi * P2, X.lo * P2);
}

/// Reciprocal 1 / X in Scalar precision
template <class Scalar> XPMATH_INLINE_FUNCTION Scalar invScalar(double X) {
   return Scalar(1.0f) / fromDouble<Scalar>(X);
}

template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar xpMax(Scalar A, Scalar B) {
   return (A < B) ? B : A;
}

template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar xpMin(Scalar A, Scalar B) {
   return (B < A) ? B : A;
}

template <class Scalar> XPMATH_INLINE_FUNCTION Scalar xpAbs(Scalar A) {
   return (A < Scalar(0.0f)) ? -A : A;
}

//------------------------------------------------------------------------------
// 1. computeVerticalPseudoVelocityImpl helpers
//------------------------------------------------------------------------------
template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar divHUTerm(double DvEdge, double EdgeSignOnCell,
                                        double FluxPseudoThickEdge,
                                        double NormalVelocity,
                                        Scalar InvAreaCell) {
   return fromDouble<Scalar>(DvEdge) * fromDouble<Scalar>(EdgeSignOnCell) *
          fromDouble<Scalar>(FluxPseudoThickEdge) *
          fromDouble<Scalar>(NormalVelocity) * InvAreaCell;
}

template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar aleTerm(double PseudoThickTarget,
                                      double PseudoThickness, Scalar Dt) {
   return (fromDouble<Scalar>(PseudoThickTarget) -
           fromDouble<Scalar>(PseudoThickness)) /
          Dt;
}

//------------------------------------------------------------------------------
// 2. computePseudoThicknessVAdvTend helper
//------------------------------------------------------------------------------
template <class Scalar>
XPMATH_INLINE_FUNCTION double
pseudoThicknessVAdvTendUpdate(double ThickTend, double TotVertTransVelKp1,
                              double TotVertTransVelK) {
   const Scalar Res = fromDouble<Scalar>(ThickTend) +
                      (fromDouble<Scalar>(TotVertTransVelKp1) -
                       fromDouble<Scalar>(TotVertTransVelK));
   return toDouble(Res);
}

//------------------------------------------------------------------------------
// 3. computeVelocityVAdvTend helpers
//------------------------------------------------------------------------------
template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar wDuDzEdge(double TotVertVelC1,
                                        double TotVertVelC2, double VelKm1,
                                        double VelK, double ThickKm1,
                                        double ThickK) {
   const Scalar WAvg = scalePow2(fromDouble<Scalar>(TotVertVelC1) +
                                     fromDouble<Scalar>(TotVertVelC2),
                                 0.5f);
   const Scalar HAvg = scalePow2(
       fromDouble<Scalar>(ThickKm1) + fromDouble<Scalar>(ThickK), 0.5f);
   return WAvg * (fromDouble<Scalar>(VelKm1) - fromDouble<Scalar>(VelK)) / HAvg;
}

template <class Scalar>
XPMATH_INLINE_FUNCTION double velVAdvTendUpdate(double VelTend, double EdgeMask,
                                                Scalar WDuDzK,
                                                Scalar WDuDzKp1) {
   const Scalar Res =
       fromDouble<Scalar>(VelTend) -
       fromDouble<Scalar>(EdgeMask) * scalePow2(WDuDzK + WDuDzKp1, 0.5f);
   return toDouble(Res);
}

//------------------------------------------------------------------------------
// 4. computeVerticalFluxes helpers
//------------------------------------------------------------------------------
template <class Scalar>
XPMATH_INLINE_FUNCTION double vertFluxSecond(double TotVertTransVel,
                                             double ThickKm1, double ThickK,
                                             double TracerKm1, double TracerK) {
   const Scalar HKm1 = fromDouble<Scalar>(ThickKm1);
   const Scalar HK   = fromDouble<Scalar>(ThickK);
   const Scalar InvPseudoThickSum = Scalar(1.0f) / (HKm1 + HK);
   const Scalar VerticalWeightK   = HKm1 * InvPseudoThickSum;
   const Scalar VerticalWeightKm1 = HK * InvPseudoThickSum;
   const Scalar Res =
       fromDouble<Scalar>(TotVertTransVel) *
       (VerticalWeightK * fromDouble<Scalar>(TracerK) +
        VerticalWeightKm1 * fromDouble<Scalar>(TracerKm1));
   return toDouble(Res);
}

template <class Scalar>
XPMATH_INLINE_FUNCTION double vertFluxThird(double TotVertTransVel,
                                            double Coef3rdOrder,
                                            double TracerKm2, double TracerKm1,
                                            double TracerK, double TracerKp1) {
   const Scalar W    = fromDouble<Scalar>(TotVertTransVel);
   const Scalar Tkm2 = fromDouble<Scalar>(TracerKm2);
   const Scalar Tkm1 = fromDouble<Scalar>(TracerKm1);
   const Scalar Tk   = fromDouble<Scalar>(TracerK);
   const Scalar Tkp1 = fromDouble<Scalar>(TracerKp1);
   const Scalar Res =
       (W * (Scalar(7.0f) * (Tk + Tkm1) - (Tkp1 + Tkm2)) -
        fromDouble<Scalar>(Coef3rdOrder) * xpAbs(W) *
            ((Tkp1 - Tkm2) - Scalar(3.0f) * (Tk - Tkm1))) /
       Scalar(12.0f);
   return toDouble(Res);
}

template <class Scalar>
XPMATH_INLINE_FUNCTION double vertFluxFourth(double TotVertTransVel,
                                             double TracerKm2, double TracerKm1,
                                             double TracerK, double TracerKp1) {
   const Scalar W    = fromDouble<Scalar>(TotVertTransVel);
   const Scalar Tkm2 = fromDouble<Scalar>(TracerKm2);
   const Scalar Tkm1 = fromDouble<Scalar>(TracerKm1);
   const Scalar Tk   = fromDouble<Scalar>(TracerK);
   const Scalar Tkp1 = fromDouble<Scalar>(TracerKp1);
   const Scalar Res =
       W * (Scalar(7.0f) * (Tk + Tkm1) - (Tkp1 + Tkm2)) / Scalar(12.0f);
   return toDouble(Res);
}

template <class Scalar>
XPMATH_INLINE_FUNCTION void vertFluxLowOrder(double TotVertTransVel,
                                             double TracerKm1, double TracerK,
                                             double HighFluxIn,
                                             double &LowFluxOut,
                                             double &HighFluxOut) {
   const Scalar Zero(0.0f);
   const Scalar W = fromDouble<Scalar>(TotVertTransVel);
   const Scalar Low =
       xpMin(Zero, W) * fromDouble<Scalar>(TracerKm1) +
       xpMax(Zero, W) * fromDouble<Scalar>(TracerK);
   LowFluxOut  = toDouble(Low);
   HighFluxOut = toDouble(fromDouble<Scalar>(HighFluxIn) - Low);
}

//------------------------------------------------------------------------------
// 5. computeStdVAdvTend helper
//------------------------------------------------------------------------------
template <class Scalar>
XPMATH_INLINE_FUNCTION double stdVAdvTendUpdate(double TracerTend,
                                                double VertFluxKp1,
                                                double VertFluxK) {
   const Scalar Res = fromDouble<Scalar>(TracerTend) +
                      (fromDouble<Scalar>(VertFluxKp1) -
                       fromDouble<Scalar>(VertFluxK));
   return toDouble(Res);
}

//------------------------------------------------------------------------------
// 6. computeFCTVAdvTend helpers
//------------------------------------------------------------------------------
template <class Scalar>
XPMATH_INLINE_FUNCTION void
fctLayerScaleFactors(double ProvThick, double TotVertTransVelKp1,
                     double TotVertTransVelK, double TracerK,
                     double TracerMinD, double TracerMaxD, double LowFluxKp1,
                     double LowFluxK, double HighFluxKp1, double HighFluxK,
                     Scalar Dt, Scalar Eps, Scalar &WorkTendOut,
                     Scalar &FlxInOut, Scalar &FlxOutOut) {
   const Scalar Zero(0.0f);
   const Scalar One(1.0f);
   const Scalar HProv = fromDouble<Scalar>(ProvThick);
   const Scalar InvNewProvThick =
       One / (HProv + Dt * (fromDouble<Scalar>(TotVertTransVelKp1) -
                            fromDouble<Scalar>(TotVertTransVelK)));
   const Scalar WorkTend =
       fromDouble<Scalar>(LowFluxKp1) - fromDouble<Scalar>(LowFluxK);
   const Scalar HFp1 = fromDouble<Scalar>(HighFluxKp1);
   const Scalar HF   = fromDouble<Scalar>(HighFluxK);
   const Scalar FlxIn  = xpMax(Zero, HFp1) - xpMin(Zero, HF);
   const Scalar FlxOut = xpMin(Zero, HFp1) - xpMax(Zero, HF);

   const Scalar TK = fromDouble<Scalar>(TracerK);
   const Scalar TH = TK * HProv;
   const Scalar TracerMinNew =
       (TH + Dt * (WorkTend + FlxOut)) * InvNewProvThick;
   const Scalar TracerMaxNew =
       (TH + Dt * (WorkTend + FlxIn)) * InvNewProvThick;
   const Scalar TracerUpwindNew = (TH + Dt * WorkTend) * InvNewProvThick;

   const Scalar TMax = fromDouble<Scalar>(TracerMaxD);
   const Scalar TMin = fromDouble<Scalar>(TracerMinD);

   Scalar ScaleFactor =
       (TMax - TracerUpwindNew) / (TracerMaxNew - TracerUpwindNew + Eps);
   FlxInOut = xpMin(One, xpMax(Zero, ScaleFactor));

   ScaleFactor =
       (TracerUpwindNew - TMin) / (TracerUpwindNew - TracerMinNew + Eps);
   FlxOutOut   = xpMin(One, xpMax(Zero, ScaleFactor));
   WorkTendOut = WorkTend;
}

template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar fctRescaledFlux(double HighFluxK, Scalar FlxOutK,
                                              Scalar FlxInKm1, Scalar FlxOutKm1,
                                              Scalar FlxInK) {
   const Scalar Zero(0.0f);
   const Scalar HF = fromDouble<Scalar>(HighFluxK);
   return xpMax(Zero, HF) * xpMin(FlxOutK, FlxInKm1) +
          xpMin(Zero, HF) * xpMin(FlxOutKm1, FlxInK);
}

template <class Scalar>
XPMATH_INLINE_FUNCTION double fctTendUpdate(double TracerTend, Scalar WorkTend,
                                            Scalar RescaledFluxKp1,
                                            Scalar RescaledFluxK) {
   const Scalar TotalTend = WorkTend + (RescaledFluxKp1 - RescaledFluxK);
   return toDouble(fromDouble<Scalar>(TracerTend) + TotalTend);
}

} // namespace VertAdvXp
} // namespace OMEGA

#endif // OMEGA_VERTADV_XPMATH_H
