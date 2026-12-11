#ifndef OMEGA_TENDENCIES_XPMATH_H
#define OMEGA_TENDENCIES_XPMATH_H
//===-- ocn/TendenciesXpmath.h - Tendencies in xpmath float-float -*- C++ -*-===//
//
/// \file
/// \brief Tendency kernel arithmetic templated on Scalar
///
/// Core arithmetic helpers for Omega's Tendencies kernels
/// (computePseudoThicknessTendenciesOnly, computeVelocityTendenciesOnly,
/// computeTracerTendenciesOnly), templated on a Scalar type so the exact same
/// algorithm can be instantiated with xp::FloatFloat, xp::FloatFloatFast,
/// double, or long double (IEEE binary128 on aarch64). Inputs are stored
/// doubles converted on load, and outputs are rounded back to double once on
/// store. Needs only the Kokkos-free xp/ headers and the tier macro
/// OMEGA_XPMATH_TIER_FF or OMEGA_XPMATH_TIER_FF_FAST.
//
//===----------------------------------------------------------------------===//

#include <cmath>
#include <cstdint>
#include <cstring>
#include <xp/ff_fast.hpp>
#include <xp/ff_math.hpp>

namespace OMEGA {
namespace TendenciesXp {

#if defined(OMEGA_XPMATH_TIER_FF_FAST)
using TendenciesCompute = xp::FloatFloatFast;
#else
using TendenciesCompute = xp::FloatFloat;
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

/// Scalar sqrt dispatch
template <class Scalar> XPMATH_INLINE_FUNCTION Scalar xpSqrt(Scalar X);

template <> XPMATH_INLINE_FUNCTION double xpSqrt<double>(double X) {
#ifdef XPMATH_ON_DEVICE_CUDA_OR_HIP
   return ::sqrt(X);
#else
   return std::sqrt(X);
#endif
}

#ifndef __CUDACC__
template <>
XPMATH_INLINE_FUNCTION long double xpSqrt<long double>(long double X) {
   return std::sqrt(X);
}
#endif

template <>
XPMATH_INLINE_FUNCTION xp::FloatFloat xpSqrt<xp::FloatFloat>(xp::FloatFloat X) {
   return xp::sqrt(X);
}

template <>
XPMATH_INLINE_FUNCTION xp::FloatFloatFast
xpSqrt<xp::FloatFloatFast>(xp::FloatFloatFast X) {
   return xp::sqrt(X);
}

/// Scalar exp dispatch
template <class Scalar> XPMATH_INLINE_FUNCTION Scalar xpExp(Scalar X);

template <> XPMATH_INLINE_FUNCTION double xpExp<double>(double X) {
#ifdef XPMATH_ON_DEVICE_CUDA_OR_HIP
   return ::exp(X);
#else
   return std::exp(X);
#endif
}

#ifndef __CUDACC__
template <>
XPMATH_INLINE_FUNCTION long double xpExp<long double>(long double X) {
   return std::exp(X);
}
#endif

template <>
XPMATH_INLINE_FUNCTION xp::FloatFloat xpExp<xp::FloatFloat>(xp::FloatFloat X) {
   return xp::exp(X);
}

template <>
XPMATH_INLINE_FUNCTION xp::FloatFloatFast
xpExp<xp::FloatFloatFast>(xp::FloatFloatFast X) {
   return xp::exp(X);
}

template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar xpMax(Scalar A, Scalar B) {
   return (A < B) ? B : A;
}

template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar xpMin(Scalar A, Scalar B) {
   return (B < A) ? B : A;
}

template <class Scalar> XPMATH_INLINE_FUNCTION Scalar xpAbs(Scalar X) {
   return (X < Scalar(0.0f)) ? -X : X;
}

/// Returns +1 or -1 with the sign of X (matching std::copysign(1.0, X))
template <class Scalar> XPMATH_INLINE_FUNCTION Scalar xpSignOf(Scalar X) {
   return (X < Scalar(0.0f)) ? Scalar(-1.0f) : Scalar(1.0f);
}

//--- 1. computePseudoThicknessTendenciesOnly helpers ------------------------

/// Accumulate one edge contribution to pseudo-thickness flux divergence
template <class Scalar>
XPMATH_INLINE_FUNCTION void
pseudoThickFluxDivAccum(Scalar &DivTmp, double DvEdge, double EdgeSign,
                        double ThickFlux, double NormalVel,
                        Scalar InvAreaCell) {
   const Scalar Term = fromDouble<Scalar>(DvEdge) *
                       fromDouble<Scalar>(EdgeSign) *
                       fromDouble<Scalar>(ThickFlux) *
                       fromDouble<Scalar>(NormalVel) * InvAreaCell;
   DivTmp = DivTmp - Term;
}

/// Finalize pseudo-thickness flux divergence: Tend -= DivTmp
template <class Scalar>
XPMATH_INLINE_FUNCTION double pseudoThickFluxDivStore(double TendIn,
                                                      Scalar DivTmp) {
   return toDouble<Scalar>(fromDouble<Scalar>(TendIn) - DivTmp);
}

/// Surface freshwater + salt forcing for pseudo-thickness at KTop
template <class Scalar>
XPMATH_INLINE_FUNCTION double sfcThicknessForcingUpdate(
    double TendIn, double SnowFlux, double RainFlux, double EvapFlux,
    double SeaIceFwFlux, double IceRunoffFlux, double RiverRunoffFlux,
    double SeaIceSaltFlux, double RhoSwVal) {
   const Scalar Fw = fromDouble<Scalar>(SnowFlux) +
                     fromDouble<Scalar>(RainFlux) +
                     fromDouble<Scalar>(EvapFlux) +
                     fromDouble<Scalar>(SeaIceFwFlux) +
                     fromDouble<Scalar>(IceRunoffFlux) +
                     fromDouble<Scalar>(RiverRunoffFlux);
   const Scalar TendOut =
       fromDouble<Scalar>(TendIn) +
       (Fw + fromDouble<Scalar>(SeaIceSaltFlux)) / fromDouble<Scalar>(RhoSwVal);
   return toDouble<Scalar>(TendOut);
}

//--- 2. computeVelocityTendenciesOnly helpers -------------------------------

/// PotentialVortHAdvOnEdge (PVFlux mode): accumulate one neighbor edge
template <class Scalar>
XPMATH_INLINE_FUNCTION void
potentialVortHAdvAccum(Scalar &VortTmp, double NormRVortI, double NormFI,
                       double NormRVortJ, double NormFJ, double Weight,
                       double FluxThickJ, double NormVelJ) {
   const Scalar NormVort = scalePow2(
       fromDouble<Scalar>(NormRVortI) + fromDouble<Scalar>(NormFI) +
           fromDouble<Scalar>(NormRVortJ) + fromDouble<Scalar>(NormFJ),
       0.5f);
   VortTmp = VortTmp + fromDouble<Scalar>(Weight) *
                           fromDouble<Scalar>(FluxThickJ) *
                           fromDouble<Scalar>(NormVelJ) * NormVort;
}

/// PotentialVortHAdvOnEdge (Separate mode): accumulate one neighbor edge
template <class Scalar>
XPMATH_INLINE_FUNCTION void
potentialVortHAdvRelAccum(Scalar &VortTmp, double NormRVortI, double NormRVortJ,
                          double Weight, double FluxThickJ, double NormVelJ) {
   const Scalar NormVort = scalePow2(
       fromDouble<Scalar>(NormRVortI) + fromDouble<Scalar>(NormRVortJ), 0.5f);
   VortTmp = VortTmp + fromDouble<Scalar>(Weight) *
                           fromDouble<Scalar>(FluxThickJ) *
                           fromDouble<Scalar>(NormVelJ) * NormVort;
}

/// PotentialVortHAdvOnEdge finalize: Tend += EdgeMask * VortTmp
template <class Scalar>
XPMATH_INLINE_FUNCTION double
potentialVortHAdvStore(double TendIn, double EdgeMask, Scalar VortTmp) {
   if (EdgeMask == 0.0)
      return TendIn;
   return toDouble<Scalar>(fromDouble<Scalar>(TendIn) +
                           fromDouble<Scalar>(EdgeMask) * VortTmp);
}

/// KEGradOnEdge update: Tend -= EdgeMask * (KE1 - KE0) * InvDcEdge
template <class Scalar>
XPMATH_INLINE_FUNCTION double keGradUpdate(double TendIn, double EdgeMask,
                                           double KE0, double KE1,
                                           Scalar InvDcEdge) {
   if (EdgeMask == 0.0)
      return TendIn;
   const Scalar Term = fromDouble<Scalar>(EdgeMask) *
                       (fromDouble<Scalar>(KE1) - fromDouble<Scalar>(KE0)) *
                       InvDcEdge;
   return toDouble<Scalar>(fromDouble<Scalar>(TendIn) - Term);
}

/// SSHGradOnEdge update: Tend -= EdgeMask * Gravity * (Ssh1 - Ssh0) * InvDcEdge
template <class Scalar>
XPMATH_INLINE_FUNCTION double sshGradUpdate(double TendIn, double EdgeMask,
                                            double GravityVal, double Ssh0,
                                            double Ssh1, Scalar InvDcEdge) {
   if (EdgeMask == 0.0)
      return TendIn;
   const Scalar Term = fromDouble<Scalar>(EdgeMask) *
                       fromDouble<Scalar>(GravityVal) *
                       (fromDouble<Scalar>(Ssh1) - fromDouble<Scalar>(Ssh0)) *
                       InvDcEdge;
   return toDouble<Scalar>(fromDouble<Scalar>(TendIn) - Term);
}

/// VelocityDiffusionOnEdge update
template <class Scalar>
XPMATH_INLINE_FUNCTION double
velocityDiffusionUpdate(double TendIn, double EdgeMask, double ViscDel2,
                        double MeshScale, double Div0, double Div1,
                        double RVort0, double RVort1, Scalar DcEdgeInv,
                        Scalar DvEdgeInv) {
   if (EdgeMask == 0.0)
      return TendIn;
   const Scalar Del2U =
       (fromDouble<Scalar>(Div1) - fromDouble<Scalar>(Div0)) * DcEdgeInv -
       (fromDouble<Scalar>(RVort1) - fromDouble<Scalar>(RVort0)) * DvEdgeInv;
   const Scalar Term = fromDouble<Scalar>(EdgeMask) *
                       fromDouble<Scalar>(ViscDel2) *
                       fromDouble<Scalar>(MeshScale) * Del2U;
   return toDouble<Scalar>(fromDouble<Scalar>(TendIn) + Term);
}

/// VelocityHyperDiffOnEdge update
template <class Scalar>
XPMATH_INLINE_FUNCTION double
velocityHyperDiffUpdate(double TendIn, double EdgeMask, double ViscDel4,
                        double DivFactor, double MeshScale, double Del2Div0,
                        double Del2Div1, double Del2RVort0, double Del2RVort1,
                        Scalar DcEdgeInv, Scalar DvEdgeInv) {
   if (EdgeMask == 0.0)
      return TendIn;
   const Scalar Del2U =
       fromDouble<Scalar>(DivFactor) *
           (fromDouble<Scalar>(Del2Div1) - fromDouble<Scalar>(Del2Div0)) *
           DcEdgeInv -
       (fromDouble<Scalar>(Del2RVort1) - fromDouble<Scalar>(Del2RVort0)) *
           DvEdgeInv;
   const Scalar Term = fromDouble<Scalar>(EdgeMask) *
                       fromDouble<Scalar>(ViscDel4) *
                       fromDouble<Scalar>(MeshScale) * Del2U;
   return toDouble<Scalar>(fromDouble<Scalar>(TendIn) - Term);
}

/// SfcStressForcingOnEdge update at K == KMin
template <class Scalar>
XPMATH_INLINE_FUNCTION double
sfcStressForcingUpdate(double TendIn, double EdgeMask, double NormalStress,
                       double PseudoThickEdge, double RhoSwVal) {
   if (EdgeMask == 0.0)
      return TendIn;
   const Scalar InvThick = invScalar<Scalar>(PseudoThickEdge);
   const Scalar Term     = fromDouble<Scalar>(EdgeMask) * InvThick *
                       fromDouble<Scalar>(NormalStress) /
                       fromDouble<Scalar>(RhoSwVal);
   return toDouble<Scalar>(fromDouble<Scalar>(TendIn) + Term);
}

/// BottomDragOnEdge update at KBot
template <class Scalar>
XPMATH_INLINE_FUNCTION double
bottomDragUpdate(double TendIn, double EdgeMask, double Coeff, double KE0,
                 double KE1, double PseudoThickEdge, double NormalVel) {
   if (EdgeMask == 0.0)
      return TendIn;
   const Scalar VelNorm =
       xpSqrt<Scalar>(fromDouble<Scalar>(KE0) + fromDouble<Scalar>(KE1));
   const Scalar InvThick = invScalar<Scalar>(PseudoThickEdge);
   const Scalar Term     = fromDouble<Scalar>(EdgeMask) *
                       fromDouble<Scalar>(Coeff) * VelNorm * InvThick *
                       fromDouble<Scalar>(NormalVel);
   return toDouble<Scalar>(fromDouble<Scalar>(TendIn) - Term);
}

} // namespace TendenciesXp
} // namespace OMEGA
#endif
