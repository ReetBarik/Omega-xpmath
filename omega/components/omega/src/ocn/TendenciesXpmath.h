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

//--- 3. computeTracerTendenciesOnly helpers ---------------------------------

/// Non-FCT TracerHorzAdvOnCell low-order boundary flux accumulation
template <class Scalar>
XPMATH_INLINE_FUNCTION void
tracerHorzAdvLowOrderAccum(Scalar &FlxTmp, double FluxThick, double NormVel,
                           double DvEdge, int MaskHighOrder, double T0,
                           double T1) {
   const Scalar NormalThicknessFlux =
       fromDouble<Scalar>(FluxThick) * fromDouble<Scalar>(NormVel);
   const Scalar TracerWgt =
       scalePow2(fromDouble<Scalar>(DvEdge), 0.5f) * NormalThicknessFlux;
   const Scalar MaskLow =
       Scalar(1.0f) - Scalar(static_cast<float>(MaskHighOrder));
   FlxTmp = FlxTmp + TracerWgt * MaskLow *
                         (fromDouble<Scalar>(T1) + fromDouble<Scalar>(T0));
}

/// Non-FCT TracerHorzAdvOnCell high-order stencil flux accumulation
template <class Scalar>
XPMATH_INLINE_FUNCTION void
tracerHorzAdvHighOrderAccum(Scalar &FlxTmp, double FluxThick, double NormVel,
                            double AdvCoef, double AdvCoef3rd,
                            double Coef3rdOrder, int MaskHighOrder,
                            double TCell) {
   const Scalar NormalThicknessFlux =
       fromDouble<Scalar>(FluxThick) * fromDouble<Scalar>(NormVel);
   const Scalar TracerWgt =
       (fromDouble<Scalar>(AdvCoef) +
        fromDouble<Scalar>(Coef3rdOrder) * xpSignOf<Scalar>(NormalThicknessFlux) *
            fromDouble<Scalar>(AdvCoef3rd)) *
       NormalThicknessFlux;
   FlxTmp = FlxTmp + TracerWgt * fromDouble<Scalar>(TCell) *
                         Scalar(static_cast<float>(MaskHighOrder));
}

/// Non-FCT TracerHorzAdvOnCell cell divergence accumulation
template <class Scalar>
XPMATH_INLINE_FUNCTION void
tracerHorzAdvDivAccum(Scalar &TendTmp, double EdgeSign, double HighOrderFlx,
                      Scalar InvAreaCell) {
   TendTmp = TendTmp + fromDouble<Scalar>(EdgeSign) *
                           fromDouble<Scalar>(HighOrderFlx) * InvAreaCell;
}

/// FCTProvisionaLayerThicknesses: accumulate one edge into HProv
template <class Scalar>
XPMATH_INLINE_FUNCTION void
fctProvThickEdgeAccum(Scalar &HProvVal, Scalar InvAreaCellDt, double DvEdge,
                      double EdgeSign, double FluxThick, double NormVel) {
   const Scalar SignedFactor = InvAreaCellDt * fromDouble<Scalar>(DvEdge) *
                               fromDouble<Scalar>(EdgeSign);
   const Scalar NormalThicknessFlux =
       fromDouble<Scalar>(FluxThick) * fromDouble<Scalar>(NormVel);
   HProvVal = HProvVal + SignedFactor * NormalThicknessFlux;
}

/// FCTProvisionaLayerThicknesses: finalize HProvInv and HNewInv
template <class Scalar>
XPMATH_INLINE_FUNCTION void
fctProvThickFinalize(Scalar HProvVal, double Dt, double WTop, double WBot,
                     double &HProvOut, double &HProvInvOut,
                     double &HNewInvOut) {
   const Scalar DtS = fromDouble<Scalar>(Dt);
   HProvOut         = toDouble<Scalar>(HProvVal);
   HProvInvOut      = toDouble<Scalar>(Scalar(1.0f) / HProvVal);
   const Scalar HNew =
       HProvVal - DtS * fromDouble<Scalar>(WTop) + DtS * fromDouble<Scalar>(WBot);
   HNewInvOut = toDouble<Scalar>(Scalar(1.0f) / HNew);
}

/// FCTHighAndLowOrderFlux: high-order stencil accumulation
template <class Scalar>
XPMATH_INLINE_FUNCTION double
fctHighOrderStencilAccum(double HighOrderFlxIn, double FluxThick,
                         double NormVel, Scalar Coef1, Scalar Coef3,
                         double TracerCurVal, int MaskHighOrder) {
   const Scalar NormalThicknessFlux =
       fromDouble<Scalar>(FluxThick) * fromDouble<Scalar>(NormVel);
   const Scalar TracerWgt =
       NormalThicknessFlux *
       (Coef1 + Coef3 * xpSignOf<Scalar>(NormalThicknessFlux));
   const Scalar Out = fromDouble<Scalar>(HighOrderFlxIn) +
                      TracerWgt * fromDouble<Scalar>(TracerCurVal) *
                          Scalar(static_cast<float>(MaskHighOrder));
   return toDouble<Scalar>(Out);
}

/// FCTHighAndLowOrderFlux: 2nd-order blend, upwind low-order flux, remainder
template <class Scalar>
XPMATH_INLINE_FUNCTION void
fctHighAndLowOrderFinalize(double HighOrderFlxIn, double FluxThick,
                           double NormVel, double DvEdge, int MaskHighOrder,
                           double T1, double T2, double &LowOrderFlxOut,
                           double &HighOrderFlxOut) {
   const Scalar Zero(0.0f);
   const Scalar NormalThicknessFlux =
       fromDouble<Scalar>(FluxThick) * fromDouble<Scalar>(NormVel);
   const Scalar Dv  = fromDouble<Scalar>(DvEdge);
   const Scalar T1S = fromDouble<Scalar>(T1);
   const Scalar T2S = fromDouble<Scalar>(T2);
   const Scalar MaskLow =
       Scalar(1.0f) - Scalar(static_cast<float>(MaskHighOrder));
   const Scalar TracerWeight =
       MaskLow * scalePow2(Dv, 0.5f) * NormalThicknessFlux;
   const Scalar Low = Dv * (xpMax<Scalar>(Zero, NormalThicknessFlux) * T1S +
                            xpMin<Scalar>(Zero, NormalThicknessFlux) * T2S);
   const Scalar High =
       fromDouble<Scalar>(HighOrderFlxIn) + TracerWeight * (T1S + T2S) - Low;
   LowOrderFlxOut  = toDouble<Scalar>(Low);
   HighOrderFlxOut = toDouble<Scalar>(High);
}

/// FCTFluxInOut: edge accumulation into WorkTend, FlxOut, FlxIn
template <class Scalar>
XPMATH_INLINE_FUNCTION void
fctFluxInOutEdgeAccum(double WorkTendIn, double FlxOutIn, double FlxInIn,
                      Scalar SignedFactor, double LowFlx, double HighFlx,
                      double &WorkTendOut, double &FlxOutOut,
                      double &FlxInOut) {
   const Scalar Zero(0.0f);
   const Scalar SFHigh = SignedFactor * fromDouble<Scalar>(HighFlx);
   WorkTendOut = toDouble<Scalar>(fromDouble<Scalar>(WorkTendIn) +
                                  SignedFactor * fromDouble<Scalar>(LowFlx));
   FlxOutOut = toDouble<Scalar>(fromDouble<Scalar>(FlxOutIn) +
                                xpMin<Scalar>(Zero, SFHigh));
   FlxInOut  = toDouble<Scalar>(fromDouble<Scalar>(FlxInIn) +
                               xpMax<Scalar>(Zero, SFHigh));
}

/// FCTFluxInOut: compute clamped FCT limiter factors FlxIn and FlxOut
template <class Scalar>
XPMATH_INLINE_FUNCTION void
fctFluxInOutLimiters(double TracerCurVal, double LayerThick, double WorkTendVal,
                     double HProvInvVal, double FlxOutVal, double FlxInVal,
                     double TracerMinVal, double TracerMaxVal, double Dt,
                     double EpsVal, double &FlxInOut, double &FlxOutOut) {
   const Scalar Zero(0.0f);
   const Scalar One(1.0f);
   const Scalar DtS      = fromDouble<Scalar>(Dt);
   const Scalar HProvInv = fromDouble<Scalar>(HProvInvVal);
   const Scalar EpsS     = fromDouble<Scalar>(EpsVal);

   const Scalar TracerUpwindNew =
       (fromDouble<Scalar>(TracerCurVal) * fromDouble<Scalar>(LayerThick) +
        DtS * fromDouble<Scalar>(WorkTendVal)) *
       HProvInv;
   const Scalar TracerMinNew =
       TracerUpwindNew + DtS * fromDouble<Scalar>(FlxOutVal) * HProvInv;
   const Scalar TracerMaxNew =
       TracerUpwindNew + DtS * fromDouble<Scalar>(FlxInVal) * HProvInv;

   const Scalar ScaleFactorIn =
       (fromDouble<Scalar>(TracerMaxVal) - TracerUpwindNew) /
       (TracerMaxNew - TracerUpwindNew + EpsS);
   FlxInOut = toDouble<Scalar>(
       xpMin<Scalar>(One, xpMax<Scalar>(Zero, ScaleFactorIn)));

   const Scalar ScaleFactorOut =
       (TracerUpwindNew - fromDouble<Scalar>(TracerMinVal)) /
       (TracerUpwindNew - TracerMinNew + EpsS);
   FlxOutOut = toDouble<Scalar>(
       xpMin<Scalar>(One, xpMax<Scalar>(Zero, ScaleFactorOut)));
}

/// FCTRescaleHighOrderFlux: rescale edge high-order flux by cell limiters
template <class Scalar>
XPMATH_INLINE_FUNCTION double
fctRescaleHighOrderFlux(double HighOrderFlxIn, double FlxOut1, double FlxIn2,
                        double FlxIn1, double FlxOut2) {
   const Scalar Zero(0.0f);
   const Scalar H = fromDouble<Scalar>(HighOrderFlxIn);
   const Scalar Res =
       xpMax<Scalar>(Zero, H) *
           xpMin<Scalar>(fromDouble<Scalar>(FlxOut1),
                         fromDouble<Scalar>(FlxIn2)) +
       xpMin<Scalar>(Zero, H) *
           xpMin<Scalar>(fromDouble<Scalar>(FlxIn1),
                         fromDouble<Scalar>(FlxOut2));
   return toDouble<Scalar>(Res);
}

/// FCTAccumulateHighOrderFlux: accumulate scaled high-order flux into WorkTend
template <class Scalar>
XPMATH_INLINE_FUNCTION double
fctAccumHighOrderEdge(double WorkTendIn, Scalar SignedFactor, double HighFlx) {
   return toDouble<Scalar>(fromDouble<Scalar>(WorkTendIn) +
                           SignedFactor * fromDouble<Scalar>(HighFlx));
}

/// FCTAccumulateHighOrderFlux: update provisional TracerCur and TracerTend
template <class Scalar>
XPMATH_INLINE_FUNCTION void
fctAccumHighOrderFinalize(double TracerCurIn, double LayerThick, double Dt,
                          double WorkTendVal, double HProvInvVal,
                          double TracerTendIn, double &TracerCurOut,
                          double &TracerTendOut) {
   const Scalar WT = fromDouble<Scalar>(WorkTendVal);
   TracerCurOut = toDouble<Scalar>(
       (fromDouble<Scalar>(TracerCurIn) * fromDouble<Scalar>(LayerThick) +
        fromDouble<Scalar>(Dt) * WT) *
       fromDouble<Scalar>(HProvInvVal));
   TracerTendOut = toDouble<Scalar>(fromDouble<Scalar>(TracerTendIn) + WT);
}

/// FCTComputeBudgetAdvectionEdgeFlux
template <class Scalar>
XPMATH_INLINE_FUNCTION double
fctBudgetEdgeFlux(double LowFlx, double HighFlx, double DvEdge) {
   return toDouble<Scalar>(
       (fromDouble<Scalar>(LowFlx) + fromDouble<Scalar>(HighFlx)) /
       fromDouble<Scalar>(DvEdge));
}

/// Tend:ProvTracers update: (Tracer * H + Dt * Tend) / ProvH
template <class Scalar>
XPMATH_INLINE_FUNCTION double
provTracerUpdate(double TracerVal, double PseudoThick, double Dt,
                 double TracerTendVal, double ProvPseudoThick) {
   const Scalar Num =
       fromDouble<Scalar>(TracerVal) * fromDouble<Scalar>(PseudoThick) +
       fromDouble<Scalar>(Dt) * fromDouble<Scalar>(TracerTendVal);
   return toDouble<Scalar>(Num / fromDouble<Scalar>(ProvPseudoThick));
}

/// TracerDiffOnCell: edge geometric factor MeshScalingDel2 * DvEdge / DcEdge
template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar tracerDiffEdgeFactor(double MeshScale,
                                                   double DvEdge,
                                                   double DcEdge) {
   return fromDouble<Scalar>(MeshScale) * fromDouble<Scalar>(DvEdge) /
          fromDouble<Scalar>(DcEdge);
}

/// TracerDiffOnCell: accumulate one edge contribution
template <class Scalar>
XPMATH_INLINE_FUNCTION void
tracerDiffAccum(Scalar &DiffTmp, double EdgeMask, double EdgeSign, Scalar RTemp,
                double MeanThickEdge, double T0, double T1) {
   if (EdgeMask == 0.0)
      return;
   const Scalar TracerGrad = fromDouble<Scalar>(T1) - fromDouble<Scalar>(T0);
   DiffTmp = DiffTmp - fromDouble<Scalar>(EdgeMask) *
                           fromDouble<Scalar>(EdgeSign) * RTemp *
                           fromDouble<Scalar>(MeanThickEdge) * TracerGrad;
}

/// TracerDiffOnCell: finalize Tend += EddyDiff2 * DiffTmp * InvAreaCell
template <class Scalar>
XPMATH_INLINE_FUNCTION double tracerDiffStore(double TendIn, double EddyDiff2,
                                              Scalar DiffTmp,
                                              Scalar InvAreaCell) {
   return toDouble<Scalar>(fromDouble<Scalar>(TendIn) +
                           fromDouble<Scalar>(EddyDiff2) * DiffTmp *
                               InvAreaCell);
}

/// TracerHyperDiffOnCell: accumulate one edge contribution
template <class Scalar>
XPMATH_INLINE_FUNCTION void
tracerHyperDiffAccum(Scalar &HypTmp, double EdgeMask, double EdgeSign,
                     Scalar RTemp, double Del2T0, double Del2T1) {
   if (EdgeMask == 0.0)
      return;
   const Scalar Del2TrGrad =
       fromDouble<Scalar>(Del2T1) - fromDouble<Scalar>(Del2T0);
   HypTmp = HypTmp - fromDouble<Scalar>(EdgeMask) *
                         fromDouble<Scalar>(EdgeSign) * RTemp * Del2TrGrad;
}

/// TracerHyperDiffOnCell: finalize Tend -= EddyDiff4 * HypTmp * InvAreaCell
template <class Scalar>
XPMATH_INLINE_FUNCTION double
tracerHyperDiffStore(double TendIn, double EddyDiff4, Scalar HypTmp,
                     Scalar InvAreaCell) {
   return toDouble<Scalar>(fromDouble<Scalar>(TendIn) -
                           fromDouble<Scalar>(EddyDiff4) * HypTmp *
                               InvAreaCell);
}

/// SurfaceTracerRestoringOnCell update
template <class Scalar>
XPMATH_INLINE_FUNCTION double
surfaceTracerRestoringUpdate(double TendIn, double PistonVel, double Climo,
                             double TracerVal) {
   const Scalar Term = fromDouble<Scalar>(PistonVel) *
                       (fromDouble<Scalar>(Climo) -
                        fromDouble<Scalar>(TracerVal));
   return toDouble<Scalar>(fromDouble<Scalar>(TendIn) + Term);
}

/// KPPNonLocalTracerFluxOnCell update
template <class Scalar>
XPMATH_INLINE_FUNCTION double
kppNonLocalTracerUpdate(double TendIn, double SfcFlux, double VertNlfK,
                        double VertNlfKp1) {
   const Scalar Term =
       fromDouble<Scalar>(SfcFlux) *
       (fromDouble<Scalar>(VertNlfK) - fromDouble<Scalar>(VertNlfKp1));
   return toDouble<Scalar>(fromDouble<Scalar>(TendIn) + Term);
}

/// SfcTracerForcingOnCell temperature pathway
template <class Scalar>
XPMATH_INLINE_FUNCTION void sfcTracerForcingTemp(
    double TendIn, double CtTop, double CtLim, double Cp0SwVal,
    double LatIceVal, double HFluxFacVal, double LwUp, double LwDown,
    double SwFlux, double Sensible, double SeaIceHeat, double Rain,
    double RiverRunoff, double LatentEvap, double Evap, double Snow,
    double IceRunoff, double &TendOut, double &SfcFluxOut,
    double &ExtraEnergyOut) {
   const Scalar PotEnthalpyIce = -fromDouble<Scalar>(LatIceVal);
   const Scalar Cp0            = fromDouble<Scalar>(Cp0SwVal);
   const Scalar CtTopS         = fromDouble<Scalar>(CtTop);
   const Scalar PotEnthalpyFwIn =
       Cp0 * xpMax<Scalar>(fromDouble<Scalar>(CtLim), CtTopS);
   const Scalar PotEnthalpyFwOut = Cp0 * CtTopS;

   const Scalar RainRiver =
       (fromDouble<Scalar>(Rain) + fromDouble<Scalar>(RiverRunoff)) *
       PotEnthalpyFwIn;
   const Scalar EvapEnth = fromDouble<Scalar>(Evap) * PotEnthalpyFwOut;
   const Scalar SnowIce =
       fromDouble<Scalar>(Snow) + fromDouble<Scalar>(IceRunoff);

   const Scalar HeatFlux =
       fromDouble<Scalar>(LwUp) + fromDouble<Scalar>(LwDown) +
       fromDouble<Scalar>(SwFlux) + fromDouble<Scalar>(Sensible) +
       fromDouble<Scalar>(SeaIceHeat) + RainRiver +
       fromDouble<Scalar>(LatentEvap) + EvapEnth + SnowIce * PotEnthalpyIce;

   const Scalar TempFlux = HeatFlux * fromDouble<Scalar>(HFluxFacVal);
   TendOut               = toDouble<Scalar>(fromDouble<Scalar>(TendIn) + TempFlux);
   SfcFluxOut            = toDouble<Scalar>(TempFlux);
   ExtraEnergyOut        = toDouble<Scalar>(
       RainRiver + EvapEnth +
       SnowIce * (PotEnthalpyIce + fromDouble<Scalar>(LatIceVal)));
}

/// SfcTracerForcingOnCell salinity pathway
template <class Scalar>
XPMATH_INLINE_FUNCTION void
sfcTracerForcingSalt(double TendIn, double SeaIceSalt, double SFluxFacVal,
                     double &TendOut, double &SfcFluxOut) {
   const Scalar SaltFlux =
       fromDouble<Scalar>(SeaIceSalt) * fromDouble<Scalar>(SFluxFacVal);
   TendOut    = toDouble<Scalar>(fromDouble<Scalar>(TendIn) + SaltFlux);
   SfcFluxOut = toDouble<Scalar>(SaltFlux);
}

/// PenetratingShortwaveOnCell: flux at interior interface K
template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar
penetratingShortwaveInterfaceFlux(double SurfaceFlux, double GeomZK,
                                  double ZSurface, double NearIrFraction,
                                  double NearIrCoeff, double RedFraction,
                                  double Kr, double BlueFraction, double Kb) {
   const Scalar Depth = xpAbs<Scalar>(fromDouble<Scalar>(GeomZK) -
                                      fromDouble<Scalar>(ZSurface));
   const Scalar Atten =
       fromDouble<Scalar>(NearIrFraction) *
           xpExp<Scalar>(-fromDouble<Scalar>(NearIrCoeff) * Depth) +
       fromDouble<Scalar>(RedFraction) *
           xpExp<Scalar>(-fromDouble<Scalar>(Kr) * Depth) +
       fromDouble<Scalar>(BlueFraction) *
           xpExp<Scalar>(-fromDouble<Scalar>(Kb) * Depth);
   return fromDouble<Scalar>(SurfaceFlux) * Atten;
}

/// PenetratingShortwaveOnCell: deposit flux divergence into Tend
template <class Scalar>
XPMATH_INLINE_FUNCTION double
penetratingShortwaveDeposit(double TendIn, Scalar FluxK, Scalar FluxKp1,
                            double HFluxFacVal) {
   const Scalar Term = (FluxK - FluxKp1) * fromDouble<Scalar>(HFluxFacVal);
   return toDouble<Scalar>(fromDouble<Scalar>(TendIn) + Term);
}

} // namespace TendenciesXp
} // namespace OMEGA
#endif
