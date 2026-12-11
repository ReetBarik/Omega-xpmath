#ifndef OMEGA_VERTMIX_XPMATH_H
#define OMEGA_VERTMIX_XPMATH_H
//===-- ocn/VertMixXpmath.h - VertMix in xpmath float-float --*- C++ -*-===//
//
/// \file
/// \brief Vertical mixing kernel arithmetic templated on Scalar
///
/// Core arithmetic helpers for Omega's four VertMix kernels
/// (VertMix::applyVelVertMixImplicit, VertMix::applyTracerVertMixImplicit,
/// VertMix::computeVertMix, and VertMix::VertMixImplicit), templated on a
/// Scalar type so the exact same algorithm can be instantiated with
/// xp::FloatFloat, xp::FloatFloatFast, double, or long double (IEEE binary128
/// on aarch64). Inputs are stored doubles converted on load, and outputs are
/// rounded back to double once on store. Needs only the Kokkos-free xp/
/// headers and the tier macro OMEGA_XPMATH_TIER_FF or OMEGA_XPMATH_TIER_FF_FAST.
//
//===----------------------------------------------------------------------===//

#include <cmath>
#include <cstdint>
#include <cstring>
#include <xp/ff_fast.hpp>
#include <xp/ff_math.hpp>

namespace OMEGA {
namespace VertMixXp {

#if defined(OMEGA_XPMATH_TIER_FF_FAST)
using VertMixCompute = xp::FloatFloatFast;
#else
using VertMixCompute = xp::FloatFloat;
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
/// Bit-identical to Scalar(D) = {(float)D, (float)(D - (double)(float)D)}
/// while avoiding FP64 instructions on low-FP64 GPUs for all zeros and normal
/// doubles with exponent in [-73, +126] (2^-73 ~ 1.06e-22 to 2^127 ~ 1.7e38).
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

/// Bit-exact FP64-free conversion from canonical float-float (hi, lo) to
/// double. Bit-identical to static_cast<double>(F.hi) +
/// static_cast<double>(F.lo) without executing FP64 instructions on GPU.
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

/// Constant 1.0e-12 in full Scalar precision
template <class Scalar> XPMATH_INLINE_FUNCTION Scalar eps1e12();

template <> XPMATH_INLINE_FUNCTION double eps1e12<double>() { return 1.0e-12; }

#ifndef __CUDACC__
template <> XPMATH_INLINE_FUNCTION long double eps1e12<long double>() {
   return 1.0e-12L;
}
#endif

template <> XPMATH_INLINE_FUNCTION xp::FloatFloat eps1e12<xp::FloatFloat>() {
   return xp::FloatFloat(0x1.197998p-40f, 0x1.2dea12p-68f);
}

template <>
XPMATH_INLINE_FUNCTION xp::FloatFloatFast eps1e12<xp::FloatFloatFast>() {
   return xp::FloatFloatFast(0x1.197998p-40f, 0x1.2dea12p-68f);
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
template <> XPMATH_INLINE_FUNCTION long double xpSqrt<long double>(long double X) {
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

/// Scalar pow dispatch
template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar xpPow(Scalar Base, Scalar Exp);

template <>
XPMATH_INLINE_FUNCTION double xpPow<double>(double Base, double Exp) {
#ifdef XPMATH_ON_DEVICE_CUDA_OR_HIP
   return ::pow(Base, Exp);
#else
   return std::pow(Base, Exp);
#endif
}

#ifndef __CUDACC__
template <>
XPMATH_INLINE_FUNCTION long double xpPow<long double>(long double Base,
                                                      long double Exp) {
   return std::pow(Base, Exp);
}
#endif

template <>
XPMATH_INLINE_FUNCTION xp::FloatFloat
xpPow<xp::FloatFloat>(xp::FloatFloat Base, xp::FloatFloat Exp) {
   return xp::pow(Base, Exp);
}

template <>
XPMATH_INLINE_FUNCTION xp::FloatFloatFast
xpPow<xp::FloatFloatFast>(xp::FloatFloatFast Base, xp::FloatFloatFast Exp) {
   return xp::pow(Base, Exp);
}

template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar xpMax(Scalar A, Scalar B) {
   return (A < B) ? B : A;
}

template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar addScalar(double A, double B) {
   return fromDouble<Scalar>(A) + fromDouble<Scalar>(B);
}

//--- VertMix::VertMixImplicit helpers ---------------------------------------

/// Accumulate one stencil edge for tangential velocity reconstruction
template <class Scalar>
XPMATH_INLINE_FUNCTION void tanReconAccum(Scalar &Accum, double Weight,
                                          double NormalVel) {
   Accum = Accum + fromDouble<Scalar>(Weight) * fromDouble<Scalar>(NormalVel);
}

/// Inverse cell area for kinetic auxiliary calculation
template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar kineticAuxInvArea(double AreaCell) {
   return Scalar(1.0f) / fromDouble<Scalar>(AreaCell);
}

/// Per-edge geometric factors for kinetic energy and velocity divergence
template <class Scalar>
XPMATH_INLINE_FUNCTION void
kineticAuxEdgeFactors(double DvEdge, double DcEdge, double EdgeSign,
                      Scalar InvAreaCell, Scalar &KeFactor, Scalar &DivFactor) {
   const Scalar Dv       = fromDouble<Scalar>(DvEdge);
   const Scalar AreaEdge = scalePow2(Dv * fromDouble<Scalar>(DcEdge), 0.5f);
   KeFactor              = scalePow2(AreaEdge, 0.5f) * InvAreaCell;
   DivFactor             = Dv * InvAreaCell * fromDouble<Scalar>(EdgeSign);
}

/// Accumulate one edge contribution to cell kinetic energy and divergence
template <class Scalar>
XPMATH_INLINE_FUNCTION void kineticAuxAccum(Scalar &KeTmp, Scalar &DivTmp,
                                            Scalar KeFactor, Scalar DivFactor,
                                            double NormalVel) {
   const Scalar V = fromDouble<Scalar>(NormalVel);
   KeTmp          = KeTmp + (KeFactor * V) * V;
   DivTmp         = DivTmp - DivFactor * V;
}

//--- VertMix::computeVertMix helpers ----------------------------------------

/// Precomputed edge weight 0.25 * DcEdge * DvEdge for GradRichardsonNum
template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar gradRichNumEdgeWeight(double DcEdge,
                                                    double DvEdge) {
   return scalePow2(fromDouble<Scalar>(DcEdge) * fromDouble<Scalar>(DvEdge),
                    0.25f);
}

/// Accumulate one edge contribution to gradient Richardson number on a cell
/// with pre-converted cell values and edge weight (exact same operations).
template <class Scalar>
XPMATH_INLINE_FUNCTION void gradRichNumAccumEdgePre(
    double NormVelK1, double NormVelK2, double TanVelK1, double TanVelK2,
    Scalar ZMidICellK1, double ZMidJCellK1, Scalar ZMidICellK2,
    double ZMidJCellK2, Scalar BvfICellK2, double BvfJCellK2, Scalar Weight,
    Scalar &Norm, Scalar &Tmp) {
   const Scalar DNormVel =
       fromDouble<Scalar>(NormVelK1) - fromDouble<Scalar>(NormVelK2);
   const Scalar DTanVel =
       fromDouble<Scalar>(TanVelK1) - fromDouble<Scalar>(TanVelK2);
   const Scalar DzEdge = scalePow2(
       (ZMidICellK1 + fromDouble<Scalar>(ZMidJCellK1)) -
           (ZMidICellK2 + fromDouble<Scalar>(ZMidJCellK2)),
       0.5f);
   const Scalar ShearSquared =
       (DNormVel * DNormVel + DTanVel * DTanVel) / (DzEdge * DzEdge);
   const Scalar AvgBVF =
       scalePow2(BvfICellK2 + fromDouble<Scalar>(BvfJCellK2), 0.5f);
   const Scalar RiEdge =
       xpMax(Scalar(0.0f), AvgBVF) / (ShearSquared + eps1e12<Scalar>());
   Norm = Norm + Weight;
   Tmp  = Tmp + Weight * RiEdge;
}

/// Accumulate one edge contribution to gradient Richardson number on a cell
template <class Scalar>
XPMATH_INLINE_FUNCTION void
gradRichNumAccumEdge(double NormVelK1, double NormVelK2, double TanVelK1,
                     double TanVelK2, double ZMidICellK1, double ZMidJCellK1,
                     double ZMidICellK2, double ZMidJCellK2, double BvfICellK2,
                     double BvfJCellK2, double DcEdge, double DvEdge,
                     Scalar &Norm, Scalar &Tmp) {
   gradRichNumAccumEdgePre<Scalar>(
       NormVelK1, NormVelK2, TanVelK1, TanVelK2,
       fromDouble<Scalar>(ZMidICellK1), ZMidJCellK1,
       fromDouble<Scalar>(ZMidICellK2), ZMidJCellK2,
       fromDouble<Scalar>(BvfICellK2), BvfJCellK2,
       gradRichNumEdgeWeight<Scalar>(DcEdge, DvEdge), Norm, Tmp);
}

/// Finalize gradient Richardson number at one interface
template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar gradRichNumFinalize(Scalar Tmp, Scalar Norm) {
   return Tmp / Norm;
}

/// One 1-2-1 vertical smoothing step: (Vm + 2*V0 + Vp) / 4
template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar oneTwoOneStep(Scalar Vm, Scalar V0, Scalar Vp) {
   return scalePow2((Vm + scalePow2(V0, 2.0f)) + Vp, 0.25f);
}

/// Shear mixing diffusivity/viscosity increment for one interface
template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar shearMixIncrement(double RiIn, double RiCritIn,
                                                double ExponentIn,
                                                double BaseShearIn) {
   const Scalar Ri     = fromDouble<Scalar>(RiIn);
   const Scalar Zero(0.0f);
   const Scalar RiCrit = fromDouble<Scalar>(RiCritIn);
   const Scalar Base   = fromDouble<Scalar>(BaseShearIn);
   if (Ri <= Zero) {
      return Base;
   } else if (Ri > Zero && Ri < RiCrit) {
      const Scalar Ratio    = Ri / RiCrit;
      const Scalar OneMinus = Scalar(1.0f) - Ratio * Ratio;
      if (OneMinus <= Zero)
         return Zero;
      return xpPow(OneMinus, fromDouble<Scalar>(ExponentIn)) * Base;
   }
   return Zero;
}

//--- Implicit vertical mixing setup helpers ---------------------------------

/// Diagonal and RHS setup for VelVertMixSetupOnEdge at layer K
template <class Scalar>
XPMATH_INLINE_FUNCTION void velVertMixSetupDiagRhs(
    bool ApplyBottomDrag, bool RayleighDampingEnabled, double DT,
    double RhoSwVal, double RayleighDampingCoeff, double BottomDragCoeff,
    double PseudoThick0K, double PseudoThick1K, double SpecVol0K,
    double SpecVol1K, double KE0K, double KE1K, double NormalVelK,
    Scalar &PseudoThickEdgeK, Scalar &H, Scalar &X) {
   const Scalar DT_s = fromDouble<Scalar>(DT);
   PseudoThickEdgeK = scalePow2(
       fromDouble<Scalar>(PseudoThick0K) + fromDouble<Scalar>(PseudoThick1K),
       0.5f);

   H = PseudoThickEdgeK;
   if (RayleighDampingEnabled) {
      H = H +
          DT_s * fromDouble<Scalar>(RayleighDampingCoeff) * PseudoThickEdgeK;
   }

   X = PseudoThickEdgeK * fromDouble<Scalar>(NormalVelK);

   if (ApplyBottomDrag) {
      const Scalar SpecVolEdgeK = scalePow2(
          fromDouble<Scalar>(SpecVol0K) + fromDouble<Scalar>(SpecVol1K), 0.5f);
      const Scalar VelNormEdge =
          xpSqrt(fromDouble<Scalar>(KE0K) + fromDouble<Scalar>(KE1K));
      H = H + DT_s * fromDouble<Scalar>(BottomDragCoeff) * VelNormEdge /
                  (fromDouble<Scalar>(RhoSwVal) * SpecVolEdgeK);
   }
}

/// Off-diagonal coupling G for VelVertMixSetupOnEdge when K < KMax
template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar velVertMixSetupCoupling(
    double DT, double RhoSwVal, Scalar PseudoThickEdgeK, double PseudoThick0Kp1,
    double PseudoThick1Kp1, double SpecVol0K, double SpecVol1K,
    double SpecVol0Kp1, double SpecVol1Kp1, double VertVisc0Kp1,
    double VertVisc1Kp1) {
   const Scalar PseudoThickEdgeKp1 = scalePow2(
       fromDouble<Scalar>(PseudoThick0Kp1) +
           fromDouble<Scalar>(PseudoThick1Kp1),
       0.5f);
   const Scalar PseudoThickEdgeBot =
       scalePow2(PseudoThickEdgeK + PseudoThickEdgeKp1, 0.5f);
   const Scalar SpecVolEdgeK = scalePow2(
       fromDouble<Scalar>(SpecVol0K) + fromDouble<Scalar>(SpecVol1K), 0.5f);
   const Scalar SpecVolEdgeKp1 = scalePow2(
       fromDouble<Scalar>(SpecVol0Kp1) + fromDouble<Scalar>(SpecVol1Kp1), 0.5f);
   const Scalar SpecVolEdgeBot =
       (SpecVolEdgeK * PseudoThickEdgeKp1 + SpecVolEdgeKp1 * PseudoThickEdgeK) /
       (PseudoThickEdgeK + PseudoThickEdgeKp1);
   const Scalar ViscAlphaEdgeBot =
       scalePow2(fromDouble<Scalar>(VertVisc0Kp1) +
                     fromDouble<Scalar>(VertVisc1Kp1),
                 0.5f) /
       (fromDouble<Scalar>(RhoSwVal) * SpecVolEdgeBot);
   return fromDouble<Scalar>(DT) * ViscAlphaEdgeBot / PseudoThickEdgeBot;
}

/// Combined row setup for VelVertMixSetupOnEdge (for standalone drivers)
template <class Scalar>
XPMATH_INLINE_FUNCTION void velVertMixSetupRow(
    int K, int KMax, bool RayleighDampingEnabled,
    bool ImplicitBottomDragEnabled, double DT, double RhoSwVal,
    double RayleighDampingCoeff, double BottomDragCoeff, double PseudoThick0K,
    double PseudoThick1K, double PseudoThick0Kp1, double PseudoThick1Kp1,
    double SpecVol0K, double SpecVol1K, double SpecVol0Kp1, double SpecVol1Kp1,
    double KE0K, double KE1K, double VertVisc0Kp1, double VertVisc1Kp1,
    double NormalVelK, Scalar &G, Scalar &H, Scalar &X) {
   Scalar PseudoThickEdgeK;
   velVertMixSetupDiagRhs<Scalar>(
       ImplicitBottomDragEnabled && K == KMax, RayleighDampingEnabled, DT,
       RhoSwVal, RayleighDampingCoeff, BottomDragCoeff, PseudoThick0K,
       PseudoThick1K, SpecVol0K, SpecVol1K, KE0K, KE1K, NormalVelK,
       PseudoThickEdgeK, H, X);
   G = Scalar(0.0f);
   if (K < KMax) {
      G = velVertMixSetupCoupling<Scalar>(
          DT, RhoSwVal, PseudoThickEdgeK, PseudoThick0Kp1, PseudoThick1Kp1,
          SpecVol0K, SpecVol1K, SpecVol0Kp1, SpecVol1Kp1, VertVisc0Kp1,
          VertVisc1Kp1);
   }
}

/// Diagonal and RHS setup for TracerVertMixSetupOnCell at layer K
template <class Scalar>
XPMATH_INLINE_FUNCTION void
tracerVertMixSetupDiagRhs(double PseudoThickK, double TracerK,
                          Scalar &PseudoThickCellK, Scalar &H, Scalar &X) {
   PseudoThickCellK = fromDouble<Scalar>(PseudoThickK);
   H                = PseudoThickCellK;
   X                = PseudoThickCellK * fromDouble<Scalar>(TracerK);
}

/// Off-diagonal coupling G for TracerVertMixSetupOnCell when K < KMax
template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar tracerVertMixSetupCoupling(
    double DT, double RhoSwVal, Scalar PseudoThickCellK, double PseudoThickKp1,
    double SpecVolK, double SpecVolKp1, double VertDiffKp1) {
   const Scalar PseudoThickCellKp1 = fromDouble<Scalar>(PseudoThickKp1);
   const Scalar PseudoThickCellBot =
       scalePow2(PseudoThickCellK + PseudoThickCellKp1, 0.5f);
   const Scalar SpecVolCellBot =
       (fromDouble<Scalar>(SpecVolK) * PseudoThickCellKp1 +
        fromDouble<Scalar>(SpecVolKp1) * PseudoThickCellK) /
       (PseudoThickCellK + PseudoThickCellKp1);
   const Scalar DiffAlphaCellBot =
       fromDouble<Scalar>(VertDiffKp1) /
       (fromDouble<Scalar>(RhoSwVal) * SpecVolCellBot);
   return fromDouble<Scalar>(DT) * DiffAlphaCellBot / PseudoThickCellBot;
}

/// Combined row setup for TracerVertMixSetupOnCell (for standalone drivers)
template <class Scalar>
XPMATH_INLINE_FUNCTION void
tracerVertMixSetupRow(int K, int KMax, double DT, double RhoSwVal,
                      double PseudoThickK, double PseudoThickKp1,
                      double SpecVolK, double SpecVolKp1, double VertDiffKp1,
                      double TracerK, Scalar &G, Scalar &H, Scalar &X) {
   Scalar PseudoThickCellK;
   tracerVertMixSetupDiagRhs<Scalar>(PseudoThickK, TracerK, PseudoThickCellK, H,
                                     X);
   G = Scalar(0.0f);
   if (K < KMax) {
      G = tracerVertMixSetupCoupling<Scalar>(DT, RhoSwVal, PseudoThickCellK,
                                             PseudoThickKp1, SpecVolK,
                                             SpecVolKp1, VertDiffKp1);
   }
}

//--- Diffusion-form tridiagonal PCR solver helpers --------------------------

/// Integer ceil(log2(NRow)) for PCR reduction levels (exact for NRow >= 1)
XPMATH_INLINE_FUNCTION int pcrNumLevels(int NRow) {
   int NLevels = 0;
   while ((1 << NLevels) < NRow)
      ++NLevels;
   return NLevels;
}

/// One PCR level update for row K in a diffusion-form tridiagonal system
template <class Scalar>
XPMATH_INLINE_FUNCTION void
pcrDiffLevelStep(Scalar Gkmh, Scalar Gkms, Scalar GK, Scalar GKph, Scalar HK,
                 Scalar HKmh, Scalar HKph, Scalar XK, Scalar XKmh, Scalar XKph,
                 Scalar &NewG, Scalar &NewH, Scalar &NewX) {
   const Scalar Alpha = Gkmh / (HKmh + Gkms + Gkmh);
   const Scalar Beta  = GK / (HKph + GK + GKph);
   NewG               = GKph * Beta;
   NewX               = XK + Alpha * XKmh + Beta * XKph;
   NewH               = HK + Alpha * HKmh + Beta * HKph;
}

/// Final 2x2 solve for rows K and K + Stride in PCR diffusion solver
template <class Scalar>
XPMATH_INLINE_FUNCTION void
pcrDiffSolve2x2(Scalar Gkms, Scalar GK, Scalar GKps, Scalar HK, Scalar HKps,
                Scalar XK, Scalar XKps, Scalar &OutXK, Scalar &OutXKps) {
   const Scalar Dk    = HK + Gkms + GK;
   const Scalar Dkps  = HKps + GK + GKps;
   const Scalar DUk   = -GK;
   const Scalar DLkps = -GK;
   const Scalar Det   = Dk * Dkps - DLkps * DUk;
   OutXK              = (Dkps * XK - DUk * XKps) / Det;
   OutXKps            = (-DLkps * XK + Dk * XKps) / Det;
}

/// Final 1x1 solve for row K in PCR diffusion solver
template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar pcrDiffSolve1x1(Scalar Gkms, Scalar GK, Scalar HK,
                                              Scalar XK) {
   return XK / (HK + Gkms + GK);
}

/// Serial host implementation of PCR diffusion solver with the exact same
/// operation order as the GPU PCR kernel, for binary128 reference evaluation.
template <class Scalar>
inline void solveTriDiagDiffPCRSerial(Scalar *G, Scalar *H, Scalar *X,
                                      Scalar *NewG, Scalar *NewH, Scalar *NewX,
                                      int NRow) {
   const int NLevels = pcrNumLevels(NRow);
   const Scalar Zero(0.0f);

   for (int Lev = 1; Lev < NLevels; ++Lev) {
      const int Stride     = 1 << Lev;
      const int HalfStride = 1 << (Lev - 1);

      for (int K = 0; K < NRow; ++K) {
         int Kmh           = K - HalfStride;
         const Scalar Gkmh = Kmh < 0 ? Zero : G[Kmh];
         Kmh               = Kmh < 0 ? 0 : Kmh;

         const int Kms     = K - Stride;
         const Scalar Gkms = Kms < 0 ? Zero : G[Kms];

         int Kph = K + HalfStride;
         Kph     = Kph >= NRow ? NRow - 1 : Kph;

         pcrDiffLevelStep<Scalar>(Gkmh, Gkms, G[K], G[Kph], H[K], H[Kmh],
                                  H[Kph], X[K], X[Kmh], X[Kph], NewG[K],
                                  NewH[K], NewX[K]);
      }

      for (int K = 0; K < NRow; ++K) {
         G[K] = NewG[K];
         H[K] = NewH[K];
         X[K] = NewX[K];
      }
   }

   const int Stride = 1 << (NLevels - 1);
   for (int K = 0; K < NRow; ++K) {
      if (K + Stride < NRow || K - Stride >= 0) {
         if (K < NRow / 2) {
            const int Kms     = K - Stride;
            const Scalar Gkms = Kms < 0 ? Zero : G[Kms];
            Scalar OutK, OutKps;
            pcrDiffSolve2x2<Scalar>(Gkms, G[K], G[K + Stride], H[K],
                                    H[K + Stride], X[K], X[K + Stride], OutK,
                                    OutKps);
            X[K]          = OutK;
            X[K + Stride] = OutKps;
         }
      } else {
         const int Kms     = K - Stride;
         const Scalar Gkms = Kms < 0 ? Zero : G[Kms];
         X[K]              = pcrDiffSolve1x1<Scalar>(Gkms, G[K], H[K], X[K]);
      }
   }
}

} // namespace VertMixXp
} // namespace OMEGA
#endif
