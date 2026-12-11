#ifndef OMEGA_PGRAD_XPMATH_H
#define OMEGA_PGRAD_XPMATH_H
//===-- ocn/PGradXpmath.h - PressureGrad kernels in xpmath ------*- C++ -*-===//
//
/// \file
/// \brief PressureGrad kernel arithmetic templated on Scalar
///
/// Core arithmetic helpers for Omega's PressureGrad kernels
/// (computeReconSlopes, computeColumnScan, PressureGradFiniteVolume,
/// PressureGradCentered, and BarotropicPressureGradOnEdge), templated on a
/// Scalar type so the exact same algorithm can be instantiated with
/// xp::FloatFloat, xp::FloatFloatFast, double, or long double (IEEE binary128
/// on aarch64). Inputs are stored doubles converted on load, and outputs are
/// rounded back to double once on store. Needs only the Kokkos-free xp/ headers
/// and the tier macro OMEGA_XPMATH_TIER_FF or OMEGA_XPMATH_TIER_FF_FAST.
//
//===----------------------------------------------------------------------===//

#include <cmath>
#include <cstdint>
#include <cstring>
#include <xp/ff_fast.hpp>
#include <xp/ff_math.hpp>

namespace OMEGA {
namespace PGradXp {

#if defined(OMEGA_XPMATH_TIER_FF_FAST)
using PGradCompute = xp::FloatFloatFast;
#else
using PGradCompute = xp::FloatFloat;
#endif

inline constexpr int MaxQuadPoints = 4;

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

//------------------------------------------------------------------------------
// Gauss-Legendre rule on [-1, 1] in Scalar precision
//------------------------------------------------------------------------------
template <class Scalar> struct GaussRule {
   Scalar Nodes[MaxQuadPoints];
   Scalar Weights[MaxQuadPoints];
};

template <class Scalar>
XPMATH_INLINE_FUNCTION GaussRule<Scalar> makeGaussRule(int NPoints) {
   GaussRule<Scalar> R;
   for (int I = 0; I < MaxQuadPoints; ++I) {
      R.Nodes[I]   = Scalar(0.0f);
      R.Weights[I] = Scalar(0.0f);
   }
   switch (NPoints) {
   case 1:
      R.Nodes[0]   = Scalar(0.0f);
      R.Weights[0] = Scalar(2.0f);
      break;
   case 3:
      R.Nodes[0]   = fromDouble<Scalar>(-0.77459666924148337704);
      R.Nodes[1]   = Scalar(0.0f);
      R.Nodes[2]   = fromDouble<Scalar>(0.77459666924148337704);
      R.Weights[0] = fromDouble<Scalar>(0.55555555555555555556);
      R.Weights[1] = fromDouble<Scalar>(0.88888888888888888889);
      R.Weights[2] = fromDouble<Scalar>(0.55555555555555555556);
      break;
   case 4:
      R.Nodes[0]   = fromDouble<Scalar>(-0.86113631159405257522);
      R.Nodes[1]   = fromDouble<Scalar>(-0.33998104358485626480);
      R.Nodes[2]   = fromDouble<Scalar>(0.33998104358485626480);
      R.Nodes[3]   = fromDouble<Scalar>(0.86113631159405257522);
      R.Weights[0] = fromDouble<Scalar>(0.34785484513745385737);
      R.Weights[1] = fromDouble<Scalar>(0.65214515486254614263);
      R.Weights[2] = fromDouble<Scalar>(0.65214515486254614263);
      R.Weights[3] = fromDouble<Scalar>(0.34785484513745385737);
      break;
   default: // two points, the default
      R.Nodes[0]   = fromDouble<Scalar>(-0.57735026918962576451);
      R.Nodes[1]   = fromDouble<Scalar>(0.57735026918962576451);
      R.Weights[0] = Scalar(1.0f);
      R.Weights[1] = Scalar(1.0f);
      break;
   }
   return R;
}

//------------------------------------------------------------------------------
// 1. computeReconSlopes helpers (PGradRecon.h)
//------------------------------------------------------------------------------
template <class Scalar>
XPMATH_INLINE_FUNCTION void
linearReconSlopesPair(double CtLo, double CtHi, double SaLo, double SaHi,
                      double PressMidLo, double PressMidHi, Scalar &SlopeCtOut,
                      Scalar &SlopeSaOut) {
   const Scalar DeltaPress =
       fromDouble<Scalar>(PressMidHi) - fromDouble<Scalar>(PressMidLo);
   if (DeltaPress != Scalar(0.0f)) {
      SlopeCtOut =
          (fromDouble<Scalar>(CtHi) - fromDouble<Scalar>(CtLo)) / DeltaPress;
      SlopeSaOut =
          (fromDouble<Scalar>(SaHi) - fromDouble<Scalar>(SaLo)) / DeltaPress;
   } else {
      SlopeCtOut = Scalar(0.0f);
      SlopeSaOut = Scalar(0.0f);
   }
}

template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar linearReconEval(double Value, double Slope,
                                              double PressMid, Scalar Press) {
   return fromDouble<Scalar>(Value) +
          fromDouble<Scalar>(Slope) * (Press - fromDouble<Scalar>(PressMid));
}

template <class Scalar, class ArrayType>
XPMATH_INLINE_FUNCTION int findLayerForPress(const ArrayType &PressInterface,
                                             int ICell, int KMin, int KMax,
                                             Scalar Press, int KHint) {
   int K = KHint;
   if (K < KMin)
      K = KMin;
   if (K > KMax)
      K = KMax;

   while (K > KMin && Press < fromDouble<Scalar>(PressInterface(ICell, K)))
      --K;
   while (K < KMax && Press > fromDouble<Scalar>(PressInterface(ICell, K + 1)))
      ++K;

   return K;
}

//------------------------------------------------------------------------------
// 2. computeColumnScan helpers (PGradFiniteVolume.h)
//------------------------------------------------------------------------------
template <class Scalar> struct EdgeEos {
   Scalar SpecVol0;
   Scalar SpecVolDCt;
   Scalar SpecVolDSa;
   Scalar SpecVolDP;
   Scalar ConservTemp;
   Scalar AbsSalinity;
   Scalar Press;
};

template <class Scalar> struct MatchedEos {
   Scalar SpecVolDCt;
   Scalar SpecVolDSa;
};

template <class Scalar, class ArrayType>
XPMATH_INLINE_FUNCTION EdgeEos<Scalar>
buildEdgeEos(const ArrayType &SpecVol, const ArrayType &SpecVolDCt,
             const ArrayType &SpecVolDSa, const ArrayType &SpecVolDP,
             const ArrayType &ConservTemp, const ArrayType &AbsSalinity,
             const ArrayType &PressureMid, int ICell0, int K0, int ICell1,
             int K1) {
   EdgeEos<Scalar> Eos;
   Eos.SpecVol0 = scalePow2(fromDouble<Scalar>(SpecVol(ICell0, K0)) +
                                fromDouble<Scalar>(SpecVol(ICell1, K1)),
                            0.5f);
   Eos.SpecVolDCt = scalePow2(fromDouble<Scalar>(SpecVolDCt(ICell0, K0)) +
                                  fromDouble<Scalar>(SpecVolDCt(ICell1, K1)),
                              0.5f);
   Eos.SpecVolDSa = scalePow2(fromDouble<Scalar>(SpecVolDSa(ICell0, K0)) +
                                  fromDouble<Scalar>(SpecVolDSa(ICell1, K1)),
                              0.5f);
   Eos.SpecVolDP = scalePow2(fromDouble<Scalar>(SpecVolDP(ICell0, K0)) +
                                 fromDouble<Scalar>(SpecVolDP(ICell1, K1)),
                             0.5f);
   Eos.ConservTemp = scalePow2(fromDouble<Scalar>(ConservTemp(ICell0, K0)) +
                                   fromDouble<Scalar>(ConservTemp(ICell1, K1)),
                               0.5f);
   Eos.AbsSalinity = scalePow2(fromDouble<Scalar>(AbsSalinity(ICell0, K0)) +
                                   fromDouble<Scalar>(AbsSalinity(ICell1, K1)),
                               0.5f);
   Eos.Press = scalePow2(fromDouble<Scalar>(PressureMid(ICell0, K0)) +
                             fromDouble<Scalar>(PressureMid(ICell1, K1)),
                         0.5f);
   return Eos;
}

template <class Scalar, class ArrayType>
XPMATH_INLINE_FUNCTION MatchedEos<Scalar>
buildMatchedEos(const ArrayType &SpecVolDCt, const ArrayType &SpecVolDSa,
                int ICell0, int K0, int ICell1, int K1) {
   MatchedEos<Scalar> Eos;
   Eos.SpecVolDCt = scalePow2(fromDouble<Scalar>(SpecVolDCt(ICell0, K0)) +
                                  fromDouble<Scalar>(SpecVolDCt(ICell1, K1)),
                              0.5f);
   Eos.SpecVolDSa = scalePow2(fromDouble<Scalar>(SpecVolDSa(ICell0, K0)) +
                                  fromDouble<Scalar>(SpecVolDSa(ICell1, K1)),
                              0.5f);
   return Eos;
}

template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar edgeSpecVol(const EdgeEos<Scalar> &Eos,
                                          Scalar ConservTemp,
                                          Scalar AbsSalinity, Scalar Press) {
   return Eos.SpecVol0 + Eos.SpecVolDCt * (ConservTemp - Eos.ConservTemp) +
          Eos.SpecVolDSa * (AbsSalinity - Eos.AbsSalinity) +
          Eos.SpecVolDP * (Press - Eos.Press);
}

template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar matchedPressSpecVolDiff(
    const MatchedEos<Scalar> &Eos, Scalar ConservTemp0, Scalar AbsSalinity0,
    Scalar ConservTemp1, Scalar AbsSalinity1) {
   return Eos.SpecVolDCt * (ConservTemp1 - ConservTemp0) +
          Eos.SpecVolDSa * (AbsSalinity1 - AbsSalinity0);
}

//------------------------------------------------------------------------------
// 3. computePressureGrad / barotropic helpers (PGrad.h)
//------------------------------------------------------------------------------
template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar gradGeoPot(double Tidal0, double Tidal1,
                                         double Sal0, double Sal1,
                                         Scalar InvDcEdge) {
   return (fromDouble<Scalar>(Tidal1) - fromDouble<Scalar>(Tidal0)) *
              InvDcEdge +
          (fromDouble<Scalar>(Sal1) - fromDouble<Scalar>(Sal0)) * InvDcEdge;
}

template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar finiteVolumeTendUpdateScalar(
    double TendIn, double EdgeMask, double PressI0K, double PressI0Kp1,
    double PressI1K, double PressI1Kp1, double DeltaZFixedPKp1,
    double DeltaZMomentK, Scalar NegGravityInvDc, Scalar GradGeoPot) {
   const Scalar DeltaPress = scalePow2(
       (fromDouble<Scalar>(PressI0Kp1) - fromDouble<Scalar>(PressI0K)) +
           (fromDouble<Scalar>(PressI1Kp1) - fromDouble<Scalar>(PressI1K)),
       0.5f);

   Scalar LayerMean = fromDouble<Scalar>(DeltaZFixedPKp1);
   if (DeltaPress > Scalar(0.0f)) {
      LayerMean = LayerMean + fromDouble<Scalar>(DeltaZMomentK) / DeltaPress;
   }

   return fromDouble<Scalar>(TendIn) +
          fromDouble<Scalar>(EdgeMask) *
              (NegGravityInvDc * LayerMean - GradGeoPot);
}

template <class Scalar>
XPMATH_INLINE_FUNCTION double finiteVolumeTendUpdate(
    double TendIn, double EdgeMask, double PressI0K, double PressI0Kp1,
    double PressI1K, double PressI1Kp1, double DeltaZFixedPKp1,
    double DeltaZMomentK, Scalar NegGravityInvDc, Scalar GradGeoPot) {
   return toDouble(finiteVolumeTendUpdateScalar<Scalar>(
       TendIn, EdgeMask, PressI0K, PressI0Kp1, PressI1K, PressI1Kp1,
       DeltaZFixedPKp1, DeltaZMomentK, NegGravityInvDc, GradGeoPot));
}

template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar centeredTendUpdateScalar(
    double TendIn, double EdgeMask, double PressMid0K, double PressMid1K,
    double PressI0K, double PressI1K, double PressI0Kp1, double PressI1Kp1,
    double GeomZ0K, double GeomZ1K, double GeomZ0Kp1, double GeomZ1Kp1,
    double SpecVol0K, double SpecVol1K, Scalar GravityS, Scalar InvDcEdge,
    Scalar GradGeoPot) {
   const Scalar SV0 = fromDouble<Scalar>(SpecVol0K);
   const Scalar SV1 = fromDouble<Scalar>(SpecVol1K);

   const Scalar MontPotCell0K = fromDouble<Scalar>(PressI0K) * SV0 +
                                GravityS * fromDouble<Scalar>(GeomZ0K);
   const Scalar MontPotCell1K = fromDouble<Scalar>(PressI1K) * SV1 +
                                GravityS * fromDouble<Scalar>(GeomZ1K);
   const Scalar GradMontPotK = (MontPotCell1K - MontPotCell0K) * InvDcEdge;

   const Scalar MontPotCell0Kp1 = fromDouble<Scalar>(PressI0Kp1) * SV0 +
                                  GravityS * fromDouble<Scalar>(GeomZ0Kp1);
   const Scalar MontPotCell1Kp1 = fromDouble<Scalar>(PressI1Kp1) * SV1 +
                                  GravityS * fromDouble<Scalar>(GeomZ1Kp1);
   const Scalar GradMontPotKp1 =
       (MontPotCell1Kp1 - MontPotCell0Kp1) * InvDcEdge;
   const Scalar GradMontPot = scalePow2(GradMontPotK + GradMontPotKp1, 0.5f);

   const Scalar PGradAlpha =
       scalePow2(fromDouble<Scalar>(PressMid1K) +
                     fromDouble<Scalar>(PressMid0K),
                 0.5f) *
       (SV1 - SV0) * InvDcEdge;

   return fromDouble<Scalar>(TendIn) +
          fromDouble<Scalar>(EdgeMask) *
              (-GradMontPot + PGradAlpha - GradGeoPot);
}

template <class Scalar>
XPMATH_INLINE_FUNCTION double centeredTendUpdate(
    double TendIn, double EdgeMask, double PressMid0K, double PressMid1K,
    double PressI0K, double PressI1K, double PressI0Kp1, double PressI1Kp1,
    double GeomZ0K, double GeomZ1K, double GeomZ0Kp1, double GeomZ1Kp1,
    double SpecVol0K, double SpecVol1K, Scalar GravityS, Scalar InvDcEdge,
    Scalar GradGeoPot) {
   return toDouble(centeredTendUpdateScalar<Scalar>(
       TendIn, EdgeMask, PressMid0K, PressMid1K, PressI0K, PressI1K, PressI0Kp1,
       PressI1Kp1, GeomZ0K, GeomZ1K, GeomZ0Kp1, GeomZ1Kp1, SpecVol0K, SpecVol1K,
       GravityS, InvDcEdge, GradGeoPot));
}

template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar barotropicPGradTend(double BtrPressAnom0,
                                                  double BtrPressAnom1,
                                                  double DepthMeanSpecVol0,
                                                  double DepthMeanSpecVol1,
                                                  double DcEdgeVal) {
   const Scalar InvDcEdge   = invScalar<Scalar>(DcEdgeVal);
   const Scalar MeanSpecVol = scalePow2(
       fromDouble<Scalar>(DepthMeanSpecVol0) +
           fromDouble<Scalar>(DepthMeanSpecVol1),
       0.5f);
   return MeanSpecVol *
          (fromDouble<Scalar>(BtrPressAnom1) -
           fromDouble<Scalar>(BtrPressAnom0)) *
          InvDcEdge;
}

template <class Scalar>
XPMATH_INLINE_FUNCTION double barotropicTendUpdate(double TendIn,
                                                   double EdgeMask,
                                                   Scalar BtrPressGradTend) {
   return toDouble(fromDouble<Scalar>(TendIn) +
                   fromDouble<Scalar>(EdgeMask) * BtrPressGradTend);
}

} // namespace PGradXp
} // namespace OMEGA

#endif // OMEGA_PGRAD_XPMATH_H
