#ifndef OMEGA_AUXSTATE_XPMATH_H
#define OMEGA_AUXSTATE_XPMATH_H
//===-- ocn/AuxiliaryStateXpmath.h - AuxiliaryState in xpmath ---*- C++ -*-===//
//
/// \file
/// \brief AuxiliaryState kernel arithmetic templated on Scalar
///
/// Core arithmetic helpers for Omega's AuxiliaryState kernels
/// (MixedLayerAuxVars, KineticAuxVars, PseudoThicknessAuxVars,
/// VorticityAuxVars, VelocityDel2AuxVars, TracerAuxVars, and
/// AuxiliaryState::computeTransportVelocity), templated on a Scalar type so
/// the exact same algorithm can be instantiated with xp::FloatFloat,
/// xp::FloatFloatFast, double, or long double (IEEE binary128 on aarch64).
/// Inputs are stored doubles converted on load, and outputs are rounded back
/// to double once on store. Needs only the Kokkos-free xp/ headers and the
/// tier macro OMEGA_XPMATH_TIER_FF or OMEGA_XPMATH_TIER_FF_FAST.
//
//===----------------------------------------------------------------------===//

#include <cmath>
#include <cstdint>
#include <cstring>
#include <xp/ff_fast.hpp>
#include <xp/ff_math.hpp>

namespace OMEGA {
namespace AuxStateXp {

#if defined(OMEGA_XPMATH_TIER_FF_FAST)
using AuxStateCompute = xp::FloatFloatFast;
#else
using AuxStateCompute = xp::FloatFloat;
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

template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar xpClamp(Scalar V, Scalar Lo, Scalar Hi) {
   return (V < Lo) ? Lo : ((Hi < V) ? Hi : V);
}

/// Average of two stored doubles in Scalar precision: 0.5 * (A + B)
template <class Scalar>
XPMATH_INLINE_FUNCTION double meanTwo(double A, double B) {
   return toDouble<Scalar>(
       scalePow2(fromDouble<Scalar>(A) + fromDouble<Scalar>(B), 0.5f));
}

//--- 1. MixedLayerAuxVars helpers (computeMomVertAux) -----------------------

/// Linear interpolation matching MixedLayerAuxVars linearInterp
template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar linearInterp(Scalar X, Scalar Y1, Scalar X1,
                                           Scalar Y2, Scalar X2) {
   if (X1 == X2)
      return Y1;
   const Scalar A = (Y1 - Y2) / (X1 - X2);
   const Scalar B = Y1 - A * X1;
   return A * X + B;
}

/// Depth below sea surface: SSH - GeomZ
template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar mixedLayerDepthAt(Scalar SSH, double GeomZ) {
   return SSH - fromDouble<Scalar>(GeomZ);
}

/// Interpolated reference specific volume at ReferenceDepth
template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar mixedLayerRefSpecVol(Scalar RefDepth,
                                                   double SpecVolKRef,
                                                   Scalar DepthKRef,
                                                   double SpecVolKRefM1,
                                                   Scalar DepthKRefM1) {
   return linearInterp<Scalar>(RefDepth, fromDouble<Scalar>(SpecVolKRef),
                               DepthKRef, fromDouble<Scalar>(SpecVolKRefM1),
                               DepthKRefM1);
}

/// Fractional density excess factor: ReferenceSpecVol / SpecVolDisp(K) - 1
template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar mixedLayerDenFactor(Scalar RefSpecVol,
                                                  double SpecVolK) {
   return RefSpecVol / fromDouble<Scalar>(SpecVolK) - Scalar(1.0f);
}

/// Interpolated and clamped mixed layer depth
template <class Scalar>
XPMATH_INLINE_FUNCTION double
mixedLayerFinalDepth(Scalar Thresh, Scalar DepthKDen, Scalar FactorKDen,
                     Scalar DepthKDenM1, Scalar FactorKDenM1) {
   const Scalar Mld = linearInterp<Scalar>(Thresh, DepthKDen, FactorKDen,
                                           DepthKDenM1, FactorKDenM1);
   return toDouble<Scalar>(xpClamp<Scalar>(Mld, DepthKDenM1, DepthKDen));
}

//--- 2. KineticAuxVars helpers (computeMomAux) ------------------------------

/// Per-edge geometric factors for kinetic energy and velocity divergence
template <class Scalar>
XPMATH_INLINE_FUNCTION void
kineticEdgeFactors(double DvEdge, double DcEdge, double EdgeSign,
                   Scalar InvAreaCell, Scalar &KeFactor, Scalar &DivFactor) {
   const Scalar Dv       = fromDouble<Scalar>(DvEdge);
   const Scalar AreaEdge = scalePow2(Dv * fromDouble<Scalar>(DcEdge), 0.5f);
   KeFactor              = scalePow2(AreaEdge, 0.5f) * InvAreaCell;
   DivFactor             = Dv * InvAreaCell * fromDouble<Scalar>(EdgeSign);
}

/// Accumulate one edge contribution to cell kinetic energy and divergence
template <class Scalar>
XPMATH_INLINE_FUNCTION void kineticAccum(Scalar &KeTmp, Scalar &DivTmp,
                                         Scalar KeFactor, Scalar DivFactor,
                                         double NormalVel) {
   const Scalar V = fromDouble<Scalar>(NormalVel);
   KeTmp          = KeTmp + (KeFactor * V) * V;
   DivTmp         = DivTmp - DivFactor * V;
}

//--- 3. PseudoThicknessAuxVars helpers --------------------------------------

/// Upwind selection for FluxPseudoThickEdge (no arithmetic rounding)
XPMATH_INLINE_FUNCTION double upwindSelect(double NormalVel, double H0,
                                           double H1) {
   if (NormalVel > 0.0)
      return H0;
   if (NormalVel < 0.0)
      return H1;
   return (H0 < H1) ? H1 : H0;
}

/// Dt / AreaCell for provisional pseudo-thickness
template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar pseudoThickCellDtInvArea(double Dt,
                                                       double AreaCell) {
   return fromDouble<Scalar>(Dt) / fromDouble<Scalar>(AreaCell);
}

/// Per-edge factor DtInvAreaCell * DvEdge * EdgeSign
template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar pseudoThickCellEdgeFactor(Scalar DtInvAreaCell,
                                                        double DvEdge,
                                                        double EdgeSign) {
   return DtInvAreaCell * fromDouble<Scalar>(DvEdge) *
          fromDouble<Scalar>(EdgeSign);
}

/// Accumulate one edge flux into TmpProv
template <class Scalar>
XPMATH_INLINE_FUNCTION void pseudoThickCellAccum(Scalar &TmpProv, Scalar Factor,
                                                 double FluxThick,
                                                 double NormalVel) {
   TmpProv = TmpProv + Factor * fromDouble<Scalar>(FluxThick) *
                           fromDouble<Scalar>(NormalVel);
}

/// Finalize provisional pseudo-thickness: PseudoThick + TmpProv
template <class Scalar>
XPMATH_INLINE_FUNCTION double pseudoThickCellFinalize(double PseudoThick,
                                                      Scalar TmpProv) {
   return toDouble<Scalar>(fromDouble<Scalar>(PseudoThick) + TmpProv);
}

//--- 4. VorticityAuxVars helpers (computeMomAux) ----------------------------

/// Kite weight factor InvAreaTriangle * KiteArea
template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar vorticityKiteFactor(Scalar InvAreaTri,
                                                  double KiteArea) {
   return InvAreaTri * fromDouble<Scalar>(KiteArea);
}

/// Edge curl factor InvAreaTriangle * DcEdge * EdgeSign
template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar vorticityEdgeFactor(Scalar InvAreaTri,
                                                  double DcEdge,
                                                  double EdgeSign) {
   return InvAreaTri * fromDouble<Scalar>(DcEdge) *
          fromDouble<Scalar>(EdgeSign);
}

/// Accumulate weighted value into vertex scratch
template <class Scalar>
XPMATH_INLINE_FUNCTION void vorticityAccum(Scalar &Accum, Scalar Factor,
                                           double Val) {
   Accum = Accum + Factor * fromDouble<Scalar>(Val);
}

/// Finalize RelVortVertex, NormRelVortVertex, NormPlanetVortVertex
template <class Scalar>
XPMATH_INLINE_FUNCTION void
vorticityVertexFinalize(Scalar PseudoThickVert, Scalar RelVortTmp, Scalar FVert,
                        double &RelVortOut, double &NormRelVortOut,
                        double &NormPlanetVortOut) {
   const Scalar InvH = Scalar(1.0f) / PseudoThickVert;
   RelVortOut        = toDouble<Scalar>(RelVortTmp);
   NormRelVortOut    = toDouble<Scalar>(RelVortTmp * InvH);
   NormPlanetVortOut = toDouble<Scalar>(FVert * InvH);
}

//--- 5. VelocityDel2AuxVars helpers (computeMomAux) -------------------------

/// Per-edge inverse lengths for Del2Edge
template <class Scalar>
XPMATH_INLINE_FUNCTION void velDel2EdgeInvLengths(double DcEdge, double DvEdge,
                                                  Scalar &InvDcEdge,
                                                  Scalar &InvDvEdge) {
   const Scalar Dc = fromDouble<Scalar>(DcEdge);
   const Scalar Dv = fromDouble<Scalar>(DvEdge);
   InvDcEdge       = Scalar(1.0f) / Dc;
   InvDvEdge       = Scalar(1.0f) / xpMax<Scalar>(Dv, scalePow2(Dc, 0.25f));
}

/// Compute Del2Edge(IEdge, K)
template <class Scalar>
XPMATH_INLINE_FUNCTION double
velDel2EdgeCompute(double EdgeMask, double Div0, double Div1, double RVort0,
                   double RVort1, Scalar InvDcEdge, Scalar InvDvEdge) {
   const Scalar CurlVort =
       -(fromDouble<Scalar>(RVort1) - fromDouble<Scalar>(RVort0)) * InvDvEdge;
   if (EdgeMask == 0.0)
      return toDouble<Scalar>(CurlVort);
   const Scalar GradDiv =
       (fromDouble<Scalar>(Div1) - fromDouble<Scalar>(Div0)) * InvDcEdge;
   return toDouble<Scalar>(fromDouble<Scalar>(EdgeMask) * GradDiv + CurlVort);
}

/// Per-edge factor for Del2DivCell: DvEdge * InvAreaCell * EdgeSign
template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar velDel2CellEdgeFactor(double DvEdge,
                                                    Scalar InvAreaCell,
                                                    double EdgeSign) {
   return fromDouble<Scalar>(DvEdge) * InvAreaCell *
          fromDouble<Scalar>(EdgeSign);
}

/// Accumulate one edge contribution into Del2DivCellTmp
template <class Scalar>
XPMATH_INLINE_FUNCTION void velDel2CellAccum(Scalar &Del2DivTmp, Scalar Factor,
                                             double Del2EdgeVal) {
   Del2DivTmp = Del2DivTmp - Factor * fromDouble<Scalar>(Del2EdgeVal);
}

/// Per-edge factor for Del2RelVortVertex: InvAreaTri * DcEdge * EdgeSign
template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar velDel2VertexEdgeFactor(Scalar InvAreaTri,
                                                      double DcEdge,
                                                      double EdgeSign) {
   return InvAreaTri * fromDouble<Scalar>(DcEdge) *
          fromDouble<Scalar>(EdgeSign);
}

/// Accumulate one edge contribution into Del2RelVortVertexTmp
template <class Scalar>
XPMATH_INLINE_FUNCTION void velDel2VertexAccum(Scalar &Del2VortTmp,
                                               Scalar Factor,
                                               double Del2EdgeVal) {
   Del2VortTmp = Del2VortTmp + Factor * fromDouble<Scalar>(Del2EdgeVal);
}

//--- 6. TracerAuxVars helpers (computeTracerAux, computeAll) ----------------

/// Per-edge factor for Del2TracersCell: EdgeSign * (DvEdge / DcEdge)
template <class Scalar>
XPMATH_INLINE_FUNCTION Scalar tracerDel2EdgeFactor(double EdgeSign,
                                                   double DvEdge,
                                                   double DcEdge) {
   const Scalar DvDcEdge =
       fromDouble<Scalar>(DvEdge) / fromDouble<Scalar>(DcEdge);
   return fromDouble<Scalar>(EdgeSign) * DvDcEdge;
}

/// Accumulate one edge contribution into Del2TrCellTmp
template <class Scalar>
XPMATH_INLINE_FUNCTION void tracerDel2Accum(Scalar &Del2TrTmp, double EdgeMask,
                                            Scalar SignedDvDc,
                                            double MeanThickEdge, double T0,
                                            double T1) {
   if (EdgeMask == 0.0)
      return;
   const Scalar TracerGrad = fromDouble<Scalar>(T1) - fromDouble<Scalar>(T0);
   Del2TrTmp               = Del2TrTmp - fromDouble<Scalar>(EdgeMask) *
                               SignedDvDc * fromDouble<Scalar>(MeanThickEdge) *
                               TracerGrad;
}

/// Finalize Del2TracersCell: Del2TrCellTmp * InvAreaCell
template <class Scalar>
XPMATH_INLINE_FUNCTION double tracerDel2Finalize(Scalar Del2TrTmp,
                                                 Scalar InvAreaCell) {
   return toDouble<Scalar>(Del2TrTmp * InvAreaCell);
}

//--- 7. TransportVelocity helper (computeTransportVelocity) -----------------

/// Accumulate optional TransportVelocityAdd and EddyVelocity onto BaseVel
template <class Scalar>
XPMATH_INLINE_FUNCTION double
transportVelAccum(double BaseVel, bool HasAdd, double VelAdd, bool HasEddy,
                  double VelEddy) {
   Scalar V = fromDouble<Scalar>(BaseVel);
   if (HasAdd)
      V = V + fromDouble<Scalar>(VelAdd);
   if (HasEddy)
      V = V + fromDouble<Scalar>(VelEddy);
   return toDouble<Scalar>(V);
}

} // namespace AuxStateXp
} // namespace OMEGA
#endif
