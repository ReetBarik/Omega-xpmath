// Binary128 reference & multi-Scalar evaluator for Omega's Tendencies kernels
// on a stored QU240 5-step double state.
//
// Instantiates the EXACT same Scalar-templated helpers from TendenciesXpmath.h
// with Scalar = double, xp::FloatFloat, xp::FloatFloatFast, and long double
// (IEEE binary128 on aarch64) on the exact same stored double QU240 inputs.
//
// Build on aarch64 GB300:
//   g++ -O3 -std=c++17 -I$XPMATH_ROOT/include \
//       -I$OMEGA_SRC/components/omega/src/ocn \
//       studies/tendencies_digits/tendencies_digits_ref.cpp \
//       -o $WORK/tendencies_digits/tendencies_digits_ref

#include "TendenciesXpmath.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

static_assert(std::numeric_limits<long double>::digits == 113,
              "tendencies_digits_ref requires IEEE binary128 long double (aarch64)");

using namespace OMEGA::TendenciesXp;

template <class T>
static std::vector<T> rd(const char *dir, const char *name, size_t n) {
   std::vector<T> v(n);
   char p[1024];
   snprintf(p, sizeof p, "%s/%s", dir, name);
   FILE *fp = fopen(p, "rb");
   if (!fp || fread(v.data(), sizeof(T), n, fp) != n) {
      perror(p);
      exit(1);
   }
   fclose(fp);
   return v;
}

template <class T>
static void wr(const char *dir, const char *name, const std::vector<T> &v) {
   char p[1024];
   snprintf(p, sizeof p, "%s/%s", dir, name);
   FILE *fp = fopen(p, "wb");
   if (!fp || fwrite(v.data(), sizeof(T), v.size(), fp) != v.size()) {
      perror(p);
      exit(1);
   }
   fclose(fp);
}

struct TendParams {
   double Dt           = 600.0;
   double ViscDel2     = 1.0e3;
   double ViscDel4     = 1.2e11;
   double DivFactor    = 1.0;
   double EddyDiff2    = 10.0;
   double EddyDiff4    = 0.0;
   double Coef3rdOrder = 0.25;
   double Eps          = 1.0e-10;
};

struct Inputs {
   size_t nc, ne, nv, nl, me, me2;
   std::vector<int32_t> NEdgesOnCell, EdgesOnCell, CellsOnCell, CellsOnEdge;
   std::vector<int32_t> VerticesOnEdge, NEdgesOnEdge, EdgesOnEdge;
   std::vector<int32_t> KMinCell, KMaxCell, KMinEdge, KMaxEdge;
   std::vector<double> WeightsOnEdge, AreaCell, DcEdge, DvEdge, EdgeSignOnCell;
   std::vector<double> MeshScalingDel2, MeshScalingDel4, EdgeMask;
   std::vector<double> NormalVelocity, PseudoThickness, Temperature, Salinity;
   // Derived stored-double auxiliary inputs (identical across all Scalar types)
   std::vector<double> FluxPseudoThickEdge, MeanPseudoThickEdge;
   std::vector<double> KineticEnergyCell, VelocityDivCell, RelVortVertex;
   std::vector<double> NormRelVortEdge, NormPlanetVortEdge;
   std::vector<double> Del2DivCell, Del2RelVortVertex;
   std::vector<double> Del2TempCell, Del2SaltCell;
   std::vector<double> VertTransVel;
};

template <class Scalar> struct Outputs {
   std::vector<double> PseudoThicknessTend;
   std::vector<double> VelTend_PVHAdv;
   std::vector<double> VelTend_KEGrad;
   std::vector<double> VelTend_Diff;
   std::vector<double> VelTend_HyperDiff;
   std::vector<double> NormalVelocityTend;
   std::vector<double> FCT_HProv;
   std::vector<double> FCT_HProvInv;
   std::vector<double> TracerTend_Temp;
   std::vector<double> TracerTend_Salt;
   std::vector<double> ProvTracer_Temp;
   std::vector<double> ProvTracer_Salt;
};

// Note: for binary128 reference, we keep high-precision long double outputs
// directly so we don't lose precision before computing (cand - ref).
struct RefOutputs {
   std::vector<long double> PseudoThicknessTend;
   std::vector<long double> VelTend_PVHAdv;
   std::vector<long double> VelTend_KEGrad;
   std::vector<long double> VelTend_Diff;
   std::vector<long double> VelTend_HyperDiff;
   std::vector<long double> NormalVelocityTend;
   std::vector<long double> FCT_HProv;
   std::vector<long double> FCT_HProvInv;
   std::vector<long double> TracerTend_Temp;
   std::vector<long double> TracerTend_Salt;
   std::vector<long double> ProvTracer_Temp;
   std::vector<long double> ProvTracer_Salt;
};

template <class Scalar, class OutT>
static void runTracerOne(const Inputs &in, const TendParams &P,
                         const std::vector<double> &TrIn,
                         const std::vector<double> &Del2TrIn,
                         const std::vector<double> &HProvInvD,
                         const std::vector<double> &HProvD,
                         std::vector<OutT> &TracerTendOut,
                         std::vector<OutT> &ProvTracerOut) {
   const size_t nc = in.nc, ne = in.ne, nl = in.nl, me = in.me;
   std::vector<double> TracerCur(nc * nl, 0.0);
   std::vector<double> TracerMin(nc * nl, 0.0);
   std::vector<double> TracerMax(nc * nl, 0.0);
   std::vector<double> HighOrderFlx(ne * nl, 0.0);
   std::vector<double> LowOrderFlx(ne * nl, 0.0);
   std::vector<double> WorkTend(nc * nl, 0.0);
   std::vector<double> FlxIn(nc * nl, 0.0);
   std::vector<double> FlxOut(nc * nl, 0.0);
   std::vector<double> TendD(nc * nl, 0.0);

   // FCTTracerCurFill
   for (size_t c = 0; c < nc; ++c) {
      for (int k = in.KMinCell[c]; k <= in.KMaxCell[c]; ++k) {
         double v          = TrIn[c * nl + k];
         TracerCur[c * nl + k] = v;
         TracerMin[c * nl + k] = v;
         TracerMax[c * nl + k] = v;
      }
   }
   // FCTTracerMinMax
   for (size_t c = 0; c < nc; ++c) {
      int kmin = in.KMinCell[c], kmax = in.KMaxCell[c];
      for (int j = 0; j < in.NEdgesOnCell[c]; ++j) {
         int c2 = in.CellsOnCell[c * me + j];
         if (c2 < 0 || c2 >= (int)nc)
            continue;
         int k0 = std::max(kmin, in.KMinCell[c2]);
         int k1 = std::min(kmax, in.KMaxCell[c2]);
         for (int k = k0; k <= k1; ++k) {
            double v = TracerCur[c2 * nl + k];
            if (v > TracerMax[c * nl + k])
               TracerMax[c * nl + k] = v;
            if (v < TracerMin[c * nl + k])
               TracerMin[c * nl + k] = v;
         }
      }
   }
   // FCTHighAndLowOrderFlux (2-cell centered high-order + upwind low-order)
   for (size_t e = 0; e < ne; ++e) {
      int kmin = in.KMinEdge[e], kmax = in.KMaxEdge[e];
      if (kmin > kmax)
         continue;
      int c1 = in.CellsOnEdge[e * 2 + 0];
      int c2 = in.CellsOnEdge[e * 2 + 1];
      for (int k = kmin; k <= kmax; ++k) {
         double lowOut = 0.0, highOut = 0.0;
         fctHighAndLowOrderFinalize<Scalar>(
             0.0, in.FluxPseudoThickEdge[e * nl + k],
             in.NormalVelocity[e * nl + k], in.DvEdge[e], 0,
             TracerCur[c1 * nl + k], TracerCur[c2 * nl + k], lowOut, highOut);
         LowOrderFlx[e * nl + k]  = lowOut;
         HighOrderFlx[e * nl + k] = highOut;
      }
   }
   // FCTFluxInOut
   for (size_t c = 0; c < nc; ++c) {
      int kmin = in.KMinCell[c], kmax = in.KMaxCell[c];
      if (kmin > kmax)
         continue;
      const Scalar invA = invScalar<Scalar>(in.AreaCell[c]);
      for (int j = 0; j < in.NEdgesOnCell[c]; ++j) {
         int e = in.EdgesOnCell[c * me + j];
         const Scalar sf =
             fromDouble<Scalar>(in.EdgeSignOnCell[c * me + j]) * invA;
         int k0 = std::max(kmin, in.KMinEdge[e]);
         int k1 = std::min(kmax, in.KMaxEdge[e]);
         for (int k = k0; k <= k1; ++k) {
            double wt = 0.0, fo = 0.0, fi = 0.0;
            fctFluxInOutEdgeAccum<Scalar>(
                WorkTend[c * nl + k], FlxOut[c * nl + k], FlxIn[c * nl + k], sf,
                LowOrderFlx[e * nl + k], HighOrderFlx[e * nl + k], wt, fo, fi);
            WorkTend[c * nl + k] = wt;
            FlxOut[c * nl + k]   = fo;
            FlxIn[c * nl + k]    = fi;
         }
      }
      for (int k = kmin; k <= kmax; ++k) {
         double fi = 0.0, fo = 0.0;
         fctFluxInOutLimiters<Scalar>(
             TracerCur[c * nl + k], in.PseudoThickness[c * nl + k],
             WorkTend[c * nl + k], HProvInvD[c * nl + k], FlxOut[c * nl + k],
             FlxIn[c * nl + k], TracerMin[c * nl + k], TracerMax[c * nl + k],
             P.Dt, P.Eps, fi, fo);
         FlxIn[c * nl + k]  = fi;
         FlxOut[c * nl + k] = fo;
      }
   }
   // FCTRescaleHighOrderFlux
   for (size_t e = 0; e < ne; ++e) {
      int kmin = in.KMinEdge[e], kmax = in.KMaxEdge[e];
      if (kmin > kmax)
         continue;
      int c1 = in.CellsOnEdge[e * 2 + 0];
      int c2 = in.CellsOnEdge[e * 2 + 1];
      for (int k = kmin; k <= kmax; ++k) {
         HighOrderFlx[e * nl + k] = fctRescaleHighOrderFlux<Scalar>(
             HighOrderFlx[e * nl + k], FlxOut[c1 * nl + k], FlxIn[c2 * nl + k],
             FlxIn[c1 * nl + k], FlxOut[c2 * nl + k]);
      }
   }
   // FCTAccumulateHighOrderFlux
   for (size_t c = 0; c < nc; ++c) {
      int kmin = in.KMinCell[c], kmax = in.KMaxCell[c];
      if (kmin > kmax)
         continue;
      const Scalar invA = invScalar<Scalar>(in.AreaCell[c]);
      for (int j = 0; j < in.NEdgesOnCell[c]; ++j) {
         int e = in.EdgesOnCell[c * me + j];
         const Scalar sf =
             invA * fromDouble<Scalar>(in.EdgeSignOnCell[c * me + j]);
         int k0 = std::max(kmin, in.KMinEdge[e]);
         int k1 = std::min(kmax, in.KMaxEdge[e]);
         for (int k = k0; k <= k1; ++k) {
            WorkTend[c * nl + k] = fctAccumHighOrderEdge<Scalar>(
                WorkTend[c * nl + k], sf, HighOrderFlx[e * nl + k]);
         }
      }
      for (int k = kmin; k <= kmax; ++k) {
         double curOut = 0.0, tendOut = 0.0;
         fctAccumHighOrderFinalize<Scalar>(
             TracerCur[c * nl + k], in.PseudoThickness[c * nl + k], P.Dt,
             WorkTend[c * nl + k], HProvInvD[c * nl + k], TendD[c * nl + k],
             curOut, tendOut);
         TracerCur[c * nl + k] = curOut;
         TendD[c * nl + k]     = tendOut;
      }
   }
   // Tend:ProvTracers (uses TendD right after FCT horz adv, matching Tendencies.cpp)
   for (size_t c = 0; c < nc; ++c) {
      for (int k = in.KMinCell[c]; k <= in.KMaxCell[c]; ++k) {
         const Scalar num = fromDouble<Scalar>(TrIn[c * nl + k]) *
                                fromDouble<Scalar>(in.PseudoThickness[c * nl + k]) +
                            fromDouble<Scalar>(P.Dt) *
                                fromDouble<Scalar>(TendD[c * nl + k]);
         const Scalar res = num / fromDouble<Scalar>(HProvD[c * nl + k]);
         if constexpr (std::is_same_v<OutT, long double>) {
            ProvTracerOut[c * nl + k] = static_cast<long double>(res);
         } else {
            ProvTracerOut[c * nl + k] = toDouble<Scalar>(res);
         }
      }
   }
   // TracerDiffOnCell + TracerHyperDiffOnCell
   for (size_t c = 0; c < nc; ++c) {
      int kmin = in.KMinCell[c], kmax = in.KMaxCell[c];
      if (kmin > kmax)
         continue;
      const Scalar invA = invScalar<Scalar>(in.AreaCell[c]);
      std::vector<Scalar> diffTmp(nl, Scalar(0.0f));
      std::vector<Scalar> hypTmp(nl, Scalar(0.0f));
      for (int j = 0; j < in.NEdgesOnCell[c]; ++j) {
         int e  = in.EdgesOnCell[c * me + j];
         int c0 = in.CellsOnEdge[e * 2 + 0];
         int c1 = in.CellsOnEdge[e * 2 + 1];
         const Scalar r2 = tracerDiffEdgeFactor<Scalar>(
             in.MeshScalingDel2[e], in.DvEdge[e], in.DcEdge[e]);
         const Scalar r4 = tracerDiffEdgeFactor<Scalar>(
             in.MeshScalingDel4[e], in.DvEdge[e], in.DcEdge[e]);
         int k0 = in.KMinEdge[e], k1 = in.KMaxEdge[e];
         for (int k = k0; k <= k1; ++k) {
            tracerDiffAccum<Scalar>(
                diffTmp[k], in.EdgeMask[e * nl + k],
                in.EdgeSignOnCell[c * me + j], r2,
                in.MeanPseudoThickEdge[e * nl + k], TrIn[c0 * nl + k],
                TrIn[c1 * nl + k]);
            tracerHyperDiffAccum<Scalar>(
                hypTmp[k], in.EdgeMask[e * nl + k],
                in.EdgeSignOnCell[c * me + j], r4, Del2TrIn[c0 * nl + k],
                Del2TrIn[c1 * nl + k]);
         }
      }
      for (int k = kmin; k <= kmax; ++k) {
         Scalar t = fromDouble<Scalar>(TendD[c * nl + k]) +
                    fromDouble<Scalar>(P.EddyDiff2) * diffTmp[k] * invA;
         t = t - fromDouble<Scalar>(P.EddyDiff4) * hypTmp[k] * invA;
         if constexpr (std::is_same_v<OutT, long double>) {
            TracerTendOut[c * nl + k] = static_cast<long double>(t);
         } else {
            TracerTendOut[c * nl + k] = toDouble<Scalar>(t);
         }
      }
   }
}

template <class Scalar, class OutStruct, class OutT>
static OutStruct evaluateAll(const Inputs &in, const TendParams &P) {
   const size_t nc = in.nc, ne = in.ne, nl = in.nl, me = in.me, me2 = in.me2;
   OutStruct out;
   out.PseudoThicknessTend.assign(nc * nl, OutT(0));
   out.VelTend_PVHAdv.assign(ne * nl, OutT(0));
   out.VelTend_KEGrad.assign(ne * nl, OutT(0));
   out.VelTend_Diff.assign(ne * nl, OutT(0));
   out.VelTend_HyperDiff.assign(ne * nl, OutT(0));
   out.NormalVelocityTend.assign(ne * nl, OutT(0));
   out.FCT_HProv.assign(nc * nl, OutT(0));
   out.FCT_HProvInv.assign(nc * nl, OutT(0));
   out.TracerTend_Temp.assign(nc * nl, OutT(0));
   out.TracerTend_Salt.assign(nc * nl, OutT(0));
   out.ProvTracer_Temp.assign(nc * nl, OutT(0));
   out.ProvTracer_Salt.assign(nc * nl, OutT(0));

   auto store = [](Scalar x) -> OutT {
      if constexpr (std::is_same_v<OutT, long double>) {
         return static_cast<long double>(x);
      } else {
         return toDouble<Scalar>(x);
      }
   };

   // 1. PseudoThicknessFluxDivOnCell
   for (size_t c = 0; c < nc; ++c) {
      const Scalar invA = invScalar<Scalar>(in.AreaCell[c]);
      std::vector<Scalar> divTmp(nl, Scalar(0.0f));
      for (int j = 0; j < in.NEdgesOnCell[c]; ++j) {
         int e = in.EdgesOnCell[c * me + j];
         for (int k = in.KMinEdge[e]; k <= in.KMaxEdge[e]; ++k) {
            pseudoThickFluxDivAccum<Scalar>(
                divTmp[k], in.DvEdge[e], in.EdgeSignOnCell[c * me + j],
                in.FluxPseudoThickEdge[e * nl + k],
                in.NormalVelocity[e * nl + k], invA);
         }
      }
      for (int k = in.KMinCell[c]; k <= in.KMaxCell[c]; ++k) {
         out.PseudoThicknessTend[c * nl + k] = store(-divTmp[k]);
      }
   }

   // 2. Velocity tendencies: PVHAdv, KEGrad, Diff, HyperDiff, and combined total
   for (size_t e = 0; e < ne; ++e) {
      int kmin = in.KMinEdge[e], kmax = in.KMaxEdge[e];
      if (kmin > kmax)
         continue;
      int c0 = in.CellsOnEdge[e * 2 + 0];
      int c1 = in.CellsOnEdge[e * 2 + 1];
      int v0 = in.VerticesOnEdge[e * 2 + 0];
      int v1 = in.VerticesOnEdge[e * 2 + 1];
      const Scalar invDc = invScalar<Scalar>(in.DcEdge[e]);
      const Scalar invDv = invScalar<Scalar>(in.DvEdge[e]);

      std::vector<Scalar> vortTmp(nl, Scalar(0.0f));
      for (int j = 0; j < in.NEdgesOnEdge[e]; ++j) {
         int je = in.EdgesOnEdge[e * me2 + j];
         int k0 = std::max(kmin, in.KMinEdge[je]);
         int k1 = std::min(kmax, in.KMaxEdge[je]);
         for (int k = k0; k <= k1; ++k) {
            potentialVortHAdvAccum<Scalar>(
                vortTmp[k], in.NormRelVortEdge[e * nl + k],
                in.NormPlanetVortEdge[e * nl + k],
                in.NormRelVortEdge[je * nl + k],
                in.NormPlanetVortEdge[je * nl + k],
                in.WeightsOnEdge[e * me2 + j],
                in.FluxPseudoThickEdge[je * nl + k],
                in.NormalVelocity[je * nl + k]);
         }
      }

      for (int k = kmin; k <= kmax; ++k) {
         double mask = in.EdgeMask[e * nl + k];
         double tPV  = potentialVortHAdvStore<Scalar>(0.0, mask, vortTmp[k]);
         double tKE  = keGradUpdate<Scalar>(0.0, mask,
                                            in.KineticEnergyCell[c0 * nl + k],
                                            in.KineticEnergyCell[c1 * nl + k],
                                            invDc);
         double tD2 = velocityDiffusionUpdate<Scalar>(
             0.0, mask, P.ViscDel2, in.MeshScalingDel2[e],
             in.VelocityDivCell[c0 * nl + k], in.VelocityDivCell[c1 * nl + k],
             in.RelVortVertex[v0 * nl + k], in.RelVortVertex[v1 * nl + k],
             invDc, invDv);
         double tD4 = velocityHyperDiffUpdate<Scalar>(
             0.0, mask, P.ViscDel4, P.DivFactor, in.MeshScalingDel4[e],
             in.Del2DivCell[c0 * nl + k], in.Del2DivCell[c1 * nl + k],
             in.Del2RelVortVertex[v0 * nl + k],
             in.Del2RelVortVertex[v1 * nl + k], invDc, invDv);

         if constexpr (std::is_same_v<OutT, long double>) {
            // Keep full binary128 precision for reference
            Scalar pvS = (mask == 0.0) ? Scalar(0.0f)
                                       : fromDouble<Scalar>(mask) * vortTmp[k];
            Scalar keS = (mask == 0.0)
                             ? Scalar(0.0f)
                             : -fromDouble<Scalar>(mask) *
                                   (fromDouble<Scalar>(
                                        in.KineticEnergyCell[c1 * nl + k]) -
                                    fromDouble<Scalar>(
                                        in.KineticEnergyCell[c0 * nl + k])) *
                                   invDc;
            Scalar d2U =
                (fromDouble<Scalar>(in.VelocityDivCell[c1 * nl + k]) -
                 fromDouble<Scalar>(in.VelocityDivCell[c0 * nl + k])) *
                    invDc -
                (fromDouble<Scalar>(in.RelVortVertex[v1 * nl + k]) -
                 fromDouble<Scalar>(in.RelVortVertex[v0 * nl + k])) *
                    invDv;
            Scalar d2S = (mask == 0.0)
                             ? Scalar(0.0f)
                             : fromDouble<Scalar>(mask) *
                                   fromDouble<Scalar>(P.ViscDel2) *
                                   fromDouble<Scalar>(in.MeshScalingDel2[e]) *
                                   d2U;
            Scalar d4U =
                fromDouble<Scalar>(P.DivFactor) *
                    (fromDouble<Scalar>(in.Del2DivCell[c1 * nl + k]) -
                     fromDouble<Scalar>(in.Del2DivCell[c0 * nl + k])) *
                    invDc -
                (fromDouble<Scalar>(in.Del2RelVortVertex[v1 * nl + k]) -
                 fromDouble<Scalar>(in.Del2RelVortVertex[v0 * nl + k])) *
                    invDv;
            Scalar d4S = (mask == 0.0)
                             ? Scalar(0.0f)
                             : -fromDouble<Scalar>(mask) *
                                   fromDouble<Scalar>(P.ViscDel4) *
                                   fromDouble<Scalar>(in.MeshScalingDel4[e]) *
                                   d4U;
            out.VelTend_PVHAdv[e * nl + k]    = static_cast<long double>(pvS);
            out.VelTend_KEGrad[e * nl + k]    = static_cast<long double>(keS);
            out.VelTend_Diff[e * nl + k]      = static_cast<long double>(d2S);
            out.VelTend_HyperDiff[e * nl + k] = static_cast<long double>(d4S);
            out.NormalVelocityTend[e * nl + k] =
                static_cast<long double>(pvS + keS + d2S + d4S);
         } else {
            out.VelTend_PVHAdv[e * nl + k]    = tPV;
            out.VelTend_KEGrad[e * nl + k]    = tKE;
            out.VelTend_Diff[e * nl + k]      = tD2;
            out.VelTend_HyperDiff[e * nl + k] = tD4;
            // Chained store matching computeVelocityTendenciesOnly kernel sequence
            double tot = potentialVortHAdvStore<Scalar>(0.0, mask, vortTmp[k]);
            tot = keGradUpdate<Scalar>(tot, mask,
                                       in.KineticEnergyCell[c0 * nl + k],
                                       in.KineticEnergyCell[c1 * nl + k],
                                       invDc);
            tot = velocityDiffusionUpdate<Scalar>(
                tot, mask, P.ViscDel2, in.MeshScalingDel2[e],
                in.VelocityDivCell[c0 * nl + k],
                in.VelocityDivCell[c1 * nl + k],
                in.RelVortVertex[v0 * nl + k], in.RelVortVertex[v1 * nl + k],
                invDc, invDv);
            tot = velocityHyperDiffUpdate<Scalar>(
                tot, mask, P.ViscDel4, P.DivFactor, in.MeshScalingDel4[e],
                in.Del2DivCell[c0 * nl + k], in.Del2DivCell[c1 * nl + k],
                in.Del2RelVortVertex[v0 * nl + k],
                in.Del2RelVortVertex[v1 * nl + k], invDc, invDv);
            out.NormalVelocityTend[e * nl + k] = tot;
         }
      }
   }

   // 3. FCTProvisionaLayerThicknesses
   std::vector<double> hProvD(nc * nl, 1.0);
   std::vector<double> hProvInvD(nc * nl, 1.0);
   for (size_t c = 0; c < nc; ++c) {
      const Scalar invADt =
          fromDouble<Scalar>(P.Dt) / fromDouble<Scalar>(in.AreaCell[c]);
      for (int k = in.KMinCell[c]; k <= in.KMaxCell[c]; ++k) {
         Scalar hVal = fromDouble<Scalar>(in.PseudoThickness[c * nl + k]);
         for (int j = 0; j < in.NEdgesOnCell[c]; ++j) {
            int e = in.EdgesOnCell[c * me + j];
            if (k >= in.KMinEdge[e] && k <= in.KMaxEdge[e]) {
               fctProvThickEdgeAccum<Scalar>(
                   hVal, invADt, in.DvEdge[e], in.EdgeSignOnCell[c * me + j],
                   in.FluxPseudoThickEdge[e * nl + k],
                   in.NormalVelocity[e * nl + k]);
            }
         }
         double hOut = 0.0, hInvOut = 0.0, hNewInvOut = 0.0;
         fctProvThickFinalize<Scalar>(
             hVal, P.Dt, in.VertTransVel[c * (nl + 1) + k],
             in.VertTransVel[c * (nl + 1) + k + 1], hOut, hInvOut, hNewInvOut);
         hProvD[c * nl + k]    = hOut;
         hProvInvD[c * nl + k] = hInvOut;
         if constexpr (std::is_same_v<OutT, long double>) {
            out.FCT_HProv[c * nl + k] = static_cast<long double>(hVal);
            out.FCT_HProvInv[c * nl + k] =
                static_cast<long double>(Scalar(1.0f) / hVal);
         } else {
            out.FCT_HProv[c * nl + k]    = hOut;
            out.FCT_HProvInv[c * nl + k] = hInvOut;
         }
      }
   }

   // 4. Tracer tendencies (Temp and Salt)
   runTracerOne<Scalar, OutT>(in, P, in.Temperature, in.Del2TempCell, hProvInvD,
                              hProvD, out.TracerTend_Temp, out.ProvTracer_Temp);
   runTracerOne<Scalar, OutT>(in, P, in.Salinity, in.Del2SaltCell, hProvInvD,
                              hProvD, out.TracerTend_Salt, out.ProvTracer_Salt);
   return out;
}

static void compareAndWrite(const char *dir, const char *qname,
                            const char *tname,
                            const std::vector<long double> &ref,
                            const std::vector<double> &cand) {
   const size_t n = ref.size();
   std::vector<double> ref_hi(n), abs_err(n), rel_err(n);
   std::vector<uint8_t> finite(n);
   for (size_t i = 0; i < n; ++i) {
      ref_hi[i] = static_cast<double>(ref[i]);
      bool fin  = std::isfinite(cand[i]);
      finite[i] = fin ? 1 : 0;
      if (!fin) {
         abs_err[i] = std::numeric_limits<double>::quiet_NaN();
         rel_err[i] = std::numeric_limits<double>::quiet_NaN();
      } else {
         long double err = std::fabs(static_cast<long double>(cand[i]) - ref[i]);
         long double ar  = std::fabs(ref[i]);
         abs_err[i]      = static_cast<double>(err);
         rel_err[i]      = (ar > 0.0L) ? static_cast<double>(err / ar)
                                       : (err == 0.0L ? 0.0 : 1e300);
      }
   }
   std::string base = std::string(qname) + "_" + tname;
   if (std::string(tname) == "double") {
      wr(dir, (std::string(qname) + "_ref_hi.bin").c_str(), ref_hi);
   }
   wr(dir, (base + "_abs.bin").c_str(), abs_err);
   wr(dir, (base + "_rel.bin").c_str(), rel_err);
   wr(dir, (base + "_fin.bin").c_str(), finite);
}

int main(int argc, char **argv) {
   if (argc < 8) {
      fprintf(stderr, "usage: %s <dir> <nc> <ne> <nv> <nl> <me> <me2>\n", argv[0]);
      return 2;
   }
   const char *dir = argv[1];
   Inputs in;
   in.nc  = std::stoull(argv[2]);
   in.ne  = std::stoull(argv[3]);
   in.nv  = std::stoull(argv[4]);
   in.nl  = std::stoull(argv[5]);
   in.me  = std::stoull(argv[6]);
   in.me2 = std::stoull(argv[7]);

   in.NEdgesOnCell        = rd<int32_t>(dir, "NEdgesOnCell.bin", in.nc);
   in.EdgesOnCell         = rd<int32_t>(dir, "EdgesOnCell.bin", in.nc * in.me);
   in.CellsOnCell         = rd<int32_t>(dir, "CellsOnCell.bin", in.nc * in.me);
   in.CellsOnEdge         = rd<int32_t>(dir, "CellsOnEdge.bin", in.ne * 2);
   in.VerticesOnEdge      = rd<int32_t>(dir, "VerticesOnEdge.bin", in.ne * 2);
   in.NEdgesOnEdge        = rd<int32_t>(dir, "NEdgesOnEdge.bin", in.ne);
   in.EdgesOnEdge         = rd<int32_t>(dir, "EdgesOnEdge.bin", in.ne * in.me2);
   in.KMinCell            = rd<int32_t>(dir, "KMinCell.bin", in.nc);
   in.KMaxCell            = rd<int32_t>(dir, "KMaxCell.bin", in.nc);
   in.KMinEdge            = rd<int32_t>(dir, "KMinEdge.bin", in.ne);
   in.KMaxEdge            = rd<int32_t>(dir, "KMaxEdge.bin", in.ne);
   in.WeightsOnEdge       = rd<double>(dir, "WeightsOnEdge.bin", in.ne * in.me2);
   in.AreaCell            = rd<double>(dir, "AreaCell.bin", in.nc);
   in.DcEdge              = rd<double>(dir, "DcEdge.bin", in.ne);
   in.DvEdge              = rd<double>(dir, "DvEdge.bin", in.ne);
   in.EdgeSignOnCell      = rd<double>(dir, "EdgeSignOnCell.bin", in.nc * in.me);
   in.MeshScalingDel2     = rd<double>(dir, "MeshScalingDel2.bin", in.ne);
   in.MeshScalingDel4     = rd<double>(dir, "MeshScalingDel4.bin", in.ne);
   in.EdgeMask            = rd<double>(dir, "EdgeMask.bin", in.ne * in.nl);
   in.NormalVelocity      = rd<double>(dir, "NormalVelocity.bin", in.ne * in.nl);
   in.PseudoThickness     = rd<double>(dir, "PseudoThickness.bin", in.nc * in.nl);
   in.Temperature         = rd<double>(dir, "Temperature.bin", in.nc * in.nl);
   in.Salinity            = rd<double>(dir, "Salinity.bin", in.nc * in.nl);
   in.FluxPseudoThickEdge = rd<double>(dir, "FluxPseudoThickEdge.bin", in.ne * in.nl);
   in.MeanPseudoThickEdge = rd<double>(dir, "MeanPseudoThickEdge.bin", in.ne * in.nl);
   in.KineticEnergyCell   = rd<double>(dir, "KineticEnergyCell.bin", in.nc * in.nl);
   in.VelocityDivCell     = rd<double>(dir, "VelocityDivCell.bin", in.nc * in.nl);
   in.RelVortVertex       = rd<double>(dir, "RelVortVertex.bin", in.nv * in.nl);
   in.NormRelVortEdge     = rd<double>(dir, "NormRelVortEdge.bin", in.ne * in.nl);
   in.NormPlanetVortEdge  = rd<double>(dir, "NormPlanetVortEdge.bin", in.ne * in.nl);
   in.Del2DivCell         = rd<double>(dir, "Del2DivCell.bin", in.nc * in.nl);
   in.Del2RelVortVertex   = rd<double>(dir, "Del2RelVortVertex.bin", in.nv * in.nl);
   in.Del2TempCell        = rd<double>(dir, "Del2TempCell.bin", in.nc * in.nl);
   in.Del2SaltCell        = rd<double>(dir, "Del2SaltCell.bin", in.nc * in.nl);
   in.VertTransVel        = rd<double>(dir, "VertTransVel.bin", in.nc * (in.nl + 1));

   TendParams P;
   auto ref = evaluateAll<long double, RefOutputs, long double>(in, P);
   auto o64 = evaluateAll<double, Outputs<double>, double>(in, P);
   auto off = evaluateAll<xp::FloatFloat, Outputs<xp::FloatFloat>, double>(in, P);
   auto ofa = evaluateAll<xp::FloatFloatFast, Outputs<xp::FloatFloatFast>, double>(in, P);

#define DO_Q(Q)                                            \
   compareAndWrite(dir, #Q, "double", ref.Q, o64.Q);       \
   compareAndWrite(dir, #Q, "ff", ref.Q, off.Q);           \
   compareAndWrite(dir, #Q, "ff_fast", ref.Q, ofa.Q);

   DO_Q(PseudoThicknessTend)
   DO_Q(VelTend_PVHAdv)
   DO_Q(VelTend_KEGrad)
   DO_Q(VelTend_Diff)
   DO_Q(VelTend_HyperDiff)
   DO_Q(NormalVelocityTend)
   DO_Q(FCT_HProv)
   DO_Q(FCT_HProvInv)
   DO_Q(TracerTend_Temp)
   DO_Q(TracerTend_Salt)
   DO_Q(ProvTracer_Temp)
   DO_Q(ProvTracer_Salt)
#undef DO_Q
   printf("tendencies_digits_ref: OK\n");
   return 0;
}
