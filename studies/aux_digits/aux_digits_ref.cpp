// Binary128 reference & multi-Scalar evaluator for Omega's AuxiliaryState kernels
// on a stored QU240 5-step double state.
//
// Instantiates the EXACT same Scalar-templated helpers from AuxiliaryStateXpmath.h
// with Scalar = double, xp::FloatFloat, xp::FloatFloatFast, and long double
// (IEEE binary128 on aarch64) on the exact same stored double QU240 inputs.
//
// Build on aarch64 GB300:
//   g++ -O3 -std=c++17 -I$XPMATH_ROOT/include \
//       -I$OMEGA_SRC/components/omega/src/ocn \
//       studies/aux_digits/aux_digits_ref.cpp \
//       -o $WORK/aux_digits/aux_digits_ref

#include "AuxiliaryStateXpmath.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

static_assert(std::numeric_limits<long double>::digits == 113,
              "aux_digits_ref requires IEEE binary128 long double (aarch64)");

using namespace OMEGA::AuxStateXp;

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

struct AuxParams {
   double Dt             = 600.0;
   double ReferenceDepth = 10.0;
   double DenThreshold   = 0.03;
};

struct Inputs {
   size_t nc, ne, nv, nl, me, vd;
   // Mesh connectivity (sentinel indices = nc / ne / nv)
   std::vector<int32_t> NEdgesOnCell, EdgesOnCell, CellsOnEdge;
   std::vector<int32_t> VerticesOnEdge, CellsOnVertex, EdgesOnVertex;
   // VertCoord bounds (length nc+1 / ne+1 / nv+1 with sentinels at end)
   std::vector<int32_t> MinLayerCell, MaxLayerCell;
   std::vector<int32_t> MinLayerEdgeBot, MaxLayerEdgeTop;
   std::vector<int32_t> MinLayerEdgeTop, MaxLayerEdgeBot;
   std::vector<int32_t> MinLayerVertexTop, MaxLayerVertexBot;
   // Geometry
   std::vector<double> AreaCell, AreaTriangle, DcEdge, DvEdge;
   std::vector<double> EdgeSignOnCell, EdgeSignOnVertex;
   std::vector<double> KiteAreasOnVertex, FVertex;
   std::vector<double> EdgeMask;
   // State & stored-double inputs (identical across all Scalar tiers)
   std::vector<double> NormalVelocity, PseudoThickness, Temperature, Salinity;
   std::vector<double> SpecVolDisplaced, GeomZInterface, GeomZMid;
   // Stored-double intermediate inputs for chained kernels so each kernel's
   // arithmetic precision is evaluated cleanly from stored double arrays:
   std::vector<double> MeanPseudoThickEdgeIn, FluxPseudoThickEdgeIn;
   std::vector<double> VelocityDivCellIn, RelVortVertexIn;
   std::vector<double> NormRelVortVertexIn, NormPlanetVortVertexIn;
   std::vector<double> Del2EdgeIn;
};

template <class OutT> struct AuxOutputs {
   std::vector<OutT> MeanPseudoThickEdge;
   std::vector<OutT> ProvPseudoThickness;
   std::vector<OutT> KineticEnergyCell;
   std::vector<OutT> VelocityDivCell;
   std::vector<OutT> RelVortVertex;
   std::vector<OutT> NormRelVortVertex;
   std::vector<OutT> NormPlanetVortVertex;
   std::vector<OutT> NormRelVortEdge;
   std::vector<OutT> NormPlanetVortEdge;
   std::vector<OutT> Del2Edge;
   std::vector<OutT> Del2DivCell;
   std::vector<OutT> Del2RelVortVertex;
   std::vector<OutT> Del2Tracer_Temp;
   std::vector<OutT> Del2Tracer_Salt;
   std::vector<OutT> DenMixLayerDepth;
   std::vector<int32_t> DenMixLayerIndex;
};

template <class Scalar, class OutT>
static inline OutT castOut(Scalar X) {
   return static_cast<OutT>(toDouble<Scalar>(X));
}

template <>
inline long double castOut<long double, long double>(long double X) {
   return X;
}

template <class Scalar, class OutT>
static AuxOutputs<OutT> evaluateAll(const Inputs &in, const AuxParams &P) {
   const size_t nc = in.nc, ne = in.ne, nv = in.nv, nl = in.nl;
   const size_t me = in.me, vd = in.vd;
   AuxOutputs<OutT> out;

   out.MeanPseudoThickEdge.assign(ne * nl, OutT(0));
   out.ProvPseudoThickness.assign(nc * nl, OutT(0));
   out.KineticEnergyCell.assign(nc * nl, OutT(0));
   out.VelocityDivCell.assign(nc * nl, OutT(0));
   out.RelVortVertex.assign(nv * nl, OutT(0));
   out.NormRelVortVertex.assign(nv * nl, OutT(0));
   out.NormPlanetVortVertex.assign(nv * nl, OutT(0));
   out.NormRelVortEdge.assign(ne * nl, OutT(0));
   out.NormPlanetVortEdge.assign(ne * nl, OutT(0));
   out.Del2Edge.assign(ne * nl, OutT(0));
   out.Del2DivCell.assign(nc * nl, OutT(0));
   out.Del2RelVortVertex.assign(nv * nl, OutT(0));
   out.Del2Tracer_Temp.assign(nc * nl, OutT(0));
   out.Del2Tracer_Salt.assign(nc * nl, OutT(0));
   out.DenMixLayerDepth.assign(nc, OutT(0));
   out.DenMixLayerIndex.assign(nc, 0);

   // 1. PseudoThicknessAuxVars::computeVarsOnEdge -> MeanPseudoThickEdge
   for (size_t e = 0; e < ne; ++e) {
      const int c0   = in.CellsOnEdge[e * 2 + 0];
      const int c1   = in.CellsOnEdge[e * 2 + 1];
      const int kmin = in.MinLayerEdgeBot[e];
      const int kmax = in.MaxLayerEdgeTop[e];
      for (int k = kmin; k <= kmax; ++k) {
         const Scalar m = scalePow2(
             fromDouble<Scalar>(in.PseudoThickness[c0 * nl + k]) +
                 fromDouble<Scalar>(in.PseudoThickness[c1 * nl + k]),
             0.5f);
         out.MeanPseudoThickEdge[e * nl + k] = castOut<Scalar, OutT>(m);
      }
   }

   // 2. PseudoThicknessAuxVars::computeVarsOnCells -> ProvPseudoThickness
   for (size_t c = 0; c < nc; ++c) {
      std::vector<Scalar> tmp(nl, Scalar(0.0f));
      const Scalar dtInvA = pseudoThickCellDtInvArea<Scalar>(P.Dt, in.AreaCell[c]);
      for (int j = 0; j < in.NEdgesOnCell[c]; ++j) {
         const int e     = in.EdgesOnCell[c * me + j];
         const int k0    = in.MinLayerEdgeBot[e];
         const int k1    = in.MaxLayerEdgeTop[e];
         const Scalar fac = pseudoThickCellEdgeFactor<Scalar>(
             dtInvA, in.DvEdge[e], in.EdgeSignOnCell[c * me + j]);
         for (int k = k0; k <= k1; ++k) {
            pseudoThickCellAccum<Scalar>(
                tmp[k], fac, in.FluxPseudoThickEdgeIn[e * nl + k],
                in.NormalVelocity[e * nl + k]);
         }
      }
      for (int k = in.MinLayerCell[c]; k <= in.MaxLayerCell[c]; ++k) {
         const Scalar val =
             fromDouble<Scalar>(in.PseudoThickness[c * nl + k]) + tmp[k];
         out.ProvPseudoThickness[c * nl + k] = castOut<Scalar, OutT>(val);
      }
   }

   // 3. KineticAuxVars::computeVarsOnCell -> KineticEnergyCell, VelocityDivCell
   for (size_t c = 0; c < nc; ++c) {
      const Scalar invA = invScalar<Scalar>(in.AreaCell[c]);
      std::vector<Scalar> keTmp(nl, Scalar(0.0f));
      std::vector<Scalar> divTmp(nl, Scalar(0.0f));
      const int kmin = in.MinLayerCell[c];
      const int kmax = in.MaxLayerCell[c];
      for (int j = 0; j < in.NEdgesOnCell[c]; ++j) {
         const int e = in.EdgesOnCell[c * me + j];
         Scalar keFac, divFac;
         kineticEdgeFactors<Scalar>(in.DvEdge[e], in.DcEdge[e],
                                    in.EdgeSignOnCell[c * me + j], invA, keFac,
                                    divFac);
         for (int k = kmin; k <= kmax; ++k) {
            kineticAccum<Scalar>(keTmp[k], divTmp[k], keFac, divFac,
                                 in.NormalVelocity[e * nl + k]);
         }
      }
      for (int k = kmin; k <= kmax; ++k) {
         out.KineticEnergyCell[c * nl + k] = castOut<Scalar, OutT>(keTmp[k]);
         out.VelocityDivCell[c * nl + k]   = castOut<Scalar, OutT>(divTmp[k]);
      }
   }

   // 4. VorticityAuxVars::computeVarsOnVertex
   for (size_t v = 0; v < nv; ++v) {
      const int kmin = in.MinLayerVertexTop[v];
      const int kmax = in.MaxLayerVertexBot[v];
      if (kmin > kmax)
         continue;
      const Scalar invAT = invScalar<Scalar>(in.AreaTriangle[v]);
      std::vector<Scalar> hVert(nl, Scalar(0.0f));
      std::vector<Scalar> rvTmp(nl, Scalar(0.0f));
      for (size_t j = 0; j < vd; ++j) {
         const int c  = in.CellsOnVertex[v * vd + j];
         const int c0 = in.MinLayerCell[c];
         const int c1 = in.MaxLayerCell[c];
         const Scalar kFac =
             vorticityKiteFactor<Scalar>(invAT, in.KiteAreasOnVertex[v * vd + j]);
         for (int k = c0; k <= c1; ++k) {
            vorticityAccum<Scalar>(hVert[k], kFac,
                                   in.PseudoThickness[c * nl + k]);
         }
         const int e  = in.EdgesOnVertex[v * vd + j];
         const int e0 = in.MinLayerEdgeTop[e];
         const int e1 = in.MaxLayerEdgeBot[e];
         const Scalar eFac = vorticityEdgeFactor<Scalar>(
             invAT, in.DcEdge[e], in.EdgeSignOnVertex[v * vd + j]);
         for (int k = e0; k <= e1; ++k) {
            vorticityAccum<Scalar>(rvTmp[k], eFac,
                                   in.NormalVelocity[e * nl + k]);
         }
      }
      const Scalar fVert = fromDouble<Scalar>(in.FVertex[v]);
      for (int k = kmin; k <= kmax; ++k) {
         const Scalar invH = Scalar(1.0f) / hVert[k];
         out.RelVortVertex[v * nl + k] = castOut<Scalar, OutT>(rvTmp[k]);
         out.NormRelVortVertex[v * nl + k] =
             castOut<Scalar, OutT>(rvTmp[k] * invH);
         out.NormPlanetVortVertex[v * nl + k] =
             castOut<Scalar, OutT>(fVert * invH);
      }
   }

   // 5. VorticityAuxVars::computeVarsOnEdge
   for (size_t e = 0; e < ne; ++e) {
      const int v0   = in.VerticesOnEdge[e * 2 + 0];
      const int v1   = in.VerticesOnEdge[e * 2 + 1];
      const int kmin = in.MinLayerEdgeTop[e];
      const int kmax = in.MaxLayerEdgeBot[e];
      for (int k = kmin; k <= kmax; ++k) {
         const Scalar nrv = scalePow2(
             fromDouble<Scalar>(in.NormRelVortVertexIn[v0 * nl + k]) +
                 fromDouble<Scalar>(in.NormRelVortVertexIn[v1 * nl + k]),
             0.5f);
         const Scalar npv = scalePow2(
             fromDouble<Scalar>(in.NormPlanetVortVertexIn[v0 * nl + k]) +
                 fromDouble<Scalar>(in.NormPlanetVortVertexIn[v1 * nl + k]),
             0.5f);
         out.NormRelVortEdge[e * nl + k]    = castOut<Scalar, OutT>(nrv);
         out.NormPlanetVortEdge[e * nl + k] = castOut<Scalar, OutT>(npv);
      }
   }

   // 6. VelocityDel2AuxVars::computeVarsOnEdge
   for (size_t e = 0; e < ne; ++e) {
      const int c0   = in.CellsOnEdge[e * 2 + 0];
      const int c1   = in.CellsOnEdge[e * 2 + 1];
      const int v0   = in.VerticesOnEdge[e * 2 + 0];
      const int v1   = in.VerticesOnEdge[e * 2 + 1];
      const int kmin = in.MinLayerEdgeBot[e];
      const int kmax = in.MaxLayerEdgeTop[e];
      if (kmin > kmax)
         continue;
      Scalar invDc, invDv;
      velDel2EdgeInvLengths<Scalar>(in.DcEdge[e], in.DvEdge[e], invDc, invDv);
      for (int k = kmin; k <= kmax; ++k) {
         const double mask = in.EdgeMask[e * nl + k];
         const Scalar curlVort =
             -(fromDouble<Scalar>(in.RelVortVertexIn[v1 * nl + k]) -
               fromDouble<Scalar>(in.RelVortVertexIn[v0 * nl + k])) *
             invDv;
         Scalar res = curlVort;
         if (mask != 0.0) {
            const Scalar gradDiv =
                (fromDouble<Scalar>(in.VelocityDivCellIn[c1 * nl + k]) -
                 fromDouble<Scalar>(in.VelocityDivCellIn[c0 * nl + k])) *
                invDc;
            res = fromDouble<Scalar>(mask) * gradDiv + curlVort;
         }
         out.Del2Edge[e * nl + k] = castOut<Scalar, OutT>(res);
      }
   }

   // 7. VelocityDel2AuxVars::computeVarsOnCell
   for (size_t c = 0; c < nc; ++c) {
      const Scalar invA = invScalar<Scalar>(in.AreaCell[c]);
      std::vector<Scalar> tmp(nl, Scalar(0.0f));
      for (int j = 0; j < in.NEdgesOnCell[c]; ++j) {
         const int e  = in.EdgesOnCell[c * me + j];
         const int k0 = in.MinLayerEdgeBot[e];
         const int k1 = in.MaxLayerEdgeTop[e];
         const Scalar fac = velDel2CellEdgeFactor<Scalar>(
             in.DvEdge[e], invA, in.EdgeSignOnCell[c * me + j]);
         for (int k = k0; k <= k1; ++k) {
            velDel2CellAccum<Scalar>(tmp[k], fac, in.Del2EdgeIn[e * nl + k]);
         }
      }
      for (int k = in.MinLayerCell[c]; k <= in.MaxLayerCell[c]; ++k) {
         out.Del2DivCell[c * nl + k] = castOut<Scalar, OutT>(tmp[k]);
      }
   }

   // 8. VelocityDel2AuxVars::computeVarsOnVertex
   for (size_t v = 0; v < nv; ++v) {
      const int kmin = in.MinLayerVertexTop[v];
      const int kmax = in.MaxLayerVertexBot[v];
      if (kmin > kmax)
         continue;
      const Scalar invAT = invScalar<Scalar>(in.AreaTriangle[v]);
      std::vector<Scalar> tmp(nl, Scalar(0.0f));
      for (size_t j = 0; j < vd; ++j) {
         const int e  = in.EdgesOnVertex[v * vd + j];
         const int k0 = in.MinLayerEdgeTop[e];
         const int k1 = in.MaxLayerEdgeBot[e];
         const Scalar fac = velDel2VertexEdgeFactor<Scalar>(
             invAT, in.DcEdge[e], in.EdgeSignOnVertex[v * vd + j]);
         for (int k = k0; k <= k1; ++k) {
            velDel2VertexAccum<Scalar>(tmp[k], fac, in.Del2EdgeIn[e * nl + k]);
         }
      }
      for (int k = kmin; k <= kmax; ++k) {
         out.Del2RelVortVertex[v * nl + k] = castOut<Scalar, OutT>(tmp[k]);
      }
   }

   // 9. TracerAuxVars::computeVarsOnCells (Temperature & Salinity)
   auto runTracerDel2 = [&](const std::vector<double> &tr,
                            std::vector<OutT> &dst) {
      for (size_t c = 0; c < nc; ++c) {
         const Scalar invA = invScalar<Scalar>(in.AreaCell[c]);
         std::vector<Scalar> tmp(nl, Scalar(0.0f));
         for (int j = 0; j < in.NEdgesOnCell[c]; ++j) {
            const int e  = in.EdgesOnCell[c * me + j];
            const int c0 = in.CellsOnEdge[e * 2 + 0];
            const int c1 = in.CellsOnEdge[e * 2 + 1];
            const Scalar sDvDc = tracerDel2EdgeFactor<Scalar>(
                in.EdgeSignOnCell[c * me + j], in.DvEdge[e], in.DcEdge[e]);
            const int k0 = in.MinLayerEdgeBot[e];
            const int k1 = in.MaxLayerEdgeTop[e];
            for (int k = k0; k <= k1; ++k) {
               tracerDel2Accum<Scalar>(
                   tmp[k], in.EdgeMask[e * nl + k], sDvDc,
                   in.MeanPseudoThickEdgeIn[e * nl + k], tr[c0 * nl + k],
                   tr[c1 * nl + k]);
            }
         }
         for (int k = in.MinLayerCell[c]; k <= in.MaxLayerCell[c]; ++k) {
            dst[c * nl + k] = castOut<Scalar, OutT>(tmp[k] * invA);
         }
      }
   };
   runTracerDel2(in.Temperature, out.Del2Tracer_Temp);
   runTracerDel2(in.Salinity, out.Del2Tracer_Salt);

   // 10. MixedLayerAuxVars::computeVarsOnCell -> DenMixLayerDepth, DenMixLayerIndex
   const size_t nlp1     = nl + 1;
   const Scalar refDepth = fromDouble<Scalar>(P.ReferenceDepth);
   const Scalar denThr   = fromDouble<Scalar>(P.DenThreshold);
   for (size_t c = 0; c < nc; ++c) {
      const int kmin = in.MinLayerCell[c];
      const int kmax = in.MaxLayerCell[c];
      if (kmin > kmax)
         continue;
      const Scalar ssh = fromDouble<Scalar>(in.GeomZInterface[c * nlp1 + kmin]);

      int kRef = -1;
      for (int k = kmin + 1; k <= kmax; ++k) {
         const Scalar depth =
             mixedLayerDepthAt<Scalar>(ssh, in.GeomZInterface[c * nlp1 + k]);
         if (depth >= refDepth) {
            kRef = k;
            break;
         }
      }
      if (kRef == -1) {
         out.DenMixLayerIndex[c] = kmax;
         out.DenMixLayerDepth[c] = castOut<Scalar, OutT>(
             mixedLayerDepthAt<Scalar>(ssh, in.GeomZMid[c * nl + kmax]));
         continue;
      }
      const int kRefM1 = std::max(kRef - 1, kmin);
      const Scalar depthKRef =
          mixedLayerDepthAt<Scalar>(ssh, in.GeomZMid[c * nl + kRef]);
      const Scalar depthKRefM1 =
          mixedLayerDepthAt<Scalar>(ssh, in.GeomZMid[c * nl + kRefM1]);
      const Scalar refSv = mixedLayerRefSpecVol<Scalar>(
          refDepth, in.SpecVolDisplaced[c * nl + kRef], depthKRef,
          in.SpecVolDisplaced[c * nl + kRefM1], depthKRefM1);
      const Scalar thresh = denThr * refSv;

      int kDen = -1;
      for (int k = kRefM1; k <= kmax; ++k) {
         if (mixedLayerDenFactor<Scalar>(refSv, in.SpecVolDisplaced[c * nl + k]) >=
             thresh) {
            kDen = k;
            break;
         }
      }
      if (kDen == -1) {
         out.DenMixLayerIndex[c] = kmax;
         out.DenMixLayerDepth[c] = castOut<Scalar, OutT>(
             mixedLayerDepthAt<Scalar>(ssh, in.GeomZMid[c * nl + kmax]));
      } else {
         const int kDenM1 = std::max(kDen - 1, kmin);
         const Scalar depthKDen =
             mixedLayerDepthAt<Scalar>(ssh, in.GeomZMid[c * nl + kDen]);
         const Scalar depthKDenM1 =
             mixedLayerDepthAt<Scalar>(ssh, in.GeomZMid[c * nl + kDenM1]);
         const Scalar facKDen = mixedLayerDenFactor<Scalar>(
             refSv, in.SpecVolDisplaced[c * nl + kDen]);
         const Scalar facKDenM1 = mixedLayerDenFactor<Scalar>(
             refSv, in.SpecVolDisplaced[c * nl + kDenM1]);
         const Scalar mld = xpClamp<Scalar>(
             linearInterp<Scalar>(thresh, depthKDen, facKDen, depthKDenM1,
                                  facKDenM1),
             depthKDenM1, depthKDen);
         out.DenMixLayerIndex[c] = kDen;
         out.DenMixLayerDepth[c] = castOut<Scalar, OutT>(mld);
      }
   }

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
      fprintf(stderr, "usage: %s <dir> <nc> <ne> <nv> <nl> <me> <vd>\n", argv[0]);
      return 2;
   }
   const char *dir = argv[1];
   Inputs in;
   in.nc = std::stoull(argv[2]);
   in.ne = std::stoull(argv[3]);
   in.nv = std::stoull(argv[4]);
   in.nl = std::stoull(argv[5]);
   in.me = std::stoull(argv[6]);
   in.vd = std::stoull(argv[7]);

   const size_t ncp1 = in.nc + 1;
   const size_t nep1 = in.ne + 1;
   const size_t nvp1 = in.nv + 1;

   in.NEdgesOnCell      = rd<int32_t>(dir, "NEdgesOnCell.bin", in.nc);
   in.EdgesOnCell       = rd<int32_t>(dir, "EdgesOnCell.bin", in.nc * in.me);
   in.CellsOnEdge       = rd<int32_t>(dir, "CellsOnEdge.bin", in.ne * 2);
   in.VerticesOnEdge    = rd<int32_t>(dir, "VerticesOnEdge.bin", in.ne * 2);
   in.CellsOnVertex     = rd<int32_t>(dir, "CellsOnVertex.bin", in.nv * in.vd);
   in.EdgesOnVertex     = rd<int32_t>(dir, "EdgesOnVertex.bin", in.nv * in.vd);
   in.MinLayerCell      = rd<int32_t>(dir, "MinLayerCell.bin", ncp1);
   in.MaxLayerCell      = rd<int32_t>(dir, "MaxLayerCell.bin", ncp1);
   in.MinLayerEdgeBot   = rd<int32_t>(dir, "MinLayerEdgeBot.bin", nep1);
   in.MaxLayerEdgeTop   = rd<int32_t>(dir, "MaxLayerEdgeTop.bin", nep1);
   in.MinLayerEdgeTop   = rd<int32_t>(dir, "MinLayerEdgeTop.bin", nep1);
   in.MaxLayerEdgeBot   = rd<int32_t>(dir, "MaxLayerEdgeBot.bin", nep1);
   in.MinLayerVertexTop = rd<int32_t>(dir, "MinLayerVertexTop.bin", nvp1);
   in.MaxLayerVertexBot = rd<int32_t>(dir, "MaxLayerVertexBot.bin", nvp1);

   in.AreaCell          = rd<double>(dir, "AreaCell.bin", in.nc);
   in.AreaTriangle      = rd<double>(dir, "AreaTriangle.bin", in.nv);
   in.DcEdge            = rd<double>(dir, "DcEdge.bin", nep1);
   in.DvEdge            = rd<double>(dir, "DvEdge.bin", nep1);
   in.EdgeSignOnCell    = rd<double>(dir, "EdgeSignOnCell.bin", in.nc * in.me);
   in.EdgeSignOnVertex  = rd<double>(dir, "EdgeSignOnVertex.bin", in.nv * in.vd);
   in.KiteAreasOnVertex = rd<double>(dir, "KiteAreasOnVertex.bin", in.nv * in.vd);
   in.FVertex           = rd<double>(dir, "FVertex.bin", in.nv);
   in.EdgeMask          = rd<double>(dir, "EdgeMask.bin", nep1 * in.nl);

   in.NormalVelocity         = rd<double>(dir, "NormalVelocity.bin", nep1 * in.nl);
   in.PseudoThickness        = rd<double>(dir, "PseudoThickness.bin", ncp1 * in.nl);
   in.Temperature            = rd<double>(dir, "Temperature.bin", ncp1 * in.nl);
   in.Salinity               = rd<double>(dir, "Salinity.bin", ncp1 * in.nl);
   in.SpecVolDisplaced       = rd<double>(dir, "SpecVolDisplaced.bin", in.nc * in.nl);
   in.GeomZInterface         = rd<double>(dir, "GeomZInterface.bin", in.nc * (in.nl + 1));
   in.GeomZMid               = rd<double>(dir, "GeomZMid.bin", in.nc * in.nl);
   in.MeanPseudoThickEdgeIn  = rd<double>(dir, "MeanPseudoThickEdgeIn.bin", nep1 * in.nl);
   in.FluxPseudoThickEdgeIn  = rd<double>(dir, "FluxPseudoThickEdgeIn.bin", nep1 * in.nl);
   in.VelocityDivCellIn      = rd<double>(dir, "VelocityDivCellIn.bin", ncp1 * in.nl);
   in.RelVortVertexIn        = rd<double>(dir, "RelVortVertexIn.bin", nvp1 * in.nl);
   in.NormRelVortVertexIn    = rd<double>(dir, "NormRelVortVertexIn.bin", nvp1 * in.nl);
   in.NormPlanetVortVertexIn = rd<double>(dir, "NormPlanetVortVertexIn.bin", nvp1 * in.nl);
   in.Del2EdgeIn             = rd<double>(dir, "Del2EdgeIn.bin", nep1 * in.nl);

   AuxParams P;
   auto ref = evaluateAll<long double, long double>(in, P);
   auto o64 = evaluateAll<double, double>(in, P);
   auto off = evaluateAll<xp::FloatFloat, double>(in, P);
   auto ofa = evaluateAll<xp::FloatFloatFast, double>(in, P);

#define DO_Q(Q)                                            \
   compareAndWrite(dir, #Q, "double", ref.Q, o64.Q);       \
   compareAndWrite(dir, #Q, "ff", ref.Q, off.Q);           \
   compareAndWrite(dir, #Q, "ff_fast", ref.Q, ofa.Q);

   DO_Q(MeanPseudoThickEdge)
   DO_Q(ProvPseudoThickness)
   DO_Q(KineticEnergyCell)
   DO_Q(VelocityDivCell)
   DO_Q(RelVortVertex)
   DO_Q(NormRelVortVertex)
   DO_Q(NormPlanetVortVertex)
   DO_Q(NormRelVortEdge)
   DO_Q(NormPlanetVortEdge)
   DO_Q(Del2Edge)
   DO_Q(Del2DivCell)
   DO_Q(Del2RelVortVertex)
   DO_Q(Del2Tracer_Temp)
   DO_Q(Del2Tracer_Salt)
   DO_Q(DenMixLayerDepth)
#undef DO_Q

   size_t mldIdxDiff64 = 0, mldIdxDiffFf = 0, mldIdxDiffFff = 0;
   for (size_t c = 0; c < in.nc; ++c) {
      if (o64.DenMixLayerIndex[c] != ref.DenMixLayerIndex[c])
         ++mldIdxDiff64;
      if (off.DenMixLayerIndex[c] != ref.DenMixLayerIndex[c])
         ++mldIdxDiffFf;
      if (ofa.DenMixLayerIndex[c] != ref.DenMixLayerIndex[c])
         ++mldIdxDiffFff;
   }
   printf("DenMixLayerIndex mismatches vs binary128 (of %zu cells): "
          "double=%zu ff=%zu ff_fast=%zu\n",
          in.nc, mldIdxDiff64, mldIdxDiffFf, mldIdxDiffFff);
   printf("aux_digits_ref: OK\n");
   return 0;
}
