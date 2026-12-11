// Binary128 reference & multi-Scalar evaluator for Omega's 4 VertMix kernels
// on a stored QU240 double state.
//
// Instantiates the EXACT same Scalar-templated helpers from VertMixXpmath.h
// with Scalar = double, xp::FloatFloat, xp::FloatFloatFast, and long double
// (IEEE binary128 on aarch64) on the exact same stored double QU240 inputs.
//
// Build on aarch64 GB300:
//   g++ -O3 -std=c++17 -I$XPMATH_ROOT/include \
//       -I$OMEGA_SRC/components/omega/src/ocn \
//       studies/vertmix_digits/vertmix_digits_ref.cpp -o $WORK/vertmix_digits/vertmix_digits_ref
//
// Usage:
//   vertmix_digits_ref <dir> <ncell> <nedge> <nlay> <max_edges> <max_edges2>

#include "VertMixXpmath.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

static_assert(std::numeric_limits<long double>::digits == 113,
              "vertmix_digits_ref requires IEEE binary128 long double (aarch64)");

using namespace OMEGA::VertMixXp;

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

// QU240 VertMix configuration constants (matching configs/qu240_omega.yml)
struct VertMixParams {
   double DT                      = 600.0;
   double RhoSw                   = 1026.0;
   double BackDiff                = 1.0e-5;
   double BackVisc                = 1.0e-4;
   double ConvDiff                = 1.0;
   double ConvTriggerBVF          = 0.0;
   double BaseShearValue          = 0.005;
   double ShearRiCrit             = 0.7;
   double ShearExponent           = 3.0;
   int RiSmoothLoops              = 2;
   double RiInitValue             = 100.0;
   bool RayleighDampingEnabled    = false;
   double RayleighDampingCoeff    = 1.0e-4;
   bool ImplicitBottomDragEnabled = true;
   double BottomDragCoeff         = 1.0e-3;
   bool KPPEnabled                = true;
};

struct Inputs {
   size_t nc, ne, nl, me, me2;
   std::vector<int32_t> NEdgesOnCell, EdgesOnCell, CellsOnCell, CellsOnEdge;
   std::vector<int32_t> NEdgesOnEdge, EdgesOnEdge;
   std::vector<int32_t> KMinCell, KMaxCell, KMinEdge, KMaxEdge, OSBLDepthIndex;
   std::vector<double> WeightsOnEdge, AreaCell, DcEdge, DvEdge, EdgeSignOnCell;
   std::vector<double> NormalVelocity, PseudoThickness, Temperature, Salinity;
   std::vector<double> SpecVol, BruntVaisalaFreqSq, GeomZMid;
   std::vector<double> KPPVertDiff, KPPVertVisc;
   // Stored double inputs to downstream kernels (exact same stored double inputs for all Scalar types)
   std::vector<double> BaseTanVel, BaseKE, BaseGradRichNum, BaseGradRichNumSmoothed;
   std::vector<double> BaseVertVisc, BaseVertDiff;
};

template <class Scalar> struct Outputs {
   std::vector<Scalar> TangentialVelocity;
   std::vector<Scalar> KineticEnergyCell;
   std::vector<Scalar> VelocityDivCell;
   std::vector<Scalar> GradRichNum;
   std::vector<Scalar> GradRichNumSmoothed;
   std::vector<Scalar> VertDiff;
   std::vector<Scalar> VertVisc;
   std::vector<Scalar> NormalVelocity;
   std::vector<Scalar> Temperature;
   std::vector<Scalar> Salinity;
};

template <class Scalar, bool RoundBetweenSubkernels>
static Outputs<Scalar> evaluateAll(const Inputs &in, const VertMixParams &P) {
   const size_t nc  = in.nc;
   const size_t ne  = in.ne;
   const size_t nl  = in.nl;
   const size_t nlp = nl + 1;
   const size_t me  = in.me;
   const size_t me2 = in.me2;

   Outputs<Scalar> out;
   out.TangentialVelocity.assign(ne * nl, Scalar(0.0f));
   out.KineticEnergyCell.assign(nc * nl, Scalar(0.0f));
   out.VelocityDivCell.assign(nc * nl, Scalar(0.0f));
   out.GradRichNum.assign(nc * nlp, Scalar(0.0f));
   out.GradRichNumSmoothed.assign(nc * nlp, Scalar(0.0f));
   out.VertDiff.assign(nc * nlp, Scalar(0.0f));
   out.VertVisc.assign(nc * nlp, Scalar(0.0f));
   out.NormalVelocity.assign(ne * nl, Scalar(0.0f));
   out.Temperature.assign(nc * nl, Scalar(0.0f));
   out.Salinity.assign(nc * nl, Scalar(0.0f));

   // -------------------------------------------------------------------------
   // Kernel 1a: VertMix::VertMixImplicit -> TangentialVelocity
   // -------------------------------------------------------------------------
   for (size_t e = 0; e < ne; ++e) {
      const int kmin = in.KMinEdge[e];
      const int kmax = in.KMaxEdge[e];
      if (kmax < kmin) continue;
      const int nEOE = in.NEdgesOnEdge[e];
      for (int k = kmin; k <= kmax; ++k) {
         Scalar acc(0.0f);
         for (int j = 0; j < nEOE; ++j) {
            const int je = in.EdgesOnEdge[e * me2 + j];
            tanReconAccum<Scalar>(acc, in.WeightsOnEdge[e * me2 + j],
                                  in.NormalVelocity[static_cast<size_t>(je) * nl + k]);
         }
         out.TangentialVelocity[e * nl + k] = acc;
      }
   }

   // -------------------------------------------------------------------------
   // Kernel 1b: VertMix::VertMixImplicit -> KineticEnergyCell, VelocityDivCell
   // -------------------------------------------------------------------------
   for (size_t c = 0; c < nc; ++c) {
      const int kmin = in.KMinCell[c];
      const int kmax = in.KMaxCell[c];
      const int nEOC = in.NEdgesOnCell[c];
      const Scalar invArea = kineticAuxInvArea<Scalar>(in.AreaCell[c]);
      for (int k = kmin; k <= kmax; ++k) {
         Scalar keTmp(0.0f);
         Scalar divTmp(0.0f);
         for (int j = 0; j < nEOC; ++j) {
            const int je = in.EdgesOnCell[c * me + j];
            Scalar keFac, divFac;
            kineticAuxEdgeFactors<Scalar>(in.DvEdge[je], in.DcEdge[je],
                                          in.EdgeSignOnCell[c * me + j],
                                          invArea, keFac, divFac);
            kineticAuxAccum<Scalar>(keTmp, divTmp, keFac, divFac,
                                    in.NormalVelocity[static_cast<size_t>(je) * nl + k]);
         }
         out.KineticEnergyCell[c * nl + k] = keTmp;
         out.VelocityDivCell[c * nl + k]   = divTmp;
      }
   }

   // -------------------------------------------------------------------------
   // Kernel 2a: VertMix::computeVertMix -> GradRichNum
   // -------------------------------------------------------------------------
   const Scalar initNorm = eps1e12<Scalar>();
   const Scalar initTmp  = fromDouble<Scalar>(P.RiInitValue);
   for (size_t c = 0; c < nc; ++c) {
      const int kmin = in.KMinCell[c];
      const int kmax = in.KMaxCell[c];
      const int nEOC = in.NEdgesOnCell[c];
      for (int k = kmin + 1; k <= kmax; ++k) {
         const int k1 = k - 1;
         const int k2 = k;
         Scalar norm = initNorm;
         Scalar tmp  = initTmp;
         const Scalar zIC1 = fromDouble<Scalar>(in.GeomZMid[c * nl + k1]);
         const Scalar zIC2 = fromDouble<Scalar>(in.GeomZMid[c * nl + k2]);
         const Scalar bIC2 = fromDouble<Scalar>(in.BruntVaisalaFreqSq[c * nlp + k2]);
         for (int j = 0; j < nEOC; ++j) {
            const int je = in.EdgesOnCell[c * me + j];
            const int jc = in.CellsOnCell[c * me + j];
            if (k > in.KMaxEdge[je]) continue;
            const Scalar wj = gradRichNumEdgeWeight<Scalar>(in.DcEdge[je], in.DvEdge[je]);
            gradRichNumAccumEdgePre<Scalar>(
                in.NormalVelocity[static_cast<size_t>(je) * nl + k1],
                in.NormalVelocity[static_cast<size_t>(je) * nl + k2],
                in.BaseTanVel[static_cast<size_t>(je) * nl + k1],
                in.BaseTanVel[static_cast<size_t>(je) * nl + k2],
                zIC1, in.GeomZMid[static_cast<size_t>(jc) * nl + k1],
                zIC2, in.GeomZMid[static_cast<size_t>(jc) * nl + k2],
                bIC2, in.BruntVaisalaFreqSq[static_cast<size_t>(jc) * nlp + k2],
                wj, norm, tmp);
         }
         out.GradRichNum[c * nlp + k] = gradRichNumFinalize<Scalar>(tmp, norm);
      }
      if (kmax >= kmin + 1) {
         out.GradRichNum[c * nlp + kmin]     = out.GradRichNum[c * nlp + kmin + 1];
         out.GradRichNum[c * nlp + kmax + 1] = out.GradRichNum[c * nlp + kmax];
      }
   }

   // -------------------------------------------------------------------------
   // Kernel 2b: VertMix::computeVertMix -> GradRichNumSmoothed (1-2-1 filter)
   // -------------------------------------------------------------------------
   std::vector<Scalar> buf0(nlp), buf1(nlp);
   for (size_t c = 0; c < nc; ++c) {
      const int kmin = in.KMinCell[c];
      const int kmax = in.KMaxCell[c];
      for (int k = kmin; k <= kmax + 1; ++k) {
         buf0[k] = fromDouble<Scalar>(in.BaseGradRichNum[c * nlp + k]);
      }
      Scalar *cur = buf0.data();
      Scalar *nxt = buf1.data();
      for (int s = 0; s < P.RiSmoothLoops; ++s) {
         for (int k = kmin + 1; k <= kmax; ++k) {
            nxt[k] = oneTwoOneStep<Scalar>(cur[k - 1], cur[k], cur[k + 1]);
         }
         nxt[kmin]     = cur[kmin];
         nxt[kmax + 1] = cur[kmax + 1];
         std::swap(cur, nxt);
      }
      for (int k = kmin; k <= kmax + 1; ++k) {
         out.GradRichNumSmoothed[c * nlp + k] = cur[k];
      }
   }

   // -------------------------------------------------------------------------
   // Kernel 2c: VertMix::computeVertMix -> VertDiff, VertVisc
   //   (Back -> Shear -> KPP SimpleShapes additive -> Convective -> Boundaries)
   // -------------------------------------------------------------------------
   for (size_t c = 0; c < nc; ++c) {
      const int kmin = in.KMinCell[c];
      const int kmax = in.KMaxCell[c];
      const int osbl = in.OSBLDepthIndex[c];
      for (int k = kmin + 1; k <= kmax; ++k) {
         const size_t idx = c * nlp + k;
         Scalar vd = fromDouble<Scalar>(P.BackDiff);
         Scalar vv = fromDouble<Scalar>(P.BackVisc);

         // Shear mixing
         const double ri = in.BaseGradRichNumSmoothed[idx];
         if (ri < P.ShearRiCrit) {
            const Scalar inc = shearMixIncrement<Scalar>(
                ri, P.ShearRiCrit, P.ShearExponent, P.BaseShearValue);
            vd = vd + inc;
            vv = vv + inc;
            if constexpr (RoundBetweenSubkernels) {
               vd = fromDouble<Scalar>(toDouble(vd));
               vv = fromDouble<Scalar>(toDouble(vv));
            }
         }

         // KPP SimpleShapes additive merge
         if (P.KPPEnabled) {
            vd = vd + fromDouble<Scalar>(in.KPPVertDiff[idx]);
            vv = vv + fromDouble<Scalar>(in.KPPVertVisc[idx]);
            if constexpr (RoundBetweenSubkernels) {
               vd = fromDouble<Scalar>(toDouble(vd));
               vv = fromDouble<Scalar>(toDouble(vv));
            }
         }

         // Convective mixing
         const bool applyConv = (!P.KPPEnabled) || (k > osbl + 1);
         if (applyConv && in.BruntVaisalaFreqSq[idx] < P.ConvTriggerBVF) {
            vd = vd + fromDouble<Scalar>(P.ConvDiff);
            vv = vv + fromDouble<Scalar>(P.ConvDiff);
         }

         out.VertDiff[idx] = vd;
         out.VertVisc[idx] = vv;
      }
      out.VertDiff[c * nlp + kmin]     = Scalar(0.0f);
      out.VertDiff[c * nlp + kmax + 1] = Scalar(0.0f);
      out.VertVisc[c * nlp + kmin]     = Scalar(0.0f);
      out.VertVisc[c * nlp + kmax + 1] = Scalar(0.0f);
   }

   // -------------------------------------------------------------------------
   // Kernel 3: VertMix::applyVelVertMixImplicit -> NormalVelocity
   // -------------------------------------------------------------------------
   std::vector<Scalar> G(nl), H(nl), X(nl), nG(nl), nH(nl), nX(nl);
   for (size_t e = 0; e < ne; ++e) {
      const int kmin = in.KMinEdge[e];
      const int kmax = in.KMaxEdge[e];
      if (kmax < kmin) continue;
      const int c0 = in.CellsOnEdge[e * 2 + 0];
      const int c1 = in.CellsOnEdge[e * 2 + 1];
      for (size_t k = 0; k < nl; ++k) {
         G[k] = Scalar(0.0f);
         H[k] = Scalar(1.0f);
         X[k] = Scalar(0.0f);
      }
      for (int k = kmin; k <= kmax; ++k) {
         const int kp1 = (k < kmax) ? (k + 1) : k;
         velVertMixSetupRow<Scalar>(
             k, kmax, P.RayleighDampingEnabled, P.ImplicitBottomDragEnabled,
             P.DT, P.RhoSw, P.RayleighDampingCoeff, P.BottomDragCoeff,
             in.PseudoThickness[static_cast<size_t>(c0) * nl + k],
             in.PseudoThickness[static_cast<size_t>(c1) * nl + k],
             in.PseudoThickness[static_cast<size_t>(c0) * nl + kp1],
             in.PseudoThickness[static_cast<size_t>(c1) * nl + kp1],
             in.SpecVol[static_cast<size_t>(c0) * nl + k],
             in.SpecVol[static_cast<size_t>(c1) * nl + k],
             in.SpecVol[static_cast<size_t>(c0) * nl + kp1],
             in.SpecVol[static_cast<size_t>(c1) * nl + kp1],
             in.BaseKE[static_cast<size_t>(c0) * nl + k],
             in.BaseKE[static_cast<size_t>(c1) * nl + k],
             in.BaseVertVisc[static_cast<size_t>(c0) * nlp + (k + 1)],
             in.BaseVertVisc[static_cast<size_t>(c1) * nlp + (k + 1)],
             in.NormalVelocity[e * nl + k],
             G[k], H[k], X[k]);
      }
      solveTriDiagDiffPCRSerial<Scalar>(G.data(), H.data(), X.data(),
                                        nG.data(), nH.data(), nX.data(),
                                        static_cast<int>(nl));
      for (int k = kmin; k <= kmax; ++k) {
         out.NormalVelocity[e * nl + k] = X[k];
      }
   }

   // -------------------------------------------------------------------------
   // Kernel 4: VertMix::applyTracerVertMixImplicit -> Temperature, Salinity
   // -------------------------------------------------------------------------
   auto runTracer = [&](const std::vector<double> &trIn, std::vector<Scalar> &trOut) {
      for (size_t c = 0; c < nc; ++c) {
         const int kmin = in.KMinCell[c];
         const int kmax = in.KMaxCell[c];
         for (size_t k = 0; k < nl; ++k) {
            G[k] = Scalar(0.0f);
            H[k] = Scalar(1.0f);
            X[k] = Scalar(0.0f);
         }
         for (int k = kmin; k <= kmax; ++k) {
            const int kp1 = (k < kmax) ? (k + 1) : k;
            tracerVertMixSetupRow<Scalar>(
                k, kmax, P.DT, P.RhoSw,
                in.PseudoThickness[c * nl + k],
                in.PseudoThickness[c * nl + kp1],
                in.SpecVol[c * nl + k],
                in.SpecVol[c * nl + kp1],
                in.BaseVertDiff[c * nlp + (k + 1)],
                trIn[c * nl + k],
                G[k], H[k], X[k]);
         }
         solveTriDiagDiffPCRSerial<Scalar>(G.data(), H.data(), X.data(),
                                           nG.data(), nH.data(), nX.data(),
                                           static_cast<int>(nl));
         for (int k = kmin; k <= kmax; ++k) {
            trOut[c * nl + k] = X[k];
         }
      }
   };
   runTracer(in.Temperature, out.Temperature);
   runTracer(in.Salinity, out.Salinity);

   return out;
}

template <class Scalar>
static void writeComparison(FILE *fo, const std::vector<long double> &ref,
                            const std::vector<Scalar> &cand) {
   const size_t n = ref.size();
   std::vector<double> hi(n), ae(n), re(n), lo(n), cv(n);
   for (size_t i = 0; i < n; ++i) {
      const long double r  = ref[i];
      const double c       = toDouble(cand[i]);
      const long double e  = fabsl(static_cast<long double>(c) - r);
      const long double ar = fabsl(r);
      hi[i]                = static_cast<double>(r);
      lo[i]                = static_cast<double>(r - static_cast<long double>(hi[i]));
      cv[i]                = c;
      ae[i]                = static_cast<double>(e);
      re[i]                = (e != e) ? static_cast<double>(e)
                                      : (e == 0.0L ? 0.0
                                                   : (ar == 0.0L ? INFINITY
                                                                 : static_cast<double>(e / ar)));
   }
   fwrite(hi.data(), 8, n, fo);
   fwrite(ae.data(), 8, n, fo);
   fwrite(re.data(), 8, n, fo);
   fwrite(lo.data(), 8, n, fo);
   fwrite(cv.data(), 8, n, fo);
}

template <class Scalar>
static void writeTypeFile(const char *dir, const char *tag,
                          const Outputs<long double> &ref,
                          const Outputs<Scalar> &cand) {
   char p[1024];
   snprintf(p, sizeof p, "%s/eval_%s.bin", dir, tag);
   FILE *fo = fopen(p, "wb");
   if (!fo) {
      perror(p);
      exit(1);
   }
   writeComparison(fo, ref.TangentialVelocity, cand.TangentialVelocity);
   writeComparison(fo, ref.KineticEnergyCell, cand.KineticEnergyCell);
   writeComparison(fo, ref.VelocityDivCell, cand.VelocityDivCell);
   writeComparison(fo, ref.GradRichNum, cand.GradRichNum);
   writeComparison(fo, ref.GradRichNumSmoothed, cand.GradRichNumSmoothed);
   writeComparison(fo, ref.VertDiff, cand.VertDiff);
   writeComparison(fo, ref.VertVisc, cand.VertVisc);
   writeComparison(fo, ref.NormalVelocity, cand.NormalVelocity);
   writeComparison(fo, ref.Temperature, cand.Temperature);
   writeComparison(fo, ref.Salinity, cand.Salinity);
   fclose(fo);
}

int main(int argc, char **argv) {
   if (argc != 7) {
      fprintf(stderr, "usage: %s dir ncell nedge nlay max_edges max_edges2\n", argv[0]);
      return 2;
   }
   const char *dir = argv[1];
   Inputs in;
   in.nc  = static_cast<size_t>(atol(argv[2]));
   in.ne  = static_cast<size_t>(atol(argv[3]));
   in.nl  = static_cast<size_t>(atol(argv[4]));
   in.me  = static_cast<size_t>(atol(argv[5]));
   in.me2 = static_cast<size_t>(atol(argv[6]));
   const size_t nlp = in.nl + 1;

   in.NEdgesOnCell            = rd<int32_t>(dir, "NEdgesOnCell.bin", in.nc);
   in.EdgesOnCell             = rd<int32_t>(dir, "EdgesOnCell.bin", in.nc * in.me);
   in.CellsOnCell             = rd<int32_t>(dir, "CellsOnCell.bin", in.nc * in.me);
   in.CellsOnEdge             = rd<int32_t>(dir, "CellsOnEdge.bin", in.ne * 2);
   in.NEdgesOnEdge            = rd<int32_t>(dir, "NEdgesOnEdge.bin", in.ne);
   in.EdgesOnEdge             = rd<int32_t>(dir, "EdgesOnEdge.bin", in.ne * in.me2);
   in.KMinCell                = rd<int32_t>(dir, "KMinCell.bin", in.nc);
   in.KMaxCell                = rd<int32_t>(dir, "KMaxCell.bin", in.nc);
   in.KMinEdge                = rd<int32_t>(dir, "KMinEdge.bin", in.ne);
   in.KMaxEdge                = rd<int32_t>(dir, "KMaxEdge.bin", in.ne);
   in.OSBLDepthIndex          = rd<int32_t>(dir, "OSBLDepthIndex.bin", in.nc);
   in.WeightsOnEdge           = rd<double>(dir, "WeightsOnEdge.bin", in.ne * in.me2);
   in.AreaCell                = rd<double>(dir, "AreaCell.bin", in.nc);
   in.DcEdge                  = rd<double>(dir, "DcEdge.bin", in.ne);
   in.DvEdge                  = rd<double>(dir, "DvEdge.bin", in.ne);
   in.EdgeSignOnCell          = rd<double>(dir, "EdgeSignOnCell.bin", in.nc * in.me);
   in.NormalVelocity          = rd<double>(dir, "NormalVelocity.bin", in.ne * in.nl);
   in.PseudoThickness         = rd<double>(dir, "PseudoThickness.bin", in.nc * in.nl);
   in.Temperature             = rd<double>(dir, "Temperature.bin", in.nc * in.nl);
   in.Salinity                = rd<double>(dir, "Salinity.bin", in.nc * in.nl);
   in.SpecVol                 = rd<double>(dir, "SpecVol.bin", in.nc * in.nl);
   in.BruntVaisalaFreqSq      = rd<double>(dir, "BruntVaisalaFreqSq.bin", in.nc * nlp);
   in.GeomZMid                = rd<double>(dir, "GeomZMid.bin", in.nc * in.nl);
   in.KPPVertDiff             = rd<double>(dir, "KPPVertDiff.bin", in.nc * nlp);
   in.KPPVertVisc             = rd<double>(dir, "KPPVertVisc.bin", in.nc * nlp);
   in.BaseTanVel              = rd<double>(dir, "BaseTanVel.bin", in.ne * in.nl);
   in.BaseKE                  = rd<double>(dir, "BaseKE.bin", in.nc * in.nl);
   in.BaseGradRichNum         = rd<double>(dir, "BaseGradRichNum.bin", in.nc * nlp);
   in.BaseGradRichNumSmoothed = rd<double>(dir, "BaseGradRichNumSmoothed.bin", in.nc * nlp);
   in.BaseVertVisc            = rd<double>(dir, "BaseVertVisc.bin", in.nc * nlp);
   in.BaseVertDiff            = rd<double>(dir, "BaseVertDiff.bin", in.nc * nlp);

   VertMixParams P;
   fprintf(stderr, "[vertmix_digits_ref] running long double (binary128, %d-bit)...\n",
           std::numeric_limits<long double>::digits);
   auto ref = evaluateAll<long double, false>(in, P);

   fprintf(stderr, "[vertmix_digits_ref] running double...\n");
   auto r_dbl = evaluateAll<double, true>(in, P);
   writeTypeFile(dir, "double", ref, r_dbl);

   fprintf(stderr, "[vertmix_digits_ref] running xp::FloatFloat...\n");
   auto r_ff = evaluateAll<xp::FloatFloat, true>(in, P);
   writeTypeFile(dir, "ff", ref, r_ff);

   fprintf(stderr, "[vertmix_digits_ref] running xp::FloatFloatFast...\n");
   auto r_ff_fast = evaluateAll<xp::FloatFloatFast, true>(in, P);
   writeTypeFile(dir, "ff_fast", ref, r_ff_fast);

   fprintf(stderr, "[vertmix_digits_ref] done.\n");
   return 0;
}
