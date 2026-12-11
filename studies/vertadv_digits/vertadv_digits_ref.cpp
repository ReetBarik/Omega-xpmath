// Binary128 reference & multi-Scalar evaluator for Omega's VertAdv kernels
// on a stored QU240 5-step double state.
//
// Instantiates the EXACT same Scalar-templated helpers from VertAdvXpmath.h
// with Scalar = double, xp::FloatFloat, xp::FloatFloatFast, and long double
// (IEEE binary128 on aarch64) on the exact same stored double QU240 inputs.
//
// Build on aarch64 GB300:
//   g++ -O3 -std=c++17 -I$XPMATH_ROOT/include \
//       -I$OMEGA_SRC/components/omega/src/ocn \
//       studies/vertadv_digits/vertadv_digits_ref.cpp \
//       -o $WORK/vertadv_digits/vertadv_digits_ref

#include "VertAdvXpmath.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

static_assert(std::numeric_limits<long double>::digits == 113,
              "vertadv_digits_ref requires IEEE binary128 long double (aarch64)");

using namespace OMEGA::VertAdvXp;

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

struct VertAdvParams {
   double Dt           = 600.0;
   double Coef3rdOrder = 0.25;
   double Eps          = 1e-10;
};

struct Inputs {
   size_t nc, ne, nl, nlp1, me;
   std::vector<int32_t> NEdgesOnCell, EdgesOnCell, CellsOnEdge;
   std::vector<int32_t> MinLayerCell, MaxLayerCell;
   std::vector<int32_t> MinLayerEdgeBot, MaxLayerEdgeTop;
   std::vector<double> AreaCell, DvEdge, EdgeSignOnCell, EdgeMask;
   std::vector<double> NormalVelocity, PseudoThickness, PseudoThickTarget;
   std::vector<double> FluxPseudoThickEdge, ProvPseudoThickness;
   std::vector<double> Temperature, Salinity;
   // Stored-double intermediate inputs for downstream kernels
   std::vector<double> TotVertVelIn;
   std::vector<double> HighFluxTempIn, HighFluxSaltIn;
   std::vector<double> LowFluxTempIn, LowFluxSaltIn;
};

template <class OutT> struct VertAdvOutputs {
   std::vector<OutT> VerticalPseudoVelocity;
   std::vector<OutT> TotalVerticalPseudoVelocity;
   std::vector<OutT> PseudoThickVAdvTend;
   std::vector<OutT> VelocityVAdvTend;
   std::vector<OutT> VertFlux_Temp;
   std::vector<OutT> VertFlux_Salt;
   std::vector<OutT> LowOrderVertFlux_Temp;
   std::vector<OutT> LowOrderVertFlux_Salt;
   std::vector<OutT> FCTVAdvTend_Temp;
   std::vector<OutT> FCTVAdvTend_Salt;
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
static VertAdvOutputs<OutT> evaluateAll(const Inputs &in,
                                        const VertAdvParams &P) {
   const size_t nc = in.nc, ne = in.ne, nl = in.nl, nlp1 = in.nlp1, me = in.me;
   VertAdvOutputs<OutT> out;
   out.VerticalPseudoVelocity.assign(nc * nlp1, OutT(0));
   out.TotalVerticalPseudoVelocity.assign(nc * nlp1, OutT(0));
   out.PseudoThickVAdvTend.assign(nc * nl, OutT(0));
   out.VelocityVAdvTend.assign(ne * nl, OutT(0));
   out.VertFlux_Temp.assign(nc * nlp1, OutT(0));
   out.VertFlux_Salt.assign(nc * nlp1, OutT(0));
   out.LowOrderVertFlux_Temp.assign(nc * nlp1, OutT(0));
   out.LowOrderVertFlux_Salt.assign(nc * nlp1, OutT(0));
   out.FCTVAdvTend_Temp.assign(nc * nl, OutT(0));
   out.FCTVAdvTend_Salt.assign(nc * nl, OutT(0));

   const Scalar DtS  = fromDouble<Scalar>(P.Dt);
   const Scalar EpsS = fromDouble<Scalar>(P.Eps);

   // 1. computeVerticalPseudoVelocityImpl
   for (size_t c = 0; c < nc; ++c) {
      const int kmin = in.MinLayerCell[c];
      const int kmax = in.MaxLayerCell[c];
      if (kmax < kmin)
         continue;
      const Scalar invA = invScalar<Scalar>(in.AreaCell[c]);
      std::vector<Scalar> divHU(nl, Scalar(0.0f));
      const int nE = in.NEdgesOnCell[c];
      for (int j = 0; j < nE; ++j) {
         const int e    = in.EdgesOnCell[c * me + j];
         const int maxK = in.MaxLayerEdgeTop[e];
         for (int k = kmin; k <= kmax; ++k) {
            if (k <= maxK) {
               divHU[k] = divHU[k] -
                          divHUTerm<Scalar>(in.DvEdge[e],
                                            in.EdgeSignOnCell[c * me + j],
                                            in.FluxPseudoThickEdge[e * nl + k],
                                            in.NormalVelocity[e * nl + k],
                                            invA);
            }
         }
      }
      Scalar accV(0.0f);
      Scalar accT(0.0f);
      for (int k = kmax; k >= kmin + 1; --k) {
         accV = accV - divHU[k];
         const Scalar ale =
             aleTerm<Scalar>(in.PseudoThickTarget[c * nl + k],
                             in.PseudoThickness[c * nl + k], DtS);
         accT = accT - (divHU[k] + ale);
         out.VerticalPseudoVelocity[c * nlp1 + k]      = castOut<Scalar, OutT>(accV);
         out.TotalVerticalPseudoVelocity[c * nlp1 + k] = castOut<Scalar, OutT>(accT);
      }
   }

   // 2. computePseudoThicknessVAdvTend (from stored double TotVertVelIn)
   for (size_t c = 0; c < nc; ++c) {
      const int kmin = in.MinLayerCell[c];
      const int kmax = in.MaxLayerCell[c];
      for (int k = kmin; k <= kmax; ++k) {
         const Scalar res =
             fromDouble<Scalar>(in.TotVertVelIn[c * nlp1 + k + 1]) -
             fromDouble<Scalar>(in.TotVertVelIn[c * nlp1 + k]);
         out.PseudoThickVAdvTend[c * nl + k] = castOut<Scalar, OutT>(res);
      }
   }

   // 3. computeVelocityVAdvTend
   for (size_t e = 0; e < ne; ++e) {
      const int c1   = in.CellsOnEdge[e * 2 + 0];
      const int c2   = in.CellsOnEdge[e * 2 + 1];
      const int kmin = in.MinLayerEdgeBot[e];
      const int kmax = in.MaxLayerEdgeTop[e];
      if (kmax < kmin)
         continue;
      std::vector<Scalar> wdudz(nlp1, Scalar(0.0f));
      for (int k = kmin + 1; k <= kmax; ++k) {
         wdudz[k] = wDuDzEdge<Scalar>(
             in.TotVertVelIn[c1 * nlp1 + k], in.TotVertVelIn[c2 * nlp1 + k],
             in.NormalVelocity[e * nl + k - 1], in.NormalVelocity[e * nl + k],
             in.FluxPseudoThickEdge[e * nl + k - 1],
             in.FluxPseudoThickEdge[e * nl + k]);
      }
      for (int k = kmin; k <= kmax; ++k) {
         const Scalar res =
             Scalar(0.0f) - fromDouble<Scalar>(in.EdgeMask[e * nl + k]) *
                                scalePow2(wdudz[k] + wdudz[k + 1], 0.5f);
         out.VelocityVAdvTend[e * nl + k] = castOut<Scalar, OutT>(res);
      }
   }

   // 4. computeVerticalFluxes (3rd-order + TopBot + LowOrder subtraction)
   auto evalFlux = [&](const std::vector<double> &T,
                       std::vector<OutT> &highOut,
                       std::vector<OutT> &lowOut) {
      for (size_t c = 0; c < nc; ++c) {
         const int kmin = in.MinLayerCell[c];
         const int kmax = in.MaxLayerCell[c];
         if (kmax < kmin)
            continue;
         std::vector<Scalar> hf(nlp1, Scalar(0.0f));
         for (int k = kmin + 2; k <= kmax - 1; ++k) {
            const Scalar W    = fromDouble<Scalar>(in.TotVertVelIn[c * nlp1 + k]);
            const Scalar Tkm2 = fromDouble<Scalar>(T[c * nl + k - 2]);
            const Scalar Tkm1 = fromDouble<Scalar>(T[c * nl + k - 1]);
            const Scalar Tk   = fromDouble<Scalar>(T[c * nl + k]);
            const Scalar Tkp1 = fromDouble<Scalar>(T[c * nl + k + 1]);
            hf[k] = (W * (Scalar(7.0f) * (Tk + Tkm1) - (Tkp1 + Tkm2)) -
                     fromDouble<Scalar>(P.Coef3rdOrder) * xpAbs(W) *
                         ((Tkp1 - Tkm2) - Scalar(3.0f) * (Tk - Tkm1))) /
                    Scalar(12.0f);
         }
         for (int k : {kmin + 1, kmax}) {
            if (k > kmin && k <= kmax) {
               const Scalar HKm1 = fromDouble<Scalar>(in.PseudoThickness[c * nl + k - 1]);
               const Scalar HK   = fromDouble<Scalar>(in.PseudoThickness[c * nl + k]);
               const Scalar InvS = Scalar(1.0f) / (HKm1 + HK);
               const Scalar WK   = HKm1 * InvS;
               const Scalar WKm1 = HK * InvS;
               hf[k] = fromDouble<Scalar>(in.TotVertVelIn[c * nlp1 + k]) *
                       (WK * fromDouble<Scalar>(T[c * nl + k]) +
                        WKm1 * fromDouble<Scalar>(T[c * nl + k - 1]));
            }
         }
         const Scalar Zero(0.0f);
         for (int k = kmin + 1; k <= kmax; ++k) {
            const Scalar W = fromDouble<Scalar>(in.TotVertVelIn[c * nlp1 + k]);
            const Scalar low =
                xpMin(Zero, W) * fromDouble<Scalar>(T[c * nl + k - 1]) +
                xpMax(Zero, W) * fromDouble<Scalar>(T[c * nl + k]);
            lowOut[c * nlp1 + k]  = castOut<Scalar, OutT>(low);
            highOut[c * nlp1 + k] = castOut<Scalar, OutT>(hf[k] - low);
         }
      }
   };
   evalFlux(in.Temperature, out.VertFlux_Temp, out.LowOrderVertFlux_Temp);
   evalFlux(in.Salinity, out.VertFlux_Salt, out.LowOrderVertFlux_Salt);

   // 5. computeFCTVAdvTend (from stored double fluxes)
   auto evalFCT = [&](const std::vector<double> &T,
                      const std::vector<double> &HF,
                      const std::vector<double> &LF,
                      std::vector<OutT> &tendOut) {
      for (size_t c = 0; c < nc; ++c) {
         const int kmin = in.MinLayerCell[c];
         const int kmax = in.MaxLayerCell[c];
         if (kmax < kmin)
            continue;
         std::vector<Scalar> workTend(nl, Scalar(0.0f));
         std::vector<Scalar> flxIn(nl, Scalar(0.0f));
         std::vector<Scalar> flxOut(nl, Scalar(0.0f));
         std::vector<Scalar> rescaled(nlp1, Scalar(0.0f));
         for (int k = kmin; k <= kmax; ++k) {
            double tMax, tMin;
            if (k == kmin) {
               tMax = std::max(T[c * nl + k], T[c * nl + k + 1]);
               tMin = std::min(T[c * nl + k], T[c * nl + k + 1]);
            } else if (k == kmax) {
               tMax = std::max(T[c * nl + k - 1], T[c * nl + k]);
               tMin = std::min(T[c * nl + k - 1], T[c * nl + k]);
            } else {
               tMax = std::max(T[c * nl + k - 1],
                               std::max(T[c * nl + k], T[c * nl + k + 1]));
               tMin = std::min(T[c * nl + k - 1],
                               std::min(T[c * nl + k], T[c * nl + k + 1]));
            }
            fctLayerScaleFactors<Scalar>(
                in.ProvPseudoThickness[c * nl + k],
                in.TotVertVelIn[c * nlp1 + k + 1],
                in.TotVertVelIn[c * nlp1 + k], T[c * nl + k], tMin, tMax,
                LF[c * nlp1 + k + 1], LF[c * nlp1 + k],
                HF[c * nlp1 + k + 1], HF[c * nlp1 + k], DtS, EpsS,
                workTend[k], flxIn[k], flxOut[k]);
         }
         for (int k = kmin + 1; k <= kmax; ++k) {
            rescaled[k] = fctRescaledFlux<Scalar>(
                HF[c * nlp1 + k], flxOut[k], flxIn[k - 1], flxOut[k - 1],
                flxIn[k]);
         }
         for (int k = kmin; k <= kmax; ++k) {
            const Scalar total = workTend[k] + (rescaled[k + 1] - rescaled[k]);
            tendOut[c * nl + k] = castOut<Scalar, OutT>(total);
         }
      }
   };
   evalFCT(in.Temperature, in.HighFluxTempIn, in.LowFluxTempIn,
           out.FCTVAdvTend_Temp);
   evalFCT(in.Salinity, in.HighFluxSaltIn, in.LowFluxSaltIn,
           out.FCTVAdvTend_Salt);

   return out;
}

static void emitDiffs(const char *dir, const char *qname, const char *tname,
                      const std::vector<long double> &ref,
                      const std::vector<double> &cand) {
   const size_t n = ref.size();
   std::vector<double> ref_hi(n), abs_err(n), rel_err(n);
   std::vector<uint8_t> finite(n);
   for (size_t i = 0; i < n; ++i) {
      const long double r = ref[i];
      const double c      = cand[i];
      ref_hi[i]           = static_cast<double>(r);
      const bool ok       = std::isfinite(c);
      finite[i]           = ok ? 1 : 0;
      if (ok) {
         const long double ae = std::fabs(static_cast<long double>(c) - r);
         abs_err[i]           = static_cast<double>(ae);
         rel_err[i] = (r != 0.0L) ? static_cast<double>(ae / std::fabs(r))
                                  : (ae == 0.0L ? 0.0 : 1e300);
      } else {
         abs_err[i] = 1e300;
         rel_err[i] = 1e300;
      }
   }
   char buf[256];
   snprintf(buf, sizeof buf, "ref_hi_%s.bin", qname);
   wr(dir, buf, ref_hi);
   snprintf(buf, sizeof buf, "abs_%s_%s.bin", qname, tname);
   wr(dir, buf, abs_err);
   snprintf(buf, sizeof buf, "rel_%s_%s.bin", qname, tname);
   wr(dir, buf, rel_err);
   snprintf(buf, sizeof buf, "fin_%s_%s.bin", qname, tname);
   wr(dir, buf, finite);
}

int main(int argc, char **argv) {
   if (argc < 6) {
      fprintf(stderr, "Usage: %s <dir> nc ne nl me\n", argv[0]);
      return 2;
   }
   const char *dir = argv[1];
   Inputs in;
   in.nc   = strtoull(argv[2], nullptr, 10);
   in.ne   = strtoull(argv[3], nullptr, 10);
   in.nl   = strtoull(argv[4], nullptr, 10);
   in.nlp1 = in.nl + 1;
   in.me   = strtoull(argv[5], nullptr, 10);

   in.NEdgesOnCell    = rd<int32_t>(dir, "NEdgesOnCell.bin", in.nc);
   in.EdgesOnCell     = rd<int32_t>(dir, "EdgesOnCell.bin", in.nc * in.me);
   in.CellsOnEdge     = rd<int32_t>(dir, "CellsOnEdge.bin", in.ne * 2);
   in.MinLayerCell    = rd<int32_t>(dir, "MinLayerCell.bin", in.nc + 1);
   in.MaxLayerCell    = rd<int32_t>(dir, "MaxLayerCell.bin", in.nc + 1);
   in.MinLayerEdgeBot = rd<int32_t>(dir, "MinLayerEdgeBot.bin", in.ne + 1);
   in.MaxLayerEdgeTop = rd<int32_t>(dir, "MaxLayerEdgeTop.bin", in.ne + 1);

   in.AreaCell            = rd<double>(dir, "AreaCell.bin", in.nc);
   in.DvEdge              = rd<double>(dir, "DvEdge.bin", in.ne);
   in.EdgeSignOnCell      = rd<double>(dir, "EdgeSignOnCell.bin", in.nc * in.me);
   in.EdgeMask            = rd<double>(dir, "EdgeMask.bin", in.ne * in.nl);
   in.NormalVelocity      = rd<double>(dir, "NormalVelocity.bin", in.ne * in.nl);
   in.PseudoThickness     = rd<double>(dir, "PseudoThickness.bin", in.nc * in.nl);
   in.PseudoThickTarget   = rd<double>(dir, "PseudoThickTarget.bin", in.nc * in.nl);
   in.FluxPseudoThickEdge = rd<double>(dir, "FluxPseudoThickEdge.bin", in.ne * in.nl);
   in.ProvPseudoThickness = rd<double>(dir, "ProvPseudoThickness.bin", in.nc * in.nl);
   in.Temperature         = rd<double>(dir, "Temperature.bin", in.nc * in.nl);
   in.Salinity            = rd<double>(dir, "Salinity.bin", in.nc * in.nl);

   VertAdvParams P;
   // Populate stored-double intermediate inputs using double pass so each
   // downstream kernel is evaluated from identical stored-double inputs
   in.TotVertVelIn.assign(in.nc * in.nlp1, 0.0);
   in.HighFluxTempIn.assign(in.nc * in.nlp1, 0.0);
   in.HighFluxSaltIn.assign(in.nc * in.nlp1, 0.0);
   in.LowFluxTempIn.assign(in.nc * in.nlp1, 0.0);
   in.LowFluxSaltIn.assign(in.nc * in.nlp1, 0.0);

   auto pre1           = evaluateAll<double, double>(in, P);
   in.TotVertVelIn     = pre1.TotalVerticalPseudoVelocity;
   auto pre2           = evaluateAll<double, double>(in, P);
   in.HighFluxTempIn   = pre2.VertFlux_Temp;
   in.HighFluxSaltIn   = pre2.VertFlux_Salt;
   in.LowFluxTempIn    = pre2.LowOrderVertFlux_Temp;
   in.LowFluxSaltIn    = pre2.LowOrderVertFlux_Salt;

   auto ref = evaluateAll<long double, long double>(in, P);
   auto dbl = evaluateAll<double, double>(in, P);
   auto ff  = evaluateAll<xp::FloatFloat, double>(in, P);
   auto fff = evaluateAll<xp::FloatFloatFast, double>(in, P);

#define EMIT(Q)                                        \
   emitDiffs(dir, #Q, "double", ref.Q, dbl.Q);         \
   emitDiffs(dir, #Q, "ff", ref.Q, ff.Q);              \
   emitDiffs(dir, #Q, "ff_fast", ref.Q, fff.Q);

   EMIT(VerticalPseudoVelocity);
   EMIT(TotalVerticalPseudoVelocity);
   EMIT(PseudoThickVAdvTend);
   EMIT(VelocityVAdvTend);
   EMIT(VertFlux_Temp);
   EMIT(VertFlux_Salt);
   EMIT(LowOrderVertFlux_Temp);
   EMIT(LowOrderVertFlux_Salt);
   EMIT(FCTVAdvTend_Temp);
   EMIT(FCTVAdvTend_Salt);
#undef EMIT

   printf("vertadv_digits_ref: OK\n");
   return 0;
}
