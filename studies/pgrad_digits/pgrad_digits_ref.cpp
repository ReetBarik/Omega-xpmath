// Binary128 reference & multi-Scalar evaluator for Omega's PressureGrad kernels
// on a stored QU240 5-step double state.
//
// Instantiates the EXACT same Scalar-templated helpers from PGradXpmath.h
// with Scalar = double, xp::FloatFloat, xp::FloatFloatFast, and long double
// (IEEE binary128 on aarch64) on the exact same stored double QU240 inputs.
//
// Build on aarch64 GB300:
//   g++ -O3 -std=c++17 -I$XPMATH_ROOT/include \
//       -I$OMEGA_SRC/components/omega/src/ocn \
//       studies/pgrad_digits/pgrad_digits_ref.cpp \
//       -o $WORK/pgrad_digits/pgrad_digits_ref

#include "PGradXpmath.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

static_assert(std::numeric_limits<long double>::digits == 113,
              "pgrad_digits_ref requires IEEE binary128 long double (aarch64)");

using namespace OMEGA::PGradXp;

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

struct View2D {
   const double *p;
   size_t n1;
   inline double operator()(int i, int k) const {
      return p[static_cast<size_t>(i) * n1 + static_cast<size_t>(k)];
   }
};

struct PGradParams {
   double Gravity = 9.80665;
   int NQuad      = 2;
};

struct Inputs {
   size_t nc, ne, nl, nlp1;
   std::vector<int32_t> CellsOnEdge;
   std::vector<int32_t> MinLayerCell, MaxLayerCell;
   std::vector<int32_t> MinLayerEdgeBot, MaxLayerEdgeTop;
   std::vector<double> DcEdge, EdgeMask;
   std::vector<double> PressureMid, PressureInterface, GeomZInterface;
   std::vector<double> Temperature, Salinity;
   std::vector<double> SpecVol, SpecVolDCt, SpecVolDSa, SpecVolDP;
   // Stored-double intermediate inputs for downstream kernels
   std::vector<double> ReconSlopeCtIn, ReconSlopeSaIn;
   std::vector<double> DeltaZFixedPIn, DeltaZMomentIn;
};

template <class OutT> struct PGradOutputs {
   std::vector<OutT> ReconSlopeCt;
   std::vector<OutT> ReconSlopeSa;
   std::vector<OutT> DeltaZIncr;
   std::vector<OutT> DeltaZMoment;
   std::vector<OutT> DeltaZFixedP;
   std::vector<OutT> FiniteVolumeTend;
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
static PGradOutputs<OutT> evaluateAll(const Inputs &in, const PGradParams &P) {
   const size_t nc = in.nc, ne = in.ne, nl = in.nl, nlp1 = in.nlp1;
   PGradOutputs<OutT> out;
   out.ReconSlopeCt.assign(nc * nl, OutT(0));
   out.ReconSlopeSa.assign(nc * nl, OutT(0));
   out.DeltaZIncr.assign(ne * nl, OutT(0));
   out.DeltaZMoment.assign(ne * nl, OutT(0));
   out.DeltaZFixedP.assign(ne * nlp1, OutT(0));
   out.FiniteVolumeTend.assign(ne * nl, OutT(0));

   const Scalar GravityS    = fromDouble<Scalar>(P.Gravity);
   const Scalar InvGravityS = invScalar<Scalar>(P.Gravity);
   const GaussRule<Scalar> Rule = makeGaussRule<Scalar>(P.NQuad);

   const View2D PressureMid{in.PressureMid.data(), nl};
   const View2D PressureInterface{in.PressureInterface.data(), nlp1};
   const View2D GeomZInterface{in.GeomZInterface.data(), nlp1};
   const View2D ConservTemp{in.Temperature.data(), nl};
   const View2D AbsSalinity{in.Salinity.data(), nl};
   const View2D SpecVol{in.SpecVol.data(), nl};
   const View2D SpecVolDCt{in.SpecVolDCt.data(), nl};
   const View2D SpecVolDSa{in.SpecVolDSa.data(), nl};
   const View2D SpecVolDP{in.SpecVolDP.data(), nl};
   const View2D SlopeCtIn{in.ReconSlopeCtIn.data(), nl};
   const View2D SlopeSaIn{in.ReconSlopeSaIn.data(), nl};

   // 1. computeReconSlopes
   for (size_t c = 0; c < nc; ++c) {
      const int kmin = in.MinLayerCell[c];
      const int kmax = in.MaxLayerCell[c];
      if (kmax < kmin)
         continue;
      for (int k = kmin; k <= kmax; ++k) {
         const int klo = (k > kmin) ? k - 1 : k;
         const int khi = (k < kmax) ? k + 1 : k;
         Scalar slCt, slSa;
         linearReconSlopesPair<Scalar>(
             ConservTemp(c, klo), ConservTemp(c, khi), AbsSalinity(c, klo),
             AbsSalinity(c, khi), PressureMid(c, klo), PressureMid(c, khi),
             slCt, slSa);
         out.ReconSlopeCt[c * nl + k] = castOut<Scalar, OutT>(slCt);
         out.ReconSlopeSa[c * nl + k] = castOut<Scalar, OutT>(slSa);
      }
   }

   // 2. computeColumnScan (from stored-double ReconSlopeCtIn / ReconSlopeSaIn)
   std::vector<Scalar> incrScratch(nl, Scalar(0.0f));
   for (size_t e = 0; e < ne; ++e) {
      const int ktop = in.MinLayerEdgeBot[e];
      const int kbot = in.MaxLayerEdgeTop[e];
      if (kbot < ktop)
         continue;
      const int c0 = in.CellsOnEdge[e * 2 + 0];
      const int c1 = in.CellsOnEdge[e * 2 + 1];

      // Pass one
      for (int k = ktop; k <= kbot; ++k) {
         const MatchedEos<Scalar> edgeEos = buildMatchedEos<Scalar>(
             SpecVolDCt, SpecVolDSa, c0, k, c1, k);
         const Scalar edgeTop = scalePow2(
             fromDouble<Scalar>(PressureInterface(c0, k)) +
                 fromDouble<Scalar>(PressureInterface(c1, k)),
             0.5f);
         const Scalar edgeBot = scalePow2(
             fromDouble<Scalar>(PressureInterface(c0, k + 1)) +
                 fromDouble<Scalar>(PressureInterface(c1, k + 1)),
             0.5f);
         const Scalar edgeMid  = scalePow2(edgeTop + edgeBot, 0.5f);
         const Scalar edgeHalf = scalePow2(edgeBot - edgeTop, 0.5f);

         Scalar incr(0.0f);
         Scalar moment(0.0f);
         for (int iq = 0; iq < P.NQuad; ++iq) {
            const Scalar press  = edgeMid + edgeHalf * Rule.Nodes[iq];
            const Scalar weight = edgeHalf * Rule.Weights[iq];
            const int kf0       = findLayerForPress<Scalar>(
                PressureInterface, c0, in.MinLayerCell[c0], in.MaxLayerCell[c0],
                press, k);
            const int kf1 = findLayerForPress<Scalar>(
                PressureInterface, c1, in.MinLayerCell[c1], in.MaxLayerCell[c1],
                press, k);
            const Scalar t0 = linearReconEval<Scalar>(
                ConservTemp(c0, kf0), SlopeCtIn(c0, kf0), PressureMid(c0, kf0),
                press);
            const Scalar s0 = linearReconEval<Scalar>(
                AbsSalinity(c0, kf0), SlopeSaIn(c0, kf0), PressureMid(c0, kf0),
                press);
            const Scalar t1 = linearReconEval<Scalar>(
                ConservTemp(c1, kf1), SlopeCtIn(c1, kf1), PressureMid(c1, kf1),
                press);
            const Scalar s1 = linearReconEval<Scalar>(
                AbsSalinity(c1, kf1), SlopeSaIn(c1, kf1), PressureMid(c1, kf1),
                press);
            const Scalar svDiff =
                matchedPressSpecVolDiff<Scalar>(edgeEos, t0, s0, t1, s1);
            incr   = incr + weight * svDiff;
            moment = moment + weight * (press - edgeTop) * svDiff;
         }
         incrScratch[k]               = InvGravityS * incr;
         out.DeltaZIncr[e * nl + k]   = castOut<Scalar, OutT>(incrScratch[k]);
         out.DeltaZMoment[e * nl + k] = castOut<Scalar, OutT>(InvGravityS * moment);
      }

      // Pass two: sea-floor anchor
      const Scalar fp0 = fromDouble<Scalar>(PressureInterface(c0, kbot + 1));
      const Scalar fp1 = fromDouble<Scalar>(PressureInterface(c1, kbot + 1));
      const bool shallow0 = fp0 <= fp1;
      const int ideep     = shallow0 ? c1 : c0;
      const int kdeep     = findLayerForPress<Scalar>(
          PressureInterface, ideep, in.MinLayerCell[ideep],
          in.MaxLayerCell[ideep], shallow0 ? fp0 : fp1, kbot);
      const int ka0 = shallow0 ? kbot : kdeep;
      const int ka1 = shallow0 ? kdeep : kbot;

      const Scalar anchorPress = scalePow2(
          fromDouble<Scalar>(PressureInterface(c0, ka0 + 1)) +
              fromDouble<Scalar>(PressureInterface(c1, ka1 + 1)),
          0.5f);
      const EdgeEos<Scalar> anchorEos = buildEdgeEos<Scalar>(
          SpecVol, SpecVolDCt, SpecVolDSa, SpecVolDP, ConservTemp, AbsSalinity,
          PressureMid, c0, ka0, c1, ka1);

      Scalar anchor =
          fromDouble<Scalar>(GeomZInterface(c1, ka1 + 1)) -
          fromDouble<Scalar>(GeomZInterface(c0, ka0 + 1));

      for (int side = 0; side < 2; ++side) {
         const int ic   = (side == 0) ? c0 : c1;
         const int ka   = (side == 0) ? ka0 : ka1;
         const Scalar cp = fromDouble<Scalar>(PressureInterface(ic, ka + 1));
         const Scalar mid  = scalePow2(anchorPress + cp, 0.5f);
         const Scalar half = scalePow2(cp - anchorPress, 0.5f);

         Scalar integral(0.0f);
         for (int iq = 0; iq < P.NQuad; ++iq) {
            const Scalar press  = mid + half * Rule.Nodes[iq];
            const Scalar weight = half * Rule.Weights[iq];
            const int kf        = findLayerForPress<Scalar>(
                PressureInterface, ic, in.MinLayerCell[ic], in.MaxLayerCell[ic],
                press, ka);
            const Scalar temp = linearReconEval<Scalar>(
                ConservTemp(ic, kf), SlopeCtIn(ic, kf), PressureMid(ic, kf),
                press);
            const Scalar salt = linearReconEval<Scalar>(
                AbsSalinity(ic, kf), SlopeSaIn(ic, kf), PressureMid(ic, kf),
                press);
            integral =
                integral + weight * edgeSpecVol<Scalar>(anchorEos, temp, salt, press);
         }
         if (side == 0)
            anchor = anchor - InvGravityS * integral;
         else
            anchor = anchor + InvGravityS * integral;
      }

      if (kdeep != kbot) {
         const MatchedEos<Scalar> floorEos = buildMatchedEos<Scalar>(
             SpecVolDCt, SpecVolDSa, c0, kbot, c1, kbot);
         const Scalar floorPress = scalePow2(fp0 + fp1, 0.5f);
         const Scalar mid        = scalePow2(anchorPress + floorPress, 0.5f);
         const Scalar half       = scalePow2(floorPress - anchorPress, 0.5f);

         Scalar integral(0.0f);
         for (int iq = 0; iq < P.NQuad; ++iq) {
            const Scalar press  = mid + half * Rule.Nodes[iq];
            const Scalar weight = half * Rule.Weights[iq];
            const int kf0       = findLayerForPress<Scalar>(
                PressureInterface, c0, in.MinLayerCell[c0], in.MaxLayerCell[c0],
                press, kbot);
            const int kf1 = findLayerForPress<Scalar>(
                PressureInterface, c1, in.MinLayerCell[c1], in.MaxLayerCell[c1],
                press, kbot);
            const Scalar t0 = linearReconEval<Scalar>(
                ConservTemp(c0, kf0), SlopeCtIn(c0, kf0), PressureMid(c0, kf0),
                press);
            const Scalar s0 = linearReconEval<Scalar>(
                AbsSalinity(c0, kf0), SlopeSaIn(c0, kf0), PressureMid(c0, kf0),
                press);
            const Scalar t1 = linearReconEval<Scalar>(
                ConservTemp(c1, kf1), SlopeCtIn(c1, kf1), PressureMid(c1, kf1),
                press);
            const Scalar s1 = linearReconEval<Scalar>(
                AbsSalinity(c1, kf1), SlopeSaIn(c1, kf1), PressureMid(c1, kf1),
                press);
            integral =
                integral +
                weight * matchedPressSpecVolDiff<Scalar>(floorEos, t0, s0, t1, s1);
         }
         anchor = anchor - InvGravityS * integral;
      }

      out.DeltaZFixedP[e * nlp1 + kbot + 1] = castOut<Scalar, OutT>(anchor);

      Scalar accum(0.0f);
      for (int k = kbot; k >= ktop; --k) {
         accum = accum + incrScratch[k];
         out.DeltaZFixedP[e * nlp1 + k] = castOut<Scalar, OutT>(anchor + accum);
      }
   }

   // 3. computePressureGrad (FiniteVolume, from stored-double DeltaZFixedPIn / DeltaZMomentIn)
   const Scalar Zero(0.0f);
   for (size_t e = 0; e < ne; ++e) {
      const int ktop = in.MinLayerEdgeBot[e];
      const int kbot = in.MaxLayerEdgeTop[e];
      if (kbot < ktop)
         continue;
      const int c0 = in.CellsOnEdge[e * 2 + 0];
      const int c1 = in.CellsOnEdge[e * 2 + 1];
      const Scalar invDc           = invScalar<Scalar>(in.DcEdge[e]);
      const Scalar negGravityInvDc = (-GravityS) * invDc;
      for (int k = ktop; k <= kbot; ++k) {
         const Scalar res = finiteVolumeTendUpdateScalar<Scalar>(
             0.0, in.EdgeMask[e * nl + k], PressureInterface(c0, k),
             PressureInterface(c0, k + 1), PressureInterface(c1, k),
             PressureInterface(c1, k + 1), in.DeltaZFixedPIn[e * nlp1 + k + 1],
             in.DeltaZMomentIn[e * nl + k], negGravityInvDc, Zero);
         out.FiniteVolumeTend[e * nl + k] = castOut<Scalar, OutT>(res);
      }
   }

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
   if (argc < 5) {
      fprintf(stderr, "Usage: %s <dir> nc ne nl\n", argv[0]);
      return 2;
   }
   const char *dir = argv[1];
   Inputs in;
   in.nc   = strtoull(argv[2], nullptr, 10);
   in.ne   = strtoull(argv[3], nullptr, 10);
   in.nl   = strtoull(argv[4], nullptr, 10);
   in.nlp1 = in.nl + 1;

   in.CellsOnEdge     = rd<int32_t>(dir, "CellsOnEdge.bin", in.ne * 2);
   in.MinLayerCell    = rd<int32_t>(dir, "MinLayerCell.bin", in.nc + 1);
   in.MaxLayerCell    = rd<int32_t>(dir, "MaxLayerCell.bin", in.nc + 1);
   in.MinLayerEdgeBot = rd<int32_t>(dir, "MinLayerEdgeBot.bin", in.ne + 1);
   in.MaxLayerEdgeTop = rd<int32_t>(dir, "MaxLayerEdgeTop.bin", in.ne + 1);

   in.DcEdge            = rd<double>(dir, "DcEdge.bin", in.ne);
   in.EdgeMask          = rd<double>(dir, "EdgeMask.bin", in.ne * in.nl);
   in.PressureMid       = rd<double>(dir, "PressureMid.bin", in.nc * in.nl);
   in.PressureInterface = rd<double>(dir, "PressureInterface.bin", in.nc * in.nlp1);
   in.GeomZInterface    = rd<double>(dir, "GeomZInterface.bin", in.nc * in.nlp1);
   in.Temperature       = rd<double>(dir, "Temperature.bin", in.nc * in.nl);
   in.Salinity          = rd<double>(dir, "Salinity.bin", in.nc * in.nl);
   in.SpecVol           = rd<double>(dir, "SpecVol.bin", in.nc * in.nl);
   in.SpecVolDCt        = rd<double>(dir, "SpecVolDCt.bin", in.nc * in.nl);
   in.SpecVolDSa        = rd<double>(dir, "SpecVolDSa.bin", in.nc * in.nl);
   in.SpecVolDP         = rd<double>(dir, "SpecVolDP.bin", in.nc * in.nl);

   PGradParams P;
   // Populate stored-double intermediate inputs using double passes so each
   // downstream kernel is evaluated from identical stored-double inputs
   in.ReconSlopeCtIn.assign(in.nc * in.nl, 0.0);
   in.ReconSlopeSaIn.assign(in.nc * in.nl, 0.0);
   in.DeltaZFixedPIn.assign(in.ne * in.nlp1, 0.0);
   in.DeltaZMomentIn.assign(in.ne * in.nl, 0.0);

   auto pre1         = evaluateAll<double, double>(in, P);
   in.ReconSlopeCtIn = pre1.ReconSlopeCt;
   in.ReconSlopeSaIn = pre1.ReconSlopeSa;
   auto pre2         = evaluateAll<double, double>(in, P);
   in.DeltaZFixedPIn = pre2.DeltaZFixedP;
   in.DeltaZMomentIn = pre2.DeltaZMoment;

   auto ref = evaluateAll<long double, long double>(in, P);
   auto dbl = evaluateAll<double, double>(in, P);
   auto ff  = evaluateAll<xp::FloatFloat, double>(in, P);
   auto fff = evaluateAll<xp::FloatFloatFast, double>(in, P);

#define EMIT(Q)                                \
   emitDiffs(dir, #Q, "double", ref.Q, dbl.Q); \
   emitDiffs(dir, #Q, "ff", ref.Q, ff.Q);      \
   emitDiffs(dir, #Q, "ff_fast", ref.Q, fff.Q);

   EMIT(ReconSlopeCt);
   EMIT(ReconSlopeSa);
   EMIT(DeltaZIncr);
   EMIT(DeltaZMoment);
   EMIT(DeltaZFixedP);
   EMIT(FiniteVolumeTend);
#undef EMIT

   printf("pgrad_digits_ref: OK\n");
   return 0;
}
