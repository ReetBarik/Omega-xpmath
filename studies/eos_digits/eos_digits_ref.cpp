// Binary128 reference for the Omega TEOS-10 kernels on a stored state, and the RELATIVE error of the kernel
// outputs computed in quad (nothing is subtracted in double).
//
//   eos_digits_ref <dir> <ncell> <nlay> <kdisp>
//
// <dir> holds raw little-endian files (no headers):
//   T.bin S.bin P.bin        float64 [ncell][nlay]    stored Temperature, Salinity, PressureMid
//   SV.bin DCT.bin DSA.bin DP.bin DISP.bin
//                            float64 [ncell][nlay]    candidate outputs of the kernels
//   N2.bin                   float64 [ncell][nlay+1]  candidate BruntVaisalaFreqSq
//   PDISP.bin                float64 [ncell][nlay]    the pressure array the SpecVolDisplaced kernel read
//   KMIN.bin KMAX.bin        int32   [ncell]          first / last active layer (0-based, inclusive)
// and the program writes <dir>/ref.bin: for each of the 6 quantities (SV DCT DSA DP N2 DISP), three float64
// arrays (ref_hi, abs_err, rel_err) and then ref_lo, each of the quantity's shape (inactive points are 0):
//   ref_hi = (double)ref, ref_lo = (double)(ref - ref_hi), abs_err = (double)|cand - ref| (quad subtraction),
//   rel_err = (double)(|cand - ref| / |ref|) (quad division; +inf if ref == 0 and cand != ref, 0 if equal).
//
// The reference is the SAME algorithm as the kernels (Eos.h of the Omega worktree, cut out unchanged by
// extract_eos_ref.py, with exact quad decimal literals), evaluated on the SAME stored double inputs:
//   SpecVol, DCt, DSa, DP : Teos10Eos::calcSpecVolAndDerivsAtPoint(T, S, PressureMid) at every active (cell, layer)
//   N2 : Teos10BruntVaisalaFreqSq::operator() at interior interfaces K = KMin+1 .. KMax from the stored T, S, P and
//        the stored SpecVol of the run under test (the kernel input): quad averages of layers K and K-1, quad
//        differences, G*G*(Beta*dSa - Alpha*dCt)/(SpInt*dP)
//   SpecVolDisplaced : Teos10Eos::operator() path: specific volume at the pressure of layer
//        KP = max(KMin, min(K + KDisp, KMax)), pressure = PDISP[cell][KP]
//
// Quad type: __float128 + libquadmath on x86; long double (IEEE binary128) on aarch64 (see build_ref.sh).
#include "eos_ref.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifndef QD
#error "build with -DQD=<quad type>, see build_ref.sh"
#endif
#ifdef USE_QUADMATH
#define QABS(x) fabsq(x)
#define QLIT(x) x##Q
#else
#define QABS(x) fabsl(x)
#define QLIT(x) x##L
#endif

template <class V> static std::vector<V> rd(const char *dir, const char *f, size_t n) {
    std::vector<V> v(n);
    char p[1024];
    snprintf(p, sizeof p, "%s/%s", dir, f);
    FILE *fp = fopen(p, "rb");
    if (!fp || fread(v.data(), sizeof(V), n, fp) != n) { perror(p); exit(1); }
    fclose(fp);
    return v;
}

struct Quant {
    size_t n;
    std::vector<double> hi, ae, re, lo;
    explicit Quant(size_t n_) : n(n_), hi(n_, 0.0), ae(n_, 0.0), re(n_, 0.0), lo(n_, 0.0) {}
    void set(size_t i, QD ref, double cand) {
        const QD e = QABS((QD)cand - ref), r = QABS(ref);
        hi[i] = (double)ref;
        lo[i] = (double)(ref - (QD)hi[i]);
        ae[i] = (double)e;
        // NaN candidate: e is NaN, propagates to ae and re
        re[i] = (e != e) ? (double)e : (e == 0 ? 0.0 : (r == 0 ? INFINITY : (double)(e / r)));
    }
};

int main(int argc, char **argv) {
    if (argc != 5) { fprintf(stderr, "usage: %s dir ncell nlay kdisp\n", argv[0]); return 2; }
    const char *dir = argv[1];
    const size_t nc = atol(argv[2]), nl = atol(argv[3]);
    const int kdisp = atoi(argv[4]);
    auto T = rd<double>(dir, "T.bin", nc * nl), S = rd<double>(dir, "S.bin", nc * nl), P = rd<double>(dir, "P.bin", nc * nl);
    auto cSV = rd<double>(dir, "SV.bin", nc * nl), cDCt = rd<double>(dir, "DCT.bin", nc * nl),
         cDSa = rd<double>(dir, "DSA.bin", nc * nl), cDP = rd<double>(dir, "DP.bin", nc * nl),
         cDisp = rd<double>(dir, "DISP.bin", nc * nl);
    auto cN2 = rd<double>(dir, "N2.bin", nc * (nl + 1));
    auto KMin = rd<int>(dir, "KMIN.bin", nc), KMax = rd<int>(dir, "KMAX.bin", nc);

    auto Pdisp = rd<double>(dir, "PDISP.bin", nc * nl);  // the pressure array the displaced kernel reads
    ref_q::Teos10Eos eq;
    const QD G = (QD)QLIT(9.80665);
    Quant qSV(nc * nl), qDCt(nc * nl), qDSa(nc * nl), qDP(nc * nl), qN2(nc * (nl + 1)), qDisp(nc * nl);
    // quad specific volume at each active point (for the displaced volume and as a cross-check of SV)
    for (size_t c = 0; c < nc; c++) {
        for (int k = KMin[c]; k <= KMax[c]; k++) {
            const size_t i = c * nl + k;
            QD v, a, b, d;
            eq.calcSpecVolAndDerivsAtPoint((QD)T[i], (QD)S[i], (QD)P[i], v, a, b, d);
            qSV.set(i, v, cSV[i]);
            qDCt.set(i, a, cDCt[i]);
            qDSa.set(i, b, cDSa[i]);
            qDP.set(i, d, cDP[i]);
            // displaced: the pressure level is clamped as in Teos10Eos::operator() (the array is constant pdisp)
            const int kp = std::max(KMin[c], std::min(k + kdisp, KMax[c]));
            const double pk = Pdisp[c * nl + kp];
            QD v2, a2, b2, d2;
            eq.calcSpecVolAndDerivsAtPoint((QD)T[i], (QD)S[i], (QD)pk, v2, a2, b2, d2);
            qDisp.set(i, v2, cDisp[i]);
        }
        for (int k = KMin[c] + 1; k <= KMax[c]; k++) {
            const size_t i = c * nl + k, j = c * nl + k - 1;
            const QD CtI = ((QD)T[i] + (QD)T[j]) / 2, SaI = ((QD)S[i] + (QD)S[j]) / 2, PI = ((QD)P[i] + (QD)P[j]) / 2,
                     SpI = ((QD)cSV[i] + (QD)cSV[j]) / 2;
            const QD dSa = (QD)S[i] - (QD)S[j], dCt = (QD)T[i] - (QD)T[j], dP = (QD)P[i] - (QD)P[j];
            const QD Al = ref_q::Teos10BruntVaisalaFreqSq::calcAlpha(SaI, CtI, PI, SpI);
            const QD Be = ref_q::Teos10BruntVaisalaFreqSq::calcBeta(SaI, CtI, PI, SpI);
            const QD n2 = G * G * (Be * dSa - Al * dCt) / (SpI * dP);
            qN2.set(c * (nl + 1) + k, n2, cN2[c * (nl + 1) + k]);
        }
    }
    char p[1024];
    snprintf(p, sizeof p, "%s/ref.bin", dir);
    FILE *fo = fopen(p, "wb");
    if (!fo) { perror(p); return 1; }
    Quant *qs[6] = {&qSV, &qDCt, &qDSa, &qDP, &qN2, &qDisp};
    for (Quant *q : qs) {
        fwrite(q->hi.data(), 8, q->n, fo);
        fwrite(q->ae.data(), 8, q->n, fo);
        fwrite(q->re.data(), 8, q->n, fo);
        fwrite(q->lo.data(), 8, q->n, fo);
    }
    fclose(fo);
    return 0;
}
