// N2 of a real Omega state (QU240 initial T, S, PseudoThickness) with three arithmetics, per interface:
//   base : the existing Real code (double), exactly the baseline kernel's expressions
//   ff   : EosXp (FloatFloat), as the patched kernel does
//   quad : same text in __float128, exact decimals, exact averages/differences
// usage: state_n2 <dir with T.bin S.bin H.bin (float64 [ncell][nlay], NaN = inactive)> ncell nlay [col ...]
#include "eos_ref.hpp"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <xp/ff_fast.hpp>
#include <xp/ff_math.hpp>
#include "EosXpmath.h"
using QD = __float128;
static std::vector<double> rd(const char *dir, const char *f, size_t n) {
    std::vector<double> v(n);
    char p[512]; snprintf(p, sizeof p, "%s/%s", dir, f);
    FILE *fp = fopen(p, "rb"); if (!fp || fread(v.data(), 8, n, fp) != n) { perror(p); exit(1); } fclose(fp);
    return v;
}
int main(int argc, char **argv) {
    const char *dir = argv[1]; const size_t nc = atoi(argv[2]), nl = atoi(argv[3]);
    auto T = rd(dir, "T.bin", nc * nl), S = rd(dir, "S.bin", nc * nl), H = rd(dir, "H.bin", nc * nl);
    const double G = 9.80665, Rho = 1026.0;
    ref_d::Teos10Eos ed; ref_q::Teos10Eos eq;
    long nint = 0, sgn_bf = 0, sgn_bq = 0, sgn_fq = 0, neg_b = 0, neg_f = 0, neg_q = 0;
    double worst_b = 0, worst_f = 0;
    auto n2cols = [&](size_t c, bool verbose) {
        int na = 0; while (na < (int)nl && std::isfinite(T[c * nl + na])) na++;
        std::vector<double> P(na), svb(na), svf(na); std::vector<QD> svq(na), Pq(na);
        double acc = 0; QD accq = 0;
        for (int k = 0; k < na; k++) {
            const double inc = G * Rho * H[c * nl + k]; acc += inc; P[k] = acc - 0.5 * inc;
            const QD incq = (QD)9.80665Q * (QD)1026 * (QD)H[c * nl + k]; accq += incq; Pq[k] = accq - incq / 2;
            const double t = T[c * nl + k], s = S[c * nl + k];
            double d[3]; ed.calcSpecVolAndDerivsAtPoint(t, s, P[k], svb[k], d[0], d[1], d[2]);
            svf[k] = OMEGA::EosXp::specVol<xp::FloatFloat>(t, s, P[k]);
            QD q3[3]; eq.calcSpecVolAndDerivsAtPoint((QD)t, (QD)s, Pq[k], svq[k], q3[0], q3[1], q3[2]);
        }
        for (int k = 1; k < na; k++) {
            const double t1 = T[c * nl + k], t0 = T[c * nl + k - 1], s1 = S[c * nl + k], s0 = S[c * nl + k - 1];
            const double CtI = 0.5 * (t1 + t0), SaI = 0.5 * (s1 + s0), PI = 0.5 * (P[k] + P[k - 1]);
            const double dSa = s1 - s0, dCt = t1 - t0, dP = P[k] - P[k - 1];
            double SpI = 0.5 * (svb[k] + svb[k - 1]);
            const double Al = ref_d::Teos10BruntVaisalaFreqSq::calcAlpha(SaI, CtI, PI, SpI), Be = ref_d::Teos10BruntVaisalaFreqSq::calcBeta(SaI, CtI, PI, SpI);
            const double nb = G * G * (Be * dSa - Al * dCt) / (SpI * dP);
            const double nf = OMEGA::EosXp::bruntVaisalaFreqSq<xp::FloatFloat>(CtI, SaI, PI, 0.5 * (svf[k] + svf[k - 1]), dSa, dCt, dP);
            const QD qC = ((QD)t1 + (QD)t0) / 2, qS = ((QD)s1 + (QD)s0) / 2, qP = (Pq[k] + Pq[k - 1]) / 2, qSp = (svq[k] + svq[k - 1]) / 2;
            const QD qAl = ref_q::Teos10BruntVaisalaFreqSq::calcAlpha(qS, qC, qP, qSp), qBe = ref_q::Teos10BruntVaisalaFreqSq::calcBeta(qS, qC, qP, qSp);
            const QD qdP = Pq[k] - Pq[k - 1];
            const double nq = (double)((QD)9.80665Q * (QD)9.80665Q * (qBe * ((QD)s1 - (QD)s0) - qAl * ((QD)t1 - (QD)t0)) / (qSp * qdP));
            if (verbose) printf("  col %zu interface %d (layers %d|%d): N2 base %+.6e  ff %+.6e  quad %+.6e   dCt %+.3e dSa %+.3e\n", c, k, k - 1, k, nb, nf, nq, dCt, dSa);
            nint++; neg_b += nb < 0; neg_f += nf < 0; neg_q += nq < 0;
            sgn_bf += (nb < 0) != (nf < 0); sgn_bq += (nb < 0) != (nq < 0); sgn_fq += (nf < 0) != (nq < 0);
            if (nq != 0) { worst_b = std::max(worst_b, std::fabs((nb - nq) / nq)); worst_f = std::max(worst_f, std::fabs((nf - nq) / nq)); }
        }
    };
    for (size_t c = 0; c < nc; c++) n2cols(c, false);
    printf("interfaces %ld; N2<0: base %ld ff %ld quad %ld; sign(base)!=sign(ff): %ld, base!=quad: %ld, ff!=quad: %ld\n", nint, neg_b, neg_f, neg_q, sgn_bf, sgn_bq, sgn_fq);
    printf("worst plain relative error vs quad: base %.2e, ff %.2e\n", worst_b, worst_f);
    for (int i = 4; i < argc; i++) { printf("column %s\n", argv[i]); n2cols(atoi(argv[i]), true); }
}
