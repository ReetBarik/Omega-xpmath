// Host test of the float-float TEOS-10 point functions in EosXpmath.h (the second copy of the
// polynomial) against (a) the EXISTING Real helpers of Eos.h (ref_d, double) and (b) a quad reference
// (ref_q, same text with exact quad literals), over a grid of (Ct, Sa, P).
//
// ref_d / ref_q come from extract_eos_ref.py, which cuts the helpers out of Eos.h unchanged, so a
// transcription error in EosXpmath.h cannot hide: it appears here far above the ~2e-15 conversion floor.
//
// Functions: SpecVol (operator() path and AtPoint path), SpecVolDCt, SpecVolDSa, SpecVolDP, alpha, beta
// (at the same state, Sp = the double specific volume), and N2 = the Brunt-Vaisala expression of
// Teos10BruntVaisalaFreqSq::operator() for pairs of adjacent levels.
//
// Columns per function: ff-vs-quad, ff-vs-Real(double), Real(double)-vs-quad; each as max and median
// of |a-b|/|b| and the max of |a-b|/max(|b|, 1e-3 max|b|) ("fl", guards zero crossings).
#include "eos_ref.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>
#include <xp/ff_fast.hpp>
#include <xp/ff_math.hpp>
#include "EosXpmath.h"

using QD = __float128;
enum { SV, DCT, DSA, DP, ALPHA, BETA, N2, NF };
static const char *FN[NF] = {"SpecVol", "SpecVolDCt", "SpecVolDSa", "SpecVolDP", "alpha", "beta", "N2"};

struct Pt {
    double v[NF];   // existing Real result
    QD q[NF];       // quad reference
    double sv_op;   // Real operator()-path specific volume (same expression as SV)
};
struct In { double Ct, Sa, P, Ct2, Sa2, P2; };

static double rel(double a, QD b) {
    const double e = (double)fabsq((QD)a - b), r = (double)fabsq(b);
    return r > 0 ? e / r : (e == 0 ? 0 : 1);
}

struct Acc {
    std::vector<double> r, fl;
    void add(double a, QD b, double floorv) {
        r.push_back(rel(a, b));
        const double e = (double)fabsq((QD)a - b);
        fl.push_back(e / std::max((double)fabsq(b), floorv));
    }
    double mx(const std::vector<double> &v) const { return *std::max_element(v.begin(), v.end()); }
    double med(std::vector<double> v) const {
        std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
        return v[v.size() / 2];
    }
};

static int doGrid(bool exact) {
    // exact: every input (Ct, Sa, P, the layer values, Sp) is a float value, so the double -> float-float
    // conversion is exact and only the arithmetic error remains
    auto rf = [&](double v) { return exact ? (double)(float)v : v; };
    const double G = 9.80665;
    ref_d::Teos10Eos ed;
    ref_q::Teos10Eos eq;
    std::vector<In> in;
    std::vector<Pt> pt;
    const double dcs[3] = {-0.37, 0.05, 0.9}, dss[3] = {-0.08, 0.002, 0.15}, dps[2] = {1.0e5, 5.0e5};
    int npair = 0;
    for (int it = 0; it < 38; it++) {
        const double Ct = rf(-2.0 + it * 1.0 + 0.0123456789 * it);
        for (int is = 0; is < 22; is++) {
            const double Sa = rf(0.5 + is * 1.9 + 0.00314159 * is);
            for (int ip = 0; ip < 25; ip++) {
                const double P = rf(ip == 0 ? 0.0 : 1.0e5 * ip * ip * 7.3 + 123.456 * ip);  // up to ~1e8 Pa
                const double c2 = rf(Ct + dcs[(it + is) % 3]), s2 = rf(Sa + dss[(is + ip) % 3]), p2 = rf(P + dps[(it + ip) % 2]);
                in.push_back({Ct, Sa, P, c2, s2, p2});
                npair++;
            }
        }
    }
    pt.resize(in.size());
    double scale[NF] = {};
    for (size_t k = 0; k < in.size(); k++) {
        const In &x = in[k];
        Pt &p = pt[k];
        QD q4[4];
        double d4[4];
        ed.calcSpecVolAndDerivsAtPoint(x.Ct, x.Sa, x.P, d4[0], d4[1], d4[2], d4[3]);
        eq.calcSpecVolAndDerivsAtPoint((QD)x.Ct, (QD)x.Sa, (QD)x.P, q4[0], q4[1], q4[2], q4[3]);
        for (int f = 0; f < 4; f++) { p.v[f] = d4[f]; p.q[f] = q4[f]; }
        const double sp = rf(d4[0]);  // the stored (double) specific volume
        p.v[ALPHA] = ref_d::Teos10BruntVaisalaFreqSq::calcAlpha(x.Sa, x.Ct, x.P, sp);
        p.v[BETA] = ref_d::Teos10BruntVaisalaFreqSq::calcBeta(x.Sa, x.Ct, x.P, sp);
        p.q[ALPHA] = ref_q::Teos10BruntVaisalaFreqSq::calcAlpha((QD)x.Sa, (QD)x.Ct, (QD)x.P, (QD)sp);
        p.q[BETA] = ref_q::Teos10BruntVaisalaFreqSq::calcBeta((QD)x.Sa, (QD)x.Ct, (QD)x.P, (QD)sp);
        // N2 for the pair (level 1, level 2); each level's stored SpecVol is the double Real result
        double s1, s2, t;
        ed.calcSpecVolAndDerivsAtPoint(x.Ct, x.Sa, x.P, s1, t, t, t);
        ed.calcSpecVolAndDerivsAtPoint(x.Ct2, x.Sa2, x.P2, s2, t, t, t);
        s1 = rf(s1);
        s2 = rf(s2);
        const double CtI = 0.5 * (x.Ct2 + x.Ct), SaI = 0.5 * (x.Sa2 + x.Sa), PI = 0.5 * (x.P2 + x.P), SpI = 0.5 * (s2 + s1);
        const double dSa = x.Sa2 - x.Sa, dCt = x.Ct2 - x.Ct, dP = x.P2 - x.P;
        const double Al = ref_d::Teos10BruntVaisalaFreqSq::calcAlpha(SaI, CtI, PI, SpI);
        const double Be = ref_d::Teos10BruntVaisalaFreqSq::calcBeta(SaI, CtI, PI, SpI);
        p.v[N2] = G * G * (Be * dSa - Al * dCt) / (SpI * dP);
        const QD qC = ((QD)x.Ct2 + (QD)x.Ct) / 2, qS = ((QD)x.Sa2 + (QD)x.Sa) / 2, qP = ((QD)x.P2 + (QD)x.P) / 2,
                 qSp = ((QD)s2 + (QD)s1) / 2;
        const QD qG = (QD)9.80665Q;
        const QD qAl = ref_q::Teos10BruntVaisalaFreqSq::calcAlpha(qS, qC, qP, qSp);
        const QD qBe = ref_q::Teos10BruntVaisalaFreqSq::calcBeta(qS, qC, qP, qSp);
        p.q[N2] = qG * qG * (qBe * ((QD)x.Sa2 - (QD)x.Sa) - qAl * ((QD)x.Ct2 - (QD)x.Ct)) / (qSp * ((QD)x.P2 - (QD)x.P));
        for (int f = 0; f < NF; f++) scale[f] = std::max(scale[f], (double)fabsq(p.q[f]));
    }

    int bad = 0;
    printf("\n######## %s inputs ########\n", exact ? "FLOAT-REPRESENTABLE (conversion exact: arithmetic error only)" : "ARBITRARY DOUBLE (conversion error + arithmetic)");
    printf("# %zu states (Ct -2..36 degC, Sa 0.5..41 g/kg, P 0..~1e8 Pa); N2 on %d adjacent-level pairs\n", in.size(), npair);
    printf("# columns: max rel / median rel / max fl, for [ff vs quad] [ff vs Real] [Real vs quad]\n");
    for (int tier = 0; tier < 2; tier++) {
        printf("\n== tier %s ==\n", tier == 0 ? "ff (FloatFloat)" : "ff_fast (FloatFloatFast)");
        printf("%-10s | %-26s | %-26s | %-26s\n", "function", "ff vs quad", "ff vs Real(double)", "Real vs quad");
        Acc a[NF][3], op;  // op: operator() path of SpecVol
        for (size_t k = 0; k < in.size(); k++) {
            const In &x = in[k];
            const Pt &p = pt[k];
            double f[NF];
            auto run = [&](auto tag) {
                using T = decltype(tag);
                OMEGA::EosXp::specVolAndDerivs<T>(x.Ct, x.Sa, x.P, f[0], f[1], f[2], f[3]);
                const double sp = rf(p.v[SV]);
                f[ALPHA] = OMEGA::EosXp::toDouble(OMEGA::EosXp::calcAlpha(T(x.Sa), T(x.Ct), T(x.P), T(sp)));
                f[BETA] = OMEGA::EosXp::toDouble(OMEGA::EosXp::calcBeta(T(x.Sa), T(x.Ct), T(x.P), T(sp)));
                double s1 = rf(p.v[SV]), s2;
                double t;
                ref_d::Teos10Eos e;
                e.calcSpecVolAndDerivsAtPoint(x.Ct2, x.Sa2, x.P2, s2, t, t, t);
                s2 = rf(s2);
                f[N2] = OMEGA::EosXp::bruntVaisalaFreqSq<T>(0.5 * (x.Ct2 + x.Ct), 0.5 * (x.Sa2 + x.Sa), 0.5 * (x.P2 + x.P),
                                                          0.5 * (s2 + s1), x.Sa2 - x.Sa, x.Ct2 - x.Ct, x.P2 - x.P);
                op.add(OMEGA::EosXp::specVol<T>(x.Ct, x.Sa, x.P), p.q[SV], scale[SV] * 1e-3);
            };
            if (tier == 0) run(xp::FloatFloat()); else run(xp::FloatFloatFast());
            for (int fn = 0; fn < NF; fn++) {
                a[fn][0].add(f[fn], p.q[fn], scale[fn] * 1e-3);
                a[fn][1].add(f[fn], (QD)p.v[fn], scale[fn] * 1e-3);
                a[fn][2].add(p.v[fn], p.q[fn], scale[fn] * 1e-3);
            }
        }
        for (int fn = 0; fn < NF; fn++) {
            printf("%-10s |", FN[fn]);
            for (int c = 0; c < 3; c++)
                printf(" %.1e %.1e %.1e %s", a[fn][c].mx(a[fn][c].r), a[fn][c].med(a[fn][c].r), a[fn][c].mx(a[fn][c].fl), c < 2 ? "|" : "\n");
            // a transcription error would be many orders above the double/ff noise
            if (a[fn][0].mx(a[fn][0].fl) > 1e-9 || a[fn][1].mx(a[fn][1].fl) > 1e-9 || a[fn][0].med(a[fn][0].r) > 1e-12) { printf("   ^^ FAIL\n"); bad++; }
        }
        printf("%-10s | %.1e %.1e %.1e   (operator() path vs quad)\n", "SpecVol*", op.mx(op.r), op.med(op.r), op.mx(op.fl));
        if (op.mx(op.fl) > 1e-9) { printf("   ^^ FAIL\n"); bad++; }
    }
        printf("\nconversion floor: a double stored as two floats keeps <= 49 bits: 2^-49 = %.2e, 2^-48 = %.2e\n", 0x1p-49, 0x1p-48);
    printf("%s\n", bad ? "FAILED" : "PASSED (max fl <= 1e-9 and median rel <= 1e-12, every function, both tiers)");
    return bad ? 1 : 0;
}

int main() { const int a = doGrid(false); const int b = doGrid(true); return a | b; }
