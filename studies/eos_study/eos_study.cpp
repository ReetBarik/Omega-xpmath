// Accuracy study of Omega's TEOS-10 specific-volume polynomial in
// float / double / float-float / double-double against a __float128 reference.
#include <algorithm>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "teos10_poly.hpp"
#include <gswteos-10.h>

using namespace teos;

struct State { double Ct, Sa, P; };

static double rf(double x) { return (double)(float)x; } // round to float-exact

// ---- sample set ------------------------------------------------------------
static std::vector<State> makeStates(int nRand) {
    std::vector<State> s;
    const int nT = 15, nS = 15, nP = 13;
    for (int i = 0; i < nT; ++i)
        for (int j = 0; j < nS; ++j)
            for (int k = 0; k < nP; ++k)
                s.push_back({rf(-2.0 + 42.0 * i / (nT - 1)), rf(0.0 + 42.0 * j / (nS - 1)),
                             rf(6.0e7 * k / (nP - 1))});
    std::mt19937_64 g(12345);
    std::uniform_real_distribution<double> uT(-2, 40), uS(0, 42), uP(0, 6e7);
    for (int i = 0; i < nRand; ++i) s.push_back({rf(uT(g)), rf(uS(g)), rf(uP(g))});
    return s;
}

struct Case { const char *name; double dCt, dSa, dP; };
static const Case cases[] = {
    {"dCt=1e-2 K", 1e-2, 0, 0}, {"dCt=1e-3 K", 1e-3, 0, 0},
    {"dSa=1e-2 g/kg", 0, 1e-2, 0}, {"dP=1e3 Pa (0.1 dbar)", 0, 0, 1e3},
    {"dP=10 Pa", 0, 0, 10},
};
constexpr int NC = sizeof(cases) / sizeof(cases[0]);

struct Result {
    std::vector<quad> v;             // v(state)
    std::vector<quad> dv[NC];        // v(state2)-v(state), evaluated in T
};

static std::vector<State> shifted(const std::vector<State> &s, const Case &c) {
    std::vector<State> r(s.size());
    for (size_t i = 0; i < s.size(); ++i)
        r[i] = {rf(s[i].Ct + c.dCt), rf(s[i].Sa + c.dSa), rf(s[i].P + c.dP)};
    return r;
}

template <class T>
static Result run(CoefMode mode, const std::vector<State> &S, const std::vector<State> (&S2)[NC]) {
    Teos10<T> e(mode);
    auto ev = [&](const State &s) {
        return e.specVol(fromDouble<T>(s.Ct), fromDouble<T>(s.Sa), fromDouble<T>(s.P));
    };
    Result r;
    r.v.resize(S.size());
    for (int c = 0; c < NC; ++c) r.dv[c].resize(S.size());
    for (size_t i = 0; i < S.size(); ++i) {
        T v = ev(S[i]);
        r.v[i] = toQuad(v);
        for (int c = 0; c < NC; ++c) r.dv[c][i] = toQuad(ev(S2[c][i]) - v);
    }
    return r;
}

static double q2d(quad x) { return (double)x; }

static double pct(std::vector<double> v, double p) {
    size_t k = (size_t)(p * (v.size() - 1));
    std::nth_element(v.begin(), v.begin() + k, v.end());
    return v[k];
}

int main() {
    auto S = makeStates(200000);
    std::vector<State> S2[NC];
    for (int c = 0; c < NC; ++c) S2[c] = shifted(S, cases[c]);
    printf("# samples: %zu (15x15x13 grid + 200000 random), all inputs float-exact\n\n", S.size());

    // reference: quad arithmetic, quad-parsed decimal coefficients
    Result ref = run<quad>(CoefMode::Decimal, S, S2);

    struct Row { std::string name; Result r; };
    std::vector<Row> rows;
    rows.push_back({"double  (decimal coefs)", run<double>(CoefMode::Decimal, S, S2)});
    rows.push_back({"float   (decimal coefs)", run<float>(CoefMode::Decimal, S, S2)});
    rows.push_back({"ff      (decimal coefs)", run<xp::FloatFloat>(CoefMode::Decimal, S, S2)});
    rows.push_back({"dd      (decimal coefs)", run<xp::DoubleDouble>(CoefMode::Decimal, S, S2)});
    rows.push_back({"float   (double-rounded coefs)", run<float>(CoefMode::Double, S, S2)});
    rows.push_back({"ff      (double-rounded coefs)", run<xp::FloatFloat>(CoefMode::Double, S, S2)});
    rows.push_back({"dd      (double-rounded coefs)", run<xp::DoubleDouble>(CoefMode::Double, S, S2)});
    rows.push_back({"quad    (double-rounded coefs)", run<quad>(CoefMode::Double, S, S2)});

    // ---- 1. specific volume relative error ---------------------------------
    printf("## Specific volume, relative error |v_T - v_ref| / |v_ref|\n\n");
    printf("| type | median | p99 | max |\n|---|---|---|---|\n");
    for (auto &row : rows) {
        std::vector<double> e(S.size());
        for (size_t i = 0; i < S.size(); ++i)
            e[i] = q2d(fabsq((row.r.v[i] - ref.v[i]) / ref.v[i]));
        printf("| %s | %.2e | %.2e | %.2e |\n", row.name.c_str(), pct(e, 0.5), pct(e, 0.99),
               *std::max_element(e.begin(), e.end()));
    }

    // ---- 2. differences between nearby states ------------------------------
    for (int c = 0; c < NC; ++c) {
        std::vector<double> aref(S.size());
        double sumrel = 0;
        for (size_t i = 0; i < S.size(); ++i) {
            aref[i] = q2d(fabsq(ref.dv[c][i]));
            sumrel += q2d(fabsq(ref.dv[c][i] / ref.v[i]));
        }
        double med = pct(aref, 0.5);
        printf("\n## Difference case: %s   (median |dv_ref| = %.3e m3/kg, median |dv|/v = %.2e)\n\n",
               cases[c].name, med, pct(aref, 0.5) / 1.0e-3);
        printf("| type | median rel err of dv | p99 rel err | max abs err / median|dv_ref| |\n|---|---|---|---|\n");
        for (auto &row : rows) {
            std::vector<double> rel(S.size());
            double maxabs = 0;
            for (size_t i = 0; i < S.size(); ++i) {
                double ae = q2d(fabsq(row.r.dv[c][i] - ref.dv[c][i]));
                rel[i]    = aref[i] > 0 ? ae / aref[i] : (ae > 0 ? 1e300 : 0);
                maxabs    = std::max(maxabs, ae);
            }
            printf("| %s | %.2e | %.2e | %.2e |\n", row.name.c_str(), pct(rel, 0.5),
                   pct(rel, 0.99), maxabs / med);
        }
    }

    // ---- 3. cross-check vs GSW-C and EosTest.cpp ---------------------------
    printf("\n## Cross-check of double result\n\n");
    {
        Teos10<double> ed(CoefMode::Decimal);
        const double TeosSVExpValue = 0.0009732819628; // EosTest.cpp:42
        double vd = ed.specVol(10.0, 30.0, 1.0e7);     // Ct, Sa, P (EosTest.cpp:66-68)
        double vg = gsw_specvol(30.0, 10.0, 1.0e7 * 1.0e-4);
        quad vq   = ref.v[0];
        {
            Teos10<quad> eq(CoefMode::Decimal);
            vq = eq.specVol(10, 30, 1e7);
        }
        printf("test state Sa=30 g/kg, Ct=10 degC, P=1e7 Pa\n");
        printf("  Omega-poly double : %.16e\n", vd);
        printf("  GSW-C gsw_specvol : %.16e\n", vg);
        printf("  quad reference    : %.16Qe\n", vq) ;
        printf("  EosTest expected  : %.16e (12 sig digits as printed)\n", TeosSVExpValue);
        printf("  rel diff double vs EosTest : %.3e (EosTest RTol = 1e-10)\n", fabs(vd - TeosSVExpValue) / TeosSVExpValue);
        printf("  rel diff GSW-C vs EosTest  : %.3e\n", fabs(vg - TeosSVExpValue) / TeosSVExpValue);
        printf("  rel diff double vs GSW-C   : %.3e\n", fabs(vd - vg) / vg);
        printf("  rel diff quad vs GSW-C     : %.3e\n", q2d(fabsq((vq - (quad)vg) / vq)));
        printf("  rel diff quad vs EosTest   : %.3e\n", q2d(fabsq((vq - (quad)TeosSVExpValue) / vq)));
    }
    {
        // over all samples: Omega-poly double vs GSW-C, and each against quad ref
        std::vector<double> dg(S.size()), gq(S.size());
        double maxdg = 0, maxgq = 0;
        for (size_t i = 0; i < S.size(); ++i) {
            double g = gsw_specvol(S[i].Sa, S[i].Ct, S[i].P * 1.0e-4);
            double d = q2d(rows[0].r.v[i]);
            dg[i]    = fabs(d - g) / fabs(g);
            gq[i]    = q2d(fabsq(((quad)g - ref.v[i]) / ref.v[i]));
            maxdg    = std::max(maxdg, dg[i]);
            maxgq    = std::max(maxgq, gq[i]);
        }
        printf("\nOver all %zu samples:\n", S.size());
        printf("  |Omega-double - GSW-C|/v : median %.2e  max %.2e\n", pct(dg, 0.5), maxdg);
        printf("  |GSW-C - quad ref|/v     : median %.2e  max %.2e\n", pct(gq, 0.5), maxgq);
    }
    return 0;
}
