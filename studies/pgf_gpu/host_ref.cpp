// Host-only (plain g++, never nvcc): builds the quad ("exact") synthetic edge states, the
// binary128 reference tendencies, and exports the stored state rounded ONCE into each type.
// aarch64: long double is IEEE binary128 (no quadmath.h).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include <omp.h>
#include <limits>
#include <algorithm>
using Q = long double;
static_assert(sizeof(Q) == 16 && std::numeric_limits<Q>::digits == 113, "need binary128 long double");
#define PGF_HD
#define TEOS_HD
namespace teos {
template <class T> T xsqrt(T x);
template <> inline Q xsqrt<Q>(Q x) { return sqrtl(x); }
template <class T> T cst(double d);
template <> inline Q cst<Q>(double d) { return (Q)d; }
}
inline Q hlf(Q x) { return x * 0.5L; }
#include "teos_full.hpp"
#include "pgf_scan.hpp"

static Q qv(const char *s) {
    if (s[0] != '@') return strtold(s, nullptr);
    std::string n(s + 1);
    if (n == "SaNorm") return Q(40) * strtold("35.16504", nullptr) / Q(35);
    if (n == "CtNorm") return strtold("4.0e+01", nullptr);
    if (n == "DeltaS") return strtold("2.4e+01", nullptr);
    return strtold("1.0e-04", nullptr);  // PNorm, Pa2Db
}
static const teos::Teos10Full<Q> &eosQ() {
    static teos::Teos10Full<Q> e = [] { teos::Teos10Full<Q> x; x.load([](int, const char *s) { return qv(s); }); return x; }();
    return e;
}

namespace {
struct Pool {
    int N = 0, M = 0;
    std::vector<Q> S, ref;                 // S[row*M+m], ref[k*M+m]
    std::vector<double> depth, step, gradEff, dTheta;
    std::vector<int> cat;
} P;

struct Par { Q g, rho0, T0, T1, S0, S1, dTheta, pressBot, dP, bulge, depth; bool flat, gate; };

void buildEdge(int m, const Par &p, int N, std::vector<Q> &S, int M) {
    const Q half_ = 0.5L, zero = 0;
    const auto &eos = eosQ();
    auto &s = S;
    auto setrow = [&](int r, Q v) { s[(size_t)r * M + m] = v; };
    std::vector<Q> Hh(N), SVv(N);
    const int oPI = 0, oZ = 2 * (N + 1), oF = 4 * (N + 1);
    auto rowF = [&](int f, int c, int k) { return oF + 2 * N * f + c * N + k; };
    const Q Pi = strtold("3.14159265358979323846", nullptr);
    for (int c = 0; c < 2; ++c) {
        const Q ColPress = p.pressBot + (c == 1 ? p.dP : zero);
        const Q DeltaP = ColPress / Q(N);
        for (int k = 0; k < N; ++k) {
            if (p.gate) {
                const Q Shape = (c == 1) ? Q(1) : zero;
                const Q PTop = Q(k) * DeltaP + Shape * p.bulge * sinl(Pi * Q(k) / Q(N));
                const Q PBot = Q(k + 1) * DeltaP + Shape * p.bulge * sinl(Pi * Q(k + 1) / Q(N));
                Hh[k] = (PBot - PTop) / (p.g * p.rho0);
            } else Hh[k] = ColPress / Q(N) / (p.g * p.rho0);
        }
        setrow(oPI + c * (N + 1), zero);
        Q Accum = zero;
        for (int k = 0; k < N; ++k) {
            const Q Incr = p.g * p.rho0 * Hh[k];
            Accum += Incr;
            setrow(oPI + c * (N + 1) + k + 1, zero + Accum);
            setrow(rowF(pgf::fPM, c, k), zero + Accum - half_ * Incr);
        }
        for (int k = 0; k < N; ++k) {
            const Q PMid = half_ * (s[(size_t)(oPI + c * (N + 1) + k) * M + m] + s[(size_t)(oPI + c * (N + 1) + k + 1) * M + m]);
            const Q T0 = p.T0 + (c == 1 ? p.dTheta : zero);
            setrow(rowF(pgf::fTm, c, k), T0 + p.T1 * PMid);
            setrow(rowF(pgf::fSm, c, k), p.S0 + p.S1 * PMid);
        }
        for (int k = 0; k < N; ++k) {
            Q sv, dct, dsa, dp;
            eos.specVolAndDerivs(s[(size_t)rowF(pgf::fTm, c, k) * M + m], s[(size_t)rowF(pgf::fSm, c, k) * M + m],
                                 s[(size_t)rowF(pgf::fPM, c, k) * M + m], sv, dct, dsa, dp);
            SVv[k] = sv;
            setrow(rowF(pgf::fSV, c, k), sv); setrow(rowF(pgf::fDCt, c, k), dct);
            setrow(rowF(pgf::fDSa, c, k), dsa); setrow(rowF(pgf::fDP, c, k), dp);
        }
        Q Dep;
        if (p.flat) Dep = p.depth;
        else { Q D = zero; for (int k = N - 1; k >= 0; --k) D += p.rho0 * SVv[k] * Hh[k]; Dep = D; }
        setrow(oZ + c * (N + 1) + N, -Dep);
        Q Acc = zero;
        for (int kk = 0; kk < N; ++kk) {
            const int KL = N - 1 - kk;
            Acc += p.rho0 * SVv[KL] * Hh[KL];
            setrow(oZ + c * (N + 1) + KL, -Dep + Acc);
        }
        // reconstruction slopes (PGradRecon.h), quad
        for (int k = 0; k < N; ++k) {
            const int lo = k > 0 ? k - 1 : k, hi = k < N - 1 ? k + 1 : k;
            auto g_ = [&](int f, int kk) { return s[(size_t)rowF(f, c, kk) * M + m]; };
            const Q dpr = g_(pgf::fPM, hi) - g_(pgf::fPM, lo);
            if (dpr != zero) {
                setrow(rowF(pgf::fSlCt, c, k), (g_(pgf::fTm, hi) - g_(pgf::fTm, lo)) / dpr);
                setrow(rowF(pgf::fSlSa, c, k), (g_(pgf::fSm, hi) - g_(pgf::fSm, lo)) / dpr);
            } else { setrow(rowF(pgf::fSlCt, c, k), zero); setrow(rowF(pgf::fSlSa, c, k), zero); }
        }
    }
}
}  // namespace

extern "C" {
int pool_build(int N, int M, unsigned seed) {
    P.N = N; P.M = M;
    const int R = pgf::rowsTotal(N);
    P.S.assign((size_t)R * M, 0); P.ref.assign((size_t)N * M, 0);
    P.depth.resize(M); P.step.resize(M); P.gradEff.resize(M); P.dTheta.resize(M); P.cat.resize(M);
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> U(0, 1);
    std::vector<Par> par(M);
    for (int m = 0; m < M; ++m) {
        Par p;
        const double depth = std::exp(std::log(200.0) + U(rng) * (std::log(5000.0) - std::log(200.0)));
        const double grad = std::exp(U(rng) * std::log(200.0));              // 1..200 m/km
        const double step = std::min(grad * 4.0, 0.4931 * depth);          // m, DC = 4 km; capped at 0.4931*depth (not 0.5: avoid exact interface ties)
        const int cat = (m % 8 == 0) ? 0 : ((m % 2 == 1) ? 2 : 1);
        p.g = strtold("9.80665", nullptr); p.rho0 = 1026;
        p.T0 = 12; p.T1 = strtold("-2.0e-7", nullptr); p.S0 = 34; p.S1 = strtold("2.5e-8", nullptr);
        p.dTheta = (cat == 2) ? strtold("0.01", nullptr) : 0;
        p.pressBot = (Q)depth * strtold("1.0e4", nullptr);
        p.depth = (Q)depth;
        p.flat = p.gate = (cat == 0);
        p.dP = (cat == 0) ? 0 : (Q)step * strtold("1.0e4", nullptr);
        p.bulge = (cat == 0) ? strtold("0.1875", nullptr) * p.pressBot : Q(0);
        par[m] = p;
        P.depth[m] = depth; P.step[m] = (cat == 0) ? 0 : step; P.gradEff[m] = (cat == 0) ? 0 : step / 4.0;
        P.dTheta[m] = (cat == 2) ? 0.01 : 0; P.cat[m] = cat;
    }
    const Q g = strtold("9.80665", nullptr), dc = 4000, n1 = strtold("0.57735026918962576451", nullptr);
#pragma omp parallel for schedule(dynamic, 4)
    for (int m = 0; m < M; ++m) {
        buildEdge(m, par[m], N, P.S, M);
        pgf::Acc<Q> a{P.S.data(), M, m, N};
        pgf::edgeScan<Q>(a, g, dc, -n1, n1, [&](int k, Q t) { P.ref[(size_t)k * M + m] = t; });
    }
    return pgf::rowsTotal(N);
}
// state rounded ONCE from binary128: double, and float hi/lo (nearest float-float)
void pool_export(double *d, float *fh, float *fl) {
    const size_t n = P.S.size();
    for (size_t i = 0; i < n; ++i) {
        const Q q = P.S[i];
        d[i] = (double)q; fh[i] = (float)q; fl[i] = (float)(q - (Q)fh[i]);
    }
}
void pool_ref(double *hi, double *lo) {
    for (size_t i = 0; i < P.ref.size(); ++i) { hi[i] = (double)P.ref[i]; lo[i] = (double)(P.ref[i] - (Q)hi[i]); }
}
void pool_meta(double *depth, double *step, double *gradEff, double *dTheta, int *cat) {
    for (int m = 0; m < P.M; ++m) { depth[m] = P.depth[m]; step[m] = P.step[m]; gradEff[m] = P.gradEff[m]; dTheta[m] = P.dTheta[m]; cat[m] = P.cat[m]; }
}
void const_parts(const char *name, double *d, float *fh, float *fl) {
    Q q;
    std::string n(name);
    if (n == "g") q = strtold("9.80665", nullptr);
    else if (n == "dc") q = 4000;
    else if (n == "node") q = strtold("0.57735026918962576451", nullptr);
    else { fprintf(stderr, "bad const %s\n", name); exit(1); }
    *d = (double)q; *fh = (float)q; *fl = (float)(q - (Q)*fh);
}
int eos_ncoef() { return teos::Teos10Full<Q>::kCountAll; }
void eos_parts(double *d, float *fh, float *fl) {
    teos::Teos10Full<Q> e;
    e.load([&](int k, const char *s) { Q q = qv(s); d[k] = (double)q; fh[k] = (float)q; fl[k] = (float)(q - (Q)fh[k]); return q; });
}
// Independent check: quad EOS derivatives vs 4th-order central differences (quad), max rel diff
double eos_deriv_check() {
    const auto &e = eosQ();
    double worst = 0;
    for (int i = 0; i < 50; ++i) {
        Q ct = 2 + 0.7L * i * 0.5L, sa = 33 + 0.05L * i, p = 1e6L * (i + 1) * 1.3L;
        Q sv, a, b, c;
        e.specVolAndDerivs(ct, sa, p, sv, a, b, c);
        auto fd = [&](auto f, Q x, Q h) { return (-f(x + 2 * h) + 8 * f(x + h) - 8 * f(x - h) + f(x - 2 * h)) / (12 * h); };
        Q a2 = fd([&](Q x) { return e.specVol(x, sa, p); }, ct, 1e-3L);
        Q b2 = fd([&](Q x) { return e.specVol(ct, x, p); }, sa, 1e-3L);
        Q c2 = fd([&](Q x) { return e.specVol(ct, sa, x); }, p, 10.0L);
        worst = std::max({worst, (double)fabsl((a - a2) / a), (double)fabsl((b - b2) / b), (double)fabsl((c - c2) / c)});
    }
    return worst;
}
}
