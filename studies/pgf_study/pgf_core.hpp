// Minimal two-column model of Omega's finite-volume PGF column scan
// (components/omega/src/ocn/PGrad.cpp computeColumnScan, PGradFiniteVolume.h,
// PGradRecon.h, PGrad.h PressureGradFiniteVolume::operator()), templated on the
// arithmetic type S.  Operation order copied from the Omega sources.
// Also: PressureGradCentered, VertCoord::computePressure / computeGeomZHeight,
// and the PGradTest.cpp state builders (setupProfileState / setupSlopingFloorState).
#pragma once
#include "../eos_study/teos10_poly.hpp"
#include <array>
#include <cmath>
#include <cstdio>

namespace pgf {
using teos::quad;
using teos::fromQuad;
using teos::fromDouble;
using teos::toQuad;

constexpr int MAXN = 66;

// ---- type utilities --------------------------------------------------------
template <class To, class From> inline To cvt(From x) { return fromQuad<To>(toQuad(x)); }
template <class S> inline S K(double d) { return fromDouble<S>(d); }  // exact small consts
template <class S> inline S Kq(const char *s) { return fromQuad<S>(strtoflt128(s, nullptr)); }
template <class S> inline S xsin(S x);
template <> inline float xsin<float>(float x) { return sinf(x); }
template <> inline double xsin<double>(double x) { return std::sin(x); }
template <> inline quad xsin<quad>(quad x) { return sinq(x); }
template <class S> inline S xabs(S x) { return x < K<S>(0.0) ? -x : x; }

// ---- parameters (model constants, held in S) ------------------------------
template <class S> struct Params {
    S g, rho0;                 // Gravity, RhoSw
    S T0, T1, S0, S1;          // linear-in-pressure profile T = T0 + T1 p, S = S0 + S1 p
    S dThetaCol1;              // added to column 1's T0 (0 => resting state)
    S pressBot;                // column 0 bottom pressure (Pa)
    S dP;                      // column 1 extra bottom pressure (floor offset)
    S bulge;                   // column 1 interface bulge (Pa), gate state
    S flatDepth;               // BottomGeomDepth for the gate state (4000 m)
    S dc;                      // distance between cells
    int N = 32;
    bool flatFloor = false;    // gate (setupProfileState) vs sloping-floor builder
    bool gateThickness = false;// use setupProfileState's (PBot-PTop) thickness formula
    S dep1Adj{};               // added to column 1's BottomGeomDepth (consistent-floor states)
    bool consistent = false;   // choose dep1Adj so the exact (quad) anchor residual is zero
};
template <class To, class From> Params<To> cvtParams(const Params<From> &p) {
    Params<To> q;
    q.g = cvt<To>(p.g); q.rho0 = cvt<To>(p.rho0);
    q.T0 = cvt<To>(p.T0); q.T1 = cvt<To>(p.T1); q.S0 = cvt<To>(p.S0); q.S1 = cvt<To>(p.S1);
    q.dThetaCol1 = cvt<To>(p.dThetaCol1); q.pressBot = cvt<To>(p.pressBot);
    q.dP = cvt<To>(p.dP); q.bulge = cvt<To>(p.bulge); q.flatDepth = cvt<To>(p.flatDepth);
    q.dc = cvt<To>(p.dc); q.dep1Adj = cvt<To>(p.dep1Adj); q.consistent = p.consistent; q.N = p.N; q.flatFloor = p.flatFloor; q.gateThickness = p.gateThickness;
    return q;
}
// Model constants as Omega would hold them in Real=S (from double literals).
template <class S> Params<S> makeParams(int N, double depthM, double dP, double bulge,
                                        double dTheta, bool flat, bool gateThick) {
    Params<S> p;
    p.g = fromDouble<S>(9.80665);          // pcd::standard_acceleration_of_gravity
    p.rho0 = fromDouble<S>(1026.0);        // pcd::seawater_density_reference
    p.T0 = fromDouble<S>(12.0); p.T1 = fromDouble<S>(-2.0e-7);
    p.S0 = fromDouble<S>(34.0); p.S1 = fromDouble<S>(2.5e-8);
    p.dThetaCol1 = fromDouble<S>(dTheta);
    p.pressBot = fromDouble<S>(depthM * 1.0e4);
    p.dP = fromDouble<S>(dP);
    p.bulge = fromDouble<S>(bulge);
    p.flatDepth = fromDouble<S>(4000.0);
    p.dc = fromDouble<S>(4000.0);
    p.dep1Adj = fromDouble<S>(0.0);
    p.N = N; p.flatFloor = flat; p.gateThickness = gateThick;
    return p;
}

// ---- state: all fields the PGF reads (and the recon slopes it derives) ------
template <class S> struct St {
    int N = 0;
    S PI[2][MAXN], Z[2][MAXN], PM[2][MAXN], Tm[2][MAXN], Sm[2][MAXN];
    S SV[2][MAXN], DCt[2][MAXN], DSa[2][MAXN], DP[2][MAXN], SlCt[2][MAXN], SlSa[2][MAXN];
};
template <class To, class From> St<To> cvtSt(const St<From> &a) {
    St<To> b; b.N = a.N;
    for (int c = 0; c < 2; ++c)
        for (int k = 0; k < MAXN; ++k) {
#define CP(f) b.f[c][k] = cvt<To>(a.f[c][k]);
            CP(PI) CP(Z) CP(PM) CP(Tm) CP(Sm) CP(SV) CP(DCt) CP(DSa) CP(DP) CP(SlCt) CP(SlSa)
#undef CP
        }
    return b;
}
enum Group { G_Z = 1, G_P = 2, G_TSE = 4, G_ALL = 7 };
// take the groups in `mask` from `src` (converted to quad), the rest from `base`
inline St<quad> mix(const St<quad> &base, const St<quad> &src, int mask) {
    St<quad> r = base;
    for (int c = 0; c < 2; ++c)
        for (int k = 0; k < MAXN; ++k) {
            if (mask & G_Z) r.Z[c][k] = src.Z[c][k];
            if (mask & G_P) { r.PI[c][k] = src.PI[c][k]; r.PM[c][k] = src.PM[c][k]; }
            if (mask & G_TSE) {
                r.Tm[c][k] = src.Tm[c][k]; r.Sm[c][k] = src.Sm[c][k]; r.SV[c][k] = src.SV[c][k];
                r.DCt[c][k] = src.DCt[c][k]; r.DSa[c][k] = src.DSa[c][k]; r.DP[c][k] = src.DP[c][k];
            }
        }
    return r;
}

// ---- reconstruction (PGradRecon.h) -----------------------------------------
template <class S> void computeSlopes(St<S> &s) {
    for (int c = 0; c < 2; ++c)
        for (int k = 0; k < s.N; ++k) {
            int lo = (k > 0) ? k - 1 : k, hi = (k < s.N - 1) ? k + 1 : k;
            S dpr = s.PM[c][hi] - s.PM[c][lo];
            if (dpr != K<S>(0.0)) {
                s.SlCt[c][k] = (s.Tm[c][hi] - s.Tm[c][lo]) / dpr;
                s.SlSa[c][k] = (s.Sm[c][hi] - s.Sm[c][lo]) / dpr;
            } else { s.SlCt[c][k] = K<S>(0.0); s.SlSa[c][k] = K<S>(0.0); }
        }
}
template <class S> S reconEval(S val, S slope, S pmid, S p) { return val + slope * (p - pmid); }
template <class S> int findLayer(const St<S> &s, int c, S press, int hint) {
    int k = hint, kmin = 0, kmax = s.N - 1;
    if (k < kmin) k = kmin;
    if (k > kmax) k = kmax;
    while (k > kmin && press < s.PI[c][k]) --k;
    while (k < kmax && press > s.PI[c][k + 1]) ++k;
    return k;
}

// ---- shared EOS expansion (PGradFiniteVolume.h) -----------------------------
template <class S> struct EdgeEos { S sv0, dct, dsa, dp, ct, sa, p; };
template <class S> EdgeEos<S> buildEdgeEos(const St<S> &s, int k0, int k1) {
    const S h = K<S>(0.5);
    EdgeEos<S> e;
    e.sv0 = h * (s.SV[0][k0] + s.SV[1][k1]);
    e.dct = h * (s.DCt[0][k0] + s.DCt[1][k1]);
    e.dsa = h * (s.DSa[0][k0] + s.DSa[1][k1]);
    e.dp = h * (s.DP[0][k0] + s.DP[1][k1]);
    e.ct = h * (s.Tm[0][k0] + s.Tm[1][k1]);
    e.sa = h * (s.Sm[0][k0] + s.Sm[1][k1]);
    e.p = h * (s.PM[0][k0] + s.PM[1][k1]);
    return e;
}
template <class S> S edgeSpecVol(const EdgeEos<S> &e, S ct, S sa, S p) {
    return e.sv0 + e.dct * (ct - e.ct) + e.dsa * (sa - e.sa) + e.dp * (p - e.p);
}
template <class S> S matchedDiff(const EdgeEos<S> &e, S t0, S s0, S t1, S s1) {
    return e.dct * (t1 - t0) + e.dsa * (s1 - s0);
}
template <class S> void gauss2(S nodes[2], S w[2]) {
    nodes[0] = Kq<S>("-0.57735026918962576451"); nodes[1] = Kq<S>("0.57735026918962576451");
    w[0] = K<S>(1.0); w[1] = K<S>(1.0);
}

// ---- the sea-floor anchor block (PGrad.cpp ~ lines 430-545) -----------------
template <class S> struct AnchorOut { S value; S raw; int kDeep; };
template <class S> AnchorOut<S> anchorBlock(const St<S> &s, S g) {
    const int N = s.N, KBot = N - 1, NQ = 2;
    const S one = K<S>(1.0), half = K<S>(0.5), zero = K<S>(0.0);
    const S InvG = one / g;
    S nd[2], wt[2]; gauss2<S>(nd, wt);
    const S FP0 = s.PI[0][KBot + 1], FP1 = s.PI[1][KBot + 1];
    const bool Shallow0 = FP0 <= FP1;
    const int IDeep = Shallow0 ? 1 : 0;
    const int KDeep = findLayer<S>(s, IDeep, Shallow0 ? FP0 : FP1, KBot);
    const int KA0 = Shallow0 ? KBot : KDeep, KA1 = Shallow0 ? KDeep : KBot;
    const S AnchorPress = half * (s.PI[0][KA0 + 1] + s.PI[1][KA1 + 1]);
    const EdgeEos<S> AE = buildEdgeEos<S>(s, KA0, KA1);
    S Anchor = s.Z[1][KA1 + 1] - s.Z[0][KA0 + 1];
    const S raw = Anchor;
    for (int side = 0; side < 2; ++side) {
        const int c = side, KA = (side == 0) ? KA0 : KA1;
        const S Sign = (side == 0) ? -one : one;
        const S ColPress = s.PI[c][KA + 1];
        const S Mid = half * (AnchorPress + ColPress);
        const S Half = half * (ColPress - AnchorPress);
        S Integral = zero;
        for (int q = 0; q < NQ; ++q) {
            const S Press = Mid + Half * nd[q];
            const S Weight = Half * wt[q];
            const int KF = findLayer<S>(s, c, Press, KA);
            const S Temp = reconEval<S>(s.Tm[c][KF], s.SlCt[c][KF], s.PM[c][KF], Press);
            const S Salt = reconEval<S>(s.Sm[c][KF], s.SlSa[c][KF], s.PM[c][KF], Press);
            Integral += Weight * edgeSpecVol<S>(AE, Temp, Salt, Press);
        }
        Anchor += Sign * InvG * Integral;
    }
    if (KDeep != KBot) {
        const EdgeEos<S> FE = buildEdgeEos<S>(s, KBot, KBot);
        const S FloorPress = half * (FP0 + FP1);
        const S Mid = half * (AnchorPress + FloorPress);
        const S Half = half * (FloorPress - AnchorPress);
        S Integral = zero;
        for (int q = 0; q < NQ; ++q) {
            const S Press = Mid + Half * nd[q];
            const S Weight = Half * wt[q];
            const int KF0 = findLayer<S>(s, 0, Press, KBot), KF1 = findLayer<S>(s, 1, Press, KBot);
            const S T0 = reconEval<S>(s.Tm[0][KF0], s.SlCt[0][KF0], s.PM[0][KF0], Press);
            const S S0 = reconEval<S>(s.Sm[0][KF0], s.SlSa[0][KF0], s.PM[0][KF0], Press);
            const S T1 = reconEval<S>(s.Tm[1][KF1], s.SlCt[1][KF1], s.PM[1][KF1], Press);
            const S S1 = reconEval<S>(s.Sm[1][KF1], s.SlSa[1][KF1], s.PM[1][KF1], Press);
            Integral += Weight * matchedDiff<S>(FE, T0, S0, T1, S1);
        }
        Anchor -= InvG * Integral;
    }
    return {Anchor, raw, KDeep};
}

// ---- full scan --------------------------------------------------------------
template <class S> struct ScanOut {
    S anchor, anchorRaw; int kDeep;
    S DZ[MAXN], Incr[MAXN], Moment[MAXN], Tend[MAXN];
    S maxAbsTend, maxAbsDZ;
};

// Wider-type anchor: W-arithmetic on the T-stored inputs, rounded back to S.
// If zExact != nullptr the two anchor heights are replaced by that (quad) state's
// heights rounded to W (hypothetical: heights stored wider than S).
template <class S, class W>
ScanOut<S> scan(const St<S> &s, S g, S dc, const St<quad> *zExact = nullptr) {
    const int N = s.N, KBot = N - 1, NQ = 2;
    const S one = K<S>(1.0), half = K<S>(0.5), zero = K<S>(0.0);
    const S InvG = one / g;
    S nd[2], wt[2]; gauss2<S>(nd, wt);
    ScanOut<S> o;
    for (int k = 0; k < MAXN; ++k) { o.DZ[k] = o.Incr[k] = o.Moment[k] = o.Tend[k] = zero; }
    // pass one
    for (int k = 0; k < N; ++k) {
        const EdgeEos<S> E = buildEdgeEos<S>(s, k, k);
        const S Top = half * (s.PI[0][k] + s.PI[1][k]);
        const S Bot = half * (s.PI[0][k + 1] + s.PI[1][k + 1]);
        const S Mid = half * (Top + Bot);
        const S Half = half * (Bot - Top);
        S Incr = zero, Mom = zero;
        for (int q = 0; q < NQ; ++q) {
            const S Press = Mid + Half * nd[q];
            const S Weight = Half * wt[q];
            const int KF0 = findLayer<S>(s, 0, Press, k), KF1 = findLayer<S>(s, 1, Press, k);
            const S T0 = reconEval<S>(s.Tm[0][KF0], s.SlCt[0][KF0], s.PM[0][KF0], Press);
            const S S0 = reconEval<S>(s.Sm[0][KF0], s.SlSa[0][KF0], s.PM[0][KF0], Press);
            const S T1 = reconEval<S>(s.Tm[1][KF1], s.SlCt[1][KF1], s.PM[1][KF1], Press);
            const S S1 = reconEval<S>(s.Sm[1][KF1], s.SlSa[1][KF1], s.PM[1][KF1], Press);
            const S d = matchedDiff<S>(E, T0, S0, T1, S1);
            Incr += Weight * d;
            Mom += Weight * (Press - Top) * d;
        }
        o.Incr[k] = InvG * Incr;
        o.Moment[k] = InvG * Mom;
    }
    // pass two: anchor
    if constexpr (std::is_same<S, W>::value) {
        auto a = anchorBlock<S>(s, g);
        o.anchor = a.value; o.anchorRaw = a.raw; o.kDeep = a.kDeep;
    } else {
        St<W> sw = cvtSt<W>(s);
        if (zExact) {
            // anchor interfaces: same index logic as anchorBlock; override both Z rows
            for (int c = 0; c < 2; ++c)
                for (int k = 0; k <= N; ++k) sw.Z[c][k] = cvt<W>(zExact->Z[c][k]);
        }
        auto a = anchorBlock<W>(sw, cvt<W>(g));
        o.anchor = cvt<S>(a.value); o.anchorRaw = cvt<S>(a.raw); o.kDeep = a.kDeep;
    }
    o.DZ[KBot + 1] = o.anchor;
    S Accum = zero;
    for (int kk = 0; kk < N; ++kk) {
        const int KLyr = KBot - kk;
        Accum += o.Incr[KLyr];
        o.DZ[KLyr] = o.anchor + Accum;
    }
    // tendency (PressureGradFiniteVolume::operator())
    const S InvDc = one / dc;
    o.maxAbsTend = zero; o.maxAbsDZ = zero;
    for (int k = 0; k < N; ++k) {
        const S DeltaPress = half * ((s.PI[0][k + 1] - s.PI[0][k]) + (s.PI[1][k + 1] - s.PI[1][k]));
        S LayerMean = o.DZ[k + 1];
        if (DeltaPress > zero) LayerMean += o.Moment[k] / DeltaPress;
        o.Tend[k] = -g * InvDc * LayerMean - zero;
        if (xabs(o.Tend[k]) > o.maxAbsTend) o.maxAbsTend = xabs(o.Tend[k]);
    }
    for (int k = 0; k <= N; ++k) if (xabs(o.DZ[k]) > o.maxAbsDZ) o.maxAbsDZ = xabs(o.DZ[k]);
    return o;
}

// PressureGradCentered (PGrad.h)
template <class S> void centered(const St<S> &s, S g, S dc, S out[MAXN]) {
    const S InvDc = K<S>(1.0) / dc, half = K<S>(0.5);
    for (int k = 0; k < s.N; ++k) {
        S m0k = s.PI[0][k] * s.SV[0][k] + g * s.Z[0][k];
        S m1k = s.PI[1][k] * s.SV[1][k] + g * s.Z[1][k];
        S gk = (m1k - m0k) * InvDc;
        S m0b = s.PI[0][k + 1] * s.SV[0][k] + g * s.Z[0][k + 1];
        S m1b = s.PI[1][k + 1] * s.SV[1][k] + g * s.Z[1][k + 1];
        S gb = (m1b - m0b) * InvDc;
        S gm = half * (gk + gb);
        S pga = half * (s.PM[1][k] + s.PM[0][k]) * (s.SV[1][k] - s.SV[0][k]) * InvDc;
        out[k] = -gm + pga - K<S>(0.0);
    }
}

// ---- EOS evaluation helpers -------------------------------------------------
inline const teos::Teos10<quad> &eosQ() {
    static teos::Teos10<quad> e(teos::CoefMode::Decimal);
    return e;
}
template <class S> const teos::Teos10<S> &eosS() {
    static teos::Teos10<S> e(teos::CoefMode::Decimal);
    return e;
}
// derivatives of the (quad, exact) polynomial by 4th-order central differences in quad
inline void eosDerivsQ(quad ct, quad sa, quad p, quad &dct, quad &dsa, quad &dp) {
    const auto &e = eosQ();
    auto fd = [&](auto f, quad x, quad h) {
        return (-f(x + 2 * h) + 8 * f(x + h) - 8 * f(x - h) + f(x - 2 * h)) / (12 * h);
    };
    dct = fd([&](quad x) { return e.specVol(x, sa, p); }, ct, quad(1e-3));
    dsa = fd([&](quad x) { return e.specVol(ct, x, p); }, sa, quad(1e-3));
    dp = fd([&](quad x) { return e.specVol(ct, sa, x); }, p, quad(1e1));
}

// ---- state builders (VertCoord + PGradTest.cpp setups), arithmetic in S -----
// If S is not quad, the EOS specific volume is evaluated by Teos10<S> (as Omega
// would), and the three derivatives are the exact-polynomial derivatives at the
// S-held inputs, rounded once to S (see README: assumption).
template <class S> St<S> buildState(const Params<S> &p) {
    St<S> s; s.N = p.N;
    const int N = p.N;
    const S zero = K<S>(0.0), half = K<S>(0.5);
    const S Pi = Kq<S>("3.14159265358979323846");
    S H[2][MAXN];            // pseudo thickness
    S Dep[2];                // BottomGeomDepth
    for (int c = 0; c < 2; ++c) {
        const S ColPress = p.pressBot + ((c == 1) ? p.dP : zero);
        const S DeltaP = ColPress / K<S>(N);
        for (int k = 0; k < N; ++k) {
            if (p.gateThickness) {
                const S Shape = (c == 1) ? K<S>(1.0) : zero;
                const S PTop = K<S>(k) * DeltaP + Shape * p.bulge * xsin<S>(Pi * K<S>(k) / K<S>(N));
                const S PBot = K<S>(k + 1) * DeltaP + Shape * p.bulge * xsin<S>(Pi * K<S>(k + 1) / K<S>(N));
                H[c][k] = (PBot - PTop) / (p.g * p.rho0);
            } else {
                H[c][k] = ColPress / K<S>(N) / (p.g * p.rho0);
            }
        }
        // computePressure
        s.PI[c][0] = zero;
        S Accum = zero;
        for (int k = 0; k < N; ++k) {
            S Incr = p.g * p.rho0 * H[c][k];
            Accum += Incr;
            s.PI[c][k + 1] = zero + Accum;
            s.PM[c][k] = zero + Accum - half * Incr;
        }
        // layer means: exact averages of the linear profile over own interfaces
        for (int k = 0; k < N; ++k) {
            const S PMid = half * (s.PI[c][k] + s.PI[c][k + 1]);
            const S T0 = p.T0 + ((c == 1) ? p.dThetaCol1 : zero);
            s.Tm[c][k] = T0 + p.T1 * PMid;
            s.Sm[c][k] = p.S0 + p.S1 * PMid;
        }
        // EOS
        for (int k = 0; k < N; ++k) {
            if constexpr (std::is_same<S, quad>::value) {
                s.SV[c][k] = eosQ().specVol(s.Tm[c][k], s.Sm[c][k], s.PM[c][k]);
                eosDerivsQ(s.Tm[c][k], s.Sm[c][k], s.PM[c][k], s.DCt[c][k], s.DSa[c][k], s.DP[c][k]);
            } else {
                s.SV[c][k] = eosS<S>().specVol(s.Tm[c][k], s.Sm[c][k], s.PM[c][k]);
                quad a, b, d;
                eosDerivsQ(toQuad(s.Tm[c][k]), toQuad(s.Sm[c][k]), toQuad(s.PM[c][k]), a, b, d);
                s.DCt[c][k] = fromQuad<S>(a); s.DSa[c][k] = fromQuad<S>(b); s.DP[c][k] = fromQuad<S>(d);
            }
        }
        // bathymetry
        if (p.flatFloor) Dep[c] = p.flatDepth;
        else {
            S D = zero;
            for (int k = N - 1; k >= 0; --k) D += p.rho0 * s.SV[c][k] * H[c][k];
            Dep[c] = D + ((c == 1) ? p.dep1Adj : zero);
        }
        // computeGeomZHeight
        s.Z[c][N] = -Dep[c];
        S Acc = zero;
        for (int kk = 0; kk < N; ++kk) {
            const int KL = N - 1 - kk;
            S DZ = p.rho0 * s.SV[c][KL] * H[c][KL];
            Acc += DZ;
            s.Z[c][KL] = -Dep[c] + Acc;
        }
    }
    computeSlopes<S>(s);
    return s;
}
} // namespace pgf
