// Per-edge finite-volume PGF column scan (Omega PGrad.cpp computeColumnScan + PGrad.h
// PressureGradFiniteVolume::operator()), templated on ONE scalar type T used for storage
// and arithmetic. The same function body is instantiated on the GPU (T = float, double,
// xp::FloatFloat, xp::FloatFloatFast) and on the host (T = binary128 long double) for the
// reference, so the operation order is identical by construction.
//
// Differences from Omega's two-pass team kernel (arithmetic per quantity is identical):
//  * one thread does one edge; the layers are visited bottom to top in ONE loop that forms
//    each layer's increment/moment and the tendency, instead of a pass-one array +
//    barrier + parallelScanInner. The Incr/Moment values and the Accum sum order
//    (bottom -> top) are the same as Omega's; the anchor does not depend on Incr.
//  * multiplications by the exact constants 0.5 (hlf()) and by the 2-point Gauss weight 1.0
//    are exact scalings / no-ops in every type.
//  * no mask, no tidal / SAL potentials (zero in Omega's test state), uniform dc.
// The includer must have defined, BEFORE including this file: PGF_HD, and for T:
//   T hlf(T), T teos::cst<T>(double).
#pragma once
namespace pgf {

// Row layout of one edge's stored state; row r of edge e is at p[r*E + e] (edge-fastest).
// fields (each 2 columns): PI(N+1) Z(N+1) PM Tm Sm SV DCt DSa DP SlCt SlSa (N each)
PGF_HD int rowsTotal(int N) { return 4 * (N + 1) + 18 * N; }
PGF_HD int rowsTouched(int N) { return 2 * (N + 1) + 2 + 18 * N; }  // Z: only 2 rows read

template <class T> struct Acc {
    const T *p; long E; long e; int N;
    PGF_HD T row(int r) const { return p[(long)r * E + e]; }
    PGF_HD int oPI() const { return 0; }
    PGF_HD int oZ() const { return 2 * (N + 1); }
    PGF_HD int oPM() const { return 4 * (N + 1); }
    PGF_HD int oF(int f) const { return 4 * (N + 1) + 2 * N * f; }  // f=0 PM,1 Tm,2 Sm,3 SV,4 DCt,5 DSa,6 DP,7 SlCt,8 SlSa
    PGF_HD T PI(int c, int k) const { return row(c * (N + 1) + k); }
    PGF_HD T Z(int c, int k) const { return row(oZ() + c * (N + 1) + k); }
    PGF_HD T F(int f, int c, int k) const { return row(oF(f) + c * N + k); }
    PGF_HD T PM(int c, int k) const { return F(0, c, k); }
    PGF_HD T Tm(int c, int k) const { return F(1, c, k); }
    PGF_HD T Sm(int c, int k) const { return F(2, c, k); }
};
enum { fPM = 0, fTm, fSm, fSV, fDCt, fDSa, fDP, fSlCt, fSlSa };

template <class T> struct EdgeEos { T sv0, dct, dsa, dp, ct, sa, p; };

template <class T, class A> PGF_HD EdgeEos<T> buildEdgeEos(const A &a, int k0, int k1) {
    EdgeEos<T> e;
    e.sv0 = hlf(a.F(fSV, 0, k0) + a.F(fSV, 1, k1));
    e.dct = hlf(a.F(fDCt, 0, k0) + a.F(fDCt, 1, k1));
    e.dsa = hlf(a.F(fDSa, 0, k0) + a.F(fDSa, 1, k1));
    e.dp = hlf(a.F(fDP, 0, k0) + a.F(fDP, 1, k1));
    e.ct = hlf(a.F(fTm, 0, k0) + a.F(fTm, 1, k1));  // see note: Tm is field 1
    e.sa = hlf(a.F(fSm, 0, k0) + a.F(fSm, 1, k1));
    e.p = hlf(a.F(fPM, 0, k0) + a.F(fPM, 1, k1));
    return e;
}
template <class T> PGF_HD T edgeSpecVol(const EdgeEos<T> &e, T ct, T sa, T p) {
    return e.sv0 + e.dct * (ct - e.ct) + e.dsa * (sa - e.sa) + e.dp * (p - e.p);
}
template <class T> PGF_HD T matchedDiff(const EdgeEos<T> &e, T t0, T s0, T t1, T s1) {
    return e.dct * (t1 - t0) + e.dsa * (s1 - s0);
}
template <class T, class A> PGF_HD int findLayer(const A &a, int c, T press, int hint) {
    int k = hint, kmin = 0, kmax = a.N - 1;
    if (k < kmin) k = kmin;
    if (k > kmax) k = kmax;
    while (k > kmin && press < a.PI(c, k)) --k;
    while (k < kmax && press > a.PI(c, k + 1)) ++k;
    return k;
}
template <class T, class A> PGF_HD void recon(const A &a, int c, int k, T press, T &tt, T &ss) {
    const T pm = a.PM(c, k);
    tt = a.Tm(c, k) + a.F(fSlCt, c, k) * (press - pm);
    ss = a.Sm(c, k) + a.F(fSlSa, c, k) * (press - pm);
}

// emit(k, tend) is called once per layer, k = N-1 ... 0.
template <class T, class A, class F>
PGF_HD void edgeScan(const A &a, T g, T dc, T nd0, T nd1, F &&emit) {
    const int N = a.N, KBot = N - 1;
    const T zero = teos::cst<T>(0.0), one = teos::cst<T>(1.0);
    const T InvG = one / g;
    const T InvDc = one / dc;
    const T nd[2] = {nd0, nd1};

    // ---- anchor at the sea floor (PGrad.cpp ~430-545) ----
    const T FP0 = a.PI(0, KBot + 1), FP1 = a.PI(1, KBot + 1);
    const bool Shallow0 = FP0 <= FP1;
    const int IDeep = Shallow0 ? 1 : 0;
    const int KDeep = findLayer<T>(a, IDeep, Shallow0 ? FP0 : FP1, KBot);
    const int KA0 = Shallow0 ? KBot : KDeep, KA1 = Shallow0 ? KDeep : KBot;
    const T AnchorPress = hlf(a.PI(0, KA0 + 1) + a.PI(1, KA1 + 1));
    const EdgeEos<T> AE = buildEdgeEos<T>(a, KA0, KA1);
    T Anchor = a.Z(1, KA1 + 1) - a.Z(0, KA0 + 1);
    for (int side = 0; side < 2; ++side) {
        const int c = side, KA = (side == 0) ? KA0 : KA1;
        const T ColPress = a.PI(c, KA + 1);
        const T Mid = hlf(AnchorPress + ColPress);
        const T Half = hlf(ColPress - AnchorPress);
        T Integral = zero;
        for (int q = 0; q < 2; ++q) {
            const T Press = Mid + Half * nd[q];
            const T Weight = Half;  // * 1.0
            const int KF = findLayer<T>(a, c, Press, KA);
            T Temp, Salt;
            recon<T>(a, c, KF, Press, Temp, Salt);
            Integral += Weight * edgeSpecVol<T>(AE, Temp, Salt, Press);
        }
        if (side == 0) Anchor += (-one) * InvG * Integral;
        else Anchor += one * InvG * Integral;
    }
    if (KDeep != KBot) {
        const EdgeEos<T> FE = buildEdgeEos<T>(a, KBot, KBot);
        const T FloorPress = hlf(FP0 + FP1);
        const T Mid = hlf(AnchorPress + FloorPress);
        const T Half = hlf(FloorPress - AnchorPress);
        T Integral = zero;
        for (int q = 0; q < 2; ++q) {
            const T Press = Mid + Half * nd[q];
            const T Weight = Half;
            const int KF0 = findLayer<T>(a, 0, Press, KBot), KF1 = findLayer<T>(a, 1, Press, KBot);
            T T0, S0, T1, S1;
            recon<T>(a, 0, KF0, Press, T0, S0);
            recon<T>(a, 1, KF1, Press, T1, S1);
            Integral += Weight * matchedDiff<T>(FE, T0, S0, T1, S1);
        }
        Anchor -= InvG * Integral;
    }

    // ---- layers bottom -> top: pass-one integrals, tendency, recurrence ----
    const T negGInvDc = (-g) * InvDc;
    T DZ = Anchor;  // DeltaZFixedP at the layer's bottom interface
    T Accum = zero;
    for (int k = KBot; k >= 0; --k) {
        const EdgeEos<T> E = buildEdgeEos<T>(a, k, k);
        const T Top = hlf(a.PI(0, k) + a.PI(1, k));
        const T Bot = hlf(a.PI(0, k + 1) + a.PI(1, k + 1));
        const T Mid = hlf(Top + Bot);
        const T Half = hlf(Bot - Top);
        T Incr = zero, Mom = zero;
        for (int q = 0; q < 2; ++q) {
            const T Press = Mid + Half * nd[q];
            const T Weight = Half;
            const int KF0 = findLayer<T>(a, 0, Press, k), KF1 = findLayer<T>(a, 1, Press, k);
            T T0, S0, T1, S1;
            recon<T>(a, 0, KF0, Press, T0, S0);
            recon<T>(a, 1, KF1, Press, T1, S1);
            const T d = matchedDiff<T>(E, T0, S0, T1, S1);
            Incr += Weight * d;
            Mom += Weight * (Press - Top) * d;
        }
        const T DIncr = InvG * Incr, DMom = InvG * Mom;
        const T DeltaPress = hlf((a.PI(0, k + 1) - a.PI(0, k)) + (a.PI(1, k + 1) - a.PI(1, k)));
        T LayerMean = DZ;
        if (DeltaPress > zero) LayerMean += DMom / DeltaPress;
        emit(k, negGInvDc * LayerMean);
        Accum += DIncr;
        DZ = Anchor + Accum;
    }
}
} // namespace pgf
