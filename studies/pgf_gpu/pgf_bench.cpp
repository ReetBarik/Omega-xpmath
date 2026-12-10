// GPU benchmark + accuracy of Omega's finite-volume PGF column scan, one thread per edge,
// one scalar type T for storage AND arithmetic (double, float, xp::FloatFloat, xp::FloatFloatFast),
// plus a hybrid (double storage + double scan, EOS evaluated in float-float).
#include <Kokkos_Core.hpp>
#include <Kokkos_xpmath/Kokkos_xpmath.hpp>
#include <xp/ff_fast.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern "C" {
int pool_build(int, int, unsigned);
void pool_export(double *, float *, float *);
void pool_ref(double *, double *);
void pool_meta(double *, double *, double *, double *, int *);
void const_parts(const char *, double *, float *, float *);
int eos_ncoef();
void eos_parts(double *, float *, float *);
double eos_deriv_check();
}

using FF = xp::FloatFloat;
using FFF = xp::FloatFloatFast;

#define PGF_HD KOKKOS_INLINE_FUNCTION
#define TEOS_HD KOKKOS_INLINE_FUNCTION
namespace teos {
template <class T> KOKKOS_INLINE_FUNCTION T xsqrt(T x);
template <> KOKKOS_INLINE_FUNCTION double xsqrt<double>(double x) { return ::sqrt(x); }
template <> KOKKOS_INLINE_FUNCTION float xsqrt<float>(float x) { return ::sqrtf(x); }
template <> KOKKOS_INLINE_FUNCTION FF xsqrt<FF>(FF x) { return xp::sqrt(x); }
template <> KOKKOS_INLINE_FUNCTION FFF xsqrt<FFF>(FFF x) { return xp::sqrt(x); }
template <class T> KOKKOS_INLINE_FUNCTION T cst(double d);
template <> KOKKOS_INLINE_FUNCTION double cst<double>(double d) { return d; }
template <> KOKKOS_INLINE_FUNCTION float cst<float>(double d) { return (float)d; }
template <> KOKKOS_INLINE_FUNCTION FF cst<FF>(double d) { return FF(d); }
template <> KOKKOS_INLINE_FUNCTION FFF cst<FFF>(double d) { return FFF(d); }
}
// exact scaling by 0.5
KOKKOS_INLINE_FUNCTION double hlf(double x) { return 0.5 * x; }
KOKKOS_INLINE_FUNCTION float hlf(float x) { return 0.5f * x; }
KOKKOS_INLINE_FUNCTION FF hlf(FF x) { return FF(x.hi * 0.5f, x.lo * 0.5f); }
KOKKOS_INLINE_FUNCTION FFF hlf(FFF x) { return FFF(x.hi * 0.5f, x.lo * 0.5f); }
KOKKOS_INLINE_FUNCTION double tod(double x) { return x; }
KOKKOS_INLINE_FUNCTION double tod(float x) { return (double)x; }
KOKKOS_INLINE_FUNCTION double tod(FF x) { return (double)x.hi + (double)x.lo; }
KOKKOS_INLINE_FUNCTION double tod(FFF x) { return (double)x.hi + (double)x.lo; }

#include "teos_full.hpp"
#include "pgf_scan.hpp"

template <class T> T fromParts(double d, float fh, float fl);
template <> double fromParts<double>(double d, float, float) { return d; }
template <> float fromParts<float>(double, float fh, float) { return fh; }
template <> FF fromParts<FF>(double, float fh, float fl) { return FF(fh, fl); }
template <> FFF fromParts<FFF>(double, float fh, float fl) { return FFF(fh, fl); }
template <class T> const char *tname();
template <> const char *tname<double>() { return "double"; }
template <> const char *tname<float>() { return "float"; }
template <> const char *tname<FF>() { return "ff"; }
template <> const char *tname<FFF>() { return "ff_fast"; }

template <class T> using DView = Kokkos::View<T *>;
template <class T> DView<T> alloc(const char *l, size_t n) { return DView<T>(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(l)), n); }

// ------------------------------------------------------------------ kernels
template <class T> struct ScanF {
    const T *__restrict__ S; double *__restrict__ out; long E; int N; T g, dc, n0, n1;
    KOKKOS_INLINE_FUNCTION void operator()(const long e) const {
        pgf::Acc<T> a{S, E, e, N};
        double *o = out;
        const long EE = E;
        pgf::edgeScan<T>(a, g, dc, n0, n1, [&](int k, T t) { o[(long)k * EE + e] = tod(t); });
    }
};
// same loads as the scan's unique footprint, no arithmetic beyond 8 independent partial sums
// (memory-level parallelism like a real streaming kernel): memory-time probe
template <class T> struct ProbeF {
    const T *__restrict__ S; double *__restrict__ out; long E; int N;
    KOKKOS_INLINE_FUNCTION void operator()(const long e) const {
        pgf::Acc<T> a{S, E, e, N};
        double s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        const int R = pgf::rowsTotal(N);
        int r = 0;
        for (; r + 8 <= 2 * (N + 1); r += 8) {
#pragma unroll
            for (int j = 0; j < 8; ++j) s[j] += tod(a.row(r + j));
        }
        for (; r < 2 * (N + 1); ++r) s[0] += tod(a.row(r));
        s[1] += tod(a.row(a.oZ() + N)) + tod(a.row(a.oZ() + (N + 1) + N));
        for (r = a.oPM(); r + 8 <= R; r += 8) {
#pragma unroll
            for (int j = 0; j < 8; ++j) s[j] += tod(a.row(r + j));
        }
        for (; r < R; ++r) s[0] += tod(a.row(r));
        out[e] = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
    }
};
// the scan reading a compact (cache-resident) pool: thread e uses state e % M. Same arithmetic,
// same loads per thread, but the working set is M edges (a few MB) -> isolates compute from DRAM.
template <class T> struct ScanL2F {
    const T *__restrict__ P; double *__restrict__ out; long E, M; int N; T g, dc, n0, n1;
    KOKKOS_INLINE_FUNCTION void operator()(const long e) const {
        pgf::Acc<T> a{P, M, e % M, N};
        double *o = out;
        const long EE = E;
        pgf::edgeScan<T>(a, g, dc, n0, n1, [&](int k, T t) { o[(long)k * EE + e] = tod(t); });
    }
};
template <class T> struct TileF {
    const T *__restrict__ P; T *__restrict__ S; long E, M;
    KOKKOS_INLINE_FUNCTION void operator()(const long i) const { const long r = i / E, e = i % E; S[i] = P[r * M + e % M]; }
};
template <class TE> struct EosF {  // EOS (SV + 3 derivatives) in TE, double storage in/out
    teos::Teos10Full<TE> eos; double *__restrict__ S; long E; int N;
    KOKKOS_INLINE_FUNCTION void operator()(const long i) const {
        const long e = i % E; const int ck = (int)(i / E), c = ck / N, k = ck % N;
        pgf::Acc<double> a{S, E, e, N};
        const long base = (long)e;
        auto rw = [&](int f) { return ((long)(a.oF(f) + c * N + k)) * E + base; };
        const TE Ct = TE(S[rw(pgf::fTm)]), Sa = TE(S[rw(pgf::fSm)]), P = TE(S[rw(pgf::fPM)]);
        TE sv, dct, dsa, dp;
        eos.specVolAndDerivs(Ct, Sa, P, sv, dct, dsa, dp);
        S[rw(pgf::fSV)] = tod(sv); S[rw(pgf::fDCt)] = tod(dct); S[rw(pgf::fDSa)] = tod(dsa); S[rw(pgf::fDP)] = tod(dp);
    }
};
template <class F> struct FmaF {
    F *out; int iters;
    KOKKOS_INLINE_FUNCTION void operator()(const long i) const {
        F a0 = (F)(i % 7) * (F)1e-3 + (F)1, a1 = a0 + (F)1e-3, a2 = a0 + (F)2e-3, a3 = a0 + (F)3e-3, a4 = a0 + (F)4e-3, a5 = a0 + (F)5e-3, a6 = a0 + (F)6e-3, a7 = a0 + (F)7e-3;
        const F c = (F)1.0000001, d = (F)1e-7;
        for (int j = 0; j < iters; ++j) {
            a0 = a0 * c + d; a1 = a1 * c + d; a2 = a2 * c + d; a3 = a3 * c + d;
            a4 = a4 * c + d; a5 = a5 * c + d; a6 = a6 * c + d; a7 = a7 * c + d;
        }
        out[i] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
    }
};
struct SumF { const double *x; KOKKOS_INLINE_FUNCTION void operator()(const long i, double &s) const { s += x[i]; } };

// ------------------------------------------------------------------ host helpers
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); size_t n = v.size(); return 0.5 * (v[(n - 1) / 2] + v[n / 2]); }
struct Timing { double med, mn; };
template <class L> Timing timeit(L launch, int reps, int warm = 3) {
    for (int i = 0; i < warm; ++i) launch();
    Kokkos::fence();
    std::vector<double> t(reps);
    for (int r = 0; r < reps; ++r) {
        Kokkos::fence();
        Kokkos::Timer tm;
        launch();
        Kokkos::fence();
        t[r] = tm.seconds();
    }
    return {median(t), *std::min_element(t.begin(), t.end())};
}

struct Pool {
    int N = 0, M = 0, R = 0;
    std::vector<double> d; std::vector<float> fh, fl;
    std::vector<double> rhi, rlo, depth, step, grad, dth; std::vector<int> cat;
};
template <class T> DView<T> uploadPool(const Pool &p) {
    const size_t n = (size_t)p.R * p.M;
    DView<T> dv = alloc<T>("pool", n);
    auto h = Kokkos::create_mirror_view(dv);
    for (size_t i = 0; i < n; ++i) h(i) = fromParts<T>(p.d[i], p.fh[i], p.fl[i]);
    Kokkos::deep_copy(dv, h);
    return dv;
}
static FILE *accf = nullptr;
static void accReport(const char *var, const Pool &p, const std::vector<double> &out) {
    for (int m = 0; m < p.M; ++m) {
        double err = 0, rmax = 0;
        for (int k = 0; k < p.N; ++k) {
            const size_t i = (size_t)k * p.M + m;
            const double e = std::fabs((out[i] - p.rhi[i]) - p.rlo[i]);
            err = std::max(err, std::isfinite(e) ? e : 1e30);
            rmax = std::max(rmax, std::fabs(p.rhi[i]));
        }
        if (accf) fprintf(accf, "ACC %s %d %d %.6g %.6g %d %.3g %.6e %.6e\n", var, p.N, m, p.depth[m], p.grad[m], p.cat[m], p.dth[m], rmax, err);
    }
}
template <class T> void getConsts(T &g, T &dc, T &n0, T &n1) {
    double d; float fh, fl;
    const_parts("g", &d, &fh, &fl); g = fromParts<T>(d, fh, fl);
    const_parts("dc", &d, &fh, &fl); dc = fromParts<T>(d, fh, fl);
    const_parts("node", &d, &fh, &fl); n1 = fromParts<T>(d, fh, fl); n0 = -n1;
}
static double traffic_read(int N, int bytesT) { return (double)pgf::rowsTouched(N) * bytesT; }

static void report(const char *what, const char *var, int N, long E, Timing t, double rdB, double wrB, double chk) {
    printf("RESULT %s variant=%s N=%d E=%ld med_ms=%.5f min_ms=%.5f med_ns_edge=%.4f min_ns_edge=%.4f med_ps_edge_layer=%.3f "
           "read_B_edge=%.0f write_B_edge=%.0f GBps_med=%.1f checksum=%.10e\n",
           what, var, N, E, t.med * 1e3, t.mn * 1e3, t.med * 1e9 / E, t.mn * 1e9 / E, t.med * 1e12 / E / N, rdB, wrB,
           (rdB + wrB) * E / t.med / 1e9, chk);
    fflush(stdout);
}

template <class T>
void runScan(const Pool &p, const std::vector<int> &mults, int reps, bool doProbe) {
    const int N = p.N, M = p.M;
    DView<T> pool = uploadPool<T>(p);
    T g, dc, n0, n1; getConsts<T>(g, dc, n0, n1);
    const double rd = traffic_read(N, sizeof(T)), wr = 8.0 * N;
    // accuracy run: E = M, state = pool itself
    {
        auto out = alloc<double>("out", (size_t)N * M);
        Kokkos::parallel_for("scan", Kokkos::RangePolicy<>(0, M), ScanF<T>{pool.data(), out.data(), M, N, g, dc, n0, n1});
        Kokkos::fence();
        std::vector<double> h((size_t)N * M);
        Kokkos::View<double *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> hv(h.data(), h.size());
        Kokkos::deep_copy(hv, out);
        accReport(tname<T>(), p, h);
    }
    for (int mult : mults) {
        const long E = (long)M * mult;
        DView<T> S = alloc<T>("S", (size_t)pgf::rowsTotal(N) * E);
        Kokkos::parallel_for("tile", Kokkos::RangePolicy<>(0, (long)pgf::rowsTotal(N) * E), TileF<T>{pool.data(), S.data(), E, M});
        auto out = alloc<double>("out", (size_t)N * E);
        Kokkos::deep_copy(out, 0.0);
        ScanF<T> f{S.data(), out.data(), E, N, g, dc, n0, n1};
        Timing t = timeit([&] { Kokkos::parallel_for("scan", Kokkos::RangePolicy<>(0, E), f); }, reps);
        double chk = 0;
        Kokkos::parallel_reduce("sum", Kokkos::RangePolicy<>(0, (long)N * E), SumF{out.data()}, chk);
        report("scan", tname<T>(), N, E, t, rd, wr, chk / mult);  // checksum normalised per pool copy
        if (doProbe) {
            ScanL2F<T> lf{pool.data(), out.data(), E, M, N, g, dc, n0, n1};
            Timing tl = timeit([&] { Kokkos::parallel_for("scanL2", Kokkos::RangePolicy<>(0, E), lf); }, reps);
            report("scanL2", tname<T>(), N, E, tl, rd, wr, 0);
            auto po = alloc<double>("po", E);
            ProbeF<T> pf{S.data(), po.data(), E, N};
            Timing tp = timeit([&] { Kokkos::parallel_for("probe", Kokkos::RangePolicy<>(0, E), pf); }, reps);
            report("probe", tname<T>(), N, E, tp, rd, 8.0, 0);
        }
    }
}

template <class TE> void runHybrid(const Pool &p, const char *label, const double *cd, const float *cfh, const float *cfl,
                                   const std::vector<int> &mults, int reps) {
    const int N = p.N, M = p.M;
    teos::Teos10Full<TE> eos;
    eos.load([&](int k, const char *) { return fromParts<TE>(cd[k], cfh[k], cfl[k]); });
    DView<double> pool = uploadPool<double>(p);
    double g, dc, n0, n1; getConsts<double>(g, dc, n0, n1);
    {   // accuracy: E = M ; EOS in TE overwrites SV,DCt,DSa,DP, then double scan
        DView<double> S = alloc<double>("S", pool.size());
        Kokkos::deep_copy(S, pool);
        Kokkos::parallel_for("eos", Kokkos::RangePolicy<>(0, 2L * N * M), EosF<TE>{eos, S.data(), M, N});
        auto out = alloc<double>("out", (size_t)N * M);
        Kokkos::parallel_for("scan", Kokkos::RangePolicy<>(0, M), ScanF<double>{S.data(), out.data(), M, N, g, dc, n0, n1});
        Kokkos::fence();
        std::vector<double> h((size_t)N * M);
        Kokkos::View<double *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> hv(h.data(), h.size());
        Kokkos::deep_copy(hv, out);
        accReport(label, p, h);
    }
    for (int mult : mults) {
        const long E = (long)M * mult;
        DView<double> S = alloc<double>("S", (size_t)pgf::rowsTotal(N) * E);
        Kokkos::parallel_for("tile", Kokkos::RangePolicy<>(0, (long)pgf::rowsTotal(N) * E), TileF<double>{pool.data(), S.data(), E, M});
        EosF<TE> ef{eos, S.data(), E, N};
        const long cells = 2L * N * E;
        Timing t = timeit([&] { Kokkos::parallel_for("eos", Kokkos::RangePolicy<>(0, cells), ef); }, reps);
        // EOS traffic per edge: read 3 rows x 2 cols x N, write 4 rows x 2 cols x N (double)
        report(std::string(std::string("eos_") + label).c_str(), label, N, E, t, 3.0 * 2 * N * 8, 4.0 * 2 * N * 8, 0);
    }
}

template <class F> void peakFma(const char *nm) {
    const long NT = 1L << 21; const int iters = 2048;
    auto out = alloc<F>("fo", NT);
    Timing t = timeit([&] { Kokkos::parallel_for("fma", Kokkos::RangePolicy<>(0, NT), FmaF<F>{out.data(), iters}); }, 10);
    printf("PEAK %s_fma_TFLOPs=%.2f (counted 2 flop per FMA)\n", nm, 2.0 * 8 * iters * NT / t.med / 1e12);
}
static void bandwidth() {
    const size_t n = 1UL << 28;  // 2 GiB of double
    auto a = alloc<double>("a", n), b = alloc<double>("b", n);
    Kokkos::deep_copy(a, 1.0); Kokkos::deep_copy(b, 0.0);
    double s = 0;
    Timing tr = timeit([&] { Kokkos::parallel_reduce("rd", Kokkos::RangePolicy<>(0, (long)n), SumF{a.data()}, s); }, 10);
    Timing tc = timeit([&] { Kokkos::deep_copy(b, a); }, 10);
    printf("PEAK read_GBps=%.0f (sum-reduce, 2 GiB) copy_GBps=%.0f (r+w, deep_copy 2 GiB)\n", n * 8.0 / tr.med / 1e9, 2.0 * n * 8.0 / tc.med / 1e9);
}

int main(int argc, char **argv) {
    Kokkos::initialize(argc, argv);
    {
        int N = argc > 1 ? atoi(argv[1]) : 32;
        int M = argc > 2 ? atoi(argv[2]) : 4096;
        int reps = argc > 3 ? atoi(argv[3]) : 20;
        std::string mstr = argc > 4 ? argv[4] : "3,24,73,244";
        const char *accfile = argc > 5 ? argv[5] : nullptr;
        int doProbe = argc > 6 ? atoi(argv[6]) : 1;
        std::string only = argc > 7 ? argv[7] : "";  // optional variant filter
        std::vector<int> mults;
        for (size_t pos = 0; pos < mstr.size();) { size_t c = mstr.find(',', pos); if (c == std::string::npos) c = mstr.size(); mults.push_back(atoi(mstr.substr(pos, c - pos).c_str())); pos = c + 1; }
        printf("execution space: %s  device: %s  N=%d M=%d reps=%d\n", Kokkos::DefaultExecutionSpace::name(),
               Kokkos::DefaultExecutionSpace().cuda_device_prop().name, N, M, reps);
        if (getenv("PGF_PEAK")) { bandwidth(); peakFma<float>("fp32"); peakFma<double>("fp64"); }
        if (accfile) accf = fopen(accfile, "w");
        Pool p; p.N = N; p.M = M;
        p.R = pool_build(N, M, 20260101u + N);
        const size_t n = (size_t)p.R * M;
        p.d.resize(n); p.fh.resize(n); p.fl.resize(n);
        pool_export(p.d.data(), p.fh.data(), p.fl.data());
        p.rhi.resize((size_t)N * M); p.rlo.resize((size_t)N * M);
        pool_ref(p.rhi.data(), p.rlo.data());
        p.depth.resize(M); p.step.resize(M); p.grad.resize(M); p.dth.resize(M); p.cat.resize(M);
        pool_meta(p.depth.data(), p.step.data(), p.grad.data(), p.dth.data(), p.cat.data());
        std::vector<double> cd(eos_ncoef()); std::vector<float> cfh(cd.size()), cfl(cd.size());
        eos_parts(cd.data(), cfh.data(), cfl.data());
        auto want = [&](const char *v) { return only.empty() || only == v; };
        if (want("double")) runScan<double>(p, mults, reps, doProbe);
        if (want("float")) runScan<float>(p, mults, reps, doProbe);
        if (want("ff")) runScan<FF>(p, mults, reps, doProbe);
        if (want("ff_fast")) runScan<FFF>(p, mults, reps, doProbe);
        if (want("hybrid")) {
            runHybrid<FF>(p, "hybrid_ff", cd.data(), cfh.data(), cfl.data(), mults, reps);
            runHybrid<FFF>(p, "hybrid_ff_fast", cd.data(), cfh.data(), cfl.data(), mults, reps);
            runHybrid<double>(p, "hybrid_dbl", cd.data(), cfh.data(), cfl.data(), mults, reps);
        }
        if (accf) fclose(accf);
    }
    Kokkos::finalize();
    return 0;
}
