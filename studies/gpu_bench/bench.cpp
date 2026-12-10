// GPU timing + accuracy of the TEOS-10 specific-volume polynomial in
// double / float / FloatFloat / FloatFloatFast. One thread per point, double I/O.
#include <Kokkos_Core.hpp>
#include <Kokkos_xpmath/Kokkos_xpmath.hpp>
#include <xp/ff_fast.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

extern "C" {
int teos_ncoef();
void teos_parts(double *, float *, float *);
void teos_ref(long, const double *, const double *, const double *, double *, double *);
}

using FF  = xp::FloatFloat;
using FFF = xp::FloatFloatFast;

namespace teos {
template <class T> KOKKOS_INLINE_FUNCTION T xsqrt(T x);
template <> KOKKOS_INLINE_FUNCTION double xsqrt<double>(double x) { return ::sqrt(x); }
template <> KOKKOS_INLINE_FUNCTION float xsqrt<float>(float x) { return ::sqrtf(x); }
template <> KOKKOS_INLINE_FUNCTION FF xsqrt<FF>(FF x) { return xp::sqrt(x); }
template <> KOKKOS_INLINE_FUNCTION FFF xsqrt<FFF>(FFF x) { return xp::sqrt(x); }
}
#define TEOS_HD KOKKOS_INLINE_FUNCTION
#include "teos10_dev.hpp"
using namespace teos;

// input conversion (double -> T) and output conversion (T -> double)
template <class T> KOKKOS_INLINE_FUNCTION T in(double d);
template <> KOKKOS_INLINE_FUNCTION double in<double>(double d) { return d; }
template <> KOKKOS_INLINE_FUNCTION float in<float>(double d) { return (float)d; }
template <> KOKKOS_INLINE_FUNCTION FF in<FF>(double d) { return FF(d); }
template <> KOKKOS_INLINE_FUNCTION FFF in<FFF>(double d) { return xp::to_fast(FF(d)); }
KOKKOS_INLINE_FUNCTION double outd(double x) { return x; }
KOKKOS_INLINE_FUNCTION double outd(float x) { return (double)x; }
KOKKOS_INLINE_FUNCTION double outd(FF x) { return (double)x.hi + (double)x.lo; }
KOKKOS_INLINE_FUNCTION double outd(FFF x) { return (double)x.hi + (double)x.lo; }

struct Parts { std::vector<double> d; std::vector<float> fh, fl; };
template <class T> T fromParts(const Parts &p, int k);
template <> double fromParts<double>(const Parts &p, int k) { return p.d[k]; }
template <> float fromParts<float>(const Parts &p, int k) { return p.fh[k]; }
template <> FF fromParts<FF>(const Parts &p, int k) { return FF(p.fh[k], p.fl[k]); }
template <> FFF fromParts<FFF>(const Parts &p, int k) { return xp::to_fast(FF(p.fh[k], p.fl[k])); }

using DV = Kokkos::View<double *>;

template <class T>
void launch(const Teos10D<T> &e, DV Ct, DV Sa, DV P, DV V, long N) {
    Kokkos::parallel_for("eos", Kokkos::RangePolicy<>(0, N), KOKKOS_LAMBDA(const long i) {
        V(i) = outd(e.specVol(in<T>(Ct(i)), in<T>(Sa(i)), in<T>(P(i))));
    });
}

template <class T>
void run_variant(const char *name, const Parts &parts, DV Ct, DV Sa, DV P, DV V, long N, int reps,
                 std::vector<double> &host_out, bool want_out) {
    Teos10D<T> e;
    e.load([&](int k, const char *) { return fromParts<T>(parts, k); });
    for (int w = 0; w < 3; ++w) launch<T>(e, Ct, Sa, P, V, N);
    Kokkos::fence();
    std::vector<double> t(reps);
    for (int r = 0; r < reps; ++r) {
        Kokkos::fence();
        Kokkos::Timer tm;
        launch<T>(e, Ct, Sa, P, V, N);
        Kokkos::fence();
        t[r] = tm.seconds();
    }
    std::sort(t.begin(), t.end());
    double med = 0.5 * (t[(reps - 1) / 2] + t[reps / 2]), mn = t[0];
    // checksum so the result is observable (and verified non-trivial)
    double sum = 0;
    Kokkos::parallel_reduce("sum", Kokkos::RangePolicy<>(0, N),
        KOKKOS_LAMBDA(const long i, double &s) { s += V(i); }, sum);
    double bytes = 32.0 * N;
    printf("RESULT variant=%s N=%ld reps=%d med_ms=%.5f min_ms=%.5f med_ns_per_pt=%.5f min_ns_per_pt=%.5f "
           "GBps_med=%.1f checksum=%.10e\n", name, N, reps, med * 1e3, mn * 1e3, med * 1e9 / N, mn * 1e9 / N,
           bytes / med / 1e9, sum);
    if (want_out) {
        host_out.resize(N);
        Kokkos::View<double *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> h(host_out.data(), N);
        Kokkos::deep_copy(h, V);
    }
}

static void accuracy(const char *name, const std::vector<double> &v, const std::vector<double> &vd,
                     const std::vector<double> &rh, const std::vector<double> &rl, long nref, long N) {
    // vs double output: all N points; vs quad: first nref points
    std::vector<double> ed(N), eq(nref);
    for (long i = 0; i < N; ++i) ed[i] = std::fabs(v[i] - vd[i]) / std::fabs(vd[i]);
    for (long i = 0; i < nref; ++i) {
        long double r = (long double)rh[i] + (long double)rl[i];
        long double d = (long double)v[i] - r;
        if (d < 0) d = -d;
        eq[i] = (double)(d / (r < 0 ? -r : r));
    }
    auto stat = [](std::vector<double> &x, double &mx, double &md) {
        std::sort(x.begin(), x.end()); mx = x.back(); md = x[x.size() / 2];
    };
    double mxd, mdd, mxq, mdq;
    stat(ed, mxd, mdd); stat(eq, mxq, mdq);
    printf("ACC variant=%s vs_double(N=%ld): max=%.3e med=%.3e | vs_quad(n=%ld): max=%.3e med=%.3e\n",
           name, N, mxd, mdd, nref, mxq, mdq);
}

int main(int argc, char **argv) {
    Kokkos::initialize(argc, argv);
    {
        long N = argc > 1 ? atol(argv[1]) : 1000000;
        int reps = argc > 2 ? atoi(argv[2]) : 20;
        int doacc = argc > 3 ? atoi(argv[3]) : 0;
        printf("execution space: %s  device: %s\n", Kokkos::DefaultExecutionSpace::name(),
               Kokkos::DefaultExecutionSpace().cuda_device_prop().name);
        int nc = teos_ncoef();
        Parts parts; parts.d.resize(nc); parts.fh.resize(nc); parts.fl.resize(nc);
        teos_parts(parts.d.data(), parts.fh.data(), parts.fl.data());

        DV Ct("Ct", N), Sa("Sa", N), P("P", N), V("V", N);
        {
            auto hCt = Kokkos::create_mirror_view(Ct), hSa = Kokkos::create_mirror_view(Sa),
                 hP = Kokkos::create_mirror_view(P);
            std::mt19937_64 g(12345);
            std::uniform_real_distribution<double> uT(-2, 40), uS(0, 42), uP(0, 6e7);
            for (long i = 0; i < N; ++i) { hCt(i) = uT(g); hSa(i) = uS(g); hP(i) = uP(g); }
            Kokkos::deep_copy(Ct, hCt); Kokkos::deep_copy(Sa, hSa); Kokkos::deep_copy(P, hP);
        }
        std::vector<double> od, of, off, offf;
        run_variant<double>("double", parts, Ct, Sa, P, V, N, reps, od, doacc);
        run_variant<float>("float", parts, Ct, Sa, P, V, N, reps, of, doacc);
        run_variant<FF>("ff", parts, Ct, Sa, P, V, N, reps, off, doacc);
        run_variant<FFF>("ff_fast", parts, Ct, Sa, P, V, N, reps, offf, doacc);
        if (doacc) {
            long nref = std::min<long>(N, 200000);
            std::vector<double> hCt(nref), hSa(nref), hP(nref), rh(nref), rl(nref);
            Kokkos::View<double *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
                a(hCt.data(), nref), b(hSa.data(), nref), c(hP.data(), nref);
            Kokkos::deep_copy(a, Kokkos::subview(Ct, std::make_pair(0L, nref)));
            Kokkos::deep_copy(b, Kokkos::subview(Sa, std::make_pair(0L, nref)));
            Kokkos::deep_copy(c, Kokkos::subview(P, std::make_pair(0L, nref)));
            teos_ref(nref, hCt.data(), hSa.data(), hP.data(), rh.data(), rl.data());
            accuracy("double", od, od, rh, rl, nref, N);
            accuracy("float", of, od, rh, rl, nref, N);
            accuracy("ff", off, od, rh, rl, nref, N);
            accuracy("ff_fast", offf, od, rh, rl, nref, N);
        }
    }
    Kokkos::finalize();
    return 0;
}
