// Host-only (plain gcc) quad reference + exact coefficient parts. Never compiled by nvcc.
#include <cmath>
#if defined(__aarch64__)  // no libquadmath here; long double is IEEE binary128
using quad = long double;
static inline quad strtoflt128(const char *s, char **e) { return strtold(s, e); }
static inline quad sqrtq(quad x) { return sqrtl(x); }
#else
#include <quadmath.h>
using quad = __float128;
#endif
#include <cstdlib>
#include <string>
#include "teos10_dev.hpp"
namespace teos { template <> inline quad xsqrt<quad>(quad x) { return sqrtq(x); } }
using namespace teos;

static quad qval(const char *s) {
    if (s[0] != '@') return strtoflt128(s, nullptr);
    std::string n(s + 1);
    if (n == "SaNorm") return quad(40) * strtoflt128("35.16504", nullptr) / quad(35);
    if (n == "CtNorm") return strtoflt128("4.0e+01", nullptr);
    if (n == "DeltaS") return strtoflt128("2.4e+01", nullptr);
    return strtoflt128("1.0e-04", nullptr); // PNorm, Pa2Db
}
extern "C" int teos_ncoef() { return Teos10D<quad>::kCount; }
// Coefficient k as double, and as float hi/lo (nearest two-term float-float of the quad value).
extern "C" void teos_parts(double *d, float *fh, float *fl) {
    Teos10D<quad> e;
    e.load([&](int k, const char *s) {
        quad q = qval(s);
        d[k] = (double)q; fh[k] = (float)q; fl[k] = (float)(q - (quad)fh[k]);
        return q;
    });
}
// Quad reference specific volume (Decimal-coefficient mode), returned as hi+lo doubles.
extern "C" void teos_ref(long n, const double *Ct, const double *Sa, const double *P, double *hi, double *lo) {
    Teos10D<quad> e;
    e.load([&](int, const char *s) { return qval(s); });
    for (long i = 0; i < n; ++i) {
        quad v = e.specVol((quad)Ct[i], (quad)Sa[i], (quad)P[i]);
        hi[i] = (double)v; lo[i] = (double)(v - (quad)hi[i]);
    }
}
