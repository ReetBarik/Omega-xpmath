#include <math.h>
#if defined(__aarch64__)
/* aarch64: no libquadmath; long double is IEEE binary128 (113-bit mantissa). */
typedef long double quad_t_;
#define QABS fabsl
#define QSQRT sqrtl
#else
#include <quadmath.h>
typedef __float128 quad_t_;
#define QABS fabsq
#define QSQRT sqrtq
#endif
/* op: 0 add, 1 mul, 2 sqrt(a). Inputs/outputs are unevaluated sums hi+lo,
   exactly representable in quad_t_. Returns the relative error of r vs the
   quad_t_ result, as a double. */
double xp_ref_relerr(int op, double ah, double al, double bh, double bl,
                     double rh, double rl) {
  quad_t_ a = (quad_t_)ah + (quad_t_)al;
  quad_t_ b = (quad_t_)bh + (quad_t_)bl;
  quad_t_ r = (quad_t_)rh + (quad_t_)rl;
  quad_t_ e = op == 0 ? a + b : op == 1 ? a * b : QSQRT(a);
  return (double)(QABS(r - e) / QABS(e));
}
