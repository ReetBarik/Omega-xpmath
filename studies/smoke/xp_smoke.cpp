// Smoke test: xp::FloatFloat / xp::DoubleDouble add, mul, sqrt in a Kokkos
// parallel_for on the default execution space; checked on the host against
// __float128 (reference lives in ref.c, compiled by gcc).
#include <Kokkos_Core.hpp>
#include <Kokkos_xpmath/dd_math.hpp>
#include <Kokkos_xpmath/ff_math.hpp>
#include <cstdio>
#include <cmath>

extern "C" double xp_ref_relerr(int, double, double, double, double, double, double);

using DD = xp::DoubleDouble;
using FF = xp::FloatFloat;

int main(int argc, char* argv[]) {
  Kokkos::initialize(argc, argv);
  int nfail = 0;
  {
    const int N = 1024;
    using view_d = Kokkos::View<double*>;
    view_d ah("ah", N), al("al", N), bh("bh", N), bl("bl", N);
    auto ahh = Kokkos::create_mirror_view(ah), alh = Kokkos::create_mirror_view(al),
         bhh = Kokkos::create_mirror_view(bh), blh = Kokkos::create_mirror_view(bl);
    for (int i = 0; i < N; ++i) {
      double a = 1.0 + 0.37 * i + 1.0 / 3.0, b = 2.0 + 0.011 * i + 1.0 / 7.0;
      ahh(i) = a;  alh(i) = a * 1e-17 * (1 + i % 5);
      bhh(i) = b;  blh(i) = -b * 1e-17 * (1 + i % 3);
    }
    Kokkos::deep_copy(ah, ahh); Kokkos::deep_copy(al, alh);
    Kokkos::deep_copy(bh, bhh); Kokkos::deep_copy(bl, blh);

    // FF inputs: split the same values into float hi + float lo (stored as
    // doubles, exactly representable).
    view_d fah("fah", N), fal("fal", N), fbh("fbh", N), fbl("fbl", N);
    auto fahh = Kokkos::create_mirror_view(fah), falh = Kokkos::create_mirror_view(fal),
         fbhh = Kokkos::create_mirror_view(fbh), fblh = Kokkos::create_mirror_view(fbl);
    for (int i = 0; i < N; ++i) {
      float h = (float)ahh(i); fahh(i) = h; falh(i) = (double)(float)((ahh(i) - h) + alh(i));
      h = (float)bhh(i);       fbhh(i) = h; fblh(i) = (double)(float)((bhh(i) - h) + blh(i));
    }
    Kokkos::deep_copy(fah, fahh); Kokkos::deep_copy(fal, falh);
    Kokkos::deep_copy(fbh, fbhh); Kokkos::deep_copy(fbl, fblh);

    // results [i][op][hi/lo], op 0 add, 1 mul, 2 sqrt
    Kokkos::View<double*[3][2]> dd_r("dd_r", N), ff_r("ff_r", N);
    Kokkos::parallel_for("xp_smoke", N, KOKKOS_LAMBDA(const int i) {
      DD a(ah(i), al(i)), b(bh(i), bl(i));
      DD s = a + b, p = a * b, q = Kokkos::sqrt(a);
      dd_r(i,0,0) = s.hi; dd_r(i,0,1) = s.lo;
      dd_r(i,1,0) = p.hi; dd_r(i,1,1) = p.lo;
      dd_r(i,2,0) = q.hi; dd_r(i,2,1) = q.lo;
      FF fa((float)fah(i), (float)fal(i)), fb((float)fbh(i), (float)fbl(i));
      FF fs = fa + fb, fp = fa * fb, fq = Kokkos::sqrt(fa);
      ff_r(i,0,0) = fs.hi; ff_r(i,0,1) = fs.lo;
      ff_r(i,1,0) = fp.hi; ff_r(i,1,1) = fp.lo;
      ff_r(i,2,0) = fq.hi; ff_r(i,2,1) = fq.lo;
    });
    Kokkos::fence();
    auto ddh = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, dd_r);
    auto ffh = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, ff_r);

    // DD ~106 bits (~1e-32), FF ~48 bits (~3.5e-15); tolerances with margin.
    const double tol_dd = 1e-30, tol_ff = 1e-13;
    const char* names[3] = {"add", "mul", "sqrt"};
    double maxdd[3] = {0,0,0}, maxff[3] = {0,0,0};
    for (int i = 0; i < N; ++i)
      for (int op = 0; op < 3; ++op) {
        double e1 = xp_ref_relerr(op, ahh(i), alh(i), bhh(i), blh(i), ddh(i,op,0), ddh(i,op,1));
        double e2 = xp_ref_relerr(op, fahh(i), falh(i), fbhh(i), fblh(i), ffh(i,op,0), ffh(i,op,1));
        if (!(e1 <= maxdd[op])) maxdd[op] = e1;   // also propagates NaN
        if (!(e2 <= maxff[op])) maxff[op] = e2;
      }
    std::printf("execution space: %s\n", Kokkos::DefaultExecutionSpace::name());
    for (int op = 0; op < 3; ++op) {
      bool okd = maxdd[op] <= tol_dd, okf = maxff[op] <= tol_ff;
      nfail += !okd + !okf;
      std::printf("DoubleDouble %-4s max rel err %.3e (tol %.0e) %s\n", names[op], maxdd[op], tol_dd, okd ? "PASS" : "FAIL");
      std::printf("FloatFloat   %-4s max rel err %.3e (tol %.0e) %s\n", names[op], maxff[op], tol_ff, okf ? "PASS" : "FAIL");
    }
  }
  Kokkos::finalize();
  std::printf(nfail ? "xp_smoke: FAILED\n" : "xp_smoke: OK\n");
  return nfail != 0;
}
