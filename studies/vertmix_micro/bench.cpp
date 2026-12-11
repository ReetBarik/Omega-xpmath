// Standalone GPU microbenchmark of Omega's VertMix::VertMixImplicit
// (tangential velocity reconstruction on edges + kinetic energy / velocity
// divergence refresh on cells) in double, xp::FloatFloat, and
// xp::FloatFloatFast.
//
// Uses the exact Scalar-templated helpers from VertMixXpmath.h so storage
// stays double and only the compute is converted.

#include <Kokkos_Core.hpp>
#include <Kokkos_xpmath/Kokkos_xpmath.hpp>
#include "VertMixXpmath.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using FF  = xp::FloatFloat;
using FFF = xp::FloatFloatFast;

using View1DD = Kokkos::View<double *, Kokkos::LayoutRight>;
using View2DD = Kokkos::View<double **, Kokkos::LayoutRight>;
using View2DI = Kokkos::View<int **, Kokkos::LayoutRight>;
using TeamPol = Kokkos::TeamPolicy<>;
using TeamMem = TeamPol::member_type;

static constexpr int NVERT = 60;
static constexpr int NEOE  = 10; // hexagonal mesh: 2 cells x 5 other edges
static constexpr int NEOC  = 6;  // hexagonal mesh: 6 edges per cell

struct MeshState {
    int nCols;
    View2DI edgesOnEdge;
    View2DD weightsOnEdge;
    View2DI edgesOnCell;
    View2DD edgeSignOnCell;
    View1DD areaCell;
    View1DD dcEdge;
    View1DD dvEdge;
    View2DD normalVel;
    // outputs
    View2DD tanVel;
    View2DD keCell;
    View2DD velDivCell;
};

// Deterministic smooth synthetic profiles (fixed seed = 12345).
// All layer thicknesses/lengths/areas are positive; velocities are bounded
// in [-1.5, 1.5] m/s; no fill values.
static MeshState build_state(int nCols) {
    MeshState s;
    s.nCols          = nCols;
    s.edgesOnEdge    = View2DI("edgesOnEdge", nCols, NEOE);
    s.weightsOnEdge  = View2DD("weightsOnEdge", nCols, NEOE);
    s.edgesOnCell    = View2DI("edgesOnCell", nCols, NEOC);
    s.edgeSignOnCell = View2DD("edgeSignOnCell", nCols, NEOC);
    s.areaCell       = View1DD("areaCell", nCols);
    s.dcEdge         = View1DD("dcEdge", nCols);
    s.dvEdge         = View1DD("dvEdge", nCols);
    s.normalVel      = View2DD("normalVel", nCols, NVERT);
    s.tanVel         = View2DD("tanVel", nCols, NVERT);
    s.keCell         = View2DD("keCell", nCols, NVERT);
    s.velDivCell     = View2DD("velDivCell", nCols, NVERT);

    auto edgesOnEdge    = s.edgesOnEdge;
    auto weightsOnEdge  = s.weightsOnEdge;
    auto edgesOnCell    = s.edgesOnCell;
    auto edgeSignOnCell = s.edgeSignOnCell;
    auto areaCell       = s.areaCell;
    auto dcEdge         = s.dcEdge;
    auto dvEdge         = s.dvEdge;
    auto normalVel      = s.normalVel;

    Kokkos::parallel_for(
        "init_mesh", Kokkos::RangePolicy<>(0, nCols), KOKKOS_LAMBDA(const int c) {
            // Deterministic hash-derived smooth perturbation (seed 12345)
            const double phi = 0.013 * static_cast<double>(c) + 0.12345;
            dcEdge(c)        = 2.4e5 * (1.0 + 0.08 * ::sin(phi));
            dvEdge(c)        = 1.38564e5 * (1.0 + 0.08 * ::cos(phi * 1.13));
            areaCell(c)      = 4.9883e10 * (1.0 + 0.06 * ::sin(phi * 0.77));

            const int off10[NEOE] = {-5, -4, -3, -2, -1, 1, 2, 3, 4, 5};
            for (int j = 0; j < NEOE; ++j) {
                int je = (c + off10[j]) % nCols;
                if (je < 0) je += nCols;
                edgesOnEdge(c, j) = je;
                const double sgn  = (j % 2 == 0) ? 1.0 : -1.0;
                weightsOnEdge(c, j) =
                    sgn * (0.12 + 0.05 * ::sin(phi + 0.41 * j));
            }

            const int off6[NEOC] = {-3, -2, -1, 0, 1, 2};
            for (int j = 0; j < NEOC; ++j) {
                int je = (c + off6[j]) % nCols;
                if (je < 0) je += nCols;
                edgesOnCell(c, j)    = je;
                edgeSignOnCell(c, j) = (j < 3) ? 1.0 : -1.0;
            }

            for (int k = 0; k < NVERT; ++k) {
                const double z = static_cast<double>(k) / static_cast<double>(NVERT - 1);
                normalVel(c, k) =
                    0.85 * ::sin(phi + 0.17 * k) * (1.0 - 0.5 * z) +
                    0.30 * ::cos(0.007 * c - 0.09 * k + 0.54321);
            }
        });
    Kokkos::fence();
    return s;
}

// Launch 1a + Launch 1b of VertMix::VertMixImplicit using VertMixXpmath.h
template <class Scalar>
static void launch_vertmix_implicit(const MeshState &s) {
    const int nCols     = s.nCols;
    auto edgesOnEdge    = s.edgesOnEdge;
    auto weightsOnEdge  = s.weightsOnEdge;
    auto edgesOnCell    = s.edgesOnCell;
    auto edgeSignOnCell = s.edgeSignOnCell;
    auto areaCell       = s.areaCell;
    auto dcEdge         = s.dcEdge;
    auto dvEdge         = s.dvEdge;
    auto normalVel      = s.normalVel;
    auto tanVel         = s.tanVel;
    auto keCell         = s.keCell;
    auto velDivCell     = s.velDivCell;

    // Launch 1a: Tangential velocity reconstruction on edges
    Kokkos::parallel_for(
        "VertMixImplicit_TanRecon", TeamPol(nCols, NVERT),
        KOKKOS_LAMBDA(const TeamMem &team) {
            const int e = team.league_rank();
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, NVERT), [&](const int k) {
                Scalar acc(0.0f);
                for (int j = 0; j < NEOE; ++j) {
                    const int je   = edgesOnEdge(e, j);
                    const double w = weightsOnEdge(e, j);
                    OMEGA::VertMixXp::tanReconAccum<Scalar>(acc, w, normalVel(je, k));
                }
                tanVel(e, k) = OMEGA::VertMixXp::toDouble(acc);
            });
        });

    // Launch 1b: Kinetic energy & velocity divergence refresh on cells
    Kokkos::parallel_for(
        "VertMixImplicit_KineticAux", TeamPol(nCols, NVERT),
        KOKKOS_LAMBDA(const TeamMem &team) {
            const int c = team.league_rank();
            const Scalar invArea =
                OMEGA::VertMixXp::kineticAuxInvArea<Scalar>(areaCell(c));
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, NVERT), [&](const int k) {
                Scalar keTmp(0.0f);
                Scalar divTmp(0.0f);
                for (int j = 0; j < NEOC; ++j) {
                    const int je = edgesOnCell(c, j);
                    Scalar keFac, divFac;
                    OMEGA::VertMixXp::kineticAuxEdgeFactors<Scalar>(
                        dvEdge(je), dcEdge(je), edgeSignOnCell(c, j), invArea,
                        keFac, divFac);
                    OMEGA::VertMixXp::kineticAuxAccum<Scalar>(
                        keTmp, divTmp, keFac, divFac, normalVel(je, k));
                }
                keCell(c, k)     = OMEGA::VertMixXp::toDouble(keTmp);
                velDivCell(c, k) = OMEGA::VertMixXp::toDouble(divTmp);
            });
        });
}

// Direct Omega FP64 reference (non-templated baseline expressions from
// HorzOperators.h / KineticAuxVars.h) to verify the double instantiation.
static void launch_omega_fp64_ref(const MeshState &s, View2DD refTan,
                                  View2DD refKE, View2DD refDiv) {
    const int nCols     = s.nCols;
    auto edgesOnEdge    = s.edgesOnEdge;
    auto weightsOnEdge  = s.weightsOnEdge;
    auto edgesOnCell    = s.edgesOnCell;
    auto edgeSignOnCell = s.edgeSignOnCell;
    auto areaCell       = s.areaCell;
    auto dcEdge         = s.dcEdge;
    auto dvEdge         = s.dvEdge;
    auto normalVel      = s.normalVel;

    Kokkos::parallel_for(
        "Ref_TanRecon", TeamPol(nCols, NVERT),
        KOKKOS_LAMBDA(const TeamMem &team) {
            const int e = team.league_rank();
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, NVERT), [&](const int k) {
                double acc = 0.0;
                for (int j = 0; j < NEOE; ++j) {
                    acc += weightsOnEdge(e, j) * normalVel(edgesOnEdge(e, j), k);
                }
                refTan(e, k) = acc;
            });
        });

    Kokkos::parallel_for(
        "Ref_KineticAux", TeamPol(nCols, NVERT),
        KOKKOS_LAMBDA(const TeamMem &team) {
            const int c        = team.league_rank();
            const double invA  = 1.0 / areaCell(c);
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, NVERT), [&](const int k) {
                double ke  = 0.0;
                double div = 0.0;
                for (int j = 0; j < NEOC; ++j) {
                    const int je       = edgesOnCell(c, j);
                    const double dv    = dvEdge(je);
                    const double areaE = 0.5 * dv * dcEdge(je);
                    const double keF   = 0.5 * areaE * invA;
                    const double divF  = dv * invA * edgeSignOnCell(c, j);
                    const double v     = normalVel(je, k);
                    ke += (keF * v) * v;
                    div -= divF * v;
                }
                refKE(c, k)  = ke;
                refDiv(c, k) = div;
            });
        });
}

struct DiffStats {
    double max_abs;
    double max_ref;
    double max_rel_linf; // max|a - b| / max|b|
};

static DiffStats compare_views(const View2DD &a, const View2DD &b, int nCols) {
    double max_abs = 0.0;
    double max_ref = 0.0;
    Kokkos::parallel_reduce(
        "cmp_max_abs", Kokkos::RangePolicy<long>(0, static_cast<long>(nCols) * NVERT),
        KOKKOS_LAMBDA(const long idx, double &m) {
            const int c  = static_cast<int>(idx / NVERT);
            const int k  = static_cast<int>(idx % NVERT);
            const double d = ::fabs(a(c, k) - b(c, k));
            if (d > m) m = d;
        },
        Kokkos::Max<double>(max_abs));
    Kokkos::parallel_reduce(
        "cmp_max_ref", Kokkos::RangePolicy<long>(0, static_cast<long>(nCols) * NVERT),
        KOKKOS_LAMBDA(const long idx, double &m) {
            const int c  = static_cast<int>(idx / NVERT);
            const int k  = static_cast<int>(idx % NVERT);
            const double r = ::fabs(b(c, k));
            if (r > m) m = r;
        },
        Kokkos::Max<double>(max_ref));
    return {max_abs, max_ref, max_ref > 0.0 ? max_abs / max_ref : 0.0};
}

template <class Scalar>
static void run_variant(const char *name, const MeshState &s, int reps,
                        const View2DD &refTan, const View2DD &refKE,
                        const View2DD &refDiv, bool do_acc) {
    const long N = static_cast<long>(s.nCols) * NVERT;

    // 3 warm-up launches
    for (int w = 0; w < 3; ++w) {
        launch_vertmix_implicit<Scalar>(s);
    }
    Kokkos::fence();

    if (do_acc) {
        auto dt = compare_views(s.tanVel, refTan, s.nCols);
        auto dk = compare_views(s.keCell, refKE, s.nCols);
        auto dd = compare_views(s.velDivCell, refDiv, s.nCols);
        double max_rel = std::max({dt.max_rel_linf, dk.max_rel_linf, dd.max_rel_linf});
        printf("ACC variant=%s N=%ld max_rel_tan=%.3e max_rel_ke=%.3e max_rel_div=%.3e max_rel_all=%.3e\n",
               name, N, dt.max_rel_linf, dk.max_rel_linf, dd.max_rel_linf, max_rel);
    }

    std::vector<double> t(reps);
    for (int r = 0; r < reps; ++r) {
        Kokkos::fence();
        Kokkos::Timer tm;
        launch_vertmix_implicit<Scalar>(s);
        Kokkos::fence();
        t[r] = tm.seconds();
    }
    std::sort(t.begin(), t.end());
    const double med = 0.5 * (t[(reps - 1) / 2] + t[reps / 2]);
    const double mn  = t[0];

    double sum = 0.0;
    auto tanVel     = s.tanVel;
    auto keCell     = s.keCell;
    auto velDivCell = s.velDivCell;
    Kokkos::parallel_reduce(
        "checksum", Kokkos::RangePolicy<long>(0, N),
        KOKKOS_LAMBDA(const long idx, double &acc) {
            const int c = static_cast<int>(idx / NVERT);
            const int k = static_cast<int>(idx % NVERT);
            acc += tanVel(c, k) + keCell(c, k) + velDivCell(c, k);
        },
        sum);

    printf("RESULT variant=%s N=%ld reps=%d med_ms=%.5f min_ms=%.5f "
           "med_ns_per_pt=%.5f min_ns_per_pt=%.5f checksum=%.10e\n",
           name, N, reps, med * 1e3, mn * 1e3, med * 1e9 / N, mn * 1e9 / N, sum);
}

int main(int argc, char **argv) {
    Kokkos::initialize(argc, argv);
    {
        const long targetN = argc > 1 ? atol(argv[1]) : 1000000L;
        const int reps     = argc > 2 ? atoi(argv[2]) : 20;
        const int do_acc   = argc > 3 ? atoi(argv[3]) : 1;

        const int nCols = static_cast<int>(std::llround(static_cast<double>(targetN) / NVERT));
        const long N    = static_cast<long>(nCols) * NVERT;

        printf("execution space: %s  device: %s  cols=%d  layers=%d  N=%ld\n",
               Kokkos::DefaultExecutionSpace::name(),
               Kokkos::DefaultExecutionSpace().cuda_device_prop().name,
               nCols, NVERT, N);

        MeshState s = build_state(nCols);

        View2DD refTan, refKE, refDiv;
        if (do_acc) {
            refTan = View2DD("refTan", nCols, NVERT);
            refKE  = View2DD("refKE", nCols, NVERT);
            refDiv = View2DD("refDiv", nCols, NVERT);
            // Compute direct Omega FP64 reference first
            launch_omega_fp64_ref(s, refTan, refKE, refDiv);
            Kokkos::fence();
        }

        // Run double, ff, ff_fast
        run_variant<double>("double", s, reps, refTan, refKE, refDiv, do_acc);
        if (do_acc) {
            // Also use double variant output as reference for ff and ff_fast
            Kokkos::deep_copy(refTan, s.tanVel);
            Kokkos::deep_copy(refKE, s.keCell);
            Kokkos::deep_copy(refDiv, s.velDivCell);
        }
        run_variant<FF>("ff", s, reps, refTan, refKE, refDiv, do_acc);
        run_variant<FFF>("ff_fast", s, reps, refTan, refKE, refDiv, do_acc);
    }
    Kokkos::finalize();
    return 0;
}
