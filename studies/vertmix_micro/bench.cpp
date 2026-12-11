// Standalone GPU microbenchmark of Omega's full VertMix::VertMixImplicit
// (Launch 1: TanReconEdge on NEdges; Launch 2: computeKineticAuxForBottomDrag
// on NCells) using real QU240 connectivity from OmegaMesh.nc, in double,
// xp::FloatFloat (ff), and xp::FloatFloatFast (ff_fast).
//
// Uses the exact Scalar-templated helpers from VertMixXpmath.h, Omega's
// LayoutRight double storage, and OMEGA_TEAMSIZE = 64 team mapping.

#include <Kokkos_Core.hpp>
#include <Kokkos_xpmath/Kokkos_xpmath.hpp>
#include "VertMixXpmath.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using FF  = xp::FloatFloat;
using FFF = xp::FloatFloatFast;

using View1DI = Kokkos::View<int *, Kokkos::LayoutRight>;
using View2DI = Kokkos::View<int **, Kokkos::LayoutRight>;
using View1DD = Kokkos::View<double *, Kokkos::LayoutRight>;
using View2DD = Kokkos::View<double **, Kokkos::LayoutRight>;
using TeamPol = Kokkos::TeamPolicy<>;
using TeamMem = TeamPol::member_type;
using Scratch1DD = Kokkos::View<double *, Kokkos::LayoutRight,
                                Kokkos::DefaultExecutionSpace::scratch_memory_space,
                                Kokkos::MemoryUnmanaged>;

static constexpr int NVERT                 = 60;
static constexpr int OMEGA_TEAMSIZE        = 64; // OmegaKokkosHiPar.h GPU default
static constexpr int REG_NEOC              = 6;  // hexagonal mesh: 6 edges per cell
static constexpr int REG_NEOE              = 10; // hexagonal mesh: 2 cells x 5 other edges
static constexpr double QU240_EDGE_RATIO   = 22403.0 / 7153.0; // real QU240 NEdges/NCells (~3.132)

struct BaseMesh {
    int nCells, nEdges, maxEdges, maxEdges2;
    std::vector<int32_t> nEdgesOnCell;
    std::vector<int32_t> edgesOnCell;
    std::vector<int32_t> nEdgesOnEdge;
    std::vector<int32_t> edgesOnEdge;
    std::vector<int32_t> cellsOnEdge;
};

static BaseMesh load_base_mesh(const char *path) {
    FILE *fp = std::fopen(path, "rb");
    if (!fp) {
        std::perror(path);
        std::exit(1);
    }
    int32_t hdr[4];
    if (std::fread(hdr, sizeof(int32_t), 4, fp) != 4) {
        std::fprintf(stderr, "Failed to read header from %s\n", path);
        std::exit(1);
    }
    BaseMesh m;
    m.nCells    = hdr[0];
    m.nEdges    = hdr[1];
    m.maxEdges  = hdr[2];
    m.maxEdges2 = hdr[3];
    m.nEdgesOnCell.resize(m.nCells);
    m.edgesOnCell.resize(static_cast<size_t>(m.nCells) * m.maxEdges);
    m.nEdgesOnEdge.resize(m.nEdges);
    m.edgesOnEdge.resize(static_cast<size_t>(m.nEdges) * m.maxEdges2);
    m.cellsOnEdge.resize(static_cast<size_t>(m.nEdges) * 2);

    auto rd = [&](std::vector<int32_t> &v) {
        if (std::fread(v.data(), sizeof(int32_t), v.size(), fp) != v.size()) {
            std::fprintf(stderr, "Short read in %s\n", path);
            std::exit(1);
        }
    };
    rd(m.nEdgesOnCell);
    rd(m.edgesOnCell);
    rd(m.nEdgesOnEdge);
    rd(m.edgesOnEdge);
    rd(m.cellsOnEdge);
    std::fclose(fp);
    return m;
}

struct MeshState {
    int nCells;
    int nEdges;
    int maxEdges;
    int maxEdges2;
    View1DI nEdgesOnCell;
    View2DI edgesOnCell;
    View1DI nEdgesOnEdge;
    View2DI edgesOnEdge;
    View2DI cellsOnEdge;
    View2DD weightsOnEdge;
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

// Build tiled real-QU240 connectivity + deterministic smooth synthetic fields
static MeshState build_state(const BaseMesh &bm, int nCells) {
    MeshState s;
    s.nCells    = nCells;
    s.nEdges    = static_cast<int>(
        std::llround(static_cast<double>(nCells) * bm.nEdges / bm.nCells));
    s.maxEdges  = bm.maxEdges;
    s.maxEdges2 = bm.maxEdges2;

    s.nEdgesOnCell   = View1DI("nEdgesOnCell", s.nCells);
    s.edgesOnCell    = View2DI("edgesOnCell", s.nCells, s.maxEdges);
    s.nEdgesOnEdge   = View1DI("nEdgesOnEdge", s.nEdges);
    s.edgesOnEdge    = View2DI("edgesOnEdge", s.nEdges, s.maxEdges2);
    s.cellsOnEdge    = View2DI("cellsOnEdge", s.nEdges, 2);
    s.weightsOnEdge  = View2DD("weightsOnEdge", s.nEdges, s.maxEdges2);
    s.edgeSignOnCell = View2DD("edgeSignOnCell", s.nCells, s.maxEdges);
    s.areaCell       = View1DD("areaCell", s.nCells);
    s.dcEdge         = View1DD("dcEdge", s.nEdges);
    s.dvEdge         = View1DD("dvEdge", s.nEdges);
    s.normalVel      = View2DD("normalVel", s.nEdges, NVERT);
    s.tanVel         = View2DD("tanVel", s.nEdges, NVERT);
    s.keCell         = View2DD("keCell", s.nCells, NVERT);
    s.velDivCell     = View2DD("velDivCell", s.nCells, NVERT);

    // Copy base QU240 connectivity to device once, then tile on GPU
    View1DI d_bNEOC("bNEOC", bm.nCells);
    View2DI d_bEOC("bEOC", bm.nCells, bm.maxEdges);
    View1DI d_bNEOE("bNEOE", bm.nEdges);
    View2DI d_bEOE("bEOE", bm.nEdges, bm.maxEdges2);
    View2DI d_bCOE("bCOE", bm.nEdges, 2);
    {
        Kokkos::View<const int32_t *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>
            h1(bm.nEdgesOnCell.data(), bm.nCells);
        Kokkos::View<const int32_t **, Kokkos::LayoutRight, Kokkos::HostSpace,
                     Kokkos::MemoryUnmanaged>
            h2(bm.edgesOnCell.data(), bm.nCells, bm.maxEdges);
        Kokkos::View<const int32_t *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>
            h3(bm.nEdgesOnEdge.data(), bm.nEdges);
        Kokkos::View<const int32_t **, Kokkos::LayoutRight, Kokkos::HostSpace,
                     Kokkos::MemoryUnmanaged>
            h4(bm.edgesOnEdge.data(), bm.nEdges, bm.maxEdges2);
        Kokkos::View<const int32_t **, Kokkos::LayoutRight, Kokkos::HostSpace,
                     Kokkos::MemoryUnmanaged>
            h5(bm.cellsOnEdge.data(), bm.nEdges, 2);
        Kokkos::deep_copy(d_bNEOC, h1);
        Kokkos::deep_copy(d_bEOC, h2);
        Kokkos::deep_copy(d_bNEOE, h3);
        Kokkos::deep_copy(d_bEOE, h4);
        Kokkos::deep_copy(d_bCOE, h5);
    }

    const int bNC   = bm.nCells;
    const int bNE   = bm.nEdges;
    const int mE    = s.maxEdges;
    const int mE2   = s.maxEdges2;
    const int nE    = s.nEdges;
    const int nC    = s.nCells;

    auto nEdgesOnCell   = s.nEdgesOnCell;
    auto edgesOnCell    = s.edgesOnCell;
    auto nEdgesOnEdge   = s.nEdgesOnEdge;
    auto edgesOnEdge    = s.edgesOnEdge;
    auto cellsOnEdge    = s.cellsOnEdge;
    auto weightsOnEdge  = s.weightsOnEdge;
    auto edgeSignOnCell = s.edgeSignOnCell;
    auto areaCell       = s.areaCell;
    auto dcEdge         = s.dcEdge;
    auto dvEdge         = s.dvEdge;
    auto normalVel      = s.normalVel;

    Kokkos::parallel_for(
        "init_cells", Kokkos::RangePolicy<>(0, nC), KOKKOS_LAMBDA(const int c) {
            const int tile = c / bNC;
            const int cl   = c % bNC;
            const int neoc = d_bNEOC(cl);
            nEdgesOnCell(c) = neoc;
            for (int j = 0; j < mE; ++j) {
                int je = 0;
                if (j < neoc) {
                    const long raw = static_cast<long>(tile) * bNE + d_bEOC(cl, j);
                    je = static_cast<int>(raw % nE);
                }
                edgesOnCell(c, j)    = je;
                edgeSignOnCell(c, j) = (j < neoc / 2) ? 1.0 : -1.0;
            }
            const double phi = 0.013 * static_cast<double>(c) + 0.12345;
            areaCell(c)      = 4.9883e10 * (1.0 + 0.06 * ::sin(phi * 0.77));
        });

    Kokkos::parallel_for(
        "init_edges", Kokkos::RangePolicy<>(0, nE), KOKKOS_LAMBDA(const int e) {
            const int tile = e / bNE;
            const int el   = e % bNE;
            const int neoe = d_bNEOE(el);
            nEdgesOnEdge(e) = neoe;
            const double phi = 0.013 * static_cast<double>(e) + 0.12345;
            dcEdge(e)        = 2.4e5 * (1.0 + 0.08 * ::sin(phi));
            dvEdge(e)        = 1.38564e5 * (1.0 + 0.08 * ::cos(phi * 1.13));

            for (int j = 0; j < mE2; ++j) {
                int je = 0;
                if (j < neoe) {
                    const long raw = static_cast<long>(tile) * bNE + d_bEOE(el, j);
                    je = static_cast<int>(raw % nE);
                }
                edgesOnEdge(e, j) = je;
                const double sgn  = (j % 2 == 0) ? 1.0 : -1.0;
                weightsOnEdge(e, j) =
                    (j < neoe) ? sgn * (0.12 + 0.05 * ::sin(phi + 0.41 * j)) : 0.0;
            }
            for (int j = 0; j < 2; ++j) {
                int cl = d_bCOE(el, j);
                if (cl >= 0) {
                    const long raw = static_cast<long>(tile) * bNC + cl;
                    cellsOnEdge(e, j) = static_cast<int>(raw % nC);
                } else {
                    cellsOnEdge(e, j) = -1;
                }
            }
            for (int k = 0; k < NVERT; ++k) {
                const double z = static_cast<double>(k) / static_cast<double>(NVERT - 1);
                normalVel(e, k) =
                    0.85 * ::sin(phi + 0.17 * k) * (1.0 - 0.5 * z) +
                    0.30 * ::cos(0.007 * e - 0.09 * k + 0.54321);
            }
        });
    Kokkos::fence();
    return s;
}

// Build regular-stencil connectivity with configurable NEdges/NCells ratio
// (Arm C ablation: same regular stencil structure as Arm A, default ratio
// 22403/7153 ~= 3.132 matching QU240).
static MeshState build_state_regular(int nCells, double edgeRatio) {
    MeshState s;
    s.nCells    = nCells;
    s.nEdges    = static_cast<int>(
        std::llround(static_cast<double>(nCells) * edgeRatio));
    s.maxEdges  = REG_NEOC;
    s.maxEdges2 = REG_NEOE;

    s.nEdgesOnCell   = View1DI("nEdgesOnCell", s.nCells);
    s.edgesOnCell    = View2DI("edgesOnCell", s.nCells, s.maxEdges);
    s.nEdgesOnEdge   = View1DI("nEdgesOnEdge", s.nEdges);
    s.edgesOnEdge    = View2DI("edgesOnEdge", s.nEdges, s.maxEdges2);
    s.cellsOnEdge    = View2DI("cellsOnEdge", s.nEdges, 2);
    s.weightsOnEdge  = View2DD("weightsOnEdge", s.nEdges, s.maxEdges2);
    s.edgeSignOnCell = View2DD("edgeSignOnCell", s.nCells, s.maxEdges);
    s.areaCell       = View1DD("areaCell", s.nCells);
    s.dcEdge         = View1DD("dcEdge", s.nEdges);
    s.dvEdge         = View1DD("dvEdge", s.nEdges);
    s.normalVel      = View2DD("normalVel", s.nEdges, NVERT);
    s.tanVel         = View2DD("tanVel", s.nEdges, NVERT);
    s.keCell         = View2DD("keCell", s.nCells, NVERT);
    s.velDivCell     = View2DD("velDivCell", s.nCells, NVERT);

    const int nC = s.nCells;
    const int nE = s.nEdges;

    auto nEdgesOnCell   = s.nEdgesOnCell;
    auto edgesOnCell    = s.edgesOnCell;
    auto nEdgesOnEdge   = s.nEdgesOnEdge;
    auto edgesOnEdge    = s.edgesOnEdge;
    auto cellsOnEdge    = s.cellsOnEdge;
    auto weightsOnEdge  = s.weightsOnEdge;
    auto edgeSignOnCell = s.edgeSignOnCell;
    auto areaCell       = s.areaCell;
    auto dcEdge         = s.dcEdge;
    auto dvEdge         = s.dvEdge;
    auto normalVel      = s.normalVel;

    Kokkos::parallel_for(
        "init_cells_regular", Kokkos::RangePolicy<>(0, nC), KOKKOS_LAMBDA(const int c) {
            nEdgesOnCell(c)  = REG_NEOC;
            const int base_e = static_cast<int>((static_cast<long>(c) * nE) / nC);
            const int off6[REG_NEOC] = {-3, -2, -1, 0, 1, 2};
            for (int j = 0; j < REG_NEOC; ++j) {
                int je = (base_e + off6[j]) % nE;
                if (je < 0) je += nE;
                edgesOnCell(c, j)    = je;
                edgeSignOnCell(c, j) = (j < REG_NEOC / 2) ? 1.0 : -1.0;
            }
            const double phi = 0.013 * static_cast<double>(c) + 0.12345;
            areaCell(c)      = 4.9883e10 * (1.0 + 0.06 * ::sin(phi * 0.77));
        });

    Kokkos::parallel_for(
        "init_edges_regular", Kokkos::RangePolicy<>(0, nE), KOKKOS_LAMBDA(const int e) {
            nEdgesOnEdge(e)  = REG_NEOE;
            const double phi = 0.013 * static_cast<double>(e) + 0.12345;
            dcEdge(e)        = 2.4e5 * (1.0 + 0.08 * ::sin(phi));
            dvEdge(e)        = 1.38564e5 * (1.0 + 0.08 * ::cos(phi * 1.13));

            const int off10[REG_NEOE] = {-5, -4, -3, -2, -1, 1, 2, 3, 4, 5};
            for (int j = 0; j < REG_NEOE; ++j) {
                int je = (e + off10[j]) % nE;
                if (je < 0) je += nE;
                edgesOnEdge(e, j)   = je;
                const double sgn    = (j % 2 == 0) ? 1.0 : -1.0;
                weightsOnEdge(e, j) = sgn * (0.12 + 0.05 * ::sin(phi + 0.41 * j));
            }
            const int c0      = static_cast<int>((static_cast<long>(e) * nC) / nE);
            cellsOnEdge(e, 0) = c0;
            cellsOnEdge(e, 1) = (c0 + 1) % nC;

            for (int k = 0; k < NVERT; ++k) {
                const double z = static_cast<double>(k) / static_cast<double>(NVERT - 1);
                normalVel(e, k) =
                    0.85 * ::sin(phi + 0.17 * k) * (1.0 - 0.5 * z) +
                    0.30 * ::cos(0.007 * e - 0.09 * k + 0.54321);
            }
        });
    Kokkos::fence();
    return s;
}

// Piece 1: Tangential velocity reconstruction on NEdges (VertMix.cpp L1057-1085)
template <class Scalar>
static void launch_tan_recon(const MeshState &s) {
    auto nEdgesOnEdge  = s.nEdgesOnEdge;
    auto edgesOnEdge   = s.edgesOnEdge;
    auto weightsOnEdge = s.weightsOnEdge;
    auto normalVel     = s.normalVel;
    auto tanVel        = s.tanVel;

    Kokkos::parallel_for(
        "VertMixImplicit_TanRecon", TeamPol(s.nEdges, OMEGA_TEAMSIZE),
        KOKKOS_LAMBDA(const TeamMem &team) {
            const int e      = team.league_rank();
            const int nEdges = nEdgesOnEdge(e);
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, NVERT), [&](const int k) {
                Scalar acc(0.0f);
                for (int j = 0; j < nEdges; ++j) {
                    const int je   = edgesOnEdge(e, j);
                    const double w = weightsOnEdge(e, j);
                    OMEGA::VertMixXp::tanReconAccum<Scalar>(acc, w, normalVel(je, k));
                }
                tanVel(e, k) = OMEGA::VertMixXp::toDouble(acc);
            });
        });
}

// Piece 2: computeKineticAuxForBottomDrag on NCells (VertMix.cpp L1102-1129)
template <class Scalar>
static void launch_kinetic_aux_bottom_drag(const MeshState &s) {
    auto nEdgesOnCell   = s.nEdgesOnCell;
    auto edgesOnCell    = s.edgesOnCell;
    auto edgeSignOnCell = s.edgeSignOnCell;
    auto areaCell       = s.areaCell;
    auto dcEdge         = s.dcEdge;
    auto dvEdge         = s.dvEdge;
    auto normalVel      = s.normalVel;
    auto keCell         = s.keCell;
    auto velDivCell     = s.velDivCell;

    Kokkos::parallel_for(
        "computeKineticAuxForBottomDrag", TeamPol(s.nCells, OMEGA_TEAMSIZE),
        KOKKOS_LAMBDA(const TeamMem &team) {
            const int c      = team.league_rank();
            const int nEdges = nEdgesOnCell(c);
            const Scalar invArea =
                OMEGA::VertMixXp::kineticAuxInvArea<Scalar>(areaCell(c));
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, NVERT), [&](const int k) {
                Scalar keTmp(0.0f);
                Scalar divTmp(0.0f);
                for (int j = 0; j < nEdges; ++j) {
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

// Omega baseline FP64 KineticAuxVars::computeVarsOnCell (VertMix.cpp L1155-1162)
// Uses TeamScratch<double>(2 * NVERT) and loops J outside parallelForInner.
static void launch_omega_baseline_kinetic_aux(const MeshState &s,
                                              View2DD outKE, View2DD outDiv) {
    auto nEdgesOnCell   = s.nEdgesOnCell;
    auto edgesOnCell    = s.edgesOnCell;
    auto edgeSignOnCell = s.edgeSignOnCell;
    auto areaCell       = s.areaCell;
    auto dcEdge         = s.dcEdge;
    auto dvEdge         = s.dvEdge;
    auto normalVel      = s.normalVel;

    const size_t shmem = 2 * Scratch1DD::shmem_size(NVERT);
    TeamPol pol(s.nCells, OMEGA_TEAMSIZE);
    pol.set_scratch_size(0, Kokkos::PerTeam(shmem));

    Kokkos::parallel_for(
        "OmegaBaseline_KineticAux", pol, KOKKOS_LAMBDA(const TeamMem &team) {
            const int c          = team.league_rank();
            const double invArea = 1.0 / areaCell(c);
            Scratch1DD keTmp(team.team_scratch(0), NVERT);
            Scratch1DD divTmp(team.team_scratch(0), NVERT);

            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, NVERT), [&](const int k) {
                keTmp(k)  = 0.0;
                divTmp(k) = 0.0;
            });

            const int nEdges = nEdgesOnCell(c);
            for (int j = 0; j < nEdges; ++j) {
                const int je        = edgesOnCell(c, j);
                const double areaE  = 0.5 * dvEdge(je) * dcEdge(je);
                const double dv     = dvEdge(je);
                const double sgn    = edgeSignOnCell(c, j);
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, NVERT), [&](const int k) {
                    const double v = normalVel(je, k);
                    keTmp(k) += areaE * 0.5 * invArea * v * v;
                    divTmp(k) -= dv * invArea * sgn * v;
                });
            }

            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, NVERT), [&](const int k) {
                outKE(c, k)  = keTmp(k);
                outDiv(c, k) = divTmp(k);
            });
        });
}

// Omega baseline FP64 TangentialReconOnEdge (VertMix.cpp L1136-1145)
static void launch_omega_baseline_tan_recon(const MeshState &s, View2DD outTan) {
    auto nEdgesOnEdge  = s.nEdgesOnEdge;
    auto edgesOnEdge   = s.edgesOnEdge;
    auto weightsOnEdge = s.weightsOnEdge;
    auto normalVel     = s.normalVel;

    Kokkos::parallel_for(
        "OmegaBaseline_TanRecon", TeamPol(s.nEdges, OMEGA_TEAMSIZE),
        KOKKOS_LAMBDA(const TeamMem &team) {
            const int e      = team.league_rank();
            const int nEdges = nEdgesOnEdge(e);
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, NVERT), [&](const int k) {
                double acc = 0.0;
                for (int j = 0; j < nEdges; ++j) {
                    acc += weightsOnEdge(e, j) * normalVel(edgesOnEdge(e, j), k);
                }
                outTan(e, k) = acc;
            });
        });
}

static double compare_linf(const View2DD &a, const View2DD &b, int nCols) {
    double max_abs = 0.0, max_ref = 0.0;
    const long tot = static_cast<long>(nCols) * NVERT;
    Kokkos::parallel_reduce(
        "cmp_abs", Kokkos::RangePolicy<long>(0, tot),
        KOKKOS_LAMBDA(const long idx, double &m) {
            const int c    = static_cast<int>(idx / NVERT);
            const int k    = static_cast<int>(idx % NVERT);
            const double d = ::fabs(a(c, k) - b(c, k));
            if (d > m) m = d;
        },
        Kokkos::Max<double>(max_abs));
    Kokkos::parallel_reduce(
        "cmp_ref", Kokkos::RangePolicy<long>(0, tot),
        KOKKOS_LAMBDA(const long idx, double &m) {
            const int c    = static_cast<int>(idx / NVERT);
            const int k    = static_cast<int>(idx % NVERT);
            const double r = ::fabs(b(c, k));
            if (r > m) m = r;
        },
        Kokkos::Max<double>(max_ref));
    return max_ref > 0.0 ? max_abs / max_ref : 0.0;
}

template <class Fn>
static std::pair<double, double> time_fn(Fn &&fn, int reps) {
    for (int w = 0; w < 3; ++w) fn();
    Kokkos::fence();
    std::vector<double> t(reps);
    for (int r = 0; r < reps; ++r) {
        Kokkos::fence();
        Kokkos::Timer tm;
        fn();
        Kokkos::fence();
        t[r] = tm.seconds();
    }
    std::sort(t.begin(), t.end());
    double med = 0.5 * (t[(reps - 1) / 2] + t[reps / 2]);
    return {med, t[0]};
}

template <class Scalar>
static void run_variant(const char *name, const MeshState &s, int reps,
                        const View2DD &refTan, const View2DD &refKE,
                        const View2DD &refDiv, bool do_acc) {
    const long N = static_cast<long>(s.nCells) * NVERT;

    // Combined VertMixImplicit (both launches)
    auto [med, mn] = time_fn(
        [&]() {
            launch_tan_recon<Scalar>(s);
            launch_kinetic_aux_bottom_drag<Scalar>(s);
        },
        reps);

    if (do_acc) {
        double dt = compare_linf(s.tanVel, refTan, s.nEdges);
        double dk = compare_linf(s.keCell, refKE, s.nCells);
        double dd = compare_linf(s.velDivCell, refDiv, s.nCells);
        double dm = std::max({dt, dk, dd});
        printf("ACC variant=%s N=%ld max_rel_tan=%.3e max_rel_ke=%.3e max_rel_div=%.3e max_rel_all=%.3e\n",
               name, N, dt, dk, dd, dm);
    }

    // Per-piece timings
    auto [med_tan, mn_tan] = time_fn([&]() { launch_tan_recon<Scalar>(s); }, reps);
    auto [med_kin, mn_kin] =
        time_fn([&]() { launch_kinetic_aux_bottom_drag<Scalar>(s); }, reps);

    double sum_tan = 0.0, sum_cell = 0.0;
    auto tanVel     = s.tanVel;
    auto keCell     = s.keCell;
    auto velDivCell = s.velDivCell;
    Kokkos::parallel_reduce(
        "ck_tan", Kokkos::RangePolicy<long>(0, static_cast<long>(s.nEdges) * NVERT),
        KOKKOS_LAMBDA(const long idx, double &acc) {
            acc += tanVel(static_cast<int>(idx / NVERT), static_cast<int>(idx % NVERT));
        },
        sum_tan);
    Kokkos::parallel_reduce(
        "ck_cell", Kokkos::RangePolicy<long>(0, N),
        KOKKOS_LAMBDA(const long idx, double &acc) {
            const int c = static_cast<int>(idx / NVERT);
            const int k = static_cast<int>(idx % NVERT);
            acc += keCell(c, k) + velDivCell(c, k);
        },
        sum_cell);

    printf("RESULT variant=%s N=%ld reps=%d med_ms=%.5f min_ms=%.5f "
           "med_ns_per_pt=%.5f min_ns_per_pt=%.5f checksum=%.10e\n",
           name, N, reps, med * 1e3, mn * 1e3, med * 1e9 / N, mn * 1e9 / N,
           sum_tan + sum_cell);
    printf("PIECE piece=tan_recon variant=%s N=%ld reps=%d med_ms=%.5f min_ms=%.5f\n",
           name, N, reps, med_tan * 1e3, mn_tan * 1e3);
    printf("PIECE piece=kinetic_aux_bottom_drag variant=%s N=%ld reps=%d med_ms=%.5f min_ms=%.5f\n",
           name, N, reps, med_kin * 1e3, mn_kin * 1e3);
}

int main(int argc, char **argv) {
    Kokkos::initialize(argc, argv);
    {
        bool useRegular      = false;
        double edgeRatio     = QU240_EDGE_RATIO;
        const char *meshPath = "/vast/projects/pepper_hep/rbarik_omega_run/vertmix_micro_mesh.bin";
        std::vector<const char *> pos;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--regular") == 0) {
                useRegular = true;
            } else if (std::strcmp(argv[i], "--edge-ratio") == 0 && i + 1 < argc) {
                useRegular = true;
                edgeRatio  = std::atof(argv[++i]);
            } else {
                pos.push_back(argv[i]);
            }
        }

        const long targetN = pos.size() > 0 ? std::atol(pos[0]) : 1000000L;
        const int reps     = pos.size() > 1 ? std::atoi(pos[1]) : 20;
        const int do_acc   = pos.size() > 2 ? std::atoi(pos[2]) : 1;
        if (pos.size() > 3) {
            if (useRegular) {
                edgeRatio = std::atof(pos[3]);
            } else if (std::strcmp(pos[3], "regular") == 0) {
                useRegular = true;
            } else {
                meshPath = pos[3];
            }
        }

        const int nCells =
            static_cast<int>(std::llround(static_cast<double>(targetN) / NVERT));
        const long N = static_cast<long>(nCells) * NVERT;

        MeshState s;
        if (useRegular) {
            s = build_state_regular(nCells, edgeRatio);
        } else {
            BaseMesh bm = load_base_mesh(meshPath);
            s           = build_state(bm, nCells);
        }

        printf("execution space: %s  device: %s  mode=%s  nCells=%d  nEdges=%d  layers=%d  N=%ld\n",
               Kokkos::DefaultExecutionSpace::name(),
               Kokkos::DefaultExecutionSpace().cuda_device_prop().name,
               useRegular ? "regular" : "qu240",
               s.nCells, s.nEdges, NVERT, N);

        View2DD refTan, refKE, refDiv;
        if (do_acc) {
            refTan = View2DD("refTan", s.nEdges, NVERT);
            refKE  = View2DD("refKE", s.nCells, NVERT);
            refDiv = View2DD("refDiv", s.nCells, NVERT);
            launch_omega_baseline_tan_recon(s, refTan);
            launch_omega_baseline_kinetic_aux(s, refKE, refDiv);
            Kokkos::fence();
        }

        // Diagnostic: time Omega's exact TeamScratch baseline FP64 path
        {
            View2DD tmpTan("tmpTan", s.nEdges, NVERT);
            View2DD tmpKE("tmpKE", s.nCells, NVERT);
            View2DD tmpDiv("tmpDiv", s.nCells, NVERT);
            auto [med_b, mn_b] = time_fn(
                [&]() {
                    launch_omega_baseline_tan_recon(s, tmpTan);
                    launch_omega_baseline_kinetic_aux(s, tmpKE, tmpDiv);
                },
                reps);
            auto [med_bk, mn_bk] = time_fn(
                [&]() { launch_omega_baseline_kinetic_aux(s, tmpKE, tmpDiv); }, reps);
            printf("DIAG variant=omega_baseline_scratch N=%ld total_med_ms=%.5f "
                   "kinetic_aux_med_ms=%.5f\n",
                   N, med_b * 1e3, med_bk * 1e3);
        }

        run_variant<double>("double", s, reps, refTan, refKE, refDiv, do_acc);
        if (do_acc) {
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
