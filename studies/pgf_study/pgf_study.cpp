// PGF sea-floor-anchor accuracy study.  See README.md.
#include "pgf_core.hpp"
#include <cstring>
#include <string>
#include <vector>
#include <map>
#include <algorithm>
#include <limits>
using namespace pgf;
using xp::DoubleDouble;
using xp::FloatFloat;

static double D(quad x) { return (double)x; }

// max_k |a[k]-b[k]|, in quad
template <class A, class B> static quad maxdiff(const A *a, const B *b, int n) {
    quad m = 0;
    for (int k = 0; k < n; ++k) { quad d = toQuad(a[k]) - toQuad(b[k]); if (d < 0) d = -d; if (d > m) m = d; }
    return m;
}
template <class A> static quad maxabs(const A *a, int n) {
    quad m = 0;
    for (int k = 0; k < n; ++k) { quad d = toQuad(a[k]); if (d < 0) d = -d; if (d > m) m = d; }
    return m;
}

struct Row {
    quad rawAnchor;           // |dZ*| formed at the anchor (T arithmetic input)
    quad anchorRes;           // anchor after cancellation, T build, T arithmetic
    quad anchorResQexact;     // same in quad on exact state (scheme truncation residual)
    int kDeep;
    quad tendQexact;          // max |Tend| of the quad oracle on the exact state
    quad centeredQ;           // max |Centered| on exact state (quad)
    quad Etot, Ein, Earith;   // max-layer abs error of Tend
    quad EinZ, EinP, EinTSE;  // input-rounding attribution (quad arithmetic)
    quad anchorErrArith;      // |anchor_T - anchor_Q| on the same built inputs
    quad anchorErrTot;        // |anchor_T(built) - anchor_Q(exact)|
    // mixed variants: Etot and Earith for each W
    std::vector<std::string> wname;
    std::vector<quad> wTot, wArith, wAnchorErr;
    quad zWide_tot;           // anchor in dd/double with heights stored wider
    quad centeredErr;
};

// Run all evaluations for one case and one type T. mode: 0 = built in T, 1 = round(exact)
template <class T> Row runCase(const Params<double> &pd, int mode) {
    // model constants as T would hold them
    Params<T> p = makeParams<T>(pd.N, (double)(pd.pressBot / 1.0e4), (double)pd.dP, (double)pd.bulge,
                                (double)pd.dThetaCol1, pd.flatFloor, pd.gateThickness);
    Params<quad> pq = cvtParams<quad>(p);
    if (pd.consistent) {   // prescribe the floor depth so the exact anchor residual is zero
        pq.dep1Adj = 0;
        St<quad> S0 = buildState<quad>(pq);
        quad a = scan<quad, quad>(S0, pq.g, pq.dc).anchor;
        pq.dep1Adj = a;                 // exact prescription (quad)
        p.dep1Adj = fromQuad<T>(a);     // what a T-valued BottomGeomDepth can hold
    }
    St<quad> Sx = buildState<quad>(pq);                       // exact state
    St<T> Sb;
    if (mode == 0) Sb = buildState<T>(p);
    else { Sb = cvtSt<T>(Sx); computeSlopes<T>(Sb); }         // each stored field rounded once
    St<quad> Sbq = cvtSt<quad>(Sb);
    computeSlopes<quad>(Sbq);   // quad arithmetic recon on the T-held inputs (as Omega's slopes would be recomputed)
    // note: for the T arithmetic run the slopes are the T-arithmetic ones (in Sb)
    const T gT = p.g, dcT = p.dc;
    const quad gq = pq.g, dcq = pq.dc;
    Row r;
    auto Q0 = scan<quad, quad>(Sx, gq, dcq);
    auto Qb = scan<quad, quad>(Sbq, gq, dcq);
    auto Tt = scan<T, T>(Sb, gT, dcT);
    r.rawAnchor = toQuad(Tt.anchorRaw) < 0 ? -toQuad(Tt.anchorRaw) : toQuad(Tt.anchorRaw);
    r.anchorRes = toQuad(Tt.anchor);
    r.anchorResQexact = Q0.anchor;
    r.kDeep = Tt.kDeep;
    r.tendQexact = Q0.maxAbsTend;
    r.Etot = maxdiff(Tt.Tend, Q0.Tend, p.N);
    r.Ein = maxdiff(Qb.Tend, Q0.Tend, p.N);
    r.Earith = maxdiff(Tt.Tend, Qb.Tend, p.N);
    r.anchorErrArith = toQuad(Tt.anchor) - Qb.anchor; if (r.anchorErrArith < 0) r.anchorErrArith = -r.anchorErrArith;
    r.anchorErrTot = toQuad(Tt.anchor) - Q0.anchor; if (r.anchorErrTot < 0) r.anchorErrTot = -r.anchorErrTot;
    // attribution of input rounding (quad arithmetic, groups taken from Sbq)
    int masks[3] = {G_Z, G_P, G_TSE};
    quad *dst[3] = {&r.EinZ, &r.EinP, &r.EinTSE};
    for (int i = 0; i < 3; ++i) {
        St<quad> m = mix(Sx, Sbq, masks[i]);
        computeSlopes<quad>(m);
        auto Qm = scan<quad, quad>(m, gq, dcq);
        *dst[i] = maxdiff(Qm.Tend, Q0.Tend, p.N);
    }
    // centered
    {
        quad c0[MAXN], cT_q[MAXN]; T cT[MAXN];
        centered<quad>(Sx, gq, dcq, c0);
        centered<T>(Sb, gT, dcT, cT);
        for (int k = 0; k < p.N; ++k) cT_q[k] = toQuad(cT[k]);
        r.centeredQ = maxabs(c0, p.N);
        r.centeredErr = maxdiff(cT_q, c0, p.N);
    }
    // mixed-anchor variants
    auto addW = [&](const char *name, auto wtag, bool zwide) {  // zwide unused (kept false)
        using W = decltype(wtag);
        auto M = scan<T, W>(Sb, gT, dcT, zwide ? &Sx : nullptr);
        std::string nm = name;
        quad e1 = maxdiff(M.Tend, Q0.Tend, p.N), e2 = maxdiff(M.Tend, Qb.Tend, p.N);
        quad ea = toQuad(M.anchor) - Qb.anchor; if (ea < 0) ea = -ea;
        r.wname.push_back(nm); r.wTot.push_back(e1); r.wArith.push_back(e2); r.wAnchorErr.push_back(ea);
    };
    if constexpr (std::is_same<T, double>::value) {
        addW("dd", DoubleDouble(), false);
        addW("quad", quad(), false);
    } else if constexpr (std::is_same<T, float>::value) {
        addW("double", double(), false);
        addW("ff", FloatFloat(), false);
        addW("dd", DoubleDouble(), false);
        addW("quad", quad(), false);
    }
    return r;
}

static Params<double> caseParams(int N, double depth, double gradMperKm, double dTheta) {
    const double dc = 4000.0;
    double stepM = gradMperKm * dc / 1000.0;
    return makeParams<double>(N, depth, stepM * 1.0e4, 0.0, dTheta, false, false);
}

static const char *tname(const float *) { return "float"; }
static const char *tname(const double *) { return "double"; }

static void printRow(const char *tn, double depth, double grad, const Row &r, double dc, double g) {
    auto h = [&](quad e) { return D(e * dc / g); };  // height-equivalent error in m
    printf("%-6s %6.0f %6.1f | %9.3e %9.3e %9.3e | %9.3e %9.3e %9.3e | %9.3e %9.3e %9.3e | %9.3e %9.3e\n", tn,
           depth, grad, D(r.rawAnchor), D(r.anchorRes), D(r.anchorResQexact), D(r.Etot), D(r.Ein), D(r.Earith),
           D(r.EinZ), D(r.EinP), D(r.EinTSE), D(r.centeredQ), h(r.Etot));
}


// ---- exactness gate (PGradTest.cpp testExactnessAndGuards, group one) --------
template <class T> struct GateOut { quad fv, cen, scaledTend, scaledDZ, cancel, maxDZ; };
template <class T> static GateOut<T> runGate(const Params<double> &spec) {
    Params<T> p = makeParams<T>(spec.N, (double)(spec.pressBot / 1.0e4), (double)spec.dP, (double)spec.bulge,
                                (double)spec.dThetaCol1, spec.flatFloor, spec.gateThickness);
    St<T> s = buildState<T>(p);
    auto o = scan<T, T>(s, p.g, p.dc);
    T cen[MAXN]; centered<T>(s, p.g, p.dc, cen);
    GateOut<T> r;
    r.fv = o.maxAbsTend; r.cen = maxabs(cen, p.N);
    quad cancel = 0;
    for (int c = 0; c < 2; ++c) for (int k = 0; k < p.N; ++k) {
        quad v = (xabs(toQuad(s.DCt[c][k]) * toQuad(s.Tm[c][k])) + xabs(toQuad(s.DSa[c][k]) * toQuad(s.Sm[c][k]))) *
                 toQuad(p.pressBot) / toQuad(p.g);
        if (v > cancel) cancel = v;
    }
    const quad eps = (quad)std::numeric_limits<T>::epsilon();
    r.cancel = cancel; r.maxDZ = o.maxAbsDZ;
    r.scaledTend = r.fv / (eps * toQuad(p.g) * cancel / toQuad(p.dc));
    r.scaledDZ = o.maxAbsDZ / (eps * cancel);
    return r;
}
template <> struct GateOut<quad> { quad fv, cen, scaledTend, scaledDZ, cancel, maxDZ; };
static GateOut<quad> runGateQ(const Params<double> &spec) {
    Params<quad> p = cvtParams<quad>(makeParams<double>(spec.N, (double)(spec.pressBot / 1.0e4), (double)spec.dP, (double)spec.bulge,
                                (double)spec.dThetaCol1, spec.flatFloor, spec.gateThickness));
    St<quad> s = buildState<quad>(p);
    auto o = scan<quad, quad>(s, p.g, p.dc);
    quad cen[MAXN]; centered<quad>(s, p.g, p.dc, cen);
    GateOut<quad> r; r.fv = o.maxAbsTend; r.cen = maxabs(cen, p.N); r.maxDZ = o.maxAbsDZ; r.cancel = 0; r.scaledTend = r.scaledDZ = 0;
    return r;
}



int main(int argc, char **argv) {
    const int N = 32;
    const double dc = 4000.0, g = 9.80665;
    int mode = 0;
    for (int i = 1; i < argc; ++i) if (!strcmp(argv[i], "--round")) mode = 1;
    printf("# state mode: %s\n", mode == 0 ? "BUILT in T (VertCoord/PGradTest arithmetic in T)" : "ROUNDED once from exact quad state");

    // ------------------------------------------------------------------ A: reproduce doc
    for (int cons = 0; cons < 2; ++cons) {
        printf("\n## A%d. Doc anchor numbers: depth 4000 m, DC 4 km, N=32, resting state, %s\n", cons,
               cons == 0 ? "NATURAL floors (bathymetry = each column's own midpoint-rule sum, as PGradTest setupSlopingFloorState)"
                         : "CONSISTENT floors (column-1 floor depth prescribed so the exact-arithmetic anchor residual is 0)");
        printf("%-9s %-9s %-5s | %-10s | %-13s %-13s %-13s | %-13s\n", "grad m/km", "floor dP", "kDeep", "|dZ*| m", "resid dbl", "resid float",
               "resid quad", "dbl-quad(abs)");
        for (double grad : {1.0, 5.0, 25.0, 100.0, 200.0}) {
            auto pd = caseParams(N, 4000.0, grad, 0.0);
            pd.consistent = cons;
            Row rd = runCase<double>(pd, mode), rf = runCase<float>(pd, mode);
            printf("%-9.1f %-9.3g %-5d | %-10.5g | %-13.4e %-13.4e %-13.4e | %-13.3e\n", grad, pd.dP, rd.kDeep, D(rd.rawAnchor), D(rd.anchorRes),
                   D(rf.anchorRes), D(rd.anchorResQexact), D(rd.anchorErrTot));
        }
    }

    // ------------------------------------------------------------------ B: gradient sweep at 4000 m
    for (int bar = 0; bar < 2; ++bar) {
        double dth = bar == 0 ? 0.0 : 0.01;
        printf("\n## B%d. Floor-gradient sweep, depth 4000 m, %s\n", bar,
               bar == 0 ? "resting state (profile linear in p, same in both columns)" : "baroclinic: column 1 warmer by 0.01 K at fixed pressure");
        printf("cols: type depth grad | |dZ*| anchorT anchorQ(exact) | Etot Ein Earith | EinZ EinP EinTSE | max|Tend_Q| err_height_m\n");
        for (double grad : {1.0, 5.0, 25.0, 100.0, 200.0}) {
            auto pd = caseParams(N, 4000.0, grad, dth);
            Row rf = runCase<float>(pd, mode);
            Row rd = runCase<double>(pd, mode);
            printRow("float", 4000, grad, rf, dc, g);
            printRow("double", 4000, grad, rd, dc, g);
            printf("        Centered: max|Cen_Q| = %.3e, float err = %.3e, double err = %.3e\n", D(rf.centeredQ), D(rf.centeredErr), D(rd.centeredErr));
        }
    }

    // ------------------------------------------------------------------ C: depth sweep
    printf("\n## C. Depth sweep (resting), N=32 equal-pressure layers\n");
    printf("cols: type depth grad | |dZ*| anchorT anchorQ(exact) | Etot Ein Earith | EinZ EinP EinTSE | max|Cen_Q| err_height_m\n");
    for (double grad : {1.0, 5.0, 25.0, 100.0}) {
        for (double depth : {200.0, 500.0, 1000.0, 2000.0, 3000.0, 4000.0, 5000.0}) {
            if (grad * 4.0 > 0.25 * depth) continue;   // floor step must be < 25% of depth
            auto pd = caseParams(N, depth, grad, 0.0);
            Row rf = runCase<float>(pd, mode);
            Row rd = runCase<double>(pd, mode);
            printRow("float", depth, grad, rf, dc, g);
            printRow("double", depth, grad, rd, dc, g);
        }
    }

    // ------------------------------------------------------------------ D: mixed anchor
    for (int bar = 0; bar < 2; ++bar) {
        double dth = bar == 0 ? 0.0 : 0.01;
        printf("\n## D%d. Mixed-anchor variants (%s), depth 4000 m. err = max|Tend| error [m/s2]; 'tot' vs exact quad, 'arith' vs quad on the same T inputs\n",
               bar, bar == 0 ? "resting" : "baroclinic 0.01K");
        printf("%-6s %6s %-10s | %-10s %-10s %-10s\n", "type", "grad", "anchor-in", "tot", "arith", "anchorErr[m]");
        for (double grad : {1.0, 5.0, 25.0, 100.0, 200.0}) {
            auto pd = caseParams(N, 4000.0, grad, dth);
            auto pr = [&](const char *tn, const Row &r) {
                printf("%-6s %6.1f %-10s | %-10.3e %-10.3e %-10.3e\n", tn, grad, "T", D(r.Etot), D(r.Earith), D(r.anchorErrArith));
                for (size_t i = 0; i < r.wname.size(); ++i)
                    printf("%-6s %6.1f %-10s | %-10.3e %-10.3e %-10.3e\n", tn, grad, r.wname[i].c_str(), D(r.wTot[i]), D(r.wArith[i]), D(r.wAnchorErr[i]));
            };
            pr("float", runCase<float>(pd, mode));
            pr("double", runCase<double>(pd, mode));
        }
    }

    // ------------------------------------------------------------------ F: statistics over jittered depth
    printf("\n## F. Statistics over 64 jittered depths (base depth x [0.95,1.05]); median / max of max-layer |Tend| error [m/s2]\n");
    printf("%-6s %6s %6s | %-19s %-19s %-19s | %-19s %-19s %-19s\n", "type", "depth", "grad", "Etot med/max", "Ein med/max", "Earith med/max",
           "EinZ med/max", "EinP med/max", "EinTSE med/max");
    struct Stat { std::vector<double> tot, in, ar, z, p, tse, wtot, war; };
    for (double base : {500.0, 1000.0, 2000.0, 4000.0, 5000.0}) {
        for (double grad : {1.0, 25.0, 100.0, 200.0}) {
            if (grad * 4.0 > 0.25 * base) continue;
            Stat sf, sd;
            unsigned long long lcg = 88172645463325252ULL;
            for (int j = 0; j < 64; ++j) {
                lcg = lcg * 6364136223846793005ULL + 1442695040888963407ULL;
                double u = (double)(lcg >> 11) / 9007199254740992.0;
                auto pd = caseParams(N, base * (0.95 + 0.1 * u), grad, 0.0);
                Row rf = runCase<float>(pd, mode), rd = runCase<double>(pd, mode);
                auto push = [](Stat &s, const Row &r) {
                    s.tot.push_back(D(r.Etot)); s.in.push_back(D(r.Ein)); s.ar.push_back(D(r.Earith));
                    s.z.push_back(D(r.EinZ)); s.p.push_back(D(r.EinP)); s.tse.push_back(D(r.EinTSE));
                };
                push(sf, rf); push(sd, rd);
            }
            auto pr = [&](const char *tn, Stat &s) {
                auto m = [&](std::vector<double> &v, double &mx) { std::vector<double> c = v; std::sort(c.begin(), c.end()); mx = c.back(); return c[c.size() / 2]; };
                double a1, a2, a3, a4, a5, a6;
                double m1 = m(s.tot, a1), m2 = m(s.in, a2), m3 = m(s.ar, a3), m4 = m(s.z, a4), m5 = m(s.p, a5), m6 = m(s.tse, a6);
                printf("%-6s %6.0f %6.1f | %8.2e/%8.2e %8.2e/%8.2e %8.2e/%8.2e | %8.2e/%8.2e %8.2e/%8.2e %8.2e/%8.2e\n", tn, base, grad, m1, a1, m2, a2, m3, a3, m4, a4, m5, a5, m6, a6);
            };
            pr("float", sf); pr("double", sd);
        }
    }
    // mixed-anchor statistics
    printf("\n## F2. Mixed-anchor statistics (same 64 jittered depths, depth 4000, resting): median / max of Earith and Etot\n");
    printf("%-6s %6s %-8s | %-19s %-19s\n", "type", "grad", "anchor", "Etot med/max", "Earith med/max");
    for (double grad : {1.0, 25.0, 100.0, 200.0}) {
        std::map<std::string, std::vector<double>> tot, ar;
        std::map<std::string, std::vector<double>> totd, ard;
        unsigned long long lcg = 88172645463325252ULL;
        for (int j = 0; j < 64; ++j) {
            lcg = lcg * 6364136223846793005ULL + 1442695040888963407ULL;
            double u = (double)(lcg >> 11) / 9007199254740992.0;
            auto pd = caseParams(N, 4000.0 * (0.95 + 0.1 * u), grad, 0.0);
            Row rf = runCase<float>(pd, mode), rd = runCase<double>(pd, mode);
            tot["T"].push_back(D(rf.Etot)); ar["T"].push_back(D(rf.Earith));
            for (size_t i = 0; i < rf.wname.size(); ++i) { tot[rf.wname[i]].push_back(D(rf.wTot[i])); ar[rf.wname[i]].push_back(D(rf.wArith[i])); }
            totd["T"].push_back(D(rd.Etot)); ard["T"].push_back(D(rd.Earith));
            for (size_t i = 0; i < rd.wname.size(); ++i) { totd[rd.wname[i]].push_back(D(rd.wTot[i])); ard[rd.wname[i]].push_back(D(rd.wArith[i])); }
        }
        auto dump = [&](const char *tn, std::map<std::string, std::vector<double>> &t, std::map<std::string, std::vector<double>> &a) {
            for (auto &kv : t) {
                auto c = kv.second; std::sort(c.begin(), c.end());
                auto d = a[kv.first]; std::sort(d.begin(), d.end());
                printf("%-6s %6.1f %-8s | %8.2e/%8.2e %8.2e/%8.2e\n", tn, grad, kv.first.c_str(), c[c.size() / 2], c.back(), d[d.size() / 2], d.back());
            }
        };
        dump("float", tot, ar); dump("double", totd, ard);
    }

    // ------------------------------------------------------------------ E: exactness gate
    printf("\n## E. Exactness gate (PGradTest group one): flat floor 4000 m, both columns same surface/bottom pressure, interface bulge 7.5e6 Pa in column 1\n");
    printf("   (and, for comparison, stepped-floor states of the same code path). Doc: double 3.1e-18, float 3.0e-9; Centered 3.5e-5 (dbl) / 3.4e-5 (flt) m/s2\n");
    printf("%-34s %-7s | %-11s %-11s | %-12s %-12s | %-11s\n", "state", "type", "FV max|T|", "Cen max|T|", "FV [eps units]", "dZ [eps]", "quad FV");
    auto gateSpec = [&](double depth, double stepM, double bulge, bool flat) {
        return makeParams<double>(N, depth, stepM * 1.0e4, bulge, 0.0, flat, bulge != 0.0);
    };
    struct GS { const char *name; Params<double> sp; };
    std::vector<GS> gs = {
        {"gate (flat floor, bulge 7.5e6)", gateSpec(4000.0, 0.0, 7.5e6, true)},
        {"gate+bulge, floor step 4 m", gateSpec(4000.0, 4.0, 7.5e6, false)},
        {"gate+bulge, floor step 100 m", gateSpec(4000.0, 100.0, 7.5e6, false)},
        {"sloping 1 m/km (no bulge)", gateSpec(4000.0, 4.0, 0.0, false)},
        {"sloping 25 m/km (no bulge)", gateSpec(4000.0, 100.0, 0.0, false)},
        {"sloping 200 m/km (no bulge)", gateSpec(4000.0, 800.0, 0.0, false)},
    };
    for (auto &x : gs) {
        auto gq = runGateQ(x.sp);
        auto gd = runGate<double>(x.sp);
        auto gf = runGate<float>(x.sp);
        printf("%-34s %-7s | %-11.3e %-11.3e | %-12.3e %-12.3e | %-11.3e\n", x.name, "double", D(gd.fv), D(gd.cen), D(gd.scaledTend), D(gd.scaledDZ), D(gq.fv));
        printf("%-34s %-7s | %-11.3e %-11.3e | %-12.3e %-12.3e | %-11.3e\n", "", "float", D(gf.fv), D(gf.cen), D(gf.scaledTend), D(gf.scaledDZ), D(gq.fv));
    }
    return 0;
}
