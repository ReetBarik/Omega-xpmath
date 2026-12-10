// TEOS-10 specific volume AND its three analytic first derivatives, templated on T.
// Operation order copied from Omega Eos.h (Teos10Eos): calcPCoeffsDTt, calcPCoeffsDSs,
// calcDeltaDeriv, calcDeltaDPp, calcRefProfileDPp, calcSpecVolAndDerivsAtPoint.
// Builds on gpu_bench/teos10_dev.hpp (SV only). The including TU must define TEOS_HD,
// declare teos::xsqrt<T> and teos::cst<T>(double) before including.
#pragma once
#include "../gpu_bench/teos10_dev.hpp"
#include "teos10_ab_coeffs.inc"
namespace teos {
template <class T> TEOS_HD T cst(double d);

template <class T> struct Teos10Full : Teos10D<T> {
#define X(n, s) T n;
    TEOS10_A_COEFFS(X)
    TEOS10_B_COEFFS(X)
#undef X
    static constexpr int kCountAB = 0
#define X(n, s) + 1
        TEOS10_A_COEFFS(X) TEOS10_B_COEFFS(X)
#undef X
        ;
    static constexpr int kCountAll = Teos10D<T>::kCount + kCountAB;
    // mk(index, decimal-string); indices continue after Teos10D::kCount
    template <class MK> void load(MK mk) {
        Teos10D<T>::load(mk);
        int k = Teos10D<T>::kCount;
#define X(n, s) n = mk(k++, s);
        TEOS10_A_COEFFS(X)
        TEOS10_B_COEFFS(X)
#undef X
    }

    TEOS_HD void calcPCoeffsDTt(T (&D)[5], T Ss, T Tt) const {
        D[4] = A004;
        D[3] = A013 * Tt + A103 * Ss + A003;
        D[2] = ((A032 * Tt + A122 * Ss + A022) * Tt + (A212 * Ss + A112) * Ss + A012) * Tt +
               ((A302 * Ss + A202) * Ss + A102) * Ss + A002;
        D[1] = (((A041 * Tt + A131 * Ss + A031) * Tt + (A221 * Ss + A121) * Ss + A021) * Tt +
                ((A311 * Ss + A211) * Ss + A111) * Ss + A011) * Tt +
               (((A401 * Ss + A301) * Ss + A201) * Ss + A101) * Ss + A001;
        D[0] = ((((A050 * Tt + A140 * Ss + A040) * Tt + (A230 * Ss + A130) * Ss + A030) * Tt +
                 ((A320 * Ss + A220) * Ss + A120) * Ss + A020) * Tt +
                (((A410 * Ss + A310) * Ss + A210) * Ss + A110) * Ss + A010) * Tt +
               ((((A500 * Ss + A400) * Ss + A300) * Ss + A200) * Ss + A100) * Ss + A000;
    }
    TEOS_HD void calcPCoeffsDSs(T (&D)[5], T Ss, T Tt) const {
        D[4] = B004;
        D[3] = B013 * Tt + B103 * Ss + B003;
        D[2] = ((B032 * Tt + B122 * Ss + B022) * Tt + (B212 * Ss + B112) * Ss + B012) * Tt +
               ((B302 * Ss + B202) * Ss + B102) * Ss + B002;
        D[1] = (((B041 * Tt + B131 * Ss + B031) * Tt + (B221 * Ss + B121) * Ss + B021) * Tt +
                ((B311 * Ss + B211) * Ss + B111) * Ss + B011) * Tt +
               (((B401 * Ss + B301) * Ss + B201) * Ss + B101) * Ss + B001;
        D[0] = ((((B050 * Tt + B140 * Ss + B040) * Tt + (B230 * Ss + B130) * Ss + B030) * Tt +
                 ((B320 * Ss + B220) * Ss + B120) * Ss + B020) * Tt +
                (((B410 * Ss + B310) * Ss + B210) * Ss + B110) * Ss + B010) * Tt +
               ((((B500 * Ss + B400) * Ss + B300) * Ss + B200) * Ss + B100) * Ss + B000;
    }
    static TEOS_HD T calcDeltaDeriv(const T (&C)[5], T Pp) {
        return (((C[4] * Pp + C[3]) * Pp + C[2]) * Pp + C[1]) * Pp + C[0];
    }
    TEOS_HD T calcDeltaDPp(const T (&C)[6], T Pp) const {
        return (((cst<T>(5.0) * C[5] * Pp + cst<T>(4.0) * C[4]) * Pp + cst<T>(3.0) * C[3]) * Pp +
                cst<T>(2.0) * C[2]) * Pp + C[1];
    }
    TEOS_HD T calcRefProfileDPp(T Pp) const {
        return (((((cst<T>(6.0) * this->V05 * Pp + cst<T>(5.0) * this->V04) * Pp +
                   cst<T>(4.0) * this->V03) * Pp + cst<T>(3.0) * this->V02) * Pp +
                 cst<T>(2.0) * this->V01) * Pp + this->V00);
    }
    // Eos.h calcSpecVolAndDerivsAtPoint
    TEOS_HD void specVolAndDerivs(T Ct, T Sa, T P, T &SV, T &DCt, T &DSa, T &DP) const {
        T c[6], dt[5], ds[5];
        const T Ss = xsqrt<T>((Sa + this->DeltaS) / this->SaNorm);
        const T Tt = Ct / this->CtNorm;
        const T Pp = this->calcNormPressure(P);
        this->calcPCoeffs(c, Ct, Sa);
        calcPCoeffsDTt(dt, Ss, Tt);
        calcPCoeffsDSs(ds, Ss, Tt);
        SV = this->calcRefProfile(Pp) + this->calcDelta(c, Pp);
        DCt = calcDeltaDeriv(dt, Pp) / this->CtNorm;
        DSa = calcDeltaDeriv(ds, Pp) * cst<T>(0.5) / (this->SaNorm * Ss);
        DP = (calcRefProfileDPp(Pp) * this->PNorm + calcDeltaDPp(c, Pp) * this->PNorm) * this->Pa2Db;
    }
};
} // namespace teos
