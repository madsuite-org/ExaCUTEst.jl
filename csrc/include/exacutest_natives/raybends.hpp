// RAYBENDS and BLEACHNG. Ports of ExaCUTEst's `raybends_time` and `bleachng_conc`
// (src/native/RAYBENDS.jl).
#pragma once

#include "dual.hpp"

namespace exn {

// ── RAYBENDS: twice the travel time along one spline segment, 8 variables (X1..X4, Z1..Z4) ──
constexpr int RB_K = 8, RB_M = 10;

struct RaybendsTable {
    double q[RB_M + 1][4];   // beta-spline basis at t_k = 0.1 (k - 1)
    double dxd[RB_M][3];     // q_i(t_{k+1}) - q_i(t_k), i = 2, 3, 4
    double cz;               // slowness coefficient
};

// The Fortran's four bare constants, rounded through float when single (CUTEst's reading);
// operation order statement by statement.
EXN_HD inline void raybends_table(RaybendsTable *tab, bool single) {
    auto cv = [single](double c) { return single ? (double)(float)c : c; };
    double c1 = cv(0.166666667), c2 = cv(0.666666667), c3 = cv(0.1666667), half = 0.5;
    tab->cz = cv(0.01);
    for (int k = 0; k <= RB_M; ++k) {
        double x = 1.0 / 10.0 * (double)k;
        double x3 = (x * x) * x;
        tab->q[k][0] = (c1 - half * x) + (half * x) * x - c3 * x3;
        tab->q[k][1] = (c2 - x * x) + half * x3;
        tab->q[k][2] = ((c1 + half * x) + (half * x) * x) - half * x3;
        tab->q[k][3] = c1 * x3;
    }
    for (int k = 0; k < RB_M; ++k)
        for (int i = 0; i < 3; ++i) tab->dxd[k][i] = tab->q[k + 1][i + 1] - tab->q[k][i + 1];
}

template <class T>
EXN_HD inline T raybends_time(const T *v, const RaybendsTable &tab) {
    const T &x1 = v[0], &x2 = v[1], &x3 = v[2], &x4 = v[3], &z1 = v[4], &z2 = v[5], &z3 = v[6], &z4 = v[7];
    T u2 = x2 - x1, u3 = x3 - x1, u4 = x4 - x1;
    T zk = z1 * tab.q[0][0] + z2 * tab.q[0][1] + z3 * tab.q[0][2] + z4 * tab.q[0][3];
    T ck = 1.0 + tab.cz * zk;
    T f(0.0);
    for (int k = 0; k < RB_M; ++k) {
        const double *qn = tab.q[k + 1];
        T zn = z1 * qn[0] + z2 * qn[1] + z3 * qn[2] + z4 * qn[3];
        T cn = 1.0 + tab.cz * zn;
        const double *d = tab.dxd[k];
        T dx = u2 * d[0] + u3 * d[1] + u4 * d[2];
        T dz = zn - zk;
        f = f + (1.0 / ck + 1.0 / cn) * esqrt(dx * dx + dz * dz);
        zk = zn;
        ck = cn;
    }
    return f;
}

// ── BLEACHNG: ozone concentration at one observation, 5 variables, 5 parameters ──────────
constexpr int BL_K = 5;
constexpr double DBL_EPS = 2.220446049250313e-16;

// expm1(u)/u, by its Taylor series where u^2 < eps (the removable singularity at u = 0).
template <class T>
EXN_HD inline T bleachng_phi(const T &u) {
    double up = primal(u);
    if (up * up < DBL_EPS) return 1.0 + u * (1.0 / 2.0 + u * (1.0 / 6.0 + u * (1.0 / 24.0)));
    return eexpm1(u) / u;
}

// v = (kLa, CO3g0, CO3l0, QIN, CO3IN), p = (VOLGAS, VOLLIQ, H, T, SEL); SEL blends gas (0) and liquid (1).
template <class T>
EXN_HD inline T bleachng_conc(const T *v, const double *p) {
    const T &kla = v[0], &cg0 = v[1], &cl0 = v[2], &qin = v[3], &cin = v[4];
    double volgas = p[0], volliq = p[1], h = p[2], t = p[3], sel = p[4];
    T a = qin / volgas;
    T l = h * cin;
    T ekt = eexp(-kla * t);
    T y2 = l + (cl0 - l) * ekt;
    T d = l - cl0;
    T cc = kla * volliq * d / volgas;
    T eat = eexp(-a * t);
    T y1 = cin + (cg0 - cin) * eat - cc * t * eat * bleachng_phi((a - kla) * t);
    return y1 + sel * (y2 - y1);
}

}  // namespace exn
