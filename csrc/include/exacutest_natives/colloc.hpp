// CAR2 and ORBIT2: the external COLLOC, the defect of one equation of dX/dT = sys(X, U, T, Q)
// at the midpoint of an interval (Hermite-Simpson). Port of ExaCUTEst's `colloc`, `CarODE`
// and `OrbitODE` (src/native/COLLOC.jl), in the Fortran's association order.
#pragma once

#include "dual.hpp"

namespace exn {

// CAR2: a point mass under force u with linear friction, rescaled by the free time q.
struct CarSys {
    static constexpr int NX = 4, NU = 2;
    double fric;
    template <class T>
    EXN_HD void operator()(const T *x, const T *u, double /*t*/, const T &q, T *f) const {
        f[0] = q * x[2];
        f[1] = q * x[3];
        f[2] = q * (u[0] - fric * x[2]);
        f[3] = q * (u[1] - fric * x[3]);
    }
};

// ORBIT2: inverse-square gravity and thrust u, propellant burning linearly; constants
// (hm, hv, hg, hf, p32) as ExaCUTEst's orbit2_ode computes them.
struct OrbitSys {
    static constexpr int NX = 6, NU = 3;
    double hm, hv, hg, hf, p32;
    template <class T>
    EXN_HD void operator()(const T *x, const T *u, double t, const T &q, T *f) const {
        T mt = hm * t * q;
        T m = 1.0 - mt;
        T ss = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
        T r = epow(ss, p32);
        f[0] = hv * q * x[3];
        f[1] = hv * q * x[4];
        f[2] = hv * q * x[5];
        f[3] = q * (-hg * x[0] / r - hf * u[0] / m);
        f[4] = q * (-hg * x[1] / r - hf * u[1] / m);
        f[5] = q * (-hg * x[2] / r - hf * u[2] / m);
    }
};

// z = (x[NX], xp[NX], u[NU], q); id is the 1-based equation index.
template <class S, class T>
EXN_HD inline T colloc(const S &sys, const T *z, double t, double t1, int id) {
    constexpr int NX = S::NX, NU = S::NU;
    const T *x = z, *xp = z + NX, *u = z + 2 * NX;
    const T &q = z[2 * NX + NU];
    double tor = t1 - t;
    double c1 = tor / 8.0;
    double c2 = 3.0 / (tor + tor);
    double tc = (t1 + t) / 2.0;
    T f[NX], fp[NX], xc[NX], fc[NX];
    sys(x, u, t, q, f);
    sys(xp, u, t1, q, fp);
    for (int j = 0; j < NX; ++j) xc[j] = (x[j] + xp[j]) / 2.0 + c1 * (f[j] - fp[j]);
    sys(xc, u, tc, q, fc);
    T fcpred = c2 * (xp[id - 1] - x[id - 1]) - (f[id - 1] + fp[id - 1]) / 4.0;
    return fcpred - fc[id - 1];
}

}  // namespace exn
