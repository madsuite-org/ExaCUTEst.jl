// BA-L*: bundle-adjustment reprojection, the external Fortran of the BA-L* SIF files.
// Port of ExaCUTEst's `ba_residual` (src/native/BA.jl), operation for operation, so the
// two agree to rounding. One observation has 12 elemental variables, in SIF order:
// RX RY RZ (rotation), X Y Z (point), TX TY TZ (translation), KA KB (distortion), F.
#pragma once

#include "dual.hpp"

namespace exn {

// The projected pixel coordinate; yres = 0 selects x, 1 selects y (a blend, not a branch).
template <class T>
EXN_HD inline T ba_residual(const T *v, double yres, bool rodrigues) {
    const T &rx = v[0], &ry = v[1], &rz = v[2];
    const T &px = v[3], &py = v[4], &pz = v[5];
    const T &tx = v[6], &ty = v[7], &tz = v[8];
    const T &k1 = v[9], &k2 = v[10], &fl = v[11];
    T tt = rx * rx + ry * ry + rz * rz;
    T t = esqrt(tt);
    T ct = ecos(t), st = esin(t);
    T it = 1.0 / t;
    T ex = rx * it, ey = ry * it, ez = rz * it;
    T pp = (ex * px + ey * py + ez * pz) * (1.0 - ct);
    T cx = px * ct + (ey * pz - ez * py) * st + ex * pp;
    T cy = py * ct + (ez * px - ex * pz) * st + (rodrigues ? ey : ex) * pp;
    T cz = pz * ct + (ex * py - ey * px) * st + ez * pp;
    cx = cx + tx;
    cy = cy + ty;
    cz = cz + tz;
    T icz = 1.0 / cz;
    T dx = -cx * icz;
    T dy = -cy * icz;
    T cc = dx * dx + dy * dy;
    T d = 1.0 + k1 * cc + k2 * cc * cc;
    return fl * d * (dx + yres * (dy - dx));
}

constexpr int BA_K = 12;              // elemental variables per observation
constexpr int BA_NH = BA_K * (BA_K + 1) / 2;   // lower-triangle Hessian entries per observation

// One observation's value, gradient (12) and lower-triangle Hessian (78, row-major over
// a = 1..12, b = 1..a, the order ExaCUTEst declares).
EXN_HD inline double ba_val(const double *v, double yres, bool rod) { return ba_residual(v, yres, rod); }

EXN_HD inline double ba_valgrad(const double *v, double yres, bool rod, double *g) {
    Dual<double, BA_K> vd[BA_K];
    seed1<BA_K>(v, vd);
    Dual<double, BA_K> r = ba_residual(vd, yres, rod);
    for (int a = 0; a < BA_K; ++a) g[a] = r.d[a];
    return r.v;
}

EXN_HD inline double ba_valgradhess(const double *v, double yres, bool rod, double *g, double *h) {
    using D1 = Dual<double, BA_K>;
    Dual<D1, BA_K> vd[BA_K];
    seed2<BA_K>(v, vd);
    Dual<D1, BA_K> r = ba_residual(vd, yres, rod);
    for (int a = 0; a < BA_K; ++a) g[a] = r.v.d[a];
    int p = 0;
    for (int a = 0; a < BA_K; ++a)
        for (int b = 0; b <= a; ++b) h[p++] = r.d[a].d[b];
    return r.v.v;
}

}  // namespace exn
