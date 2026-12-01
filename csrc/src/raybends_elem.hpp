// Per-element RAYBENDS and BLEACHNG evaluation over the caller's arrays.
#pragma once
#include <stdint.h>
#include "exacutest_natives/raybends.hpp"

namespace exn {

constexpr int RB_NH = RB_K * (RB_K + 1) / 2;   // 36
constexpr int BL_NH = BL_K * (BL_K + 1) / 2;   // 15

template <int K>
EXN_HD inline void gatherK(const int32_t *idx, int64_t e, const double *x, double *v) {
    for (int k = 0; k < K; ++k) v[k] = x[idx[K * e + k] - 1];
}

// RAYBENDS: w_e * time(x_e)
EXN_HD inline double rb_val_e(const int32_t *idx, const double *w, const RaybendsTable &tab, int64_t e, const double *x) {
    double v[RB_K];
    gatherK<RB_K>(idx, e, x, v);
    return w[e] * raybends_time(v, tab);
}
EXN_HD inline void rb_grad_e(const int32_t *idx, const double *w, const RaybendsTable &tab, int64_t e, const double *x, double *ge) {
    double v[RB_K];
    gatherK<RB_K>(idx, e, x, v);
    Dual<double, RB_K> vd[RB_K];
    seed1<RB_K>(v, vd);
    Dual<double, RB_K> r = raybends_time(vd, tab);
    for (int a = 0; a < RB_K; ++a) ge[a] = w[e] * r.d[a];
}
EXN_HD inline void rb_hess_e(const int32_t *idx, const double *w, const RaybendsTable &tab, int64_t e, const double *x, double *vals) {
    double v[RB_K];
    gatherK<RB_K>(idx, e, x, v);
    using D1 = Dual<double, RB_K>;
    Dual<D1, RB_K> vd[RB_K];
    seed2<RB_K>(v, vd);
    Dual<D1, RB_K> r = raybends_time(vd, tab);
    int p = 0;
    for (int a = 0; a < RB_K; ++a)
        for (int b = 0; b <= a; ++b) vals[RB_NH * e + p++] = dupfac(idx + RB_K * e, a, b) * w[e] * r.d[a].d[b];
}

// BLEACHNG: (w_o conc(x_o) - z_o)^2
EXN_HD inline double bl_val_e(const int32_t *idx, const double *par, const double *w, const double *z, int64_t o, const double *x) {
    double v[BL_K];
    gatherK<BL_K>(idx, o, x, v);
    double r = w[o] * bleachng_conc(v, par + BL_K * o) - z[o];
    return r * r;
}
EXN_HD inline void bl_grad_e(const int32_t *idx, const double *par, const double *w, const double *z, int64_t o, const double *x, double *ge) {
    double v[BL_K];
    gatherK<BL_K>(idx, o, x, v);
    Dual<double, BL_K> vd[BL_K];
    seed1<BL_K>(v, vd);
    Dual<double, BL_K> c = bleachng_conc(vd, par + BL_K * o);
    double r2 = 2.0 * (w[o] * c.v - z[o]) * w[o];
    for (int a = 0; a < BL_K; ++a) ge[a] = r2 * c.d[a];
}
EXN_HD inline void bl_hess_e(const int32_t *idx, const double *par, const double *w, const double *z, int64_t o, const double *x, double *vals) {
    double v[BL_K];
    gatherK<BL_K>(idx, o, x, v);
    using D1 = Dual<double, BL_K>;
    Dual<D1, BL_K> vd[BL_K];
    seed2<BL_K>(v, vd);
    Dual<D1, BL_K> c = bleachng_conc(vd, par + BL_K * o);
    double wi = w[o], r = wi * c.v.v - z[o];
    int p = 0;
    for (int a = 0; a < BL_K; ++a)
        for (int b = 0; b <= a; ++b)
            vals[BL_NH * o + p++] = dupfac(idx + BL_K * o, a, b) * 2.0 * (wi * wi * c.v.d[a] * c.v.d[b] + r * wi * c.d[a].d[b]);
}

}  // namespace exn
