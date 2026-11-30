// Per-observation BA formulas shared by the host loops and the device kernels.
#pragma once

#include "exacutest_natives/ba.hpp"

namespace exn {

EXN_HD inline void ba_gather(const int32_t *idx, int64_t e, const double *x, double *v) {
    for (int k = 0; k < BA_K; ++k) v[k] = x[idx[k + BA_K * e] - 1];
}

EXN_HD inline void ba_cons_e(int64_t e, const int32_t *idx, const double *yres, const double *w,
                             const double *b, int rod, const double *x, double *c) {
    double v[BA_K];
    ba_gather(idx, e, x, v);
    c[e] = w[e] * ba_val(v, yres[e], rod) - b[e];
}

EXN_HD inline void ba_jac_e(int64_t e, const int32_t *idx, const double *yres, const double *w,
                            int rod, const double *x, double *vals) {
    double v[BA_K], g[BA_K];
    ba_gather(idx, e, x, v);
    ba_valgrad(v, yres[e], rod, g);
    for (int a = 0; a < BA_K; ++a) vals[BA_K * e + a] = w[e] * g[a];
}

EXN_HD inline void ba_conhess_e(int64_t e, const int32_t *idx, const double *yres, const double *w,
                                int rod, const double *x, const double *y, double *vals) {
    double v[BA_K], g[BA_K], h[BA_NH];
    ba_gather(idx, e, x, v);
    ba_valgradhess(v, yres[e], rod, g, h);
    double s = w[e] * y[e];
    int p = 0;
    for (int a = 0; a < BA_K; ++a)
        for (int b = 0; b <= a; ++b, ++p) vals[BA_NH * e + p] = dupfac(idx + BA_K * e, a, b) * s * h[p];
}

EXN_HD inline double ba_sq_e(int64_t e, const int32_t *idx, const double *yres, const double *w,
                             const double *b, int rod, const double *x) {
    double v[BA_K];
    ba_gather(idx, e, x, v);
    double r = w[e] * ba_val(v, yres[e], rod) - b[e];
    return r * r;
}

// The 12 gradient contributions of one observation (caller scatters them).
EXN_HD inline void ba_sqgrad_e(int64_t e, const int32_t *idx, const double *yres, const double *w,
                               const double *b, int rod, const double *x, double *gc) {
    double v[BA_K], g[BA_K];
    ba_gather(idx, e, x, v);
    double val = ba_valgrad(v, yres[e], rod, g);
    double r = w[e] * val - b[e];
    double c = 2.0 * r * w[e];
    for (int a = 0; a < BA_K; ++a) gc[a] = c * g[a];
}

EXN_HD inline void ba_sqhess_e(int64_t e, const int32_t *idx, const double *yres, const double *w,
                               const double *b, int rod, const double *x, double *vals) {
    double v[BA_K], g[BA_K], h[BA_NH];
    ba_gather(idx, e, x, v);
    double val = ba_valgradhess(v, yres[e], rod, g, h);
    double wi = w[e], r = wi * val - b[e];
    int p = 0;
    for (int a = 0; a < BA_K; ++a)
        for (int bb = 0; bb <= a; ++bb, ++p)
            vals[BA_NH * e + p] = dupfac(idx + BA_K * e, a, bb) * 2.0 * (wi * wi * g[a] * g[bb] + r * wi * h[p]);
}

}  // namespace exn
