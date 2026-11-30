// Per-stage SARO evaluation over the caller's arrays (shared by host and device).
#pragma once
#include <stdint.h>
#include "exacutest_natives/saro.hpp"

namespace exn {

constexpr int SARO_NJ = SARO_K * SARO_K;                 // 121 Jacobian entries per stage
constexpr int SARO_NH = SARO_K * (SARO_K + 1) / 2;       // 66 lower-triangle Hessian entries

EXN_HD inline void saro_gather(const int32_t *idx, int64_t s, const double *x, double *v) {
    for (int k = 0; k < SARO_K; ++k) v[k] = x[idx[SARO_K * s + k] - 1];
}

// Slot values (11) and/or the Jacobian (11 x 11, row-major by slot) of stage s.
EXN_HD inline void saro_valjac_s(const int32_t *idx, const double *da, const double *db, int64_t s,
                                 const double *x, double *vals, double *jac) {
    double v[SARO_K];
    saro_gather(idx, s, x, v);
    const double *a = da + SARO_K * s, *b = db + SARO_K * s;
    if (jac) {
        Dual<double, SARO_K> vd[SARO_K], o[SARO_K];
        seed1<SARO_K>(v, vd);
        saro_stage_values(a, b, vd, o);
        for (int k = 0; k < SARO_K; ++k) {
            if (vals) vals[SARO_K * s + k] = o[k].v;
            for (int j = 0; j < SARO_K; ++j) jac[SARO_NJ * s + SARO_K * k + j] = o[k].d[j];
        }
    } else if (vals) {
        double o[SARO_K];
        saro_stage_values(a, b, v, o);
        for (int k = 0; k < SARO_K; ++k) vals[SARO_K * s + k] = o[k];
    }
}

// Column t of stage s's Hessian of sum_k w[k] slot_k (gradient along e_t), written as the
// lower-triangle entries (i, t), i >= t, at p = i(i+1)/2 + t.
EXN_HD inline void saro_hesscol_s(const int32_t *idx, const double *da, const double *db, const double *w,
                                  int64_t s, int t, const double *x, double *hessw) {
    double v[SARO_K];
    saro_gather(idx, s, x, v);
    using D1 = Dual<double, SARO_K>;
    Dual<D1, 1> vd[SARO_K], o[SARO_K];
    for (int k = 0; k < SARO_K; ++k) {
        D1 inner(v[k]);
        inner.d[k] = 1.0;
        vd[k] = Dual<D1, 1>(inner, 0);
        vd[k].d[0] = D1(k == t ? 1.0 : 0.0);
    }
    saro_stage_values(da + SARO_K * s, db + SARO_K * s, vd, o);
    const int32_t *id = idx + SARO_K * s;
    for (int i = t; i < SARO_K; ++i) {
        double acc = 0.0;
        for (int k = 0; k < SARO_K; ++k) acc += w[SARO_K * s + k] * o[k].d[0].d[i];
        hessw[SARO_NH * s + i * (i + 1) / 2 + t] = dupfac(id, i, t) * acc;
    }
}

}  // namespace exn
