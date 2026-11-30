// Per-element JIMACK evaluation over the caller's arrays (shared by host and device).
#pragma once
#include <stdint.h>
#include "exacutest_natives/jimack.hpp"

namespace exn {

struct JimArgs {
    const int32_t *idx; const double *g1, *g2, *c1, *c2; double scale;
};

EXN_HD inline void jim_gather(const JimArgs &A, int64_t e, const double *x, double *a) {
    for (int t = 0; t < JIM_K; ++t) a[t] = x[A.idx[JIM_K * e + t] - 1];
}

EXN_HD inline double jim_val_e(const JimArgs &A, int64_t e, const double *x) {
    double a[JIM_K];
    jim_gather(A, e, x, a);
    return jimack_element_value(A.g1 + JIM_K * e, A.g2 + JIM_K * e, A.c1 + 3 * e, A.c2 + 3 * e, a);
}

EXN_HD inline void jim_grad_e(const JimArgs &A, int64_t e, const double *x, double *ge) {
    double a[JIM_K];
    jim_gather(A, e, x, a);
    Dual<double, JIM_K> ad[JIM_K];
    seed1<JIM_K>(a, ad);
    Dual<double, JIM_K> r = jimack_element_value(A.g1 + JIM_K * e, A.g2 + JIM_K * e, A.c1 + 3 * e, A.c2 + 3 * e, ad);
    for (int t = 0; t < JIM_K; ++t) ge[t] = r.d[t] / A.scale;
}

// Column t of element e's Hessian, by one forward sweep of a gradient (inner dual, 24
// partials) along direction e_t (outer dual, 1 partial): 50 doubles a value instead of the
// 625 of a full second-order dual. Writes the lower-triangle entries (i, t), i >= t, in the
// layout of the 300 per element (p = i(i+1)/2 + t).
EXN_HD inline void jim_hess_col(const JimArgs &A, int64_t e, int t, const double *x, double *vals) {
    double a[JIM_K];
    jim_gather(A, e, x, a);
    using D1 = Dual<double, JIM_K>;
    Dual<D1, 1> ad[JIM_K];
    for (int k = 0; k < JIM_K; ++k) {
        D1 inner(a[k]);
        inner.d[k] = 1.0;
        ad[k] = Dual<D1, 1>(inner, 0);
        ad[k].d[0] = D1(k == t ? 1.0 : 0.0);
    }
    Dual<D1, 1> r = jimack_element_value(A.g1 + JIM_K * e, A.g2 + JIM_K * e, A.c1 + 3 * e, A.c2 + 3 * e, ad);
    for (int i = t; i < JIM_K; ++i)
        vals[JIM_NH * e + i * (i + 1) / 2 + t] = dupfac(A.idx + JIM_K * e, i, t) * r.d[0].d[i] / A.scale;
}

EXN_HD inline void jim_hess_e(const JimArgs &A, int64_t e, const double *x, double *vals) {
    for (int t = 0; t < JIM_K; ++t) jim_hess_col(A, e, t, x, vals);
}

}  // namespace exn
