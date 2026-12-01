// JIMACK host entry points.
#include "exacutest_natives.h"
#include "jimack_elem.hpp"
using namespace exn;
extern "C" {
int exn_jimack_obj(EXN_JIMACK_ARGS, const double *x, double *out) {
    JimArgs A{idx, g1, g2, c1, c2, scale};
    double s = 0.0;
    for (int64_t e = 0; e < ne; ++e) s += jim_val_e(A, e, x);
    *out = s / scale;
    return 0;
}
int exn_jimack_grad(EXN_JIMACK_ARGS, const double *x, double *g) {
    JimArgs A{idx, g1, g2, c1, c2, scale};
    double ge[JIM_K];
    for (int64_t e = 0; e < ne; ++e) {
        jim_grad_e(A, e, x, ge);
        for (int t = 0; t < JIM_K; ++t) g[idx[JIM_K * e + t] - 1] += ge[t];
    }
    return 0;
}
int exn_jimack_hess(EXN_JIMACK_ARGS, const double *x, double *vals) {
    JimArgs A{idx, g1, g2, c1, c2, scale};
    for (int64_t e = 0; e < ne; ++e) jim_hess_e(A, e, x, vals);
    return 0;
}
}
