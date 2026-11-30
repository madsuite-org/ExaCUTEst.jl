// CAR2 / ORBIT2 host entry points.
#include "exacutest_natives.h"
#include "colloc_elem.hpp"
using namespace exn;

template <class S>
static void run(const CollocArgs<S> &A, int64_t ne, const double *x, const double *y, double *c, double *jac, double *hess) {
    constexpr int K = 2 * S::NX + S::NU + 1;
    for (int64_t e = 0; e < ne; ++e) {
        if (c) c[A.row[e] - 1] += colloc_val_e(A, e, x);
        if (jac) colloc_jac_e(A, e, x, jac);
        if (hess) for (int k = 0; k < K; ++k) colloc_hesscol_e(A, e, k, x, y, hess);
    }
}
static int dispatch(EXN_CL_ARGS, const double *x, const double *y, double *c, double *jac, double *hess) {
    if (sys == 1) { CollocArgs<CarSys> A{CarSys{sp[0]}, idx, id, row, t, t1, w}; run(A, ne, x, y, c, jac, hess); return 0; }
    if (sys == 2) { CollocArgs<OrbitSys> A{OrbitSys{sp[0], sp[1], sp[2], sp[3], sp[4]}, idx, id, row, t, t1, w}; run(A, ne, x, y, c, jac, hess); return 0; }
    return -1;
}
extern "C" {
int exn_colloc_cons(EXN_CL_ARGS, const double *x, double *c) { return dispatch(sys, sp, ne, idx, t, t1, id, row, w, x, nullptr, c, nullptr, nullptr); }
int exn_colloc_jac(EXN_CL_ARGS, const double *x, double *vals) { return dispatch(sys, sp, ne, idx, t, t1, id, row, w, x, nullptr, nullptr, vals, nullptr); }
int exn_colloc_hess(EXN_CL_ARGS, const double *x, const double *y, double *vals) { return dispatch(sys, sp, ne, idx, t, t1, id, row, w, x, y, nullptr, nullptr, vals); }
}
