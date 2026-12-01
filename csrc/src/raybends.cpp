// RAYBENDS and BLEACHNG host entry points.
#include "exacutest_natives.h"
#include "raybends_elem.hpp"
using namespace exn;
extern "C" {
int exn_raybends_obj(EXN_RB_ARGS, const double *x, double *out) {
    RaybendsTable tab; raybends_table(&tab, single != 0);
    double s = 0.0;
    for (int64_t e = 0; e < ne; ++e) s += rb_val_e(idx, w, tab, e, x);
    *out = s;
    return 0;
}
int exn_raybends_grad(EXN_RB_ARGS, const double *x, double *g) {
    RaybendsTable tab; raybends_table(&tab, single != 0);
    double ge[RB_K];
    for (int64_t e = 0; e < ne; ++e) {
        rb_grad_e(idx, w, tab, e, x, ge);
        for (int a = 0; a < RB_K; ++a) g[idx[RB_K * e + a] - 1] += ge[a];
    }
    return 0;
}
int exn_raybends_hess(EXN_RB_ARGS, const double *x, double *vals) {
    RaybendsTable tab; raybends_table(&tab, single != 0);
    for (int64_t e = 0; e < ne; ++e) rb_hess_e(idx, w, tab, e, x, vals);
    return 0;
}
int exn_bleachng_obj(EXN_BL_ARGS, const double *x, double *out) {
    double s = 0.0;
    for (int64_t o = 0; o < no; ++o) s += bl_val_e(idx, par, w, z, o, x);
    *out = s;
    return 0;
}
int exn_bleachng_grad(EXN_BL_ARGS, const double *x, double *g) {
    double ge[BL_K];
    for (int64_t o = 0; o < no; ++o) {
        bl_grad_e(idx, par, w, z, o, x, ge);
        for (int a = 0; a < BL_K; ++a) g[idx[BL_K * o + a] - 1] += ge[a];
    }
    return 0;
}
int exn_bleachng_hess(EXN_BL_ARGS, const double *x, double *vals) {
    for (int64_t o = 0; o < no; ++o) bl_hess_e(idx, par, w, z, o, x, vals);
    return 0;
}
}
