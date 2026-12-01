// Host entry points: loops over elements.
#include "exacutest_natives.h"
#include "ba_elem.hpp"

using namespace exn;

extern "C" {

int64_t exn_abi_version(void) { return 1; }

int exn_blockhv(int64_t ne, int64_t k, const int32_t *idx, const double *vals, const double *v, double *hv) {
    const int64_t nh = k * (k + 1) / 2;
    for (int64_t e = 0; e < ne; ++e) {
        int64_t p = 0;
        for (int64_t a = 0; a < k; ++a)
            for (int64_t b = 0; b <= a; ++b, ++p) {
                double h = vals[nh * e + p];
                int64_t I = idx[k * e + a] - 1, J = idx[k * e + b] - 1;
                hv[I] += h * v[J];
                if (I != J) hv[J] += h * v[I];
            }
    }
    return 0;
}

#ifndef EXN_HAVE_DEVICE
int64_t exn_has_device(void) { return 0; }
#endif

int exn_ba_cons(int64_t n, const int32_t *idx, const double *yres, const double *w, const double *b,
                int rod, const double *x, double *c) {
    for (int64_t e = 0; e < n; ++e) ba_cons_e(e, idx, yres, w, b, rod, x, c);
    return 0;
}
int exn_ba_jac(int64_t n, const int32_t *idx, const double *yres, const double *w, int rod,
               const double *x, double *vals) {
    for (int64_t e = 0; e < n; ++e) ba_jac_e(e, idx, yres, w, rod, x, vals);
    return 0;
}
int exn_ba_conhess(int64_t n, const int32_t *idx, const double *yres, const double *w, int rod,
                   const double *x, const double *y, double *vals) {
    for (int64_t e = 0; e < n; ++e) ba_conhess_e(e, idx, yres, w, rod, x, y, vals);
    return 0;
}
int exn_ba_sqobj(int64_t n, const int32_t *idx, const double *yres, const double *w, const double *b,
                 int rod, const double *x, double *out) {
    double s = 0.0;
    for (int64_t e = 0; e < n; ++e) s += ba_sq_e(e, idx, yres, w, b, rod, x);
    *out = s;
    return 0;
}
int exn_ba_sqgrad(int64_t n, const int32_t *idx, const double *yres, const double *w, const double *b,
                  int rod, const double *x, double *g) {
    double gc[BA_K];
    for (int64_t e = 0; e < n; ++e) {
        ba_sqgrad_e(e, idx, yres, w, b, rod, x, gc);
        for (int a = 0; a < BA_K; ++a) g[idx[a + BA_K * e] - 1] += gc[a];
    }
    return 0;
}
int exn_ba_sqhess(int64_t n, const int32_t *idx, const double *yres, const double *w, const double *b,
                  int rod, const double *x, double *vals) {
    for (int64_t e = 0; e < n; ++e) ba_sqhess_e(e, idx, yres, w, b, rod, x, vals);
    return 0;
}

}  // extern "C"
