// Per-element COLLOC evaluation over the caller's arrays: element e has K = 2 NX + NU + 1
// variables idx[K e ..], interval [t[e], t1[e]], equation id[e], constraint row row[e] and
// weight w[e]; it adds w * colloc into that row.
#pragma once
#include <stdint.h>
#include "exacutest_natives/colloc.hpp"

namespace exn {

template <class S>
struct CollocArgs {
    S sys;
    const int32_t *idx, *id, *row;
    const double *t, *t1, *w;
};

template <class S>
EXN_HD inline void colloc_gather(const CollocArgs<S> &A, int64_t e, const double *x, double *z) {
    constexpr int K = 2 * S::NX + S::NU + 1;
    for (int k = 0; k < K; ++k) z[k] = x[A.idx[K * e + k] - 1];
}

template <class S>
EXN_HD inline double colloc_val_e(const CollocArgs<S> &A, int64_t e, const double *x) {
    constexpr int K = 2 * S::NX + S::NU + 1;
    double z[K];
    colloc_gather(A, e, x, z);
    return A.w[e] * colloc(A.sys, z, A.t[e], A.t1[e], A.id[e]);
}

template <class S>
EXN_HD inline void colloc_jac_e(const CollocArgs<S> &A, int64_t e, const double *x, double *vals) {
    constexpr int K = 2 * S::NX + S::NU + 1;
    double z[K];
    colloc_gather(A, e, x, z);
    Dual<double, K> zd[K];
    seed1<K>(z, zd);
    Dual<double, K> r = colloc(A.sys, zd, A.t[e], A.t1[e], A.id[e]);
    for (int k = 0; k < K; ++k) vals[K * e + k] = A.w[e] * r.d[k];
}

// Column c of element e's Hessian, scaled by y[row] * w: entries (i, c), i >= c.
template <class S>
EXN_HD inline void colloc_hesscol_e(const CollocArgs<S> &A, int64_t e, int c, const double *x, const double *y, double *vals) {
    constexpr int K = 2 * S::NX + S::NU + 1, NH = K * (K + 1) / 2;
    double z[K];
    colloc_gather(A, e, x, z);
    using D1 = Dual<double, K>;
    Dual<D1, 1> zd[K];
    for (int k = 0; k < K; ++k) {
        D1 inner(z[k]);
        inner.d[k] = 1.0;
        zd[k] = Dual<D1, 1>(inner, 0);
        zd[k].d[0] = D1(k == c ? 1.0 : 0.0);
    }
    Dual<D1, 1> r = colloc(A.sys, zd, A.t[e], A.t1[e], A.id[e]);
    double s = y[A.row[e] - 1] * A.w[e];
    for (int i = c; i < K; ++i) vals[NH * e + i * (i + 1) / 2 + c] = dupfac(A.idx + K * e, i, c) * s * r.d[0].d[i];
}

}  // namespace exn
