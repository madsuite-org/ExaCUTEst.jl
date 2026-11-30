// HS67 and HS85: external routines that compute a vector of element values ("slots")
// from 3 (HS67) or 5 (HS85) variables; the SIF groups combine the slots linearly. Ports of
// ExaCUTEst's `hs67_elements` and `hs85_elements` (src/native/HS67_85.jl).
#pragma once

#include "dual.hpp"

namespace exn {

constexpr int HS67_N = 3, HS67_NS = 8;
constexpr int HS85_N = 5, HS85_NS = 39;

EXN_HD inline double eabs(double x) { return x < 0 ? -x : x; }

// The Fortran's nineteen bare constants; single = true rounds each through float first, as
// Fortran does with a default-REAL literal meeting a double operand (CUTEst's reading).
EXN_HD inline void hs67_consts(double *k, bool single) {
    const double c[19] = {1.6, 1.22, 0.01, 112.0, 13.167, 0.6667, 0.001, 93.0, 86.35, 1.098,
                          0.038, 0.325, 89.0, 3.0, 133.0, 35.82, 0.222, 1000.0, 98000.0};
    for (int i = 0; i < 19; ++i) k[i] = single ? (double)(float)c[i] : c[i];
}

// Slots 1..7 = Y2..Y8, slot 8 = Y2*Y5. Both fixed-point loops run as the Fortran's: same
// first guess and update, the > 0.001 absolute test on the values, and the iterate before
// the failing step returned, so derivatives follow the iterates.
template <class T>
EXN_HD inline void hs67_elements(const T *x, const double *k, T *out, int maxit = 64) {
    const T &x1 = x[0], &x2 = x[1], &x3 = x[2];
    T y2 = k[0] * x1, y3(0.0), y6(0.0);
    for (int it = 0; it < maxit; ++it) {
        y3 = k[1] * y2 - x1;
        y6 = (x2 + y3) / x1;
        T y2c = k[2] * x1 * (k[3] + k[4] * y6 - k[5] * y6 * y6);
        if (!(eabs(primal(y2c) - primal(y2)) > k[6])) break;
        y2 = y2c;
    }
    T y4 = T(k[7]), y5(0.0), y7(0.0), y8(0.0);
    for (int it = 0; it < maxit; ++it) {
        y5 = k[8] + k[9] * y6 - k[10] * y6 * y6 + k[11] * (y4 - k[12]);
        y8 = k[13] * y5 - k[14];
        y7 = k[15] - k[16] * y8;
        T y4c = k[18] * x3 / (y2 * y7 + k[17] * x3);
        if (!(eabs(primal(y4c) - primal(y4)) > k[6])) break;
        y4 = y4c;
    }
    out[0] = y2; out[1] = y3; out[2] = y4; out[3] = y5;
    out[4] = y6; out[5] = y7; out[6] = y8; out[7] = y2 * y5;
}

// IFUN85: slots 1..20 = Y(1..20), 21..39 = C(1..19), in the Fortran's order and grouping.
template <class T>
EXN_HD inline void hs85_elements(const T *x, T *o) {
    const T &x1 = x[0], &x2 = x[1], &x3 = x[2], &x4 = x[3], &x5 = x[4];
    T y1 = x2 + x3 + 41.6;
    T c1 = 0.024 * x4 - 4.62;
    T y2 = 12.0 + 12.5 / c1;
    T c2 = 3.535e-4 * x1 * x1 + 0.5311 * x1 + 0.08705 * x1 * y2;
    T c3 = 0.052 * x1 + 78.0 + 2.377e-3 * x1 * y2;
    T y3 = c2 / c3;
    T y4 = 19.0 * y3;
    T c4 = 0.04782 * (x1 - y3) + 0.1956 * ((x1 - y3) * (x1 - y3)) / x2 + 0.6376 * y4 + 1.594 * y3;
    T c5 = 100.0 * x2;
    T c6 = x1 - y3 - y4;
    T c7 = 0.95 - c4 / c5;
    T y5 = c6 * c7;
    T y6 = x1 - y3 - y4 - y5;
    T c8 = 0.995 * (y4 + y5);
    T y7 = c8 / y1;
    T y8 = c8 / 3798.0;
    T c9 = y7 - 0.0663 * y7 / y8 - 0.3153;
    T y9 = 96.82 / c9 + 0.321 * y1;
    T y10 = 2.29 * y3 + 1.258 * y4 + 1.29 * y5 + 1.71 * y6;
    T y11 = 1.71 * x1 + 0.58 * y3 - 0.452 * y4;
    T c10 = T(12.3 / 752.3);
    T c11 = 1.74125 * x1 * y2;
    T c12 = 0.9995 * y10 + 1998.0;
    T y12 = c10 * x1 + c11 / c12;
    T y13 = c12 - 1.75 * y2;
    T y14 = 3623.0 + 64.4 * x2 + 58.4 * x3 + 1.46312e5 / (y9 + x5);
    T c13 = 0.9995 * y10 - 0.1121 * y14 + 60.8 * x2 + 48.0 * x4 - 5095.0;
    T y15 = y13 / c13;
    T y16 = 1.48e5 + -3.31e5 * y15 + 40.0 * y13 + -6.1e1 * y15 * y13;
    T c14 = 2324.0 * y10 - 2.874e7 * y2;
    T y17 = 1.413e7 + -1.328e3 * y10 + -5.31e2 * y11 + c14 / c12;
    T c15 = y13 / y15 - y13 / 0.52;
    T c16 = 1.104 - 0.72 * y15;
    T c17 = y9 + x5;
    T c18 = c15 / c16;
    T c19 = y2 / c12;
    T y18 = y4 + (-2.8e-1 / 7.2e-1) / y5;
    T y19 = -3.496e3 * c19;
    T y20 = 6.2212e4 / c17 - y1;
    T vals[HS85_NS] = {y1, y2, y3, y4, y5, y6, y7, y8, y9, y10, y11, y12, y13, y14, y15, y16, y17,
                       y18, y19, y20, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14,
                       c15, c16, c17, c18, c19};
    for (int s = 0; s < HS85_NS; ++s) o[s] = vals[s];
}

// Generic driver over a slot function F(x, out): values (NS), Jacobian (NS x N, row-major by
// slot), and the weighted Hessian sum_s w_s hess(slot_s) as a lower triangle (N(N+1)/2).
// Any output may be null.
template <int N, int NS, class F>
EXN_HD inline void slots_eval(F f, const double *x, double *vals, double *jac, const double *w, double *hessw) {
    if (hessw) {
        using D1 = Dual<double, N>;
        Dual<D1, N> xd[N], o[NS];
        seed2<N>(x, xd);
        f(xd, o);
        if (vals) for (int s = 0; s < NS; ++s) vals[s] = o[s].v.v;
        if (jac) for (int s = 0; s < NS; ++s) for (int a = 0; a < N; ++a) jac[N * s + a] = o[s].v.d[a];
        int p = 0;
        for (int a = 0; a < N; ++a)
            for (int b = 0; b <= a; ++b) {
                double acc = 0.0;
                for (int s = 0; s < NS; ++s) acc += w[s] * o[s].d[a].d[b];
                hessw[p++] = acc;
            }
    } else if (jac) {
        Dual<double, N> xd[N], o[NS];
        seed1<N>(x, xd);
        f(xd, o);
        if (vals) for (int s = 0; s < NS; ++s) vals[s] = o[s].v;
        for (int s = 0; s < NS; ++s) for (int a = 0; a < N; ++a) jac[N * s + a] = o[s].d[a];
    } else if (vals) {
        f(x, vals);
    }
}

// Slot functions as functors, for slots_eval.
struct HS67Slots {
    double k[19];
    template <class T> EXN_HD void operator()(const T *x, T *o) const { hs67_elements(x, k, o); }
};
struct HS85Slots {
    template <class T> EXN_HD void operator()(const T *x, T *o) const { hs85_elements(x, o); }
};

}  // namespace exn
