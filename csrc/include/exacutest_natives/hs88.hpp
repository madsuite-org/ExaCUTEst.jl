// HS88-HS92: the EVAL88..EVAL92 external element (Hock & Schittkowski 88-92, a heat
// conduction problem). Port of ExaCUTEst's `hs88_eval` (src/native/HS88_92.jl).
//     EVAL = t0 + sum_j s_j rho_j + sum_{i,j} r_ij rho_i rho_j,
//     rho_j = -(exp(-mu_j^2 p_1) + sum_{i=2}^{N} alpha_i exp(-mu_j^2 p_i) + alpha_end/2) / mu_j^2,
// with p_i = sum_{k>=i} x_k^2 and alpha alternating from -2. N is 2..6 (HS88..HS92).
#pragma once

#include "dual.hpp"

namespace exn {

constexpr int HS88_NMU = 30;

// t0 = 2/15, mu2[j] = mu_j^2, quadrature weights s[j], coupling r[i][j]; built by
// hs88_constants() from the Fortran's DATA MU table.
struct HS88Constants {
    double t0;
    double mu2[HS88_NMU];
    double s[HS88_NMU];
    double r[HS88_NMU][HS88_NMU];
};

void hs88_constants(HS88Constants *c);   // host; defined in src/hs88.cpp

template <class T, int N>
EXN_HD inline T hs88_eval(const T *x, const HS88Constants &c) {
    T p[N];
    p[N - 1] = x[N - 1] * x[N - 1];
    for (int i = N - 2; i >= 0; --i) p[i] = p[i + 1] + x[i] * x[i];
    T rho[HS88_NMU];
    for (int j = 0; j < HS88_NMU; ++j) {
        double m2 = c.mu2[j];
        T u = eexp(-m2 * p[0]);
        double alpha = -2.0;
        for (int i = 1; i < N; ++i) {
            u = u + alpha * eexp(-m2 * p[i]);
            alpha = -alpha;
        }
        u = u + alpha / 2.0;
        rho[j] = -u / m2;
    }
    T acc = T(c.t0);
    for (int i = 0; i < HS88_NMU; ++i) {
        T t = T(c.s[i]);
        for (int j = 0; j < HS88_NMU; ++j) t = t + c.r[i][j] * rho[j];
        acc = acc + rho[i] * t;
    }
    return acc;
}

// Value, gradient (N) and lower-triangle Hessian (N(N+1)/2, a = 1..N, b = 1..a).
template <int N>
EXN_HD inline double hs88_valgradhess(const double *v, const HS88Constants &c, double *g, double *h) {
    using D1 = Dual<double, N>;
    Dual<D1, N> vd[N];
    seed2<N>(v, vd);
    Dual<D1, N> r = hs88_eval<Dual<D1, N>, N>(vd, c);
    if (g)
        for (int a = 0; a < N; ++a) g[a] = r.v.d[a];
    if (h) {
        int p = 0;
        for (int a = 0; a < N; ++a)
            for (int b = 0; b <= a; ++b) h[p++] = r.d[a].d[b];
    }
    return r.v.v;
}

template <int N>
EXN_HD inline double hs88_valgrad(const double *v, const HS88Constants &c, double *g) {
    Dual<double, N> vd[N];
    seed1<N>(v, vd);
    Dual<double, N> r = hs88_eval<Dual<double, N>, N>(vd, c);
    for (int a = 0; a < N; ++a) g[a] = r.d[a];
    return r.v;
}

}  // namespace exn
