// Forward-mode dual numbers for the element functions: value plus N partials.
// Nest them (Dual<Dual<double, N>, N>) for second derivatives, as ForwardDiff
// does. Header-only and usable in host and device code.
#pragma once

#include <cmath>
#include <stdint.h>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define EXN_HD __host__ __device__
#else
#define EXN_HD
#endif

namespace exn {

template <class T, int N>
struct Dual {
    T v;
    T d[N];

    EXN_HD Dual() : v(0) {
        for (int i = 0; i < N; ++i) d[i] = T(0);
    }
    EXN_HD Dual(double c) : v(c) {
        for (int i = 0; i < N; ++i) d[i] = T(0);
    }
    EXN_HD Dual(const T &c, int) : v(c) {
        for (int i = 0; i < N; ++i) d[i] = T(0);
    }
};

// Scalar view of the innermost value, for code that needs a plain double.
EXN_HD inline double primal(double x) { return x; }
template <class T, int N>
EXN_HD inline double primal(const Dual<T, N> &x) { return primal(x.v); }

// Chain rule for a unary function: f(x) = (fv, f'(x) * dx).
template <class T, int N>
EXN_HD inline Dual<T, N> chain(const Dual<T, N> &x, const T &fv, const T &dfdx) {
    Dual<T, N> r(fv, 0);
    for (int i = 0; i < N; ++i) r.d[i] = dfdx * x.d[i];
    return r;
}

template <class T, int N>
EXN_HD inline Dual<T, N> operator+(const Dual<T, N> &a, const Dual<T, N> &b) {
    Dual<T, N> r(a.v + b.v, 0);
    for (int i = 0; i < N; ++i) r.d[i] = a.d[i] + b.d[i];
    return r;
}
template <class T, int N>
EXN_HD inline Dual<T, N> operator-(const Dual<T, N> &a, const Dual<T, N> &b) {
    Dual<T, N> r(a.v - b.v, 0);
    for (int i = 0; i < N; ++i) r.d[i] = a.d[i] - b.d[i];
    return r;
}
template <class T, int N>
EXN_HD inline Dual<T, N> operator-(const Dual<T, N> &a) {
    Dual<T, N> r(-a.v, 0);
    for (int i = 0; i < N; ++i) r.d[i] = -a.d[i];
    return r;
}
template <class T, int N>
EXN_HD inline Dual<T, N> operator*(const Dual<T, N> &a, const Dual<T, N> &b) {
    Dual<T, N> r(a.v * b.v, 0);
    for (int i = 0; i < N; ++i) r.d[i] = a.d[i] * b.v + a.v * b.d[i];
    return r;
}
template <class T, int N>
EXN_HD inline Dual<T, N> operator/(const Dual<T, N> &a, const Dual<T, N> &b) {
    T ib = T(1.0) / b.v;
    Dual<T, N> r(a.v * ib, 0);
    for (int i = 0; i < N; ++i) r.d[i] = (a.d[i] - r.v * b.d[i]) * ib;
    return r;
}

// Mixed with plain doubles (constants and data).
template <class T, int N>
EXN_HD inline Dual<T, N> operator+(const Dual<T, N> &a, double b) { return a + Dual<T, N>(b); }
template <class T, int N>
EXN_HD inline Dual<T, N> operator+(double a, const Dual<T, N> &b) { return Dual<T, N>(a) + b; }
template <class T, int N>
EXN_HD inline Dual<T, N> operator-(const Dual<T, N> &a, double b) { return a - Dual<T, N>(b); }
template <class T, int N>
EXN_HD inline Dual<T, N> operator-(double a, const Dual<T, N> &b) { return Dual<T, N>(a) - b; }
template <class T, int N>
EXN_HD inline Dual<T, N> operator*(const Dual<T, N> &a, double b) {
    Dual<T, N> r(a.v * b, 0);
    for (int i = 0; i < N; ++i) r.d[i] = a.d[i] * b;
    return r;
}
template <class T, int N>
EXN_HD inline Dual<T, N> operator*(double a, const Dual<T, N> &b) { return b * a; }
template <class T, int N>
EXN_HD inline Dual<T, N> operator/(const Dual<T, N> &a, double b) { return a * (1.0 / b); }
template <class T, int N>
EXN_HD inline Dual<T, N> operator/(double a, const Dual<T, N> &b) { return Dual<T, N>(a) / b; }

// Elementary functions, written once against the generic overloads below so
// nested duals differentiate through them.
EXN_HD inline double esqrt(double x) { return std::sqrt(x); }
EXN_HD inline double esin(double x) { return std::sin(x); }
EXN_HD inline double ecos(double x) { return std::cos(x); }
EXN_HD inline double eexp(double x) { return std::exp(x); }
EXN_HD inline double elog(double x) { return std::log(x); }
EXN_HD inline double eexpm1(double x) { return std::expm1(x); }
EXN_HD inline double elog1p(double x) { return std::log1p(x); }
EXN_HD inline double epow(double x, double p) { return std::pow(x, p); }

template <class T, int N>
EXN_HD inline Dual<T, N> esqrt(const Dual<T, N> &x) {
    T s = esqrt(x.v);
    return chain(x, s, T(0.5) / s);
}
template <class T, int N>
EXN_HD inline Dual<T, N> esin(const Dual<T, N> &x) { return chain(x, esin(x.v), ecos(x.v)); }
template <class T, int N>
EXN_HD inline Dual<T, N> ecos(const Dual<T, N> &x) { return chain(x, ecos(x.v), -esin(x.v)); }
template <class T, int N>
EXN_HD inline Dual<T, N> eexp(const Dual<T, N> &x) {
    T e = eexp(x.v);
    return chain(x, e, e);
}
// x^p for a constant real p (the power rule, as ForwardDiff applies it).
template <class T, int N>
EXN_HD inline Dual<T, N> epow(const Dual<T, N> &x, double p) {
    return chain(x, epow(x.v, p), p * epow(x.v, p - 1.0));
}
template <class T, int N>
EXN_HD inline Dual<T, N> elog1p(const Dual<T, N> &x) { return chain(x, elog1p(x.v), T(1.0) / (1.0 + x.v)); }
template <class T, int N>
EXN_HD inline Dual<T, N> eexpm1(const Dual<T, N> &x) { return chain(x, eexpm1(x.v), eexp(x.v)); }
template <class T, int N>
EXN_HD inline Dual<T, N> elog(const Dual<T, N> &x) { return chain(x, elog(x.v), T(1.0) / x.v); }

// Seed variables for a first-order sweep: x[k] gets partial e_k.
template <int N>
EXN_HD inline void seed1(const double *x, Dual<double, N> *xd) {
    for (int k = 0; k < N; ++k) {
        xd[k] = Dual<double, N>(x[k]);
        xd[k].d[k] = 1.0;
    }
}

// Seed for second order: Dual<Dual<double,N>,N>, inner and outer partials both e_k.
template <int N>
EXN_HD inline void seed2(const double *x, Dual<Dual<double, N>, N> *xd) {
    using D1 = Dual<double, N>;
    for (int k = 0; k < N; ++k) {
        D1 inner(x[k]);
        inner.d[k] = 1.0;
        xd[k] = Dual<D1, N>(inner, 0);
        xd[k].d[k] = D1(1.0);
    }
}

// Factor for an element Hessian entry (a, b) written in coordinate form: an off-diagonal
// pair whose variables coincide (an element that uses one variable twice) falls on the
// matrix diagonal, where H_ab and H_ba both land; a consumer counts a lower-triangle
// diagonal entry once, so the entry carries both.
EXN_HD inline double dupfac(const int32_t *idx, int a, int b) {
    return (a != b && idx[a] == idx[b]) ? 2.0 : 1.0;
}

}  // namespace exn
