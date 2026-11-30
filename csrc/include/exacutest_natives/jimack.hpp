// JIMACK: nonlinear elasticity (stored energy over hexahedral elements). Port of ExaCUTEst's
// `jimack_pointwise` / `jimack_element_value` (src/native/JIMACK.jl): literals and operation
// order follow the Fortran, so a double evaluation reproduces its rounding.
#pragma once

#include "dual.hpp"

namespace exn {

constexpr int JIM_K = 24;                         // nodal values per element
constexpr int JIM_NH = JIM_K * (JIM_K + 1) / 2;   // lower-triangle Hessian entries per element

template <class T>
EXN_HD inline T jim_du(const T *a, int oa, const double *g, int og) {
    return a[oa + 0] * g[og + 0] + a[oa + 1] * g[og + 1] + a[oa + 2] * g[og + 2] +
           a[oa + 3] * g[og + 3] + a[oa + 4] * g[og + 4] + a[oa + 5] * g[og + 5] +
           a[oa + 6] * g[og + 6] + a[oa + 7] * g[og + 7];
}

// IPHI: the pointwise stored energy at one quadrature point; c = (0.45/V^2, 3.1 V^2, 3 log V^2).
template <class T>
EXN_HD inline T jimack_pointwise(const double *g, const double *c, const T *a) {
    T uxx = jim_du(a, 0, g, 0), uxy = jim_du(a, 0, g, 8), uxz = jim_du(a, 0, g, 16);
    T uyx = jim_du(a, 8, g, 0), uyy = jim_du(a, 8, g, 8), uyz = jim_du(a, 8, g, 16);
    T uzx = jim_du(a, 16, g, 0), uzy = jim_du(a, 16, g, 8), uzz = jim_du(a, 16, g, 16);
    T fxx = uxx * uxx + uxy * uxy + uxz * uxz;
    T fxy = uxx * uyx + uxy * uyy + uxz * uyz;
    T fyy = uyx * uyx + uyy * uyy + uyz * uyz;
    T fxz = uxx * uzx + uxy * uzy + uxz * uzz;
    T fyz = uyx * uzx + uyy * uzy + uyz * uzz;
    T fzz = uzx * uzx + uzy * uzy + uzz * uzz;
    T fxxpyy = fxx + fyy;
    T fxxyy = fxx * fyy - fxy * fxy;
    T fxxzz = fxx * fzz - fxz * fxz;
    T fyyzz = fyy * fzz - fyz * fyz;
    T fxyyz = fxy * fyz - fyy * fxz;
    T fxyxz = fxy * fxz - fxx * fyz;
    T inv1 = fxxpyy + fzz;
    T inv2 = fxxyy + fyyzz + fxxzz;
    T inv3 = fzz * fxxyy + fxz * fxyyz + fyz * fxyxz;
    return 0.65 * inv1 + c[0] * inv2 - c[1] * (elog(inv3) - c[2]);
}

// IEINT: four copies of each of the two distinct quadrature points, accumulated from zero.
template <class T>
EXN_HD inline T jimack_element_value(const double *g1, const double *g2, const double *c1,
                                     const double *c2, const T *a) {
    T p1 = jimack_pointwise(g1, c1, a);
    T p2 = jimack_pointwise(g2, c2, a);
    T s(0.0);
    s = s + p1; s = s + p1; s = s + p1; s = s + p1;
    s = s + p2; s = s + p2; s = s + p2; s = s + p2;
    return s;
}

}  // namespace exn
