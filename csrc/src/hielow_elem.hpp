// Per-observation HieLoW evaluation: value, gradient and Hessian columns over the coefficients.
#pragma once
#include "exacutest_natives/hielow.hpp"

namespace exn {

EXN_HD inline void hl_beta(const HLData &d, const int32_t *idx, const double *x, double *b) {
    for (int64_t k = 0; k < d.ncoef; ++k) b[k] = x[idx[k] - 1];
}

EXN_HD inline double hl_val_o(const HLData &d, const int32_t *idx, const double *x, int64_t obs) {
    double b[HL_MAXC];
    hl_beta(d, idx, x, b);
    return hl_obs_loglik(d, obs, b);
}

EXN_HD inline void hl_grad_o(const HLData &d, const int32_t *idx, const double *x, int64_t obs, double *gb) {
    double b[HL_MAXC];
    hl_beta(d, idx, x, b);
    Dual<double, HL_MAXC> bd[HL_MAXC];
    for (int k = 0; k < HL_MAXC; ++k) {
        bd[k] = Dual<double, HL_MAXC>(k < d.ncoef ? b[k] : 0.0);
        bd[k].d[k] = 1.0;
    }
    Dual<double, HL_MAXC> r = hl_obs_loglik(d, obs, bd);
    for (int64_t k = 0; k < d.ncoef; ++k) gb[k] = r.d[k];
}

// Column t of observation obs's Hessian over the coefficients: entries (i, t), i >= t.
EXN_HD inline void hl_hesscol_o(const HLData &d, const int32_t *idx, const double *x, int64_t obs, int t, double *col) {
    double b[HL_MAXC];
    hl_beta(d, idx, x, b);
    using D1 = Dual<double, HL_MAXC>;
    Dual<D1, 1> bd[HL_MAXC];
    for (int k = 0; k < HL_MAXC; ++k) {
        D1 inner(k < d.ncoef ? b[k] : 0.0);
        inner.d[k] = 1.0;
        bd[k] = Dual<D1, 1>(inner, 0);
        bd[k].d[0] = D1(k == t ? 1.0 : 0.0);
    }
    Dual<D1, 1> r = hl_obs_loglik(d, obs, bd);
    for (int64_t i = t; i < d.ncoef; ++i) col[i] = r.d[0].d[i];
}

}  // namespace exn
