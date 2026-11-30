// The hierarchical (nested) logit log-likelihood of AKIVA, HIELOW, PARKCH and STRATEC
// (SUBROUTINE HIELOW). Port of ExaCUTEst's `hielow_loglik!` (src/native/LOGIT.jl), one
// observation at a time: elemental utilities linear in the coefficients, inclusive values
// max-shifted over the available children, and one conditional log-probability per level
// from the chosen leaf up.
#pragma once

#include <stdint.h>
#include "dual.hpp"

namespace exn {

constexpr int HL_MAXC = 16;   // coefficients (AKIVA 2, HIELOW 3, STRATEC 10, PARKCH 15)
constexpr int HL_MAXN = 32;   // tree nodes

// The model's data, as ExaCUTEst's HieLoWData holds it. Node and coefficient indices are
// 1-based; matrices are column-major (Julia's layout): utcoef[nd + nnoeud*(i-1)],
// caract[obs + nobs*(j-1)], disp[obs + nobs*(nd-1)].
struct HLData {
    int64_t nnoeud, ncoef, nobs, nmaxut;
    const int32_t *arbre, *theta, *utleng, *utcoef, *utcara, *chosen;
    const double *caract;
    const uint8_t *disp;
};

EXN_HD inline double hl_caract(const HLData &d, int64_t obs, int64_t j) { return d.caract[(obs - 1) + d.nobs * (j - 1)]; }
EXN_HD inline bool hl_disp(const HLData &d, int64_t obs, int64_t nd) { return d.disp[(obs - 1) + d.nobs * (nd - 1)] != 0; }

// Contribution of observation obs (1-based) at coefficients beta (1-based through b[k-1]).
template <class T>
EXN_HD inline T hl_obs_loglik(const HLData &d, int64_t obs, const T *b) {
    T util[HL_MAXN], logar[HL_MAXN];
    for (int64_t nd = 1; nd <= d.nnoeud; ++nd) {
        T u(0.0);
        if (d.arbre[nd - 1] != -1)
            for (int64_t i = 1; i <= d.utleng[nd - 1]; ++i) {
                int64_t q = (nd - 1) + d.nnoeud * (i - 1);
                u = u + b[d.utcoef[q] - 1] * hl_caract(d, obs, d.utcara[q]);
            }
        if (d.theta[nd - 1] != -1) {
            int64_t kmax = 0;
            T m(0.0);
            for (int64_t c = 1; c <= d.nnoeud; ++c) {          // children in ascending order
                if (d.arbre[c - 1] != nd || !hl_disp(d, obs, c)) continue;
                if (kmax == 0 || primal(util[c - 1]) > primal(m)) { kmax = c; m = util[c - 1]; }
            }
            T s(0.0);
            for (int64_t c = 1; c <= d.nnoeud; ++c) {
                if (d.arbre[c - 1] != nd || c == kmax || !hl_disp(d, obs, c)) continue;
                s = s + eexp(util[c - 1] - m);
            }
            logar[nd - 1] = m + elog1p(s);
            if (d.theta[nd - 1] > 0) u = u + b[d.theta[nd - 1] - 1] * logar[nd - 1];
        }
        util[nd - 1] = u;
    }
    T like(0.0);
    int64_t nd = d.chosen[obs - 1];
    while (d.arbre[nd - 1] != -1) {
        like = like + (util[nd - 1] - logar[d.arbre[nd - 1] - 1]);
        nd = d.arbre[nd - 1];
    }
    return like;
}

}  // namespace exn
