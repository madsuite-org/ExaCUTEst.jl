// HieLoW host entry points.
#include "exacutest_natives.h"
#include "hielow_elem.hpp"
using namespace exn;
extern "C" {
int exn_hielow_obj(EXN_HL_ARGS, const double *x, double *out) {
    if (ncoef > HL_MAXC || nnoeud > HL_MAXN) return -2;
    HLData d{nnoeud, ncoef, nobs, nmaxut, arbre, theta, utleng, utcoef, utcara, chosen, caract, disp};
    double s = 0.0;
    for (int64_t o = 1; o <= nobs; ++o) s += hl_val_o(d, idx, x, o);
    *out = w * s;
    return 0;
}
int exn_hielow_grad(EXN_HL_ARGS, const double *x, double *g) {
    if (ncoef > HL_MAXC || nnoeud > HL_MAXN) return -2;
    HLData d{nnoeud, ncoef, nobs, nmaxut, arbre, theta, utleng, utcoef, utcara, chosen, caract, disp};
    double gb[HL_MAXC], acc[HL_MAXC] = {0};
    for (int64_t o = 1; o <= nobs; ++o) {
        hl_grad_o(d, idx, x, o, gb);
        for (int64_t k = 0; k < ncoef; ++k) acc[k] += gb[k];
    }
    for (int64_t k = 0; k < ncoef; ++k) g[idx[k] - 1] += w * acc[k];
    return 0;
}
int exn_hielow_hess(EXN_HL_ARGS, const double *x, double *vals) {
    if (ncoef > HL_MAXC || nnoeud > HL_MAXN) return -2;
    HLData d{nnoeud, ncoef, nobs, nmaxut, arbre, theta, utleng, utcoef, utcara, chosen, caract, disp};
    double H[HL_MAXC][HL_MAXC] = {{0}}, col[HL_MAXC];
    for (int64_t o = 1; o <= nobs; ++o)
        for (int t = 0; t < ncoef; ++t) {
            hl_hesscol_o(d, idx, x, o, t, col);
            for (int64_t i = t; i < ncoef; ++i) H[i][t] += col[i];
        }
    int p = 0;
    for (int64_t i = 0; i < ncoef; ++i)
        for (int64_t j = 0; j <= i; ++j) vals[p++] = dupfac(idx, (int)i, (int)j) * w * H[i][j];
    return 0;
}
}
