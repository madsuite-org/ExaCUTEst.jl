// HS88-HS92 constants and host entry points.
#include <cmath>
#include "exacutest_natives.h"
#include "exacutest_natives/hs88.hpp"

namespace exn {

// The DATA MU table: the first thirty positive roots of mu tan(mu) = 1, as the Fortran spells them.
static const double HS88_MU[HS88_NMU] = {
    8.6033358901938017e-01, 3.4256184594817283e+00, 6.4372981791719468e+00,
    9.5293344053619631e+00, 1.2645287223856643e+01, 1.5771284874815882e+01,
    1.8902409956860023e+01, 2.2036496727938566e+01, 2.5172446326646664e+01,
    2.8309642854452012e+01, 3.1447714637546234e+01, 3.4586424215288922e+01,
    3.7725612827776501e+01, 4.0865170330488070e+01, 4.4005017920830845e+01,
    4.7145097736761031e+01, 5.0285366337773652e+01, 5.3425790477394663e+01,
    5.6566344279821521e+01, 5.9707007305335459e+01, 6.2847763194454451e+01,
    6.5988598698490392e+01, 6.9129502973895256e+01, 7.2270467060308960e+01,
    7.5411483488848148e+01, 7.8552545984242926e+01, 8.1693649235601683e+01,
    8.4834788718042290e+01, 8.7975960552493220e+01, 9.1117161394464745e+01,
};

// The Fortran's loops 10/20, term for term.
void hs88_constants(HS88Constants *c) {
    double a[HS88_NMU];
    for (int i = 0; i < HS88_NMU; ++i) {
        double mui = HS88_MU[i], smui = std::sin(mui), cmui = std::cos(mui);
        double ai = 2.0 * smui / (mui + smui * cmui);
        a[i] = ai;
        c->s[i] = 2.0 * ai * (cmui - smui / mui);
        double aimui2 = ai * mui * mui;
        for (int j = 0; j <= i; ++j) {
            if (i != j) {
                double muj = HS88_MU[j];
                double rij = 0.5 * (std::sin(mui + muj) / (mui + muj) + std::sin(mui - muj) / (mui - muj)) *
                             aimui2 * a[j] * muj * muj;
                c->r[i][j] = rij;
                c->r[j][i] = rij;
            } else {
                c->r[i][i] = 0.5 * (1.0 + 0.5 * std::sin(mui + mui) / mui) * aimui2 * aimui2;
            }
        }
        c->mu2[i] = mui * mui;
    }
    c->t0 = 2.0 / 15.0;
}

const HS88Constants &hs88_host_constants() {
    static HS88Constants c = [] { HS88Constants k; hs88_constants(&k); return k; }();
    return c;
}

}  // namespace exn

using namespace exn;

// Gather the N element variables, then call the N-specialized evaluator.
template <int N>
static void hs88_row(const int32_t *idx, double w, double cst, const double *x, double y,
                     double *val, double *jac, double *hess) {
    const HS88Constants &c = hs88_host_constants();
    double v[N], g[N], h[N * (N + 1) / 2];
    for (int k = 0; k < N; ++k) v[k] = x[idx[k] - 1];
    double f = (hess ? hs88_valgradhess<N>(v, c, g, h) : jac ? hs88_valgrad<N>(v, c, g) : hs88_eval<double, N>(v, c));
    if (val) *val = w * f + cst;
    if (jac) for (int a = 0; a < N; ++a) jac[a] = w * g[a];
    if (hess) for (int p = 0; p < N * (N + 1) / 2; ++p) hess[p] = y * w * h[p];
}

static int hs88_dispatch(int64_t n, const int32_t *idx, double w, double cst, const double *x, double y,
                         double *val, double *jac, double *hess) {
    switch (n) {
        case 2: hs88_row<2>(idx, w, cst, x, y, val, jac, hess); return 0;
        case 3: hs88_row<3>(idx, w, cst, x, y, val, jac, hess); return 0;
        case 4: hs88_row<4>(idx, w, cst, x, y, val, jac, hess); return 0;
        case 5: hs88_row<5>(idx, w, cst, x, y, val, jac, hess); return 0;
        case 6: hs88_row<6>(idx, w, cst, x, y, val, jac, hess); return 0;
        default: return -1;
    }
}

extern "C" {
int exn_hs88_cons(int64_t n, const int32_t *idx, double w, double cst, const double *x, double *c) {
    return hs88_dispatch(n, idx, w, cst, x, 0.0, c, nullptr, nullptr);
}
int exn_hs88_jac(int64_t n, const int32_t *idx, double w, const double *x, double *vals) {
    return hs88_dispatch(n, idx, w, 0.0, x, 0.0, nullptr, vals, nullptr);
}
int exn_hs88_hess(int64_t n, const int32_t *idx, double w, const double *x, double y, double *vals) {
    return hs88_dispatch(n, idx, w, 0.0, x, y, nullptr, nullptr, vals);
}
}
