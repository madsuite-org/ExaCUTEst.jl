// SARO host entry point.
#include "exacutest_natives.h"
#include "saro_elem.hpp"
using namespace exn;
extern "C" int exn_saro_stages(int64_t ns, const int32_t *idx, const double *da, const double *db,
                               const double *x, double *vals, double *jac, const double *w, double *hessw) {
    for (int64_t s = 0; s < ns; ++s) {
        if (vals || jac) saro_valjac_s(idx, da, db, s, x, vals, jac);
        if (hessw)
            for (int t = 0; t < SARO_K; ++t) saro_hesscol_s(idx, da, db, w, s, t, x, hessw);
    }
    return 0;
}
