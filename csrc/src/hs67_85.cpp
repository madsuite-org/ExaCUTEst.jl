// HS67 and HS85 host entry points.
#include "exacutest_natives.h"
#include "exacutest_natives/hs67_85.hpp"

using namespace exn;

extern "C" {
int exn_hs67_slots(const double *x, int single, double *vals, double *jac, const double *w, double *hessw) {
    HS67Slots f;
    hs67_consts(f.k, single != 0);
    slots_eval<HS67_N, HS67_NS>(f, x, vals, jac, w, hessw);
    return 0;
}
int exn_hs85_slots(const double *x, double *vals, double *jac, const double *w, double *hessw) {
    slots_eval<HS85_N, HS85_NS>(HS85Slots{}, x, vals, jac, w, hessw);
    return 0;
}
}
