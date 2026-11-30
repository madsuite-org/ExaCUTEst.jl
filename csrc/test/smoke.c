/* Load-and-evaluate check for a built exacutest_natives library: the ABI version, and one
 * host evaluation per family on a tiny made-up instance, checked for finite values. */
#include <math.h>
#include <stdio.h>
#include "exacutest_natives.h"

static int fails = 0;
static void check(const char *what, int rc, double v) {
    int ok = rc == 0 && isfinite(v);
    printf("%-10s rc=%d value=%.17g %s\n", what, rc, v, ok ? "ok" : "FAILED");
    if (!ok) fails++;
}

int main(void) {
    printf("abi %lld, device %lld\n", (long long)exn_abi_version(), (long long)exn_has_device());
    /* BA: one observation over variables 1..12 */
    int32_t idx12[12]; double x[24];
    for (int k = 0; k < 12; ++k) idx12[k] = k + 1;
    for (int k = 0; k < 24; ++k) x[k] = 0.1 + 0.01 * k;
    double yres = 0.0, w = 1.0, b = 0.0, c = 0.0;
    check("ba", exn_ba_cons(1, idx12, &yres, &w, &b, 0, x, &c), c);
    /* HS88: one element over 2 variables */
    double v = 0.0;
    check("hs88", exn_hs88_cons(2, idx12, -1.0, 1e-4, x, &v), v);
    /* HS67 / HS85 slots at their standard starting points */
    double x67[3] = {1745.0, 12000.0, 110.0}, s67[8];
    check("hs67", exn_hs67_slots(x67, 1, s67, NULL, NULL, NULL), s67[0]);
    double x85[5] = {900.0, 80.0, 115.0, 267.0, 27.0}, s85[39];
    check("hs85", exn_hs85_slots(x85, s85, NULL, NULL, NULL), s85[0]);
    /* RAYBENDS: one segment over variables 1..8 */
    double o = 0.0, w1 = 1.0;
    check("raybends", exn_raybends_obj(1, idx12, &w1, 1, x, &o), o);
    return fails != 0;
}
