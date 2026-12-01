/* Load-and-evaluate check for a built exacutest_natives library: the ABI version, and one
 * host evaluation per family, each call made before its result is read (C leaves the order
 * of argument evaluation unspecified). HS67's first slot, Y2 = 1.6 x1 rounded through float,
 * has a closed form; the others are checked for finite values. */
#include <math.h>
#include <stdio.h>
#include "exacutest_natives.h"

static int fails = 0;
static void check(const char *what, int rc, double v, int ok) {
    ok = ok && rc == 0 && isfinite(v);
    printf("%-10s rc=%d value=%.17g %s\n", what, rc, v, ok ? "ok" : "FAILED");
    if (!ok) fails++;
}

int main(void) {
    printf("abi %lld, device %lld\n", (long long)exn_abi_version(), (long long)exn_has_device());
    int32_t idx[12]; double x[24];
    for (int k = 0; k < 12; ++k) idx[k] = k + 1;
    for (int k = 0; k < 24; ++k) x[k] = 0.1 + 0.01 * k;
    int rc;

    double yres = 0.0, w = 1.0, b = 0.0, c = 0.0;
    rc = exn_ba_cons(1, idx, &yres, &w, &b, 0, x, &c);
    check("ba", rc, c, c != 0.0);

    double v = 0.0;
    rc = exn_hs88_cons(2, idx, -1.0, 1e-4, x, &v);
    check("hs88", rc, v, v != 0.0);

    double x67[3] = {1745.0, 12000.0, 110.0}, s67[8];
    rc = exn_hs67_slots(x67, 1, s67, NULL, NULL, NULL);
    double y2 = (double)(float)1.6 * 1745.0;   /* the first fixed-point iterate */
    check("hs67", rc, s67[0], fabs(s67[0] - y2) < 0.5 * y2);

    double x85[5] = {900.0, 80.0, 115.0, 267.0, 27.0}, s85[39];
    rc = exn_hs85_slots(x85, s85, NULL, NULL, NULL);
    check("hs85", rc, s85[0], fabs(s85[0] - (80.0 + 115.0 + 41.6)) < 1e-12);   /* Y1 = x2 + x3 + 41.6 */

    double o = 0.0, w1 = 1.0;
    rc = exn_raybends_obj(1, idx, &w1, 1, x, &o);
    check("raybends", rc, o, o > 0.0);
    return fails != 0;
}
