// SARO, SAROMM: a solar heating plant, integrated over a stage (two 12 h RK4 sample periods)
// from 11 variables (states X1..X9, controls U1, U2) to 11 slots (end states F1..F9 and the
// supplementary heat powers G1, G2). Port of ExaCUTEst's `saro_rhs`, `saro_rk4` and
// `saro_stage_values` (src/native/SARO.jl), statement by statement.
#pragma once

#include "dual.hpp"

namespace exn {

constexpr int SARO_K = 11;

// SREQ: the ODE right-hand side df[0..8] and the algebraic output w.
// d = (ta, trsh, psh, h0, h1, h2, h3, op0, op1, op2, op3).
template <class T>
EXN_HD inline void saro_rhs(const double *d, const T *X, const T &p, T *df, T &w) {
    double ta = d[0], trsh = d[1], psh = d[2], h0 = d[3], h1 = d[4], h2 = d[5], h3 = d[6];
    double op0 = d[7], op1 = d[8], op2 = d[9], op3 = d[10];
    const T &x1 = X[0], &x2 = X[1], &x3 = X[2], &x4 = X[3], &x5 = X[4], &x6 = X[5];
    double v12 = 0.001 * psh;
    T v13 = p;
    T v6 = 1000.0 * v13 * v12 / (69666.6666666667 - 1161.11111111111 * trsh);
    T v11 = 1.16111111111111 * (x1 - trsh) * v6;
    T v10 = v12 - v11;
    T df7 = 0.001 * v10;
    T v19 = op0 + (op1 + (op2 + op3 * x6) * x6) * x6;
    T v14 = 740.0 * v19;
    T v16 = 0.000277777777777778 * v14;
    T v43 = 3600.0 * v16;
    T v18 = h0 + (h1 + (h2 + h3 * x6) * x6) * x6;
    T v46 = x6 + v18 / (1.16111111111111e-27 + 1161.11111111111 * v19);
    T v8 = 0.000277777777777778 * v6;
    T v48 = 3600.0 * v8;
    double c = 1161.11111111111;
    T v166 = 47.5428571428572 * (x1 - x2);
    T v157 = 10.1587301587302 * (x1 - ta);
    T v40 = -(v166 + v157);
    T v138 = 3.76619850066144 * (x1 - ta);
    T df1 = 9.41985645933014e-06 * (c * v43 * (v46 - x1) + c * v48 * (x2 - x1) + v40 - v138);
    T v170 = 39.6190476190476 * (x2 - x3);
    T v58 = v166 - v170;
    double v142 = 4.0 + 0.5 * ta;
    T v141 = 5.64929775099216 * (x2 - v142);
    T df2 = 6.27990430622009e-06 * (c * v43 * (x1 - x2) + c * v48 * (x3 - x2) + v58 - v141);
    T v175 = 39.6190476190476 * (x3 - x4);
    T v75 = v170 - v175;
    T v145 = 5.64929775099216 * x3 - 45.1943820079373;
    T df3 = 6.27990430622009e-06 * (c * v43 * (x2 - x3) + c * v48 * (x4 - x3) + v75 - v145);
    T v180 = 47.5428571428572 * (x4 - x5);
    T v92 = v175 - v180;
    T v148 = 5.64929775099216 * x4 - 45.1943820079373;
    T df4 = 6.27990430622009e-06 * (c * v43 * (x3 - x4) + c * v48 * (x5 - x4) + v92 - v148);
    T v185 = 79.2380952380953 * (x5 - x6);
    T v109 = v180 - v185;
    T v151 = 3.76619850066144 * x5 - 30.1295880052915;
    T df5 = 9.41985645933014e-06 * (c * v43 * (x4 - x5) + c * v48 * (x6 - x5) + v109 - v151);
    T v161 = 73.1428571428572 * x6 - 585.142857142857;
    T v126 = v185 - v161;
    T v154 = 1.88309925033072 * x6 - 15.0647940026458;
    T df6 = 1.88397129186603e-05 * (c * v43 * (x5 - x6) + c * v48 * (trsh - x6) + v126 - v154);
    T v196 = 4180.0 * (x1 - trsh) * v8;
    T df8 = 0.001 * v196;
    T v197 = 4180.0 * (v46 - x6) * v16;
    T df9 = 0.001 * v197;
    df[0] = df1; df[1] = df2; df[2] = df3; df[3] = df4; df[4] = df5;
    df[5] = df6; df[6] = df7; df[7] = df8; df[8] = df9;
    w = v10;
}

// SRK4: one RK4 step of length 12; w is the algebraic output at X itself.
template <class T>
EXN_HD inline void saro_rk4(const double *d, const T *X, const T &p, T *F, T &w) {
    const double dt = 12.0, w6 = dt / 6.0, w3 = dt / 3.0, hh = dt / 2.0;
    T k[9], y[9], f[9], scratch;
    saro_rhs(d, X, p, k, w);
    for (int i = 0; i < 9; ++i) { f[i] = X[i] + w6 * k[i]; y[i] = X[i] + hh * k[i]; }
    saro_rhs(d, y, p, k, scratch);
    for (int i = 0; i < 9; ++i) { f[i] = f[i] + w3 * k[i]; y[i] = X[i] + hh * k[i]; }
    saro_rhs(d, y, p, k, scratch);
    for (int i = 0; i < 9; ++i) { f[i] = f[i] + w3 * k[i]; y[i] = X[i] + dt * k[i]; }
    saro_rhs(d, y, p, k, scratch);
    for (int i = 0; i < 9; ++i) F[i] = f[i] + w6 * k[i];
}

// SRFG: the eleven slots of one stage from v = (X1..X9, U1, U2); da/db are the driving data
// of the two sample periods (the collector terms act in the first only).
template <class T>
EXN_HD inline void saro_stage_values(const double *da, const double *db, const T *v, T *out) {
    T fh[9], f[9], g1, g2;
    saro_rk4(da, v, v[9], fh, g1);
    saro_rk4(db, fh, v[10], f, g2);
    for (int i = 0; i < 9; ++i) out[i] = f[i];
    out[9] = g1;
    out[10] = g2;
}

}  // namespace exn
