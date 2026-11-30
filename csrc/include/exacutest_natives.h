/* exacutest_natives: the external Fortran of the CUTEst problems, ported to C++ for host
 * and GPU (CUDA, HIP), with derivatives by forward-mode dual numbers.
 *
 * The problem structure (which variables each element reads, its data, the sparsity
 * pattern) stays with the caller; the library evaluates elements over arrays.
 *
 * Conventions
 * - idx is int32, K x nelem in column-major order (idx[k + K*e]), holding 1-based
 *   variable indices, as ExaCUTEst stores them.
 * - Host functions take host pointers; the _d functions take device pointers, launch on
 *   the default stream and synchronize before returning, except where noted.
 * - Functions that "add into" an output do not zero it: the caller does.
 * - Return 0 on success; the _d functions return the CUDA/HIP error code otherwise.
 */
#ifndef EXACUTEST_NATIVES_H
#define EXACUTEST_NATIVES_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int64_t exn_abi_version(void);
/* 1 if this build has the _d functions (a GPU build), 0 otherwise. */
int64_t exn_has_device(void);

/* Hessian-vector product from element Hessian blocks: vals holds K(K+1)/2 lower-triangle
 * entries per element (a = 1..K, b = 1..a) at the variables idx (K x ne); Hv += H v, with H
 * the symmetric matrix the blocks assemble to (an entry whose two variables coincide is a
 * diagonal entry, counted once, as a coordinate-format consumer counts it). */
int exn_blockhv(int64_t ne, int64_t k, const int32_t *idx, const double *vals, const double *v, double *hv);
int exn_blockhv_d(int64_t ne, int64_t k, const int32_t *idx, const double *vals, const double *v, double *hv);

/* ── BA-L*: one row (or least-squares term) per observation, K = 12 ──────────────────
 * r_e is the reprojection residual of observation e at x[idx[:, e]] (ba.hpp); row e is w[e] * r_e - b[e]. */

/* constraints: c[e] = w r - b */
int exn_ba_cons(int64_t nobs, const int32_t *idx, const double *yres, const double *w,
                const double *b, int rod, const double *x, double *c);
/* Jacobian values, 12 per row, in idx order: w * grad r */
int exn_ba_jac(int64_t nobs, const int32_t *idx, const double *yres, const double *w,
               int rod, const double *x, double *vals);
/* constraint Hessian values, 78 per row (lower triangle, a = 1..12, b = 1..a):
 * y[e] * w[e] * hess r */
int exn_ba_conhess(int64_t nobs, const int32_t *idx, const double *yres, const double *w,
                   int rod, const double *x, const double *y, double *vals);
/* least-squares objective sum_e (w r - b)^2 into *out (a HOST pointer for the _d form too) */
int exn_ba_sqobj(int64_t nobs, const int32_t *idx, const double *yres, const double *w,
                 const double *b, int rod, const double *x, double *out);
/* its gradient, added into g (length nvar) */
int exn_ba_sqgrad(int64_t nobs, const int32_t *idx, const double *yres, const double *w,
                  const double *b, int rod, const double *x, double *g);
/* its Hessian values, 78 per observation: 2 (w^2 grad r grad r' + (w r - b) w hess r) */
int exn_ba_sqhess(int64_t nobs, const int32_t *idx, const double *yres, const double *w,
                  const double *b, int rod, const double *x, double *vals);

int exn_ba_cons_d(int64_t nobs, const int32_t *idx, const double *yres, const double *w,
                  const double *b, int rod, const double *x, double *c);
int exn_ba_jac_d(int64_t nobs, const int32_t *idx, const double *yres, const double *w,
                 int rod, const double *x, double *vals);
int exn_ba_conhess_d(int64_t nobs, const int32_t *idx, const double *yres, const double *w,
                     int rod, const double *x, const double *y, double *vals);
int exn_ba_sqobj_d(int64_t nobs, const int32_t *idx, const double *yres, const double *w,
                   const double *b, int rod, const double *x, double *out);
int exn_ba_sqgrad_d(int64_t nobs, const int32_t *idx, const double *yres, const double *w,
                    const double *b, int rod, const double *x, double *g);
int exn_ba_sqhess_d(int64_t nobs, const int32_t *idx, const double *yres, const double *w,
                    const double *b, int rod, const double *x, double *vals);

/* ── HS88-HS92: one constraint row, one element over all n = 2..6 variables ─────────────
 * row = w * EVAL(x[idx]) + cst. A single element: the _d forms run it on one GPU thread,
 * which keeps x on the device. */
int exn_hs88_cons(int64_t n, const int32_t *idx, double w, double cst, const double *x, double *c);
/* Jacobian row, n values in idx order: w * grad EVAL */
int exn_hs88_jac(int64_t n, const int32_t *idx, double w, const double *x, double *vals);
/* Hessian values, n(n+1)/2 (lower triangle, a = 1..n, b = 1..a): y * w * hess EVAL */
int exn_hs88_hess(int64_t n, const int32_t *idx, double w, const double *x, double y, double *vals);
/* device forms: idx, x and the outputs are device pointers; y is the multiplier VALUE */
int exn_hs88_cons_d(int64_t n, const int32_t *idx, double w, double cst, const double *x, double *c);
int exn_hs88_jac_d(int64_t n, const int32_t *idx, double w, const double *x, double *vals);
int exn_hs88_hess_d(int64_t n, const int32_t *idx, double w, const double *x, double y, double *vals);

/* ── HS67, HS85: slot functions ─────────────────────────────────────────────────────────
 * x holds the element's own variables (3 for HS67, 5 for HS85), gathered by the caller.
 * vals: the slot values (8 for HS67, 39 for HS85); jac: slot Jacobian, row-major by slot
 * (NS x N); hessw: sum_s w[s] hess(slot s), lower triangle (N(N+1)/2). Any output may be
 * NULL (w is read only with hessw). HS67's single = 1 rounds its literals through float,
 * which is CUTEst's reading. The _d forms take device pointers and run on one thread. */
int exn_hs67_slots(const double *x, int single, double *vals, double *jac, const double *w, double *hessw);
int exn_hs85_slots(const double *x, double *vals, double *jac, const double *w, double *hessw);
int exn_hs67_slots_d(const double *x, int single, double *vals, double *jac, const double *w, double *hessw);
int exn_hs85_slots_d(const double *x, double *vals, double *jac, const double *w, double *hessw);

/* ── JIMACK: objective sum_e IEINT(x[idx[:, e]]) / scale, K = 24 ─────────────────────────
 * Per element e: idx 24 x ne, g1/g2 24 x ne (shape-function gradients at the two quadrature
 * points), c1/c2 3 x ne (taper constants), all column-major by element. */
#define EXN_JIMACK_ARGS int64_t ne, const int32_t *idx, const double *g1, const double *g2, \
                        const double *c1, const double *c2, double scale
int exn_jimack_obj(EXN_JIMACK_ARGS, const double *x, double *out);   /* out: host pointer */
int exn_jimack_grad(EXN_JIMACK_ARGS, const double *x, double *g);    /* added into g */
int exn_jimack_hess(EXN_JIMACK_ARGS, const double *x, double *vals); /* 300 per element */
int exn_jimack_obj_d(EXN_JIMACK_ARGS, const double *x, double *out);
int exn_jimack_grad_d(EXN_JIMACK_ARGS, const double *x, double *g);
int exn_jimack_hess_d(EXN_JIMACK_ARGS, const double *x, double *vals);

/* ── RAYBENDS: objective sum_e w[e] * time(x[idx[:, e]]), K = 8 ─────────────────────────
 * single = 1 rounds the Fortran's literals through float (CUTEst's reading). Hessian: 36 per
 * element, lower triangle, w-weighted. Gradients are added into g. */
#define EXN_RB_ARGS int64_t ne, const int32_t *idx, const double *w, int single
int exn_raybends_obj(EXN_RB_ARGS, const double *x, double *out);
int exn_raybends_grad(EXN_RB_ARGS, const double *x, double *g);
int exn_raybends_hess(EXN_RB_ARGS, const double *x, double *vals);
int exn_raybends_obj_d(EXN_RB_ARGS, const double *x, double *out);
int exn_raybends_grad_d(EXN_RB_ARGS, const double *x, double *g);
int exn_raybends_hess_d(EXN_RB_ARGS, const double *x, double *vals);

/* ── BLEACHNG: least squares sum_o (w[o] * conc(x[idx[:, o]], par[:, o]) - z[o])^2, K = 5 ──
 * par is 5 x no: (VOLGAS, VOLLIQ, H, T, SEL). Hessian: 15 per observation,
 * 2 (w^2 grad c grad c' + (w c - z) w hess c). */
#define EXN_BL_ARGS int64_t no, const int32_t *idx, const double *par, const double *w, const double *z
int exn_bleachng_obj(EXN_BL_ARGS, const double *x, double *out);
int exn_bleachng_grad(EXN_BL_ARGS, const double *x, double *g);
int exn_bleachng_hess(EXN_BL_ARGS, const double *x, double *vals);
int exn_bleachng_obj_d(EXN_BL_ARGS, const double *x, double *out);
int exn_bleachng_grad_d(EXN_BL_ARGS, const double *x, double *g);
int exn_bleachng_hess_d(EXN_BL_ARGS, const double *x, double *vals);

/* ── SARO, SAROMM: per stage, 11 variables (X1..X9, U1, U2) -> 11 slots (F1..F9, G1, G2) ──
 * idx, da, db are 11 x ns (da/db: the driving data of the two sample periods). Outputs, any
 * of which may be NULL: vals 11 x ns; jac 121 x ns (per stage row-major by slot); hessw
 * 66 x ns, the lower triangle of sum_k w[k, s] hess(slot k), w being 11 x ns. */
int exn_saro_stages(int64_t ns, const int32_t *idx, const double *da, const double *db, const double *x,
                    double *vals, double *jac, const double *w, double *hessw);
int exn_saro_stages_d(int64_t ns, const int32_t *idx, const double *da, const double *db, const double *x,
                      double *vals, double *jac, const double *w, double *hessw);

/* ── AKIVA, HIELOW, PARKCH, STRATEC: w * L(beta) with beta = x[idx], the hierarchical logit
 * log-likelihood summed over observations. The data: arbre, theta,
 * utleng (nnoeud), utcoef, utcara (nnoeud x nmaxut), chosen (nobs), caract (nobs x ncarac),
 * disp (nobs x nnoeud, 0/1), 1-based indices, column-major. ncoef <= 16, nnoeud <= 32.
 * The Hessian is one dense lower-triangle block over the coefficients, ncoef(ncoef+1)/2. */
#define EXN_HL_ARGS int64_t nnoeud, int64_t ncoef, int64_t nobs, int64_t nmaxut, const int32_t *arbre, \
    const int32_t *theta, const int32_t *utleng, const int32_t *utcoef, const int32_t *utcara, \
    const int32_t *chosen, const double *caract, const uint8_t *disp, const int32_t *idx, double w
int exn_hielow_obj(EXN_HL_ARGS, const double *x, double *out);    /* out: host pointer */
int exn_hielow_grad(EXN_HL_ARGS, const double *x, double *g);     /* added into g */
int exn_hielow_hess(EXN_HL_ARGS, const double *x, double *vals);
int exn_hielow_obj_d(EXN_HL_ARGS, const double *x, double *out);
int exn_hielow_grad_d(EXN_HL_ARGS, const double *x, double *g);
int exn_hielow_hess_d(EXN_HL_ARGS, const double *x, double *vals);

/* ── CAR2 (sys = 1), ORBIT2 (sys = 2): COLLOC defects, one element per (interval, equation) ──
 * K = 2 NX + NU + 1 variables per element (CAR2 11, ORBIT2 16): idx K x ne; t, t1, w (ne);
 * id, row (ne, 1-based). sp: system constants, CAR2 (fric), ORBIT2 (hm, hv, hg, hf, p32).
 * cons ADDS w * colloc into c[row]; jac: K per element, w * grad; hess: K(K+1)/2 per element,
 * y[row] * w * hess (y read from device memory in the _d form). */
#define EXN_CL_ARGS int sys, const double *sp, int64_t ne, const int32_t *idx, const double *t, \
    const double *t1, const int32_t *id, const int32_t *row, const double *w
int exn_colloc_cons(EXN_CL_ARGS, const double *x, double *c);
int exn_colloc_jac(EXN_CL_ARGS, const double *x, double *vals);
int exn_colloc_hess(EXN_CL_ARGS, const double *x, const double *y, double *vals);
int exn_colloc_cons_d(EXN_CL_ARGS, const double *x, double *c);
int exn_colloc_jac_d(EXN_CL_ARGS, const double *x, double *vals);
int exn_colloc_hess_d(EXN_CL_ARGS, const double *x, const double *y, double *vals);

#ifdef __cplusplus
}
#endif

#endif
