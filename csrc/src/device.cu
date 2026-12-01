// Device entry points: one thread per element, launched on the default stream.
#include "exacutest_natives.h"
#include "gpu_compat.hpp"
#include "ba_elem.hpp"

using namespace exn;

namespace {

__global__ void k_ba_cons(int64_t n, const int32_t *idx, const double *yres, const double *w,
                          const double *b, int rod, const double *x, double *c) {
    int64_t e = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n) ba_cons_e(e, idx, yres, w, b, rod, x, c);
}
__global__ void k_ba_jac(int64_t n, const int32_t *idx, const double *yres, const double *w, int rod,
                         const double *x, double *vals) {
    int64_t e = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n) ba_jac_e(e, idx, yres, w, rod, x, vals);
}
__global__ void k_ba_conhess(int64_t n, const int32_t *idx, const double *yres, const double *w, int rod,
                             const double *x, const double *y, double *vals) {
    int64_t e = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n) ba_conhess_e(e, idx, yres, w, rod, x, y, vals);
}
__global__ void k_ba_sqobj(int64_t n, const int32_t *idx, const double *yres, const double *w,
                           const double *b, int rod, const double *x, double *acc) {
    int64_t e = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n) atomicAdd(acc, ba_sq_e(e, idx, yres, w, b, rod, x));
}
__global__ void k_ba_sqgrad(int64_t n, const int32_t *idx, const double *yres, const double *w,
                            const double *b, int rod, const double *x, double *g) {
    int64_t e = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n) {
        double gc[BA_K];
        ba_sqgrad_e(e, idx, yres, w, b, rod, x, gc);
        for (int a = 0; a < BA_K; ++a) atomicAdd(&g[idx[a + BA_K * e] - 1], gc[a]);
    }
}
__global__ void k_ba_sqhess(int64_t n, const int32_t *idx, const double *yres, const double *w,
                            const double *b, int rod, const double *x, double *vals) {
    int64_t e = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n) ba_sqhess_e(e, idx, yres, w, b, rod, x, vals);
}

}  // namespace

__global__ void k_blockhv(int64_t ne, int64_t k, const int32_t *idx, const double *vals, const double *v, double *hv) {
    int64_t e = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= ne) return;
    const int64_t nh = k * (k + 1) / 2;
    int64_t p = 0;
    for (int64_t a = 0; a < k; ++a)
        for (int64_t b = 0; b <= a; ++b, ++p) {
            double h = vals[nh * e + p];
            int64_t I = idx[k * e + a] - 1, J = idx[k * e + b] - 1;
            atomicAdd(&hv[I], h * v[J]);
            if (I != J) atomicAdd(&hv[J], h * v[I]);
        }
}

extern "C" {

int64_t exn_has_device(void) { return 1; }

int exn_blockhv_d(int64_t ne, int64_t k, const int32_t *idx, const double *vals, const double *v, double *hv) {
    if (ne > 0) k_blockhv<<<blocks(ne), THREADS>>>(ne, k, idx, vals, v, hv);
    return finish();
}

int exn_ba_cons_d(int64_t n, const int32_t *idx, const double *yres, const double *w, const double *b,
                  int rod, const double *x, double *c) {
    if (n > 0) k_ba_cons<<<blocks(n), THREADS>>>(n, idx, yres, w, b, rod, x, c);
    return finish();
}
int exn_ba_jac_d(int64_t n, const int32_t *idx, const double *yres, const double *w, int rod,
                 const double *x, double *vals) {
    if (n > 0) k_ba_jac<<<blocks(n), THREADS>>>(n, idx, yres, w, rod, x, vals);
    return finish();
}
int exn_ba_conhess_d(int64_t n, const int32_t *idx, const double *yres, const double *w, int rod,
                     const double *x, const double *y, double *vals) {
    if (n > 0) k_ba_conhess<<<blocks(n), THREADS>>>(n, idx, yres, w, rod, x, y, vals);
    return finish();
}
int exn_ba_sqobj_d(int64_t n, const int32_t *idx, const double *yres, const double *w, const double *b,
                   int rod, const double *x, double *out) {
    double *acc = nullptr;
    gpuError_t e = gpuMalloc((void **)&acc, sizeof(double));
    if (e != gpuSuccess) return (int)e;
    gpuMemset(acc, 0, sizeof(double));
    if (n > 0) k_ba_sqobj<<<blocks(n), THREADS>>>(n, idx, yres, w, b, rod, x, acc);
    int r = finish();
    if (r == 0) r = (int)gpuMemcpy(out, acc, sizeof(double), gpuMemcpyDeviceToHost);
    gpuFree(acc);
    return r;
}
int exn_ba_sqgrad_d(int64_t n, const int32_t *idx, const double *yres, const double *w, const double *b,
                    int rod, const double *x, double *g) {
    if (n > 0) k_ba_sqgrad<<<blocks(n), THREADS>>>(n, idx, yres, w, b, rod, x, g);
    return finish();
}
int exn_ba_sqhess_d(int64_t n, const int32_t *idx, const double *yres, const double *w, const double *b,
                    int rod, const double *x, double *vals) {
    if (n > 0) k_ba_sqhess<<<blocks(n), THREADS>>>(n, idx, yres, w, b, rod, x, vals);
    return finish();
}

}  // extern "C"

// ── HS88-HS92 on one thread, constants in constant memory ───────────────────────────────
#include "exacutest_natives/hs88.hpp"
namespace exn { const HS88Constants &hs88_host_constants(); }

namespace {
__constant__ exn::HS88Constants d_hs88;
bool hs88_uploaded = false;
int hs88_upload() {
    if (hs88_uploaded) return 0;
#if defined(__HIPCC__)
    gpuError_t e = hipMemcpyToSymbol(HIP_SYMBOL(d_hs88), &exn::hs88_host_constants(), sizeof(exn::HS88Constants));
#else
    gpuError_t e = cudaMemcpyToSymbol(d_hs88, &exn::hs88_host_constants(), sizeof(exn::HS88Constants));
#endif
    if (e == gpuSuccess) hs88_uploaded = true;
    return (int)e;
}

template <int N>
__global__ void k_hs88(const int32_t *idx, double w, double cst, const double *x, double y,
                       double *val, double *jac, double *hess) {
    double v[N], g[N], h[N * (N + 1) / 2];
    for (int k = 0; k < N; ++k) v[k] = x[idx[k] - 1];
    double f = hess ? exn::hs88_valgradhess<N>(v, d_hs88, g, h)
             : jac  ? exn::hs88_valgrad<N>(v, d_hs88, g)
                    : exn::hs88_eval<double, N>(v, d_hs88);
    if (val) *val = w * f + cst;
    if (jac) for (int a = 0; a < N; ++a) jac[a] = w * g[a];
    if (hess) for (int p = 0; p < N * (N + 1) / 2; ++p) hess[p] = y * w * h[p];
}

int hs88_d(int64_t n, const int32_t *idx, double w, double cst, const double *x, double y,
           double *val, double *jac, double *hess) {
    int r = hs88_upload();
    if (r) return r;
    switch (n) {
        case 2: k_hs88<2><<<1, 1>>>(idx, w, cst, x, y, val, jac, hess); break;
        case 3: k_hs88<3><<<1, 1>>>(idx, w, cst, x, y, val, jac, hess); break;
        case 4: k_hs88<4><<<1, 1>>>(idx, w, cst, x, y, val, jac, hess); break;
        case 5: k_hs88<5><<<1, 1>>>(idx, w, cst, x, y, val, jac, hess); break;
        case 6: k_hs88<6><<<1, 1>>>(idx, w, cst, x, y, val, jac, hess); break;
        default: return -1;
    }
    return exn::finish();
}
}  // namespace

extern "C" {
int exn_hs88_cons_d(int64_t n, const int32_t *idx, double w, double cst, const double *x, double *c) {
    return hs88_d(n, idx, w, cst, x, 0.0, c, nullptr, nullptr);
}
int exn_hs88_jac_d(int64_t n, const int32_t *idx, double w, const double *x, double *vals) {
    return hs88_d(n, idx, w, 0.0, x, 0.0, nullptr, vals, nullptr);
}
int exn_hs88_hess_d(int64_t n, const int32_t *idx, double w, const double *x, double y, double *vals) {
    return hs88_d(n, idx, w, 0.0, x, y, nullptr, nullptr, vals);
}
}

// ── HS67, HS85 slot functions on one thread ─────────────────────────────────────────────
#include "exacutest_natives/hs67_85.hpp"
namespace {
__global__ void k_hs67_slots(const double *x, int single, double *vals, double *jac, const double *w, double *hessw) {
    exn::HS67Slots f;
    exn::hs67_consts(f.k, single != 0);
    exn::slots_eval<exn::HS67_N, exn::HS67_NS>(f, x, vals, jac, w, hessw);
}
__global__ void k_hs85_slots(const double *x, double *vals, double *jac, const double *w, double *hessw) {
    exn::slots_eval<exn::HS85_N, exn::HS85_NS>(exn::HS85Slots{}, x, vals, jac, w, hessw);
}
}  // namespace
extern "C" {
int exn_hs67_slots_d(const double *x, int single, double *vals, double *jac, const double *w, double *hessw) {
    k_hs67_slots<<<1, 1>>>(x, single, vals, jac, w, hessw);
    return exn::finish();
}
int exn_hs85_slots_d(const double *x, double *vals, double *jac, const double *w, double *hessw) {
    k_hs85_slots<<<1, 1>>>(x, vals, jac, w, hessw);
    return exn::finish();
}
}

// ── JIMACK, one thread per element ──────────────────────────────────────────────────────
#include "jimack_elem.hpp"
namespace {
__global__ void k_jim_obj(int64_t ne, exn::JimArgs A, const double *x, double *acc) {
    int64_t e = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < ne) atomicAdd(acc, exn::jim_val_e(A, e, x) / A.scale);
}
__global__ void k_jim_grad(int64_t ne, exn::JimArgs A, const double *x, double *g) {
    int64_t e = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < ne) {
        double ge[exn::JIM_K];
        exn::jim_grad_e(A, e, x, ge);
        for (int t = 0; t < exn::JIM_K; ++t) atomicAdd(&g[A.idx[exn::JIM_K * e + t] - 1], ge[t]);
    }
}
__global__ void k_jim_hess(int64_t ne, exn::JimArgs A, const double *x, double *vals) {
    // one thread per (column, element)
    int64_t q = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (q < ne * exn::JIM_K) exn::jim_hess_col(A, q / exn::JIM_K, (int)(q % exn::JIM_K), x, vals);
}
}  // namespace
extern "C" {
int exn_jimack_obj_d(EXN_JIMACK_ARGS, const double *x, double *out) {
    exn::JimArgs A{idx, g1, g2, c1, c2, scale};
    double *acc = nullptr;
    gpuError_t err = gpuMalloc((void **)&acc, sizeof(double));
    if (err != gpuSuccess) return (int)err;
    gpuMemset(acc, 0, sizeof(double));
    if (ne > 0) k_jim_obj<<<exn::blocks(ne), exn::THREADS>>>(ne, A, x, acc);
    int r = exn::finish();
    if (r == 0) r = (int)gpuMemcpy(out, acc, sizeof(double), gpuMemcpyDeviceToHost);
    gpuFree(acc);
    return r;
}
int exn_jimack_grad_d(EXN_JIMACK_ARGS, const double *x, double *g) {
    exn::JimArgs A{idx, g1, g2, c1, c2, scale};
    if (ne > 0) k_jim_grad<<<exn::blocks(ne), exn::THREADS>>>(ne, A, x, g);
    return exn::finish();
}
int exn_jimack_hess_d(EXN_JIMACK_ARGS, const double *x, double *vals) {
    exn::JimArgs A{idx, g1, g2, c1, c2, scale};
    if (ne > 0) k_jim_hess<<<exn::blocks(ne * exn::JIM_K), exn::THREADS>>>(ne, A, x, vals);
    return exn::finish();
}
}

// ── RAYBENDS and BLEACHNG, one thread per element ───────────────────────────────────────
#include "raybends_elem.hpp"
namespace {
#define EL1D int64_t e = (int64_t)blockIdx.x * blockDim.x + threadIdx.x
__global__ void k_rb_obj(int64_t ne, const int32_t *idx, const double *w, exn::RaybendsTable tab, const double *x, double *acc) {
    EL1D; if (e < ne) atomicAdd(acc, exn::rb_val_e(idx, w, tab, e, x));
}
__global__ void k_rb_grad(int64_t ne, const int32_t *idx, const double *w, exn::RaybendsTable tab, const double *x, double *g) {
    EL1D; if (e < ne) { double ge[exn::RB_K]; exn::rb_grad_e(idx, w, tab, e, x, ge);
        for (int a = 0; a < exn::RB_K; ++a) atomicAdd(&g[idx[exn::RB_K * e + a] - 1], ge[a]); }
}
__global__ void k_rb_hess(int64_t ne, const int32_t *idx, const double *w, exn::RaybendsTable tab, const double *x, double *vals) {
    EL1D; if (e < ne) exn::rb_hess_e(idx, w, tab, e, x, vals);
}
__global__ void k_bl_obj(int64_t no, const int32_t *idx, const double *par, const double *w, const double *z, const double *x, double *acc) {
    EL1D; if (e < no) atomicAdd(acc, exn::bl_val_e(idx, par, w, z, e, x));
}
__global__ void k_bl_grad(int64_t no, const int32_t *idx, const double *par, const double *w, const double *z, const double *x, double *g) {
    EL1D; if (e < no) { double ge[exn::BL_K]; exn::bl_grad_e(idx, par, w, z, e, x, ge);
        for (int a = 0; a < exn::BL_K; ++a) atomicAdd(&g[idx[exn::BL_K * e + a] - 1], ge[a]); }
}
__global__ void k_bl_hess(int64_t no, const int32_t *idx, const double *par, const double *w, const double *z, const double *x, double *vals) {
    EL1D; if (e < no) exn::bl_hess_e(idx, par, w, z, e, x, vals);
}
// sum into a device scalar, copied back to the host pointer out
template <class L>
int reduce_to_host(L launch, double *out) {
    double *acc = nullptr;
    gpuError_t err = gpuMalloc((void **)&acc, sizeof(double));
    if (err != gpuSuccess) return (int)err;
    gpuMemset(acc, 0, sizeof(double));
    launch(acc);
    int r = exn::finish();
    if (r == 0) r = (int)gpuMemcpy(out, acc, sizeof(double), gpuMemcpyDeviceToHost);
    gpuFree(acc);
    return r;
}
}  // namespace
extern "C" {
int exn_raybends_obj_d(EXN_RB_ARGS, const double *x, double *out) {
    exn::RaybendsTable tab; exn::raybends_table(&tab, single != 0);
    return reduce_to_host([&](double *acc) { if (ne > 0) k_rb_obj<<<exn::blocks(ne), exn::THREADS>>>(ne, idx, w, tab, x, acc); }, out);
}
int exn_raybends_grad_d(EXN_RB_ARGS, const double *x, double *g) {
    exn::RaybendsTable tab; exn::raybends_table(&tab, single != 0);
    if (ne > 0) k_rb_grad<<<exn::blocks(ne), exn::THREADS>>>(ne, idx, w, tab, x, g);
    return exn::finish();
}
int exn_raybends_hess_d(EXN_RB_ARGS, const double *x, double *vals) {
    exn::RaybendsTable tab; exn::raybends_table(&tab, single != 0);
    if (ne > 0) k_rb_hess<<<exn::blocks(ne), exn::THREADS>>>(ne, idx, w, tab, x, vals);
    return exn::finish();
}
int exn_bleachng_obj_d(EXN_BL_ARGS, const double *x, double *out) {
    return reduce_to_host([&](double *acc) { if (no > 0) k_bl_obj<<<exn::blocks(no), exn::THREADS>>>(no, idx, par, w, z, x, acc); }, out);
}
int exn_bleachng_grad_d(EXN_BL_ARGS, const double *x, double *g) {
    if (no > 0) k_bl_grad<<<exn::blocks(no), exn::THREADS>>>(no, idx, par, w, z, x, g);
    return exn::finish();
}
int exn_bleachng_hess_d(EXN_BL_ARGS, const double *x, double *vals) {
    if (no > 0) k_bl_hess<<<exn::blocks(no), exn::THREADS>>>(no, idx, par, w, z, x, vals);
    return exn::finish();
}
}

// ── SARO: values/Jacobian one thread per stage, Hessian one thread per (column, stage) ──
#include "saro_elem.hpp"
namespace {
__global__ void k_saro_vj(int64_t ns, const int32_t *idx, const double *da, const double *db, const double *x,
                          double *vals, double *jac) {
    int64_t s = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (s < ns) exn::saro_valjac_s(idx, da, db, s, x, vals, jac);
}
__global__ void k_saro_h(int64_t ns, const int32_t *idx, const double *da, const double *db, const double *w,
                         const double *x, double *hessw) {
    int64_t q = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (q < ns * exn::SARO_K) exn::saro_hesscol_s(idx, da, db, w, q / exn::SARO_K, (int)(q % exn::SARO_K), x, hessw);
}
}  // namespace
extern "C" int exn_saro_stages_d(int64_t ns, const int32_t *idx, const double *da, const double *db,
                                 const double *x, double *vals, double *jac, const double *w, double *hessw) {
    if (ns > 0 && (vals || jac)) k_saro_vj<<<exn::blocks(ns), exn::THREADS>>>(ns, idx, da, db, x, vals, jac);
    if (ns > 0 && hessw) k_saro_h<<<exn::blocks(ns * exn::SARO_K), exn::THREADS>>>(ns, idx, da, db, w, x, hessw);
    return exn::finish();
}

// ── HieLoW: one thread per observation (value, gradient), per (observation, column) (Hessian) ──
#include "hielow_elem.hpp"
namespace {
__global__ void k_hl_obj(exn::HLData d, const int32_t *idx, const double *x, double *acc) {
    int64_t o = (int64_t)blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (o <= d.nobs) atomicAdd(acc, exn::hl_val_o(d, idx, x, o));
}
__global__ void k_hl_grad(exn::HLData d, const int32_t *idx, const double *x, double w, double *g) {
    int64_t o = (int64_t)blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (o <= d.nobs) {
        double gb[exn::HL_MAXC];
        exn::hl_grad_o(d, idx, x, o, gb);
        for (int64_t k = 0; k < d.ncoef; ++k) atomicAdd(&g[idx[k] - 1], w * gb[k]);
    }
}
__global__ void k_hl_hess(exn::HLData d, const int32_t *idx, const double *x, double w, double *vals) {
    int64_t q = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (q < d.nobs * d.ncoef) {
        int64_t o = q / d.ncoef + 1;
        int t = (int)(q % d.ncoef);
        double col[exn::HL_MAXC];
        exn::hl_hesscol_o(d, idx, x, o, t, col);
        for (int64_t i = t; i < d.ncoef; ++i)
            atomicAdd(&vals[i * (i + 1) / 2 + t], exn::dupfac(idx, (int)i, t) * w * col[i]);
    }
}
}  // namespace
extern "C" {
int exn_hielow_obj_d(EXN_HL_ARGS, const double *x, double *out) {
    if (ncoef > exn::HL_MAXC || nnoeud > exn::HL_MAXN) return -2;
    exn::HLData d{nnoeud, ncoef, nobs, nmaxut, arbre, theta, utleng, utcoef, utcara, chosen, caract, disp};
    double s = 0.0;
    int r = reduce_to_host([&](double *acc) { if (nobs > 0) k_hl_obj<<<exn::blocks(nobs), exn::THREADS>>>(d, idx, x, acc); }, &s);
    *out = w * s;
    return r;
}
int exn_hielow_grad_d(EXN_HL_ARGS, const double *x, double *g) {
    if (ncoef > exn::HL_MAXC || nnoeud > exn::HL_MAXN) return -2;
    exn::HLData d{nnoeud, ncoef, nobs, nmaxut, arbre, theta, utleng, utcoef, utcara, chosen, caract, disp};
    if (nobs > 0) k_hl_grad<<<exn::blocks(nobs), exn::THREADS>>>(d, idx, x, w, g);
    return exn::finish();
}
int exn_hielow_hess_d(EXN_HL_ARGS, const double *x, double *vals) {
    if (ncoef > exn::HL_MAXC || nnoeud > exn::HL_MAXN) return -2;
    exn::HLData d{nnoeud, ncoef, nobs, nmaxut, arbre, theta, utleng, utcoef, utcara, chosen, caract, disp};
    gpuMemset(vals, 0, sizeof(double) * ncoef * (ncoef + 1) / 2);
    if (nobs > 0) k_hl_hess<<<exn::blocks(nobs * ncoef), exn::THREADS>>>(d, idx, x, w, vals);
    return exn::finish();
}
}

// ── CAR2 / ORBIT2: one thread per element (cons, jac), per (element, column) (hess) ──────
#include "colloc_elem.hpp"
namespace {
template <class S> __global__ void k_cl_cons(exn::CollocArgs<S> A, int64_t ne, const double *x, double *c) {
    int64_t e = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < ne) atomicAdd(&c[A.row[e] - 1], exn::colloc_val_e(A, e, x));
}
template <class S> __global__ void k_cl_jac(exn::CollocArgs<S> A, int64_t ne, const double *x, double *vals) {
    int64_t e = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < ne) exn::colloc_jac_e(A, e, x, vals);
}
template <class S> __global__ void k_cl_hess(exn::CollocArgs<S> A, int64_t ne, const double *x, const double *y, double *vals) {
    constexpr int K = 2 * S::NX + S::NU + 1;
    int64_t q = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (q < ne * K) exn::colloc_hesscol_e(A, q / K, (int)(q % K), x, y, vals);
}
template <class S> int cl_run(const exn::CollocArgs<S> &A, int64_t ne, const double *x, const double *y, double *c, double *jac, double *hess) {
    constexpr int K = 2 * S::NX + S::NU + 1;
    if (ne > 0 && c) k_cl_cons<S><<<exn::blocks(ne), exn::THREADS>>>(A, ne, x, c);
    if (ne > 0 && jac) k_cl_jac<S><<<exn::blocks(ne), exn::THREADS>>>(A, ne, x, jac);
    if (ne > 0 && hess) k_cl_hess<S><<<exn::blocks(ne * K), exn::THREADS>>>(A, ne, x, y, hess);
    return exn::finish();
}
int cl_dispatch(EXN_CL_ARGS, const double *x, const double *y, double *c, double *jac, double *hess) {
    double hsp[5] = {0, 0, 0, 0, 0};   // system constants are small: copy them to the host
    gpuMemcpy(hsp, sp, sizeof(double) * (sys == 1 ? 1 : 5), gpuMemcpyDeviceToHost);
    if (sys == 1) return cl_run(exn::CollocArgs<exn::CarSys>{exn::CarSys{hsp[0]}, idx, id, row, t, t1, w}, ne, x, y, c, jac, hess);
    if (sys == 2) return cl_run(exn::CollocArgs<exn::OrbitSys>{exn::OrbitSys{hsp[0], hsp[1], hsp[2], hsp[3], hsp[4]}, idx, id, row, t, t1, w}, ne, x, y, c, jac, hess);
    return -1;
}
}  // namespace
extern "C" {
int exn_colloc_cons_d(EXN_CL_ARGS, const double *x, double *c) { return cl_dispatch(sys, sp, ne, idx, t, t1, id, row, w, x, nullptr, c, nullptr, nullptr); }
int exn_colloc_jac_d(EXN_CL_ARGS, const double *x, double *vals) { return cl_dispatch(sys, sp, ne, idx, t, t1, id, row, w, x, nullptr, nullptr, vals, nullptr); }
int exn_colloc_hess_d(EXN_CL_ARGS, const double *x, const double *y, double *vals) { return cl_dispatch(sys, sp, ne, idx, t, t1, id, row, w, x, y, nullptr, nullptr, vals); }
}
