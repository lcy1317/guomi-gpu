#include "guomi_gpu/sm2.h"
#include "guomi_gpu/sm3.h"
#include "core/bench_drivers.h"
#include "core/bench_utils.h"
#include "sm2_dev.cuh"
#include <cstdio>
#include <cstring>
#include <vector>
#include <chrono>

namespace guomi {
namespace sm2 {


// ============================================================================
// High-Radix w=24 Signed Fixed-Base Table (5.004 GiB VRAM -> ONLY 10 mixed adds!)
// 10 full 24-bit signed windows (w0..w9: 2^23 = 8,388,608 each = 512 MiB/win)
// + w10 unsigned 16-bit (65,536 entries = 4 MiB, 100% L2-resident, 0.000% carry!)
// ============================================================================
static constexpr int      SM2_FIX_W         = 24;
static constexpr uint64_t SM2_FIX_HALF      = 1ULL << (SM2_FIX_W - 1); // 8,388,608 (512 MiB/win)
static constexpr int      SM2_FIX_FULL_WINS = 10;                      // 10 * 24 = 240 bits
static constexpr uint64_t SM2_FIX_TOP_ENT   = 1ULL << 16;              // 65,536 (4 MiB for bits 240..255 + carry)
static constexpr uint64_t SM2_TBL_ENTRIES   = (uint64_t)SM2_FIX_FULL_WINS * SM2_FIX_HALF + SM2_FIX_TOP_ENT;

__global__ void k_sm2_init_steps(Affine* steps) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    U256 gx_u, gy_u; u256_load(gx_u, DC_SM2_GX); u256_load(gy_u, DC_SM2_GY);
    Affine G; fp_to_mont(G.x, gx_u); fp_to_mont(G.y, gy_u);
    Jac cur; jac_from_aff(cur, G);
    for (int w = 0; w <= SM2_FIX_FULL_WINS; ++w) {
        U256 zi, z2, z3;
        fp_inv(zi, cur.Z); fp_sqr(z2, zi); fp_mul(z3, z2, zi);
        fp_mul(steps[w].x, cur.X, z2);
        fp_mul(steps[w].y, cur.Y, z3);
        if (w < SM2_FIX_FULL_WINS) {
            #pragma unroll 1
            for (int b = 0; b < SM2_FIX_W; ++b) sm2_dbl(cur, cur);
        }
    }
}

__global__ __launch_bounds__(64, 8)
void k_sm2_build_win_w24(Affine* __restrict__ dst, Affine base_aff, uint64_t n_ent, int per_t) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t start_k = tid * (uint64_t)per_t;
    if (start_k >= n_ent) return;
    Jac acc; jac_set_inf(acc);
    uint64_t mult = start_k + 1ULL;
    #pragma unroll 1
    for (int bit = 23; bit >= 0; --bit) {
        if (!acc.inf) sm2_dbl(acc, acc);
        if ((mult >> bit) & 1ULL) sm2_add_mixed(acc, acc, base_aff);
    }
#if defined(__MACACC__)
    constexpr int CH = 16;
#else
    constexpr int CH = 32;
#endif
    int chunks = per_t / CH;
    #pragma unroll 1
    for (int ch = 0; ch < chunks; ++ch) {
        U256 xs[CH], ys[CH], zs[CH], pref[CH], prod;
        fp_set_one(prod);
        #pragma unroll 1
        for (int j = 0; j < CH; ++j) {
            xs[j] = acc.X; ys[j] = acc.Y;
            U256 zv = acc.Z; if (u256_is_zero(zv)) fp_set_one(zv);
            zs[j] = zv;
            if (j == 0) prod = zv; else fp_mul(prod, prod, zv);
            pref[j] = prod;
            sm2_add_mixed(acc, acc, base_aff);
        }
        U256 inv; fp_inv(inv, prod);
        #pragma unroll 1
        for (int j = CH - 1; j >= 0; --j) {
            U256 zi, z2, z3;
            if (j > 0) { fp_mul(zi, inv, pref[j - 1]); fp_mul(inv, inv, zs[j]); }
            else zi = inv;
            fp_sqr(z2, zi); fp_mul(z3, z2, zi);
            fp_mul(dst[start_k + (uint64_t)(ch * CH + j)].x, xs[j], z2);
            fp_mul(dst[start_k + (uint64_t)(ch * CH + j)].y, ys[j], z3);
        }
    }
}

static void build_sm2_table_w24(Affine* d_tbl) {
    Affine* d_steps;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_steps, (SM2_FIX_FULL_WINS + 1) * sizeof(Affine)));
    k_sm2_init_steps<<<1, 1>>>(d_steps);
    Affine h_steps[SM2_FIX_FULL_WINS + 1];
    GUOMI_CUDA_CHECK(cudaMemcpy(h_steps, d_steps, sizeof(h_steps), cudaMemcpyDeviceToHost));
    constexpr int PER_T = 256;
    int blks_full = (int)((SM2_FIX_HALF / PER_T) / 64);
    for (int w = 0; w < SM2_FIX_FULL_WINS; ++w) {
        k_sm2_build_win_w24<<<blks_full, 64>>>(d_tbl + (uint64_t)w * SM2_FIX_HALF, h_steps[w], SM2_FIX_HALF, PER_T);
    }
    int blks_top = (int)((SM2_FIX_TOP_ENT / 64) / 64);
    k_sm2_build_win_w24<<<blks_top, 64>>>(d_tbl + (uint64_t)SM2_FIX_FULL_WINS * SM2_FIX_HALF, h_steps[SM2_FIX_FULL_WINS], SM2_FIX_TOP_ENT, 64);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(d_steps);
}

// v8.0 Software-Pipelined w=24 XYZZ Fixed-Base Mul (aff+aff 4M+2S first add + __ldcs on 5 GiB w0..w9!)
__device__ __forceinline__ void sm2_fixed_mul_xyzz(XYZZ& acc, const U256& k, const Affine* __restrict__ tbl) {
    xyzz_set_inf(acc);
    bool is_aff = false;
    int carry = 0;
    int val0 = (int)get_bits(k, 0, SM2_FIX_W);
    if (val0 > (int)SM2_FIX_HALF) { val0 -= (1 << SM2_FIX_W); carry = 1; }
    Affine pt_cur; bool has_cur = (val0 != 0);
    if (has_cur) {
        pt_cur = ldcs_aff(&tbl[(uint64_t)(val0 < 0 ? -val0 : val0) - 1ULL]);
        if (val0 < 0) fp_neg(pt_cur.y, pt_cur.y);
    }
    #pragma unroll 1
    for (int i = 1; i <= SM2_FIX_FULL_WINS; ++i) {
        int val;
        uint64_t off;
        if (i < SM2_FIX_FULL_WINS) {
            val = (int)get_bits(k, i * SM2_FIX_W, SM2_FIX_W) + carry;
            carry = 0;
            if (val > (int)SM2_FIX_HALF) { val -= (1 << SM2_FIX_W); carry = 1; }
            off = (uint64_t)i * SM2_FIX_HALF;
        } else {
            val = (int)(k.v[7] >> 16) + carry;
            off = (uint64_t)SM2_FIX_FULL_WINS * SM2_FIX_HALF;
        }
        Affine pt_nxt; bool has_nxt = (val != 0);
        if (has_nxt) {
            const Affine* p = &tbl[off + (uint64_t)(val < 0 ? -val : val) - 1ULL];
            pt_nxt = (i < SM2_FIX_FULL_WINS) ? ldcs_aff(p) : ldg_aff(p);
        }
        if (has_cur) {
            if (acc.inf)     { xyzz_from_aff(acc, pt_cur); is_aff = true; }
            else if (is_aff) { Affine pa = {acc.X, acc.Y}; xyzz_add_aff_aff(acc, pa, pt_cur); is_aff = false; }
            else             { xyzz_add_mixed_disjoint<true>(acc, acc, pt_cur); }
        }
        if (has_nxt && val < 0) fp_neg(pt_nxt.y, pt_nxt.y);
        pt_cur = pt_nxt; has_cur = has_nxt;
    }
    if (has_cur) {
        if (acc.inf)     { xyzz_from_aff(acc, pt_cur); }
        else if (is_aff) { Affine pa = {acc.X, acc.Y}; xyzz_add_aff_aff(acc, pa, pt_cur); }
        else             { xyzz_add_mixed_disjoint<true>(acc, acc, pt_cur); }
    }
}

// v8.0 Software-Pipelined w=24 XYZZ x-only Fixed-Base Mul (aff+aff 4M+2S first add + skips Y3 & ZZZ3 on final add!)
__device__ __forceinline__ void sm2_fixed_mul_xonly(U256& X_out, U256& ZZ_out, const U256& k, const Affine* __restrict__ tbl) {
    XYZZ acc;
    xyzz_set_inf(acc);
    bool is_aff = false;
    int carry = 0;
    int val0 = (int)get_bits(k, 0, SM2_FIX_W);
    if (val0 > (int)SM2_FIX_HALF) { val0 -= (1 << SM2_FIX_W); carry = 1; }
    Affine pt_cur; bool has_cur = (val0 != 0);
    if (has_cur) {
        pt_cur = ldcs_aff(&tbl[(uint64_t)(val0 < 0 ? -val0 : val0) - 1ULL]);
        if (val0 < 0) fp_neg(pt_cur.y, pt_cur.y);
    }
    #pragma unroll 1
    for (int i = 1; i <= SM2_FIX_FULL_WINS; ++i) {
        int val;
        uint64_t off;
        if (i < SM2_FIX_FULL_WINS) {
            val = (int)get_bits(k, i * SM2_FIX_W, SM2_FIX_W) + carry;
            carry = 0;
            if (val > (int)SM2_FIX_HALF) { val -= (1 << SM2_FIX_W); carry = 1; }
            off = (uint64_t)i * SM2_FIX_HALF;
        } else {
            val = (int)(k.v[7] >> 16) + carry;
            off = (uint64_t)SM2_FIX_FULL_WINS * SM2_FIX_HALF;
        }
        Affine pt_nxt; bool has_nxt = (val != 0);
        if (has_nxt) {
            const Affine* p = &tbl[off + (uint64_t)(val < 0 ? -val : val) - 1ULL];
            pt_nxt = (i < SM2_FIX_FULL_WINS) ? ldcs_aff(p) : ldg_aff(p);
        }
        if (has_cur) {
            if (i < SM2_FIX_FULL_WINS || has_nxt) {
                if (acc.inf)     { xyzz_from_aff(acc, pt_cur); is_aff = true; }
                else if (is_aff) { Affine pa = {acc.X, acc.Y}; xyzz_add_aff_aff(acc, pa, pt_cur); is_aff = false; }
                else             { xyzz_add_mixed_disjoint<true>(acc, acc, pt_cur); }
            } else {
                xyzz_add_mixed_xonly(X_out, ZZ_out, acc, pt_cur);
                return;
            }
        }
        if (has_nxt && val < 0) fp_neg(pt_nxt.y, pt_nxt.y);
        pt_cur = pt_nxt; has_cur = has_nxt;
    }
    if (has_cur) xyzz_add_mixed_xonly(X_out, ZZ_out, acc, pt_cur);
    else { X_out = acc.X; ZZ_out = acc.ZZ; }
}

// Zero-spill software-pipelined Scaled-Y (W=2Y) [s]G added directly into Jacobian-W accumulator (for SM2 Verify!)
__device__ __forceinline__ void sm2_add_mixed_w_xonly(U256& X_out, U256& Z_out, const Jac& P, const Affine& Qw) {
    if (P.inf) { X_out = Qw.x; fp_set_one(Z_out); return; }
    U256 Z1Z1, U2, S2, H, HH, I, J, r, V, t;
    fp_sqr(Z1Z1, P.Z);
    fp_mul(U2, Qw.x, Z1Z1);
    fp_mul(t, P.Z, Z1Z1);
    fp_mul(S2, Qw.y, t);
    fp_sub(H, U2, P.X);
    fp_sub(r, S2, P.Y);
    if (u256_is_zero(H)) {
        if (u256_is_zero(r)) { Jac R; sm2_dbl_w(R, P); X_out = R.X; Z_out = R.Z; return; }
        u256_zero(X_out); u256_zero(Z_out); return;
    }
    fp_sqr(HH, H);
    fp_mul4(I, HH);
    fp_mul(J, H, I);
    fp_mul(V, P.X, I);
    fp_sqr(X_out, r); fp_sub(X_out, X_out, J); fp_dbl(t, V); fp_sub(X_out, X_out, t);
    fp_add(t, P.Z, H); fp_sqr(Z_out, t); fp_sub(Z_out, Z_out, Z1Z1); fp_sub(Z_out, Z_out, HH);
}

__device__ __forceinline__ void sm2_fixed_add_into_jacw_xonly(
    U256& X_out, U256& Z_out, bool& inf_out, Jac& acc, const U256& k, const Affine* __restrict__ tbl)
{
    int carry = 0;
    int val_cur = (int)get_bits(k, 0, SM2_FIX_W);
    if (val_cur > (int)SM2_FIX_HALF) { val_cur -= (1 << SM2_FIX_W); carry = 1; }
    uint64_t off_cur = 0ULL;
    if (val_cur != 0) {
        const Affine* p = &tbl[(uint64_t)(val_cur < 0 ? -val_cur : val_cur) - 1ULL];
        opensmx_prefetch_l1(p);
    }
    #pragma unroll 1
    for (int i = 1; i <= SM2_FIX_FULL_WINS; ++i) {
        int val_nxt; uint64_t off_nxt;
        if (i < SM2_FIX_FULL_WINS) {
            val_nxt = (int)get_bits(k, i * SM2_FIX_W, SM2_FIX_W) + carry;
            carry = 0;
            if (val_nxt > (int)SM2_FIX_HALF) { val_nxt -= (1 << SM2_FIX_W); carry = 1; }
            off_nxt = (uint64_t)i * SM2_FIX_HALF;
        } else {
            val_nxt = (int)(k.v[7] >> 16) + carry;
            off_nxt = (uint64_t)SM2_FIX_FULL_WINS * SM2_FIX_HALF;
        }
        if (val_nxt != 0) {
            const Affine* pn = &tbl[off_nxt + (uint64_t)(val_nxt < 0 ? -val_nxt : val_nxt) - 1ULL];
            opensmx_prefetch_l1(pn);
        }
        if (val_cur != 0) {
            const Affine* pc = &tbl[off_cur + (uint64_t)(val_cur < 0 ? -val_cur : val_cur) - 1ULL];
            Affine pt = ldcs_aff(pc);
            if (val_cur < 0) fp_neg(pt.y, pt.y);
            fp_dbl(pt.y, pt.y); // Scaled-Y W = 2*Y!
            if (i < SM2_FIX_FULL_WINS || val_nxt != 0) {
                sm2_add_mixed_w(acc, acc, pt);
            } else {
                sm2_add_mixed_w_xonly(X_out, Z_out, acc, pt);
                inf_out = u256_is_zero(Z_out);
                return;
            }
        }
        val_cur = val_nxt; off_cur = off_nxt;
    }
    if (val_cur != 0) {
        const Affine* pc = &tbl[off_cur + (uint64_t)(val_cur < 0 ? -val_cur : val_cur) - 1ULL];
        Affine pt = ldg_aff(pc);
        if (val_cur < 0) fp_neg(pt.y, pt.y);
        fp_dbl(pt.y, pt.y);
        sm2_add_mixed_w_xonly(X_out, Z_out, acc, pt);
        inf_out = u256_is_zero(Z_out);
    } else {
        X_out = acc.X; Z_out = acc.Z; inf_out = acc.inf;
    }
}

// Independent single-thread GPU reference kernel for direct post-timing PMul verification.
// If Ps == nullptr, multiplies the standard SM2 base point G; otherwise multiplies Ps[i].
// Both inputs (Ps) and outputs (out) are standard (non-Montgomery) Affine coordinates.
__global__ void k_sm2_ref_pmul(Affine* out, const Affine* Ps, const U256* ks, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Affine P_std;
    if (Ps != nullptr) {
        P_std = Ps[i];
    } else {
        u256_load(P_std.x, DC_SM2_GX);
        u256_load(P_std.y, DC_SM2_GY);
    }
    Affine P_m;
    fp_to_mont(P_m.x, P_std.x);
    fp_to_mont(P_m.y, P_std.y);
    Jac j;
    sm2_unknown_mul_jac(j, P_m, ks[i]);
    U256 zi, z2, z3, ax, ay;
    fp_inv(zi, j.Z);
    fp_sqr(z2, zi);
    fp_mul(z3, z2, zi);
    fp_mul(ax, j.X, z2);
    fp_mul(ay, j.Y, z3);
    Affine res;
    fp_from_mont(res.x, ax);
    fp_from_mont(res.y, ay);
    out[i] = res;
}

// ============================================================================
// High-Throughput SM2 v5.0 Production Kernels:
//   - Zero-Stack 2-Kernel L2-Tiled Fixed PMul & Sign + Solinas divsteps-30!
//   - Zero-d_z/d_pref Unknown PMul & Verify + Batched Solinas divsteps-30!
// ============================================================================

#if defined(__MACACC__)
#define SM2_HOT_BS 64
#define SM2_HOT_LB __launch_bounds__(64, 8)
#else
#define SM2_HOT_BS 32
#define SM2_HOT_LB __launch_bounds__(32, 16)
#endif

// 1. SM2 Fixed PMul (Zero-Spill 2-Kernel L2-Tiled w=24 XYZZ + Solinas divsteps-30)
__global__ SM2_HOT_LB
void k_sm2_fixed_s1(U256* __restrict__ d_xyzz, const U256* __restrict__ ks,
                    const Affine* __restrict__ tbl, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    XYZZ acc;
    sm2_fixed_mul_xyzz(acc, ks[i], tbl);
    d_xyzz[i]              = acc.X;
    d_xyzz[i + n]          = acc.Y;
    d_xyzz[i + (size_t)2*n]= acc.ZZ;
    U256 zv = acc.ZZZ; if (u256_is_zero(zv)) fp_set_one(zv);
    d_xyzz[i + (size_t)3*n]= zv;
}

__device__ __forceinline__ U256 ldcs_u256(const U256* p) {
    U256 r;
#if !defined(__MACACC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint64_t a0, a1, a2, a3;
    asm volatile("ld.global.L1::no_allocate.L2::evict_first.v4.b64 {%0,%1,%2,%3}, [%4];\n\t"
                 : "=l"(a0), "=l"(a1), "=l"(a2), "=l"(a3) : "l"(p));
    r.v[0]=(uint32_t)a0; r.v[1]=(uint32_t)(a0>>32); r.v[2]=(uint32_t)a1; r.v[3]=(uint32_t)(a1>>32);
    r.v[4]=(uint32_t)a2; r.v[5]=(uint32_t)(a2>>32); r.v[6]=(uint32_t)a3; r.v[7]=(uint32_t)(a3>>32);
#else
    const uint4* q = reinterpret_cast<const uint4*>(p);
    uint4 a = __ldcs(q + 0), b = __ldcs(q + 1);
    r.v[0]=a.x; r.v[1]=a.y; r.v[2]=a.z; r.v[3]=a.w;
    r.v[4]=b.x; r.v[5]=b.y; r.v[6]=b.z; r.v[7]=b.w;
#endif
    return r;
}

__device__ __forceinline__ void stcs_u256(U256* dst, const U256& v) {
#if !defined(__MACACC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint64_t a0 = (uint64_t)v.v[0] | ((uint64_t)v.v[1] << 32);
    uint64_t a1 = (uint64_t)v.v[2] | ((uint64_t)v.v[3] << 32);
    uint64_t a2 = (uint64_t)v.v[4] | ((uint64_t)v.v[5] << 32);
    uint64_t a3 = (uint64_t)v.v[6] | ((uint64_t)v.v[7] << 32);
    asm volatile("st.global.L1::no_allocate.v4.b64 [%0], {%1,%2,%3,%4};\n\t"
                 :: "l"(dst), "l"(a0), "l"(a1), "l"(a2), "l"(a3));
#else
    const uint4* s = reinterpret_cast<const uint4*>(&v);
    uint4* d = reinterpret_cast<uint4*>(dst);
    __stcs(d + 0, s[0]); __stcs(d + 1, s[1]);
#endif
}

template<int K = 32>
__global__ SM2_HOT_LB
void k_sm2_fixed_s2(Affine* __restrict__ out, const U256* __restrict__ d_xyzz, int stride, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= stride) return;
    const U256* Xs   = d_xyzz;
    const U256* Ys   = d_xyzz + n;
    const U256* ZZs  = d_xyzz + (size_t)2 * n;
    const U256* ZZZs = d_xyzz + (size_t)3 * n;
    U256 pref[K], prod;
    fp_set_one(prod);
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        U256 zv = ZZZs[tid + k * stride];
        if (k == 0) prod = zv; else fp_mul(prod, prod, zv);
        pref[k] = prod;
    }
    U256 inv; fp_inv(inv, prod);
    #pragma unroll 1
    for (int k = K - 1; k >= 0; --k) {
        int i = tid + k * stride;
        U256 xv = ldcs_u256(&Xs[i]);
        U256 yv = ldcs_u256(&Ys[i]);
        U256 zzv = ldcs_u256(&ZZs[i]);
        U256 zzzv = (k > 0) ? ldcs_u256(&ZZZs[i]) : zzv;
        U256 izzz, iz, izz, ax, ay;
        if (k > 0) { fp_mul_x2(izzz, inv, pref[k - 1], inv, inv, zzzv); }
        else izzz = inv;
        fp_mul_x2(iz, zzv, izzz, ay, yv, izzz);
        fp_sqr(izz, iz);
        fp_mul(ax, xv, izz);
        Affine res;
        fp_from_mont(res.x, ax);
        fp_from_mont(res.y, ay);
        stcs_u256(&out[i].x, res.x);
        stcs_u256(&out[i].y, res.y);
    }
}

// 2. SM2 Sign (GM/T 0003.2) — Zero-Stack 2-Kernel L2-Tiled x-only XYZZ + Solinas Divsteps-30!
__global__ SM2_HOT_LB
void k_sm2_sign_s1(U256* __restrict__ Xs, U256* __restrict__ ZZs,
                   const U256* __restrict__ ks, const Affine* __restrict__ tbl, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    U256 X, ZZ;
    sm2_fixed_mul_xonly(X, ZZ, ks[i], tbl);
    Xs[i] = X;
    if (u256_is_zero(ZZ)) fp_set_one(ZZ);
    ZZs[i] = ZZ;
}

template<int K = 32>
__global__ SM2_HOT_LB
void k_sm2_sign_s2(U256* __restrict__ r_out, U256* __restrict__ s_out,
                   const U256* __restrict__ Xs, const U256* __restrict__ ZZs,
                   const U256* __restrict__ es, const U256* __restrict__ ks,
                   const U256* __restrict__ inv1d_R, const U256* __restrict__ dA_inv1d_R, int stride) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= stride) return;
    U256 pref[K], prod;
    fp_set_one(prod);
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        U256 zv = ZZs[tid + k * stride];
        if (k == 0) prod = zv; else fp_mul(prod, prod, zv);
        pref[k] = prod;
    }
    U256 inv; fp_inv(inv, prod);
    fp_from_mont(inv, inv); // v8.0: normal-form inv -> eliminates K fp_from_monts inside loop!
    U256 zero; u256_zero(zero);
    #pragma unroll 1
    for (int k = K - 1; k >= 0; --k) {
        int i = tid + k * stride;
        U256 xv = ldcs_u256(&Xs[i]);
        U256 ev = ldcs_u256(&es[i]);
        U256 kv = ldcs_u256(&ks[i]);
        U256 i1d = ldcs_u256(&inv1d_R[i]);
        U256 di1d = ldcs_u256(&dA_inv1d_R[i]);
        U256 izz, x1, r, s;
        if (k > 0) { U256 zzv = ldcs_u256(&ZZs[i]); fp_mul_x2(izz, inv, pref[k - 1], inv, inv, zzv); }
        else izz = inv;
        fp_mul(x1, xv, izz); // (x1*ZZ*R) * (ZZ^-1) * R^-1 = normal x1 directly!
        U256 e0; fn_add(e0, ev, zero);
        fn_add(x1, x1, zero);
        fn_add(r, e0, x1);
        fn_mul_sub_lazy(s, kv, i1d, r, di1d); // v8.0: 1 fn_mont_red instead of 2!
        stcs_u256(&r_out[i], r);
        stcs_u256(&s_out[i], s);
    }
}

// 3. SM2 v11.0 Scaled-Y (W=2Y) 8-Dbl+7-Add Precomp + L2-Pinned Unknown PMul & Verify!
template<int K = 1, int BS = 64, int MB = 8>
__global__ __launch_bounds__(BS, MB)
void k_sm2_precomp_w5_v8(Affine* __restrict__ d_t16, const Affine* __restrict__ Ps, int stride) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= stride) return;
    const int n = stride * K;
    U256 Z[K * 15], pref[K * 15], prod;
    fp_set_one(prod);
    #pragma unroll 1
    for (int b = 0; b < K; ++b) {
        int i = tid + b * stride;
        int base = b * 15;
        Affine P_in = ldg_aff(&Ps[i]);
        Affine Pw;
        fp_to_mont(Pw.x, P_in.x);
        fp_to_mont(Pw.y, P_in.y);
        fp_dbl(Pw.y, Pw.y); // W = 2*Y in Montgomery form!
        d_t16[(size_t)0 * n + i] = Pw;

        auto push = [&](int slot, const Jac& pt) {
            Affine tmp; tmp.x = pt.X; tmp.y = pt.Y;
            d_t16[(size_t)slot * n + i] = tmp;
            U256 zv = pt.Z; if (pt.inf || u256_is_zero(zv)) fp_set_one(zv);
            int idx = base + (slot - 1);
            Z[idx] = zv;
            if (idx == 0) prod = zv; else fp_mul(prod, prod, zv);
            pref[idx] = prod;
        };

        Jac cur; jac_from_aff(cur, Pw);
        sm2_dbl_w_nz(cur, cur);        push(1, cur); // 2P
        sm2_add_mixed_w(cur, cur, Pw); push(2, cur); // 3P
        #pragma unroll 1
        for (int k = 2; k <= 8; ++k) {
            Affine par = d_t16[(size_t)(k - 1) * n + i];
            cur.X = par.x; cur.Y = par.y; cur.Z = Z[base + (k - 2)]; cur.inf = false;
            sm2_dbl_w_nz(cur, cur); push(2 * k - 1, cur); // (2k)P
            if (k < 8) {
                sm2_add_mixed_w(cur, cur, Pw); push(2 * k, cur); // (2k+1)P
            }
        }
    }
    U256 inv; fp_inv(inv, prod);
    #pragma unroll 1
    for (int idx = K * 15 - 1; idx >= 0; --idx) {
        int b = idx / 15;
        int s = idx % 15;
        int i = tid + b * stride;
        U256 zi, z2, z3;
        if (idx > 0) { fp_mul_x2(zi, inv, pref[idx - 1], inv, inv, Z[idx]); }
        else zi = inv;
        Affine pt = d_t16[(size_t)(s + 1) * n + i];
        fp_sqr(z2, zi); fp_mul(z3, z2, zi);
        fp_mul_x2(pt.x, pt.x, z2, pt.y, pt.y, z3); // preserves W = 2*y!
        d_t16[(size_t)(s + 1) * n + i] = pt;
    }
}

__device__ __forceinline__ int sm2_booth_w5(const U256& k, int w) {
    int bit = w * 5;
    int raw = (int)get_bits(k, bit, 5);
    int prev = (w > 0) ? (int)((k.v[(bit - 1) >> 5] >> ((bit - 1) & 31)) & 1u) : 0;
    int top = (raw >> 4) & 1;
    return raw + prev - (top << 5);
}

__device__ __forceinline__ void sm2_unknown_mul_from_t16(
    Jac& acc, const Affine* __restrict__ d_t16, const U256& k, int i, int n)
{
    int top_d = (int)((k.v[7] >> 31) & 1u) + (int)((k.v[7] >> 30) & 1u);
    if (top_d > 0) jac_from_aff(acc, ldg_aff(&d_t16[(size_t)(top_d - 1) * n + i]));
    else jac_set_inf(acc);

    #pragma unroll 1
    for (int w = 50; w >= 0; --w) {
        int d = sm2_booth_w5(k, w);
        if (d != 0) {
            int idx = (d < 0) ? -d : d;
            const Affine* p = &d_t16[(size_t)(idx - 1) * n + i];
            opensmx_prefetch_l1(p); // v9.0: 0 live regs across 5 doublings -> 0 spills!
        }
        sm2_dbl_w_5x(acc);
        if (d != 0) {
            int idx = (d < 0) ? -d : d;
            Affine pt = ldg_aff(&d_t16[(size_t)(idx - 1) * n + i]);
            if (d < 0) fp_neg(pt.y, pt.y);
            sm2_add_mixed_w(acc, acc, pt);
        }
    }
}

__global__ SM2_HOT_LB
void k_sm2_unk_loop_w5_jac(U256* __restrict__ Xs, U256* __restrict__ Ys, U256* __restrict__ Zs,
                           const Affine* __restrict__ d_t16, const U256* __restrict__ ks, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Jac acc;
    sm2_unknown_mul_from_t16(acc, d_t16, ks[i], i, n);
    if (!acc.inf) fp_half(acc.Y, acc.Y); // unscale W = 2*Y -> Y!
    stcs_u256(&Xs[i], acc.X);
    stcs_u256(&Ys[i], acc.Y);
    U256 zv = acc.Z; if (acc.inf || u256_is_zero(zv)) fp_set_one(zv);
    stcs_u256(&Zs[i], zv);
}

template<int K = 32>
__global__ __launch_bounds__(64, 8)
void k_sm2_unk_to_aff_v5(Affine* __restrict__ out,
                         const U256* __restrict__ Xs, const U256* __restrict__ Ys,
                         const U256* __restrict__ Zs, int stride) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= stride) return;
    U256 zs[K], pref[K], prod;
    fp_set_one(prod);
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        U256 zv = Zs[tid + k * stride];
        zs[k] = zv;
        if (k == 0) prod = zv; else fp_mul(prod, prod, zv);
        pref[k] = prod;
    }
    U256 inv; fp_inv(inv, prod);
    #pragma unroll 1
    for (int k = K - 1; k >= 0; --k) {
        int i = tid + k * stride;
        U256 zi, z2, z3, ax, ay;
        if (k > 0) { fp_mul_x2(zi, inv, pref[k - 1], inv, inv, zs[k]); }
        else zi = inv;
        fp_sqr(z2, zi); fp_mul(z3, z2, zi);
        fp_mul_x2(ax, Xs[i], z2, ay, Ys[i], z3);
        Affine r; fp_from_mont(r.x, ax); fp_from_mont(r.y, ay);
        out[i] = r;
    }
}

// 4b. v11.0 Zero-Spill Split 2-Stage SM2 Verify (STACK: 0 on Stage 1's 255 dbls + 51 adds, L2-hot 6.75 MiB handoff!)
__global__ SM2_HOT_LB
void k_sm2_verify_s1(U256* __restrict__ d_VX, U256* __restrict__ d_VW, U256* __restrict__ d_VZ,
                     uint8_t* __restrict__ ok_out,
                     const U256* __restrict__ rs, const U256* __restrict__ ss,
                     const Affine* __restrict__ d_t16, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // GB/T 32918.2 Step B1-B5: check 1 <= r < n, 1 <= s < n, and t = (r + s) mod n != 0!
    U256 t;
    {
        U256 r0 = rs[i], s0 = ss[i];
        if (u256_is_zero(r0) || !u256_lt_const(r0, DC_SM2_N) ||
            u256_is_zero(s0) || !u256_lt_const(s0, DC_SM2_N)) { ok_out[i] = 0u; return; }
        fn_add(t, r0, s0);
    }
    if (u256_is_zero(t)) { ok_out[i] = 0u; return; }
    ok_out[i] = 2u; // sentinel: passed range checks, proceed to Stage 2
    Jac V;
    sm2_unknown_mul_from_t16(V, d_t16, t, i, n);
    d_VX[i] = V.X;
    d_VW[i] = V.Y;
    U256 vz; if (V.inf) u256_zero(vz); else vz = V.Z;
    d_VZ[i] = vz;
}

__global__ SM2_HOT_LB
void k_sm2_verify_s2(uint8_t* __restrict__ ok_out,
                     const U256* __restrict__ d_VX, const U256* __restrict__ d_VW, const U256* __restrict__ d_VZ,
                     const U256* __restrict__ rs, const U256* __restrict__ ss, const U256* __restrict__ es,
                     const Affine* __restrict__ tbl, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (ok_out[i] != 2u) { ok_out[i] = 0u; return; }
    Jac V;
    V.X = d_VX[i]; V.Y = d_VW[i]; V.Z = d_VZ[i];
    V.inf = u256_is_zero(V.Z);
    U256 VX, VZ; bool Vinf = false;
    {
        U256 s0 = ss[i];
        sm2_fixed_add_into_jacw_xonly(VX, VZ, Vinf, V, s0, tbl);
    }
    if (Vinf) { ok_out[i] = 0u; return; }

    U256 r0 = rs[i], e0 = es[i], zero = {{0,0,0,0,0,0,0,0}};
    if (!u256_lt_const(e0, DC_SM2_N)) fn_add(e0, e0, zero);
    U256 x_exp, x_exp_m, z2, rhs, diff;
    fn_sub(x_exp, r0, e0);
    fp_to_mont(x_exp_m, x_exp);
    fp_sqr(z2, VZ);
    fp_mul(rhs, x_exp_m, z2);
    fp_sub(diff, VX, rhs);
    if (u256_is_zero(diff)) { ok_out[i] = 1u; return; }

    // CRITICAL GUARD: x1 = x_exp + n is a valid F_p coordinate (< p) ONLY when x_exp < p - n!
    if (u256_lt_const(x_exp, DC_SM2_P_MINUS_N)) {
        U256 n_m; u256_load(n_m, DC_SM2_N_MONT_P);
        fp_add(x_exp_m, x_exp_m, n_m);
        fp_mul(rhs, x_exp_m, z2);
        fp_sub(diff, VX, rhs);
        ok_out[i] = u256_is_zero(diff) ? 1u : 0u;
        return;
    }
    ok_out[i] = 0u;
}

// 4. SM2 Verify v8.0 — Zero-Spill Scaled-Y W=2Y Software-Pipelined + x-only Final Add + Zero Inversion!
__global__ __launch_bounds__(32, 16)
void k_sm2_verify_loop_w5(uint8_t* __restrict__ ok_out,
                          const U256* __restrict__ rs, const U256* __restrict__ ss,
                          const U256* __restrict__ es, const Affine* __restrict__ d_t16,
                          const Affine* __restrict__ tbl, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // GB/T 32918.2 Step B1-B5: check 1 <= r < n, 1 <= s < n, and t = (r + s) mod n != 0!
    Jac V;
    {
        U256 r0 = rs[i], s0 = ss[i], n_u, t;
        u256_load(n_u, DC_SM2_N);
        auto lt_n = [&](const U256& x) {
            for (int k = 7; k >= 0; --k) if (x.v[k] != n_u.v[k]) return x.v[k] < n_u.v[k];
            return false;
        };
        if (u256_is_zero(r0) || !lt_n(r0) || u256_is_zero(s0) || !lt_n(s0)) { ok_out[i] = 0; return; }
        fn_add(t, r0, s0);
        if (u256_is_zero(t)) { ok_out[i] = 0; return; }
        sm2_unknown_mul_from_t16(V, d_t16, t, i, n); // stays in Scaled-Y W = 2*Y!
    }
    U256 VX, VZ; bool Vinf = false;
    {
        U256 s0 = ss[i];
        sm2_fixed_add_into_jacw_xonly(VX, VZ, Vinf, V, s0, tbl);
    }
    if (Vinf) { ok_out[i] = 0; return; }

    U256 r0 = rs[i], e0 = es[i], zero = {{0,0,0,0,0,0,0,0}};
    if (!u256_lt_const(e0, DC_SM2_N)) fn_add(e0, e0, zero);
    U256 x_exp, x_exp_m, z2, rhs, diff;
    fn_sub(x_exp, r0, e0);
    fp_to_mont(x_exp_m, x_exp);
    fp_sqr(z2, VZ);
    fp_mul(rhs, x_exp_m, z2);
    fp_sub(diff, VX, rhs);
    if (u256_is_zero(diff)) { ok_out[i] = 1u; return; }

    // CRITICAL GUARD: x1 = x_exp + n is a valid F_p coordinate (< p) ONLY when x_exp < p - n!
    if (u256_lt_const(x_exp, DC_SM2_P_MINUS_N)) {
        U256 n_m; u256_load(n_m, DC_SM2_N_MONT_P);
        fp_add(x_exp_m, x_exp_m, n_m);
        fp_mul(rhs, x_exp_m, z2);
        fp_sub(diff, VX, rhs);
        ok_out[i] = u256_is_zero(diff) ? 1u : 0u;
    } else {
        ok_out[i] = 0u;
    }
}

// ============================================================================
// GM/T 0003.2-2012 Appendix A.2 Standard Compliance Verification Kernel
// ============================================================================
__global__ void k_verify_sm2_tv(int* flags, const Affine* tbl) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const U256 dA = {{0x15897263u,0x0C23661Du,0x171B1B65u,0x2A519A55u,0x3DFF7979u,0x068C8D80u,0xBD433C6Cu,0x128B2FA8u}};
    const U256 k  = {{0x1FB2F96Fu,0x260DBAAEu,0xDD72B727u,0xC176D925u,0x4817663Fu,0x94F94E93u,0x385C175Cu,0x6CB28D99u}};
    const U256 e  = {{0xB9EFFE76u,0x5D42E3D9u,0x682D48BBu,0x9A87E6FCu,0x5C377FB1u,0x28476E00u,0xCD82B8B0u,0xB524F552u}};
    const U256 inv1d_R = {{0xC1E86623u,0x0DA62C88u,0x5B1DFDD6u,0xF17EC479u,0x963090FEu,0x35546BFFu,0x8F1D6B2Du,0xE9B2C261u}};
    const U256 dA_inv1d_R = {{0x3E1799DDu,0xF259D377u,0xA4E20229u,0x0E813B86u,0x69CF6F01u,0xCAAB9400u,0x70E294D2u,0x164D3D9Eu}};
    const U256 exp_pax = {{0x0CAF28DDu,0x8221DC81u,0x9DFAF3C5u,0x8A1AE051u,0xD57464AFu,0x50A3506Cu,0x25CBB561u,0xD5548C78u}};
    const U256 exp_pay = {{0xD479533Eu,0x4D168946u,0x53702726u,0xFED23086u,0x9445CF73u,0xE54E79A4u,0x8FE3D59Cu,0x92107376u}};
    const U256 exp_r = {{0x7595474Cu,0x5FDA0480u,0x1DC9C4DDu,0x9E47B655u,0xE06DC121u,0xE264673Du,0x24C78E7Bu,0xABCB7CFFu}};
    const U256 exp_s = {{0x59519D53u,0x661C605Eu,0xF8CC22D2u,0xDD230844u,0xCC8CA181u,0x2FF07B34u,0x7D6A5B69u,0x145C15A7u}};

    // 1. Check Fixed PMul XYZZ w=24 [dA]G == PA
    XYZZ jPA; sm2_fixed_mul_xyzz(jPA, dA, tbl);
    U256 izzz, iz, izz, ax, ay;
    fp_inv(izzz, jPA.ZZZ); fp_mul(iz, jPA.ZZ, izzz); fp_sqr(izz, iz);
    fp_mul(ax, jPA.X, izz); fp_mul(ay, jPA.Y, izzz);
    Affine PA; fp_from_mont(PA.x, ax); fp_from_mont(PA.y, ay);
    bool ok_pa = true;
    for (int i = 0; i < 8; ++i) if (PA.x.v[i] != exp_pax.v[i] || PA.y.v[i] != exp_pay.v[i]) ok_pa = false;
    flags[0] = ok_pa ? 1 : 0;

    // 2. Check Unknown PMul w=5 [dA]G == PA
    U256 gx_u, gy_u; u256_load(gx_u, DC_SM2_GX); u256_load(gy_u, DC_SM2_GY);
    Affine G; fp_to_mont(G.x, gx_u); fp_to_mont(G.y, gy_u);
    Jac jPA2; sm2_unknown_mul_jac(jPA2, G, dA);
    U256 zi, z2, z3;
    fp_inv(zi, jPA2.Z); fp_sqr(z2, zi); fp_mul(z3, z2, zi);
    fp_mul(ax, jPA2.X, z2); fp_mul(ay, jPA2.Y, z3);
    Affine PA2; fp_from_mont(PA2.x, ax); fp_from_mont(PA2.y, ay);
    bool ok_unk = true;
    for (int i = 0; i < 8; ++i) if (PA2.x.v[i] != exp_pax.v[i] || PA2.y.v[i] != exp_pay.v[i]) ok_unk = false;
    flags[1] = ok_unk ? 1 : 0;

    // 3. Check x-only XYZZ Sign (r, s) == GM/T 0003.2 Appendix A.2
    U256 P1X, P1ZZ; sm2_fixed_mul_xonly(P1X, P1ZZ, k, tbl);
    fp_inv(izz, P1ZZ); fp_mul(ax, P1X, izz);
    U256 x1, r, t1, t2, s, zero = {{0,0,0,0,0,0,0,0}};
    fp_from_mont(x1, ax); fn_add(x1, x1, zero);
    fn_add(r, e, x1);
    fn_mul(t1, k, inv1d_R);
    fn_mul(t2, r, dA_inv1d_R);
    fn_sub(s, t1, t2);
    bool ok_sign = true;
    for (int i = 0; i < 8; ++i) if (r.v[i] != exp_r.v[i] || s.v[i] != exp_s.v[i]) ok_sign = false;
    flags[2] = ok_sign ? 1 : 0;

    // 4. Check Zero-Inversion Verify on (r, s, e, PA)
    U256 t; fn_add(t, r, s);
    Affine PA_m; fp_to_mont(PA_m.x, exp_pax); fp_to_mont(PA_m.y, exp_pay);
    Jac V;
    sm2_unknown_mul_jac(V, PA_m, t);
    if (!V.inf) fp_dbl(V.Y, V.Y);
    U256 VX, VZ; bool Vinf = false;
    sm2_fixed_add_into_jacw_xonly(VX, VZ, Vinf, V, s, tbl);
    U256 x_exp, x_exp_m, rhs, diff; fn_sub(x_exp, r, e);
    fp_to_mont(x_exp_m, x_exp);
    fp_sqr(z2, VZ); fp_mul(rhs, x_exp_m, z2);
    fp_sub(diff, VX, rhs);
    flags[3] = (!Vinf && u256_is_zero(diff)) ? 1 : 0;

    // 5. Check Zero-Mul Solinas Wuille-Maxwell divsteps2 fp_inv == Fermat across edge cases + 600+ step counterexamples!
    int ok_inv = 1;
    U256 one_u = {{1u,0,0,0,0,0,0,0}}, zero_u = {{0,0,0,0,0,0,0,0}}, r1_u, pm1_u;
    u256_load(r1_u, DC_SM2_P_R1);
    fp_sub(pm1_u, zero_u, one_u);
    // Proven counterexamples that broke old delta+=1 divsteps at 600 steps (required 601-603 steps):
    const U256 cex1 = {{0x1B48530Du,0x09AED95Fu,0x8B171566u,0x2F7C1924u,0x30A4E51Au,0xD577ACB4u,0x9E33E9FBu,0x00000013u}};
    const U256 cex2 = {{0x1B48530Du,0x09AED95Fu,0x8B171566u,0x2F7C1924u,0x30A4E51Au,0xD577ACB4u,0xE33E9FBDu,0x00000051u}};
    U256 cases[7] = { zero_u, one_u, r1_u, pm1_u, dA, cex1, cex2 };
    for (int c = 0; c < 7; ++c) {
        U256 a_div, a_ct, a_fer;
        fp_inv(a_div, cases[c]);
        fp_inv_ct(a_ct, cases[c]);
        fp_inv_fermat(a_fer, cases[c]);
        if (c == 0) {
            if (!u256_is_zero(a_div) || !u256_is_zero(a_ct)) ok_inv = 0;
        } else {
            for (int j = 0; j < 8; ++j)
                if (a_div.v[j] != a_fer.v[j] || a_ct.v[j] != a_fer.v[j]) ok_inv = 0;
        }
    }
    flags[4] = ok_inv;
}



// ============================================================================
// Tier-1 Benchmark Helpers: Unbiased Full-Range SplitMix64 Scalars & Distinct Multi-Keypairs
// ============================================================================
__global__ void k_sm2_fill_scalars(U256* out, int n, uint64_t salt, bool for_privkey) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t st = ((uint64_t)(uint32_t)i + 1ULL) * 0x9E3779B97F4A7C15ULL ^ salt;
    auto nxt = [&]() -> uint64_t {
        st += 0x9E3779B97F4A7C15ULL;
        uint64_t x = st;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31);
    };
    U256 v;
    for (;;) {
        for (int w = 0; w < 4; ++w) {
            uint64_t q = nxt();
            v.v[2 * w]     = (uint32_t)q;
            v.v[2 * w + 1] = (uint32_t)(q >> 32);
        }
        bool ok = !u256_is_zero(v) && (for_privkey ? u256_lt_const(v, DC_SM2_NM1) : u256_lt_const(v, DC_SM2_N));
        if (ok) break;
    }
    out[i] = v;
}

// Precompute distinct (1+d_i)^-1*R and d_i*(1+d_i)^-1*R mod n for N_UNK distinct private keys!
__global__ void k_sm2_prep_sign_params(U256* inv1d_R_out, U256* dA_inv1d_R_out, const U256* ds, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    U256 d = ds[i], one = {{1u,0,0,0,0,0,0,0}}, d1, inv_r2, inv_r, d_inv_r;
    fn_add(d1, d, one);
    fn_inv_divsteps2(inv_r2, d1);   // (1+d)^-1 * R^2
    fn_mul(inv_r, inv_r2, one);     // (1+d)^-1 * R
    fn_mul(d_inv_r, d, inv_r2);     // d * (1+d)^-1 * R
    inv1d_R_out[i] = inv_r;
    dA_inv1d_R_out[i] = d_inv_r;
}

bool verify_sm2_cuda(bool verbose) {
    size_t tbl_bytes = (size_t)SM2_TBL_ENTRIES * sizeof(Affine);
    Affine* d_tbl; int* d_flags;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_tbl, tbl_bytes));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_flags, 5 * sizeof(int)));
    build_sm2_table_w24(d_tbl);
    k_verify_sm2_tv<<<1, 1>>>(d_flags, d_tbl);
    int flags[5] = {0};
    GUOMI_CUDA_CHECK(cudaMemcpy(flags, d_flags, 5 * sizeof(int), cudaMemcpyDeviceToHost));

    // Verify k_sm2_verify_loop_w5 rejects forged x_exp >= p - n wraparound AND accepts valid App A.2 sig!
    bool ok_forgery_guard = false;
    {
        const U256 exp_pax = {{0x0CAF28DDu,0x8221DC81u,0x9DFAF3C5u,0x8A1AE051u,0xD57464AFu,0x50A3506Cu,0x25CBB561u,0xD5548C78u}};
        const U256 exp_pay = {{0xD479533Eu,0x4D168946u,0x53702726u,0xFED23086u,0x9445CF73u,0xE54E79A4u,0x8FE3D59Cu,0x92107376u}};
        const U256 e_valid = {{0xB9EFFE76u,0x5D42E3D9u,0x682D48BBu,0x9A87E6FCu,0x5C377FB1u,0x28476E00u,0xCD82B8B0u,0xB524F552u}};
        const U256 r_valid = {{0x7595474Cu,0x5FDA0480u,0x1DC9C4DDu,0x9E47B655u,0xE06DC121u,0xE264673Du,0x24C78E7Bu,0xABCB7CFFu}};
        const U256 s_valid = {{0x59519D53u,0x661C605Eu,0xF8CC22D2u,0xDD230844u,0xCC8CA181u,0x2FF07B34u,0x7D6A5B69u,0x145C15A7u}};
        // e_forged = (e_valid - (p - n)) mod n -> x_exp = (r - e_forged) mod n = x1 + (p - n) -> (x_exp + n) mod p == x1!
        const uint32_t pmn[8] = {0xC62ABEDCu,0xAC440BF6u,0xDE39FAD5u,0x8DFC2093u,0u,0u,0u,0u};
        const uint32_t nv[8]  = {0x39D54123u,0x53BBF409u,0x21C6052Bu,0x7203DF6Bu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFEu};
        U256 e_forged{};
        uint64_t bw = 0;
        for (int i = 0; i < 8; ++i) {
            uint64_t a = e_valid.v[i], b = (uint64_t)pmn[i] + bw;
            e_forged.v[i] = (uint32_t)(a - b);
            bw = (a < b) ? 1ULL : 0ULL;
        }
        if (bw) {
            uint64_t cy = 0;
            for (int i = 0; i < 8; ++i) {
                uint64_t s = (uint64_t)e_forged.v[i] + nv[i] + cy;
                e_forged.v[i] = (uint32_t)s; cy = s >> 32;
            }
        }
        Affine h_PA[2] = {{exp_pax, exp_pay}, {exp_pax, exp_pay}};
        U256 h_r[2] = {r_valid, r_valid}, h_s[2] = {s_valid, s_valid}, h_e[2] = {e_valid, e_forged};
        Affine *d_pa_t, *d_t16_t; U256 *d_r_t, *d_s_t, *d_e_t; uint8_t *d_ok_t;
        GUOMI_CUDA_CHECK(cudaMalloc(&d_pa_t, 2 * sizeof(Affine)));
        GUOMI_CUDA_CHECK(cudaMalloc(&d_t16_t, 32 * sizeof(Affine)));
        GUOMI_CUDA_CHECK(cudaMalloc(&d_r_t, 2 * sizeof(U256)));
        GUOMI_CUDA_CHECK(cudaMalloc(&d_s_t, 2 * sizeof(U256)));
        GUOMI_CUDA_CHECK(cudaMalloc(&d_e_t, 2 * sizeof(U256)));
        GUOMI_CUDA_CHECK(cudaMalloc(&d_ok_t, 2));
        GUOMI_CUDA_CHECK(cudaMemcpy(d_pa_t, h_PA, sizeof(h_PA), cudaMemcpyHostToDevice));
        GUOMI_CUDA_CHECK(cudaMemcpy(d_r_t, h_r, sizeof(h_r), cudaMemcpyHostToDevice));
        GUOMI_CUDA_CHECK(cudaMemcpy(d_s_t, h_s, sizeof(h_s), cudaMemcpyHostToDevice));
        GUOMI_CUDA_CHECK(cudaMemcpy(d_e_t, h_e, sizeof(h_e), cudaMemcpyHostToDevice));
        k_sm2_precomp_w5_v8<1><<<1, 64>>>(d_t16_t, d_pa_t, 2);
        k_sm2_verify_loop_w5<<<1, 32>>>(d_ok_t, d_r_t, d_s_t, d_e_t, d_t16_t, d_tbl, 2);
        uint8_t h_ok_t[2] = {0, 1}, h_ok_s[2] = {0, 1};
        GUOMI_CUDA_CHECK(cudaMemcpy(h_ok_t, d_ok_t, 2, cudaMemcpyDeviceToHost));
        U256* d_vtmp;
        GUOMI_CUDA_CHECK(cudaMalloc(&d_vtmp, 6 * sizeof(U256)));
        k_sm2_verify_s1<<<1, 32>>>(d_vtmp, d_vtmp + 2, d_vtmp + 4, d_ok_t, d_r_t, d_s_t, d_t16_t, 2);
        k_sm2_verify_s2<<<1, 32>>>(d_ok_t, d_vtmp, d_vtmp + 2, d_vtmp + 4, d_r_t, d_s_t, d_e_t, d_tbl, 2);
        GUOMI_CUDA_CHECK(cudaMemcpy(h_ok_s, d_ok_t, 2, cudaMemcpyDeviceToHost));
        cudaFree(d_vtmp);
        cudaFree(d_pa_t); cudaFree(d_t16_t); cudaFree(d_r_t); cudaFree(d_s_t); cudaFree(d_e_t); cudaFree(d_ok_t);
        ok_forgery_guard = (h_ok_t[0] == 1u && h_ok_t[1] == 0u && h_ok_s[0] == 1u && h_ok_s[1] == 0u);
    }
    cudaFree(d_tbl); cudaFree(d_flags);

    // Public SM2 API self-tests (comb pubkey, unbiased sign, zero-inv verify, GPU ZA+SM3, strict DER, invalid keys)
    bool ok_pub_api = true;
    {
        const uint8_t dA_be[32] = {
            0x12,0x8B,0x2F,0xA8,0xBD,0x43,0x3C,0x6C,0x06,0x8C,0x8D,0x80,0x3D,0xFF,0x79,0x79,
            0x2A,0x51,0x9A,0x55,0x17,0x1B,0x1B,0x65,0x0C,0x23,0x66,0x1D,0x15,0x89,0x72,0x63
        };
        const uint8_t exp_PA_be[64] = {
            0xD5,0x54,0x8C,0x78,0x25,0xCB,0xB5,0x61,0x50,0xA3,0x50,0x6C,0xD5,0x74,0x64,0xAF,
            0x8A,0x1A,0xE0,0x51,0x9D,0xFA,0xF3,0xC5,0x82,0x21,0xDC,0x81,0x0C,0xAF,0x28,0xDD,
            0x92,0x10,0x73,0x76,0x8F,0xE3,0xD5,0x9C,0xE5,0x4E,0x79,0xA4,0x94,0x45,0xCF,0x73,
            0xFE,0xD2,0x30,0x86,0x53,0x70,0x27,0x26,0x4D,0x16,0x89,0x46,0xD4,0x79,0x53,0x3E
        };
        uint8_t got_PA[64] = {0};
        ok_pub_api &= pubkey_from_privkey_cuda(dA_be, got_PA, 1);
        ok_pub_api &= (memcmp(got_PA, exp_PA_be, 64) == 0);
        // Reject invalid private keys: d = 0, d = n - 1, d = n
        uint8_t bad_d0[32] = {0};
        uint8_t bad_dnm1[32] = {
            0xFF,0xFF,0xFF,0xFE,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
            0x72,0x03,0xDF,0x6B,0x21,0xC6,0x05,0x2B,0x53,0xBB,0xF4,0x09,0x39,0xD5,0x41,0x22
        };
        uint8_t bad_dn[32] = {
            0xFF,0xFF,0xFF,0xFE,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
            0x72,0x03,0xDF,0x6B,0x21,0xC6,0x05,0x2B,0x53,0xBB,0xF4,0x09,0x39,0xD5,0x41,0x23
        };
        ok_pub_api &= !pubkey_from_privkey_cuda(bad_d0, got_PA, 1);
        ok_pub_api &= !pubkey_from_privkey_cuda(bad_dnm1, got_PA, 1);
        ok_pub_api &= !pubkey_from_privkey_cuda(bad_dn, got_PA, 1);
        uint8_t dgst[32] = {1,2,3}, sig[64] = {0};
        ok_pub_api &= !sign_digests_batch_cuda(bad_d0, dgst, sig, 1);
        ok_pub_api &= !sign_digests_batch_cuda(bad_dnm1, dgst, sig, 1);
        ok_pub_api &= !sign_digests_batch_cuda(bad_dn, dgst, sig, 1);

        // Message-level GPU ZA+SM3 sign/verify + CPU digest cross-check + tamper + strict DER checks
        const char* id_str = "alice_v93_test";
        const char* msg_str = "guomi-gpu v12.0 strict SM2 audit message";
        size_t ioff = 0, ilen = strlen(id_str), moff = 0, mlen = strlen(msg_str);
        uint8_t valid = 0, bad_valid = 1;
        ok_pub_api &= sign_messages_batch_cuda(dA_be, exp_PA_be,
            reinterpret_cast<const uint8_t*>(id_str), &ioff, &ilen,
            reinterpret_cast<const uint8_t*>(msg_str), &moff, &mlen, sig, 1);
        ok_pub_api &= verify_messages_batch_cuda(exp_PA_be,
            reinterpret_cast<const uint8_t*>(id_str), &ioff, &ilen,
            reinterpret_cast<const uint8_t*>(msg_str), &moff, &mlen, sig, &valid, 1);
        ok_pub_api &= (valid == 1u);
        // Cross-check GPU digest == CPU compute_msg_digest_cpu via verify_digests_batch_cuda
        uint8_t cpu_e[32];
        compute_msg_digest_cpu(exp_PA_be, reinterpret_cast<const uint8_t*>(id_str), ilen,
                               reinterpret_cast<const uint8_t*>(msg_str), mlen, cpu_e);
        uint8_t v_cpu_e = 0;
        ok_pub_api &= verify_digests_batch_cuda(exp_PA_be, cpu_e, sig, &v_cpu_e, 1);
        ok_pub_api &= (v_cpu_e == 1u);
        // Reject tampered sig, off-curve pubkey, id_len >= 8192, nullptr with nonzero len
        uint8_t bad_sig[64]; memcpy(bad_sig, sig, 64); bad_sig[63] ^= 1u;
        ok_pub_api &= verify_digests_batch_cuda(exp_PA_be, cpu_e, bad_sig, &bad_valid, 1) && (bad_valid == 0u);
        uint8_t bad_pub[64]; memcpy(bad_pub, exp_PA_be, 64); bad_pub[63] ^= 1u;
        bad_valid = 1;
        ok_pub_api &= verify_digests_batch_cuda(bad_pub, cpu_e, sig, &bad_valid, 1) && (bad_valid == 0u);
        size_t huge_ilen = 8192;
        ok_pub_api &= !sign_messages_batch_cuda(dA_be, exp_PA_be, reinterpret_cast<const uint8_t*>(id_str), &ioff, &huge_ilen,
                                                reinterpret_cast<const uint8_t*>(msg_str), &moff, &mlen, sig, 1);
        ok_pub_api &= !sign_messages_batch_cuda(dA_be, exp_PA_be, nullptr, &ioff, &ilen,
                                                reinterpret_cast<const uint8_t*>(msg_str), &moff, &mlen, sig, 1);
        // Strict DER checks
        uint8_t der[72], raw2[64]; size_t dlen = sizeof(der);
        ok_pub_api &= sig_raw_to_der_cpu(sig, der, &dlen);
        ok_pub_api &= sig_der_to_raw_cpu(der, dlen, raw2) && (memcmp(sig, raw2, 64) == 0);
        // Negative ASN.1 INTEGER (0x80 MSB without leading 0x00) -> MUST reject!
        const uint8_t der_neg[] = {0x30,0x06, 0x02,0x01,0x80, 0x02,0x01,0x01};
        ok_pub_api &= !sig_der_to_raw_cpu(der_neg, sizeof(der_neg), raw2);
        // Non-minimal leading 0x00 before 0x01 (< 0x80) -> MUST reject!
        const uint8_t der_pad[] = {0x30,0x07, 0x02,0x02,0x00,0x01, 0x02,0x01,0x01};
        ok_pub_api &= !sig_der_to_raw_cpu(der_pad, sizeof(der_pad), raw2);
        // Double leading zero -> MUST reject!
        const uint8_t der_dbl0[] = {0x30,0x08, 0x02,0x03,0x00,0x00,0x80, 0x02,0x01,0x01};
        ok_pub_api &= !sig_der_to_raw_cpu(der_dbl0, sizeof(der_dbl0), raw2);
        // Zero integer r=0 -> MUST reject!
        const uint8_t der_zero[] = {0x30,0x06, 0x02,0x01,0x00, 0x02,0x01,0x01};
        ok_pub_api &= !sig_der_to_raw_cpu(der_zero, sizeof(der_zero), raw2);
        // Long-form length 0x81 -> MUST reject!
        const uint8_t der_long[] = {0x30,0x81,0x06, 0x02,0x01,0x01, 0x02,0x01,0x01};
        ok_pub_api &= !sig_der_to_raw_cpu(der_long, sizeof(der_long), raw2);
    }

    if (verbose) {
        printf("[SM2 Verify] GM/T 0003 Fixed PMul [dA]G == PA     : %s\n", flags[0] ? "PASS" : "FAIL");
        printf("[SM2 Verify] GM/T 0003 Unknown PMul [dA]G == PA   : %s\n", flags[1] ? "PASS" : "FAIL");
        printf("[SM2 Verify] GM/T 0003.2 Appendix A.2 Sign (r,s)  : %s\n", flags[2] ? "PASS" : "FAIL");
        printf("[SM2 Verify] GM/T 0003.2 Zero-Inv Verify          : %s\n", flags[3] ? "PASS" : "FAIL");
        printf("[SM2 Verify] Divsteps2 fp_inv == Fermat (+2 cex)  : %s\n", flags[4] ? "PASS" : "FAIL");
        printf("[SM2 Verify] Zero-Inv Verify Forgery Guard (p-n)  : %s\n", ok_forgery_guard ? "PASS" : "FAIL");
        printf("[SM2 Verify] Public SM2 API + Strict DER + Range  : %s\n", ok_pub_api ? "PASS" : "FAIL");
    }
    return flags[0] && flags[1] && flags[2] && flags[3] && flags[4] && ok_forgery_guard && ok_pub_api;
}

void run_sm2_benchmark(int runs) {
    GpuHwInfo hw = query_gpu_hw_info();
    const int sms = hw.num_sms;
    size_t tbl_bytes = (size_t)SM2_TBL_ENTRIES * sizeof(Affine);
    Affine* d_tbl;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_tbl, tbl_bytes));
    auto t_tbl0 = std::chrono::high_resolution_clock::now();
    build_sm2_table_w24(d_tbl);
    auto t_tbl1 = std::chrono::high_resolution_clock::now();
    double tbl_build_ms = std::chrono::duration<double, std::milli>(t_tbl1 - t_tbl0).count();
    printf("[SM2 Precomp] w=%d Fixed-Base Table: %.2f MB VRAM | Build time: %.2f ms\n",
           SM2_FIX_W, tbl_bytes / 1048576.0, tbl_build_ms);
    reset_l2_persisting_window(0);

    const int unit      = sms * 64 * 256;
    const int TILE_SIGN = sms * 64 * 128;
    const int TILE_FIX  = sms * 64 * 64;
    const int TILE_U    = sms * 64 * 8; // v12.0: 18.0 MiB d_t16 on 36 SMs -> 100% L2-resident!
    auto pin_l2_normal_miss = [](void* ptr, size_t bytes) {
#ifdef GUOMI_ENABLE_MACA
        (void)ptr; (void)bytes;
        return;
#else
        int dev = active_cuda_device();
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess || prop.persistingL2CacheMaxSize <= 0) return;
        size_t limit = std::min((size_t)prop.persistingL2CacheMaxSize, bytes);
        if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, limit) != cudaSuccess) { (void)cudaGetLastError(); return; }
        cudaStreamAttrValue attr = {};
        attr.accessPolicyWindow.base_ptr = ptr;
        attr.accessPolicyWindow.num_bytes = std::min(bytes, (size_t)prop.accessPolicyMaxWindowSize);
        attr.accessPolicyWindow.hitRatio = 1.0f;
        attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
        if (cudaStreamSetAttribute(0, cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) (void)cudaGetLastError();
#endif
    };
    size_t avail = (hw.vram_bytes > (6800ULL << 20)) ? (hw.vram_bytes - (6800ULL << 20)) : (2500ULL << 20);
    int unk_mult = (sms == 36) ? 2 : std::max(1, std::min(4, (int)((avail * 35 / 100) / ((size_t)unit * 1088ULL))));
    int fast_mult = (sms == 36) ? 16 : std::max(4, std::min(16, (int)((avail * 55 / 100) / ((size_t)unit * 384ULL))));
    fast_mult = std::max(unk_mult, (fast_mult / unk_mult) * unk_mult);
    const int N_UNK  = unit * unk_mult;
    const int N_VER  = std::max(sms * 64 * 128, (sms == 36) ? unit : (N_UNK / 2));
    const int N_FAST = unit * fast_mult;

    U256 *d_e, *d_k, *d_d, *d_inv1d_R, *d_dA_inv1d_R, *d_r, *d_s, *d_X, *d_Y, *d_ZZ, *d_ZZZ;
    Affine *d_PA, *d_out, *d_t16;
    uint8_t *d_ok;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_e,          (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_k,          (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_d,          (size_t)N_UNK  * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_inv1d_R,    (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_dA_inv1d_R, (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_r,          (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_s,          (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_X,          (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_Y,          (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_ZZ,         (size_t)N_FAST * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_ZZZ,        (size_t)4 * TILE_FIX * sizeof(U256)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_PA,         (size_t)N_UNK  * sizeof(Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_out,        (size_t)N_FAST * sizeof(Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_t16,        (size_t)16 * TILE_U * sizeof(Affine)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_ok,         (size_t)N_VER));

    // L2-resident wave-aligned pipelines (18.0 MiB contiguous d_ZZZ pinned in persisting L2!)
    auto run_sign_v7 = [&](int n) {
        for (int off = 0; off < n; off += TILE_SIGN) {
            int cur = (n - off < TILE_SIGN) ? (n - off) : TILE_SIGN;
            k_sm2_sign_s1<<<cur / SM2_HOT_BS, SM2_HOT_BS>>>(d_ZZZ, d_ZZZ + cur, d_k + off, d_tbl, cur);
#if defined(__MACACC__)
            k_sm2_sign_s2<16><<<(cur / 16) / SM2_HOT_BS, SM2_HOT_BS>>>(
                d_r + off, d_s + off, d_ZZZ, d_ZZZ + cur, d_e + off, d_k + off,
                d_inv1d_R + off, d_dA_inv1d_R + off, cur / 16);
#else
            k_sm2_sign_s2<32><<<(cur / 32) / 32, 32>>>(
                d_r + off, d_s + off, d_ZZZ, d_ZZZ + cur, d_e + off, d_k + off,
                d_inv1d_R + off, d_dA_inv1d_R + off, cur / 32);
#endif
        }
    };
    auto run_fixed_v7 = [&](int n) {
        for (int off = 0; off < n; off += TILE_FIX) {
            int cur = (n - off < TILE_FIX) ? (n - off) : TILE_FIX;
            k_sm2_fixed_s1<<<cur / SM2_HOT_BS, SM2_HOT_BS>>>(d_ZZZ, d_k + off, d_tbl, cur);
#if defined(__MACACC__)
            k_sm2_fixed_s2<16><<<(cur / 16) / SM2_HOT_BS, SM2_HOT_BS>>>(d_out + off, d_ZZZ, cur / 16, cur);
#else
            k_sm2_fixed_s2<16><<<(cur / 16) / 32, 32>>>(d_out + off, d_ZZZ, cur / 16, cur);
#endif
        }
    };
    auto run_verify_v7 = [&](int n) {
        for (int off = 0; off < n; off += TILE_U) {
            int cur = (n - off < TILE_U) ? (n - off) : TILE_U;
            k_sm2_precomp_w5_v8<1, 64, 8><<<(cur + 63) / 64, 64>>>(d_t16, d_PA + off, cur);
            k_sm2_verify_s1<<<cur / SM2_HOT_BS, SM2_HOT_BS>>>(d_ZZZ, d_ZZZ + cur, d_ZZZ + (size_t)2 * cur, d_ok + off, d_r + off, d_s + off, d_t16, cur);
            k_sm2_verify_s2<<<cur / SM2_HOT_BS, SM2_HOT_BS>>>(d_ok + off, d_ZZZ, d_ZZZ + cur, d_ZZZ + (size_t)2 * cur, d_r + off, d_s + off, d_e + off, d_tbl, cur);
        }
    };
    auto run_unk_v7 = [&](int n) {
        for (int off = 0; off < n; off += TILE_U) {
            int cur = (n - off < TILE_U) ? (n - off) : TILE_U;
            k_sm2_precomp_w5_v8<1, 64, 8><<<(cur + 63) / 64, 64>>>(d_t16, d_PA + off, cur);
            k_sm2_unk_loop_w5_jac<<<cur / SM2_HOT_BS, SM2_HOT_BS>>>(d_X + off, d_Y + off, d_ZZ + off, d_t16, d_k + off, cur);
        }
        k_sm2_unk_to_aff_v5<32><<<((n / 32) + 63) / 64, 64>>>(d_out, d_X, d_Y, d_ZZ, n / 32);
    };

    // Unbiased full-range [1, n-1] digests/nonces + N_UNK DISTINCT valid keypairs (d_i, PA_i = [d_i]G)!
    k_sm2_fill_scalars<<<N_FAST / 256, 256>>>(d_e, N_FAST, 0x1111111122222222ULL, false);
    k_sm2_fill_scalars<<<N_FAST / 256, 256>>>(d_k, N_FAST, 0x3333333344444444ULL, false);
    k_sm2_fill_scalars<<<N_UNK  / 256, 256>>>(d_d, N_UNK,  0x5555555566666666ULL, true);
    k_sm2_prep_sign_params<<<N_UNK / 64, 64>>>(d_inv1d_R, d_dA_inv1d_R, d_d, N_UNK);
    // Derive N_UNK distinct public keys PA_i = [d_i]G via fixed-base pipeline!
    for (int off = 0; off < N_UNK; off += TILE_FIX) {
        int cur = (N_UNK - off < TILE_FIX) ? (N_UNK - off) : TILE_FIX;
        k_sm2_fixed_s1<<<cur / SM2_HOT_BS, SM2_HOT_BS>>>(d_ZZZ, d_d + off, d_tbl, cur);
#if defined(__MACACC__)
        k_sm2_fixed_s2<16><<<(cur / 16) / SM2_HOT_BS, SM2_HOT_BS>>>(d_PA + off, d_ZZZ, cur / 16, cur);
#else
        k_sm2_fixed_s2<16><<<(cur / 16) / 32, 32>>>(d_PA + off, d_ZZZ, cur / 16, cur);
#endif
    }
    for (int rep = 1; rep < N_FAST / N_UNK; ++rep) {
        GUOMI_CUDA_CHECK(cudaMemcpy(d_inv1d_R    + (size_t)rep * N_UNK, d_inv1d_R,    (size_t)N_UNK * sizeof(U256), cudaMemcpyDeviceToDevice));
        GUOMI_CUDA_CHECK(cudaMemcpy(d_dA_inv1d_R + (size_t)rep * N_UNK, d_dA_inv1d_R, (size_t)N_UNK * sizeof(U256), cudaMemcpyDeviceToDevice));
    }
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());

    for (int w = 0; w < 3; ++w) run_sign_v7(N_FAST);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());

    const double tbl_mb = tbl_bytes / 1048576.0;
    const int key_reuse = N_FAST / N_UNK;
    auto print_sm2_row = [&](const BenchResult& r, size_t n_uniq, size_t n_chk) {
        printf("%-22s | N=%8zu (uniq=%7zu, chk=%7zu) | mean=%7.2f ms (med=%7.2f p95=%7.2f) | %12.1f op/s | CV=%.3f%%\n",
               r.name.c_str(), r.batch_size, n_uniq, n_chk, r.mean_ms, r.median_ms, r.p95_ms, r.throughput_ops, r.cv_pct);
        fflush(stdout);
    };
    auto log_sm2_row = [&](const BenchResult& r, const char* kpath, size_t n_uniq, size_t n_chk, size_t n_att,
                           double t_mb, double p_ms, const char* vmethod, bool tamper_chk, bool ok) {
        BenchLogRecord rec{};
        rec.tier = "T1"; rec.family = "SM2"; rec.operation = r.name; rec.kernel_path = kpath;
        rec.verify_method = vmethod;
        rec.batch_size = r.batch_size; rec.n_unique = n_uniq; rec.n_checked = n_chk; rec.n_attempted = n_att;
        rec.checked_runs = 1;
        rec.table_mb = t_mb; rec.precomp_ms = p_ms;
        rec.tamper_checked = tamper_chk; rec.verified = ok; rec.res = r;
        (void)append_bench_jsonl(rec);
    };

    auto verify_sm2_pmul_direct = [&](const Affine* d_out_buf, const Affine* d_in_pts,
                                      const U256* d_sc_in, int N, size_t& matched_out) -> bool {
        const int H = 16; // 16 head + 16 tail = 32 directly verified timed outputs
        Affine* d_ref = nullptr;
        GUOMI_CUDA_CHECK(cudaMalloc(&d_ref, (size_t)H * sizeof(Affine)));
        std::vector<Affine> h_got_h(H), h_exp_h(H), h_got_t(H), h_exp_t(H);
        k_sm2_ref_pmul<<<1, H>>>(d_ref, d_in_pts, d_sc_in, H);
        GUOMI_CUDA_CHECK(cudaGetLastError());
        GUOMI_CUDA_CHECK(cudaMemcpy(h_got_h.data(), d_out_buf, (size_t)H * sizeof(Affine), cudaMemcpyDeviceToHost));
        GUOMI_CUDA_CHECK(cudaMemcpy(h_exp_h.data(), d_ref,     (size_t)H * sizeof(Affine), cudaMemcpyDeviceToHost));
        int tail_off = N - H;
        k_sm2_ref_pmul<<<1, H>>>(d_ref, d_in_pts ? (d_in_pts + tail_off) : nullptr, d_sc_in + tail_off, H);
        GUOMI_CUDA_CHECK(cudaGetLastError());
        GUOMI_CUDA_CHECK(cudaMemcpy(h_got_t.data(), d_out_buf + tail_off, (size_t)H * sizeof(Affine), cudaMemcpyDeviceToHost));
        GUOMI_CUDA_CHECK(cudaMemcpy(h_exp_t.data(), d_ref,                (size_t)H * sizeof(Affine), cudaMemcpyDeviceToHost));
        cudaFree(d_ref);
        matched_out = 0;
        for (int i = 0; i < H; ++i) {
            if (memcmp(&h_got_h[i], &h_exp_h[i], sizeof(Affine)) == 0) ++matched_out;
            if (memcmp(&h_got_t[i], &h_exp_t[i], sizeof(Affine)) == 0) ++matched_out;
        }
        bool distinct = (memcmp(&h_got_h[0], &h_got_h[1], sizeof(Affine)) != 0)
                     && (memcmp(&h_got_h[0], &h_got_t[0], sizeof(Affine)) != 0);
        return (matched_out == (size_t)(2 * H)) && distinct;
    };

    printf("\n=== SM2 Tier-1 Device-Resident Benchmarks on %s (%s: Table=%.2f MiB, w=%d, Precomp=%.2f ms, DistinctKeys=%d, KeyReuse=%dx) ===\n",
           hw.name, GUOMI_VERSION_STR, tbl_mb, SM2_FIX_W, tbl_build_ms, N_UNK, key_reuse);

    pin_l2_normal_miss(d_ZZZ, (size_t)4 * TILE_FIX * sizeof(U256));
    auto res_sign = run_cuda_benchmark("SM2 Sign", N_FAST, 0, [&]() {
        run_sign_v7(N_FAST);
    }, 5, runs);
    print_sm2_row(res_sign, (size_t)N_UNK, (size_t)N_VER);

    auto res_fixed = run_cuda_benchmark("SM2 Fixed PMul", N_FAST, 0, [&]() {
        run_fixed_v7(N_FAST);
    }, 5, runs);
    reset_l2_persisting_window(0);
    // Direct post-timing verification of timed SM2 Fixed PMul outputs (16 head + 16 tail) BEFORE buffer reuse!
    size_t match_fix = 0;
    {
        bool ok_fix = verify_sm2_pmul_direct(d_out, nullptr, d_k, N_FAST, match_fix);
        print_sm2_row(res_fixed, (size_t)N_FAST, match_fix);
        log_sm2_row(res_fixed, "w=24", (size_t)N_FAST, match_fix, 32, tbl_mb, tbl_build_ms, "gpu_ref_sampled", false, ok_fix);
        if (!ok_fix) {
            fprintf(stderr, "FATAL: SM2 Fixed PMul post-bench direct verification FAILED (%zu / 32)!\n", match_fix);
            exit(1);
        }
    }

    pin_l2_normal_miss(d_t16, (size_t)16 * TILE_U * sizeof(Affine));
    auto res_verify = run_cuda_benchmark("SM2 Verify", N_VER, 0, [&]() {
        run_verify_v7(N_VER);
    }, 5, runs);
    print_sm2_row(res_verify, (size_t)N_VER, (size_t)N_VER);

    // STRICT post-benchmark check BEFORE logging JSONL: ALL N_VER distinct multi-key signatures verified VALID on GPU!
    // Note: SM2 Sign produces N_FAST signatures and Verify checks the first N_VER (subset) -> labeled gpu_verify_subset+tamper!
    {
        std::vector<uint8_t> h_ok(N_VER);
        GUOMI_CUDA_CHECK(cudaMemcpy(h_ok.data(), d_ok, N_VER, cudaMemcpyDeviceToHost));
        int valid_cnt = 0; for (uint8_t v : h_ok) valid_cnt += (v != 0);
        // Also tamper signature 0 and verify rejection!
        U256 r0_orig;
        GUOMI_CUDA_CHECK(cudaMemcpy(&r0_orig, d_r, sizeof(U256), cudaMemcpyDeviceToHost));
        U256 r0_bad = r0_orig; r0_bad.v[0] ^= 1u;
        GUOMI_CUDA_CHECK(cudaMemcpy(d_r, &r0_bad, sizeof(U256), cudaMemcpyHostToDevice));
        run_verify_v7(TILE_U);
        uint8_t bad_ok = 1;
        GUOMI_CUDA_CHECK(cudaMemcpy(&bad_ok, d_ok, 1, cudaMemcpyDeviceToHost));
        GUOMI_CUDA_CHECK(cudaMemcpy(d_r, &r0_orig, sizeof(U256), cudaMemcpyHostToDevice));
        bool sv_ok = (valid_cnt == N_VER && bad_ok == 0u);
        log_sm2_row(res_sign,   "w=24+precomp-inv1d", (size_t)N_UNK, (size_t)valid_cnt, (size_t)N_VER, tbl_mb, tbl_build_ms, "gpu_verify_subset+tamper", true, sv_ok);
        log_sm2_row(res_verify, "w=24+w5-0inv",       (size_t)N_VER, (size_t)valid_cnt, (size_t)N_VER, tbl_mb, tbl_build_ms, "gpu_verify_full+tamper",   true, sv_ok);
        printf("[SM2 Batch Check] %d / %d distinct multi-key signatures verified VALID + tamper rejected=%d on GPU!\n",
               valid_cnt, N_VER, (bad_ok == 0u) ? 1 : 0);
        if (!sv_ok) {
            fprintf(stderr, "FATAL: SM2 post-bench verification FAILED (%d / %d, bad_ok=%u)!\n", valid_cnt, N_VER, bad_ok);
            exit(1);
        }
    }

    pin_l2_normal_miss(d_t16, (size_t)16 * TILE_U * sizeof(Affine));
    auto res_unk = run_cuda_benchmark("SM2 Unknown PMul", N_UNK, 0, [&]() {
        run_unk_v7(N_UNK);
    }, 5, runs);
    reset_l2_persisting_window(0);

    // Direct post-timing verification of ACTUAL timed SM2 Unknown PMul outputs d_out[i] == [d_k[i]]d_PA[i] (16 head + 16 tail)!
    {
        size_t match_unk = 0;
        bool ok_unk = verify_sm2_pmul_direct(d_out, d_PA, d_k, N_UNK, match_unk);
        print_sm2_row(res_unk, (size_t)N_UNK, match_unk);
        log_sm2_row(res_unk, "L2-w5", (size_t)N_UNK, match_unk, 32, 0.0, 0.0, "gpu_ref_sampled", false, ok_unk);
        printf("[SM2 PMul Check] Direct GPU ref match: Fixed=%zu/32, Unknown=%zu/32 (head+tail distinct): %s\n",
               match_fix, match_unk, ok_unk ? "PASS" : "FAIL");
        if (!ok_unk) {
            fprintf(stderr, "FATAL: SM2 Unknown PMul post-bench direct verification FAILED (%zu / 32)!\n", match_unk);
            exit(1);
        }
    }

    cudaFree(d_e); cudaFree(d_k); cudaFree(d_d); cudaFree(d_inv1d_R); cudaFree(d_dA_inv1d_R);
    cudaFree(d_r); cudaFree(d_s); cudaFree(d_X); cudaFree(d_Y); cudaFree(d_ZZ); cudaFree(d_ZZZ);
    cudaFree(d_PA); cudaFree(d_out); cudaFree(d_t16); cudaFree(d_ok);
    cudaFree(d_tbl);
}


// Production host APIs (pubkey_from_privkey_cuda, sign/verify_*_batch_cuda,
// GpuWorkspace sync/async APIs, and verify_der_messages_batch) live in sm2_api_cuda.cu
// (component OpenSMX::sm2) so consumer apps never link benchmark code.
} // namespace sm2
} // namespace guomi
