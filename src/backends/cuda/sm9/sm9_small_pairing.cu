#include "sm9_small_pairing.h"
// Keep a private copy of the cooperative primitives for the standalone
// API. CUDA 12 generates external host stubs for kernels by default.
#define OPENSMX_SM9_PRIVATE_COOP
#include "sm9_pairing_stages.cuh"
#undef OPENSMX_SM9_PRIVATE_COOP

namespace guomi::sm9::detail {
namespace {

// 30 pairs per block. One warp emits line coefficients into ping-pong
// storage while three other warps fold the preceding line into f.
struct Sm9Line { Fp2 z, x, y; };

// A Miller line has only (z + xv) + (yv)w. Each lane needs its own
// coefficient and its predecessor, with v^3 = u on wraparound.
__device__ __noinline__ Fp2 small_mul01(Fp2 a, Fp2 z, Fp2 x, int base, int r) {
    const Fp2 prev = shfl_fp2_m(0xffffffffu, a, base + (r ? r - 1 : 2));
    Fp2Dbl544 p, q;
    fp2_mul_u544(p, a, z);
    fp2_mul_u544(q, prev, x);
    U544 f0, f1;
    if (r) {
        u544_add(f0, p.c0, q.c0);
        u544_add(f1, p.c1, q.c1);
    } else {
        u544_sub2(f0, p.c0, q.c1);
        u544_add(f1, p.c1, q.c0);
    }
    Fp2 result;
    fp_mont_red_u544_8q_x2(result.c0, f0, result.c1, f1);
    return result;
}

__global__ void k_miller_small(Fp12* out, const G1Affine* ps, const G2Affine* qs, int n) {
    __shared__ Sm9Line lines[2][30];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x / 32;
    const int pos = warp ? 10 * (warp - 1) + lane / 3 : lane;
    const int i = blockIdx.x * 30 + pos;
    // Fp6 helpers use full-warp shuffles. Keep lanes 30, 31 and the
    // inactive batch tail participating through the final barrier.
    const int r = lane < 30 ? lane % 3 : 0;
    const int base = lane < 30 ? lane - r : 0;
    constexpr unsigned mask = 0xffffffffu;
    const bool active = lane < 30 && i < n;
    __shared__ G2Hom states[30];
    G2Hom& T = states[lane < 30 ? lane : 0];
    U256 x3P, neg_yP;
    Fp2 a, b;
    if (active && !warp) {
        G1Affine P = ldg_g1(ps + i); G2Affine Q = ldg_g2(qs + i);
        T.X = Q.x; T.Y = Q.y; fp2_set_one(T.Z);
        fp_neg(neg_yP, P.y); fp_tpl(x3P, P.x);
    }
    constexpr uint64_t plus = (1ULL<<62)|(1ULL<<25)|(1ULL<<21)|(1ULL<<8)|(1ULL<<6);
    constexpr uint64_t minus = (1ULL<<19)|(1ULL<<17)|(1ULL<<13)|(1ULL<<11)|(1ULL<<1);
    // As in sm9_pairing_dev, follow the signed digits of 6t+2.
    // Bits -1 and -2 append the Frobenius lines, -3 drains the pipeline.
    int step = 0;
    bool square = false;
    #pragma unroll 1
    for (int bit = 64; bit >= -3; --bit) {
        const uint64_t flag = bit >= 0 && bit < 64 ? (1ULL<<bit) : 0;
        const int count = ((plus | minus) & flag) ? 2 : 1;
        #pragma unroll 1
        for (int sub = 0; sub < count; ++sub) {
            bool dbl = bit >= 0 && !sub;
            if (!warp) {
                if (active && bit >= -2) {
                    Sm9Line& l = lines[step & 1][pos];
                    if (dbl) sm9_line_dbl_v11(T, l.z, l.x, l.y, x3P, neg_yP);
                    else {
                        G1Affine p = ldg_g1(ps + i); G2Affine q = ldg_g2(qs + i);
                        U256 nx; fp_neg(nx, p.x);
                        if (bit == -2) {
                            G2Affine q2; g2_frob2_neg(q2, q);
                            sm9_line_add_final(T, q2, l.z, l.x, l.y, nx, p.y);
                        } else {
                            if (bit == -1) {
                                G2Affine q1; g2_frob1(q1, q);
                                q = q1;
                            } else if (flag & minus) {
                                fp2_neg(q.y, q.y);
                            }
                            sm9_line_add_v11(T, q, l.z, l.x, l.y, nx, p.y);
                        }
                    }
                }
            } else if (step) {
                const Sm9Line& l = lines[(step - 1) & 1][pos < 30 ? pos : 0];
                if (step == 1) {
                    fp2_zero(a); fp2_zero(b);
                    if (active && !r) a = l.z;
                    if (active && r == 1) { a = l.x; b = l.y; }
                } else {
                    if (square) {
                        // Complex squaring as in fp12_sqr, distributed by Fp6 coefficient.
                        Fp2 ab = fp6_mul_coop3_val(a, b, base, r, mask);
                        Fp2 s, x, v; fp2_add(s, a, b);
                        fp6_mul_v_coop3(v, b, base, r, mask); fp2_add(x, a, v);
                        s = fp6_mul_coop3_val(s, x, base, r, mask);
                        fp2_sub(s, s, ab);fp6_mul_v_coop3(v, ab, base, r, mask);
                        fp2_sub(a, s, v); fp2_dbl(b, ab);
                    }
                    Sm9Line line{};
                    if (active) line = l;
                    Fp2 ab, xy, by, t1, vt1;
                    fp2_add(ab, a, b); fp2_add(xy, line.x, line.y);
                    const Fp2 t2 = small_mul01(ab, line.z, xy, base, r);
                    const Fp2 t0 = small_mul01(a, line.z, line.x, base, r);
                    fp2_mul_in(by, b, line.y);
                    fp6_mul_v_coop3(t1, by, base, r, mask);
                    fp2_sub(b, t2, t0); fp2_sub(b, b, t1);
                    fp6_mul_v_coop3(vt1, t1, base, r, mask);
                    fp2_add(a, t0, vt1);
                }
            }
            __syncthreads();
            square = dbl;
            ++step;
        }
    }
    if (warp && active) {
        if (r == 0) { out[i].c0.c0 = a; out[i].c1.c0 = b; }
        if (r == 1) { out[i].c0.c1 = a; out[i].c1.c1 = b; }
        if (r == 2) { out[i].c0.c2 = a; out[i].c1.c2 = b; }
    }
}

// For small batches keep the first forty squares of each t power in
// the full cyclotomic representation. This is the uncompressed operation
// used by kara_det0_fallback, with one Fp6 coefficient per lane.
__global__ void k_small_sq40(Fp12* dst, const Fp12* src, int n) {
    const int lane = threadIdx.x;
    const int r = lane < 30 ? lane % 3 : 0;
    const int base = lane < 30 ? lane - r : 0;
    const int i = blockIdx.x * 10 + base / 3;
    const int idx = i < n ? i : n - 1;
    Fp2 a = reinterpret_cast<const Fp2*>(&src[idx].c0)[r];
    Fp2 b = reinterpret_cast<const Fp2*>(&src[idx].c1)[r];
    #pragma unroll 1
    for (int j = 0; j < 40; ++j)
        fp12_sqr_cyc_coop3_lo(a, b, a, b, base, r, 0xffffffffu);
    if (lane < 30 && i < n) {
        reinterpret_cast<Fp2*>(&dst[i].c0)[r] = a;
        reinterpret_cast<Fp2*>(&dst[i].c1)[r] = b;
    }
}

__device__ __forceinline__ bool power_less_than(const U256& a, const uint32_t c[8]) {
    for (int i = 7; i >= 0; --i) {
        if (a.v[i] != c[i]) return a.v[i] < c[i];
    }
    return false;
}

template<class T>
__device__ __forceinline__ auto& gt_coeff(T& value, int r) {
    return r == 0 ? value.c0 : (r == 1 ? value.c1 : value.c2);
}

// Single warps handle two powers each. Alternatively two warps
// share five powers. The first handles Frobenius components (0,1), the
// second handles (2,3). Mirror idle lanes for full-warp shuffles.
template<bool Split>
__global__ void k_small_power(Fp12* dst, const uint8_t* bytes, const Fp12* table, int n) {
    constexpr unsigned mask = 0xffffffffu;
    constexpr int span = Split ? 6 : 12;
    constexpr int count = Split ? 5 : 2;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int pos = lane < span * count ? lane : 0;
    const int slot = pos / span;
    const int i = blockIdx.x * count + slot;
    const int r = pos % 3;
    const int base = pos - r;
    const int group = 2 * warp + (pos % span) / 3;
    uint32_t digits[13];
    U256 e;
    const uint8_t* b = bytes + 32 * (i < n ? i : n - 1);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int o = (7 - j) * 4;
        e.v[j] = (uint32_t(b[o]) << 24) | (uint32_t(b[o + 1]) << 16) |
                 (uint32_t(b[o + 2]) << 8) | b[o + 3];
    }
    if (!power_less_than(e, DC_N)) u256_zero(e);
    gls_decompose_4d_tight_w5(digits, e);
    uint32_t packed[4] = {};
    #pragma unroll
    for (int w = 0; w < 13; ++w)
        packed[w / 4] |= ((digits[w] >> (group * 8)) & 255u) << (8 * (w % 4));
    Fp2 a, c;
    #pragma unroll 1
    for (int w = 0; w < 13; ++w) {
        const int d = (int)(int8_t)packed[0];
        #pragma unroll
        for (int j = 0; j < 3; ++j) packed[j] = __funnelshift_r(packed[j], packed[j + 1], 8);
        packed[3] >>= 8;
        Fp2 x, y;
        if (d) {
            const auto* t = table + w * 16 + abs(d) - 1;
            x = ldg_fp2(&gt_coeff(t->c0, r));
            y = ldg_fp2(&gt_coeff(t->c1, r));
            if (d < 0) fp2_neg(y, y);
        } else {
            if (r) fp2_zero(x); else fp2_set_one(x);
            fp2_zero(y);
        }
        if (!w) { a = x; c = y; }
        else fp12_mul_coop3_in(a, c, a, c, x, y, base, r, mask);
    }
    // Combine (A0 * Frob(A1)) * Frob^2(A2 * Frob(A3)).
    const int other = (group & 1) ? pos - 3 : pos + 3;
    Fp2 x = shfl_fp2_m(mask, a, other);
    Fp2 y = shfl_fp2_m(mask, c, other);
    fp12_frob1_coop3(x, y, x, y, r);
    fp12_mul_coop3_in(a, c, a, c, x, y, base, r, mask);
    if constexpr (Split) {
        __shared__ Fp2 high[2][15];
        const int k = slot * 3 + r;
        if (lane < 30 && group == 2) { high[0][k] = a; high[1][k] = c; }
        __syncthreads();
        if (warp) return;
        x = high[0][k]; y = high[1][k];
        __syncwarp();
        if (lane < 30 && !group) { fp2_zero(high[0][k]); fp2_zero(high[1][k]); }
        __syncwarp();
    } else {
        const int peer = slot * 12 + (group ^ 2) * 3 + r;
        x = shfl_fp2_m(mask, a, peer);
        y = shfl_fp2_m(mask, c, peer);
    }
    fp12_frob2_coop3(x, y, x, y, r);
    fp12_mul_coop3_in(a, c, a, c, x, y, base, r, mask);
    if (!group && lane < span * count && i < n) {
        gt_coeff(dst[i].c0, r) = a;
        gt_coeff(dst[i].c1, r) = c;
    }
}

} // namespace

cudaError_t small_gt_power(Fp12* out, const uint8_t* scalars, const Fp12* table,
                           int n, cudaStream_t stream) {
    if (n <= 0 || n > small_pairing_limit) return cudaErrorInvalidValue;
    // Four warps per SM cover eight powers with independent warps,
    // or ten with pairs. Pay for the shared-memory exchange only if
    // the paired layout reduces the estimated number of waves.
    int device, sms;
    auto err = cudaGetDevice(&device);
    if (err != cudaSuccess) return err;
    err = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    if (err != cudaSuccess) return err;
    const int load = sms > 0 ? (n - 1) / sms : 0;
    if (load / 10 < load / 8)
        k_small_power<true><<<(n + 4) / 5, 64, 0, stream>>>(out, scalars, table, n);
    else
        k_small_power<false><<<(n + 1) / 2, 32, 0, stream>>>(out, scalars, table, n);
    return cudaGetLastError();
}

cudaError_t small_pairing(Fp12* out, const G1Affine* P, const G2Affine* Q,
                          uint8_t* scratch, int n) {
    if (n <= 0 || n > small_pairing_limit) return cudaErrorInvalidValue;
    // Six Fp12 arrays, Fp2 and KaraComp, plus the counter block and
    // alignment padding in make_pairing_scratch.
    static_assert(6 * sizeof(Fp12) + sizeof(Fp2) + sizeof(KaraComp) <= 3072);
    const auto S = make_pairing_scratch(scratch, n);
    cudaError_t err = cudaMemsetAsync(S.d_cnt, 0, 16 * sizeof(int));
    if (err != cudaSuccess) return err;
    k_miller_small<<<(n + 29) / 30, 128>>>(S.d_f, P, Q, n);
    if ((err = cudaGetLastError()) != cudaSuccess) return err;
    const int grid = (n + 9) / 10;
    k_fe_easy_prep_coop3<<<grid, 32>>>(S.d_P12, S.d_F, S.d_f, n, S.d_cnt + 1);
    k_fe_easy_inv<1><<<(n + 31) / 32, 32>>>(S.d_F, n, n);
    k_fe_easy_fin_coop3<<<grid, 32>>>(S.d_f, S.d_P12, S.d_a7, S.d_kc, S.d_F, n, S.d_cnt + 2);
    k_small_sq40<<<grid, 32>>>(S.d_ft1, S.d_P12, n);
    k_exp_t_p3_coop3<true><<<grid, 32>>>(S.d_ft1, S.d_P12, S.d_a7, S.d_kc, n, S.d_cnt + 4);
    k_small_sq40<<<grid, 32>>>(S.d_ft2, S.d_P12, n);
    k_exp_t_p3_coop3<true><<<grid, 32>>>(S.d_ft2, S.d_P12, S.d_a7, S.d_kc, n, S.d_cnt + 6);
    k_small_sq40<<<grid, 32>>>(S.d_ft3, S.d_P12, n);
    k_exp_t_p3_coop3<false><<<grid, 32>>>(S.d_ft3, S.d_P12, S.d_a7, nullptr, n, S.d_cnt + 8);
    if ((err = cudaGetLastError()) != cudaSuccess) return err;
    k_fe_combine_coop3<<<(n + 9) / 10, 32>>>(out, S.d_f, S.d_ft1, S.d_ft2, S.d_ft3, n);
    return cudaGetLastError();
}

} // namespace guomi::sm9::detail
