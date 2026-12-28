#include "sm9_small_pairing.h"
// Keep a private copy of the cooperative primitives for the standalone
// API. CUDA 12 generates external host stubs for kernels by default.
#define OPENSMX_SM9_PRIVATE_COOP
#include "sm9_pairing_stages.cuh"
#undef OPENSMX_SM9_PRIVATE_COOP

namespace guomi::sm9::detail {
namespace {

// Sparse Miller line staged for one iteration.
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

// When each SM gets at most one block, use two warps for the line and
// six for its product. For larger batches keep two four-warp blocks per SM.
template<bool Split>
__global__ void k_miller_small(Fp12* out, const G1Affine* ps, const G2Affine* qs, int n) {
    constexpr int producers = Split ? 2 : 1;
    constexpr int span = Split ? 6 : 3;
    __shared__ Sm9Line lines[2][30];
    __shared__ G2Hom states[30];
    __shared__ Fp2 bs[Split ? 30 : 1], es[Split ? 30 : 1];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x / 32;
    const bool producer = warp < producers;
    const int pos = producer ? lane : (30 / span) * (warp - producers) + lane / span;
    const int i = blockIdx.x * 30 + pos;
    // Inactive consumer lanes still participate in full-warp shuffles.
    const int local = lane < 30 ? lane : 0;
    const int r = local % 3;
    const int base = local - r;
    const int pair = (local / 6) * 6;
    const bool upper = local % 6 >= 3;
    constexpr unsigned mask = 0xffffffffu;
    const bool active = lane < 30 && i < n;
    G2Hom& T = states[local];
    U256 x3P, neg_yP;
    Fp2 a, b;
    if (active && producer) {
        G1Affine P = ldg_g1(ps + i);
        if (!warp) {
            G2Affine Q = ldg_g2(qs + i);
            T.X = Q.x; T.Y = Q.y; fp2_set_one(T.Z);
            fp_tpl(x3P, P.x);
        }
        if (!Split || warp) fp_neg(neg_yP, P.y);
    }
    if constexpr (Split) __syncthreads();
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
            Fp2 A, B, E, H, t;
            if constexpr (Split) {
                // Compute the two halves of sm9_line_dbl_v11 independently
                // while the consumers square the preceding accumulator.
                if (producer && active && dbl) {
                    if (!warp) {
                        fp2_mul_in(t, T.X, T.Y); fp2_half(A, t);
                        fp2_sqr_in(B, T.Y);
                        bs[lane] = B;
                        fp2_sqr_in(t, T.X);
                        Fp2& x = lines[step & 1][pos].x;
                        fp_mul_x2(x.c0, t.c0, x3P, x.c1, t.c1, x3P);
                    } else {
                        Fp2 C;
                        fp2_sqr_in(C, T.Z);
                        fp2_mul_3bprime(E, C);
                        es[lane] = E;
                        fp2_add(t, T.Y, T.Z); fp2_sqr_in(H, t); fp2_sub(H, H, C);
                    }
                }
                if (!producer && step > 1 && square) {
                    // Lower triple computes (A+B)(A+vB), upper computes AB.
                    const Fp2 lower_val = shfl_fp2_m(mask, a, pair + r);
                    const Fp2 upper_val = shfl_fp2_m(mask, a, pair + 3 + r);
                    Fp2 v, s, t;
                    fp6_mul_v_coop3(v, upper_val, base, r, mask);
                    fp2_add(s, lower_val, upper_val); fp2_add(t, lower_val, v);
                    a = fp6_mul_coop3_val(upper ? lower_val : s, upper ? upper_val : t, base, r, mask);
                    const Fp2 ab = shfl_fp2_m(mask, a, pair + 3 + r);
                    fp6_mul_v_coop3(v, ab, base, r, mask);
                    if (upper) fp2_dbl(a, ab);
                    else { fp2_sub(a, a, ab); fp2_sub(a, a, v); }
                }
                if (dbl) __syncthreads();
            }
            if (producer) {
                if (dbl) {
                    if constexpr (Split) {
                        if (active) {
                            Sm9Line& l = lines[step & 1][pos];
                            if (!warp) {
                                E = es[lane];
                                Fp2 F, G;
                                fp2_tpl(F, E);
                                fp2_add(t, B, F); fp2_half(G, t);
                                fp2_sub(l.z, E, B);
                                fp2_sub(t, B, F); fp2_mul_in(T.X, A, t);
                                fp2_sqr_sub3_lazy(T.Y, G, E);
                            } else {
                                B = bs[lane]; fp2_sub(H, H, B);
                                fp_mul_x2(l.y.c0, H.c0, neg_yP, l.y.c1, H.c1, neg_yP);
                                fp2_mul_in(T.Z, B, H);
                            }
                        }
                    } else if (active) {
                        Sm9Line& l = lines[step & 1][pos];
                        sm9_line_dbl_v11(T, l.z, l.x, l.y, x3P, neg_yP);
                    }
                } else if (!warp && active && bit >= -2) {
                    Sm9Line& l = lines[step & 1][pos];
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
            } else if (step) {
                if constexpr (Split) {
                    const Sm9Line& l = lines[(step - 1) & 1][pos < 30 ? pos : 0];
                    if (step == 1) {
                        fp2_zero(a);
                        if (active && !r && !upper) a = l.z;
                        if (active && r == 1) a = upper ? l.y : l.x;
                    } else {
                        // (A+Bw) ((z+xv) + (yv)w) has cross terms Byv^2 and Ayv.
                        Sm9Line line{};
                        if (active) line = l;
                        Fp2 product;
                        fp2_mul_in(product, a, line.y);
                        a = small_mul01(a, line.z, line.x, base, r);
                        const int shift = upper ? 1 : 2;
                        const int from = pair + (upper ? 0 : 3) + (r + 3 - shift) % 3;
                        Fp2 cross = shfl_fp2_m(mask, product, from);
                        if (r < shift) fp2_mul_u(cross, cross);
                        fp2_add(a, a, cross);
                    }
                } else {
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
            }
            __syncthreads();
            square = dbl;
            ++step;
        }
    }
    if (!producer && active) {
        if constexpr (Split) {
            Fp6& dst = upper ? out[i].c1 : out[i].c0;
            if (r == 0) dst.c0 = a;
            if (r == 1) dst.c1 = a;
            if (r == 2) dst.c2 = a;
        } else {
            if (r == 0) { out[i].c0.c0 = a; out[i].c1.c0 = b; }
            if (r == 1) { out[i].c0.c1 = a; out[i].c1.c1 = b; }
            if (r == 2) { out[i].c0.c2 = a; out[i].c1.c2 = b; }
        }
    }
}

template<class T>
__device__ __forceinline__ auto& gt_coeff(T& value, int r) {
    return r == 0 ? value.c0 : (r == 1 ? value.c1 : value.c2);
}

// Same full cyclotomic square as fp12_sqr_cyc_coop3_val. Six lanes
// hold one Fp2 coefficient each. For each Fp4 square the lower triple
// computes (A+B)(A+uB), and the upper triple computes AB.
__global__ void k_small_sq40(Fp12* dst, const Fp12* src, int n) {
    constexpr unsigned mask = 0xffffffffu;
    const int lane = threadIdx.x;
    const int local = lane < 30 ? lane : 0;
    const int r = local % 3;
    const bool upper = local % 6 >= 3;
    const int base = (local / 6) * 6;
    const int i = blockIdx.x * 5 + local / 6;
    const int idx = i < n ? i : n - 1;
    const int ia = base + (r == 0 ? 0 : r == 1 ? 3 : 1);
    const int ib = base + (r == 0 ? 4 : r == 1 ? 2 : 5);
    Fp2 q = gt_coeff(upper ? src[idx].c1 : src[idx].c0, r);
    #pragma unroll 1
    for (int j = 0; j < 40; ++j) {
        const Fp2 a = shfl_fp2_m(mask, q, ia);
        const Fp2 b = shfl_fp2_m(mask, q, ib);
        Fp2 s, t, prod;
        fp2_add(s, a, b); fp2_mul_u(t, b); fp2_add(t, t, a);
        Fp2Dbl544 wide;
        fp2_mul_u544(wide, upper ? a : s, upper ? b : t);
        fp_mont_red_u544_small_x2<false>(prod.c0, wide.c0, prod.c1, wide.c1);
        const int from = base + 3 + (upper ? (r + 2) % 3 : r);
        Fp2 ab = shfl_fp2_m(mask, prod, from);
        Fp2 v;
        fp2_mul_u(v, ab);
        if (upper) {
            fp2_dbl(prod, r ? ab : v);
            fp2_add(t, prod, q);
        } else {
            fp2_sub(prod, prod, ab); fp2_sub(prod, prod, v);
            fp2_sub(t, prod, q);
        }
        fp2_dbl(t, t); fp2_add(q, prod, t);
    }
    if (lane < 30 && i < n) gt_coeff(upper ? dst[i].c1 : dst[i].c0, r) = q;
}

__device__ __forceinline__ bool power_less_than(const U256& a, const uint32_t c[8]) {
    for (int i = 7; i >= 0; --i) {
        if (a.v[i] != c[i]) return a.v[i] < c[i];
    }
    return false;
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
    int device, sms;
    if ((err = cudaGetDevice(&device)) != cudaSuccess) return err;
    err = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    if (err != cudaSuccess) return err;
    const int blocks = (n + 29) / 30;
    if (blocks <= sms) k_miller_small<true><<<blocks, 256>>>(S.d_f, P, Q, n);
    else k_miller_small<false><<<blocks, 128>>>(S.d_f, P, Q, n);
    if ((err = cudaGetLastError()) != cudaSuccess) return err;
    const int grid = (n + 9) / 10;
    k_fe_easy_prep_coop3<<<grid, 32>>>(S.d_P12, S.d_F, S.d_f, n, S.d_cnt + 1);
    k_fe_easy_inv<1><<<(n + 31) / 32, 32>>>(S.d_F, n, n);
    k_fe_easy_fin_coop3<<<grid, 32>>>(S.d_f, S.d_P12, S.d_a7, S.d_kc, S.d_F, n, S.d_cnt + 2);
    k_small_sq40<<<(n+4)/5, 32>>>(S.d_ft1, S.d_P12, n);
    k_exp_t_p3_coop3<true><<<grid, 32>>>(S.d_ft1, S.d_P12, S.d_a7, S.d_kc, n, S.d_cnt + 4);
    k_small_sq40<<<(n+4)/5, 32>>>(S.d_ft2, S.d_P12, n);
    k_exp_t_p3_coop3<true><<<grid, 32>>>(S.d_ft2, S.d_P12, S.d_a7, S.d_kc, n, S.d_cnt + 6);
    k_small_sq40<<<(n+4)/5, 32>>>(S.d_ft3, S.d_P12, n);
    k_exp_t_p3_coop3<false><<<grid, 32>>>(S.d_ft3, S.d_P12, S.d_a7, nullptr, n, S.d_cnt + 8);
    if ((err = cudaGetLastError()) != cudaSuccess) return err;
    k_fe_combine_coop3<<<(n + 9) / 10, 32>>>(out, S.d_f, S.d_ft1, S.d_ft2, S.d_ft3, n);
    return cudaGetLastError();
}

} // namespace guomi::sm9::detail
