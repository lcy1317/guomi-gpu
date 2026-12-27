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
    G2Hom T;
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
                    Sm9Line l;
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
                    lines[step & 1][pos] = l;
                }
            } else if (step) {
                Fp2 c, d; fp2_zero(c); fp2_zero(d);
                if (active) {
                    const Sm9Line& l = lines[(step - 1) & 1][pos];
                    if (!r) c = l.z;
                    if (r == 1) { c = l.x; d = l.y; }
                }
                if (step == 1) {
                    a = c;
                    b = d;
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
                    fp12_mul_coop3_in(a, b, a, b, c, d, base, r, mask);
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

} // namespace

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
    run_pairing_final_stages<1>(S, n, (n + 9) / 10, (n + 15) / 16);
    if ((err = cudaGetLastError()) != cudaSuccess) return err;
    k_fe_combine_coop3<<<(n + 9) / 10, 32>>>(out, S.d_f, S.d_ft1, S.d_ft2, S.d_ft3, n);
    return cudaGetLastError();
}

} // namespace guomi::sm9::detail
