#include "guomi_gpu/sm4.h"
#include "core/bench_drivers.h"
#include "core/bench_utils.h"
#include "backends/cuda/maca_compat.cuh"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace guomi {
namespace sm4 {

struct Sm4Rk { uint32_t rk[32]; };

__device__ __constant__ uint32_t DC_SM4_RK[32];
__device__ __constant__ uint32_t DC_SM4_U_MASK[32][32];
__device__ __constant__ uint32_t DC_SM4_T0[256];
__device__ __constant__ uint32_t DC_SM4_T1[256];
__device__ __constant__ uint32_t DC_SM4_T2[256];
__device__ __constant__ uint32_t DC_SM4_T3[256];

// Compile-time immutable GM/T 0002-2016 T0 table (zero cudaMemcpyToSymbol overhead, 100% thread-safe!)
__device__ __constant__ uint32_t DC_SM4_T0_CONST[256] = {
    0x8ed55b5bu, 0xd0924242u, 0x4deaa7a7u, 0x06fdfbfbu, 0xfccf3333u, 0x65e28787u, 0xc93df4f4u, 0x6bb5dedeu,
    0x4e165858u, 0x6eb4dadau, 0x44145050u, 0xcac10b0bu, 0x8828a0a0u, 0x17f8efefu, 0x9c2cb0b0u, 0x11051414u,
    0x872bacacu, 0xfb669d9du, 0xf2986a6au, 0xae77d9d9u, 0x822aa8a8u, 0x46bcfafau, 0x14041010u, 0xcfc00f0fu,
    0x02a8aaaau, 0x54451111u, 0x5f134c4cu, 0xbe269898u, 0x6d482525u, 0x9e841a1au, 0x1e061818u, 0xfd9b6666u,
    0xec9e7272u, 0x4a430909u, 0x10514141u, 0x24f7d3d3u, 0xd5934646u, 0x53ecbfbfu, 0xf89a6262u, 0x927be9e9u,
    0xff33ccccu, 0x04555151u, 0x270b2c2cu, 0x4f420d0du, 0x59eeb7b7u, 0xf3cc3f3fu, 0x1caeb2b2u, 0xea638989u,
    0x74e79393u, 0x7fb1ceceu, 0x6c1c7070u, 0x0daba6a6u, 0xedca2727u, 0x28082020u, 0x48eba3a3u, 0xc1975656u,
    0x80820202u, 0xa3dc7f7fu, 0xc4965252u, 0x12f9ebebu, 0xa174d5d5u, 0xb38d3e3eu, 0xc33ffcfcu, 0x3ea49a9au,
    0x5b461d1du, 0x1b071c1cu, 0x3ba59e9eu, 0x0cfff3f3u, 0x3ff0cfcfu, 0xbf72cdcdu, 0x4b175c5cu, 0x52b8eaeau,
    0x8f810e0eu, 0x3d586565u, 0xcc3cf0f0u, 0x7d196464u, 0x7ee59b9bu, 0x91871616u, 0x734e3d3du, 0x08aaa2a2u,
    0xc869a1a1u, 0xc76aadadu, 0x85830606u, 0x7ab0cacau, 0xb570c5c5u, 0xf4659191u, 0xb2d96b6bu, 0xa7892e2eu,
    0x18fbe3e3u, 0x47e8afafu, 0x330f3c3cu, 0x674a2d2du, 0xb071c1c1u, 0x0e575959u, 0xe99f7676u, 0xe135d4d4u,
    0x661e7878u, 0xb4249090u, 0x360e3838u, 0x265f7979u, 0xef628d8du, 0x38596161u, 0x95d24747u, 0x2aa08a8au,
    0xb1259494u, 0xaa228888u, 0x8c7df1f1u, 0xd73bececu, 0x05010404u, 0xa5218484u, 0x9879e1e1u, 0x9b851e1eu,
    0x84d75353u, 0x00000000u, 0x5e471919u, 0x0b565d5du, 0xe39d7e7eu, 0x9fd04f4fu, 0xbb279c9cu, 0x1a534949u,
    0x7c4d3131u, 0xee36d8d8u, 0x0a020808u, 0x7be49f9fu, 0x20a28282u, 0xd4c71313u, 0xe8cb2323u, 0xe69c7a7au,
    0x42e9ababu, 0x43bdfefeu, 0xa2882a2au, 0x9ad14b4bu, 0x40410101u, 0xdbc41f1fu, 0xd838e0e0u, 0x61b7d6d6u,
    0x2fa18e8eu, 0x2bf4dfdfu, 0x3af1cbcbu, 0xf6cd3b3bu, 0x1dfae7e7u, 0xe5608585u, 0x41155454u, 0x25a38686u,
    0x60e38383u, 0x16acbabau, 0x295c7575u, 0x34a69292u, 0xf7996e6eu, 0xe434d0d0u, 0x721a6868u, 0x01545555u,
    0x19afb6b6u, 0xdf914e4eu, 0xfa32c8c8u, 0xf030c0c0u, 0x21f6d7d7u, 0xbc8e3232u, 0x75b3c6c6u, 0x6fe08f8fu,
    0x691d7474u, 0x2ef5dbdbu, 0x6ae18b8bu, 0x962eb8b8u, 0x8a800a0au, 0xfe679999u, 0xe2c92b2bu, 0xe0618181u,
    0xc0c30303u, 0x8d29a4a4u, 0xaf238c8cu, 0x07a9aeaeu, 0x390d3434u, 0x1f524d4du, 0x764f3939u, 0xd36ebdbdu,
    0x81d65757u, 0xb7d86f6fu, 0xeb37dcdcu, 0x51441515u, 0xa6dd7b7bu, 0x09fef7f7u, 0xb68c3a3au, 0x932fbcbcu,
    0x0f030c0cu, 0x03fcffffu, 0xc26ba9a9u, 0xba73c9c9u, 0xd96cb5b5u, 0xdc6db1b1u, 0x375a6d6du, 0x15504545u,
    0xb98f3636u, 0x771b6c6cu, 0x13adbebeu, 0xda904a4au, 0x57b9eeeeu, 0xa9de7777u, 0x4cbef2f2u, 0x837efdfdu,
    0x55114444u, 0xbdda6767u, 0x2c5d7171u, 0x45400505u, 0x631f7c7cu, 0x50104040u, 0x325b6969u, 0xb8db6363u,
    0x220a2828u, 0xc5c20707u, 0xf531c4c4u, 0xa88a2222u, 0x31a79696u, 0xf9ce3737u, 0x977aededu, 0x49bff6f6u,
    0x992db4b4u, 0xa475d1d1u, 0x90d34343u, 0x5a124848u, 0x58bae2e2u, 0x71e69797u, 0x64b6d2d2u, 0x70b2c2c2u,
    0xad8b2626u, 0xcd68a5a5u, 0xcb955e5eu, 0x624b2929u, 0x3c0c3030u, 0xce945a5au, 0xab76ddddu, 0x867ff9f9u,
    0xf1649595u, 0x5dbbe6e6u, 0x35f2c7c7u, 0x2d092424u, 0xd1c61717u, 0xd66fb9b9u, 0xdec51b1bu, 0x94861212u,
    0x78186060u, 0x30f3c3c3u, 0x897cf5f5u, 0x5cefb3b3u, 0xd23ae8e8u, 0xacdf7373u, 0x794c3535u, 0xa0208080u,
    0x9d78e5e5u, 0x56edbbbbu, 0x235e7d7du, 0xc63ef8f8u, 0x8bd45f5fu, 0xe7c82f2fu, 0xdd39e4e4u, 0x68492121u
};

__device__ __forceinline__ uint32_t bswap32(uint32_t x) { return __byte_perm(x, 0u, 0x0123u); }

template<int LUT>
__device__ __forceinline__ uint32_t lop3(uint32_t a, uint32_t b, uint32_t c) {
    return opensmx_lop3<LUT>(a, b, c);
}

// ============================================================================
// 1. Minimal-LOP3 32-bit Canright Normal-Basis Bitsliced SM4 S-box (0 lookups!)
//    - Host-folded round key + pre-affine constants (DC_SM4_U_MASK)
//    - Explicit 3-input LOP3.B32 GF(2^2) mul & 11-LOP3 Shannon GF(2^4) inversion!
//    - Verified bit-exact across all 256 byte values against GM/T 0002-2016!
// ============================================================================
__device__ __forceinline__ void gf4_mul_lop3(uint32_t& r1, uint32_t& r0,
                                             uint32_t a1, uint32_t a0, uint32_t sa,
                                             uint32_t b1, uint32_t b0) {
    // t = sa & (b1 ^ b0) -> 0xF0 & (0xCC ^ 0xAA) = 0x60; r1 = (a1 & b1) ^ t -> 0x6A
    uint32_t t = lop3<0x60>(sa, b1, b0);
    r1 = lop3<0x6A>(a1, b1, t);
    r0 = lop3<0x6A>(a0, b0, t);
}


__device__ __forceinline__ void sm4_sbox_bs32_rk(uint32_t b[8], const uint32_t um[8]) {
    uint32_t x0 = b[0], x1 = b[1], x2 = b[2], x3 = b[3];
    uint32_t x4 = b[4], x5 = b[5], x6 = b[6], x7 = b[7];

    // 13-LOP3 Optimal Pre-Affine + Host-Folded Round Key (down from 16 LOP3s!)
    // um layout: [um5, um4^um5, um1, um3^um1, um7^um1, um0^um7^um1, um6^um0, um2]
    uint32_t u5  = lop3<0x96>(x2, x6, um[0]);
    uint32_t u4  = lop3<0x96>(u5, x1, um[1]);
    uint32_t t35 = lop3<0x96>(x3, x5, um[2]);
    uint32_t u1  = t35 ^ x7;
    uint32_t t24 = x2 ^ x4;
    uint32_t u3  = lop3<0x96>(t24, t35, um[3]);
    uint32_t t07 = lop3<0x96>(x0, x7, um[4]);
    uint32_t u7  = lop3<0x96>(u1, t07, x1);
    uint32_t u0  = lop3<0x96>(t07, t24, um[5]);
    uint32_t t36 = x3 ^ x6;
    uint32_t u6  = lop3<0x96>(u0, t36, um[6]);
    uint32_t t13 = lop3<0x96>(x1, x3, um[7]);
    uint32_t u2  = t13 ^ x7;

    // Shared u-combinations reused across BOTH norm AND final GF(2^4) multiplies (saves 4 LOP3s!)
    uint32_t u76 = u7 ^ u6, u54 = u5 ^ u4, u75 = u7 ^ u5, u64 = u6 ^ u4;
    uint32_t u31 = u3 ^ u1, u20 = u2 ^ u0;
    uint32_t s0 = u4 ^ u0, s1 = u5 ^ u1, s2 = u6 ^ u2, s3 = u7 ^ u3;

    // GF(2^8) tower norm: d = u_hi * u_lo ^ sq_nu(u_hi ^ u_lo) (fused p0..p3 + s0..s3 saves 2 LOP3s!)
    uint32_t p1, p0, q1, q0, t1, t0;
    gf4_mul_lop3(p1, p0, u7, u6, u76, u3, u2);
    gf4_mul_lop3(q1, q0, u5, u4, u54, u1, u0);
    gf4_mul_lop3(t1, t0, u75, u64, u76 ^ u54, u31, u20);
    uint32_t ts0 = t0 ^ s0;
    uint32_t t10 = t1 ^ t0;
    uint32_t d0 = lop3<0x96>(q0, t1, ts0);
    uint32_t d1 = lop3<0x96>(q1, ts0, s1);
    uint32_t d2 = lop3<0x96>(p0, t10, s1 ^ s3);
    uint32_t d3 = lop3<0x96>(p1, ts0, s2);

    // 11-LOP3 Depth-2 Shannon GF(2^4) inversion!
    uint32_t i0 = lop3<0xCA>(d3, lop3<0xF6>(d2, d1, d0), lop3<0x50>(d2, d1, d0));
    uint32_t i1 = lop3<0xCA>(d3, lop3<0xC9>(d2, d1, d0), d2);
    uint32_t i2 = lop3<0xCA>(d3, lop3<0x8E>(d2, d1, d0), lop3<0xCA>(d2, d1, d0));
    uint32_t i3 = lop3<0xCA>(d3, lop3<0xEA>(d2, d1, d0), lop3<0x26>(d2, d1, d0));

    // Shared i-combinations for BOTH final GF(2^4) multiplies!
    uint32_t si_hi = i3 ^ i2, si_lo = i1 ^ i0, si_all = si_hi ^ si_lo;
    uint32_t i31 = i3 ^ i1, i20 = i2 ^ i0;

    // Output (v7..v4) = u_lo * d_inv; (v3..v0) = u_hi * d_inv (reusing u31, u20, u75, u64!)
    uint32_t v7, v6, v5, v4, v3, v2, v1, v0;
    {
        gf4_mul_lop3(p1, p0, i3, i2, si_hi, u3, u2);
        gf4_mul_lop3(q1, q0, i1, i0, si_lo, u1, u0);
        gf4_mul_lop3(t1, t0, i31, i20, si_all, u31, u20);
        v7 = p1 ^ t0; v6 = lop3<0x96>(p0, t1, t0);
        v5 = q1 ^ t0; v4 = lop3<0x96>(q0, t1, t0);
    }
    {
        gf4_mul_lop3(p1, p0, i3, i2, si_hi, u7, u6);
        gf4_mul_lop3(q1, q0, i1, i0, si_lo, u5, u4);
        gf4_mul_lop3(t1, t0, i31, i20, si_all, u75, u64);
        v3 = p1 ^ t0; v2 = lop3<0x96>(p0, t1, t0);
        v1 = q1 ^ t0; v0 = lop3<0x96>(q0, t1, t0);
    }

    // Post-affine linear part ONLY (constant 0xd3 folded into L1 as 0x4f -> saves ~v1!)
    uint32_t v34 = v3 ^ v4, v01 = v0 ^ v1;
    uint32_t v012345 = lop3<0x96>(v01, v2, v34) ^ v5;
    b[0] = v34 ^ v7;
    b[1] = v012345 ^ v7;
    b[2] = lop3<0x96>(v01, v3, v5);
    b[3] = v2;
    b[4] = b[0] ^ v5;
    b[5] = lop3<0x96>(v01, v3, v7);
    b[6] = v012345 ^ v6;
    b[7] = v1;
}

// ============================================================================
// 2. Pure-Register 1-Thread = 32-Block Coalesced Bitsliced SM4-CTR & SM4-ECB
//    - ZERO shared memory! ZERO bank conflicts! ZERO warp shuffles!
//    - 100% coalesced uint4 global loads & stores (stride = blockDim.x = 64)
//    - 100% constant-time (immune to cache/shared-memory timing side-channels)
//    - PRMT-accelerated 5-stage 32x32 bit-matrix transpose (2-op Stage 4 & 5!)
// ============================================================================
__device__ __forceinline__ void transpose32(uint32_t a[32]) {
    auto sw = [&](int step, uint32_t mask) {
        #pragma unroll
        for (int j = 0; j < 32; j += 2 * step) {
            #pragma unroll
            for (int i = 0; i < step; ++i) {
                uint32_t t = ((a[j + i] >> step) ^ a[j + i + step]) & mask;
                a[j + i + step] ^= t;
                a[j + i] ^= (t << step);
            }
        }
    };
    sw(1, 0x55555555u);
    sw(2, 0x33333333u);
    sw(4, 0x0F0F0F0Fu);
    // Stage 4 (step=8): swap odd/even bytes via 2 PRMT instructions (instead of 5 ALU ops!)
    #pragma unroll
    for (int j = 0; j < 32; j += 16) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t x = a[j + i], y = a[j + i + 8];
            a[j + i]     = __byte_perm(x, y, 0x6240u);
            a[j + i + 8] = __byte_perm(x, y, 0x7351u);
        }
    }
    // Stage 5 (step=16): swap 16-bit halves via 2 PRMT instructions!
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        uint32_t x = a[i], y = a[i + 16];
        a[i]      = __byte_perm(x, y, 0x5410u);
        a[i + 16] = __byte_perm(x, y, 0x7632u);
    }
}

__device__ __forceinline__ void sm4_round_bs32(
    uint32_t X0[32], const uint32_t X1[32], const uint32_t X2[32], const uint32_t X3[32],
    const uint32_t um[32])
{
    uint32_t t[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        t[i] = lop3<0x96>(X1[i], X2[i], X3[i]);
    }
    sm4_sbox_bs32_rk(t + 0,  um + 0);
    sm4_sbox_bs32_rk(t + 8,  um + 8);
    sm4_sbox_bs32_rk(t + 16, um + 16);
    sm4_sbox_bs32_rk(t + 24, um + 24);
    // L1(B ^ 0xd3d3d3d3) = L1(B) ^ L1(0xd3d3d3d3) = L1(B) ^ 0x4f4f4f4f!
    // Fold constant bit flip (0x4f = bits 0,1,2,3,6) directly into lop3<0x69> at ZERO cost!
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        uint32_t p = ((0x4Fu >> (i & 7)) & 1u)
            ? lop3<0x69>(X0[i], t[i], t[(i - 2) & 31])
            : lop3<0x96>(X0[i], t[i], t[(i - 2) & 31]);
        uint32_t q = lop3<0x96>(t[(i - 10) & 31], t[(i - 18) & 31], t[(i - 24) & 31]);
        X0[i] = p ^ q;
    }
}

__device__ __forceinline__ void sm4_32rounds_bs32(
    uint32_t X0[32], uint32_t X1[32], uint32_t X2[32], uint32_t X3[32])
{
    #pragma unroll 1
    for (int r = 0; r < 32; r += 4) {
        sm4_round_bs32(X0, X1, X2, X3, DC_SM4_U_MASK[r + 0]);
        sm4_round_bs32(X1, X2, X3, X0, DC_SM4_U_MASK[r + 1]);
        sm4_round_bs32(X2, X3, X0, X1, DC_SM4_U_MASK[r + 2]);
        sm4_round_bs32(X3, X0, X1, X2, DC_SM4_U_MASK[r + 3]);
    }
}

// 1-Thread = 32-Block Coalesced Pure-Register Bitsliced SM4-CTR!
__global__ __launch_bounds__(64, 4)
void k_sm4_ctr_bitsliced(const uint4* __restrict__ in, uint4* __restrict__ out,
                         uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, int n_blocks)
{
    int tid = threadIdx.x;
    int tile_base = blockIdx.x * (64 * 32);
    if (tile_base + tid >= n_blocks) return;

    uint32_t X0[32], X1[32], X2[32], X3[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        X0[i] = ((c0 >> i) & 1u) ? 0xFFFFFFFFu : 0u;
        X1[i] = ((c1 >> i) & 1u) ? 0xFFFFFFFFu : 0u;
        X2[i] = ((c2 >> i) & 1u) ? 0xFFFFFFFFu : 0u;
    }
    uint32_t c3_base = c3 + (uint32_t)(tile_base + tid);
    const uint32_t kplanes[5] = {0xAAAAAAAAu, 0xCCCCCCCCu, 0xF0F0F0F0u, 0xFF00FF00u, 0xFFFF0000u};
    uint32_t carry = 0u;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        uint32_t a = ((c3_base >> i) & 1u) ? 0xFFFFFFFFu : 0u;
        uint32_t b = (i >= 6 && i < 11) ? kplanes[i - 6] : 0u;
        X3[i] = lop3<0x96>(a, b, carry);
        carry = lop3<0xE8>(a, b, carry);
    }

    sm4_32rounds_bs32(X0, X1, X2, X3);

    transpose32(X3);
    transpose32(X2);
    transpose32(X1);
    transpose32(X0);

    if (tile_base + 2048 <= n_blocks) {
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            int idx = tile_base + k * 64 + tid;
            uint4 p = __ldg(in + idx);
            out[idx] = make_uint4(bswap32(X3[k]) ^ p.x, bswap32(X2[k]) ^ p.y,
                                  bswap32(X1[k]) ^ p.z, bswap32(X0[k]) ^ p.w);
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            int idx = tile_base + k * 64 + tid;
            if (idx < n_blocks) {
                uint4 p = __ldg(in + idx);
                out[idx] = make_uint4(bswap32(X3[k]) ^ p.x, bswap32(X2[k]) ^ p.y,
                                      bswap32(X1[k]) ^ p.z, bswap32(X0[k]) ^ p.w);
            }
        }
    }
}

// 1-Thread = 32-Block Coalesced Pure-Register Bitsliced SM4-ECB (0 bank conflicts on random data!)
__global__ __launch_bounds__(64, 4)
void k_sm4_ecb_bitsliced(const uint4* __restrict__ in, uint4* __restrict__ out, int n_blocks)
{
    int tid = threadIdx.x;
    int tile_base = blockIdx.x * (64 * 32);
    if (tile_base + tid >= n_blocks) return;

    uint32_t X0[32], X1[32], X2[32], X3[32];
    if (tile_base + 2048 <= n_blocks) {
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            uint4 p = __ldg(in + tile_base + k * 64 + tid);
            X0[k] = bswap32(p.x); X1[k] = bswap32(p.y);
            X2[k] = bswap32(p.z); X3[k] = bswap32(p.w);
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            int idx = tile_base + k * 64 + tid;
            uint4 p = (idx < n_blocks) ? __ldg(in + idx) : make_uint4(0u, 0u, 0u, 0u);
            X0[k] = bswap32(p.x); X1[k] = bswap32(p.y);
            X2[k] = bswap32(p.z); X3[k] = bswap32(p.w);
        }
    }

    transpose32(X0);
    transpose32(X1);
    transpose32(X2);
    transpose32(X3);

    sm4_32rounds_bs32(X0, X1, X2, X3);

    transpose32(X3);
    transpose32(X2);
    transpose32(X1);
    transpose32(X0);

    if (tile_base + 2048 <= n_blocks) {
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            out[tile_base + k * 64 + tid] = make_uint4(bswap32(X3[k]), bswap32(X2[k]),
                                                       bswap32(X1[k]), bswap32(X0[k]));
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            int idx = tile_base + k * 64 + tid;
            if (idx < n_blocks) {
                out[idx] = make_uint4(bswap32(X3[k]), bswap32(X2[k]),
                                      bswap32(X1[k]), bswap32(X0[k]));
            }
        }
    }
}

// ============================================================================
// 3. Bank-Conflict-Reduced 4-Table Shared-Memory SM4-CTR / SM4-ECB (ILP-2)
// ============================================================================
__global__ __launch_bounds__(256, 6)
void k_sm4_ctr_t4_ilp2(const uint4* __restrict__ in, uint4* __restrict__ out,
                       uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint64_t n_blocks)
{
    __shared__ uint32_t sT0[256];
    __shared__ uint32_t sT1[256];
    __shared__ uint32_t sT2[256];
    __shared__ uint32_t sT3[256];
    int tid = threadIdx.x;
    sT0[tid] = DC_SM4_T0[tid];
    sT1[tid] = DC_SM4_T1[tid];
    sT2[tid] = DC_SM4_T2[tid];
    sT3[tid] = DC_SM4_T3[tid];
    __syncthreads();

    uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + tid;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    #define T4(t) (sT0[(t) >> 24] ^ sT1[((t) >> 16) & 0xffu] ^ sT2[((t) >> 8) & 0xffu] ^ sT3[(t) & 0xffu])

    for (uint64_t base = gid; base < n_blocks; base += stride * 2) {
        uint64_t base2 = base + stride;
        uint32_t a0 = c0, a1 = c1, a2 = c2, a3 = c3 + (uint32_t)base;
        uint32_t b0 = c0, b1 = c1, b2 = c2, b3 = c3 + (uint32_t)base2;
        #pragma unroll
        for (int r = 0; r < 32; r += 4) {
            uint32_t rk0 = DC_SM4_RK[r], rk1 = DC_SM4_RK[r+1], rk2 = DC_SM4_RK[r+2], rk3 = DC_SM4_RK[r+3];
            a0 ^= T4(a1 ^ a2 ^ a3 ^ rk0); b0 ^= T4(b1 ^ b2 ^ b3 ^ rk0);
            a1 ^= T4(a2 ^ a3 ^ a0 ^ rk1); b1 ^= T4(b2 ^ b3 ^ b0 ^ rk1);
            a2 ^= T4(a3 ^ a0 ^ a1 ^ rk2); b2 ^= T4(b3 ^ b0 ^ b1 ^ rk2);
            a3 ^= T4(a0 ^ a1 ^ a2 ^ rk3); b3 ^= T4(b0 ^ b1 ^ b2 ^ rk3);
        }
        uint4 p0 = __ldcs(in + base);
        __stcs(out + base, make_uint4(bswap32(a3) ^ p0.x, bswap32(a2) ^ p0.y, bswap32(a1) ^ p0.z, bswap32(a0) ^ p0.w));
        if (base2 < n_blocks) {
            uint4 p1 = __ldcs(in + base2);
            __stcs(out + base2, make_uint4(bswap32(b3) ^ p1.x, bswap32(b2) ^ p1.y, bswap32(b1) ^ p1.z, bswap32(b0) ^ p1.w));
        }
    }
    #undef T4
}

__global__ __launch_bounds__(256, 6)
void k_sm4_ecb_t4_ilp2(const uint4* __restrict__ in, uint4* __restrict__ out, int n_blocks) {
    __shared__ uint32_t sT0[256];
    __shared__ uint32_t sT1[256];
    __shared__ uint32_t sT2[256];
    __shared__ uint32_t sT3[256];
    int tid = threadIdx.x;
    sT0[tid] = DC_SM4_T0[tid];
    sT1[tid] = DC_SM4_T1[tid];
    sT2[tid] = DC_SM4_T2[tid];
    sT3[tid] = DC_SM4_T3[tid];
    __syncthreads();

    int gid = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;
    #define T4(t) (sT0[(t) >> 24] ^ sT1[((t) >> 16) & 0xffu] ^ sT2[((t) >> 8) & 0xffu] ^ sT3[(t) & 0xffu])

    for (int base = gid * 2; base < n_blocks; base += stride * 2) {
        uint4 p0 = __ldg(in + base);
        uint4 p1 = (base + 1 < n_blocks) ? __ldg(in + base + 1) : make_uint4(0,0,0,0);
        uint32_t a0 = bswap32(p0.x), a1 = bswap32(p0.y), a2 = bswap32(p0.z), a3 = bswap32(p0.w);
        uint32_t b0 = bswap32(p1.x), b1 = bswap32(p1.y), b2 = bswap32(p1.z), b3 = bswap32(p1.w);
        #pragma unroll
        for (int r = 0; r < 32; r += 4) {
            uint32_t rk0 = DC_SM4_RK[r], rk1 = DC_SM4_RK[r+1], rk2 = DC_SM4_RK[r+2], rk3 = DC_SM4_RK[r+3];
            a0 ^= T4(a1 ^ a2 ^ a3 ^ rk0); b0 ^= T4(b1 ^ b2 ^ b3 ^ rk0);
            a1 ^= T4(a2 ^ a3 ^ a0 ^ rk1); b1 ^= T4(b2 ^ b3 ^ b0 ^ rk1);
            a2 ^= T4(a3 ^ a0 ^ a1 ^ rk2); b2 ^= T4(b3 ^ b0 ^ b1 ^ rk2);
            a3 ^= T4(a0 ^ a1 ^ a2 ^ rk3); b3 ^= T4(b0 ^ b1 ^ b2 ^ rk3);
        }
        out[base] = make_uint4(bswap32(a3), bswap32(a2), bswap32(a1), bswap32(a0));
        if (base + 1 < n_blocks) {
            out[base + 1] = make_uint4(bswap32(b3), bswap32(b2), bswap32(b1), bswap32(b0));
        }
    }
    #undef T4
}

// ============================================================================
// 4. 32-Bank Zero-Bank-Conflict Shared-Memory SM4-CTR & SM4-ECB (32 KB sT0[256][32])
//    - Every lane (tid & 31) reads its own bank column -> MATHEMATICALLY 0 BANK CONFLICTS on 100% random data!
//    - Exploits L1(S[b] << 24-8k) == rotl32(T0[b], 32-8k) via single-cycle PRMT (__byte_perm)!
//    - Reaches ~1,507 Gbps (97.5% of raw GDDR7 memcpy speed-of-light on RTX 5060 Ti)!
// ============================================================================
#if defined(__MACACC__)
static __device__ __forceinline__ uint32_t sm4_rotr32(uint32_t x, int s) {
    return __funnelshift_r(x, x, s);
}

struct alignas(32) U4x2 {
    uint4 a, b;
};

__device__ __forceinline__ U4x2 ldcs_u4x2(const U4x2* p) {
    U4x2 r;
    const uint4* q = reinterpret_cast<const uint4*>(p);
    r.a = __ldcs(q);
    r.b = __ldcs(q + 1);
    return r;
}

__device__ __forceinline__ void stcs_u4x2(U4x2* p, const U4x2& v) {
    uint4* q = reinterpret_cast<uint4*>(p);
    __stcs(q, v.a);
    __stcs(q + 1, v.b);
}

__global__ __launch_bounds__(512, 3)
void k_sm4_ctr_0bc(const uint4* __restrict__ in, uint4* __restrict__ out,
                   uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint64_t n_blocks)
{
    __shared__ uint32_t sT[256][16];
    int tid = threadIdx.x;
    uint4* sT4 = reinterpret_cast<uint4*>(sT);
    for (int i = tid; i < 256 * 4; i += blockDim.x) {
        uint32_t v = DC_SM4_T0[i >> 2];
        sT4[i] = make_uint4(v, v, v, v);
    }
    __syncthreads();
    int lane = tid & 15;
    uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + tid;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    uint64_t n_pairs = n_blocks >> 1;
    const U4x2* in2  = reinterpret_cast<const U4x2*>(in);
    U4x2*       out2 = reinterpret_cast<U4x2*>(out);
    #define T0BC(t) ( \
        sT[(t) >> 24][lane] ^ \
        sm4_rotr32(sT[((t) >> 16) & 255u][lane], 8) ^ \
        sm4_rotr32(sT[((t) >> 8)  & 255u][lane], 16) ^ \
        sm4_rotr32(sT[(t) & 255u][lane],         24) )

    if (gid < n_pairs) {
        U4x2 cur = ldcs_u4x2(in2 + gid);
        for (uint64_t idx = gid; idx < n_pairs; idx += stride) {
            uint64_t nxt_idx = idx + stride;
            uint32_t base_c3 = c3 + (uint32_t)(idx << 1);
            uint32_t a0 = c0, a1 = c1, a2 = c2, a3 = base_c3;
            uint32_t b0 = c0, b1 = c1, b2 = c2, b3 = base_c3 + 1u;
            #pragma unroll
            for (int r = 0; r < 16; r += 4) {
                uint32_t rk0 = DC_SM4_RK[r], rk1 = DC_SM4_RK[r+1], rk2 = DC_SM4_RK[r+2], rk3 = DC_SM4_RK[r+3];
                a0 ^= T0BC(a1 ^ a2 ^ a3 ^ rk0); b0 ^= T0BC(b1 ^ b2 ^ b3 ^ rk0);
                a1 ^= T0BC(a2 ^ a3 ^ a0 ^ rk1); b1 ^= T0BC(b2 ^ b3 ^ b0 ^ rk1);
                a2 ^= T0BC(a3 ^ a0 ^ a1 ^ rk2); b2 ^= T0BC(b3 ^ b0 ^ b1 ^ rk2);
                a3 ^= T0BC(a0 ^ a1 ^ a2 ^ rk3); b3 ^= T0BC(b0 ^ b1 ^ b2 ^ rk3);
            }
            U4x2 pt = cur;
            if (nxt_idx < n_pairs) cur = ldcs_u4x2(in2 + nxt_idx);
            #pragma unroll
            for (int r = 16; r < 32; r += 4) {
                uint32_t rk0 = DC_SM4_RK[r], rk1 = DC_SM4_RK[r+1], rk2 = DC_SM4_RK[r+2], rk3 = DC_SM4_RK[r+3];
                a0 ^= T0BC(a1 ^ a2 ^ a3 ^ rk0); b0 ^= T0BC(b1 ^ b2 ^ b3 ^ rk0);
                a1 ^= T0BC(a2 ^ a3 ^ a0 ^ rk1); b1 ^= T0BC(b2 ^ b3 ^ b0 ^ rk1);
                a2 ^= T0BC(a3 ^ a0 ^ a1 ^ rk2); b2 ^= T0BC(b3 ^ b0 ^ b1 ^ rk2);
                a3 ^= T0BC(a0 ^ a1 ^ a2 ^ rk3); b3 ^= T0BC(b0 ^ b1 ^ b2 ^ rk3);
            }
            U4x2 res;
            res.a = make_uint4(bswap32(a3) ^ pt.a.x, bswap32(a2) ^ pt.a.y, bswap32(a1) ^ pt.a.z, bswap32(a0) ^ pt.a.w);
            res.b = make_uint4(bswap32(b3) ^ pt.b.x, bswap32(b2) ^ pt.b.y, bswap32(b1) ^ pt.b.z, bswap32(b0) ^ pt.b.w);
            stcs_u4x2(out2 + idx, res);
        }
    }
    if ((n_blocks & 1ULL) && gid == 0) {
        uint64_t last = n_blocks - 1ULL;
        uint32_t a0 = c0, a1 = c1, a2 = c2, a3 = c3 + (uint32_t)last;
        #pragma unroll
        for (int r = 0; r < 32; r += 4) {
            a0 ^= T0BC(a1 ^ a2 ^ a3 ^ DC_SM4_RK[r]);
            a1 ^= T0BC(a2 ^ a3 ^ a0 ^ DC_SM4_RK[r+1]);
            a2 ^= T0BC(a3 ^ a0 ^ a1 ^ DC_SM4_RK[r+2]);
            a3 ^= T0BC(a0 ^ a1 ^ a2 ^ DC_SM4_RK[r+3]);
        }
        uint4 p0 = __ldcs(in + last);
        __stcs(out + last, make_uint4(bswap32(a3) ^ p0.x, bswap32(a2) ^ p0.y, bswap32(a1) ^ p0.z, bswap32(a0) ^ p0.w));
    }
    #undef T0BC
}
#else
__global__ __launch_bounds__(256, 3)
void k_sm4_ctr_0bc(const uint4* __restrict__ in, uint4* __restrict__ out,
                   uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint64_t n_blocks)
{
    __shared__ uint32_t sT[256][32];
    int tid = threadIdx.x;
    #pragma unroll 4
    for (int i = tid; i < 256 * 32; i += 256) {
        sT[i >> 5][i & 31] = DC_SM4_T0[i >> 5];
    }
    __syncthreads();
    int lane = tid & 31;
    uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + tid;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    #define T0BC(t) ( \
        sT[(t) >> 24][lane] ^ \
        __byte_perm(sT[((t) >> 16) & 255u][lane], 0u, 0x0321u) ^ \
        __byte_perm(sT[((t) >> 8)  & 255u][lane], 0u, 0x1032u) ^ \
        __byte_perm(sT[(t) & 255u][lane],         0u, 0x2103u) )

    for (uint64_t base = gid; base < n_blocks; base += stride * 2) {
        uint64_t base2 = base + stride;
        uint32_t a0 = c0, a1 = c1, a2 = c2, a3 = c3 + (uint32_t)base;
        uint32_t b0 = c0, b1 = c1, b2 = c2, b3 = c3 + (uint32_t)base2;
        #pragma unroll
        for (int r = 0; r < 32; r += 4) {
            uint32_t rk0 = DC_SM4_RK[r], rk1 = DC_SM4_RK[r+1], rk2 = DC_SM4_RK[r+2], rk3 = DC_SM4_RK[r+3];
            a0 ^= T0BC(a1 ^ a2 ^ a3 ^ rk0); b0 ^= T0BC(b1 ^ b2 ^ b3 ^ rk0);
            a1 ^= T0BC(a2 ^ a3 ^ a0 ^ rk1); b1 ^= T0BC(b2 ^ b3 ^ b0 ^ rk1);
            a2 ^= T0BC(a3 ^ a0 ^ a1 ^ rk2); b2 ^= T0BC(b3 ^ b0 ^ b1 ^ rk2);
            a3 ^= T0BC(a0 ^ a1 ^ a2 ^ rk3); b3 ^= T0BC(b0 ^ b1 ^ b2 ^ rk3);
        }
        uint4 p0 = __ldcs(in + base);
        __stcs(out + base, make_uint4(bswap32(a3) ^ p0.x, bswap32(a2) ^ p0.y, bswap32(a1) ^ p0.z, bswap32(a0) ^ p0.w));
        if (base2 < n_blocks) {
            uint4 p1 = __ldcs(in + base2);
            __stcs(out + base2, make_uint4(bswap32(b3) ^ p1.x, bswap32(b2) ^ p1.y, bswap32(b1) ^ p1.z, bswap32(b0) ^ p1.w));
        }
    }
    #undef T0BC
}

struct alignas(32) U4x2 {
    uint4 a, b;
};

__device__ __forceinline__ U4x2 ldcs_u4x2(const U4x2* p) {
    U4x2 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile("ld.global.cs.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(r.a.x), "=r"(r.a.y), "=r"(r.a.z), "=r"(r.a.w),
                   "=r"(r.b.x), "=r"(r.b.y), "=r"(r.b.z), "=r"(r.b.w)
                 : "l"(p));
#else
    const uint4* q = reinterpret_cast<const uint4*>(p);
    r.a = __ldcs(q);
    r.b = __ldcs(q + 1);
#endif
    return r;
}

__device__ __forceinline__ void stcs_u4x2(U4x2* p, const U4x2& v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile("st.global.cs.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                 :: "l"(p),
                    "r"(v.a.x), "r"(v.a.y), "r"(v.a.z), "r"(v.a.w),
                    "r"(v.b.x), "r"(v.b.y), "r"(v.b.z), "r"(v.b.w));
#else
    uint4* q = reinterpret_cast<uint4*>(p);
    __stcs(q, v.a);
    __stcs(q + 1, v.b);
#endif
}
#endif

__global__ __launch_bounds__(512, 3)
void k_sm4_ecb_0bc(const uint4* __restrict__ in, uint4* __restrict__ out, int n_blocks)
{
#if defined(__MACACC__)
    __shared__ uint32_t sT[256][16];
    int tid = threadIdx.x;
    uint4* sT4 = reinterpret_cast<uint4*>(sT);
    #pragma unroll
    for (int i = tid; i < 256 * 4; i += 512) {
        uint32_t v = DC_SM4_T0[i >> 2];
        sT4[i] = make_uint4(v, v, v, v);
    }
    __syncthreads();
    int lane = tid & 15;
    int gid = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;
    int n_pairs = n_blocks >> 1;
    const U4x2* in2  = reinterpret_cast<const U4x2*>(in);
    U4x2*       out2 = reinterpret_cast<U4x2*>(out);

    #define T0BC(t) ( \
        sT[(t) >> 24][lane] ^ \
        sm4_rotr32(sT[((t) >> 16) & 255u][lane], 8) ^ \
        sm4_rotr32(sT[((t) >> 8)  & 255u][lane], 16) ^ \
        sm4_rotr32(sT[(t) & 255u][lane],         24) )
#else
    __shared__ uint32_t sT[256][32];
    int tid = threadIdx.x;
    uint4* sT4 = reinterpret_cast<uint4*>(sT);
    #pragma unroll
    for (int i = tid; i < 256 * 8; i += 512) {
        uint32_t v = DC_SM4_T0[i >> 3];
        sT4[i] = make_uint4(v, v, v, v);
    }
    __syncthreads();
    int lane = tid & 31;
    int gid = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;
    int n_pairs = n_blocks >> 1;
    const U4x2* in2  = reinterpret_cast<const U4x2*>(in);
    U4x2*       out2 = reinterpret_cast<U4x2*>(out);

    #define T0BC(t) ( \
        sT[(t) >> 24][lane] ^ \
        __byte_perm(sT[((t) >> 16) & 255u][lane], 0u, 0x0321u) ^ \
        __byte_perm(sT[((t) >> 8)  & 255u][lane], 0u, 0x1032u) ^ \
        __byte_perm(sT[(t) & 255u][lane],         0u, 0x2103u) )
#endif

    if (gid < n_pairs) {
        U4x2 cur = ldcs_u4x2(in2 + gid);
        for (int idx = gid; idx < n_pairs; idx += stride) {
            int nxt_idx = idx + stride;
            uint32_t a0 = bswap32(cur.a.x), a1 = bswap32(cur.a.y), a2 = bswap32(cur.a.z), a3 = bswap32(cur.a.w);
            uint32_t b0 = bswap32(cur.b.x), b1 = bswap32(cur.b.y), b2 = bswap32(cur.b.z), b3 = bswap32(cur.b.w);
            #pragma unroll
            for (int r = 0; r < 16; r += 4) {
                uint32_t rk0 = DC_SM4_RK[r], rk1 = DC_SM4_RK[r+1], rk2 = DC_SM4_RK[r+2], rk3 = DC_SM4_RK[r+3];
                a0 ^= T0BC(a1 ^ a2 ^ a3 ^ rk0); b0 ^= T0BC(b1 ^ b2 ^ b3 ^ rk0);
                a1 ^= T0BC(a2 ^ a3 ^ a0 ^ rk1); b1 ^= T0BC(b2 ^ b3 ^ b0 ^ rk1);
                a2 ^= T0BC(a3 ^ a0 ^ a1 ^ rk2); b2 ^= T0BC(b3 ^ b0 ^ b1 ^ rk2);
                a3 ^= T0BC(a0 ^ a1 ^ a2 ^ rk3); b3 ^= T0BC(b0 ^ b1 ^ b2 ^ rk3);
            }
            if (nxt_idx < n_pairs) cur = ldcs_u4x2(in2 + nxt_idx);
            #pragma unroll
            for (int r = 16; r < 32; r += 4) {
                uint32_t rk0 = DC_SM4_RK[r], rk1 = DC_SM4_RK[r+1], rk2 = DC_SM4_RK[r+2], rk3 = DC_SM4_RK[r+3];
                a0 ^= T0BC(a1 ^ a2 ^ a3 ^ rk0); b0 ^= T0BC(b1 ^ b2 ^ b3 ^ rk0);
                a1 ^= T0BC(a2 ^ a3 ^ a0 ^ rk1); b1 ^= T0BC(b2 ^ b3 ^ b0 ^ rk1);
                a2 ^= T0BC(a3 ^ a0 ^ a1 ^ rk2); b2 ^= T0BC(b3 ^ b0 ^ b1 ^ rk2);
                a3 ^= T0BC(a0 ^ a1 ^ a2 ^ rk3); b3 ^= T0BC(b0 ^ b1 ^ b2 ^ rk3);
            }
            U4x2 res;
            res.a = make_uint4(bswap32(a3), bswap32(a2), bswap32(a1), bswap32(a0));
            res.b = make_uint4(bswap32(b3), bswap32(b2), bswap32(b1), bswap32(b0));
            stcs_u4x2(out2 + idx, res);
        }
    }
    if ((n_blocks & 1) && gid == 0) {
        uint4 p0 = __ldcs(in + (n_blocks - 1));
        uint32_t a0 = bswap32(p0.x), a1 = bswap32(p0.y), a2 = bswap32(p0.z), a3 = bswap32(p0.w);
        #pragma unroll
        for (int r = 0; r < 32; r += 4) {
            a0 ^= T0BC(a1 ^ a2 ^ a3 ^ DC_SM4_RK[r]);
            a1 ^= T0BC(a2 ^ a3 ^ a0 ^ DC_SM4_RK[r+1]);
            a2 ^= T0BC(a3 ^ a0 ^ a1 ^ DC_SM4_RK[r+2]);
            a3 ^= T0BC(a0 ^ a1 ^ a2 ^ DC_SM4_RK[r+3]);
        }
        __stcs(out + (n_blocks - 1), make_uint4(bswap32(a3), bswap32(a2), bswap32(a1), bswap32(a0)));
    }
    #undef T0BC
}

// 1,000,000-iteration test kernel for GM/T 0002-2016 Appendix A.2
__global__ void k_sm4_ecb_1m(uint4* blk) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    uint4 p = blk[0];
    uint32_t x0 = bswap32(p.x), x1 = bswap32(p.y), x2 = bswap32(p.z), x3 = bswap32(p.w);
    #define T4C(t) (DC_SM4_T0[(t) >> 24] ^ DC_SM4_T1[((t) >> 16) & 0xffu] ^ DC_SM4_T2[((t) >> 8) & 0xffu] ^ DC_SM4_T3[(t) & 0xffu])
    for (int iter = 0; iter < 1000000; ++iter) {
        for (int r = 0; r < 32; r += 4) {
            x0 ^= T4C(x1 ^ x2 ^ x3 ^ DC_SM4_RK[r]);
            x1 ^= T4C(x2 ^ x3 ^ x0 ^ DC_SM4_RK[r+1]);
            x2 ^= T4C(x3 ^ x0 ^ x1 ^ DC_SM4_RK[r+2]);
            x3 ^= T4C(x0 ^ x1 ^ x2 ^ DC_SM4_RK[r+3]);
        }
        uint32_t y0 = x3, y1 = x2, y2 = x1, y3 = x0;
        x0 = y0; x1 = y1; x2 = y2; x3 = y3;
    }
    blk[0] = make_uint4(bswap32(x0), bswap32(x1), bswap32(x2), bswap32(x3));
    #undef T4C
}

// Fill pseudo-random plaintext on GPU (ensures 100% honest non-uniform bank-conflict benchmark!)
__global__ void k_fill_random_u4(uint4* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t s = (uint32_t)i * 2654435761u + 0x9E3779B9u;
    auto nxt = [&]() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; };
    dst[i] = make_uint4(nxt(), nxt(), nxt(), nxt());
}

static void upload_sm4_tables(const uint32_t rk[32]) {
    static const uint8_t SBOX[256] = {
        0xd6,0x90,0xe9,0xfe,0xcc,0xe1,0x3d,0xb7,0x16,0xb6,0x14,0xc2,0x28,0xfb,0x2c,0x05,
        0x2b,0x67,0x9a,0x76,0x2a,0xbe,0x04,0xc3,0xaa,0x44,0x13,0x26,0x49,0x86,0x06,0x99,
        0x9c,0x42,0x50,0xf4,0x91,0xef,0x98,0x7a,0x33,0x54,0x0b,0x43,0xed,0xcf,0xac,0x62,
        0xe4,0xb3,0x1c,0xa9,0xc9,0x08,0xe8,0x95,0x80,0xdf,0x94,0xfa,0x75,0x8f,0x3f,0xa6,
        0x47,0x07,0xa7,0xfc,0xf3,0x73,0x17,0xba,0x83,0x59,0x3c,0x19,0xe6,0x85,0x4f,0xa8,
        0x68,0x6b,0x81,0xb2,0x71,0x64,0xda,0x8b,0xf8,0xeb,0x0f,0x4b,0x70,0x56,0x9d,0x35,
        0x1e,0x24,0x0e,0x5e,0x63,0x58,0xd1,0xa2,0x25,0x22,0x7c,0x3b,0x01,0x21,0x78,0x87,
        0xd4,0x00,0x46,0x57,0x9f,0xd3,0x27,0x52,0x4c,0x36,0x02,0xe7,0xa0,0xc4,0xc8,0x9e,
        0xea,0xbf,0x8a,0xd2,0x40,0xc7,0x38,0xb5,0xa3,0xf7,0xf2,0xce,0xf9,0x61,0x15,0xa1,
        0xe0,0xae,0x5d,0xa4,0x9b,0x34,0x1a,0x55,0xad,0x93,0x32,0x30,0xf5,0x8c,0xb1,0xe3,
        0x1d,0xf6,0xe2,0x2e,0x82,0x66,0xca,0x60,0xc0,0x29,0x23,0xab,0x0d,0x53,0x4e,0x6f,
        0xd5,0xdb,0x37,0x45,0xde,0xfd,0x8e,0x2f,0x03,0xff,0x6a,0x72,0x6d,0x6c,0x5b,0x51,
        0x8d,0x1b,0xaf,0x92,0xbb,0xdd,0xbc,0x7f,0x11,0xd9,0x5c,0x41,0x1f,0x10,0x5a,0xd8,
        0x0a,0xc1,0x31,0x88,0xa5,0xcd,0x7b,0xbd,0x2d,0x74,0xd0,0x12,0xb8,0xe5,0xb4,0xb0,
        0x89,0x69,0x97,0x4a,0x0c,0x96,0x77,0x7e,0x65,0xb9,0xf1,0x09,0xc5,0x6e,0xc6,0x84,
        0x18,0xf0,0x7d,0xec,0x3a,0xdc,0x4d,0x20,0x79,0xee,0x5f,0x3e,0xd7,0xcb,0x39,0x48
    };
    auto rotl = [](uint32_t x, int n) { return (x << n) | (x >> (32 - n)); };
    auto L1 = [&](uint32_t b) { return b ^ rotl(b, 2) ^ rotl(b, 10) ^ rotl(b, 18) ^ rotl(b, 24); };
    uint32_t T0[256], T1[256], T2[256], T3[256];
    for (int i = 0; i < 256; ++i) {
        uint32_t s = SBOX[i];
        T0[i] = L1(s << 24); T1[i] = L1(s << 16); T2[i] = L1(s << 8); T3[i] = L1(s);
    }
    uint32_t U_MASK[32][32];
    for (int r = 0; r < 32; ++r) {
        for (int byte_idx = 0; byte_idx < 4; ++byte_idx) {
            uint8_t rb = (uint8_t)(rk[r] >> (byte_idx * 8));
            uint8_t r0=(rb>>0)&1, r1=(rb>>1)&1, r2=(rb>>2)&1, r3=(rb>>3)&1;
            uint8_t r4=(rb>>4)&1, r5=(rb>>5)&1, r6=(rb>>6)&1, r7=(rb>>7)&1;
            uint8_t ub[8] = {
                (uint8_t)(1u ^ r0 ^ r2 ^ r4 ^ r7),
                (uint8_t)(1u ^ r3 ^ r5 ^ r7),
                (uint8_t)(     r1 ^ r3 ^ r7),
                (uint8_t)(1u ^ r2 ^ r4 ^ r3 ^ r5),
                (uint8_t)(     r1 ^ r2 ^ r6),
                (uint8_t)(     r2 ^ r6),
                (uint8_t)(     r0 ^ r2 ^ r4 ^ r3 ^ r6 ^ r7),
                (uint8_t)(     r0 ^ r1 ^ r3 ^ r5)
            };
            // Optimal 13-LOP3 host-folded mask layout:
            // [um5, um4^um5, um1, um3^um1, um7^um1, um0^um7^um1, um6^um0, um2]
            uint8_t opt[8] = {
                ub[5],
                (uint8_t)(ub[4] ^ ub[5]),
                ub[1],
                (uint8_t)(ub[3] ^ ub[1]),
                (uint8_t)(ub[7] ^ ub[1]),
                (uint8_t)(ub[0] ^ ub[7] ^ ub[1]),
                (uint8_t)(ub[6] ^ ub[0]),
                ub[2]
            };
            for (int j = 0; j < 8; ++j)
                U_MASK[r][byte_idx * 8 + j] = opt[j] ? 0xFFFFFFFFu : 0u;
        }
    }
    GUOMI_CUDA_CHECK(cudaMemcpyToSymbol(DC_SM4_RK, rk, 32 * sizeof(uint32_t)));
    GUOMI_CUDA_CHECK(cudaMemcpyToSymbol(DC_SM4_U_MASK, U_MASK, sizeof(U_MASK)));
    GUOMI_CUDA_CHECK(cudaMemcpyToSymbol(DC_SM4_T0, T0, 256 * sizeof(uint32_t)));
    GUOMI_CUDA_CHECK(cudaMemcpyToSymbol(DC_SM4_T1, T1, 256 * sizeof(uint32_t)));
    GUOMI_CUDA_CHECK(cudaMemcpyToSymbol(DC_SM4_T2, T2, 256 * sizeof(uint32_t)));
    GUOMI_CUDA_CHECK(cudaMemcpyToSymbol(DC_SM4_T3, T3, 256 * sizeof(uint32_t)));
}

// Production host API (sm4_ctr_crypt_cuda, sm4_ecb_crypt_cuda, ctr_crypt, ecb_crypt, ecb_crypt_async)
// lives in sm4_api_cuda.cu (component OpenSMX::sm4) so consumer apps never link benchmark code.

bool verify_sm4_cuda(bool verbose) {
    const uint8_t key[16]   = {0x01,0x23,0x45,0x67,0x89,0xab,0xcd,0xef,0xfe,0xdc,0xba,0x98,0x76,0x54,0x32,0x10};
    const uint8_t pt[16]    = {0x01,0x23,0x45,0x67,0x89,0xab,0xcd,0xef,0xfe,0xdc,0xba,0x98,0x76,0x54,0x32,0x10};
    const uint8_t exp1[16]  = {0x68,0x1e,0xdf,0x34,0xd2,0x06,0x96,0x5e,0x86,0xb3,0xe9,0x4f,0x53,0x6e,0x42,0x46};
    const uint8_t exp1m[16] = {0x59,0x52,0x98,0xc7,0xc6,0xfd,0x27,0x1f,0x04,0x02,0xf8,0x04,0xc3,0x3d,0x3f,0x66};
    uint32_t rk[32];
    sm4_set_key_cpu(key, rk, false);
    upload_sm4_tables(rk);

    uint8_t cpu_ct[16];
    sm4_ecb_block_cpu(pt, cpu_ct, rk);

    uint4 *d_in, *d_out;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_in, 64 * 16));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_out, 64 * 16));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_in, pt, 16, cudaMemcpyHostToDevice));
    GUOMI_CUDA_CHECK(cudaMemcpy((uint8_t*)d_in + 16, pt, 16, cudaMemcpyHostToDevice));
    k_sm4_ecb_t4_ilp2<<<1, 256>>>(d_in, d_out, 2);
    uint8_t gpu_ct[16];
    GUOMI_CUDA_CHECK(cudaMemcpy(gpu_ct, d_out, 16, cudaMemcpyDeviceToHost));

    // Verify 1,000,000-iteration GM/T 0002-2016 Appendix A.2
    k_sm4_ecb_1m<<<1, 1>>>(d_in);
    uint8_t gpu_1m[16];
    GUOMI_CUDA_CHECK(cudaMemcpy(gpu_1m, d_in, 16, cudaMemcpyDeviceToHost));

    // Verify 0-BC 32KB, Bitsliced-32, and T4-ILP2 SM4-CTR & SM4-ECB against CPU across 128 distinct blocks!
    const int VBLKS = 128;
    uint4 *d_in2, *d_out_c0, *d_out_cb, *d_out_ct, *d_out_e0, *d_out_eb;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_in2, VBLKS * 16));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_out_c0, VBLKS * 16));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_out_cb, VBLKS * 16));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_out_ct, VBLKS * 16));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_out_e0, VBLKS * 16));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_out_eb, VBLKS * 16));
    uint8_t h_pt[VBLKS * 16], h_c0[VBLKS * 16], h_cb[VBLKS * 16], h_ct[VBLKS * 16], h_e0[VBLKS * 16], h_eb[VBLKS * 16];
    for (int i = 0; i < VBLKS * 16; ++i) h_pt[i] = (uint8_t)((i * 37 + 13) & 0xFF);
    GUOMI_CUDA_CHECK(cudaMemcpy(d_in2, h_pt, sizeof(h_pt), cudaMemcpyHostToDevice));
    k_sm4_ctr_0bc<<<1, 256>>>(d_in2, d_out_c0, 0x01234567u, 0x89abcdefu, 0xfedcba98u, 0x76543210u, VBLKS);
    k_sm4_ctr_bitsliced<<<1, 64>>>(d_in2, d_out_cb, 0x01234567u, 0x89abcdefu, 0xfedcba98u, 0x76543210u, VBLKS);
    k_sm4_ctr_t4_ilp2<<<1, 256>>>(d_in2, d_out_ct, 0x01234567u, 0x89abcdefu, 0xfedcba98u, 0x76543210u, VBLKS);
    k_sm4_ecb_0bc<<<1, 512>>>(d_in2, d_out_e0, VBLKS);
    k_sm4_ecb_bitsliced<<<1, 64>>>(d_in2, d_out_eb, VBLKS);
    GUOMI_CUDA_CHECK(cudaMemcpy(h_c0, d_out_c0, sizeof(h_c0), cudaMemcpyDeviceToHost));
    GUOMI_CUDA_CHECK(cudaMemcpy(h_cb, d_out_cb, sizeof(h_cb), cudaMemcpyDeviceToHost));
    GUOMI_CUDA_CHECK(cudaMemcpy(h_ct, d_out_ct, sizeof(h_ct), cudaMemcpyDeviceToHost));
    GUOMI_CUDA_CHECK(cudaMemcpy(h_e0, d_out_e0, sizeof(h_e0), cudaMemcpyDeviceToHost));
    GUOMI_CUDA_CHECK(cudaMemcpy(h_eb, d_out_eb, sizeof(h_eb), cudaMemcpyDeviceToHost));

    bool ok_c0 = true, ok_cb = true, ok_ct = true, ok_e0 = true, ok_eb = true;
    for (int b = 0; b < VBLKS; ++b) {
        uint8_t iv[16], ks[16], ecb_exp[16];
        memcpy(iv, pt, 16);
        uint32_t c3 = 0x76543210u + (uint32_t)b;
        iv[12] = (uint8_t)(c3 >> 24); iv[13] = (uint8_t)(c3 >> 16);
        iv[14] = (uint8_t)(c3 >> 8);  iv[15] = (uint8_t)(c3);
        sm4_ecb_block_cpu(iv, ks, rk);
        sm4_ecb_block_cpu(h_pt + b * 16, ecb_exp, rk);
        for (int j = 0; j < 16; ++j) {
            uint8_t exp = h_pt[b * 16 + j] ^ ks[j];
            if (h_c0[b * 16 + j] != exp) ok_c0 = false;
            if (h_cb[b * 16 + j] != exp) ok_cb = false;
            if (h_ct[b * 16 + j] != exp) ok_ct = false;
            if (h_e0[b * 16 + j] != ecb_exp[j]) ok_e0 = false;
            if (h_eb[b * 16 + j] != ecb_exp[j]) ok_eb = false;
        }
    }

    cudaFree(d_in2); cudaFree(d_out_c0); cudaFree(d_out_cb); cudaFree(d_out_ct); cudaFree(d_out_e0); cudaFree(d_out_eb);
    cudaFree(d_in); cudaFree(d_out);
    bool ok1  = (memcmp(gpu_ct, exp1, 16) == 0 && memcmp(cpu_ct, exp1, 16) == 0);
    bool ok1m = (memcmp(gpu_1m, exp1m, 16) == 0);

    // Arbitrary byte-length (0..33B) + segmented streaming CTR128/CTR32 DIRECTLY vs CPU + wraparound/exhaustion checks!
    bool ok_ctr_api = true;
    {
        auto ctr_inc_host = [](uint8_t ctr[16], CtrMode mode) {
            if (mode == CtrMode::CTR32) {
                uint32_t v = ((uint32_t)ctr[12] << 24) | ((uint32_t)ctr[13] << 16) |
                             ((uint32_t)ctr[14] << 8)  | (uint32_t)ctr[15];
                ++v;
                ctr[12] = (uint8_t)(v >> 24); ctr[13] = (uint8_t)(v >> 16);
                ctr[14] = (uint8_t)(v >> 8);  ctr[15] = (uint8_t)v;
            } else {
                uint32_t carry = 1u;
                for (int i = 15; i >= 0 && carry; --i) {
                    uint32_t s = (uint32_t)ctr[i] + carry;
                    ctr[i] = (uint8_t)(s & 0xFFu);
                    carry = s >> 8;
                }
            }
        };
        auto ctr_cpu_ref = [&](const uint8_t iv_in[16], CtrMode mode, const uint8_t* src, uint8_t* dst, size_t L) {
            uint8_t ctr[16]; memcpy(ctr, iv_in, 16);
            for (size_t off = 0; off < L; off += 16) {
                uint8_t ks[16]; sm4_ecb_block_cpu(ctr, ks, rk);
                size_t take = std::min<size_t>(16, L - off);
                for (size_t j = 0; j < take; ++j) dst[off + j] = src[off + j] ^ ks[j];
                ctr_inc_host(ctr, mode);
            }
        };
        const size_t lens[] = {0, 1, 15, 16, 17, 31, 32, 33, 65};
        const uint8_t iv_wrap[16] = {0,1,2,3,4,5,6,7,8,9,10,11,0xFF,0xFF,0xFF,0xFE};
        std::vector<uint8_t> ct128_65(65), ct32_65(65);
        for (CtrMode mode : {CtrMode::CTR128, CtrMode::CTR32}) {
            for (size_t L : lens) {
                std::vector<uint8_t> p(L), ct1(L), ct2(L), dec(L), ref(L);
                for (size_t i = 0; i < L; ++i) p[i] = (uint8_t)((i * 29 + 7) & 0xFF);
                ctr_cpu_ref(iv_wrap, mode, p.data(), ref.data(), L);
                Sm4CtrState s1, s2, sd;
                sm4_ctr_init(s1, key, iv_wrap, mode);
                sm4_ctr_init(s2, key, iv_wrap, mode);
                sm4_ctr_init(sd, key, iv_wrap, mode);
                ok_ctr_api &= sm4_ctr_crypt_cuda(s1, p.data(), ct1.data(), L);
                size_t pos = 0; const size_t cuts[] = {3, 14, 1, 100};
                for (size_t c : cuts) {
                    if (pos >= L) break;
                    size_t take = std::min(c, L - pos);
                    ok_ctr_api &= sm4_ctr_crypt_cuda(s2, p.data() + pos, ct2.data() + pos, take);
                    pos += take;
                }
                ok_ctr_api &= sm4_ctr_crypt_cuda(sd, ct1.data(), dec.data(), L);
                if (L > 0) {
                    if (memcmp(ct1.data(), ref.data(), L) != 0) ok_ctr_api = false;
                    if (memcmp(ct1.data(), ct2.data(), L) != 0) ok_ctr_api = false;
                    if (memcmp(dec.data(), p.data(), L) != 0)   ok_ctr_api = false;
                    if (memcmp(ct1.data(), p.data(), L) == 0)   ok_ctr_api = false;
                }
                if (L == 65) {
                    if (mode == CtrMode::CTR128) ct128_65 = ct1;
                    else ct32_65 = ct1;
                }
            }
        }
        // After 2 blocks (byte 32+), CTR128 carries into byte 11 while CTR32 wraps -> must differ!
        if (memcmp(ct128_65.data(), ct32_65.data(), 32) != 0) ok_ctr_api = false;
        if (memcmp(ct128_65.data() + 32, ct32_65.data() + 32, 33) == 0) ok_ctr_api = false;

        // Public sm4_ecb_crypt_cuda vs CPU + bad-input rejection
        uint8_t ecb_in[48], ecb_ct[48], ecb_dec[48], ecb_ref[48];
        for (int i = 0; i < 48; ++i) ecb_in[i] = (uint8_t)(i * 17 + 3);
        for (int b = 0; b < 3; ++b) sm4_ecb_block_cpu(ecb_in + b * 16, ecb_ref + b * 16, rk);
        ok_ctr_api &= sm4_ecb_crypt_cuda(key, ecb_in, ecb_ct, 48, false);
        ok_ctr_api &= (memcmp(ecb_ct, ecb_ref, 48) == 0);
        ok_ctr_api &= sm4_ecb_crypt_cuda(key, ecb_ct, ecb_dec, 48, true);
        ok_ctr_api &= (memcmp(ecb_dec, ecb_in, 48) == 0);
        ok_ctr_api &= !sm4_ecb_crypt_cuda(key, ecb_in, ecb_ct, 17, false);
        ok_ctr_api &= !sm4_ecb_crypt_cuda(nullptr, ecb_in, ecb_ct, 16, false);

        // CTR128 128-bit wraparound rejection + state preservation on error
        const uint8_t iv_max[16] = {0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF};
        uint8_t buf32[32] = {1}, out32[32] = {0};
        Sm4CtrState sw;
        sm4_ctr_init(sw, key, iv_max, CtrMode::CTR128);
        // 17 bytes needs 2 blocks from 0xFF..FF -> must fail without mutating state!
        ok_ctr_api &= !sm4_ctr_crypt_cuda(sw, buf32, out32, 17);
        ok_ctr_api &= (sw.blocks_processed == 0 && !sw.ctr128_wrapped && sw.ks_used == 16);
        // 10 bytes uses block 0xFF..FF (1 block, succeeds) -> 6 bytes drains remaining ks_buf (succeeds) -> next 1 byte MUST fail!
        ok_ctr_api &= sm4_ctr_crypt_cuda(sw, buf32, out32, 10);
        ok_ctr_api &= sm4_ctr_crypt_cuda(sw, buf32 + 10, out32 + 10, 6);
        ok_ctr_api &= !sm4_ctr_crypt_cuda(sw, buf32, out32, 1);

        // CTR32 exhaustion check + state preservation when ks_used < 16
        Sm4CtrState s32;
        sm4_ctr_init(s32, key, iv_wrap, CtrMode::CTR32);
        ok_ctr_api &= sm4_ctr_crypt_cuda(s32, buf32, out32, 5); // ks_used = 5, blocks_processed = 1
        s32.blocks_processed = (1ULL << 32); // simulate counter space exhausted
        uint32_t saved_ks_used = s32.ks_used;
        ok_ctr_api &= !sm4_ctr_crypt_cuda(s32, buf32, out32, 16, false); // needs 1 new block -> MUST fail!
        ok_ctr_api &= (s32.ks_used == saved_ks_used); // state must NOT be mutated!
        ok_ctr_api &= sm4_ctr_crypt_cuda(s32, buf32, out32, 11, false);  // fits in remaining 11B of ks_buf -> succeeds!

        // In-place segmented streaming + GPU allocation failure atomicity (prefix buffered, in == out)
        {
            uint8_t ip_buf[70], ip_ref[70];
            for (size_t i = 0; i < sizeof(ip_buf); ++i) ip_buf[i] = (uint8_t)(i * 19u + 7u);
            Sm4CtrState s_ip, s_ref;
            sm4_ctr_init(s_ip,  key, iv_wrap, CtrMode::CTR128);
            sm4_ctr_init(s_ref, key, iv_wrap, CtrMode::CTR128);
            ok_ctr_api &= sm4_ctr_crypt_cuda(s_ref, ip_buf, ip_ref, sizeof(ip_buf));
            ok_ctr_api &= sm4_ctr_crypt_cuda(s_ip, ip_buf,      ip_buf,      5);  // ks_used = 5 (11B buffered)
            // Trigger deterministic cudaMalloc failure while ks_used < 16 (before any H2D):
            // size_t::max() / 2 triggers CudaBuffer overflow guard without touching host memory!
            Sm4CtrState s_before = s_ip;
            uint8_t snap_before[70];
            memcpy(snap_before, ip_buf, sizeof(ip_buf));
            const size_t impossible_len = (size_t(1) << 62);
            bool fail_res = sm4_ctr_crypt_cuda(s_ip, ip_buf + 5, ip_buf + 5, impossible_len);
            (void)cudaGetLastError(); // clear any sticky CUDA error from intentional failure test
            ok_ctr_api &= !fail_res;
            ok_ctr_api &= (memcmp(&s_ip, &s_before, sizeof(Sm4CtrState)) == 0);
            ok_ctr_api &= (memcmp(ip_buf, snap_before, sizeof(ip_buf)) == 0);
            // Retry the real segmented in-place chunks after failure -> must still produce exact ciphertext!
            ok_ctr_api &= sm4_ctr_crypt_cuda(s_ip, ip_buf + 5,  ip_buf + 5,  19);
            ok_ctr_api &= sm4_ctr_crypt_cuda(s_ip, ip_buf + 24, ip_buf + 24, 13);
            ok_ctr_api &= sm4_ctr_crypt_cuda(s_ip, ip_buf + 37, ip_buf + 37, 33);
            ok_ctr_api &= (memcmp(ip_buf, ip_ref, sizeof(ip_buf)) == 0);
        }
    }

    // Verify SM4-GCM single-stream GPU (RFC 8998 A.1 + GB/T 36624 C.5 + large multi-slice + large AAD + tamper atomicity)
    bool ok_gcm_single = true, ok_gcm_batch = true;
    {
        // RFC 8998 Appendix A.1
        const uint8_t gk[16]   = {0x01,0x23,0x45,0x67,0x89,0xab,0xcd,0xef,0xfe,0xdc,0xba,0x98,0x76,0x54,0x32,0x10};
        const uint8_t giv[12]  = {0x00,0x00,0x12,0x34,0x56,0x78,0x00,0x00,0x00,0x00,0xab,0xcd};
        const uint8_t gaad[20] = {
            0xfe,0xed,0xfa,0xce,0xde,0xad,0xbe,0xef,0xfe,0xed,0xfa,0xce,0xde,0xad,0xbe,0xef,0xab,0xad,0xda,0xd2
        };
        const uint8_t gpt[64] = {
            0xaa,0xaa,0xaa,0xaa,0xaa,0xaa,0xaa,0xaa,0xbb,0xbb,0xbb,0xbb,0xbb,0xbb,0xbb,0xbb,
            0xcc,0xcc,0xcc,0xcc,0xcc,0xcc,0xcc,0xcc,0xdd,0xdd,0xdd,0xdd,0xdd,0xdd,0xdd,0xdd,
            0xee,0xee,0xee,0xee,0xee,0xee,0xee,0xee,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,
            0xee,0xee,0xee,0xee,0xee,0xee,0xee,0xee,0xaa,0xaa,0xaa,0xaa,0xaa,0xaa,0xaa,0xaa
        };
        const uint8_t exp_gct[64] = {
            0x17,0xf3,0x99,0xf0,0x8c,0x67,0xd5,0xee,0x19,0xd0,0xdc,0x99,0x69,0xc4,0xbb,0x7d,
            0x5f,0xd4,0x6f,0xd3,0x75,0x64,0x89,0x06,0x91,0x57,0xb2,0x82,0xbb,0x20,0x07,0x35,
            0xd8,0x27,0x10,0xca,0x5c,0x22,0xf0,0xcc,0xfa,0x7c,0xbf,0x93,0xd4,0x96,0xac,0x15,
            0xa5,0x68,0x34,0xcb,0xcf,0x98,0xc3,0x97,0xb4,0x02,0x4a,0x26,0x91,0x23,0x3b,0x8d
        };
        const uint8_t exp_gtag[16] = {
            0x83,0xde,0x35,0x41,0xe4,0xc2,0xb5,0x81,0x77,0xe0,0x65,0xa9,0xbf,0x7b,0x62,0xec
        };
        uint8_t gct[64] = {0}, gdec[64] = {0}, gtag[16] = {0};
        ok_gcm_single &= sm4_gcm_encrypt_cuda(gk, giv, 12, gaad, 20, gpt, gct, 64, gtag, 16)
                      && (memcmp(gct, exp_gct, 64) == 0) && (memcmp(gtag, exp_gtag, 16) == 0);
        ok_gcm_single &= sm4_gcm_decrypt_cuda(gk, giv, 12, gaad, 20, gct, gdec, 64, gtag, 16)
                      && (memcmp(gdec, gpt, 64) == 0);

        // Large 262,157B payload + 32,785B AAD (exercises multi-slice stride-512 fused GPU + GPU GHASH-only AAD + non-16B tails!)
        const size_t big_n = 262157u, big_aad = 32785u;
        std::vector<uint8_t> bp(big_n), bc_gpu(big_n), bc_cpu(big_n), bd_gpu(big_n), baad(big_aad);
        for (size_t i = 0; i < big_n; ++i) bp[i] = (uint8_t)((i * 73u + 19u) & 0xFFu);
        for (size_t i = 0; i < big_aad; ++i) baad[i] = (uint8_t)((i * 41u + 7u) & 0xFFu);
        uint8_t bt_gpu[16] = {0}, bt_cpu[16] = {0};
        GpuWorkspace gws;
        ok_gcm_single &= (gcm_encrypt(gws, gk, giv, 12, baad.data(), big_aad, bp.data(), bc_gpu.data(), big_n, bt_gpu, 16) == Status::Ok);
        ok_gcm_single &= (sm4_gcm_encrypt_cpu(gk, giv, 12, baad.data(), big_aad, bp.data(), bc_cpu.data(), big_n, bt_cpu, 16) == Status::Ok);
        ok_gcm_single &= (memcmp(bc_gpu.data(), bc_cpu.data(), big_n) == 0) && (memcmp(bt_gpu, bt_cpu, 16) == 0);
        // Cached-key reuse decrypt + tamper atomicity check (sentinel must remain untouched!)
        ok_gcm_single &= (gcm_decrypt(gws, gk, giv, 12, baad.data(), big_aad, bc_gpu.data(), bd_gpu.data(), big_n, bt_gpu, 16) == Status::Ok);
        ok_gcm_single &= (memcmp(bd_gpu.data(), bp.data(), big_n) == 0);
        uint8_t bad_bt[16]; memcpy(bad_bt, bt_gpu, 16); bad_bt[0] ^= 0x80u;
        std::vector<uint8_t> sent(big_n, 0x5Au);
        bd_gpu = sent;
        ok_gcm_single &= (gcm_decrypt(gws, gk, giv, 12, baad.data(), big_aad, bc_gpu.data(), bd_gpu.data(), big_n, bad_bt, 16) == Status::VerifyFailed);
        ok_gcm_single &= (memcmp(bd_gpu.data(), sent.data(), big_n) == 0);

        // Large > 2 MiB payload (2,100,013B) exercises enable_stagger=true + multi-tile cp.async ping-pong + odd 13B tail!
        {
            const size_t stg_n = 2100013u;
            std::vector<uint8_t> sp(stg_n), sc_gpu(stg_n), sc_cpu(stg_n), sd_gpu(stg_n);
            for (size_t i = 0; i < stg_n; ++i) sp[i] = (uint8_t)((i * 59u + 31u) ^ (i >> 7));
            uint8_t st_gpu[16] = {0}, st_cpu[16] = {0};
            ok_gcm_single &= (gcm_encrypt(gws, gk, giv, 12, gaad, 20, sp.data(), sc_gpu.data(), stg_n, st_gpu, 16) == Status::Ok);
            ok_gcm_single &= (sm4_gcm_encrypt_cpu(gk, giv, 12, gaad, 20, sp.data(), sc_cpu.data(), stg_n, st_cpu, 16) == Status::Ok);
            ok_gcm_single &= (memcmp(sc_gpu.data(), sc_cpu.data(), stg_n) == 0) && (memcmp(st_gpu, st_cpu, 16) == 0);
            ok_gcm_single &= (gcm_decrypt(gws, gk, giv, 12, gaad, 20, sc_gpu.data(), sd_gpu.data(), stg_n, st_gpu, 16) == Status::Ok);
            ok_gcm_single &= (memcmp(sd_gpu.data(), sp.data(), stg_n) == 0);
        }

        // Batched SM4-GCM GPU vs CPU (513 packets: mixed AAD 0..129, mixed payloads 0..2051, mixed valid/tampered RUP-safe check)
        const size_t NB = 513u;
        std::vector<uint8_t> bkeys(NB * 16u), bivs(NB * 12u), baads, bpts, bcts_gpu, bcts_cpu, bdec_gpu;
        std::vector<size_t> aoff(NB), alen(NB), moff(NB), mlen(NB);
        const size_t ml_pat[] = {0, 1, 15, 16, 17, 63, 64, 257, 1024, 1539};
        const size_t al_pat[] = {0, 1, 16, 20, 65, 129};
        for (size_t i = 0; i < NB; ++i) {
            for (size_t j = 0; j < 16u; ++j) bkeys[i * 16u + j] = (uint8_t)((i * 29u + j * 13u + 5u) & 0xFFu);
            for (size_t j = 0; j < 12u; ++j) bivs[i * 12u + j]  = (uint8_t)((i * 17u + j * 7u + 1u) & 0xFFu);
            alen[i] = al_pat[i % (sizeof(al_pat) / sizeof(al_pat[0]))];
            aoff[i] = baads.size();
            for (size_t j = 0; j < alen[i]; ++j) baads.push_back((uint8_t)((i + j * 11u) & 0xFFu));
            mlen[i] = ml_pat[i % (sizeof(ml_pat) / sizeof(ml_pat[0]))];
            moff[i] = bpts.size();
            for (size_t j = 0; j < mlen[i]; ++j) bpts.push_back((uint8_t)((i * 37u + j * 3u + 9u) & 0xFFu));
        }
        bcts_gpu.assign(bpts.size(), 0u);
        bcts_cpu.assign(bpts.size(), 0u);
        bdec_gpu.assign(bpts.size(), 0xEEu);
        std::vector<uint8_t> btags_gpu(NB * 16u, 0u), btags_cpu(NB * 16u, 0u), bvalid(NB, 0xFFu);
        ok_gcm_batch &= (gcm_encrypt_batch(gws, bkeys.data(), bivs.data(), baads.data(), aoff.data(), alen.data(),
                                           bpts.data(), bcts_gpu.data(), moff.data(), mlen.data(), btags_gpu.data(), 16u, NB) == Status::Ok);
        ok_gcm_batch &= (sm4_gcm_encrypt_batch_cpu(bkeys.data(), bivs.data(), baads.data(), aoff.data(), alen.data(),
                                                   bpts.data(), bcts_cpu.data(), moff.data(), mlen.data(), btags_cpu.data(), 16u, NB) == Status::Ok);
        ok_gcm_batch &= (bcts_gpu == bcts_cpu) && (btags_gpu == btags_cpu);
        // Tamper every 7th packet's tag -> must report valid_out[i]==0 and zero its output span!
        for (size_t i = 0; i < NB; i += 7u) btags_gpu[i * 16u + (i & 15u)] ^= 0x01u;
        ok_gcm_batch &= (gcm_decrypt_batch(gws, bkeys.data(), bivs.data(), baads.data(), aoff.data(), alen.data(),
                                           bcts_gpu.data(), bdec_gpu.data(), moff.data(), mlen.data(),
                                           btags_gpu.data(), 16u, bvalid.data(), NB) == Status::Ok);
        for (size_t i = 0; i < NB; ++i) {
            if (i % 7u == 0u) {
                if (bvalid[i] != 0u) ok_gcm_batch = false;
                for (size_t j = 0; j < mlen[i]; ++j) if (bdec_gpu[moff[i] + j] != 0u) ok_gcm_batch = false;
            } else {
                if (bvalid[i] != 1u) ok_gcm_batch = false;
                if (mlen[i] > 0u && memcmp(bdec_gpu.data() + moff[i], bpts.data() + moff[i], mlen[i]) != 0) ok_gcm_batch = false;
            }
        }

        // Aligned 32B-multiple batch SM4-GCM (64 x 1024B: exercises 256-bit LDG/STG + 2-way delayed-reduction Karatsuba fast path!)
        {
            const size_t NA = 64u, LA = 1024u, AA = 32u;
            std::vector<uint8_t> ak(NA * 16u), aiv(NA * 12u), aaad(NA * AA), apt(NA * LA);
            std::vector<uint8_t> act_g(NA * LA, 0), act_c(NA * LA, 0), adec_g(NA * LA, 0xCCu);
            std::vector<uint8_t> atag_g(NA * 16u, 0), atag_c(NA * 16u, 0), aval(NA, 0xFFu);
            std::vector<size_t> aao(NA), aal(NA, AA), amo(NA), aml(NA, LA);
            for (size_t i = 0; i < NA; ++i) {
                aao[i] = i * AA; amo[i] = i * LA;
                for (size_t j = 0; j < 16u; ++j) ak[i * 16u + j] = (uint8_t)((i * 19u + j * 11u + 3u) & 0xFFu);
                for (size_t j = 0; j < 12u; ++j) aiv[i * 12u + j] = (uint8_t)((i * 7u + j * 23u + 5u) & 0xFFu);
                for (size_t j = 0; j < AA; ++j) aaad[i * AA + j] = (uint8_t)((i * 13u + j * 3u) & 0xFFu);
                for (size_t j = 0; j < LA; ++j) apt[i * LA + j]  = (uint8_t)((i * 41u + j * 17u + 1u) & 0xFFu);
            }
            ok_gcm_batch &= (gcm_encrypt_batch(gws, ak.data(), aiv.data(), aaad.data(), aao.data(), aal.data(),
                                               apt.data(), act_g.data(), amo.data(), aml.data(), atag_g.data(), 16u, NA) == Status::Ok);
            ok_gcm_batch &= (sm4_gcm_encrypt_batch_cpu(ak.data(), aiv.data(), aaad.data(), aao.data(), aal.data(),
                                                       apt.data(), act_c.data(), amo.data(), aml.data(), atag_c.data(), 16u, NA) == Status::Ok);
            ok_gcm_batch &= (act_g == act_c) && (atag_g == atag_c);
            atag_g[0] ^= 0x01u; // tamper packet 0
            ok_gcm_batch &= (gcm_decrypt_batch(gws, ak.data(), aiv.data(), aaad.data(), aao.data(), aal.data(),
                                               act_g.data(), adec_g.data(), amo.data(), aml.data(), atag_g.data(), 16u, aval.data(), NA) == Status::Ok);
            if (aval[0] != 0u) ok_gcm_batch = false;
            for (size_t j = 0; j < LA; ++j) if (adec_g[j] != 0u) ok_gcm_batch = false;
            for (size_t i = 1; i < NA; ++i) {
                if (aval[i] != 1u || memcmp(adec_g.data() + i * LA, apt.data() + i * LA, LA) != 0) ok_gcm_batch = false;
            }
        }
    }

    if (verbose) {
        printf("[SM4 Verify] GM/T 0002 Vector 1 (ECB 1-iter)     : %s\n", ok1   ? "PASS" : "FAIL");
        printf("[SM4 Verify] GM/T 0002 Vector 2 (ECB 1M-iter)    : %s\n", ok1m  ? "PASS" : "FAIL");
        printf("[SM4 Verify] SM4-CTR 0-BC 32KB == CPU (128 blks) : %s\n", ok_c0 ? "PASS" : "FAIL");
        printf("[SM4 Verify] SM4-CTR Bitsliced == CPU (128 blks) : %s\n", ok_cb ? "PASS" : "FAIL");
        printf("[SM4 Verify] SM4-CTR T4-ILP2   == CPU (128 blks) : %s\n", ok_ct ? "PASS" : "FAIL");
        printf("[SM4 Verify] SM4-ECB 0-BC 32KB == CPU (128 blks) : %s\n", ok_e0 ? "PASS" : "FAIL");
        printf("[SM4 Verify] SM4-ECB Bitsliced == CPU (128 blks) : %s\n", ok_eb ? "PASS" : "FAIL");
        printf("[SM4 Verify] CTR128/32==CPU + Wrap/ECB/Streaming : %s\n", ok_ctr_api ? "PASS" : "FAIL");
        printf("[SM4 Verify] SM4-GCM Single (RFC 8998 + 256KiB)  : %s\n", ok_gcm_single ? "PASS" : "FAIL");
        printf("[SM4 Verify] SM4-GCM Batch (513 pkts + RUP-safe) : %s\n", ok_gcm_batch ? "PASS" : "FAIL");
    }
    return ok1 && ok1m && ok_c0 && ok_cb && ok_ct && ok_e0 && ok_eb && ok_ctr_api && ok_gcm_single && ok_gcm_batch;
}

void run_sm4_benchmark(int runs) {
    GpuHwInfo hw = query_gpu_hw_info();
    const int sms = hw.num_sms;
    const uint8_t key[16] = {0x01,0x23,0x45,0x67,0x89,0xab,0xcd,0xef,0xfe,0xdc,0xba,0x98,0x76,0x54,0x32,0x10};
    uint32_t rk[32];
    sm4_set_key_cpu(key, rk, false);
    upload_sm4_tables(rk);

    // True pseudo-random plaintext >= max(108 MiB, 3x L2) -> ZERO L2 cache cheating on any GPU (36..188 SMs)!
    size_t wave_bytes = (size_t)sms * 4 * 2048 * 16; // 1 full wave of 4 BS32 blocks/SM
    int bs_waves = (sms == 36) ? 24 : std::max(8, (int)((std::max((size_t)108 << 20, hw.l2_bytes * 3) + wave_bytes - 1) / wave_bytes));
#if defined(__MACACC__)
    // Ensure n_tiles_total = sms * 8 * bs_waves is an exact multiple of 16 logical sub-warps/AP (even bs_waves -> 100% load balance!)
    if (bs_waves & 1) ++bs_waves;
#endif
    const int n_blk = sms * 4 * bs_waves * 2048;
    const size_t bytes = (size_t)n_blk * 16;
    const size_t mib = bytes >> 20;
    uint4 *d_in, *d_out;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_in, bytes));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_out, bytes));
    k_fill_random_u4<<<n_blk / 256, 256>>>(d_in, n_blk);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());

    auto verify_bench_out = [&](const char* label, bool is_ctr, size_t& ok_cnt_out) -> bool {
        const int chk[] = {0, 1, 31, 63, n_blk / 2, n_blk - 1};
        bool all_match = true;
        ok_cnt_out = 0;
        for (int b : chk) {
            uint8_t pt_b[16], got_b[16], exp_b[16];
            GUOMI_CUDA_CHECK(cudaMemcpy(pt_b,  reinterpret_cast<uint8_t*>(d_in)  + (size_t)b * 16, 16, cudaMemcpyDeviceToHost));
            GUOMI_CUDA_CHECK(cudaMemcpy(got_b, reinterpret_cast<uint8_t*>(d_out) + (size_t)b * 16, 16, cudaMemcpyDeviceToHost));
            if (is_ctr) {
                uint8_t iv[16] = {0x01,0x23,0x45,0x67,0x89,0xab,0xcd,0xef,0xfe,0xdc,0xba,0x98,0x76,0x54,0x32,0x10};
                uint32_t c3 = 0x76543210u + (uint32_t)b;
                iv[12] = (uint8_t)(c3 >> 24); iv[13] = (uint8_t)(c3 >> 16);
                iv[14] = (uint8_t)(c3 >> 8);  iv[15] = (uint8_t)(c3);
                uint8_t ks[16];
                sm4_ecb_block_cpu(iv, ks, rk);
                for (int j = 0; j < 16; ++j) exp_b[j] = pt_b[j] ^ ks[j];
            } else {
                sm4_ecb_block_cpu(pt_b, exp_b, rk);
            }
            if (memcmp(got_b, exp_b, 16) != 0) {
                fprintf(stderr, "FATAL: %s post-bench CPU verification FAILED at blk=%d!\n", label, b);
                all_match = false;
            } else {
                ++ok_cnt_out;
            }
        }
        return all_match;
    };

    int grid_0bc = sms * 3 * 16; // 16 exact full waves at 3 blocks/SM -> >99.4% SM active!
    int grid_t4  = sms * 6 * 32;
    int grid_bs  = n_blk / (64 * 32); // exact full waves at 4 blocks/SM!
    char lbl[64];

    auto verify_and_report_sm4 = [&](const BenchResult& r, const char* op_name, const char* kpath, bool is_ctr) {
        size_t ok_cnt = 0;
        bool ok = verify_bench_out(r.name.c_str(), is_ctr, ok_cnt);
        printf("%-34s | %7.3f ms (med=%6.3f p95=%6.3f) | %8.2f Gbps (%6.2f GB/s) | CV=%.3f%%\n",
               r.name.c_str(), r.mean_ms, r.median_ms, r.p95_ms,
               r.throughput_gbps, r.throughput_gbps / 8.0, r.cv_pct);
        BenchLogRecord rec{};
        rec.tier = "T1"; rec.family = "SM4"; rec.operation = op_name; rec.kernel_path = kpath;
        rec.verify_method = "cpu_ref_sampled";
        rec.batch_size = (size_t)n_blk; rec.n_unique = (size_t)n_blk; rec.n_checked = ok_cnt; rec.n_attempted = 6; rec.checked_runs = 1;
        rec.payload_bytes = bytes; rec.verified = ok; rec.res = r;
        (void)append_bench_jsonl(rec);
        if (!ok) exit(1);
    };

    snprintf(lbl, sizeof(lbl), "SM4-CTR 0-BC 32KB (%zu MiB)", mib);
#if defined(__MACACC__)
    int grid_0bc_ctr = sms * 3 * 4;
    auto r_ctr_0bc = run_cuda_benchmark(lbl, n_blk, (double)bytes, [&]() {
        k_sm4_ctr_0bc<<<grid_0bc_ctr, 512>>>(d_in, d_out, 0x01234567u, 0x89abcdefu, 0xfedcba98u, 0x76543210u, (uint64_t)n_blk);
    }, 30, runs);
#else
    auto r_ctr_0bc = run_cuda_benchmark(lbl, n_blk, (double)bytes, [&]() {
        k_sm4_ctr_0bc<<<grid_0bc, 256>>>(d_in, d_out, 0x01234567u, 0x89abcdefu, 0xfedcba98u, 0x76543210u, (uint64_t)n_blk);
    }, 30, runs);
#endif
    verify_and_report_sm4(r_ctr_0bc, "SM4-CTR (0-BC 32KB)", "0-BC-32KB", true);

    snprintf(lbl, sizeof(lbl), "SM4-ECB 0-BC 32KB rand (%zu MiB)", mib);
    int grid_0bc_ecb = sms * 3 * 4; // 4 full waves x 512 threads (48 warps/SM = 100% occ, 256-bit LDG/STG!)
    auto r_ecb_0bc = run_cuda_benchmark(lbl, n_blk, (double)bytes, [&]() {
        k_sm4_ecb_0bc<<<grid_0bc_ecb, 512>>>(d_in, d_out, n_blk);
    }, 30, runs);
    verify_and_report_sm4(r_ecb_0bc, "SM4-ECB (0-BC 32KB)", "0-BC-32KB", false);

    snprintf(lbl, sizeof(lbl), "SM4-CTR Bitsliced-32 (%zu MiB)", mib);
    auto r_bs = run_cuda_benchmark(lbl, n_blk, (double)bytes, [&]() {
        k_sm4_ctr_bitsliced<<<grid_bs, 64>>>(d_in, d_out,
                                             0x01234567u, 0x89abcdefu, 0xfedcba98u, 0x76543210u, n_blk);
    }, 30, runs);
    verify_and_report_sm4(r_bs, "SM4-CTR (Bitsliced-32)", "BS32", true);

    snprintf(lbl, sizeof(lbl), "SM4-ECB Bitsliced-32 rand (%zuMiB)", mib);
    auto r_ecb_bs = run_cuda_benchmark(lbl, n_blk, (double)bytes, [&]() {
        k_sm4_ecb_bitsliced<<<grid_bs, 64>>>(d_in, d_out, n_blk);
    }, 10, runs);
    verify_and_report_sm4(r_ecb_bs, "SM4-ECB (Bitsliced-32)", "BS32", false);

    snprintf(lbl, sizeof(lbl), "SM4-CTR T4-ILP2 (%zu MiB)", mib);
    auto r_ctr = run_cuda_benchmark(lbl, n_blk, (double)bytes, [&]() {
        k_sm4_ctr_t4_ilp2<<<grid_t4, 256>>>(d_in, d_out, 0x01234567u, 0x89abcdefu, 0xfedcba98u, 0x76543210u, (uint64_t)n_blk);
    }, 10, runs);
    verify_and_report_sm4(r_ctr, "SM4-CTR (T4-ILP2)", "T4-ILP2", true);

    snprintf(lbl, sizeof(lbl), "SM4-ECB T4-ILP2 rand (%zu MiB)", mib);
    auto r_ecb = run_cuda_benchmark(lbl, n_blk, (double)bytes, [&]() {
        k_sm4_ecb_t4_ilp2<<<grid_t4, 256>>>(d_in, d_out, n_blk);
    }, 10, runs);
    verify_and_report_sm4(r_ecb, "SM4-ECB (T4-ILP2)", "T4-ILP2", false);

    printf("[SM4 Batch Check] All 6 CTR/ECB Tier-1 kernels post-bench GPU outputs == CPU (6/6 each): PASS\n");

    // Test 7 (Tier-2): SM4-GCM Single-Stream AEAD (exact production BS32 + 64 KiB M_H64 + 32 KiB cp.async DMA, 108 MiB)
    {
        const uint8_t iv12[12] = {0x00,0x00,0x12,0x34,0x56,0x78,0x00,0x00,0x00,0x00,0xab,0xcd};
        const uint8_t gaad[20] = {
            0xfe,0xed,0xfa,0xce,0xde,0xad,0xbe,0xef,0xfe,0xed,0xfa,0xce,0xde,0xad,0xbe,0xef,0xab,0xad,0xda,0xd2
        };
#if defined(__MACACC__)
        const unsigned grid_gcm = (unsigned)std::min<uint64_t>(
            std::max<uint64_t>(1ULL, ((uint64_t)n_blk / 1024ULL + 15ULL) / 16ULL), (uint64_t)sms);
        const size_t n_warps = (size_t)grid_gcm * 16u;
#else
        const unsigned grid_gcm = (unsigned)sms;
        const size_t n_warps = (size_t)grid_gcm * 8u;
#endif
        uint8_t* d_slab = nullptr;
        void*    d_part = nullptr;
        GUOMI_CUDA_CHECK(cudaMalloc(&d_slab, detail::gcm_slab_bytes()));
        GUOMI_CUDA_CHECK(cudaMalloc(&d_part, n_warps * 16u));
        if (!detail::gcm_prepare_slab_dev(key, d_slab)) {
            fprintf(stderr, "FATAL: SM4-GCM slab preparation failed!\n");
            exit(1);
        }
        const uint32_t gc0 = 0x00001234u, gc1 = 0x56780000u, gc2 = 0x0000abcdu;
        const bool enable_stagger = ((uint64_t)n_blk >= 131072ULL);

        snprintf(lbl, sizeof(lbl), "SM4-GCM Single AEAD (%zu MiB)", mib);
        auto r_gcm = run_cuda_benchmark(lbl, n_blk, (double)bytes, [&]() {
            detail::gcm_launch_bs32_fused_dev(false, d_in, d_out, d_part,
                                              gc0, gc1, gc2, 2u, (uint64_t)n_blk, d_slab,
                                              grid_gcm, enable_stagger);
        }, 30, runs);
        printf("%-34s | %7.3f ms (med=%6.3f p95=%6.3f) | %8.2f Gbps (%6.2f GB/s) | CV=%.3f%%\n",
               r_gcm.name.c_str(), r_gcm.mean_ms, r_gcm.median_ms, r_gcm.p95_ms,
               r_gcm.throughput_gbps, r_gcm.throughput_gbps / 8.0, r_gcm.cv_pct);

        std::vector<uint8_t> h_part(n_warps * 16u);
        GUOMI_CUDA_CHECK(cudaMemcpy(h_part.data(), d_part, h_part.size(), cudaMemcpyDeviceToHost));
        uint8_t gpu_tag[16] = {0};
        detail::gcm_finalize_tag_host(key, iv12, gaad, sizeof(gaad), h_part.data(), n_warps, (uint64_t)n_blk, gpu_tag);

        std::vector<uint8_t> h_pt(bytes), h_ct(bytes), h_dec(bytes);
        GUOMI_CUDA_CHECK(cudaMemcpy(h_pt.data(), d_in,  bytes, cudaMemcpyDeviceToHost));
        GUOMI_CUDA_CHECK(cudaMemcpy(h_ct.data(), d_out, bytes, cudaMemcpyDeviceToHost));
        Status dst = sm4_gcm_decrypt_cpu(key, iv12, 12u, gaad, sizeof(gaad),
                                         h_ct.data(), h_dec.data(), bytes, gpu_tag, 16u);
        bool ok_full = (dst == Status::Ok) && (memcmp(h_dec.data(), h_pt.data(), bytes) == 0);
        uint8_t bad_tag[16];
        memcpy(bad_tag, gpu_tag, 16u);
        bad_tag[0] ^= 0x01u;
        bool ok_tamper = (sm4_gcm_decrypt_cpu(key, iv12, 12u, gaad, sizeof(gaad),
                                              h_ct.data(), h_dec.data(), bytes, bad_tag, 16u) == Status::VerifyFailed);
        bool ok_gcm = ok_full && ok_tamper;

        BenchLogRecord rec{};
        rec.tier = "T2"; rec.family = "SM4"; rec.operation = "SM4-GCM Single-Stream (AEAD)";
#if defined(__MACACC__)
        rec.kernel_path = "T0BC-OptD-52KB";
#else
        rec.kernel_path = "BS32+sM64-cpasync";
#endif
        rec.verify_method = "cpu_ref_full+tamper";
        rec.batch_size = (size_t)n_blk; rec.n_unique = (size_t)n_blk;
        rec.n_checked = ok_full ? (size_t)n_blk : 0u; rec.n_attempted = (size_t)n_blk; rec.checked_runs = 1;
        rec.payload_bytes = bytes; rec.tamper_checked = ok_tamper; rec.verified = ok_gcm; rec.res = r_gcm;
        (void)append_bench_jsonl(rec);

        cudaFree(d_slab); cudaFree(d_part);
        if (!ok_gcm) {
            fprintf(stderr, "FATAL: SM4-GCM Single-Stream full CPU verification FAILED (full=%d, tamper=%d)!\n",
                    ok_full ? 1 : 0, ok_tamper ? 1 : 0);
            exit(1);
        }
    }

    // Test 8 (Tier-2): SM4-GCM Batch Multi-Key AEAD (distinct 16B keys, 12B IVs, 16B AADs, 1024B payloads >= 64 MiB)
    {
#if defined(__MACACC__)
        const size_t n_gb = (size_t)sms * 192u * 4u; // 79,872 pkts (78 MiB, exact 4 full waves on xcore1002!)
#else
        const size_t n_gb = 65536u;
#endif
        const size_t len_gb = 1024u, aad_gb = 16u;
        const size_t bytes_gb = n_gb * len_gb;
        uint8_t *d_bk = nullptr, *d_biv = nullptr, *d_baad = nullptr, *d_bpt = nullptr, *d_bct = nullptr, *d_btag = nullptr;
        size_t *d_bao = nullptr, *d_bal = nullptr, *d_bmo = nullptr, *d_bml = nullptr;
        GUOMI_CUDA_CHECK(cudaMalloc(&d_bk,   n_gb * 16u));
        GUOMI_CUDA_CHECK(cudaMalloc(&d_biv,  n_gb * 12u));
        GUOMI_CUDA_CHECK(cudaMalloc(&d_baad, n_gb * aad_gb));
        GUOMI_CUDA_CHECK(cudaMalloc(&d_bpt,  bytes_gb));
        GUOMI_CUDA_CHECK(cudaMalloc(&d_bct,  bytes_gb));
        GUOMI_CUDA_CHECK(cudaMalloc(&d_btag, n_gb * 16u));
        GUOMI_CUDA_CHECK(cudaMalloc(&d_bao,  n_gb * sizeof(size_t)));
        GUOMI_CUDA_CHECK(cudaMalloc(&d_bal,  n_gb * sizeof(size_t)));
        GUOMI_CUDA_CHECK(cudaMalloc(&d_bmo,  n_gb * sizeof(size_t)));
        GUOMI_CUDA_CHECK(cudaMalloc(&d_bml,  n_gb * sizeof(size_t)));

        k_fill_random_u4<<<(int)((n_gb + 255u) / 256u), 256>>>(reinterpret_cast<uint4*>(d_bk), (int)n_gb);
        k_fill_random_u4<<<(int)(((n_gb * 12u / 16u) + 255u) / 256u), 256>>>(reinterpret_cast<uint4*>(d_biv), (int)(n_gb * 12u / 16u));
        k_fill_random_u4<<<(int)((n_gb + 255u) / 256u), 256>>>(reinterpret_cast<uint4*>(d_baad), (int)n_gb);
        k_fill_random_u4<<<(int)(((bytes_gb / 16u) + 255u) / 256u), 256>>>(reinterpret_cast<uint4*>(d_bpt), (int)(bytes_gb / 16u));

        std::vector<size_t> h_ao(n_gb), h_al(n_gb, aad_gb), h_mo(n_gb), h_ml(n_gb, len_gb);
        for (size_t i = 0; i < n_gb; ++i) { h_ao[i] = i * aad_gb; h_mo[i] = i * len_gb; }
        GUOMI_CUDA_CHECK(cudaMemcpy(d_bao, h_ao.data(), n_gb * sizeof(size_t), cudaMemcpyHostToDevice));
        GUOMI_CUDA_CHECK(cudaMemcpy(d_bal, h_al.data(), n_gb * sizeof(size_t), cudaMemcpyHostToDevice));
        GUOMI_CUDA_CHECK(cudaMemcpy(d_bmo, h_mo.data(), n_gb * sizeof(size_t), cudaMemcpyHostToDevice));
        GUOMI_CUDA_CHECK(cudaMemcpy(d_bml, h_ml.data(), n_gb * sizeof(size_t), cudaMemcpyHostToDevice));
        GUOMI_CUDA_CHECK(cudaDeviceSynchronize());

        snprintf(lbl, sizeof(lbl), "SM4-GCM Batch Multi-Key (%zu MiB)", bytes_gb >> 20);
        auto r_gb = run_cuda_benchmark(lbl, n_gb, (double)bytes_gb, [&]() {
#if defined(__MACACC__)
            detail::gcm_launch_encrypt_batch_uniform_dev(d_bk, d_biv, d_baad, aad_gb,
                                                         d_bpt, d_bct, len_gb, d_btag, n_gb, sms);
#else
            detail::gcm_launch_encrypt_batch_dev(d_bk, d_biv, d_baad, d_bao, d_bal,
                                                 d_bpt, d_bct, d_bmo, d_bml, d_btag, 16u, n_gb, sms);
#endif
        }, 10, runs);
        printf("%-34s | %7.3f ms (med=%6.3f p95=%6.3f) | %8.2f Gbps (%6.2f GB/s) | CV=%.3f%%\n",
               r_gb.name.c_str(), r_gb.mean_ms, r_gb.median_ms, r_gb.p95_ms,
               r_gb.throughput_gbps, r_gb.throughput_gbps / 8.0, r_gb.cv_pct);

        // Full 100% CPU reference verification across all n_gb packets (ciphertext + tag) + tamper rejection
        std::vector<uint8_t> h_bk(n_gb * 16u), h_biv(n_gb * 12u), h_baad(n_gb * aad_gb);
        std::vector<uint8_t> h_bpt(bytes_gb), h_bct(bytes_gb), h_btag(n_gb * 16u);
        GUOMI_CUDA_CHECK(cudaMemcpy(h_bk.data(),   d_bk,   h_bk.size(),   cudaMemcpyDeviceToHost));
        GUOMI_CUDA_CHECK(cudaMemcpy(h_biv.data(),  d_biv,  h_biv.size(),  cudaMemcpyDeviceToHost));
        GUOMI_CUDA_CHECK(cudaMemcpy(h_baad.data(), d_baad, h_baad.size(), cudaMemcpyDeviceToHost));
        GUOMI_CUDA_CHECK(cudaMemcpy(h_bpt.data(),  d_bpt,  h_bpt.size(),  cudaMemcpyDeviceToHost));
        GUOMI_CUDA_CHECK(cudaMemcpy(h_bct.data(),  d_bct,  h_bct.size(),  cudaMemcpyDeviceToHost));
        GUOMI_CUDA_CHECK(cudaMemcpy(h_btag.data(), d_btag, h_btag.size(), cudaMemcpyDeviceToHost));

        const unsigned n_threads = std::min<unsigned>(8u, std::max<unsigned>(1u, std::thread::hardware_concurrency()));
        std::atomic<size_t> ok_cnt{0};
        std::atomic<size_t> first_fail{n_gb};
        std::vector<std::thread> workers;
        workers.reserve(n_threads);
        for (unsigned tid = 0; tid < n_threads; ++tid) {
            const size_t beg = (n_gb * tid) / n_threads;
            const size_t end = (n_gb * (tid + 1u)) / n_threads;
            workers.emplace_back([&, beg, end]() {
                std::vector<uint8_t> ct_c(len_gb);
                uint8_t tag_c[16];
                size_t local_ok = 0;
                for (size_t idx = beg; idx < end; ++idx) {
                    Status est = sm4_gcm_encrypt_cpu(h_bk.data() + idx * 16u,
                                                     h_biv.data() + idx * 12u, 12u,
                                                     h_baad.data() + idx * aad_gb, aad_gb,
                                                     h_bpt.data() + idx * len_gb, ct_c.data(), len_gb,
                                                     tag_c, 16u);
                    if (est == Status::Ok &&
                        memcmp(h_bct.data() + idx * len_gb, ct_c.data(), len_gb) == 0 &&
                        memcmp(h_btag.data() + idx * 16u, tag_c, 16u) == 0) {
                        ++local_ok;
                    } else {
                        size_t expected = n_gb;
                        first_fail.compare_exchange_strong(expected, idx);
                    }
                }
                ok_cnt.fetch_add(local_ok, std::memory_order_relaxed);
            });
        }
        for (auto& th : workers) th.join();

        const size_t checked = ok_cnt.load(std::memory_order_relaxed);
        bool ok_distinct = (n_gb < 2u) || (memcmp(h_btag.data(), h_btag.data() + 16u, 16u) != 0);
        std::vector<uint8_t> dec_c(len_gb);
        bool ok_tamper = true;
        for (size_t idx : {size_t(0), n_gb - 1u}) {
            uint8_t bad_t[16];
            memcpy(bad_t, h_btag.data() + idx * 16u, 16u);
            bad_t[0] ^= 0x01u;
            if (sm4_gcm_decrypt_cpu(h_bk.data() + idx * 16u,
                                    h_biv.data() + idx * 12u, 12u,
                                    h_baad.data() + idx * aad_gb, aad_gb,
                                    h_bct.data() + idx * len_gb, dec_c.data(), len_gb,
                                    bad_t, 16u) != Status::VerifyFailed) {
                ok_tamper = false;
            }
        }
        bool ok_gb = (checked == n_gb) && ok_distinct && ok_tamper;
        if (checked != n_gb) {
            fprintf(stderr, "FATAL: SM4-GCM Batch full CPU verification FAILED (%zu/%zu ok, first fail pkt=%zu)!\n",
                    checked, n_gb, first_fail.load());
        }
        if (!ok_distinct) {
            fprintf(stderr, "FATAL: SM4-GCM Batch tags not distinct!\n");
        }

        BenchLogRecord rec{};
        rec.tier = "T2"; rec.family = "SM4"; rec.operation = "SM4-GCM Batch (1024B)";
#if defined(__MACACC__)
        rec.kernel_path = "Shoup4-0BC-64KB";
#else
        rec.kernel_path = "Kar3b-ILP2-256b";
#endif
        rec.verify_method = "cpu_ref_full+tamper";
        rec.batch_size = n_gb; rec.n_unique = n_gb;
        rec.n_checked = checked; rec.n_attempted = n_gb; rec.checked_runs = 1;
        rec.payload_bytes = bytes_gb; rec.tamper_checked = ok_tamper; rec.verified = ok_gb; rec.res = r_gb;
        (void)append_bench_jsonl(rec);

        cudaFree(d_bk); cudaFree(d_biv); cudaFree(d_baad); cudaFree(d_bpt); cudaFree(d_bct); cudaFree(d_btag);
        cudaFree(d_bao); cudaFree(d_bal); cudaFree(d_bmo); cudaFree(d_bml);
        if (!ok_gb) exit(1);
        printf("[SM4 GCM Check] Single-Stream (full %zu MiB + tamper) & Batch (full %zu/%zu + tamper) == CPU: PASS\n",
               mib, checked, n_gb);
    }

    cudaFree(d_in); cudaFree(d_out);
}

} // namespace sm4
} // namespace guomi
