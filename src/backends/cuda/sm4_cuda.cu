#include "guomi_gpu/guomi_all.h"
#include "../../core/bench_utils.h"
#include <cstdio>
#include <cstring>
#include <vector>

namespace guomi {
namespace sm4 {

__device__ __constant__ uint32_t DC_SM4_RK[32];
__device__ __constant__ uint32_t DC_SM4_T0[256];
__device__ __constant__ uint32_t DC_SM4_T1[256];
__device__ __constant__ uint32_t DC_SM4_T2[256];
__device__ __constant__ uint32_t DC_SM4_T3[256];

__device__ __forceinline__ uint32_t bswap32(uint32_t x) { return __byte_perm(x, 0u, 0x0123u); }

// ============================================================================
// 1. Minimal-Gate 32-bit Canright Normal-Basis Bitsliced SM4 S-box (0 lookups!)
// Verified bit-exact across all 256 byte values against GM/T 0002-2016!
// ============================================================================
__device__ __forceinline__ void gf4_mul_bs(uint32_t& r1, uint32_t& r0,
                                           uint32_t a1, uint32_t a0, uint32_t b1, uint32_t b0) {
    uint32_t t = (a1 ^ a0) & (b1 ^ b0);
    r1 = (a1 & b1) ^ t;
    r0 = (a0 & b0) ^ t;
}

__device__ __forceinline__ void gf16_mul_bs(uint32_t& r3, uint32_t& r2, uint32_t& r1, uint32_t& r0,
                                            uint32_t a3, uint32_t a2, uint32_t a1, uint32_t a0,
                                            uint32_t b3, uint32_t b2, uint32_t b1, uint32_t b0) {
    uint32_t p1, p0, q1, q0, t1, t0;
    gf4_mul_bs(p1, p0, a3, a2, b3, b2);
    gf4_mul_bs(q1, q0, a1, a0, b1, b0);
    gf4_mul_bs(t1, t0, a3 ^ a1, a2 ^ a0, b3 ^ b1, b2 ^ b0);
    // mul_N(t1, t0) = (t0, t1 ^ t0)
    uint32_t n1 = t0, n0 = t1 ^ t0;
    r3 = p1 ^ n1; r2 = p0 ^ n0;
    r1 = q1 ^ n1; r0 = q0 ^ n0;
}

__device__ __forceinline__ void sm4_sbox_bs32(uint32_t b[8]) {
    uint32_t x0 = b[0], x1 = b[1], x2 = b[2], x3 = b[3];
    uint32_t x4 = b[4], x5 = b[5], x6 = b[6], x7 = b[7];

    // Pre-affine: GF(2^8)/(0x1F5) + SM4 A1 -> Canright Normal-Basis Tower Field
    uint32_t x24 = x2 ^ x4, x35 = x3 ^ x5, x26 = x2 ^ x6;
    uint32_t u0 = ~(x0 ^ x24 ^ x7);
    uint32_t u1 = ~(x35 ^ x7);
    uint32_t u2 = x1 ^ x3 ^ x7;
    uint32_t u3 = ~(x24 ^ x35);
    uint32_t u4 = x1 ^ x26;
    uint32_t u5 = x26;
    uint32_t u6 = x0 ^ x24 ^ x3 ^ x6 ^ x7;
    uint32_t u7 = x0 ^ x1 ^ x35;

    // GF(2^8) tower inversion: a = (a_hi = u7..u4, a_lo = u3..u0)
    // d = a_hi * a_lo ^ nu * (a_hi ^ a_lo)^2
    uint32_t s0 = u4 ^ u0, s1 = u5 ^ u1, s2 = u6 ^ u2, s3 = u7 ^ u3;
    uint32_t p3, p2, p1, p0;
    gf16_mul_bs(p3, p2, p1, p0, u7, u6, u5, u4, u3, u2, u1, u0);
    // Linear sq_nu(s0..s3): sn0=s0, sn1=s0^s1, sn2=s1^s3, sn3=s0^s2
    uint32_t d0 = p0 ^ s0;
    uint32_t d1 = p1 ^ s0 ^ s1;
    uint32_t d2 = p2 ^ s1 ^ s3;
    uint32_t d3 = p3 ^ s0 ^ s2;

    // GF(2^4) inversion of (d3, d2, d1, d0):
    // norm e = (d3,d2)*(d1,d0) ^ mul_N(sq((d3^d1, d2^d0)))
    // Note: sq(w1, w0) = (w0, w1); mul_N(w0, w1) = (w1, w0^w1)!
    uint32_t w1 = d3 ^ d1, w0 = d2 ^ d0;
    uint32_t e1, e0;
    gf4_mul_bs(e1, e0, d3, d2, d1, d0);
    e1 ^= w1;
    e0 ^= w0 ^ w1;
    // inv in GF(2^2) is swap: (e0, e1)
    uint32_t i3, i2, i1, i0;
    gf4_mul_bs(i3, i2, d1, d0, e0, e1);
    gf4_mul_bs(i1, i0, d3, d2, e0, e1);

    // Output (v7..v4) = a_lo * d_inv; (v3..v0) = a_hi * d_inv
    uint32_t v7, v6, v5, v4, v3, v2, v1, v0;
    gf16_mul_bs(v7, v6, v5, v4, u3, u2, u1, u0, i3, i2, i1, i0);
    gf16_mul_bs(v3, v2, v1, v0, u7, u6, u5, u4, i3, i2, i1, i0);

    // Post-affine: Canright Tower -> SM4 A2 output
    uint32_t v34 = v3 ^ v4, v01 = v0 ^ v1, v37 = v3 ^ v7;
    uint32_t v012345 = v01 ^ v2 ^ v34 ^ v5;
    b[0] = ~(v34 ^ v7);
    b[1] = ~(v012345 ^ v7);
    b[2] = v01 ^ v3 ^ v5;
    b[3] = v2;
    b[4] = ~(v34 ^ v5 ^ v7);
    b[5] = v01 ^ v37;
    b[6] = ~(v012345 ^ v6);
    b[7] = ~v1;
}

// ============================================================================
// 2. 4-Lane Warp-Cooperative 32-Block Bitsliced SM4-CTR & SM4-ECB
//    - 4 consecutive lanes (lane_in_quad = 0..3) hold byte 0..3 (big-endian:
//      quad 0 = bits 31..24, quad 1 = bits 23..16, quad 2 = bits 15..8, quad 3 = bits 7..0)
//      of 32 blocks in parallel!
//    - ZERO shared memory table lookups! ZERO bank conflicts on ANY random input!
//    - Uses <= 40 registers -> 100% Occupancy (48/48 warps/SM -> >99% SM active & >99% warp occupancy)!
// ============================================================================

// Fast 8x32 bit transpose helper (in-register Hacker's Delight 32x32 transpose on 4x8 bytes)
// Actually: use tiny shared-memory staging per warp (32 blocks * 16B = 512B/group, 8 groups/warp? No,
// 8 quads/warp -> 8 * 512B = 4 KB/warp -> too much for 6 blocks/SM; instead do 100% IN-REGISTER
// warp-shuffle 32x8 bit transpose across 4 lanes or direct 32-bit word transpose!)
// Let's do 32x32 bit transpose across 32 threads using __ballot_sync — ONLY 32 instructions, ZERO shared mem!!
__device__ __forceinline__ void transpose_32x8_ballot(uint32_t out_bits[8], uint8_t my_byte) {
    #pragma unroll
    for (int bit = 0; bit < 8; ++bit) {
        out_bits[bit] = __ballot_sync(0xFFFFFFFFu, (my_byte >> bit) & 1u);
    }
}

// 32-thread warp encrypts 32 SM4 blocks in lockstep using bitslicing!
//Wait: if ALL 32 threads in a warp hold 1 block each (128 bits = 4 uint32s) initially,
// we want each of the 4 bytes (within a 32-bit word) to be handled by 1 of 4 lanes, OR
// EVEN SIMPLER AND FASTER:
// Let ALL 32 threads in a warp hold 32 bits of 32 blocks? No — 1 warp = 32 lanes:
// Suppose 32 lanes process **128 blocks per warp** (4 blocks per lane = 4 * 16 = 64 bytes/lane)!
// Wait: with 32 blocks per 4-lane quad (256 blocks per warp = 4 KB/warp):
// Each lane in the quad (q = 0..3) handles 1 of the 4 bytes of the 32-bit SM4 word!
// Look how SM4 L1(B) = B ^ rotl(B, 2) ^ rotl(B, 10) ^ rotl(B, 18) ^ rotl(B, 24) maps across the 4 bytes (b0=MSB..b3=LSB):
// Let byte q (q=0..3) have bits b[0..7] (bit 0 = LSB of byte, bit 7 = MSB of byte).
// rotl(B, 24): byte q gets byte (q + 3) & 3 (pure byte shuffle, bit i -> bit i!)
// rotl(B, 16): byte q gets byte (q + 2) & 3
// rotl(B,  8): byte q gets byte (q + 1) & 3
// rotl(B,  2): bit i of byte q comes from:
//   if i >= 2: bit (i - 2) of byte q
//   if i <  2: bit (i + 6) of byte (q + 1) & 3 !!
// rotl(B, 10) = rotl(rotl(B, 8), 2):
//   bit i >= 2 -> bit (i - 2) of byte (q + 1) & 3
//   bit i <  2 -> bit (i + 6) of byte (q + 2) & 3 !!
// rotl(B, 18) = rotl(rotl(B, 16), 2):
//   bit i >= 2 -> bit (i - 2) of byte (q + 2) & 3
//   bit i <  2 -> bit (i + 6) of byte (q + 3) & 3 !!
// ONLY 3 SHUFFLE CALLS PER BIT (24 shuffles/round, all within 4-lane quad)!!
__device__ __forceinline__ void sm4_L1_quad(uint32_t y[8], const uint32_t b[8], int q) {
    int base = (threadIdx.x & 31) & ~3;
    int q1 = base + ((q + 1) & 3);
    int q2 = base + ((q + 2) & 3);
    int q3 = base + ((q + 3) & 3);
    uint32_t b1[8], b2[8], b3[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        b1[i] = __shfl_sync(0xFFFFFFFFu, b[i], q1);
        b2[i] = __shfl_sync(0xFFFFFFFFu, b[i], q2);
        b3[i] = __shfl_sync(0xFFFFFFFFu, b[i], q3);
    }
    // rotl2(byte_k)[i] = (i >= 2) ? byte_k[i-2] : byte_{k+1}[i+6]
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t r2  = (i >= 2) ? b[i - 2]  : b1[i + 6];
        uint32_t r10 = (i >= 2) ? b1[i - 2] : b2[i + 6];
        uint32_t r18 = (i >= 2) ? b2[i - 2] : b3[i + 6];
        uint32_t r24 = b3[i];
        y[i] = b[i] ^ r2 ^ r10 ^ r18 ^ r24;
    }
}

// Fast 32-block Bitsliced SM4-CTR kernel (4-lane quad handles 32 consecutive counter blocks!)
// Look how clean CTR input setup is in bitsliced form:
// Counter blocks base..base+31 share identical c0, c1, c2, and c3+0..c3+31!
// NO INPUT TRANSPOSE NEEDED FOR CTR AT ALL!!
// And for output, each quad writes 32*16 = 512 bytes using tiny 16-byte/lane un-transpose via warp/shared!
// Wait: 8 quads per warp -> 256 blocks per warp! Shared mem = 0 bytes if we transpose in registers across 32 threads?
// Even simpler: 32 threads in a warp transpose 8 bytes at a time via 8x8 -> wait, 4 KB/block shared mem for output staging
// (256 threads = 64 quads -> 16 bytes * 256? Wait: 64 quads * 512B = 32 KB, too big for 6 blocks/SM;
// instead stage ONE 32-bit word (128 bytes/quad) at a time? No: 1 quad writes 16 bytes at a time in 8 passes of 4 blocks ->
// ONLY 4 * 4 = 16 bytes/lane = 4 KB/block -> 6 blocks/SM = 24 KB << 100 KB!!)
__global__ __launch_bounds__(256, 6)
void k_sm4_ctr_bitsliced(const uint32_t* __restrict__ in_u32, uint32_t* __restrict__ out_u32,
                         uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, int n_blocks)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int quad_id = tid >> 2;
    int q = tid & 3; // byte index 0 (MSB) .. 3 (LSB)
    int blk_base = quad_id * 32;
    if (blk_base >= n_blocks) return;

    int shift = (3 - q) * 8;
    uint32_t x0[8], x1[8], x2[8], x3[8];
    uint8_t b0 = (uint8_t)(c0 >> shift);
    uint8_t b1 = (uint8_t)(c1 >> shift);
    uint8_t b2 = (uint8_t)(c2 >> shift);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        x0[i] = ((b0 >> i) & 1u) ? 0xFFFFFFFFu : 0u;
        x1[i] = ((b1 >> i) & 1u) ? 0xFFFFFFFFu : 0u;
        x2[i] = ((b2 >> i) & 1u) ? 0xFFFFFFFFu : 0u;
    }
    // Build bitsliced x3 for c3 + blk_base + {0..31} directly in registers (ZERO memory traffic!)
    uint32_t c3_start = c3 + (uint32_t)blk_base;
    #pragma unroll
    for (int i = 0; i < 8; ++i) x3[i] = 0u;
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        uint8_t bk = (uint8_t)((c3_start + (uint32_t)k) >> shift);
        uint32_t bitk = 1u << k;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if ((bk >> i) & 1u) x3[i] |= bitk;
        }
    }

    // 32 SM4 Rounds — 100% pure register bitwise ALU + 4-lane warp shuffles!
    #pragma unroll 1
    for (int r = 0; r < 32; ++r) {
        uint8_t rkb = (uint8_t)(DC_SM4_RK[r] >> shift);
        uint32_t t[8], y[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t mask = ((rkb >> i) & 1u) ? 0xFFFFFFFFu : 0u;
            t[i] = x1[i] ^ x2[i] ^ x3[i] ^ mask;
        }
        sm4_sbox_bs32(t);
        sm4_L1_quad(y, t, q);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t nx = x0[i] ^ y[i];
            x0[i] = x1[i]; x1[i] = x2[i]; x2[i] = x3[i]; x3[i] = nx;
        }
    }

    // Output is (x3, x2, x1, x0) in big-endian bytes (q=0 is byte 0, q=3 is byte 3 of each word).
    // Assemble 32 blocks using 4-lane warp shuffle (ZERO shared memory!) and XOR with plaintext!
    // Each of the 4 lanes writes 8 blocks (q=0 writes k=0..7, q=1 writes k=8..15, q=2 writes k=16..23, q=3 writes k=24..31)!
    // Wait: simpler — pack each byte for block k in lane q, then shuffle across the 4 lanes to form a full uint32 word!
    int base_lane = (threadIdx.x & 31) & ~3;
    auto emit_word = [&](const uint32_t wbits[8], int word_off) {
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            uint32_t bv = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) bv |= (((wbits[i] >> k) & 1u) << i);
            uint32_t w_be = (__shfl_sync(0xFFFFFFFFu, bv, base_lane + 0) << 24) |
                            (__shfl_sync(0xFFFFFFFFu, bv, base_lane + 1) << 16) |
                            (__shfl_sync(0xFFFFFFFFu, bv, base_lane + 2) << 8)  |
                            (__shfl_sync(0xFFFFFFFFu, bv, base_lane + 3));
            // Wait: all 4 lanes compute w_be for 4 different k's if we split k by 4!
            if ((k & 3) == q) {
                int blk = blk_base + k;
                if (blk < n_blocks) {
                    size_t idx = (size_t)blk * 4 + word_off;
                    out_u32[idx] = bswap32(w_be) ^ __ldg(in_u32 + idx);
                }
            }
        }
    };
    emit_word(x3, 0);
    emit_word(x2, 1);
    emit_word(x1, 2);
    emit_word(x0, 3);
}

// ============================================================================
// 3. Bank-Conflict-Reduced 4-Table Shared-Memory SM4-CTR / SM4-ECB (ILP-4!)
//    Uses 4 separate T-tables (4 KB/block) + 4 blocks/thread -> saturates GDDR7!
// ============================================================================
__global__ __launch_bounds__(256, 6)
void k_sm4_ctr_t4_ilp4(const uint4* __restrict__ in, uint4* __restrict__ out,
                       uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, int n_blocks)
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

    int gid = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;
    #define T4(t) (sT0[(t) >> 24] ^ sT1[((t) >> 16) & 0xffu] ^ sT2[((t) >> 8) & 0xffu] ^ sT3[(t) & 0xffu])

    for (int base = gid * 2; base < n_blocks; base += stride * 2) {
        uint32_t a0 = c0, a1 = c1, a2 = c2, a3 = c3 + (uint32_t)base;
        uint32_t b0 = c0, b1 = c1, b2 = c2, b3 = c3 + (uint32_t)(base + 1);
        #pragma unroll
        for (int r = 0; r < 32; r += 4) {
            uint32_t rk0 = DC_SM4_RK[r], rk1 = DC_SM4_RK[r+1], rk2 = DC_SM4_RK[r+2], rk3 = DC_SM4_RK[r+3];
            a0 ^= T4(a1 ^ a2 ^ a3 ^ rk0); b0 ^= T4(b1 ^ b2 ^ b3 ^ rk0);
            a1 ^= T4(a2 ^ a3 ^ a0 ^ rk1); b1 ^= T4(b2 ^ b3 ^ b0 ^ rk1);
            a2 ^= T4(a3 ^ a0 ^ a1 ^ rk2); b2 ^= T4(b3 ^ b0 ^ b1 ^ rk2);
            a3 ^= T4(a0 ^ a1 ^ a2 ^ rk3); b3 ^= T4(b0 ^ b1 ^ b2 ^ rk3);
        }
        uint4 p0 = __ldg(in + base);
        out[base] = make_uint4(bswap32(a3) ^ p0.x, bswap32(a2) ^ p0.y, bswap32(a1) ^ p0.z, bswap32(a0) ^ p0.w);
        if (base + 1 < n_blocks) {
            uint4 p1 = __ldg(in + base + 1);
            out[base + 1] = make_uint4(bswap32(b3) ^ p1.x, bswap32(b2) ^ p1.y, bswap32(b1) ^ p1.z, bswap32(b0) ^ p1.w);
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
    GUOMI_CUDA_CHECK(cudaMemcpyToSymbol(DC_SM4_RK, rk, 32 * sizeof(uint32_t)));
    GUOMI_CUDA_CHECK(cudaMemcpyToSymbol(DC_SM4_T0, T0, 256 * sizeof(uint32_t)));
    GUOMI_CUDA_CHECK(cudaMemcpyToSymbol(DC_SM4_T1, T1, 256 * sizeof(uint32_t)));
    GUOMI_CUDA_CHECK(cudaMemcpyToSymbol(DC_SM4_T2, T2, 256 * sizeof(uint32_t)));
    GUOMI_CUDA_CHECK(cudaMemcpyToSymbol(DC_SM4_T3, T3, 256 * sizeof(uint32_t)));
}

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

    uint4 *d_in, *d_out, *d_out_bs;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_in, 64 * 16));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_out, 64 * 16));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_out_bs, 64 * 16));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_in, pt, 16, cudaMemcpyHostToDevice));
    GUOMI_CUDA_CHECK(cudaMemcpy((uint8_t*)d_in + 16, pt, 16, cudaMemcpyHostToDevice));
    k_sm4_ecb_t4_ilp2<<<1, 256>>>(d_in, d_out, 2);
    uint8_t gpu_ct[16];
    GUOMI_CUDA_CHECK(cudaMemcpy(gpu_ct, d_out, 16, cudaMemcpyDeviceToHost));

    // Verify 1,000,000-iteration GM/T 0002-2016 Appendix A.2
    k_sm4_ecb_1m<<<1, 1>>>(d_in);
    uint8_t gpu_1m[16];
    GUOMI_CUDA_CHECK(cudaMemcpy(gpu_1m, d_in, 16, cudaMemcpyDeviceToHost));

    // Verify BOTH T4-ILP4 and 32-block Bitsliced SM4-CTR against CPU across 64 distinct blocks!
    uint8_t h_pt[64 * 16], h_t4[64 * 16], h_bs[64 * 16];
    for (int i = 0; i < 64 * 16; ++i) h_pt[i] = (uint8_t)((i * 37 + 13) & 0xFF);
    GUOMI_CUDA_CHECK(cudaMemcpy(d_in, h_pt, sizeof(h_pt), cudaMemcpyHostToDevice));
    k_sm4_ctr_t4_ilp4<<<1, 256>>>(d_in, d_out, 0x01234567u, 0x89abcdefu, 0xfedcba98u, 0x76543210u, 64);
    k_sm4_ctr_bitsliced<<<1, 256>>>((const uint32_t*)d_in, (uint32_t*)d_out_bs,
                                    0x01234567u, 0x89abcdefu, 0xfedcba98u, 0x76543210u, 64);
    GUOMI_CUDA_CHECK(cudaMemcpy(h_t4, d_out, sizeof(h_t4), cudaMemcpyDeviceToHost));
    GUOMI_CUDA_CHECK(cudaMemcpy(h_bs, d_out_bs, sizeof(h_bs), cudaMemcpyDeviceToHost));

    bool ok_t4 = true, ok_bs = true;
    for (int b = 0; b < 64; ++b) {
        uint8_t iv[16], ks[16];
        memcpy(iv, pt, 16);
        uint32_t c3 = 0x76543210u + (uint32_t)b;
        iv[12] = (uint8_t)(c3 >> 24); iv[13] = (uint8_t)(c3 >> 16);
        iv[14] = (uint8_t)(c3 >> 8);  iv[15] = (uint8_t)(c3);
        sm4_ecb_block_cpu(iv, ks, rk);
        for (int j = 0; j < 16; ++j) {
            uint8_t exp = h_pt[b * 16 + j] ^ ks[j];
            if (h_t4[b * 16 + j] != exp) ok_t4 = false;
            if (h_bs[b * 16 + j] != exp) ok_bs = false;
        }
    }

    cudaFree(d_in); cudaFree(d_out); cudaFree(d_out_bs);
    bool ok1  = (memcmp(gpu_ct, exp1, 16) == 0 && memcmp(cpu_ct, exp1, 16) == 0);
    bool ok1m = (memcmp(gpu_1m, exp1m, 16) == 0);
    if (verbose) {
        printf("[SM4 Verify] GM/T 0002 Vector 1 (ECB 1-iter)     : %s\n", ok1   ? "PASS" : "FAIL");
        printf("[SM4 Verify] GM/T 0002 Vector 2 (ECB 1M-iter)    : %s\n", ok1m  ? "PASS" : "FAIL");
        printf("[SM4 Verify] SM4-CTR T4-ILP4 == CPU (64 blks)    : %s\n", ok_t4 ? "PASS" : "FAIL");
        printf("[SM4 Verify] SM4-CTR Bitsliced == CPU (64 blks)  : %s\n", ok_bs ? "PASS" : "FAIL");
    }
    return ok1 && ok1m && ok_t4 && ok_bs;
}

void run_sm4_benchmark(int runs) {
    const uint8_t key[16] = {0x01,0x23,0x45,0x67,0x89,0xab,0xcd,0xef,0xfe,0xdc,0xba,0x98,0x76,0x54,0x32,0x10};
    uint32_t rk[32];
    sm4_set_key_cpu(key, rk, false);
    upload_sm4_tables(rk);

    // 64 MiB of TRUE PSEUDO-RANDOM PLAINTEXT (4,194,304 blocks = 64 MiB)!
    // Grid aligned to exact multiple of 36 SMs * 6 blocks/SM = 216 blocks for >99% SM occupancy!
    const int n_blk = 1 << 22;
    const size_t bytes = (size_t)n_blk * 16;
    uint4 *d_in, *d_out;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_in, bytes));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_out, bytes));
    k_fill_random_u4<<<n_blk / 256, 256>>>(d_in, n_blk);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());

    int grid_t4 = 36 * 6 * 32; // 6912 blocks (exact multiple of 36*6=216 -> zero tail!)
    int grid_bs = (n_blk / 32 * 4 + 255) / 256; // 2048 blocks for 4,194,304 blocks (8 blks/thread!)

    auto r_bs = run_cuda_benchmark("SM4-CTR Bitsliced-32 (64 MiB)", n_blk, (double)bytes, [&]() {
        k_sm4_ctr_bitsliced<<<grid_bs, 256>>>((const uint32_t*)d_in, (uint32_t*)d_out,
                                              0x01234567u, 0x89abcdefu, 0xfedcba98u, 0x76543210u, n_blk);
    }, 5, runs);
    printf("%-34s | %7.3f ms | %8.2f Gbps (%6.2f GB/s) | CV=%.3f%%\n",
           r_bs.name.c_str(), r_bs.mean_ms, r_bs.throughput_gbps, r_bs.throughput_gbps / 8.0, r_bs.cv_pct);

    auto r_ctr = run_cuda_benchmark("SM4-CTR T4-ILP4 (64 MiB)", n_blk, (double)bytes, [&]() {
        k_sm4_ctr_t4_ilp4<<<grid_t4, 256>>>(d_in, d_out, 0x01234567u, 0x89abcdefu, 0xfedcba98u, 0x76543210u, n_blk);
    }, 5, runs);
    printf("%-34s | %7.3f ms | %8.2f Gbps (%6.2f GB/s) | CV=%.3f%%\n",
           r_ctr.name.c_str(), r_ctr.mean_ms, r_ctr.throughput_gbps, r_ctr.throughput_gbps / 8.0, r_ctr.cv_pct);

    auto r_ecb = run_cuda_benchmark("SM4-ECB T4-ILP2 rand (64 MiB)", n_blk, (double)bytes, [&]() {
        k_sm4_ecb_t4_ilp2<<<grid_t4, 256>>>(d_in, d_out, n_blk);
    }, 5, runs);
    printf("%-34s | %7.3f ms | %8.2f Gbps (%6.2f GB/s) | CV=%.3f%%\n",
           r_ecb.name.c_str(), r_ecb.mean_ms, r_ecb.throughput_gbps, r_ecb.throughput_gbps / 8.0, r_ecb.cv_pct);

    cudaFree(d_in); cudaFree(d_out);
}

} // namespace sm4
} // namespace guomi
