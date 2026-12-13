#include "guomi_gpu/sm3.h"
#include "core/bench_utils.h"
#include <cstdio>
#include <cstring>
#include <vector>

namespace guomi {
namespace sm3 {

__device__ __constant__ uint32_t DC_SM3_ONE = 1u;

__device__ __forceinline__ uint32_t rotl32(uint32_t x, int n) {
    return __funnelshift_l(x, x, n);
}
__device__ __forceinline__ uint32_t bswap32(uint32_t x) {
    return __byte_perm(x, 0u, 0x0123u);
}

// Blackwell sm_120 1-for-1 FMA-pipe integer addition (non-volatile so ptxas dual-issues freely!):
// Offloads TT1/TT2 adds onto the FMA pipe while SS1 uses 1x 3-input IADD3 to halve critical-path latency!
// Blackwell sm_120 1-for-1 FMA-pipe integer addition (non-volatile so ptxas dual-issues freely!):
// Offloads TT1/TT2 adds onto the FMA pipe while SS1 uses 1x 3-input IADD3 to halve critical-path latency!
__device__ __forceinline__ uint32_t fma_add(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(DC_SM3_ONE), "r"(b));
    return r;
}

template<uint32_t LUT>
__device__ __forceinline__ uint32_t sm3_lop3(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(r) : "r"(a), "r"(b), "r"(c), "n"(LUT));
    return r;
}

// Fully-in-register 16-word rolling message schedule SM3 compression (v9.0: Dual-Pipe FMA-TT + IADD3-SS1 + LOP3.LUT!)
__device__ __forceinline__ void sm3_compress_reg(
    uint32_t& V0, uint32_t& V1, uint32_t& V2, uint32_t& V3,
    uint32_t& V4, uint32_t& V5, uint32_t& V6, uint32_t& V7,
    uint32_t W[16])
{
    uint32_t A = V0, B = V1, C = V2, D = V3;
    uint32_t E = V4, F = V5, G = V6, H = V7;

    #define SM3_P0(x) sm3_lop3<0x96>((x), rotl32((x), 9), rotl32((x), 17))
    #define SM3_P1(x) sm3_lop3<0x96>((x), rotl32((x), 15), rotl32((x), 23))

    #define SM3_EXPAND(k) do { \
        uint32_t _x = sm3_lop3<0x96>(W[(k) & 15], W[((k) - 9) & 15], rotl32(W[((k) - 3) & 15], 15)); \
        W[(k) & 15] = sm3_lop3<0x96>(SM3_P1(_x), rotl32(W[((k) - 13) & 15], 7), W[((k) - 6) & 15]); \
    } while (0)

    #define SM3_ROUND_0_15(j, a, b, c, d, e, f, g, h, Tconst) do { \
        uint32_t _wj = W[(j) & 15]; \
        uint32_t _w1 = _wj ^ W[((j) + 4) & 15]; \
        uint32_t _a12 = rotl32((a), 12); \
        uint32_t _ss1 = rotl32(_a12 + (e) + (Tconst), 7); \
        uint32_t _ss2 = _ss1 ^ _a12; \
        uint32_t _tt1 = fma_add(fma_add(sm3_lop3<0x96>((a), (b), (c)), (d)), fma_add(_ss2, _w1)); \
        uint32_t _tt2 = fma_add(fma_add(sm3_lop3<0x96>((e), (f), (g)), (h)), fma_add(_ss1, _wj)); \
        (d) = _tt1; (b) = rotl32((b), 9); \
        (h) = SM3_P0(_tt2); (f) = rotl32((f), 19); \
    } while (0)

    #define SM3_ROUND_16_63(j, a, b, c, d, e, f, g, h, Tconst) do { \
        uint32_t _wj = W[(j) & 15]; \
        uint32_t _w1 = _wj ^ W[((j) + 4) & 15]; \
        uint32_t _a12 = rotl32((a), 12); \
        uint32_t _ss1 = rotl32(_a12 + (e) + (Tconst), 7); \
        uint32_t _ss2 = _ss1 ^ _a12; \
        uint32_t _tt1 = fma_add(fma_add(sm3_lop3<0xE8>((a), (b), (c)), (d)), fma_add(_ss2, _w1)); \
        uint32_t _tt2 = fma_add(fma_add(sm3_lop3<0xCA>((e), (f), (g)), (h)), fma_add(_ss1, _wj)); \
        (d) = _tt1; (b) = rotl32((b), 9); \
        (h) = SM3_P0(_tt2); (f) = rotl32((f), 19); \
    } while (0)

    // Precomputed rotated constants T_j <<< (j mod 32)
    static constexpr uint32_t TJ[64] = {
        0x79cc4519u,0xf3988a32u,0xe7311465u,0xce6228cbu,0x9cc45197u,0x3988a32fu,0x7311465eu,0xe6228cbcu,
        0xcc451979u,0x988a32f3u,0x311465e7u,0x6228cbceu,0xc451979cu,0x88a32f39u,0x11465e73u,0x228cbce6u,
        0x9d8a7a87u,0x3b14f50fu,0x7629ea1eu,0xec53d43cu,0xd8a7a879u,0xb14f50f3u,0x629ea1e7u,0xc53d43ceu,
        0x8a7a879du,0x14f50f3bu,0x29ea1e76u,0x53d43cecu,0xa7a879d8u,0x4f50f3b1u,0x9ea1e762u,0x3d43cec5u,
        0x7a879d8au,0xf50f3b14u,0xea1e7629u,0xd43cec53u,0xa879d8a7u,0x50f3b14fu,0xa1e7629eu,0x43cec53du,
        0x879d8a7au,0x0f3b14f5u,0x1e7629eau,0x3cec53d4u,0x79d8a7a8u,0xf3b14f50u,0xe7629ea1u,0xcec53d43u,
        0x9d8a7a87u,0x3b14f50fu,0x7629ea1eu,0xec53d43cu,0xd8a7a879u,0xb14f50f3u,0x629ea1e7u,0xc53d43ceu,
        0x8a7a879du,0x14f50f3bu,0x29ea1e76u,0x53d43cecu,0xa7a879d8u,0x4f50f3b1u,0x9ea1e762u,0x3d43cec5u
    };

    // Rounds 0..11 (no expansion needed yet)
    #pragma unroll
    for (int j = 0; j < 12; j += 4) {
        SM3_ROUND_0_15(j + 0, A, B, C, D, E, F, G, H, TJ[j + 0]);
        SM3_ROUND_0_15(j + 1, D, A, B, C, H, E, F, G, TJ[j + 1]);
        SM3_ROUND_0_15(j + 2, C, D, A, B, G, H, E, F, TJ[j + 2]);
        SM3_ROUND_0_15(j + 3, B, C, D, A, F, G, H, E, TJ[j + 3]);
    }
    // Rounds 12..15 (expand W[16..19])
    SM3_EXPAND(16); SM3_ROUND_0_15(12, A, B, C, D, E, F, G, H, TJ[12]);
    SM3_EXPAND(17); SM3_ROUND_0_15(13, D, A, B, C, H, E, F, G, TJ[13]);
    SM3_EXPAND(18); SM3_ROUND_0_15(14, C, D, A, B, G, H, E, F, TJ[14]);
    SM3_EXPAND(19); SM3_ROUND_0_15(15, B, C, D, A, F, G, H, E, TJ[15]);

    // Rounds 16..63
    #pragma unroll
    for (int j = 16; j < 64; j += 4) {
        SM3_EXPAND(j + 4); SM3_ROUND_16_63(j + 0, A, B, C, D, E, F, G, H, TJ[j + 0]);
        SM3_EXPAND(j + 5); SM3_ROUND_16_63(j + 1, D, A, B, C, H, E, F, G, TJ[j + 1]);
        SM3_EXPAND(j + 6); SM3_ROUND_16_63(j + 2, C, D, A, B, G, H, E, F, TJ[j + 2]);
        SM3_EXPAND(j + 7); SM3_ROUND_16_63(j + 3, B, C, D, A, F, G, H, E, TJ[j + 3]);
    }

    V0 ^= A; V1 ^= B; V2 ^= C; V3 ^= D;
    V4 ^= E; V5 ^= F; V6 ^= G; V7 ^= H;

    #undef SM3_P0
    #undef SM3_P1
    #undef SM3_EXPAND
    #undef SM3_ROUND_0_15
    #undef SM3_ROUND_16_63
}

// v9.0 High-occupancy batch SM3 kernel (16 KiB/block x 5 = 80 KiB/SM + 100% carveout!)
__global__ __launch_bounds__(256, 5)
void k_sm3_compress_batch_64b(const uint4* __restrict__ in_blocks, uint4* __restrict__ out_digests, int n_msgs) {
    __shared__ uint4 s_blk[8][128]; // 16 KiB/block x 5 = 80 KiB/SM
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int idx = tid; idx < n_msgs; idx += stride) {
        int base = idx - lane;
        uint4 v0, v1, v2, v3;
        if (base + 32 <= n_msgs) {
            const uint4* wsrc = in_blocks + (size_t)base * 4;
            s_blk[wid][0 * 32 + lane] = __ldcs(wsrc + 0 * 32 + lane);
            s_blk[wid][1 * 32 + lane] = __ldcs(wsrc + 1 * 32 + lane);
            s_blk[wid][2 * 32 + lane] = __ldcs(wsrc + 2 * 32 + lane);
            s_blk[wid][3 * 32 + lane] = __ldcs(wsrc + 3 * 32 + lane);
            __syncwarp(0xFFFFFFFFu);
            v0 = s_blk[wid][lane * 4 + 0];
            v1 = s_blk[wid][lane * 4 + 1];
            v2 = s_blk[wid][lane * 4 + 2];
            v3 = s_blk[wid][lane * 4 + 3];
        } else {
            const uint4* src = in_blocks + (size_t)idx * 4;
            v0 = src[0]; v1 = src[1]; v2 = src[2]; v3 = src[3];
        }
        uint32_t W[16] = {
            bswap32(v0.x), bswap32(v0.y), bswap32(v0.z), bswap32(v0.w),
            bswap32(v1.x), bswap32(v1.y), bswap32(v1.z), bswap32(v1.w),
            bswap32(v2.x), bswap32(v2.y), bswap32(v2.z), bswap32(v2.w),
            bswap32(v3.x), bswap32(v3.y), bswap32(v3.z), bswap32(v3.w)
        };
        uint32_t V0 = 0x7380166fu, V1 = 0x4914b2b9u, V2 = 0x172442d7u, V3 = 0xda8a0600u;
        uint32_t V4 = 0xa96f30bcu, V5 = 0x163138aau, V6 = 0xe38dee4du, V7 = 0xb0fb0e4eu;
        sm3_compress_reg(V0, V1, V2, V3, V4, V5, V6, V7, W);
        if (base + 32 <= n_msgs) {
            __syncwarp(0xFFFFFFFFu);
            s_blk[wid][lane * 2 + 0] = make_uint4(bswap32(V0), bswap32(V1), bswap32(V2), bswap32(V3));
            s_blk[wid][lane * 2 + 1] = make_uint4(bswap32(V4), bswap32(V5), bswap32(V6), bswap32(V7));
            __syncwarp(0xFFFFFFFFu);
            uint4* wdst = out_digests + (size_t)base * 2;
            __stcs(wdst + lane,      s_blk[wid][lane]);
            __stcs(wdst + 32 + lane, s_blk[wid][32 + lane]);
        } else {
            uint4* dst = out_digests + (size_t)idx * 2;
            dst[0] = make_uint4(bswap32(V0), bswap32(V1), bswap32(V2), bswap32(V3));
            dst[1] = make_uint4(bswap32(V4), bswap32(V5), bswap32(V6), bswap32(V7));
        }
    }
}

// v9.0 High-occupancy multi-block SM3 kernel: 0-SMEM, 47-reg OCC=40 warps/SM + 100%-Coalesced SoA-uint4 streams!
__global__ __launch_bounds__(256, 5)
void k_sm3_multiblock_batch(const uint4* __restrict__ in_blocks, uint4* __restrict__ out_digests,
                            int n_msgs, int blocks_per_msg) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_msgs) return;
    uint32_t V0 = 0x7380166fu, V1 = 0x4914b2b9u, V2 = 0x172442d7u, V3 = 0xda8a0600u;
    uint32_t V4 = 0xa96f30bcu, V5 = 0x163138aau, V6 = 0xe38dee4du, V7 = 0xb0fb0e4eu;
    for (int b = 0; b < blocks_per_msg; ++b) {
        size_t base = (size_t)b * 4 * (size_t)n_msgs + (size_t)idx;
        uint4 v0 = __ldcs(in_blocks + base);
        uint4 v1 = __ldcs(in_blocks + base + (size_t)n_msgs);
        uint4 v2 = __ldcs(in_blocks + base + (size_t)n_msgs * 2);
        uint4 v3 = __ldcs(in_blocks + base + (size_t)n_msgs * 3);
        uint32_t W[16] = {
            bswap32(v0.x), bswap32(v0.y), bswap32(v0.z), bswap32(v0.w),
            bswap32(v1.x), bswap32(v1.y), bswap32(v1.z), bswap32(v1.w),
            bswap32(v2.x), bswap32(v2.y), bswap32(v2.z), bswap32(v2.w),
            bswap32(v3.x), bswap32(v3.y), bswap32(v3.z), bswap32(v3.w)
        };
        sm3_compress_reg(V0, V1, V2, V3, V4, V5, V6, V7, W);
    }
    __stcs(out_digests + (size_t)idx,                  make_uint4(bswap32(V0), bswap32(V1), bswap32(V2), bswap32(V3)));
    __stcs(out_digests + (size_t)idx + (size_t)n_msgs, make_uint4(bswap32(V4), bswap32(V5), bswap32(V6), bswap32(V7)));
}

// Standard padded SM3 kernel for arbitrary short messages (for GM/T 0004-2012 verification)
__global__ void k_sm3_full_msg(const uint8_t* msg, int len, uint8_t* out32) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    uint32_t V0 = 0x7380166fu, V1 = 0x4914b2b9u, V2 = 0x172442d7u, V3 = 0xda8a0600u;
    uint32_t V4 = 0xa96f30bcu, V5 = 0x163138aau, V6 = 0xe38dee4du, V7 = 0xb0fb0e4eu;
    int pos = 0;
    auto load_blk = [&](const uint8_t* b) {
        uint32_t W[16];
        for (int i = 0; i < 16; ++i)
            W[i] = ((uint32_t)b[4*i]<<24)|((uint32_t)b[4*i+1]<<16)|((uint32_t)b[4*i+2]<<8)|b[4*i+3];
        sm3_compress_reg(V0, V1, V2, V3, V4, V5, V6, V7, W);
    };
    while (len - pos >= 64) { load_blk(msg + pos); pos += 64; }
    uint8_t pad[128] = {0};
    int rem = len - pos;
    for (int i = 0; i < rem; ++i) pad[i] = msg[pos + i];
    pad[rem] = 0x80;
    int plen = (rem < 56) ? 64 : 128;
    uint64_t blen = (uint64_t)len * 8ULL;
    for (int i = 0; i < 8; ++i) pad[plen - 1 - i] = (uint8_t)(blen >> (8 * i));
    for (int o = 0; o < plen; o += 64) load_blk(pad + o);
    uint32_t V[8] = {V0, V1, V2, V3, V4, V5, V6, V7};
    for (int i = 0; i < 8; ++i) {
        out32[4*i] = (uint8_t)(V[i]>>24); out32[4*i+1] = (uint8_t)(V[i]>>16);
        out32[4*i+2] = (uint8_t)(V[i]>>8); out32[4*i+3] = (uint8_t)(V[i]);
    }
}

// Batched arbitrary-length full-message SM3 kernel (GB/T 32905 padding + 64-bit big-endian bit-length)
__global__ __launch_bounds__(256, 4)
void k_sm3_full_msg_batch(const uint8_t* __restrict__ msgs,
                          const size_t* __restrict__ offsets,
                          const size_t* __restrict__ lengths,
                          uint8_t* __restrict__ out_digests,
                          size_t n_msgs) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_msgs) return;
    const uint8_t* msg = msgs ? (msgs + offsets[idx]) : nullptr;
    size_t len = lengths[idx];

    uint32_t V0 = 0x7380166fu, V1 = 0x4914b2b9u, V2 = 0x172442d7u, V3 = 0xda8a0600u;
    uint32_t V4 = 0xa96f30bcu, V5 = 0x163138aau, V6 = 0xe38dee4du, V7 = 0xb0fb0e4eu;
    uint32_t W[16];
    size_t pos = 0;
    while (pos + 64 <= len) {
        const uint8_t* p = msg + pos;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            W[i] = ((uint32_t)p[4*i] << 24) | ((uint32_t)p[4*i+1] << 16) |
                   ((uint32_t)p[4*i+2] << 8) | (uint32_t)p[4*i+3];
        }
        sm3_compress_reg(V0, V1, V2, V3, V4, V5, V6, V7, W);
        pos += 64;
    }
    uint8_t tail[64];
    #pragma unroll
    for (int i = 0; i < 64; ++i) tail[i] = 0;
    size_t rem = len - pos;
    for (size_t i = 0; i < rem; ++i) tail[i] = msg[pos + i];
    tail[rem] = 0x80u;
    if (rem >= 56) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            W[i] = ((uint32_t)tail[4*i] << 24) | ((uint32_t)tail[4*i+1] << 16) |
                   ((uint32_t)tail[4*i+2] << 8) | (uint32_t)tail[4*i+3];
        }
        sm3_compress_reg(V0, V1, V2, V3, V4, V5, V6, V7, W);
        #pragma unroll
        for (int i = 0; i < 64; ++i) tail[i] = 0;
    }
    uint64_t bitlen = (uint64_t)len * 8ULL;
    #pragma unroll
    for (int i = 0; i < 8; ++i) tail[56 + i] = (uint8_t)(bitlen >> (56 - 8 * i));
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        W[i] = ((uint32_t)tail[4*i] << 24) | ((uint32_t)tail[4*i+1] << 16) |
               ((uint32_t)tail[4*i+2] << 8) | (uint32_t)tail[4*i+3];
    }
    sm3_compress_reg(V0, V1, V2, V3, V4, V5, V6, V7, W);

    uint32_t out_w[8] = {V0, V1, V2, V3, V4, V5, V6, V7};
    uint8_t* dst = out_digests + idx * 32;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst[4*i+0] = (uint8_t)(out_w[i] >> 24);
        dst[4*i+1] = (uint8_t)(out_w[i] >> 16);
        dst[4*i+2] = (uint8_t)(out_w[i] >> 8);
        dst[4*i+3] = (uint8_t)(out_w[i]);
    }
}

bool hash_messages_batch_cuda(const uint8_t* msgs, const size_t* offsets,
                              const size_t* lengths, uint8_t* digests32_out, size_t n_msgs) {
    if (n_msgs == 0) return true;
    if (!offsets || !lengths || !digests32_out) return false;
    size_t max_end = 0;
    for (size_t i = 0; i < n_msgs; ++i) {
        if (lengths[i] > 0) {
            if (!msgs) return false;
            size_t end = offsets[i] + lengths[i];
            if (end > max_end) max_end = end;
        }
    }
    uint8_t *d_msgs = nullptr, *d_out = nullptr;
    size_t *d_off = nullptr, *d_len = nullptr;
    if (max_end > 0) {
        GUOMI_CUDA_CHECK(cudaMalloc(&d_msgs, max_end));
        GUOMI_CUDA_CHECK(cudaMemcpy(d_msgs, msgs, max_end, cudaMemcpyHostToDevice));
    }
    GUOMI_CUDA_CHECK(cudaMalloc(&d_off, n_msgs * sizeof(size_t)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_len, n_msgs * sizeof(size_t)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_out, n_msgs * 32));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_off, offsets, n_msgs * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_len, lengths, n_msgs * sizeof(size_t), cudaMemcpyHostToDevice));
    size_t grid = (n_msgs + 255) / 256;
    k_sm3_full_msg_batch<<<(unsigned)grid, 256>>>(d_msgs, d_off, d_len, d_out, n_msgs);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());
    GUOMI_CUDA_CHECK(cudaMemcpy(digests32_out, d_out, n_msgs * 32, cudaMemcpyDeviceToHost));
    if (d_msgs) cudaFree(d_msgs);
    cudaFree(d_off); cudaFree(d_len); cudaFree(d_out);
    return true;
}

bool verify_sm3_cuda(bool verbose) {
    // GM/T 0004-2012 Vector 1: "abc"
    const char* m1 = "abc";
    const uint8_t exp1[32] = {
        0x66,0xc7,0xf0,0xf4,0x62,0xee,0xed,0xd9,0xd1,0xf2,0xd4,0x6b,0xdc,0x10,0xe4,0xe2,
        0x41,0x67,0xc4,0x87,0x5c,0xf2,0xf7,0xa2,0x29,0x7d,0xa0,0x2b,0x8f,0x4b,0xa8,0xe0
    };
    // GM/T 0004-2012 Vector 2: 16 x "abcd" (64 bytes)
    uint8_t m2[64];
    for (int i = 0; i < 16; ++i) memcpy(m2 + 4 * i, "abcd", 4);
    const uint8_t exp2[32] = {
        0xde,0xbe,0x9f,0xf9,0x22,0x75,0xb8,0xa1,0x38,0x60,0x48,0x89,0xc1,0x8e,0x5a,0x4d,
        0x6f,0xdb,0x70,0xe5,0x38,0x7e,0x57,0x65,0x29,0x3d,0xcb,0xa3,0x9c,0x0c,0x57,0x32
    };
    uint8_t *d_m, *d_o, h_o1[32], h_o2[32], cpu_o1[32], cpu_o2[32];
    GUOMI_CUDA_CHECK(cudaMalloc(&d_m, 64));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_o, 32));

    GUOMI_CUDA_CHECK(cudaMemcpy(d_m, m1, 3, cudaMemcpyHostToDevice));
    k_sm3_full_msg<<<1, 1>>>(d_m, 3, d_o);
    GUOMI_CUDA_CHECK(cudaMemcpy(h_o1, d_o, 32, cudaMemcpyDeviceToHost));
    sm3_cpu((const uint8_t*)m1, 3, cpu_o1);

    GUOMI_CUDA_CHECK(cudaMemcpy(d_m, m2, 64, cudaMemcpyHostToDevice));
    k_sm3_full_msg<<<1, 1>>>(d_m, 64, d_o);
    GUOMI_CUDA_CHECK(cudaMemcpy(h_o2, d_o, 32, cudaMemcpyDeviceToHost));
    sm3_cpu(m2, 64, cpu_o2);

    cudaFree(d_m); cudaFree(d_o);
    bool ok1 = (memcmp(h_o1, exp1, 32) == 0 && memcmp(cpu_o1, exp1, 32) == 0);
    bool ok2 = (memcmp(h_o2, exp2, 32) == 0 && memcmp(cpu_o2, exp2, 32) == 0);

    // Boundary & mixed-length batched full-message test (0, 1, 55, 56, 63, 64, 65, 1024, 8192 bytes)
    const size_t lens[] = {0, 1, 55, 56, 63, 64, 65, 1024, 8192};
    const size_t n_cases = sizeof(lens) / sizeof(lens[0]);
    std::vector<uint8_t> buf;
    std::vector<size_t> offs(n_cases);
    for (size_t i = 0; i < n_cases; ++i) {
        offs[i] = buf.size();
        for (size_t j = 0; j < lens[i]; ++j) buf.push_back((uint8_t)((i * 37 + j * 13 + 7) & 0xFF));
    }
    std::vector<uint8_t> gpu_dig(n_cases * 32, 0);
    bool ok_batch = hash_messages_batch_cuda(buf.data(), offs.data(), lens, gpu_dig.data(), n_cases);
    for (size_t i = 0; i < n_cases && ok_batch; ++i) {
        uint8_t ref[32];
        sm3_cpu(lens[i] ? (buf.data() + offs[i]) : nullptr, lens[i], ref);
        if (memcmp(gpu_dig.data() + i * 32, ref, 32) != 0) ok_batch = false;
    }

    if (verbose) {
        printf("[SM3 Verify] GM/T 0004 Vector 1 (\"abc\")       : %s\n", ok1 ? "PASS" : "FAIL");
        printf("[SM3 Verify] GM/T 0004 Vector 2 (16x\"abcd\")   : %s\n", ok2 ? "PASS" : "FAIL");
        printf("[SM3 Verify] Full-Msg Batch (0..8192B mixed)   : %s\n", ok_batch ? "PASS" : "FAIL");
    }
    return ok1 && ok2 && ok_batch;
}

void run_sm3_benchmark(int runs) {
    GpuHwInfo hw = query_gpu_hw_info(0);
    const int sms = hw.num_sms;

    // Test 1: Same 64 MiB (1,048,576 x 64B blocks) as firefrogliu/sm3_gpu_cpu baseline!
    const int n_msgs = 1 << 20;
    const size_t bytes64 = (size_t)n_msgs * 64;
    uint4 *d_in, *d_out;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_in, bytes64));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_out, (size_t)n_msgs * 32));
    GUOMI_CUDA_CHECK(cudaMemset(d_in, 0x61, bytes64));

    // Align grid to exact multiple of sms * 5 blocks/SM (zero tail -> >99% SM active on any SM count!)
    int waves64 = std::max(8, (36 * 32 + sms - 1) / sms);
    int grid64 = sms * 5 * waves64;
    // Datacenter GPUs (H100 sm_90 / B200 sm_100) need ~2s sustained load to ramp from P8 idle to P0 boost!
    int warm64 = (hw.cc_major == 9 || hw.cc_major == 10) ? 2500 : 250;
    for (int w = 0; w < warm64; ++w) k_sm3_compress_batch_64b<<<grid64, 256>>>(d_in, d_out, n_msgs);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());
    auto r1 = run_cuda_benchmark("SM3 64B-block batch (64 MiB)", n_msgs, (double)bytes64, [&]() {
        k_sm3_compress_batch_64b<<<grid64, 256>>>(d_in, d_out, n_msgs);
    }, 10, runs);
    printf("%-34s | %7.3f ms | %8.2f Gbps (%6.2f GB/s) | %.2f MH/s | CV=%.3f%%\n",
           r1.name.c_str(), r1.mean_ms, r1.throughput_gbps, r1.throughput_gbps / 8.0,
           r1.throughput_ops / 1e6, r1.cv_pct);

    // Test 2: High-throughput coalesced multi-block SM3 (exact full waves on any GPU, >= 360 MiB & >= 4x L2!)
    const int b_per_msg = 16; // 1 KB per message
    int waves_mb = (sms == 36) ? 8 : std::max(4, (int)((std::max((size_t)360 << 20, hw.l2_bytes * 4) + ((size_t)sms * 1280 * b_per_msg * 64 - 1)) / ((size_t)sms * 1280 * b_per_msg * 64)));
    const int n_streams = sms * 1280 * waves_mb;
    const size_t bytes_mb = (size_t)n_streams * b_per_msg * 64;
    uint4 *d_mb_in, *d_mb_out;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_mb_in, bytes_mb));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_mb_out, (size_t)n_streams * 32));
    GUOMI_CUDA_CHECK(cudaMemset(d_mb_in, 0x61, bytes_mb));

    char mb_label[64];
    snprintf(mb_label, sizeof(mb_label), "SM3 Multi-Block Coalesced (%zuMiB)", bytes_mb >> 20);
    auto r2 = run_cuda_benchmark(mb_label, (size_t)n_streams * b_per_msg, (double)bytes_mb, [&]() {
        k_sm3_multiblock_batch<<<n_streams / 256, 256>>>(d_mb_in, d_mb_out, n_streams, b_per_msg);
    }, 5, runs);
    printf("%-34s | %7.3f ms | %8.2f Gbps (%6.2f GB/s) | %.2f Mblk/s | CV=%.3f%%\n",
           r2.name.c_str(), r2.mean_ms, r2.throughput_gbps, r2.throughput_gbps / 8.0,
           r2.throughput_ops / 1e6, r2.cv_pct);

    // Test 3: Full-Message Padded SM3 (GB/T 32905: includes 0x80 + 64-bit bit-length padding, 64B & 1024B msgs)
    {
        const size_t n_fm = 262144;
        const size_t len_fm = 1024;
        std::vector<size_t> h_off(n_fm), h_len(n_fm, len_fm);
        for (size_t i = 0; i < n_fm; ++i) h_off[i] = i * len_fm;
        uint8_t *d_fm_in, *d_fm_out;
        size_t *d_fm_off, *d_fm_len;
        GUOMI_CUDA_CHECK(cudaMalloc(&d_fm_in,  n_fm * len_fm));
        GUOMI_CUDA_CHECK(cudaMalloc(&d_fm_out, n_fm * 32));
        GUOMI_CUDA_CHECK(cudaMalloc(&d_fm_off, n_fm * sizeof(size_t)));
        GUOMI_CUDA_CHECK(cudaMalloc(&d_fm_len, n_fm * sizeof(size_t)));
        GUOMI_CUDA_CHECK(cudaMemset(d_fm_in, 0x61, n_fm * len_fm));
        GUOMI_CUDA_CHECK(cudaMemcpy(d_fm_off, h_off.data(), n_fm * sizeof(size_t), cudaMemcpyHostToDevice));
        GUOMI_CUDA_CHECK(cudaMemcpy(d_fm_len, h_len.data(), n_fm * sizeof(size_t), cudaMemcpyHostToDevice));
        auto r3 = run_cuda_benchmark("SM3 Full-Msg Padded (1024B x 256K)", n_fm, (double)(n_fm * len_fm), [&]() {
            k_sm3_full_msg_batch<<<(unsigned)((n_fm + 255) / 256), 256>>>(d_fm_in, d_fm_off, d_fm_len, d_fm_out, n_fm);
        }, 5, runs);
        printf("%-34s | %7.3f ms | %8.2f Gbps (%6.2f GB/s) | %.2f MH/s | CV=%.3f%%\n",
               r3.name.c_str(), r3.mean_ms, r3.throughput_gbps, r3.throughput_gbps / 8.0,
               r3.throughput_ops / 1e6, r3.cv_pct);
        cudaFree(d_fm_in); cudaFree(d_fm_out); cudaFree(d_fm_off); cudaFree(d_fm_len);
    }

    cudaFree(d_in); cudaFree(d_out);
    cudaFree(d_mb_in); cudaFree(d_mb_out);
}

} // namespace sm3
} // namespace guomi
