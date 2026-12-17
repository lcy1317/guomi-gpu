#include "guomi_gpu/sm3.h"
#include "core/bench_utils.h"
#include "core/workspace_internal.h"
#include <algorithm>
#include <cstdint>
#include <cstring>

namespace guomi {
namespace sm3 {

namespace {

__device__ __constant__ uint32_t DC_SM3_API_ONE = 1u;
__device__ __constant__ uint32_t DC_SM3_API_ONE_IMM = 1u;

__device__ __forceinline__ uint32_t api_rotl32(uint32_t x, int n) {
    return __funnelshift_l(x, x, n);
}
__device__ __forceinline__ uint32_t api_bswap32(uint32_t x) {
    return __byte_perm(x, 0u, 0x0123u);
}
__device__ __forceinline__ uint32_t api_fma_add(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(DC_SM3_API_ONE), "r"(b));
    return r;
}
__device__ __forceinline__ uint32_t api_fma_add_imm(uint32_t a, uint32_t imm) {
    uint32_t r;
    asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(DC_SM3_API_ONE_IMM), "r"(imm));
    return r;
}
template<uint32_t LUT>
__device__ __forceinline__ uint32_t api_sm3_lop3(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(r) : "r"(a), "r"(b), "r"(c), "n"(LUT));
    return r;
}

__device__ __forceinline__ void api_sm3_compress_reg(
    uint32_t& V0, uint32_t& V1, uint32_t& V2, uint32_t& V3,
    uint32_t& V4, uint32_t& V5, uint32_t& V6, uint32_t& V7,
    uint32_t W[16])
{
    uint32_t A = V0, B = V1, C = V2, D = V3;
    uint32_t E = V4, F = V5, G = V6, H = V7;

    #define SM3_P0(x) api_sm3_lop3<0x96>((x), api_rotl32((x), 9), api_rotl32((x), 17))
    #define SM3_P1(x) api_sm3_lop3<0x96>((x), api_rotl32((x), 15), api_rotl32((x), 23))
    #define SM3_EXPAND(k) do { \
        uint32_t _x = api_sm3_lop3<0x96>(W[(k) & 15], W[((k) - 9) & 15], api_rotl32(W[((k) - 3) & 15], 15)); \
        W[(k) & 15] = api_sm3_lop3<0x96>(SM3_P1(_x), api_rotl32(W[((k) - 13) & 15], 7), W[((k) - 6) & 15]); \
    } while (0)

    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    #define SM3_ROUND_0_15(j, a, b, c, d, e, f, g, h, Tconst) do { \
        uint32_t _wj = W[(j) & 15]; \
        uint32_t _w1 = _wj ^ W[((j) + 4) & 15]; \
        uint32_t _a12 = api_rotl32((a), 12); \
        uint32_t _ss1 = api_rotl32(api_fma_add(api_fma_add_imm(_a12, (Tconst)), (e)), 7); \
        uint32_t _ss2 = _ss1 ^ _a12; \
        uint32_t _p1 = api_fma_add(api_fma_add(api_sm3_lop3<0x96>((a), (b), (c)), (d)), _w1); \
        uint32_t _p2 = api_fma_add(api_fma_add(api_sm3_lop3<0x96>((e), (f), (g)), (h)), _wj); \
        (d) = api_fma_add(_p1, _ss2); (b) = api_rotl32((b), 9); \
        (h) = SM3_P0(api_fma_add(_p2, _ss1)); (f) = api_rotl32((f), 19); \
    } while (0)
    #define SM3_ROUND_16_63(j, a, b, c, d, e, f, g, h, Tconst) do { \
        uint32_t _wj = W[(j) & 15]; \
        uint32_t _w1 = _wj ^ W[((j) + 4) & 15]; \
        uint32_t _a12 = api_rotl32((a), 12); \
        uint32_t _ss1 = api_rotl32(api_fma_add(api_fma_add_imm(_a12, (Tconst)), (e)), 7); \
        uint32_t _ss2 = _ss1 ^ _a12; \
        uint32_t _p1 = api_fma_add(api_fma_add(api_sm3_lop3<0xE8>((a), (b), (c)), (d)), _w1); \
        uint32_t _p2 = api_fma_add(api_fma_add(api_sm3_lop3<0xCA>((e), (f), (g)), (h)), _wj); \
        (d) = api_fma_add(_p1, _ss2); (b) = api_rotl32((b), 9); \
        (h) = SM3_P0(api_fma_add(_p2, _ss1)); (f) = api_rotl32((f), 19); \
    } while (0)
    #else
    #define SM3_ROUND_0_15(j, a, b, c, d, e, f, g, h, Tconst) do { \
        uint32_t _wj = W[(j) & 15]; \
        uint32_t _w1 = _wj ^ W[((j) + 4) & 15]; \
        uint32_t _a12 = api_rotl32((a), 12); \
        uint32_t _ss1 = api_rotl32(_a12 + (e) + (Tconst), 7); \
        uint32_t _ss2 = _ss1 ^ _a12; \
        uint32_t _p1 = api_fma_add(api_fma_add(api_sm3_lop3<0x96>((a), (b), (c)), (d)), _w1); \
        uint32_t _p2 = api_fma_add(api_fma_add(api_sm3_lop3<0x96>((e), (f), (g)), (h)), _wj); \
        (d) = api_fma_add(_p1, _ss2); (b) = api_rotl32((b), 9); \
        (h) = SM3_P0(api_fma_add(_p2, _ss1)); (f) = api_rotl32((f), 19); \
    } while (0)
    #define SM3_ROUND_16_63(j, a, b, c, d, e, f, g, h, Tconst) do { \
        uint32_t _wj = W[(j) & 15]; \
        uint32_t _w1 = _wj ^ W[((j) + 4) & 15]; \
        uint32_t _a12 = api_rotl32((a), 12); \
        uint32_t _ss1 = api_rotl32(_a12 + (e) + (Tconst), 7); \
        uint32_t _ss2 = _ss1 ^ _a12; \
        uint32_t _p1 = api_fma_add(api_fma_add(api_sm3_lop3<0xE8>((a), (b), (c)), (d)), _w1); \
        uint32_t _p2 = api_fma_add(api_fma_add(api_sm3_lop3<0xCA>((e), (f), (g)), (h)), _wj); \
        (d) = api_fma_add(_p1, _ss2); (b) = api_rotl32((b), 9); \
        (h) = SM3_P0(api_fma_add(_p2, _ss1)); (f) = api_rotl32((f), 19); \
    } while (0)
    #endif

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

    #pragma unroll
    for (int j = 0; j < 8; j += 4) {
        SM3_ROUND_0_15(j + 0, A, B, C, D, E, F, G, H, TJ[j + 0]);
        SM3_ROUND_0_15(j + 1, D, A, B, C, H, E, F, G, TJ[j + 1]);
        SM3_ROUND_0_15(j + 2, C, D, A, B, G, H, E, F, TJ[j + 2]);
        SM3_ROUND_0_15(j + 3, B, C, D, A, F, G, H, E, TJ[j + 3]);
    }
    SM3_ROUND_0_15(8, A, B, C, D, E, F, G, H, TJ[8]);
    SM3_ROUND_0_15(9, D, A, B, C, H, E, F, G, TJ[9]);
    SM3_EXPAND(16); SM3_ROUND_0_15(10, C, D, A, B, G, H, E, F, TJ[10]);
    SM3_EXPAND(17); SM3_ROUND_0_15(11, B, C, D, A, F, G, H, E, TJ[11]);
    SM3_EXPAND(18); SM3_ROUND_0_15(12, A, B, C, D, E, F, G, H, TJ[12]);
    SM3_EXPAND(19); SM3_ROUND_0_15(13, D, A, B, C, H, E, F, G, TJ[13]);
    SM3_EXPAND(20); SM3_ROUND_0_15(14, C, D, A, B, G, H, E, F, TJ[14]);
    SM3_EXPAND(21); SM3_ROUND_0_15(15, B, C, D, A, F, G, H, E, TJ[15]);

    #pragma unroll
    for (int j = 16; j < 60; j += 4) {
        SM3_EXPAND(j + 6); SM3_ROUND_16_63(j + 0, A, B, C, D, E, F, G, H, TJ[j + 0]);
        SM3_EXPAND(j + 7); SM3_ROUND_16_63(j + 1, D, A, B, C, H, E, F, G, TJ[j + 1]);
        SM3_EXPAND(j + 8); SM3_ROUND_16_63(j + 2, C, D, A, B, G, H, E, F, TJ[j + 2]);
        SM3_EXPAND(j + 9); SM3_ROUND_16_63(j + 3, B, C, D, A, F, G, H, E, TJ[j + 3]);
    }
    SM3_EXPAND(66); SM3_ROUND_16_63(60, A, B, C, D, E, F, G, H, TJ[60]);
    SM3_EXPAND(67); SM3_ROUND_16_63(61, D, A, B, C, H, E, F, G, TJ[61]);
    SM3_ROUND_16_63(62, C, D, A, B, G, H, E, F, TJ[62]);
    SM3_ROUND_16_63(63, B, C, D, A, F, G, H, E, TJ[63]);

    V0 ^= A; V1 ^= B; V2 ^= C; V3 ^= D;
    V4 ^= E; V5 ^= F; V6 ^= G; V7 ^= H;

    #undef SM3_P0
    #undef SM3_P1
    #undef SM3_EXPAND
    #undef SM3_ROUND_0_15
    #undef SM3_ROUND_16_63
}

__global__ __launch_bounds__(256, 4)
void k_sm3_api_full_msg_batch(const uint8_t* __restrict__ msgs,
                              const size_t* __restrict__ offsets,
                              const size_t* __restrict__ lengths,
                              uint8_t* __restrict__ out_digests,
                              size_t n_msgs) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = tid; idx < n_msgs; idx += stride) {
        size_t len = lengths[idx];
        const uint8_t* msg = (len > 0 && msgs) ? (msgs + offsets[idx]) : nullptr;

        uint32_t V0 = 0x7380166fu, V1 = 0x4914b2b9u, V2 = 0x172442d7u, V3 = 0xda8a0600u;
        uint32_t V4 = 0xa96f30bcu, V5 = 0x163138aau, V6 = 0xe38dee4du, V7 = 0xb0fb0e4eu;
        uint32_t W[16];
        size_t pos = 0;
        if (msg && (((uintptr_t)msg & 3u) == 0u)) {
            while (len - pos >= 64) {
                const uint32_t* wp = reinterpret_cast<const uint32_t*>(msg + pos);
                #pragma unroll
                for (int i = 0; i < 16; ++i) W[i] = api_bswap32(wp[i]);
                api_sm3_compress_reg(V0, V1, V2, V3, V4, V5, V6, V7, W);
                pos += 64;
            }
        } else {
            while (len - pos >= 64) {
                const uint8_t* p = msg + pos;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    W[i] = ((uint32_t)p[4*i] << 24) | ((uint32_t)p[4*i+1] << 16) |
                           ((uint32_t)p[4*i+2] << 8) | (uint32_t)p[4*i+3];
                }
                api_sm3_compress_reg(V0, V1, V2, V3, V4, V5, V6, V7, W);
                pos += 64;
            }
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
            api_sm3_compress_reg(V0, V1, V2, V3, V4, V5, V6, V7, W);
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
        api_sm3_compress_reg(V0, V1, V2, V3, V4, V5, V6, V7, W);

        uint4* dst4 = reinterpret_cast<uint4*>(out_digests) + idx * 2;
        __stcs(dst4 + 0, make_uint4(api_bswap32(V0), api_bswap32(V1), api_bswap32(V2), api_bswap32(V3)));
        __stcs(dst4 + 1, make_uint4(api_bswap32(V4), api_bswap32(V5), api_bswap32(V6), api_bswap32(V7)));
    }
}

Status validate_sm3_spans(const uint8_t* msgs, const size_t* offsets,
                          const size_t* lengths, uint8_t* digests32_out,
                          size_t n_msgs, size_t& max_end_out) {
    max_end_out = 0;
    if (!offsets || !lengths || !digests32_out) return Status::InvalidArg;
    if (n_msgs > SIZE_MAX / 32u || n_msgs > SIZE_MAX / sizeof(size_t)) return Status::Overflow;
    for (size_t i = 0; i < n_msgs; ++i) {
        if (lengths[i] >= (1ULL << 61)) return Status::Overflow;
        if (lengths[i] > 0) {
            if (!msgs) return Status::InvalidArg;
            if (offsets[i] > SIZE_MAX - lengths[i]) return Status::Overflow;
            size_t end = offsets[i] + lengths[i];
            if (end > max_end_out) max_end_out = end;
        }
    }
    return Status::Ok;
}

} // namespace

Status hash_messages_batch_async(GpuWorkspace& ws, const uint8_t* msgs, const size_t* offsets,
                                 const size_t* lengths, uint8_t* digests32_out, size_t n_msgs) {
    if (n_msgs == 0) return Status::Ok;
    if (!ws.is_valid()) return Status::NotAvailable;
    size_t max_end = 0;
    Status vst = validate_sm3_spans(msgs, offsets, lengths, digests32_out, n_msgs, max_end);
    if (vst != Status::Ok) return vst;

    auto* impl = ws.impl();
    const size_t off_bytes = n_msgs * sizeof(size_t);
    const size_t out_bytes = n_msgs * 32u;
    const size_t need = GpuWorkspace::Impl::align256(max_end)
                      + GpuWorkspace::Impl::align256(off_bytes) * 2u
                      + GpuWorkspace::Impl::align256(out_bytes);
    Status ast = impl->ensure_dev_arena(need);
    if (ast != Status::Ok) return ast;

    impl->begin_dev_frame();
    uint8_t* d_msgs = (max_end > 0) ? impl->bump_dev<uint8_t>(max_end) : nullptr;
    size_t*  d_off  = impl->bump_dev<size_t>(n_msgs);
    size_t*  d_len  = impl->bump_dev<size_t>(n_msgs);
    uint8_t* d_out  = impl->bump_dev<uint8_t>(out_bytes);
    cudaStream_t st = impl->stream;

    cudaError_t err = cudaSuccess;
    if (max_end > 0) {
        err = cudaMemcpyAsync(d_msgs, msgs, max_end, cudaMemcpyHostToDevice, st);
        if (err != cudaSuccess) { (void)cudaGetLastError(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }
    }
    err = cudaMemcpyAsync(d_off, offsets, off_bytes, cudaMemcpyHostToDevice, st);
    if (err != cudaSuccess) { (void)cudaGetLastError(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }
    err = cudaMemcpyAsync(d_len, lengths, off_bytes, cudaMemcpyHostToDevice, st);
    if (err != cudaSuccess) { (void)cudaGetLastError(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }

    int sms = query_gpu_hw_info().num_sms;
    size_t grid = std::min<size_t>((n_msgs + 255u) / 256u, (size_t)sms * 32u);
    if (grid == 0) grid = 1;
    k_sm3_api_full_msg_batch<<<(unsigned)grid, 256, 0, st>>>(d_msgs, d_off, d_len, d_out, n_msgs);
    err = cudaGetLastError();
    if (err != cudaSuccess) { impl->last_st = cuda_err_to_status(err); return impl->last_st; }

    err = cudaMemcpyAsync(digests32_out, d_out, out_bytes, cudaMemcpyDeviceToHost, st);
    if (err != cudaSuccess) { (void)cudaGetLastError(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }

    impl->last_st = Status::Ok;
    return Status::Ok;
}

Status hash_messages_batch(GpuWorkspace& ws, const uint8_t* msgs, const size_t* offsets,
                           const size_t* lengths, uint8_t* digests32_out, size_t n_msgs) {
    Status st = hash_messages_batch_async(ws, msgs, offsets, lengths, digests32_out, n_msgs);
    if (st != Status::Ok || n_msgs == 0) return st;
    return ws.synchronize();
}

bool hash_messages_batch_cuda(const uint8_t* msgs, const size_t* offsets,
                              const size_t* lengths, uint8_t* digests32_out, size_t n_msgs) {
    if (n_msgs == 0) return true;
    size_t max_end = 0;
    if (validate_sm3_spans(msgs, offsets, lengths, digests32_out, n_msgs, max_end) != Status::Ok) return false;
    CudaBuffer<uint8_t> d_msgs, d_out;
    CudaBuffer<size_t> d_off, d_len;
    if (max_end > 0) {
        GUOMI_CUDA_TRY(d_msgs.alloc(max_end));
        GUOMI_CUDA_TRY(cudaMemcpy(d_msgs.get(), msgs, max_end, cudaMemcpyHostToDevice));
    }
    GUOMI_CUDA_TRY(d_off.alloc(n_msgs));
    GUOMI_CUDA_TRY(d_len.alloc(n_msgs));
    GUOMI_CUDA_TRY(d_out.alloc(n_msgs * 32u));
    GUOMI_CUDA_TRY(cudaMemcpy(d_off.get(), offsets, n_msgs * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(cudaMemcpy(d_len.get(), lengths, n_msgs * sizeof(size_t), cudaMemcpyHostToDevice));
    int sms = query_gpu_hw_info().num_sms;
    size_t grid = std::min<size_t>((n_msgs + 255u) / 256u, (size_t)sms * 32u);
    if (grid == 0) grid = 1;
    k_sm3_api_full_msg_batch<<<(unsigned)grid, 256>>>(d_msgs.get(), d_off.get(), d_len.get(), d_out.get(), n_msgs);
    GUOMI_CUDA_TRY(cudaGetLastError());
    GUOMI_CUDA_TRY(cudaDeviceSynchronize());
    GUOMI_CUDA_TRY(cudaMemcpy(digests32_out, d_out.get(), n_msgs * 32u, cudaMemcpyDeviceToHost));
    return true;
}

} // namespace sm3
} // namespace guomi
