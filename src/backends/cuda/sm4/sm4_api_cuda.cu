#include "guomi_gpu/sm4.h"
#include "sm4_shared.cuh"
#include "sm4_bs32.cuh"
#include "core/bench_drivers.h"
#include "core/bench_utils.h"
#include "core/workspace_internal.h"
#include "core/cuda_host_transfer.h"
#include "core/cuda_duplex.h"
#include "sm4_host_blocks.h"
#ifdef OPENSMX_HAS_SM4_GCM_C90
#include "backends/cuda/sm4/sm4_gcm_c90.cuh"
#endif
#include <algorithm>
#include <initializer_list>
#include <cstdint>
#include <cstring>
#include <vector>
#include <thread>
#include <system_error>
#include <condition_variable>
#include <mutex>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDA_ARCH__)
#include <wmmintrin.h>
#define OPENSMX_SM4_HOST_PCLMUL 1
#endif

namespace guomi {
namespace sm4 {

// CPU workers must never dereference CUDA addresses. Keep pinned, managed
// and device buffers on the existing stream path. Propagate CUDA failures.
static cudaError_t host_access(bool& ready, cudaStream_t stream,
                               std::initializer_list<const void*> pointers) {
    ready = false;
    if (!host::supported()) return cudaSuccess;
    for (auto p : pointers) {
        if (!p) continue;
        cudaPointerAttributes attr{};
        const auto err = cudaPointerGetAttributes(&attr, p);
        if (err != cudaSuccess) return err;
        if (attr.type != cudaMemoryTypeUnregistered) return cudaSuccess;
    }
    const auto err = cudaStreamSynchronize(stream);
    ready = err == cudaSuccess;
    return err;
}

static bool separate_tag(const void* data, size_t bytes, const void* tag, size_t tag_len) {
    const auto a = reinterpret_cast<uintptr_t>(data);
    const auto b = reinterpret_cast<uintptr_t>(tag);
    return a > b ? a - b >= tag_len : b - a >= bytes;
}


namespace {

struct Sm4ApiRk { uint32_t rk[32]; };

__device__ __constant__ uint32_t DC_SM4_API_T0[256] = {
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

__device__ __forceinline__ uint32_t api_bswap32(uint32_t x) { return __byte_perm(x, 0u, 0x0123u); }

template<bool FULL128>
__global__ __launch_bounds__(512, 3)
void k_sm4_api_ctr_blocks(const uint4* __restrict__ in, uint4* __restrict__ out, Sm4ApiRk rk_arg,
                          uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint64_t n_blocks) {
    __shared__ __align__(16) uint32_t sT[256][32];
    int tid = threadIdx.x;
    #pragma unroll
    for (int i = tid; i < 256 * 8; i += 512) {
        const uint32_t v = DC_SM4_API_T0[i >> 3];
        reinterpret_cast<uint4*>(sT)[i] = make_uint4(v, v, v, v);
    }
    __syncthreads();
    int lane = tid & 31;
    uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + tid;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    auto T0BC = [&](uint32_t t) { return detail::lookup_sm4_0bc(t, sT, lane); };

    const uint64_t lo_init = ((uint64_t)c2 << 32) | (uint64_t)c3;
    const uint64_t hi_init = ((uint64_t)c0 << 32) | (uint64_t)c1;

    for (uint64_t base = gid; base < n_blocks; base += stride * 2) {
        uint64_t base2 = base + stride;
        uint32_t a0 = c0, a1 = c1, a2 = c2, a3 = c3;
        uint32_t b0 = c0, b1 = c1, b2 = c2, b3 = c3;
        if constexpr (FULL128) {
            uint64_t loA = lo_init + base;
            uint64_t hiA = hi_init + (loA < lo_init ? 1ULL : 0ULL);
            a0 = (uint32_t)(hiA >> 32); a1 = (uint32_t)hiA;
            a2 = (uint32_t)(loA >> 32); a3 = (uint32_t)loA;
            uint64_t loB = lo_init + base2;
            uint64_t hiB = hi_init + (loB < lo_init ? 1ULL : 0ULL);
            b0 = (uint32_t)(hiB >> 32); b1 = (uint32_t)hiB;
            b2 = (uint32_t)(loB >> 32); b3 = (uint32_t)loB;
        } else {
            a3 = c3 + (uint32_t)base;
            b3 = c3 + (uint32_t)base2;
        }
        #pragma unroll
        for (int r = 0; r < 32; r += 4) {
            uint32_t rk0 = rk_arg.rk[r], rk1 = rk_arg.rk[r+1], rk2 = rk_arg.rk[r+2], rk3 = rk_arg.rk[r+3];
            a0 ^= T0BC(a1 ^ a2 ^ a3 ^ rk0); b0 ^= T0BC(b1 ^ b2 ^ b3 ^ rk0);
            a1 ^= T0BC(a2 ^ a3 ^ a0 ^ rk1); b1 ^= T0BC(b2 ^ b3 ^ b0 ^ rk1);
            a2 ^= T0BC(a3 ^ a0 ^ a1 ^ rk2); b2 ^= T0BC(b3 ^ b0 ^ b1 ^ rk2);
            a3 ^= T0BC(a0 ^ a1 ^ a2 ^ rk3); b3 ^= T0BC(b0 ^ b1 ^ b2 ^ rk3);
        }
        uint4 p0 = __ldcs(in + base);
        __stcs(out + base, make_uint4(api_bswap32(a3) ^ p0.x, api_bswap32(a2) ^ p0.y, api_bswap32(a1) ^ p0.z, api_bswap32(a0) ^ p0.w));
        if (base2 < n_blocks) {
            uint4 p1 = __ldcs(in + base2);
            __stcs(out + base2, make_uint4(api_bswap32(b3) ^ p1.x, api_bswap32(b2) ^ p1.y, api_bswap32(b1) ^ p1.z, api_bswap32(b0) ^ p1.w));
        }
    }
}

__global__ __launch_bounds__(512, 3)
void k_sm4_api_ecb_blocks(const uint4* __restrict__ in, uint4* __restrict__ out, Sm4ApiRk rk_arg, uint64_t n_blocks) {
    __shared__ __align__(16) uint32_t sT[256][32];
    int tid = threadIdx.x;
    #pragma unroll
    for (int i = tid; i < 256 * 8; i += 512) {
        const uint32_t v = DC_SM4_API_T0[i >> 3];
        reinterpret_cast<uint4*>(sT)[i] = make_uint4(v, v, v, v);
    }
    __syncthreads();
    int lane = tid & 31;
    uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + tid;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    auto T0BC = [&](uint32_t t) { return detail::lookup_sm4_0bc(t, sT, lane); };

    for (uint64_t base = gid; base < n_blocks; base += stride * 2) {
        uint64_t base2 = base + stride;
        uint4 p0 = __ldcs(in + base);
        uint4 p1 = (base2 < n_blocks) ? __ldcs(in + base2) : make_uint4(0u, 0u, 0u, 0u);
        uint32_t a0 = api_bswap32(p0.x), a1 = api_bswap32(p0.y), a2 = api_bswap32(p0.z), a3 = api_bswap32(p0.w);
        uint32_t b0 = api_bswap32(p1.x), b1 = api_bswap32(p1.y), b2 = api_bswap32(p1.z), b3 = api_bswap32(p1.w);
        #pragma unroll
        for (int r = 0; r < 32; r += 4) {
            uint32_t rk0 = rk_arg.rk[r], rk1 = rk_arg.rk[r+1], rk2 = rk_arg.rk[r+2], rk3 = rk_arg.rk[r+3];
            a0 ^= T0BC(a1 ^ a2 ^ a3 ^ rk0); b0 ^= T0BC(b1 ^ b2 ^ b3 ^ rk0);
            a1 ^= T0BC(a2 ^ a3 ^ a0 ^ rk1); b1 ^= T0BC(b2 ^ b3 ^ b0 ^ rk1);
            a2 ^= T0BC(a3 ^ a0 ^ a1 ^ rk2); b2 ^= T0BC(b3 ^ b0 ^ b1 ^ rk2);
            a3 ^= T0BC(a0 ^ a1 ^ a2 ^ rk3); b3 ^= T0BC(b0 ^ b1 ^ b2 ^ rk3);
        }
        __stcs(out + base, make_uint4(api_bswap32(a3), api_bswap32(a2), api_bswap32(a1), api_bswap32(a0)));
        if (base2 < n_blocks) {
            __stcs(out + base2, make_uint4(api_bswap32(b3), api_bswap32(b2), api_bswap32(b1), api_bswap32(b0)));
        }
    }
}

static inline void ctr_read_u128_host(const uint8_t ctr[16], uint64_t& hi, uint64_t& lo) {
    hi = 0; lo = 0;
    for (int i = 0; i < 8; ++i) hi = (hi << 8) | (uint64_t)ctr[i];
    for (int i = 8; i < 16; ++i) lo = (lo << 8) | (uint64_t)ctr[i];
}

static inline bool ctr_add_blocks_host(uint8_t ctr[16], uint64_t delta, CtrMode mode) {
    if (mode == CtrMode::CTR32) {
        uint32_t c3 = ((uint32_t)ctr[12]<<24)|((uint32_t)ctr[13]<<16)|((uint32_t)ctr[14]<<8)|ctr[15];
        c3 += (uint32_t)delta;
        ctr[12] = (uint8_t)(c3 >> 24); ctr[13] = (uint8_t)(c3 >> 16);
        ctr[14] = (uint8_t)(c3 >> 8);  ctr[15] = (uint8_t)c3;
        return false;
    }
    uint64_t hi, lo;
    ctr_read_u128_host(ctr, hi, lo);
    uint64_t new_lo = lo + delta;
    uint64_t carry = (new_lo < lo) ? 1ULL : 0ULL;
    uint64_t new_hi = hi + carry;
    bool wrapped = (carry && new_hi < hi);
    for (int i = 7; i >= 0; --i) { ctr[i] = (uint8_t)(new_hi & 0xFFu); new_hi >>= 8; }
    for (int i = 15; i >= 8; --i) { ctr[i] = (uint8_t)(new_lo & 0xFFu); new_lo >>= 8; }
    return wrapped;
}

} // namespace

Status ctr_crypt(GpuWorkspace& ws, Sm4CtrState& st, const uint8_t* in, uint8_t* out,
                 size_t len_bytes, bool allow_ctr32_wrap) {
    if (len_bytes == 0) return Status::Ok;
    if (!in || !out || st.ks_used > 16) return Status::InvalidArg;
    if (!ws.is_valid()) return Status::NotAvailable;

    const size_t avail_buf = (size_t)(16u - st.ks_used);
    const size_t take = std::min(len_bytes, avail_buf);
    const size_t rem_after_buf = (len_bytes > avail_buf) ? (len_bytes - avail_buf) : 0u;
    const uint64_t full_blocks = (uint64_t)(rem_after_buf / 16u);
    const size_t tail = rem_after_buf % 16u;
    const uint64_t need_blocks = full_blocks + (tail ? 1ULL : 0ULL);

    if (need_blocks > 0) {
        if (st.mode == CtrMode::CTR32) {
            if (!allow_ctr32_wrap) {
                if (st.blocks_processed >= (1ULL << 32) || need_blocks > ((1ULL << 32) - st.blocks_processed))
                    return Status::Overflow;
            }
        } else {
            if (st.ctr128_wrapped) return Status::Overflow;
            uint64_t hi, lo;
            ctr_read_u128_host(st.ctr, hi, lo);
            if (hi == UINT64_MAX && (need_blocks - 1ULL) > (UINT64_MAX - lo))
                return Status::Overflow;
        }
    }

    Sm4CtrState next_st = st;
    SecureZeroGuard next_st_guard(&next_st, sizeof(next_st));
    uint8_t prefix_tmp[16] = {0};
    uint8_t tail_tmp[16]   = {0};
    SecureZeroGuard prefix_guard(prefix_tmp, sizeof(prefix_tmp));
    SecureZeroGuard tail_guard(tail_tmp, sizeof(tail_tmp));

    if (take > 0) {
        for (size_t i = 0; i < take; ++i) prefix_tmp[i] = in[i] ^ next_st.ks_buf[next_st.ks_used + i];
        next_st.ks_used += (uint32_t)take;
    }
    if (rem_after_buf == 0) {
        if (take > 0) std::memcpy(out, prefix_tmp, take);
        st = next_st;
        return Status::Ok;
    }

    Sm4ApiRk rk_arg{};
    SecureZeroGuard rk_guard(&rk_arg, sizeof(rk_arg));
    sm4_set_key_cpu(next_st.key, rk_arg.rk, false);

    size_t full_bytes = (size_t)full_blocks * 16u;
    auto* impl = ws.impl();
    cudaStream_t stream = impl->stream;
    uint4* d_in = nullptr;
    uint4* d_out = nullptr;

    if (full_blocks > 0) {
        if (full_bytes > SIZE_MAX / 2u - 512u) return Status::Overflow;
        Status ast = impl->ensure_dev_arena(GpuWorkspace::Impl::align256(full_bytes) * 2u);
        if (ast != Status::Ok) return ast;
        impl->begin_dev_frame();
        d_in  = impl->bump_dev<uint4>((size_t)full_blocks);
        d_out = impl->bump_dev<uint4>((size_t)full_blocks);

        cudaError_t err = cudaMemcpyAsync(d_in, in + take, full_bytes, cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) { (void)cudaGetLastError(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }

        uint32_t c0 = ((uint32_t)next_st.ctr[0]<<24)|((uint32_t)next_st.ctr[1]<<16)|((uint32_t)next_st.ctr[2]<<8)|next_st.ctr[3];
        uint32_t c1 = ((uint32_t)next_st.ctr[4]<<24)|((uint32_t)next_st.ctr[5]<<16)|((uint32_t)next_st.ctr[6]<<8)|next_st.ctr[7];
        uint32_t c2 = ((uint32_t)next_st.ctr[8]<<24)|((uint32_t)next_st.ctr[9]<<16)|((uint32_t)next_st.ctr[10]<<8)|next_st.ctr[11];
        uint32_t c3 = ((uint32_t)next_st.ctr[12]<<24)|((uint32_t)next_st.ctr[13]<<16)|((uint32_t)next_st.ctr[14]<<8)|next_st.ctr[15];
        int sms = query_gpu_hw_info().num_sms;
        uint64_t grid = std::min<uint64_t>((full_blocks + 1023u) / 1024u, (uint64_t)sms * 3u * 4u);
        if (grid == 0) grid = 1;
        if (next_st.mode == CtrMode::CTR128)
            k_sm4_api_ctr_blocks<true><<<(unsigned)grid, 512, 0, stream>>>(d_in, d_out, rk_arg, c0, c1, c2, c3, full_blocks);
        else
            k_sm4_api_ctr_blocks<false><<<(unsigned)grid, 512, 0, stream>>>(d_in, d_out, rk_arg, c0, c1, c2, c3, full_blocks);
        err = cudaGetLastError();
        if (err != cudaSuccess) { impl->last_st = cuda_err_to_status(err); return impl->last_st; }
        err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) { (void)cudaGetLastError(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }
        if (ctr_add_blocks_host(next_st.ctr, full_blocks, next_st.mode)) next_st.ctr128_wrapped = true;
        next_st.blocks_processed += full_blocks;
    }

    if (tail > 0) {
        sm4_ecb_block_cpu(next_st.ctr, next_st.ks_buf, rk_arg.rk);
        if (ctr_add_blocks_host(next_st.ctr, 1ULL, next_st.mode)) next_st.ctr128_wrapped = true;
        next_st.blocks_processed += 1ULL;
        for (size_t i = 0; i < tail; ++i) tail_tmp[i] = in[take + full_bytes + i] ^ next_st.ks_buf[i];
        next_st.ks_used = (uint32_t)tail;
    }

    if (full_blocks > 0) {
        cudaError_t err = cudaMemcpyAsync(out + take, d_out, full_bytes, cudaMemcpyDeviceToHost, stream);
        if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) { (void)cudaGetLastError(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }
    }
    if (take > 0) std::memcpy(out, prefix_tmp, take);
    if (tail > 0) std::memcpy(out + take + full_bytes, tail_tmp, tail);
    st = next_st;
    impl->last_st = Status::Ok;
    return Status::Ok;
}

Status ecb_crypt_async(GpuWorkspace& ws, const uint8_t key[16], const uint8_t* in, uint8_t* out,
                       size_t len_bytes, bool decrypt) {
    if (len_bytes == 0) return Status::Ok;
    if (!key || !in || !out || (len_bytes % 16u) != 0) return Status::InvalidArg;
    if (!ws.is_valid()) return Status::NotAvailable;
    if (len_bytes > SIZE_MAX / 2u - 512u) return Status::Overflow;

    Sm4ApiRk rk_arg{};
    SecureZeroGuard rk_guard(&rk_arg, sizeof(rk_arg));
    sm4_set_key_cpu(key, rk_arg.rk, decrypt);
    uint64_t n_blocks = len_bytes / 16u;

    auto* impl = ws.impl();
    Status ast = impl->ensure_dev_arena(GpuWorkspace::Impl::align256(len_bytes) * 2u);
    if (ast != Status::Ok) return ast;
    impl->begin_dev_frame();
    uint4* d_in  = impl->bump_dev<uint4>((size_t)n_blocks);
    uint4* d_out = impl->bump_dev<uint4>((size_t)n_blocks);
    cudaStream_t stream = impl->stream;

    cudaError_t err = cudaMemcpyAsync(d_in, in, len_bytes, cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) { (void)cudaGetLastError(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }
    int sms = query_gpu_hw_info().num_sms;
    uint64_t grid = std::min<uint64_t>((n_blocks + 1023u) / 1024u, (uint64_t)sms * 3u * 4u);
    if (grid == 0) grid = 1;
    k_sm4_api_ecb_blocks<<<(unsigned)grid, 512, 0, stream>>>(d_in, d_out, rk_arg, n_blocks);
    err = cudaGetLastError();
    if (err != cudaSuccess) { impl->last_st = cuda_err_to_status(err); return impl->last_st; }
    err = cudaMemcpyAsync(out, d_out, len_bytes, cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) { (void)cudaGetLastError(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }
    impl->last_st = Status::Ok;
    return Status::Ok;
}

Status ecb_crypt(GpuWorkspace& ws, const uint8_t key[16], const uint8_t* in, uint8_t* out,
                 size_t len_bytes, bool decrypt) {
    Status st = ecb_crypt_async(ws, key, in, out, len_bytes, decrypt);
    if (st != Status::Ok || len_bytes == 0) return st;
    return ws.synchronize();
}

bool sm4_ctr_crypt_cuda(Sm4CtrState& st, const uint8_t* in, uint8_t* out,
                        size_t len_bytes, bool allow_ctr32_wrap) {
    if (len_bytes == 0) return true;
    if (!in || !out || st.ks_used > 16) return false;
    const size_t avail_buf = (size_t)(16u - st.ks_used);
    const size_t take = std::min(len_bytes, avail_buf);
    const size_t rem_after_buf = (len_bytes > avail_buf) ? (len_bytes - avail_buf) : 0u;
    const uint64_t full_blocks = (uint64_t)(rem_after_buf / 16u);
    const size_t tail = rem_after_buf % 16u;
    const uint64_t need_blocks = full_blocks + (tail ? 1ULL : 0ULL);

    if (need_blocks > 0) {
        if (st.mode == CtrMode::CTR32) {
            if (!allow_ctr32_wrap) {
                if (st.blocks_processed >= (1ULL << 32) || need_blocks > ((1ULL << 32) - st.blocks_processed))
                    return false;
            }
        } else {
            if (st.ctr128_wrapped) return false;
            uint64_t hi, lo;
            ctr_read_u128_host(st.ctr, hi, lo);
            if (hi == UINT64_MAX && (need_blocks - 1ULL) > (UINT64_MAX - lo))
                return false;
        }
    }

    Sm4CtrState next_st = st;
    SecureZeroGuard next_st_guard(&next_st, sizeof(next_st));
    uint8_t prefix_tmp[16] = {0};
    uint8_t tail_tmp[16]   = {0};
    SecureZeroGuard prefix_guard(prefix_tmp, sizeof(prefix_tmp));
    SecureZeroGuard tail_guard(tail_tmp, sizeof(tail_tmp));

    if (take > 0) {
        for (size_t i = 0; i < take; ++i) prefix_tmp[i] = in[i] ^ next_st.ks_buf[next_st.ks_used + i];
        next_st.ks_used += (uint32_t)take;
    }
    if (rem_after_buf == 0) {
        if (take > 0) std::memcpy(out, prefix_tmp, take);
        st = next_st;
        return true;
    }

    Sm4ApiRk rk_arg{};
    SecureZeroGuard rk_guard(&rk_arg, sizeof(rk_arg));
    sm4_set_key_cpu(next_st.key, rk_arg.rk, false);

    size_t full_bytes = (size_t)full_blocks * 16u;
    cuda_detail::HostTransfer stage;
    host::Suffix suffix;
    size_t gpu_bytes = full_bytes;
    CudaBuffer<uint4> d_in, d_out;
    if (full_blocks > 0) {
        uint32_t c0 = ((uint32_t)next_st.ctr[0]<<24)|((uint32_t)next_st.ctr[1]<<16)|((uint32_t)next_st.ctr[2]<<8)|next_st.ctr[3];
        uint32_t c1 = ((uint32_t)next_st.ctr[4]<<24)|((uint32_t)next_st.ctr[5]<<16)|((uint32_t)next_st.ctr[6]<<8)|next_st.ctr[7];
        uint32_t c2 = ((uint32_t)next_st.ctr[8]<<24)|((uint32_t)next_st.ctr[9]<<16)|((uint32_t)next_st.ctr[10]<<8)|next_st.ctr[11];
        uint32_t c3 = ((uint32_t)next_st.ctr[12]<<24)|((uint32_t)next_st.ctr[13]<<16)|((uint32_t)next_st.ctr[14]<<8)|next_st.ctr[15];
        const uintptr_t src = reinterpret_cast<uintptr_t>(in);
        const uintptr_t dst = reinterpret_cast<uintptr_t>(out);
        if ((src > dst ? src - dst : dst - src) >= len_bytes) {
            bool ready = false;
            if (full_bytes >= (32u << 20))
                GUOMI_CUDA_TRY(host_access(ready, nullptr, {in + take, out + take}));
            // The host counter increments the low word. Leave a carry
            // into the high 96 bits on the full-width device path.
            if (ready && (next_st.mode == CtrMode::CTR32 ||
                                    full_blocks - 1 <= UINT32_MAX - c3))
                gpu_bytes = suffix.prepare(in + take, out + take, full_bytes, rk_arg.rk,
                                           {c0, c1, c2, c3}, host::Mode::Ctr);
            if (!suffix.parts)
                GUOMI_CUDA_TRY(stage.init(in + take, full_bytes, out + take));
        }
        const size_t gpu_blocks = gpu_bytes / 16;
        if (d_in.alloc(gpu_blocks) != cudaSuccess || d_out.alloc(gpu_blocks) != cudaSuccess)
            return false;
        if (stage.active()) {
            GUOMI_CUDA_TRY(cudaStreamSynchronize(nullptr));
            GUOMI_CUDA_TRY(stage.send(d_in.get(), in + take, gpu_bytes, nullptr));
        } else {
            GUOMI_CUDA_TRY(cudaMemcpy(d_in.get(), in + take, gpu_bytes, cudaMemcpyHostToDevice));
        }
        int sms = query_gpu_hw_info().num_sms;
        uint64_t grid = std::min<uint64_t>((gpu_blocks + 1023u) / 1024u, (uint64_t)sms * 3u * 4u);
        if (grid == 0) grid = 1;
        if (next_st.mode == CtrMode::CTR128)
            k_sm4_api_ctr_blocks<true><<<(unsigned)grid, 512>>>(d_in.get(), d_out.get(), rk_arg, c0, c1, c2, c3, gpu_blocks);
        else
            k_sm4_api_ctr_blocks<false><<<(unsigned)grid, 512>>>(d_in.get(), d_out.get(), rk_arg, c0, c1, c2, c3, gpu_blocks);
        GUOMI_CUDA_TRY(cudaGetLastError());
        GUOMI_CUDA_TRY(cudaDeviceSynchronize());
        if (ctr_add_blocks_host(next_st.ctr, full_blocks, next_st.mode)) next_st.ctr128_wrapped = true;
        next_st.blocks_processed += full_blocks;
    }
    if (tail > 0) {
        sm4_ecb_block_cpu(next_st.ctr, next_st.ks_buf, rk_arg.rk);
        if (ctr_add_blocks_host(next_st.ctr, 1ULL, next_st.mode)) next_st.ctr128_wrapped = true;
        next_st.blocks_processed += 1ULL;
        for (size_t i = 0; i < tail; ++i) tail_tmp[i] = in[take + full_bytes + i] ^ next_st.ks_buf[i];
        next_st.ks_used = (uint32_t)tail;
    }
    if (full_blocks > 0) {
        if (suffix.parts) {
            // Start writing the host suffix only after the first successful
            // download. Preserve CTR state on any failed transfer.
            auto* p = reinterpret_cast<const uint8_t*>(d_out.get());
            GUOMI_CUDA_TRY(cudaMemcpy(out + take, p, 4096, cudaMemcpyDeviceToHost));
            suffix.start(host::Mode::Ctr);
            GUOMI_CUDA_TRY(cudaMemcpy(out + take + 4096, p + 4096, gpu_bytes - 4096, cudaMemcpyDeviceToHost));
        } else if (stage.active()) {
            GUOMI_CUDA_TRY(stage.receive(out + take, d_out.get(), full_bytes, nullptr));
        } else {
            GUOMI_CUDA_TRY(cudaMemcpy(out + take, d_out.get(), full_bytes, cudaMemcpyDeviceToHost));
        }
    }
    suffix.finish();
    if (take > 0) std::memcpy(out, prefix_tmp, take);
    if (tail > 0) std::memcpy(out + take + full_bytes, tail_tmp, tail);
    st = next_st;
    return true;
}

namespace {

// Stream only independently releasable output on disjoint buffers. The
// pageable fallback drains completed chunks on a separate host thread.
// CTR and single-message GCM decryption retain their atomic output paths.
constexpr size_t COPY_CHUNK_BYTES = 2u << 20;
static bool can_stream_output(const uint8_t* src, const uint8_t* dst, size_t bytes) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(src);
    const uintptr_t b = reinterpret_cast<uintptr_t>(dst);
    return bytes >= (32u << 20) && (a > b ? a - b : b - a) >= bytes;
}

template<class Transform>
static cudaError_t sm4_stream_chunks(const uint8_t* src, uint8_t* dst, uint4* d_src, uint4* d_dst,
                                      size_t bytes, cudaStream_t stream, Transform transform) {
    bool used = false;
    const auto duplex = cuda_detail::duplex_chunks(src, dst, d_src, d_dst, bytes, 16u,
                                                   COPY_CHUNK_BYTES, stream, transform, used);
    if (used || duplex != cudaSuccess) return duplex;
    int device = 0;
    cudaError_t err = cudaGetDevice(&device);
    if (err != cudaSuccess) return err;
    cudaStream_t output = nullptr;
    err = cudaStreamCreateWithFlags(&output, cudaStreamNonBlocking);
    if (err != cudaSuccess) return err;

    std::mutex mutex;
    std::condition_variable pending;
    size_t ready = 0;
    bool stop = false;
    bool use_caller = true;
    cudaError_t result = cudaSuccess;
    auto download = [&] {
        // A custom driver context may not be current on the new thread.
        // In that case leave the copies to the original calling context.
        unsigned flags = 0;
        if (cudaSetDevice(device) != cudaSuccess || cudaStreamGetFlags(output, &flags) != cudaSuccess)
            return;
        use_caller = false;
        for (size_t off = 0; off < bytes && result == cudaSuccess; off += COPY_CHUNK_BYTES) {
            std::unique_lock<std::mutex> lock(mutex);
            pending.wait(lock, [&] { return ready > off || stop; });
            if (stop) break;
            lock.unlock();
            result = cudaMemcpyAsync(dst + off, d_dst + off / 16, std::min(bytes - off, COPY_CHUNK_BYTES),
                                     cudaMemcpyDeviceToHost, output);
        }
    };
    std::thread worker;
    try {
        worker = std::thread(download);
    } catch (const std::system_error&) {
        // Thread resources exhausted. Download the complete result on the calling thread.
    }
    for (size_t off = 0; off < bytes && err == cudaSuccess; off += COPY_CHUNK_BYTES) {
        const size_t n = std::min(bytes - off, COPY_CHUNK_BYTES);
        err = cudaMemcpyAsync(d_src + off / 16, src + off, n, cudaMemcpyHostToDevice, stream);
        if (err == cudaSuccess) err = transform(off / 16, n / 16, off / COPY_CHUNK_BYTES);
        if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
        if (err == cudaSuccess && worker.joinable()) {
            // The input stream has completed this entire chunk, including its kernel.
            { std::lock_guard<std::mutex> lock(mutex); ready = off + n; }
            pending.notify_one();
        }
    }
    if (err != cudaSuccess) {
        { std::lock_guard<std::mutex> lock(mutex); stop = true; }
        pending.notify_one();
        (void)cudaStreamSynchronize(stream);
    }
    if (worker.joinable()) worker.join();
    if (use_caller && err == cudaSuccess)
        result = cudaMemcpyAsync(dst, d_dst, bytes, cudaMemcpyDeviceToHost, output);
    const cudaError_t done = cudaStreamSynchronize(output);
    (void)cudaStreamDestroy(output);
    if (err != cudaSuccess) return err;
    return result != cudaSuccess ? result : done;
}
}  // namespace

bool sm4_ecb_crypt_cuda(const uint8_t key[16], const uint8_t* in, uint8_t* out,
                        size_t len_bytes, bool decrypt) {
    if (len_bytes == 0) return true;
    if (!key || !in || !out || (len_bytes % 16u) != 0) return false;
    Sm4ApiRk rk_arg{};
    SecureZeroGuard rk_guard(&rk_arg, sizeof(rk_arg));
    sm4_set_key_cpu(key, rk_arg.rk, decrypt);
    const bool disjoint = can_stream_output(in, out, len_bytes);
    host::Suffix suffix;
    bool ready = false;
    if (disjoint) GUOMI_CUDA_TRY(host_access(ready, nullptr, {in, out}));
    if (ready)
        len_bytes = suffix.prepare(in, out, len_bytes, rk_arg.rk, {}, host::Mode::Ecb);
    uint64_t n_blocks = len_bytes / 16u;
    CudaBuffer<uint4> d_in, d_out;
    GUOMI_CUDA_TRY(d_in.alloc((size_t)n_blocks));
    GUOMI_CUDA_TRY(d_out.alloc((size_t)n_blocks));
    const unsigned max_grid = (unsigned)query_gpu_hw_info().num_sms * 12u;
    auto launch = [&](size_t start, size_t count, cudaStream_t stream) {
        const unsigned grid = (unsigned)std::min<size_t>((count + 1023u) / 1024u, max_grid);
        k_sm4_api_ecb_blocks<<<std::max(1u, grid), 512, 0, stream>>>(
            d_in.get() + start, d_out.get() + start, rk_arg, count);
        return cudaGetLastError();
    };
    suffix.start(host::Mode::Ecb);
    if (disjoint && !suffix.parts) {
        cudaStream_t stream = nullptr;
        GUOMI_CUDA_TRY(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        const cudaError_t err = sm4_stream_chunks(in, out, d_in.get(), d_out.get(), len_bytes, stream,
            [&](size_t first, size_t count, size_t) { return launch(first, count, stream); });
        (void)cudaStreamDestroy(stream);
        return err == cudaSuccess;
    }
    GUOMI_CUDA_TRY(cudaMemcpy(d_in.get(), in, len_bytes, cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(launch(0, n_blocks, nullptr));
    GUOMI_CUDA_TRY(cudaDeviceSynchronize());
    GUOMI_CUDA_TRY(cudaMemcpy(out, d_out.get(), len_bytes, cudaMemcpyDeviceToHost));
    return true;
}

// ============================================================================
// SM4-GCM (GB/T 17964-2021 / NIST SP 800-38D / RFC 8998 / GB/T 33560-2026)
// ============================================================================
namespace {

static inline bool gcm_api_valid_tag_len(size_t tag_len) noexcept {
    return tag_len == 16u || tag_len == 15u || tag_len == 14u || tag_len == 13u ||
           tag_len == 12u || tag_len == 8u  || tag_len == 4u;
}

static constexpr uint64_t GCM_API_MAX_PAYLOAD_BYTES = (1ULL << 36) - 32ULL;

// Slab layout in GpuWorkspace::Impl::sm4_gcm_dev (per-key cached, multi-stream safe):
//   [0 .. 8447]     : ulonglong2 H_pows_rev[513]   (8,208 B, 256-aligned to 8,448 B)
//   [8448 .. 12543] : uint32_t   U_MASK[32][32]    (4,096 B = 4 KiB BS32 folded round-key masks)
//   [12544 .. 78079]: uint4      M_H64[16][256]    (65,536 B = 64 KiB AoS uint4 byte table for H^64)
static constexpr size_t GCM_HPOWS_OFFSET = 0u;
static constexpr size_t GCM_UMASK_OFFSET = 8448u;
static constexpr size_t GCM_MH64_OFFSET  = 12544u;
static constexpr size_t GCM_SLAB_BYTES   = GCM_MH64_OFFSET + 65536u; // 78,080 B (76.25 KiB)

__device__ __constant__ uint32_t DC_SM4_CK[32] = {
    0x00070e15u,0x1c232a31u,0x383f464du,0x545b6269u,0x70777e85u,0x8c939aa1u,0xa8afb6bdu,0xc4cbd2d9u,
    0xe0e7eef5u,0xfc030a11u,0x181f262du,0x343b4249u,0x50575e65u,0x6c737a81u,0x888f969du,0xa4abb2b9u,
    0xc0c7ced5u,0xdce3eaf1u,0xf8ff060du,0x141b2229u,0x30373e45u,0x4c535a61u,0x686f767du,0x848b9299u,
    0xa0a7aeb5u,0xbcc3cad1u,0xd8dfe6edu,0xf4fb0209u,0x10171e25u,0x2c333a41u,0x484f565du,0x646b7279u
};

// ----------------------------------------------------------------------------
// Constant-Time 3-Bit-Spaced Karatsuba GF(2^128) Multiplication in LSB-first Bit-Reversed Domain
// (9x single-cycle 32-bit IMAD per clmul16 -> 27 IMAD/clmul32, 0 overflow, +27% faster than 4-bit!)
// ----------------------------------------------------------------------------
template<uint32_t LUT>
__device__ __forceinline__ uint32_t gcm_lop3(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(r) : "r"(a), "r"(b), "r"(c), "n"(LUT));
    return r;
}

__device__ __forceinline__ uint32_t gcm_clmul16_3b(uint32_t a, uint32_t b) {
    const uint32_t a0 = a & 0x9249u, a1 = a & 0x2492u, a2 = a & 0x4924u;
    const uint32_t b0 = b & 0x9249u, b1 = b & 0x2492u, b2 = b & 0x4924u;
    const uint32_t r0 = gcm_lop3<0x96>(a0 * b0, a1 * b2, a2 * b1);
    const uint32_t r1 = gcm_lop3<0x96>(a0 * b1, a1 * b0, a2 * b2);
    const uint32_t r2 = gcm_lop3<0x96>(a0 * b2, a1 * b1, a2 * b0);
    // The three masks partition all bits. Select between products with two
    // LOP3s (0xe2 chooses a for each set bit of b and c otherwise).
    const uint32_t r12 = gcm_lop3<0xE2>(r1, 0x92492492u, r2);
    return gcm_lop3<0xE2>(r0, 0x49249249u, r12);
}

__device__ __forceinline__ uint64_t gcm_clmul32(uint32_t a, uint32_t b) {
    const uint32_t al = a & 0xFFFFu, ah = a >> 16;
    const uint32_t bl = b & 0xFFFFu, bh = b >> 16;
    const uint32_t p0 = gcm_clmul16_3b(al, bl);
    const uint32_t p2 = gcm_clmul16_3b(ah, bh);
    const uint32_t p1 = gcm_lop3<0x96>(gcm_clmul16_3b(al ^ ah, bl ^ bh), p0, p2);
    return ((uint64_t)(p2 ^ (p1 >> 16)) << 32) | (uint64_t)(p0 ^ (p1 << 16));
}

__device__ __forceinline__ ulonglong2 gcm_clmul64(uint64_t a, uint64_t b) {
    const uint32_t al = (uint32_t)a, ah = (uint32_t)(a >> 32);
    const uint32_t bl = (uint32_t)b, bh = (uint32_t)(b >> 32);
    const uint64_t p0 = gcm_clmul32(al, bl);
    const uint64_t p2 = gcm_clmul32(ah, bh);
    const uint64_t p1 = gcm_clmul32(al ^ ah, bl ^ bh) ^ p0 ^ p2;
    ulonglong2 out;
    out.x = p0 ^ (p1 << 32);
    out.y = p2 ^ (p1 >> 32);
    return out;
}

__device__ __forceinline__ ulonglong2 gf128_reduce_rev(uint64_t c0, uint64_t c1, uint64_t c2, uint64_t c3) {
    c2 ^= (c3 >> 57) ^ (c3 >> 62) ^ (c3 >> 63);
    c1 ^= c3 ^ (c3 << 1) ^ (c3 << 2) ^ (c3 << 7);
    c1 ^= (c2 >> 57) ^ (c2 >> 62) ^ (c2 >> 63);
    c0 ^= c2 ^ (c2 << 1) ^ (c2 << 2) ^ (c2 << 7);
    return make_ulonglong2(c0, c1);
}

// In GF(2), squaring doubles each monomial degree. Expand the bits of
// each 32-bit limb into the even positions and reuse the product reduction.
__device__ __forceinline__ uint64_t gcm_square32(uint32_t x) {
    auto expand = [](uint32_t a) {
        a = (a | (a << 4)) & 0x0f0f0f0fu;
        a = (a | (a << 2)) & 0x33333333u;
        return (a | (a << 1)) & 0x55555555u;
    };
    uint32_t lo = expand(__byte_perm(x, 0u, 0x4140u));
    uint32_t hi = expand(__byte_perm(x, 0u, 0x4342u));
    return (uint64_t)lo | ((uint64_t)hi << 32);
}

__device__ __forceinline__ ulonglong2 gcm_square_rev(ulonglong2 h) {
    return gf128_reduce_rev(gcm_square32((uint32_t)h.x), gcm_square32((uint32_t)(h.x >> 32)),
                            gcm_square32((uint32_t)h.y), gcm_square32((uint32_t)(h.y >> 32)));
}

// Multiply a_rev * b_rev in GF(2^128) = F2[x]/(x^128 + x^7 + x^2 + x + 1).
// Representation: .x = degrees 0..63 (LSB-first), .y = degrees 64..127 (LSB-first).
__device__ __forceinline__ ulonglong2 gf128_mul_rev(ulonglong2 a, ulonglong2 b) {
    ulonglong2 p0 = gcm_clmul64(a.x, b.x);
    ulonglong2 p2 = gcm_clmul64(a.y, b.y);
    ulonglong2 p1 = gcm_clmul64(a.x ^ a.y, b.x ^ b.y);
    p1.x ^= p0.x ^ p2.x;
    p1.y ^= p0.y ^ p2.y;
    return gf128_reduce_rev(p0.x, p0.y ^ p1.x, p2.x ^ p1.y, p2.y);
}

// 2-way delayed-reduction GF(2^128): reduce(a0*h2 ^ a1*h1) — 0-spill __noinline__ helper for batched AEAD!
__device__ __noinline__ ulonglong2 gf128_mul_2x_rev(ulonglong2 a0, ulonglong2 h2,
                                                    ulonglong2 a1, ulonglong2 h1) {
    ulonglong2 p0 = gcm_clmul64(a0.x, h2.x);
    ulonglong2 p2 = gcm_clmul64(a0.y, h2.y);
    ulonglong2 p1 = gcm_clmul64(a0.x ^ a0.y, h2.x ^ h2.y);
    p1.x ^= p0.x ^ p2.x; p1.y ^= p0.y ^ p2.y;
    uint64_t c0 = p0.x, c1 = p0.y ^ p1.x, c2 = p2.x ^ p1.y, c3 = p2.y;

    ulonglong2 q0 = gcm_clmul64(a1.x, h1.x);
    ulonglong2 q2 = gcm_clmul64(a1.y, h1.y);
    ulonglong2 q1 = gcm_clmul64(a1.x ^ a1.y, h1.x ^ h1.y);
    q1.x ^= q0.x ^ q2.x; q1.y ^= q0.y ^ q2.y;
    c0 ^= q0.x; c1 ^= q0.y ^ q1.x; c2 ^= q2.x ^ q1.y; c3 ^= q2.y;
    return gf128_reduce_rev(c0, c1, c2, c3);
}

// Convert little-endian memory uint4 (bytes 0..15) <-> LSB-first bit-reversed GF(2^128)
__device__ __forceinline__ ulonglong2 uint4_le_to_rev(uint4 v) {
    uint32_t w0 = api_bswap32(v.x), w1 = api_bswap32(v.y);
    uint32_t w2 = api_bswap32(v.z), w3 = api_bswap32(v.w);
    uint64_t rlo = ((uint64_t)__brev(w1) << 32) | (uint64_t)__brev(w0);
    uint64_t rhi = ((uint64_t)__brev(w3) << 32) | (uint64_t)__brev(w2);
    return make_ulonglong2(rlo, rhi);
}

__device__ __forceinline__ uint4 rev_to_uint4_le(ulonglong2 r) {
    uint32_t w0 = __brev((uint32_t)r.x);
    uint32_t w1 = __brev((uint32_t)(r.x >> 32));
    uint32_t w2 = __brev((uint32_t)r.y);
    uint32_t w3 = __brev((uint32_t)(r.y >> 32));
    return make_uint4(api_bswap32(w0), api_bswap32(w1), api_bswap32(w2), api_bswap32(w3));
}

__device__ __forceinline__ ulonglong2 be_words_to_rev(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
    uint64_t rlo = ((uint64_t)__brev(w1) << 32) | (uint64_t)__brev(w0);
    uint64_t rhi = ((uint64_t)__brev(w3) << 32) | (uint64_t)__brev(w2);
    return make_ulonglong2(rlo, rhi);
}

// Build H_pows_rev[0..512], BS32 U_MASK[32][32], and 64 KiB AoS uint4 M_H64[16][256] on GPU (< 5 us).
__global__ void k_sm4_gcm_build_tables(uint4 h_le, Sm4ApiRk rk_arg, uint8_t* __restrict__ slab) {
    ulonglong2* h_pows = reinterpret_cast<ulonglong2*>(slab + GCM_HPOWS_OFFSET);
    uint32_t*   u_mask = reinterpret_cast<uint32_t*>(slab + GCM_UMASK_OFFSET);
    uint4*      m_h64  = reinterpret_cast<uint4*>(slab + GCM_MH64_OFFSET);
    __shared__ ulonglong2 s_h16[17];
    __shared__ ulonglong2 s_hstep[33];    // H^(16*k) for k=0..32
    __shared__ uint4      s_basis[16][8]; // (bit b of byte pos) * H^64 in LE uint4

    int tid = threadIdx.x;
    if (tid == 0) {
        ulonglong2 one = make_ulonglong2(1ULL, 0ULL);
        ulonglong2 h1  = uint4_le_to_rev(h_le);
        s_h16[0] = one;
        for (int i = 1; i <= 16; ++i) s_h16[i] = gf128_mul_rev(s_h16[i - 1], h1);
        s_hstep[0] = one;
        for (int k = 1; k <= 32; ++k) s_hstep[k] = gf128_mul_rev(s_hstep[k - 1], s_h16[16]);
        h_pows[0] = one;
    }
    // Parallel build BS32 U_MASK[32][32] (128 threads = 32 rounds x 4 bytes)
    if (tid < 128) {
        int r = tid >> 2;
        int byte_idx = tid & 3;
        uint8_t rb = (uint8_t)(rk_arg.rk[r] >> (byte_idx * 8));
        uint8_t r0=(rb>>0)&1u, r1=(rb>>1)&1u, r2=(rb>>2)&1u, r3=(rb>>3)&1u;
        uint8_t r4=(rb>>4)&1u, r5=(rb>>5)&1u, r6=(rb>>6)&1u, r7=(rb>>7)&1u;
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
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            u_mask[r * 32 + byte_idx * 8 + j] = opt[j] ? 0xFFFFFFFFu : 0u;
    }
    __syncthreads();

    // Parallel fill H_pows[1..512]: 256 threads x 2 powers each
    {
        int p1 = tid + 1;
        h_pows[p1] = gf128_mul_rev(s_hstep[p1 >> 4], s_h16[p1 & 15]);
        int p2 = tid + 257;
        h_pows[p2] = gf128_mul_rev(s_hstep[p2 >> 4], s_h16[p2 & 15]);
    }
    __syncthreads();

    // Parallel compute 128 basis elements (16 byte positions x 8 bits) * H^64
    if (tid < 128) {
        int pos = tid >> 3;
        int bit = tid & 7;
        uint32_t w[4] = {0u, 0u, 0u, 0u};
        int word_idx = pos >> 2;
        int byte_in_word = pos & 3;
        w[word_idx] = (1u << bit) << (24 - 8 * byte_in_word);
        ulonglong2 x_rev = be_words_to_rev(w[0], w[1], w[2], w[3]);
        ulonglong2 prod  = gf128_mul_rev(x_rev, h_pows[64]);
        s_basis[pos][bit] = rev_to_uint4_le(prod);
    }
    __syncthreads();

    // Parallel fill AoS uint4 M_H64[16][256] (64 KiB, optimal LDS.128 layout)
    int val = tid;
    #pragma unroll
    for (int pos = 0; pos < 16; ++pos) {
        uint4 acc = make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (int bit = 0; bit < 8; ++bit) {
            if (val & (1 << bit)) {
                uint4 b = s_basis[pos][bit];
                acc.x ^= b.x; acc.y ^= b.y; acc.z ^= b.z; acc.w ^= b.w;
            }
        }
        m_h64[pos * 256 + val] = acc;
    }
}

// Offset-folded AoS uint4 GHASH multiplication by H^64 (16 LDS.128 + 32 LOP3, all offsets fit in imm16!)
__device__ __forceinline__ uint4 gcm_mul_h64_u4(uint4 x, const uint4* __restrict__ sM0, const uint4* __restrict__ sM1) {
    uint4 a = sM0[0 * 256 + (x.x & 255u)];
    uint4 b = sM0[1 * 256 + ((x.x >> 8) & 255u)];
    uint32_t o0 = a.x ^ b.x, o1 = a.y ^ b.y, o2 = a.z ^ b.z, o3 = a.w ^ b.w;
    #define GCM_BP4(tbl, pA, bA, pB, bB) do { \
        uint4 u = (tbl)[(pA) * 256 + (bA)]; uint4 v = (tbl)[(pB) * 256 + (bB)]; \
        o0 = gcm_lop3<0x96>(o0, u.x, v.x); o1 = gcm_lop3<0x96>(o1, u.y, v.y); \
        o2 = gcm_lop3<0x96>(o2, u.z, v.z); o3 = gcm_lop3<0x96>(o3, u.w, v.w); \
    } while (0)
    GCM_BP4(sM0, 2, (x.x >> 16) & 255u, 3, x.x >> 24);
    GCM_BP4(sM0, 4,  x.y        & 255u, 5, (x.y >> 8) & 255u);
    GCM_BP4(sM0, 6, (x.y >> 16) & 255u, 7, x.y >> 24);
    GCM_BP4(sM1, 0,  x.z        & 255u, 1, (x.z >> 8) & 255u);
    GCM_BP4(sM1, 2, (x.z >> 16) & 255u, 3, x.z >> 24);
    GCM_BP4(sM1, 4,  x.w        & 255u, 5, (x.w >> 8) & 255u);
    GCM_BP4(sM1, 6, (x.w >> 16) & 255u, 7, x.w >> 24);
    #undef GCM_BP4
    return make_uint4(o0, o1, o2, o3);
}

// Bswap32-folded PRMT 32x32 transpose: outputs byte-swapped LE uint32 words directly at 0 extra cost!
__device__ __forceinline__ void gcm_transpose32_bswap(uint32_t a[32]) {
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
    #pragma unroll
    for (int j = 0; j < 32; j += 16) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t x = a[j + i], y = a[j + i + 8];
            a[j + i]     = __byte_perm(x, y, 0x6240u);
            a[j + i + 8] = __byte_perm(x, y, 0x7351u);
        }
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        uint32_t x = a[i], y = a[i + 16];
        a[i]      = __byte_perm(x, y, 0x0145u);
        a[i + 16] = __byte_perm(x, y, 0x2367u);
    }
}

__device__ __forceinline__ void gcm_sm4_32rounds_bs32(uint32_t X0[32], uint32_t X1[32],
                                                      uint32_t X2[32], uint32_t X3[32],
                                                      const uint32_t* __restrict__ u_mask) {
    #pragma unroll 1
    for (int r = 0; r < 32; r += 4) {
        detail::sm4_round_bs32(X0, X1, X2, X3, u_mask + (r + 0) * 32);
        detail::sm4_round_bs32(X1, X2, X3, X0, u_mask + (r + 1) * 32);
        detail::sm4_round_bs32(X2, X3, X0, X1, u_mask + (r + 2) * 32);
        detail::sm4_round_bs32(X3, X0, X1, X2, u_mask + (r + 3) * 32);
    }
}

__device__ __forceinline__ void gcm_cp_async_16(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_ptr) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_ptr) = __ldcs(reinterpret_cast<const uint4*>(gmem_ptr));
#endif
}

__device__ __forceinline__ void gcm_st_v4_vol(uint4* ptr, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%4], {%0,%1,%2,%3};"
                 :: "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(ptr) : "memory");
}

// Fused 1-Pass Single-Stream SM4-GCM Kernel (v14.0 Universal Fallback for sm_80..sm_89; sm_90+ uses c90 __grid_constant__ path):
//   - Dynamic SMEM = 92 KiB (94,208 B, universal across sm_80..sm_120):
//       * 64 KiB AoS uint4 M_H64[16][256] (stride-64 GF(2^128) byte table)
//       * 24 KiB 3-stage cp.async DMA buffer (3 stages x 2 blocks/thread = 24 KiB in flight)
//       *  4 KiB broadcast s_um[32][32] (host-folded BS32 SM4 round masks, 0 global LDG, 0 bank conflicts)
//   - Constant-time 13-LOP3 Canright BS32 SM4 + bswap-folded PRMT transpose
//   - 180-degree inter-warp phase staggering (for payloads >= 2 MiB) overlaps ALU, LDS, and HBM pipes
//   - Processes exact multiples of 1,024 blocks per warp (leftover 1..1023 tail blocks handled by k_sm4_gcm_tail_blocks)
template <bool IS_DECRYPT>
__global__ __launch_bounds__(256, 1)
void k_sm4_gcm_bs32_fused(const uint4* __restrict__ in,
                          uint4* __restrict__ out,
                          ulonglong2* __restrict__ d_partial_rev,
                          uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3_init,
                          uint64_t n_tiles_total,
                          const uint8_t* __restrict__ slab,
                          bool enable_stagger) {
    extern __shared__ uint4 smem[];
    uint4*    sM   = smem;                                       // 4096 uint4 = 64 KiB (M_H64)
    uint4*    s_pt = smem + 4096;                                // 1536 uint4 = 24 KiB (3-stage cp.async)
    uint32_t* s_um = reinterpret_cast<uint32_t*>(smem + 5632);   // 1024 u32   =  4 KiB (BS32 U_MASK)

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const uint4*    m_src = reinterpret_cast<const uint4*>(slab + GCM_MH64_OFFSET);
    const uint32_t* u_src = reinterpret_cast<const uint32_t*>(slab + GCM_UMASK_OFFSET);
    #pragma unroll 4
    for (int i = tid; i < 4096; i += 256) sM[i] = m_src[i];
    #pragma unroll 4
    for (int i = tid; i < 1024; i += 256) s_um[i] = u_src[i];
    __syncthreads();

    const uint4* sM0 = sM;
    const uint4* sM1 = sM + 2048;

    const uint64_t total_warps = (uint64_t)gridDim.x * 8ULL;
    const uint64_t gw          = (uint64_t)blockIdx.x * 8ULL + (uint64_t)wid;
    const uint64_t t_start     = (gw * n_tiles_total) / total_warps;
    const uint64_t t_end       = ((gw + 1ULL) * n_tiles_total) / total_warps;
    const uint64_t n_t         = t_end - t_start;

    if (n_t == 0ULL) {
        if (lane == 0) d_partial_rev[gw] = make_ulonglong2(0ULL, 0ULL);
        return;
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (enable_stagger && (wid & 1)) {
        #pragma unroll 1
        for (int t = 0; t < 15000; t += 1000) __nanosleep(1000);
    }
#endif

    const uint64_t blk_start = t_start * 1024ULL;
    const uint4*   in_slice  = in  + blk_start;
    uint4*         out_slice = out + blk_start;
    const uint32_t c3_slice  = c3_init + (uint32_t)blk_start;

    auto pt_slot = [&](int st, int c) -> uint4* {
        return s_pt + (((st * 2 + c) * 8 + wid) * 32 + lane);
    };

    uint4 accA = make_uint4(0u, 0u, 0u, 0u);
    uint4 accB = make_uint4(0u, 0u, 0u, 0u);
    const uint32_t kbits[5] = {0xAAAAAAAAu, 0xCCCCCCCCu, 0xF0F0F0F0u, 0xFF00FF00u, 0xFFFF0000u};

    for (uint64_t ti = 0ULL; ti < n_t; ++ti) {
        const uint64_t tile = ti * 1024ULL;
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            gcm_cp_async_16(pt_slot(s, 0), in_slice + tile + (uint64_t)(s * 2 + 0) * 32ULL + lane);
            gcm_cp_async_16(pt_slot(s, 1), in_slice + tile + (uint64_t)(s * 2 + 1) * 32ULL + lane);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
        }

        uint32_t X0[32], X1[32], X2[32], X3[32];
        const uint32_t c3_base = c3_slice + (uint32_t)(tile + (uint64_t)lane);
        #pragma unroll
        for (int b = 0; b < 32; ++b) {
            X0[b] = (uint32_t)((int32_t)(c0 << (31 - b)) >> 31);
            X1[b] = (uint32_t)((int32_t)(c1 << (31 - b)) >> 31);
            X2[b] = (uint32_t)((int32_t)(c2 << (31 - b)) >> 31);
        }
        #pragma unroll
        for (int b = 0; b < 5; ++b) X3[b] = (uint32_t)((int32_t)(c3_base << (31 - b)) >> 31);
        const uint32_t phase = (c3_base >> 5) & 31u;
        #pragma unroll
        for (int b = 5; b < 10; ++b)
            X3[b] = __funnelshift_r(kbits[b - 5], kbits[b - 5], phase);
        uint32_t carry = __funnelshift_lc(0u, 0xffffffffu, 32u - phase);
        #pragma unroll
        for (int b = 10; b < 32; ++b) {
            uint32_t bits = 0u - ((c3_base >> b) & 1u);
            X3[b] = bits ^ carry;
            carry &= bits;
        }
        gcm_sm4_32rounds_bs32(X0, X1, X2, X3, s_um);
        gcm_transpose32_bswap(X3); gcm_transpose32_bswap(X2);
        gcm_transpose32_bswap(X1); gcm_transpose32_bswap(X0);

        #pragma unroll
        for (int g = 0; g < 16; ++g) {
            const int st = g % 3;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if (g < 14)       asm volatile("cp.async.wait_group 2;\n" ::: "memory");
            else if (g == 14) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            else              asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
            const int k = g * 2;
            const uint64_t jA = tile + (uint64_t)k * 32ULL + (uint64_t)lane;
            const uint64_t jB = jA + 32ULL;
            uint4 pA = *pt_slot(st, 0);
            uint4 pB = *pt_slot(st, 1);

            accA = gcm_mul_h64_u4(accA, sM0, sM1);
            uint4 yA = make_uint4(X3[k] ^ pA.x, X2[k] ^ pA.y, X1[k] ^ pA.z, X0[k] ^ pA.w);
            gcm_st_v4_vol(out_slice + jA, yA);
            uint4 ctA = IS_DECRYPT ? pA : yA;
            accA.x ^= ctA.x; accA.y ^= ctA.y; accA.z ^= ctA.z; accA.w ^= ctA.w;

            accB = gcm_mul_h64_u4(accB, sM0, sM1);
            uint4 yB = make_uint4(X3[k + 1] ^ pB.x, X2[k + 1] ^ pB.y, X1[k + 1] ^ pB.z, X0[k + 1] ^ pB.w);
            gcm_st_v4_vol(out_slice + jB, yB);
            uint4 ctB = IS_DECRYPT ? pB : yB;
            accB.x ^= ctB.x; accB.y ^= ctB.y; accB.z ^= ctB.z; accB.w ^= ctB.w;

            if (g + 3 < 16) {
                gcm_cp_async_16(pt_slot(st, 0), in_slice + tile + (uint64_t)((g + 3) * 2 + 0) * 32ULL + lane);
                gcm_cp_async_16(pt_slot(st, 1), in_slice + tile + (uint64_t)((g + 3) * 2 + 1) * 32ULL + lane);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
            }
        }
    }

    const ulonglong2* h_pows = reinterpret_cast<const ulonglong2*>(slab + GCM_HPOWS_OFFSET);
    ulonglong2 pA  = gf128_mul_rev(uint4_le_to_rev(accA), h_pows[64 - lane]);
    ulonglong2 pB  = gf128_mul_rev(uint4_le_to_rev(accB), h_pows[32 - lane]);
    ulonglong2 sum = make_ulonglong2(pA.x ^ pB.x, pA.y ^ pB.y);

    // Zero-barrier warp-shuffle XOR reduction
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum.x ^= __shfl_xor_sync(0xFFFFFFFFu, sum.x, off);
        sum.y ^= __shfl_xor_sync(0xFFFFFFFFu, sum.y, off);
    }
    if (lane == 0) d_partial_rev[gw] = sum;
}

// Lightweight 1-CTA tail kernel for leftover 1..1023 full 16B blocks (keeps k_sm4_gcm_bs32_fused 100% branch-free!)
template <bool IS_DECRYPT>
__global__ __launch_bounds__(256, 2)
void k_sm4_gcm_tail_blocks(const uint4* __restrict__ in,
                           uint4* __restrict__ out,
                           ulonglong2* __restrict__ d_tail_rev,
                           Sm4ApiRk rk_arg,
                           uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3_init,
                           uint32_t rem_blocks,
                           const uint8_t* __restrict__ slab) {
    __shared__ uint32_t sT[256][32];
    __shared__ ulonglong2 s_red[8];
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    #pragma unroll 4
    for (int i = tid; i < 256 * 32; i += 256) sT[i >> 5][i & 31] = DC_SM4_API_T0[i >> 5];
    __syncthreads();

    #define TAIL_T0BC(t) ( \
        sT[(t) >> 24][lane] ^ \
        __byte_perm(sT[((t) >> 16) & 255u][lane], 0u, 0x0321u) ^ \
        __byte_perm(sT[((t) >>  8) & 255u][lane], 0u, 0x1032u) ^ \
        __byte_perm(sT[(t) & 255u][lane],         0u, 0x2103u) )

    const ulonglong2* h_pows = reinterpret_cast<const ulonglong2*>(slab + GCM_HPOWS_OFFSET);
    ulonglong2 sum = make_ulonglong2(0ULL, 0ULL);

    for (uint32_t j = (uint32_t)tid; j < rem_blocks; j += 256u) {
        uint32_t a0 = c0, a1 = c1, a2 = c2, a3 = c3_init + j;
        #pragma unroll
        for (int r = 0; r < 32; r += 4) {
            a0 ^= TAIL_T0BC(a1 ^ a2 ^ a3 ^ rk_arg.rk[r + 0]);
            a1 ^= TAIL_T0BC(a2 ^ a3 ^ a0 ^ rk_arg.rk[r + 1]);
            a2 ^= TAIL_T0BC(a3 ^ a0 ^ a1 ^ rk_arg.rk[r + 2]);
            a3 ^= TAIL_T0BC(a0 ^ a1 ^ a2 ^ rk_arg.rk[r + 3]);
        }
        uint4 p = __ldcs(in + j);
        uint4 y = make_uint4(api_bswap32(a3) ^ p.x, api_bswap32(a2) ^ p.y,
                             api_bswap32(a1) ^ p.z, api_bswap32(a0) ^ p.w);
        __stcs(out + j, y);
        uint4 ct = IS_DECRYPT ? p : y;
        uint32_t e = rem_blocks - j; // 1 .. 1023
        ulonglong2 he = (e <= 512u) ? h_pows[e] : gf128_mul_rev(h_pows[512], h_pows[e - 512u]);
        ulonglong2 prod = gf128_mul_rev(uint4_le_to_rev(ct), he);
        sum.x ^= prod.x; sum.y ^= prod.y;
    }
    #undef TAIL_T0BC

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum.x ^= __shfl_xor_sync(0xFFFFFFFFu, sum.x, off);
        sum.y ^= __shfl_xor_sync(0xFFFFFFFFu, sum.y, off);
    }
    if (lane == 0) s_red[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        ulonglong2 v = (lane < 8) ? s_red[lane] : make_ulonglong2(0ULL, 0ULL);
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            v.x ^= __shfl_xor_sync(0xFFFFFFFFu, v.x, off);
            v.y ^= __shfl_xor_sync(0xFFFFFFFFu, v.y, off);
        }
        if (lane == 0) d_tail_rev[0] = v;
    }
}

// Parallel GHASH-only kernel for large AAD buffers (64 KiB AoS uint4 M_H64, warp-sliced stride-64 ILP2)
__global__ __launch_bounds__(256, 1)
void k_sm4_gcm_ghash_only(const uint4* __restrict__ in,
                          ulonglong2* __restrict__ d_partial_rev,
                          uint64_t n_blocks,
                          const uint8_t* __restrict__ slab) {
    extern __shared__ uint4 sM[]; // 64 KiB
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const uint4* m_src = reinterpret_cast<const uint4*>(slab + GCM_MH64_OFFSET);
    #pragma unroll 4
    for (int i = tid; i < 4096; i += 256) sM[i] = m_src[i];
    __syncthreads();
    const uint4* sM0 = sM;
    const uint4* sM1 = sM + 2048;

    const uint64_t total_warps = (uint64_t)gridDim.x * 8ULL;
    const uint64_t gw          = (uint64_t)blockIdx.x * 8ULL + (uint64_t)wid;
    const uint64_t blk_start   = (gw * n_blocks) / total_warps;
    const uint64_t blk_end     = ((gw + 1ULL) * n_blocks) / total_warps;
    const uint64_t L           = blk_end - blk_start;
    if (L == 0ULL) {
        if (lane == 0) d_partial_rev[gw] = make_ulonglong2(0ULL, 0ULL);
        return;
    }

    uint4 accA = make_uint4(0u, 0u, 0u, 0u);
    uint4 accB = make_uint4(0u, 0u, 0u, 0u);
    bool hasA = false, hasB = false;
    uint64_t lastA = 0ULL, lastB = 0ULL;
    const uint4* in_slice = in + blk_start;

    for (uint64_t j = (uint64_t)lane; j < L; j += 64ULL) {
        const uint64_t jB = j + 32ULL;
        uint4 cA = __ldcs(in_slice + j);
        accA = gcm_mul_h64_u4(accA, sM0, sM1);
        accA.x ^= cA.x; accA.y ^= cA.y; accA.z ^= cA.z; accA.w ^= cA.w;
        hasA = true; lastA = j;
        if (jB < L) {
            uint4 cB = __ldcs(in_slice + jB);
            accB = gcm_mul_h64_u4(accB, sM0, sM1);
            accB.x ^= cB.x; accB.y ^= cB.y; accB.z ^= cB.z; accB.w ^= cB.w;
            hasB = true; lastB = jB;
        }
    }

    const ulonglong2* h_pows = reinterpret_cast<const ulonglong2*>(slab + GCM_HPOWS_OFFSET);
    ulonglong2 sum = make_ulonglong2(0ULL, 0ULL);
    if (hasA) {
        ulonglong2 pA = gf128_mul_rev(uint4_le_to_rev(accA), h_pows[L - lastA]);
        sum.x ^= pA.x; sum.y ^= pA.y;
    }
    if (hasB) {
        ulonglong2 pB = gf128_mul_rev(uint4_le_to_rev(accB), h_pows[L - lastB]);
        sum.x ^= pB.x; sum.y ^= pB.y;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum.x ^= __shfl_xor_sync(0xFFFFFFFFu, sum.x, off);
        sum.y ^= __shfl_xor_sync(0xFFFFFFFFu, sum.y, off);
    }
    if (lane == 0) d_partial_rev[gw] = sum;
}

// Device helper: on-device SM4 key expansion (encrypt round keys)
__device__ __forceinline__ uint32_t gcm_rotl32(uint32_t x, int n) {
    return __funnelshift_l(x, x, n);
}

__device__ __forceinline__ void gcm_sm4_set_key_dev(const uint8_t key[16], uint32_t rk[32],
                                                    const uint32_t sT[256][32], int lane) {
    uint32_t K0 = (((uint32_t)key[ 0]<<24)|((uint32_t)key[ 1]<<16)|((uint32_t)key[ 2]<<8)|key[ 3]) ^ 0xa3b1bac6u;
    uint32_t K1 = (((uint32_t)key[ 4]<<24)|((uint32_t)key[ 5]<<16)|((uint32_t)key[ 6]<<8)|key[ 7]) ^ 0x56aa3350u;
    uint32_t K2 = (((uint32_t)key[ 8]<<24)|((uint32_t)key[ 9]<<16)|((uint32_t)key[10]<<8)|key[11]) ^ 0x677d9197u;
    uint32_t K3 = (((uint32_t)key[12]<<24)|((uint32_t)key[13]<<16)|((uint32_t)key[14]<<8)|key[15]) ^ 0xb27022dcu;
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        uint32_t t = K1 ^ K2 ^ K3 ^ DC_SM4_CK[r];
        // T0[x] = L(S[x] << 24), so bits 2..9 give S[x] exactly.
        // Each lane uses its own bank even when all the keys differ.
        const uint32_t b = (((sT[t >> 24][lane] >> 2) & 255u) << 24) |
                           (((sT[(t >> 16) & 255u][lane] >> 2) & 255u) << 16) |
                           (((sT[(t >> 8) & 255u][lane] >> 2) & 255u) << 8) |
                            ((sT[t & 255u][lane] >> 2) & 255u);
        uint32_t v = K0 ^ b ^ gcm_rotl32(b, 13) ^ gcm_rotl32(b, 23);
        rk[r] = v;
        K0 = K1; K1 = K2; K2 = K3; K3 = v;
    }
}

__device__ __forceinline__ void gcm_sm4_block_0bc(uint32_t& x0, uint32_t& x1, uint32_t& x2, uint32_t& x3,
                                                  const uint32_t rk[32],
                                                  const uint32_t sT[256][32], int lane) {
    #pragma unroll
    for (int r = 0; r < 32; r += 4) {
        x0 ^= detail::lookup_sm4_0bc(x1 ^ x2 ^ x3 ^ rk[r + 0], sT, lane);
        x1 ^= detail::lookup_sm4_0bc(x2 ^ x3 ^ x0 ^ rk[r + 1], sT, lane);
        x2 ^= detail::lookup_sm4_0bc(x3 ^ x0 ^ x1 ^ rk[r + 2], sT, lane);
        x3 ^= detail::lookup_sm4_0bc(x0 ^ x1 ^ x2 ^ rk[r + 3], sT, lane);
    }
    uint32_t y0 = x3, y1 = x2, y2 = x1, y3 = x0;
    x0 = y0; x1 = y1; x2 = y2; x3 = y3;
}

__device__ __forceinline__ ulonglong2 gcm_load_be16_to_rev(const uint8_t* p, size_t nbytes) {
    uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
    if (nbytes == 16u && (((uintptr_t)p & 3u) == 0u)) {
        const uint32_t* wp = reinterpret_cast<const uint32_t*>(p);
        w0 = api_bswap32(wp[0]); w1 = api_bswap32(wp[1]);
        w2 = api_bswap32(wp[2]); w3 = api_bswap32(wp[3]);
    } else {
        for (size_t i = 0; i < nbytes; ++i) {
            uint32_t bv = (uint32_t)p[i];
            int sh = 24 - 8 * (int)(i & 3u);
            if (i < 4u)       w0 |= bv << sh;
            else if (i < 8u)  w1 |= bv << sh;
            else if (i < 12u) w2 |= bv << sh;
            else              w3 |= bv << sh;
        }
    }
    return be_words_to_rev(w0, w1, w2, w3);
}

__device__ __forceinline__ void gcm_sm4_block2_0bc(uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
                                                   uint32_t& b0, uint32_t& b1, uint32_t& b2, uint32_t& b3,
                                                   const uint32_t rk[32],
                                                   const uint32_t sT[256][32], int lane) {
    #pragma unroll
    for (int r = 0; r < 32; r += 4) {
        uint32_t k0 = rk[r + 0], k1 = rk[r + 1], k2 = rk[r + 2], k3 = rk[r + 3];
        a0 ^= detail::lookup_sm4_0bc(a1 ^ a2 ^ a3 ^ k0, sT, lane); b0 ^= detail::lookup_sm4_0bc(b1 ^ b2 ^ b3 ^ k0, sT, lane);
        a1 ^= detail::lookup_sm4_0bc(a2 ^ a3 ^ a0 ^ k1, sT, lane); b1 ^= detail::lookup_sm4_0bc(b2 ^ b3 ^ b0 ^ k1, sT, lane);
        a2 ^= detail::lookup_sm4_0bc(a3 ^ a0 ^ a1 ^ k2, sT, lane); b2 ^= detail::lookup_sm4_0bc(b3 ^ b0 ^ b1 ^ k2, sT, lane);
        a3 ^= detail::lookup_sm4_0bc(a0 ^ a1 ^ a2 ^ k3, sT, lane); b3 ^= detail::lookup_sm4_0bc(b0 ^ b1 ^ b2 ^ k3, sT, lane);
    }
    uint32_t ta0 = a3, ta1 = a2, ta2 = a1, ta3 = a0;
    uint32_t tb0 = b3, tb1 = b2, tb2 = b1, tb3 = b0;
    a0 = ta0; a1 = ta1; a2 = ta2; a3 = ta3;
    b0 = tb0; b1 = tb1; b2 = tb2; b3 = tb3;
}

__device__ __forceinline__ void gcm_ghash_bytes_rev_2x(ulonglong2& y_rev, const uint8_t* data, size_t len,
                                                       ulonglong2 h_rev, ulonglong2 h2_rev) {
    size_t pos = 0;
    if (len >= 32u && (((uintptr_t)data & 31u) == 0u)) {
        #pragma unroll 1
        while (len - pos >= 32u) {
            #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
            uint64_t p0, p1, p2, p3;
            asm volatile("ld.global.L1::no_allocate.v4.b64 {%0,%1,%2,%3}, [%4];"
                         : "=l"(p0), "=l"(p1), "=l"(p2), "=l"(p3)
                         : "l"(reinterpret_cast<const uint64_t*>(data + pos)));
            uint32_t w0 = api_bswap32((uint32_t)p0),         w1 = api_bswap32((uint32_t)(p0 >> 32));
            uint32_t w2 = api_bswap32((uint32_t)p1),         w3 = api_bswap32((uint32_t)(p1 >> 32));
            uint32_t v0 = api_bswap32((uint32_t)p2),         v1 = api_bswap32((uint32_t)(p2 >> 32));
            uint32_t v2 = api_bswap32((uint32_t)p3),         v3 = api_bswap32((uint32_t)(p3 >> 32));
            #else
            const uint4* q = reinterpret_cast<const uint4*>(data + pos);
            uint4 q0 = __ldcs(q + 0), q1 = __ldcs(q + 1);
            uint32_t w0 = api_bswap32(q0.x), w1 = api_bswap32(q0.y), w2 = api_bswap32(q0.z), w3 = api_bswap32(q0.w);
            uint32_t v0 = api_bswap32(q1.x), v1 = api_bswap32(q1.y), v2 = api_bswap32(q1.z), v3 = api_bswap32(q1.w);
            #endif
            ulonglong2 b0 = be_words_to_rev(w0, w1, w2, w3);
            ulonglong2 b1 = be_words_to_rev(v0, v1, v2, v3);
            y_rev.x ^= b0.x; y_rev.y ^= b0.y;
            y_rev = gf128_mul_2x_rev(y_rev, h2_rev, b1, h_rev);
            pos += 32u;
        }
    } else if (len >= 32u && (((uintptr_t)data & 3u) == 0u)) {
        #pragma unroll 1
        while (len - pos >= 32u) {
            const uint32_t* wp = reinterpret_cast<const uint32_t*>(data + pos);
            ulonglong2 b0 = be_words_to_rev(api_bswap32(wp[0]), api_bswap32(wp[1]), api_bswap32(wp[2]), api_bswap32(wp[3]));
            ulonglong2 b1 = be_words_to_rev(api_bswap32(wp[4]), api_bswap32(wp[5]), api_bswap32(wp[6]), api_bswap32(wp[7]));
            y_rev.x ^= b0.x; y_rev.y ^= b0.y;
            y_rev = gf128_mul_2x_rev(y_rev, h2_rev, b1, h_rev);
            pos += 32u;
        }
    }
    while (len - pos >= 16u) {
        ulonglong2 blk = gcm_load_be16_to_rev(data + pos, 16u);
        y_rev.x ^= blk.x; y_rev.y ^= blk.y;
        y_rev = gf128_mul_rev(y_rev, h_rev);
        pos += 16u;
    }
    if (pos < len) {
        ulonglong2 blk = gcm_load_be16_to_rev(data + pos, len - pos);
        y_rev.x ^= blk.x; y_rev.y ^= blk.y;
        y_rev = gf128_mul_rev(y_rev, h_rev);
    }
}

// Three 32 KiB blocks can reside on an SM 12.0 multiprocessor. With
// 128 threads per block the round keys and GHASH intermediates fit in registers.
constexpr unsigned GCM_ENCRYPT_THREADS = 128;

static unsigned gcm_encrypt_grid(size_t n_msgs, int sms) {
    const size_t blocks = 1u + (n_msgs - 1u) / GCM_ENCRYPT_THREADS; // callers skip empty batches
    return (unsigned)std::min<size_t>(blocks, (size_t)std::max(1, sms) * 32u);
}

__global__ __launch_bounds__(GCM_ENCRYPT_THREADS, 3)
void k_sm4_gcm_encrypt_batch(const uint8_t* __restrict__ keys16,
                             const uint8_t* __restrict__ ivs12,
                             const uint8_t* __restrict__ aads,
                             const size_t* __restrict__ aad_offsets,
                             const size_t* __restrict__ aad_lengths,
                             const uint8_t* __restrict__ pts,
                             uint8_t* __restrict__ cts_out,
                             const size_t* __restrict__ msg_offsets,
                             const size_t* __restrict__ msg_lengths,
                             uint8_t* __restrict__ tags_out,
                             size_t tag_len, size_t n_msgs) {
    __shared__ __align__(16) uint32_t sT[256][32];
    int tid = threadIdx.x;
    #pragma unroll 4
    for (int i = tid; i < 256 * 8; i += blockDim.x) {
        const uint32_t v = DC_SM4_API_T0[i >> 3];
        reinterpret_cast<uint4*>(sT)[i] = make_uint4(v, v, v, v);
    }
    __syncthreads();
    int lane = tid & 31;

    size_t gid = (size_t)blockIdx.x * blockDim.x + tid;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = gid; idx < n_msgs; idx += stride) {
        uint32_t rk[32];
        gcm_sm4_set_key_dev(keys16 + idx * 16u, rk, sT, lane);

        // Compute H = SM4(0^128) and E(J0) in parallel via ILP2 0-BC SM4!
        const uint8_t* iv = ivs12 + idx * 12u;
        uint32_t c0 = ((uint32_t)iv[0]<<24)|((uint32_t)iv[1]<<16)|((uint32_t)iv[2]<<8)|iv[3];
        uint32_t c1 = ((uint32_t)iv[4]<<24)|((uint32_t)iv[5]<<16)|((uint32_t)iv[6]<<8)|iv[7];
        uint32_t c2 = ((uint32_t)iv[8]<<24)|((uint32_t)iv[9]<<16)|((uint32_t)iv[10]<<8)|iv[11];
        uint32_t h0 = 0u, h1 = 0u, h2 = 0u, h3 = 0u;
        uint32_t ej0 = c0, ej1 = c1, ej2 = c2, ej3 = 1u;
        gcm_sm4_block2_0bc(h0, h1, h2, h3, ej0, ej1, ej2, ej3, rk, sT, lane);
        ulonglong2 h_rev  = be_words_to_rev(h0, h1, h2, h3);
        ulonglong2 h2_rev = gcm_square_rev(h_rev);

        ulonglong2 y_rev = make_ulonglong2(0ULL, 0ULL);
        size_t alen = aad_lengths[idx];
        if (alen > 0u) gcm_ghash_bytes_rev_2x(y_rev, aads + aad_offsets[idx], alen, h_rev, h2_rev);

        size_t mlen = msg_lengths[idx];
        const uint8_t* pt = (mlen > 0u) ? (pts + msg_offsets[idx]) : nullptr;
        uint8_t*       ct = (mlen > 0u) ? (cts_out + msg_offsets[idx]) : nullptr;
        uint32_t ctr = 2u;
        size_t pos = 0;

        if (mlen >= 32u && (((uintptr_t)pt & 31u) == 0u) && (((uintptr_t)ct & 31u) == 0u)) {
            // Process two aligned blocks with independent SM4 counters.
            #pragma unroll 1
            while (mlen - pos >= 32u) {
                uint32_t a0 = c0, a1 = c1, a2 = c2, a3 = ctr;
                uint32_t b0 = c0, b1 = c1, b2 = c2, b3 = ctr + 1u;
                ctr += 2u;
                gcm_sm4_block2_0bc(a0, a1, a2, a3, b0, b1, b2, b3, rk, sT, lane);
                #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                uint64_t p0, p1, p2, p3;
                asm volatile("ld.global.L1::no_allocate.v4.b64 {%0,%1,%2,%3}, [%4];"
                             : "=l"(p0), "=l"(p1), "=l"(p2), "=l"(p3)
                             : "l"(reinterpret_cast<const uint64_t*>(pt + pos)));
                uint32_t w0 = api_bswap32((uint32_t)p0)         ^ a0, w1 = api_bswap32((uint32_t)(p0 >> 32)) ^ a1;
                uint32_t w2 = api_bswap32((uint32_t)p1)         ^ a2, w3 = api_bswap32((uint32_t)(p1 >> 32)) ^ a3;
                uint32_t v0 = api_bswap32((uint32_t)p2)         ^ b0, v1 = api_bswap32((uint32_t)(p2 >> 32)) ^ b1;
                uint32_t v2 = api_bswap32((uint32_t)p3)         ^ b2, v3 = api_bswap32((uint32_t)(p3 >> 32)) ^ b3;
                uint64_t q0 = (uint64_t)api_bswap32(w0) | ((uint64_t)api_bswap32(w1) << 32);
                uint64_t q1 = (uint64_t)api_bswap32(w2) | ((uint64_t)api_bswap32(w3) << 32);
                uint64_t q2 = (uint64_t)api_bswap32(v0) | ((uint64_t)api_bswap32(v1) << 32);
                uint64_t q3 = (uint64_t)api_bswap32(v2) | ((uint64_t)api_bswap32(v3) << 32);
                asm volatile("st.global.L1::no_allocate.v4.b64 [%4], {%0,%1,%2,%3};"
                             :: "l"(q0), "l"(q1), "l"(q2), "l"(q3), "l"(reinterpret_cast<uint64_t*>(ct + pos)));
                #else
                const uint4* ps = reinterpret_cast<const uint4*>(pt + pos);
                uint4*       cd = reinterpret_cast<uint4*>(ct + pos);
                uint4 pA = __ldcs(ps + 0), pB = __ldcs(ps + 1);
                uint32_t w0 = api_bswap32(pA.x) ^ a0, w1 = api_bswap32(pA.y) ^ a1, w2 = api_bswap32(pA.z) ^ a2, w3 = api_bswap32(pA.w) ^ a3;
                uint32_t v0 = api_bswap32(pB.x) ^ b0, v1 = api_bswap32(pB.y) ^ b1, v2 = api_bswap32(pB.z) ^ b2, v3 = api_bswap32(pB.w) ^ b3;
                __stcs(cd + 0, make_uint4(api_bswap32(w0), api_bswap32(w1), api_bswap32(w2), api_bswap32(w3)));
                __stcs(cd + 1, make_uint4(api_bswap32(v0), api_bswap32(v1), api_bswap32(v2), api_bswap32(v3)));
                #endif
                ulonglong2 blk0 = be_words_to_rev(w0, w1, w2, w3);
                ulonglong2 blk1 = be_words_to_rev(v0, v1, v2, v3);
                y_rev.x ^= blk0.x; y_rev.y ^= blk0.y;
                #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
                // Inlining both GHASH steps lets SM 12 reuse H masks in registers.
                y_rev = gf128_mul_rev(y_rev, h_rev);
                y_rev.x ^= blk1.x; y_rev.y ^= blk1.y;
                y_rev = gf128_mul_rev(y_rev, h_rev);
                #else
                // Keep delayed reduction on targets where inlining can spill.
                y_rev = gf128_mul_2x_rev(y_rev, h2_rev, blk1, h_rev);
                #endif
                pos += 32u;
            }
        }
        if (mlen - pos >= 16u && (((uintptr_t)pt & 3u) == 0u) && (((uintptr_t)ct & 3u) == 0u)) {
            while (mlen - pos >= 16u) {
                uint32_t k0 = c0, k1 = c1, k2 = c2, k3 = ctr++;
                gcm_sm4_block_0bc(k0, k1, k2, k3, rk, sT, lane);
                const uint32_t* ps = reinterpret_cast<const uint32_t*>(pt + pos);
                uint32_t*       cd = reinterpret_cast<uint32_t*>(ct + pos);
                uint32_t w0 = api_bswap32(ps[0]) ^ k0;
                uint32_t w1 = api_bswap32(ps[1]) ^ k1;
                uint32_t w2 = api_bswap32(ps[2]) ^ k2;
                uint32_t w3 = api_bswap32(ps[3]) ^ k3;
                cd[0] = api_bswap32(w0); cd[1] = api_bswap32(w1);
                cd[2] = api_bswap32(w2); cd[3] = api_bswap32(w3);
                ulonglong2 blk = be_words_to_rev(w0, w1, w2, w3);
                y_rev.x ^= blk.x; y_rev.y ^= blk.y;
                y_rev = gf128_mul_rev(y_rev, h_rev);
                pos += 16u;
            }
        } else {
            while (mlen - pos >= 16u) {
                uint32_t k0 = c0, k1 = c1, k2 = c2, k3 = ctr++;
                gcm_sm4_block_0bc(k0, k1, k2, k3, rk, sT, lane);
                uint32_t ks[4] = {k0, k1, k2, k3};
                uint32_t cw[4] = {0u, 0u, 0u, 0u};
                for (int i = 0; i < 16; ++i) {
                    uint8_t kb = (uint8_t)(ks[i >> 2] >> (24 - 8 * (i & 3)));
                    uint8_t cb = (uint8_t)(pt[pos + i] ^ kb);
                    ct[pos + i] = cb;
                    cw[i >> 2] |= ((uint32_t)cb << (24 - 8 * (i & 3)));
                }
                ulonglong2 blk = be_words_to_rev(cw[0], cw[1], cw[2], cw[3]);
                y_rev.x ^= blk.x; y_rev.y ^= blk.y;
                y_rev = gf128_mul_rev(y_rev, h_rev);
                pos += 16u;
            }
        }

        if (pos < mlen) {
            size_t rem = mlen - pos;
            uint32_t k0 = c0, k1 = c1, k2 = c2, k3 = ctr++;
            gcm_sm4_block_0bc(k0, k1, k2, k3, rk, sT, lane);
            uint32_t ks[4] = {k0, k1, k2, k3};
            uint32_t cw[4] = {0u, 0u, 0u, 0u};
            for (size_t i = 0; i < rem; ++i) {
                uint8_t kb = (uint8_t)(ks[i >> 2] >> (24 - 8 * (int)(i & 3u)));
                uint8_t cb = (uint8_t)(pt[pos + i] ^ kb);
                ct[pos + i] = cb;
                cw[i >> 2] |= ((uint32_t)cb << (24 - 8 * (int)(i & 3u)));
            }
            ulonglong2 blk = be_words_to_rev(cw[0], cw[1], cw[2], cw[3]);
            y_rev.x ^= blk.x; y_rev.y ^= blk.y;
            y_rev = gf128_mul_rev(y_rev, h_rev);
        }

        uint64_t abits = (uint64_t)alen * 8ULL;
        uint64_t mbits = (uint64_t)mlen * 8ULL;
        ulonglong2 len_blk = be_words_to_rev((uint32_t)(abits >> 32), (uint32_t)abits,
                                             (uint32_t)(mbits >> 32), (uint32_t)mbits);
        y_rev.x ^= len_blk.x; y_rev.y ^= len_blk.y;
        y_rev = gf128_mul_rev(y_rev, h_rev);

        uint32_t s0 = __brev((uint32_t)y_rev.x) ^ ej0;
        uint32_t s1 = __brev((uint32_t)(y_rev.x >> 32)) ^ ej1;
        uint32_t s2 = __brev((uint32_t)y_rev.y) ^ ej2;
        uint32_t s3 = __brev((uint32_t)(y_rev.y >> 32)) ^ ej3;
        uint32_t tw[4] = {s0, s1, s2, s3};
        uint8_t* td = tags_out + idx * tag_len;
        for (size_t i = 0; i < tag_len; ++i) {
            td[i] = (uint8_t)(tw[i >> 2] >> (24 - 8 * (int)(i & 3u)));
        }
    }
}

// Batched Multi-Message SM4-GCM Decryption Kernel (RUP-Safe: 2-way Karatsuba tag verify BEFORE ILP2 decrypt!)
__global__ __launch_bounds__(GCM_ENCRYPT_THREADS, 3)
void k_sm4_gcm_decrypt_batch(const uint8_t* __restrict__ keys16,
                             const uint8_t* __restrict__ ivs12,
                             const uint8_t* __restrict__ aads,
                             const size_t* __restrict__ aad_offsets,
                             const size_t* __restrict__ aad_lengths,
                             const uint8_t* __restrict__ cts,
                             uint8_t* __restrict__ pts_out,
                             const size_t* __restrict__ msg_offsets,
                             const size_t* __restrict__ msg_lengths,
                             const uint8_t* __restrict__ tags,
                             size_t tag_len,
                             uint8_t* __restrict__ valid_out,
                             size_t n_msgs) {
    __shared__ __align__(16) uint32_t sT[256][32];
    int tid = threadIdx.x;
    #pragma unroll 4
    for (int i = tid; i < 256 * 8; i += blockDim.x) {
        const uint32_t v = DC_SM4_API_T0[i >> 3];
        reinterpret_cast<uint4*>(sT)[i] = make_uint4(v, v, v, v);
    }
    __syncthreads();
    int lane = tid & 31;

    size_t gid = (size_t)blockIdx.x * blockDim.x + tid;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = gid; idx < n_msgs; idx += stride) {
        uint32_t rk[32];
        gcm_sm4_set_key_dev(keys16 + idx * 16u, rk, sT, lane);

        const uint8_t* iv = ivs12 + idx * 12u;
        uint32_t c0 = ((uint32_t)iv[0]<<24)|((uint32_t)iv[1]<<16)|((uint32_t)iv[2]<<8)|iv[3];
        uint32_t c1 = ((uint32_t)iv[4]<<24)|((uint32_t)iv[5]<<16)|((uint32_t)iv[6]<<8)|iv[7];
        uint32_t c2 = ((uint32_t)iv[8]<<24)|((uint32_t)iv[9]<<16)|((uint32_t)iv[10]<<8)|iv[11];
        uint32_t h0 = 0u, h1 = 0u, h2 = 0u, h3 = 0u;
        uint32_t ej0 = c0, ej1 = c1, ej2 = c2, ej3 = 1u;
        gcm_sm4_block2_0bc(h0, h1, h2, h3, ej0, ej1, ej2, ej3, rk, sT, lane);
        ulonglong2 h_rev  = be_words_to_rev(h0, h1, h2, h3);
        ulonglong2 h2_rev = gcm_square_rev(h_rev);

        ulonglong2 y_rev = make_ulonglong2(0ULL, 0ULL);
        size_t alen = aad_lengths[idx];
        if (alen > 0u) gcm_ghash_bytes_rev_2x(y_rev, aads + aad_offsets[idx], alen, h_rev, h2_rev);

        size_t mlen = msg_lengths[idx];
        const uint8_t* ct = (mlen > 0u) ? (cts + msg_offsets[idx]) : nullptr;
        uint8_t*       pt = (mlen > 0u) ? (pts_out + msg_offsets[idx]) : nullptr;
        if (mlen > 0u) gcm_ghash_bytes_rev_2x(y_rev, ct, mlen, h_rev, h2_rev);

        uint64_t abits = (uint64_t)alen * 8ULL;
        uint64_t mbits = (uint64_t)mlen * 8ULL;
        ulonglong2 len_blk = be_words_to_rev((uint32_t)(abits >> 32), (uint32_t)abits,
                                             (uint32_t)(mbits >> 32), (uint32_t)mbits);
        y_rev.x ^= len_blk.x; y_rev.y ^= len_blk.y;
        y_rev = gf128_mul_rev(y_rev, h_rev);

        uint32_t s0 = __brev((uint32_t)y_rev.x) ^ ej0;
        uint32_t s1 = __brev((uint32_t)(y_rev.x >> 32)) ^ ej1;
        uint32_t s2 = __brev((uint32_t)y_rev.y) ^ ej2;
        uint32_t s3 = __brev((uint32_t)(y_rev.y >> 32)) ^ ej3;
        uint32_t tw[4] = {s0, s1, s2, s3};
        const uint8_t* tag_in = tags + idx * tag_len;
        uint32_t diff = 0u;
        for (size_t i = 0; i < tag_len; ++i) {
            uint8_t eb = (uint8_t)(tw[i >> 2] >> (24 - 8 * (int)(i & 3u)));
            diff |= (uint32_t)(eb ^ tag_in[i]);
        }

        if (diff != 0u) {
            valid_out[idx] = 0u;
            if (pt && pt != ct) {
                for (size_t i = 0; i < mlen; ++i) pt[i] = 0u;
            }
            continue;
        }

        valid_out[idx] = 1u;
        uint32_t ctr = 2u;
        size_t pos = 0;
        if (mlen >= 32u && (((uintptr_t)ct & 31u) == 0u) && (((uintptr_t)pt & 31u) == 0u)) {
            #pragma unroll 1
            while (mlen - pos >= 32u) {
                uint32_t a0 = c0, a1 = c1, a2 = c2, a3 = ctr;
                uint32_t b0 = c0, b1 = c1, b2 = c2, b3 = ctr + 1u;
                ctr += 2u;
                gcm_sm4_block2_0bc(a0, a1, a2, a3, b0, b1, b2, b3, rk, sT, lane);
                #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                uint64_t p0, p1, p2, p3;
                asm volatile("ld.global.L1::no_allocate.v4.b64 {%0,%1,%2,%3}, [%4];"
                             : "=l"(p0), "=l"(p1), "=l"(p2), "=l"(p3)
                             : "l"(reinterpret_cast<const uint64_t*>(ct + pos)));
                uint64_t q0 = p0 ^ ((uint64_t)api_bswap32(a0) | ((uint64_t)api_bswap32(a1) << 32));
                uint64_t q1 = p1 ^ ((uint64_t)api_bswap32(a2) | ((uint64_t)api_bswap32(a3) << 32));
                uint64_t q2 = p2 ^ ((uint64_t)api_bswap32(b0) | ((uint64_t)api_bswap32(b1) << 32));
                uint64_t q3 = p3 ^ ((uint64_t)api_bswap32(b2) | ((uint64_t)api_bswap32(b3) << 32));
                asm volatile("st.global.L1::no_allocate.v4.b64 [%4], {%0,%1,%2,%3};"
                             :: "l"(q0), "l"(q1), "l"(q2), "l"(q3), "l"(reinterpret_cast<uint64_t*>(pt + pos)));
                #else
                const uint4* cs = reinterpret_cast<const uint4*>(ct + pos);
                uint4*       pd = reinterpret_cast<uint4*>(pt + pos);
                uint4 cA = __ldcs(cs + 0), cB = __ldcs(cs + 1);
                __stcs(pd + 0, make_uint4(cA.x ^ api_bswap32(a0), cA.y ^ api_bswap32(a1), cA.z ^ api_bswap32(a2), cA.w ^ api_bswap32(a3)));
                __stcs(pd + 1, make_uint4(cB.x ^ api_bswap32(b0), cB.y ^ api_bswap32(b1), cB.z ^ api_bswap32(b2), cB.w ^ api_bswap32(b3)));
                #endif
                pos += 32u;
            }
        }
        if (mlen - pos >= 16u && (((uintptr_t)ct & 3u) == 0u) && (((uintptr_t)pt & 3u) == 0u)) {
            while (mlen - pos >= 16u) {
                uint32_t k0 = c0, k1 = c1, k2 = c2, k3 = ctr++;
                gcm_sm4_block_0bc(k0, k1, k2, k3, rk, sT, lane);
                const uint32_t* cs = reinterpret_cast<const uint32_t*>(ct + pos);
                uint32_t*       pd = reinterpret_cast<uint32_t*>(pt + pos);
                pd[0] = cs[0] ^ api_bswap32(k0);
                pd[1] = cs[1] ^ api_bswap32(k1);
                pd[2] = cs[2] ^ api_bswap32(k2);
                pd[3] = cs[3] ^ api_bswap32(k3);
                pos += 16u;
            }
        }
        while (mlen - pos >= 16u) {
            uint32_t k0 = c0, k1 = c1, k2 = c2, k3 = ctr++;
            gcm_sm4_block_0bc(k0, k1, k2, k3, rk, sT, lane);
            uint32_t ks[4] = {k0, k1, k2, k3};
            for (int i = 0; i < 16; ++i) {
                uint8_t kb = (uint8_t)(ks[i >> 2] >> (24 - 8 * (i & 3)));
                pt[pos + i] = (uint8_t)(ct[pos + i] ^ kb);
            }
            pos += 16u;
        }
        if (pos < mlen) {
            size_t rem = mlen - pos;
            uint32_t k0 = c0, k1 = c1, k2 = c2, k3 = ctr++;
            gcm_sm4_block_0bc(k0, k1, k2, k3, rk, sT, lane);
            uint32_t ks[4] = {k0, k1, k2, k3};
            for (size_t i = 0; i < rem; ++i) {
                uint8_t kb = (uint8_t)(ks[i >> 2] >> (24 - 8 * (int)(i & 3u)));
                pt[pos + i] = (uint8_t)(ct[pos + i] ^ kb);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Host GF(2^128) Helpers for Single-Stream Partial Tag Combination & Short AAD/Tail
// ----------------------------------------------------------------------------
struct HostGf128 { uint64_t hi; uint64_t lo; };

static inline uint32_t host_brev32(uint32_t x) noexcept {
    x = ((x >> 1) & 0x55555555u) | ((x & 0x55555555u) << 1);
    x = ((x >> 2) & 0x33333333u) | ((x & 0x33333333u) << 2);
    x = ((x >> 4) & 0x0f0f0f0fu) | ((x & 0x0f0f0f0fu) << 4);
    x = ((x >> 8) & 0x00ff00ffu) | ((x & 0x00ff00ffu) << 8);
    return (x >> 16) | (x << 16);
}

static inline HostGf128 host_gf128_from_rev(ulonglong2 r) noexcept {
    uint32_t w0 = host_brev32((uint32_t)r.x);
    uint32_t w1 = host_brev32((uint32_t)(r.x >> 32));
    uint32_t w2 = host_brev32((uint32_t)r.y);
    uint32_t w3 = host_brev32((uint32_t)(r.y >> 32));
    return {((uint64_t)w0 << 32) | (uint64_t)w1, ((uint64_t)w2 << 32) | (uint64_t)w3};
}

static inline HostGf128 host_gf128_load_be(const uint8_t b[16]) noexcept {
    uint64_t hi = 0, lo = 0;
    for (int i = 0; i < 8; ++i) hi = (hi << 8) | (uint64_t)b[i];
    for (int i = 8; i < 16; ++i) lo = (lo << 8) | (uint64_t)b[i];
    return {hi, lo};
}

static inline void host_gf128_store_be(const HostGf128& v, uint8_t b[16]) noexcept {
    uint64_t hi = v.hi, lo = v.lo;
    for (int i = 7; i >= 0; --i) { b[i] = (uint8_t)(hi & 0xFFu); hi >>= 8; }
    for (int i = 15; i >= 8; --i) { b[i] = (uint8_t)(lo & 0xFFu); lo >>= 8; }
}

#ifdef OPENSMX_SM4_HOST_PCLMUL
// GHASH numbers coefficients from the MSB. Reflect each 64-bit word
// before carry-less multiplication, putting coefficient zero in bit zero.
__attribute__((target("pclmul,sse2")))
static HostGf128 host_gf128_mul_pclmul(HostGf128 x, HostGf128 y) noexcept {
    const auto a = host_gf128_from_rev(make_ulonglong2(x.hi, x.lo));
    const auto b = host_gf128_from_rev(make_ulonglong2(y.hi, y.lo));
    const __m128i u = _mm_set_epi64x(a.lo, a.hi);
    const __m128i v = _mm_set_epi64x(b.lo, b.hi);
    const __m128i mid = _mm_xor_si128(_mm_clmulepi64_si128(u, v, 0x01),
                                      _mm_clmulepi64_si128(u, v, 0x10));
    __m128i lo = _mm_xor_si128(_mm_clmulepi64_si128(u, v, 0x00), _mm_slli_si128(mid, 8));
    const __m128i hi = _mm_xor_si128(_mm_clmulepi64_si128(u, v, 0x11), _mm_srli_si128(mid, 8));
    // Fold the high half modulo x^128 + x^7 + x^2 + x + 1, then its carry.
    const __m128i poly = _mm_set_epi64x(0, 0x87);
    const __m128i t = _mm_clmulepi64_si128(hi, poly, 0x01);
    lo = _mm_xor_si128(lo, _mm_clmulepi64_si128(hi, poly, 0x00));
    lo = _mm_xor_si128(lo, _mm_slli_si128(t, 8));
    lo = _mm_xor_si128(lo, _mm_clmulepi64_si128(t, poly, 0x01));
    return host_gf128_from_rev(make_ulonglong2(_mm_cvtsi128_si64(lo),
                                                _mm_cvtsi128_si64(_mm_srli_si128(lo, 8))));
}
#endif

static inline HostGf128 host_gf128_mul(HostGf128 x, HostGf128 y) noexcept {
#ifdef OPENSMX_SM4_HOST_PCLMUL
    if (__builtin_cpu_supports("pclmul")) return host_gf128_mul_pclmul(x, y);
#endif
    uint64_t zhi = 0, zlo = 0;
    uint64_t vhi = y.hi, vlo = y.lo;
    for (int i = 0; i < 128; ++i) {
        uint64_t bit = (i < 64) ? ((x.hi >> (63 - i)) & 1ULL) : ((x.lo >> (127 - i)) & 1ULL);
        uint64_t mask = 0ULL - bit;
        zhi ^= (vhi & mask);
        zlo ^= (vlo & mask);
        uint64_t lsb = vlo & 1ULL;
        vlo = (vlo >> 1) | (vhi << 63);
        vhi = (vhi >> 1) ^ (lsb ? 0xE100000000000000ULL : 0ULL);
    }
    return {zhi, zlo};
}

static inline HostGf128 host_gf128_pow(HostGf128 h, uint64_t exp) noexcept {
    HostGf128 res{0x8000000000000000ULL, 0ULL}; // polynomial 1
    HostGf128 base = h;
    while (exp > 0ULL) {
        if (exp & 1ULL) res = host_gf128_mul(res, base);
        base = host_gf128_mul(base, base);
        exp >>= 1;
    }
    return res;
}

// A balanced partition of units among warps has at most two nonempty
// lengths. Compute H^length once per distinct length, scoped to this call.
// AAD partitions use individual blocks, payload partitions use 1024-block tiles.
static void host_ghash_combine(HostGf128& y, HostGf128 h, const ulonglong2* parts,
                               size_t warps, uint64_t units, uint64_t blocks_per_unit) {
    if (!warps) return;
    const uint64_t small = units / warps;
    HostGf128 weights[2]{};
    SecureZeroGuard wipe_weights(weights, sizeof weights);
    if (small) weights[0] = host_gf128_pow(h, small * blocks_per_unit);
    if (units % warps) weights[1] = host_gf128_pow(h, (small + 1) * blocks_per_unit);
    uint64_t begin = 0;
    for (size_t w = 0; w < warps; ++w) {
        const uint64_t end = ((w + 1) * units) / warps;
        const uint64_t length = end - begin;
        begin = end;
        if (!length) continue;
        const HostGf128 part = host_gf128_from_rev(parts[w]);
        y = host_gf128_mul(y, weights[length - small]);
        y.hi ^= part.hi;
        y.lo ^= part.lo;
    }
}

static inline void host_ghash_update_small(HostGf128& y, const uint8_t* data, size_t len, HostGf128 h) noexcept {
    size_t pos = 0;
    while (len - pos >= 16u) {
        HostGf128 b = host_gf128_load_be(data + pos);
        y.hi ^= b.hi; y.lo ^= b.lo;
        y = host_gf128_mul(y, h);
        pos += 16u;
    }
    if (pos < len) {
        uint8_t pad[16] = {0};
        std::memcpy(pad, data + pos, len - pos);
        HostGf128 b = host_gf128_load_be(pad);
        y.hi ^= b.hi; y.lo ^= b.lo;
        y = host_gf128_mul(y, h);
    }
}

static inline void host_gcm_inc32(uint8_t cb[16], uint64_t delta) noexcept {
    uint32_t c = ((uint32_t)cb[12]<<24)|((uint32_t)cb[13]<<16)|((uint32_t)cb[14]<<8)|cb[15];
    c += (uint32_t)delta;
    cb[12] = (uint8_t)(c >> 24); cb[13] = (uint8_t)(c >> 16);
    cb[14] = (uint8_t)(c >> 8);  cb[15] = (uint8_t)c;
}

static inline Status ensure_gcm_kernel_smem() noexcept {
    cudaError_t e1 = cudaFuncSetAttribute(k_sm4_gcm_bs32_fused<false>,
                                          cudaFuncAttributeMaxDynamicSharedMemorySize, 94208);
    if (e1 != cudaSuccess) { (void)cudaGetLastError(); return cuda_err_to_status(e1); }
    cudaError_t e2 = cudaFuncSetAttribute(k_sm4_gcm_bs32_fused<true>,
                                          cudaFuncAttributeMaxDynamicSharedMemorySize, 94208);
    if (e2 != cudaSuccess) { (void)cudaGetLastError(); return cuda_err_to_status(e2); }
    cudaError_t e3 = cudaFuncSetAttribute(k_sm4_gcm_ghash_only,
                                          cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    if (e3 != cudaSuccess) { (void)cudaGetLastError(); return cuda_err_to_status(e3); }
#ifdef OPENSMX_HAS_SM4_GCM_C90
    if (query_gpu_hw_info().cc_major >= 9) {
        cudaError_t e4 = c90::ensure_gcm_c90_smem();
        if (e4 != cudaSuccess) { (void)cudaGetLastError(); return cuda_err_to_status(e4); }
    }
#endif
    return Status::Ok;
}

static Status gcm_single_impl(GpuWorkspace& ws, const uint8_t key[16],
                              const uint8_t* iv, size_t iv_len,
                              const uint8_t* aad, size_t aad_len,
                              const uint8_t* in, uint8_t* out, size_t len_bytes,
                              uint8_t* tag_io, size_t tag_len, bool is_decrypt) {
    if (!key || !iv || iv_len == 0u || !tag_io || !gcm_api_valid_tag_len(tag_len)) return Status::InvalidArg;
    if (aad_len > 0u && !aad) return Status::InvalidArg;
    if (len_bytes > 0u && (!in || !out)) return Status::InvalidArg;
    if (iv_len >= (1ULL << 61) || aad_len >= (1ULL << 61) || len_bytes > GCM_API_MAX_PAYLOAD_BYTES)
        return Status::Overflow;
    if (!ws.is_valid()) return Status::NotAvailable;

    // For tiny single-message payloads (< 16 full blocks and short AAD), CPU reference avoids launch overhead
    // while still honoring exact workspace availability semantics; callers with >= 256B payload or >= 16 KiB AAD execute on GPU.
    Sm4ApiRk rk_arg{};
    SecureZeroGuard rk_guard(&rk_arg, sizeof(rk_arg));
    sm4_set_key_cpu(key, rk_arg.rk, false);

    uint8_t zero16[16] = {0};
    uint8_t h_bytes[16] = {0};
    SecureZeroGuard h_guard(h_bytes, sizeof(h_bytes));
    sm4_ecb_block_cpu(zero16, h_bytes, rk_arg.rk);
    HostGf128 h_host = host_gf128_load_be(h_bytes);

    uint8_t j0[16] = {0};
    SecureZeroGuard j0_guard(j0, sizeof(j0));
    if (iv_len == 12u) {
        std::memcpy(j0, iv, 12u);
        j0[12] = 0u; j0[13] = 0u; j0[14] = 0u; j0[15] = 1u;
    } else {
        HostGf128 y_iv{0ULL, 0ULL};
        host_ghash_update_small(y_iv, iv, iv_len, h_host);
        uint8_t lb[16] = {0};
        uint64_t iv_bits = (uint64_t)iv_len * 8ULL;
        for (int i = 0; i < 8; ++i) lb[8 + i] = (uint8_t)(iv_bits >> (56 - 8 * i));
        HostGf128 lbh = host_gf128_load_be(lb);
        y_iv.hi ^= lbh.hi; y_iv.lo ^= lbh.lo;
        y_iv = host_gf128_mul(y_iv, h_host);
        host_gf128_store_be(y_iv, j0);
    }

    uint8_t e_j0[16] = {0};
    SecureZeroGuard ej0_guard(e_j0, sizeof(e_j0));
    sm4_ecb_block_cpu(j0, e_j0, rk_arg.rk);

    const uint64_t n_full     = (uint64_t)(len_bytes / 16u);
    const size_t   full_bytes = (size_t)(n_full * 16ULL);
    const size_t   tail_bytes = len_bytes - full_bytes;
    const uint64_t aad_full   = (uint64_t)(aad_len / 16u);
    const bool use_gpu_aad    = (aad_full >= 1024ULL);
    const bool use_gpu_body   = (n_full > 0ULL);

    auto* impl = ws.impl();
    cudaStream_t stream = impl->stream;

    // Ensure cached per-key GHASH tables in GpuWorkspace (64 KiB M_H512 + 8 KiB H_pows)
    if (use_gpu_aad || use_gpu_body) {
        Status smst = ensure_gcm_kernel_smem();
        if (smst != Status::Ok) return smst;

        Status sst = impl->ensure_sm4_gcm_slab(GCM_SLAB_BYTES);
        if (sst != Status::Ok) return sst;

        if (!impl->sm4_gcm_valid || std::memcmp(impl->sm4_gcm_key, key, 16u) != 0) {
            uint4 h_le{};
            std::memcpy(&h_le, h_bytes, 16u);
            k_sm4_gcm_build_tables<<<1, 256, 0, stream>>>(h_le, rk_arg, impl->sm4_gcm_dev);
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) { impl->last_st = cuda_err_to_status(err); return impl->last_st; }
#ifdef OPENSMX_HAS_SM4_GCM_C90
            c90::Sm4GcmUMaskFull um_tmp{};
            c90::build_gcm_umask_host(rk_arg.rk, um_tmp);
            std::memcpy(impl->sm4_gcm_umask, um_tmp.u, sizeof(impl->sm4_gcm_umask));
            secure_zero(&um_tmp, sizeof(um_tmp));
#endif
            std::memcpy(impl->sm4_gcm_key, key, 16u);
            impl->sm4_gcm_valid = true;
        }
    }

    const GpuHwInfo hw = query_gpu_hw_info();
    const int sms = hw.num_sms;
    HostGf128 y_total{0ULL, 0ULL};

    // 1. GHASH over AAD
    if (aad_len > 0u) {
        if (!use_gpu_aad) {
            host_ghash_update_small(y_total, aad, aad_len, h_host);
        } else {
            const size_t aad_full_bytes = (size_t)(aad_full * 16ULL);
            const size_t grid_aad = (size_t)std::min<uint64_t>(
                std::max<uint64_t>(1ULL, (aad_full + 4095ULL) / 4096ULL), (uint64_t)sms);
            const size_t n_warps_aad = grid_aad * 8u;
            const size_t need_aad = GpuWorkspace::Impl::align256(aad_full_bytes)
                                  + GpuWorkspace::Impl::align256(n_warps_aad * sizeof(ulonglong2));
            Status ast = impl->ensure_dev_arena(need_aad);
            if (ast != Status::Ok) return ast;
            impl->begin_dev_frame();
            uint4*      d_aad  = impl->bump_dev<uint4>((size_t)aad_full);
            ulonglong2* d_part = impl->bump_dev<ulonglong2>(n_warps_aad);
            cudaError_t err = cudaMemcpyAsync(d_aad, aad, aad_full_bytes, cudaMemcpyHostToDevice, stream);
            if (err != cudaSuccess) { (void)cudaGetLastError(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }
            k_sm4_gcm_ghash_only<<<(unsigned)grid_aad, 256, 65536, stream>>>(d_aad, d_part, aad_full, impl->sm4_gcm_dev);
            err = cudaGetLastError();
            if (err != cudaSuccess) { impl->last_st = cuda_err_to_status(err); return impl->last_st; }
            std::vector<ulonglong2> h_part(n_warps_aad);
            err = cudaMemcpyAsync(h_part.data(), d_part, n_warps_aad * sizeof(ulonglong2), cudaMemcpyDeviceToHost, stream);
            if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
            if (err != cudaSuccess) { (void)cudaGetLastError(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }
            host_ghash_combine(y_total, h_host, h_part.data(), n_warps_aad, aad_full, 1);
            if (aad_len > aad_full_bytes) {
                host_ghash_update_small(y_total, aad + aad_full_bytes, aad_len - aad_full_bytes, h_host);
            }
        }
    }

    // 2. Fused BS32 GCTR + 24 KiB 3-stage cp.async DMA + Parallel Stride-64 GHASH over full 16B payload blocks
    uint4* d_out = nullptr;
    const bool disjoint = impl->owns_stream && can_stream_output(in, out, len_bytes);
    bool overlap = !is_decrypt && disjoint;
    cuda_detail::HostTransfer stage;
    host::Suffix suffix;
    size_t gpu_bytes = full_bytes;
    if (use_gpu_body) {
        if (full_bytes > SIZE_MAX / 2u - 65536u) return Status::Overflow;
        uint8_t cb1[16];
        std::memcpy(cb1, j0, 16u);
        host_gcm_inc32(cb1, 1ULL);
        uint32_t c0 = ((uint32_t)cb1[ 0]<<24)|((uint32_t)cb1[ 1]<<16)|((uint32_t)cb1[ 2]<<8)|cb1[ 3];
        uint32_t c1 = ((uint32_t)cb1[ 4]<<24)|((uint32_t)cb1[ 5]<<16)|((uint32_t)cb1[ 6]<<8)|cb1[ 7];
        uint32_t c2 = ((uint32_t)cb1[ 8]<<24)|((uint32_t)cb1[ 9]<<16)|((uint32_t)cb1[10]<<8)|cb1[11];
        uint32_t c3 = ((uint32_t)cb1[12]<<24)|((uint32_t)cb1[13]<<16)|((uint32_t)cb1[14]<<8)|cb1[15];

        bool ready = false;
        if (disjoint && separate_tag(in, len_bytes, tag_io, tag_len) &&
            separate_tag(out, len_bytes, tag_io, tag_len)) {
            const auto err = host_access(ready, stream, {in, out});
            if (err != cudaSuccess) return impl->last_st = cuda_err_to_status(err);
        }
        if (ready) {
            gpu_bytes = suffix.prepare(in, out, full_bytes, rk_arg.rk, {c0, c1, c2, c3},
                                       is_decrypt ? host::Mode::Authenticate : host::Mode::Seal, h_bytes);
        }
        overlap = overlap && !suffix.parts;
        const size_t gpu_blocks = gpu_bytes / 16;
        const uint64_t n_tiles_total = gpu_blocks / 1024ULL;
        const uint64_t main_blocks   = n_tiles_total * 1024ULL;
        const uint32_t rem_blocks    = (uint32_t)(gpu_blocks - main_blocks); // 0 .. 1023
        const size_t   grid          = (n_tiles_total > 0ULL)
            ? (size_t)std::min<uint64_t>(std::max<uint64_t>(1ULL, (n_tiles_total + 7ULL) / 8ULL), (uint64_t)sms)
            : 0u;
        const size_t   n_warps       = grid * 8u;
        // Every chunk starts at a complete 1024-block tile. The last chunk
        // can also contain a partial tile, whose GHASH occupies the final slot.
        constexpr size_t tiles_per_chunk = COPY_CHUNK_BYTES / (16u * 1024u);
        const size_t chunks = overlap ? 1 + (gpu_bytes - 1) / COPY_CHUNK_BYTES : 1;
        const size_t n_part_slots = n_warps * chunks + (rem_blocks > 0u ? 1u : 0u);
        if (n_part_slots > (SIZE_MAX - 2 * GpuWorkspace::Impl::align256(gpu_bytes) - 255) / sizeof(ulonglong2))
            return Status::Overflow;
        const size_t   need          = GpuWorkspace::Impl::align256(gpu_bytes) * 2u
                                     + GpuWorkspace::Impl::align256(n_part_slots * sizeof(ulonglong2));
        Status ast = impl->ensure_dev_arena(need);
        if (ast != Status::Ok) return ast;
        impl->begin_dev_frame();
        uint4*      d_in   = impl->bump_dev<uint4>((size_t)gpu_blocks);
        d_out              = impl->bump_dev<uint4>((size_t)gpu_blocks);
        ulonglong2* d_part = impl->bump_dev<ulonglong2>(n_part_slots);
        std::vector<ulonglong2> h_part(n_part_slots);

        cudaError_t err = cudaSuccess;

        auto transform = [&](size_t start, size_t count, size_t piece) -> cudaError_t {
            const uint64_t tiles = count / 1024u;
            uint4* src = d_in + start;
            uint4* dst = d_out + start;
            ulonglong2* parts = d_part + piece * n_warps;
            const uint32_t counter = c3 + (uint32_t)start;
            cudaError_t err = cudaSuccess;
            if (tiles) {
                const bool enable_stagger = (count >= 131072ULL); // >= 2 MiB
#ifdef OPENSMX_HAS_SM4_GCM_C90
                if (hw.cc_major >= 9) {
                    const auto* um_ptr = reinterpret_cast<const c90::Sm4GcmUMaskFull*>(impl->sm4_gcm_umask);
                    err = c90::launch_gcm_bs32_fused_c90(is_decrypt, src, dst, parts,
                                                         c0, c1, c2, counter, tiles,
                                                         impl->sm4_gcm_dev, *um_ptr,
                                                         (unsigned)grid, enable_stagger, stream);
                } else
#endif
                {
                    if (is_decrypt) {
                        k_sm4_gcm_bs32_fused<true><<<(unsigned)grid, 256, 94208, stream>>>(
                            src, dst, parts, c0, c1, c2, counter, tiles, impl->sm4_gcm_dev, enable_stagger);
                    } else {
                        k_sm4_gcm_bs32_fused<false><<<(unsigned)grid, 256, 94208, stream>>>(
                            src, dst, parts, c0, c1, c2, counter, tiles, impl->sm4_gcm_dev, enable_stagger);
                    }
                    err = cudaGetLastError();
                }
                if (err != cudaSuccess) return err;
            }
            if (count % 1024u) {
                const uint32_t c3_tail = c3 + (uint32_t)main_blocks;
                if (is_decrypt) {
                    k_sm4_gcm_tail_blocks<true><<<1, 256, 0, stream>>>(
                        d_in + main_blocks, d_out + main_blocks, d_part + n_part_slots - 1,
                        rk_arg, c0, c1, c2, c3_tail, rem_blocks, impl->sm4_gcm_dev);
                } else {
                    k_sm4_gcm_tail_blocks<false><<<1, 256, 0, stream>>>(
                        d_in + main_blocks, d_out + main_blocks, d_part + n_part_slots - 1,
                        rk_arg, c0, c1, c2, c3_tail, rem_blocks, impl->sm4_gcm_dev);
                }
                err = cudaGetLastError();
                if (err != cudaSuccess) return err;
            }
            return cudaSuccess;
        };
        suffix.start(is_decrypt ? host::Mode::Authenticate : host::Mode::Seal);
        if (overlap) {
            err = sm4_stream_chunks(in, out, d_in, d_out, gpu_bytes, stream, transform);
        } else {
            if (disjoint && !suffix.parts) err = stage.init(in, gpu_bytes, out);
            if (err == cudaSuccess && stage.active()) err = cudaStreamSynchronize(stream);
            if (err == cudaSuccess) err = stage.send(d_in, in, gpu_bytes, stream);
            if (err == cudaSuccess) err = transform(0, gpu_blocks, 0);
        }
        if (err != cudaSuccess) { (void)cudaGetLastError(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }

        err = cudaMemcpyAsync(h_part.data(), d_part, n_part_slots * sizeof(ulonglong2), cudaMemcpyDeviceToHost, stream);
        if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) { (void)cudaGetLastError(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }

        // Fold partial hashes in message order, independent of transfer completion.
        for (size_t i = 0; i < chunks; ++i) {
            const uint64_t tiles = overlap ? std::min<uint64_t>(tiles_per_chunk, n_tiles_total - i * tiles_per_chunk)
                                           : n_tiles_total;
            host_ghash_combine(y_total, h_host, h_part.data() + i * n_warps, n_warps, tiles, 1024);
        }
        if (rem_blocks > 0u) {
            HostGf128 p = host_gf128_from_rev(h_part.back());
            y_total = host_gf128_mul(y_total, host_gf128_pow(h_host, (uint64_t)rem_blocks));
            y_total.hi ^= p.hi; y_total.lo ^= p.lo;
        }
        if (suffix.parts) {
            suffix.finish();
            auto weight = host_gf128_pow(h_host, host::Suffix::chunk / 16);
            for (size_t i = 0; i < suffix.parts; ++i) {
                const auto tag = host_gf128_load_be(suffix.hash(i));
                y_total = host_gf128_mul(y_total, weight);
                y_total.hi ^= tag.hi;
                y_total.lo ^= tag.lo;
            }
        }
    }

    // 3. Final < 16B tail block (staged in tail_tmp so host `out` is untouched until tag passes!)
    uint8_t tail_tmp[16] = {0};
    SecureZeroGuard tail_guard(tail_tmp, sizeof(tail_tmp));
    if (tail_bytes > 0u) {
        uint8_t cb_tail[16];
        std::memcpy(cb_tail, j0, 16u);
        host_gcm_inc32(cb_tail, 1ULL + n_full);
        uint8_t ks[16] = {0};
        SecureZeroGuard ks_guard(ks, sizeof(ks));
        sm4_ecb_block_cpu(cb_tail, ks, rk_arg.rk);
        uint8_t ct_tail[16] = {0};
        for (size_t i = 0; i < tail_bytes; ++i) {
            tail_tmp[i] = (uint8_t)(in[full_bytes + i] ^ ks[i]);
            ct_tail[i]  = is_decrypt ? in[full_bytes + i] : tail_tmp[i];
        }
        HostGf128 tb = host_gf128_load_be(ct_tail);
        y_total.hi ^= tb.hi; y_total.lo ^= tb.lo;
        y_total = host_gf128_mul(y_total, h_host);
    }

    // 4. Fold 128-bit length block [len(A)_64 || len(C)_64] and finalize tag
    uint8_t len_blk[16] = {0};
    uint64_t aad_bits = (uint64_t)aad_len * 8ULL;
    uint64_t msg_bits = (uint64_t)len_bytes * 8ULL;
    for (int i = 0; i < 8; ++i) {
        len_blk[i]     = (uint8_t)(aad_bits >> (56 - 8 * i));
        len_blk[8 + i] = (uint8_t)(msg_bits >> (56 - 8 * i));
    }
    HostGf128 lb = host_gf128_load_be(len_blk);
    y_total.hi ^= lb.hi; y_total.lo ^= lb.lo;
    y_total = host_gf128_mul(y_total, h_host);

    uint8_t s_bytes[16] = {0};
    uint8_t exp_tag[16] = {0};
    SecureZeroGuard s_guard(s_bytes, sizeof(s_bytes));
    SecureZeroGuard tag_guard(exp_tag, sizeof(exp_tag));
    host_gf128_store_be(y_total, s_bytes);
    for (size_t i = 0; i < tag_len; ++i) exp_tag[i] = (uint8_t)(s_bytes[i] ^ e_j0[i]);

    if (is_decrypt) {
        uint8_t diff = 0u;
        for (size_t i = 0; i < tag_len; ++i) diff |= (uint8_t)(exp_tag[i] ^ tag_io[i]);
        if (diff != 0u) {
            if (use_gpu_body && d_out) {
                (void)cudaMemsetAsync(d_out, 0, gpu_bytes, stream);
                (void)cudaStreamSynchronize(stream);
            }
            impl->last_st = Status::VerifyFailed;
            return Status::VerifyFailed;
        }
    }

    // Tag verified (or encrypt mode): commit output to host buffer
    if (use_gpu_body && !overlap) {
        if (is_decrypt) suffix.start(host::Mode::Ctr);
        cudaError_t err = stage.active() ? stage.receive(out, d_out, gpu_bytes, stream)
                                         : cudaMemcpyAsync(out, d_out, gpu_bytes, cudaMemcpyDeviceToHost, stream);
        if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) { (void)cudaGetLastError(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }
    }
    suffix.finish();
    if (tail_bytes > 0u) std::memcpy(out + full_bytes, tail_tmp, tail_bytes);
    if (!is_decrypt) std::memcpy(tag_io, exp_tag, tag_len);

    impl->last_st = Status::Ok;
    return Status::Ok;
}

// Each chunk uses disjoint spans of the original device buffers.
// Keep sparse layouts, aliasing and externally ordered streams on the
// original one-stream path.
static bool batch_can_overlap(const uint8_t* src, const uint8_t* dst,
                              const size_t* offsets, const size_t* lengths,
                              size_t n, size_t bytes) {
    if (n < 4096u || bytes < (8u << 20) || bytes % n) return false;
    const uintptr_t a = reinterpret_cast<uintptr_t>(src);
    const uintptr_t b = reinterpret_cast<uintptr_t>(dst);
    if ((a > b ? a - b : b - a) < bytes) return false;
    const size_t len = bytes / n;
    for (size_t i = 0; i < n; ++i)
        if (lengths[i] != len || offsets[i] != i * len) return false;
    return true;
}

template<class Launch>
static cudaError_t batch_overlap(cudaStream_t primary, const uint8_t* src, uint8_t* dst,
                                  uint8_t* d_src, uint8_t* d_dst, size_t n, size_t bytes,
                                  Launch launch) {
    // Keep transfers on whole messages. For large packets a fixed byte
    // count can shrink the grid to a single block. Aim for at least 16
    // blocks per full chunk and cap the count before multiplying by unit.
    const size_t unit = bytes / n;
    const size_t batch_chunk = std::min(n, std::max<size_t>(COPY_CHUNK_BYTES / unit,
                                                           16u * GCM_ENCRYPT_THREADS));
    bool used = false;
    const auto duplex = cuda_detail::duplex_chunks(src, dst, d_src, d_dst, bytes, unit,
        batch_chunk * unit, primary,
        [&](size_t first, size_t count, size_t) { return launch(first, count, primary); }, used);
    if (used) return duplex;
    if (duplex != cudaSuccess) {
        // Initialization failed before the duplex path drained the input
        // stream. Keys and offsets may still refer to caller-owned pages.
        (void)cudaStreamSynchronize(primary);
        return duplex;
    }
    // Finish uploading metadata and keys before another stream reads them.
    cudaError_t err = cudaStreamSynchronize(primary);
    if (err != cudaSuccess) return err;
    cudaStream_t side = nullptr;
    err = cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking);
    if (err != cudaSuccess) return err;
    const size_t len = bytes / n;
    const size_t chunk = 1u + (n - 1u) / 2u;
    auto download = [&](size_t start, cudaStream_t stream) {
        const size_t count = std::min(chunk, n - start);
        return cudaMemcpyAsync(dst + start * len, d_dst + start * len,
                               count * len, cudaMemcpyDeviceToHost, stream);
    };
    size_t prev = 0;
    cudaStream_t previous = nullptr;
    // Submit the next H2D and kernel before issuing the previous D2H.
    // D2H to ordinary pageable memory may block the submitting thread.
    for (size_t first = 0; first < n && err == cudaSuccess; first += chunk) {
        cudaStream_t stream = previous == primary ? side : primary;
        const size_t count = std::min(chunk, n - first);
        err = cudaMemcpyAsync(d_src + first * len, src + first * len,
                              count * len, cudaMemcpyHostToDevice, stream);
        if (err == cudaSuccess) err = launch(first, count, stream);
        if (err == cudaSuccess && previous) err = download(prev, previous);
        prev = first;
        previous = stream;
    }
    if (err == cudaSuccess) err = download(prev, previous);
    // Both streams must release the key arena even after a failed enqueue.
    const cudaError_t done_side = cudaStreamSynchronize(side);
    const cudaError_t done_main = cudaStreamSynchronize(primary);
    const cudaError_t released = cudaStreamDestroy(side);
    if (err != cudaSuccess) return err;
    if (done_side != cudaSuccess) return done_side;
    if (done_main != cudaSuccess) return done_main;
    return released;
}

static Status validate_gcm_batch_spans(const uint8_t* keys16, const uint8_t* ivs12,
                                       const uint8_t* aads, const size_t* aad_offsets, const size_t* aad_lengths,
                                       const uint8_t* in_msgs, const uint8_t* out_msgs,
                                       const size_t* msg_offsets, const size_t* msg_lengths,
                                       const uint8_t* tags, size_t tag_len, size_t n_msgs,
                                       size_t& max_aad_end, size_t& max_msg_end) {
    max_aad_end = 0;
    max_msg_end = 0;
    if (!gcm_api_valid_tag_len(tag_len)) return Status::InvalidArg;
    if (!keys16 || !ivs12 || !aad_offsets || !aad_lengths || !msg_offsets || !msg_lengths || !tags)
        return Status::InvalidArg;
    if (n_msgs > (SIZE_MAX - 255u) / 16u || n_msgs > SIZE_MAX / sizeof(size_t)) return Status::Overflow;
    for (size_t i = 0; i < n_msgs; ++i) {
        if (aad_lengths[i] >= (1ULL << 61) || msg_lengths[i] > GCM_API_MAX_PAYLOAD_BYTES)
            return Status::Overflow;
        if (aad_lengths[i] > 0u) {
            if (!aads) return Status::InvalidArg;
            if (aad_offsets[i] > SIZE_MAX - aad_lengths[i]) return Status::Overflow;
            size_t end = aad_offsets[i] + aad_lengths[i];
            if (end > max_aad_end) max_aad_end = end;
        }
        if (msg_lengths[i] > 0u) {
            if (!in_msgs || !out_msgs) return Status::InvalidArg;
            if (msg_offsets[i] > SIZE_MAX - msg_lengths[i]) return Status::Overflow;
            size_t end = msg_offsets[i] + msg_lengths[i];
            if (end > max_msg_end) max_msg_end = end;
        }
    }
    return Status::Ok;
}

// Match the order and alignment of the workspace slices below. Checking the
// end of each span alone does not cover padding or the second payload copy.
static bool batch_workspace_size(size_t& bytes, size_t iv, size_t aad, size_t payload,
                                 size_t offsets, size_t tags, size_t flags = 0) {
    bytes = 0;
    for (const size_t size : {iv, aad, payload, payload, offsets, offsets, offsets, offsets, tags, flags}) {
        if (size > SIZE_MAX - 255u) return false;
        const size_t aligned = GpuWorkspace::Impl::align256(size);
        if (aligned > SIZE_MAX - bytes) return false;
        bytes += aligned;
    }
    return true;
}

} // namespace

Status gcm_encrypt(GpuWorkspace& ws, const uint8_t key[16],
                   const uint8_t* iv, size_t iv_len,
                   const uint8_t* aad, size_t aad_len,
                   const uint8_t* pt, uint8_t* ct_out, size_t len_bytes,
                   uint8_t* tag_out, size_t tag_len) {
    return gcm_single_impl(ws, key, iv, iv_len, aad, aad_len, pt, ct_out, len_bytes, tag_out, tag_len, false);
}

Status gcm_decrypt(GpuWorkspace& ws, const uint8_t key[16],
                   const uint8_t* iv, size_t iv_len,
                   const uint8_t* aad, size_t aad_len,
                   const uint8_t* ct, uint8_t* pt_out, size_t len_bytes,
                   const uint8_t* tag, size_t tag_len) {
    return gcm_single_impl(ws, key, iv, iv_len, aad, aad_len, ct, pt_out, len_bytes,
                           const_cast<uint8_t*>(tag), tag_len, true);
}

bool sm4_gcm_encrypt_cuda(const uint8_t key[16],
                          const uint8_t* iv, size_t iv_len,
                          const uint8_t* aad, size_t aad_len,
                          const uint8_t* pt, uint8_t* ct_out, size_t len_bytes,
                          uint8_t* tag_out, size_t tag_len) {
    GpuWorkspace ws;
    return gcm_encrypt(ws, key, iv, iv_len, aad, aad_len, pt, ct_out, len_bytes, tag_out, tag_len) == Status::Ok;
}

bool sm4_gcm_decrypt_cuda(const uint8_t key[16],
                          const uint8_t* iv, size_t iv_len,
                          const uint8_t* aad, size_t aad_len,
                          const uint8_t* ct, uint8_t* pt_out, size_t len_bytes,
                          const uint8_t* tag, size_t tag_len) {
    GpuWorkspace ws;
    return gcm_decrypt(ws, key, iv, iv_len, aad, aad_len, ct, pt_out, len_bytes, tag, tag_len) == Status::Ok;
}

Status gcm_encrypt_batch(GpuWorkspace& ws,
                         const uint8_t* keys16, const uint8_t* ivs12,
                         const uint8_t* aads, const size_t* aad_offsets, const size_t* aad_lengths,
                         const uint8_t* pts, uint8_t* cts_out,
                         const size_t* msg_offsets, const size_t* msg_lengths,
                         uint8_t* tags_out, size_t tag_len, size_t n_msgs) {
    if (!gcm_api_valid_tag_len(tag_len)) return Status::InvalidArg;
    if (n_msgs == 0u) return Status::Ok;
    if (!ws.is_valid()) return Status::NotAvailable;

    size_t max_aad_end = 0, max_msg_end = 0;
    Status vst = validate_gcm_batch_spans(keys16, ivs12, aads, aad_offsets, aad_lengths,
                                          pts, cts_out, msg_offsets, msg_lengths,
                                          tags_out, tag_len, n_msgs, max_aad_end, max_msg_end);
    if (vst != Status::Ok) return vst;

    auto* impl = ws.impl();
    size_t key_bytes = n_msgs * 16u;
    size_t iv_bytes  = n_msgs * 12u;
    size_t off_bytes = n_msgs * sizeof(size_t);
    size_t tag_bytes = n_msgs * tag_len;
    size_t need_dev;
    if (!batch_workspace_size(need_dev, iv_bytes, max_aad_end, max_msg_end,
                              off_bytes, tag_bytes)) return Status::Overflow;
    Status ast = impl->ensure_dev_arena(need_dev);
    if (ast != Status::Ok) return ast;
    Status sst = impl->ensure_secret_arena(GpuWorkspace::Impl::align256(key_bytes));
    if (sst != Status::Ok) return sst;

    bool overlap = impl->owns_stream &&
        batch_can_overlap(pts, cts_out, msg_offsets, msg_lengths, n_msgs, max_msg_end);

    host::Packets packets;
    bool ready = false;
    if (overlap) {
        const auto err = host_access(ready, impl->stream,
            {keys16, ivs12, aads, aad_offsets, aad_lengths, msg_offsets, msg_lengths,
             pts, cts_out, tags_out});
        if (err != cudaSuccess) return impl->last_st = cuda_err_to_status(err);
    }
    if (ready) {
        const size_t original_count = n_msgs;
        const size_t unit = max_msg_end / n_msgs;
        n_msgs = packets.split(n_msgs, unit, max_aad_end, keys16, ivs12, aads, aad_offsets, aad_lengths,
                               msg_offsets, msg_lengths, pts, cts_out, nullptr, tags_out, tag_len, nullptr);
        overlap = n_msgs == original_count;
        key_bytes = n_msgs * 16u;
        iv_bytes  = n_msgs * 12u;
        off_bytes = n_msgs * sizeof(size_t);
        tag_bytes = n_msgs * tag_len;
        max_msg_end = n_msgs * unit;
    }
    impl->begin_dev_frame();
    impl->begin_secret_frame();
    uint8_t* d_keys = impl->bump_secret<uint8_t>(key_bytes);
    uint8_t* d_ivs  = impl->bump_dev<uint8_t>(iv_bytes);
    uint8_t* d_aads = (max_aad_end > 0u) ? impl->bump_dev<uint8_t>(max_aad_end) : nullptr;
    uint8_t* d_pts  = (max_msg_end > 0u) ? impl->bump_dev<uint8_t>(max_msg_end) : nullptr;
    uint8_t* d_cts  = (max_msg_end > 0u) ? impl->bump_dev<uint8_t>(max_msg_end) : nullptr;
    size_t*  d_aoff = impl->bump_dev<size_t>(n_msgs);
    size_t*  d_alen = impl->bump_dev<size_t>(n_msgs);
    size_t*  d_moff = impl->bump_dev<size_t>(n_msgs);
    size_t*  d_mlen = impl->bump_dev<size_t>(n_msgs);
    uint8_t* d_tags = impl->bump_dev<uint8_t>(tag_bytes);
    cudaStream_t stream = impl->stream;
    cudaError_t err = cudaMemcpyAsync(d_keys, keys16, key_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(d_ivs, ivs12, iv_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess && max_aad_end > 0u) err = cudaMemcpyAsync(d_aads, aads, max_aad_end, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess && max_msg_end > 0u) {
        if (!overlap) err = cudaMemcpyAsync(d_pts, pts, max_msg_end, cudaMemcpyHostToDevice, stream);
        if (err == cudaSuccess) err = cudaMemsetAsync(d_cts, 0, max_msg_end, stream);
    }
    if (err == cudaSuccess) err = cudaMemcpyAsync(d_aoff, aad_offsets, off_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(d_alen, aad_lengths, off_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(d_moff, msg_offsets, off_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(d_mlen, msg_lengths, off_bytes, cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) { (void)cudaGetLastError(); impl->scrub_secret_async(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }

    const int sms = query_gpu_hw_info().num_sms;
    auto launch = [&](size_t first, size_t count, cudaStream_t st) {
        const unsigned grid = gcm_encrypt_grid(count, sms);
        k_sm4_gcm_encrypt_batch<<<grid, GCM_ENCRYPT_THREADS, 0, st>>>(
            d_keys + first * 16u, d_ivs + first * 12u, d_aads, d_aoff + first, d_alen + first,
            d_pts, d_cts, d_moff + first, d_mlen + first, d_tags + first * tag_len, tag_len, count);
        return cudaGetLastError();
    };
    err = overlap ? batch_overlap(stream, pts, cts_out, d_pts, d_cts, n_msgs, max_msg_end, launch)
                  : launch(0, n_msgs, stream);
    impl->scrub_secret_async();
    if (err != cudaSuccess) { impl->last_st = cuda_err_to_status(err); return impl->last_st; }

    if (!overlap && max_msg_end > 0u) {
        err = cudaMemcpyAsync(cts_out, d_cts, max_msg_end, cudaMemcpyDeviceToHost, stream);
        if (err != cudaSuccess) { (void)cudaGetLastError(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }
    }
    err = cudaMemcpyAsync(tags_out, d_tags, tag_bytes, cudaMemcpyDeviceToHost, stream);
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) { (void)cudaGetLastError(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }

    impl->last_st = Status::Ok;
    return Status::Ok;
}

Status gcm_decrypt_batch(GpuWorkspace& ws,
                         const uint8_t* keys16, const uint8_t* ivs12,
                         const uint8_t* aads, const size_t* aad_offsets, const size_t* aad_lengths,
                         const uint8_t* cts, uint8_t* pts_out,
                         const size_t* msg_offsets, const size_t* msg_lengths,
                         const uint8_t* tags, size_t tag_len,
                         uint8_t* valid_out, size_t n_msgs) {
    if (!gcm_api_valid_tag_len(tag_len)) return Status::InvalidArg;
    if (n_msgs == 0u) return Status::Ok;
    if (!valid_out) return Status::InvalidArg;
    if (!ws.is_valid()) return Status::NotAvailable;

    size_t max_aad_end = 0, max_msg_end = 0;
    Status vst = validate_gcm_batch_spans(keys16, ivs12, aads, aad_offsets, aad_lengths,
                                          cts, pts_out, msg_offsets, msg_lengths,
                                          tags, tag_len, n_msgs, max_aad_end, max_msg_end);
    if (vst != Status::Ok) return vst;

    auto* impl = ws.impl();
    size_t key_bytes = n_msgs * 16u;
    size_t iv_bytes  = n_msgs * 12u;
    size_t off_bytes = n_msgs * sizeof(size_t);
    size_t tag_bytes = n_msgs * tag_len;
    size_t need_dev;
    if (!batch_workspace_size(need_dev, iv_bytes, max_aad_end, max_msg_end,
                              off_bytes, tag_bytes, n_msgs)) return Status::Overflow;
    Status ast = impl->ensure_dev_arena(need_dev);
    if (ast != Status::Ok) return ast;
    Status sst = impl->ensure_secret_arena(GpuWorkspace::Impl::align256(key_bytes));
    if (sst != Status::Ok) return sst;

    bool overlap = impl->owns_stream &&
        batch_can_overlap(cts, pts_out, msg_offsets, msg_lengths, n_msgs, max_msg_end);

    host::Packets packets;
    bool ready = false;
    if (overlap) {
        const auto err = host_access(ready, impl->stream,
            {keys16, ivs12, aads, aad_offsets, aad_lengths, msg_offsets, msg_lengths,
             cts, pts_out, tags, valid_out});
        if (err != cudaSuccess) return impl->last_st = cuda_err_to_status(err);
    }
    if (ready) {
        const size_t original_count = n_msgs;
        const size_t unit = max_msg_end / n_msgs;
        n_msgs = packets.split(n_msgs, unit, max_aad_end, keys16, ivs12, aads, aad_offsets, aad_lengths,
                               msg_offsets, msg_lengths, cts, pts_out, tags, nullptr, tag_len, valid_out);
        overlap = n_msgs == original_count;
        key_bytes = n_msgs * 16u;
        iv_bytes  = n_msgs * 12u;
        off_bytes = n_msgs * sizeof(size_t);
        tag_bytes = n_msgs * tag_len;
        max_msg_end = n_msgs * unit;
    }
    impl->begin_dev_frame();
    impl->begin_secret_frame();
    uint8_t* d_keys = impl->bump_secret<uint8_t>(key_bytes);
    uint8_t* d_ivs  = impl->bump_dev<uint8_t>(iv_bytes);
    uint8_t* d_aads = (max_aad_end > 0u) ? impl->bump_dev<uint8_t>(max_aad_end) : nullptr;
    uint8_t* d_cts  = (max_msg_end > 0u) ? impl->bump_dev<uint8_t>(max_msg_end) : nullptr;
    uint8_t* d_pts  = (max_msg_end > 0u) ? impl->bump_dev<uint8_t>(max_msg_end) : nullptr;
    size_t*  d_aoff = impl->bump_dev<size_t>(n_msgs);
    size_t*  d_alen = impl->bump_dev<size_t>(n_msgs);
    size_t*  d_moff = impl->bump_dev<size_t>(n_msgs);
    size_t*  d_mlen = impl->bump_dev<size_t>(n_msgs);
    uint8_t* d_tags = impl->bump_dev<uint8_t>(tag_bytes);
    uint8_t* d_val  = impl->bump_dev<uint8_t>(n_msgs);
    cudaStream_t stream = impl->stream;
    cudaError_t err = cudaMemcpyAsync(d_keys, keys16, key_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(d_ivs, ivs12, iv_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess && max_aad_end > 0u) err = cudaMemcpyAsync(d_aads, aads, max_aad_end, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess && max_msg_end > 0u) {
        if (!overlap) err = cudaMemcpyAsync(d_cts, cts, max_msg_end, cudaMemcpyHostToDevice, stream);
        if (err == cudaSuccess) err = cudaMemsetAsync(d_pts, 0, max_msg_end, stream);
    }
    if (err == cudaSuccess) err = cudaMemcpyAsync(d_aoff, aad_offsets, off_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(d_alen, aad_lengths, off_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(d_moff, msg_offsets, off_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(d_mlen, msg_lengths, off_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(d_tags, tags, tag_bytes, cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) { (void)cudaGetLastError(); impl->scrub_secret_async(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }

    const int sms = query_gpu_hw_info().num_sms;
    auto launch = [&](size_t first, size_t count, cudaStream_t st) {
        const unsigned grid = gcm_encrypt_grid(count, sms);
        k_sm4_gcm_decrypt_batch<<<grid, GCM_ENCRYPT_THREADS, 0, st>>>(
            d_keys + first * 16u, d_ivs + first * 12u, d_aads, d_aoff + first, d_alen + first,
            d_cts, d_pts, d_moff + first, d_mlen + first, d_tags + first * tag_len, tag_len, d_val + first, count);
        return cudaGetLastError();
    };
    err = overlap ? batch_overlap(stream, cts, pts_out, d_cts, d_pts, n_msgs, max_msg_end, launch)
                  : launch(0, n_msgs, stream);
    impl->scrub_secret_async();
    if (err != cudaSuccess) { impl->last_st = cuda_err_to_status(err); return impl->last_st; }

    if (!overlap && max_msg_end > 0u) {
        err = cudaMemcpyAsync(pts_out, d_pts, max_msg_end, cudaMemcpyDeviceToHost, stream);
        if (err != cudaSuccess) { (void)cudaGetLastError(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }
    }
    err = cudaMemcpyAsync(valid_out, d_val, n_msgs, cudaMemcpyDeviceToHost, stream);
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) { (void)cudaGetLastError(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }

    impl->last_st = Status::Ok;
    return Status::Ok;
}

bool sm4_gcm_encrypt_batch_cuda(const uint8_t* keys16, const uint8_t* ivs12,
                                const uint8_t* aads, const size_t* aad_offsets, const size_t* aad_lengths,
                                const uint8_t* pts, uint8_t* cts_out,
                                const size_t* msg_offsets, const size_t* msg_lengths,
                                uint8_t* tags_out, size_t tag_len, size_t n_msgs) {
    if (n_msgs == 0u) return gcm_api_valid_tag_len(tag_len);
    GpuWorkspace ws;
    return gcm_encrypt_batch(ws, keys16, ivs12, aads, aad_offsets, aad_lengths,
                             pts, cts_out, msg_offsets, msg_lengths, tags_out, tag_len, n_msgs) == Status::Ok;
}

bool sm4_gcm_decrypt_batch_cuda(const uint8_t* keys16, const uint8_t* ivs12,
                                const uint8_t* aads, const size_t* aad_offsets, const size_t* aad_lengths,
                                const uint8_t* cts, uint8_t* pts_out,
                                const size_t* msg_offsets, const size_t* msg_lengths,
                                const uint8_t* tags, size_t tag_len,
                                uint8_t* valid_out, size_t n_msgs) {
    if (n_msgs == 0u) return gcm_api_valid_tag_len(tag_len);
    GpuWorkspace ws;
    return gcm_decrypt_batch(ws, keys16, ivs12, aads, aad_offsets, aad_lengths,
                             cts, pts_out, msg_offsets, msg_lengths, tags, tag_len, valid_out, n_msgs) == Status::Ok;
}

namespace detail {

#ifdef OPENSMX_HAS_SM4_GCM_C90
static c90::Sm4GcmUMaskFull g_bench_gcm_umask{};
static bool                 g_bench_use_c90 = false;
#endif

size_t gcm_slab_bytes() {
    return GCM_SLAB_BYTES;
}

bool gcm_prepare_slab_dev(const uint8_t key[16], uint8_t* d_slab) {
    if (!key || !d_slab) return false;
    if (ensure_gcm_kernel_smem() != Status::Ok) return false;
    Sm4ApiRk rk_arg{};
    SecureZeroGuard rk_guard(&rk_arg, sizeof(rk_arg));
    sm4_set_key_cpu(key, rk_arg.rk, false);
#ifdef OPENSMX_HAS_SM4_GCM_C90
    g_bench_use_c90 = (query_gpu_hw_info().cc_major >= 9);
    if (g_bench_use_c90) c90::build_gcm_umask_host(rk_arg.rk, g_bench_gcm_umask);
#endif
    uint8_t zero16[16] = {0}, h_bytes[16] = {0};
    SecureZeroGuard h_guard(h_bytes, sizeof(h_bytes));
    sm4_ecb_block_cpu(zero16, h_bytes, rk_arg.rk);
    uint4 h_le{};
    std::memcpy(&h_le, h_bytes, 16u);
    k_sm4_gcm_build_tables<<<1, 256>>>(h_le, rk_arg, d_slab);
    if (cudaGetLastError() != cudaSuccess) return false;
    return cudaDeviceSynchronize() == cudaSuccess;
}

void gcm_launch_bs32_fused_dev(bool is_decrypt,
                               const void* d_in_u4, void* d_out_u4, void* d_partial_u64x2,
                               uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3_init,
                               uint64_t n_blocks, const uint8_t* d_slab,
                               unsigned grid, bool enable_stagger) {
    const uint64_t n_tiles_total = n_blocks / 1024ULL;
#ifdef OPENSMX_HAS_SM4_GCM_C90
    if (g_bench_use_c90) {
        (void)c90::launch_gcm_bs32_fused_c90(is_decrypt,
                                             static_cast<const uint4*>(d_in_u4),
                                             static_cast<uint4*>(d_out_u4),
                                             static_cast<ulonglong2*>(d_partial_u64x2),
                                             c0, c1, c2, c3_init, n_tiles_total,
                                             d_slab, g_bench_gcm_umask, grid, enable_stagger, 0);
        return;
    }
#endif
    if (is_decrypt) {
        k_sm4_gcm_bs32_fused<true><<<grid, 256, 94208>>>(
            static_cast<const uint4*>(d_in_u4), static_cast<uint4*>(d_out_u4),
            static_cast<ulonglong2*>(d_partial_u64x2),
            c0, c1, c2, c3_init, n_tiles_total, d_slab, enable_stagger);
    } else {
        k_sm4_gcm_bs32_fused<false><<<grid, 256, 94208>>>(
            static_cast<const uint4*>(d_in_u4), static_cast<uint4*>(d_out_u4),
            static_cast<ulonglong2*>(d_partial_u64x2),
            c0, c1, c2, c3_init, n_tiles_total, d_slab, enable_stagger);
    }
}

void gcm_finalize_tag_host(const uint8_t key[16], const uint8_t iv12[12],
                           const uint8_t* aad, size_t aad_len,
                           const void* h_partial_u64x2, size_t n_warps,
                           uint64_t n_blocks, uint8_t tag16_out[16]) {
    uint32_t rk[32] = {};
    SecureZeroGuard rk_g(rk, sizeof(rk));
    sm4_set_key_cpu(key, rk, false);
    uint8_t zero16[16] = {0}, h_bytes[16] = {0}, j0[16] = {0}, e_j0[16] = {0};
    sm4_ecb_block_cpu(zero16, h_bytes, rk);
    std::memcpy(j0, iv12, 12u);
    j0[15] = 1u;
    sm4_ecb_block_cpu(j0, e_j0, rk);

    HostGf128 h_host = host_gf128_load_be(h_bytes);
    HostGf128 y_total{0ULL, 0ULL};
    if (aad_len > 0u && aad) host_ghash_update_small(y_total, aad, aad_len, h_host);

    const uint64_t n_tiles_total = n_blocks / 1024ULL;
    const ulonglong2* h_part = static_cast<const ulonglong2*>(h_partial_u64x2);
    host_ghash_combine(y_total, h_host, h_part, n_warps, n_tiles_total, 1024);

    uint8_t len_blk[16] = {0};
    uint64_t aad_bits = (uint64_t)aad_len * 8ULL;
    uint64_t msg_bits = n_blocks * 128ULL;
    for (int i = 0; i < 8; ++i) {
        len_blk[i]     = (uint8_t)(aad_bits >> (56 - 8 * i));
        len_blk[8 + i] = (uint8_t)(msg_bits >> (56 - 8 * i));
    }
    HostGf128 lb = host_gf128_load_be(len_blk);
    y_total.hi ^= lb.hi; y_total.lo ^= lb.lo;
    y_total = host_gf128_mul(y_total, h_host);

    uint8_t s_bytes[16] = {0};
    host_gf128_store_be(y_total, s_bytes);
    for (int i = 0; i < 16; ++i) tag16_out[i] = (uint8_t)(s_bytes[i] ^ e_j0[i]);
}

void gcm_launch_encrypt_batch_dev(const uint8_t* d_keys16, const uint8_t* d_ivs12,
                                  const uint8_t* d_aads, const size_t* d_aoff, const size_t* d_alen,
                                  const uint8_t* d_pts, uint8_t* d_cts,
                                  const size_t* d_moff, const size_t* d_mlen,
                                  uint8_t* d_tags, size_t tag_len, size_t n_msgs, int sms) {
    if (n_msgs == 0u) return;
    const unsigned grid = gcm_encrypt_grid(n_msgs, sms);
    k_sm4_gcm_encrypt_batch<<<grid, GCM_ENCRYPT_THREADS>>>(
        d_keys16, d_ivs12, d_aads, d_aoff, d_alen, d_pts, d_cts, d_moff, d_mlen, d_tags, tag_len, n_msgs);
}

} // namespace detail

} // namespace sm4
} // namespace guomi
