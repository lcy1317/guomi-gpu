#include "guomi_gpu/sm4.h"
#include "core/bench_utils.h"
#include "core/workspace_internal.h"
#include <algorithm>
#include <cstdint>
#include <cstring>

namespace guomi {
namespace sm4 {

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
__global__ __launch_bounds__(256, 3)
void k_sm4_api_ctr_blocks(const uint4* __restrict__ in, uint4* __restrict__ out, Sm4ApiRk rk_arg,
                          uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint64_t n_blocks) {
#if defined(__MACACC__)
    __shared__ uint32_t sT[256][16];
    int tid = threadIdx.x;
    #pragma unroll 4
    for (int i = tid; i < 256 * 16; i += 256) sT[i >> 4][i & 15] = DC_SM4_API_T0[i >> 4];
    __syncthreads();
    int lane = tid & 15;
    uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + tid;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    #define T0BC(t) ( \
        sT[(t) >> 24][lane] ^ \
        __funnelshift_r(sT[((t) >> 16) & 255u][lane], sT[((t) >> 16) & 255u][lane], 8) ^ \
        __funnelshift_r(sT[((t) >> 8)  & 255u][lane], sT[((t) >> 8)  & 255u][lane], 16) ^ \
        __funnelshift_r(sT[(t) & 255u][lane],         sT[(t) & 255u][lane],         24) )
#else
    __shared__ uint32_t sT[256][32];
    int tid = threadIdx.x;
    #pragma unroll 4
    for (int i = tid; i < 256 * 32; i += 256) sT[i >> 5][i & 31] = DC_SM4_API_T0[i >> 5];
    __syncthreads();
    int lane = tid & 31;
    uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + tid;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    #define T0BC(t) ( \
        sT[(t) >> 24][lane] ^ \
        __byte_perm(sT[((t) >> 16) & 255u][lane], 0u, 0x0321u) ^ \
        __byte_perm(sT[((t) >> 8)  & 255u][lane], 0u, 0x1032u) ^ \
        __byte_perm(sT[(t) & 255u][lane],         0u, 0x2103u) )
#endif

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
    #undef T0BC
}

__global__ __launch_bounds__(256, 3)
void k_sm4_api_ecb_blocks(const uint4* __restrict__ in, uint4* __restrict__ out, Sm4ApiRk rk_arg, uint64_t n_blocks) {
#if defined(__MACACC__)
    __shared__ uint32_t sT[256][16];
    int tid = threadIdx.x;
    #pragma unroll 4
    for (int i = tid; i < 256 * 16; i += 256) sT[i >> 4][i & 15] = DC_SM4_API_T0[i >> 4];
    __syncthreads();
    int lane = tid & 15;
    uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + tid;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    #define T0BC(t) ( \
        sT[(t) >> 24][lane] ^ \
        __funnelshift_r(sT[((t) >> 16) & 255u][lane], sT[((t) >> 16) & 255u][lane], 8) ^ \
        __funnelshift_r(sT[((t) >> 8)  & 255u][lane], sT[((t) >> 8)  & 255u][lane], 16) ^ \
        __funnelshift_r(sT[(t) & 255u][lane],         sT[(t) & 255u][lane],         24) )
#else
    __shared__ uint32_t sT[256][32];
    int tid = threadIdx.x;
    #pragma unroll 4
    for (int i = tid; i < 256 * 32; i += 256) sT[i >> 5][i & 31] = DC_SM4_API_T0[i >> 5];
    __syncthreads();
    int lane = tid & 31;
    uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + tid;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    #define T0BC(t) ( \
        sT[(t) >> 24][lane] ^ \
        __byte_perm(sT[((t) >> 16) & 255u][lane], 0u, 0x0321u) ^ \
        __byte_perm(sT[((t) >> 8)  & 255u][lane], 0u, 0x1032u) ^ \
        __byte_perm(sT[(t) & 255u][lane],         0u, 0x2103u) )
#endif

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
    #undef T0BC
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
        uint64_t grid = std::min<uint64_t>((full_blocks + 511u) / 512u, (uint64_t)sms * 3u * 16u);
        if (grid == 0) grid = 1;
        if (next_st.mode == CtrMode::CTR128)
            k_sm4_api_ctr_blocks<true><<<(unsigned)grid, 256, 0, stream>>>(d_in, d_out, rk_arg, c0, c1, c2, c3, full_blocks);
        else
            k_sm4_api_ctr_blocks<false><<<(unsigned)grid, 256, 0, stream>>>(d_in, d_out, rk_arg, c0, c1, c2, c3, full_blocks);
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
    uint64_t grid = std::min<uint64_t>((n_blocks + 511u) / 512u, (uint64_t)sms * 3u * 16u);
    if (grid == 0) grid = 1;
    k_sm4_api_ecb_blocks<<<(unsigned)grid, 256, 0, stream>>>(d_in, d_out, rk_arg, n_blocks);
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
    CudaBuffer<uint4> d_in, d_out;
    if (full_blocks > 0) {
        if (d_in.alloc((size_t)full_blocks) != cudaSuccess ||
            d_out.alloc((size_t)full_blocks) != cudaSuccess) {
            return false;
        }
        GUOMI_CUDA_TRY(cudaMemcpy(d_in.get(), in + take, full_bytes, cudaMemcpyHostToDevice));
        uint32_t c0 = ((uint32_t)next_st.ctr[0]<<24)|((uint32_t)next_st.ctr[1]<<16)|((uint32_t)next_st.ctr[2]<<8)|next_st.ctr[3];
        uint32_t c1 = ((uint32_t)next_st.ctr[4]<<24)|((uint32_t)next_st.ctr[5]<<16)|((uint32_t)next_st.ctr[6]<<8)|next_st.ctr[7];
        uint32_t c2 = ((uint32_t)next_st.ctr[8]<<24)|((uint32_t)next_st.ctr[9]<<16)|((uint32_t)next_st.ctr[10]<<8)|next_st.ctr[11];
        uint32_t c3 = ((uint32_t)next_st.ctr[12]<<24)|((uint32_t)next_st.ctr[13]<<16)|((uint32_t)next_st.ctr[14]<<8)|next_st.ctr[15];
        int sms = query_gpu_hw_info().num_sms;
        uint64_t grid = std::min<uint64_t>((full_blocks + 511u) / 512u, (uint64_t)sms * 3u * 16u);
        if (grid == 0) grid = 1;
        if (next_st.mode == CtrMode::CTR128)
            k_sm4_api_ctr_blocks<true><<<(unsigned)grid, 256>>>(d_in.get(), d_out.get(), rk_arg, c0, c1, c2, c3, full_blocks);
        else
            k_sm4_api_ctr_blocks<false><<<(unsigned)grid, 256>>>(d_in.get(), d_out.get(), rk_arg, c0, c1, c2, c3, full_blocks);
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
        GUOMI_CUDA_TRY(cudaMemcpy(out + take, d_out.get(), full_bytes, cudaMemcpyDeviceToHost));
    }
    if (take > 0) std::memcpy(out, prefix_tmp, take);
    if (tail > 0) std::memcpy(out + take + full_bytes, tail_tmp, tail);
    st = next_st;
    return true;
}

bool sm4_ecb_crypt_cuda(const uint8_t key[16], const uint8_t* in, uint8_t* out,
                        size_t len_bytes, bool decrypt) {
    if (len_bytes == 0) return true;
    if (!key || !in || !out || (len_bytes % 16u) != 0) return false;
    Sm4ApiRk rk_arg{};
    SecureZeroGuard rk_guard(&rk_arg, sizeof(rk_arg));
    sm4_set_key_cpu(key, rk_arg.rk, decrypt);
    uint64_t n_blocks = len_bytes / 16u;
    CudaBuffer<uint4> d_in, d_out;
    GUOMI_CUDA_TRY(d_in.alloc((size_t)n_blocks));
    GUOMI_CUDA_TRY(d_out.alloc((size_t)n_blocks));
    GUOMI_CUDA_TRY(cudaMemcpy(d_in.get(), in, len_bytes, cudaMemcpyHostToDevice));
    int sms = query_gpu_hw_info().num_sms;
    uint64_t grid = std::min<uint64_t>((n_blocks + 511u) / 512u, (uint64_t)sms * 3u * 16u);
    if (grid == 0) grid = 1;
    k_sm4_api_ecb_blocks<<<(unsigned)grid, 256>>>(d_in.get(), d_out.get(), rk_arg, n_blocks);
    GUOMI_CUDA_TRY(cudaGetLastError());
    GUOMI_CUDA_TRY(cudaDeviceSynchronize());
    GUOMI_CUDA_TRY(cudaMemcpy(out, d_out.get(), len_bytes, cudaMemcpyDeviceToHost));
    return true;
}

} // namespace sm4
} // namespace guomi
