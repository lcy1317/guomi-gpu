#include "guomi_gpu/sm2.h"
#include "core/bench_utils.h"
#include "core/workspace_internal.h"
#include "sm2_dev.cuh"
#include <cuda/atomic>
#include <atomic>
#include <cuda.h>
#include <mutex>
#if defined(GUOMI_SM2_SIGNED_WINDOWS)
#include <sm2_api_g.cuh>
#endif
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <new>
#include <vector>
#if defined(__linux__) && defined(__x86_64__) && !defined(__CUDA_ARCH__)
#include <chrono>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#endif

namespace guomi {
namespace sm2 {

#if defined(GUOMI_SM2_SIGNED_WINDOWS)
// For a window b starting at bit p, use (2*b + 1 - 2^width)*2^(p-1).
// The offsets telescope to 2^(tail-1) - 2^255; the low table compensates.
// Thus every high digit is odd and nonzero. Sign selection is branchless.
template<bool split_sum = false>
static __device__ __noinline__ void sm2_api_mul_g_w(Jac& R, const U256& k, bool high = false) {
    constexpr int width = SM2_API_G_WIDTH;
    constexpr int windows = 255 / width;
    constexpr int tail = 256 - windows * width;
    constexpr unsigned rows = 1u << (width - 1);
    constexpr unsigned low_rows = 1u << tail;
    static_assert(sizeof(SM2_API_G) / sizeof(Affine) == low_rows + windows * rows);

    constexpr int split = windows / 2;
    // Only the lower half gets the compensating low table entry.
    const int first = split_sum && high ? split : 0;
    const int last = split_sum && !high ? split : windows;
    if (first) jac_set_inf(R);
    else jac_from_aff(R, ldg_aff(SM2_API_G + (k.v[0] & (low_rows - 1u))));
    #pragma unroll 1
    for (int i = first; i < last; ++i) {
        const unsigned b = get_bits(k, tail + i * width, width);
        const unsigned mask = (b >> (width - 1)) - 1u;
        const unsigned idx = (b ^ mask) & (rows - 1u);
        Affine Q = ldg_aff(SM2_API_G + low_rows + rows * i + idx);
        U256 ny;
        fp_neg(ny, Q.y);
        #pragma unroll
        for (int j = 0; j < 8; ++j) Q.y.v[j] ^= mask & (ny.v[j] ^ Q.y.v[j]);
        sm2_add_mixed_w(R, R, Q);
    }
}
#else
static __device__ __forceinline__ void sm2_api_mul_g_w(Jac& R, const U256& k) {
    sm2_comb_mul_g_w(R, k);
}
#endif

// ============================================================================
// Public Host-Callable GB/T 32918.2 SM2 GPU APIs (v12.0 Hardened & Accelerated)
//   - Unbiased rejection-sampled CSPRNG (getrandom / /dev/urandom)
//   - Strict private key validation 1 <= d <= n - 2
//   - Strict ITU-T X.690 ASN.1 DER encode/decode
//   - Precomputed fixed-base [k]G + Constant-Time Divsteps2 mod n
//   - Guarded Zero-Inversion Verify + GPU-accelerated ZA + SM3(ZA || M)
//   - Non-exiting RAII error handling & secret zeroization
// ============================================================================
// Every scalar here is in a CUDA allocation or a 256-byte aligned
// workspace slice, with a 32-byte record stride.
__device__ __forceinline__ uint32_t sm2_swap_word(uint32_t x) {
    return __byte_perm(x, 0u, 0x0123u);
}

__device__ __forceinline__ void u256_from_be_dev(U256& out, const uint8_t b[32]) {
    const auto* src = reinterpret_cast<const uint4*>(b);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint4 w = src[i];
        out.v[7 - 4*i] = sm2_swap_word(w.x);
        out.v[6 - 4*i] = sm2_swap_word(w.y);
        out.v[5 - 4*i] = sm2_swap_word(w.z);
        out.v[4 - 4*i] = sm2_swap_word(w.w);
    }
}

__device__ __forceinline__ void u256_to_be_dev(uint8_t b[32], const U256& a) {
    auto* dst = reinterpret_cast<uint4*>(b);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        dst[i] = make_uint4(sm2_swap_word(a.v[7 - 4*i]), sm2_swap_word(a.v[6 - 4*i]),
                            sm2_swap_word(a.v[5 - 4*i]), sm2_swap_word(a.v[4 - 4*i]));
    }
}

__device__ __forceinline__ bool sm2_point_on_curve_mont(const Affine& P) {
    U256 y2, x2, x3, x3m3x, rhs, b_m, x3_t, diff;
    fp_sqr(y2, P.y);
    fp_sqr(x2, P.x);
    fp_mul(x3, x2, P.x);
    fp_tpl(x3_t, P.x);
    fp_sub(x3m3x, x3, x3_t);
    u256_load(b_m, DC_SM2_B_M);
    fp_add(rhs, x3m3x, b_m);
    fp_sub(diff, y2, rhs);
    return u256_is_zero(diff);
}

// Lightweight inline device SM3 streamer for parallel GPU ZA + e = SM3(ZA || M)
__device__ __forceinline__ uint32_t sm2_sm3_rotl(uint32_t x, int n) { return __funnelshift_l(x, x, n); }

// Clean exact 68-word SM3 block compression on GPU (bit-exact with GB/T 32905)
__device__ __noinline__ void sm2_sm3_compress_blk(uint32_t V[8], const uint8_t blk[64]) {
    uint32_t W[68];
    #pragma unroll
    for (int i = 0; i < 16; ++i)
        W[i] = ((uint32_t)blk[4*i]<<24)|((uint32_t)blk[4*i+1]<<16)|((uint32_t)blk[4*i+2]<<8)|blk[4*i+3];
    #pragma unroll
    for (int j = 16; j < 68; ++j) {
        uint32_t x = W[j - 16] ^ W[j - 9] ^ sm2_sm3_rotl(W[j - 3], 15);
        W[j] = (x ^ sm2_sm3_rotl(x, 15) ^ sm2_sm3_rotl(x, 23)) ^ sm2_sm3_rotl(W[j - 13], 7) ^ W[j - 6];
    }
    uint32_t A=V[0], B=V[1], C=V[2], D=V[3], E=V[4], F=V[5], G=V[6], H=V[7];
    #pragma unroll
    for (int j = 0; j < 64; ++j) {
        uint32_t T = (j < 16) ? sm2_sm3_rotl(0x79cc4519u, j) : sm2_sm3_rotl(0x7a879d8au, j & 31);
        uint32_t a12 = sm2_sm3_rotl(A, 12);
        uint32_t SS1 = sm2_sm3_rotl(a12 + E + T, 7);
        uint32_t SS2 = SS1 ^ a12;
        uint32_t FF  = (j < 16) ? (A ^ B ^ C) : ((A & B) | (A & C) | (B & C));
        uint32_t GG  = (j < 16) ? (E ^ F ^ G) : ((E & F) | (~E & G));
        uint32_t TT1 = FF + D + SS2 + (W[j] ^ W[j + 4]);
        uint32_t TT2 = GG + H + SS1 + W[j];
        D = C; C = sm2_sm3_rotl(B, 9); B = A; A = TT1;
        H = G; G = sm2_sm3_rotl(F, 19); F = E;
        E = TT2 ^ sm2_sm3_rotl(TT2, 9) ^ sm2_sm3_rotl(TT2, 17);
    }
    V[0]^=A; V[1]^=B; V[2]^=C; V[3]^=D; V[4]^=E; V[5]^=F; V[6]^=G; V[7]^=H;
}

struct Sm2Sm3Dev {
    uint32_t V[8];
    uint8_t  blk[64];
    int      pos;
    uint64_t total;
    __device__ __forceinline__ void init() {
        V[0]=0x7380166fu; V[1]=0x4914b2b9u; V[2]=0x172442d7u; V[3]=0xda8a0600u;
        V[4]=0xa96f30bcu; V[5]=0x163138aau; V[6]=0xe38dee4du; V[7]=0xb0fb0e4eu;
        pos = 0; total = 0;
    }
    __device__ __forceinline__ void update_byte(uint8_t b) {
        blk[pos++] = b; total += 1ULL;
        if (pos == 64) { sm2_sm3_compress_blk(V, blk); pos = 0; }
    }
    __device__ __forceinline__ void update(const uint8_t* p, size_t len) {
        // Fill the current block before compressing. Different ID lengths
        // can then reach compression together within the same warp.
        total += len;
        while (len) {
            const int room = 64 - pos;
            const int take = len < (size_t)room ? (int)len : room;
            #pragma unroll 4
            for (int i = 0; i < take; ++i) blk[pos + i] = p[i];
            pos += take;
            p += take;
            len -= take;
            if (pos == 64) {
                sm2_sm3_compress_blk(V, blk);
                pos = 0;
            }
        }
    }
    __device__ __forceinline__ void finish(uint8_t out[32]) {
        uint64_t bitlen = total * 8ULL;
        blk[pos++] = 0x80u;
        if (pos == 64) { sm2_sm3_compress_blk(V, blk); pos = 0; }
        if (pos > 56) {
            while (pos < 64) blk[pos++] = 0;
            sm2_sm3_compress_blk(V, blk); pos = 0;
        }
        while (pos < 56) blk[pos++] = 0;
        for (int i = 7; i >= 0; --i) blk[pos++] = (uint8_t)(bitlen >> (8 * i));
        sm2_sm3_compress_blk(V, blk);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[4*i+0] = (uint8_t)(V[i] >> 24); out[4*i+1] = (uint8_t)(V[i] >> 16);
            out[4*i+2] = (uint8_t)(V[i] >> 8);  out[4*i+3] = (uint8_t)(V[i]);
        }
    }
};

static __device__ __constant__ uint8_t DC_SM2_ZA_PARAMS[128] = {
    // a
    0xFF,0xFF,0xFF,0xFE,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,0xFF,0xFF,0xFF,0x00,0x00,0x00,0x00,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFC,
    // b
    0x28,0xE9,0xFA,0x9E,0x9D,0x9F,0x5E,0x34,0x4D,0x5A,0x9E,0x4B,0xCF,0x65,0x09,0xA7,
    0xF3,0x97,0x89,0xF5,0x15,0xAB,0x8F,0x92,0xDD,0xBC,0xBD,0x41,0x4D,0x94,0x0E,0x93,
    // xG
    0x32,0xC4,0xAE,0x2C,0x1F,0x19,0x81,0x19,0x5F,0x99,0x04,0x46,0x6A,0x39,0xC9,0x94,
    0x8F,0xE3,0x0B,0xBF,0xF2,0x66,0x0B,0xE1,0x71,0x5A,0x45,0x89,0x33,0x4C,0x74,0xC7,
    // yG
    0xBC,0x37,0x36,0xA2,0xF4,0xF6,0x77,0x9C,0x59,0xBD,0xCE,0xE3,0x6B,0x69,0x21,0x53,
    0xD0,0xA9,0x87,0x7C,0xC6,0x2A,0x47,0x40,0x02,0xDF,0x32,0xE5,0x21,0x39,0xF0,0xA0
};

// Tightly packed batches need one array of offsets, or just a stride
// when every item has the same length. General spans retain both arrays.
struct Sm2DeviceSpans {
    const size_t* offsets;
    const size_t* lengths;
    size_t bytes;
    size_t stride;

    __device__ __forceinline__ size_t offset(size_t i) const {
        return stride ? i * stride : offsets[i];
    }
    __device__ __forceinline__ size_t length(size_t i, size_t n) const {
        if (stride) return stride;
        if (lengths) return lengths[i];
        return (i + 1u < n ? offsets[i + 1u] : bytes) - offsets[i];
    }
};

static __device__ __forceinline__ void sm2_msg_digest_items(
        const uint8_t* __restrict__ pub64, const uint8_t* __restrict__ ids, Sm2DeviceSpans id_span,
        const uint8_t* __restrict__ msgs, Sm2DeviceSpans msg_span, uint8_t* __restrict__ dgst32_out,
        size_t n, size_t tid, size_t stride) {
    for (size_t idx = tid; idx < n; idx += stride) {
        size_t ilen = id_span.length(idx, n);
        uint16_t entla = (uint16_t)(ilen * 8u);
        Sm2Sm3Dev st;
        st.init();
        st.update_byte((uint8_t)(entla >> 8));
        st.update_byte((uint8_t)(entla & 0xFFu));
        if (ilen > 0) st.update(ids + id_span.offset(idx), ilen);
        st.update(DC_SM2_ZA_PARAMS, 128);
        st.update(pub64 + idx * 64, 64);
        uint8_t za[32];
        st.finish(za);

        st.init();
        st.update(za, 32);
        size_t mlen = msg_span.length(idx, n);
        if (mlen > 0) st.update(msgs + msg_span.offset(idx), mlen);
        st.finish(dgst32_out + idx * 32);
    }
}

__global__ void k_sm2_msg_digest_gpu(const uint8_t* __restrict__ pub64,
                                     const uint8_t* __restrict__ ids,
                                     Sm2DeviceSpans id_span,
                                     const uint8_t* __restrict__ msgs,
                                     Sm2DeviceSpans msg_span,
                                     uint8_t* __restrict__ dgst32_out, size_t n) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    sm2_msg_digest_items(pub64, ids, id_span, msgs, msg_span, dgst32_out, n, tid, stride);
}

__global__ void k_sm2_pubkey_api(const uint8_t* __restrict__ priv32, uint8_t* __restrict__ pub64,
                                 int* __restrict__ err_flag, size_t n) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = tid; idx < n; idx += stride) {
        U256 d; u256_from_be_dev(d, priv32 + idx * 32);
        // GB/T 32918.1 strict private key range: 1 <= d <= n - 2
        if (u256_is_zero(d) || !u256_lt_const(d, DC_SM2_NM1)) {
            atomicExch(err_flag, 1);
            return;
        }
        Jac R; sm2_comb_mul_g_w(R, d); // Scaled-Y W = 2*Y!
        if (R.inf) { atomicExch(err_flag, 1); return; }
        fp_half(R.Y, R.Y); // unscale W -> Y
        U256 zi, z2, z3, xm, ym, x, y;
        fp_inv_ct(zi, R.Z); fp_sqr(z2, zi); fp_mul(z3, z2, zi);
        fp_mul(xm, R.X, z2); fp_mul(ym, R.Y, z3);
        fp_from_mont(x, xm); fp_from_mont(y, ym);
        u256_to_be_dev(pub64 + idx * 64, x);
        u256_to_be_dev(pub64 + idx * 64 + 32, y);
    }
}

// Overlap inversion with OS random generation for large batches. Replace
// only the scrubbed device copy, and preserve hard failures across retries.
static constexpr size_t SM2_PREPARE_MIN_BATCH = 512;

__device__ __forceinline__ bool sm2_sign_key_valid(const U256& d) {
    // GB/T 32918.2 signing keys satisfy 1 <= d <= n - 2.
    return !u256_is_zero(d) && u256_lt_const(d, DC_SM2_NM1);
}

static __device__ __forceinline__ void sm2_prepare_items(
        uint8_t* priv32, uint8_t* need_retry, size_t n, size_t tid, size_t stride) {
    for (size_t idx = tid; idx < n; idx += stride) {
        U256 d, d1, inverse, one = {{1u}};
        u256_from_be_dev(d, priv32 + idx * 32);
        if (!sm2_sign_key_valid(d)) { need_retry[idx] = 2u; continue; }
        need_retry[idx] = 1u;
        fn_add(d1, d, one);
        fn_inv_divsteps2(inverse, d1);
        u256_to_be_dev(priv32 + idx * 32, inverse);
    }
}

__global__ void k_sm2_prepare_sign(uint8_t* priv32, uint8_t* need_retry, size_t n) {
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    sm2_prepare_items(priv32, need_retry, n, tid, stride);
}

// The two warps for a slice work independently. One validates and inverts
// its private keys, the other hashes the public keys, IDs and messages.
__global__ void k_sm2_prepare_messages(
        const uint8_t* __restrict__ pub64, const uint8_t* __restrict__ ids, Sm2DeviceSpans id_span,
        const uint8_t* __restrict__ msgs, Sm2DeviceSpans msg_span, uint8_t* __restrict__ dgst32_out,
        uint8_t* priv32, uint8_t* need_retry, size_t n) {
    const size_t tid = (size_t)blockIdx.x * 32u + (threadIdx.x & 31u);
    const size_t stride = (size_t)gridDim.x * 32u;
    if (threadIdx.x < 32u) sm2_prepare_items(priv32, need_retry, n, tid, stride);
    else sm2_msg_digest_items(pub64, ids, id_span, msgs, msg_span, dgst32_out, n, tid, stride);
}

// A checked nonce point and a pending status enter this function.
// Keep the retry flag set unless both signature components are valid.
template<bool prepared>
static __device__ __forceinline__ void sm2_finish_signature(
        size_t idx, const U256& dA, const U256& k, const U256& X, const U256& Z,
        const uint8_t* dgst32, uint8_t* sig64, uint8_t* need_retry) {
    U256 zi, z2, x1_m, x1;
    fp_inv_ct(zi, Z); fp_sqr(z2, zi); fp_mul(x1_m, X, z2); fp_from_mont(x1, x1_m);
    U256 e, one = {{1u}};
    u256_from_be_dev(e, dgst32 + idx * 32u);
    if (!u256_lt_const(e, DC_SM2_N)) fn_add(e, e, U256{});
    if (!u256_lt_const(x1, DC_SM2_N)) fn_add(x1, x1, U256{});
    U256 r, rk;
    fn_add(r, e, x1);
    fn_add(rk, r, k);
    if (u256_is_zero(r) || u256_is_zero(rk)) return;

    // s = (k + r) / (1 + dA) - r (mod n). Reuse the checked sum rk.
    U256 inv1d_r2 = dA, q_r, q, s;
    if (!prepared) {
        U256 dA1;
        fn_add(dA1, dA, one);
        fn_inv_divsteps2(inv1d_r2, dA1);  // inverse scaled by R^2
    }
    fn_mul(q_r, inv1d_r2, rk);
    fn_mul(q, q_r, one);             // convert quotient from Montgomery form
    fn_sub(s, q, r);
    if (u256_is_zero(s)) return;
    u256_to_be_dev(sig64 + idx * 64,      r);
    u256_to_be_dev(sig64 + idx * 64 + 32, s);
    need_retry[idx] = 0u;
}

#if defined(GUOMI_SM2_SIGNED_WINDOWS)
// Four warp groups prepare the private key, hash the message and compute
// the two independent halves of [k]G. The readers erase the shared half
// before any return. All threads, including a partial tile, hit the barrier.
template<int Tile>
__global__ __launch_bounds__(4 * Tile)
void k_sm2_sign_messages(const uint8_t* __restrict__ pub64, const uint8_t* __restrict__ ids,
                         Sm2DeviceSpans id_span, const uint8_t* __restrict__ msgs, Sm2DeviceSpans msg_span,
                         uint8_t* __restrict__ digest, uint8_t* __restrict__ priv32,
                         const uint8_t* __restrict__ k32, uint8_t* __restrict__ sig64,
                         uint8_t* __restrict__ need_retry, size_t n) {
    const unsigned role = threadIdx.x / Tile;
    const unsigned lane = threadIdx.x % Tile;
    const bool high = role == 3;
    const size_t idx = size_t(blockIdx.x) * Tile + lane;
    __shared__ volatile uint32_t scratch[25][Tile];
    U256 k;
    Jac part;
    bool valid = false;
    if (idx < n) {
        if (role == 0) {
            sm2_prepare_items(priv32, need_retry, n, idx, n);
        } else if (role == 1) {
            sm2_msg_digest_items(pub64, ids, id_span, msgs, msg_span, digest, n, idx, n);
        } else {
            u256_from_be_dev(k, k32 + idx * 32u);
            valid = !u256_is_zero(k) && u256_lt_const(k, DC_SM2_N);
            if (valid) sm2_api_mul_g_w<true>(part, k, high);
        }
    }
    if (valid && high) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            scratch[i][lane] = part.X.v[i];
            scratch[i+8][lane] = part.Y.v[i];
            scratch[i+16][lane] = part.Z.v[i];
        }
        scratch[24][lane] = unsigned(part.inf);
    }
    __syncthreads();
    if (valid && !high) {
        Jac other;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            other.X.v[i] = scratch[i][lane];
            other.Y.v[i] = scratch[i+8][lane];
            other.Z.v[i] = scratch[i+16][lane];
        }
        other.inf = scratch[24][lane] != 0u;
        #pragma unroll
        for (int i = 0; i < 25; ++i) scratch[i][lane] = 0;
        if (need_retry[idx] != 1u) return;
        U256 X, Z;
        bool infinity = false;
        sm2_add_jac_w_xonly(X, Z, infinity, part, other);
        if (infinity || u256_is_zero(Z)) return;
        U256 inverse;
        u256_from_be_dev(inverse, priv32 + idx * 32u);
        sm2_finish_signature<true>(idx, inverse, k, X, Z, digest, sig64, need_retry);
    }
}
#endif

template<bool prepared>
__global__ void k_sm2_sign_api(const uint8_t* __restrict__ priv32,
                               const uint8_t* __restrict__ dgst32,
                               const uint8_t* __restrict__ k32,
                               uint8_t* __restrict__ sig64,
                               uint8_t* __restrict__ need_retry, size_t n) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = tid; idx < n; idx += stride) {
        if (need_retry[idx] != 1u) continue;
        U256 dA, k;
        u256_from_be_dev(dA, priv32 + idx * 32);
        if (!prepared && !sm2_sign_key_valid(dA)) { need_retry[idx] = 2u; continue; }
        u256_from_be_dev(k, k32 + idx * 32);
        if (u256_is_zero(k) || !u256_lt_const(k, DC_SM2_N)) { need_retry[idx] = 1u; continue; }

        Jac R; sm2_api_mul_g_w(R, k);
        if (R.inf) { need_retry[idx] = 1u; continue; }
        sm2_finish_signature<prepared>(idx, dA, k, R.X, R.Z, dgst32, sig64, need_retry);
    }
}

__device__ __forceinline__ bool sm2_verify_inputs(const uint8_t* pub64,
                                                   const uint8_t* sig64, size_t idx, Affine& PA,
                                                   U256& r, U256& s, U256& t) {
    U256 px, py;
    u256_from_be_dev(px, pub64  + idx * 64);
    u256_from_be_dev(py, pub64  + idx * 64 + 32);
    u256_from_be_dev(r,  sig64  + idx * 64);
    u256_from_be_dev(s,  sig64  + idx * 64 + 32);

    // GB/T 32918.2 Step B1-B2 + strict public key on-curve validation
    if (!u256_lt_const(px, DC_SM2_P) || !u256_lt_const(py, DC_SM2_P)) return false;
    if (u256_is_zero(r) || !u256_lt_const(r, DC_SM2_N)) return false;
    if (u256_is_zero(s) || !u256_lt_const(s, DC_SM2_N)) return false;
    fp_to_mont(PA.x, px); fp_to_mont(PA.y, py);
    if (!sm2_point_on_curve_mont(PA)) return false;

    fn_add(t, r, s);
    if (u256_is_zero(t)) return false;

    return true;
}

__device__ __forceinline__ uint8_t sm2_verify_sum(const Jac& tPA, const Jac& sG,
                                                  const U256& r, const uint8_t* digest) {
    U256 e;
    u256_from_be_dev(e, digest);
    if (!u256_lt_const(e, DC_SM2_N)) fn_add(e, e, U256{});
    U256 VX, VZ; bool Vinf = false;
    sm2_add_jac_w_xonly(VX, VZ, Vinf, tPA, sG);
    if (Vinf || u256_is_zero(VZ)) return 0u;

    // Guarded zero-inversion check: x1 == x_exp OR (x_exp < p - n && x1 == x_exp + n)
    U256 x_exp, x_exp_m, z2, rhs, diff;
    fn_sub(x_exp, r, e);
    fp_to_mont(x_exp_m, x_exp);
    fp_sqr(z2, VZ);
    fp_mul(rhs, x_exp_m, z2);
    fp_sub(diff, VX, rhs);
    if (u256_is_zero(diff)) return 1u;
    if (u256_lt_const(x_exp, DC_SM2_P_MINUS_N)) {
        U256 n_u, n_m; u256_load(n_u, DC_SM2_N);
        fp_to_mont(n_m, n_u);
        fp_add(x_exp_m, x_exp_m, n_m);
        fp_mul(rhs, x_exp_m, z2);
        fp_sub(diff, VX, rhs);
        return u256_is_zero(diff) ? 1u : 0u;
    }
    return 0u;
}

__global__ void k_sm2_verify_api(const uint8_t* __restrict__ pub64,
                                 const uint8_t* __restrict__ dgst32,
                                 const uint8_t* __restrict__ sig64,
                                 uint8_t* __restrict__ valid_out, size_t n) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = tid; idx < n; idx += stride) {
        U256 r, s, t;
        Affine PA;
        if (!sm2_verify_inputs(pub64, sig64, idx, PA, r, s, t)) {
            valid_out[idx] = 0u;
            continue;
        }
        // Compute [s]G (fixed base, W=2Y) + [t]PA (w=5 unknown mul -> W=2Y) with ZERO fp_inv!
        Jac sG, tPA;
        sm2_api_mul_g_w(sG, s);
        sm2_unknown_mul_jac<true>(tPA, PA, t);
        valid_out[idx] = sm2_verify_sum(tPA, sG, r, dgst32 + idx * 32);
    }
}

namespace public_keys {
// Indexed by batch position, not by caller address. Keep at most 72 MiB
// of public points per context. A shared slot is never waited on.
constexpr int width = 8;
constexpr int cols = (256 + width - 1) / width;
constexpr int entries = (1 << width) - 1;
constexpr size_t capacity = (72u << 20) / ((1u << width) * sizeof(Affine));
using Row = Affine[capacity];
static __device__ unsigned char occupied[capacity];

// CUDA can reuse device addresses (even the context handle) after a
// reset. Only use a process-unique context ID to find a previous allocation.
// Context teardown releases it. Skip on contention, unavailable APIs or OOM.
// Each purpose has its own registry and its own locking for access to data.
template<class T, size_t Bytes>
static cudaError_t acquire_storage(T*& rows, cudaStream_t stream) {
    rows = nullptr;
#if CUDART_VERSION >= 12080
    using GetId = decltype(&cuCtxGetId);
    static const GetId get_id = []() -> GetId {
        void* fn = nullptr;
        if (cudaGetDriverEntryPointByVersion("cuCtxGetId", &fn, 12000, cudaEnableDefault) != cudaSuccess) {
            (void)cudaGetLastError();
            return nullptr;
        }
        return reinterpret_cast<GetId>(fn);
    }();
    unsigned long long id = 0;
    if (!get_id || get_id(nullptr, &id) != CUDA_SUCCESS) return cudaSuccess;
    struct Entry { unsigned long long id; T* ptr; };
    static Entry tables[32]{};
    static std::mutex guard;
    std::unique_lock<std::mutex> lock(guard, std::try_to_lock);
    if (!lock.owns_lock()) return cudaSuccess;
    for (auto& slot : tables) {
        if (slot.ptr) {
            if (slot.id != id) continue;
            rows = slot.ptr;
            break;
        }
        if (stream && stream != cudaStreamLegacy) {
            cudaStreamCaptureStatus capture;
            auto err = cudaStreamIsCapturing(stream, &capture);
            if (err != cudaSuccess) return err;
            if (capture != cudaStreamCaptureStatusNone) break;
        }
        auto err = cudaMalloc(&rows, Bytes);
        if (err == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            rows = nullptr;
            break;
        }
        if (err != cudaSuccess) return err;
        slot = {id, rows};
        break;
    }
#else
    (void)stream;
#endif
    return cudaSuccess;
}
static cudaError_t acquire(Row*& rows, cudaStream_t stream) {
    return acquire_storage<Row, entries * sizeof(Row)>(rows, stream);
}
static __device__ int busy[capacity];
static __device__ unsigned char pending[capacity];

// Teeth are [2^(j*cols)]P. Every subset sum is nonzero, and adding a
// new tooth to an earlier subset never produces infinity or a double.
// All the scalar sums have bit length <= 225, below the group order.
// Both the input and the table use W = 2Y.
static __device__ __noinline__ void build(Row* comb, size_t pos, const Affine& q) {
    Jac p;
    jac_from_aff(p, q);
    comb[0][pos] = q;
    #pragma unroll 1
    for (int j = 1; j < width; ++j) {
        #pragma unroll 1
        for (int i = 0; i < cols; ++i) sm2_dbl_w_nz(p, p);
        U256 zi, z2, z3;
        fp_inv(zi, p.Z);
        fp_sqr(z2, zi);
        fp_mul(z3, z2, zi);
        Affine b;
        fp_mul(b.x, p.X, z2);
        fp_mul(b.y, p.Y, z3);
        const int m = 1 << j;
        comb[m - 1][pos] = b;

        // Batch-invert 2(x2-x1) using the destination for scratch.
        U256 product;
        fp_set_one(product);
        #pragma unroll 1
        for (int i = 0; i < m - 1; ++i) {
            U256 dx;
            fp_sub(dx, b.x, comb[i][pos].x);
            fp_dbl(dx, dx);
            comb[m + i][pos] = Affine{product, dx};
            fp_mul(product, product, dx);
        }
        U256 inv;
        fp_inv(inv, product);
        #pragma unroll 1
        for (int i = m - 2; i >= 0; --i) {
            const Affine a = comb[i][pos];
            const Affine tmp = comb[m + i][pos];
            U256 di, slope, t;
            fp_mul(di, inv, tmp.x);
            fp_mul(inv, inv, tmp.y);
            fp_sub(slope, b.y, a.y);
            fp_mul(slope, slope, di);
            Affine c;
            fp_sqr(c.x, slope);
            fp_sub(c.x, c.x, b.x);
            fp_sub(c.x, c.x, a.x);
            fp_sub(t, a.x, c.x);
            fp_mul(t, t, slope);
            fp_dbl(t, t);
            fp_sub(c.y, t, a.y);
            comb[m + i][pos] = c;
        }
    }
}

static __device__ __noinline__ void multiply(Jac& p, const Affine& key, const U256& t, size_t pos, Row* comb) {
    if (!comb || pos >= capacity) return sm2_unknown_mul_jac<true>(p, key, t);
    cuda::atomic_ref<int, cuda::thread_scope_device> lock(busy[pos]);
    int available = 0;
    if (!lock.compare_exchange_strong(available, 1, cuda::memory_order_acquire,
                                      cuda::memory_order_relaxed))
        return sm2_unknown_mul_jac<true>(p, key, t);

    Affine a = key;
    fp_dbl(a.y, a.y);
    const bool active = occupied[pos];
    const Affine old = active ? comb[0][pos] : a;
    uint32_t diff = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        diff |= (a.x.v[j] ^ old.x.v[j]) | (a.y.v[j] ^ old.y.v[j]);

    // After a change, require a repeat before rebuilding on rotating keys.
    if (diff) {
        comb[0][pos] = a;
        pending[pos] = 1;
        lock.store(0, cuda::memory_order_release);
        return sm2_unknown_mul_jac<true>(p, key, t);
    }
    if (!active || pending[pos]) {
        build(comb, pos, a);
        occupied[pos] = 1;
        pending[pos] = 0;
    }
    jac_set_inf(p);
    #pragma unroll 1
    for (int bit = cols - 1; bit >= 0; --bit) {
        if (!p.inf) sm2_dbl_w_nz(p, p);
        unsigned d = 0;
        #pragma unroll
        for (int j = 0; j < width; ++j) {
            const int b = j * cols + bit;
            if (b < 256) d |= ((t.v[b / 32] >> (b & 31)) & 1u) << j;
        }
        if (d) sm2_add_mixed_w(p, p, comb[d - 1][pos]);
    }
    lock.store(0, cuda::memory_order_release);
}
} // namespace public_keys

// One block handles 128 signatures. The first four warps validate inputs
// and compute [r+s]PA while the other four compute the independent [s]G.
// Every thread reaches the barrier, including invalid and partial tiles.
struct VerifyMessages {
    const uint8_t* ids;
    Sm2DeviceSpans id_span;
    const uint8_t* messages;
    Sm2DeviceSpans message_span;
    bool hash;
};

constexpr unsigned SM2_VERIFY_TILE = 128u;

__global__ __launch_bounds__(2 * SM2_VERIFY_TILE)
void k_sm2_verify_paired(const uint8_t* __restrict__ pub64,
                         uint8_t* __restrict__ dgst32,
                         const uint8_t* __restrict__ sig64,
                         uint8_t* __restrict__ valid_out, size_t n,
                         public_keys::Row* table, VerifyMessages input) {
    __shared__ Jac fixed[SM2_VERIFY_TILE];
    const unsigned lane = threadIdx.x % SM2_VERIFY_TILE;
    const size_t idx = (size_t)blockIdx.x * SM2_VERIFY_TILE + lane;
    U256 r;
    Jac tPA;
    bool ready = false;
    if (idx < n) {
        if (threadIdx.x < SM2_VERIFY_TILE) {
            U256 s, t;
            Affine PA;
            ready = sm2_verify_inputs(pub64, sig64, idx, PA, r, s, t);
            if (ready) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
                public_keys::multiply(tPA, PA, t, idx, table);
#else
                sm2_unknown_mul_jac<true>(tPA, PA, t);
#endif
            } else {
                valid_out[idx] = 0u;
            }
        } else {
            if (input.hash) sm2_msg_digest_items(pub64, input.ids, input.id_span, input.messages,
                                           input.message_span, dgst32, n, idx, n);
            U256 s;
            u256_from_be_dev(s, sig64 + idx * 64u + 32u);
            if (!u256_is_zero(s) && u256_lt_const(s, DC_SM2_N)) {
                Jac sG;
                sm2_api_mul_g_w(sG, s);
                fixed[lane] = sG;
            }
        }
    }
    __syncthreads();
    if (ready) {
        const Jac sG = fixed[lane];
        valid_out[idx] = sm2_verify_sum(tPA, sG, r, dgst32 + idx * 32);
    }
}

static cudaError_t launch_sm2_verify(const uint8_t* pub64, uint8_t* dgst32, const uint8_t* sig64,
                                     uint8_t* valid_out, size_t n, const GpuHwInfo& hw,
                                     cudaStream_t stream, VerifyMessages input = {}) {
    // In a single wave, overlap the digest with the public-key product.
    const size_t tiles = (n + SM2_VERIFY_TILE - 1u) / SM2_VERIFY_TILE;
    if (hw.cc_major == 12 && hw.cc_minor == 0 && tiles <= (size_t)hw.num_sms) {
        public_keys::Row* table = nullptr;
        if (n >= SM2_VERIFY_TILE && n <= public_keys::capacity) {
            auto err = public_keys::acquire(table, stream);
            if (err != cudaSuccess) return err;
        }
        k_sm2_verify_paired<<<(unsigned)tiles, 2 * SM2_VERIFY_TILE, 0, stream>>>(
            pub64, dgst32, sig64, valid_out, n, table, input);
    } else {
        if (input.hash) {
            size_t grid = std::min<size_t>(tiles, (size_t)hw.num_sms * 32u);
            k_sm2_msg_digest_gpu<<<(unsigned)grid, 128, 0, stream>>>(
                pub64, input.ids, input.id_span, input.messages, input.message_span, dgst32, n);
            auto err = cudaGetLastError();
            if (err != cudaSuccess) return err;
        }
        size_t grid = std::min<size_t>((n + 31u) / 32u, (size_t)hw.num_sms * 32u);
        if (grid == 0) grid = 1;
        k_sm2_verify_api<<<(unsigned)grid, 32, 0, stream>>>(pub64, dgst32, sig64, valid_out, n);
    }
    return cudaGetLastError();
}

// Host unbiased CSPRNG scalar sampler in [1, SM2_N - 1] via rejection sampling (ZERO bit bias!)
static bool sm2_sample_csprng_scalars(uint8_t* dst, size_t count) {
    static const uint8_t SM2_N_BE[32] = {
        0xFF,0xFF,0xFF,0xFE,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
        0x72,0x03,0xDF,0x6B,0x21,0xC6,0x05,0x2B,0x53,0xBB,0xF4,0x09,0x39,0xD5,0x41,0x23
    };
    auto valid_scalar = [&](const uint8_t s[32]) -> bool {
        uint8_t nz = 0;
        for (int i = 0; i < 32; ++i) nz |= s[i];
        if (nz == 0u) return false;
        return memcmp(s, SM2_N_BE, 32) < 0;
    };
    if (!fill_csprng_bytes(dst, count * 32u)) return false;
    for (size_t i = 0; i < count; ++i) {
        uint8_t* s = dst + i * 32u;
        int guard = 0;
        while (!valid_scalar(s)) {
            if (++guard > 32 || !fill_csprng_bytes(s, 32u)) return false;
        }
    }
    return true;
}

// Leave entropy generation and rejection sampling to the same OS-backed
// routine. Only the workers persist. Each request owns its entire buffer.
class Sm2BatchRandom {
    uint8_t* dst;
    size_t total;
#if defined(__linux__) && defined(__x86_64__) && !defined(__CUDA_ARCH__)
    // Claim up to 4 KiB per draw so a slower core cannot stall a full slice.
    // The worker state publishes the request and the completed writes.
    std::atomic<size_t> cursor{0};
    bool sample() {
        constexpr size_t chunk = 128;
        for (;;) {
            const size_t offset = cursor.fetch_add(chunk, std::memory_order_relaxed);
            if (offset >= total) return true;
            if (!sm2_sample_csprng_scalars(dst + 32 * offset, std::min(chunk, total - offset)))
                return false;
        }
    }
    struct alignas(64) Worker {
        const pid_t owner = getpid();
        pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
        pthread_cond_t changed = PTHREAD_COND_INITIALIZER;
        pthread_t thread{};
        Sm2BatchRandom* job = nullptr;
        enum State { Idle, Pending, Work, Stop };
        std::atomic<State> state{Idle};
        bool ok = false;
        bool running = false;

        bool launch() {
            if (!running) running = pthread_create(&thread, nullptr, run, this) == 0;
            return running;
        }
        ~Worker() {
            if (!running || getpid() != owner) return;
            publish(Stop);
            pthread_join(thread, nullptr);
            pthread_cond_destroy(&changed);
            pthread_mutex_destroy(&lock);
        }
        void publish(State s) {
            pthread_mutex_lock(&lock);
            state.store(s, std::memory_order_release);
            pthread_cond_signal(&changed);
            pthread_mutex_unlock(&lock);
        }
        State wait_for_change(State old) {
            // The latency of PAUSE varies across cores. Bound the idle wait by
            // elapsed time, checking the clock only between short polling bursts.
            using Clock = std::chrono::steady_clock;
            const auto until = Clock::now() + std::chrono::microseconds(old == Idle ? 600 : 150);
            do {
                for (int i = 0; i < 128; ++i) {
                    const State s = state.load(std::memory_order_acquire);
                    if (s != old) return s;
                    __builtin_ia32_pause();
                }
            } while (Clock::now() < until);
            pthread_mutex_lock(&lock);
            while (state.load(std::memory_order_acquire) == old)
                pthread_cond_wait(&changed, &lock);
            pthread_mutex_unlock(&lock);
            return state.load(std::memory_order_acquire);
        }
        static void* run(void* p) {
            auto& w = *static_cast<Worker*>(p);
            while (w.wait_for_change(Idle) != Stop) {
                // Never read the request pointer until this worker has claimed it.
                State pending = Pending;
                if (!w.state.compare_exchange_strong(pending, Work, std::memory_order_acq_rel))
                    continue;
                w.ok = w.job->sample();
                w.job = nullptr;
                w.publish(Idle);
            }
            return nullptr;
        }
        void start(Sm2BatchRandom* request) {
            job = request;
            publish(Pending);
        }
        bool wait() {
            // The caller has already claimed the remaining chunks or is
            // unwinding. A helper which has not started can be cancelled.
            State pending = Pending;
            if (state.compare_exchange_strong(pending, Idle, std::memory_order_acq_rel)) {
                job = nullptr;
                return true;
            }
            if (pending == Work) (void)wait_for_change(Work);
            return ok;
        }
    };
    // Keep the gate outside the pool. A later static destructor may still
    // request sampling after the worker threads have been shut down.
    static constexpr unsigned busy = 1, closing = 2;
    inline static std::atomic<unsigned> gate{0};
    struct Pool {
        static constexpr int capacity = 12;
        Worker workers[capacity];
        static int concurrency() {
            cpu_set_t cpus;
            if (sched_getaffinity(0, sizeof(cpus), &cpus) != 0) return 3;
            return std::max(0, std::min(capacity, CPU_COUNT(&cpus) - 1));
        }
    };
    struct Drain {
        pid_t owner;
        ~Drain() {
            if (owner != getpid()) return;
            gate.fetch_or(closing, std::memory_order_acq_rel);
            while (gate.load(std::memory_order_acquire) & busy) sched_yield();
        }
    };
    Pool* active = nullptr;
    int started = 0;
#endif
    bool success = true;
public:
    Sm2BatchRandom(uint8_t* out, size_t n) : dst(out), total(n) {
#if defined(__linux__) && defined(__x86_64__) && !defined(__CUDA_ARCH__)
        if (n < 2048) return;
        // Overlapping requests and forked children use the calling thread.
        static const pid_t owner = getpid();
        unsigned idle = 0;
        if (owner != getpid() ||
            !gate.compare_exchange_strong(idle, busy, std::memory_order_acquire)) return;
        static Pool pool;
        static Drain drain{owner}; // Close admission before destroying any worker.
        active = &pool;
        // Keep at least two full draws per helper, and leave a core for
        // the caller. Helpers are created only when their slot is used.
        const int helpers = std::min(Pool::concurrency(), (int)std::min(n / 256u, size_t(Pool::capacity)));
        for (int i = 0; i < helpers; ++i) {
            auto& worker = pool.workers[i];
            if (!worker.launch()) break;
            worker.start(this);
            ++started;
        }
#endif
    }
    Sm2BatchRandom(const Sm2BatchRandom&) = delete;
    Sm2BatchRandom& operator=(const Sm2BatchRandom&) = delete;
    void join() {
#if defined(__linux__) && defined(__x86_64__) && !defined(__CUDA_ARCH__)
        if (!active) return;
        for (int i = 0; i < started; ++i)
            if (!active->workers[i].wait()) success = false;
        active = nullptr;
        gate.fetch_and(~busy, std::memory_order_release);
#endif
    }
    bool finish() {
#if defined(__linux__) && defined(__x86_64__) && !defined(__CUDA_ARCH__)
        if (active) success = sample();
        else
#endif
            success = sm2_sample_csprng_scalars(dst, total);
        join();
        return success;
    }
    ~Sm2BatchRandom() { join(); }
};

bool pubkey_from_privkey_cuda(const uint8_t* privkeys32, uint8_t* pubkeys64_out, size_t n) {
    if (n == 0) return true;
    if (!privkeys32 || !pubkeys64_out) return false;
    if (n > SIZE_MAX / 64u) return false;
    CudaBuffer<uint8_t> d_priv(true), d_pub;
    CudaBuffer<int> d_err;
    GUOMI_CUDA_TRY(d_priv.alloc(n * 32u));
    GUOMI_CUDA_TRY(d_pub.alloc(n * 64u));
    GUOMI_CUDA_TRY(d_err.alloc(1));
    GUOMI_CUDA_TRY(cudaMemset(d_err.get(), 0, sizeof(int)));
    GUOMI_CUDA_TRY(cudaMemcpy(d_priv.get(), privkeys32, n * 32u, cudaMemcpyHostToDevice));
    int sms = query_gpu_hw_info().num_sms;
    size_t grid = std::min<size_t>((n + 31) / 32, (size_t)sms * 32);
    if (grid == 0) grid = 1;
    k_sm2_pubkey_api<<<(unsigned)grid, 32>>>(d_priv.get(), d_pub.get(), d_err.get(), n);
    GUOMI_CUDA_TRY(cudaGetLastError());
    GUOMI_CUDA_TRY(cudaDeviceSynchronize());
    int h_err = 0;
    GUOMI_CUDA_TRY(cudaMemcpy(&h_err, d_err.get(), sizeof(int), cudaMemcpyDeviceToHost));
    if (h_err != 0) return false;
    GUOMI_CUDA_TRY(cudaMemcpy(pubkeys64_out, d_pub.get(), n * 64u, cudaMemcpyDeviceToHost));
    return true;
}

// Pure-CPU SM2 helpers (compute_za_cpu, compute_msg_digest_cpu, sig_raw_to_der_cpu, sig_der_to_raw_cpu)
// are implemented in src/backends/cpu/sm2_cpu.cpp so CPU-only builds link without CUDA.

static bool sm2_sign_device_digests(const uint8_t* privkeys32, const uint8_t* d_dgst,
                                    uint8_t* sigs64_out, size_t n, const uint8_t* optional_k32) {
    if (n > SIZE_MAX / 64u) return false;
    SecureByteVector h_k(n * 32u);
    if (optional_k32) {
        memcpy(h_k.data(), optional_k32, n * 32u);
    }
    CudaBuffer<uint8_t> d_priv(true), d_k(true), d_sig, d_retry;
    if (d_priv.alloc(n * 32u) != cudaSuccess || d_k.alloc(n * 32u) != cudaSuccess ||
        d_sig.alloc(n * 64u) != cudaSuccess || d_retry.alloc(n) != cudaSuccess) {
        return false;
    }
    if (cudaMemcpy(d_priv.get(), privkeys32, n * 32u, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(d_retry.get(), 1, n) != cudaSuccess) {
        return false;
    }

    int sms = query_gpu_hw_info().num_sms;
    size_t grid = std::min<size_t>((n + 31) / 32, (size_t)sms * 32);
    if (grid == 0) grid = 1;

    const bool prepare = !optional_k32 && n >= SM2_PREPARE_MIN_BATCH;
    if (prepare) {
        k_sm2_prepare_sign<<<(unsigned)grid, 32>>>(d_priv.get(), d_retry.get(), n);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    if (!optional_k32 && !sm2_sample_csprng_scalars(h_k.data(), n)) return false;
    std::vector<uint8_t> h_retry(n, 1u);
    bool all_ok = false;
    for (int attempt = 0; attempt < 8; ++attempt) {
        if (cudaMemcpy(d_k.get(), h_k.data(), n * 32u, cudaMemcpyHostToDevice) != cudaSuccess) return false;
        if (prepare) k_sm2_sign_api<true><<<(unsigned)grid, 32>>>(d_priv.get(), d_dgst, d_k.get(), d_sig.get(), d_retry.get(), n);
        else k_sm2_sign_api<false><<<(unsigned)grid, 32>>>(d_priv.get(), d_dgst, d_k.get(), d_sig.get(), d_retry.get(), n);
        if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess ||
            cudaMemcpy(h_retry.data(), d_retry.get(), n, cudaMemcpyDeviceToHost) != cudaSuccess) {
            return false;
        }
        bool any_retry = false, hard_err = false;
        for (size_t i = 0; i < n; ++i) {
            if (h_retry[i] == 2u) { hard_err = true; break; }
            if (h_retry[i] != 0u) {
                any_retry = true;
                if (optional_k32) break;
                if (!sm2_sample_csprng_scalars(h_k.data() + i * 32u, 1)) { hard_err = true; break; }
            }
        }
        if (hard_err) break;
        if (!any_retry) { all_ok = true; break; }
        if (optional_k32) break;
    }
    if (all_ok) {
        if (cudaMemcpy(sigs64_out, d_sig.get(), n * 64u, cudaMemcpyDeviceToHost) != cudaSuccess) all_ok = false;
    }
    h_k.wipe();
    return all_ok;
}

bool sign_digests_batch_cuda(const uint8_t* privkeys32, const uint8_t* digests32,
                             uint8_t* sigs64_out, size_t n, const uint8_t* optional_k32) {
    if (n == 0) return true;
    if (!privkeys32 || !digests32 || !sigs64_out) return false;
    if (n > SIZE_MAX / 64u) return false;
    CudaBuffer<uint8_t> d_dgst;
    GUOMI_CUDA_TRY(d_dgst.alloc(n * 32u));
    GUOMI_CUDA_TRY(cudaMemcpy(d_dgst.get(), digests32, n * 32u, cudaMemcpyHostToDevice));
    return sm2_sign_device_digests(privkeys32, d_dgst.get(), sigs64_out, n, optional_k32);
}

bool verify_digests_batch_cuda(const uint8_t* pubkeys64, const uint8_t* digests32,
                               const uint8_t* sigs64, uint8_t* valid_out, size_t n) {
    if (n == 0) return true;
    if (!pubkeys64 || !digests32 || !sigs64 || !valid_out) return false;
    if (n > SIZE_MAX / 64u) return false;
    CudaBuffer<uint8_t> d_pub, d_dgst, d_sig, d_ok;
    GUOMI_CUDA_TRY(d_pub.alloc(n * 64u));
    GUOMI_CUDA_TRY(d_dgst.alloc(n * 32u));
    GUOMI_CUDA_TRY(d_sig.alloc(n * 64u));
    GUOMI_CUDA_TRY(d_ok.alloc(n));
    GUOMI_CUDA_TRY(cudaMemcpy(d_pub.get(),  pubkeys64, n * 64u, cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(cudaMemcpy(d_dgst.get(), digests32, n * 32u, cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(cudaMemcpy(d_sig.get(),  sigs64,    n * 64u, cudaMemcpyHostToDevice));
    GUOMI_CUDA_TRY(launch_sm2_verify(d_pub.get(), d_dgst.get(), d_sig.get(), d_ok.get(), n, query_gpu_hw_info(), nullptr));
    GUOMI_CUDA_TRY(cudaDeviceSynchronize());
    GUOMI_CUDA_TRY(cudaMemcpy(valid_out, d_ok.get(), n, cudaMemcpyDeviceToHost));
    return true;
}

static cudaStream_t sm2_default_stream() {
#ifdef CUDA_API_PER_THREAD_DEFAULT_STREAM
    return cudaStreamPerThread;
#else
    return cudaStreamLegacy;
#endif
}

// The synchronous entry points can borrow a single bounded allocation.
// A private view keeps ownership distinct from the caller's workspace.
// Resolve it in the current context each time, including after reset.
static constexpr size_t sm2_temp_limit = 2u << 20;
class Sm2Temporary {
    inline static std::atomic_flag busy = ATOMIC_FLAG_INIT;
    GpuWorkspace::Impl view{};
    size_t bytes = 0;
public:
    Sm2Temporary() = default;
    Sm2Temporary(const Sm2Temporary&) = delete;
    Sm2Temporary& operator=(const Sm2Temporary&) = delete;
    Status borrow(GpuWorkspace::Impl*& impl, size_t dev, size_t secret = 0) {
        if (dev > sm2_temp_limit || secret > sm2_temp_limit - dev ||
            busy.test_and_set(std::memory_order_acquire)) return Status::Ok;
        uint8_t* p = nullptr;
        const auto err = public_keys::acquire_storage<uint8_t, sm2_temp_limit>(p, impl->stream);
        if (!p || err != cudaSuccess) {
            busy.clear(std::memory_order_release);
            if (err != cudaSuccess) (void)cudaGetLastError();
            return cuda_err_to_status(err);
        }
        bytes = dev + secret;
        view.valid = true;
        view.stream = impl->stream;
        view.dev_ptr = p;
        view.dev_cap = dev;
        view.secret_ptr = secret ? view.dev_ptr + dev : nullptr;
        view.secret_cap = secret;
        impl = &view;
        return Status::Ok;
    }

    // Wipe all data (including input and output) before releasing the lease.
    // If completion is uncertain, retire the slot instead of reusing it.
    bool release() noexcept {
        if (!bytes) return true;
        const auto err = cudaMemsetAsync(view.dev_ptr, 0, bytes, view.stream);
        const auto done = cudaStreamSynchronize(view.stream);
        if (err != cudaSuccess || done != cudaSuccess) {
            (void)cudaGetLastError();
            (void)cudaMemsetAsync(view.dev_ptr, 0, bytes, view.stream);
            (void)cudaStreamSynchronize(view.stream);
            bytes = 0;
            return false;
        }
        bytes = 0;
        busy.clear(std::memory_order_release);
        return true;
    }
    ~Sm2Temporary() { (void)release(); }
};

// ============================================================================
// v13.0 Reusable-Workspace & Asynchronous Stream SM2 APIs
//   - Single grow-only device arena + dedicated non-blocking stream (zero per-call cudaMalloc)
//   - Never invokes global cudaDeviceSynchronize()
//   - Typed Status codes + DER-to-bitmap verify_der_messages_batch()
// ============================================================================

struct Sm2SpanLayout {
    bool packed = true;
    size_t stride = 0;

    cudaError_t upload(GpuWorkspace::Impl* impl, Sm2DeviceSpans& dst, size_t bytes, size_t n,
                       const size_t* offsets, const size_t* lengths) const {
        dst = {nullptr, nullptr, bytes, stride};
        if (stride) return cudaSuccess;
        auto* d_off = impl->bump_dev<size_t>(n);
        dst.offsets = d_off;
        cudaError_t err = cudaMemcpyAsync(d_off, offsets, n * sizeof(size_t), cudaMemcpyHostToDevice, impl->stream);
        if (err != cudaSuccess || packed) return err;
        auto* d_len = impl->bump_dev<size_t>(n);
        dst.lengths = d_len;
        return cudaMemcpyAsync(d_len, lengths, n * sizeof(size_t), cudaMemcpyHostToDevice, impl->stream);
    }
};

static Status sm2_span_end_status(const size_t* offs, const size_t* lens, size_t n,
                                  const uint8_t* buf, size_t max_single_len, size_t& out_bytes,
                                  Sm2SpanLayout* layout = nullptr) {
    out_bytes = 0;
    // Scan a packed prefix while offsets and lengths agree. A hole, a
    // repeated offset or an empty item switches to general span bounds.
    size_t i = 0;
    size_t end = 0;
    if (layout && buf && n) {
        const size_t first = lens[0];
        size_t varied = 0;
        for (; i < n; ++i) {
            const size_t len = lens[i];
            if (!len || (max_single_len && len > max_single_len) || offs[i] != end) break;
            if (end > SIZE_MAX - len) return Status::Overflow;
            end += len;
            varied |= len ^ first;
        }
        if (i == n) {
            *layout = {true, varied ? 0u : first};
            out_bytes = end;
            return Status::Ok;
        }
    }
    for (; i < n; ++i) {
        const size_t len = lens[i];
        if (!len) continue;
        if (!buf || (max_single_len && len > max_single_len)) return Status::InvalidArg;
        if (offs[i] > SIZE_MAX - len) return Status::Overflow;
        end = std::max(end, offs[i] + len);
    }
    if (layout) *layout = {n == 0, 0u};
    out_bytes = end;
    return Status::Ok;
}

Status pubkey_from_privkey(GpuWorkspace& ws, const uint8_t* privkeys32, uint8_t* pubkeys64_out, size_t n) {
    if (n == 0) return Status::Ok;
    if (!privkeys32 || !pubkeys64_out) return Status::InvalidArg;
    if (n > SIZE_MAX / 64u) return Status::Overflow;
    if (!ws.is_valid()) return Status::NotAvailable;

    auto* impl = ws.impl();
    cudaStream_t stream = impl->stream;
    Status ast = impl->ensure_secret_arena(GpuWorkspace::Impl::align256(n * 32u));
    if (ast != Status::Ok) return ast;
    ast = impl->ensure_dev_arena(GpuWorkspace::Impl::align256(n * 64u) + GpuWorkspace::Impl::align256(sizeof(int)));
    if (ast != Status::Ok) return ast;

    impl->begin_secret_frame();
    impl->begin_dev_frame();
    uint8_t* d_priv = impl->bump_secret<uint8_t>(n * 32u);
    uint8_t* d_pub  = impl->bump_dev<uint8_t>(n * 64u);
    int*     d_err  = impl->bump_dev<int>(1);

    cudaError_t err = cudaMemsetAsync(d_err, 0, sizeof(int), stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(d_priv, privkeys32, n * 32u, cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        impl->scrub_secret_async();
        impl->last_st = cuda_err_to_status(err);
        return impl->last_st;
    }

    int sms = query_gpu_hw_info().num_sms;
    size_t grid = std::min<size_t>((n + 31u) / 32u, (size_t)sms * 32u);
    if (grid == 0) grid = 1;
    k_sm2_pubkey_api<<<(unsigned)grid, 32, 0, stream>>>(d_priv, d_pub, d_err, n);
    err = cudaGetLastError();
    int h_err = 0;
    if (err == cudaSuccess) err = cudaMemcpyAsync(&h_err, d_err, sizeof(int), cudaMemcpyDeviceToHost, stream);
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    impl->scrub_secret_async();
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        impl->last_st = cuda_err_to_status(err);
        return impl->last_st;
    }
    if (h_err != 0) {
        impl->last_st = Status::InvalidArg;
        return Status::InvalidArg;
    }
    err = cudaMemcpyAsync(pubkeys64_out, d_pub, n * 64u, cudaMemcpyDeviceToHost, stream);
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        impl->last_st = cuda_err_to_status(err);
        return impl->last_st;
    }
    impl->last_st = Status::Ok;
    return Status::Ok;
}

// Bound the ten aligned allocations used by both message paths before
// summing sizes. This also covers the smaller, separate signing secret arena.
static bool sm2_message_arena_fits(size_t n, size_t id_bytes, size_t msg_bytes) {
    constexpr size_t per_item = 2 * 64 + 32 + 1 + 4 * sizeof(size_t);
    constexpr size_t limit = SIZE_MAX - 10 * 255;
    return id_bytes <= limit && msg_bytes <= limit - id_bytes &&
           n <= (limit - id_bytes - msg_bytes) / per_item;
}

static Status sign_messages_impl(Sm2Temporary* temp, GpuWorkspace& ws,
                           const uint8_t* privkeys32, const uint8_t* pubkeys64,
                           const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                           const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                           uint8_t* sigs64_out, size_t n) {
    if (n == 0) return Status::Ok;
    if (!privkeys32 || !pubkeys64 || !sigs64_out || !id_offsets || !id_lengths || !msg_offsets || !msg_lengths)
        return Status::InvalidArg;
    if (!sm2_message_arena_fits(n, 0, 0)) return Status::Overflow;
    if (!ws.is_valid()) return Status::NotAvailable;

    Sm2SpanLayout id_layout, msg_layout;
    size_t id_bytes = 0, msg_bytes = 0;
    Status sst = sm2_span_end_status(id_offsets, id_lengths, n, ids, 8191u, id_bytes, &id_layout);
    if (sst != Status::Ok) return sst;
    sst = sm2_span_end_status(msg_offsets, msg_lengths, n, msgs, (1ULL << 61) - 64u, msg_bytes, &msg_layout);
    if (sst != Status::Ok) return sst;
    if (!sm2_message_arena_fits(n, id_bytes, msg_bytes)) return Status::Overflow;

    SecureByteVector h_k;
    std::vector<uint8_t> h_retry;
    try {
        h_k.buf.resize(n * 32u);
        h_retry.resize(n);
    } catch (const std::bad_alloc&) {
        return Status::OutOfMemory;
    }

    Sm2BatchRandom sampler(h_k.data(), n);
    auto* impl = ws.impl();
    cudaStream_t stream = impl->stream;
    const size_t off_bytes = n * sizeof(size_t);
    const size_t dev_need = GpuWorkspace::Impl::align256(n * 64u) * 2u // pub + sig
                          + GpuWorkspace::Impl::align256(n * 32u)      // dgst
                          + GpuWorkspace::Impl::align256(n)            // retry
                          + GpuWorkspace::Impl::align256(id_bytes)
                          + GpuWorkspace::Impl::align256(msg_bytes)
                          + GpuWorkspace::Impl::align256(off_bytes) * 4u;
    const size_t sec_need = GpuWorkspace::Impl::align256(n * 32u) * 2u; // priv + k

    if (temp && n >= SM2_PREPARE_MIN_BATCH) {
        const auto st = temp->borrow(impl, dev_need, sec_need);
        if (st != Status::Ok) return st;
    }
    Status ast = impl->ensure_dev_arena(dev_need);
    if (ast != Status::Ok) return ast;
    ast = impl->ensure_secret_arena(sec_need);
    if (ast != Status::Ok) return ast;

    impl->begin_dev_frame();
    impl->begin_secret_frame();
    uint8_t* d_pub   = impl->bump_dev<uint8_t>(n * 64u);
    uint8_t* d_sig   = impl->bump_dev<uint8_t>(n * 64u);
    uint8_t* d_dgst  = impl->bump_dev<uint8_t>(n * 32u);
    uint8_t* d_retry = impl->bump_dev<uint8_t>(n);
    uint8_t* d_ids   = (id_bytes > 0)  ? impl->bump_dev<uint8_t>(id_bytes)  : nullptr;
    uint8_t* d_msgs  = (msg_bytes > 0) ? impl->bump_dev<uint8_t>(msg_bytes) : nullptr;
    Sm2DeviceSpans id_span{}, msg_span{};
    uint8_t* d_priv  = impl->bump_secret<uint8_t>(n * 32u);
    uint8_t* d_k     = impl->bump_secret<uint8_t>(n * 32u);

    auto fail_cuda = [&](cudaError_t e) -> Status {
        (void)cudaGetLastError();
        impl->scrub_secret_async();
        (void)cudaStreamSynchronize(stream);
        sampler.join();
        h_k.wipe();
        impl->last_st = cuda_err_to_status(e);
        return impl->last_st;
    };

    cudaError_t err = cudaMemcpyAsync(d_pub, pubkeys64, n * 64u, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess && id_bytes > 0)  err = cudaMemcpyAsync(d_ids,  ids,  id_bytes,  cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess && msg_bytes > 0) err = cudaMemcpyAsync(d_msgs, msgs, msg_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) err = id_layout.upload(impl, id_span, id_bytes, n, id_offsets, id_lengths);
    if (err == cudaSuccess) err = msg_layout.upload(impl, msg_span, msg_bytes, n, msg_offsets, msg_lengths);
    if (err == cudaSuccess) err = cudaMemcpyAsync(d_priv, privkeys32,  n * 32u,   cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess && n < SM2_PREPARE_MIN_BATCH) err = cudaMemsetAsync(d_retry, 1, n, stream);
    if (err != cudaSuccess) return fail_cuda(err);

    const auto hw = query_gpu_hw_info();
    int sms = hw.num_sms;
    size_t grid_s = std::min<size_t>((n + 31u) / 32u, (size_t)sms * 32u);
    if (grid_s == 0) grid_s = 1;
    const bool prepare = n >= SM2_PREPARE_MIN_BATCH;
#if defined(GUOMI_SM2_SIGNED_WINDOWS)
    constexpr unsigned tile = 128u;
    const bool joint = prepare && hw.cc_major == 12 && hw.cc_minor == 0 && n <= size_t(sms) * 128u;
#else
    constexpr bool joint = false;
#endif
    if (prepare && !joint) {
        k_sm2_prepare_messages<<<(unsigned)grid_s, 64, 0, stream>>>(
            d_pub, d_ids, id_span, d_msgs, msg_span, d_dgst, d_priv, d_retry, n);
    } else if (!prepare) {
        size_t grid_m = std::min<size_t>((n + 127u) / 128u, (size_t)sms * 32u);
        if (grid_m == 0) grid_m = 1;
        k_sm2_msg_digest_gpu<<<(unsigned)grid_m, 128, 0, stream>>>(
            d_pub, d_ids, id_span, d_msgs, msg_span, d_dgst, n);
    }
    if (!joint) err = cudaGetLastError();
    if (err != cudaSuccess) return fail_cuda(err);

    // A separate preparation kernel, if launched, overlaps nonce generation.
    if (!sampler.finish()) {
        impl->scrub_secret_async();
        (void)cudaStreamSynchronize(stream);
        impl->last_st = Status::RngFailed;
        return impl->last_st;
    }
    Status res_st = Status::VerifyFailed;
    for (int attempt = 0; attempt < 8; ++attempt) {
        err = cudaMemcpyAsync(d_k, h_k.data(), n * 32u, cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) return fail_cuda(err);
#if defined(GUOMI_SM2_SIGNED_WINDOWS)
        if (joint && attempt == 0) {
            k_sm2_sign_messages<tile><<<(unsigned)((n + tile - 1u) / tile), 4 * tile, 0, stream>>>(
                d_pub, d_ids, id_span, d_msgs, msg_span, d_dgst, d_priv, d_k, d_sig, d_retry, n);
        } else
#endif
        if (prepare) k_sm2_sign_api<true><<<(unsigned)grid_s, 32, 0, stream>>>(d_priv, d_dgst, d_k, d_sig, d_retry, n);
        else k_sm2_sign_api<false><<<(unsigned)grid_s, 32, 0, stream>>>(d_priv, d_dgst, d_k, d_sig, d_retry, n);
        err = cudaGetLastError();
        if (err == cudaSuccess) err = cudaMemcpyAsync(h_retry.data(), d_retry, n, cudaMemcpyDeviceToHost, stream);
        if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) return fail_cuda(err);

        uint8_t pending = 0;
        for (size_t i = 0; i < n; ++i) pending |= h_retry[i];
        if (pending == 0u) { res_st = Status::Ok; break; }
        bool hard_err = false, rng_err = false;
        for (size_t i = 0; i < n; ++i) {
            if (h_retry[i] == 2u) { hard_err = true; break; }
            if (h_retry[i] != 0u) {
                if (!sm2_sample_csprng_scalars(h_k.data() + i * 32u, 1)) { rng_err = true; break; }
            }
        }
        if (hard_err) { res_st = Status::InvalidArg; break; }
        if (rng_err)  { res_st = Status::RngFailed;  break; }
    }
    if (res_st == Status::Ok) {
        err = cudaMemcpyAsync(sigs64_out, d_sig, n * 64u, cudaMemcpyDeviceToHost, stream);
        if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) return fail_cuda(err);
    }
    impl->scrub_secret_async();
    h_k.wipe();
    impl->last_st = res_st;
    return res_st;
}

Status sign_messages_batch(GpuWorkspace& ws,
                           const uint8_t* privkeys32, const uint8_t* pubkeys64,
                           const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                           const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                           uint8_t* sigs64_out, size_t n) {
    return sign_messages_impl(nullptr, ws, privkeys32, pubkeys64, ids, id_offsets, id_lengths,
                              msgs, msg_offsets, msg_lengths, sigs64_out, n);
}

static Status verify_messages_impl(Sm2Temporary* temp, GpuWorkspace& ws,
                                   const uint8_t* pubkeys64,
                                   const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                                   const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                                   const uint8_t* sigs64, uint8_t* valid_out, size_t n) {
    if (n == 0) return Status::Ok;
    if (!pubkeys64 || !sigs64 || !valid_out || !id_offsets || !id_lengths || !msg_offsets || !msg_lengths)
        return Status::InvalidArg;
    if (!sm2_message_arena_fits(n, 0, 0)) return Status::Overflow;
    if (!ws.is_valid()) return Status::NotAvailable;

    Sm2SpanLayout id_layout, msg_layout;
    size_t id_bytes = 0, msg_bytes = 0;
    Status sst = sm2_span_end_status(id_offsets, id_lengths, n, ids, 8191u, id_bytes, &id_layout);
    if (sst != Status::Ok) return sst;
    sst = sm2_span_end_status(msg_offsets, msg_lengths, n, msgs, (1ULL << 61) - 64u, msg_bytes, &msg_layout);
    if (sst != Status::Ok) return sst;
    if (!sm2_message_arena_fits(n, id_bytes, msg_bytes)) return Status::Overflow;

    auto* impl = ws.impl();
    const size_t off_bytes = n * sizeof(size_t);
    const size_t need = GpuWorkspace::Impl::align256(n * 64u) * 2u
                      + GpuWorkspace::Impl::align256(n * 32u)
                      + GpuWorkspace::Impl::align256(n)
                      + GpuWorkspace::Impl::align256(id_bytes)
                      + GpuWorkspace::Impl::align256(msg_bytes)
                      + GpuWorkspace::Impl::align256(off_bytes) * 4u;
    if (temp && n >= SM2_PREPARE_MIN_BATCH) {
        const auto st = temp->borrow(impl, need);
        if (st != Status::Ok) return st;
    }
    Status ast = impl->ensure_dev_arena(need);
    if (ast != Status::Ok) return ast;

    impl->begin_dev_frame();
    uint8_t* d_pub  = impl->bump_dev<uint8_t>(n * 64u);
    uint8_t* d_sig  = impl->bump_dev<uint8_t>(n * 64u);
    uint8_t* d_dgst = impl->bump_dev<uint8_t>(n * 32u);
    uint8_t* d_ok   = impl->bump_dev<uint8_t>(n);
    uint8_t* d_ids  = (id_bytes > 0)  ? impl->bump_dev<uint8_t>(id_bytes)  : nullptr;
    uint8_t* d_msgs = (msg_bytes > 0) ? impl->bump_dev<uint8_t>(msg_bytes) : nullptr;
    Sm2DeviceSpans id_span{}, msg_span{};

    cudaStream_t stream = impl->stream;
    cudaError_t err = cudaMemcpyAsync(d_pub, pubkeys64, n * 64u, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(d_sig, sigs64, n * 64u, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess && id_bytes > 0)  err = cudaMemcpyAsync(d_ids,  ids,  id_bytes,  cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess && msg_bytes > 0) err = cudaMemcpyAsync(d_msgs, msgs, msg_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) err = id_layout.upload(impl, id_span, id_bytes, n, id_offsets, id_lengths);
    if (err == cudaSuccess) err = msg_layout.upload(impl, msg_span, msg_bytes, n, msg_offsets, msg_lengths);
    if (err != cudaSuccess) { (void)cudaGetLastError(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }

    err = launch_sm2_verify(d_pub, d_dgst, d_sig, d_ok, n, query_gpu_hw_info(), stream,
                            {d_ids, id_span, d_msgs, msg_span, true});
    if (err != cudaSuccess) { impl->last_st = cuda_err_to_status(err); return impl->last_st; }

    err = cudaMemcpyAsync(valid_out, d_ok, n, cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) { (void)cudaGetLastError(); impl->last_st = cuda_err_to_status(err); return impl->last_st; }

    impl->last_st = Status::Ok;
    return Status::Ok;
}

Status verify_messages_batch_async(GpuWorkspace& ws,
                                   const uint8_t* pubkeys64,
                                   const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                                   const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                                   const uint8_t* sigs64, uint8_t* valid_out, size_t n) {
    return verify_messages_impl(nullptr, ws, pubkeys64, ids, id_offsets, id_lengths,
                                msgs, msg_offsets, msg_lengths, sigs64, valid_out, n);
}

bool sign_messages_batch_cuda(const uint8_t* privkeys32, const uint8_t* pubkeys64,
                              const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                              const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                              uint8_t* sigs64_out, size_t n) {
    if (n == 0) return true;
    GpuWorkspace ws(sm2_default_stream());
    Sm2Temporary storage;
    const auto result = sign_messages_impl(&storage, ws, privkeys32, pubkeys64, ids, id_offsets, id_lengths,
                               msgs, msg_offsets, msg_lengths, sigs64_out, n);
    return storage.release() && result == Status::Ok;
}

bool verify_messages_batch_cuda(const uint8_t* pubkeys64,
                                const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                                const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                                const uint8_t* sigs64, uint8_t* valid_out, size_t n) {
    if (n == 0) return true;
    GpuWorkspace ws(sm2_default_stream());
    Sm2Temporary storage;
    const auto result = verify_messages_impl(&storage, ws, pubkeys64, ids, id_offsets, id_lengths,
                                 msgs, msg_offsets, msg_lengths, sigs64, valid_out, n);
    return storage.release() && result == Status::Ok && ws.synchronize() == Status::Ok;
}

Status verify_messages_batch(GpuWorkspace& ws,
                             const uint8_t* pubkeys64,
                             const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                             const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                             const uint8_t* sigs64, uint8_t* valid_out, size_t n) {
    Status st = verify_messages_batch_async(ws, pubkeys64, ids, id_offsets, id_lengths,
                                            msgs, msg_offsets, msg_lengths, sigs64, valid_out, n);
    if (st != Status::Ok || n == 0) return st;
    return ws.synchronize();
}

Status verify_der_messages_batch(GpuWorkspace& ws,
                                 const uint8_t* pubkeys64,
                                 const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                                 const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                                 const uint8_t* ders, const size_t* der_offsets, const size_t* der_lengths,
                                 uint8_t* status_codes_out, size_t n) {
    if (n == 0) return Status::Ok;
    if (!pubkeys64 || !id_offsets || !id_lengths || !msg_offsets || !msg_lengths ||
        !der_offsets || !der_lengths || !status_codes_out) {
        return Status::InvalidArg;
    }
    if (n > SIZE_MAX / 64u || n > SIZE_MAX / sizeof(size_t)) return Status::Overflow;
    if (!ws.is_valid()) return Status::NotAvailable;

    size_t der_span = 0;
    Status dst = sm2_span_end_status(der_offsets, der_lengths, n, ders, 256u, der_span);
    if (dst != Status::Ok) return dst;
    (void)der_span;

    auto* impl = ws.impl();
    const size_t host_need = GpuWorkspace::Impl::align256(n * 64u) + GpuWorkspace::Impl::align256(n);
    Status hst = impl->ensure_host_arena(host_need);
    if (hst != Status::Ok) return hst;
    impl->begin_host_frame();
    uint8_t* h_raw64 = impl->bump_host<uint8_t>(n * 64u);
    uint8_t* h_der_ok = impl->bump_host<uint8_t>(n);

    size_t n_der_valid = 0;
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* dp = (der_lengths[i] > 0) ? (ders + der_offsets[i]) : nullptr;
        if (dp && sig_der_to_raw_cpu(dp, der_lengths[i], h_raw64 + i * 64u)) {
            h_der_ok[i] = 1u;
            ++n_der_valid;
        } else {
            h_der_ok[i] = 0u;
            std::memset(h_raw64 + i * 64u, 0, 64u);
        }
    }

    if (n_der_valid == 0) {
        std::memset(status_codes_out, static_cast<int>(VerifyCode::InvalidDer), n);
        return Status::Ok;
    }

    Status vst = verify_messages_batch(ws, pubkeys64, ids, id_offsets, id_lengths,
                                       msgs, msg_offsets, msg_lengths, h_raw64, status_codes_out, n);
    if (vst != Status::Ok) return vst;

    for (size_t i = 0; i < n; ++i) {
        if (!h_der_ok[i]) {
            status_codes_out[i] = static_cast<uint8_t>(VerifyCode::InvalidDer);
        } else {
            status_codes_out[i] = status_codes_out[i]
                ? static_cast<uint8_t>(VerifyCode::Valid)
                : static_cast<uint8_t>(VerifyCode::InvalidSig);
        }
    }
    return Status::Ok;
}

} // namespace sm2
} // namespace guomi
