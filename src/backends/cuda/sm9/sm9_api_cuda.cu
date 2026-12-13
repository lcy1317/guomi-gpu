#include "guomi_gpu/sm9.h"
#include "sm9_curve.cuh"
#include "core/bench_utils.h"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

namespace guomi {
namespace sm9 {

// ============================================================================
// Device Serialization & On-Curve Helpers (GB/T 38635.2 / GmSSL 3.x Wire Bytes)
// ============================================================================
__device__ __forceinline__ void sm9_u256_from_be(U256& out, const uint8_t b[32]) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int o = (7 - i) * 4;
        out.v[i] = ((uint32_t)b[o]<<24) | ((uint32_t)b[o+1]<<16) | ((uint32_t)b[o+2]<<8) | b[o+3];
    }
}

__device__ __forceinline__ void sm9_u256_to_be(uint8_t b[32], const U256& a) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int o = (7 - i) * 4;
        uint32_t w = a.v[i];
        b[o+0] = (uint8_t)(w >> 24); b[o+1] = (uint8_t)(w >> 16);
        b[o+2] = (uint8_t)(w >> 8);  b[o+3] = (uint8_t)w;
    }
}

__device__ __forceinline__ bool sm9_u256_lt_const(const U256& a, const uint32_t c[8]) {
    for (int i = 7; i >= 0; --i) {
        if (a.v[i] != c[i]) return a.v[i] < c[i];
    }
    return false;
}

__device__ __forceinline__ void g1_to_bytes65(uint8_t out[65], const G1Affine& P_m) {
    U256 x, y; fp_from_mont(x, P_m.x); fp_from_mont(y, P_m.y);
    out[0] = 0x04u;
    sm9_u256_to_be(out + 1, x);
    sm9_u256_to_be(out + 33, y);
}

__device__ __forceinline__ bool g1_from_bytes65_checked(G1Affine& P_m, const uint8_t in[65]) {
    if (in[0] != 0x04u) return false;
    U256 x, y;
    sm9_u256_from_be(x, in + 1);
    sm9_u256_from_be(y, in + 33);
    if (!sm9_u256_lt_const(x, DC_Q) || !sm9_u256_lt_const(y, DC_Q)) return false;
    fp_to_mont(P_m.x, x);
    fp_to_mont(P_m.y, y);
    // Check y^2 == x^3 + 5 (mod q)
    U256 y2, x2, x3, five_n = {{5u,0,0,0,0,0,0,0}}, five_m, rhs, diff;
    fp_sqr(y2, P_m.y);
    fp_sqr(x2, P_m.x);
    fp_mul(x3, x2, P_m.x);
    fp_to_mont(five_m, five_n);
    fp_add(rhs, x3, five_m);
    fp_sub(diff, y2, rhs);
    return u256_is_zero(diff);
}

__device__ __forceinline__ void g2_to_bytes129(uint8_t out[129], const G2Affine& Q_m) {
    U256 x1, x0, y1, y0;
    fp_from_mont(x1, Q_m.x.c1); fp_from_mont(x0, Q_m.x.c0);
    fp_from_mont(y1, Q_m.y.c1); fp_from_mont(y0, Q_m.y.c0);
    out[0] = 0x04u;
    sm9_u256_to_be(out + 1,  x1);
    sm9_u256_to_be(out + 33, x0);
    sm9_u256_to_be(out + 65, y1);
    sm9_u256_to_be(out + 97, y0);
}

__device__ __forceinline__ bool g2_from_bytes129_checked(G2Affine& Q_m, const uint8_t in[129]) {
    if (in[0] != 0x04u) return false;
    U256 x1, x0, y1, y0;
    sm9_u256_from_be(x1, in + 1);  sm9_u256_from_be(x0, in + 33);
    sm9_u256_from_be(y1, in + 65); sm9_u256_from_be(y0, in + 97);
    if (!sm9_u256_lt_const(x1, DC_Q) || !sm9_u256_lt_const(x0, DC_Q) ||
        !sm9_u256_lt_const(y1, DC_Q) || !sm9_u256_lt_const(y0, DC_Q)) return false;
    fp_to_mont(Q_m.x.c1, x1); fp_to_mont(Q_m.x.c0, x0);
    fp_to_mont(Q_m.y.c1, y1); fp_to_mont(Q_m.y.c0, y0);
    // Check y^2 == x^3 + 5*u (mod q) on M-type sextic twist
    Fp2 y2, x2, x3, b2, rhs, diff;
    fp2_sqr_in(y2, Q_m.y);
    fp2_sqr_in(x2, Q_m.x);
    fp2_mul_in(x3, x2, Q_m.x);
    U256 five_n = {{5u,0,0,0,0,0,0,0}}, five_m;
    fp_to_mont(five_m, five_n);
    u256_zero(b2.c0); b2.c1 = five_m;
    fp2_add(rhs, x3, b2);
    fp2_sub(diff, y2, rhs);
    return u256_is_zero(diff.c0) && u256_is_zero(diff.c1);
}

__device__ __noinline__ void fp12_pow_cyc_api(Fp12& out, const Fp12& base, const U256& e) {
    Fp12 r; fp12_set_one(r);
    bool started = false;
    #pragma unroll 1
    for (int i = 7; i >= 0; --i) {
        uint32_t w = e.v[i];
        #pragma unroll 1
        for (int b = 31; b >= 0; --b) {
            if (started) fp12_sqr_cyc(r, r);
            if ((w >> b) & 1u) {
                if (!started) { r = base; started = true; }
                else fp12_mul(r, r, base);
            }
        }
    }
    out = r;
}

// ============================================================================
// Standard GB/T 38635.2 Public API Kernels
// ============================================================================
__global__ void k_api_sm9_h1(const uint8_t* __restrict__ ids,
                             const size_t* __restrict__ offs, const size_t* __restrict__ lens,
                             uint8_t hid, uint8_t* __restrict__ out32, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    U256 h1;
    sm9_h1_generic(h1, ids ? (ids + offs[i]) : nullptr, (int)lens[i], hid);
    sm9_u256_to_be(out32 + i * 32, h1);
}

__global__ void k_api_sm9_ibs_mpk(const uint8_t* __restrict__ ks32, uint8_t* __restrict__ ppubs129) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    U256 ks; sm9_u256_from_be(ks, ks32);
    G2Affine P2;
    u256_load_const(P2.x.c0, DC_P2_X0); u256_load_const(P2.x.c1, DC_P2_X1);
    u256_load_const(P2.y.c0, DC_P2_Y0); u256_load_const(P2.y.c1, DC_P2_Y1);
    G2Jac jpub; g2_scalar_mul_gls_jac(jpub, P2, ks);
    G2Affine Ppub; g2_to_affine(Ppub, jpub);
    g2_to_bytes129(ppubs129, Ppub);
}

__global__ void k_api_sm9_ibe_mpk(const uint8_t* __restrict__ ke32, uint8_t* __restrict__ ppube65) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    U256 ke; sm9_u256_from_be(ke, ke32);
    G1Affine P1; u256_load_const(P1.x, DC_P1_X); u256_load_const(P1.y, DC_P1_Y);
    G1Jac jpub; g1_scalar_mul_glv_jac(jpub, P1, ke);
    G1Affine Ppub; g1_to_affine(Ppub, jpub);
    g1_to_bytes65(ppube65, Ppub);
}

__global__ void k_api_sm9_ibs_keygen(const uint8_t* __restrict__ ks32,
                                     const uint8_t* __restrict__ ids,
                                     const size_t* __restrict__ offs, const size_t* __restrict__ lens,
                                     uint8_t* __restrict__ dsa65_out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    U256 ks, h1, t1, t1_inv, t2, one = {{1u,0,0,0,0,0,0,0}};
    sm9_u256_from_be(ks, ks32);
    sm9_h1_generic(h1, ids ? (ids + offs[i]) : nullptr, (int)lens[i], HID_SIGN);
    fn_add(t1, h1, ks);
    fn_inv(t1_inv, t1);         // t1^{-1} * R^2
    fn_mul(t2, t1_inv, ks);     // ks * t1^{-1} * R
    fn_mul(t2, t2, one);        // ks * t1^{-1} (normal domain)
    G1Affine P1; u256_load_const(P1.x, DC_P1_X); u256_load_const(P1.y, DC_P1_Y);
    G1Jac jds; g1_scalar_mul_glv_jac(jds, P1, t2);
    G1Affine ds; g1_to_affine(ds, jds);
    g1_to_bytes65(dsa65_out + i * 65, ds);
}

__global__ void k_api_sm9_g2_keygen(const uint8_t* __restrict__ ke32, uint8_t hid,
                                    const uint8_t* __restrict__ ids,
                                    const size_t* __restrict__ offs, const size_t* __restrict__ lens,
                                    uint8_t* __restrict__ de129_out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    U256 ke, h1, t1, t1_inv, t2, one = {{1u,0,0,0,0,0,0,0}};
    sm9_u256_from_be(ke, ke32);
    sm9_h1_generic(h1, ids ? (ids + offs[i]) : nullptr, (int)lens[i], hid);
    fn_add(t1, h1, ke);
    fn_inv(t1_inv, t1);
    fn_mul(t2, t1_inv, ke);
    fn_mul(t2, t2, one);
    G2Affine P2;
    u256_load_const(P2.x.c0, DC_P2_X0); u256_load_const(P2.x.c1, DC_P2_X1);
    u256_load_const(P2.y.c0, DC_P2_Y0); u256_load_const(P2.y.c1, DC_P2_Y1);
    G2Jac jde; g2_scalar_mul_gls_jac(jde, P2, t2);
    G2Affine de; g2_to_affine(de, jde);
    g2_to_bytes129(de129_out + i * 129, de);
}

__global__ void k_api_sm9_pair_p1_ppubs(const uint8_t* __restrict__ ppubs129, Fp12* __restrict__ g_out, int* __restrict__ ok) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    G2Affine Ppubs;
    if (!g2_from_bytes129_checked(Ppubs, ppubs129)) { *ok = 0; return; }
    G1Affine P1; u256_load_const(P1.x, DC_P1_X); u256_load_const(P1.y, DC_P1_Y);
    sm9_pairing_dev(*g_out, P1, Ppubs);
    *ok = 1;
}

__global__ void k_api_sm9_pair_ppube_p2(const uint8_t* __restrict__ ppube65, Fp12* __restrict__ g_out, int* __restrict__ ok) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    G1Affine Ppube;
    if (!g1_from_bytes65_checked(Ppube, ppube65)) { *ok = 0; return; }
    G2Affine P2;
    u256_load_const(P2.x.c0, DC_P2_X0); u256_load_const(P2.x.c1, DC_P2_X1);
    u256_load_const(P2.y.c0, DC_P2_Y0); u256_load_const(P2.y.c1, DC_P2_Y1);
    sm9_pairing_dev(*g_out, Ppube, P2);
    *ok = 1;
}

__global__ void k_api_sm9_ibs_sign(const Fp12* __restrict__ g_base,
                                   const uint8_t* __restrict__ dsa65_list,
                                   const uint8_t* __restrict__ msgs,
                                   const size_t* __restrict__ offs, const size_t* __restrict__ lens,
                                   const uint8_t* __restrict__ r32_list,
                                   uint8_t* __restrict__ h32_out, uint8_t* __restrict__ s65_out,
                                   uint8_t* __restrict__ retry_out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    G1Affine dsA;
    if (!g1_from_bytes65_checked(dsA, dsa65_list + i * 65)) { retry_out[i] = 2u; return; }
    U256 r; sm9_u256_from_be(r, r32_list + i * 32);
    if (u256_is_zero(r) || !sm9_u256_lt_const(r, DC_N)) { retry_out[i] = 1u; return; }
    Fp12 w; fp12_pow_cyc_api(w, *g_base, r);
    U256 h;
    sm9_h2_full(h, msgs ? (msgs + offs[i]) : nullptr, (int)lens[i], w);
    U256 l; fn_sub(l, r, h);
    if (u256_is_zero(l)) { retry_out[i] = 1u; return; }
    G1Jac jS; g1_scalar_mul_glv_jac(jS, dsA, l);
    G1Affine S; g1_to_affine(S, jS);
    sm9_u256_to_be(h32_out + i * 32, h);
    g1_to_bytes65(s65_out + i * 65, S);
    retry_out[i] = 0u;
}

__global__ void k_api_sm9_ibs_verify(const uint8_t* __restrict__ ppubs129,
                                     const Fp12* __restrict__ g_base,
                                     const uint8_t* __restrict__ ids,
                                     const size_t* __restrict__ id_offs, const size_t* __restrict__ id_lens,
                                     const uint8_t* __restrict__ msgs,
                                     const size_t* __restrict__ msg_offs, const size_t* __restrict__ msg_lens,
                                     const uint8_t* __restrict__ h32_list,
                                     const uint8_t* __restrict__ s65_list,
                                     uint8_t* __restrict__ valid_out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    G2Affine Ppubs;
    if (!g2_from_bytes129_checked(Ppubs, ppubs129)) { valid_out[i] = 0u; return; }
    U256 h; sm9_u256_from_be(h, h32_list + i * 32);
    if (u256_is_zero(h) || !sm9_u256_lt_const(h, DC_N)) { valid_out[i] = 0u; return; }
    G1Affine S;
    if (!g1_from_bytes65_checked(S, s65_list + i * 65)) { valid_out[i] = 0u; return; }

    Fp12 t; fp12_pow_cyc_api(t, *g_base, h);
    U256 h1; sm9_h1_generic(h1, ids ? (ids + id_offs[i]) : nullptr, (int)id_lens[i], HID_SIGN);
    G2Affine P2;
    u256_load_const(P2.x.c0, DC_P2_X0); u256_load_const(P2.x.c1, DC_P2_X1);
    u256_load_const(P2.y.c0, DC_P2_Y0); u256_load_const(P2.y.c1, DC_P2_Y1);
    G2Jac jP; g2_scalar_mul_gls_jac(jP, P2, h1);
    g2_add_mixed_in(jP, jP, Ppubs);
    if (jP.inf) { valid_out[i] = 0u; return; }
    G2Affine P; g2_to_affine(P, jP);

    Fp12 u, w;
    sm9_pairing_dev(u, S, P);
    fp12_mul(w, u, t);
    U256 h2;
    sm9_h2_full(h2, msgs ? (msgs + msg_offs[i]) : nullptr, (int)msg_lens[i], w);
    uint32_t diff = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) diff |= (h2.v[k] ^ h.v[k]);
    valid_out[i] = (diff == 0u) ? 1u : 0u;
}

__global__ void k_api_sm9_ibe_kem_encap(const uint8_t* __restrict__ ppube65,
                                        const Fp12* __restrict__ g_base,
                                        const uint8_t* __restrict__ ids,
                                        const size_t* __restrict__ offs, const size_t* __restrict__ lens,
                                        const uint8_t* __restrict__ r32_list,
                                        int klen, uint8_t* __restrict__ c65_out,
                                        uint8_t* __restrict__ key_out,
                                        uint8_t* __restrict__ retry_out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    G1Affine Ppube;
    if (!g1_from_bytes65_checked(Ppube, ppube65)) { retry_out[i] = 2u; return; }
    U256 r; sm9_u256_from_be(r, r32_list + i * 32);
    if (u256_is_zero(r) || !sm9_u256_lt_const(r, DC_N)) { retry_out[i] = 1u; return; }
    U256 h1; sm9_h1_generic(h1, ids ? (ids + offs[i]) : nullptr, (int)lens[i], HID_ENC);
    G1Affine P1; u256_load_const(P1.x, DC_P1_X); u256_load_const(P1.y, DC_P1_Y);
    G1Jac jQ; g1_scalar_mul_glv_jac(jQ, P1, h1);
    g1_add_mixed_in(jQ, jQ, Ppube);
    if (jQ.inf) { retry_out[i] = 2u; return; }
    G1Affine QB; g1_to_affine(QB, jQ);
    G1Jac jC; g1_scalar_mul_glv_jac(jC, QB, r);
    G1Affine C; g1_to_affine(C, jC);
    Fp12 w; fp12_pow_cyc_api(w, *g_base, r);

    Sm3StreamDev st;
    st.init();
    st.update_u256_mont_be(C.x);
    st.update_u256_mont_be(C.y);
    st.update_fp12_mont_be(w);
    st.update(ids ? (ids + offs[i]) : nullptr, (int)lens[i]);
    uint8_t* dst = key_out + i * (size_t)klen;
    st.finish_kdf(dst, klen);
    uint8_t nz = 0;
    for (int j = 0; j < klen; ++j) nz |= dst[j];
    if (nz == 0u) { retry_out[i] = 1u; return; }
    g1_to_bytes65(c65_out + i * 65, C);
    retry_out[i] = 0u;
}

__global__ void k_api_sm9_ibe_kem_decap(const uint8_t* __restrict__ deb129_list,
                                        const uint8_t* __restrict__ ids,
                                        const size_t* __restrict__ offs, const size_t* __restrict__ lens,
                                        const uint8_t* __restrict__ c65_list,
                                        int klen, uint8_t* __restrict__ key_out,
                                        uint8_t* __restrict__ ok_out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    G2Affine deB;
    G1Affine C;
    if (!g2_from_bytes129_checked(deB, deb129_list + i * 129) ||
        !g1_from_bytes65_checked(C, c65_list + i * 65)) {
        ok_out[i] = 0u; return;
    }
    Fp12 w;
    sm9_pairing_dev(w, C, deB);
    Sm3StreamDev st;
    st.init();
    st.update_u256_mont_be(C.x);
    st.update_u256_mont_be(C.y);
    st.update_fp12_mont_be(w);
    st.update(ids ? (ids + offs[i]) : nullptr, (int)lens[i]);
    uint8_t* dst = key_out + i * (size_t)klen;
    st.finish_kdf(dst, klen);
    uint8_t nz = 0;
    for (int j = 0; j < klen; ++j) nz |= dst[j];
    ok_out[i] = (nz != 0u) ? 1u : 0u;
}

__global__ void k_api_sm9_ka_msg_exch(const uint8_t* __restrict__ ppube65,
                                      const uint8_t* __restrict__ peer_ids,
                                      const size_t* __restrict__ offs, const size_t* __restrict__ lens,
                                      const uint8_t* __restrict__ r32_list,
                                      uint8_t* __restrict__ r_pt65_out,
                                      uint8_t* __restrict__ ok_out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    G1Affine Ppube;
    if (!g1_from_bytes65_checked(Ppube, ppube65)) { ok_out[i] = 0u; return; }
    U256 r; sm9_u256_from_be(r, r32_list + i * 32);
    if (u256_is_zero(r) || !sm9_u256_lt_const(r, DC_N)) { ok_out[i] = 0u; return; }
    U256 h1; sm9_h1_generic(h1, peer_ids ? (peer_ids + offs[i]) : nullptr, (int)lens[i], HID_EXCH);
    G1Affine P1; u256_load_const(P1.x, DC_P1_X); u256_load_const(P1.y, DC_P1_Y);
    G1Jac jQ; g1_scalar_mul_glv_jac(jQ, P1, h1);
    g1_add_mixed_in(jQ, jQ, Ppube);
    if (jQ.inf) { ok_out[i] = 0u; return; }
    G1Affine Q; g1_to_affine(Q, jQ);
    G1Jac jR; g1_scalar_mul_glv_jac(jR, Q, r);
    G1Affine R; g1_to_affine(R, jR);
    g1_to_bytes65(r_pt65_out + i * 65, R);
    ok_out[i] = 1u;
}

__global__ void k_api_sm9_ka_skey(int is_initiator, const Fp12* __restrict__ g_base,
                                  const uint8_t* __restrict__ self_de129,
                                  const uint8_t* __restrict__ self_r32,
                                  const uint8_t* __restrict__ self_R65,
                                  const uint8_t* __restrict__ peer_R65,
                                  const uint8_t* __restrict__ self_ids,
                                  const size_t* __restrict__ self_id_offs, const size_t* __restrict__ self_id_lens,
                                  const uint8_t* __restrict__ peer_ids,
                                  const size_t* __restrict__ peer_id_offs, const size_t* __restrict__ peer_id_lens,
                                  int klen, uint8_t* __restrict__ sk_out,
                                  uint8_t* __restrict__ ok_out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    G2Affine de; G1Affine sR, pR;
    if (!g2_from_bytes129_checked(de, self_de129 + i * 129) ||
        !g1_from_bytes65_checked(sR, self_R65 + i * 65) ||
        !g1_from_bytes65_checked(pR, peer_R65 + i * 65)) {
        ok_out[i] = 0u; return;
    }
    U256 r; sm9_u256_from_be(r, self_r32 + i * 32);
    if (u256_is_zero(r) || !sm9_u256_lt_const(r, DC_N)) { ok_out[i] = 0u; return; }

    Fp12 g1, g2, g3;
    if (is_initiator) {
        fp12_pow_cyc_api(g1, *g_base, r);
        sm9_pairing_dev(g2, pR, de);
        fp12_pow_cyc_api(g3, g2, r);
    } else {
        sm9_pairing_dev(g1, pR, de);
        fp12_pow_cyc_api(g2, *g_base, r);
        fp12_pow_cyc_api(g3, g1, r);
    }

    const uint8_t* idA = is_initiator ? (self_ids ? self_ids + self_id_offs[i] : nullptr)
                                      : (peer_ids ? peer_ids + peer_id_offs[i] : nullptr);
    int idA_len        = is_initiator ? (int)self_id_lens[i] : (int)peer_id_lens[i];
    const uint8_t* idB = is_initiator ? (peer_ids ? peer_ids + peer_id_offs[i] : nullptr)
                                      : (self_ids ? self_ids + self_id_offs[i] : nullptr);
    int idB_len        = is_initiator ? (int)peer_id_lens[i] : (int)self_id_lens[i];
    const G1Affine& RA = is_initiator ? sR : pR;
    const G1Affine& RB = is_initiator ? pR : sR;

    Sm3StreamDev st;
    st.init();
    st.update(idA, idA_len);
    st.update(idB, idB_len);
    st.update_u256_mont_be(RA.x); st.update_u256_mont_be(RA.y);
    st.update_u256_mont_be(RB.x); st.update_u256_mont_be(RB.y);
    st.update_fp12_mont_be(g1);
    st.update_fp12_mont_be(g2);
    st.update_fp12_mont_be(g3);
    uint8_t* dst = sk_out + i * (size_t)klen;
    st.finish_kdf(dst, klen);
    uint8_t nz = 0;
    for (int j = 0; j < klen; ++j) nz |= dst[j];
    ok_out[i] = (nz != 0u) ? 1u : 0u;
}

// ============================================================================
// Host Wrappers
// ============================================================================
static bool sm9_urandom(uint8_t* dst, size_t len) {
    std::ifstream ur("/dev/urandom", std::ios::binary);
    if (!ur) return false;
    ur.read(reinterpret_cast<char*>(dst), (std::streamsize)len);
    return (bool)ur;
}

static size_t span_end(const size_t* offs, const size_t* lens, size_t n) {
    size_t mx = 0;
    for (size_t i = 0; i < n; ++i) {
        if (lens[i] > 0) {
            size_t e = offs[i] + lens[i];
            if (e > mx) mx = e;
        }
    }
    return mx;
}

bool sm9_h1_batch_cuda(const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                       uint8_t hid, uint8_t* h1_32_out, size_t n) {
    if (n == 0) return true;
    if (!id_offsets || !id_lengths || !h1_32_out) return false;
    size_t id_bytes = span_end(id_offsets, id_lengths, n);
    if (id_bytes > 0 && !ids) return false;
    uint8_t *d_ids = nullptr, *d_out = nullptr;
    size_t *d_off = nullptr, *d_len = nullptr;
    if (id_bytes) { GUOMI_CUDA_CHECK(cudaMalloc(&d_ids, id_bytes)); GUOMI_CUDA_CHECK(cudaMemcpy(d_ids, ids, id_bytes, cudaMemcpyHostToDevice)); }
    GUOMI_CUDA_CHECK(cudaMalloc(&d_off, n * sizeof(size_t)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_len, n * sizeof(size_t)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_out, n * 32));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_off, id_offsets, n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_len, id_lengths, n * sizeof(size_t), cudaMemcpyHostToDevice));
    k_api_sm9_h1<<<(unsigned)((n + 63) / 64), 64>>>(d_ids, d_off, d_len, hid, d_out, n);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());
    GUOMI_CUDA_CHECK(cudaMemcpy(h1_32_out, d_out, n * 32, cudaMemcpyDeviceToHost));
    if (d_ids) cudaFree(d_ids);
    cudaFree(d_off); cudaFree(d_len); cudaFree(d_out);
    return true;
}

bool sm9_ibs_master_pubkey_cuda(const uint8_t ks32[32], uint8_t ppubs129_out[129]) {
    if (!ks32 || !ppubs129_out) return false;
    uint8_t *d_k, *d_p;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_k, 32));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_p, 129));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_k, ks32, 32, cudaMemcpyHostToDevice));
    k_api_sm9_ibs_mpk<<<1, 1>>>(d_k, d_p);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());
    GUOMI_CUDA_CHECK(cudaMemcpy(ppubs129_out, d_p, 129, cudaMemcpyDeviceToHost));
    cudaFree(d_k); cudaFree(d_p);
    return true;
}

bool sm9_ibe_master_pubkey_cuda(const uint8_t ke32[32], uint8_t ppube65_out[65]) {
    if (!ke32 || !ppube65_out) return false;
    uint8_t *d_k, *d_p;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_k, 32));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_p, 65));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_k, ke32, 32, cudaMemcpyHostToDevice));
    k_api_sm9_ibe_mpk<<<1, 1>>>(d_k, d_p);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());
    GUOMI_CUDA_CHECK(cudaMemcpy(ppube65_out, d_p, 65, cudaMemcpyDeviceToHost));
    cudaFree(d_k); cudaFree(d_p);
    return true;
}

bool sm9_ibs_keygen_batch_cuda(const uint8_t ks32[32],
                               const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                               uint8_t* dsa65_out, size_t n) {
    if (n == 0) return true;
    if (!ks32 || !id_offsets || !id_lengths || !dsa65_out) return false;
    size_t id_bytes = span_end(id_offsets, id_lengths, n);
    if (id_bytes > 0 && !ids) return false;
    uint8_t *d_k = nullptr, *d_ids = nullptr, *d_out = nullptr;
    size_t *d_off = nullptr, *d_len = nullptr;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_k, 32));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_k, ks32, 32, cudaMemcpyHostToDevice));
    if (id_bytes) { GUOMI_CUDA_CHECK(cudaMalloc(&d_ids, id_bytes)); GUOMI_CUDA_CHECK(cudaMemcpy(d_ids, ids, id_bytes, cudaMemcpyHostToDevice)); }
    GUOMI_CUDA_CHECK(cudaMalloc(&d_off, n * sizeof(size_t)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_len, n * sizeof(size_t)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_out, n * 65));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_off, id_offsets, n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_len, id_lengths, n * sizeof(size_t), cudaMemcpyHostToDevice));
    k_api_sm9_ibs_keygen<<<(unsigned)((n + 63) / 64), 64>>>(d_k, d_ids, d_off, d_len, d_out, n);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());
    GUOMI_CUDA_CHECK(cudaMemcpy(dsa65_out, d_out, n * 65, cudaMemcpyDeviceToHost));
    cudaFree(d_k); if (d_ids) cudaFree(d_ids);
    cudaFree(d_off); cudaFree(d_len); cudaFree(d_out);
    return true;
}

static bool sm9_g2_keygen_common(const uint8_t ke32[32], uint8_t hid,
                                 const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                                 uint8_t* de129_out, size_t n) {
    if (n == 0) return true;
    if (!ke32 || !id_offsets || !id_lengths || !de129_out) return false;
    size_t id_bytes = span_end(id_offsets, id_lengths, n);
    if (id_bytes > 0 && !ids) return false;
    uint8_t *d_k = nullptr, *d_ids = nullptr, *d_out = nullptr;
    size_t *d_off = nullptr, *d_len = nullptr;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_k, 32));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_k, ke32, 32, cudaMemcpyHostToDevice));
    if (id_bytes) { GUOMI_CUDA_CHECK(cudaMalloc(&d_ids, id_bytes)); GUOMI_CUDA_CHECK(cudaMemcpy(d_ids, ids, id_bytes, cudaMemcpyHostToDevice)); }
    GUOMI_CUDA_CHECK(cudaMalloc(&d_off, n * sizeof(size_t)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_len, n * sizeof(size_t)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_out, n * 129));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_off, id_offsets, n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_len, id_lengths, n * sizeof(size_t), cudaMemcpyHostToDevice));
    k_api_sm9_g2_keygen<<<(unsigned)((n + 63) / 64), 64>>>(d_k, hid, d_ids, d_off, d_len, d_out, n);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());
    GUOMI_CUDA_CHECK(cudaMemcpy(de129_out, d_out, n * 129, cudaMemcpyDeviceToHost));
    cudaFree(d_k); if (d_ids) cudaFree(d_ids);
    cudaFree(d_off); cudaFree(d_len); cudaFree(d_out);
    return true;
}

bool sm9_ibe_keygen_batch_cuda(const uint8_t ke32[32],
                               const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                               uint8_t* deb129_out, size_t n) {
    return sm9_g2_keygen_common(ke32, HID_ENC, ids, id_offsets, id_lengths, deb129_out, n);
}

bool sm9_ka_keygen_batch_cuda(const uint8_t ke32[32],
                              const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                              uint8_t* de129_out, size_t n) {
    return sm9_g2_keygen_common(ke32, HID_EXCH, ids, id_offsets, id_lengths, de129_out, n);
}

bool sm9_ibs_sign_batch_cuda(const uint8_t ppubs129[129], const uint8_t* dsa65_list,
                             const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                             uint8_t* h32_out, uint8_t* s65_out, size_t n,
                             const uint8_t* optional_r32) {
    if (n == 0) return true;
    if (!ppubs129 || !dsa65_list || !msg_offsets || !msg_lengths || !h32_out || !s65_out) return false;
    size_t msg_bytes = span_end(msg_offsets, msg_lengths, n);
    if (msg_bytes > 0 && !msgs) return false;

    uint8_t *d_mpk = nullptr; Fp12* d_g = nullptr; int* d_ok = nullptr;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_mpk, 129));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_g, sizeof(Fp12)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_ok, sizeof(int)));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_mpk, ppubs129, 129, cudaMemcpyHostToDevice));
    k_api_sm9_pair_p1_ppubs<<<1, 1>>>(d_mpk, d_g, d_ok);
    int h_ok = 0;
    GUOMI_CUDA_CHECK(cudaMemcpy(&h_ok, d_ok, sizeof(int), cudaMemcpyDeviceToHost));
    cudaFree(d_mpk); cudaFree(d_ok);
    if (!h_ok) { cudaFree(d_g); return false; }

    std::vector<uint8_t> h_r(n * 32);
    if (optional_r32) {
        memcpy(h_r.data(), optional_r32, n * 32);
    } else {
        if (!sm9_urandom(h_r.data(), n * 32)) { cudaFree(d_g); return false; }
        for (size_t i = 0; i < n; ++i) { h_r[i * 32] &= 0x7Fu; h_r[i * 32 + 31] |= 0x01u; }
    }
    uint8_t *d_dsa = nullptr, *d_msgs = nullptr, *d_r = nullptr, *d_h = nullptr, *d_s = nullptr, *d_ret = nullptr;
    size_t *d_off = nullptr, *d_len = nullptr;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_dsa, n * 65));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_dsa, dsa65_list, n * 65, cudaMemcpyHostToDevice));
    if (msg_bytes) { GUOMI_CUDA_CHECK(cudaMalloc(&d_msgs, msg_bytes)); GUOMI_CUDA_CHECK(cudaMemcpy(d_msgs, msgs, msg_bytes, cudaMemcpyHostToDevice)); }
    GUOMI_CUDA_CHECK(cudaMalloc(&d_off, n * sizeof(size_t)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_len, n * sizeof(size_t)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_r,   n * 32));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_h,   n * 32));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_s,   n * 65));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_ret, n));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_off, msg_offsets, n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_len, msg_lengths, n * sizeof(size_t), cudaMemcpyHostToDevice));

    std::vector<uint8_t> h_ret(n, 1u);
    bool success = false;
    for (int attempt = 0; attempt < 8; ++attempt) {
        GUOMI_CUDA_CHECK(cudaMemcpy(d_r, h_r.data(), n * 32, cudaMemcpyHostToDevice));
        k_api_sm9_ibs_sign<<<(unsigned)((n + 63) / 64), 64>>>(d_g, d_dsa, d_msgs, d_off, d_len, d_r, d_h, d_s, d_ret, n);
        GUOMI_CUDA_CHECK(cudaDeviceSynchronize());
        GUOMI_CUDA_CHECK(cudaMemcpy(h_ret.data(), d_ret, n, cudaMemcpyDeviceToHost));
        bool any_retry = false, hard_err = false;
        for (size_t i = 0; i < n; ++i) {
            if (h_ret[i] == 2u) { hard_err = true; break; }
            if (h_ret[i] != 0u) {
                any_retry = true;
                if (optional_r32) break;
                if (!sm9_urandom(h_r.data() + i * 32, 32)) { hard_err = true; break; }
                h_r[i * 32] &= 0x7Fu; h_r[i * 32 + 31] |= 0x01u;
            }
        }
        if (hard_err) break;
        if (!any_retry) { success = true; break; }
        if (optional_r32) break;
    }
    if (success) {
        GUOMI_CUDA_CHECK(cudaMemcpy(h32_out, d_h, n * 32, cudaMemcpyDeviceToHost));
        GUOMI_CUDA_CHECK(cudaMemcpy(s65_out, d_s, n * 65, cudaMemcpyDeviceToHost));
    }
    cudaFree(d_g); cudaFree(d_dsa); if (d_msgs) cudaFree(d_msgs);
    cudaFree(d_off); cudaFree(d_len); cudaFree(d_r); cudaFree(d_h); cudaFree(d_s); cudaFree(d_ret);
    return success;
}

bool sm9_ibs_verify_batch_cuda(const uint8_t ppubs129[129],
                               const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                               const uint8_t* msgs, const size_t* msg_offsets, const size_t* msg_lengths,
                               const uint8_t* h32_list, const uint8_t* s65_list,
                               uint8_t* valid_out, size_t n) {
    if (n == 0) return true;
    if (!ppubs129 || !id_offsets || !id_lengths || !msg_offsets || !msg_lengths || !h32_list || !s65_list || !valid_out)
        return false;
    size_t id_bytes  = span_end(id_offsets, id_lengths, n);
    size_t msg_bytes = span_end(msg_offsets, msg_lengths, n);
    if ((id_bytes > 0 && !ids) || (msg_bytes > 0 && !msgs)) return false;

    uint8_t *d_mpk = nullptr; Fp12* d_g = nullptr; int* d_ok = nullptr;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_mpk, 129));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_g, sizeof(Fp12)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_ok, sizeof(int)));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_mpk, ppubs129, 129, cudaMemcpyHostToDevice));
    k_api_sm9_pair_p1_ppubs<<<1, 1>>>(d_mpk, d_g, d_ok);
    int h_ok = 0;
    GUOMI_CUDA_CHECK(cudaMemcpy(&h_ok, d_ok, sizeof(int), cudaMemcpyDeviceToHost));
    cudaFree(d_ok);
    if (!h_ok) { cudaFree(d_mpk); cudaFree(d_g); return false; }

    uint8_t *d_ids = nullptr, *d_msgs = nullptr, *d_h = nullptr, *d_s = nullptr, *d_v = nullptr;
    size_t *d_ioff = nullptr, *d_ilen = nullptr, *d_moff = nullptr, *d_mlen = nullptr;
    if (id_bytes)  { GUOMI_CUDA_CHECK(cudaMalloc(&d_ids,  id_bytes));  GUOMI_CUDA_CHECK(cudaMemcpy(d_ids,  ids,  id_bytes,  cudaMemcpyHostToDevice)); }
    if (msg_bytes) { GUOMI_CUDA_CHECK(cudaMalloc(&d_msgs, msg_bytes)); GUOMI_CUDA_CHECK(cudaMemcpy(d_msgs, msgs, msg_bytes, cudaMemcpyHostToDevice)); }
    GUOMI_CUDA_CHECK(cudaMalloc(&d_ioff, n * sizeof(size_t)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_ilen, n * sizeof(size_t)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_moff, n * sizeof(size_t)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_mlen, n * sizeof(size_t)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_h,    n * 32));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_s,    n * 65));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_v,    n));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_ioff, id_offsets,  n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_ilen, id_lengths,  n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_moff, msg_offsets, n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_mlen, msg_lengths, n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_h, h32_list, n * 32, cudaMemcpyHostToDevice));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_s, s65_list, n * 65, cudaMemcpyHostToDevice));

    k_api_sm9_ibs_verify<<<(unsigned)((n + 63) / 64), 64>>>(
        d_mpk, d_g, d_ids, d_ioff, d_ilen, d_msgs, d_moff, d_mlen, d_h, d_s, d_v, n);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());
    GUOMI_CUDA_CHECK(cudaMemcpy(valid_out, d_v, n, cudaMemcpyDeviceToHost));

    cudaFree(d_mpk); cudaFree(d_g);
    if (d_ids) cudaFree(d_ids); if (d_msgs) cudaFree(d_msgs);
    cudaFree(d_ioff); cudaFree(d_ilen); cudaFree(d_moff); cudaFree(d_mlen);
    cudaFree(d_h); cudaFree(d_s); cudaFree(d_v);
    return true;
}

bool sm9_ibe_kem_encap_batch_cuda(const uint8_t ppube65[65],
                                  const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                                  size_t klen, uint8_t* c65_out, uint8_t* key_out, size_t n,
                                  const uint8_t* optional_r32) {
    if (n == 0) return true;
    if (!ppube65 || !id_offsets || !id_lengths || !c65_out || !key_out || klen == 0) return false;
    size_t id_bytes = span_end(id_offsets, id_lengths, n);
    if (id_bytes > 0 && !ids) return false;

    uint8_t *d_mpk = nullptr; Fp12* d_g = nullptr; int* d_ok = nullptr;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_mpk, 65));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_g, sizeof(Fp12)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_ok, sizeof(int)));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_mpk, ppube65, 65, cudaMemcpyHostToDevice));
    k_api_sm9_pair_ppube_p2<<<1, 1>>>(d_mpk, d_g, d_ok);
    int h_ok = 0;
    GUOMI_CUDA_CHECK(cudaMemcpy(&h_ok, d_ok, sizeof(int), cudaMemcpyDeviceToHost));
    cudaFree(d_ok);
    if (!h_ok) { cudaFree(d_mpk); cudaFree(d_g); return false; }

    std::vector<uint8_t> h_r(n * 32);
    if (optional_r32) {
        memcpy(h_r.data(), optional_r32, n * 32);
    } else {
        if (!sm9_urandom(h_r.data(), n * 32)) { cudaFree(d_mpk); cudaFree(d_g); return false; }
        for (size_t i = 0; i < n; ++i) { h_r[i * 32] &= 0x7Fu; h_r[i * 32 + 31] |= 0x01u; }
    }
    uint8_t *d_ids = nullptr, *d_r = nullptr, *d_c = nullptr, *d_k = nullptr, *d_ret = nullptr;
    size_t *d_off = nullptr, *d_len = nullptr;
    if (id_bytes) { GUOMI_CUDA_CHECK(cudaMalloc(&d_ids, id_bytes)); GUOMI_CUDA_CHECK(cudaMemcpy(d_ids, ids, id_bytes, cudaMemcpyHostToDevice)); }
    GUOMI_CUDA_CHECK(cudaMalloc(&d_off, n * sizeof(size_t)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_len, n * sizeof(size_t)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_r,   n * 32));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_c,   n * 65));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_k,   n * klen));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_ret, n));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_off, id_offsets, n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_len, id_lengths, n * sizeof(size_t), cudaMemcpyHostToDevice));

    std::vector<uint8_t> h_ret(n, 1u);
    bool success = false;
    for (int attempt = 0; attempt < 8; ++attempt) {
        GUOMI_CUDA_CHECK(cudaMemcpy(d_r, h_r.data(), n * 32, cudaMemcpyHostToDevice));
        k_api_sm9_ibe_kem_encap<<<(unsigned)((n + 63) / 64), 64>>>(
            d_mpk, d_g, d_ids, d_off, d_len, d_r, (int)klen, d_c, d_k, d_ret, n);
        GUOMI_CUDA_CHECK(cudaDeviceSynchronize());
        GUOMI_CUDA_CHECK(cudaMemcpy(h_ret.data(), d_ret, n, cudaMemcpyDeviceToHost));
        bool any_retry = false, hard_err = false;
        for (size_t i = 0; i < n; ++i) {
            if (h_ret[i] == 2u) { hard_err = true; break; }
            if (h_ret[i] != 0u) {
                any_retry = true;
                if (optional_r32) break;
                if (!sm9_urandom(h_r.data() + i * 32, 32)) { hard_err = true; break; }
                h_r[i * 32] &= 0x7Fu; h_r[i * 32 + 31] |= 0x01u;
            }
        }
        if (hard_err) break;
        if (!any_retry) { success = true; break; }
        if (optional_r32) break;
    }
    if (success) {
        GUOMI_CUDA_CHECK(cudaMemcpy(c65_out, d_c, n * 65,   cudaMemcpyDeviceToHost));
        GUOMI_CUDA_CHECK(cudaMemcpy(key_out, d_k, n * klen, cudaMemcpyDeviceToHost));
    }
    cudaFree(d_mpk); cudaFree(d_g); if (d_ids) cudaFree(d_ids);
    cudaFree(d_off); cudaFree(d_len); cudaFree(d_r); cudaFree(d_c); cudaFree(d_k); cudaFree(d_ret);
    return success;
}

bool sm9_ibe_kem_decap_batch_cuda(const uint8_t* deb129_list,
                                  const uint8_t* ids, const size_t* id_offsets, const size_t* id_lengths,
                                  const uint8_t* c65_list, size_t klen, uint8_t* key_out, size_t n) {
    if (n == 0) return true;
    if (!deb129_list || !id_offsets || !id_lengths || !c65_list || !key_out || klen == 0) return false;
    size_t id_bytes = span_end(id_offsets, id_lengths, n);
    if (id_bytes > 0 && !ids) return false;

    uint8_t *d_de = nullptr, *d_ids = nullptr, *d_c = nullptr, *d_k = nullptr, *d_ok = nullptr;
    size_t *d_off = nullptr, *d_len = nullptr;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_de, n * 129));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_de, deb129_list, n * 129, cudaMemcpyHostToDevice));
    if (id_bytes) { GUOMI_CUDA_CHECK(cudaMalloc(&d_ids, id_bytes)); GUOMI_CUDA_CHECK(cudaMemcpy(d_ids, ids, id_bytes, cudaMemcpyHostToDevice)); }
    GUOMI_CUDA_CHECK(cudaMalloc(&d_off, n * sizeof(size_t)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_len, n * sizeof(size_t)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_c,   n * 65));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_k,   n * klen));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_ok,  n));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_off, id_offsets, n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_len, id_lengths, n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_c,   c65_list,   n * 65,             cudaMemcpyHostToDevice));

    k_api_sm9_ibe_kem_decap<<<(unsigned)((n + 63) / 64), 64>>>(
        d_de, d_ids, d_off, d_len, d_c, (int)klen, d_k, d_ok, n);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint8_t> h_ok(n);
    GUOMI_CUDA_CHECK(cudaMemcpy(h_ok.data(), d_ok, n, cudaMemcpyDeviceToHost));
    bool all_ok = true;
    for (uint8_t v : h_ok) if (!v) all_ok = false;
    if (all_ok) GUOMI_CUDA_CHECK(cudaMemcpy(key_out, d_k, n * klen, cudaMemcpyDeviceToHost));
    cudaFree(d_de); if (d_ids) cudaFree(d_ids);
    cudaFree(d_off); cudaFree(d_len); cudaFree(d_c); cudaFree(d_k); cudaFree(d_ok);
    return all_ok;
}

bool sm9_ka_msg_exchange_batch_cuda(const uint8_t ppube65[65],
                                    const uint8_t* peer_ids, const size_t* peer_id_offsets, const size_t* peer_id_lengths,
                                    const uint8_t* r32_list, uint8_t* r_pt65_out, size_t n) {
    if (n == 0) return true;
    if (!ppube65 || !peer_id_offsets || !peer_id_lengths || !r32_list || !r_pt65_out) return false;
    size_t id_bytes = span_end(peer_id_offsets, peer_id_lengths, n);
    if (id_bytes > 0 && !peer_ids) return false;

    uint8_t *d_mpk = nullptr, *d_ids = nullptr, *d_r = nullptr, *d_out = nullptr, *d_ok = nullptr;
    size_t *d_off = nullptr, *d_len = nullptr;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_mpk, 65));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_mpk, ppube65, 65, cudaMemcpyHostToDevice));
    if (id_bytes) { GUOMI_CUDA_CHECK(cudaMalloc(&d_ids, id_bytes)); GUOMI_CUDA_CHECK(cudaMemcpy(d_ids, peer_ids, id_bytes, cudaMemcpyHostToDevice)); }
    GUOMI_CUDA_CHECK(cudaMalloc(&d_off, n * sizeof(size_t)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_len, n * sizeof(size_t)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_r,   n * 32));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_out, n * 65));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_ok,  n));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_off, peer_id_offsets, n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_len, peer_id_lengths, n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_r,   r32_list,        n * 32,             cudaMemcpyHostToDevice));

    k_api_sm9_ka_msg_exch<<<(unsigned)((n + 63) / 64), 64>>>(d_mpk, d_ids, d_off, d_len, d_r, d_out, d_ok, n);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint8_t> h_ok(n);
    GUOMI_CUDA_CHECK(cudaMemcpy(h_ok.data(), d_ok, n, cudaMemcpyDeviceToHost));
    bool all_ok = true;
    for (uint8_t v : h_ok) if (!v) all_ok = false;
    if (all_ok) GUOMI_CUDA_CHECK(cudaMemcpy(r_pt65_out, d_out, n * 65, cudaMemcpyDeviceToHost));
    cudaFree(d_mpk); if (d_ids) cudaFree(d_ids);
    cudaFree(d_off); cudaFree(d_len); cudaFree(d_r); cudaFree(d_out); cudaFree(d_ok);
    return all_ok;
}

bool sm9_ka_session_key_batch_cuda(bool is_initiator, const uint8_t ppube65[65],
                                   const uint8_t* self_de129_list, const uint8_t* self_r32_list,
                                   const uint8_t* self_R65_list, const uint8_t* peer_R65_list,
                                   const uint8_t* self_ids, const size_t* self_id_offsets, const size_t* self_id_lengths,
                                   const uint8_t* peer_ids, const size_t* peer_id_offsets, const size_t* peer_id_lengths,
                                   size_t klen, uint8_t* sk_out, size_t n) {
    if (n == 0) return true;
    if (!ppube65 || !self_de129_list || !self_r32_list || !self_R65_list || !peer_R65_list ||
        !self_id_offsets || !self_id_lengths || !peer_id_offsets || !peer_id_lengths || !sk_out || klen == 0)
        return false;
    size_t s_id_bytes = span_end(self_id_offsets, self_id_lengths, n);
    size_t p_id_bytes = span_end(peer_id_offsets, peer_id_lengths, n);
    if ((s_id_bytes > 0 && !self_ids) || (p_id_bytes > 0 && !peer_ids)) return false;

    uint8_t *d_mpk = nullptr; Fp12* d_g = nullptr; int* d_ok = nullptr;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_mpk, 65));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_g, sizeof(Fp12)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_ok, sizeof(int)));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_mpk, ppube65, 65, cudaMemcpyHostToDevice));
    k_api_sm9_pair_ppube_p2<<<1, 1>>>(d_mpk, d_g, d_ok);
    int h_ok = 0;
    GUOMI_CUDA_CHECK(cudaMemcpy(&h_ok, d_ok, sizeof(int), cudaMemcpyDeviceToHost));
    cudaFree(d_mpk); cudaFree(d_ok);
    if (!h_ok) { cudaFree(d_g); return false; }

    uint8_t *d_de = nullptr, *d_r = nullptr, *d_sR = nullptr, *d_pR = nullptr;
    uint8_t *d_sids = nullptr, *d_pids = nullptr, *d_sk = nullptr, *d_res = nullptr;
    size_t *d_soff = nullptr, *d_slen = nullptr, *d_poff = nullptr, *d_plen = nullptr;
    GUOMI_CUDA_CHECK(cudaMalloc(&d_de, n * 129));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_r,  n * 32));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_sR, n * 65));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_pR, n * 65));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_de, self_de129_list, n * 129, cudaMemcpyHostToDevice));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_r,  self_r32_list,   n * 32,  cudaMemcpyHostToDevice));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_sR, self_R65_list,   n * 65,  cudaMemcpyHostToDevice));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_pR, peer_R65_list,   n * 65,  cudaMemcpyHostToDevice));
    if (s_id_bytes) { GUOMI_CUDA_CHECK(cudaMalloc(&d_sids, s_id_bytes)); GUOMI_CUDA_CHECK(cudaMemcpy(d_sids, self_ids, s_id_bytes, cudaMemcpyHostToDevice)); }
    if (p_id_bytes) { GUOMI_CUDA_CHECK(cudaMalloc(&d_pids, p_id_bytes)); GUOMI_CUDA_CHECK(cudaMemcpy(d_pids, peer_ids, p_id_bytes, cudaMemcpyHostToDevice)); }
    GUOMI_CUDA_CHECK(cudaMalloc(&d_soff, n * sizeof(size_t)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_slen, n * sizeof(size_t)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_poff, n * sizeof(size_t)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_plen, n * sizeof(size_t)));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_sk,   n * klen));
    GUOMI_CUDA_CHECK(cudaMalloc(&d_res,  n));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_soff, self_id_offsets, n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_slen, self_id_lengths, n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_poff, peer_id_offsets, n * sizeof(size_t), cudaMemcpyHostToDevice));
    GUOMI_CUDA_CHECK(cudaMemcpy(d_plen, peer_id_lengths, n * sizeof(size_t), cudaMemcpyHostToDevice));

    k_api_sm9_ka_skey<<<(unsigned)((n + 63) / 64), 64>>>(
        is_initiator ? 1 : 0, d_g, d_de, d_r, d_sR, d_pR,
        d_sids, d_soff, d_slen, d_pids, d_poff, d_plen,
        (int)klen, d_sk, d_res, n);
    GUOMI_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint8_t> h_res(n);
    GUOMI_CUDA_CHECK(cudaMemcpy(h_res.data(), d_res, n, cudaMemcpyDeviceToHost));
    bool all_ok = true;
    for (uint8_t v : h_res) if (!v) all_ok = false;
    if (all_ok) GUOMI_CUDA_CHECK(cudaMemcpy(sk_out, d_sk, n * klen, cudaMemcpyDeviceToHost));

    cudaFree(d_g); cudaFree(d_de); cudaFree(d_r); cudaFree(d_sR); cudaFree(d_pR);
    if (d_sids) cudaFree(d_sids); if (d_pids) cudaFree(d_pids);
    cudaFree(d_soff); cudaFree(d_slen); cudaFree(d_poff); cudaFree(d_plen);
    cudaFree(d_sk); cudaFree(d_res);
    return all_ok;
}

} // namespace sm9
} // namespace guomi
