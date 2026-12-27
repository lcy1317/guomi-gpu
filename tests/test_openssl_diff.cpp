// Independent Cross-Library Differential Test Suite (OpenSMX vs. OpenSSL 3.x)
// Build with: cmake -B build -DGUOMI_BUILD_OPENSSL_DIFF=ON && cmake --build build --target test_openssl_diff
// Covers:
//   - SM3: 2,049 mixed/overlapping spans (0..1 MiB) + null/empty vs OpenSSL EVP_sm3
//   - SM4: 4 concurrent threads x 2 modes (CTR32/CTR128) x 18 sizes segmented in-place + ECB + final 128-bit wrap
//   - SM2: 65 random OpenSSL SM2 keys, bidirectional sign/verify, strict DER, mixed valid/invalid, 8191/8192 ID boundary
//   - SM9: H1 vs OpenSSL EVP_sm3 + BIGNUM across 3 HIDs and 8 batch sizes (incl. 15/16/17/31/32/33), plus IBS/KEM roundtrips

#include "guomi_gpu/guomi_all.h"
#include <openssl/evp.h>
#include <openssl/bn.h>
#include <openssl/core_names.h>
#include <openssl/err.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace guomi;
using B = unsigned char;
using V = std::vector<B>;
using Z = std::vector<size_t>;
using RNG = std::mt19937_64;

#define CHECK(x) do { if (!(x)) throw std::runtime_error(std::string(#x) + " line=" + std::to_string(__LINE__)); } while (0)

static V rand_bytes(RNG& r, size_t n) {
    V b(n);
    for (auto& x : b) x = static_cast<B>(r());
    return b;
}

static V evp_sm3_hash(const B* p, size_t n) {
    V h(32);
    unsigned int l = 0;
    CHECK(EVP_Digest(p, n, h.data(), &l, EVP_sm3(), nullptr) == 1 && l == 32u);
    return h;
}

static void run_sm3_diff(RNG& r) {
    Z lens{0, 1, 2, 3, 31, 32, 33, 54, 55, 56, 57, 63, 64, 65, 119, 120, 121, 127, 128, 129,
           255, 256, 511, 512, 513, 1023, 1024, 1025, 8191, 8192, 8193, 65537, 1048593};
    while (lens.size() < 2049) lens.push_back(r() % 4097);
    V m = rand_bytes(r, 1049000), out(lens.size() * 32);
    Z off;
    off.reserve(lens.size());
    for (auto len : lens) off.push_back(r() % (m.size() - len + 1));
    CHECK(sm3::hash_messages_batch_cuda(m.data(), off.data(), lens.data(), out.data(), lens.size()));
    for (size_t i = 0; i < lens.size(); ++i) {
        CHECK(std::memcmp(evp_sm3_hash(m.data() + off[i], lens[i]).data(), out.data() + 32 * i, 32) == 0);
    }
    size_t zero = 0;
    CHECK(sm3::hash_messages_batch_cuda(nullptr, &zero, &zero, out.data(), 1));
    CHECK(std::memcmp(evp_sm3_hash(nullptr, 0).data(), out.data(), 32) == 0);
    std::cout << "PASS SM3: 2049 mixed/overlapping spans + empty null vs OpenSSL\n";
}

static V evp_sm3_hmac(const B* key, size_t klen, const B* msg, size_t mlen) {
    EVP_MAC* mac = EVP_MAC_fetch(nullptr, "HMAC", nullptr);
    CHECK(mac != nullptr);
    EVP_MAC_CTX* ctx = EVP_MAC_CTX_new(mac);
    CHECK(ctx != nullptr);
    char digest_name[] = "SM3";
    OSSL_PARAM params[2] = {
        OSSL_PARAM_construct_utf8_string(OSSL_MAC_PARAM_DIGEST, digest_name, 0),
        OSSL_PARAM_construct_end()
    };
    const B empty_k = 0;
    CHECK(EVP_MAC_init(ctx, klen ? key : &empty_k, klen, params) == 1);
    if (mlen > 0) CHECK(EVP_MAC_update(ctx, msg, mlen) == 1);
    V out(32);
    size_t outl = 0;
    CHECK(EVP_MAC_final(ctx, out.data(), &outl, out.size()) == 1 && outl == 32u);
    EVP_MAC_CTX_free(ctx);
    EVP_MAC_free(mac);
    return out;
}

static void run_sm3_hmac_diff(RNG& r) {
    Z lens{0, 1, 2, 15, 31, 32, 33, 55, 56, 57, 63, 64, 65, 119, 120, 127, 128, 129,
           255, 256, 511, 512, 1023, 1024, 1025, 4096, 8193, 65537, 1048593};
    while (lens.size() < 513) lens.push_back(r() % 4097);
    V m = rand_bytes(r, 1049000);
    Z off;
    off.reserve(lens.size());
    for (auto len : lens) off.push_back(r() % (m.size() - len + 1));

    GpuWorkspace ws;
    V gpu_out(lens.size() * 32);
    // Shared-key batch across 5 key lengths (0, 16, 32, 64, 131 > 64B hashed key)
    for (size_t klen : Z{0, 16, 32, 64, 131}) {
        V key = rand_bytes(r, klen);
        const B* kp = klen ? key.data() : nullptr;
        CHECK(sm3::hmac_messages_batch(ws, kp, klen, m.data(), off.data(), lens.data(), gpu_out.data(), lens.size()) == Status::Ok);
        for (size_t i = 0; i < lens.size(); ++i) {
            V ref = evp_sm3_hmac(kp, klen, m.data() + off[i], lens[i]);
            CHECK(std::memcmp(ref.data(), gpu_out.data() + 32 * i, 32) == 0);
        }
    }

    // Multi-key batch: 513 independent random keys (0..200B) x 513 mixed messages
    V kpool = rand_bytes(r, 120000);
    Z koff(lens.size()), klen(lens.size());
    const Z kedge{0, 1, 15, 16, 32, 63, 64, 65, 127, 128, 131, 200};
    for (size_t i = 0; i < lens.size(); ++i) {
        klen[i] = (i < kedge.size()) ? kedge[i] : (r() % 160);
        koff[i] = r() % (kpool.size() - klen[i] + 1);
    }
    CHECK(sm3::hmac_multi_key_batch(ws, kpool.data(), koff.data(), klen.data(),
                                    m.data(), off.data(), lens.data(), gpu_out.data(), lens.size()) == Status::Ok);
    for (size_t i = 0; i < lens.size(); ++i) {
        V ref = evp_sm3_hmac(kpool.data() + koff[i], klen[i], m.data() + off[i], lens[i]);
        CHECK(std::memcmp(ref.data(), gpu_out.data() + 32 * i, 32) == 0);
    }
    std::cout << "PASS SM3-HMAC: 5 key lengths x 513 shared-key + 513 multi-key vs OpenSSL EVP_MAC(HMAC, SM3)\n";
}

static V evp_sm4_ecb(const V& in, const V& key) {
    EVP_CIPHER_CTX* c = EVP_CIPHER_CTX_new();
    CHECK(c != nullptr);
    V out(in.size() + 16);
    int a = 0, b = 0;
    CHECK(EVP_EncryptInit_ex(c, EVP_sm4_ecb(), nullptr, key.data(), nullptr) == 1);
    CHECK(EVP_CIPHER_CTX_set_padding(c, 0) == 1);
    CHECK(EVP_EncryptUpdate(c, out.data(), &a, in.data(), static_cast<int>(in.size())) == 1);
    CHECK(EVP_EncryptFinal_ex(c, out.data() + a, &b) == 1 && static_cast<size_t>(a + b) == in.size());
    EVP_CIPHER_CTX_free(c);
    out.resize(in.size());
    return out;
}

static void run_sm4_stream_worker(uint64_t seed) {
    RNG r(seed);
    for (auto mode : {sm4::CtrMode::CTR32, sm4::CtrMode::CTR128}) {
        for (size_t n : Z{1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 511, 512, 513, 8191, 8192, 8193, 65537, 1048579}) {
            V key = rand_bytes(r, 16), iv = rand_bytes(r, 16), m = rand_bytes(r, n), out = m;
            std::fill(iv.begin() + 5, iv.end(), 255);
            iv[15] = 253;
            V ctr = iv, stack((n + 15) / 16 * 16);
            for (size_t k = 0; k < n; k += 16) {
                std::memcpy(stack.data() + k, ctr.data(), 16);
                for (int j = 15; j >= (mode == sm4::CtrMode::CTR32 ? 12 : 0); --j) {
                    if (++ctr[j]) break;
                }
            }
            V ref = evp_sm4_ecb(stack, key);
            sm4::Sm4CtrState st{};
            sm4::sm4_ctr_init(st, key.data(), iv.data(), mode);
            for (size_t k = 0; k < n;) {
                size_t take = std::min(n - k, k == 0 ? size_t(7) : static_cast<size_t>(r() % 16384 + 1));
                CHECK(sm4::sm4_ctr_crypt_cuda(st, out.data() + k, out.data() + k, take));
                k += take;
            }
            CHECK(st.blocks_processed == (n + 15) / 16 && std::memcmp(st.ctr, ctr.data(), 16) == 0);
            for (size_t i = 0; i < n; ++i) CHECK(out[i] == (m[i] ^ ref[i]));
            V b = stack;
            CHECK(sm4::sm4_ecb_crypt_cuda(key.data(), b.data(), b.data(), b.size()) && b == ref);
            CHECK(sm4::sm4_ecb_crypt_cuda(key.data(), b.data(), b.data(), b.size(), true) && b == stack);
        }
    }
}

static void run_sm4_diff(RNG& r) {
    std::array<std::thread, 4> w;
    std::array<std::exception_ptr, 4> errors{};
    for (int i = 0; i < 4; ++i) {
        w[i] = std::thread([&, i, seed = r()]() {
            try { run_sm4_stream_worker(seed); } catch (...) { errors[i] = std::current_exception(); }
        });
    }
    for (auto& t : w) t.join();
    for (auto& e : errors) if (e) std::rethrow_exception(e);

    V key = rand_bytes(r, 16), iv(16, 255), in(17, 1), out(17, 2);
    sm4::Sm4CtrState s{};
    sm4::sm4_ctr_init(s, key.data(), iv.data(), sm4::CtrMode::CTR128);
    CHECK(!sm4::sm4_ctr_crypt_cuda(s, in.data(), out.data(), 17) && out == V(17, 2) && s.blocks_processed == 0);
    CHECK(sm4::sm4_ctr_crypt_cuda(s, in.data(), out.data(), 1));
    CHECK(sm4::sm4_ctr_crypt_cuda(s, in.data(), out.data(), 15));
    CHECK(!sm4::sm4_ctr_crypt_cuda(s, in.data(), out.data(), 1));
    std::cout << "PASS SM4: 4 concurrent streams x 2 modes x 18 sizes segmented CTR/ECB vs OpenSSL + wrap\n";
}

// Independent SP 800-38D SM4-GCM oracle: uses native OpenSSL EVP_CIPHER_fetch("SM4-GCM") if available,
// else combines OpenSSL EVP_sm4_ecb() with an independent bit-by-bit GF(2^128) GHASH.
static void ref_gf128_mul(uint64_t& xhi, uint64_t& xlo, uint64_t hhi, uint64_t hlo) {
    uint64_t zhi = 0, zlo = 0, vhi = hhi, vlo = hlo;
    for (int i = 0; i < 128; ++i) {
        uint64_t bit = (i < 64) ? ((xhi >> (63 - i)) & 1ULL) : ((xlo >> (127 - i)) & 1ULL);
        if (bit) { zhi ^= vhi; zlo ^= vlo; }
        uint64_t lsb = vlo & 1ULL;
        vlo = (vlo >> 1) | (vhi << 63);
        vhi = (vhi >> 1) ^ (lsb ? 0xE100000000000000ULL : 0ULL);
    }
    xhi = zhi; xlo = zlo;
}

static void ref_ghash(const B* data, size_t len, uint64_t& yhi, uint64_t& ylo, uint64_t hhi, uint64_t hlo) {
    for (size_t pos = 0; pos < len; pos += 16) {
        B blk[16] = {0};
        std::memcpy(blk, data + pos, std::min<size_t>(16, len - pos));
        uint64_t bhi = 0, blo = 0;
        for (int i = 0; i < 8; ++i) bhi = (bhi << 8) | blk[i];
        for (int i = 8; i < 16; ++i) blo = (blo << 8) | blk[i];
        yhi ^= bhi; ylo ^= blo;
        ref_gf128_mul(yhi, ylo, hhi, hlo);
    }
}

static void ref_sm4_gcm_encrypt(const V& key, const V& iv, const V& aad, const V& pt, V& ct_out, V& tag_out, size_t tag_len) {
    EVP_CIPHER* gcm = EVP_CIPHER_fetch(nullptr, "SM4-GCM", nullptr);
    if (!gcm) ERR_clear_error();
    if (gcm) {
        EVP_CIPHER_CTX* c = EVP_CIPHER_CTX_new();
        CHECK(c != nullptr);
        ct_out.resize(pt.size());
        tag_out.resize(tag_len);
        int outl = 0, finl = 0;
        CHECK(EVP_EncryptInit_ex2(c, gcm, nullptr, nullptr, nullptr) == 1);
        CHECK(EVP_CIPHER_CTX_ctrl(c, EVP_CTRL_AEAD_SET_IVLEN, static_cast<int>(iv.size()), nullptr) == 1);
        CHECK(EVP_EncryptInit_ex2(c, nullptr, key.data(), iv.data(), nullptr) == 1);
        if (!aad.empty()) CHECK(EVP_EncryptUpdate(c, nullptr, &outl, aad.data(), static_cast<int>(aad.size())) == 1);
        if (!pt.empty())  CHECK(EVP_EncryptUpdate(c, ct_out.data(), &outl, pt.data(), static_cast<int>(pt.size())) == 1);
        CHECK(EVP_EncryptFinal_ex(c, ct_out.data() + outl, &finl) == 1);
        CHECK(EVP_CIPHER_CTX_ctrl(c, EVP_CTRL_AEAD_GET_TAG, static_cast<int>(tag_len), tag_out.data()) == 1);
        EVP_CIPHER_CTX_free(c);
        EVP_CIPHER_free(gcm);
        return;
    }
    V h_blk = evp_sm4_ecb(V(16, 0), key);
    uint64_t hhi = 0, hlo = 0;
    for (int i = 0; i < 8; ++i) hhi = (hhi << 8) | h_blk[i];
    for (int i = 8; i < 16; ++i) hlo = (hlo << 8) | h_blk[i];
    V j0(16, 0);
    if (iv.size() == 12) {
        std::memcpy(j0.data(), iv.data(), 12);
        j0[15] = 1;
    } else {
        uint64_t yhi = 0, ylo = 0;
        ref_ghash(iv.data(), iv.size(), yhi, ylo, hhi, hlo);
        B lb[16] = {0};
        uint64_t bits = static_cast<uint64_t>(iv.size()) * 8ULL;
        for (int i = 0; i < 8; ++i) lb[8 + i] = static_cast<B>(bits >> (56 - 8 * i));
        ref_ghash(lb, 16, yhi, ylo, hhi, hlo);
        for (int i = 7; i >= 0; --i) { j0[i] = static_cast<B>(yhi & 0xFF); yhi >>= 8; }
        for (int i = 15; i >= 8; --i) { j0[i] = static_cast<B>(ylo & 0xFF); ylo >>= 8; }
    }
    V ej0 = evp_sm4_ecb(j0, key);
    size_t nblk = (pt.size() + 15) / 16;
    ct_out.resize(pt.size());
    if (nblk > 0) {
        V ctrs(nblk * 16);
        V cb = j0;
        for (size_t b = 0; b < nblk; ++b) {
            uint32_t c = (uint32_t(cb[12])<<24)|(uint32_t(cb[13])<<16)|(uint32_t(cb[14])<<8)|cb[15];
            ++c;
            cb[12]=B(c>>24); cb[13]=B(c>>16); cb[14]=B(c>>8); cb[15]=B(c);
            std::memcpy(ctrs.data() + b * 16, cb.data(), 16);
        }
        V ks = evp_sm4_ecb(ctrs, key);
        for (size_t i = 0; i < pt.size(); ++i) ct_out[i] = pt[i] ^ ks[i];
    }
    uint64_t yhi = 0, ylo = 0;
    if (!aad.empty()) ref_ghash(aad.data(), aad.size(), yhi, ylo, hhi, hlo);
    if (!ct_out.empty()) ref_ghash(ct_out.data(), ct_out.size(), yhi, ylo, hhi, hlo);
    B lb[16] = {0};
    uint64_t abits = static_cast<uint64_t>(aad.size()) * 8ULL;
    uint64_t cbits = static_cast<uint64_t>(ct_out.size()) * 8ULL;
    for (int i = 0; i < 8; ++i) {
        lb[i]     = static_cast<B>(abits >> (56 - 8 * i));
        lb[8 + i] = static_cast<B>(cbits >> (56 - 8 * i));
    }
    ref_ghash(lb, 16, yhi, ylo, hhi, hlo);
    B s[16];
    for (int i = 7; i >= 0; --i) { s[i] = static_cast<B>(yhi & 0xFF); yhi >>= 8; }
    for (int i = 15; i >= 8; --i) { s[i] = static_cast<B>(ylo & 0xFF); ylo >>= 8; }
    tag_out.resize(tag_len);
    for (size_t i = 0; i < tag_len; ++i) tag_out[i] = s[i] ^ ej0[i];
}

static void check_dense_gcm_batch(RNG& r, size_t NB, size_t plen, size_t tlen, bool use_aad) {
    GpuWorkspace ws;
    V bkeys = rand_bytes(r, NB * 16), bivs = rand_bytes(r, NB * 12);
    V baads, bpts = rand_bytes(r, NB * plen);
    Z aoff(NB), alen(NB), moff(NB), mlen(NB);
    for (size_t i = 0; i < NB; ++i) {
        alen[i] = !use_aad ? 0 : ((i % 4u == 0u) ? 16u : r() % 97u);
        aoff[i] = baads.size();
        V a = rand_bytes(r, alen[i]);
        baads.insert(baads.end(), a.begin(), a.end());
        mlen[i] = plen;
        moff[i] = i * plen;
    }
    V bcts(bpts.size(), 0), bdec(bpts.size(), 0xCC), btags(NB * tlen, 0), bvalid(NB, 0xFF);
    CHECK(sm4::gcm_encrypt_batch(ws, bkeys.data(), bivs.data(), baads.data(), aoff.data(), alen.data(),
                                 bpts.data(), bcts.data(), moff.data(), mlen.data(), btags.data(), tlen, NB) == Status::Ok);
    for (size_t i = 0; i < NB; ++i) {
        V ki(bkeys.begin() + i * 16, bkeys.begin() + (i + 1) * 16);
        V vi(bivs.begin() + i * 12, bivs.begin() + (i + 1) * 12);
        V ai(baads.begin() + aoff[i], baads.begin() + aoff[i] + alen[i]);
        V pi(bpts.begin() + moff[i], bpts.begin() + moff[i] + mlen[i]);
        V rc, rt;
        ref_sm4_gcm_encrypt(ki, vi, ai, pi, rc, rt, tlen);
        CHECK(std::memcmp(rc.data(), bcts.data() + moff[i], mlen[i]) == 0);
        CHECK(std::memcmp(rt.data(), btags.data() + i * tlen, tlen) == 0);
    }
    // In-place operations must match the disjoint-buffer output, including tags.
    V inplace = bpts, tags2(btags.size(), 0u);
    CHECK(sm4::gcm_encrypt_batch(ws, bkeys.data(), bivs.data(), baads.data(), aoff.data(), alen.data(),
                                 inplace.data(), inplace.data(), moff.data(), mlen.data(), tags2.data(), tlen, NB) == Status::Ok);
    CHECK(inplace == bcts && tags2 == btags);
    for (size_t i = 0; i < NB; i += 5) btags[i * tlen + (i % tlen)] ^= 0x80u;
    CHECK(sm4::gcm_decrypt_batch(ws, bkeys.data(), bivs.data(), baads.data(), aoff.data(), alen.data(),
                                 bcts.data(), bdec.data(), moff.data(), mlen.data(), btags.data(), tlen, bvalid.data(), NB) == Status::Ok);
    V valid2(NB, 0xff);
    CHECK(sm4::gcm_decrypt_batch(ws, bkeys.data(), bivs.data(), baads.data(), aoff.data(), alen.data(),
                                 inplace.data(), inplace.data(), moff.data(), mlen.data(), btags.data(), tlen, valid2.data(), NB) == Status::Ok);
    CHECK(inplace == bdec && bvalid == valid2);
    for (size_t i = 0; i < NB; ++i) {
        if (i % 5 == 0) {
            CHECK(bvalid[i] == 0u);
            for (size_t j = 0; j < mlen[i]; ++j) CHECK(bdec[moff[i] + j] == 0u);
        } else {
            CHECK(bvalid[i] == 1u);
            if (mlen[i] > 0) CHECK(std::memcmp(bdec.data() + moff[i], bpts.data() + moff[i], mlen[i]) == 0);
        }
    }

    std::cout << "PASS SM4-GCM dense batch vs OpenSSL, in-place fallback and tamper n="
              << NB << " bytes=" << plen << " tag=" << tlen << " AAD=" << use_aad << '\n';
}

static void run_sm4_gcm_diff(RNG& r) {
    GpuWorkspace ws;
    // 1. Single-stream SM4-GCM across 20 payload sizes (0..1 MiB), 5 IV lengths, 5 AAD lengths (incl. 32 KiB GPU AAD), 7 tag sizes
    const Z plens{0, 1, 15, 16, 17, 63, 64, 255, 256, 257, 511, 512, 513, 4095, 4096, 4097, 8192, 8209, 65537, 1048593};
    const Z ivlens{12, 1, 8, 16, 24};
    const Z aadlens{0, 1, 20, 1024, 32785};
    const Z tlens{16, 15, 14, 13, 12, 8, 4};

    V key = rand_bytes(r, 16);
    for (size_t idx = 0; idx < plens.size(); ++idx) {
        if (idx % 5 == 0) key = rand_bytes(r, 16); // test both key cache hits AND key cache misses!
        size_t plen = plens[idx];
        size_t ivlen = ivlens[idx % ivlens.size()];
        size_t alen = aadlens[idx % aadlens.size()];
        size_t tlen = tlens[idx % tlens.size()];
        V iv = rand_bytes(r, ivlen), aad = rand_bytes(r, alen), pt = rand_bytes(r, plen);
        V ref_ct, ref_tag;
        ref_sm4_gcm_encrypt(key, iv, aad, pt, ref_ct, ref_tag, tlen);

        V gpu_ct(plen), gpu_dec(plen), gpu_tag(tlen);
        const B* ap = alen ? aad.data() : nullptr;
        const B* pp = plen ? pt.data() : nullptr;
        B* cp = plen ? gpu_ct.data() : nullptr;
        B* dp = plen ? gpu_dec.data() : nullptr;
        CHECK(sm4::gcm_encrypt(ws, key.data(), iv.data(), ivlen, ap, alen, pp, cp, plen, gpu_tag.data(), tlen) == Status::Ok);
        CHECK(gpu_ct == ref_ct && gpu_tag == ref_tag);

        // In-place decrypt test
        gpu_dec = gpu_ct;
        CHECK(sm4::gcm_decrypt(ws, key.data(), iv.data(), ivlen, ap, alen, dp, dp, plen, gpu_tag.data(), tlen) == Status::Ok);
        CHECK(gpu_dec == pt);

        // Tamper tag -> must return VerifyFailed AND leave in-place buffer completely untouched!
        V bad_tag = gpu_tag; bad_tag[idx % tlen] ^= 0x01u;
        V snap = gpu_ct;
        gpu_dec = snap;
        CHECK(sm4::gcm_decrypt(ws, key.data(), iv.data(), ivlen, ap, alen, dp, dp, plen, bad_tag.data(), tlen) == Status::VerifyFailed);
        CHECK(gpu_dec == snap);
    }

    // 2. Batched multi-message SM4-GCM (1,024 independent random packets with per-packet keys & 12B IVs + RUP-safe tamper check)
    const size_t NB = 1024;
    V bkeys = rand_bytes(r, NB * 16), bivs = rand_bytes(r, NB * 12);
    V baads, bpts;
    Z aoff(NB), alen(NB), moff(NB), mlen(NB);
    for (size_t i = 0; i < NB; ++i) {
        alen[i] = (i % 7 == 0) ? 0 : (1 + (r() % 257));
        aoff[i] = baads.size();
        V a = rand_bytes(r, alen[i]);
        baads.insert(baads.end(), a.begin(), a.end());
        mlen[i] = (i % 9 == 0) ? 0 : (1 + (r() % 2049));
        moff[i] = bpts.size();
        V p = rand_bytes(r, mlen[i]);
        bpts.insert(bpts.end(), p.begin(), p.end());
    }
    V bcts(bpts.size(), 0), bdec(bpts.size(), 0xCC), btags(NB * 16, 0), bvalid(NB, 0xFF);
    CHECK(sm4::gcm_encrypt_batch(ws, bkeys.data(), bivs.data(), baads.data(), aoff.data(), alen.data(),
                                 bpts.data(), bcts.data(), moff.data(), mlen.data(), btags.data(), 16, NB) == Status::Ok);
    for (size_t i = 0; i < NB; ++i) {
        V ki(bkeys.begin() + i * 16, bkeys.begin() + (i + 1) * 16);
        V vi(bivs.begin() + i * 12, bivs.begin() + (i + 1) * 12);
        V ai(baads.begin() + aoff[i], baads.begin() + aoff[i] + alen[i]);
        V pi(bpts.begin() + moff[i], bpts.begin() + moff[i] + mlen[i]);
        V rc, rt;
        ref_sm4_gcm_encrypt(ki, vi, ai, pi, rc, rt, 16);
        CHECK(std::memcmp(rc.data(), bcts.data() + moff[i], mlen[i]) == 0);
        CHECK(std::memcmp(rt.data(), btags.data() + i * 16, 16) == 0);
    }
    for (size_t i = 0; i < NB; i += 5) btags[i * 16 + (i & 15)] ^= 0x80u;
    CHECK(sm4::gcm_decrypt_batch(ws, bkeys.data(), bivs.data(), baads.data(), aoff.data(), alen.data(),
                                 bcts.data(), bdec.data(), moff.data(), mlen.data(), btags.data(), 16, bvalid.data(), NB) == Status::Ok);
    for (size_t i = 0; i < NB; ++i) {
        if (i % 5 == 0) {
            CHECK(bvalid[i] == 0u);
            for (size_t j = 0; j < mlen[i]; ++j) CHECK(bdec[moff[i] + j] == 0u);
        } else {
            CHECK(bvalid[i] == 1u);
            if (mlen[i] > 0) CHECK(std::memcmp(bdec.data() + moff[i], bpts.data() + moff[i], mlen[i]) == 0);
        }
    }
    std::cout << "PASS SM4-GCM: 20 single-stream sizes (0..1MiB, 5 IVs, 32KiB AAD, 7 tags) + 1024-pkt batch vs OpenSSL oracle\n";

    // Odd batches spanning the two-stream threshold with full and partial blocks.
    check_dense_gcm_batch(r, 8193, 1024, 16, true);
    check_dense_gcm_batch(r, 4101, 2049, 12, false);
}

static void run_sm2_diff(RNG& r) {
    constexpr size_t N = 65;
    V sk(N * 32), pk(N * 64), sig(N * 64), sig2(N * 64), ok(N);
    V msg = rand_bytes(r, 20000), ids = rand_bytes(r, 10000);
    Z mo(N), ml(N), io(N), il(N);
    std::array<EVP_PKEY*, N> keys{};
    const Z sizes{0, 1, 23, 24, 25, 31, 32, 33, 55, 56, 63, 64, 65, 119, 120, 128, 129, 1024, 8193};
    for (size_t i = 0; i < N; ++i) {
        mo[i] = r() % 500;
        ml[i] = sizes[i % sizes.size()];
        io[i] = r() % 200;
        il[i] = i ? (1 + (r() % 256)) : 8190;
        auto* c = EVP_PKEY_CTX_new_from_name(nullptr, "SM2", nullptr);
        CHECK(c && EVP_PKEY_keygen_init(c) > 0 && EVP_PKEY_generate(c, &keys[i]) > 0);
        EVP_PKEY_CTX_free(c);
        BIGNUM* d = nullptr;
        CHECK(EVP_PKEY_get_bn_param(keys[i], OSSL_PKEY_PARAM_PRIV_KEY, &d));
        CHECK(BN_bn2binpad(d, sk.data() + 32 * i, 32) == 32);
        BN_clear_free(d);
    }
    CHECK(sm2::pubkey_from_privkey_cuda(sk.data(), pk.data(), N));
    CHECK(sm2::sign_messages_batch_cuda(sk.data(), pk.data(), ids.data(), io.data(), il.data(),
                                        msg.data(), mo.data(), ml.data(), sig.data(), N));
    for (size_t i = 0; i < N; ++i) {
        B der[80], xy[64];
        size_t l = sizeof(der);
        BIGNUM* x = nullptr;
        BIGNUM* y = nullptr;
        CHECK(EVP_PKEY_get_bn_param(keys[i], OSSL_PKEY_PARAM_EC_PUB_X, &x));
        CHECK(EVP_PKEY_get_bn_param(keys[i], OSSL_PKEY_PARAM_EC_PUB_Y, &y));
        CHECK(BN_bn2binpad(x, xy, 32) == 32 && BN_bn2binpad(y, xy + 32, 32) == 32);
        BN_free(x);
        BN_free(y);
        CHECK(std::memcmp(xy, pk.data() + 64 * i, 64) == 0);
        CHECK(sm2::sig_raw_to_der_cpu(sig.data() + 64 * i, der, &l));
        auto* ctx = EVP_MD_CTX_new();
        EVP_PKEY_CTX* pc = nullptr;
        CHECK(ctx && EVP_DigestVerifyInit(ctx, &pc, EVP_sm3(), nullptr, keys[i]) > 0);
        CHECK(EVP_PKEY_CTX_set1_id(pc, ids.data() + io[i], static_cast<int>(il[i])) > 0);
        CHECK(EVP_DigestVerify(ctx, der, l, msg.data() + mo[i], ml[i]) == 1);
        EVP_MD_CTX_free(ctx);

        ctx = EVP_MD_CTX_new();
        pc = nullptr;
        l = sizeof(der);
        CHECK(ctx && EVP_DigestSignInit(ctx, &pc, EVP_sm3(), nullptr, keys[i]) > 0);
        CHECK(EVP_PKEY_CTX_set1_id(pc, ids.data() + io[i], static_cast<int>(il[i])) > 0);
        CHECK(EVP_DigestSign(ctx, der, &l, msg.data() + mo[i], ml[i]) > 0);
        CHECK(sm2::sig_der_to_raw_cpu(der, l, sig2.data() + 64 * i));
        EVP_MD_CTX_free(ctx);
        EVP_PKEY_free(keys[i]);
    }
    auto verify = [&]() {
        return sm2::verify_messages_batch_cuda(pk.data(), ids.data(), io.data(), il.data(),
                                               msg.data(), mo.data(), ml.data(), sig2.data(), ok.data(), N);
    };
    CHECK(verify() && ok == V(N, 1));
    for (size_t i = 0; i < N; i += 3) sig2[64 * i + 17] ^= 1u;
    CHECK(verify());
    for (size_t i = 0; i < N; ++i) CHECK(ok[i] == (i % 3 != 0 ? 1u : 0u));
    il[0] = 8192;
    CHECK(!verify());
    il[0] = 8191;
    CHECK(sm2::sign_messages_batch_cuda(sk.data(), pk.data(), ids.data(), io.data(), il.data(),
                                        msg.data(), mo.data(), ml.data(), sig2.data(), N));
    CHECK(verify() && ok == V(N, 1));
    std::cout << "PASS SM2: 65 random OpenSSL keys, bidirectional sign/verify, DER, mixed valid/invalid, 8191/8192 ID\n";
}

static void run_sm9_diff(RNG& r) {
    using namespace sm9;
    BIGNUM* order = nullptr;
    BN_CTX* ctx = BN_CTX_new();
    CHECK(ctx != nullptr);
    CHECK(BN_hex2bn(&order, "B640000002A3A6F1D603AB4FF58EC74449F2934B18EA8BEEE56EE19CD69ECF25") == 64);
    CHECK(BN_sub_word(order, 1) == 1);
    V id = rand_bytes(r, 9000), msg = rand_bytes(r, 9000), ks = rand_bytes(r, 32), pub(129), ep(65);
    ks[0] &= 0x7fu;
    CHECK(sm9_ibs_master_pubkey_cuda(ks.data(), pub.data()));
    CHECK(sm9_ibe_master_pubkey_cuda(ks.data(), ep.data()));
    size_t count = 0;
    for (size_t n : Z{1, 15, 16, 17, 31, 32, 33, 65}) {
        V h(n * 32), d(n * 65), sig(n * 65), ok(n), de(n * 129), c(n * 65);
        Z off(n), lens(n);
        const Z select{0, 1, 2, 31, 32, 33, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 63, 64, 65,
                       119, 120, 127, 128, 129, 255, 256, 511, 512, 1025, 2049, 8193};
        for (size_t i = 0; i < n; ++i) {
            off[i] = r() % 500;
            lens[i] = (i < select.size()) ? select[i] : (r() % 2000);
        }
        for (B hid : {HID_SIGN, HID_EXCH, HID_ENC}) {
            CHECK(sm9_h1_batch_cuda(id.data(), off.data(), lens.data(), hid, h.data(), n));
            for (size_t i = 0; i < n; ++i) {
                V m{1};
                m.insert(m.end(), id.begin() + off[i], id.begin() + off[i] + lens[i]);
                m.insert(m.end(), {hid, 0, 0, 0, 1});
                V a = evp_sm3_hash(m.data(), m.size());
                m.back() = 2;
                V b = evp_sm3_hash(m.data(), m.size());
                a.insert(a.end(), b.begin(), b.begin() + 8);
                BIGNUM* v = BN_bin2bn(a.data(), 40, nullptr);
                B ref[32];
                CHECK(v && BN_mod(v, v, order, ctx) == 1 && BN_add_word(v, 1) == 1);
                CHECK(BN_bn2binpad(v, ref, 32) == 32);
                BN_free(v);
                CHECK(std::memcmp(ref, h.data() + 32 * i, 32) == 0);
            }
        }
        CHECK(sm9_ibs_keygen_batch_cuda(ks.data(), id.data(), off.data(), lens.data(), d.data(), n));
        CHECK(sm9_ibs_sign_batch_cuda(pub.data(), d.data(), msg.data(), off.data(), lens.data(), h.data(), sig.data(), n));
        auto verify = [&]() {
            return sm9_ibs_verify_batch_cuda(pub.data(), id.data(), off.data(), lens.data(),
                                             msg.data(), off.data(), lens.data(), h.data(), sig.data(), ok.data(), n);
        };
        CHECK(verify() && ok == V(n, 1));
        sig[(n / 2) * 65] = 0;
        CHECK(verify());
        for (size_t i = 0; i < n; ++i) CHECK(ok[i] == (i != n / 2 ? 1u : 0u));
        CHECK(sm9_ibe_keygen_batch_cuda(ks.data(), id.data(), off.data(), lens.data(), de.data(), n));
        for (size_t len : Z{1, 16, 31, 32, 33, 48, 64, 65, 97}) {
            V k1(n * len), k2(n * len);
            CHECK(sm9_ibe_kem_encap_batch_cuda(ep.data(), id.data(), off.data(), lens.data(), len, c.data(), k1.data(), n));
            CHECK(sm9_ibe_kem_decap_batch_cuda(de.data(), id.data(), off.data(), lens.data(), c.data(), len, k2.data(), n) && k1 == k2);
        }
        count += n;
    }
    BN_CTX_free(ctx);
    BN_free(order);
    std::cout << "PASS SM9: " << (count * 3) << " H1 vs EVP_sm3+BIGNUM; " << count
              << " IBS roundtrips; " << (count * 9) << " KEM roundtrips\n";
}

int main(int argc, char** argv) {
    uint64_t seed = 2026121700ULL + (argc > 1 ? std::stoull(argv[1]) : 1ULL);
    std::cout << std::unitbuf << "OpenSSL differential seed=" << seed << " | " << OpenSSL_version(OPENSSL_VERSION) << '\n';
    int bad = 0;
    for (auto fn : {run_sm3_diff, run_sm3_hmac_diff, run_sm4_diff, run_sm4_gcm_diff, run_sm2_diff, run_sm9_diff}) {
        RNG r(seed++);
        try {
            fn(r);
        } catch (const std::exception& e) {
            ++bad;
            std::cerr << "FAIL " << e.what() << '\n';
            ERR_print_errors_fp(stderr);
        }
    }
    std::cout << "failed groups=" << bad << '\n';
    return bad != 0 ? 1 : 0;
}
