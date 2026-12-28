#include "core/backend_features.h"
#include "guomi_gpu/sm2.h"
#include "guomi_gpu/sm3.h"
#include <cstring>
#include <vector>

namespace guomi {
namespace sm2 {

bool compute_za_cpu_checked(const uint8_t pubkey64[64], const uint8_t* id, size_t id_len, uint8_t za32_out[32]) {
    if (!pubkey64 || !za32_out) return false;
    if (id_len > 8191u || (id_len > 0 && !id)) return false;
    static const uint8_t SM2_A[32] = {
        0xFF,0xFF,0xFF,0xFE,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
        0xFF,0xFF,0xFF,0xFF,0x00,0x00,0x00,0x00,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFC
    };
    static const uint8_t SM2_B[32] = {
        0x28,0xE9,0xFA,0x9E,0x9D,0x9F,0x5E,0x34,0x4D,0x5A,0x9E,0x4B,0xCF,0x65,0x09,0xA7,
        0xF3,0x97,0x89,0xF5,0x15,0xAB,0x8F,0x92,0xDD,0xBC,0xBD,0x41,0x4D,0x94,0x0E,0x93
    };
    static const uint8_t SM2_GX[32] = {
        0x32,0xC4,0xAE,0x2C,0x1F,0x19,0x81,0x19,0x5F,0x99,0x04,0x46,0x6A,0x39,0xC9,0x94,
        0x8F,0xE3,0x0B,0xBF,0xF2,0x66,0x0B,0xE1,0x71,0x5A,0x45,0x89,0x33,0x4C,0x74,0xC7
    };
    static const uint8_t SM2_GY[32] = {
        0xBC,0x37,0x36,0xA2,0xF4,0xF6,0x77,0x9C,0x59,0xBD,0xCE,0xE3,0x6B,0x69,0x21,0x53,
        0xD0,0xA9,0x87,0x7C,0xC6,0x2A,0x47,0x40,0x02,0xDF,0x32,0xE5,0x21,0x39,0xF0,0xA0
    };
    uint16_t entla = (uint16_t)(id_len * 8u);
    std::vector<uint8_t> buf;
    buf.reserve(2 + id_len + 192);
    buf.push_back((uint8_t)(entla >> 8));
    buf.push_back((uint8_t)(entla & 0xFF));
    if (id_len > 0) buf.insert(buf.end(), id, id + id_len);
    buf.insert(buf.end(), SM2_A, SM2_A + 32);
    buf.insert(buf.end(), SM2_B, SM2_B + 32);
    buf.insert(buf.end(), SM2_GX, SM2_GX + 32);
    buf.insert(buf.end(), SM2_GY, SM2_GY + 32);
    buf.insert(buf.end(), pubkey64, pubkey64 + 64);
    guomi::sm3::sm3_cpu(buf.data(), buf.size(), za32_out);
    return true;
}

void compute_za_cpu(const uint8_t pubkey64[64], const uint8_t* id, size_t id_len, uint8_t za32_out[32]) {
    if (!pubkey64 || !za32_out) return;
    if (!compute_za_cpu_checked(pubkey64, id, id_len, za32_out)) {
        std::memset(za32_out, 0, 32);
    }
}

bool compute_msg_digest_cpu_checked(const uint8_t pubkey64[64], const uint8_t* id, size_t id_len,
                                    const uint8_t* msg, size_t msg_len, uint8_t digest32_out[32]) {
    if (!pubkey64 || !digest32_out) return false;
    if (id_len > 8191u || (id_len > 0 && !id) || (msg_len > 0 && !msg) || msg_len > SIZE_MAX - 32u) {
        return false;
    }
    uint8_t za[32];
    if (!compute_za_cpu_checked(pubkey64, id, id_len, za)) return false;
    std::vector<uint8_t> buf(32 + msg_len);
    std::memcpy(buf.data(), za, 32);
    if (msg_len > 0) std::memcpy(buf.data() + 32, msg, msg_len);
    guomi::sm3::sm3_cpu(buf.data(), buf.size(), digest32_out);
    return true;
}

void compute_msg_digest_cpu(const uint8_t pubkey64[64], const uint8_t* id, size_t id_len,
                            const uint8_t* msg, size_t msg_len, uint8_t digest32_out[32]) {
    if (!pubkey64 || !digest32_out) return;
    if (!compute_msg_digest_cpu_checked(pubkey64, id, id_len, msg, msg_len, digest32_out)) {
        std::memset(digest32_out, 0, 32);
    }
}

bool sig_raw_to_der_cpu(const uint8_t sig64[64], uint8_t* der_out, size_t* der_len_io) {
    if (!sig64 || !der_len_io) return false;
    // Both integers have full-width magnitudes. Their high bits determine
    // whether DER needs a leading sign octet. Snapshot both before writing
    // so that overlapping input and output remain supported.
    if (sig64[0] != 0 && sig64[32] != 0) {
        const size_t r_pad = sig64[0] >> 7;
        const size_t s_pad = sig64[32] >> 7;
        const size_t total = 70u + r_pad + s_pad;
        if (!der_out || *der_len_io < total) {
            *der_len_io = total;
            return false;
        }
        uint8_t raw[64];
        std::memcpy(raw, sig64, sizeof(raw));
        der_out[0] = 0x30u;
        der_out[1] = static_cast<uint8_t>(total - 2u);
        der_out[2] = 0x02u;
        der_out[3] = static_cast<uint8_t>(32u + r_pad);
        der_out[4] = 0;
        std::memcpy(der_out + 4u + r_pad, raw, 32u);
        uint8_t* s = der_out + 36u + r_pad;
        s[0] = 0x02u;
        s[1] = static_cast<uint8_t>(32u + s_pad);
        s[2] = 0;
        std::memcpy(s + 2u + s_pad, raw + 32u, 32u);
        *der_len_io = total;
        return true;
    }
    auto is_zero32 = [](const uint8_t p[32]) -> bool {
        uint8_t nz = 0;
        for (int i = 0; i < 32; ++i) nz |= p[i];
        return nz == 0u;
    };
    if (is_zero32(sig64) || is_zero32(sig64 + 32)) return false;
    auto enc_int = [](const uint8_t raw[32], uint8_t* dst, size_t& pos) {
        size_t off = 0;
        while (off < 31 && raw[off] == 0) ++off;
        bool pad = (raw[off] & 0x80u) != 0;
        size_t len = (32 - off) + (pad ? 1 : 0);
        dst[pos++] = 0x02u;
        dst[pos++] = (uint8_t)len;
        if (pad) dst[pos++] = 0x00u;
        std::memcpy(dst + pos, raw + off, 32 - off);
        pos += (32 - off);
    };
    uint8_t body[70];
    size_t bpos = 0;
    enc_int(sig64, body, bpos);
    enc_int(sig64 + 32, body, bpos);
    size_t total = 2 + bpos;
    if (!der_out || *der_len_io < total) {
        *der_len_io = total;
        return false;
    }
    der_out[0] = 0x30u;
    der_out[1] = (uint8_t)bpos;
    std::memcpy(der_out + 2, body, bpos);
    *der_len_io = total;
    return true;
}

// Strict ITU-T X.690 ASN.1 DER decoder for positive non-zero 256-bit (r, s) integers.
bool sig_der_to_raw_cpu(const uint8_t* der, size_t der_len, uint8_t sig64_out[64]) {
    if (!der || !sig64_out || der_len < 8 || der_len > 72 || der[0] != 0x30u) return false;
    if ((der[1] & 0x80u) != 0u) return false; // reject long-form / indefinite length
    size_t seq_len = der[1];
    if (seq_len < 6 || seq_len > 70 || 2 + seq_len != der_len) return false;
    size_t pos = 2;
    auto dec_int = [&](uint8_t out[32]) -> bool {
        if (pos + 2 > der_len || der[pos] != 0x02u) return false;
        if ((der[pos + 1] & 0x80u) != 0u) return false; // reject long-form integer length
        size_t len = der[pos + 1];
        pos += 2;
        if (len == 0 || len > 33 || pos + len > der_len) return false;
        const uint8_t* p = der + pos;
        pos += len;
        // A 32-byte magnitude is canonical iff the sign octet is present
        // exactly when the magnitude has its high bit set. A 32-byte INTEGER
        // may also contain a shorter magnitude, handled below.
        if (len >= 32u) {
            const size_t pad = len - 32u;
            const uint8_t* raw = p + pad;
            if ((p[0] == 0) == (pad != 0) && (raw[0] >> 7) == pad) {
                std::memcpy(out, raw, 32u);
                return true;
            }
        }
        // Reject negative ASN.1 INTEGER (MSB=1 without leading 0x00 sign byte)
        if ((p[0] & 0x80u) != 0u) return false;
        // Handle canonical leading 0x00: ONLY valid when len > 1 AND (p[1] & 0x80) != 0
        if (p[0] == 0x00u) {
            if (len == 1 || (p[1] & 0x80u) == 0u) return false;
            ++p;
            --len;
        }
        if (len == 0 || len > 32) return false;
        std::memset(out, 0, 32);
        std::memcpy(out + (32 - len), p, len);
        return true;
    };
    uint8_t tmp[64];
    if (!dec_int(tmp) || !dec_int(tmp + 32) || pos != der_len) return false;
    std::memcpy(sig64_out, tmp, 64);
    return true;
}

#ifndef GUOMI_HAS_ACCELERATOR
bool pubkey_from_privkey_cuda(const uint8_t*, uint8_t*, size_t n) { return n == 0; }
bool sign_digests_batch_cuda(const uint8_t*, const uint8_t*, uint8_t*, size_t n, const uint8_t*) { return n == 0; }
bool verify_digests_batch_cuda(const uint8_t*, const uint8_t*, const uint8_t*, uint8_t*, size_t n) { return n == 0; }
bool sign_messages_batch_cuda(const uint8_t*, const uint8_t*, const uint8_t*, const size_t*, const size_t*,
                              const uint8_t*, const size_t*, const size_t*, uint8_t*, size_t n) { return n == 0; }
bool verify_messages_batch_cuda(const uint8_t*, const uint8_t*, const size_t*, const size_t*,
                                const uint8_t*, const size_t*, const size_t*, const uint8_t*, uint8_t*, size_t n) { return n == 0; }
Status pubkey_from_privkey(GpuWorkspace&, const uint8_t*, uint8_t*, size_t n) { return n == 0 ? Status::Ok : Status::NotAvailable; }
Status sign_messages_batch(GpuWorkspace&, const uint8_t*, const uint8_t*, const uint8_t*, const size_t*, const size_t*,
                           const uint8_t*, const size_t*, const size_t*, uint8_t*, size_t n) { return n == 0 ? Status::Ok : Status::NotAvailable; }
Status verify_messages_batch_async(GpuWorkspace&, const uint8_t*, const uint8_t*, const size_t*, const size_t*,
                                   const uint8_t*, const size_t*, const size_t*, const uint8_t*, uint8_t*, size_t n) { return n == 0 ? Status::Ok : Status::NotAvailable; }
Status verify_messages_batch(GpuWorkspace&, const uint8_t*, const uint8_t*, const size_t*, const size_t*,
                             const uint8_t*, const size_t*, const size_t*, const uint8_t*, uint8_t*, size_t n) { return n == 0 ? Status::Ok : Status::NotAvailable; }
Status verify_der_messages_batch(GpuWorkspace&, const uint8_t*, const uint8_t*, const size_t*, const size_t*,
                                 const uint8_t*, const size_t*, const size_t*, const uint8_t*, const size_t*, const size_t*,
                                 uint8_t*, size_t n) { return n == 0 ? Status::Ok : Status::NotAvailable; }
#endif

} // namespace sm2
} // namespace guomi
