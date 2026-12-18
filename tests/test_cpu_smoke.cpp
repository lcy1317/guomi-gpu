#include "guomi_gpu/guomi_all.h"
#include <cstdio>
#include <cstring>
#include <vector>

static bool hex_eq(const uint8_t* got, size_t len, const char* hex) {
    auto h2n = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t i = 0; i < len; ++i) {
        int hi = h2n(hex[2 * i]), lo = h2n(hex[2 * i + 1]);
        if (hi < 0 || lo < 0 || got[i] != (uint8_t)((hi << 4) | lo)) return false;
    }
    return true;
}

int main() {
    using namespace guomi;
    bool all_ok = true;

    // 1. Registry & backend selector metadata (must link cleanly even when GUOMI_ENABLE_CUDA=OFF)
    const auto& algos = AlgorithmRegistry::all();
    bool reg_ok = (algos.size() == 4);
    AlgorithmType parsed{};
    reg_ok &= AlgorithmRegistry::parse_name("sm2", parsed) && parsed == AlgorithmType::Sm2;
    reg_ok &= AlgorithmRegistry::parse_name("SM3", parsed) && parsed == AlgorithmType::Sm3;
    reg_ok &= AlgorithmRegistry::parse_name("sm4", parsed) && parsed == AlgorithmType::Sm4;
    reg_ok &= AlgorithmRegistry::parse_name("SM9", parsed) && parsed == AlgorithmType::Sm9;
    reg_ok &= !AlgorithmRegistry::parse_name("unknown", parsed);
    auto cpu_dev = BackendSelector::query_device(BackendType::Cpu);
    reg_ok &= cpu_dev.available && !BackendSelector::enumerate_all().empty();
#if !defined(GUOMI_ENABLE_CUDA) && !defined(GUOMI_ENABLE_MACA)
    // CPU-only build must return false cleanly (unsupported) rather than failing to link
    reg_ok &= !BackendSelector::is_available(BackendType::Cuda);
    reg_ok &= !BackendSelector::is_available(BackendType::Maca);
    reg_ok &= !AlgorithmRegistry::verify(AlgorithmType::Sm2, false);
#endif
    printf("[CPU Smoke] Registry & BackendSelector metadata : %s\n", reg_ok ? "PASS" : "FAIL");
    all_ok &= reg_ok;

    // 2. SM3 CPU reference against GB/T 32905-2016 Appendix A vectors
    uint8_t d1[32] = {0}, d2[32] = {0};
    sm3::sm3_cpu(reinterpret_cast<const uint8_t*>("abc"), 3, d1);
    const char* msg2 = "abcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcd";
    sm3::sm3_cpu(reinterpret_cast<const uint8_t*>(msg2), 64, d2);
    bool sm3_ok = hex_eq(d1, 32, "66c7f0f462eeedd9d1f2d46bdc10e4e24167c4875cf2f7a2297da02b8f4ba8e0")
               && hex_eq(d2, 32, "debe9ff92275b8a138604889c18e5a4d6fdb70e5387e5765293dcba39c0c5732");
    printf("[CPU Smoke] SM3 CPU vectors (GB/T 32905 App. A) : %s\n", sm3_ok ? "PASS" : "FAIL");
    all_ok &= sm3_ok;

    // 3. SM4 CPU reference against GB/T 32907-2016 Appendix A + sm4_ctr_init
    const uint8_t key[16] = {0x01,0x23,0x45,0x67,0x89,0xab,0xcd,0xef,0xfe,0xdc,0xba,0x98,0x76,0x54,0x32,0x10};
    const uint8_t pt[16]  = {0x01,0x23,0x45,0x67,0x89,0xab,0xcd,0xef,0xfe,0xdc,0xba,0x98,0x76,0x54,0x32,0x10};
    uint32_t rk_enc[32], rk_dec[32];
    uint8_t ct[16] = {0}, dec[16] = {0};
    sm4::sm4_set_key_cpu(key, rk_enc, false);
    sm4::sm4_set_key_cpu(key, rk_dec, true);
    sm4::sm4_ecb_block_cpu(pt, ct, rk_enc);
    sm4::sm4_ecb_block_cpu(ct, dec, rk_dec);
    sm4::Sm4CtrState st{};
    sm4::sm4_ctr_init(st, key, pt, sm4::CtrMode::CTR128);
    sm4::Sm4CtrState bad_st{};
    sm4::sm4_ctr_init(bad_st, nullptr, pt, sm4::CtrMode::CTR128);
    bool sm4_ok = hex_eq(ct, 16, "681edf34d206965e86b3e94f536e4246")
               && (std::memcmp(dec, pt, 16) == 0)
               && (st.ks_used == 16 && st.blocks_processed == 0 && !st.ctr128_wrapped)
               && (bad_st.ks_used > 16);
    printf("[CPU Smoke] SM4 CPU vector & sm4_ctr_init       : %s\n", sm4_ok ? "PASS" : "FAIL");
    all_ok &= sm4_ok;

    // 4. SM2 CPU ZA & digest on SM2P256V1 (GB/T 32918.2-2016 standard curve, cross-checked vs OpenSSL 3 EVP_sm3)
    const uint8_t pub_std[64] = {
        0xD5,0x54,0x8C,0x78,0x25,0xCB,0xB5,0x61,0x50,0xA3,0x50,0x6C,0xD5,0x74,0x64,0xAF,
        0x8A,0x1A,0xE0,0x51,0x9D,0xFA,0xF3,0xC5,0x82,0x21,0xDC,0x81,0x0C,0xAF,0x28,0xDD,
        0x92,0x10,0x73,0x76,0x8F,0xE3,0xD5,0x9C,0xE5,0x4E,0x79,0xA4,0x94,0x45,0xCF,0x73,
        0xFE,0xD2,0x30,0x86,0x53,0x70,0x27,0x26,0x4D,0x16,0x89,0x46,0xD4,0x79,0x53,0x3E
    };
    const char* id_std = sm2::DEFAULT_ID;
    const char* msg_std = "message digest";
    uint8_t za[32] = {0}, e[32] = {0};
    sm2::compute_za_cpu(pub_std, reinterpret_cast<const uint8_t*>(id_std), std::strlen(id_std), za);
    sm2::compute_msg_digest_cpu(pub_std, reinterpret_cast<const uint8_t*>(id_std), std::strlen(id_std),
                                reinterpret_cast<const uint8_t*>(msg_std), std::strlen(msg_std), e);
    bool za_ok = hex_eq(za, 32, "879215bd4850a48adb86915f5bac8c609939d220f55ef4e1982324da6f628a07")
              && hex_eq(e,  32, "6a758dfc2f5cd85f504626003044f12e72230b49329baa0320bbc948fbc2e6af");
    printf("[CPU Smoke] SM2 CPU ZA & digest (SM2P256V1)     : %s\n", za_ok ? "PASS" : "FAIL");
    all_ok &= za_ok;

    // 5. SM2 strict ITU-T X.690 ASN.1 DER encode/decode (70B & 72B + malformed rejections)
    uint8_t raw70[64] = {0}, raw72[64] = {0}, rt[64] = {0}, der[80] = {0};
    raw70[0] = 0x7Fu; raw70[31] = 0x01u; raw70[32] = 0x7Eu; raw70[63] = 0x02u;
    raw72[0] = 0x80u; raw72[31] = 0x01u; raw72[32] = 0xFFu; raw72[63] = 0x02u;
    size_t l70 = sizeof(der), l72 = sizeof(der);
    bool der_ok = sm2::sig_raw_to_der_cpu(raw70, der, &l70) && l70 == 70
               && sm2::sig_der_to_raw_cpu(der, l70, rt) && std::memcmp(raw70, rt, 64) == 0;
    der_ok &= sm2::sig_raw_to_der_cpu(raw72, der, &l72) && l72 == 72
           && sm2::sig_der_to_raw_cpu(der, l72, rt) && std::memcmp(raw72, rt, 64) == 0;
    const uint8_t der_neg[]  = {0x30,0x06, 0x02,0x01,0x80, 0x02,0x01,0x01};
    const uint8_t der_pad[]  = {0x30,0x07, 0x02,0x02,0x00,0x01, 0x02,0x01,0x01};
    const uint8_t der_zero[] = {0x30,0x06, 0x02,0x01,0x00, 0x02,0x01,0x01};
    const uint8_t der_long[] = {0x30,0x81,0x06, 0x02,0x01,0x01, 0x02,0x01,0x01};
    der_ok &= !sm2::sig_der_to_raw_cpu(der_neg,  sizeof(der_neg),  rt);
    der_ok &= !sm2::sig_der_to_raw_cpu(der_pad,  sizeof(der_pad),  rt);
    der_ok &= !sm2::sig_der_to_raw_cpu(der_zero, sizeof(der_zero), rt);
    der_ok &= !sm2::sig_der_to_raw_cpu(der_long, sizeof(der_long), rt);
    // Atomicity check: valid r + invalid s must leave output buffer untouched
    uint8_t sentinel[64];
    std::memset(sentinel, 0xA5, 64);
    std::memcpy(rt, sentinel, 64);
    const uint8_t der_bad_s[] = {0x30,0x06, 0x02,0x01,0x7F, 0x02,0x01,0x80};
    der_ok &= !sm2::sig_der_to_raw_cpu(der_bad_s, sizeof(der_bad_s), rt)
           && (std::memcmp(rt, sentinel, 64) == 0);
    // Overflow guard check on compute_msg_digest_cpu & checked overload atomicity
    uint8_t e_ovf[32];
    std::memset(e_ovf, 0x5A, 32);
    uint8_t e_sent[32];
    std::memset(e_sent, 0x5A, 32);
    der_ok &= !sm2::compute_msg_digest_cpu_checked(pub_std, reinterpret_cast<const uint8_t*>(id_std), std::strlen(id_std),
                                                   reinterpret_cast<const uint8_t*>(msg_std), SIZE_MAX - 8u, e_ovf)
           && (std::memcmp(e_ovf, e_sent, 32) == 0);
    der_ok &= !sm2::compute_za_cpu_checked(pub_std, reinterpret_cast<const uint8_t*>(id_std), 8192u, e_ovf)
           && (std::memcmp(e_ovf, e_sent, 32) == 0);
    sm2::compute_msg_digest_cpu(pub_std, reinterpret_cast<const uint8_t*>(id_std), std::strlen(id_std),
                                reinterpret_cast<const uint8_t*>(msg_std), SIZE_MAX - 8u, e_ovf);
    uint8_t zeros32[32] = {0};
    der_ok &= (std::memcmp(e_ovf, zeros32, 32) == 0);
    printf("[CPU Smoke] SM2 strict DER (70B/72B + atomic)   : %s\n", der_ok ? "PASS" : "FAIL");
    all_ok &= der_ok;

    return all_ok ? 0 : 1;
}
