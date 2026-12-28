#include <guomi_gpu/guomi_all.h>
#include <cstdio>
#include <cstring>
#include <vector>

int main() {
    using namespace guomi;
    GpuWorkspace ws;
    DynamicDispatcher disp;

    // SM3 & SM3-HMAC
    uint8_t d[32] = {0}, mac[32] = {0};
    sm3::sm3_cpu(reinterpret_cast<const uint8_t*>("abc"), 3, d);
    if (sm3::sm3_hmac_cpu(reinterpret_cast<const uint8_t*>("Jefe"), 4,
                          reinterpret_cast<const uint8_t*>("what do ya want for nothing?"), 28, mac) != Status::Ok) {
        std::fprintf(stderr, "SM3-HMAC CPU failed\n");
        return 1;
    }

    // SM4-CTR & SM4-GCM
    const uint8_t key[16] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
    const uint8_t iv[16]  = {0};
    uint8_t pt[64] = {0}, ct[64] = {0}, rt[64] = {0}, tag[16] = {0};
    for (int i = 0; i < 64; ++i) pt[i] = (uint8_t)i;
    sm4::Sm4CtrState s1{}, s2{};
    sm4::sm4_ctr_init(s1, key, iv);
    sm4::sm4_ctr_init(s2, key, iv);
    if (disp.sm4_ctr_crypt(&ws, s1, pt, ct, sizeof(pt)) != Status::Ok ||
        disp.sm4_ctr_crypt(&ws, s2, ct, rt, sizeof(pt)) != Status::Ok ||
        std::memcmp(pt, rt, sizeof(pt)) != 0 ||
        disp.sm4_gcm_encrypt(&ws, key, iv, 12, nullptr, 0, pt, ct, sizeof(pt), tag, 16) != Status::Ok ||
        disp.sm4_gcm_decrypt(&ws, key, iv, 12, nullptr, 0, ct, rt, sizeof(pt), tag, 16) != Status::Ok ||
        std::memcmp(pt, rt, sizeof(pt)) != 0) {
        std::fprintf(stderr, "SM4 CTR/GCM roundtrip failed\n");
        return 1;
    }

    const auto accelerator = BackendSelector::primary_gpu_backend();
    const bool available = BackendSelector::is_available(accelerator);
    if (available) {
        // SM2
        uint8_t priv[32] = {0}, pub[64] = {0}, sig[64] = {0}, ok2 = 0;
        priv[31] = 0x19u;
        size_t z = 0, il = 16, ml = 64;
        if (sm2::pubkey_from_privkey(ws, priv, pub, 1) != Status::Ok ||
            sm2::sign_messages_batch(ws, priv, pub, reinterpret_cast<const uint8_t*>(sm2::DEFAULT_ID),
                                     &z, &il, pt, &z, &ml, sig, 1) != Status::Ok ||
            sm2::verify_messages_batch(ws, pub, reinterpret_cast<const uint8_t*>(sm2::DEFAULT_ID),
                                       &z, &il, pt, &z, &ml, sig, &ok2, 1) != Status::Ok ||
            ok2 != 1u) {
            std::fprintf(stderr, "SM2 sign/verify failed\n");
            return 1;
        }
        // SM9
        const uint8_t ks[32] = {
            0x00,0x01,0x30,0xE7,0x84,0x59,0xD7,0x85,0x45,0xCB,0x54,0xC5,0x87,0xE0,0x2C,0xF4,
            0x80,0xCE,0x0B,0x66,0x34,0x0F,0x31,0x9F,0x34,0x8A,0x1D,0x5B,0x1F,0x2D,0xC5,0xF4
        };
        uint8_t ppubs[129], dsa[65], h[32], s[65], ok9 = 0;
        const uint8_t id[3] = {'B','o','b'};
        size_t idl = 3;
        if (!sm9::sm9_ibs_master_pubkey_cuda(ks, ppubs) ||
            !sm9::sm9_ibs_keygen_batch_cuda(ks, id, &z, &idl, dsa, 1) ||
            sm9::ibs_sign_batch(ws, ppubs, dsa, pt, &z, &ml, h, s, 1) != Status::Ok ||
            sm9::ibs_verify_batch(ws, ppubs, id, &z, &idl, pt, &z, &ml, h, s, &ok9, 1) != Status::Ok ||
            ok9 != 1u) {
            std::fprintf(stderr, "SM9 IBS failed\n");
            return 1;
        }
    }

    std::printf("[Consumer C++17 full] PASS (version=%s, backend=%s)\n",
                OPENSMX_VERSION_STRING, BackendSelector::backend_name(available ? accelerator : BackendType::Cpu));
    return 0;
}
