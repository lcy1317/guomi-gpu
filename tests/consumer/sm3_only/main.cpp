#include <guomi_gpu/dispatcher.h>
#include <guomi_gpu/sm3.h>
#include <guomi_gpu/workspace.h>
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
    uint8_t d[32] = {0};
    guomi::sm3::sm3_cpu(reinterpret_cast<const uint8_t*>("abc"), 3, d);
    if (!hex_eq(d, 32, "66c7f0f462eeedd9d1f2d46bdc10e4e24167c4875cf2f7a2297da02b8f4ba8e0")) {
        std::fprintf(stderr, "SM3 CPU vector mismatch\n");
        return 1;
    }

    const size_t N = 1024;
    std::vector<uint8_t> msgs(N * 3);
    std::vector<size_t> off(N), len(N, 3);
    for (size_t i = 0; i < N; ++i) {
        std::memcpy(msgs.data() + i * 3, "abc", 3);
        off[i] = i * 3;
    }
    std::vector<uint8_t> out(N * 32, 0u);

    guomi::GpuWorkspace ws;
    guomi::DynamicDispatcher disp;
    guomi::DispatchDecision dec{};
    guomi::Status st = disp.sm3_hash_batch(&ws, msgs.data(), off.data(), len.data(), out.data(), N, {}, &dec);
    if (st != guomi::Status::Ok) {
        std::fprintf(stderr, "SM3 dispatch failed: %s\n", guomi::status_string(st));
        return 1;
    }
    for (size_t i = 0; i < N; ++i) {
        if (std::memcmp(out.data() + i * 32, d, 32) != 0) {
            std::fprintf(stderr, "SM3 batch digest mismatch at %zu\n", i);
            return 1;
        }
    }
    // A small dispatch can select the CPU even when an accelerator is ready.
    const auto accelerator = guomi::BackendSelector::primary_gpu_backend();
    const bool available = guomi::BackendSelector::is_available(accelerator);
    if (available) {
        std::vector<uint8_t> direct(N * 32);
        if (guomi::sm3::hash_messages_batch(ws, msgs.data(), off.data(), len.data(), direct.data(), N)
                != guomi::Status::Ok || direct != out) {
            std::fprintf(stderr, "SM3 direct accelerator digest mismatch\n");
            return 1;
        }
    }
    std::printf("[Consumer SM3-only] PASS (backend=%s, direct=%s, reuse_hits=%zu)\n",
                guomi::BackendSelector::backend_name(dec.backend),
                available ? guomi::BackendSelector::backend_name(accelerator) : "unavailable",
                ws.stats().reuse_hits);
    return 0;
}
