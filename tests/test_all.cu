#include "guomi_gpu/guomi_all.h"
#include <cstdio>

int main() {
    printf("=== guomi-gpu Backend Enumeration ===\n");
    for (const auto& d : guomi::BackendSelector::enumerate_all()) {
        printf("  %-6s | available=%d | %s\n",
               guomi::BackendSelector::backend_name(d.backend),
               d.available ? 1 : 0, d.name.c_str());
    }
    bool all_ok = true;
    {
        auto best = guomi::BackendSelector::select_best();
        auto defb = guomi::BackendSelector::parse_env_or_default();
        auto qdev = guomi::BackendSelector::query_device(best);
        guomi::AlgorithmType parsed{};
        bool reg_ok = qdev.available
            && guomi::AlgorithmRegistry::parse_name("sm2", parsed) && parsed == guomi::AlgorithmType::Sm2
            && guomi::AlgorithmRegistry::parse_name("SM3", parsed) && parsed == guomi::AlgorithmType::Sm3
            && guomi::AlgorithmRegistry::parse_name("sm4", parsed) && parsed == guomi::AlgorithmType::Sm4
            && guomi::AlgorithmRegistry::parse_name("SM9", parsed) && parsed == guomi::AlgorithmType::Sm9
            && !guomi::AlgorithmRegistry::parse_name("invalid_algo", parsed);
        printf("  Selected best=%s, env/default=%s, registry check=%s\n",
               guomi::BackendSelector::backend_name(best),
               guomi::BackendSelector::backend_name(defb),
               reg_ok ? "PASS" : "FAIL");
        if (!reg_ok) all_ok = false;
    }

    printf("\n=== Registered Peer Algorithms (SM2 | SM3 | SM4 | SM9) ===\n");
    for (const auto& a : guomi::AlgorithmRegistry::all()) {
        printf("  %-4s | %-14s | %s\n", a.id, a.standard, a.description);
    }

    printf("\n=== GM/T Standard Compliance Test Suite (SM2 / SM3 / SM4 / SM9) ===\n");
    for (const auto& a : guomi::AlgorithmRegistry::all()) {
        if (!guomi::AlgorithmRegistry::verify(a.type, true)) {
            all_ok = false;
        }
    }
    if (all_ok) {
        printf("\nALL GM/T 0002 / 0003 / 0004 / 0044 TESTS PASSED!\n");
        return 0;
    }
    fprintf(stderr, "\nSOME TESTS FAILED!\n");
    return 1;
}
