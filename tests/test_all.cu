#include "guomi_gpu/backend.h"
#include "guomi_gpu/guomi_all.h"
#include "guomi_gpu/sm9.h"
#include <cstdio>

int main() {
    printf("=== guomi-gpu Backend Enumeration ===\n");
    for (const auto& d : guomi::BackendSelector::enumerate_all()) {
        printf("  %-6s | available=%d | %s\n",
               guomi::BackendSelector::backend_name(d.backend),
               d.available ? 1 : 0, d.name.c_str());
    }
    printf("\n=== GM/T Standard Compliance Test Suite (SM2 / SM3 / SM4 / SM9) ===\n");
    bool ok3 = guomi::sm3::verify_sm3_cuda(true);
    bool ok4 = guomi::sm4::verify_sm4_cuda(true);
    bool ok2 = guomi::sm2::verify_sm2_cuda(true);
    bool ok9 = guomi::sm9::verify_sm9_standard_vectors(true);
    if (ok3 && ok4 && ok2 && ok9) {
        printf("\nALL GM/T 0002 / 0003 / 0004 / 0044 TESTS PASSED!\n");
        return 0;
    }
    fprintf(stderr, "\nSOME TESTS FAILED!\n");
    return 1;
}
