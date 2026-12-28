#include "guomi_gpu/guomi_all.h"
#include <algorithm>
#include <cctype>
#include <cstdio>

namespace guomi {

const std::vector<AlgorithmDescriptor>& AlgorithmRegistry::all() {
    static const std::vector<AlgorithmDescriptor> kAlgos = {
        { AlgorithmType::Sm2, "sm2", "GM/T 0003-2012", "Elliptic Curve Public Key Cryptography (Sign / Verify / Fixed & Unknown PMul)", 15 },
        { AlgorithmType::Sm3, "sm3", "GM/T 0004-2012", "Cryptographic Hash Algorithm (64B Batch / Multi-Block Coalesced)", 20 },
        { AlgorithmType::Sm4, "sm4", "GM/T 0002-2016", "Block Cipher Algorithm (91-LOP3 Bitsliced-32 CTR / 0-BC Streaming ECB)", 20 },
        { AlgorithmType::Sm9, "sm9", "GM/T 0044-2016", "Identity-Based Cryptography (Pairing / G1 / G2 / GT / IBS / IBE / KA)", 10 },
    };
    return kAlgos;
}

const AlgorithmDescriptor& AlgorithmRegistry::describe(AlgorithmType algo) {
    const auto& list = all();
    size_t idx = static_cast<size_t>(algo);
    return (idx < list.size()) ? list[idx] : list[0];
}

bool AlgorithmRegistry::parse_name(const std::string& name, AlgorithmType& out) {
    std::string s = name;
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char)std::tolower(c); });
    if (s == "sm2") { out = AlgorithmType::Sm2; return true; }
    if (s == "sm3") { out = AlgorithmType::Sm3; return true; }
    if (s == "sm4") { out = AlgorithmType::Sm4; return true; }
    if (s == "sm9") { out = AlgorithmType::Sm9; return true; }
    return false;
}

bool AlgorithmRegistry::verify(AlgorithmType algo, bool verbose) {
    switch (algo) {
        case AlgorithmType::Sm2: return sm2::verify_cuda(verbose);
        case AlgorithmType::Sm3: return sm3::verify_cuda(verbose);
        case AlgorithmType::Sm4: return sm4::verify_cuda(verbose);
        case AlgorithmType::Sm9: return sm9::verify_cuda(verbose);
        default:                 return false;
    }
}

void AlgorithmRegistry::benchmark(AlgorithmType algo, int runs) {
    const auto& desc = describe(algo);
    int r = (runs > 0) ? runs : desc.default_bench_runs;
    switch (algo) {
        case AlgorithmType::Sm2:
            sm2::run_benchmark(r);
            break;
        case AlgorithmType::Sm3: {
            auto be = BackendSelector::select_best();
            auto dev = BackendSelector::query_device(be);
            printf("\n=== SM3 %s Benchmarks on %s ===\n",
                   be == BackendType::Kuda ? "KUDA" : "CUDA", dev.name.c_str());
            sm3::run_benchmark(r);
            break;
        }
        case AlgorithmType::Sm4: {
            auto be = BackendSelector::select_best();
            auto dev = BackendSelector::query_device(be);
            printf("\n=== SM4 %s Benchmarks on %s ===\n",
                   be == BackendType::Kuda ? "KUDA" : "CUDA", dev.name.c_str());
            sm4::run_benchmark(r);
            break;
        }
        case AlgorithmType::Sm9:
            sm9::run_benchmark(r);
            break;
    }
}

} // namespace guomi
