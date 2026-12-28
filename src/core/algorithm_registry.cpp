#include "guomi_gpu/backend.h"
#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>

namespace guomi {

namespace {
struct AlgoHooks {
    AlgorithmRegistry::VerifyHookFn verify_fn = nullptr;
    AlgorithmRegistry::BenchHookFn  bench_fn  = nullptr;
};

std::array<AlgoHooks, 4>& hook_table() {
    static std::array<AlgoHooks, 4> table{};
    return table;
}
} // namespace

void AlgorithmRegistry::register_hooks(AlgorithmType algo, VerifyHookFn verify_fn, BenchHookFn bench_fn) {
    size_t idx = static_cast<size_t>(algo);
    if (idx < hook_table().size()) {
        hook_table()[idx].verify_fn = verify_fn;
        hook_table()[idx].bench_fn  = bench_fn;
    }
}

const std::vector<AlgorithmDescriptor>& AlgorithmRegistry::all() {
    static const std::vector<AlgorithmDescriptor> kAlgos = {
        { AlgorithmType::Sm2, "sm2", "GB/T 32918.2-2016", "Elliptic Curve Digital Signature (Sign / Verify / Fixed & Unknown PMul)", 15 },
        { AlgorithmType::Sm3, "sm3", "GB/T 32905-2016",   "Cryptographic Hash Algorithm (64B Batch / Multi-Block / Full-Msg Padded)", 20 },
        { AlgorithmType::Sm4, "sm4", "GB/T 32907-2016",   "Block Cipher Algorithm (Streaming CTR128/CTR32 & ECB)", 20 },
        { AlgorithmType::Sm9, "sm9", "GB/T 38635.2-2020", "Identity-Based Cryptography (Pairing / G1 / G2 / GT / IBS / IBE-KEM / KA)", 10 },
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
    const auto& desc = describe(algo);
    size_t idx = static_cast<size_t>(algo);
    if (idx < hook_table().size() && hook_table()[idx].verify_fn) {
        return hook_table()[idx].verify_fn(verbose);
    }
    if (verbose) {
        fprintf(stderr, "[guomi-gpu] Unsupported: GPU verification for '%s' requires an accelerator and the benchmark/compliance driver module "
                        "(CPU-only or runtime-only component builds omit verification/benchmark drivers).\n",
                desc.id);
    }
    return false;
}

void AlgorithmRegistry::benchmark(AlgorithmType algo, int runs) {
    const auto& desc = describe(algo);
    size_t idx = static_cast<size_t>(algo);
    if (idx < hook_table().size() && hook_table()[idx].bench_fn) {
        int r = (runs > 0) ? runs : desc.default_bench_runs;
        if (algo == AlgorithmType::Sm3) {
            const auto backend = BackendSelector::primary_gpu_backend();
            const auto dev = BackendSelector::query_device(backend);
            const char* label = backend == BackendType::Cann ? "Ascend CANN" :
                                backend == BackendType::Maca ? "MACA" : "CUDA";
            printf("\n=== SM3 %s Benchmarks on %s ===\n", label, dev.name.c_str());
        }
        hook_table()[idx].bench_fn(r);
        return;
    }
    (void)runs;
    fprintf(stderr, "[guomi-gpu] Unsupported: GPU benchmark for '%s' requires an accelerator and the benchmark driver module.\n",
            desc.id);
}

} // namespace guomi
