#pragma once
#include "core/cuda_transfer_team.h"
namespace guomi::cuda_detail {

// Compute disjoint CPU ranges while the caller operates a CUDA pipeline.
// Pool contention, small affinity sets and failed launches leave work on CUDA.
class HostBatch {
    static constexpr unsigned max_workers = 19;
    cuda_team::WorkerGroup<max_workers> workers;
    using Task = void (*)(void*, size_t) noexcept;
    Task work = nullptr;
    void* arg = nullptr;
    std::atomic<size_t> next{0};
    size_t count = 0;
    unsigned active = 0;
    static void drain(void* p) noexcept {
        auto& b = *static_cast<HostBatch*>(p);
        for (;;) {
            const size_t i = b.next.fetch_add(1, std::memory_order_relaxed);
            if (i >= b.count) return;
            b.work(b.arg, i);
        }
    }

  public:
    unsigned claim() {
        cpu_set_t mask;
        if (sched_getaffinity(0, sizeof mask, &mask)) return 0;
        const int n = CPU_COUNT(&mask);
        if (n < 10) return 0;
        // Leave one CPU available for CUDA submission and transfers.
        active = std::min<unsigned>(n - 1, max_workers);
        if (!workers.claim(active)) active = 0;
        return active;
    }
    void start(size_t items, Task f, void* context) {
        next.store(0, std::memory_order_relaxed);
        work = f;
        arg = context;
        count = items;
        for (unsigned i = 0; i < active; ++i)
            workers.submit_optional(i, drain, this);
    }
    void join() {
        if (!work) return;
        drain(this);
        workers.cancel_or_join();
        work = nullptr;
        arg = nullptr;
    }
    ~HostBatch() { join(); }
};

} // namespace guomi::cuda_detail
