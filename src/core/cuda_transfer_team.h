#pragma once
#include "core/bench_utils.h"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>

namespace guomi::cuda_team {

__attribute__((target("avx2")))
inline void stream_copy(uint8_t* dst, const uint8_t* src, size_t n) {
    // Stream complete cache lines only, even for unaligned caller views.
    const size_t head = std::min(n, (size_t(0) - reinterpret_cast<uintptr_t>(dst)) & 63u);
    if (head) std::memcpy(dst, src, head);
    size_t off = head;
    for (; n - off >= 256; off += 256) {
        __m256i v[8];
        for (int j = 0; j < 8; ++j)
            v[j] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off + j * 32));
        for (int j = 0; j < 8; ++j)
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + off + j * 32), v[j]);
    }
    if (off < n) std::memcpy(dst + off, src + off, n - off);
    _mm_sfence();
}

// A single caller leases the helpers. They never use CUDA, and release
// both pointers before notifying the caller that the copy is complete.
template<int capacity>
class WorkerGroup {
    using Task = void (*)(void*) noexcept;
    static void copy(uint8_t* dst, const uint8_t* src, size_t bytes, int mode) {
        if (!src) secure_zero(dst, bytes);
        else if (mode == Cached) std::memcpy(dst, src, bytes);
        else stream_copy(dst, src, bytes);
    }
    struct alignas(64) Worker {
        enum State { Idle, Warm, Pending, Work, Stop };
        std::atomic<State> state{Idle};
        pthread_t thread{};
        pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
        pthread_cond_t changed = PTHREAD_COND_INITIALIZER;
        uint8_t* dst = nullptr;
        const uint8_t* src = nullptr;
        size_t bytes = 0;
        int mode = 0;
        Task task = nullptr;
        void* arg = nullptr;
        const pid_t owner = getpid();
        bool running = false;

        bool launch() {
            if (!running) running = pthread_create(&thread, nullptr, run, this) == 0;
            return running;
        }
        void publish(State s) {
            pthread_mutex_lock(&lock);
            state.store(s, std::memory_order_release);
            pthread_cond_signal(&changed);
            pthread_mutex_unlock(&lock);
        }
        State wait(State old, int polls = 16000) {
            // Bound polling between successive slots, then park until needed.
            for (int i = 0; i < polls; ++i) {
                const State now = state.load(std::memory_order_acquire);
                if (now != old) return now;
                _mm_pause();
            }
            pthread_mutex_lock(&lock);
            while (state.load(std::memory_order_acquire) == old)
                pthread_cond_wait(&changed, &lock);
            pthread_mutex_unlock(&lock);
            return state.load(std::memory_order_acquire);
        }
        static void* run(void* ptr) {
            auto& w = *static_cast<Worker*>(ptr);
            int polls = 16000;
            for (;;) {
                State now = w.wait(Idle, polls);
                if (now == Stop) break;
                if (now == Idle) continue; // The owner cancelled a pending task.
                if (now == Warm) {
                    // Extend the polling interval only for public table jobs.
                    polls = capacity > 4 ? 0 : 64000;
                    w.state.compare_exchange_strong(now, Idle, std::memory_order_acq_rel);
                    continue;
                }
                if (now == Pending) {
                    // Claim the task before reading any caller-owned pointers.
                    if (!w.state.compare_exchange_strong(now, Work, std::memory_order_acq_rel))
                        continue;
                    polls = capacity > 4 ? 0 : 64000;
                    w.task(w.arg);
                    w.arg = nullptr;
                    w.task = nullptr;
                } else {
                    polls = 16000;
                    copy(w.dst, w.src, w.bytes, w.mode);
                }
                w.src = nullptr;
                w.dst = nullptr;
                w.bytes = 0;
                w.publish(Idle);
            }
            return nullptr;
        }
        ~Worker() {
            if (getpid() != owner) return;
            if (running) {
                publish(Stop);
                pthread_join(thread, nullptr);
            }
            pthread_cond_destroy(&changed);
            pthread_mutex_destroy(&lock);
        }
    };
    static constexpr unsigned busy = 1, closing = 2;
    inline static std::atomic<unsigned> gate{0};
    struct Pool { Worker workers[capacity]; };
    struct Drain {
        pid_t owner;
        ~Drain() {
            if (owner != getpid()) return;
            gate.fetch_or(closing, std::memory_order_acq_rel);
            while (gate.load(std::memory_order_acquire) & busy) sched_yield();
        }
    };
    Pool* pool = nullptr;
    int available = 0;
public:
    enum { Streaming = 0, Cached = 2 };
    WorkerGroup() = default;
    WorkerGroup(const WorkerGroup&) = delete;
    WorkerGroup& operator=(const WorkerGroup&) = delete;

    bool claim(int n) {
        if (n <= 0 || n > capacity || pool) return false;
        static const pid_t owner = getpid();
        unsigned idle = 0;
        if (owner != getpid() || !gate.compare_exchange_strong(idle, busy, std::memory_order_acquire))
            return false;
        static Pool shared;
        static Drain drain{owner}; // Close admission before destroying any worker.
        pool = &shared;
        while (available < n && pool->workers[available].launch()) ++available;
        return available == n;
    }

    // Finish a worker's previous copy before submitting its next one.
    void start(int i, uint8_t* dst, const uint8_t* src, size_t n, int mode = Streaming) {
        auto& w = pool->workers[i];
        w.dst = dst;
        w.src = src;
        w.bytes = n;
        w.mode = mode;
        w.publish(Worker::Work);
    }
    // Wake idle helpers while the caller is preparing independent inputs.
    void wake() {
        for (int i = 0; i < available; ++i) pool->workers[i].publish(Worker::Warm);
    }
    // Use only for work the caller can complete itself. Keep the argument
    // alive until cancel_or_join() has excluded every worker.
    void submit_optional(int i, Task task, void* arg) {
        auto& w = pool->workers[i];
        w.task = task;
        w.arg = arg;
        w.publish(Worker::Pending);
    }
    void cancel_or_join() {
        for (int i = 0; i < available; ++i) {
            auto& w = pool->workers[i];
            auto pending = Worker::Pending;
            if (w.state.compare_exchange_strong(pending, Worker::Idle, std::memory_order_acq_rel)) {
                w.task = nullptr;
                w.arg = nullptr;
            } else if (pending == Worker::Work) {
                (void)w.wait(Worker::Work, 2048);
            }
        }
    }
    void finish(int i) { (void)pool->workers[i].wait(Worker::Work); }
    void finish_all() {
        for (int i = 0; i < available; ++i) finish(i);
    }
    void divide(uint8_t* dst, const uint8_t* src, size_t n, int mode = Streaming) {
        const size_t per = (n / (available + 1)) & ~size_t(63);
        if (!per) { copy(dst, src, n, mode); return; }
        for (int i = 0; i < available; ++i) {
            const size_t off = (i + 1) * per;
            start(i, dst + off, src ? src + off : nullptr, i + 1 < available ? per : n - off, mode);
        }
        copy(dst, src, per, mode);
        finish_all();
    }
    ~WorkerGroup() {
        if (!pool) return;
        cancel_or_join();
        gate.fetch_and(~busy, std::memory_order_release);
    }
};

using Team = WorkerGroup<4>;
} // namespace guomi::cuda_team
