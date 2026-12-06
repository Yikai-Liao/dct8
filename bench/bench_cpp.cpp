// SPDX-License-Identifier: MIT
// ============================================================================
// bench_cpp.cpp — Comprehensive W1-W8 Benchmark Suite
// Compares:
//   1. PulseGC (Unmodified `new`)  — Zero struct & zero call-site intrusion
//   2. PulseGC (Typed `pulse::make`) — Zero struct intrusion + compile-time NOSCAN
//   3. Microsoft mimalloc          — Official upstream microsoft/mimalloc (<mimalloc.h>)
//   4. Apple libmalloc             — macOS native std::malloc / std::free
// ============================================================================
#include "dct8/dct8.hpp"
#include <mimalloc.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;

static inline double elapsed_sec(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double>(t1 - t0).count();
}

// Steel-manned inline helpers calling official upstream Microsoft mimalloc fast paths
template <size_t kSize>
[[gnu::always_inline]] static inline void* real_mi_alloc() noexcept {
    if constexpr (kSize <= MI_SMALL_SIZE_MAX) {
        return ::mi_malloc_small(kSize);
    } else {
        return ::mi_malloc(kSize);
    }
}

template <size_t kSize>
[[gnu::always_inline]] static inline void real_mi_free(void* p) noexcept {
    ::mi_free_size(p, kSize);
}

static std::string mimalloc_label() {
    char buf[64];
#if MI_MALLOC_VERSION >= 10000
    std::snprintf(buf, sizeof(buf), "mimalloc v%d.%d.%d",
                  MI_MALLOC_VERSION / 10000,
                  (MI_MALLOC_VERSION / 100) % 100,
                  MI_MALLOC_VERSION % 100);
#else
    std::snprintf(buf, sizeof(buf), "mimalloc v%d.%d.%d",
                  MI_MALLOC_VERSION / 100,
                  (MI_MALLOC_VERSION / 10) % 10,
                  MI_MALLOC_VERSION % 10);
#endif
    return std::string(buf);
}

// ============================================================================
// Unmodified Plain C++20 Data Structures (0 base classes, 0 macros, raw T*)
// ============================================================================
struct TreeNode {
    int64_t   item;
    TreeNode* left;
    TreeNode* right;
};
static_assert(sizeof(TreeNode) == 24);

struct MsgPacket {
    int64_t    seq;
    int64_t    payload;
    MsgPacket* sub;
    int64_t    tag;
};
static_assert(sizeof(MsgPacket) == 32);

struct CycleNode {
    int64_t    val;
    CycleNode* prev;
    CycleNode* next;
    int64_t    slot;
};
static_assert(sizeof(CycleNode) == 32);

struct TermNode {
    int64_t   term_id;
    TermNode* next;
    int64_t   tf;
};
static_assert(sizeof(TermNode) == 24);

struct Embedding128 {
    float v[32]; // 128 bytes pure scalar -> kTypePtrMask == 0 (NOSCAN!)
};
static_assert(sizeof(Embedding128) == 128);

struct DocHeader {
    int64_t       doc_id;
    TermNode*     terms;
    Embedding128* emb;
    int64_t       flags;
};
static_assert(sizeof(DocHeader) == 32);

struct RaiiHandle {
    static inline std::atomic<int64_t> dtor_counter{0};
    int64_t   id;
    TreeNode* child;
    int64_t   pad;
    ~RaiiHandle() {
        dtor_counter.fetch_add(1, std::memory_order_relaxed);
    }
};
static_assert(sizeof(RaiiHandle) == 24);

// Prevent dead-code elimination
static std::atomic<int64_t> g_sink{0};

// ============================================================================
// Tree Helpers across Allocator Modes
// ============================================================================
// 1. Unmodified `new` (Zero-intrusion PulseGC via `pulse::guard`)
TreeNode* build_tree_raw_new(int depth, int64_t item) {
    if (depth == 0) return new TreeNode{item, nullptr, nullptr};
    TreeNode* l = build_tree_raw_new(depth - 1, item * 2 - 1);
    TreeNode* r = build_tree_raw_new(depth - 1, item * 2);
    return new TreeNode{item, l, r};
}

// 2. Typed `pulse::make<T>`
TreeNode* build_tree_pulse_make(int depth, int64_t item) {
    if (depth == 0) return pulse::make<TreeNode>(item, nullptr, nullptr);
    TreeNode* l = build_tree_pulse_make(depth - 1, item * 2 - 1);
    TreeNode* r = build_tree_pulse_make(depth - 1, item * 2);
    return pulse::make<TreeNode>(item, l, r);
}

// 3. Official Microsoft mimalloc (<mimalloc.h>)
TreeNode* build_tree_mi(int depth, int64_t item) {
    auto* mem = static_cast<TreeNode*>(real_mi_alloc<sizeof(TreeNode)>());
    if (depth == 0) return ::new (mem) TreeNode{item, nullptr, nullptr};
    TreeNode* l = build_tree_mi(depth - 1, item * 2 - 1);
    TreeNode* r = build_tree_mi(depth - 1, item * 2);
    return ::new (mem) TreeNode{item, l, r};
}

void free_tree_mi(TreeNode* n) noexcept {
    if (!n) return;
    free_tree_mi(n->left);
    free_tree_mi(n->right);
    real_mi_free<sizeof(TreeNode)>(n);
}

// 4. Apple System malloc/free
TreeNode* build_tree_sys(int depth, int64_t item) {
    auto* mem = static_cast<TreeNode*>(std::malloc(sizeof(TreeNode)));
    if (depth == 0) return ::new (mem) TreeNode{item, nullptr, nullptr};
    TreeNode* l = build_tree_sys(depth - 1, item * 2 - 1);
    TreeNode* r = build_tree_sys(depth - 1, item * 2);
    return ::new (mem) TreeNode{item, l, r};
}

void free_tree_sys(TreeNode* n) noexcept {
    if (!n) return;
    free_tree_sys(n->left);
    free_tree_sys(n->right);
    std::free(n);
}

int64_t check_tree(const TreeNode* n) noexcept {
    if (!n->left) return n->item;
    return n->item + check_tree(n->left) - check_tree(n->right);
}

struct BenchRow {
    std::string workload;
    std::string engine;
    double      sec;
    double      m_objs_per_sec;
    size_t      gc_cycles;
    double      avg_pause_us;
    double      max_pause_us;
};

static std::vector<BenchRow> g_results;

static void record_row(const char* wl, const char* eng, uint64_t total_objs, double sec,
                       size_t gcs = 0, double avg_us = 0.0, double max_us = 0.0) {
    const double mops = (total_objs / 1e6) / sec;
    g_results.push_back({wl, eng, sec, mops, gcs, avg_us, max_us});
    std::printf("  %-18s | %-24s | %7.3f s | %8.2f M objs/s | GCs: %4zu | Pause avg/max: %6.1f / %6.1f us\n",
                wl, eng, sec, mops, gcs, avg_us, max_us);
    std::fflush(stdout);
}

// ============================================================================
// W1: 8-Thread Ephemeral Request AST Burst (0% Escape, 16.38M 24B nodes)
// ============================================================================
void run_w1_ephemeral() {
    constexpr int kThreads = 8;
    constexpr int kReqsPerThread = 500;
    constexpr int kDepth = 11; // (2^12 - 1) = 4095 nodes/req
    constexpr uint64_t kNodesPerTree = (1ULL << (kDepth + 1)) - 1;
    constexpr uint64_t kTotalObjs = kThreads * kReqsPerThread * kNodesPerTree; // 16,380,000
    const std::string mi_name = mimalloc_label();

    std::printf("\n=== [W1] 8-Thread Ephemeral Request AST Burst (%llu objs, 0%% escape) ===\n",
                static_cast<unsigned long long>(kTotalObjs));

    // 1. PulseGC (Unmodified `new` + per-worker space zero-escape rewind)
    {
        auto t0 = Clock::now();
        std::vector<std::thread> ts;
        std::atomic<int64_t> sum{0};
        for (int t = 0; t < kThreads; ++t) {
            ts.emplace_back([&, t] {
                pulse::space local_gc({.arena_bytes = 256ULL << 20});
                int64_t acc = 0;
                for (int r = 0; r < kReqsPerThread; ++r) {
                    pulse::guard _(local_gc);
                    TreeNode* root = build_tree_raw_new(kDepth, r + t);
                    acc += check_tree(root);
                }
                sum.fetch_add(acc, std::memory_order_relaxed);
            });
        }
        for (auto& th : ts) th.join();
        g_sink.fetch_add(sum.load());
        record_row("W1_Ephemeral_8T", "PulseGC (raw new)", kTotalObjs, elapsed_sec(t0, Clock::now()));
    }

    // 2. PulseGC (Shared single space across all 8 threads with normal GC cycles!)
    {
        pulse::space shared_gc({.arena_bytes = 2ULL << 30});
        pulse::var<TreeNode> dummy_pin(shared_gc);
        shared_gc.run([&] { dummy_pin = new TreeNode{1, nullptr, nullptr}; });

        auto t0 = Clock::now();
        std::vector<std::thread> ts;
        std::atomic<int64_t> sum{0};
        for (int t = 0; t < kThreads; ++t) {
            ts.emplace_back([&, t] {
                pulse::guard _(shared_gc);
                int64_t acc = 0;
                for (int r = 0; r < kReqsPerThread; ++r) {
                    TreeNode* root = build_tree_raw_new(kDepth, r + t);
                    acc += check_tree(root);
                }
                sum.fetch_add(acc, std::memory_order_relaxed);
            });
        }
        for (auto& th : ts) th.join();
        g_sink.fetch_add(sum.load());
        auto st = shared_gc.get_stats();
        record_row("W1_Ephemeral_8T", "PulseGC (shared GC)", kTotalObjs, elapsed_sec(t0, Clock::now()),
                   st.collections,
                   st.collections ? (st.total_pause_ns / 1000.0 / st.collections) : 0.0,
                   st.max_pause_ns / 1000.0);
    }

    // 3. Official Microsoft mimalloc
    {
        ::mi_collect(true);
        auto t0 = Clock::now();
        std::vector<std::thread> ts;
        std::atomic<int64_t> sum{0};
        for (int t = 0; t < kThreads; ++t) {
            ts.emplace_back([&, t] {
                int64_t acc = 0;
                for (int r = 0; r < kReqsPerThread; ++r) {
                    TreeNode* root = build_tree_mi(kDepth, r + t);
                    acc += check_tree(root);
                    free_tree_mi(root);
                }
                sum.fetch_add(acc, std::memory_order_relaxed);
            });
        }
        for (auto& th : ts) th.join();
        g_sink.fetch_add(sum.load());
        record_row("W1_Ephemeral_8T", mi_name.c_str(), kTotalObjs, elapsed_sec(t0, Clock::now()));
    }

    // 4. Apple System libmalloc
    {
        auto t0 = Clock::now();
        std::vector<std::thread> ts;
        std::atomic<int64_t> sum{0};
        for (int t = 0; t < kThreads; ++t) {
            ts.emplace_back([&, t] {
                int64_t acc = 0;
                for (int r = 0; r < kReqsPerThread; ++r) {
                    TreeNode* root = build_tree_sys(kDepth, r + t);
                    acc += check_tree(root);
                    free_tree_sys(root);
                }
                sum.fetch_add(acc, std::memory_order_relaxed);
            });
        }
        for (auto& th : ts) th.join();
        g_sink.fetch_add(sum.load());
        record_row("W1_Ephemeral_8T", "Apple libmalloc", kTotalObjs, elapsed_sec(t0, Clock::now()));
    }
}

// ============================================================================
// W2: CLBG BinaryTrees with Pinned Depth-15 Resident Graph (1T & 8T)
// ============================================================================
void run_w2_binary_trees(int num_threads, const char* label) {
    constexpr int kResidentDepth = 15; // 65,535 live nodes pinned permanently
    constexpr int kChurnDepth    = 10; // 2,047 nodes/tree
    const int trees_per_thread   = (num_threads == 1) ? 4096 : 2048;
    const uint64_t resident_objs = (1ULL << (kResidentDepth + 1)) - 1;
    const uint64_t total_objs    = resident_objs +
        static_cast<uint64_t>(num_threads) * trees_per_thread * ((1ULL << (kChurnDepth + 1)) - 1);
    const std::string mi_name = mimalloc_label();

    std::printf("\n=== [%s] BinaryTrees (%dT, %llu objs, Resident Depth-15 Tree Pinned) ===\n",
                label, num_threads, static_cast<unsigned long long>(total_objs));

    // 1. PulseGC (Unmodified `new`!)
    {
        pulse::space gc({.arena_bytes = 2ULL << 30});
        pulse::var<TreeNode> long_lived(gc);
        auto t0 = Clock::now();
        gc.run([&] { long_lived = build_tree_raw_new(kResidentDepth, 42); });

        std::vector<std::thread> ts;
        std::atomic<int64_t> sum{0};
        for (int t = 0; t < num_threads; ++t) {
            ts.emplace_back([&, t] {
                pulse::guard _(gc);
                int64_t acc = 0;
                for (int i = 0; i < trees_per_thread; ++i) {
                    TreeNode* tmp = build_tree_raw_new(kChurnDepth, i + t);
                    acc += check_tree(tmp);
                }
                sum.fetch_add(acc, std::memory_order_relaxed);
            });
        }
        for (auto& th : ts) th.join();
        g_sink.fetch_add(sum.load() + check_tree(long_lived));
        auto st = gc.get_stats();
        record_row(label, "PulseGC (raw new)", total_objs, elapsed_sec(t0, Clock::now()),
                   st.collections,
                   st.collections ? (st.total_pause_ns / 1000.0 / st.collections) : 0.0,
                   st.max_pause_ns / 1000.0);
    }

    // 2. PulseGC (Typed `pulse::make<TreeNode>`)
    {
        pulse::space gc({.arena_bytes = 2ULL << 30});
        pulse::var<TreeNode> long_lived(gc);
        auto t0 = Clock::now();
        gc.run([&] { long_lived = build_tree_pulse_make(kResidentDepth, 42); });

        std::vector<std::thread> ts;
        std::atomic<int64_t> sum{0};
        for (int t = 0; t < num_threads; ++t) {
            ts.emplace_back([&, t] {
                pulse::guard _(gc);
                int64_t acc = 0;
                for (int i = 0; i < trees_per_thread; ++i) {
                    TreeNode* tmp = build_tree_pulse_make(kChurnDepth, i + t);
                    acc += check_tree(tmp);
                }
                sum.fetch_add(acc, std::memory_order_relaxed);
            });
        }
        for (auto& th : ts) th.join();
        g_sink.fetch_add(sum.load() + check_tree(long_lived));
        auto st = gc.get_stats();
        record_row(label, "PulseGC (pulse::make)", total_objs, elapsed_sec(t0, Clock::now()),
                   st.collections,
                   st.collections ? (st.total_pause_ns / 1000.0 / st.collections) : 0.0,
                   st.max_pause_ns / 1000.0);
    }

    // 3. Official Microsoft mimalloc
    {
        ::mi_collect(true);
        auto t0 = Clock::now();
        TreeNode* long_lived = build_tree_mi(kResidentDepth, 42);
        std::vector<std::thread> ts;
        std::atomic<int64_t> sum{0};
        for (int t = 0; t < num_threads; ++t) {
            ts.emplace_back([&, t] {
                int64_t acc = 0;
                for (int i = 0; i < trees_per_thread; ++i) {
                    TreeNode* tmp = build_tree_mi(kChurnDepth, i + t);
                    acc += check_tree(tmp);
                    free_tree_mi(tmp);
                }
                sum.fetch_add(acc, std::memory_order_relaxed);
            });
        }
        for (auto& th : ts) th.join();
        g_sink.fetch_add(sum.load() + check_tree(long_lived));
        free_tree_mi(long_lived);
        record_row(label, mi_name.c_str(), total_objs, elapsed_sec(t0, Clock::now()));
    }

    // 4. Apple libmalloc
    {
        auto t0 = Clock::now();
        TreeNode* long_lived = build_tree_sys(kResidentDepth, 42);
        std::vector<std::thread> ts;
        std::atomic<int64_t> sum{0};
        for (int t = 0; t < num_threads; ++t) {
            ts.emplace_back([&, t] {
                int64_t acc = 0;
                for (int i = 0; i < trees_per_thread; ++i) {
                    TreeNode* tmp = build_tree_sys(kChurnDepth, i + t);
                    acc += check_tree(tmp);
                    free_tree_sys(tmp);
                }
                sum.fetch_add(acc, std::memory_order_relaxed);
            });
        }
        for (auto& th : ts) th.join();
        g_sink.fetch_add(sum.load() + check_tree(long_lived));
        free_tree_sys(long_lived);
        record_row(label, "Apple libmalloc", total_objs, elapsed_sec(t0, Clock::now()));
    }
}

// ============================================================================
// W3: Cross-Thread Producer-Consumer Pipeline (4 Producers -> 4 Consumers)
// Exposes cross-thread `xthread_free` atomic CAS contention in manual allocators
// ============================================================================
struct MsgBatch {
    static constexpr size_t kBatch = 64;
    MsgPacket* items[kBatch];
};

struct alignas(64) FlatBatchRing {
    static constexpr size_t kCap = 128;
    static constexpr size_t kBatch = 64;
    MsgPacket** buf = nullptr;
    alignas(64) std::atomic<size_t> head{0};
    alignas(64) std::atomic<size_t> tail{0};
};

struct alignas(64) SpscBatchRing {
    static constexpr size_t kCap = 128;
    MsgBatch slots[kCap]{};
    alignas(64) std::atomic<size_t> head{0};
    alignas(64) std::atomic<size_t> tail{0};
};

void run_w3_cross_thread() {
    constexpr int kPairs = 4; // 4 Producers + 4 Consumers = 8 threads
    constexpr size_t kMsgsPerPair = 2'000'000; // 2 objects per msg = 4M objs/pair = 16M objs total!
    constexpr size_t kBatchesPerPair = kMsgsPerPair / MsgBatch::kBatch;
    constexpr uint64_t kTotalObjs = kPairs * kMsgsPerPair * 2;
    const std::string mi_name = mimalloc_label();

    std::printf("\n=== [W3] Cross-Thread Producer->Consumer (4P->4C, 64-Batch, %llu 32B objs) ===\n",
                static_cast<unsigned long long>(kTotalObjs));

    // 1. PulseGC (Unmodified `new`, shared space, 0 cross-thread free cost!)
    {
        pulse::space gc({.arena_bytes = 2ULL << 30});
        std::vector<pulse::var<MsgPacket*>> ring_roots;
        ring_roots.reserve(kPairs);
        FlatBatchRing frings[kPairs];
        gc.run([&] {
            for (int p = 0; p < kPairs; ++p) {
                frings[p].buf = new MsgPacket*[FlatBatchRing::kCap * FlatBatchRing::kBatch]();
                ring_roots.emplace_back(gc, frings[p].buf);
            }
        });

        auto t0 = Clock::now();
        std::vector<std::thread> ts;
        std::atomic<int64_t> sum{0};
        for (int p = 0; p < kPairs; ++p) {
            ts.emplace_back([&, p] {
                pulse::guard _(gc);
                auto& r = frings[p];
                MsgPacket* local_batch[FlatBatchRing::kBatch];
                for (size_t b = 0; b < kBatchesPerPair; ++b) {
                    for (size_t k = 0; k < FlatBatchRing::kBatch; ++k) {
                        const int64_t seq = static_cast<int64_t>(b * FlatBatchRing::kBatch + k);
                        auto* sub = new MsgPacket{seq, 1, nullptr, p};
                        local_batch[k] = new MsgPacket{seq, 2, sub, p};
                    }
                    size_t h = r.head.load(std::memory_order_relaxed);
                    while (h - r.tail.load(std::memory_order_acquire) >= FlatBatchRing::kCap - 1) {
                        pulse::poll();
                        std::this_thread::yield();
                    }
                    MsgPacket** dst = r.buf + ((h & (FlatBatchRing::kCap - 1)) * FlatBatchRing::kBatch);
                    std::memcpy(dst, local_batch, sizeof(local_batch));
                    r.head.store(h + 1, std::memory_order_release);
                }
            });
            ts.emplace_back([&, p] {
                pulse::guard _(gc);
                auto& r = frings[p];
                int64_t acc = 0;
                MsgPacket* local_batch[FlatBatchRing::kBatch];
                for (size_t b = 0; b < kBatchesPerPair; ++b) {
                    size_t t = r.tail.load(std::memory_order_relaxed);
                    while (r.head.load(std::memory_order_acquire) == t) {
                        pulse::poll();
                        std::this_thread::yield();
                    }
                    MsgPacket** src = r.buf + ((t & (FlatBatchRing::kCap - 1)) * FlatBatchRing::kBatch);
                    std::memcpy(local_batch, src, sizeof(local_batch));
                    std::memset(src, 0, sizeof(local_batch));
                    r.tail.store(t + 1, std::memory_order_release);
                    for (size_t k = 0; k < FlatBatchRing::kBatch; ++k) {
                        acc += local_batch[k]->payload + local_batch[k]->sub->payload;
                    }
                    if ((b & 63) == 0) pulse::poll();
                }
                sum.fetch_add(acc, std::memory_order_relaxed);
            });
        }
        for (auto& th : ts) th.join();
        g_sink.fetch_add(sum.load());
        auto st = gc.get_stats();
        record_row("W3_CrossThread_8T", "PulseGC (raw new)", kTotalObjs, elapsed_sec(t0, Clock::now()),
                   st.collections,
                   st.collections ? (st.total_pause_ns / 1000.0 / st.collections) : 0.0,
                   st.max_pause_ns / 1000.0);
    }

    // 2. Official Microsoft mimalloc (64-Batch, Consumer calls mi_free_size across threads!)
    {
        ::mi_collect(true);
        SpscBatchRing rings[kPairs];
        auto t0 = Clock::now();
        std::vector<std::thread> ts;
        std::atomic<int64_t> sum{0};
        for (int p = 0; p < kPairs; ++p) {
            ts.emplace_back([&, p] {
                auto& r = rings[p];
                MsgPacket* local_batch[MsgBatch::kBatch];
                for (size_t b = 0; b < kBatchesPerPair; ++b) {
                    for (size_t k = 0; k < MsgBatch::kBatch; ++k) {
                        const int64_t seq = static_cast<int64_t>(b * MsgBatch::kBatch + k);
                        auto* sub = ::new (real_mi_alloc<sizeof(MsgPacket)>())
                            MsgPacket{seq, 1, nullptr, p};
                        local_batch[k] = ::new (real_mi_alloc<sizeof(MsgPacket)>())
                            MsgPacket{seq, 2, sub, p};
                    }
                    size_t h = r.head.load(std::memory_order_relaxed);
                    while (h - r.tail.load(std::memory_order_acquire) >= SpscBatchRing::kCap - 1) {
                        std::this_thread::yield();
                    }
                    std::memcpy(r.slots[h & (SpscBatchRing::kCap - 1)].items, local_batch, sizeof(local_batch));
                    r.head.store(h + 1, std::memory_order_release);
                }
            });
            ts.emplace_back([&, p] {
                auto& r = rings[p];
                int64_t acc = 0;
                MsgPacket* local_batch[MsgBatch::kBatch];
                for (size_t b = 0; b < kBatchesPerPair; ++b) {
                    size_t t = r.tail.load(std::memory_order_relaxed);
                    while (r.head.load(std::memory_order_acquire) == t) {
                        std::this_thread::yield();
                    }
                    std::memcpy(local_batch, r.slots[t & (SpscBatchRing::kCap - 1)].items, sizeof(local_batch));
                    r.tail.store(t + 1, std::memory_order_release);
                    for (size_t k = 0; k < MsgBatch::kBatch; ++k) {
                        MsgPacket* pkt = local_batch[k];
                        acc += pkt->payload + pkt->sub->payload;
                        real_mi_free<sizeof(MsgPacket)>(pkt->sub);
                        real_mi_free<sizeof(MsgPacket)>(pkt);
                    }
                }
                sum.fetch_add(acc, std::memory_order_relaxed);
            });
        }
        for (auto& th : ts) th.join();
        g_sink.fetch_add(sum.load());
        record_row("W3_CrossThread_8T", mi_name.c_str(), kTotalObjs, elapsed_sec(t0, Clock::now()));
    }

    // 3. Apple libmalloc (64-Batch)
    {
        SpscBatchRing rings[kPairs];
        auto t0 = Clock::now();
        std::vector<std::thread> ts;
        std::atomic<int64_t> sum{0};
        for (int p = 0; p < kPairs; ++p) {
            ts.emplace_back([&, p] {
                auto& r = rings[p];
                MsgPacket* local_batch[MsgBatch::kBatch];
                for (size_t b = 0; b < kBatchesPerPair; ++b) {
                    for (size_t k = 0; k < MsgBatch::kBatch; ++k) {
                        const int64_t seq = static_cast<int64_t>(b * MsgBatch::kBatch + k);
                        auto* sub = ::new (std::malloc(sizeof(MsgPacket)))
                            MsgPacket{seq, 1, nullptr, p};
                        local_batch[k] = ::new (std::malloc(sizeof(MsgPacket)))
                            MsgPacket{seq, 2, sub, p};
                    }
                    size_t h = r.head.load(std::memory_order_relaxed);
                    while (h - r.tail.load(std::memory_order_acquire) >= SpscBatchRing::kCap - 1) {
                        std::this_thread::yield();
                    }
                    std::memcpy(r.slots[h & (SpscBatchRing::kCap - 1)].items, local_batch, sizeof(local_batch));
                    r.head.store(h + 1, std::memory_order_release);
                }
            });
            ts.emplace_back([&, p] {
                auto& r = rings[p];
                int64_t acc = 0;
                MsgPacket* local_batch[MsgBatch::kBatch];
                for (size_t b = 0; b < kBatchesPerPair; ++b) {
                    size_t t = r.tail.load(std::memory_order_relaxed);
                    while (r.head.load(std::memory_order_acquire) == t) {
                        std::this_thread::yield();
                    }
                    std::memcpy(local_batch, r.slots[t & (SpscBatchRing::kCap - 1)].items, sizeof(local_batch));
                    r.tail.store(t + 1, std::memory_order_release);
                    for (size_t k = 0; k < MsgBatch::kBatch; ++k) {
                        MsgPacket* pkt = local_batch[k];
                        acc += pkt->payload + pkt->sub->payload;
                        std::free(pkt->sub);
                        std::free(pkt);
                    }
                }
                sum.fetch_add(acc, std::memory_order_relaxed);
            });
        }
        for (auto& th : ts) th.join();
        g_sink.fetch_add(sum.load());
        record_row("W3_CrossThread_8T", "Apple libmalloc", kTotalObjs, elapsed_sec(t0, Clock::now()));
    }
}

// ============================================================================
// W4: High-Survival Cyclic Sliding-Window Cache (8T, 262K Live Cyclic Nodes!)
// ============================================================================
void run_w4_cyclic_cache() {
    constexpr int kThreads = 8;
    constexpr size_t kWindow = 16384; // 16384 pairs * 2 * 8T = 262,144 permanently live cyclic objects
    constexpr size_t kStepsPerThread = 1'000'000; // 2M objs/thread = 16M cyclic objects
    constexpr uint64_t kTotalObjs = kThreads * kStepsPerThread * 2;
    const std::string mi_name = mimalloc_label();

    std::printf("\n=== [W4] High-Survival Cyclic Graph Window (8T, 262K live cyclic objs, %llu total) ===\n",
                static_cast<unsigned long long>(kTotalObjs));

    // 1. PulseGC (Unmodified `new` + standard `std::vector<CycleNode*>`!)
    {
        pulse::space gc({.arena_bytes = 2ULL << 30});
        auto t0 = Clock::now();
        std::vector<std::thread> ts;
        std::atomic<int64_t> sum{0};
        for (int t = 0; t < kThreads; ++t) {
            ts.emplace_back([&, t] {
                pulse::guard _(gc);
                std::vector<CycleNode*> win(kWindow, nullptr);
                for (size_t i = 0; i < kStepsPerThread; ++i) {
                    auto* a = new CycleNode{static_cast<int64_t>(i), nullptr, nullptr, t};
                    auto* b = new CycleNode{static_cast<int64_t>(i + 1), a, nullptr, t};
                    a->next = b; // True bidirectional cycle!
                    win[i & (kWindow - 1)] = a;
                }
                int64_t acc = 0;
                for (auto* p : win) if (p) acc += p->val + p->next->val;
                sum.fetch_add(acc, std::memory_order_relaxed);
            });
        }
        for (auto& th : ts) th.join();
        g_sink.fetch_add(sum.load());
        auto st = gc.get_stats();
        record_row("W4_CyclicCache_8T", "PulseGC (raw new)", kTotalObjs, elapsed_sec(t0, Clock::now()),
                   st.collections,
                   st.collections ? (st.total_pause_ns / 1000.0 / st.collections) : 0.0,
                   st.max_pause_ns / 1000.0);
    }

    // 2. Official Microsoft mimalloc (Must manually break cycles & free old pair on eviction)
    {
        ::mi_collect(true);
        auto t0 = Clock::now();
        std::vector<std::thread> ts;
        std::atomic<int64_t> sum{0};
        for (int t = 0; t < kThreads; ++t) {
            ts.emplace_back([&, t] {
                std::vector<CycleNode*> win(kWindow, nullptr);
                for (size_t i = 0; i < kStepsPerThread; ++i) {
                    const size_t slot = i & (kWindow - 1);
                    if (CycleNode* old = win[slot]) {
                        real_mi_free<sizeof(CycleNode)>(old->next);
                        real_mi_free<sizeof(CycleNode)>(old);
                    }
                    auto* a = ::new (real_mi_alloc<sizeof(CycleNode)>())
                        CycleNode{static_cast<int64_t>(i), nullptr, nullptr, t};
                    auto* b = ::new (real_mi_alloc<sizeof(CycleNode)>())
                        CycleNode{static_cast<int64_t>(i + 1), a, nullptr, t};
                    a->next = b;
                    win[slot] = a;
                }
                int64_t acc = 0;
                for (auto* p : win) {
                    if (p) {
                        acc += p->val + p->next->val;
                        real_mi_free<sizeof(CycleNode)>(p->next);
                        real_mi_free<sizeof(CycleNode)>(p);
                    }
                }
                sum.fetch_add(acc, std::memory_order_relaxed);
            });
        }
        for (auto& th : ts) th.join();
        g_sink.fetch_add(sum.load());
        record_row("W4_CyclicCache_8T", mi_name.c_str(), kTotalObjs, elapsed_sec(t0, Clock::now()));
    }

    // 3. Apple libmalloc
    {
        auto t0 = Clock::now();
        std::vector<std::thread> ts;
        std::atomic<int64_t> sum{0};
        for (int t = 0; t < kThreads; ++t) {
            ts.emplace_back([&, t] {
                std::vector<CycleNode*> win(kWindow, nullptr);
                for (size_t i = 0; i < kStepsPerThread; ++i) {
                    const size_t slot = i & (kWindow - 1);
                    if (CycleNode* old = win[slot]) {
                        std::free(old->next);
                        std::free(old);
                    }
                    auto* a = ::new (std::malloc(sizeof(CycleNode)))
                        CycleNode{static_cast<int64_t>(i), nullptr, nullptr, t};
                    auto* b = ::new (std::malloc(sizeof(CycleNode)))
                        CycleNode{static_cast<int64_t>(i + 1), a, nullptr, t};
                    a->next = b;
                    win[slot] = a;
                }
                int64_t acc = 0;
                for (auto* p : win) {
                    if (p) {
                        acc += p->val + p->next->val;
                        std::free(p->next);
                        std::free(p);
                    }
                }
                sum.fetch_add(acc, std::memory_order_relaxed);
            });
        }
        for (auto& th : ts) th.join();
        g_sink.fetch_add(sum.load());
        record_row("W4_CyclicCache_8T", "Apple libmalloc", kTotalObjs, elapsed_sec(t0, Clock::now()));
    }
}

// ============================================================================
// W5: Heterogeneous Mixed Sizes (24B + 32B + 128B Scalar NOSCAN Embedding, 8T)
// ============================================================================
void run_w5_heterogeneous() {
    constexpr int kThreads = 8;
    constexpr size_t kDocsPerThread = 400'000; // 4 allocs/doc = 1.6M objs/thread = 12.8M mixed objs
    constexpr size_t kWindow = 2048;
    constexpr uint64_t kTotalObjs = kThreads * kDocsPerThread * 4;
    const std::string mi_name = mimalloc_label();

    std::printf("\n=== [W5] Heterogeneous Mixed Sizes + 128B Scalar Embedding (8T, %llu objs) ===\n",
                static_cast<unsigned long long>(kTotalObjs));

    // 1. PulseGC (Unmodified `new`)
    {
        pulse::space gc({.arena_bytes = 2ULL << 30});
        auto t0 = Clock::now();
        std::vector<std::thread> ts;
        std::atomic<int64_t> sum{0};
        for (int t = 0; t < kThreads; ++t) {
            ts.emplace_back([&, t] {
                pulse::guard _(gc);
                std::vector<DocHeader*> win(kWindow, nullptr);
                for (size_t i = 0; i < kDocsPerThread; ++i) {
                    auto* t1  = new TermNode{static_cast<int64_t>(i), nullptr, 1};
                    auto* t2  = new TermNode{static_cast<int64_t>(i + 1), t1, 2};
                    auto* emb = new Embedding128{};
                    emb->v[0] = static_cast<float>(i & 255);
                    auto* doc = new DocHeader{static_cast<int64_t>(i), t2, emb, t};
                    win[i & (kWindow - 1)] = doc;
                }
                int64_t acc = 0;
                for (auto* d : win) if (d) acc += d->terms->tf + static_cast<int64_t>(d->emb->v[0]);
                sum.fetch_add(acc, std::memory_order_relaxed);
            });
        }
        for (auto& th : ts) th.join();
        g_sink.fetch_add(sum.load());
        auto st = gc.get_stats();
        record_row("W5_HeteroNOSCAN_8T", "PulseGC (raw new)", kTotalObjs, elapsed_sec(t0, Clock::now()),
                   st.collections,
                   st.collections ? (st.total_pause_ns / 1000.0 / st.collections) : 0.0,
                   st.max_pause_ns / 1000.0);
    }

    // 2. PulseGC (Typed `pulse::make` -> routes 128B Embedding128 to zero-scan NOSCAN blocks!)
    {
        pulse::space gc({.arena_bytes = 2ULL << 30});
        auto t0 = Clock::now();
        std::vector<std::thread> ts;
        std::atomic<int64_t> sum{0};
        for (int t = 0; t < kThreads; ++t) {
            ts.emplace_back([&, t] {
                pulse::guard _(gc);
                std::vector<DocHeader*> win(kWindow, nullptr);
                for (size_t i = 0; i < kDocsPerThread; ++i) {
                    auto* t1  = pulse::make<TermNode>(static_cast<int64_t>(i), nullptr, 1);
                    auto* t2  = pulse::make<TermNode>(static_cast<int64_t>(i + 1), t1, 2);
                    auto* emb = pulse::make<Embedding128>();
                    emb->v[0] = static_cast<float>(i & 255);
                    auto* doc = pulse::make<DocHeader>(static_cast<int64_t>(i), t2, emb, t);
                    win[i & (kWindow - 1)] = doc;
                }
                int64_t acc = 0;
                for (auto* d : win) if (d) acc += d->terms->tf + static_cast<int64_t>(d->emb->v[0]);
                sum.fetch_add(acc, std::memory_order_relaxed);
            });
        }
        for (auto& th : ts) th.join();
        g_sink.fetch_add(sum.load());
        auto st = gc.get_stats();
        record_row("W5_HeteroNOSCAN_8T", "PulseGC (pulse::make)", kTotalObjs, elapsed_sec(t0, Clock::now()),
                   st.collections,
                   st.collections ? (st.total_pause_ns / 1000.0 / st.collections) : 0.0,
                   st.max_pause_ns / 1000.0);
    }

    // 3. Official Microsoft mimalloc
    {
        ::mi_collect(true);
        auto t0 = Clock::now();
        std::vector<std::thread> ts;
        std::atomic<int64_t> sum{0};
        for (int t = 0; t < kThreads; ++t) {
            ts.emplace_back([&, t] {
                std::vector<DocHeader*> win(kWindow, nullptr);
                for (size_t i = 0; i < kDocsPerThread; ++i) {
                    const size_t slot = i & (kWindow - 1);
                    if (DocHeader* old = win[slot]) {
                        real_mi_free<sizeof(TermNode)>(old->terms->next);
                        real_mi_free<sizeof(TermNode)>(old->terms);
                        real_mi_free<sizeof(Embedding128)>(old->emb);
                        real_mi_free<sizeof(DocHeader)>(old);
                    }
                    auto* t1  = ::new (real_mi_alloc<sizeof(TermNode)>()) TermNode{static_cast<int64_t>(i), nullptr, 1};
                    auto* t2  = ::new (real_mi_alloc<sizeof(TermNode)>()) TermNode{static_cast<int64_t>(i + 1), t1, 2};
                    auto* emb = ::new (real_mi_alloc<sizeof(Embedding128)>()) Embedding128{};
                    emb->v[0] = static_cast<float>(i & 255);
                    auto* doc = ::new (real_mi_alloc<sizeof(DocHeader)>()) DocHeader{static_cast<int64_t>(i), t2, emb, t};
                    win[slot] = doc;
                }
                int64_t acc = 0;
                for (auto* d : win) {
                    if (d) {
                        acc += d->terms->tf + static_cast<int64_t>(d->emb->v[0]);
                        real_mi_free<sizeof(TermNode)>(d->terms->next);
                        real_mi_free<sizeof(TermNode)>(d->terms);
                        real_mi_free<sizeof(Embedding128)>(d->emb);
                        real_mi_free<sizeof(DocHeader)>(d);
                    }
                }
                sum.fetch_add(acc, std::memory_order_relaxed);
            });
        }
        for (auto& th : ts) th.join();
        g_sink.fetch_add(sum.load());
        record_row("W5_HeteroNOSCAN_8T", mi_name.c_str(), kTotalObjs, elapsed_sec(t0, Clock::now()));
    }

    // 4. Apple libmalloc
    {
        auto t0 = Clock::now();
        std::vector<std::thread> ts;
        std::atomic<int64_t> sum{0};
        for (int t = 0; t < kThreads; ++t) {
            ts.emplace_back([&, t] {
                std::vector<DocHeader*> win(kWindow, nullptr);
                for (size_t i = 0; i < kDocsPerThread; ++i) {
                    const size_t slot = i & (kWindow - 1);
                    if (DocHeader* old = win[slot]) {
                        std::free(old->terms->next);
                        std::free(old->terms);
                        std::free(old->emb);
                        std::free(old);
                    }
                    auto* t1  = ::new (std::malloc(sizeof(TermNode))) TermNode{static_cast<int64_t>(i), nullptr, 1};
                    auto* t2  = ::new (std::malloc(sizeof(TermNode))) TermNode{static_cast<int64_t>(i + 1), t1, 2};
                    auto* emb = ::new (std::malloc(sizeof(Embedding128))) Embedding128{};
                    emb->v[0] = static_cast<float>(i & 255);
                    auto* doc = ::new (std::malloc(sizeof(DocHeader))) DocHeader{static_cast<int64_t>(i), t2, emb, t};
                    win[slot] = doc;
                }
                int64_t acc = 0;
                for (auto* d : win) {
                    if (d) {
                        acc += d->terms->tf + static_cast<int64_t>(d->emb->v[0]);
                        std::free(d->terms->next);
                        std::free(d->terms);
                        std::free(d->emb);
                        std::free(d);
                    }
                }
                sum.fetch_add(acc, std::memory_order_relaxed);
            });
        }
        for (auto& th : ts) th.join();
        g_sink.fetch_add(sum.load());
        record_row("W5_HeteroNOSCAN_8T", "Apple libmalloc", kTotalObjs, elapsed_sec(t0, Clock::now()));
    }
}

// ============================================================================
// W6: RAII Non-Trivial Destructor / Cleanup Mix (8T, 10% Finalized Objects)
// ============================================================================
void run_w6_raii_mix() {
    constexpr int kThreads = 8;
    constexpr size_t kIters = 1'500'000;
    constexpr uint64_t kTotalObjs = kThreads * kIters;

    std::printf("\n=== [W6] RAII Destructor / Finalizer Mix (8T, 10%% ~T() objects, %llu objs) ===\n",
                static_cast<unsigned long long>(kTotalObjs));

    RaiiHandle::dtor_counter.store(0);
    auto t0 = Clock::now();
    {
        pulse::space gc({.arena_bytes = 2ULL << 30});
        std::vector<std::thread> ts;
        std::atomic<int64_t> sum{0};
        for (int t = 0; t < kThreads; ++t) {
            ts.emplace_back([&, t] {
                pulse::guard _(gc);
                int64_t acc = 0;
                TreeNode* last = new TreeNode{t, nullptr, nullptr};
                for (size_t i = 0; i < kIters; ++i) {
                    if ((i % 10) == 0) {
                        auto* h = pulse::make<RaiiHandle>(static_cast<int64_t>(i), last, 0);
                        acc += h->id;
                    } else {
                        last = new TreeNode{static_cast<int64_t>(i), last->left, nullptr};
                        acc += last->item;
                    }
                }
                sum.fetch_add(acc, std::memory_order_relaxed);
            });
        }
        for (auto& th : ts) th.join();
        g_sink.fetch_add(sum.load());
        auto st = gc.get_stats();
        record_row("W6_RAII_Mix_8T", "PulseGC (RAII ~T)", kTotalObjs, elapsed_sec(t0, Clock::now()),
                   st.collections,
                   st.collections ? (st.total_pause_ns / 1000.0 / st.collections) : 0.0,
                   st.max_pause_ns / 1000.0);
    }
    std::printf("  [Verified] RAII ~T() exact executions: %lld / %llu\n",
                static_cast<long long>(RaiiHandle::dtor_counter.load()),
                static_cast<unsigned long long>((kIters / 10) * kThreads));
}

// ============================================================================
// W7: Hard Real-Time Unmanaged Thread Isolation Jitter Test
// 6 Heavy GC Threads + 2 Bare-Metal Real-Time DSP/HFT Compute Threads
// ============================================================================
void run_w7_realtime_isolation() {
    std::printf("\n=== [W7] Hard Real-Time Unmanaged Thread Isolation (6 GC Workers + 2 RT Threads) ===\n");

    pulse::space gc({.arena_bytes = 2ULL << 30, .collect_bytes = 8ULL << 20}); // Frequent GC cycles!
    std::atomic<bool> stop{false};

    std::vector<uint64_t> rt_samples[2];
    rt_samples[0].reserve(250'000);
    rt_samples[1].reserve(250'000);

    std::thread rt_threads[2];
    for (int r = 0; r < 2; ++r) {
        rt_threads[r] = std::thread([&, r] {
            double state = 1.0 + r;
            while (!stop.load(std::memory_order_relaxed)) {
                const auto t0 = Clock::now();
                for (int k = 0; k < 2000; ++k) {
                    state = state * 0.999999 + 0.000001 * k;
                }
                asm volatile("" : "+r"(state));
                const auto dt = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count());
                rt_samples[r].push_back(dt);
            }
            g_sink.fetch_add(static_cast<int64_t>(state));
        });
    }

    std::vector<std::thread> gc_workers;
    for (int t = 0; t < 6; ++t) {
        gc_workers.emplace_back([&, t] {
            pulse::guard _(gc);
            std::vector<CycleNode*> win(8192, nullptr);
            for (size_t i = 0; i < 600'000; ++i) {
                auto* a = new CycleNode{static_cast<int64_t>(i), nullptr, nullptr, t};
                auto* b = new CycleNode{static_cast<int64_t>(i + 1), a, nullptr, t};
                a->next = b;
                win[i & 8191] = a;
            }
        });
    }
    for (auto& w : gc_workers) w.join();
    stop.store(true, std::memory_order_relaxed);
    rt_threads[0].join();
    rt_threads[1].join();

    std::vector<uint64_t> all_samples = std::move(rt_samples[0]);
    all_samples.insert(all_samples.end(), rt_samples[1].begin(), rt_samples[1].end());
    std::sort(all_samples.begin(), all_samples.end());

    auto pct = [&](double p) -> double {
        if (all_samples.empty()) return 0.0;
        size_t idx = static_cast<size_t>(p * (all_samples.size() - 1));
        return all_samples[idx] / 1000.0; // microseconds
    };

    auto st = gc.get_stats();
    std::printf("  PulseGC Cycles Triggered During RT Window : %zu (Avg GC Pause: %.1f us)\n",
                st.collections,
                st.collections ? (st.total_pause_ns / 1000.0 / st.collections) : 0.0);
    std::printf("  Unmanaged RT Thread Tick Latency (%zu ticks) -> P50: %.2f us | P99: %.2f us | P99.9: %.2f us | P99.99: %.2f us | Max: %.2f us\n",
                all_samples.size(), pct(0.50), pct(0.99), pct(0.999), pct(0.9999), pct(1.0));
}

// ============================================================================
// W8: Multi-Parent Shared DAG + Cyclic Equivalence e-Graph IR Pass (8T, 39.32M)
// ============================================================================
struct DagNode {
    int64_t  op_hash;
    DagNode* in0;
    DagNode* in1;
    DagNode* equiv;
};
static_assert(sizeof(DagNode) == 32);

struct DagNodeSp {
    int64_t                     op_hash;
    std::shared_ptr<DagNodeSp>  in0;
    std::shared_ptr<DagNodeSp>  in1;
    std::shared_ptr<DagNodeSp>  equiv;
};

struct FlatPtrVisitedSet {
    static constexpr size_t kCap  = 16384; // 2x load factor for 8,192 nodes
    static constexpr size_t kMask = kCap - 1;
    const DagNode* keys[kCap]{};
    uint32_t       epochs[kCap]{};
    uint32_t       cur_epoch = 1;

    void reset() noexcept {
        if (++cur_epoch == 0) {
            std::memset(epochs, 0, sizeof(epochs));
            cur_epoch = 1;
        }
    }

    bool insert(const DagNode* p) noexcept {
        const uintptr_t v = reinterpret_cast<uintptr_t>(p);
        size_t idx = ((v >> 5) ^ (v >> 14) ^ (v >> 23)) & kMask;
        for (;;) {
            if (epochs[idx] != cur_epoch) {
                epochs[idx] = cur_epoch;
                keys[idx]   = p;
                return true;
            }
            if (keys[idx] == p) return false;
            idx = (idx + 1) & kMask;
        }
    }
};

static inline int64_t eval_dag_roots(DagNode* const* roots) noexcept {
    int64_t acc = 0;
    for (int r = 0; r < 8; ++r) {
        const DagNode* cur = roots[r];
        for (int step = 0; step < 24 && cur != nullptr; ++step) {
            acc ^= cur->op_hash + step;
            cur = ((step & 3) == 0 && cur->equiv) ? cur->equiv
                : ((step & 1) ? cur->in1 : cur->in0);
        }
    }
    return acc;
}

void run_w8_complex_dag() {
    constexpr int kThreads         = 8;
    constexpr int kPassesPerThread = 600;
    constexpr int kNodesPerPass    = 8192; // 256 KiB IR DAG per pass (>128 KiB L1D)
    constexpr uint64_t kTotalObjs  = static_cast<uint64_t>(kThreads) * kPassesPerThread * kNodesPerPass; // 39,321,600
    const std::string mi_dedup_name = mimalloc_label() + " (Dedup)";
    const std::string mi_sp_name    = mimalloc_label() + " (shared_ptr)";

    std::printf("\n=== [W8] Shared Multi-Parent Cyclic e-Graph / IR DAG (8T, %llu 32B nodes) ===\n",
                static_cast<unsigned long long>(kTotalObjs));

    // 1. PulseGC (Unmodified `new DagNode{...}` inside `pulse::guard`)
    {
        auto t0 = Clock::now();
        std::vector<std::thread> ts;
        std::atomic<int64_t> sum{0};
        for (int t = 0; t < kThreads; ++t) {
            ts.emplace_back([&, t] {
                pulse::space local_gc({.arena_bytes = 128ULL << 20});
                DagNode* ssa[512]{};
                int64_t acc = 0;
                for (int p = 0; p < kPassesPerThread; ++p) {
                    pulse::guard _(local_gc);
                    DagNode* prev = nullptr;
                    for (int i = 0; i < kNodesPerPass; ++i) {
                        DagNode* p0 = prev;
                        DagNode* p1 = (i >= 16) ? ssa[((static_cast<uint32_t>(i) * 2654435761U) >> 23) & (i < 512 ? 15 : 511)] : prev;
                        auto* n = new DagNode{static_cast<int64_t>(i ^ p ^ t), p0, p1, nullptr};
                        if (i >= 16 && (i & 3) == 3) {
                            DagNode* a = ssa[((static_cast<uint32_t>(i) * 2246822519U) >> 23) & (i < 512 ? 15 : 511)];
                            DagNode* b = ssa[(i - 2) & 511];
                            a->equiv = b;
                            b->equiv = n;
                            n->equiv = a;
                        }
                        ssa[i & 511] = n;
                        prev = n;
                    }
                    DagNode* roots[8];
                    for (int r = 0; r < 8; ++r) roots[r] = ssa[(kNodesPerPass - 1 - r) & 511];
                    acc += eval_dag_roots(roots);
                }
                sum.fetch_add(acc, std::memory_order_relaxed);
            });
        }
        for (auto& th : ts) th.join();
        g_sink.fetch_add(sum.load());
        record_row("W8_ComplexDAG_8T", "PulseGC (raw new)", kTotalObjs, elapsed_sec(t0, Clock::now()));
    }

    // 2. Official Microsoft mimalloc (Steel-manned Flat Open-Addressed Hash Visited-Set Deduplicated Free)
    {
        ::mi_collect(true);
        auto t0 = Clock::now();
        std::vector<std::thread> ts;
        std::atomic<int64_t> sum{0};
        for (int t = 0; t < kThreads; ++t) {
            ts.emplace_back([&, t] {
                auto visited = std::make_unique<FlatPtrVisitedSet>();
                std::vector<DagNode*> stack;
                stack.reserve(kNodesPerPass);
                DagNode* ssa[512]{};
                int64_t acc = 0;
                for (int p = 0; p < kPassesPerThread; ++p) {
                    DagNode* prev = nullptr;
                    for (int i = 0; i < kNodesPerPass; ++i) {
                        DagNode* p0 = prev;
                        DagNode* p1 = (i >= 16) ? ssa[((static_cast<uint32_t>(i) * 2654435761U) >> 23) & (i < 512 ? 15 : 511)] : prev;
                        auto* n = ::new (real_mi_alloc<sizeof(DagNode)>())
                            DagNode{static_cast<int64_t>(i ^ p ^ t), p0, p1, nullptr};
                        if (i >= 16 && (i & 3) == 3) {
                            DagNode* a = ssa[((static_cast<uint32_t>(i) * 2246822519U) >> 23) & (i < 512 ? 15 : 511)];
                            DagNode* b = ssa[(i - 2) & 511];
                            a->equiv = b;
                            b->equiv = n;
                            n->equiv = a;
                        }
                        ssa[i & 511] = n;
                        prev = n;
                    }
                    DagNode* roots[8];
                    for (int r = 0; r < 8; ++r) roots[r] = ssa[(kNodesPerPass - 1 - r) & 511];
                    acc += eval_dag_roots(roots);

                    visited->reset();
                    stack.clear();
                    for (int r = 0; r < 8; ++r) {
                        if (roots[r] && visited->insert(roots[r])) stack.push_back(roots[r]);
                    }
                    while (!stack.empty()) {
                        DagNode* cur = stack.back();
                        stack.pop_back();
                        if (cur->in0 && visited->insert(cur->in0)) stack.push_back(cur->in0);
                        if (cur->in1 && visited->insert(cur->in1)) stack.push_back(cur->in1);
                        if (cur->equiv && visited->insert(cur->equiv)) stack.push_back(cur->equiv);
                        real_mi_free<sizeof(DagNode)>(cur);
                    }
                }
                sum.fetch_add(acc, std::memory_order_relaxed);
            });
        }
        for (auto& th : ts) th.join();
        g_sink.fetch_add(sum.load());
        record_row("W8_ComplexDAG_8T", mi_dedup_name.c_str(), kTotalObjs, elapsed_sec(t0, Clock::now()));
    }

    // 3. Official Microsoft mimalloc (`mi_stl_allocator`) + C++20 `std::allocate_shared`
    {
        ::mi_collect(true);
        auto t0 = Clock::now();
        std::vector<std::thread> ts;
        std::atomic<int64_t> sum{0};
        for (int t = 0; t < kThreads; ++t) {
            ts.emplace_back([&, t] {
                mi_stl_allocator<DagNodeSp> alloc{};
                std::vector<std::shared_ptr<DagNodeSp>> arena_handles(kNodesPerPass);
                std::shared_ptr<DagNodeSp> ssa[512];
                int64_t acc = 0;
                for (int p = 0; p < kPassesPerThread; ++p) {
                    std::shared_ptr<DagNodeSp> prev;
                    for (int i = 0; i < kNodesPerPass; ++i) {
                        auto p0 = prev;
                        auto p1 = (i >= 16) ? ssa[((static_cast<uint32_t>(i) * 2654435761U) >> 23) & (i < 512 ? 15 : 511)] : prev;
                        auto n = std::allocate_shared<DagNodeSp>(
                            alloc, DagNodeSp{static_cast<int64_t>(i ^ p ^ t), std::move(p0), std::move(p1), nullptr});
                        if (i >= 16 && (i & 3) == 3) {
                            auto& a = ssa[((static_cast<uint32_t>(i) * 2246822519U) >> 23) & (i < 512 ? 15 : 511)];
                            auto& b = ssa[(i - 2) & 511];
                            a->equiv = b;
                            b->equiv = n;
                            n->equiv = a;
                        }
                        ssa[i & 511] = n;
                        arena_handles[i] = n;
                        prev = std::move(n);
                    }
                    for (int r = 0; r < 8; ++r) {
                        const DagNodeSp* cur = ssa[(kNodesPerPass - 1 - r) & 511].get();
                        for (int step = 0; step < 24 && cur != nullptr; ++step) {
                            acc ^= cur->op_hash + step;
                            cur = ((step & 3) == 0 && cur->equiv) ? cur->equiv.get()
                                : ((step & 1) ? cur->in1.get() : cur->in0.get());
                        }
                    }
                    prev.reset();
                    for (int k = 0; k < 512; ++k) ssa[k].reset();
                    for (int i = 0; i < kNodesPerPass; ++i) {
                        arena_handles[i]->in0.reset();
                        arena_handles[i]->in1.reset();
                        arena_handles[i]->equiv.reset();
                        arena_handles[i].reset();
                    }
                }
                sum.fetch_add(acc, std::memory_order_relaxed);
            });
        }
        for (auto& th : ts) th.join();
        g_sink.fetch_add(sum.load());
        record_row("W8_ComplexDAG_8T", mi_sp_name.c_str(), kTotalObjs, elapsed_sec(t0, Clock::now()));
    }

    // 4. Apple libmalloc (Flat Open-Addressed Hash Visited-Set Deduplicated Free)
    {
        auto t0 = Clock::now();
        std::vector<std::thread> ts;
        std::atomic<int64_t> sum{0};
        for (int t = 0; t < kThreads; ++t) {
            ts.emplace_back([&, t] {
                auto visited = std::make_unique<FlatPtrVisitedSet>();
                std::vector<DagNode*> stack;
                stack.reserve(kNodesPerPass);
                DagNode* ssa[512]{};
                int64_t acc = 0;
                for (int p = 0; p < kPassesPerThread; ++p) {
                    DagNode* prev = nullptr;
                    for (int i = 0; i < kNodesPerPass; ++i) {
                        DagNode* p0 = prev;
                        DagNode* p1 = (i >= 16) ? ssa[((static_cast<uint32_t>(i) * 2654435761U) >> 23) & (i < 512 ? 15 : 511)] : prev;
                        auto* n = ::new (std::malloc(sizeof(DagNode)))
                            DagNode{static_cast<int64_t>(i ^ p ^ t), p0, p1, nullptr};
                        if (i >= 16 && (i & 3) == 3) {
                            DagNode* a = ssa[((static_cast<uint32_t>(i) * 2246822519U) >> 23) & (i < 512 ? 15 : 511)];
                            DagNode* b = ssa[(i - 2) & 511];
                            a->equiv = b;
                            b->equiv = n;
                            n->equiv = a;
                        }
                        ssa[i & 511] = n;
                        prev = n;
                    }
                    DagNode* roots[8];
                    for (int r = 0; r < 8; ++r) roots[r] = ssa[(kNodesPerPass - 1 - r) & 511];
                    acc += eval_dag_roots(roots);

                    visited->reset();
                    stack.clear();
                    for (int r = 0; r < 8; ++r) {
                        if (roots[r] && visited->insert(roots[r])) stack.push_back(roots[r]);
                    }
                    while (!stack.empty()) {
                        DagNode* cur = stack.back();
                        stack.pop_back();
                        if (cur->in0 && visited->insert(cur->in0)) stack.push_back(cur->in0);
                        if (cur->in1 && visited->insert(cur->in1)) stack.push_back(cur->in1);
                        if (cur->equiv && visited->insert(cur->equiv)) stack.push_back(cur->equiv);
                        std::free(cur);
                    }
                }
                sum.fetch_add(acc, std::memory_order_relaxed);
            });
        }
        for (auto& th : ts) th.join();
        g_sink.fetch_add(sum.load());
        record_row("W8_ComplexDAG_8T", "Apple libmalloc", kTotalObjs, elapsed_sec(t0, Clock::now()));
    }
}

int main() {
    const auto& topo = pulse::detected_cache_topology();
    std::printf("======================================================================================================\n");
    std::printf("  C++20 PulseGC (Google Highway %s) vs Official Microsoft %s (MI_MALLOC_VERSION=%d) vs libmalloc\n",
                hwy::TargetName(HWY_TARGET), mimalloc_label().c_str(), MI_MALLOC_VERSION);
    std::printf("  Host Cache Topology: %zuP/%zuL cores (%zu levels, hetero=%s) | line=%zuB | L1D=%zuKiB | L2=%.1f..%.1fMiB (tot %.1fMiB) | L3=%.1fMiB\n",
                topo.physical_cores, topo.logical_cores, topo.perf_levels,
                topo.is_heterogeneous ? "yes" : "no",
                topo.cache_line_bytes, topo.l1d_bytes >> 10,
                topo.min_l2_cluster_bytes / (1024.0 * 1024.0),
                topo.l2_per_cluster_bytes / (1024.0 * 1024.0),
                topo.total_l2_bytes / (1024.0 * 1024.0),
                topo.total_l3_bytes / (1024.0 * 1024.0));
    std::printf("  Auto Per-Core Budgets: Eden=%.2fMiB (E-core) .. %.2fMiB (P-core) | 1T Nursery=%.2fMiB | Shared=%.2fMiB\n",
                topo.min_core_eden_bytes / (1024.0 * 1024.0),
                topo.max_core_eden_bytes / (1024.0 * 1024.0),
                topo.single_thread_nursery_bytes / (1024.0 * 1024.0),
                topo.default_collect_bytes / (1024.0 * 1024.0));
    std::printf("======================================================================================================\n");

    run_w1_ephemeral();
    run_w2_binary_trees(1, "W2a_BinTrees_1T");
    run_w2_binary_trees(8, "W2b_BinTrees_8T");
    run_w3_cross_thread();
    run_w4_cyclic_cache();
    run_w5_heterogeneous();
    run_w6_raii_mix();
    run_w8_complex_dag();
    run_w7_realtime_isolation();

    std::printf("\n(anti-DCE checksum sink = %lld)\n", static_cast<long long>(g_sink.load()));
    return 0;
}
