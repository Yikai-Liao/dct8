// SPDX-License-Identifier: MIT
#include "benchkit.hpp"
#include "dct8/dct8.hpp"
#include <mimalloc.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <mach/mach.h>
#elif defined(__linux__)
#include <unistd.h>
#endif

#if __has_include("dct8/gc.hpp")
#include "dct8/jit_abi.h"
#define DCT8_BENCH_V1 1
#else
#define DCT8_BENCH_V1 0
#endif

namespace {

enum class Engine { kDct8Raw, kDct8Make, kMimalloc, kSysMalloc };

Engine parse_engine(std::string_view col) {
    if (col.starts_with("dct8-make/")) return Engine::kDct8Make;
    if (col.starts_with("dct8/")) return Engine::kDct8Raw;
    if (col.starts_with("mimalloc/")) return Engine::kMimalloc;
    if (col.starts_with("sys-malloc/")) return Engine::kSysMalloc;
    throw std::runtime_error("Unsupported column: " + std::string(col));
}

template <std::size_t kSize>
[[gnu::always_inline]] inline void* mi_fast_alloc() noexcept {
    if constexpr (kSize <= MI_SMALL_SIZE_MAX) {
        return ::mi_malloc_small(kSize);
    } else {
        return ::mi_malloc(kSize);
    }
}

template <std::size_t kSize>
[[gnu::always_inline]] inline void mi_fast_free(void* p) noexcept {
    ::mi_free_size(p, kSize);
}

struct TreeNode {
    std::int64_t item;
    TreeNode*    left;
    TreeNode*    right;
};
static_assert(sizeof(TreeNode) == 24);

TreeNode* build_raw(int depth, std::int64_t item) {
    if (depth == 0) return new TreeNode{item, nullptr, nullptr};
    TreeNode* l = build_raw(depth - 1, item * 2 - 1);
    TreeNode* r = build_raw(depth - 1, item * 2);
    return new TreeNode{item, l, r};
}

#if DCT8_BENCH_V1
TreeNode* build_make(dct8::scope& s, int depth, std::int64_t item) {
    if (depth == 0) return s.make<TreeNode>(item, nullptr, nullptr).get();
    TreeNode* l = build_make(s, depth - 1, item * 2 - 1);
    TreeNode* r = build_make(s, depth - 1, item * 2);
    return s.make<TreeNode>(item, l, r).get();
}
#else
TreeNode* build_make(int depth, std::int64_t item) {
    if (depth == 0) return dct8::make<TreeNode>(item, nullptr, nullptr);
    TreeNode* l = build_make(depth - 1, item * 2 - 1);
    TreeNode* r = build_make(depth - 1, item * 2);
    return dct8::make<TreeNode>(item, l, r);
}
#endif

TreeNode* build_mi(int depth, std::int64_t item) {
    auto* mem = static_cast<TreeNode*>(mi_fast_alloc<sizeof(TreeNode)>());
    if (depth == 0) return ::new (mem) TreeNode{item, nullptr, nullptr};
    TreeNode* l = build_mi(depth - 1, item * 2 - 1);
    TreeNode* r = build_mi(depth - 1, item * 2);
    return ::new (mem) TreeNode{item, l, r};
}

void free_mi(TreeNode* n) noexcept {
    if (!n) return;
    free_mi(n->left);
    free_mi(n->right);
    mi_fast_free<sizeof(TreeNode)>(n);
}

TreeNode* build_sys(int depth, std::int64_t item) {
    auto* mem = static_cast<TreeNode*>(std::malloc(sizeof(TreeNode)));
    if (depth == 0) return ::new (mem) TreeNode{item, nullptr, nullptr};
    TreeNode* l = build_sys(depth - 1, item * 2 - 1);
    TreeNode* r = build_sys(depth - 1, item * 2);
    return ::new (mem) TreeNode{item, l, r};
}

void free_sys(TreeNode* n) noexcept {
    if (!n) return;
    free_sys(n->left);
    free_sys(n->right);
    std::free(n);
}

std::int64_t walk_tree(const TreeNode* n) noexcept {
    if (!n->left) return n->item;
    return n->item + walk_tree(n->left) - walk_tree(n->right);
}

std::int64_t oracle_tree(int depth, std::int64_t item) noexcept {
    if (depth == 0) return item;
    return item + oracle_tree(depth - 1, item * 2 - 1) - oracle_tree(depth - 1, item * 2);
}

// 1. 4 GiB Virtual-Cage Lexical Arena LIFO Frame Burst
class LexicalArenaKernel final : public benchkit::Kernel {
public:
    static constexpr std::size_t   kFrames        = 64;
    static constexpr std::size_t   kSlotsPerFrame = 64;
    static constexpr std::uint64_t kWorkUnits     = kFrames * kSlotsPerFrame;

    LexicalArenaKernel(Engine eng, std::uint64_t seed) : eng_(eng), seed_(seed) {
        std::uint64_t acc = 0;
        for (std::size_t f = 0; f < kFrames; ++f) {
            for (std::size_t i = 0; i < kSlotsPerFrame; ++i) {
                acc ^= benchkit::mix64(seed_ + f * 131ULL + i);
            }
            acc ^= 1ULL;
        }
        expected_ = acc;
    }

    void run_batch(std::size_t batch) override {
        for (std::size_t b = 0; b < batch; ++b) {
            std::uint64_t  acc = 0;
            std::uint64_t* ptrs[kSlotsPerFrame];
            for (std::size_t f = 0; f < kFrames; ++f) {
                if (eng_ == Engine::kDct8Raw || eng_ == Engine::kDct8Make) {
#if DCT8_BENCH_V1
                    dct8::lexical_scope ls;
                    for (std::size_t i = 0; i < kSlotsPerFrame; ++i) {
                        auto* p = static_cast<std::uint64_t*>(ls.alloc(64));
                        p[0]    = benchkit::mix64(seed_ + f * 131ULL + i);
                        ptrs[i] = p;
                    }
                    benchkit::clobber_memory();
                    for (std::size_t i = 0; i < kSlotsPerFrame; ++i) acc ^= ptrs[i][0];
                    acc ^= static_cast<std::uint64_t>(dct8::lexical_arena::in_cage(ptrs[0]));
#else
                    const std::uint64_t mark = dct8::lexical_arena::enter();
                    for (std::size_t i = 0; i < kSlotsPerFrame; ++i) {
                        auto* p = static_cast<std::uint64_t*>(dct8::lexical_arena::alloc(64));
                        p[0]    = benchkit::mix64(seed_ + f * 131ULL + i);
                        ptrs[i] = p;
                    }
                    benchkit::clobber_memory();
                    for (std::size_t i = 0; i < kSlotsPerFrame; ++i) acc ^= ptrs[i][0];
                    acc ^= static_cast<std::uint64_t>(dct8::lexical_arena::in_cage(ptrs[0]));
                    dct8::lexical_arena::leave(mark);
#endif
                } else if (eng_ == Engine::kMimalloc) {
                    for (std::size_t i = 0; i < kSlotsPerFrame; ++i) {
                        auto* p = static_cast<std::uint64_t*>(mi_fast_alloc<64>());
                        p[0]    = benchkit::mix64(seed_ + f * 131ULL + i);
                        ptrs[i] = p;
                    }
                    benchkit::clobber_memory();
                    for (std::size_t i = 0; i < kSlotsPerFrame; ++i) {
                        acc ^= ptrs[i][0];
                        mi_fast_free<64>(ptrs[i]);
                    }
                    acc ^= 1ULL;
                } else {
                    for (std::size_t i = 0; i < kSlotsPerFrame; ++i) {
                        auto* p = static_cast<std::uint64_t*>(std::malloc(64));
                        p[0]    = benchkit::mix64(seed_ + f * 131ULL + i);
                        ptrs[i] = p;
                    }
                    benchkit::clobber_memory();
                    for (std::size_t i = 0; i < kSlotsPerFrame; ++i) {
                        acc ^= ptrs[i][0];
                        std::free(ptrs[i]);
                    }
                    acc ^= 1ULL;
                }
            }
            last_ = acc;
            benchkit::do_not_optimize(last_);
        }
    }

    benchkit::VerifyResult verify(std::size_t) override {
        if (last_ != expected_) return {.ok = false, .error = "LexicalArena digest mismatch"};
        return {.ok = true, .digest = benchkit::mix64(last_)};
    }

private:
    Engine        eng_;
    std::uint64_t seed_;
    std::uint64_t expected_ = 0;
    std::uint64_t last_     = 0;
};

// 2. Ephemeral Request AST (0% survival, serial & 4T)
class EphemeralAstKernel final : public benchkit::Kernel {
public:
    static constexpr int           kDepth          = 9;
    static constexpr int           kTreesPerWorker = 8;
    static constexpr std::uint64_t kNodesPerTree   = (1ULL << (kDepth + 1)) - 1ULL;

    EphemeralAstKernel(Engine eng, int workers, std::uint64_t seed)
        : eng_(eng), workers_(workers), base_seed_(static_cast<std::int64_t>((seed % 10007ULL) + 1ULL)) {
        std::int64_t exp = 0;
        for (int w = 0; w < workers_; ++w) {
            for (int r = 0; r < kTreesPerWorker; ++r) {
                exp += oracle_tree(kDepth, base_seed_ + w * 31 + r);
            }
        }
        expected_ = exp;
    }

    static std::uint64_t work_units_for(int workers) {
        return static_cast<std::uint64_t>(workers) * kTreesPerWorker * kNodesPerTree;
    }

    void run_batch(std::size_t batch) override {
        if (workers_ == 1) {
#if DCT8_BENCH_V1
            dct8::heap local_gc;
#else
            dct8::space local_gc({.arena_bytes = 64ULL << 20});
#endif
            for (std::size_t b = 0; b < batch; ++b) {
                last_ = run_slice(0, local_gc);
                benchkit::do_not_optimize(last_);
            }
            return;
        }
        for (std::size_t b = 0; b < batch; ++b) {
            std::atomic<std::int64_t> total{0};
            std::vector<std::thread>  ts;
            ts.reserve(static_cast<std::size_t>(workers_));
            for (int w = 0; w < workers_; ++w) {
                ts.emplace_back([&, w] {
#if DCT8_BENCH_V1
                    dct8::heap local_gc;
#else
                    dct8::space local_gc({.arena_bytes = 64ULL << 20});
#endif
                    total.fetch_add(run_slice(w, local_gc), std::memory_order_relaxed);
                });
            }
            for (auto& t : ts) t.join();
            last_ = total.load(std::memory_order_relaxed);
            benchkit::do_not_optimize(last_);
        }
    }

    benchkit::VerifyResult verify(std::size_t) override {
        if (last_ != expected_) return {.ok = false, .error = "EphemeralAst mismatch"};
        return {.ok = true, .digest = benchkit::mix64(static_cast<std::uint64_t>(last_))};
    }

private:
#if DCT8_BENCH_V1
    std::int64_t run_slice(int w, dct8::heap& local_gc) const {
#else
    std::int64_t run_slice(int w, dct8::space& local_gc) const {
#endif
        std::int64_t sum = 0;
        for (int r = 0; r < kTreesPerWorker; ++r) {
            const std::int64_t rv = base_seed_ + w * 31 + r;
            if (eng_ == Engine::kDct8Raw) {
#if DCT8_BENCH_V1
                sum += local_gc.run([&](dct8::scope&) { return walk_tree(build_raw(kDepth, rv)); });
#else
                dct8::guard _(local_gc);
                sum += walk_tree(build_raw(kDepth, rv));
#endif
            } else if (eng_ == Engine::kDct8Make) {
#if DCT8_BENCH_V1
                sum += local_gc.run([&](dct8::scope& s) { return walk_tree(build_make(s, kDepth, rv)); });
#else
                dct8::guard _(local_gc);
                sum += walk_tree(build_make(kDepth, rv));
#endif
            } else if (eng_ == Engine::kMimalloc) {
                TreeNode* root = build_mi(kDepth, rv);
                sum += walk_tree(root);
                free_mi(root);
            } else {
                TreeNode* root = build_sys(kDepth, rv);
                sum += walk_tree(root);
                free_sys(root);
            }
        }
        return sum;
    }

    Engine       eng_;
    int          workers_;
    std::int64_t base_seed_;
    std::int64_t expected_ = 0;
    std::int64_t last_     = 0;
};

// 3. Boehm GCBench / CLBG BinaryTrees (stretch + resident + tiered depths 4, 6, 8)
class GCBenchTreesKernel final : public benchkit::Kernel {
public:
    static constexpr int kStretchDepth = 11;
    static constexpr int kLongDepth    = 10;

    static std::uint64_t single_worker_units() {
        std::uint64_t u = ((1ULL << (kStretchDepth + 1)) - 1ULL) + ((1ULL << (kLongDepth + 1)) - 1ULL);
        for (int d = 4; d <= 8; d += 2) {
            const int iters = 1 << (10 - d);
            u += 2ULL * static_cast<std::uint64_t>(iters) * ((1ULL << (d + 1)) - 1ULL);
        }
        return u;
    }

    GCBenchTreesKernel(Engine eng, int workers, std::uint64_t seed)
        : eng_(eng), workers_(workers), base_seed_(static_cast<std::int64_t>((seed % 8191ULL) + 3ULL)) {
        std::int64_t exp = 0;
        for (int w = 0; w < workers_; ++w) {
            const std::int64_t s = base_seed_ + w * 19;
            exp += oracle_tree(kStretchDepth, s) + oracle_tree(kLongDepth, s + 1);
            for (int d = 4; d <= 8; d += 2) {
                const int iters = 1 << (10 - d);
                for (int i = 1; i <= iters; ++i) {
                    exp += oracle_tree(d, s + i) + oracle_tree(d, -(s + i));
                }
            }
        }
        expected_ = exp;
    }

    void run_batch(std::size_t batch) override {
        struct WorkerPauseSample {
            std::uint64_t max_pause_ns = 0ULL;
            std::uint64_t collections  = 0ULL;
        };
        std::uint64_t batch_max_pause_ns = 0ULL;
        std::uint64_t total_collections  = 0ULL;
        if (workers_ == 1) {
#if DCT8_BENCH_V1
            dct8::heap gc({.collect_bytes = 2ULL << 20});
#else
            dct8::space gc({.arena_bytes = 128ULL << 20, .collect_bytes = 2ULL << 20});
#endif
            for (std::size_t b = 0; b < batch; ++b) {
                last_ = run_one(0, gc);
                benchkit::do_not_optimize(last_);
            }
#if DCT8_BENCH_V1
            if (eng_ == Engine::kDct8Raw || eng_ == Engine::kDct8Make) {
                dct8_heap_stats st{};
                ::dct8_heap_stats_read(gc.raw_handle(), &st);
                batch_max_pause_ns = st.max_pause_ns;
                total_collections  = st.collections;
            }
#endif
            collections_seen_ = total_collections;
            max_pause_us_     = static_cast<double>(batch_max_pause_ns) / 1000.0;
            return;
        }
        std::vector<WorkerPauseSample> worker_pauses(static_cast<std::size_t>(workers_));
        for (std::size_t b = 0; b < batch; ++b) {
#if DCT8_BENCH_V1 && defined(DCT8_ABI_VERSION) && DCT8_ABI_VERSION >= 2
            std::atomic<std::int64_t> total{0};
            std::vector<std::thread>  ts;
            ts.reserve(static_cast<std::size_t>(workers_));
            for (int w = 0; w < workers_; ++w) {
                ts.emplace_back([&, w] {
                    dct8::heap local_gc({.collect_bytes = 2ULL << 20});
                    total.fetch_add(run_one(w, local_gc), std::memory_order_relaxed);
                    if (eng_ == Engine::kDct8Raw || eng_ == Engine::kDct8Make) {
                        dct8_heap_stats st{};
                        ::dct8_heap_stats_read(local_gc.raw_handle(), &st);
                        worker_pauses[static_cast<std::size_t>(w)] = {st.max_pause_ns, st.collections};
                    }
                });
            }
            for (auto& t : ts) t.join();
            for (const WorkerPauseSample& wp : worker_pauses) {
                batch_max_pause_ns = std::max(batch_max_pause_ns, wp.max_pause_ns);
                total_collections += wp.collections;
            }
            last_ = total.load(std::memory_order_relaxed);
            benchkit::do_not_optimize(last_);
#else
            (void)worker_pauses;
#if DCT8_BENCH_V1
            dct8::heap shared_gc({.collect_bytes = 6ULL << 20});
#else
            dct8::space shared_gc({.arena_bytes = 256ULL << 20, .collect_bytes = 6ULL << 20});
#endif
            std::atomic<std::int64_t> total{0};
            std::vector<std::thread>  ts;
            ts.reserve(static_cast<std::size_t>(workers_));
            for (int w = 0; w < workers_; ++w) {
                ts.emplace_back([&, w] { total.fetch_add(run_one(w, shared_gc), std::memory_order_relaxed); });
            }
            for (auto& t : ts) t.join();
#if DCT8_BENCH_V1
            if (eng_ == Engine::kDct8Raw || eng_ == Engine::kDct8Make) {
                dct8_heap_stats st{};
                ::dct8_heap_stats_read(shared_gc.raw_handle(), &st);
                batch_max_pause_ns = std::max(batch_max_pause_ns, st.max_pause_ns);
                total_collections += st.collections;
            }
#endif
            last_ = total.load(std::memory_order_relaxed);
            benchkit::do_not_optimize(last_);
#endif
        }
        collections_seen_ = total_collections;
        max_pause_us_     = static_cast<double>(batch_max_pause_ns) / 1000.0;
    }

    benchkit::VerifyResult verify(std::size_t) override {
        if (last_ != expected_) return {.ok = false, .error = "GCBench checksum mismatch"};
        benchkit::VerifyResult res{
            .ok     = true,
            .digest = benchkit::mix64(static_cast<std::uint64_t>(last_)),
        };
#if DCT8_BENCH_V1
        if (eng_ == Engine::kDct8Raw || eng_ == Engine::kDct8Make) {
            if (collections_seen_ == 0ULL) {
                return {.ok = false, .error = "GCBench expected >= 1 GC collection for max_pause_us"};
            }
            res.aux = {{"max_pause_us", max_pause_us_}};
        }
#endif
        return res;
    }

private:
#if DCT8_BENCH_V1
    std::int64_t run_one(int w, dct8::heap& gc) const {
#else
    std::int64_t run_one(int w, dct8::space& gc) const {
#endif
        const std::int64_t s   = base_seed_ + w * 19;
        std::int64_t       acc = 0;
        if (eng_ == Engine::kDct8Raw || eng_ == Engine::kDct8Make) {
#if DCT8_BENCH_V1
            acc = gc.run([&](dct8::scope& sc) {
                std::int64_t local   = 0;
                TreeNode*    stretch = (eng_ == Engine::kDct8Make) ? build_make(sc, kStretchDepth, s)
                                                                   : build_raw(kStretchDepth, s);
                local += walk_tree(stretch);
                auto resident = sc.pin(dct8::gc<TreeNode>(
                    (eng_ == Engine::kDct8Make) ? build_make(sc, kLongDepth, s + 1) : build_raw(kLongDepth, s + 1)));
                for (int d = 4; d <= 8; d += 2) {
                    const int iters = 1 << (10 - d);
                    for (int i = 1; i <= iters; ++i) {
                        TreeNode* a = (eng_ == Engine::kDct8Make) ? build_make(sc, d, s + i) : build_raw(d, s + i);
                        TreeNode* b = (eng_ == Engine::kDct8Make) ? build_make(sc, d, -(s + i)) : build_raw(d, -(s + i));
                        local += walk_tree(a) + walk_tree(b);
                    }
                }
                if (gc.stats().collections == 0ULL) sc.collect();
                local += walk_tree(resident.get());
                return local;
            });
#else
            dct8::var<TreeNode> resident(gc);
            {
                dct8::guard _(gc);
                TreeNode* stretch = (eng_ == Engine::kDct8Make) ? build_make(kStretchDepth, s) : build_raw(kStretchDepth, s);
                acc += walk_tree(stretch);
                resident = (eng_ == Engine::kDct8Make) ? build_make(kLongDepth, s + 1) : build_raw(kLongDepth, s + 1);
                for (int d = 4; d <= 8; d += 2) {
                    const int iters = 1 << (10 - d);
                    for (int i = 1; i <= iters; ++i) {
                        TreeNode* a = (eng_ == Engine::kDct8Make) ? build_make(d, s + i) : build_raw(d, s + i);
                        TreeNode* b = (eng_ == Engine::kDct8Make) ? build_make(d, -(s + i)) : build_raw(d, -(s + i));
                        acc += walk_tree(a) + walk_tree(b);
                    }
                }
                acc += walk_tree(resident);
            }
#endif
        } else if (eng_ == Engine::kMimalloc) {
            TreeNode* stretch = build_mi(kStretchDepth, s);
            acc += walk_tree(stretch);
            free_mi(stretch);
            TreeNode* resident = build_mi(kLongDepth, s + 1);
            for (int d = 4; d <= 8; d += 2) {
                const int iters = 1 << (10 - d);
                for (int i = 1; i <= iters; ++i) {
                    TreeNode* a = build_mi(d, s + i);
                    TreeNode* b = build_mi(d, -(s + i));
                    acc += walk_tree(a) + walk_tree(b);
                    free_mi(a);
                    free_mi(b);
                }
            }
            acc += walk_tree(resident);
            free_mi(resident);
        } else {
            TreeNode* stretch = build_sys(kStretchDepth, s);
            acc += walk_tree(stretch);
            free_sys(stretch);
            TreeNode* resident = build_sys(kLongDepth, s + 1);
            for (int d = 4; d <= 8; d += 2) {
                const int iters = 1 << (10 - d);
                for (int i = 1; i <= iters; ++i) {
                    TreeNode* a = build_sys(d, s + i);
                    TreeNode* b = build_sys(d, -(s + i));
                    acc += walk_tree(a) + walk_tree(b);
                    free_sys(a);
                    free_sys(b);
                }
            }
            acc += walk_tree(resident);
            free_sys(resident);
        }
        return acc;
    }

    Engine        eng_;
    int           workers_;
    std::int64_t  base_seed_;
    std::int64_t  expected_         = 0;
    std::int64_t  last_             = 0;
    std::uint64_t collections_seen_ = 0ULL;
    double        max_pause_us_     = 0.0;
};

// 4. Old-to-Young Write-Watch Barrier Stress (mature ring continuously mutated with young trees)
struct RingContainer {
    TreeNode* slots[64]{};
};

#if DCT8_BENCH_V1 && defined(DCT8_ABI_VERSION) && DCT8_ABI_VERSION >= 2
struct EdgeRingContainer {
    dct8::edge<TreeNode> slots[64]{};
};
#endif

class WriteBarrierKernel final : public benchkit::Kernel {
public:
    static constexpr int kMutations = 384;
    static constexpr int kSubDepth  = 4; // 31 nodes per mutation

    WriteBarrierKernel(Engine eng, std::uint64_t seed)
        : eng_(eng), base_seed_(static_cast<std::int64_t>((seed % 4093ULL) + 11ULL)) {
        std::int64_t final_vals[64];
        for (int i = 0; i < 64; ++i) final_vals[i] = oracle_tree(2, base_seed_ + i);
        for (int m = 0; m < kMutations; ++m) {
            final_vals[m & 63] = oracle_tree(kSubDepth, base_seed_ + 100 + m);
        }
        std::int64_t sum = 0;
        for (int i = 0; i < 64; ++i) sum += final_vals[i];
        expected_ = sum;
    }

    void run_batch(std::size_t batch) override {
        for (std::size_t b = 0; b < batch; ++b) {
            std::int64_t sum = 0;
            if (eng_ == Engine::kDct8Raw || eng_ == Engine::kDct8Make) {
#if DCT8_BENCH_V1 && defined(DCT8_ABI_VERSION) && DCT8_ABI_VERSION >= 2
                dct8::heap gc({.collect_bytes = 256ULL << 10,
                               .eden_bytes    = 128ULL << 10,
                               .mode          = dct8::collection_mode::generational});
                auto ring = gc.run([&](dct8::scope& sc) {
                    EdgeRingContainer* r =
                        (eng_ == Engine::kDct8Make) ? sc.make<EdgeRingContainer>().get() : new EdgeRingContainer{};
                    for (int i = 0; i < 64; ++i) {
                        TreeNode* child = (eng_ == Engine::kDct8Make) ? build_make(sc, 2, base_seed_ + i)
                                                                      : build_raw(2, base_seed_ + i);
                        r->slots[i]     = dct8::gc<TreeNode>(child);
                    }
                    return dct8::gc<EdgeRingContainer>(r);
                });
                gc.collect(); // Promote EdgeRingContainer into Mature generation!
                sum = gc.run([&](dct8::scope& sc) {
                    for (int m = 0; m < kMutations; ++m) {
                        TreeNode* child = (eng_ == Engine::kDct8Make)
                                              ? build_make(sc, kSubDepth, base_seed_ + 100 + m)
                                              : build_raw(kSubDepth, base_seed_ + 100 + m);
                        ring->slots[m & 63] = dct8::gc<TreeNode>(child);
                    }
                    std::int64_t s = 0;
                    for (int i = 0; i < 64; ++i) s += walk_tree(ring->slots[i].get());
                    return s;
                });
#elif DCT8_BENCH_V1
#if defined(DCT8_HAS_CARD_GENERATIONAL_CPP)
                dct8::heap gc({.collect_bytes = 256ULL << 10,
                               .eden_bytes    = 128ULL << 10,
                               .mode          = dct8::collection_mode::generational});
#else
                dct8::heap gc({.collect_bytes = 256ULL << 10,
                               .eden_bytes    = 128ULL << 10,
                               .mode          = dct8::collection_mode::generational_write_watch});
#endif
                auto ring = gc.run([&](dct8::scope& sc) {
                    RingContainer* r =
                        (eng_ == Engine::kDct8Make) ? sc.make<RingContainer>().get() : new RingContainer{};
                    for (int i = 0; i < 64; ++i) {
                        r->slots[i] = (eng_ == Engine::kDct8Make) ? build_make(sc, 2, base_seed_ + i)
                                                                  : build_raw(2, base_seed_ + i);
                    }
                    return dct8::gc<RingContainer>(r);
                });
                gc.collect(); // Promote RingContainer into Mature generation!
                sum = gc.run([&](dct8::scope& sc) {
                    for (int m = 0; m < kMutations; ++m) {
                        TreeNode* child = (eng_ == Engine::kDct8Make)
                                              ? build_make(sc, kSubDepth, base_seed_ + 100 + m)
                                              : build_raw(kSubDepth, base_seed_ + 100 + m);
#if defined(DCT8_HAS_CARD_GENERATIONAL_CPP)
                        sc.write(ring, ring->slots[m & 63], child);
#else
                        ring->slots[m & 63] = child;
#endif
                    }
                    std::int64_t s = 0;
                    for (int i = 0; i < 64; ++i) s += walk_tree(ring->slots[i]);
                    return s;
                });
#else
                dct8::space              gc({.arena_bytes = 64ULL << 20, .collect_bytes = 256ULL << 10, .eden_bytes = 128ULL << 10});
                dct8::var<RingContainer> ring(gc);
                {
                    dct8::guard _(gc);
                    ring = (eng_ == Engine::kDct8Make) ? dct8::make<RingContainer>() : new RingContainer{};
                    for (int i = 0; i < 64; ++i) {
                        ring->slots[i] = (eng_ == Engine::kDct8Make) ? build_make(2, base_seed_ + i) : build_raw(2, base_seed_ + i);
                    }
                }
                gc.collect();
                {
                    dct8::guard _(gc);
                    for (int m = 0; m < kMutations; ++m) {
                        ring->slots[m & 63] = (eng_ == Engine::kDct8Make) ? build_make(kSubDepth, base_seed_ + 100 + m)
                                                                          : build_raw(kSubDepth, base_seed_ + 100 + m);
                    }
                    for (int i = 0; i < 64; ++i) sum += walk_tree(ring->slots[i]);
                }
#endif
            } else if (eng_ == Engine::kMimalloc) {
                auto* ring = static_cast<RingContainer*>(mi_fast_alloc<sizeof(RingContainer)>());
                ::new (ring) RingContainer{};
                for (int i = 0; i < 64; ++i) ring->slots[i] = build_mi(2, base_seed_ + i);
                for (int m = 0; m < kMutations; ++m) {
                    free_mi(ring->slots[m & 63]);
                    ring->slots[m & 63] = build_mi(kSubDepth, base_seed_ + 100 + m);
                }
                for (int i = 0; i < 64; ++i) {
                    sum += walk_tree(ring->slots[i]);
                    free_mi(ring->slots[i]);
                }
                mi_fast_free<sizeof(RingContainer)>(ring);
            } else {
                auto* ring = static_cast<RingContainer*>(std::malloc(sizeof(RingContainer)));
                ::new (ring) RingContainer{};
                for (int i = 0; i < 64; ++i) ring->slots[i] = build_sys(2, base_seed_ + i);
                for (int m = 0; m < kMutations; ++m) {
                    free_sys(ring->slots[m & 63]);
                    ring->slots[m & 63] = build_sys(kSubDepth, base_seed_ + 100 + m);
                }
                for (int i = 0; i < 64; ++i) {
                    sum += walk_tree(ring->slots[i]);
                    free_sys(ring->slots[i]);
                }
                std::free(ring);
            }
            last_ = sum;
            benchkit::do_not_optimize(last_);
        }
    }

    benchkit::VerifyResult verify(std::size_t) override {
        if (last_ != expected_) return {.ok = false, .error = "WriteBarrier mature->young mismatch"};
        return {.ok = true, .digest = benchkit::mix64(static_cast<std::uint64_t>(last_))};
    }

private:
    Engine       eng_;
    std::int64_t base_seed_;
    std::int64_t expected_ = 0;
    std::int64_t last_     = 0;
};

// 5. Sliding-Window Cyclic Ring + Multi-Parent Diamond DAG (4 threads)
struct DagNode {
    std::int64_t val;
    DagNode*     p0;
    DagNode*     p1;
    DagNode*     self_cycle;
};
static_assert(sizeof(DagNode) == 32);

struct SharedDagNode {
    std::int64_t                   val;
    std::shared_ptr<SharedDagNode> p0;
    std::shared_ptr<SharedDagNode> p1;
};

class SlidingWindowDagKernel final : public benchkit::Kernel {
public:
    static constexpr int kWorkers = 4;
    static constexpr int kWindow  = 256;
    static constexpr int kSteps   = 1024;

    SlidingWindowDagKernel(Engine eng, std::uint64_t seed)
        : eng_(eng), base_seed_(static_cast<std::int64_t>((seed % 2039ULL) + 7ULL)) {
        std::int64_t exp = 0;
        for (int w = 0; w < kWorkers; ++w) {
            std::int64_t ring_vals[kWindow]{};
            for (int s = 0; s < kSteps; ++s) {
                const std::int64_t base       = base_seed_ + w * 97 + s;
                ring_vals[s & (kWindow - 1)]  = (base + 3) + (base + 1 + base) + (base + 2 + base);
            }
            for (int i = 0; i < kWindow; ++i) exp += ring_vals[i];
        }
        expected_ = exp;
    }

    void run_batch(std::size_t batch) override {
        struct WorkerPauseSample {
            std::uint64_t max_pause_ns = 0ULL;
            std::uint64_t collections  = 0ULL;
        };
        std::uint64_t batch_max_pause_ns = 0ULL;
        std::uint64_t total_collections  = 0ULL;
        for (std::size_t b = 0; b < batch; ++b) {
#if !(DCT8_BENCH_V1 && defined(DCT8_ABI_VERSION) && DCT8_ABI_VERSION >= 2)
#if DCT8_BENCH_V1
            dct8::heap shared_gc({.collect_bytes = 2ULL << 20});
#else
            dct8::space shared_gc({.arena_bytes = 128ULL << 20, .collect_bytes = 2ULL << 20});
#endif
#endif
            std::atomic<std::int64_t>              total{0};
            std::array<WorkerPauseSample, kWorkers> worker_pauses{};
            std::vector<std::thread>               ts;
            ts.reserve(kWorkers);
            for (int w = 0; w < kWorkers; ++w) {
                ts.emplace_back([&, w] {
                    std::int64_t local_sum = 0;
                    if (eng_ == Engine::kDct8Raw || eng_ == Engine::kDct8Make) {
#if DCT8_BENCH_V1 && defined(DCT8_ABI_VERSION) && DCT8_ABI_VERSION >= 2
                        dct8::heap local_gc({.collect_bytes = 2ULL << 20});
                        local_sum = local_gc.run([&](dct8::scope& sc) {
                            std::vector<DagNode*> window(kWindow, nullptr);
                            for (int s = 0; s < kSteps; ++s) {
                                const std::int64_t base = base_seed_ + w * 97 + s;
                                DagNode*           leaf = (eng_ == Engine::kDct8Make)
                                                              ? sc.make<DagNode>(base, nullptr, nullptr, nullptr).get()
                                                              : new DagNode{base, nullptr, nullptr, nullptr};
                                DagNode*           l    = (eng_ == Engine::kDct8Make)
                                                              ? sc.make<DagNode>(base + 1, leaf, nullptr, nullptr).get()
                                                              : new DagNode{base + 1, leaf, nullptr, nullptr};
                                DagNode*           r    = (eng_ == Engine::kDct8Make)
                                                              ? sc.make<DagNode>(base + 2, leaf, nullptr, nullptr).get()
                                                              : new DagNode{base + 2, leaf, nullptr, nullptr};
                                DagNode*           top  = (eng_ == Engine::kDct8Make)
                                                              ? sc.make<DagNode>(base + 3, l, r, nullptr).get()
                                                              : new DagNode{base + 3, l, r, nullptr};
                                top->self_cycle           = top;
                                window[s & (kWindow - 1)] = top;
                            }
                            if (local_gc.stats().collections == 0ULL) sc.collect();
                            std::int64_t sum = 0;
                            for (DagNode* d : window) {
                                sum += d->val + (d->p0->val + d->p0->p0->val) + (d->p1->val + d->p1->p0->val);
                            }
                            return sum;
                        });
                        dct8_heap_stats st{};
                        ::dct8_heap_stats_read(local_gc.raw_handle(), &st);
                        worker_pauses[static_cast<std::size_t>(w)] = {st.max_pause_ns, st.collections};
#elif DCT8_BENCH_V1
                        local_sum = shared_gc.run([&](dct8::scope& sc) {
                            std::vector<DagNode*> window(kWindow, nullptr);
                            for (int s = 0; s < kSteps; ++s) {
                                const std::int64_t base = base_seed_ + w * 97 + s;
                                DagNode*           leaf = (eng_ == Engine::kDct8Make)
                                                              ? sc.make<DagNode>(base, nullptr, nullptr, nullptr).get()
                                                              : new DagNode{base, nullptr, nullptr, nullptr};
                                DagNode*           l    = (eng_ == Engine::kDct8Make)
                                                              ? sc.make<DagNode>(base + 1, leaf, nullptr, nullptr).get()
                                                              : new DagNode{base + 1, leaf, nullptr, nullptr};
                                DagNode*           r    = (eng_ == Engine::kDct8Make)
                                                              ? sc.make<DagNode>(base + 2, leaf, nullptr, nullptr).get()
                                                              : new DagNode{base + 2, leaf, nullptr, nullptr};
                                DagNode*           top  = (eng_ == Engine::kDct8Make)
                                                              ? sc.make<DagNode>(base + 3, l, r, nullptr).get()
                                                              : new DagNode{base + 3, l, r, nullptr};
                                top->self_cycle           = top;
                                window[s & (kWindow - 1)] = top;
                            }
                            if (shared_gc.stats().collections == 0ULL) sc.collect();
                            std::int64_t sum = 0;
                            for (DagNode* d : window) {
                                sum += d->val + (d->p0->val + d->p0->p0->val) + (d->p1->val + d->p1->p0->val);
                            }
                            return sum;
                        });
#else
                        dct8::guard           _(shared_gc);
                        std::vector<DagNode*> window(kWindow, nullptr);
                        for (int s = 0; s < kSteps; ++s) {
                            const std::int64_t base = base_seed_ + w * 97 + s;
                            DagNode*           leaf = (eng_ == Engine::kDct8Make)
                                                          ? dct8::make<DagNode>(base, nullptr, nullptr, nullptr)
                                                          : new DagNode{base, nullptr, nullptr, nullptr};
                            DagNode*           l    = (eng_ == Engine::kDct8Make)
                                                          ? dct8::make<DagNode>(base + 1, leaf, nullptr, nullptr)
                                                          : new DagNode{base + 1, leaf, nullptr, nullptr};
                            DagNode*           r    = (eng_ == Engine::kDct8Make)
                                                          ? dct8::make<DagNode>(base + 2, leaf, nullptr, nullptr)
                                                          : new DagNode{base + 2, leaf, nullptr, nullptr};
                            DagNode*           top  = (eng_ == Engine::kDct8Make)
                                                          ? dct8::make<DagNode>(base + 3, l, r, nullptr)
                                                          : new DagNode{base + 3, l, r, nullptr};
                            top->self_cycle         = top;
                            window[s & (kWindow - 1)] = top;
                        }
                        for (DagNode* d : window) {
                            local_sum += d->val + (d->p0->val + d->p0->p0->val) + (d->p1->val + d->p1->p0->val);
                        }
#endif
                    } else if (eng_ == Engine::kMimalloc) {
                        mi_stl_allocator<SharedDagNode>              alloc;
                        std::vector<std::shared_ptr<SharedDagNode>> window(kWindow);
                        for (int s = 0; s < kSteps; ++s) {
                            const std::int64_t base = base_seed_ + w * 97 + s;
                            auto               leaf = std::allocate_shared<SharedDagNode>(alloc, SharedDagNode{base, nullptr, nullptr});
                            auto               l    = std::allocate_shared<SharedDagNode>(alloc, SharedDagNode{base + 1, leaf, nullptr});
                            auto               r    = std::allocate_shared<SharedDagNode>(alloc, SharedDagNode{base + 2, leaf, nullptr});
                            window[s & (kWindow - 1)] = std::allocate_shared<SharedDagNode>(alloc, SharedDagNode{base + 3, l, r});
                        }
                        for (const auto& d : window) {
                            local_sum += d->val + (d->p0->val + d->p0->p0->val) + (d->p1->val + d->p1->p0->val);
                        }
                    } else {
                        std::vector<std::shared_ptr<SharedDagNode>> window(kWindow);
                        for (int s = 0; s < kSteps; ++s) {
                            const std::int64_t base = base_seed_ + w * 97 + s;
                            auto               leaf = std::make_shared<SharedDagNode>(SharedDagNode{base, nullptr, nullptr});
                            auto               l    = std::make_shared<SharedDagNode>(SharedDagNode{base + 1, leaf, nullptr});
                            auto               r    = std::make_shared<SharedDagNode>(SharedDagNode{base + 2, leaf, nullptr});
                            window[s & (kWindow - 1)] = std::make_shared<SharedDagNode>(SharedDagNode{base + 3, l, r});
                        }
                        for (const auto& d : window) {
                            local_sum += d->val + (d->p0->val + d->p0->p0->val) + (d->p1->val + d->p1->p0->val);
                        }
                    }
                    total.fetch_add(local_sum, std::memory_order_relaxed);
                });
            }
            for (auto& t : ts) t.join();
#if DCT8_BENCH_V1 && defined(DCT8_ABI_VERSION) && DCT8_ABI_VERSION >= 2
            for (const WorkerPauseSample& wp : worker_pauses) {
                batch_max_pause_ns = std::max(batch_max_pause_ns, wp.max_pause_ns);
                total_collections += wp.collections;
            }
#elif DCT8_BENCH_V1
            (void)worker_pauses;
            if (eng_ == Engine::kDct8Raw || eng_ == Engine::kDct8Make) {
                dct8_heap_stats st{};
                ::dct8_heap_stats_read(shared_gc.raw_handle(), &st);
                batch_max_pause_ns = std::max(batch_max_pause_ns, st.max_pause_ns);
                total_collections += st.collections;
            }
#else
            (void)worker_pauses;
#endif
            last_ = total.load(std::memory_order_relaxed);
            benchkit::do_not_optimize(last_);
        }
        collections_seen_ = total_collections;
        max_pause_us_     = static_cast<double>(batch_max_pause_ns) / 1000.0;
    }

    benchkit::VerifyResult verify(std::size_t) override {
        if (last_ != expected_) return {.ok = false, .error = "SlidingWindow DAG mismatch"};
        benchkit::VerifyResult res{
            .ok     = true,
            .digest = benchkit::mix64(static_cast<std::uint64_t>(last_)),
        };
#if DCT8_BENCH_V1
        if (eng_ == Engine::kDct8Raw || eng_ == Engine::kDct8Make) {
            if (collections_seen_ == 0ULL) {
                return {.ok = false, .error = "SlidingWindow expected >= 1 GC collection for max_pause_us"};
            }
            res.aux = {{"max_pause_us", max_pause_us_}};
        }
#endif
        return res;
    }

private:
    Engine        eng_;
    std::int64_t  base_seed_;
    std::int64_t  expected_         = 0;
    std::int64_t  last_             = 0;
    std::uint64_t collections_seen_ = 0ULL;
    double        max_pause_us_     = 0.0;
};

// 6. Heterogeneous Sizes + 128B NOSCAN Embeddings + RAII ~T() Destructor Verification
struct Embedding128 {
    float v[32];
};
static_assert(sizeof(Embedding128) == 128);

struct TermNode {
    std::int64_t id;
    TermNode*    next;
    std::int64_t tf;
};

struct DocRecord {
    std::int64_t               doc_id;
    TermNode*                  terms;
    Embedding128*              emb;
    std::atomic<std::int64_t>* dtor_sink;
    ~DocRecord() {
        if (dtor_sink) dtor_sink->fetch_add(1, std::memory_order_relaxed);
    }
};

class HeteroNoscanRaiiKernel final : public benchkit::Kernel {
public:
    static constexpr int kWorkers       = 4;
    static constexpr int kDocsPerWorker = 512;

    HeteroNoscanRaiiKernel(Engine eng, std::uint64_t seed)
        : eng_(eng), base_seed_(static_cast<std::int64_t>((seed % 1021ULL) + 1ULL)) {
        std::int64_t exp = 0;
        for (int w = 0; w < kWorkers; ++w) {
            for (int d = 0; d < kDocsPerWorker; ++d) {
                const std::int64_t v = base_seed_ + w * 29 + d;
                exp += v + (v + 1) + (v + 2) + static_cast<std::int64_t>(v & 15);
            }
        }
        expected_ = exp + static_cast<std::int64_t>(kWorkers * kDocsPerWorker);
    }

    void run_batch(std::size_t batch) override {
        for (std::size_t b = 0; b < batch; ++b) {
            std::atomic<std::int64_t> dtors{0};
            std::atomic<std::int64_t> sum{0};
            {
#if !(DCT8_BENCH_V1 && defined(DCT8_ABI_VERSION) && DCT8_ABI_VERSION >= 2)
#if DCT8_BENCH_V1
                dct8::heap shared_gc({.collect_bytes = 2ULL << 20});
#else
                dct8::space shared_gc({.arena_bytes = 128ULL << 20, .collect_bytes = 2ULL << 20});
#endif
#endif
                std::vector<std::thread> ts;
                ts.reserve(kWorkers);
                for (int w = 0; w < kWorkers; ++w) {
                    ts.emplace_back([&, w] {
                        std::int64_t local = 0;
                        if (eng_ == Engine::kDct8Raw || eng_ == Engine::kDct8Make) {
#if DCT8_BENCH_V1 && defined(DCT8_ABI_VERSION) && DCT8_ABI_VERSION >= 2
                            dct8::heap local_gc({.collect_bytes = 2ULL << 20});
                            local = local_gc.run([&](dct8::scope& sc) {
                                std::int64_t acc = 0;
                                for (int d = 0; d < kDocsPerWorker; ++d) {
                                    const std::int64_t v   = base_seed_ + w * 29 + d;
                                    auto*              t0  = sc.make<TermNode>(v + 1, nullptr, 1).get();
                                    auto*              t1  = sc.make<TermNode>(v + 2, t0, 2).get();
                                    auto*              emb = sc.make<Embedding128>().get();
                                    emb->v[0]              = static_cast<float>(v & 15);
                                    auto* doc              = sc.make<DocRecord>(v, t1, emb, &dtors).get();
                                    acc += doc->doc_id + doc->terms->id + doc->terms->next->id
                                           + static_cast<std::int64_t>(doc->emb->v[0]);
                                }
                                return acc;
                            });
#elif DCT8_BENCH_V1
                            local = shared_gc.run([&](dct8::scope& sc) {
                                std::int64_t acc = 0;
                                for (int d = 0; d < kDocsPerWorker; ++d) {
                                    const std::int64_t v   = base_seed_ + w * 29 + d;
                                    auto*              t0  = sc.make<TermNode>(v + 1, nullptr, 1).get();
                                    auto*              t1  = sc.make<TermNode>(v + 2, t0, 2).get();
                                    auto*              emb = sc.make<Embedding128>().get();
                                    emb->v[0]              = static_cast<float>(v & 15);
                                    auto* doc              = sc.make<DocRecord>(v, t1, emb, &dtors).get();
                                    acc += doc->doc_id + doc->terms->id + doc->terms->next->id
                                           + static_cast<std::int64_t>(doc->emb->v[0]);
                                }
                                return acc;
                            });
#else
                            dct8::guard _(shared_gc);
                            for (int d = 0; d < kDocsPerWorker; ++d) {
                                const std::int64_t v   = base_seed_ + w * 29 + d;
                                auto*              t0  = dct8::make<TermNode>(v + 1, nullptr, 1);
                                auto*              t1  = dct8::make<TermNode>(v + 2, t0, 2);
                                auto*              emb = dct8::make<Embedding128>();
                                emb->v[0]              = static_cast<float>(v & 15);
                                auto* doc              = dct8::make<DocRecord>(v, t1, emb, &dtors);
                                local += doc->doc_id + doc->terms->id + doc->terms->next->id
                                         + static_cast<std::int64_t>(doc->emb->v[0]);
                            }
#endif
                        } else if (eng_ == Engine::kMimalloc) {
                            for (int d = 0; d < kDocsPerWorker; ++d) {
                                const std::int64_t v   = base_seed_ + w * 29 + d;
                                auto*              t0  = ::new (mi_fast_alloc<sizeof(TermNode)>()) TermNode{v + 1, nullptr, 1};
                                auto*              t1  = ::new (mi_fast_alloc<sizeof(TermNode)>()) TermNode{v + 2, t0, 2};
                                auto*              emb = ::new (mi_fast_alloc<sizeof(Embedding128)>()) Embedding128{};
                                emb->v[0]              = static_cast<float>(v & 15);
                                auto* doc = ::new (mi_fast_alloc<sizeof(DocRecord)>()) DocRecord{v, t1, emb, &dtors};
                                local += doc->doc_id + doc->terms->id + doc->terms->next->id
                                         + static_cast<std::int64_t>(doc->emb->v[0]);
                                doc->~DocRecord();
                                mi_fast_free<sizeof(DocRecord)>(doc);
                                mi_fast_free<sizeof(Embedding128)>(emb);
                                mi_fast_free<sizeof(TermNode)>(t1);
                                mi_fast_free<sizeof(TermNode)>(t0);
                            }
                        } else {
                            for (int d = 0; d < kDocsPerWorker; ++d) {
                                const std::int64_t v   = base_seed_ + w * 29 + d;
                                auto*              t0  = ::new (std::malloc(sizeof(TermNode))) TermNode{v + 1, nullptr, 1};
                                auto*              t1  = ::new (std::malloc(sizeof(TermNode))) TermNode{v + 2, t0, 2};
                                auto*              emb = ::new (std::malloc(sizeof(Embedding128))) Embedding128{};
                                emb->v[0]              = static_cast<float>(v & 15);
                                auto* doc = ::new (std::malloc(sizeof(DocRecord))) DocRecord{v, t1, emb, &dtors};
                                local += doc->doc_id + doc->terms->id + doc->terms->next->id
                                         + static_cast<std::int64_t>(doc->emb->v[0]);
                                doc->~DocRecord();
                                std::free(doc);
                                std::free(emb);
                                std::free(t1);
                                std::free(t0);
                            }
                        }
                        sum.fetch_add(local, std::memory_order_relaxed);
                    });
                }
                for (auto& t : ts) t.join();
            } // ~heap() / ~space() runs remaining finalizers deterministically!
            last_ = sum.load(std::memory_order_relaxed) + dtors.load(std::memory_order_relaxed);
            benchkit::do_not_optimize(last_);
        }
    }

    benchkit::VerifyResult verify(std::size_t) override {
        if (last_ != expected_) return {.ok = false, .error = "Hetero/NOSCAN/RAII dtor mismatch"};
        return {.ok = true, .digest = benchkit::mix64(static_cast<std::uint64_t>(last_))};
    }

private:
    Engine       eng_;
    std::int64_t base_seed_;
    std::int64_t expected_ = 0;
    std::int64_t last_     = 0;
};

// 7. Cross-Thread Producer -> Consumer Handoff (`mimalloc-bench` xmalloc analog)
struct MsgPacket {
    std::int64_t seq;
    MsgPacket*   sub;
    std::int64_t tag;
};

struct alignas(64) SpscRing {
    static constexpr std::size_t kCap   = 64;
    static constexpr std::size_t kBatch = 32;
    MsgPacket**                  buf    = nullptr;
    alignas(64) std::atomic<std::size_t> head{0};
    alignas(64) std::atomic<std::size_t> tail{0};
};

#if DCT8_BENCH_V1 && defined(DCT8_ABI_VERSION) && DCT8_ABI_VERSION >= 2
struct ParcelSlot {
    dct8::parcel<MsgPacket> owner;
    MsgPacket*              items[SpscRing::kBatch];
};

struct alignas(64) ParcelSpscRing {
    static constexpr std::size_t CAP = SpscRing::kCap;
    ParcelSlot                   buf[CAP];
    alignas(64) std::atomic<std::size_t> head{0};
    alignas(64) std::atomic<std::size_t> tail{0};
};
#endif

class CrossThreadPipeKernel final : public benchkit::Kernel {
public:
    static constexpr int kPairs    = 2;
    static constexpr int kBatches  = 64;
    static constexpr int kBatchLen = 32;

    CrossThreadPipeKernel(Engine eng, std::uint64_t seed)
        : eng_(eng), base_seed_(static_cast<std::int64_t>((seed % 4093ULL) + 1ULL)) {
        std::int64_t exp = 0;
        for (int p = 0; p < kPairs; ++p) {
            for (int b = 0; b < kBatches; ++b) {
                for (int i = 0; i < kBatchLen; ++i) {
                    const std::int64_t v = base_seed_ + p * 53 + b * 7 + i;
                    exp += v + (v ^ 0x55);
                }
            }
        }
        expected_ = exp;
    }

    void run_batch(std::size_t batch) override {
        for (std::size_t b = 0; b < batch; ++b) {
#if DCT8_BENCH_V1 && defined(DCT8_ABI_VERSION) && DCT8_ABI_VERSION >= 2
            if (eng_ == Engine::kDct8Raw || eng_ == Engine::kDct8Make) {
                ParcelSpscRing            prings[kPairs];
                std::atomic<std::int64_t> total{0};
                std::vector<std::thread>  ts;
                ts.reserve(kPairs * 2);

                for (int p = 0; p < kPairs; ++p) {
                    ts.emplace_back([&, p] {
                        auto&      r = prings[p];
                        MsgPacket* local_batch[SpscRing::kBatch];
                        for (int bi = 0; bi < kBatches; ++bi) {
                            auto parcel = dct8::pack([&](dct8::scope& sc) {
                                for (int i = 0; i < kBatchLen; ++i) {
                                    const std::int64_t v = base_seed_ + p * 53 + bi * 7 + i;
                                    if (eng_ == Engine::kDct8Raw) {
                                        auto* sub      = new MsgPacket{v ^ 0x55, nullptr, 0};
                                        local_batch[i] = new MsgPacket{v, sub, 1};
                                    } else {
                                        auto* sub      = sc.make<MsgPacket>(v ^ 0x55, nullptr, 0).get();
                                        local_batch[i] = sc.make<MsgPacket>(v, sub, 1).get();
                                    }
                                }
                                return dct8::gc<MsgPacket>(local_batch[0]);
                            });
                            const std::size_t h = r.head.load(std::memory_order_relaxed);
                            while (h - r.tail.load(std::memory_order_acquire) >= ParcelSpscRing::CAP - 1) {
                                std::this_thread::yield();
                            }
                            auto& slot = r.buf[h & (ParcelSpscRing::CAP - 1)];
                            slot.owner = std::move(parcel);
                            std::copy_n(local_batch, SpscRing::kBatch, slot.items);
                            r.head.store(h + 1, std::memory_order_release);
                        }
                    });

                    ts.emplace_back([&, p] {
                        auto&        r    = prings[p];
                        std::int64_t csum = 0;
                        for (int bi = 0; bi < kBatches; ++bi) {
                            const std::size_t t = r.tail.load(std::memory_order_relaxed);
                            while (r.head.load(std::memory_order_acquire) == t) {
                                std::this_thread::yield();
                            }
                            auto&                   slot  = r.buf[t & (ParcelSpscRing::CAP - 1)];
                            dct8::parcel<MsgPacket> owner = std::move(slot.owner);
                            MsgPacket*              local_batch[SpscRing::kBatch];
                            std::copy_n(slot.items, SpscRing::kBatch, local_batch);
                            r.tail.store(t + 1, std::memory_order_release);
                            for (int i = 0; i < kBatchLen; ++i) {
                                const MsgPacket* m = local_batch[i];
                                csum += m->seq + m->sub->seq;
                            }
                        } // ~parcel() drops batch block in O(1)!
                        total.fetch_add(csum, std::memory_order_relaxed);
                    });
                }
                for (auto& t : ts) t.join();
                last_ = total.load(std::memory_order_relaxed);
                benchkit::do_not_optimize(last_);
                continue;
            }
#endif
#if DCT8_BENCH_V1 && (!defined(DCT8_ABI_VERSION) || DCT8_ABI_VERSION < 2)
            dct8::heap                         shared_gc({.collect_bytes = 4ULL << 20});
            std::vector<dct8::root<MsgPacket*>> ring_roots;
#elif !DCT8_BENCH_V1
            dct8::space                       shared_gc({.arena_bytes = 128ULL << 20, .collect_bytes = 4ULL << 20});
            std::vector<dct8::var<MsgPacket*>> ring_roots;
#endif
            SpscRing                rings[kPairs];
            std::vector<MsgPacket*> raw_backing[kPairs];
            if (eng_ == Engine::kDct8Raw || eng_ == Engine::kDct8Make) {
#if DCT8_BENCH_V1 && (!defined(DCT8_ABI_VERSION) || DCT8_ABI_VERSION < 2)
                ring_roots.reserve(kPairs);
                shared_gc.run([&](dct8::scope& sc) {
                    for (int p = 0; p < kPairs; ++p) {
                        rings[p].buf = new MsgPacket*[SpscRing::kCap * SpscRing::kBatch]();
                        ring_roots.push_back(sc.pin(dct8::gc<MsgPacket*>(rings[p].buf)));
                    }
                });
#elif !DCT8_BENCH_V1
                ring_roots.reserve(kPairs);
                shared_gc.run([&] {
                    for (int p = 0; p < kPairs; ++p) {
                        rings[p].buf = new MsgPacket*[SpscRing::kCap * SpscRing::kBatch]();
                        ring_roots.emplace_back(shared_gc, rings[p].buf);
                    }
                });
#endif
            } else {
                for (int p = 0; p < kPairs; ++p) {
                    raw_backing[p].assign(SpscRing::kCap * SpscRing::kBatch, nullptr);
                    rings[p].buf = raw_backing[p].data();
                }
            }

            std::atomic<std::int64_t> total{0};
            std::vector<std::thread>  ts;
            ts.reserve(kPairs * 2);

            for (int p = 0; p < kPairs; ++p) {
                ts.emplace_back([&, p] {
                    auto&      r = rings[p];
                    MsgPacket* local_batch[SpscRing::kBatch];
                    if (eng_ == Engine::kDct8Raw || eng_ == Engine::kDct8Make) {
#if DCT8_BENCH_V1 && (!defined(DCT8_ABI_VERSION) || DCT8_ABI_VERSION < 2)
                        shared_gc.run([&](dct8::scope& sc) {
                            for (int bi = 0; bi < kBatches; ++bi) {
                                for (int i = 0; i < kBatchLen; ++i) {
                                    const std::int64_t v = base_seed_ + p * 53 + bi * 7 + i;
                                    if (eng_ == Engine::kDct8Raw) {
                                        auto* sub      = new MsgPacket{v ^ 0x55, nullptr, 0};
                                        local_batch[i] = new MsgPacket{v, sub, 1};
                                    } else {
                                        auto* sub      = sc.make<MsgPacket>(v ^ 0x55, nullptr, 0).get();
                                        local_batch[i] = sc.make<MsgPacket>(v, sub, 1).get();
                                    }
                                }
                                const std::size_t h = r.head.load(std::memory_order_relaxed);
                                while (h - r.tail.load(std::memory_order_acquire) >= SpscRing::kCap - 1) {
                                    sc.safepoint();
                                    std::this_thread::yield();
                                }
                                MsgPacket** dst = r.buf + ((h & (SpscRing::kCap - 1)) * SpscRing::kBatch);
                                std::copy_n(local_batch, SpscRing::kBatch, dst);
                                r.head.store(h + 1, std::memory_order_release);
                            }
                        });
#elif !DCT8_BENCH_V1
                        dct8::guard _(shared_gc);
                        for (int bi = 0; bi < kBatches; ++bi) {
                            for (int i = 0; i < kBatchLen; ++i) {
                                const std::int64_t v = base_seed_ + p * 53 + bi * 7 + i;
                                if (eng_ == Engine::kDct8Raw) {
                                    auto* sub      = new MsgPacket{v ^ 0x55, nullptr, 0};
                                    local_batch[i] = new MsgPacket{v, sub, 1};
                                } else {
                                    auto* sub      = dct8::make<MsgPacket>(v ^ 0x55, nullptr, 0);
                                    local_batch[i] = dct8::make<MsgPacket>(v, sub, 1);
                                }
                            }
                            const std::size_t h = r.head.load(std::memory_order_relaxed);
                            while (h - r.tail.load(std::memory_order_acquire) >= SpscRing::kCap - 1) {
                                dct8::poll();
                                std::this_thread::yield();
                            }
                            MsgPacket** dst = r.buf + ((h & (SpscRing::kCap - 1)) * SpscRing::kBatch);
                            std::copy_n(local_batch, SpscRing::kBatch, dst);
                            r.head.store(h + 1, std::memory_order_release);
                        }
#endif
                    } else {
                        for (int bi = 0; bi < kBatches; ++bi) {
                            for (int i = 0; i < kBatchLen; ++i) {
                                const std::int64_t v = base_seed_ + p * 53 + bi * 7 + i;
                                if (eng_ == Engine::kMimalloc) {
                                    auto* sub      = ::new (mi_fast_alloc<sizeof(MsgPacket)>()) MsgPacket{v ^ 0x55, nullptr, 0};
                                    local_batch[i] = ::new (mi_fast_alloc<sizeof(MsgPacket)>()) MsgPacket{v, sub, 1};
                                } else {
                                    auto* sub      = ::new (std::malloc(sizeof(MsgPacket))) MsgPacket{v ^ 0x55, nullptr, 0};
                                    local_batch[i] = ::new (std::malloc(sizeof(MsgPacket))) MsgPacket{v, sub, 1};
                                }
                            }
                            const std::size_t h = r.head.load(std::memory_order_relaxed);
                            while (h - r.tail.load(std::memory_order_acquire) >= SpscRing::kCap - 1) {
                                std::this_thread::yield();
                            }
                            MsgPacket** dst = r.buf + ((h & (SpscRing::kCap - 1)) * SpscRing::kBatch);
                            std::copy_n(local_batch, SpscRing::kBatch, dst);
                            r.head.store(h + 1, std::memory_order_release);
                        }
                    }
                });

                ts.emplace_back([&, p] {
                    auto&        r    = rings[p];
                    std::int64_t csum = 0;
                    MsgPacket*   local_batch[SpscRing::kBatch];
                    if (eng_ == Engine::kDct8Raw || eng_ == Engine::kDct8Make) {
#if DCT8_BENCH_V1 && (!defined(DCT8_ABI_VERSION) || DCT8_ABI_VERSION < 2)
                        csum = shared_gc.run([&](dct8::scope& sc) {
                            std::int64_t s = 0;
                            for (int bi = 0; bi < kBatches; ++bi) {
                                const std::size_t t = r.tail.load(std::memory_order_relaxed);
                                while (r.head.load(std::memory_order_acquire) == t) {
                                    sc.safepoint();
                                    std::this_thread::yield();
                                }
                                MsgPacket** src = r.buf + ((t & (SpscRing::kCap - 1)) * SpscRing::kBatch);
                                std::copy_n(src, SpscRing::kBatch, local_batch);
                                std::fill_n(src, SpscRing::kBatch, nullptr);
                                r.tail.store(t + 1, std::memory_order_release);
                                for (int i = 0; i < kBatchLen; ++i) {
                                    MsgPacket* m = local_batch[i];
                                    s += m->seq + m->sub->seq;
                                }
                            }
                            return s;
                        });
#elif !DCT8_BENCH_V1
                        dct8::guard _(shared_gc);
                        for (int bi = 0; bi < kBatches; ++bi) {
                            const std::size_t t = r.tail.load(std::memory_order_relaxed);
                            while (r.head.load(std::memory_order_acquire) == t) {
                                dct8::poll();
                                std::this_thread::yield();
                            }
                            MsgPacket** src = r.buf + ((t & (SpscRing::kCap - 1)) * SpscRing::kBatch);
                            std::copy_n(src, SpscRing::kBatch, local_batch);
                            std::fill_n(src, SpscRing::kBatch, nullptr);
                            r.tail.store(t + 1, std::memory_order_release);
                            for (int i = 0; i < kBatchLen; ++i) {
                                MsgPacket* m = local_batch[i];
                                csum += m->seq + m->sub->seq;
                            }
                        }
#endif
                    } else {
                        for (int bi = 0; bi < kBatches; ++bi) {
                            const std::size_t t = r.tail.load(std::memory_order_relaxed);
                            while (r.head.load(std::memory_order_acquire) == t) {
                                std::this_thread::yield();
                            }
                            MsgPacket** src = r.buf + ((t & (SpscRing::kCap - 1)) * SpscRing::kBatch);
                            std::copy_n(src, SpscRing::kBatch, local_batch);
                            std::fill_n(src, SpscRing::kBatch, nullptr);
                            r.tail.store(t + 1, std::memory_order_release);
                            for (int i = 0; i < kBatchLen; ++i) {
                                MsgPacket* m = local_batch[i];
                                csum += m->seq + m->sub->seq;
                                if (eng_ == Engine::kMimalloc) {
                                    mi_fast_free<sizeof(MsgPacket)>(m->sub);
                                    mi_fast_free<sizeof(MsgPacket)>(m);
                                } else {
                                    std::free(m->sub);
                                    std::free(m);
                                }
                            }
                        }
                    }
                    total.fetch_add(csum, std::memory_order_relaxed);
                });
            }
            for (auto& t : ts) t.join();
            last_ = total.load(std::memory_order_relaxed);
            benchkit::do_not_optimize(last_);
        }
    }

    benchkit::VerifyResult verify(std::size_t) override {
        if (last_ != expected_) return {.ok = false, .error = "CrossThreadPipe mismatch"};
        return {.ok = true, .digest = benchkit::mix64(static_cast<std::uint64_t>(last_))};
    }

private:
    Engine       eng_;
    std::int64_t base_seed_;
    std::int64_t expected_ = 0;
    std::int64_t last_     = 0;
};

// 8. Hard Real-Time Unmanaged Thread Isolation (W7)
class RealtimeIsolationKernel final : public benchkit::Kernel {
public:
    static constexpr int kGcWorkers      = 3;
    static constexpr int kDepth          = 8;
    static constexpr int kTreesPerWorker = 6;

    RealtimeIsolationKernel(Engine eng, std::uint64_t seed)
        : eng_(eng), base_seed_(static_cast<std::int64_t>((seed % 4093ULL) + 5ULL)) {
        std::int64_t exp = 0;
        for (int w = 0; w < kGcWorkers; ++w) {
            for (int r = 0; r < kTreesPerWorker; ++r) {
                exp += oracle_tree(kDepth, base_seed_ + w * 17 + r);
            }
        }
        expected_ = exp;
    }

    void run_batch(std::size_t batch) override {
        ticks_us_.clear();
        for (std::size_t b = 0; b < batch; ++b) {
#if !(DCT8_BENCH_V1 && defined(DCT8_ABI_VERSION) && DCT8_ABI_VERSION >= 2)
#if DCT8_BENCH_V1
            dct8::heap shared_gc({.collect_bytes = 1ULL << 20});
#else
            dct8::space shared_gc({.arena_bytes = 128ULL << 20, .collect_bytes = 1ULL << 20});
#endif
#endif
            std::atomic<bool>         done{false};
            std::atomic<std::int64_t> sum{0};

            std::thread rt_thread([&] {
                std::uint64_t dsp = static_cast<std::uint64_t>(base_seed_);
                while (!done.load(std::memory_order_acquire)) {
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int k = 0; k < 256; ++k) {
                        dsp = dsp * 6364136223846793005ULL + 1442695040888963407ULL;
                    }
                    benchkit::do_not_optimize(dsp);
                    ticks_us_.push_back(
                        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
                }
            });

            std::vector<std::thread> workers;
            workers.reserve(kGcWorkers);
            for (int w = 0; w < kGcWorkers; ++w) {
                workers.emplace_back([&, w] {
                    std::int64_t local = 0;
#if DCT8_BENCH_V1 && defined(DCT8_ABI_VERSION) && DCT8_ABI_VERSION >= 2
                    dct8::heap local_gc({.collect_bytes = 1ULL << 20});
#endif
                    for (int r = 0; r < kTreesPerWorker; ++r) {
                        const std::int64_t rv = base_seed_ + w * 17 + r;
                        if (eng_ == Engine::kDct8Raw) {
#if DCT8_BENCH_V1 && defined(DCT8_ABI_VERSION) && DCT8_ABI_VERSION >= 2
                            local += local_gc.run([&](dct8::scope&) { return walk_tree(build_raw(kDepth, rv)); });
#elif DCT8_BENCH_V1
                            local += shared_gc.run([&](dct8::scope&) { return walk_tree(build_raw(kDepth, rv)); });
#else
                            dct8::guard _(shared_gc);
                            local += walk_tree(build_raw(kDepth, rv));
#endif
                        } else if (eng_ == Engine::kDct8Make) {
#if DCT8_BENCH_V1 && defined(DCT8_ABI_VERSION) && DCT8_ABI_VERSION >= 2
                            local += local_gc.run([&](dct8::scope& sc) { return walk_tree(build_make(sc, kDepth, rv)); });
#elif DCT8_BENCH_V1
                            local += shared_gc.run([&](dct8::scope& sc) { return walk_tree(build_make(sc, kDepth, rv)); });
#else
                            dct8::guard _(shared_gc);
                            local += walk_tree(build_make(kDepth, rv));
#endif
                        } else if (eng_ == Engine::kMimalloc) {
                            TreeNode* root = build_mi(kDepth, rv);
                            local += walk_tree(root);
                            free_mi(root);
                        } else {
                            TreeNode* root = build_sys(kDepth, rv);
                            local += walk_tree(root);
                            free_sys(root);
                        }
                    }
                    sum.fetch_add(local, std::memory_order_relaxed);
                });
            }
            for (auto& t : workers) t.join();
            done.store(true, std::memory_order_release);
            rt_thread.join();

            last_ = sum.load(std::memory_order_relaxed);
            benchkit::do_not_optimize(last_);
        }
    }

    benchkit::VerifyResult verify(std::size_t) override {
        if (last_ != expected_) return {.ok = false, .error = "RealtimeIsolation mismatch"};
        double p99    = 0.0;
        double max_us = 0.0;
        if (!ticks_us_.empty()) {
            std::sort(ticks_us_.begin(), ticks_us_.end());
            p99    = ticks_us_[std::min(ticks_us_.size() - 1, (ticks_us_.size() * 99) / 100)];
            max_us = ticks_us_.back();
        }
        return {
            .ok     = true,
            .digest = benchkit::mix64(static_cast<std::uint64_t>(last_)),
            .aux    = {{"rt_p99_us", p99}, {"rt_max_us", max_us}},
        };
    }

private:
    Engine              eng_;
    std::int64_t        base_seed_;
    std::int64_t        expected_ = 0;
    std::int64_t        last_     = 0;
    std::vector<double> ticks_us_;
};

#if DCT8_BENCH_V1

// Portable current resident set size (RSS) query in bytes for aux metrics.
std::uint64_t current_rss_bytes() noexcept {
#if defined(__APPLE__)
    mach_task_basic_info   info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (::task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                    reinterpret_cast<task_info_t>(&info), &count)
        == KERN_SUCCESS) {
        return static_cast<std::uint64_t>(info.resident_size);
    }
    return 0ULL;
#elif defined(__linux__)
    std::FILE* fp = std::fopen("/proc/self/statm", "r");
    if (!fp) return 0ULL;
    unsigned long size_pages     = 0;
    unsigned long resident_pages = 0;
    const int     n              = std::fscanf(fp, "%lu %lu", &size_pages, &resident_pages);
    std::fclose(fp);
    (void)size_pages;
    if (n != 2) return 0ULL;
    const long page = ::sysconf(_SC_PAGESIZE);
    return (page > 0) ? (static_cast<std::uint64_t>(resident_pages) * static_cast<std::uint64_t>(page))
                      : (static_cast<std::uint64_t>(resident_pages) * 4096ULL);
#else
    return 0ULL;
#endif
}

// Inline Layer-1 4-instruction hot-bin bump fast path matching <dct8/jit_abi.h>.
[[gnu::always_inline]] inline void* jit_hotbin_alloc(dct8_thread_hot* tls,
                                                     dct8_type_handle h) noexcept {
    dct8_bump_bin* const bin  = &tls->bins[h.hot_bin];
    const std::uintptr_t p    = bin->cursor;
    const std::uintptr_t next = p + h.stride_bytes;
#if defined(__GNUC__) || defined(__clang__)
    if (__builtin_expect(next <= bin->limit, 1)) {
#else
    if (next <= bin->limit) {
#endif
        bin->cursor = next;
        return reinterpret_cast<void*>(p);
    }
    return ::dct8_alloc_slow(tls, h.type_id);
}

// Typed C++20 wrapper over Layer-1 DCT8_RECLAIM_MANUAL hot-bin slots (`dct8-make` column).
template <typename T>
class ManualHotBin {
public:
    ManualHotBin() noexcept = default;
    explicit ManualHotBin(dct8_heap_t* heap) noexcept {
        dct8_type_meta meta{};
        meta.byte_size    = static_cast<std::uint32_t>(sizeof(T));
        meta.align        = static_cast<std::uint16_t>(alignof(T) > 8U ? alignof(T) : 8U);
        meta.reclaim_mode = DCT8_RECLAIM_MANUAL;
        meta.scan_kind    = DCT8_SCAN_POINTER_FREE;
        meta.flags        = DCT8_TYPE_HOT_BIN;
        handle_           = ::dct8_register_type(heap, &meta);
    }

    template <typename... Args>
    [[gnu::always_inline]] T* make(dct8_thread_hot* tls, Args&&... args) const noexcept {
        void* mem = jit_hotbin_alloc(tls, handle_);
        if (!mem) return nullptr;
        if constexpr (sizeof...(Args) == 0U) {
            return ::new (mem) T;
        } else if constexpr (std::is_constructible_v<T, Args...>) {
            return ::new (mem) T(std::forward<Args>(args)...);
        } else {
            return ::new (mem) T{std::forward<Args>(args)...};
        }
    }

    static void destroy(T* p) noexcept {
        if (!p) return;
        p->~T();
        ::dct8_manual_free(p);
    }

    [[nodiscard]] dct8_type_handle handle() const noexcept { return handle_; }

private:
    dct8_type_handle handle_{};
};

// 9a. Layer-1 JIT Manual Hot-Bin Allocation & Free (`bins[0..7]`, 96B SWAR Note + mixed slots)
template <std::size_t kBytes>
struct ManualSlot {
    static constexpr std::size_t kWords = kBytes / sizeof(std::uint64_t);
    std::uint64_t                words[kWords];
};

struct SwarNote96 {
    std::uint64_t header;
    std::uint64_t tags;
    void*         aux64;
    void*         tag48;
    void*         extra;
    std::uint64_t extra_kind;
    std::uint64_t payload[6];
};
static_assert(sizeof(SwarNote96) == 96);
static_assert(sizeof(ManualSlot<64>) == 64);
static_assert(sizeof(ManualSlot<48>) == 48);
static_assert(sizeof(ManualSlot<32>) == 32);
static_assert(sizeof(ManualSlot<80>) == 80);
static_assert(sizeof(ManualSlot<112>) == 112);
static_assert(sizeof(ManualSlot<128>) == 128);
static_assert(sizeof(ManualSlot<16>) == 16);

class JitManualHotbinSerialKernel final : public benchkit::Kernel {
public:
    static constexpr std::size_t   kRounds         = 8;
    static constexpr std::size_t   kWindow         = 512;
    static constexpr std::size_t   kItemsPerBundle = 4;
    static constexpr std::uint64_t kWorkUnits      = kRounds * kWindow * kItemsPerBundle;

    static constexpr std::array<std::size_t, 5> kExtraSizes = {32, 80, 112, 128, 16};

    JitManualHotbinSerialKernel(Engine eng, std::uint64_t seed) : eng_(eng), seed_(seed) {
        std::uint64_t acc = 0;
        for (std::size_t r = 0; r < kRounds; ++r) {
            for (std::size_t i = 0; i < kWindow; ++i) {
                const std::uint64_t v = benchkit::mix64(seed_ + r * 1009ULL + i * 17ULL);
                const std::size_t   k = (r + i) % 5U;
                const std::uint64_t bundle_sum =
                    v + (v + 1ULL) + (v + 5ULL) + (v + 2ULL) + (v ^ 0x64ULL) + (v + 3ULL)
                    + (v ^ 0x48ULL) + (v + 4ULL + k) + (v ^ (0x10ULL * (k + 1ULL)));
                acc ^= bundle_sum;
                acc ^= 1ULL; // in_managed_pool_hot hit
            }
            acc ^= 0ULL; // in_managed_pool_hot stack miss
        }
        expected_ = acc;
    }

    void run_batch(std::size_t batch) override {
        std::uint64_t stack_sentinel = 0xDEADBEEFULL;
        leaked_bytes_                = 0;

        if (eng_ == Engine::kDct8Raw) {
            dct8_heap_t* heap = ::dct8_heap_create(nullptr);
            if (!heap) return;

            constexpr std::array<std::uint32_t, 8> kBinSizes = {96, 64, 48, 32, 80, 112, 128, 16};
            std::array<dct8_type_handle, 8>        handles{};
            for (std::size_t idx = 0; idx < 8U; ++idx) {
                dct8_type_meta meta{};
                meta.byte_size    = kBinSizes[idx];
                meta.align        = 8;
                meta.reclaim_mode = DCT8_RECLAIM_MANUAL;
                meta.scan_kind    = DCT8_SCAN_POINTER_FREE;
                meta.flags        = DCT8_TYPE_HOT_BIN;
                handles[idx]      = ::dct8_register_type(heap, &meta);
            }

            dct8_thread_hot* const tls = ::dct8_tls_hot();
            const std::uint64_t    tok = ::dct8_thread_attach(heap, 0);

            SwarNote96* notes[kWindow];
            for (std::size_t b = 0; b < batch; ++b) {
                std::uint64_t acc = 0;
                for (std::size_t r = 0; r < kRounds; ++r) {
                    for (std::size_t i = 0; i < kWindow; ++i) {
                        const std::uint64_t v = benchkit::mix64(seed_ + r * 1009ULL + i * 17ULL);
                        const std::size_t   k = (r + i) % 5U;

                        auto* note = static_cast<SwarNote96*>(jit_hotbin_alloc(tls, handles[0]));
                        auto* a64  = static_cast<ManualSlot<64>*>(jit_hotbin_alloc(tls, handles[1]));
                        auto* t48  = static_cast<ManualSlot<48>*>(jit_hotbin_alloc(tls, handles[2]));
                        void* ext  = jit_hotbin_alloc(tls, handles[3U + k]);

                        a64->words[0] = v + 2ULL;
                        a64->words[7] = v ^ 0x64ULL;
                        t48->words[0] = v + 3ULL;
                        t48->words[5] = v ^ 0x48ULL;
                        auto*             ext_w = static_cast<std::uint64_t*>(ext);
                        const std::size_t lastw = (kExtraSizes[k] / sizeof(std::uint64_t)) - 1U;
                        ext_w[0]                = v + 4ULL + k;
                        ext_w[lastw]            = v ^ (0x10ULL * (k + 1ULL));

                        note->header     = v;
                        note->tags       = v ^ 0xA5A5ULL;
                        note->aux64      = a64;
                        note->tag48      = t48;
                        note->extra      = ext;
                        note->extra_kind = k;
                        note->payload[0] = v + 1ULL;
                        note->payload[5] = v + 5ULL;
                        notes[i]         = note;
                    }
                    benchkit::clobber_memory();
                    for (std::size_t i = 0; i < kWindow; ++i) {
                        SwarNote96*       n     = notes[i];
                        auto*             a64   = static_cast<ManualSlot<64>*>(n->aux64);
                        auto*             t48   = static_cast<ManualSlot<48>*>(n->tag48);
                        auto*             ext_w = static_cast<std::uint64_t*>(n->extra);
                        const std::size_t k     = static_cast<std::size_t>(n->extra_kind);
                        const std::size_t lastw = (kExtraSizes[k] / sizeof(std::uint64_t)) - 1U;
                        const std::uint64_t bundle_sum =
                            n->header + n->payload[0] + n->payload[5] + a64->words[0]
                            + a64->words[7] + t48->words[0] + t48->words[5] + ext_w[0]
                            + ext_w[lastw];
                        acc ^= bundle_sum;
                        acc ^= static_cast<std::uint64_t>(::dct8_in_managed_pool_hot(tls, n));
                        ::dct8_manual_free(n->extra);
                        ::dct8_manual_free(n->tag48);
                        ::dct8_manual_free(n->aux64);
                        ::dct8_manual_free(n);
                    }
                    acc ^= (static_cast<std::uint64_t>(
                                ::dct8_in_managed_pool_hot(tls, &stack_sentinel))
                            << 1U);
                }
                last_ = acc;
                benchkit::do_not_optimize(last_);
            }

            ::dct8_thread_detach(tok);
            dct8_heap_stats st{};
            ::dct8_heap_stats_read(heap, &st);
            leaked_bytes_ = st.manual_live_bytes;
            ::dct8_heap_destroy(heap);
            return;
        }

        if (eng_ == Engine::kDct8Make) {
            dct8_heap_t* heap = ::dct8_heap_create(nullptr);
            if (!heap) return;

            ManualHotBin<SwarNote96>      bin96(heap);
            ManualHotBin<ManualSlot<64>>  bin64(heap);
            ManualHotBin<ManualSlot<48>>  bin48(heap);
            ManualHotBin<ManualSlot<32>>  bin32(heap);
            ManualHotBin<ManualSlot<80>>  bin80(heap);
            ManualHotBin<ManualSlot<112>> bin112(heap);
            ManualHotBin<ManualSlot<128>> bin128(heap);
            ManualHotBin<ManualSlot<16>>  bin16(heap);

            dct8_thread_hot* const tls = ::dct8_tls_hot();
            const std::uint64_t    tok = ::dct8_thread_attach(heap, 0);

            SwarNote96* notes[kWindow];
            for (std::size_t b = 0; b < batch; ++b) {
                std::uint64_t acc = 0;
                for (std::size_t r = 0; r < kRounds; ++r) {
                    for (std::size_t i = 0; i < kWindow; ++i) {
                        const std::uint64_t v = benchkit::mix64(seed_ + r * 1009ULL + i * 17ULL);
                        const std::size_t   k = (r + i) % 5U;

                        auto* a64 = bin64.make(tls);
                        auto* t48 = bin48.make(tls);
                        void* ext = nullptr;
                        switch (k) {
                            case 0: ext = bin32.make(tls); break;
                            case 1: ext = bin80.make(tls); break;
                            case 2: ext = bin112.make(tls); break;
                            case 3: ext = bin128.make(tls); break;
                            default: ext = bin16.make(tls); break;
                        }
                        a64->words[0] = v + 2ULL;
                        a64->words[7] = v ^ 0x64ULL;
                        t48->words[0] = v + 3ULL;
                        t48->words[5] = v ^ 0x48ULL;
                        auto*             ext_w = static_cast<std::uint64_t*>(ext);
                        const std::size_t lastw = (kExtraSizes[k] / sizeof(std::uint64_t)) - 1U;
                        ext_w[0]                = v + 4ULL + k;
                        ext_w[lastw]            = v ^ (0x10ULL * (k + 1ULL));

                        auto* note       = bin96.make(tls);
                        note->header     = v;
                        note->tags       = v ^ 0xA5A5ULL;
                        note->aux64      = a64;
                        note->tag48      = t48;
                        note->extra      = ext;
                        note->extra_kind = k;
                        note->payload[0] = v + 1ULL;
                        note->payload[5] = v + 5ULL;
                        notes[i]         = note;
                    }
                    benchkit::clobber_memory();
                    for (std::size_t i = 0; i < kWindow; ++i) {
                        SwarNote96*       n     = notes[i];
                        auto*             a64   = static_cast<ManualSlot<64>*>(n->aux64);
                        auto*             t48   = static_cast<ManualSlot<48>*>(n->tag48);
                        auto*             ext_w = static_cast<std::uint64_t*>(n->extra);
                        const std::size_t k     = static_cast<std::size_t>(n->extra_kind);
                        const std::size_t lastw = (kExtraSizes[k] / sizeof(std::uint64_t)) - 1U;
                        const std::uint64_t bundle_sum =
                            n->header + n->payload[0] + n->payload[5] + a64->words[0]
                            + a64->words[7] + t48->words[0] + t48->words[5] + ext_w[0]
                            + ext_w[lastw];
                        acc ^= bundle_sum;
                        acc ^= static_cast<std::uint64_t>(::dct8_in_managed_pool_hot(tls, n));
                        switch (k) {
                            case 0: ManualHotBin<ManualSlot<32>>::destroy(static_cast<ManualSlot<32>*>(n->extra)); break;
                            case 1: ManualHotBin<ManualSlot<80>>::destroy(static_cast<ManualSlot<80>*>(n->extra)); break;
                            case 2: ManualHotBin<ManualSlot<112>>::destroy(static_cast<ManualSlot<112>*>(n->extra)); break;
                            case 3: ManualHotBin<ManualSlot<128>>::destroy(static_cast<ManualSlot<128>*>(n->extra)); break;
                            default: ManualHotBin<ManualSlot<16>>::destroy(static_cast<ManualSlot<16>*>(n->extra)); break;
                        }
                        ManualHotBin<ManualSlot<48>>::destroy(t48);
                        ManualHotBin<ManualSlot<64>>::destroy(a64);
                        ManualHotBin<SwarNote96>::destroy(n);
                    }
                    acc ^= (static_cast<std::uint64_t>(
                                ::dct8_in_managed_pool_hot(tls, &stack_sentinel))
                            << 1U);
                }
                last_ = acc;
                benchkit::do_not_optimize(last_);
            }

            ::dct8_thread_detach(tok);
            dct8_heap_stats st{};
            ::dct8_heap_stats_read(heap, &st);
            leaked_bytes_ = st.manual_live_bytes;
            ::dct8_heap_destroy(heap);
            return;
        }

        SwarNote96* notes[kWindow];
        for (std::size_t b = 0; b < batch; ++b) {
            std::uint64_t acc = 0;
            for (std::size_t r = 0; r < kRounds; ++r) {
                for (std::size_t i = 0; i < kWindow; ++i) {
                    const std::uint64_t v  = benchkit::mix64(seed_ + r * 1009ULL + i * 17ULL);
                    const std::size_t   k  = (r + i) % 5U;
                    const std::size_t   es = kExtraSizes[k];

                    SwarNote96*     note = nullptr;
                    ManualSlot<64>* a64  = nullptr;
                    ManualSlot<48>* t48  = nullptr;
                    void*           ext  = nullptr;
                    if (eng_ == Engine::kMimalloc) {
                        note = static_cast<SwarNote96*>(mi_fast_alloc<96>());
                        a64  = static_cast<ManualSlot<64>*>(mi_fast_alloc<64>());
                        t48  = static_cast<ManualSlot<48>*>(mi_fast_alloc<48>());
                        ext  = ::mi_malloc_small(es);
                    } else {
                        note = static_cast<SwarNote96*>(std::malloc(96));
                        a64  = static_cast<ManualSlot<64>*>(std::malloc(64));
                        t48  = static_cast<ManualSlot<48>*>(std::malloc(48));
                        ext  = std::malloc(es);
                    }

                    a64->words[0]           = v + 2ULL;
                    a64->words[7]           = v ^ 0x64ULL;
                    t48->words[0]           = v + 3ULL;
                    t48->words[5]           = v ^ 0x48ULL;
                    auto*             ext_w = static_cast<std::uint64_t*>(ext);
                    const std::size_t lastw = (es / sizeof(std::uint64_t)) - 1U;
                    ext_w[0]                = v + 4ULL + k;
                    ext_w[lastw]            = v ^ (0x10ULL * (k + 1ULL));

                    note->header     = v;
                    note->tags       = v ^ 0xA5A5ULL;
                    note->aux64      = a64;
                    note->tag48      = t48;
                    note->extra      = ext;
                    note->extra_kind = k;
                    note->payload[0] = v + 1ULL;
                    note->payload[5] = v + 5ULL;
                    notes[i]         = note;
                }
                benchkit::clobber_memory();
                for (std::size_t i = 0; i < kWindow; ++i) {
                    SwarNote96*       n     = notes[i];
                    auto*             a64   = static_cast<ManualSlot<64>*>(n->aux64);
                    auto*             t48   = static_cast<ManualSlot<48>*>(n->tag48);
                    auto*             ext_w = static_cast<std::uint64_t*>(n->extra);
                    const std::size_t k     = static_cast<std::size_t>(n->extra_kind);
                    const std::size_t es    = kExtraSizes[k];
                    const std::size_t lastw = (es / sizeof(std::uint64_t)) - 1U;
                    const std::uint64_t bundle_sum =
                        n->header + n->payload[0] + n->payload[5] + a64->words[0] + a64->words[7]
                        + t48->words[0] + t48->words[5] + ext_w[0] + ext_w[lastw];
                    acc ^= bundle_sum;
                    acc ^= 1ULL;
                    if (eng_ == Engine::kMimalloc) {
                        ::mi_free_size(n->extra, es);
                        mi_fast_free<48>(t48);
                        mi_fast_free<64>(a64);
                        mi_fast_free<96>(n);
                    } else {
                        std::free(n->extra);
                        std::free(t48);
                        std::free(a64);
                        std::free(n);
                    }
                }
            }
            last_ = acc;
            benchkit::do_not_optimize(last_);
        }
    }

    benchkit::VerifyResult verify(std::size_t) override {
        if (leaked_bytes_ != 0) {
            return {.ok = false, .error = "JitManualHotbin serial leaked manual bytes"};
        }
        if (last_ != expected_) {
            return {.ok = false, .error = "JitManualHotbin serial digest mismatch"};
        }
        return {.ok = true, .digest = benchkit::mix64(last_)};
    }

private:
    Engine        eng_;
    std::uint64_t seed_;
    std::uint64_t expected_     = 0;
    std::uint64_t last_         = 0;
    std::uint64_t leaked_bytes_ = 0;
};

// 9b. Cross-Thread 96B Manual Hot-Bin Producer -> Consumer Remote Free & Orphan Reclamation (t4)
struct ManualNote96 {
    std::uint64_t seq;
    std::uint64_t tag;
    std::uint64_t data[10];
};
static_assert(sizeof(ManualNote96) == 96);

struct alignas(64) ManualSpscRing {
    static constexpr std::size_t kCap   = 64;
    static constexpr std::size_t kBatch = 32;
    ManualNote96*                buf[kCap * kBatch]{};
    alignas(64) std::atomic<std::size_t> head{0};
    alignas(64) std::atomic<std::size_t> tail{0};
    alignas(64) std::atomic<bool>        producer_done{false};
};

class JitManualXThreadKernel final : public benchkit::Kernel {
public:
    static constexpr std::size_t   kPairs     = 2;
    static constexpr std::size_t   kBatches   = 96;
    static constexpr std::size_t   kBatchLen  = 32;
    static constexpr std::uint64_t kWorkUnits = kPairs * kBatches * kBatchLen;

    JitManualXThreadKernel(Engine eng, std::uint64_t seed)
        : eng_(eng), base_seed_((seed % 4093ULL) + 1ULL) {
        std::uint64_t exp = 0;
        for (std::size_t p = 0; p < kPairs; ++p) {
            for (std::size_t bi = 0; bi < kBatches; ++bi) {
                for (std::size_t i = 0; i < kBatchLen; ++i) {
                    const std::uint64_t v =
                        benchkit::mix64(base_seed_ + p * 10007ULL + bi * 131ULL + i);
                    exp += v + (v ^ 0x9696ULL) + (v + 3ULL) + (v ^ 0x55AAULL);
                }
            }
        }
        expected_ = exp;
    }

    void run_batch(std::size_t batch) override {
        pool_ok_            = true;
        orphan_observed_ok_ = true;
        orphan_delta_       = 0;

        for (std::size_t b = 0; b < batch; ++b) {
            dct8_heap_stats pre_orph{};
            if (eng_ == Engine::kDct8Raw || eng_ == Engine::kDct8Make) {
                ::dct8_heap_stats_read(nullptr, &pre_orph);
            }

            ManualSpscRing             rings[kPairs];
            std::atomic<std::uint64_t> total{0};
            std::atomic<std::size_t>   orphan_observed{0};
            std::atomic<bool>          all_in_pool{true};
            std::vector<std::thread>   ts;
            ts.reserve(kPairs * 2U);

            for (std::size_t p = 0; p < kPairs; ++p) {
                // Producer allocates 96B MANUAL slots on its own thread-local heap, then destroys
                // the heap while final batches drain -> exercises remote-free + orphan reclamation!
                ts.emplace_back([&, p] {
                    auto&         r = rings[p];
                    ManualNote96* local_batch[ManualSpscRing::kBatch];

                    if (eng_ == Engine::kDct8Raw || eng_ == Engine::kDct8Make) {
                        dct8_heap_t* th_heap = ::dct8_heap_create(nullptr);
                        ManualHotBin<ManualNote96> mbin(th_heap);
                        const dct8_type_handle     h   = mbin.handle();
                        dct8_thread_hot* const     tls = ::dct8_tls_hot();
                        const std::uint64_t        tok = ::dct8_thread_attach(th_heap, 0);

                        for (std::size_t bi = 0; bi < kBatches; ++bi) {
                            for (std::size_t i = 0; i < kBatchLen; ++i) {
                                const std::uint64_t v = benchkit::mix64(
                                    base_seed_ + p * 10007ULL + bi * 131ULL + i);
                                ManualNote96* obj = nullptr;
                                if (eng_ == Engine::kDct8Raw) {
                                    obj          = static_cast<ManualNote96*>(jit_hotbin_alloc(tls, h));
                                    obj->seq     = v;
                                    obj->tag     = v ^ 0x9696ULL;
                                    obj->data[0] = v + 3ULL;
                                    obj->data[9] = v ^ 0x55AAULL;
                                } else {
                                    obj          = mbin.make(tls);
                                    obj->seq     = v;
                                    obj->tag     = v ^ 0x9696ULL;
                                    obj->data[0] = v + 3ULL;
                                    obj->data[9] = v ^ 0x55AAULL;
                                }
                                local_batch[i] = obj;
                            }
                            if (::dct8_in_managed_pool_hot(tls, local_batch[0]) == 0U) {
                                all_in_pool.store(false, std::memory_order_relaxed);
                            }
                            const std::size_t hd = r.head.load(std::memory_order_relaxed);
                            while (hd - r.tail.load(std::memory_order_acquire)
                                   >= ManualSpscRing::kCap - 1U) {
                                std::this_thread::yield();
                            }
                            ManualNote96** dst =
                                r.buf + ((hd & (ManualSpscRing::kCap - 1U)) * ManualSpscRing::kBatch);
                            std::copy_n(local_batch, ManualSpscRing::kBatch, dst);
                            r.head.store(hd + 1U, std::memory_order_release);
                        }
                        ::dct8_thread_detach(tok);
                        ::dct8_heap_destroy(th_heap);
                        // Consumer holds the final batch until producer_done => deterministically
                        // verify orphaned MANUAL blocks exist before releasing consumer to free them.
                        dct8_heap_stats mid_orph{};
                        ::dct8_heap_stats_read(nullptr, &mid_orph);
                        if (mid_orph.manual_live_bytes
                            >= pre_orph.manual_live_bytes + kBatchLen * sizeof(ManualNote96)) {
                            orphan_observed.fetch_add(1U, std::memory_order_relaxed);
                        }
                        r.producer_done.store(true, std::memory_order_release);
                    } else {
                        for (std::size_t bi = 0; bi < kBatches; ++bi) {
                            for (std::size_t i = 0; i < kBatchLen; ++i) {
                                const std::uint64_t v = benchkit::mix64(
                                    base_seed_ + p * 10007ULL + bi * 131ULL + i);
                                auto* obj = static_cast<ManualNote96*>(
                                    (eng_ == Engine::kMimalloc) ? mi_fast_alloc<sizeof(ManualNote96)>()
                                                                : std::malloc(sizeof(ManualNote96)));
                                obj->seq       = v;
                                obj->tag       = v ^ 0x9696ULL;
                                obj->data[0]   = v + 3ULL;
                                obj->data[9]   = v ^ 0x55AAULL;
                                local_batch[i] = obj;
                            }
                            const std::size_t hd = r.head.load(std::memory_order_relaxed);
                            while (hd - r.tail.load(std::memory_order_acquire)
                                   >= ManualSpscRing::kCap - 1U) {
                                std::this_thread::yield();
                            }
                            ManualNote96** dst =
                                r.buf + ((hd & (ManualSpscRing::kCap - 1U)) * ManualSpscRing::kBatch);
                            std::copy_n(local_batch, ManualSpscRing::kBatch, dst);
                            r.head.store(hd + 1U, std::memory_order_release);
                        }
                        r.producer_done.store(true, std::memory_order_release);
                    }
                });

                // Consumer reads batches and calls cross-thread free (lock-free remote + orphan).
                ts.emplace_back([&, p] {
                    auto&         r    = rings[p];
                    std::uint64_t csum = 0;
                    ManualNote96* local_batch[ManualSpscRing::kBatch];

                    for (std::size_t bi = 0; bi < kBatches; ++bi) {
                        if (bi + 1U == kBatches) {
                            while (!r.producer_done.load(std::memory_order_acquire)) {
                                std::this_thread::yield();
                            }
                        }
                        const std::size_t tl = r.tail.load(std::memory_order_relaxed);
                        while (r.head.load(std::memory_order_acquire) == tl) {
                            std::this_thread::yield();
                        }
                        ManualNote96** src =
                            r.buf + ((tl & (ManualSpscRing::kCap - 1U)) * ManualSpscRing::kBatch);
                        std::copy_n(src, ManualSpscRing::kBatch, local_batch);
                        r.tail.store(tl + 1U, std::memory_order_release);

                        for (std::size_t i = 0; i < kBatchLen; ++i) {
                            ManualNote96* m = local_batch[i];
                            csum += m->seq + m->tag + m->data[0] + m->data[9];
                            if (eng_ == Engine::kDct8Raw) {
                                ::dct8_manual_free(m);
                            } else if (eng_ == Engine::kDct8Make) {
                                ManualHotBin<ManualNote96>::destroy(m);
                            } else if (eng_ == Engine::kMimalloc) {
                                mi_fast_free<sizeof(ManualNote96)>(m);
                            } else {
                                std::free(m);
                            }
                        }
                    }
                    total.fetch_add(csum, std::memory_order_relaxed);
                });
            }

            for (auto& t : ts) t.join();
            if (eng_ == Engine::kDct8Raw || eng_ == Engine::kDct8Make) {
                if (orphan_observed.load(std::memory_order_relaxed) != kPairs) {
                    orphan_observed_ok_ = false;
                }
                dct8_heap_stats post_orph{};
                ::dct8_heap_stats_read(nullptr, &post_orph);
                if (post_orph.manual_live_bytes > pre_orph.manual_live_bytes) {
                    orphan_delta_ += (post_orph.manual_live_bytes - pre_orph.manual_live_bytes);
                }
            }
            pool_ok_ = pool_ok_ && all_in_pool.load(std::memory_order_relaxed);
            last_    = total.load(std::memory_order_relaxed);
            benchkit::do_not_optimize(last_);
        }
    }

    benchkit::VerifyResult verify(std::size_t) override {
        if (!pool_ok_) return {.ok = false, .error = "JitManualXThread in_managed_pool_hot failed"};
        if (!orphan_observed_ok_) {
            return {.ok = false, .error = "JitManualXThread did not observe orphaned manual blocks"};
        }
        if (orphan_delta_ != 0) {
            return {.ok = false, .error = "JitManualXThread orphaned manual bytes leaked"};
        }
        if (last_ != expected_) {
            return {.ok = false, .error = "JitManualXThread digest mismatch"};
        }
        return {.ok = true, .digest = benchkit::mix64(last_)};
    }

private:
    Engine        eng_;
    std::uint64_t base_seed_;
    std::uint64_t expected_           = 0;
    std::uint64_t last_               = 0;
    std::uint64_t orphan_delta_       = 0;
    bool          pool_ok_            = true;
    bool          orphan_observed_ok_ = true;
};

// 10. Layer-1 Card-Table Barrier + 2-Bit TAGGED_SLOTS + O(0) TRACED_LAZY_FIN Sweep
struct LazyLeaf {
    std::uint64_t key;
    std::uint64_t val;
    double        score;
    std::uint64_t salt;
};
static_assert(sizeof(LazyLeaf) == 32);

struct TaggedFrame {
    std::uint64_t header;
    std::uint64_t tags;     // 2 bits/slot: 1=int64, 2=double, 3=managed ptr
    std::uint64_t slots[6]; // [0]=int64, [1]=double, [2]=ptrA, [3]=decoy int64, [4]=ptrB, [5]=double
};
static_assert(sizeof(TaggedFrame) == 64);

struct TypedFrame {
    std::uint64_t      header;
    std::uint64_t      tags;
    std::uint64_t      s0_int;
    double             s1_dbl;
    dct8::gc<LazyLeaf> s2_ptr;
    std::uint64_t      s3_decoy_int;
    dct8::gc<LazyLeaf> s4_ptr;
    double             s5_dbl;
};
static_assert(sizeof(TypedFrame) == 64);

struct TypedFrameRing {
    static constexpr std::size_t kOldFrames = 128;
    dct8::gc<TypedFrame>         frames[kOldFrames]{};
};

std::atomic<std::uint64_t> g_bench_lazy_fin_calls{0};

void bench_lazy_leaf_finalize(void*) {
    g_bench_lazy_fin_calls.fetch_add(1U, std::memory_order_relaxed);
}

struct TaggedRingWalkerCtx {
    TaggedFrame** frames;
    std::size_t   count;
};

void walk_tagged_ring_roots(void* ctx, dct8_mark_fn mark, void* mark_ctx) {
    const auto* w = static_cast<const TaggedRingWalkerCtx*>(ctx);
    for (std::size_t i = 0; i < w->count; ++i) {
        if (w->frames[i]) mark(mark_ctx, w->frames[i]);
    }
}

class JitCardBarrierKernel final : public benchkit::Kernel {
public:
    static constexpr std::size_t   kOldFrames   = 128;
    static constexpr std::size_t   kMutations   = 384;
    static constexpr std::size_t   kChurnLeaves = 24;
    static constexpr std::size_t   kChurnFrames = 4;
    static constexpr std::uint64_t kFrameTags =
        (1ULL << 0U) | (2ULL << 2U) | (3ULL << 4U) | (1ULL << 6U) | (3ULL << 8U) | (2ULL << 10U);

    static constexpr std::uint64_t eval_leaf_oracle(std::uint64_t s) noexcept {
        const std::uint64_t key   = benchkit::mix64(s);
        const std::uint64_t val   = key ^ 0x5A5A5A5AULL;
        const double        score = static_cast<double>(s & 255ULL) * 0.25;
        const std::uint64_t salt  = s * 131ULL;
        return key ^ val ^ static_cast<std::uint64_t>(score * 4.0) ^ salt;
    }

    static std::uint64_t eval_leaf(const LazyLeaf* l) noexcept {
        return l->key ^ l->val ^ static_cast<std::uint64_t>(l->score * 4.0) ^ l->salt;
    }

    static void init_leaf(LazyLeaf* l, std::uint64_t s) noexcept {
        const std::uint64_t key = benchkit::mix64(s);
        l->key                  = key;
        l->val                  = key ^ 0x5A5A5A5AULL;
        l->score                = static_cast<double>(s & 255ULL) * 0.25;
        l->salt                 = s * 131ULL;
    }

    JitCardBarrierKernel(Engine eng, std::uint64_t seed)
        : eng_(eng), base_seed_((seed % 4093ULL) + 17ULL) {
        struct SimFrame {
            std::uint64_t header;
            std::uint64_t s0;
            std::uint64_t s1_bits;
            std::uint64_t a_sum;
            std::uint64_t b_sum;
            std::uint64_t s5_bits;
        };
        std::array<SimFrame, kOldFrames> sim{};
        for (std::size_t i = 0; i < kOldFrames; ++i) {
            sim[i].header  = base_seed_ + i;
            sim[i].s0      = benchkit::mix64(base_seed_ + i);
            sim[i].s1_bits = std::bit_cast<std::uint64_t>(static_cast<double>(i) * 0.5);
            sim[i].a_sum   = eval_leaf_oracle(base_seed_ + i * 19ULL + 1ULL);
            sim[i].b_sum   = eval_leaf_oracle(base_seed_ + i * 19ULL + 2ULL);
            sim[i].s5_bits = std::bit_cast<std::uint64_t>(static_cast<double>(i + 1U) * 0.25);
        }
        for (std::size_t m = 0; m < kMutations; ++m) {
            std::uint64_t step_acc = 0;
            std::array<std::uint64_t, kChurnLeaves> churn_sums{};
            for (std::size_t j = 0; j < kChurnLeaves; ++j) {
                churn_sums[j] = eval_leaf_oracle(base_seed_ + 10000ULL + m * 64ULL + j);
                step_acc ^= churn_sums[j];
            }
            for (std::size_t f = 0; f < kChurnFrames; ++f) {
                const std::uint64_t hdr = base_seed_ + m * 13ULL + f;
                const std::uint64_t d1b =
                    std::bit_cast<std::uint64_t>(static_cast<double>(f + 1U) * 0.5);
                const std::uint64_t d5b =
                    std::bit_cast<std::uint64_t>(static_cast<double>(f + 2U) * 0.25);
                step_acc ^= hdr ^ kFrameTags ^ (m + f) ^ d1b ^ churn_sums[f * 2U]
                            ^ churn_sums[f * 2U + 1U] ^ d5b;
            }
            const std::size_t idx = (m * 7U) & (kOldFrames - 1U);
            sim[idx].s0           = step_acc;
            sim[idx].s1_bits =
                std::bit_cast<std::uint64_t>(static_cast<double>(m & 127U) * 0.5);
            sim[idx].a_sum   = eval_leaf_oracle(base_seed_ + 50000ULL + m * 2ULL);
            sim[idx].b_sum   = eval_leaf_oracle(base_seed_ + 50000ULL + m * 2ULL + 1ULL);
            sim[idx].s5_bits =
                std::bit_cast<std::uint64_t>(static_cast<double>((m + 3U) & 127U) * 0.25);
        }
        std::uint64_t acc = 0;
        for (std::size_t i = 0; i < kOldFrames; ++i) {
            acc ^= sim[i].header ^ kFrameTags ^ sim[i].s0 ^ sim[i].s1_bits ^ sim[i].a_sum
                   ^ sim[i].b_sum ^ sim[i].s5_bits;
        }
        expected_ = acc;
    }

    void run_batch(std::size_t batch) override {
        minor_gc_seen_  = true;
        lazy_fin_delta_ = 0;

        for (std::size_t b = 0; b < batch; ++b) {
            std::uint64_t acc = 0;

            if (eng_ == Engine::kDct8Raw) {
                const std::uint64_t fin_before =
                    g_bench_lazy_fin_calls.load(std::memory_order_relaxed);

                dct8_heap_config cfg{};
                cfg.collect_bytes = 128ULL << 10;
                cfg.eden_bytes    = 64ULL << 10;
                cfg.barrier_mode  = DCT8_BARRIER_CARD_TABLE;
                dct8_heap_t* heap = ::dct8_heap_create(&cfg);

                dct8_type_meta tm_frame{};
                tm_frame.byte_size                 = sizeof(TaggedFrame);
                tm_frame.align                     = 8;
                tm_frame.reclaim_mode              = DCT8_RECLAIM_TRACED;
                tm_frame.scan_kind                 = DCT8_SCAN_TAGGED_SLOTS;
                tm_frame.flags                     = DCT8_TYPE_HOT_BIN;
                tm_frame.scan.tagged.tag_offset    = offsetof(TaggedFrame, tags);
                tm_frame.scan.tagged.slots_offset  = offsetof(TaggedFrame, slots);
                tm_frame.scan.tagged.bits_per_slot = 2;
                tm_frame.scan.tagged.ptr_tag       = 3;
                tm_frame.scan.tagged.max_slots     = 6;
                const dct8_type_handle h_frame     = ::dct8_register_type(heap, &tm_frame);

                dct8_type_meta tm_leaf{};
                tm_leaf.byte_size          = sizeof(LazyLeaf);
                tm_leaf.align              = 8;
                tm_leaf.reclaim_mode       = DCT8_RECLAIM_TRACED_LAZY_FIN;
                tm_leaf.scan_kind          = DCT8_SCAN_POINTER_FREE;
                tm_leaf.flags              = DCT8_TYPE_HOT_BIN;
                tm_leaf.finalize_fn        = &bench_lazy_leaf_finalize;
                const dct8_type_handle h_leaf = ::dct8_register_type(heap, &tm_leaf);

                std::array<TaggedFrame*, kOldFrames> old_frames{};
                TaggedRingWalkerCtx                  wctx{old_frames.data(), kOldFrames};
                const std::uint32_t                  wid =
                    ::dct8_add_root_walker(heap, &walk_tagged_ring_roots, &wctx);

                dct8_thread_hot* const tls = ::dct8_tls_hot();
                std::uint64_t          tok = ::dct8_thread_attach(heap, 0);
                for (std::size_t i = 0; i < kOldFrames; ++i) {
                    auto* f  = static_cast<TaggedFrame*>(jit_hotbin_alloc(tls, h_frame));
                    auto* la = static_cast<LazyLeaf*>(jit_hotbin_alloc(tls, h_leaf));
                    auto* lb = static_cast<LazyLeaf*>(jit_hotbin_alloc(tls, h_leaf));
                    init_leaf(la, base_seed_ + i * 19ULL + 1ULL);
                    init_leaf(lb, base_seed_ + i * 19ULL + 2ULL);
                    f->header   = base_seed_ + i;
                    f->tags     = kFrameTags;
                    f->slots[0] = benchkit::mix64(base_seed_ + i);
                    f->slots[1] = std::bit_cast<std::uint64_t>(static_cast<double>(i) * 0.5);
                    f->slots[2] = reinterpret_cast<std::uintptr_t>(la);
                    f->slots[3] = 0ULL;
                    f->slots[4] = reinterpret_cast<std::uintptr_t>(lb);
                    f->slots[5] = std::bit_cast<std::uint64_t>(static_cast<double>(i + 1U) * 0.25);
                    old_frames[i] = f;
                }
                ::dct8_thread_detach(tok);
                ::dct8_heap_collect(heap); // Promote old_frames to kWpMatureClean + zero cards!

                tok = ::dct8_thread_attach(heap, 0);
                LazyLeaf*    churn_leaves[kChurnLeaves];
                TaggedFrame* churn_frames[kChurnFrames];
                for (std::size_t m = 0; m < kMutations; ++m) {
                    std::uint64_t step_acc = 0;
                    for (std::size_t j = 0; j < kChurnLeaves; ++j) {
                        auto* l = static_cast<LazyLeaf*>(jit_hotbin_alloc(tls, h_leaf));
                        init_leaf(l, base_seed_ + 10000ULL + m * 64ULL + j);
                        churn_leaves[j] = l;
                        step_acc ^= eval_leaf(l);
                    }
                    const std::uint64_t decoy = reinterpret_cast<std::uintptr_t>(churn_leaves[0]);
                    for (std::size_t f = 0; f < kChurnFrames; ++f) {
                        auto* tf     = static_cast<TaggedFrame*>(jit_hotbin_alloc(tls, h_frame));
                        tf->header   = base_seed_ + m * 13ULL + f;
                        tf->tags     = kFrameTags;
                        tf->slots[0] = m + f;
                        tf->slots[1] =
                            std::bit_cast<std::uint64_t>(static_cast<double>(f + 1U) * 0.5);
                        tf->slots[2] = reinterpret_cast<std::uintptr_t>(churn_leaves[f * 2U]);
                        tf->slots[3] = decoy; // tag=1 (int64): must NOT falsely retain!
                        tf->slots[4] = reinterpret_cast<std::uintptr_t>(churn_leaves[f * 2U + 1U]);
                        tf->slots[5] =
                            std::bit_cast<std::uint64_t>(static_cast<double>(f + 2U) * 0.25);
                        churn_frames[f] = tf;
                        const auto* pa = reinterpret_cast<const LazyLeaf*>(tf->slots[2]);
                        const auto* pb = reinterpret_cast<const LazyLeaf*>(tf->slots[4]);
                        step_acc ^= tf->header ^ tf->tags ^ tf->slots[0] ^ tf->slots[1]
                                    ^ eval_leaf(pa) ^ eval_leaf(pb) ^ tf->slots[5];
                    }
                    benchkit::do_not_optimize(churn_frames);

                    auto* la = static_cast<LazyLeaf*>(jit_hotbin_alloc(tls, h_leaf));
                    auto* lb = static_cast<LazyLeaf*>(jit_hotbin_alloc(tls, h_leaf));
                    init_leaf(la, base_seed_ + 50000ULL + m * 2ULL);
                    init_leaf(lb, base_seed_ + 50000ULL + m * 2ULL + 1ULL);

                    TaggedFrame* dst = old_frames[(m * 7U) & (kOldFrames - 1U)];
                    dst->slots[0]    = step_acc;
                    dst->slots[1] =
                        std::bit_cast<std::uint64_t>(static_cast<double>(m & 127U) * 0.5);
                    dst->slots[2] = reinterpret_cast<std::uintptr_t>(la);
                    dst->slots[3] = decoy;
                    dst->slots[4] = reinterpret_cast<std::uintptr_t>(lb);
                    dst->slots[5] =
                        std::bit_cast<std::uint64_t>(static_cast<double>((m + 3U) & 127U) * 0.25);
                    // 3-instruction zero-TLS card mark (plus checked barrier path every 8th step)
                    if ((m & 7U) == 0U) {
                        ::dct8_write_barrier(tls, dst);
                    } else {
                        ::dct8_write_barrier_unchecked(dst);
                    }
                }

                for (std::size_t i = 0; i < kOldFrames; ++i) {
                    const TaggedFrame* f  = old_frames[i];
                    const auto*        pa = reinterpret_cast<const LazyLeaf*>(f->slots[2]);
                    const auto*        pb = reinterpret_cast<const LazyLeaf*>(f->slots[4]);
                    acc ^= f->header ^ f->tags ^ f->slots[0] ^ f->slots[1] ^ eval_leaf(pa)
                           ^ eval_leaf(pb) ^ f->slots[5];
                }
                ::dct8_thread_detach(tok);

                dct8_heap_stats st{};
                ::dct8_heap_stats_read(heap, &st);
                if (st.minor_collections == 0) minor_gc_seen_ = false;
                ::dct8_remove_root_walker(heap, wid);
                ::dct8_heap_destroy(heap);

                lazy_fin_delta_ +=
                    (g_bench_lazy_fin_calls.load(std::memory_order_relaxed) - fin_before);
            } else if (eng_ == Engine::kDct8Make) {
#if defined(DCT8_HAS_CARD_GENERATIONAL_CPP)
                dct8::heap gc({.collect_bytes = 128ULL << 10,
                               .eden_bytes    = 64ULL << 10,
                               .mode          = dct8::collection_mode::generational});
#else
                dct8::heap gc({.collect_bytes = 128ULL << 10,
                               .eden_bytes    = 64ULL << 10,
                               .mode          = dct8::collection_mode::generational_write_watch});
#endif
                auto ring = gc.run([&](dct8::scope& sc) {
                    auto tbl = sc.make<TypedFrameRing>();
                    for (std::size_t i = 0; i < kOldFrames; ++i) {
                        auto la = sc.make<LazyLeaf>();
                        auto lb = sc.make<LazyLeaf>();
                        init_leaf(la.get(), base_seed_ + i * 19ULL + 1ULL);
                        init_leaf(lb.get(), base_seed_ + i * 19ULL + 2ULL);
                        tbl->frames[i] = sc.make<TypedFrame>(
                            base_seed_ + i, kFrameTags, benchkit::mix64(base_seed_ + i),
                            static_cast<double>(i) * 0.5, la, 0ULL, lb,
                            static_cast<double>(i + 1U) * 0.25);
                    }
                    return tbl;
                });
                gc.collect();

                acc = gc.run([&](dct8::scope& sc) {
                    dct8::gc<LazyLeaf>   churn_leaves[kChurnLeaves];
                    dct8::gc<TypedFrame> churn_frames[kChurnFrames];
                    for (std::size_t m = 0; m < kMutations; ++m) {
                        std::uint64_t step_acc = 0;
                        for (std::size_t j = 0; j < kChurnLeaves; ++j) {
                            auto l = sc.make<LazyLeaf>();
                            init_leaf(l.get(), base_seed_ + 10000ULL + m * 64ULL + j);
                            churn_leaves[j] = l;
                            step_acc ^= eval_leaf(l.get());
                        }
                        const std::uint64_t decoy =
                            reinterpret_cast<std::uintptr_t>(churn_leaves[0].get());
                        for (std::size_t f = 0; f < kChurnFrames; ++f) {
                            auto tf = sc.make<TypedFrame>(
                                base_seed_ + m * 13ULL + f, kFrameTags, m + f,
                                static_cast<double>(f + 1U) * 0.5, churn_leaves[f * 2U], decoy,
                                churn_leaves[f * 2U + 1U], static_cast<double>(f + 2U) * 0.25);
                            churn_frames[f] = tf;
                            step_acc ^= tf->header ^ tf->tags ^ tf->s0_int
                                        ^ std::bit_cast<std::uint64_t>(tf->s1_dbl)
                                        ^ eval_leaf(tf->s2_ptr.get()) ^ eval_leaf(tf->s4_ptr.get())
                                        ^ std::bit_cast<std::uint64_t>(tf->s5_dbl);
                        }
                        benchkit::do_not_optimize(churn_frames);

                        auto la = sc.make<LazyLeaf>();
                        auto lb = sc.make<LazyLeaf>();
                        init_leaf(la.get(), base_seed_ + 50000ULL + m * 2ULL);
                        init_leaf(lb.get(), base_seed_ + 50000ULL + m * 2ULL + 1ULL);

                        auto dst          = ring->frames[(m * 7U) & (kOldFrames - 1U)];
                        dst->s0_int       = step_acc;
                        dst->s1_dbl       = static_cast<double>(m & 127U) * 0.5;
#if defined(DCT8_HAS_CARD_GENERATIONAL_CPP)
                        sc.write(dst, &TypedFrame::s2_ptr, la);
                        dst->s3_decoy_int = decoy;
                        sc.write(dst, &TypedFrame::s4_ptr, lb);
#else
                        dst->s2_ptr       = la;
                        dst->s3_decoy_int = decoy;
                        dst->s4_ptr       = lb;
#endif
                        dst->s5_dbl       = static_cast<double>((m + 3U) & 127U) * 0.25;
                    }
                    std::uint64_t local_acc = 0;
                    for (std::size_t i = 0; i < kOldFrames; ++i) {
                        const auto f = ring->frames[i];
                        local_acc ^= f->header ^ f->tags ^ f->s0_int
                                     ^ std::bit_cast<std::uint64_t>(f->s1_dbl)
                                     ^ eval_leaf(f->s2_ptr.get()) ^ eval_leaf(f->s4_ptr.get())
                                     ^ std::bit_cast<std::uint64_t>(f->s5_dbl);
                    }
                    return local_acc;
                });
            } else {
                const bool use_mi = (eng_ == Engine::kMimalloc);
                auto       alloc_frame = [use_mi]() -> TaggedFrame* {
                    return static_cast<TaggedFrame*>(
                        use_mi ? mi_fast_alloc<sizeof(TaggedFrame)>()
                               : std::malloc(sizeof(TaggedFrame)));
                };
                auto free_frame = [use_mi](TaggedFrame* p) {
                    if (use_mi) mi_fast_free<sizeof(TaggedFrame)>(p);
                    else std::free(p);
                };
                auto alloc_leaf = [use_mi]() -> LazyLeaf* {
                    return static_cast<LazyLeaf*>(
                        use_mi ? mi_fast_alloc<sizeof(LazyLeaf)>() : std::malloc(sizeof(LazyLeaf)));
                };
                auto free_leaf = [use_mi](LazyLeaf* p) {
                    if (use_mi) mi_fast_free<sizeof(LazyLeaf)>(p);
                    else std::free(p);
                };

                std::array<TaggedFrame*, kOldFrames> old_frames{};
                for (std::size_t i = 0; i < kOldFrames; ++i) {
                    TaggedFrame* f  = alloc_frame();
                    LazyLeaf*    la = alloc_leaf();
                    LazyLeaf*    lb = alloc_leaf();
                    init_leaf(la, base_seed_ + i * 19ULL + 1ULL);
                    init_leaf(lb, base_seed_ + i * 19ULL + 2ULL);
                    f->header     = base_seed_ + i;
                    f->tags       = kFrameTags;
                    f->slots[0]   = benchkit::mix64(base_seed_ + i);
                    f->slots[1]   = std::bit_cast<std::uint64_t>(static_cast<double>(i) * 0.5);
                    f->slots[2]   = reinterpret_cast<std::uintptr_t>(la);
                    f->slots[3]   = 0ULL;
                    f->slots[4]   = reinterpret_cast<std::uintptr_t>(lb);
                    f->slots[5]   = std::bit_cast<std::uint64_t>(static_cast<double>(i + 1U) * 0.25);
                    old_frames[i] = f;
                }

                LazyLeaf*    churn_leaves[kChurnLeaves];
                TaggedFrame* churn_frames[kChurnFrames];
                for (std::size_t m = 0; m < kMutations; ++m) {
                    std::uint64_t step_acc = 0;
                    for (std::size_t j = 0; j < kChurnLeaves; ++j) {
                        LazyLeaf* l = alloc_leaf();
                        init_leaf(l, base_seed_ + 10000ULL + m * 64ULL + j);
                        churn_leaves[j] = l;
                        step_acc ^= eval_leaf(l);
                    }
                    const std::uint64_t decoy = reinterpret_cast<std::uintptr_t>(churn_leaves[0]);
                    for (std::size_t f = 0; f < kChurnFrames; ++f) {
                        TaggedFrame* tf = alloc_frame();
                        tf->header      = base_seed_ + m * 13ULL + f;
                        tf->tags        = kFrameTags;
                        tf->slots[0]    = m + f;
                        tf->slots[1] =
                            std::bit_cast<std::uint64_t>(static_cast<double>(f + 1U) * 0.5);
                        tf->slots[2]    = reinterpret_cast<std::uintptr_t>(churn_leaves[f * 2U]);
                        tf->slots[3]    = decoy;
                        tf->slots[4]    = reinterpret_cast<std::uintptr_t>(churn_leaves[f * 2U + 1U]);
                        tf->slots[5] =
                            std::bit_cast<std::uint64_t>(static_cast<double>(f + 2U) * 0.25);
                        churn_frames[f] = tf;
                        const auto* pa  = reinterpret_cast<const LazyLeaf*>(tf->slots[2]);
                        const auto* pb  = reinterpret_cast<const LazyLeaf*>(tf->slots[4]);
                        step_acc ^= tf->header ^ tf->tags ^ tf->slots[0] ^ tf->slots[1]
                                    ^ eval_leaf(pa) ^ eval_leaf(pb) ^ tf->slots[5];
                    }
                    for (std::size_t f = 0; f < kChurnFrames; ++f) free_frame(churn_frames[f]);
                    for (std::size_t j = 0; j < kChurnLeaves; ++j) free_leaf(churn_leaves[j]);

                    LazyLeaf* la = alloc_leaf();
                    LazyLeaf* lb = alloc_leaf();
                    init_leaf(la, base_seed_ + 50000ULL + m * 2ULL);
                    init_leaf(lb, base_seed_ + 50000ULL + m * 2ULL + 1ULL);

                    TaggedFrame* dst = old_frames[(m * 7U) & (kOldFrames - 1U)];
                    free_leaf(reinterpret_cast<LazyLeaf*>(dst->slots[2]));
                    free_leaf(reinterpret_cast<LazyLeaf*>(dst->slots[4]));
                    dst->slots[0] = step_acc;
                    dst->slots[1] =
                        std::bit_cast<std::uint64_t>(static_cast<double>(m & 127U) * 0.5);
                    dst->slots[2] = reinterpret_cast<std::uintptr_t>(la);
                    dst->slots[3] = decoy;
                    dst->slots[4] = reinterpret_cast<std::uintptr_t>(lb);
                    dst->slots[5] =
                        std::bit_cast<std::uint64_t>(static_cast<double>((m + 3U) & 127U) * 0.25);
                }

                for (std::size_t i = 0; i < kOldFrames; ++i) {
                    TaggedFrame* f  = old_frames[i];
                    auto*        pa = reinterpret_cast<LazyLeaf*>(f->slots[2]);
                    auto*        pb = reinterpret_cast<LazyLeaf*>(f->slots[4]);
                    acc ^= f->header ^ f->tags ^ f->slots[0] ^ f->slots[1] ^ eval_leaf(pa)
                           ^ eval_leaf(pb) ^ f->slots[5];
                    free_leaf(pa);
                    free_leaf(pb);
                    free_frame(f);
                }
            }

            last_ = acc;
            benchkit::do_not_optimize(last_);
        }
    }

    benchkit::VerifyResult verify(std::size_t) override {
        if (!minor_gc_seen_) {
            return {.ok = false, .error = "JitCardBarrier expected >= 1 Minor GC"};
        }
        if (lazy_fin_delta_ != 0) {
            return {.ok = false, .error = "JitCardBarrier ran finalizer with needs_finalize == 0"};
        }
        if (last_ != expected_) {
            return {.ok = false, .error = "JitCardBarrier tagged-slots digest mismatch"};
        }
        return {.ok = true, .digest = benchkit::mix64(last_)};
    }

private:
    Engine        eng_;
    std::uint64_t base_seed_;
    std::uint64_t expected_       = 0;
    std::uint64_t last_           = 0;
    std::uint64_t lazy_fin_delta_ = 0;
    bool          minor_gc_seen_  = true;
};

// 11. Tier-2 Geometric Immix (320B-8KiB) + Tier-3 Span + >4MiB kLargeSpan & madvise RSS Return
class MediumLargeRssKernel final : public benchkit::Kernel {
public:
    static constexpr std::array<std::size_t, 10> kTier2Sizes = {
        320, 448, 640, 896, 1280, 1792, 2560, 3584, 5120, 8192,
    };
    static constexpr std::size_t kTier2Count       = 320;
    static constexpr std::size_t kTier3Bytes       = 128ULL << 10;
    static constexpr std::size_t kTier3Words       = kTier3Bytes / sizeof(std::uint64_t);
    static constexpr std::size_t kLargeBytes       = 5ULL << 20; // > 4 MiB => 2-chunk kLargeSpan
    static constexpr std::size_t kLargeWords       = kLargeBytes / sizeof(std::uint64_t);
    static constexpr std::size_t kPageWords        = 4096U / sizeof(std::uint64_t); // 512 words
    static constexpr std::size_t kLargeContWordIdx = (4ULL << 20) / sizeof(std::uint64_t);

    MediumLargeRssKernel(Engine eng, std::uint64_t seed)
        : eng_(eng), seed_(seed), baseline_rss_(process_baseline_rss()) {
        std::uint64_t acc = 0;
        for (std::size_t i = 0; i < kTier2Count; ++i) {
            const std::uint64_t v = benchkit::mix64(seed_ + i * 37ULL);
            acc ^= v ^ (v + 1ULL) ^ (v + 2ULL);
        }
        for (std::size_t w = 0; w < kTier3Words; w += kPageWords) {
            acc ^= benchkit::mix64(seed_ + 100000ULL + w);
        }
        for (std::size_t w = 0; w < kLargeWords; w += kPageWords) {
            acc ^= benchkit::mix64(seed_ + 500000ULL + w);
        }
        acc ^= benchkit::mix64(seed_ + 999999ULL);
        // Pool queries: head==1, continuation==1, tier2==1, post-sweep continuation==0
        acc ^= (1ULL << 0U) | (1ULL << 1U) | (1ULL << 2U);
        expected_ = acc;
    }

    void run_batch(std::size_t batch) override {
        std::uint64_t peak_rss  = baseline_rss_;
        std::uint64_t after_rss = baseline_rss_;

        if (eng_ == Engine::kDct8Raw) {
            dct8_heap_config cfg{};
            cfg.collect_bytes = 2ULL << 20;
            cfg.barrier_mode  = DCT8_BARRIER_NONE;
            dct8_heap_t* heap = ::dct8_heap_create(&cfg);

            dct8_type_meta tm{};
            tm.byte_size           = 0; // Variable-size (Tier-2, Tier-3, and >4MiB kLargeSpan)
            tm.align               = 16;
            tm.reclaim_mode        = DCT8_RECLAIM_TRACED;
            tm.scan_kind           = DCT8_SCAN_POINTER_FREE;
            const auto h_slab      = ::dct8_register_type(heap, &tm);
            dct8_thread_hot* const tls = ::dct8_tls_hot();

            std::array<std::uint64_t*, kTier2Count> t2_ptrs{};
            for (std::size_t b = 0; b < batch; ++b) {
                const bool          measure = (b + 1U == batch);
                std::uint64_t       acc     = 0;
                std::uintptr_t      cont_addr = 0;
                const std::uint64_t tok     = ::dct8_thread_attach(heap, 0);

                for (std::size_t i = 0; i < kTier2Count; ++i) {
                    const std::size_t sz = kTier2Sizes[i % kTier2Sizes.size()];
                    const std::size_t nw = sz / sizeof(std::uint64_t);
                    auto* p = static_cast<std::uint64_t*>(::dct8_alloc_bytes(tls, h_slab.type_id, sz, 16));
                    const std::uint64_t v = benchkit::mix64(seed_ + i * 37ULL);
                    p[0]                  = v;
                    p[nw / 2U]            = v + 1ULL;
                    p[nw - 1U]            = v + 2ULL;
                    t2_ptrs[i]            = p;
                }

                auto* t3 = static_cast<std::uint64_t*>(
                    ::dct8_alloc_bytes(tls, h_slab.type_id, kTier3Bytes, 16));
                for (std::size_t w = 0; w < kTier3Words; w += kPageWords) {
                    t3[w] = benchkit::mix64(seed_ + 100000ULL + w);
                }

                auto* lg = static_cast<std::uint64_t*>(
                    ::dct8_alloc_bytes(tls, h_slab.type_id, kLargeBytes, 16));
                for (std::size_t w = 0; w < kLargeWords; w += kPageWords) {
                    lg[w] = benchkit::mix64(seed_ + 500000ULL + w);
                }
                lg[kLargeWords - 1U] = benchkit::mix64(seed_ + 999999ULL);

                benchkit::clobber_memory();
                if (measure) peak_rss = std::max(peak_rss, current_rss_bytes());

                for (std::size_t i = 0; i < kTier2Count; ++i) {
                    const std::size_t nw = kTier2Sizes[i % kTier2Sizes.size()] / sizeof(std::uint64_t);
                    acc ^= t2_ptrs[i][0] ^ t2_ptrs[i][nw / 2U] ^ t2_ptrs[i][nw - 1U];
                }
                for (std::size_t w = 0; w < kTier3Words; w += kPageWords) acc ^= t3[w];
                for (std::size_t w = 0; w < kLargeWords; w += kPageWords) acc ^= lg[w];
                acc ^= lg[kLargeWords - 1U];

                const std::uint64_t q_head = ::dct8_in_managed_pool_hot(tls, lg);
                const std::uint64_t q_cont = ::dct8_in_managed_pool_hot(tls, lg + kLargeContWordIdx);
                const std::uint64_t q_t2   = ::dct8_in_managed_pool_hot(tls, t2_ptrs[0]);
                cont_addr                  = reinterpret_cast<std::uintptr_t>(lg + kLargeContWordIdx);

                t2_ptrs.fill(nullptr);
                t3 = nullptr;
                lg = nullptr;
                ::dct8_thread_detach(tok);
                ::dct8_heap_collect(heap);

                const std::uint64_t q_after =
                    ::dct8_in_managed_pool_hot(tls, reinterpret_cast<const void*>(cont_addr));
                acc ^= (q_head << 0U) | (q_cont << 1U) | (q_t2 << 2U) | (q_after << 3U);

                if (measure) after_rss = current_rss_bytes();
                last_ = acc;
                benchkit::do_not_optimize(last_);
            }
            ::dct8_heap_destroy(heap);
        } else if (eng_ == Engine::kDct8Make) {
            dct8::heap gc({.collect_bytes = 2ULL << 20});
            for (std::size_t b = 0; b < batch; ++b) {
                const bool     measure   = (b + 1U == batch);
                std::uintptr_t cont_addr = 0;
                std::uint64_t  acc       = gc.run([&](dct8::scope& sc) {
                    dct8::allocator<std::uint64_t>          alloc(sc);
                    std::array<std::uint64_t*, kTier2Count> t2_ptrs{};
                    for (std::size_t i = 0; i < kTier2Count; ++i) {
                        const std::size_t nw = kTier2Sizes[i % kTier2Sizes.size()] / sizeof(std::uint64_t);
                        std::uint64_t*    p  = alloc.allocate(nw);
                        const std::uint64_t v = benchkit::mix64(seed_ + i * 37ULL);
                        p[0]                  = v;
                        p[nw / 2U]            = v + 1ULL;
                        p[nw - 1U]            = v + 2ULL;
                        t2_ptrs[i]            = p;
                    }
                    std::uint64_t* t3 = alloc.allocate(kTier3Words);
                    for (std::size_t w = 0; w < kTier3Words; w += kPageWords) {
                        t3[w] = benchkit::mix64(seed_ + 100000ULL + w);
                    }
                    std::uint64_t* lg = alloc.allocate(kLargeWords);
                    for (std::size_t w = 0; w < kLargeWords; w += kPageWords) {
                        lg[w] = benchkit::mix64(seed_ + 500000ULL + w);
                    }
                    lg[kLargeWords - 1U] = benchkit::mix64(seed_ + 999999ULL);

                    benchkit::clobber_memory();
                    if (measure) peak_rss = std::max(peak_rss, current_rss_bytes());

                    std::uint64_t local = 0;
                    for (std::size_t i = 0; i < kTier2Count; ++i) {
                        const std::size_t nw =
                            kTier2Sizes[i % kTier2Sizes.size()] / sizeof(std::uint64_t);
                        local ^= t2_ptrs[i][0] ^ t2_ptrs[i][nw / 2U] ^ t2_ptrs[i][nw - 1U];
                    }
                    for (std::size_t w = 0; w < kTier3Words; w += kPageWords) local ^= t3[w];
                    for (std::size_t w = 0; w < kLargeWords; w += kPageWords) local ^= lg[w];
                    local ^= lg[kLargeWords - 1U];

                    const std::uint64_t q_head = ::dct8_in_managed_pool(lg);
                    const std::uint64_t q_cont = ::dct8_in_managed_pool(lg + kLargeContWordIdx);
                    const std::uint64_t q_t2   = ::dct8_in_managed_pool(t2_ptrs[0]);
                    cont_addr = reinterpret_cast<std::uintptr_t>(lg + kLargeContWordIdx);
                    local ^= (q_head << 0U) | (q_cont << 1U) | (q_t2 << 2U);
                    return local;
                });
                gc.collect();
                const std::uint64_t q_after =
                    ::dct8_in_managed_pool(reinterpret_cast<const void*>(cont_addr));
                acc ^= (q_after << 3U);

                if (measure) after_rss = current_rss_bytes();
                last_ = acc;
                benchkit::do_not_optimize(last_);
            }
        } else {
            const bool                              use_mi = (eng_ == Engine::kMimalloc);
            std::array<std::uint64_t*, kTier2Count> t2_ptrs{};
            for (std::size_t b = 0; b < batch; ++b) {
                const bool    measure = (b + 1U == batch);
                std::uint64_t acc     = 0;

                for (std::size_t i = 0; i < kTier2Count; ++i) {
                    const std::size_t sz = kTier2Sizes[i % kTier2Sizes.size()];
                    const std::size_t nw = sz / sizeof(std::uint64_t);
                    auto* p = static_cast<std::uint64_t*>(
                        use_mi ? ((sz <= MI_SMALL_SIZE_MAX) ? ::mi_malloc_small(sz) : ::mi_malloc(sz))
                               : std::malloc(sz));
                    const std::uint64_t v = benchkit::mix64(seed_ + i * 37ULL);
                    p[0]                  = v;
                    p[nw / 2U]            = v + 1ULL;
                    p[nw - 1U]            = v + 2ULL;
                    t2_ptrs[i]            = p;
                }

                auto* t3 = static_cast<std::uint64_t*>(
                    use_mi ? ::mi_malloc(kTier3Bytes) : std::malloc(kTier3Bytes));
                for (std::size_t w = 0; w < kTier3Words; w += kPageWords) {
                    t3[w] = benchkit::mix64(seed_ + 100000ULL + w);
                }

                auto* lg = static_cast<std::uint64_t*>(
                    use_mi ? ::mi_malloc(kLargeBytes) : std::malloc(kLargeBytes));
                for (std::size_t w = 0; w < kLargeWords; w += kPageWords) {
                    lg[w] = benchkit::mix64(seed_ + 500000ULL + w);
                }
                lg[kLargeWords - 1U] = benchkit::mix64(seed_ + 999999ULL);

                benchkit::clobber_memory();
                if (measure) peak_rss = std::max(peak_rss, current_rss_bytes());

                for (std::size_t i = 0; i < kTier2Count; ++i) {
                    const std::size_t nw = kTier2Sizes[i % kTier2Sizes.size()] / sizeof(std::uint64_t);
                    acc ^= t2_ptrs[i][0] ^ t2_ptrs[i][nw / 2U] ^ t2_ptrs[i][nw - 1U];
                }
                for (std::size_t w = 0; w < kTier3Words; w += kPageWords) acc ^= t3[w];
                for (std::size_t w = 0; w < kLargeWords; w += kPageWords) acc ^= lg[w];
                acc ^= lg[kLargeWords - 1U];
                acc ^= (1ULL << 0U) | (1ULL << 1U) | (1ULL << 2U);

                if (use_mi) {
                    ::mi_free_size(lg, kLargeBytes);
                    ::mi_free_size(t3, kTier3Bytes);
                    for (std::size_t i = 0; i < kTier2Count; ++i) {
                        ::mi_free_size(t2_ptrs[i], kTier2Sizes[i % kTier2Sizes.size()]);
                    }
                } else {
                    std::free(lg);
                    std::free(t3);
                    for (std::size_t i = 0; i < kTier2Count; ++i) std::free(t2_ptrs[i]);
                }

                if (measure) after_rss = current_rss_bytes();
                last_ = acc;
                benchkit::do_not_optimize(last_);
            }
        }

        peak_rss_bytes_ = static_cast<double>(peak_rss);
        rss_delta_bytes_ =
            (after_rss > baseline_rss_) ? static_cast<double>(after_rss - baseline_rss_) : 0.0;
        last_rss_bytes_ = static_cast<std::int64_t>(after_rss);
    }

    benchkit::VerifyResult verify(std::size_t) override {
        if (last_ != expected_) {
            return {.ok = false, .error = "MediumLargeRss digest mismatch"};
        }
        return {
            .ok        = true,
            .digest    = benchkit::mix64(last_),
            .aux       = {{"rss_delta_bytes", rss_delta_bytes_}, {"peak_rss_bytes", peak_rss_bytes_}},
            .rss_bytes = last_rss_bytes_,
        };
    }

private:
    static std::uint64_t process_baseline_rss() noexcept {
        static const std::uint64_t kBaseline = current_rss_bytes();
        return kBaseline;
    }

    Engine        eng_;
    std::uint64_t seed_;
    std::uint64_t baseline_rss_    = 0;
    std::uint64_t expected_        = 0;
    std::uint64_t last_            = 0;
    double        rss_delta_bytes_ = 0.0;
    double        peak_rss_bytes_  = 0.0;
    std::int64_t  last_rss_bytes_  = -1;
};

#if defined(DCT8_ABI_VERSION) && DCT8_ABI_VERSION >= 2

// 12. Large Persistent Live Graph Pause Profile (~64 MiB resident + nursery churn + Minor/Major GC)
struct PauseNode64 {
    dct8::edge<PauseNode64> left;
    dct8::edge<PauseNode64> right;
    dct8::edge<PauseNode64> churn_child;
    std::uint64_t           key;
    std::uint64_t           p0;
    std::uint64_t           p1;
    std::uint64_t           p2;
    std::uint64_t           p3;
};
static_assert(sizeof(PauseNode64) == 64);

struct PauseRootTable {
    static constexpr std::size_t SLOTS = 64;
    dct8::edge<PauseNode64>      roots[SLOTS]{};
};
static_assert(sizeof(PauseRootTable) == 512);

struct RawPauseNode64 {
    RawPauseNode64* left;
    RawPauseNode64* right;
    RawPauseNode64* churn_child;
    std::uint64_t   key;
    std::uint64_t   p0;
    std::uint64_t   p1;
    std::uint64_t   p2;
    std::uint64_t   p3;
};
static_assert(sizeof(RawPauseNode64) == 64);

class LargeLivePauseKernel final : public benchkit::Kernel {
public:
    static constexpr std::size_t   ROOT_COUNT            = PauseRootTable::SLOTS;
    static constexpr int           TREE_DEPTH            = 13; // 16,383 nodes/tree -> 1,048,512 nodes = 64.0 MiB
    static constexpr std::size_t   HOPS_PER_ROOT         = 4;
    static constexpr std::size_t   CHURN_ROUNDS          = 32;
    static constexpr std::size_t   TRANSIENT_PER_ROUND   = 12;
    static constexpr int           TRANSIENT_DEPTH       = 8;  // 511 nodes (~32 KiB) * 12 = ~384 KiB/round
    static constexpr int           MUTATED_SUBTREE_DEPTH = 4;  // 31 young nodes (~2 KiB) retained per mutation
    static constexpr std::size_t   COLLECT_BYTES         = 2ULL << 20;
    static constexpr std::uint64_t PAYLOAD_XOR           = 0x55AA55AA55AA55AAULL;

    LargeLivePauseKernel(Engine eng, std::uint64_t seed)
        : eng_(eng), base_seed_((seed % 65521ULL) + 13ULL) {
        std::uint64_t base_sum = 0ULL;
        for (std::size_t i = 0; i < ROOT_COUNT; ++i) {
            base_sum += oracle_pure_tree(TREE_DEPTH, root_key(i));
        }

        struct TargetState {
            bool          touched       = false;
            std::uint64_t key           = 0ULL;
            std::uint64_t orig_p0       = 0ULL;
            std::uint64_t curr_p0       = 0ULL;
            std::uint64_t curr_churn    = 0ULL;
        };
        std::array<TargetState, ROOT_COUNT * HOPS_PER_ROOT> targets{};

        for (std::size_t r = 0; r < CHURN_ROUNDS; ++r) {
            std::uint64_t round_transient_xor = 0ULL;
            for (std::size_t t = 0; t < TRANSIENT_PER_ROUND; ++t) {
                round_transient_xor ^= oracle_pure_tree(TRANSIENT_DEPTH, transient_key(r, t));
            }
            const std::uint64_t churn_sum = oracle_pure_tree(MUTATED_SUBTREE_DEPTH, mutated_key(r));
            const std::size_t   idx       = (r * 7U) & (ROOT_COUNT - 1U);
            const std::size_t   hop       = r & (HOPS_PER_ROOT - 1U);
            TargetState&        ts        = targets[idx * HOPS_PER_ROOT + hop];
            if (!ts.touched) {
                ts.touched = true;
                ts.key     = target_key(idx, hop);
                ts.orig_p0 = ts.key ^ PAYLOAD_XOR;
                ts.curr_p0 = ts.orig_p0;
            }
            ts.curr_p0 ^= round_transient_xor;
            ts.curr_churn = churn_sum;
        }

        std::uint64_t total = base_sum;
        for (const TargetState& ts : targets) {
            if (!ts.touched) continue;
            const std::uint64_t p3       = ts.key + 3ULL;
            const std::uint64_t orig_val = ts.key ^ ts.orig_p0 ^ p3;
            const std::uint64_t new_val  = (ts.key ^ ts.curr_p0 ^ p3) + (ts.curr_churn * 3ULL);
            total                        = total - orig_val + new_val;
        }
        expected_ = total;
    }

    void run_batch(std::size_t batch) override {
        std::uint64_t peak_rss          = 0ULL;
        std::uint64_t after_rss         = 0ULL;
        std::uint64_t minor_max_ns      = 0ULL;
        std::uint64_t major_max_ns      = 0ULL;
        minor_gc_seen_                  = true;
        major_gc_seen_                  = true;

        for (std::size_t b = 0; b < batch; ++b) {
            std::uint64_t acc = 0ULL;

            if (eng_ == Engine::kDct8Raw || eng_ == Engine::kDct8Make) {
                const bool use_make = (eng_ == Engine::kDct8Make);
                {
                    dct8::heap gc({.collect_bytes = COLLECT_BYTES,
                                   .eden_bytes    = COLLECT_BYTES,
                                   .mode          = dct8::collection_mode::generational});

                    // Phase 1: Build ~64 MiB persistent live pointer graph and promote to mature.
                    auto table = gc.run([&](dct8::scope& sc) {
                        PauseRootTable* tbl =
                            use_make ? sc.make<PauseRootTable>().get() : new PauseRootTable{};
                        for (std::size_t i = 0; i < ROOT_COUNT; ++i) {
                            PauseNode64* root_node = use_make
                                                         ? build_gc_make(sc, TREE_DEPTH, root_key(i))
                                                         : build_gc_raw(TREE_DEPTH, root_key(i));
                            tbl->roots[i]          = dct8::gc<PauseNode64>(root_node);
                        }
                        return dct8::gc<PauseRootTable>(tbl);
                    });

                    gc.collect(); // Promote entire 64 MiB graph to mature and record Major GC pause.
                    dct8_heap_stats st_p1{};
                    ::dct8_heap_stats_read(gc.raw_handle(), &st_p1);
                    major_max_ns                 = std::max(major_max_ns, st_p1.last_pause_ns);
                    std::uint64_t prev_minor     = st_p1.minor_collections;
                    std::uint64_t prev_major     = st_p1.major_collections;
                    std::uint64_t minor_observed = 0ULL;

                    // Phase 2: Repeated nursery churn + mature edge<Node> mutations triggering Minor GCs.
                    gc.run([&](dct8::scope& sc) {
                        for (std::size_t r = 0; r < CHURN_ROUNDS; ++r) {
                            std::uint64_t round_transient_xor = 0ULL;
                            for (std::size_t t = 0; t < TRANSIENT_PER_ROUND; ++t) {
                                PauseNode64* tmp =
                                    use_make ? build_gc_make(sc, TRANSIENT_DEPTH, transient_key(r, t))
                                             : build_gc_raw(TRANSIENT_DEPTH, transient_key(r, t));
                                round_transient_xor ^= walk_gc_tree(tmp);
                            }
                            PauseNode64* young_sub =
                                use_make ? build_gc_make(sc, MUTATED_SUBTREE_DEPTH, mutated_key(r))
                                         : build_gc_raw(MUTATED_SUBTREE_DEPTH, mutated_key(r));
                            const std::size_t idx    = (r * 7U) & (ROOT_COUNT - 1U);
                            const std::size_t hop    = r & (HOPS_PER_ROOT - 1U);
                            PauseNode64*      target = select_gc_target(table->roots[idx].get(), hop);
                            target->p0 ^= round_transient_xor;
                            target->churn_child = dct8::gc<PauseNode64>(young_sub);

                            dct8_heap_stats st_r{};
                            ::dct8_heap_stats_read(gc.raw_handle(), &st_r);
                            if (st_r.minor_collections > prev_minor) {
                                minor_max_ns = std::max(minor_max_ns, st_r.last_pause_ns);
                                minor_observed += (st_r.minor_collections - prev_minor);
                                prev_minor = st_r.minor_collections;
                            } else if (st_r.major_collections > prev_major) {
                                major_max_ns = std::max(major_max_ns, st_r.last_pause_ns);
                                prev_major   = st_r.major_collections;
                            }
                        }
                    });

                    peak_rss = std::max(peak_rss, current_rss_bytes());

                    // Phase 3: Explicit Major GC over full resident graph + deterministic digest walk.
                    gc.collect();
                    dct8_heap_stats st_p3{};
                    ::dct8_heap_stats_read(gc.raw_handle(), &st_p3);
                    major_max_ns = std::max(major_max_ns, st_p3.last_pause_ns);
                    if (minor_observed == 0ULL) minor_gc_seen_ = false;
                    if (st_p3.major_collections <= prev_major) major_gc_seen_ = false;
                    peak_rss = std::max(peak_rss, current_rss_bytes());

                    acc = gc.run([&](dct8::scope&) {
                        std::uint64_t sum = 0ULL;
                        for (std::size_t i = 0; i < ROOT_COUNT; ++i) {
                            sum += walk_gc_tree(table->roots[i].get());
                        }
                        return sum;
                    });
                }
                after_rss = current_rss_bytes();
            } else {
                const bool use_mi = (eng_ == Engine::kMimalloc);
                std::array<RawPauseNode64*, ROOT_COUNT> roots{};
                for (std::size_t i = 0; i < ROOT_COUNT; ++i) {
                    roots[i] = build_raw_tree(TREE_DEPTH, root_key(i), use_mi);
                }

                for (std::size_t r = 0; r < CHURN_ROUNDS; ++r) {
                    std::uint64_t round_transient_xor = 0ULL;
                    for (std::size_t t = 0; t < TRANSIENT_PER_ROUND; ++t) {
                        RawPauseNode64* tmp =
                            build_raw_tree(TRANSIENT_DEPTH, transient_key(r, t), use_mi);
                        round_transient_xor ^= walk_raw_tree(tmp);
                        free_raw_tree(tmp, use_mi);
                    }
                    RawPauseNode64* young_sub =
                        build_raw_tree(MUTATED_SUBTREE_DEPTH, mutated_key(r), use_mi);
                    const std::size_t idx    = (r * 7U) & (ROOT_COUNT - 1U);
                    const std::size_t hop    = r & (HOPS_PER_ROOT - 1U);
                    RawPauseNode64*   target = select_raw_target(roots[idx], hop);
                    if (target->churn_child != nullptr) {
                        free_raw_tree(target->churn_child, use_mi);
                    }
                    target->p0 ^= round_transient_xor;
                    target->churn_child = young_sub;
                }

                peak_rss = std::max(peak_rss, current_rss_bytes());
                for (std::size_t i = 0; i < ROOT_COUNT; ++i) {
                    acc += walk_raw_tree(roots[i]);
                }
                for (std::size_t i = 0; i < ROOT_COUNT; ++i) {
                    free_raw_tree(roots[i], use_mi);
                }
                after_rss = current_rss_bytes();
            }

            last_ = acc;
            benchkit::do_not_optimize(last_);
        }

        minor_max_pause_us_ = static_cast<double>(minor_max_ns) / 1000.0;
        major_max_pause_us_ = static_cast<double>(major_max_ns) / 1000.0;
        peak_rss_bytes_     = static_cast<double>(peak_rss);
        last_rss_bytes_     = static_cast<std::int64_t>(after_rss);
    }

    benchkit::VerifyResult verify(std::size_t) override {
        if (!minor_gc_seen_) {
            return {.ok = false, .error = "LargeLivePause expected >= 1 Minor GC during churn"};
        }
        if (!major_gc_seen_) {
            return {.ok = false, .error = "LargeLivePause expected >= 1 explicit Major GC"};
        }
        if (last_ != expected_) {
            return {.ok = false, .error = "LargeLivePause persistent-graph digest mismatch"};
        }
        benchkit::VerifyResult res{
            .ok        = true,
            .digest    = benchkit::mix64(last_),
            .rss_bytes = last_rss_bytes_,
        };
        if (eng_ == Engine::kDct8Raw || eng_ == Engine::kDct8Make) {
            res.aux = {
                {"minor_max_pause_us", minor_max_pause_us_},
                {"major_max_pause_us", major_max_pause_us_},
                {"peak_rss_bytes", peak_rss_bytes_},
            };
        } else {
            res.aux = {{"peak_rss_bytes", peak_rss_bytes_}};
        }
        return res;
    }

private:
    [[nodiscard]] std::uint64_t root_key(std::size_t i) const noexcept {
        return base_seed_ + (static_cast<std::uint64_t>(i) * 101ULL) + 1ULL;
    }

    [[nodiscard]] std::uint64_t transient_key(std::size_t r, std::size_t t) const noexcept {
        return base_seed_ + 500000ULL + (static_cast<std::uint64_t>(r) * 97ULL)
               + static_cast<std::uint64_t>(t);
    }

    [[nodiscard]] std::uint64_t mutated_key(std::size_t r) const noexcept {
        return base_seed_ + 1000000ULL + (static_cast<std::uint64_t>(r) * 37ULL);
    }

    [[nodiscard]] std::uint64_t target_key(std::size_t idx, std::size_t hop) const noexcept {
        const std::uint64_t rk = root_key(idx);
        switch (hop) {
            case 0: return rk;
            case 1: return rk * 2ULL + 1ULL;
            case 2: return rk * 2ULL + 2ULL;
            default: return (rk * 2ULL + 1ULL) * 2ULL + 1ULL;
        }
    }

    static std::uint64_t oracle_pure_tree(int depth, std::uint64_t key) noexcept {
        const std::uint64_t self = key ^ (key ^ PAYLOAD_XOR) ^ (key + 3ULL);
        if (depth == 0) return self;
        return self + oracle_pure_tree(depth - 1, key * 2ULL + 1ULL)
               + oracle_pure_tree(depth - 1, key * 2ULL + 2ULL);
    }

    static PauseNode64* build_gc_raw(int depth, std::uint64_t key) {
        if (depth == 0) {
            return new PauseNode64{dct8::edge<PauseNode64>{}, dct8::edge<PauseNode64>{},
                                   dct8::edge<PauseNode64>{}, key, key ^ PAYLOAD_XOR, key + 1ULL,
                                   key + 2ULL, key + 3ULL};
        }
        PauseNode64* l = build_gc_raw(depth - 1, key * 2ULL + 1ULL);
        PauseNode64* r = build_gc_raw(depth - 1, key * 2ULL + 2ULL);
        return new PauseNode64{dct8::edge<PauseNode64>(l), dct8::edge<PauseNode64>(r),
                               dct8::edge<PauseNode64>{}, key, key ^ PAYLOAD_XOR, key + 1ULL,
                               key + 2ULL, key + 3ULL};
    }

    static PauseNode64* build_gc_make(dct8::scope& sc, int depth, std::uint64_t key) {
        if (depth == 0) {
            return sc
                .make<PauseNode64>(dct8::edge<PauseNode64>{}, dct8::edge<PauseNode64>{},
                                   dct8::edge<PauseNode64>{}, key, key ^ PAYLOAD_XOR, key + 1ULL,
                                   key + 2ULL, key + 3ULL)
                .get();
        }
        PauseNode64* l = build_gc_make(sc, depth - 1, key * 2ULL + 1ULL);
        PauseNode64* r = build_gc_make(sc, depth - 1, key * 2ULL + 2ULL);
        return sc
            .make<PauseNode64>(dct8::edge<PauseNode64>(l), dct8::edge<PauseNode64>(r),
                               dct8::edge<PauseNode64>{}, key, key ^ PAYLOAD_XOR, key + 1ULL,
                               key + 2ULL, key + 3ULL)
            .get();
    }

    static std::uint64_t walk_gc_tree(const PauseNode64* n) noexcept {
        std::uint64_t sum = n->key ^ n->p0 ^ n->p3;
        if (const PauseNode64* c = n->churn_child.get()) {
            sum += walk_gc_tree(c) * 3ULL;
        }
        if (const PauseNode64* l = n->left.get()) {
            sum += walk_gc_tree(l) + walk_gc_tree(n->right.get());
        }
        return sum;
    }

    static PauseNode64* select_gc_target(PauseNode64* root, std::size_t hop) noexcept {
        switch (hop) {
            case 0: return root;
            case 1: return root->left.get();
            case 2: return root->right.get();
            default: return root->left->left.get();
        }
    }

    static RawPauseNode64* build_raw_tree(int depth, std::uint64_t key, bool use_mi) {
        auto* mem = static_cast<RawPauseNode64*>(
            use_mi ? mi_fast_alloc<sizeof(RawPauseNode64)>() : std::malloc(sizeof(RawPauseNode64)));
        if (depth == 0) {
            return ::new (mem) RawPauseNode64{nullptr, nullptr, nullptr, key, key ^ PAYLOAD_XOR,
                                              key + 1ULL, key + 2ULL, key + 3ULL};
        }
        RawPauseNode64* l = build_raw_tree(depth - 1, key * 2ULL + 1ULL, use_mi);
        RawPauseNode64* r = build_raw_tree(depth - 1, key * 2ULL + 2ULL, use_mi);
        return ::new (mem) RawPauseNode64{l, r, nullptr, key, key ^ PAYLOAD_XOR, key + 1ULL,
                                          key + 2ULL, key + 3ULL};
    }

    static std::uint64_t walk_raw_tree(const RawPauseNode64* n) noexcept {
        std::uint64_t sum = n->key ^ n->p0 ^ n->p3;
        if (n->churn_child != nullptr) {
            sum += walk_raw_tree(n->churn_child) * 3ULL;
        }
        if (n->left != nullptr) {
            sum += walk_raw_tree(n->left) + walk_raw_tree(n->right);
        }
        return sum;
    }

    static RawPauseNode64* select_raw_target(RawPauseNode64* root, std::size_t hop) noexcept {
        switch (hop) {
            case 0: return root;
            case 1: return root->left;
            case 2: return root->right;
            default: return root->left->left;
        }
    }

    static void free_raw_tree(RawPauseNode64* n, bool use_mi) noexcept {
        if (!n) return;
        free_raw_tree(n->churn_child, use_mi);
        free_raw_tree(n->left, use_mi);
        free_raw_tree(n->right, use_mi);
        if (use_mi) mi_fast_free<sizeof(RawPauseNode64)>(n);
        else std::free(n);
    }

    Engine        eng_;
    std::uint64_t base_seed_;
    std::uint64_t expected_           = 0ULL;
    std::uint64_t last_               = 0ULL;
    double        minor_max_pause_us_ = 0.0;
    double        major_max_pause_us_ = 0.0;
    double        peak_rss_bytes_     = 0.0;
    std::int64_t  last_rss_bytes_     = -1;
    bool          minor_gc_seen_      = true;
    bool          major_gc_seen_      = true;
};

#endif // DCT8_ABI_VERSION >= 2

#endif // DCT8_BENCH_V1

} // namespace

int main(int argc, char** argv) {
    benchkit::Registry             reg;
    const std::vector<std::string> serial_cols = {
        "dct8/serial",
        "dct8-make/serial",
        "mimalloc/serial",
        "sys-malloc/serial",
    };
    const std::vector<std::string> t4_cols = {
        "dct8/t4",
        "dct8-make/t4",
        "mimalloc/t4",
        "sys-malloc/t4",
    };

    reg.add_case({
        .id         = "lexical_arena/lifo_frame_64b@serial",
        .operation  = "lexical_arena",
        .axes       = {{"profile", "lifo_frame_64b"}},
        .work_units = LexicalArenaKernel::kWorkUnits,
        .unit       = "items",
        .columns    = serial_cols,
        .prepare    = [](std::string_view col, std::uint64_t seed) {
            return std::make_unique<LexicalArenaKernel>(parse_engine(col), seed);
        },
    });
    reg.add_case({
        .id         = "ephemeral_ast/zero_escape@serial",
        .operation  = "ephemeral_ast",
        .axes       = {{"profile", "zero_escape"}},
        .work_units = EphemeralAstKernel::work_units_for(1),
        .unit       = "items",
        .columns    = serial_cols,
        .prepare    = [](std::string_view col, std::uint64_t seed) {
            return std::make_unique<EphemeralAstKernel>(parse_engine(col), 1, seed);
        },
    });
    reg.add_case({
        .id         = "ephemeral_ast/zero_escape@t4",
        .operation  = "ephemeral_ast",
        .axes       = {{"profile", "zero_escape"}},
        .work_units = EphemeralAstKernel::work_units_for(4),
        .unit       = "items",
        .columns    = t4_cols,
        .prepare    = [](std::string_view col, std::uint64_t seed) {
            return std::make_unique<EphemeralAstKernel>(parse_engine(col), 4, seed);
        },
    });
    reg.add_case({
        .id         = "gcbench/generational_trees@serial",
        .operation  = "gcbench",
        .axes       = {{"profile", "generational_trees"}},
        .work_units = GCBenchTreesKernel::single_worker_units(),
        .unit       = "items",
        .columns    = serial_cols,
        .prepare    = [](std::string_view col, std::uint64_t seed) {
            return std::make_unique<GCBenchTreesKernel>(parse_engine(col), 1, seed);
        },
    });
    reg.add_case({
        .id         = "gcbench/generational_trees@t4",
        .operation  = "gcbench",
        .axes       = {{"profile", "generational_trees"}},
        .work_units = GCBenchTreesKernel::single_worker_units() * 4ULL,
        .unit       = "items",
        .columns    = t4_cols,
        .prepare    = [](std::string_view col, std::uint64_t seed) {
            return std::make_unique<GCBenchTreesKernel>(parse_engine(col), 4, seed);
        },
    });
    reg.add_case({
        .id         = "write_barrier/old_to_young_ring@serial",
        .operation  = "write_barrier",
        .axes       = {{"profile", "old_to_young_ring"}},
        .work_units = 1,
        .unit       = "calls",
        .columns    = serial_cols,
        .prepare    = [](std::string_view col, std::uint64_t seed) {
            return std::make_unique<WriteBarrierKernel>(parse_engine(col), seed);
        },
    });
    reg.add_case({
        .id         = "sliding_window/cyclic_lru_dag@t4",
        .operation  = "sliding_window",
        .axes       = {{"profile", "cyclic_lru_dag"}},
        .work_units = 1,
        .unit       = "calls",
        .columns    = t4_cols,
        .prepare    = [](std::string_view col, std::uint64_t seed) {
            return std::make_unique<SlidingWindowDagKernel>(parse_engine(col), seed);
        },
    });
    reg.add_case({
        .id         = "hetero_noscan/mixed_embed_raii@t4",
        .operation  = "hetero_noscan",
        .axes       = {{"profile", "mixed_embed_raii"}},
        .work_units = 1,
        .unit       = "calls",
        .columns    = t4_cols,
        .prepare    = [](std::string_view col, std::uint64_t seed) {
            return std::make_unique<HeteroNoscanRaiiKernel>(parse_engine(col), seed);
        },
    });
    reg.add_case({
        .id         = "xthread_pipe/producer_consumer@t4",
        .operation  = "xthread_pipe",
        .axes       = {{"profile", "producer_consumer"}},
        .work_units = 1,
        .unit       = "calls",
        .columns    = t4_cols,
        .prepare    = [](std::string_view col, std::uint64_t seed) {
            return std::make_unique<CrossThreadPipeKernel>(parse_engine(col), seed);
        },
    });
    reg.add_case({
        .id         = "realtime_isolation/tail_pause@t4",
        .operation  = "realtime_isolation",
        .axes       = {{"profile", "tail_pause"}},
        .work_units = 1,
        .unit       = "calls",
        .columns    = t4_cols,
        .prepare    = [](std::string_view col, std::uint64_t seed) {
            return std::make_unique<RealtimeIsolationKernel>(parse_engine(col), seed);
        },
    });
#if DCT8_BENCH_V1
    reg.add_case({
        .id         = "jit_manual_hotbin/hotbin_96b_manual@serial",
        .operation  = "jit_manual_hotbin",
        .axes       = {{"profile", "hotbin_96b_manual"}},
        .work_units = JitManualHotbinSerialKernel::kWorkUnits,
        .unit       = "items",
        .columns    = serial_cols,
        .prepare    = [](std::string_view col, std::uint64_t seed) {
            return std::make_unique<JitManualHotbinSerialKernel>(parse_engine(col), seed);
        },
    });
    reg.add_case({
        .id         = "jit_manual_hotbin/hotbin_xthread_manual_free@t4",
        .operation  = "jit_manual_hotbin",
        .axes       = {{"profile", "hotbin_xthread_manual_free"}},
        .work_units = JitManualXThreadKernel::kWorkUnits,
        .unit       = "items",
        .columns    = t4_cols,
        .prepare    = [](std::string_view col, std::uint64_t seed) {
            return std::make_unique<JitManualXThreadKernel>(parse_engine(col), seed);
        },
    });
    reg.add_case({
        .id         = "jit_card_barrier/card_tagged_lazy_fin@serial",
        .operation  = "jit_card_barrier",
        .axes       = {{"profile", "card_tagged_lazy_fin"}},
        .work_units = 1,
        .unit       = "calls",
        .columns    = serial_cols,
        .prepare    = [](std::string_view col, std::uint64_t seed) {
            return std::make_unique<JitCardBarrierKernel>(parse_engine(col), seed);
        },
    });
    reg.add_case({
        .id         = "medium_large_rss/tier2_large_madvise@serial",
        .operation  = "medium_large_rss",
        .axes       = {{"profile", "tier2_large_madvise"}},
        .work_units = 1,
        .unit       = "calls",
        .columns    = serial_cols,
        .prepare    = [](std::string_view col, std::uint64_t seed) {
            return std::make_unique<MediumLargeRssKernel>(parse_engine(col), seed);
        },
    });
#if defined(DCT8_ABI_VERSION) && DCT8_ABI_VERSION >= 2
    reg.add_case({
        .id         = "large_live_pause/persistent_graph_64m@serial",
        .operation  = "large_live_pause",
        .axes       = {{"profile", "persistent_graph_64m"}},
        .work_units = 1,
        .unit       = "calls",
        .columns    = serial_cols,
        .prepare    = [](std::string_view col, std::uint64_t seed) {
            return std::make_unique<LargeLivePauseKernel>(parse_engine(col), seed);
        },
    });
#endif
#endif

    return reg.run_cli(argc, argv);
}
