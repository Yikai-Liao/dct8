// SPDX-License-Identifier: MIT
#include "benchkit.hpp"
#include "dct8/dct8.hpp"
#include <mimalloc.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#if __has_include("dct8/gc.hpp")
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
            return;
        }
        for (std::size_t b = 0; b < batch; ++b) {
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
            last_ = total.load(std::memory_order_relaxed);
            benchkit::do_not_optimize(last_);
        }
    }

    benchkit::VerifyResult verify(std::size_t) override {
        if (last_ != expected_) return {.ok = false, .error = "GCBench checksum mismatch"};
        return {.ok = true, .digest = benchkit::mix64(static_cast<std::uint64_t>(last_))};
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

    Engine       eng_;
    int          workers_;
    std::int64_t base_seed_;
    std::int64_t expected_ = 0;
    std::int64_t last_     = 0;
};

// 4. Old-to-Young Write-Watch Barrier Stress (mature ring continuously mutated with young trees)
struct RingContainer {
    TreeNode* slots[64]{};
};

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
#if DCT8_BENCH_V1
                dct8::heap gc({.collect_bytes = 256ULL << 10,
                               .eden_bytes    = 128ULL << 10,
                               .mode          = dct8::collection_mode::generational_write_watch});
                auto ring = gc.run([&](dct8::scope& sc) {
                    RingContainer* r =
                        (eng_ == Engine::kDct8Make) ? sc.make<RingContainer>().get() : new RingContainer{};
                    for (int i = 0; i < 64; ++i) {
                        r->slots[i] = (eng_ == Engine::kDct8Make) ? build_make(sc, 2, base_seed_ + i)
                                                                  : build_raw(2, base_seed_ + i);
                    }
                    return dct8::gc<RingContainer>(r);
                });
                gc.collect(); // Promote RingContainer into Mature write-watched generation!
                sum = gc.run([&](dct8::scope& sc) {
                    for (int m = 0; m < kMutations; ++m) {
                        ring->slots[m & 63] = (eng_ == Engine::kDct8Make)
                                                  ? build_make(sc, kSubDepth, base_seed_ + 100 + m)
                                                  : build_raw(kSubDepth, base_seed_ + 100 + m);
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
        for (std::size_t b = 0; b < batch; ++b) {
#if DCT8_BENCH_V1
            dct8::heap shared_gc({.collect_bytes = 2ULL << 20});
#else
            dct8::space shared_gc({.arena_bytes = 128ULL << 20, .collect_bytes = 2ULL << 20});
#endif
            std::atomic<std::int64_t> total{0};
            std::vector<std::thread>  ts;
            ts.reserve(kWorkers);
            for (int w = 0; w < kWorkers; ++w) {
                ts.emplace_back([&, w] {
                    std::int64_t local_sum = 0;
                    if (eng_ == Engine::kDct8Raw || eng_ == Engine::kDct8Make) {
#if DCT8_BENCH_V1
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
                                top->self_cycle         = top;
                                window[s & (kWindow - 1)] = top;
                            }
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
            last_ = total.load(std::memory_order_relaxed);
            benchkit::do_not_optimize(last_);
        }
    }

    benchkit::VerifyResult verify(std::size_t) override {
        if (last_ != expected_) return {.ok = false, .error = "SlidingWindow DAG mismatch"};
        return {.ok = true, .digest = benchkit::mix64(static_cast<std::uint64_t>(last_))};
    }

private:
    Engine       eng_;
    std::int64_t base_seed_;
    std::int64_t expected_ = 0;
    std::int64_t last_     = 0;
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
#if DCT8_BENCH_V1
                dct8::heap shared_gc({.collect_bytes = 2ULL << 20});
#else
                dct8::space shared_gc({.arena_bytes = 128ULL << 20, .collect_bytes = 2ULL << 20});
#endif
                std::vector<std::thread> ts;
                ts.reserve(kWorkers);
                for (int w = 0; w < kWorkers; ++w) {
                    ts.emplace_back([&, w] {
                        std::int64_t local = 0;
                        if (eng_ == Engine::kDct8Raw || eng_ == Engine::kDct8Make) {
#if DCT8_BENCH_V1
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
#if DCT8_BENCH_V1
            dct8::heap                         shared_gc({.collect_bytes = 4ULL << 20});
            std::vector<dct8::root<MsgPacket*>> ring_roots;
#else
            dct8::space                       shared_gc({.arena_bytes = 128ULL << 20, .collect_bytes = 4ULL << 20});
            std::vector<dct8::var<MsgPacket*>> ring_roots;
#endif
            SpscRing                rings[kPairs];
            std::vector<MsgPacket*> raw_backing[kPairs];
            if (eng_ == Engine::kDct8Raw || eng_ == Engine::kDct8Make) {
                ring_roots.reserve(kPairs);
#if DCT8_BENCH_V1
                shared_gc.run([&](dct8::scope& sc) {
                    for (int p = 0; p < kPairs; ++p) {
                        rings[p].buf = new MsgPacket*[SpscRing::kCap * SpscRing::kBatch]();
                        ring_roots.push_back(sc.pin(dct8::gc<MsgPacket*>(rings[p].buf)));
                    }
                });
#else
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
#if DCT8_BENCH_V1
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
#else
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
#if DCT8_BENCH_V1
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
#else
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
#if DCT8_BENCH_V1
            dct8::heap shared_gc({.collect_bytes = 1ULL << 20});
#else
            dct8::space shared_gc({.arena_bytes = 128ULL << 20, .collect_bytes = 1ULL << 20});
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
                    for (int r = 0; r < kTreesPerWorker; ++r) {
                        const std::int64_t rv = base_seed_ + w * 17 + r;
                        if (eng_ == Engine::kDct8Raw) {
#if DCT8_BENCH_V1
                            local += shared_gc.run([&](dct8::scope&) { return walk_tree(build_raw(kDepth, rv)); });
#else
                            dct8::guard _(shared_gc);
                            local += walk_tree(build_raw(kDepth, rv));
#endif
                        } else if (eng_ == Engine::kDct8Make) {
#if DCT8_BENCH_V1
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

    return reg.run_cli(argc, argv);
}
