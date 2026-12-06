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
#include <string>
#include <string_view>
#include <thread>
#include <vector>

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
    TreeNode* left;
    TreeNode* right;
};
static_assert(sizeof(TreeNode) == 24);

TreeNode* build_raw(int depth, std::int64_t item) {
    if (depth == 0) return new TreeNode{item, nullptr, nullptr};
    TreeNode* l = build_raw(depth - 1, item * 2 - 1);
    TreeNode* r = build_raw(depth - 1, item * 2);
    return new TreeNode{item, l, r};
}

TreeNode* build_make(int depth, std::int64_t item) {
    if (depth == 0) return dct8::make<TreeNode>(item, nullptr, nullptr);
    TreeNode* l = build_make(depth - 1, item * 2 - 1);
    TreeNode* r = build_make(depth - 1, item * 2);
    return dct8::make<TreeNode>(item, l, r);
}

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

// Pure mathematical oracle without heap allocation: exact recurrence of walk_tree(build_*(d, x)).
std::int64_t oracle_tree(int depth, std::int64_t item) noexcept {
    if (depth == 0) return item;
    return item + oracle_tree(depth - 1, item * 2 - 1) - oracle_tree(depth - 1, item * 2);
}

// 1. 4 GiB Virtual-Cage Lexical Arena Burst vs mimalloc & malloc
class LexicalArenaKernel final : public benchkit::Kernel {
public:
    static constexpr std::size_t kFrames = 64;
    static constexpr std::size_t kSlotsPerFrame = 64;
    static constexpr std::uint64_t kWorkUnits = kFrames * kSlotsPerFrame;

    LexicalArenaKernel(Engine eng, std::uint64_t seed) : eng_(eng), seed_(seed) {
        std::uint64_t acc = 0;
        for (std::size_t f = 0; f < kFrames; ++f) {
            for (std::size_t i = 0; i < kSlotsPerFrame; ++i) {
                const std::uint64_t v = benchkit::mix64(seed_ + f * 131ULL + i);
                acc ^= v;
            }
            acc ^= 1ULL;
        }
        expected_ = acc;
    }

    void run_batch(std::size_t batch) override {
        for (std::size_t b = 0; b < batch; ++b) {
            std::uint64_t acc = 0;
            std::uint64_t* ptrs[kSlotsPerFrame];
            for (std::size_t f = 0; f < kFrames; ++f) {
                if (eng_ == Engine::kDct8Raw || eng_ == Engine::kDct8Make) {
                    const std::uint64_t mark = dct8::lexical_arena::enter();
                    for (std::size_t i = 0; i < kSlotsPerFrame; ++i) {
                        auto* p = static_cast<std::uint64_t*>(dct8::lexical_arena::alloc(64));
                        p[0] = benchkit::mix64(seed_ + f * 131ULL + i);
                        ptrs[i] = p;
                    }
                    benchkit::clobber_memory();
                    for (std::size_t i = 0; i < kSlotsPerFrame; ++i) {
                        acc ^= ptrs[i][0];
                    }
                    acc ^= static_cast<std::uint64_t>(dct8::lexical_arena::in_cage(ptrs[0]));
                    dct8::lexical_arena::leave(mark);
                } else if (eng_ == Engine::kMimalloc) {
                    for (std::size_t i = 0; i < kSlotsPerFrame; ++i) {
                        auto* p = static_cast<std::uint64_t*>(mi_fast_alloc<64>());
                        p[0] = benchkit::mix64(seed_ + f * 131ULL + i);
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
                        p[0] = benchkit::mix64(seed_ + f * 131ULL + i);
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
        if (last_ != expected_) {
            return {.ok = false, .error = "LexicalArena digest mismatch"};
        }
        return {.ok = true, .digest = benchkit::mix64(last_)};
    }

private:
    Engine eng_;
    std::uint64_t seed_;
    std::uint64_t expected_ = 0;
    std::uint64_t last_ = 0;
};

// 2. Ephemeral Request AST (W1: serial & 4-thread parallel)
class EphemeralAstKernel final : public benchkit::Kernel {
public:
    static constexpr int kDepth = 9; // 1023 nodes per tree
    static constexpr int kTreesPerWorker = 8;
    static constexpr std::uint64_t kNodesPerTree = (1ULL << (kDepth + 1)) - 1ULL;

    EphemeralAstKernel(Engine eng, int workers, std::uint64_t seed)
        : eng_(eng),
          workers_(workers),
          base_seed_(static_cast<std::int64_t>((seed % 10007ULL) + 1ULL)) {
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
            dct8::space local_gc({.arena_bytes = 64ULL << 20});
            for (std::size_t b = 0; b < batch; ++b) {
                last_ = run_worker_slice(0, local_gc);
                benchkit::do_not_optimize(last_);
            }
            return;
        }
        for (std::size_t b = 0; b < batch; ++b) {
            std::atomic<std::int64_t> total{0};
            std::vector<std::thread> ts;
            ts.reserve(static_cast<std::size_t>(workers_));
            for (int w = 0; w < workers_; ++w) {
                ts.emplace_back([&, w] {
                    dct8::space local_gc({.arena_bytes = 64ULL << 20});
                    total.fetch_add(run_worker_slice(w, local_gc), std::memory_order_relaxed);
                });
            }
            for (auto& t : ts) t.join();
            last_ = total.load(std::memory_order_relaxed);
            benchkit::do_not_optimize(last_);
        }
    }

    benchkit::VerifyResult verify(std::size_t) override {
        if (last_ != expected_) {
            return {.ok = false, .error = "EphemeralAst tree checksum mismatch"};
        }
        return {.ok = true, .digest = benchkit::mix64(static_cast<std::uint64_t>(last_))};
    }

private:
    std::int64_t run_worker_slice(int w, dct8::space& local_gc) const {
        std::int64_t sum = 0;
        for (int r = 0; r < kTreesPerWorker; ++r) {
            const std::int64_t root_val = base_seed_ + w * 31 + r;
            if (eng_ == Engine::kDct8Raw) {
                dct8::guard _(local_gc);
                TreeNode* root = build_raw(kDepth, root_val);
                sum += walk_tree(root);
            } else if (eng_ == Engine::kDct8Make) {
                dct8::guard _(local_gc);
                TreeNode* root = build_make(kDepth, root_val);
                sum += walk_tree(root);
            } else if (eng_ == Engine::kMimalloc) {
                TreeNode* root = build_mi(kDepth, root_val);
                sum += walk_tree(root);
                free_mi(root);
            } else {
                TreeNode* root = build_sys(kDepth, root_val);
                sum += walk_tree(root);
                free_sys(root);
            }
        }
        return sum;
    }

    Engine eng_;
    int workers_;
    std::int64_t base_seed_;
    std::int64_t expected_ = 0;
    std::int64_t last_ = 0;
};

// 3. Generational BinaryTrees (W2: persistent long-lived tree + nursery churn)
class BinaryTreesKernel final : public benchkit::Kernel {
public:
    static constexpr int kLongDepth = 10;
    static constexpr int kChurnDepth = 8;
    static constexpr int kChurnPairs = 12;
    static constexpr std::uint64_t kWorkUnits =
        ((1ULL << (kLongDepth + 1)) - 1ULL) +
        2ULL * kChurnPairs * ((1ULL << (kChurnDepth + 1)) - 1ULL);

    BinaryTreesKernel(Engine eng, std::uint64_t seed)
        : eng_(eng),
          base_seed_(static_cast<std::int64_t>((seed % 8191ULL) + 3ULL)),
          gc_({.arena_bytes = 128ULL << 20, .collect_bytes = 2ULL << 20}) {
        std::int64_t exp = oracle_tree(kLongDepth, base_seed_);
        for (int i = 1; i <= kChurnPairs; ++i) {
            exp += oracle_tree(kChurnDepth, base_seed_ + i) +
                   oracle_tree(kChurnDepth, -(base_seed_ + i));
        }
        expected_ = exp;
    }

    void run_batch(std::size_t batch) override {
        for (std::size_t b = 0; b < batch; ++b) {
            std::int64_t acc = 0;
            if (eng_ == Engine::kDct8Raw || eng_ == Engine::kDct8Make) {
                dct8::var<TreeNode> long_lived(gc_);
                {
                    dct8::guard _(gc_);
                    long_lived = (eng_ == Engine::kDct8Make) ? build_make(kLongDepth, base_seed_)
                                                             : build_raw(kLongDepth, base_seed_);
                    for (int i = 1; i <= kChurnPairs; ++i) {
                        TreeNode* pos = (eng_ == Engine::kDct8Make)
                                            ? build_make(kChurnDepth, base_seed_ + i)
                                            : build_raw(kChurnDepth, base_seed_ + i);
                        TreeNode* neg = (eng_ == Engine::kDct8Make)
                                            ? build_make(kChurnDepth, -(base_seed_ + i))
                                            : build_raw(kChurnDepth, -(base_seed_ + i));
                        acc += walk_tree(pos) + walk_tree(neg);
                    }
                    acc += walk_tree(long_lived);
                }
            } else if (eng_ == Engine::kMimalloc) {
                TreeNode* long_lived = build_mi(kLongDepth, base_seed_);
                for (int i = 1; i <= kChurnPairs; ++i) {
                    TreeNode* pos = build_mi(kChurnDepth, base_seed_ + i);
                    TreeNode* neg = build_mi(kChurnDepth, -(base_seed_ + i));
                    acc += walk_tree(pos) + walk_tree(neg);
                    free_mi(pos);
                    free_mi(neg);
                }
                acc += walk_tree(long_lived);
                free_mi(long_lived);
            } else {
                TreeNode* long_lived = build_sys(kLongDepth, base_seed_);
                for (int i = 1; i <= kChurnPairs; ++i) {
                    TreeNode* pos = build_sys(kChurnDepth, base_seed_ + i);
                    TreeNode* neg = build_sys(kChurnDepth, -(base_seed_ + i));
                    acc += walk_tree(pos) + walk_tree(neg);
                    free_sys(pos);
                    free_sys(neg);
                }
                acc += walk_tree(long_lived);
                free_sys(long_lived);
            }
            last_ = acc;
            benchkit::do_not_optimize(last_);
        }
    }

    benchkit::VerifyResult verify(std::size_t) override {
        if (last_ != expected_) {
            return {.ok = false, .error = "BinaryTrees live/churn checksum mismatch"};
        }
        return {.ok = true, .digest = benchkit::mix64(static_cast<std::uint64_t>(last_))};
    }

private:
    Engine eng_;
    std::int64_t base_seed_;
    dct8::space gc_;
    std::int64_t expected_ = 0;
    std::int64_t last_ = 0;
};

// 4. Hard Real-Time Thread Isolation (W7: 3 GC churn threads + 1 unmanaged RT thread)
class RealtimeIsolationKernel final : public benchkit::Kernel {
public:
    static constexpr int kGcWorkers = 3;
    static constexpr int kDepth = 8;
    static constexpr int kTreesPerWorker = 6;
    static constexpr std::uint64_t kWorkUnits =
        static_cast<std::uint64_t>(kGcWorkers) * kTreesPerWorker * ((1ULL << (kDepth + 1)) - 1ULL);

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
            dct8::space shared_gc({.arena_bytes = 128ULL << 20, .collect_bytes = 1ULL << 20});
            std::atomic<bool> done{false};
            std::atomic<std::int64_t> sum{0};

            std::thread rt_thread([&] {
                std::uint64_t dsp = static_cast<std::uint64_t>(base_seed_);
                while (!done.load(std::memory_order_acquire)) {
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int k = 0; k < 256; ++k) {
                        dsp = dsp * 6364136223846793005ULL + 1442695040888963407ULL;
                    }
                    benchkit::do_not_optimize(dsp);
                    const double us = std::chrono::duration<double, std::micro>(
                                          std::chrono::steady_clock::now() - t0)
                                          .count();
                    ticks_us_.push_back(us);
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
                            dct8::guard _(shared_gc);
                            local += walk_tree(build_raw(kDepth, rv));
                        } else if (eng_ == Engine::kDct8Make) {
                            dct8::guard _(shared_gc);
                            local += walk_tree(build_make(kDepth, rv));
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
        if (last_ != expected_) {
            return {.ok = false, .error = "RealtimeIsolation checksum mismatch"};
        }
        double p99 = 0.0;
        double max_us = 0.0;
        if (!ticks_us_.empty()) {
            std::sort(ticks_us_.begin(), ticks_us_.end());
            p99 = ticks_us_[std::min(ticks_us_.size() - 1, (ticks_us_.size() * 99) / 100)];
            max_us = ticks_us_.back();
        }
        return {
            .ok = true,
            .digest = benchkit::mix64(static_cast<std::uint64_t>(last_)),
            .aux = {{"rt_p99_us", p99}, {"rt_max_us", max_us}},
        };
    }

private:
    Engine eng_;
    std::int64_t base_seed_;
    std::int64_t expected_ = 0;
    std::int64_t last_ = 0;
    std::vector<double> ticks_us_;
};

}  // namespace

int main(int argc, char** argv) {
    benchkit::Registry reg;
    const std::vector<std::string> serial_cols = {
        "dct8/serial",
        "dct8-make/serial",
        "mimalloc/serial",
        "sys-malloc/serial",
    };
    const std::vector<std::string> parallel_cols = {
        "dct8/t4",
        "dct8-make/t4",
        "mimalloc/t4",
        "sys-malloc/t4",
    };

    reg.add_case({
        .id = "lexical_arena/burst_64b@serial",
        .operation = "lexical_arena",
        .axes = {{"profile", "burst_64b"}},
        .work_units = LexicalArenaKernel::kWorkUnits,
        .unit = "ops",
        .columns = serial_cols,
        .prepare = [](std::string_view col, std::uint64_t seed) {
            return std::make_unique<LexicalArenaKernel>(parse_engine(col), seed);
        },
    });

    reg.add_case({
        .id = "ephemeral_ast/depth9@serial",
        .operation = "ephemeral_ast",
        .axes = {{"profile", "depth9"}},
        .work_units = EphemeralAstKernel::work_units_for(1),
        .unit = "ops",
        .columns = serial_cols,
        .prepare = [](std::string_view col, std::uint64_t seed) {
            return std::make_unique<EphemeralAstKernel>(parse_engine(col), 1, seed);
        },
    });

    reg.add_case({
        .id = "ephemeral_ast/depth9@t4",
        .operation = "ephemeral_ast",
        .axes = {{"profile", "depth9"}},
        .work_units = EphemeralAstKernel::work_units_for(4),
        .unit = "ops",
        .columns = parallel_cols,
        .prepare = [](std::string_view col, std::uint64_t seed) {
            return std::make_unique<EphemeralAstKernel>(parse_engine(col), 4, seed);
        },
    });

    reg.add_case({
        .id = "binary_trees/depth10@serial",
        .operation = "binary_trees",
        .axes = {{"profile", "depth10"}},
        .work_units = BinaryTreesKernel::kWorkUnits,
        .unit = "ops",
        .columns = serial_cols,
        .prepare = [](std::string_view col, std::uint64_t seed) {
            return std::make_unique<BinaryTreesKernel>(parse_engine(col), seed);
        },
    });

    reg.add_case({
        .id = "realtime_isolation/mixed_pause@t4",
        .operation = "realtime_isolation",
        .axes = {{"profile", "mixed_pause"}},
        .work_units = RealtimeIsolationKernel::kWorkUnits,
        .unit = "ops",
        .columns = parallel_cols,
        .prepare = [](std::string_view col, std::uint64_t seed) {
            return std::make_unique<RealtimeIsolationKernel>(parse_engine(col), seed);
        },
    });

    return reg.run_cli(argc, argv);
}
