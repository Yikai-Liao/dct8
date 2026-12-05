#include "pulse/pulse_gc.hpp"

#include <atomic>
#include <cassert>
#include <cstdio>
#include <thread>
#include <vector>

// 100% Unmodified Plain C++20 Structs & Private Classes!
struct GraphNode {
    int64_t weight;
    GraphNode* left;
    GraphNode* right;
};

class PrivateOrder {
public:
    PrivateOrder(int64_t id, GraphNode* attached) : id_(id), attached_(attached) {}
    int64_t check() const { return id_ + (attached_ ? attached_->weight : 0); }
private:
    int64_t id_;
    GraphNode* attached_;
};

struct ArrayScalar128 {
    float v[32];
};

// Unmodified Legacy C++ Recursive Function: uses raw `new`, zero GC awareness!
GraphNode* legacy_make_tree(int depth, int64_t seed) {
    if (depth == 0) return new GraphNode{seed, nullptr, nullptr};
    GraphNode* l = legacy_make_tree(depth - 1, seed + 1);
    GraphNode* r = legacy_make_tree(depth - 1, seed + 2);
    return new GraphNode{seed, l, r};
}

int64_t legacy_sum_tree(const GraphNode* n) {
    if (!n) return 0;
    return n->weight + legacy_sum_tree(n->left) + legacy_sum_tree(n->right);
}

struct TrackedResource {
    static inline std::atomic<int64_t> live_count{0};
    int64_t tag;
    GraphNode* child;
    TrackedResource(int64_t t, GraphNode* c) : tag(t), child(c) {
        live_count.fetch_add(1, std::memory_order_relaxed);
    }
    ~TrackedResource() {
        live_count.fetch_sub(1, std::memory_order_relaxed);
    }
};

int main() {
    std::printf("[1/6] Testing compile-time non-intrusive consteval layout projection...\n");
    static_assert(sizeof(GraphNode) == 24);
    static_assert(pulse::detail::type_has_any_ptr<GraphNode>() == true);
    static_assert(pulse::detail::type_has_any_ptr<ArrayScalar128>() == false);
    assert(pulse::detail::kTypePtrMask<GraphNode> == 0b110U);
    struct PureScalar { double x, y, z, w; };
    static_assert(pulse::detail::type_has_any_ptr<PureScalar>() == false);
    assert(pulse::detail::kTypePtrMask<PureScalar> == 0U);
    assert(pulse::detail::kTypePtrMask<ArrayScalar128> == 0U);

    std::printf("[2/6] Testing unmodified `new`, `std::vector<T*>`, cyclic graphs, and bounded RSS...\n");
    {
        pulse::space gc({.arena_bytes = 512ULL << 20, .collect_bytes = 512ULL << 10});
        pulse::var<GraphNode> persistent(gc);

        {
            pulse::guard _(gc);
            persistent = legacy_make_tree(10, 7);
            const int64_t expected_sum = legacy_sum_tree(persistent); (void)expected_sum;

            std::vector<PrivateOrder*> live_orders;
            for (int i = 0; i < 200; ++i) {
                live_orders.push_back(new PrivateOrder(i * 10, new GraphNode{i, nullptr, nullptr}));
            }

            for (int i = 0; i < 250'000; ++i) {
                auto* a = new GraphNode{i, nullptr, nullptr};
                auto* b = new GraphNode{i + 1, a, nullptr};
                a->right = b;
                if ((i & 15) == 0) delete a;
            }

            assert(legacy_sum_tree(persistent) == expected_sum);
            for (int i = 0; i < 200; ++i) {
                assert(live_orders[i]->check() == i * 10 + i);
            }
            auto st = gc.get_stats();
            std::printf("      Collections: %zu (Minor: %zu, Major: %zu) | Committed RSS: %.2f MiB\n",
                        st.collections, st.minor_collections, st.major_collections,
                        st.committed_bytes / (1024.0 * 1024.0));
            assert(st.collections >= 10);
            assert(st.committed_bytes <= (16ULL << 20));
        }
    }

    std::printf("[3/6] Testing MMU PROT_READ Write-Watch (Mature -> Young raw T* mutation)...\n");
    {
        pulse::space gc({.arena_bytes = 256ULL << 20, .collect_bytes = 512ULL << 10});
        pulse::var<GraphNode> mature_root(gc);
        {
            pulse::guard _(gc);
            mature_root = legacy_make_tree(11, 5); // ~4095 nodes -> multiple dense 32 KiB blocks
            // Churn 8 MiB to drive mature_root past survive_age >= 2 AND arm PROT_READ (kWpMatureClean)
            for (int i = 0; i < 200'000; ++i) {
                (void)new GraphNode{i, nullptr, nullptr};
            }
            // Now mutate a deep PROT_READ Mature node using a raw C++ `T*` assignment (0 software barrier!)
            auto* young_leaf = new GraphNode{7777777, new GraphNode{8888888, nullptr, nullptr}, nullptr};
            mature_root->left->right->left = young_leaf;

            // Churn another 12 MiB to trigger multiple Minor GCs!
            for (int i = 0; i < 300'000; ++i) {
                auto* p = new GraphNode{i, nullptr, nullptr};
                asm volatile("" : : "r"(p) : "memory");
            }
            assert(mature_root->left->right->left != nullptr);
            assert(mature_root->left->right->left->weight == 7777777);
            assert(mature_root->left->right->left->left->weight == 8888888);
            auto st = gc.get_stats();
            std::printf("      Verified Mature->Young survival across %zu Minor GCs!\n", st.minor_collections);
            assert(st.minor_collections >= 3);
        }
    }

    std::printf("[4/6] Testing RAII non-trivial destructor (~T()) exactness...\n");
    {
        assert(TrackedResource::live_count.load() == 0);
        {
            pulse::space gc({.arena_bytes = 256ULL << 20, .collect_bytes = 256ULL << 10});
            pulse::var<TrackedResource> kept(gc);
            {
                pulse::guard _(gc);
                kept = pulse::make<TrackedResource>(999, new GraphNode{123, nullptr, nullptr});
                for (int i = 0; i < 20'000; ++i) {
                    (void)pulse::make<TrackedResource>(i, nullptr);
                }
            }
            gc.collect();
            assert(kept->tag == 999 && kept->child->weight == 123);
            assert(TrackedResource::live_count.load() == 1);
        }
        assert(TrackedResource::live_count.load() == 0);
    }

    std::printf("[5/6] Testing 8-thread concurrent allocation + spin-park safepoint + unmanaged isolation...\n");
    {
        pulse::space gc({.arena_bytes = 1ULL << 30, .collect_bytes = 2ULL << 20});
        std::vector<pulse::var<GraphNode>> thread_roots;
        thread_roots.reserve(8);
        for (int t = 0; t < 8; ++t) thread_roots.emplace_back(gc);

        std::atomic<bool> stop_rt{false};
        std::atomic<uint64_t> max_rt_tick_ns{0};

        std::thread rt_probe([&] {
            while (!stop_rt.load(std::memory_order_relaxed)) {
                auto t0 = std::chrono::steady_clock::now();
                auto* raw = new int64_t[16];
                raw[0] = 42;
                delete[] raw;
                auto dt = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - t0).count());
                uint64_t prev = max_rt_tick_ns.load(std::memory_order_relaxed);
                while (dt > prev && !max_rt_tick_ns.compare_exchange_weak(prev, dt)) {}
            }
        });

        std::vector<std::thread> workers;
        std::vector<int64_t> expected_sums(8, 0);
        for (int t = 0; t < 8; ++t) {
            workers.emplace_back([&, t] {
                pulse::guard _(gc);
                thread_roots[t] = legacy_make_tree(9, t + 1);
                expected_sums[t] = legacy_sum_tree(thread_roots[t]);
                for (int iter = 0; iter < 400; ++iter) {
                    GraphNode* tmp = legacy_make_tree(7, iter);
                    if (legacy_sum_tree(tmp) < 0) std::abort();
                    if (iter == 200) {
                        pulse::unmanaged_guard u;
                        auto* ext = new GraphNode{777, nullptr, nullptr};
                        assert(!pulse::detail::in_any_pulse_arena(ext));
                        delete ext;
                    }
                }
            });
        }
        for (auto& w : workers) w.join();
        stop_rt.store(true);
        rt_probe.join();

        for (int t = 0; t < 8; ++t) {
            assert(legacy_sum_tree(thread_roots[t]) == expected_sums[t]);
        }
        auto st = gc.get_stats();
        std::printf("      8-Thread Collections: %zu (Minor: %zu) | Avg GC Pause: %.1f us | RT Max Op: %.2f us\n",
                    st.collections, st.minor_collections,
                    st.collections ? (st.total_pause_ns / 1000.0 / st.collections) : 0.0,
                    max_rt_tick_ns.load() / 1000.0);
    }

    std::printf("[6/6] ALL PulseGC correctness, MMU write-watch & concurrency tests PASSED!\n");
    return 0;
}
