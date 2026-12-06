// SPDX-License-Identifier: MIT
// DCT8 1.0 Layer 3 (`dct8::interpose`) Test Suite:
// Verifies opt-in global ::operator new / ::operator delete interposition inside `dct8::scope`,
// 0.0 ns bypass on unmanaged/RT threads, `unmanaged()` bypass, over-aligned `new`, & signal-free card barrier.
#include "dct8/dct8.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

struct RawNode {
    std::int64_t weight;
    RawNode*     left;
    RawNode*     right;
};

struct alignas(64) AlignedRaw {
    std::uint64_t data[8];
};

static RawNode* legacy_make_tree(int depth, std::int64_t seed) {
    if (depth == 0) return new RawNode{seed, nullptr, nullptr};
    RawNode* l = legacy_make_tree(depth - 1, seed + 1);
    RawNode* r = legacy_make_tree(depth - 1, seed + 2);
    return new RawNode{seed, l, r};
}

static std::int64_t legacy_sum_tree(const RawNode* n) {
    if (!n) return 0;
    return n->weight + legacy_sum_tree(n->left) + legacy_sum_tree(n->right);
}

int main() {
    std::printf("[1/3] Testing Layer 3 opt-in ::operator new interposition & RT bypass...\n");
    {
        // Outside any scope: operator new bypasses directly to system malloc!
        auto* ext0 = new RawNode{1, nullptr, nullptr};
        assert(dct8_in_managed_pool(ext0) == 0);
        delete ext0;

        dct8::heap h({.collect_bytes = 512ULL << 10});
        auto       persistent = h.run([&](dct8::scope& s) {
            RawNode* tree = legacy_make_tree(10, 7);
            assert(dct8_in_managed_pool(tree) == 1);
            const std::int64_t expected = legacy_sum_tree(tree);

            auto* aligned = new AlignedRaw{};
            assert(dct8_in_managed_pool(aligned) == 1);
            assert((reinterpret_cast<std::uintptr_t>(aligned) & 63U) == 0);
            aligned->data[0] = 0xCAFE;

            // Unmanaged escape inside scope routes new/delete back to system malloc!
            s.unmanaged([&] {
                auto* ext = new RawNode{777, nullptr, nullptr};
                assert(dct8_in_managed_pool(ext) == 0);
                delete ext;
            });

            // Churn cyclic raw `new` graphs (delete is safe no-op on managed objects)
            for (int i = 0; i < 150'000; ++i) {
                auto* a  = new RawNode{i, nullptr, nullptr};
                auto* b  = new RawNode{i + 1, a, nullptr};
                a->right = b;
                if ((i & 15) == 0) delete a;
            }
            assert(legacy_sum_tree(tree) == expected);
            assert(aligned->data[0] == 0xCAFE);
            return dct8::gc<RawNode>(tree);
        });

        h.collect();
        assert(persistent && persistent->weight == 7);
    }

    std::printf("[2/3] Testing Layer 3 signal-free generational card-table with raw new & scope::write...\n");
    {
        dct8::heap gen({.collect_bytes = 512ULL << 10, .mode = dct8::collection_mode::generational});
        auto       mature = gen.run([&](dct8::scope&) { return dct8::gc<RawNode>(legacy_make_tree(11, 5)); });
        gen.collect();

        gen.run([&](dct8::scope& sc) {
            auto* young_leaf = new RawNode{7777777, new RawNode{8888888, nullptr, nullptr}, nullptr};
            sc.write(mature->left->right, &RawNode::left, young_leaf);

            for (int i = 0; i < 200'000; ++i) {
                auto* p = new RawNode{i, nullptr, nullptr};
                asm volatile("" : : "r"(p) : "memory");
            }
            assert(mature->left->right->left != nullptr);
            assert(mature->left->right->left->weight == 7777777);
            assert(mature->left->right->left->left->weight == 8888888);
        });
        assert(gen.stats().minor_collections >= 1);
    }

    std::printf("[3/3] Testing 4-thread parallel interpose + unmanaged RT thread bypass...\n");
    {
        dct8::heap        h({.collect_bytes = 2ULL << 20});
        std::atomic<bool> stop_rt{false};
        std::thread       rt_thread([&] {
            while (!stop_rt.load(std::memory_order_acquire)) {
                auto* raw = new std::int64_t[16];
                assert(dct8_in_managed_pool(raw) == 0);
                raw[0] = 42;
                delete[] raw;
            }
        });

        std::vector<std::thread> workers;
        for (int t = 0; t < 4; ++t) {
            workers.emplace_back([&, t] {
                h.run([&](dct8::scope&) {
                    for (int i = 0; i < 200; ++i) {
                        RawNode* n = legacy_make_tree(7, t + i);
                        if (legacy_sum_tree(n) < 0) std::abort();
                    }
                });
            });
        }
        for (auto& w : workers) w.join();
        stop_rt.store(true, std::memory_order_release);
        rt_thread.join();
    }

    std::printf("[3/3] ALL DCT8 1.0 Layer 3 interpose tests PASSED!\n");
    return 0;
}
