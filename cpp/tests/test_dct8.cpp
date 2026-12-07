// SPDX-License-Identifier: MIT
// Comprehensive DCT8 1.0 Layer 0, Layer 1 (C ABI), and Layer 2 (C++20) Test Suite.
// Links `dct8::dct8` ONLY (never `dct8::interpose`).
#include "dct8/dct8.hpp"

#include <atomic>
#include <cassert>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

// Plain C++20 structs & classes for Layer 2 testing
struct GraphNode {
    std::int64_t       weight;
    dct8::gc<GraphNode> left;
    dct8::gc<GraphNode> right;
};
static_assert(sizeof(GraphNode) == 24);

struct RawGraphNode {
    std::int64_t  weight;
    RawGraphNode* left;
    RawGraphNode* right;
};

struct ArrayScalar128 {
    float v[32];
};

struct PureScalar20 {
    std::int64_t f0, f1, f2, f3, f4, f5, f6, f7, f8, f9;
    std::int64_t f10, f11, f12, f13, f14, f15, f16, f17, f18, f19;
};

struct PtrAt19 {
    std::int64_t f0, f1, f2, f3, f4, f5, f6, f7, f8, f9;
    std::int64_t f10, f11, f12, f13, f14, f15, f16, f17, f18;
    int*         ptr19;
};

class PrivateOrder {
public:
    PrivateOrder(std::int64_t id, dct8::gc<GraphNode> attached) : id_(id), attached_(attached) {}
    std::int64_t check() const { return id_ + (attached_ ? attached_->weight : 0); }

private:
    std::int64_t        id_;
    dct8::gc<GraphNode> attached_;
};

struct alignas(64) OverAligned64 {
    std::uint64_t vals[8];
};

struct alignas(128) OverAligned128 {
    std::uint64_t vals[16];
};

struct alignas(512) OverAligned512 {
    std::uint64_t vals[64];
};

struct TrackedResource {
    static inline std::atomic<std::int64_t> live_count{0};
    std::int64_t                            tag;
    dct8::gc<GraphNode>                     child;

    TrackedResource(std::int64_t t, dct8::gc<GraphNode> c) : tag(t), child(c) {
        live_count.fetch_add(1, std::memory_order_relaxed);
    }
    ~TrackedResource() { live_count.fetch_sub(1, std::memory_order_relaxed); }
};

struct ThrowingResource {
    static inline std::atomic<int> dtor_count{0};
    int                            id;
    explicit ThrowingResource(int i, bool should_throw) : id(i) {
        if (should_throw) throw std::runtime_error("intentional ctor failure");
    }
    ~ThrowingResource() { dtor_count.fetch_add(1, std::memory_order_relaxed); }
};

struct CompositePair {
    std::int64_t        key;
    dct8::gc<GraphNode> val;
};

struct TrivialEdge {
    dct8::gc<GraphNode> target;
    double              weight;
};
static_assert(std::is_trivially_copyable_v<TrivialEdge>);
static_assert(std::is_trivially_destructible_v<TrivialEdge>);
static_assert(dct8::detail::type_has_any_ptr<TrivialEdge>() == true);

static dct8::gc<GraphNode> make_tree(dct8::scope& s, int depth, std::int64_t seed) {
    if (depth == 0) return s.make<GraphNode>(seed, nullptr, nullptr);
    auto l = make_tree(s, depth - 1, seed + 1);
    auto r = make_tree(s, depth - 1, seed + 2);
    return s.make<GraphNode>(seed, l, r);
}

static std::int64_t sum_tree(dct8::gc<GraphNode> n) {
    if (!n) return 0;
    return n->weight + sum_tree(n->left) + sum_tree(n->right);
}

// Layer 1 SWAR-like tagged-slots struct for DCT8_SCAN_TAGGED_SLOTS
struct TaggedBox {
    std::uint64_t header;
    std::uint64_t tags;     // 2 bits per slot: 1=int, 2=double, 3=ptr
    std::uint64_t slots[6]; // +16..+63
};
static_assert(sizeof(TaggedBox) == 64);

// Layer 1 contiguous-range array struct for DCT8_SCAN_CONTIGUOUS_RANGE
struct RangeBox {
    std::uint32_t count;
    std::uint32_t pad;
    void*         items[6];
};
static_assert(sizeof(RangeBox) == 56);

struct CallbackBox {
    std::int64_t tag;
    void*        a;
    void*        b;
};

static void callback_box_trace(const void* slot_base, dct8_mark_fn mark, void* mark_ctx) {
    const auto* b = static_cast<const CallbackBox*>(slot_base);
    if (b->a) mark(mark_ctx, b->a);
    if (b->b) mark(mark_ctx, b->b);
}

static std::atomic<int> g_lazy_fin_count{0};
static void lazy_fin_cb(void*) {
    g_lazy_fin_count.fetch_add(1, std::memory_order_relaxed);
}

static void root_walker_cb(void* ctx, dct8_mark_fn mark, void* mark_ctx) {
    void* p = *static_cast<void**>(ctx);
    if (p) mark(mark_ctx, p);
}

int main() {
    // ------------------------------------------------------------------------
    // [1/15] Compile-time ABI layout, arity-32 pointer projection, & heap::run safety
    // ------------------------------------------------------------------------
    std::printf("[1/15] Testing v2 ABI layout, arity-32 pointer projection, edge/parcel traits...\n");
    static_assert(DCT8_ABI_VERSION == 2u);
    static_assert(sizeof(dct8_bump_bin) == 16);
    static_assert(sizeof(dct8_thread_hot) == 320);
    static_assert(sizeof(dct8_parcel) == 16);
    static_assert(sizeof(dct8::edge<GraphNode>) == 8);
    static_assert(sizeof(dct8::parcel<GraphNode>) == 16);
    static_assert(offsetof(dct8_thread_hot, chunk_bitmap) == 0);
    static_assert(offsetof(dct8_thread_hot, host_tls_ctx) == 8);
    static_assert(offsetof(dct8_thread_hot, active_heap) == 16);
    static_assert(offsetof(dct8_thread_hot, has_multi_chunk_spans) == 24);
    static_assert(offsetof(dct8_thread_hot, bins) == 64);
    static_assert(offsetof(dct8_thread_hot, bins) + 3 * sizeof(dct8_bump_bin) + 8 <= 127);
    static_assert(offsetof(dct8_thread_hot, bins) + 15 * sizeof(dct8_bump_bin) == 304);

    struct EdgeGraphNode {
        std::int64_t          weight;
        dct8::edge<GraphNode> slot;
    };
    static_assert(dct8::detail::type_has_any_ptr<GraphNode>() == true);
    static_assert(dct8::detail::type_has_any_ptr<EdgeGraphNode>() == true);
    static_assert(dct8::detail::type_has_any_ptr<RawGraphNode>() == true);
    static_assert(dct8::detail::type_has_any_ptr<ArrayScalar128>() == false);
    static_assert(dct8::detail::type_has_any_ptr<PureScalar20>() == false);
    static_assert(dct8::detail::type_has_any_ptr<PtrAt19>() == true);
    static_assert(dct8::detail::type_has_any_ptr<PrivateOrder>() == true);
    assert(dct8::detail::kTypePtrMask<GraphNode> == 0b110ULL);
    assert(dct8::detail::kTypePtrMask<EdgeGraphNode> == 0b10ULL);
    assert(dct8::detail::kTypePtrMask<ArrayScalar128> == 0ULL);
    assert(dct8::detail::kTypePtrMask<PureScalar20> == 0ULL);
    assert(dct8::detail::kTypePtrMask<PtrAt19> == (1ULL << 19));

    static_assert(dct8::is_heap_independent_v<void>);
    static_assert(dct8::is_heap_independent_v<std::int64_t>);
    static_assert(dct8::is_heap_independent_v<PureScalar20>);
    static_assert(dct8::is_heap_independent_v<dct8::root<GraphNode>>);
    static_assert(dct8::is_heap_independent_v<dct8::parcel<GraphNode>>);
    static_assert(dct8::is_heap_independent_v<std::pair<dct8::root<GraphNode>, std::int64_t>>);
    static_assert(!dct8::is_heap_independent_v<std::pair<dct8::gc<GraphNode>, dct8::gc<GraphNode>>>);
    static_assert(!dct8::is_heap_independent_v<dct8::edge<GraphNode>>);
    static_assert(!dct8::is_heap_independent_v<GraphNode*>);
    static_assert(!dct8::is_heap_independent_v<dct8::vec<int>>);

    // ------------------------------------------------------------------------
    // [2/10] Verify signal-free default (`collection_mode::full`) & ZERO operator new override
    // ------------------------------------------------------------------------
    std::printf("[2/10] Testing signal-free default & non-interposed ::operator new in dct8::dct8...\n");
    {
        struct sigaction before_segv{};
        ::sigaction(SIGSEGV, nullptr, &before_segv);

        dct8::heap h({.collect_bytes = 512ULL << 10});
        auto pinned = h.run([&](dct8::scope& s) {
            auto* raw = new std::int64_t{42};
            assert(dct8_in_managed_pool(raw) == 0);
            delete raw;

            auto root_node = make_tree(s, 9, 7);
            assert(dct8_in_managed_pool(root_node.get()) == 1);
            for (int i = 0; i < 60'000; ++i) {
                auto a   = s.make<GraphNode>(i, nullptr, nullptr);
                auto b   = s.make<GraphNode>(i + 1, a, nullptr);
                a->right = b;
            }
            return root_node; // Auto-pinned to dct8::root<GraphNode>!
        });

        struct sigaction after_segv{};
        ::sigaction(SIGSEGV, nullptr, &after_segv);
        assert(before_segv.sa_sigaction == after_segv.sa_sigaction);
        assert(before_segv.sa_handler == after_segv.sa_handler);

        assert(pinned && pinned->weight == 7);
        auto cloned = pinned.clone();
        assert(cloned.get() == pinned.get());
        h.collect();
        assert(sum_tree(pinned.as_gc()) == sum_tree(cloned.as_gc()));
    }

    // ------------------------------------------------------------------------
    // [3/10] Over-alignment preservation & ctor-throw rollback
    // ------------------------------------------------------------------------
    std::printf("[3/10] Testing over-aligned make<T> (64/128/512 B) & ctor-throw rollback...\n");
    {
        dct8::heap h({.collect_bytes = 256ULL << 10});
        ThrowingResource::dtor_count.store(0);
        h.run([&](dct8::scope& s) {
            for (int i = 0; i < 32; ++i) {
                auto a64  = s.make<OverAligned64>();
                auto a128 = s.make<OverAligned128>();
                auto a512 = s.make<OverAligned512>();
                assert((reinterpret_cast<std::uintptr_t>(a64.get()) & 63U) == 0);
                assert((reinterpret_cast<std::uintptr_t>(a128.get()) & 127U) == 0);
                assert((reinterpret_cast<std::uintptr_t>(a512.get()) & 511U) == 0);
                a64->vals[0]  = static_cast<std::uint64_t>(i);
                a128->vals[0] = static_cast<std::uint64_t>(i);
                a512->vals[0] = static_cast<std::uint64_t>(i);
            }

            auto good = s.make<ThrowingResource>(1, false);
            assert(good->id == 1);
            bool caught = false;
            try {
                (void)s.make<ThrowingResource>(2, true);
            } catch (const std::runtime_error&) {
                caught = true;
            }
            assert(caught);
            (void)good;
        });
        h.collect();
        // Only the 1 successfully constructed object should be finalized (NEVER the throwing slot!).
        assert(ThrowingResource::dtor_count.load() == 1);
    }

    // ------------------------------------------------------------------------
    // [4/10] Layer 0 lexical_scope: 64 B alignment, overflow, & >64-thread recycling/concurrency
    // ------------------------------------------------------------------------
    std::printf("[4/10] Testing Layer 0 lexical_scope (64 B align, overflow, 128-thread recycle, 96 concurrent)...\n");
    {
        {
            dct8::lexical_scope outer;
            auto                arr = outer.alloc_array<double>(1024);
            assert(arr.size() == 1024);
            assert((reinterpret_cast<std::uintptr_t>(arr.data()) & 63U) == 0);
            assert(dct8::lexical_arena::in_cage(arr.data()));
            arr[0] = 3.14159;

            auto* big_outer = static_cast<std::uint64_t*>(outer.alloc(6ULL << 20)); // > 4 MiB overflow
            assert(big_outer != nullptr);
            assert(!dct8::lexical_arena::in_cage(big_outer));
            big_outer[0] = 0x1122334455667788ULL;

            {
                dct8::lexical_scope inner;
                auto*               big_inner = static_cast<std::uint64_t*>(inner.alloc(5ULL << 20));
                assert(big_inner != nullptr);
                big_inner[0] = 0x99AABBCCDDEEFF00ULL;
            }
            assert(arr[0] == 3.14159);
            assert(big_outer[0] == 0x1122334455667788ULL);
        }

        // Sequential 128 threads (> 64): verifies thread-exit slice recycling (zero slice leak!)
        for (int t = 0; t < 128; ++t) {
            std::thread th([&] {
                dct8::lexical_scope ls;
                void*               p = ls.alloc(128);
                assert(p != nullptr);
                assert((reinterpret_cast<std::uintptr_t>(p) & 63U) == 0);
                assert(dct8::lexical_arena::in_cage(p));
            });
            th.join();
        }

        // 96 concurrent threads (> 64 Xeon cliff test): ALL fit in 4 GiB / 4 MiB = 1,024 slices!
        std::atomic<int>         arrived{0};
        std::atomic<bool>        release{false};
        std::atomic<int>         in_cage_cnt{0};
        std::vector<std::thread> swarm;
        swarm.reserve(96);
        for (int t = 0; t < 96; ++t) {
            swarm.emplace_back([&] {
                dct8::lexical_scope ls;
                void*               p = ls.alloc(256);
                if (p && dct8::lexical_arena::in_cage(p)) in_cage_cnt.fetch_add(1, std::memory_order_relaxed);
                arrived.fetch_add(1, std::memory_order_release);
                while (!release.load(std::memory_order_acquire)) std::this_thread::yield();
            });
        }
        while (arrived.load(std::memory_order_acquire) < 96) std::this_thread::yield();
        release.store(true, std::memory_order_release);
        for (auto& th : swarm) th.join();
        assert(in_cage_cnt.load() == 96);
    }

    // ------------------------------------------------------------------------
    // [5/10] Layer 1 C-ABI: validation, deterministic bins, scan kinds, lazy fin, card barrier, <160 KiB header guard
    // ------------------------------------------------------------------------
    std::printf("[5/10] Testing Layer 1 C-ABI (validation, TAGGED_SLOTS, CONTIGUOUS_RANGE, LAZY_FIN, CARD_TABLE, <160 KiB)...\n");
    {
        dct8_heap_config cfg{};
        cfg.collect_bytes = 256ULL << 10;
        cfg.barrier_mode  = DCT8_BARRIER_CARD_TABLE;
        dct8_heap_t* h1   = dct8_heap_create(&cfg);
        dct8_heap_t* h2   = dct8_heap_create(&cfg);
        assert(h1 && h2);

        // Reject invalid configs
        dct8_type_meta bad{};
        bad.byte_size    = 64;
        bad.reclaim_mode = DCT8_RECLAIM_MANUAL;
        bad.finalize_fn  = &lazy_fin_cb;
        assert(dct8_register_type(h1, &bad).type_id == DCT8_INVALID_TYPE);

        bad              = {};
        bad.byte_size    = 64;
        bad.reclaim_mode = DCT8_RECLAIM_TRACED_LAZY_FIN;
        bad.finalize_fn  = nullptr;
        assert(dct8_register_type(h1, &bad).type_id == DCT8_INVALID_TYPE);

        bad              = {};
        bad.byte_size    = 64;
        bad.reclaim_mode = DCT8_RECLAIM_TRACED;
        bad.scan_kind    = DCT8_SCAN_CALLBACK;
        bad.trace_fn     = nullptr;
        assert(dct8_register_type(h1, &bad).type_id == DCT8_INVALID_TYPE);

        // Register identical sequence on h1 and h2 -> deterministic type_id & hot_bin!
        dct8_type_meta m_tagged{};
        m_tagged.byte_size                  = sizeof(TaggedBox);
        m_tagged.align                      = 8;
        m_tagged.reclaim_mode               = DCT8_RECLAIM_TRACED;
        m_tagged.scan_kind                  = DCT8_SCAN_TAGGED_SLOTS;
        m_tagged.flags                      = DCT8_TYPE_HOT_BIN;
        m_tagged.scan.tagged.tag_offset     = offsetof(TaggedBox, tags);
        m_tagged.scan.tagged.slots_offset   = offsetof(TaggedBox, slots);
        m_tagged.scan.tagged.bits_per_slot  = 2;
        m_tagged.scan.tagged.ptr_tag        = 3;
        m_tagged.scan.tagged.max_slots      = 6;

        dct8_type_meta m_range{};
        m_range.byte_size                   = sizeof(RangeBox);
        m_range.reclaim_mode                = DCT8_RECLAIM_TRACED;
        m_range.scan_kind                   = DCT8_SCAN_CONTIGUOUS_RANGE;
        m_range.flags                       = DCT8_TYPE_HOT_BIN;
        m_range.scan.range.start_offset     = offsetof(RangeBox, items);
        m_range.scan.range.count_offset     = offsetof(RangeBox, count);
        m_range.scan.range.count_bytes      = 4;

        dct8_type_meta m_cb{};
        m_cb.byte_size                      = sizeof(CallbackBox);
        m_cb.reclaim_mode                   = DCT8_RECLAIM_TRACED;
        m_cb.scan_kind                      = DCT8_SCAN_CALLBACK;
        m_cb.trace_fn                       = &callback_box_trace;

        dct8_type_meta m_lazy{};
        m_lazy.byte_size                    = 32;
        m_lazy.reclaim_mode                 = DCT8_RECLAIM_TRACED_LAZY_FIN;
        m_lazy.scan_kind                    = DCT8_SCAN_POINTER_FREE;
        m_lazy.finalize_fn                  = &lazy_fin_cb;

        auto t1a = dct8_register_type(h1, &m_tagged);
        auto t2a = dct8_register_type(h2, &m_tagged);
        assert(t1a.type_id == 1 && t2a.type_id == 1);
        assert(t1a.hot_bin == 0 && t2a.hot_bin == 0);

        auto t1b = dct8_register_type(h1, &m_range);
        auto t2b = dct8_register_type(h2, &m_range);
        assert(t1b.type_id == 2 && t2b.type_id == 2);
        assert(t1b.hot_bin == 1 && t2b.hot_bin == 1);

        auto t1c = dct8_register_type(h1, &m_cb);
        auto t1d = dct8_register_type(h1, &m_lazy);
        assert(t1c.type_id == 3 && t1d.type_id == 4);

        // Test TAGGED_SLOTS, CONTIGUOUS_RANGE, CALLBACK, custom root walker, and <160 KiB header guard
        dct8_thread_hot* tls = dct8_tls_hot();
        std::uint64_t    tok = dct8_thread_attach(h1, 0);

        auto* child_cb = static_cast<CallbackBox*>(dct8_alloc_slow(tls, t1c.type_id));
        child_cb->tag  = 0x7777;
        child_cb->a    = nullptr;
        child_cb->b    = nullptr;

        auto* rbox     = static_cast<RangeBox*>(dct8_alloc_slow(tls, t1b.type_id));
        rbox->count    = 1;
        rbox->items[0] = child_cb;
        rbox->items[1] = reinterpret_cast<void*>(0xDEADBEEF); // beyond count, must NOT be traced!

        auto* tbox     = static_cast<TaggedBox*>(dct8_alloc_slow(tls, t1a.type_id));
        tbox->header   = 12345;
        tbox->tags     = (1ULL << 0) | (3ULL << 2); // slot 0 = INT64, slot 1 = PTR
        tbox->slots[0] = 0x123456789ULL;
        tbox->slots[1] = reinterpret_cast<std::uintptr_t>(rbox);

        // Test <160 KiB chunk header rejection: put chunk +0, +8192, +32768 on stack & call APIs!
        const std::uintptr_t chunk_base = reinterpret_cast<std::uintptr_t>(tbox) & ~(DCT8_CHUNK_SIZE - 1ULL);
        void* volatile hdr_p0           = reinterpret_cast<void*>(chunk_base + 0);
        void* volatile hdr_p1           = reinterpret_cast<void*>(chunk_base + 8192);
        void* volatile hdr_p2           = reinterpret_cast<void*>(chunk_base + 32768);
        dct8_manual_free(hdr_p0);
        dct8_manual_free(hdr_p1);
        dct8_manual_free(hdr_p2);
        dct8_mark_block_finalizable(hdr_p0);
        dct8_mark_block_finalizable(hdr_p2);
        (void)hdr_p0;
        (void)hdr_p1;
        (void)hdr_p2;

        // Custom root walker keeps `tbox` alive even after we clear local pointers!
        void*         walker_root = tbox;
        std::uint32_t wid         = dct8_add_root_walker(h1, &root_walker_cb, &walker_root);

        // Test TRACED_LAZY_FIN: 100 objects WITHOUT latch -> 0 finalizers!
        g_lazy_fin_count.store(0);
        for (int i = 0; i < 100; ++i) {
            (void)dct8_alloc_slow(tls, t1d.type_id);
        }
        dct8_thread_detach(tok);
        dct8_heap_collect(h1);
        assert(g_lazy_fin_count.load() == 0);
        assert(static_cast<TaggedBox*>(walker_root)->header == 12345);
        assert(static_cast<CallbackBox*>(static_cast<RangeBox*>(
                                             reinterpret_cast<void*>(static_cast<TaggedBox*>(walker_root)->slots[1]))
                                             ->items[0])
                   ->tag
               == 0x7777);

        // Now allocate 10 TRACED_LAZY_FIN objects AND latch the block -> all 10 finalized!
        tok = dct8_thread_attach(h1, 0);
        void* latched_obj = nullptr;
        for (int i = 0; i < 10; ++i) {
            latched_obj = dct8_alloc_slow(tls, t1d.type_id);
        }
        dct8_mark_block_finalizable(latched_obj);
        latched_obj = nullptr;
        dct8_thread_detach(tok);
        dct8_heap_collect(h1);
        assert(g_lazy_fin_count.load() == 10);

        // Test CARD_TABLE generational write barrier: write young child into mature parent!
        tok = dct8_thread_attach(h1, 0);
        auto* young_cb = static_cast<CallbackBox*>(dct8_alloc_slow(tls, t1c.type_id));
        young_cb->tag  = 0x9999;
        young_cb->a    = nullptr;
        young_cb->b    = nullptr;
        auto* mature_r = static_cast<RangeBox*>(
            reinterpret_cast<void*>(static_cast<TaggedBox*>(walker_root)->slots[1]));
        mature_r->items[0] = young_cb;
        dct8_write_barrier(tls, mature_r);
        young_cb = nullptr;
        // Churn to force collections
        for (int i = 0; i < 15'000; ++i) {
            auto* tmp  = static_cast<TaggedBox*>(dct8_alloc_slow(tls, t1a.type_id));
            tmp->tags  = 0;
            tmp->header = static_cast<std::uint64_t>(i);
        }
        assert(static_cast<CallbackBox*>(mature_r->items[0])->tag == 0x9999);
        dct8_thread_detach(tok);

        dct8_remove_root_walker(h1, wid);
        dct8_heap_destroy(h1);
        dct8_heap_destroy(h2);
    }

    // ------------------------------------------------------------------------
    // [6/10] Lock-Free MANUAL + Thread-Exit Orphan Reclamation + dct8_heap_stats_read(NULL)
    // ------------------------------------------------------------------------
    std::printf("[6/10] Testing lock-free MANUAL reclamation across thread exit & heap destroy...\n");
    {
        dct8_heap_stats pre_orph{};
        dct8_heap_stats_read(nullptr, &pre_orph);

        std::vector<void*> leaked_to_main;
        std::uint32_t      stride_used = 0;

        std::thread producer([&] {
            dct8_heap_t*   th_heap = dct8_heap_create(nullptr);
            dct8_type_meta mm{};
            mm.byte_size    = 80;
            mm.align        = 8;
            mm.reclaim_mode = DCT8_RECLAIM_MANUAL;
            mm.scan_kind    = DCT8_SCAN_POINTER_FREE;
            mm.flags        = DCT8_TYPE_HOT_BIN;
            auto h          = dct8_register_type(th_heap, &mm);
            assert(h.type_id == 1 && h.hot_bin == 0 && h.stride_bytes == 80);
            stride_used = h.stride_bytes;

            dct8_thread_hot* tls = dct8_tls_hot();
            std::uint64_t    tok = dct8_thread_attach(th_heap, 0);
            leaked_to_main.reserve(600);
            for (int i = 0; i < 600; ++i) {
                // Exercise inline 4-insn hot-bin bump + dct8_alloc_slow!
                dct8_bump_bin* bin  = &tls->bins[h.hot_bin];
                std::uintptr_t p    = bin->cursor;
                std::uintptr_t next = p + h.stride_bytes;
                void*          obj  = nullptr;
                if (next <= bin->limit) {
                    bin->cursor = next;
                    obj         = reinterpret_cast<void*>(p);
                } else {
                    obj = dct8_alloc_slow(tls, h.type_id);
                }
                assert(obj != nullptr);
                assert(dct8_in_managed_pool_hot(tls, obj) == 1);
                std::memset(obj, i & 0xFF, 80);
                leaked_to_main.push_back(obj);
            }
            dct8_heap_stats live_st{};
            dct8_heap_stats_read(th_heap, &live_st);
            assert(live_st.manual_live_bytes == 600ULL * stride_used);

            dct8_thread_detach(tok);
            // Destroy heap WHILE all 600 MANUAL objects are still alive & held by main thread!
            dct8_heap_destroy(th_heap);
        });
        producer.join();

        dct8_heap_stats mid_orph{};
        dct8_heap_stats_read(nullptr, &mid_orph);
        assert(mid_orph.manual_live_bytes >= pre_orph.manual_live_bytes + 600ULL * stride_used);

        // Free all 600 orphaned MANUAL objects concurrently from 4 threads (zero owner_heap deref!)
        std::vector<std::thread> freers;
        for (int t = 0; t < 4; ++t) {
            freers.emplace_back([&, t] {
                for (std::size_t i = static_cast<std::size_t>(t); i < leaked_to_main.size(); i += 4U) {
                    dct8_manual_free(leaked_to_main[i]);
                }
            });
        }
        for (auto& f : freers) f.join();

        dct8_heap_stats post_orph{};
        dct8_heap_stats_read(nullptr, &post_orph);
        assert(post_orph.manual_live_bytes == pre_orph.manual_live_bytes);
    }

    // ------------------------------------------------------------------------
    // [7/10] `vec<T>` across Tier 1, Tier 2, Tier 3, & >4 MiB kLargeSpan
    // ------------------------------------------------------------------------
    std::printf("[7/10] Testing vec<T> (Tier 1/2/3 + >4 MiB kLargeSpan, 16 B SIMD align, GC tracing)...\n");
    {
        dct8::heap h({.collect_bytes = 2ULL << 20});
        h.run([&](dct8::scope& s) {
            // Tier 1 -> Tier 2 -> Tier 3 growth (double, pointer-free)
            auto vd = dct8::vec<double>::with_capacity(s, 4);
            assert((reinterpret_cast<std::uintptr_t>(vd.data()) & 15U) == 0);
            for (int i = 0; i < 4000; ++i) vd.push_back(s, static_cast<double>(i) * 1.5);
            assert(vd.size() == 4000);
            assert((reinterpret_cast<std::uintptr_t>(vd.data()) & 15U) == 0);
            auto vd_copy = vd.clone(s);
            assert(vd_copy.size() == 4000 && vd_copy[3999] == 3999 * 1.5);

            // >4 MiB kLargeSpan (600,000 doubles = 4.8 MiB!)
            auto vbig = dct8::vec<double>::filled(s, 600'000, 42.25);
            assert(vbig.size() == 600'000);
            assert(vbig[0] == 42.25 && vbig[599'999] == 42.25);
            assert(dct8_in_managed_pool(vbig.data()) == 1);
            assert(dct8_in_managed_pool(&vbig[550'000]) == 1); // Multi-chunk interior pointer!

            // vec<gc<GraphNode>> (CONTIGUOUS_RANGE) across Tier 1 -> Tier 2 -> Tier 3
            auto vg = dct8::vec<dct8::gc<GraphNode>>::with_capacity(s, 8);
            for (int i = 0; i < 1500; ++i) {
                vg.push_back(s, s.make<GraphNode>(i * 3, nullptr, nullptr));
            }
            // Composite pointer-bearing vec<CompositePair> (CALLBACK)
            auto vc = dct8::vec<CompositePair>::with_capacity(s, 4);
            for (int i = 0; i < 200; ++i) {
                vc.push_back(s, CompositePair{i, s.make<GraphNode>(i + 1000, nullptr, nullptr)});
            }
            // Move-only nested vec<vec<int>>
            auto vn = dct8::vec<dct8::vec<int>>::with_capacity(s, 4);
            for (int i = 0; i < 8; ++i) {
                auto inner = dct8::vec<int>::filled(s, 10, i);
                vn.emplace_back(s, std::move(inner));
            }

            // Mine #5a regression: trivially-copyable pointer-bearing struct Edge { gc<GraphNode> target; double weight; }
            auto vedges = dct8::vec<TrivialEdge>::with_capacity(s, 8);
            for (int i = 0; i < 300; ++i) {
                vedges.push_back(s, TrivialEdge{s.make<GraphNode>(i + 5000, nullptr, nullptr), static_cast<double>(i) * 0.5});
            }
            // Mine #1 regression: >8 MiB vec<gc<GraphNode>> with ONLY an interior pointer past B + 4 MiB
            // (specifically inside the first 160 KiB of continuation chunk B + 4 MiB AND B + 8 MiB!) across GC!
            {
                constexpr std::size_t kBigCount = 1'200'000; // 9.6 MiB > 8 MiB (spans 3 x 4 MiB chunks!)
                auto                  vhuge     = dct8::vec<dct8::gc<GraphNode>>::with_size(s, kBigCount);
                const std::uintptr_t  base_addr = reinterpret_cast<std::uintptr_t>(vhuge.data());
                const std::uintptr_t  chunk0    = base_addr & ~(DCT8_CHUNK_SIZE - 1ULL);
                // Pick an element inside the first 160 KiB of continuation chunk 1 (B + 4 MiB + 8 KiB)
                // and continuation chunk 2 (B + 8 MiB + 8 KiB)!
                const std::size_t idx_c1 = ((chunk0 + DCT8_CHUNK_SIZE + 8192ULL) - base_addr) / sizeof(dct8::gc<GraphNode>);
                const std::size_t idx_c2 = ((chunk0 + 2ULL * DCT8_CHUNK_SIZE + 8192ULL) - base_addr) / sizeof(dct8::gc<GraphNode>);
                assert(idx_c1 < kBigCount && idx_c2 < kBigCount);
                vhuge[idx_c1] = s.make<GraphNode>(444444, nullptr, nullptr);
                vhuge[idx_c2] = s.make<GraphNode>(888888, nullptr, nullptr);

                // Drop the vec head handle; keep ONLY an interior pointer inside chunk1's first 160 KiB on stack!
                dct8::gc<GraphNode>* volatile interior_c1 = &vhuge[idx_c1];
                dct8::gc<GraphNode>* volatile interior_c2 = &vhuge[idx_c2];
                assert(dct8_in_managed_pool(interior_c1) == 1);
                assert(dct8_in_managed_pool(interior_c2) == 1);
                vhuge = dct8::vec<dct8::gc<GraphNode>>{}; // clear head pointer!

                // Churn and trigger GC while ONLY interior pointers in continuation chunks root the 9.6 MiB vec!
                for (int i = 0; i < 40'000; ++i) (void)s.make<GraphNode>(i, nullptr, nullptr);
                s.collect();

                assert((*interior_c1)->weight == 444444);
                assert((*interior_c2)->weight == 888888);
            }

            s.collect();
            for (int i = 0; i < 1500; ++i) assert(vg[static_cast<std::size_t>(i)]->weight == i * 3);
            for (int i = 0; i < 200; ++i) assert(vc[static_cast<std::size_t>(i)].val->weight == i + 1000);
            for (int i = 0; i < 300; ++i) assert(vedges[static_cast<std::size_t>(i)].target->weight == i + 5000);
            assert(vn.size() == 8 && vn[7][9] == 7);
        });
        h.collect();
    }

    // ------------------------------------------------------------------------
    // [8/10] RAII `~T()`, `allocator<T>(scope&)` heap-binding & abort trap, nested heaps
    // ------------------------------------------------------------------------
    std::printf("[8/10] Testing RAII ~T(), heap-bound allocator<T>, & wrong-heap trap...\n");
    {
        assert(TrackedResource::live_count.load() == 0);
        {
            dct8::heap h({.collect_bytes = 256ULL << 10});
            auto kept = h.run([&](dct8::scope& s) {
                auto k = s.make<TrackedResource>(999, s.make<GraphNode>(123, nullptr, nullptr));
                for (int i = 0; i < 15'000; ++i) {
                    (void)s.make<TrackedResource>(i, nullptr);
                }
                std::vector<std::int64_t, dct8::allocator<std::int64_t>> sv{dct8::allocator<std::int64_t>(s)};
                for (std::int64_t i = 0; i < 2000; ++i) sv.push_back(i * 7);
                assert(sv[1999] == 1999 * 7);

                dct8::heap h2;
                h2.run([&](dct8::scope& s2) {
                    dct8::allocator<int> a1(s);
                    dct8::allocator<int> a2(s2);
                    assert(!(a1 == a2));
                    assert(a2 == dct8::allocator<double>(s2));
                    auto n2 = s2.make<GraphNode>(55, nullptr, nullptr);
                    assert(n2->weight == 55);
                });
                return k;
            });
            h.collect();
            assert(kept->tag == 999 && kept->child->weight == 123);
            assert(TrackedResource::live_count.load() == 1);
        }
        assert(TrackedResource::live_count.load() == 0);

        // Fork-isolated death test: allocator<T> used on wrong/unattached heap calls std::abort()!
        std::fflush(stdout);
        pid_t pid = ::fork();
        assert(pid >= 0);
        if (pid == 0) {
            dct8::heap h1;
            dct8::heap h2;
            h1.run([&](dct8::scope& s1) {
                dct8::allocator<int> a1(s1);
                h2.run([&](dct8::scope&) {
                    (void)a1.allocate(4); // Must std::abort()!
                });
            });
            ::_exit(0);
        }
        int status = 0;
        ::waitpid(pid, &status, 0);
        assert(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT);
    }

    // ------------------------------------------------------------------------
    // [9/15] 8-Thread Per-Thread Single-Owner Heaps & POSIX `fork()` Safety
    // ------------------------------------------------------------------------
    std::printf("[9/15] Testing 8-thread per-thread heaps & POSIX fork() safety...\n");
    {
        std::atomic<int>         workers_ok{0};
        std::vector<std::thread> workers;
        for (int t = 0; t < 8; ++t) {
            workers.emplace_back([&, t] {
                dct8::heap            h({.collect_bytes = 512ULL << 10});
                dct8::root<GraphNode> tr;
                std::int64_t          exp = 0;
                h.run([&](dct8::scope& s) {
                    auto tree = make_tree(s, 9, t + 1);
                    tr        = s.pin(tree);
                    exp       = sum_tree(tree);
                    for (int iter = 0; iter < 300; ++iter) {
                        auto tmp = make_tree(s, 7, iter);
                        if (sum_tree(tmp) < 0) std::abort();
                    }
                });
                assert(sum_tree(tr.as_gc()) == exp);
                tr.reset();
                workers_ok.fetch_add(1, std::memory_order_relaxed);
            });
        }
        for (auto& w : workers) w.join();
        assert(workers_ok.load() == 8);

        dct8::heap h({.collect_bytes = 512ULL << 10});
        auto       parent_root = h.run([&](dct8::scope& s) { return make_tree(s, 7, 11); });

        // POSIX fork() safety: parent has live traced roots & active MANUAL blocks!
        dct8_heap_t*   fh = dct8_heap_create(nullptr);
        dct8_type_meta fm{};
        fm.byte_size    = 64;
        fm.reclaim_mode = DCT8_RECLAIM_MANUAL;
        fm.scan_kind    = DCT8_SCAN_POINTER_FREE;
        fm.flags        = DCT8_TYPE_HOT_BIN;
        auto fhandle    = dct8_register_type(fh, &fm);

        dct8_thread_hot* tls = dct8_tls_hot();
        std::uint64_t    tok = dct8_thread_attach(fh, 0);
        void*            mp0 = dct8_alloc_slow(tls, fhandle.type_id);
        assert(mp0 != nullptr);
        std::memset(mp0, 0x5A, 64);

        std::fflush(stdout);
        pid_t fpid = ::fork();
        assert(fpid >= 0);
        if (fpid == 0) {
            // Child frees parent's MANUAL object & allocates + collects in traced heap!
            dct8_manual_free(mp0);
            h.collect();
            auto r = h.run([&](dct8::scope& s) { return make_tree(s, 6, 3); });
            if (sum_tree(r.as_gc()) <= 0 || sum_tree(parent_root.as_gc()) <= 0) ::_exit(2);
            ::_exit(0);
        }
        int fstatus = 0;
        ::waitpid(fpid, &fstatus, 0);
        assert(WIFEXITED(fstatus) && WEXITSTATUS(fstatus) == 0);

        dct8_manual_free(mp0);
        dct8_thread_detach(tok);
        dct8_heap_destroy(fh);
    }

    // ------------------------------------------------------------------------
    // [10/10] Signal-free `collection_mode::generational` + `scope::write(...)` (0 SIGSEGV/SIGBUS handlers)
    // ------------------------------------------------------------------------
    std::printf("[10/10] Testing signal-free generational card-table & scope::write (zero signal handlers)...\n");
    {
        struct sigaction segv_before{};
        struct sigaction bus_before{};
        assert(::sigaction(SIGSEGV, nullptr, &segv_before) == 0);
        assert(::sigaction(SIGBUS, nullptr, &bus_before) == 0);

        dct8::heap gen({.collect_bytes = 512ULL << 10, .mode = dct8::collection_mode::generational});
        auto       mature_root = gen.run([&](dct8::scope& s) { return make_tree(s, 11, 5); });
        gen.collect(); // Promotes mature_root blocks to mature with clean cards!

        gen.run([&](dct8::scope& s) {
            auto young_leaf = s.make<GraphNode>(7777777, s.make<GraphNode>(8888888, nullptr, nullptr), nullptr);
            // 3-instruction software card-table write barrier (zero mprotect, zero SIGSEGV!)
            s.write(mature_root->left->right, &GraphNode::left, young_leaf);

            for (int i = 0; i < 200'000; ++i) {
                auto p = s.make<GraphNode>(i, nullptr, nullptr);
                asm volatile("" : : "r"(p.get()) : "memory");
            }
            assert(mature_root->left->right->left);
            assert(mature_root->left->right->left->weight == 7777777);
            assert(mature_root->left->right->left->left->weight == 8888888);

            // Also verify slot-ref overload with root<T> directly
            auto young2 = s.make<GraphNode>(9999999, nullptr, nullptr);
            s.write(mature_root, mature_root->right, young2);
            for (int i = 0; i < 100'000; ++i) {
                auto p = s.make<GraphNode>(i, nullptr, nullptr);
                asm volatile("" : : "r"(p.get()) : "memory");
            }
            assert(mature_root->right && mature_root->right->weight == 9999999);
        });
        auto st = gen.stats();
        std::printf("       Signal-free generational GC verified across %llu collections (%llu minor)!\n",
                    static_cast<unsigned long long>(st.collections),
                    static_cast<unsigned long long>(st.minor_collections));
        assert(st.minor_collections >= 1);

        // Verify DCT8 never installed or altered SIGSEGV / SIGBUS handlers!
        struct sigaction segv_after{};
        struct sigaction bus_after{};
        assert(::sigaction(SIGSEGV, nullptr, &segv_after) == 0);
        assert(::sigaction(SIGBUS, nullptr, &bus_after) == 0);
        assert(segv_after.sa_flags == segv_before.sa_flags);
        assert(bus_after.sa_flags == bus_before.sa_flags);
        if ((segv_before.sa_flags & SA_SIGINFO) != 0) {
            assert(segv_after.sa_sigaction == segv_before.sa_sigaction);
        } else {
            assert(segv_after.sa_handler == segv_before.sa_handler);
        }
        if ((bus_before.sa_flags & SA_SIGINFO) != 0) {
            assert(bus_after.sa_sigaction == bus_before.sa_sigaction);
        } else {
            assert(bus_after.sa_handler == bus_before.sa_handler);
        }
    }

    // ------------------------------------------------------------------------
    // [11/12] >4 MiB kLargeSpan card-table Minor GC remembered set
    // ------------------------------------------------------------------------
    std::printf("[11/12] Testing >4 MiB kLargeSpan card-table barrier & Minor GC...\n");
    {
        struct LargePtrArray {
            std::uint64_t count;
            std::uint64_t pad;
            void*         items[1]; // flexible tail
        };
        struct LeafBox {
            std::uint64_t magic;
            std::uint64_t tag;
        };

        dct8_heap_config cfg{};
        cfg.collect_bytes = 512ULL << 10;
        cfg.barrier_mode  = DCT8_BARRIER_CARD_TABLE;
        dct8_heap_t* h    = dct8_heap_create(&cfg);
        assert(h != nullptr);

        dct8_type_meta arr_meta{};
        arr_meta.byte_size               = 0; // variable-size
        arr_meta.align                   = 16;
        arr_meta.reclaim_mode            = DCT8_RECLAIM_TRACED;
        arr_meta.scan_kind               = DCT8_SCAN_CONTIGUOUS_RANGE;
        arr_meta.scan.range.start_offset = 16;
        arr_meta.scan.range.count_offset = 0;
        arr_meta.scan.range.count_bytes  = 8;
        dct8_type_handle arr_h           = dct8_register_type(h, &arr_meta);
        assert(arr_h.type_id != DCT8_INVALID_TYPE);

        dct8_type_meta leaf_meta{};
        leaf_meta.byte_size    = sizeof(LeafBox);
        leaf_meta.align        = 8;
        leaf_meta.reclaim_mode = DCT8_RECLAIM_TRACED;
        leaf_meta.scan_kind    = DCT8_SCAN_POINTER_FREE;
        leaf_meta.flags        = DCT8_TYPE_HOT_BIN;
        dct8_type_handle leaf_h = dct8_register_type(h, &leaf_meta);
        assert(leaf_h.type_id != DCT8_INVALID_TYPE);

        dct8_thread_hot* tls = dct8_tls_hot();
        std::uint64_t    tok = dct8_thread_attach(h, 0);

        // Allocate a >5 MiB multi-chunk kLargeSpan (> 4 MiB chunk boundary!)
        constexpr std::size_t kSlots      = (5ULL << 20) / sizeof(void*);
        constexpr std::size_t kAllocBytes = 16U + kSlots * sizeof(void*);
        auto*                 arr         = static_cast<LargePtrArray*>(dct8_alloc_bytes(tls, arr_h.type_id, kAllocBytes, 16));
        assert(arr != nullptr);
        arr->count = kSlots;
        arr->pad   = 0;
        std::memset(arr->items, 0, kSlots * sizeof(void*));

        std::uintptr_t* root_slot = dct8_root_alloc(h, reinterpret_cast<std::uintptr_t>(arr));
        assert(root_slot != nullptr);

        // Major GC promotes kLargeSpan to kWpMatureClean and clears its head card.
        dct8_heap_collect(h);

        // Store a newly allocated young LeafBox past +4.5 MiB (in continuation chunk 1!),
        // and emit ONLY the 3-instruction object-head card mark on `arr`!
        constexpr std::size_t kDeepIdx = (4608ULL << 10) / sizeof(void*);
        static_assert(kDeepIdx < kSlots);
        {
            auto* young = static_cast<LeafBox*>(dct8_alloc_slow(tls, leaf_h.type_id));
            assert(young != nullptr);
            young->magic        = 0xC0FFEE1234567890ULL;
            young->tag          = 0xDEADBEEF42ULL;
            arr->items[kDeepIdx] = young;
            dct8_write_barrier_unchecked(arr);
        }

        // Churn > 2 MiB of garbage to trigger Minor GC(s) without keeping `young` on the C++ stack!
        for (int i = 0; i < 160'000; ++i) {
            auto* junk = static_cast<LeafBox*>(dct8_alloc_slow(tls, leaf_h.type_id));
            assert(junk != nullptr);
            junk->magic = static_cast<std::uint64_t>(i);
            junk->tag   = static_cast<std::uint64_t>(i ^ 0x55AA);
        }

        dct8_heap_stats st{};
        dct8_heap_stats_read(h, &st);
        assert(st.minor_collections >= 1);

        auto* survived = static_cast<LeafBox*>(arr->items[kDeepIdx]);
        assert(survived != nullptr);
        assert(survived->magic == 0xC0FFEE1234567890ULL);
        assert(survived->tag == 0xDEADBEEF42ULL);

        dct8_root_free(h, root_slot);
        dct8_thread_detach(tok);
        dct8_heap_destroy(h);
    }

    // ------------------------------------------------------------------------
    // [12/12] Multi-heap per-thread L2-aware Eden scaling
    // ------------------------------------------------------------------------
    std::printf("[12/12] Testing multi-heap concurrent L2-aware Eden scaling...\n");
    {
        constexpr int            kHeaps = 8;
        std::vector<std::thread> threads;
        std::atomic<int>         ready{0};
        std::atomic<int>         ok{0};
        threads.reserve(kHeaps);
        for (int t = 0; t < kHeaps; ++t) {
            threads.emplace_back([&, t] {
                dct8::heap h{}; // automatic L2-scaled eden_bytes (cfg.eden_bytes == 0)
                ready.fetch_add(1, std::memory_order_acq_rel);
                while (ready.load(std::memory_order_acquire) < kHeaps) {
                    std::this_thread::yield();
                }
                int sum = h.run([&](dct8::scope& s) {
                    int acc = 0;
                    for (int iter = 0; iter < 600; ++iter) {
                        auto tree = make_tree(s, 7, t + iter);
                        acc += sum_tree(tree);
                    }
                    return acc;
                });
                auto st = h.stats();
                if (sum != 0 && st.collections >= 1) ok.fetch_add(1, std::memory_order_relaxed);
            });
        }
        for (auto& th : threads) th.join();
        assert(ok.load(std::memory_order_acquire) == kHeaps);
    }

    // ------------------------------------------------------------------------
    // [13/13] Review regressions: ephemeral Tier-3/LargeSpan free, Tier-3 Eden GC,
    //         promoted kWpMatureDirty card-table Minor GC, vec<Vec3> alignof=4,
    //         fin_bin ICF-proof tag, and >32-deep nested heap::run()
    // ------------------------------------------------------------------------
    std::printf("[13/13] Testing pre-PR review regression suite...\n");
    {
        // (1) Ephemeral heap::run() must free Tier-3 and >4 MiB kLargeSpan spans (zero leak!)
        {
            dct8::heap h{};
            for (int iter = 0; iter < 16; ++iter) {
                const std::uintptr_t large_addr = h.run([&](dct8::scope& s) -> std::uintptr_t {
                    dct8::vec<double> t3;
                    t3.reserve(s, 16'000); // ~128 KiB Tier-3 span
                    for (int i = 0; i < 16'000; ++i) t3.push_back(s, static_cast<double>(i));

                    dct8::vec<double> huge;
                    huge.reserve(s, 600'000); // ~4.8 MiB kLargeSpan
                    huge.push_back(s, 42.5);
                    assert(dct8_in_managed_pool(huge.data()) == 1U);
                    return reinterpret_cast<std::uintptr_t>(huge.data());
                });
                // Ephemeral scope exited -> kLargeSpan must have been unmapped & cleared from chunk_bitmap!
                assert(dct8_in_managed_pool(reinterpret_cast<const void*>(large_addr)) == 0U);
            }
        }

        // (2) Single-threaded Eden loop allocating >8 KiB Tier-3 vec<double> must trigger Eden GC!
        {
            dct8::heap h({.eden_bytes = 512ULL << 10});
            h.run([&](dct8::scope& s) {
                double sink = 0.0;
                for (int i = 0; i < 64; ++i) {
                    dct8::vec<double> tmp;
                    tmp.reserve(s, 8'192); // 64 KiB Tier-3 span (> 8 KiB)
                    tmp.push_back(s, static_cast<double>(i));
                    sink += tmp[0];
                }
                assert(sink > 0.0);
            });
            assert(h.stats().collections >= 1);
        }

        // (3) Freshly-promoted kWpMatureDirty block under DCT8_BARRIER_CARD_TABLE with zero post-promotion write
        {
            struct Holder {
                void*         child;
                std::uint64_t pad[15]; // 128 B -> 256 slots/block
            };
            struct Leaf {
                std::uint64_t magic;
                std::uint64_t pad[3]; // 32 B
            };

            dct8_heap_config cfg{};
            cfg.collect_bytes = 256ULL << 10;
            cfg.barrier_mode  = DCT8_BARRIER_CARD_TABLE;
            dct8_heap_t* h    = dct8_heap_create(&cfg);
            assert(h != nullptr);

            dct8_type_meta hm{};
            hm.byte_size     = sizeof(Holder);
            hm.align         = 8;
            hm.reclaim_mode  = DCT8_RECLAIM_TRACED;
            hm.scan_kind     = DCT8_SCAN_BITMAP64;
            hm.flags         = DCT8_TYPE_HOT_BIN;
            hm.scan.bitmap64 = 1ULL;
            auto hh          = dct8_register_type(h, &hm);
            assert(hh.type_id != DCT8_INVALID_TYPE);

            dct8_type_meta lm{};
            lm.byte_size    = sizeof(Leaf);
            lm.align        = 8;
            lm.reclaim_mode = DCT8_RECLAIM_TRACED;
            lm.scan_kind    = DCT8_SCAN_POINTER_FREE;
            lm.flags        = DCT8_TYPE_HOT_BIN;
            auto lh         = dct8_register_type(h, &lm);
            assert(lh.type_id != DCT8_INVALID_TYPE);

            dct8_thread_hot* tls = dct8_tls_hot();
            std::uint64_t    tok = dct8_thread_attach(h, 0);

            auto alloc_hot = [&](dct8_type_handle th) -> void* {
                dct8_bump_bin& b    = tls->bins[th.hot_bin];
                std::uintptr_t p    = b.cursor;
                std::uintptr_t next = p + th.stride_bytes;
                if (p != 0 && next <= b.limit) {
                    b.cursor = next;
                    return reinterpret_cast<void*>(p);
                }
                return dct8_alloc_slow(tls, th.type_id);
            };

            // Fill >65% of one Holder block (180/256 slots) so it promotes at survive_age == 3.
            std::vector<std::uintptr_t*> roots;
            std::vector<Holder*>         holders;
            for (int i = 0; i < 180; ++i) {
                auto* ho = static_cast<Holder*>(alloc_hot(hh));
                assert(ho != nullptr);
                ho->child = nullptr;
                holders.push_back(ho);
                roots.push_back(dct8_root_alloc(h, reinterpret_cast<std::uintptr_t>(ho)));
            }

            // Age 1 -> Age 2 (still nursery!)
            dct8_heap_collect(h);
            dct8_heap_collect(h);

            // Attach a brand-new nursery Leaf while Holder block is STILL nursery (no write barrier!).
            {
                auto* young = static_cast<Leaf*>(alloc_hot(lh));
                assert(young != nullptr);
                young->magic      = 0xCAFEBABE12345678ULL;
                holders[0]->child = young;
            }

            // Age 2 -> Age 3 Major GC: Holder block promotes to kWpMatureDirty (cards == 0!),
            // while young Leaf (1/1024 slots) remains in nursery_blocks_!
            dct8_heap_collect(h);

            // Churn > 2.5 MiB of garbage to trigger Minor GC(s) with ZERO post-promotion write to holders[0]!
            for (int i = 0; i < 90'000; ++i) {
                auto* junk = static_cast<Leaf*>(alloc_hot(lh));
                assert(junk != nullptr);
                junk->magic = static_cast<std::uint64_t>(i);
            }

            dct8_heap_stats st{};
            dct8_heap_stats_read(h, &st);
            assert(st.minor_collections >= 1);
            auto* survived = static_cast<Leaf*>(holders[0]->child);
            assert(survived != nullptr && survived->magic == 0xCAFEBABE12345678ULL);

            for (auto* rs : roots) dct8_root_free(h, rs);
            dct8_thread_detach(tok);
            dct8_heap_destroy(h);
        }

        // (4) Non-aggregate sub-word-aligned vec<Vec3> (sizeof=12, alignof=4) & Tiny4 (sizeof=4)
        {
            class Tiny4 {
                int v_;
            public:
                Tiny4() noexcept : v_(0) {}
                explicit Tiny4(int x) noexcept : v_(x) {}
                int get() const noexcept { return v_; }
            };
            static_assert(!std::is_aggregate_v<Tiny4>);
            static_assert(sizeof(Tiny4) == 4 && !dct8::detail::type_has_any_ptr<Tiny4>());

            class Vec3 {
                float x_, y_, z_;
            public:
                Vec3() noexcept : x_(0), y_(0), z_(0) {}
                Vec3(float x, float y, float z) noexcept : x_(x), y_(y), z_(z) {}
                float sum() const noexcept { return x_ + y_ + z_; }
            };
            static_assert(!std::is_aggregate_v<Vec3>);
            static_assert(sizeof(Vec3) == 12 && alignof(Vec3) == 4 && std::is_trivially_destructible_v<Vec3>);

            dct8::heap h({.collect_bytes = 256ULL << 10});
            h.run([&](dct8::scope& s) {
                dct8::vec<Tiny4> vt;
                for (int i = 0; i < 100; ++i) vt.push_back(s, Tiny4(i));

                for (int cnt : {1, 3, 17, 1001}) {
                    dct8::vec<Vec3> v3;
                    for (int i = 0; i < cnt; ++i) {
                        v3.push_back(s, Vec3(static_cast<float>(i), 1.0f, 2.0f));
                    }
                    s.collect();
                    assert(v3.size() == static_cast<std::size_t>(cnt));
                    assert(v3[0].sum() == 3.0f);
                    assert(v3[static_cast<std::size_t>(cnt - 1)].sum() == static_cast<float>(cnt - 1) + 3.0f);
                }
                assert(vt[99].get() == 99);
            });
        }

        // (5) fin_bin ICF-proof tag (different strides & masks with empty ~T()) + >32 nested heap::run()
        {
            static std::atomic<int> fin_a_dtors{0};
            static std::atomic<int> fin_b_dtors{0};
            struct FinSmall {
                std::uint64_t a = 1;
                std::uint64_t b = 2;
                ~FinSmall() { fin_a_dtors.fetch_add(1, std::memory_order_relaxed); }
            };
            struct FinLargePtr {
                dct8::gc<GraphNode> node;
                std::uint64_t       pad[7]{};
                ~FinLargePtr() { fin_b_dtors.fetch_add(1, std::memory_order_relaxed); }
            };
            static_assert(sizeof(FinSmall) != sizeof(FinLargePtr));

            dct8::heap h{};
            h.run([&](dct8::scope& s) {
                auto g = s.make<GraphNode>(999, nullptr, nullptr);
                for (int i = 0; i < 50; ++i) {
                    auto fa = s.make<FinSmall>();
                    auto fb = s.make<FinLargePtr>(g);
                    assert(fa->a == 1 && fb->node->weight == 999);
                }
            });
            h.collect();
            assert(fin_a_dtors.load() == 50 && fin_b_dtors.load() == 50);

            // 48-deep nested heap::run() (exceeds old 32-entry fixed stack!)
            auto recurse = [&](auto&& self, int depth) -> int {
                if (depth == 0) return 1;
                return h.run([&](dct8::scope& s) {
                    auto n = s.make<GraphNode>(depth, nullptr, nullptr);
                    return n->weight + self(self, depth - 1);
                });
            };
            assert(recurse(recurse, 48) == 1 + (48 * 49) / 2);
        }
    }

    // ------------------------------------------------------------------------
    // [14/14] Wave-2 regressions: consteval_type_ptr_mask parity, >32 inline
    //         root overflow, deferred write-watch root sealing, 6-thread
    //         lock-free attach/detach + GC + stats stress, & fin_bin recycling
    // ------------------------------------------------------------------------
    std::printf("[14/14] Testing Wave-2 consteval mask, root slabs, deferred seal, & lock-free attach...\n");
    {
        // (1) consteval_type_ptr_mask<T>() vs compute_type_ptr_mask<T>() parity
        struct WordAlignedPair {
            std::int64_t a;
            GraphNode*   p;
        };
        struct NestedWordAligned {
            WordAlignedPair     pair;
            dct8::gc<GraphNode> g;
            std::uint64_t       tail;
        };
        struct PtrRing64 {
            GraphNode* slots[64]{};
        };
        struct PaddedMixed {
            std::uint8_t  tag;
            GraphNode*    p0;
            std::uint32_t id;
            GraphNode*    p1;
        };
        static_assert(dct8::detail::HAS_CONSTEVAL_PTR_MASK<WordAlignedPair>);
        static_assert(dct8::detail::HAS_CONSTEVAL_PTR_MASK<NestedWordAligned>);
        static_assert(dct8::detail::HAS_CONSTEVAL_PTR_MASK<PtrRing64>);
        static_assert(!dct8::detail::HAS_CONSTEVAL_PTR_MASK<PaddedMixed>);
        assert(dct8::detail::get_type_ptr_mask<WordAlignedPair>()
               == dct8::detail::compute_type_ptr_mask<WordAlignedPair>());
        assert(dct8::detail::get_type_ptr_mask<NestedWordAligned>()
               == dct8::detail::compute_type_ptr_mask<NestedWordAligned>());
        assert(dct8::detail::get_type_ptr_mask<PtrRing64>()
               == dct8::detail::compute_type_ptr_mask<PtrRing64>());
        assert(dct8::detail::get_type_ptr_mask<PaddedMixed>()
               == dct8::detail::compute_type_ptr_mask<PaddedMixed>());
        assert(dct8::detail::get_type_ptr_mask<GraphNode>()
               == dct8::detail::compute_type_ptr_mask<GraphNode>());

        // (2) Inline 32-root buffer overflowing into 4096-slot root_slabs_ + reuse
        {
            dct8::heap h({.collect_bytes = 256ULL << 10, .mode = dct8::collection_mode::generational});
            std::vector<dct8::root<GraphNode>> roots;
            roots.reserve(80);
            h.run([&](dct8::scope& s) {
                for (int i = 0; i < 80; ++i) {
                    auto leaf = s.make<GraphNode>(i * 10 + 1, nullptr, nullptr);
                    auto top  = s.make<GraphNode>(i, leaf, nullptr);
                    roots.push_back(s.pin(top));
                }
            });
            h.collect();
            // Free alternating roots from both inline [0..31] and overflow slab [32..79], then refill!
            for (std::size_t i = 0; i < roots.size(); i += 2) {
                roots[i].reset();
            }
            h.run([&](dct8::scope& s) {
                for (std::size_t i = 0; i < roots.size(); i += 2) {
                    auto leaf = s.make<GraphNode>(static_cast<int>(i) * 100 + 7, nullptr, nullptr);
                    auto top  = s.make<GraphNode>(static_cast<int>(i) + 1000, leaf, nullptr);
                    roots[i]  = s.pin(top);
                }
                // Churn young garbage so GC scans both inline_roots_ and root_slabs_
                for (int k = 0; k < 20'000; ++k) {
                    (void)s.make<GraphNode>(k, nullptr, nullptr);
                }
            });
            h.collect();
            for (std::size_t i = 0; i < roots.size(); ++i) {
                if ((i & 1U) == 0U) {
                    assert(roots[i]->weight == static_cast<int>(i) + 1000);
                    assert(roots[i]->left->weight == static_cast<int>(i) * 100 + 7);
                } else {
                    assert(roots[i]->weight == static_cast<int>(i));
                    assert(roots[i]->left->weight == static_cast<int>(i) * 10 + 1);
                }
            }
        }

        // (3) Auto-promotion of dense surviving nursery blocks (skipping explicit collect()) + Minor GC
        {
            dct8::heap h({.collect_bytes = 256ULL << 10,
                          .eden_bytes    = 128ULL << 10,
                          .mode          = dct8::collection_mode::generational});
            // Build a dense chain (> 60% of a 32 KiB block = > 820 24B GraphNodes) WITHOUT calling h.collect()!
            auto holder = h.run([&](dct8::scope& s) {
                auto head = s.make<GraphNode>(0, nullptr, nullptr);
                auto tail = head;
                for (int i = 1; i < 1000; ++i) {
                    auto next = s.make<GraphNode>(i, nullptr, nullptr);
                    s.write(tail, &GraphNode::right, next);
                    tail = next;
                }
                return head;
            });
            // Intentionally skip h.collect()! Churn triggers Major GCs that age & auto-promote holder's
            // dense block with all 64 cards dirtied, then subsequent GCs run as Minor GCs!
            std::int64_t observed = h.run([&](dct8::scope& s) {
                for (int round = 0; round < 60; ++round) {
                    auto young = s.make<GraphNode>(1000 + round, nullptr, nullptr);
                    s.write(holder, &GraphNode::left, young);
                    for (int k = 0; k < 2000; ++k) {
                        (void)s.make<GraphNode>(k, nullptr, nullptr);
                    }
                    assert(holder->left->weight == 1000 + round);
                }
                return holder->left->weight;
            });
            assert(observed == 1059);
            assert(h.stats().minor_collections >= 1);
        }

        // (4) 6-thread independent per-thread heaps + fin_bin recycling + exact RAII finalizers
        {
            static std::atomic<int> w2_dtors{0};
            w2_dtors.store(0, std::memory_order_relaxed);
            struct RaiiItem {
                std::int64_t val;
                GraphNode*   ref;
                ~RaiiItem() { w2_dtors.fetch_add(1, std::memory_order_relaxed); }
            };
            constexpr int NUM_THREADS    = 6;
            constexpr int NUM_SCOPES     = 40;
            constexpr int OBJS_PER_SCOPE = 80;
            {
                std::vector<std::thread> workers;
                workers.reserve(NUM_THREADS);
                for (int t = 0; t < NUM_THREADS; ++t) {
                    workers.emplace_back([t] {
                        dct8::heap h({.collect_bytes = 256ULL << 10, .eden_bytes = 128ULL << 10});
                        for (int sc_i = 0; sc_i < NUM_SCOPES; ++sc_i) {
                            const int got = h.run([&](dct8::scope& s) {
                                int acc = 0;
                                for (int k = 0; k < OBJS_PER_SCOPE; ++k) {
                                    auto g = s.make<GraphNode>(t * 1000 + sc_i * 10 + k, nullptr, nullptr);
                                    auto r = s.make<RaiiItem>(g->weight, g.get());
                                    acc += static_cast<int>(r->val);
                                }
                                if ((sc_i & 7) == 0) s.collect();
                                return acc;
                            });
                            assert(got >= 0);
                        }
                    });
                }
                for (auto& th : workers) th.join();
            }
            assert(w2_dtors.load(std::memory_order_acquire) == NUM_THREADS * NUM_SCOPES * OBJS_PER_SCOPE);
        }

        // (5) Standard-layout union & struct-with-union compile-time trait + GC tracing
        {
            union PtrOrInt {
                std::uint64_t u;
                GraphNode*    ptr;
            };
            struct TaggedUnion {
                std::uint64_t tag;
                PtrOrInt      payload;
            };
            union SmallScalarUnion {
                std::uint16_t a;
                std::uint32_t b;
            };
            static_assert(std::is_aggregate_v<PtrOrInt> && std::is_standard_layout_v<PtrOrInt>
                          && std::is_union_v<PtrOrInt>);
            static_assert(!dct8::detail::HAS_CONSTEVAL_PTR_MASK<PtrOrInt>);
            static_assert(dct8::detail::type_has_any_ptr<PtrOrInt>());
            static_assert(!dct8::detail::type_has_any_ptr<SmallScalarUnion>());
            assert(dct8::detail::get_type_ptr_mask<PtrOrInt>() == 1ULL);
            assert(dct8::detail::get_type_ptr_mask<TaggedUnion>() == 0b10ULL);

            dct8::heap h({.collect_bytes = 256ULL << 10});
            h.run([&](dct8::scope& s) {
                auto target = s.make<GraphNode>(0x55AA, nullptr, nullptr);
                auto tu     = s.make<TaggedUnion>();
                tu->tag     = 1U;
                tu->payload.ptr = target.get();
                target      = nullptr;
                for (int k = 0; k < 4000; ++k) (void)s.make<GraphNode>(k, nullptr, nullptr);
                s.collect();
                assert(tu->payload.ptr->weight == 0x55AA);
            });
        }

        // (6) fast_reset -> root flips local_eden -> owned_free reuse under generational card mode + Minor GC
        {
            dct8::heap h({.collect_bytes = 256ULL << 10,
                          .eden_bytes    = 128ULL << 10,
                          .mode          = dct8::collection_mode::generational});
            // Ephemeral run populates slot->owned_free_* via fast_reset_all_locked (NOT in nursery_blocks_!).
            h.run([&](dct8::scope& s) {
                for (int k = 0; k < 2000; ++k) (void)s.make<GraphNode>(k, nullptr, nullptr);
            });
            // Flip can_use_local_eden() true -> false by pinning a root BEFORE allocating holder from owned_free_*.
            dct8::root<GraphNode> dummy;
            auto                  holder = h.run([&](dct8::scope& s) {
                dummy      = s.pin(s.make<GraphNode>(1, nullptr, nullptr));
                auto child = s.make<GraphNode>(77, nullptr, nullptr);
                return s.make<GraphNode>(99, child, nullptr);
            });
            h.collect(); // Must drain detached_nursery, promote & clear cards on holder's recycled owned_free block!
            std::int64_t final_w = h.run([&](dct8::scope& s) {
                for (int round = 0; round < 60; ++round) {
                    auto young = s.make<GraphNode>(2000 + round, nullptr, nullptr);
                    s.write(holder, &GraphNode::left, young);
                    for (int k = 0; k < 1200; ++k) (void)s.make<GraphNode>(k, nullptr, nullptr);
                    assert(holder->left->weight == 2000 + round);
                }
                return holder->left->weight;
            });
            assert(final_w == 2059);
            assert(h.stats().minor_collections >= 1);
            dummy.reset();
        }

        // (7) Lazy Sweep: non-finalizable multi-GC survival & hole-skip vs deterministic RAII & late-latched LAZY_FIN
        {
            static std::atomic<int> lazy_fin_late_dtors{0};
            lazy_fin_late_dtors.store(0, std::memory_order_relaxed);
            auto late_fin_cb = +[](void*) { lazy_fin_late_dtors.fetch_add(1, std::memory_order_relaxed); };

            // (7a) Non-finalizable blocks survive 3 consecutive GCs lazily, then refill skips 1-slot holes!
            {
                dct8::heap                         h({.collect_bytes = 256ULL << 10});
                std::vector<dct8::root<GraphNode>> keep;
                h.run([&](dct8::scope& s) {
                    // Allocate 200 nodes in one block, pin alternating even indices -> creates 1-slot holes!
                    for (int i = 0; i < 200; ++i) {
                        auto n = s.make<GraphNode>(i + 1000, nullptr, nullptr);
                        if ((i & 1) == 0) keep.push_back(s.pin(n));
                    }
                });
                // 3 consecutive collections (block stays lazy-swept across GCs without refill!)
                h.collect();
                h.collect();
                h.collect();
                for (std::size_t i = 0; i < keep.size(); ++i) {
                    assert(keep[i]->weight == static_cast<std::int64_t>(i * 2U + 1000U));
                }
                // Now allocate more nodes (forces finish_lazy_sweep + find_free_slot_run skipping 1-slot holes!)
                h.run([&](dct8::scope& s) {
                    for (int i = 0; i < 300; ++i) {
                        auto extra = s.make<GraphNode>(5000 + i, nullptr, nullptr);
                        assert(extra->weight == 5000 + i);
                    }
                });
                h.collect();
                for (std::size_t i = 0; i < keep.size(); ++i) {
                    assert(keep[i]->weight == static_cast<std::int64_t>(i * 2U + 1000U));
                }
            }

            // (7b) TRACED_LAZY_FIN block unlatched in GC #1 (lazy-swept with 5 live / 15 dead),
            //      then latched BEFORE GC #2 -> GC #2 must finalize ONLY the 5 that actually survived GC #1!
            {
                dct8_heap_t*   h = dct8_heap_create(nullptr);
                dct8_type_meta lm{};
                lm.byte_size    = 32;
                lm.align        = 8;
                lm.reclaim_mode = DCT8_RECLAIM_TRACED_LAZY_FIN;
                lm.scan_kind    = DCT8_SCAN_POINTER_FREE;
                lm.finalize_fn  = late_fin_cb;
                auto lh         = dct8_register_type(h, &lm);

                dct8_thread_hot*             tls = dct8_tls_hot();
                std::uint64_t                tok = dct8_thread_attach(h, 0);
                std::vector<std::uintptr_t*> kept_roots;
                void*                        survivor = nullptr;
                for (int i = 0; i < 20; ++i) {
                    void* p = dct8_alloc_slow(tls, lh.type_id);
                    assert(p != nullptr);
                    if (i < 5) {
                        kept_roots.push_back(dct8_root_alloc(h, reinterpret_cast<std::uintptr_t>(p)));
                        survivor = p;
                    }
                }
                dct8_thread_detach(tok);

                // GC #1: unlatched -> 0 finalizers, block marked needs_lazy_sweep = 1 with 5 live!
                dct8_heap_collect(h);
                assert(lazy_fin_late_dtors.load() == 0);

                // Latch the block AFTER GC #1, drop all 5 roots -> GC #2 must run finish_lazy_sweep first
                // and finalize EXACTLY the 5 surviving slots (never the 15 slots already dead in GC #1)!
                dct8_mark_block_finalizable(survivor);
                for (auto* rs : kept_roots) dct8_root_free(h, rs);
                dct8_heap_collect(h);
                assert(lazy_fin_late_dtors.load() == 5);
                dct8_heap_destroy(h);
            }
        }

        // (8) Formal Bug #1: derived aggregates (empty & non-empty bases) + non-default-constructible + C-array
        {
            struct TagBase {};
            struct DerivedAgg : TagBase {
                GraphNode*    p;
                std::uint64_t tag;
            };
            struct NonEmptyBase {
                std::uint64_t header;
            };
            struct DerivedNonEmpty : NonEmptyBase {
                GraphNode* p;
            };
            struct NonDef {
                std::uint64_t v;
                NonDef() = delete;
                explicit NonDef(std::uint64_t x) : v(x) {}
            };
            struct ArrWithNonDef {
                NonDef     a;
                GraphNode* arr[2];
            };

            static_assert(std::is_aggregate_v<DerivedAgg>);
            static_assert(std::is_aggregate_v<DerivedNonEmpty>);
            static_assert(std::is_aggregate_v<ArrWithNonDef>);
            // Derived aggregates fall back safely to conservative scan (arity == 0, has_ptr == true)
            static_assert(dct8::detail::detect_exact_arity<DerivedAgg>() == 0U);
            static_assert(dct8::detail::detect_exact_arity<DerivedNonEmpty>() == 0U);
            static_assert(dct8::detail::type_has_any_ptr<DerivedAgg>());
            static_assert(dct8::detail::type_has_any_ptr<DerivedNonEmpty>());
            // Non-default-constructible field + C-array detects exact arity 2 & traces arr[0..1]
            static_assert(dct8::detail::detect_exact_arity<ArrWithNonDef>() == 2U);
            static_assert(dct8::detail::type_has_any_ptr<ArrWithNonDef>());

            dct8::heap h({.collect_bytes = 256ULL << 10});
            h.run([&](dct8::scope& s) {
                auto n1 = s.make<GraphNode>(1111, nullptr, nullptr);
                auto n2 = s.make<GraphNode>(2222, nullptr, nullptr);
                auto n3 = s.make<GraphNode>(3333, nullptr, nullptr);
                auto n4 = s.make<GraphNode>(4444, nullptr, nullptr);

                auto d1 = s.make<DerivedAgg>(TagBase{}, n1.get(), 0xAAULL);
                auto d2 = s.make<DerivedNonEmpty>(NonEmptyBase{0xBBULL}, n2.get());
                auto a1 = s.make<ArrWithNonDef>(ArrWithNonDef{NonDef{0xCCULL}, {n3.get(), n4.get()}});
                n1 = n2 = n3 = n4 = nullptr;

                for (int k = 0; k < 4000; ++k) (void)s.make<GraphNode>(k, nullptr, nullptr);
                s.collect();
                assert(d1->p->weight == 1111 && d1->tag == 0xAAULL);
                assert(d2->p->weight == 2222 && d2->header == 0xBBULL);
                assert(a1->a.v == 0xCCULL && a1->arr[0]->weight == 3333 && a1->arr[1]->weight == 4444);
            });
        }

        // (9) Formal Bug #2: align > 32 KiB rejected so kLargeSpan payload_off is always < 4 MiB
        {
            dct8::heap h({.collect_bytes = 256ULL << 10, .mode = dct8::collection_mode::generational});
            h.run([&](dct8::scope&) {
                dct8_thread_hot* tls = dct8_tls_hot();
                assert(dct8_alloc_bytes(tls, 0, 5ULL << 20, 65536U) == nullptr);
                assert(dct8_alloc_bytes(tls, 0, 5ULL << 20, 4ULL << 20) == nullptr);
                void* ok = dct8_alloc_bytes(tls, 0, 5ULL << 20, 32768U);
                assert(ok != nullptr);
                assert((reinterpret_cast<std::uintptr_t>(ok) & 32767U) == 0U);
                assert((reinterpret_cast<std::uintptr_t>(ok) & (DCT8_CHUNK_SIZE - 1U)) == 163840U);
                // Card write on ok must never touch ok's payload byte 0!
                auto* bytes = static_cast<std::uint8_t*>(ok);
                bytes[0]    = 0x5AU;
                dct8_write_barrier_unchecked(ok);
                assert(bytes[0] == 0x5AU);
            });
        }

        // (10) Single-owner add/remove_root_walker + root_alloc/free + collect(): zero UAF & zero missed roots
        {
            struct WalkerCtx {
                bool          alive       = true;
                std::uint64_t visits      = 0;
                GraphNode*    pinned_node = nullptr;
            };
            auto walker_cb = +[](void* raw, dct8_mark_fn mark, void* mark_ctx) {
                auto* ctx = static_cast<WalkerCtx*>(raw);
                assert(ctx->alive && "Root walker invoked after remove returned!");
                ++ctx->visits;
                if (ctx->pinned_node != nullptr) mark(mark_ctx, ctx->pinned_node);
            };

            dct8::heap h({.collect_bytes = 256ULL << 10});
            auto       anchor = h.run([&](dct8::scope& s) {
                auto leaf = s.make<GraphNode>(0x7777LL, nullptr, nullptr);
                return s.make<GraphNode>(0x5555LL, leaf, nullptr);
            });
            for (int iter = 0; iter < 64; ++iter) {
                auto*               ctx = new WalkerCtx{};
                ctx->pinned_node        = anchor.get();
                const std::uint32_t wid = dct8_add_root_walker(h.raw_handle(), walker_cb, ctx);
                assert(wid != 0U);
                std::uintptr_t* rslot = dct8_root_alloc(
                    h.raw_handle(), reinterpret_cast<std::uintptr_t>(anchor->left.get()));
                assert(rslot != nullptr);
                h.collect();
                assert(ctx->visits >= 1U);
                assert(reinterpret_cast<const GraphNode*>(*rslot)->weight == 0x7777LL);
                dct8_root_free(h.raw_handle(), rslot);
                dct8_remove_root_walker(h.raw_handle(), wid);
                ctx->alive = false;
                delete ctx;
                h.collect();
            }
            assert(anchor->weight == 0x5555LL && anchor->left->weight == 0x7777LL);
        }
    }

    // ------------------------------------------------------------------------
    // [15/15] DCT8 v2 Single-Owner (`Send + !Sync`), `parcel<T>`, `edge<T>`,
    //         `ChunkRadix` + `recip24==0` bounds, & Formal Bug #4 Stress Suite
    // ------------------------------------------------------------------------
    std::printf("[15/15] Testing v2 Send/!Sync trap, parcel/adopt, edge<T>, ChunkRadix bounds, & Bug #4 stress...\n");
    {
        // (a) Single-owner `Send` move across threads + `root<T>` survival + fork-isolated `!Sync` trap!
        {
            dct8::heap h({.collect_bytes = 256ULL << 10});
            auto       r = h.run([&](dct8::scope& s) { return make_tree(s, 8, 42); });
            const std::int64_t expected_sum = sum_tree(r.as_gc());

            dct8::heap moved_h(std::move(h));
            std::thread worker([hp = std::move(moved_h), rt = std::move(r), expected_sum]() mutable {
                hp.run([&](dct8::scope& s) {
                    for (int i = 0; i < 4000; ++i) (void)s.make<GraphNode>(i, nullptr, nullptr);
                    s.collect();
                });
                assert(sum_tree(rt.as_gc()) == expected_sum);
                // Move-assign heap on worker thread and verify root still survives!
                dct8::heap hp2;
                hp2 = std::move(hp);
                hp2.collect();
                assert(sum_tree(rt.as_gc()) == expected_sum);
                rt = dct8::root<GraphNode>{}; // Destroy root slot before hp2 is destroyed!
            });
            worker.join();

            // Fork-isolated death test: concurrent attach from a 2nd thread MUST trap via std::abort()!
            std::fflush(stdout);
            pid_t pid = ::fork();
            assert(pid >= 0);
            if (pid == 0) {
                dct8::heap        owned_h;
                std::atomic<bool> holder_ready{false};
                std::atomic<bool> release_holder{false};
                std::thread       holder([&] {
                    owned_h.run([&](dct8::scope&) {
                        holder_ready.store(true, std::memory_order_release);
                        while (!release_holder.load(std::memory_order_acquire)) std::this_thread::yield();
                    });
                });
                while (!holder_ready.load(std::memory_order_acquire)) std::this_thread::yield();
                owned_h.run([&](dct8::scope&) {}); // Must std::abort()!
                release_holder.store(true, std::memory_order_release);
                holder.join();
                ::_exit(0);
            }
            int status = 0;
            ::waitpid(pid, &status, 0);
            assert(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT);
        }

        // (b) `parcel<T>` drop RAII exactness (Tier-1 + Tier-3 + >4 MiB), cross-thread `adopt()` cyclic graph, & unwind
        {
            static std::atomic<int> tier3_dtors{0};
            struct Tier3FinObj {
                std::uint64_t words[8192]{}; // 64 KiB -> Tier-3 span!
                Tier3FinObj() { words[0] = 0xCAFEULL; }
                ~Tier3FinObj() { tier3_dtors.fetch_add(1, std::memory_order_relaxed); }
            };
            struct ParcelRoot {
                dct8::gc<GraphNode>       cycle_a;
                dct8::gc<TrackedResource> res;
                dct8::gc<Tier3FinObj>     t3;
                dct8::vec<double>         big;
            };

            TrackedResource::live_count.store(0);
            tier3_dtors.store(0);

            // (b1) Cross-thread parcel drop: verifies Tier-1, Tier-3 finalizers & >4 MiB unmap!
            dct8::parcel<ParcelRoot> drop_parcel;
            std::uintptr_t           big_addr = 0;
            std::thread              prod1([&] {
                drop_parcel = dct8::pack([&](dct8::scope& s) {
                    auto pr = s.make<ParcelRoot>();
                    for (int i = 0; i < 10; ++i) {
                        pr->res = s.make<TrackedResource>(i, nullptr);
                    }
                    pr->t3  = s.make<Tier3FinObj>();
                    pr->big = dct8::vec<double>::filled(s, 600'000, 3.25); // 4.8 MiB kLargeSpan
                    big_addr = reinterpret_cast<std::uintptr_t>(pr->big.data());
                    return pr;
                });
            });
            prod1.join();
            assert(TrackedResource::live_count.load() == 10);
            assert(tier3_dtors.load() == 0);
            assert(dct8_in_managed_pool(reinterpret_cast<const void*>(big_addr)) == 1U);
            drop_parcel.reset();
            assert(TrackedResource::live_count.load() == 0);
            assert(tier3_dtors.load() == 1);
            assert(dct8_in_managed_pool(reinterpret_cast<const void*>(big_addr)) == 0U);

            // (b2) Cross-thread parcel adopt of cyclic graph + Tier-3 + >4 MiB kLargeSpan!
            tier3_dtors.store(0);
            dct8::parcel<ParcelRoot> adopt_parcel;
            std::thread              prod2([&] {
                adopt_parcel = dct8::pack([&](dct8::scope& s) {
                    auto a   = s.make<GraphNode>(111, nullptr, nullptr);
                    auto b   = s.make<GraphNode>(222, a, nullptr);
                    a->right = b;
                    auto pr  = s.make<ParcelRoot>();
                    pr->cycle_a = a;
                    pr->res     = s.make<TrackedResource>(777, a);
                    pr->t3      = s.make<Tier3FinObj>();
                    pr->big     = dct8::vec<double>::filled(s, 600'000, 9.5);
                    big_addr    = reinterpret_cast<std::uintptr_t>(pr->big.data());
                    return pr;
                });
            });
            prod2.join();
            {
                dct8::heap dst({.collect_bytes = 256ULL << 10});
                auto       kept = dst.run([&](dct8::scope& s) {
                    auto g = s.adopt(std::move(adopt_parcel));
                    assert(!adopt_parcel);
                    for (int i = 0; i < 4000; ++i) (void)s.make<GraphNode>(i, nullptr, nullptr);
                    s.collect();
                    assert(g->cycle_a->weight == 111 && g->cycle_a->right->weight == 222);
                    assert(g->cycle_a->right->left == g->cycle_a);
                    assert(g->res->tag == 777 && g->t3->words[0] == 0xCAFEULL);
                    assert(g->big.size() == 600'000 && g->big[599'999] == 9.5);
                    return g;
                });
                dst.collect();
                assert(TrackedResource::live_count.load() == 1 && tier3_dtors.load() == 0);
                kept.reset();
                dst.collect();
                assert(TrackedResource::live_count.load() == 0 && tier3_dtors.load() == 1);
                assert(dct8_in_managed_pool(reinterpret_cast<const void*>(big_addr)) == 0U);
            }

            // (b3) Exception inside dct8::pack() rolls back and finalizes partial allocations cleanly!
            bool threw = false;
            try {
                (void)dct8::pack([&](dct8::scope& s) -> dct8::gc<GraphNode> {
                    (void)s.make<TrackedResource>(1, nullptr);
                    (void)s.make<TrackedResource>(2, nullptr);
                    throw std::runtime_error("abort parcel");
                });
            } catch (const std::runtime_error&) {
                threw = true;
            }
            assert(threw && TrackedResource::live_count.load() == 0);
        }

        // (c) `dct8::edge<T>`: operator=(gc<T>), explicit copy-assign `a->slot = b->slot`,
        //     stack/malloc no-op, mid-object Tier-2 (4 KiB), and >5 MiB kLargeSpan continuation chunk!
        {
            struct EdgeBox {
                std::uint64_t         id;
                dct8::edge<GraphNode> slot;
            };
            struct Tier2MidEdge {
                std::uint64_t         prefix[256]{}; // 2048 B -> card +4!
                dct8::edge<GraphNode> mid_slot;
                std::uint64_t         suffix[255]{};
            };
            static_assert(sizeof(Tier2MidEdge) == 4096);

            // Stack & malloc edge<T> no-op safety (when has_multi_chunk_spans == 0)
            {
                dct8::edge<GraphNode> stack_e;
                auto*                 heap_e = new dct8::edge<GraphNode>{};
                GraphNode             dummy{1, nullptr, nullptr};
                stack_e = dct8::gc<GraphNode>(&dummy);
                *heap_e = stack_e;
                stack_e = nullptr;
                assert(heap_e->get() == &dummy && !stack_e);
                delete heap_e;
            }

            dct8::heap gen({.collect_bytes = 256ULL << 10,
                            .eden_bytes    = 96ULL << 10,
                            .mode          = dct8::collection_mode::generational});
            auto       a_root = gen.run([&](dct8::scope& s) {
                return s.make<EdgeBox>(1ULL, dct8::edge<GraphNode>{});
            });
            auto       t2_root = gen.run([&](dct8::scope& s) { return s.make<Tier2MidEdge>(); });
            // Promote a_root & t2_root to mature generation with clean cards!
            gen.collect();

            // Allocate a >5 MiB vec<edge<GraphNode>> (multi-chunk kLargeSpan!) and promote it too!
            constexpr std::size_t LARGE_EDGES = (5ULL << 20) / sizeof(dct8::edge<GraphNode>);
            constexpr std::size_t DEEP_EDGE   = (4608ULL << 10) / sizeof(dct8::edge<GraphNode>);
            struct LargeEdgeHolder {
                dct8::vec<dct8::edge<GraphNode>> edges;
            };
            auto lg_root = gen.run([&](dct8::scope& s) {
                auto h  = s.make<LargeEdgeHolder>();
                h->edges = dct8::vec<dct8::edge<GraphNode>>::with_size(s, LARGE_EDGES);
                return h;
            });
            gen.collect();

            // Also verify stack/malloc edge<T> no-op while has_multi_chunk_spans > 0!
            {
                dct8::edge<GraphNode> stack_e;
                GraphNode             dummy{2, nullptr, nullptr};
                stack_e = dct8::gc<GraphNode>(&dummy);
                assert(stack_e.get() == &dummy);
            }

            gen.run([&](dct8::scope& s) {
                // 1) Explicit copy-assignment `a->slot = b->slot` (MUST fire barrier!)
                {
                    auto b = s.make<EdgeBox>(2ULL, dct8::edge<GraphNode>(s.make<GraphNode>(0x111111LL, nullptr, nullptr)));
                    a_root->slot = b->slot; // Calls edge::operator=(const edge&) explicitly!
                }
                // 2) Mid-object Tier-2 (card 4 of 4096 B object) automatic barrier!
                t2_root->mid_slot = s.make<GraphNode>(0x222222LL, nullptr, nullptr);
                // 3) >5 MiB continuation chunk (+4.5 MiB) automatic barrier (zero payload clobber!)
                const std::uintptr_t lg_base  = reinterpret_cast<std::uintptr_t>(lg_root->edges.data());
                const std::uintptr_t c0_base  = lg_base & ~(DCT8_CHUNK_SIZE - 1ULL);
                const std::size_t    c1_idx   = ((c0_base + DCT8_CHUNK_SIZE + 64ULL) - lg_base) / sizeof(dct8::edge<GraphNode>);
                auto                 sentinel = s.make<GraphNode>(0x333333LL, nullptr, nullptr);
                lg_root->edges[c1_idx]        = sentinel;
                lg_root->edges[DEEP_EDGE]     = s.make<GraphNode>(0x444444LL, nullptr, nullptr);

                // Churn to trigger real Minor GCs!
                for (int i = 0; i < 60'000; ++i) (void)s.make<GraphNode>(i, nullptr, nullptr);

                assert(a_root->slot && a_root->slot->weight == 0x111111LL);
                assert(t2_root->mid_slot && t2_root->mid_slot->weight == 0x222222LL);
                assert(lg_root->edges[c1_idx] && lg_root->edges[c1_idx]->weight == 0x333333LL);
                assert(lg_root->edges[DEEP_EDGE] && lg_root->edges[DEEP_EDGE]->weight == 0x444444LL);
            });
            assert(gen.stats().minor_collections >= 1U);
            lg_root.reset();
            t2_root.reset();
            a_root.reset();
            gen.collect();
        }

        // (d) `ChunkRadix` + `recip24==0` bounds (Chunk 0 header & tail padding rejected; high 64b ints rejected)
        {
            // Arbitrary high 64-bit integers >= 2^57 must NEVER fault in ChunkRadix or chunk_bitmap!
            constexpr std::uintptr_t BOGUS_ADDRS[] = {
                0xFFFF800000000000ULL,
                0x0400000000000000ULL,
                0x0200000000000000ULL,
                0xFFFFFFFFFFFFFFFFULL,
                0x8000000012345678ULL,
            };
            for (std::uintptr_t bad : BOGUS_ADDRS) {
                const void* p = reinterpret_cast<const void*>(bad);
                assert(dct8_in_managed_pool(p) == 0U);
                dct8_manual_free(const_cast<void*>(p));
                dct8_mark_block_finalizable(p);
                dct8_write_barrier_slot_slow(p);
            }

            // Exact root-walker verification of `recip24 == 0` bounds (zero conservative stack noise!):
            // (1) Continuation chunk [+4 MiB + 8 KiB] MUST retain the 5 MiB kLargeSpan;
            // (2) Chunk 0 header [+4 KiB], tail padding [+7 MiB], & bogus high 64-bit ints MUST NOT retain it!
            struct BoundsWalkerCtx {
                std::uintptr_t addrs[3]{};
                std::size_t    count = 0;
            };
            auto bounds_walker = +[](void* raw, dct8_mark_fn mark, void* mark_ctx) {
                const auto* c = static_cast<const BoundsWalkerCtx*>(raw);
                for (std::size_t i = 0; i < c->count; ++i) {
                    mark(mark_ctx, reinterpret_cast<const void*>(c->addrs[i]));
                }
            };
            dct8::heap h({.collect_bytes = 256ULL << 10});
            auto       keep_non_ephemeral = h.run([&](dct8::scope& s) {
                return s.make<GraphNode>(1, nullptr, nullptr);
            });
            const std::uintptr_t payload_base = h.run([&](dct8::scope& s) -> std::uintptr_t {
                constexpr std::size_t FIVE_MIB_WORDS = (5ULL << 20) / sizeof(std::uint64_t);
                auto                  v              = dct8::vec<std::uint64_t>::with_size(s, FIVE_MIB_WORDS);
                v[0]                                 = 0xABCDULL;
                return reinterpret_cast<std::uintptr_t>(v.data());
            });
            const std::uintptr_t chunk0 = payload_base & ~(DCT8_CHUNK_SIZE - 1ULL);

            // (1) Root ONLY via continuation chunk interior address (+4 MiB + 8 KiB): MUST survive!
            BoundsWalkerCtx wctx{};
            wctx.addrs[0] = chunk0 + DCT8_CHUNK_SIZE + 8192ULL;
            wctx.count    = 1U;
            std::uint32_t wid = dct8_add_root_walker(h.raw_handle(), bounds_walker, &wctx);
            h.collect();
            assert(dct8_in_managed_pool(reinterpret_cast<const void*>(payload_base)) == 1U);

            // (2) Root ONLY via Chunk 0 header (+4 KiB), tail padding (+7 MiB), & high 64b int: MUST be freed!
            wctx.addrs[0] = chunk0 + 4096ULL;
            wctx.addrs[1] = chunk0 + (7ULL << 20);
            wctx.addrs[2] = 0xFFFF800000001234ULL;
            wctx.count    = 3U;
            h.collect();
            assert(dct8_in_managed_pool(reinterpret_cast<const void*>(payload_base)) == 0U);
            dct8_remove_root_walker(h.raw_handle(), wid);
            keep_non_ephemeral = dct8::root<GraphNode>{};
        }

        // (e) Formal Bug #4 multi-thread stress: concurrent `pool_free_large_span` vs cross-thread readers!
        {
            constexpr std::size_t RING_SZ = 8U;
            std::atomic<std::uintptr_t> pub[RING_SZ]{};
            std::atomic<bool>           stop{false};

            std::vector<std::thread> readers;
            for (int r = 0; r < 3; ++r) {
                readers.emplace_back([&, r] {
                    dct8::heap reader_heap({.collect_bytes = 128ULL << 10});
                    std::size_t iter = 0;
                    while (!stop.load(std::memory_order_acquire)) {
                        const std::uintptr_t addr = pub[iter++ & (RING_SZ - 1U)].load(std::memory_order_acquire);
                        if (addr != 0U) {
                            void* p = reinterpret_cast<void*>(addr);
                            if (r == 0) {
                                dct8_manual_free(p);
                                dct8_mark_block_finalizable(p);
                            } else if (r == 1) {
                                dct8_write_barrier_slot_slow(p);
                                (void)dct8_in_managed_pool(p);
                            } else {
                                // Conservative stack scan with foreign kLargeSpan address on stack!
                                volatile std::uintptr_t foreign_cand = addr;
                                reader_heap.run([&](dct8::scope& s) {
                                    (void)s.make<GraphNode>(static_cast<std::int64_t>(iter), nullptr, nullptr);
                                    if ((iter & 15U) == 0U) s.collect();
                                });
                                (void)foreign_cand;
                            }
                        }
                    }
                });
            }

            dct8::heap writer_heap({.collect_bytes = 256ULL << 10});
            for (int round = 0; round < 64; ++round) {
                writer_heap.run([&](dct8::scope& s) {
                    auto v = dct8::vec<std::uint64_t>::with_size(s, (5ULL << 20) / sizeof(std::uint64_t));
                    v[0]   = static_cast<std::uint64_t>(round);
                    const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(v.data());
                    const std::uintptr_t cont = base + (4ULL << 20) + 128ULL;
                    pub[static_cast<std::size_t>(round) & (RING_SZ - 1U)].store(
                        ((round & 1) == 0) ? base : cont, std::memory_order_release);
                }); // Ephemeral exit calls pool_free_large_span -> SC reader epoch drain -> munmap!
            }
            stop.store(true, std::memory_order_release);
            for (auto& th : readers) th.join();
        }

        // (f) Pre-PR review regression suite:
        // (1) Generational write barrier on mature parent in `vec<T>::reserve` & `operator=(vec&&)`;
        // (2) Adopted `TRACED_LAZY_FIN` parcel block must NOT be reused by eager `TRACED` (`type_id==0`);
        // (3) `dct8_parcel_seal` traps if builder is still attached.
        {
            // (f1) Mature parent holding `vec<uint64_t>` & `vec<gc<GraphNode>>` under generational GC:
            struct MatureVecHolder {
                dct8::vec<std::uint64_t>        nums;
                dct8::vec<dct8::gc<GraphNode>>  nodes;
            };
            dct8::heap gen_h({.collect_bytes = 64ULL << 10, .mode = dct8::collection_mode::generational});
            auto holder = gen_h.run([&](dct8::scope& s) { return s.make<MatureVecHolder>(); });
            gen_h.collect(); // Promote `holder` to kWpMatureClean + clear cards!

            // Mutate mature `holder` via `push_back`/`reserve` (for BOTH scalar & pointer vecs) AND `operator=(vec&&)`:
            gen_h.run([&](dct8::scope& s) {
                for (std::uint64_t i = 0; i < 16U; ++i) {
                    holder->nums.push_back(s, 0xCAFE0000ULL + i);
                }
                auto fresh_nodes = dct8::vec<dct8::gc<GraphNode>>::with_capacity(s, 4U);
                fresh_nodes.push_back(s, s.make<GraphNode>(42, nullptr, nullptr));
                fresh_nodes.push_back(s, s.make<GraphNode>(84, nullptr, nullptr));
                holder->nodes = std::move(fresh_nodes);
            });
            // Churn nursery to trigger Minor GC + overwrite swept blocks!
            gen_h.run([&](dct8::scope& s) {
                for (int i = 0; i < 4096; ++i) {
                    auto junk = dct8::vec<std::uint64_t>::with_size(s, 16U);
                    for (std::size_t k = 0; k < 16U; ++k) junk[k] = 0xBADBADBADBADBADBULL;
                    (void)s.make<GraphNode>(i, nullptr, nullptr);
                }
            });
            assert(gen_h.stats().minor_collections >= 1U);
            assert(holder->nums.size() == 16U);
            for (std::uint64_t i = 0; i < 16U; ++i) {
                assert(holder->nums[i] == 0xCAFE0000ULL + i);
            }
            assert(holder->nodes.size() == 2U);
            assert(holder->nodes[0]->weight == 42 && holder->nodes[1]->weight == 84);
            holder = dct8::root<MatureVecHolder>{};

            // (f2) Adopted `TRACED_LAZY_FIN` parcel block must NEVER be reused by eager `TRACED` (`type_id == 0`)!
            static std::atomic<int> shared_fin_calls{0};
            shared_fin_calls.store(0, std::memory_order_relaxed);
            auto shared_fin = +[](void*) { shared_fin_calls.fetch_add(1, std::memory_order_relaxed); };
            struct SharedFinObj {
                std::uint64_t payload[2]{};
                ~SharedFinObj() { shared_fin_calls.fetch_add(1, std::memory_order_relaxed); }
            };
            // Match C++ `make<SharedFinObj>`'s exact finalizer trampoline address via direct `cpp_alloc_fin_slow` OR
            // verify the exact `DCT8_RECLAIM_TRACED_LAZY_FIN` vs `DCT8_RECLAIM_TRACED` `type_id == 0` path directly:
            {
                dct8_heap_t* builder = dct8_parcel_begin();
                dct8_type_meta tm_lazy{};
                tm_lazy.byte_size    = sizeof(SharedFinObj);
                tm_lazy.align        = alignof(SharedFinObj);
                tm_lazy.reclaim_mode = DCT8_RECLAIM_TRACED_LAZY_FIN;
                tm_lazy.scan_kind    = DCT8_SCAN_POINTER_FREE;
                tm_lazy.finalize_fn  = shared_fin;
                dct8_type_handle hl  = dct8_register_type(builder, &tm_lazy);
                dct8_thread_hot* tls = dct8_tls_hot();
                std::uint64_t    bt  = dct8_thread_attach(builder, 0);
                void*            p0  = dct8_alloc_slow(tls, hl.type_id);
                assert(p0 != nullptr); // Unlatched: needs_finalize == 0!
                dct8_thread_detach(bt);
                dct8_parcel parcel = dct8_parcel_seal(builder, p0);

                dct8::heap dst({.collect_bytes = 256ULL << 10, .mode = dct8::collection_mode::full});
                void* adopted = dct8_parcel_adopt(dst.raw_handle(), &parcel);
                assert(adopted == p0);
                std::uintptr_t* keep = dct8_root_alloc(dst.raw_handle(), reinterpret_cast<std::uintptr_t>(adopted));
                dst.collect(); // Partially-live adopted LAZY_FIN block (type_id == 0, needs_finalize == 0) -> rec_fin_!

                // Now allocate an EAGER `DCT8_RECLAIM_TRACED` object (`type_id == 0`, same stride & finalize_fn)!
                static const dct8::detail::TypeSpec EAGER_SPEC{
                    static_cast<std::uint32_t>(sizeof(SharedFinObj)),
                    static_cast<std::uint16_t>(alignof(SharedFinObj)),
                    DCT8_SCAN_POINTER_FREE,
                    dct8::detail::ext_small_slot(
                        static_cast<std::uint32_t>(sizeof(SharedFinObj) >> 3), DCT8_SCAN_POINTER_FREE, true, 0ULL),
                    0ULL,
                    shared_fin,
                    nullptr,
                };
                dst.run([&](dct8::scope& s) {
                    (void)s;
                    void* eager = dct8::detail::cpp_alloc_slow(tls, &EAGER_SPEC);
                    assert(eager != nullptr);
                });
                dst.collect(); // Eager object is dead -> MUST have finalized deterministically!
                assert(shared_fin_calls.load(std::memory_order_relaxed) == 1);

                dct8_root_free(dst.raw_handle(), keep);
                dst.collect(); // Unlatched LAZY_FIN object dies -> finalizer stays 1!
                assert(shared_fin_calls.load(std::memory_order_relaxed) == 1);
            }

            // (f4) ExtBin[64] hash-collision eviction recycling (zero 31.9 KiB strand leak) + TypeSpec + Tier-2 + nothrow/throwing ctor!
            {
                static std::atomic<int> col_dtor_a{0};
                static std::atomic<int> col_dtor_b{0};
                col_dtor_a.store(0, std::memory_order_relaxed);
                col_dtor_b.store(0, std::memory_order_relaxed);
                struct CollideRaiiA {
                    std::uint64_t x;
                    std::uint64_t y;
                    ~CollideRaiiA() { col_dtor_a.fetch_add(1, std::memory_order_relaxed); }
                };
                struct CollideRaiiB {
                    std::uint64_t x;
                    std::uint64_t y;
                    ~CollideRaiiB() { col_dtor_b.fetch_add(1, std::memory_order_relaxed); }
                };
                static_assert(sizeof(CollideRaiiA) == 16 && sizeof(CollideRaiiB) == 16);
                static_assert(dct8::detail::TypeSpecHolder<CollideRaiiA>::SPEC.fast_slot
                              == dct8::detail::TypeSpecHolder<CollideRaiiB>::SPEC.fast_slot);
                static_assert(dct8::detail::is_nothrow_in_place<CollideRaiiA, std::uint64_t, std::uint64_t>());

                // With a 512 KiB collect threshold, alternating 1,500 pairs (48 KiB payload total!)
                // would allocate 3,000 * 32 KiB = 96 MiB and trigger ~190 GCs WITHOUT eviction recycling!
                // With eviction recycling, total blocks consumed is 2 blocks (64 KiB) -> 0 automatic GCs!
                dct8::heap h_col({.collect_bytes = 512ULL << 10, .mode = dct8::collection_mode::full});
                h_col.run([&](dct8::scope& sc) {
                    for (std::uint64_t i = 0; i < 1500U; ++i) {
                        auto a = sc.make<CollideRaiiA>(i, i + 1U);
                        auto b = sc.make<CollideRaiiB>(i + 2U, i + 3U);
                        assert(a->x == i && b->y == i + 3U);
                    }
                });
                assert(h_col.stats().collections == 0U);
                h_col.collect();
                assert(col_dtor_a.load(std::memory_order_relaxed) == 1500);
                assert(col_dtor_b.load(std::memory_order_relaxed) == 1500);

                // Tier-2 direct-mapped ExtBin[0..19] make<T> fast path + runtime non-consteval TypeSpec + throwing ctor rollback!
                static std::atomic<int> t2_dtors{0};
                t2_dtors.store(0, std::memory_order_relaxed);
                struct Tier2Raii512 {
                    std::uint64_t words[64]{};
                    explicit Tier2Raii512(bool should_throw) {
                        words[0] = 0x512ULL;
                        if (should_throw) throw 42;
                    }
                    ~Tier2Raii512() { t2_dtors.fetch_add(1, std::memory_order_relaxed); }
                };
                static_assert(!dct8::detail::is_nothrow_in_place<Tier2Raii512, bool>());
                static_assert(dct8::detail::TypeSpecHolder<Tier2Raii512>::SPEC.fast_slot == 3U);
                h_col.run([&](dct8::scope& sc) {
                    auto ok = sc.make<Tier2Raii512>(false);
                    assert(ok->words[0] == 0x512ULL);
                    bool caught = false;
                    try {
                        (void)sc.make<Tier2Raii512>(true);
                    } catch (int v) {
                        caught = (v == 42);
                    }
                    assert(caught);
                });
                h_col.collect();
                assert(t2_dtors.load(std::memory_order_relaxed) == 1);

                // (f5) Equivalent BlockLayout with distinct TypeSpec* tags:
                //   (a) Alternating Tier-2 BITMAP64 (320 B) and vec<gc<int>>/vec<gc<double>> MUST reuse in-place (0 GCs)!
                struct NodeA320 {
                    dct8::gc<NodeA320> next;
                    std::uint64_t      tag;
                    std::uint64_t      payload[38]{};
                };
                struct NodeB320 {
                    dct8::gc<NodeB320> next;
                    std::uint64_t      tag;
                    std::uint64_t      payload[38]{};
                };
                static_assert(sizeof(NodeA320) == 320 && sizeof(NodeB320) == 320);
                static_assert(dct8::detail::TypeSpecHolder<NodeA320>::SPEC.fast_slot == 0U);
                static_assert(dct8::detail::TypeSpecHolder<NodeB320>::SPEC.fast_slot == 0U);
                {
                    dct8::heap h_t2({.collect_bytes = 2ULL << 20, .mode = dct8::collection_mode::full});
                    h_t2.run([&](dct8::scope& sc) {
                        for (std::uint64_t i = 0; i < 1500U; ++i) {
                            auto a = sc.make<NodeA320>(nullptr, i);
                            auto b = sc.make<NodeB320>(nullptr, i + 1U);
                            assert(a->tag == i && b->tag == i + 1U);
                        }
                    });
                    assert(h_t2.stats().collections == 0U);
                }
                {
                    dct8::heap h_vec({.collect_bytes = 1ULL << 20, .mode = dct8::collection_mode::full});
                    h_vec.run([&](dct8::scope& sc) {
                        for (std::uint64_t i = 0; i < 1500U; ++i) {
                            auto vi = dct8::vec<dct8::gc<int>>::with_capacity(sc, 4U);
                            auto vd = dct8::vec<dct8::gc<double>>::with_capacity(sc, 4U);
                            assert(vi.capacity() == 4U && vd.capacity() == 4U);
                        }
                    });
                    assert(h_vec.stats().collections == 0U);
                }

                //   (b) Recycled matching-layout / different-tag RAII block MUST NOT leak unconstructed alloc_bits
                //       (zero double-destruction when SPEC_1 and SPEC_2 share finalize_fn on a split recycled block)!
                {
                    static std::atomic<int> split_fin_calls{0};
                    split_fin_calls.store(0, std::memory_order_relaxed);
                    auto shared_split_fin = +[](void*) { split_fin_calls.fetch_add(1, std::memory_order_relaxed); };
                    static const dct8::detail::TypeSpec SPEC_1{
                        16U, 8U, DCT8_SCAN_POINTER_FREE,
                        dct8::detail::ext_small_slot(2U, DCT8_SCAN_POINTER_FREE, true, 0ULL),
                        0ULL, shared_split_fin, nullptr,
                    };
                    static const dct8::detail::TypeSpec SPEC_2{
                        16U, 8U, DCT8_SCAN_POINTER_FREE,
                        dct8::detail::ext_small_slot(2U, DCT8_SCAN_POINTER_FREE, true, 0ULL),
                        0ULL, shared_split_fin, nullptr,
                    };
                    dct8::heap                h_split({.collect_bytes = 4ULL << 20, .mode = dct8::collection_mode::full});
                    dct8::root<std::uint64_t> pin64;
                    h_split.run([&](dct8::scope& sc) {
                        dct8_thread_hot* tls = ::dct8_tls_hot();
                        for (int i = 0; i < 65; ++i) {
                            void* p = dct8::detail::cpp_alloc_slow(tls, &SPEC_1);
                            assert(p != nullptr);
                            if (i == 64) pin64 = sc.pin(dct8::gc<std::uint64_t>(static_cast<std::uint64_t*>(p)));
                        }
                    });
                    // GC frees slots 0..63 (64 dtors), keeps slot 64 alive -> block recycled with runs [0..64) & [65..2048)!
                    h_split.collect();
                    assert(split_fin_calls.load(std::memory_order_relaxed) == 64);
                    split_fin_calls.store(0, std::memory_order_relaxed);

                    h_split.run([&](dct8::scope& sc) {
                        (void)sc;
                        dct8_thread_hot* tls = ::dct8_tls_hot();
                        void*            p1  = dct8::detail::cpp_alloc_slow(tls, &SPEC_1);
                        void*            p2  = dct8::detail::cpp_alloc_slow(tls, &SPEC_2);
                        assert(p1 != nullptr && p2 != nullptr && p1 != p2);
                    });
                    pin64.reset();
                    // Only slot 64 + p1 + p2 were live -> MUST invoke finalize_fn exactly 3 times (NEVER 66)!
                    h_split.collect();
                    assert(split_fin_calls.load(std::memory_order_relaxed) == 3);
                }
            }

            // (f3) Sealing an attached parcel builder MUST trap cleanly via SIGABRT!
            {
                std::fflush(stdout);
                std::fflush(stderr);
                const pid_t pid = ::fork();
                assert(pid >= 0);
                if (pid == 0) {
                    dct8_heap_t*  b = dct8_parcel_begin();
                    std::uint64_t t = dct8_thread_attach(b, 0);
                    (void)t;
                    (void)dct8_parcel_seal(b, nullptr); // Must abort!
                    ::_exit(0);
                }
                int status = 0;
                assert(::waitpid(pid, &status, 0) == pid);
                assert(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT);
            }
        }
    }

    // ------------------------------------------------------------------------
    // [16/16] PR 4: Zero-Atomic Local / 1-Atomic Remote MANUAL, dct8_manual_free_n,
    //         In-Place Reuse (kWindow=512>341), Orphan Conservation, & Formal Bug #3
    // ------------------------------------------------------------------------
    std::printf("[16/16] Testing zero-atomic local MANUAL, dct8_manual_free_n, lazy stats, & Formal Bug #3...\n");
    {
        // (a) hotbin_96b_manual in-place cursor reset + kWindow=512 > 341 + >8 closed blocks cap!
        {
            dct8_heap_t*   h = dct8_heap_create(nullptr);
            dct8_type_meta tm{};
            tm.byte_size    = 96;
            tm.align        = 8;
            tm.reclaim_mode = DCT8_RECLAIM_MANUAL;
            tm.scan_kind    = DCT8_SCAN_POINTER_FREE;
            tm.flags        = DCT8_TYPE_HOT_BIN;
            const auto mh   = dct8_register_type(h, &tm);
            assert(mh.type_id != DCT8_INVALID_TYPE && mh.stride_bytes == 96U);

            dct8_thread_hot* tls = dct8_tls_hot();
            std::uint64_t    tok = dct8_thread_attach(h, 0);

            auto alloc_hot = [&]() -> void* {
                dct8_bump_bin&       bin  = tls->bins[mh.hot_bin];
                const std::uintptr_t p    = bin.cursor;
                const std::uintptr_t next = p + mh.stride_bytes;
                if (p != 0U && next <= bin.limit) { bin.cursor = next; return reinterpret_cast<void*>(p); }
                return dct8_alloc_slow(tls, mh.type_id);
            };

            // Verify 0-lock in-place cursor reset on exact 341-slot block fill + free!
            constexpr std::size_t CAP_96 = 32768U / 96U; // 341
            std::vector<void*>    one_blk(CAP_96);
            for (std::size_t i = 0; i < CAP_96; ++i) one_blk[i] = alloc_hot();
            void* const first_addr = one_blk[0];
            dct8_heap_stats st{};
            dct8_heap_stats_read(h, &st);
            assert(st.manual_live_bytes == CAP_96 * 96ULL);
            for (void* p : one_blk) dct8_manual_free(p);
            dct8_heap_stats_read(h, &st);
            assert(st.manual_live_bytes == 0ULL);

            void* reused = alloc_hot();
            assert(reused == first_addr && "Expected in-place manual block reset!");
            dct8_heap_stats_read(h, &st);
            assert(st.manual_live_bytes == 96ULL);
            dct8_manual_free(reused);
            dct8_heap_stats_read(h, &st);
            assert(st.manual_live_bytes == 0ULL);

            // kWindow = 512 > 341 over 16 rounds alternating dct8_manual_free and dct8_manual_free_n!
            constexpr std::size_t WINDOW = 512U;
            std::vector<void*>    win(WINDOW);
            for (std::size_t r = 0; r < 16U; ++r) {
                for (std::size_t i = 0; i < WINDOW; ++i) {
                    win[i] = alloc_hot();
                    std::memset(win[i], static_cast<int>((r + i) & 0xFF), 96U);
                }
                dct8_heap_stats_read(h, &st);
                assert(st.manual_live_bytes == WINDOW * 96ULL);
                if ((r & 1U) == 0U) {
                    for (void* p : win) dct8_manual_free(p);
                } else {
                    dct8_manual_free_n(win.data(), win.size());
                }
                dct8_heap_stats_read(h, &st);
                assert(st.manual_live_bytes == 0ULL);
            }

            // Exceed OWNED_MANUAL_CLOSED_CAP (8 closed blocks): allocate 12 full blocks = 4,092 objects!
            constexpr std::size_t OVERFLOW_N = 12U * CAP_96;
            std::vector<void*>    many(OVERFLOW_N);
            for (std::size_t i = 0; i < OVERFLOW_N; ++i) many[i] = alloc_hot();
            dct8_heap_stats_read(h, &st);
            assert(st.manual_live_bytes == OVERFLOW_N * 96ULL);
            std::reverse(many.begin(), many.end());
            dct8_manual_free_n(many.data(), many.size());
            dct8_heap_stats_read(h, &st);
            assert(st.manual_live_bytes == 0ULL);

            // >65,536 total local alloc/free churn on one heap (verifying zero counter overflow)!
            for (std::size_t round = 0; round < 200U; ++round) {
                for (std::size_t i = 0; i < CAP_96; ++i) one_blk[i] = alloc_hot();
                dct8_manual_free_n(one_blk.data(), one_blk.size());
            }
            dct8_heap_stats_read(h, &st);
            assert(st.manual_live_bytes == 0ULL);

            dct8_thread_detach(tok);
            dct8_heap_stats_read(h, &st);
            assert(st.manual_live_bytes == 0ULL);
            dct8_heap_destroy(h);
        }

        // (b) dct8_manual_free_n mixed NULL + stack + malloc + bogus high 64b + multi-block + cross-thread + Tier-3/Large!
        {
            dct8_heap_stats pre_orph{};
            dct8_heap_stats_read(nullptr, &pre_orph);

            std::vector<void*> remote_ptrs;
            std::thread        prod([&] {
                dct8_heap_t*   ph = dct8_heap_create(nullptr);
                dct8_type_meta tm{};
                tm.byte_size    = 96;
                tm.align        = 8;
                tm.reclaim_mode = DCT8_RECLAIM_MANUAL;
                tm.scan_kind    = DCT8_SCAN_POINTER_FREE;
                tm.flags        = DCT8_TYPE_HOT_BIN;
                const auto mh   = dct8_register_type(ph, &tm);
                dct8_type_meta tv{};
                tv.byte_size    = 0;
                tv.align        = 16;
                tv.reclaim_mode = DCT8_RECLAIM_MANUAL;
                tv.scan_kind    = DCT8_SCAN_POINTER_FREE;
                const auto vh   = dct8_register_type(ph, &tv);

                dct8_thread_hot* tls = dct8_tls_hot();
                std::uint64_t    tok = dct8_thread_attach(ph, 0);
                for (int i = 0; i < 1000; ++i) remote_ptrs.push_back(dct8_alloc_slow(tls, mh.type_id));
                void* t3  = dct8_alloc_bytes(tls, vh.type_id, 65536U, 16U);
                void* big = dct8_alloc_bytes(tls, vh.type_id, 5ULL << 20, 16U);
                assert(t3 != nullptr && big != nullptr);
                remote_ptrs.push_back(t3);
                remote_ptrs.push_back(t3); // duplicate Tier-3 span in same batch
                remote_ptrs.push_back(static_cast<std::uint8_t*>(big) + (4ULL << 20) + 128U);
                remote_ptrs.push_back(big); // duplicate kLargeSpan in same batch
                dct8_thread_detach(tok);
                dct8_heap_destroy(ph);
            });
            prod.join();

            dct8_heap_stats mid_orph{};
            dct8_heap_stats_read(nullptr, &mid_orph);
            assert(mid_orph.manual_live_bytes == pre_orph.manual_live_bytes + 1000ULL * 96U + 65536U + (5ULL << 20));

            std::uint64_t      stack_v   = 0xCAFEBABEULL;
            void*              raw_m     = std::malloc(64U);
            std::vector<void*> mixed;
            mixed.push_back(nullptr);
            mixed.push_back(reinterpret_cast<void*>(std::uintptr_t{0xFFFFFFFFFFFFFFFFULL}));
            mixed.push_back(reinterpret_cast<void*>(std::uintptr_t{0xFFFF800000000000ULL}));
            mixed.push_back(reinterpret_cast<void*>(std::uintptr_t{0x100U}));
            mixed.push_back(&stack_v);
            mixed.push_back(raw_m);
            for (std::size_t i = 0; i < remote_ptrs.size(); ++i) {
                mixed.push_back(remote_ptrs[i]);
                if ((i % 73U) == 0U) { mixed.push_back(nullptr); mixed.push_back(&stack_v); }
            }
            dct8_manual_free_n(mixed.data(), mixed.size());
            std::free(raw_m);

            dct8_heap_stats post_orph{};
            dct8_heap_stats_read(nullptr, &post_orph);
            assert(post_orph.manual_live_bytes == pre_orph.manual_live_bytes);
        }

        // (c) Concurrent cross-thread dct8_manual_free(_n) + dct8_heap_destroy + stats(NULL) + g_tls_pool reuse!
        {
            dct8_heap_stats pre_orph{};
            dct8_heap_stats_read(nullptr, &pre_orph);

            std::atomic<bool> stop_poller{false};
            std::thread       poller([&] {
                while (!stop_poller.load(std::memory_order_acquire)) {
                    dct8_heap_stats st{};
                    dct8_heap_stats_read(nullptr, &st);
                    std::this_thread::yield();
                }
            });

            constexpr int            PRODS = 4;
            std::vector<void*>       cross_items[PRODS];
            std::atomic<bool>        ready[PRODS]{};
            std::vector<std::thread> ts;
            for (int p = 0; p < PRODS; ++p) {
                ts.emplace_back([&, p] {
                    dct8_heap_t*   h = dct8_heap_create(nullptr);
                    dct8_type_meta tm{};
                    tm.byte_size    = 96;
                    tm.align        = 8;
                    tm.reclaim_mode = DCT8_RECLAIM_MANUAL;
                    tm.scan_kind    = DCT8_SCAN_POINTER_FREE;
                    tm.flags        = DCT8_TYPE_HOT_BIN;
                    const auto mh   = dct8_register_type(h, &tm);
                    dct8_thread_hot*   tls = dct8_tls_hot();
                    std::uint64_t      tok = dct8_thread_attach(h, 0);
                    std::vector<void*> local_items;
                    for (int i = 0; i < 1600; ++i) {
                        void* obj = dct8_alloc_slow(tls, mh.type_id);
                        if ((i & 1) == 0) local_items.push_back(obj);
                        else cross_items[p].push_back(obj);
                    }
                    ready[p].store(true, std::memory_order_release);
                    dct8_manual_free_n(local_items.data(), local_items.size());
                    dct8_thread_detach(tok);
                    dct8_heap_destroy(h); // Destroy while consumer is concurrently freeing cross_items[p]!
                });
                ts.emplace_back([&, p] {
                    while (!ready[p].load(std::memory_order_acquire)) std::this_thread::yield();
                    if ((p & 1) == 0) {
                        for (void* ptr : cross_items[p]) dct8_manual_free(ptr);
                    } else {
                        dct8_manual_free_n(cross_items[p].data(), cross_items[p].size());
                    }
                });
            }
            for (auto& t : ts) t.join();

            // Thread-exit without explicit detach + ThreadSlot pool reuse (Apple ARM64 g_tls_pool)!
            std::vector<void*> leaked_from_exited;
            for (int r = 0; r < 16; ++r) {
                void* leaked = nullptr;
                std::thread([&] {
                    dct8_heap_t*   h = dct8_heap_create(nullptr);
                    dct8_type_meta tm{};
                    tm.byte_size    = 64;
                    tm.align        = 8;
                    tm.reclaim_mode = DCT8_RECLAIM_MANUAL;
                    tm.scan_kind    = DCT8_SCAN_POINTER_FREE;
                    tm.flags        = DCT8_TYPE_HOT_BIN;
                    const auto mh   = dct8_register_type(h, &tm);
                    dct8_thread_hot* tls = dct8_tls_hot();
                    (void)dct8_thread_attach(h, 0);
                    leaked = dct8_alloc_slow(tls, mh.type_id);
                    // Destroy heap directly while still attached -> abandons owned MANUAL block cleanly!
                    dct8_heap_destroy(h);
                }).join();
                assert(leaked != nullptr);
                leaked_from_exited.push_back(leaked);
            }
            dct8_manual_free_n(leaked_from_exited.data(), leaked_from_exited.size());

            stop_poller.store(true, std::memory_order_release);
            poller.join();
            dct8_heap_stats post_orph{};
            dct8_heap_stats_read(nullptr, &post_orph);
            assert(post_orph.manual_live_bytes == pre_orph.manual_live_bytes);
        }

        // (d) Formal Bug #3: concurrent Tier-3/Large double-free CAS idempotency (Release & Debug)
        //     + Debug/DCT8_AUDIT_DOUBLE_FREE mark_bits[32] >65,536-free safety!
        {
            dct8_heap_t*   h = dct8_heap_create(nullptr);
            dct8_type_meta tv{};
            tv.byte_size    = 0;
            tv.align        = 16;
            tv.reclaim_mode = DCT8_RECLAIM_MANUAL;
            tv.scan_kind    = DCT8_SCAN_POINTER_FREE;
            const auto vh   = dct8_register_type(h, &tv);
            dct8_type_meta tm{};
            tm.byte_size    = 96;
            tm.align        = 8;
            tm.reclaim_mode = DCT8_RECLAIM_MANUAL;
            tm.scan_kind    = DCT8_SCAN_POINTER_FREE;
            tm.flags        = DCT8_TYPE_HOT_BIN;
            const auto mh   = dct8_register_type(h, &tm);

            dct8_thread_hot* tls = dct8_tls_hot();
            std::uint64_t    tok = dct8_thread_attach(h, 0);

            // Concurrent 2-thread double-free of Tier-3 (64 KiB) & 5 MiB kLargeSpan (always idempotent!)
            for (int r = 0; r < 16; ++r) {
                void* sp = dct8_alloc_bytes(tls, vh.type_id, (r & 1) ? (5ULL << 20) : 65536U, 16U);
                assert(sp != nullptr);
                std::atomic<bool> go{false};
                std::thread       t1([&] { while (!go.load(std::memory_order_acquire)) {} dct8_manual_free(sp); });
                std::thread       t2([&] { while (!go.load(std::memory_order_acquire)) {} dct8_manual_free(sp); });
                go.store(true, std::memory_order_release);
                t1.join();
                t2.join();
            }
            dct8_heap_stats st{};
            dct8_heap_stats_read(h, &st);
            assert(st.manual_live_bytes == 0ULL);

#if defined(DCT8_LIB_HAS_MANUAL_AUDIT_DF) || defined(DCT8_AUDIT_DOUBLE_FREE)
            // Debug / DCT8_AUDIT_DOUBLE_FREE: >65,536 duplicate frees on local AND abandoned stride blocks!
            void* p0 = dct8_alloc_slow(tls, mh.type_id);
            void* p1 = dct8_alloc_slow(tls, mh.type_id);
            assert(p0 != nullptr && p1 != nullptr);
            std::memset(p1, 0x5A, 96U);

            // 70,000 local duplicate frees (> 65,536) + batch duplicates on owned active block!
            constexpr int OVER_16B_FREES = 70000;
            for (int i = 0; i < OVER_16B_FREES; ++i) dct8_manual_free(p0);
            void* dup_batch[8] = {p0, p0, p0, p0, p0, p0, p0, p0};
            dct8_manual_free_n(dup_batch, 8U);
            dct8_heap_stats_read(h, &st);
            assert(st.manual_live_bytes == 96ULL);

            // Detach to abandon block while p1 stays live -> 70,000 cross-thread duplicate frees (> 65,536)!
            dct8_thread_detach(tok);
            std::thread remote_df([&] {
                for (int i = 0; i < OVER_16B_FREES; ++i) dct8_manual_free(p0);
                dct8_manual_free_n(dup_batch, 8U);
            });
            remote_df.join();
            dct8_heap_stats_read(h, &st);
            assert(st.manual_live_bytes == 96ULL);
            assert(static_cast<const std::uint8_t*>(p1)[0] == 0x5AU);
            assert(static_cast<const std::uint8_t*>(p1)[95] == 0x5AU);

            dct8_manual_free(p1);
            dct8_heap_stats_read(h, &st);
            assert(st.manual_live_bytes == 0ULL);
#else
            (void)mh;
            dct8_thread_detach(tok);
#endif
            dct8_heap_destroy(h);
        }

        // (d) Regression: >128 clean stride blocks overflowing TLS mag + CleanBatchPool into
        // GlobalChunkPool (full_reset=true) must restore recip24 & span_blocks on reclaim!
        {
            struct BigStrideNode {
                dct8::edge<BigStrideNode> next;
                std::uint64_t             magic;
                std::uint64_t             pad[6]{};
            };
            static_assert(sizeof(BigStrideNode) == 64U);
            constexpr std::size_t NODE_COUNT = 80000U; // ~5.1 MiB -> ~160 x 32 KiB blocks (>80 mag+pool)

            // Batch 1: fill ~160 never-marked blocks, then destroy heap so >80 hit full_reset=true.
            {
                dct8::heap h1({.collect_bytes = 64ULL << 20});
                h1.run([&](dct8::scope& s) {
                    dct8::gc<BigStrideNode> head{};
                    for (std::size_t i = 0; i < NODE_COUNT; ++i) {
                        head = s.make<BigStrideNode>(dct8::edge<BigStrideNode>{head}, 0xC0FFEE0000000000ULL ^ i);
                    }
                    assert(head && head->magic == (0xC0FFEE0000000000ULL ^ (NODE_COUNT - 1U)));
                });
            }

            // Batch 2: reclaim those full_reset blocks, run Major GC + churn, assert 100% survival.
            {
                dct8::heap h2({.collect_bytes = 64ULL << 20, .mode = dct8::collection_mode::generational});
                auto       root_head = h2.run([&](dct8::scope& s) {
                    dct8::gc<BigStrideNode> head{};
                    for (std::size_t i = 0; i < NODE_COUNT; ++i) {
                        head = s.make<BigStrideNode>(dct8::edge<BigStrideNode>{head}, 0xBEEF000000000000ULL ^ i);
                    }
                    return head;
                });
                h2.collect();
                h2.run([&](dct8::scope& s) {
                    for (std::size_t k = 0; k < 20000U; ++k) {
                        (void)s.make<BigStrideNode>(dct8::edge<BigStrideNode>{}, k);
                    }
                });
                h2.collect();
                std::size_t seen = 0;
                for (const BigStrideNode* cur = root_head.get(); cur != nullptr; cur = cur->next.get()) {
                    const std::size_t expected_idx = NODE_COUNT - 1U - seen;
                    assert(cur->magic == (0xBEEF000000000000ULL ^ expected_idx));
                    ++seen;
                }
                assert(seen == NODE_COUNT);
            }
        }
    }

    std::printf("[16/16] ALL DCT8 v2 Layers 0/1/2 tests PASSED!\n");
    return 0;
}
