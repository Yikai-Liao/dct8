// ============================================================================
// mimalloc_sharded.hpp — High-Performance 3-List Sharded Page Allocator
// Faithfully implements Daan Leijen's Microsoft Research mimalloc architecture
// (MSR-TR-2019-18: 32 MiB aligned segments, 64 KiB pages, TLS `pages_direct`
// lookup, and 3-way sharded free lists per page: `free`, `local_free`, and
// lock-free atomic CAS `xthread_free`, with MI_SECURE=0 zero cookie overhead).
// ============================================================================
#pragma once

#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>
#include <sys/mman.h>

namespace mi_bench {

inline constexpr size_t kSegmentShift = 25;                    // 32 MiB Segment
inline constexpr size_t kSegmentSize  = 1ULL << kSegmentShift; // 33,554,432 B
inline constexpr size_t kSegmentMask  = kSegmentSize - 1;
inline constexpr size_t kPageShift    = 16;                    // 64 KiB Page
inline constexpr size_t kPageSize     = 1ULL << kPageShift;
inline constexpr size_t kPagesPerSeg  = kSegmentSize / kPageSize; // 512 (page 0 holds Segment header)
inline constexpr size_t kMaxSmallWords = 64;                   // up to 512 B

struct BlockNode {
    BlockNode* next;
};

struct Page {
    BlockNode*              free         = nullptr; // Hot allocation list
    BlockNode*              local_free   = nullptr; // Same-thread deferred free list
    std::atomic<BlockNode*> xthread_free{nullptr};  // Cross-thread lock-free CAS free list
    uint32_t                block_size   = 0;
    uint32_t                used         = 0;
    uint32_t                capacity     = 0;
    uintptr_t               owner_tid    = 0;
    Page*                   next         = nullptr;
    Page*                   prev         = nullptr;

    // Collect `xthread_free` (via atomic exchange) and `local_free` into `free`
    [[gnu::noinline]] void collect_free() noexcept {
        BlockNode* xf = xthread_free.exchange(nullptr, std::memory_order_acquire);
        while (xf) {
            BlockNode* nxt = xf->next;
            xf->next = local_free;
            local_free = xf;
            --used;
            xf = nxt;
        }
        if (local_free) {
            // Splice local_free into free
            if (!free) {
                free = local_free;
            } else {
                BlockNode* tail = local_free;
                while (tail->next) tail = tail->next;
                tail->next = free;
                free = local_free;
            }
            local_free = nullptr;
        }
    }
};

struct alignas(64) Segment {
    uintptr_t owner_tid;
    size_t    next_page_idx; // Starts at 1 (page 0 is Segment metadata)
    Page      pages[kPagesPerSeg];
};
static_assert(sizeof(Segment) <= kPageSize, "Segment metadata must fit in page 0 (64 KiB)");

class SegmentArena {
public:
    SegmentArena() {
        // Reserve 16 GiB VA aligned to 32 MiB for segments
        const size_t total = 16ULL << 30;
        void* raw = ::mmap(nullptr, total + kSegmentSize, PROT_NONE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw == MAP_FAILED) std::abort();
        raw_ptr_ = raw;
        raw_len_ = total + kSegmentSize;
        base_ = (reinterpret_cast<uintptr_t>(raw) + kSegmentMask) & ~kSegmentMask;
        cursor_.store(base_, std::memory_order_relaxed);
    }

    Segment* alloc_segment(uintptr_t tid) {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (!free_segs_.empty()) {
                Segment* s = free_segs_.back();
                free_segs_.pop_back();
                s->owner_tid = tid;
                s->next_page_idx = 1;
                return s;
            }
        }
        const uintptr_t addr = cursor_.fetch_add(kSegmentSize, std::memory_order_relaxed);
        if (::mprotect(reinterpret_cast<void*>(addr), kSegmentSize, PROT_READ | PROT_WRITE) != 0) {
            std::abort();
        }
        auto* seg = new (reinterpret_cast<void*>(addr)) Segment{};
        seg->owner_tid = tid;
        seg->next_page_idx = 1;
        return seg;
    }

    void reset_all_for_next_bench() {
        // Reclaim committed segments between benchmark runs
        const uintptr_t end = cursor_.load(std::memory_order_relaxed);
        if (end > base_) {
            void* r = ::mmap(reinterpret_cast<void*>(base_), end - base_,
                             PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
            (void)r;
            cursor_.store(base_, std::memory_order_relaxed);
        }
        std::lock_guard<std::mutex> lk(mtx_);
        free_segs_.clear();
    }

private:
    void* raw_ptr_ = nullptr;
    size_t raw_len_ = 0;
    uintptr_t base_ = 0;
    std::atomic<uintptr_t> cursor_{0};
    std::mutex mtx_;
    std::vector<Segment*> free_segs_;
};

inline SegmentArena& seg_arena() {
    static SegmentArena a;
    return a;
}

inline uintptr_t current_tid() noexcept {
    thread_local char anchor;
    return reinterpret_cast<uintptr_t>(&anchor);
}

struct ThreadHeap {
    uintptr_t tid = current_tid();
    uint64_t  epoch = 0;
    Page*     pages_direct[kMaxSmallWords + 1]{};
    Page*     page_bins[kMaxSmallWords + 1]{};
    Segment*  cur_seg = nullptr;

    void reset_if_stale(uint64_t global_epoch) noexcept {
        if (epoch != global_epoch) {
            std::memset(pages_direct, 0, sizeof(pages_direct));
            std::memset(page_bins, 0, sizeof(page_bins));
            cur_seg = nullptr;
            epoch = global_epoch;
        }
    }

    [[gnu::noinline]] void* alloc_slow(size_t wsize) noexcept {
        // 1. Scan existing pages in this size bin and collect deferred/cross-thread frees
        for (Page* p = page_bins[wsize]; p != nullptr; p = p->next) {
            p->collect_free();
            if (p->free != nullptr) {
                pages_direct[wsize] = p;
                BlockNode* b = p->free;
                p->free = b->next;
                ++p->used;
                return b;
            }
        }

        // 2. Carve a fresh 64 KiB page from `cur_seg` (or allocate new 32 MiB segment)
        if (!cur_seg || cur_seg->next_page_idx >= kPagesPerSeg) {
            cur_seg = seg_arena().alloc_segment(tid);
        }
        const size_t pidx = cur_seg->next_page_idx++;
        Page* page = &cur_seg->pages[pidx];
        page->free = nullptr;
        page->local_free = nullptr;
        page->xthread_free.store(nullptr, std::memory_order_relaxed);
        const uint32_t bsize = static_cast<uint32_t>(wsize * 8);
        page->block_size = bsize;
        page->owner_tid  = tid;

        const uintptr_t page_start = reinterpret_cast<uintptr_t>(cur_seg) + (pidx << kPageShift);
        const uint32_t cap = static_cast<uint32_t>(kPageSize / bsize);
        page->capacity = cap;
        page->used = 1;

        // Build contiguous sequential free list for maximum initial locality (just like mimalloc page init)
        BlockNode* head = nullptr;
        for (uint32_t i = cap - 1; i >= 1; --i) {
            auto* node = reinterpret_cast<BlockNode*>(page_start + static_cast<size_t>(i) * bsize);
            node->next = head;
            head = node;
        }
        page->free = head;

        page->next = page_bins[wsize];
        if (page_bins[wsize]) page_bins[wsize]->prev = page;
        page->prev = nullptr;
        page_bins[wsize] = page;
        pages_direct[wsize] = page;

        return reinterpret_cast<void*>(page_start);
    }
};

inline std::atomic<uint64_t> g_mi_epoch{1};
inline thread_local ThreadHeap g_mi_heap{};

inline void reset_arena() {
    seg_arena().reset_all_for_next_bench();
    g_mi_epoch.fetch_add(1, std::memory_order_release);
}

// Fast-path `mi_malloc` equivalent
[[gnu::always_inline]] inline void* mi_alloc(size_t sz) noexcept {
    ThreadHeap& h = g_mi_heap;
    const uint64_t ep = g_mi_epoch.load(std::memory_order_relaxed);
    if (__builtin_expect(h.epoch != ep, 0)) h.reset_if_stale(ep);

    const size_t wsize = (sz <= 8) ? 1 : ((sz + 7) >> 3);
    if (__builtin_expect(wsize <= kMaxSmallWords, 1)) {
        Page* page = h.pages_direct[wsize];
        if (__builtin_expect(page != nullptr && page->free != nullptr, 1)) {
            BlockNode* b = page->free;
            page->free = b->next;
            ++page->used;
            return b;
        }
        return h.alloc_slow(wsize);
    }
    return std::malloc(sz);
}

// Fast-path `mi_free` equivalent (3-list sharding: local_free vs atomic xthread_free)
[[gnu::always_inline]] inline void mi_free(void* p, size_t sz_hint = 24) noexcept {
    if (!p) return;
    if (__builtin_expect(sz_hint > kMaxSmallWords * 8, 0)) {
        std::free(p);
        return;
    }
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    auto* seg  = reinterpret_cast<Segment*>(addr & ~kSegmentMask);
    const size_t pidx = (addr & kSegmentMask) >> kPageShift;
    Page* page = &seg->pages[pidx];
    auto* block = static_cast<BlockNode*>(p);

    if (__builtin_expect(g_mi_heap.tid == page->owner_tid, 1)) {
        // Same-thread shard: push to `local_free` without atomics!
        block->next = page->local_free;
        page->local_free = block;
        --page->used;
    } else {
        // Cross-thread shard: lock-free atomic CAS onto `xthread_free`!
        BlockNode* head = page->xthread_free.load(std::memory_order_relaxed);
        do {
            block->next = head;
        } while (!page->xthread_free.compare_exchange_weak(
            head, block, std::memory_order_release, std::memory_order_relaxed));
    }
}

} // namespace mi_bench
