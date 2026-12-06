// SPDX-License-Identifier: MIT
// Unbounded 4 MiB Self-Describing Aligned Chunk Pool, 8 MiB chunk_bitmap (+ LA57 fallback),
// Lazy Opt-In MMU Write-Watch Signal Handler, Lock-Free MANUAL Block Reclamation, & POSIX fork().
#include "internal.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <csignal>
#include <cstring>
#include <mutex>
#include <pthread.h>
#include <sys/mman.h>

namespace dct8::detail {

// ----------------------------------------------------------------------------
// Compile-Time Verified Exact Fixed-Point Reciprocal Table (w = 1..1024)
// ----------------------------------------------------------------------------
namespace {

consteval std::array<std::uint32_t, kMaxMediumWords + 1> make_recip24_table() {
    std::array<std::uint32_t, kMaxMediumWords + 1> t{};
    for (std::uint32_t w = 1; w <= kMaxMediumWords; ++w) {
        const std::uint32_t r     = ((1U << 24) + w - 1U) / w;
        const std::uint32_t x_rem = (4096U / w) * w - 1U;
        if (static_cast<std::uint64_t>(r) * w < (1ULL << 24)
            || ((static_cast<std::uint64_t>(x_rem) * r) >> 24) != (x_rem / w)
            || ((static_cast<std::uint64_t>(4095U) * r) >> 24) != (4095U / w)) {
            throw "Exact reciprocal invariant violated";
        }
        t[w] = r;
    }
    return t;
}

} // namespace

const std::array<std::uint32_t, kMaxMediumWords + 1> kRecip24 = make_recip24_table();

// ----------------------------------------------------------------------------
// Global Process-Wide State (Never Moves Once Initialized)
// ----------------------------------------------------------------------------
std::atomic<const std::uint64_t*> g_chunk_bitmap_ptr{nullptr};
std::atomic<const std::uint64_t*> g_continuation_bitmap_ptr{nullptr};
std::atomic<std::uint8_t>         g_wp_tripped_hints[kWpHintBuckets]{};
std::atomic<std::uint32_t>        g_has_multi_chunk_spans{0};
std::atomic<std::uint32_t>        g_active_heap_count{0};

namespace {

inline constexpr std::size_t    kLa57InitCap   = 4096;
inline constexpr std::uintptr_t kLa57Empty     = 0;
inline constexpr std::uintptr_t kLa57Tombstone = 1;
inline constexpr std::size_t    kMultiInitCap  = 1024;

struct La57Table {
    std::size_t                  cap          = 0; // power of 2
    std::atomic<std::uintptr_t>* entries      = nullptr;
    La57Table*                   retired_next = nullptr;
};

struct MultiChunkSpanEntry {
    std::atomic<std::uintptr_t> start{0};
    std::atomic<std::uintptr_t> end{0};
    std::atomic<ChunkHeader*>   header{nullptr};
};

struct MultiSpanTable {
    std::size_t          cap          = 0; // power of 2
    MultiChunkSpanEntry* entries      = nullptr;
    MultiSpanTable*      retired_next = nullptr;
};

struct SuperSlab {
    std::uintptr_t next_chunk = 0;
    std::size_t    remaining  = 0;
};

struct GlobalChunkPool {
    std::atomic<std::uint64_t>* bitmap              = nullptr;
    std::atomic<std::uint64_t>* continuation_bitmap = nullptr;
    std::atomic<std::uint32_t>  next_hid{1};

    std::mutex                  la57_mtx;
    std::atomic<La57Table*>     la57_cur{nullptr};
    La57Table*                  la57_retired    = nullptr;
    std::size_t                 la57_live       = 0;
    std::size_t                 la57_tombstones = 0;

    std::mutex                  multi_span_mtx;
    std::atomic<MultiSpanTable*> multi_span_cur{nullptr};
    MultiSpanTable*             multi_span_retired = nullptr;

    std::mutex                  pool_mtx;
    InternalVec<ChunkHeader*>   partial_chunks;
    InternalVec<ChunkHeader*>   warm_empty_chunks;
    InternalVec<ChunkHeader*>   discarded_empty_chunks;
    SuperSlab                   super_slab{};
    std::size_t                 total_chunks_allocated = 0;

    std::mutex                  ledger_mtx;
    ManualLedger*               orphaned_ledgers_head = nullptr;

    std::mutex                  heaps_mtx;
    InternalVec<dct8_heap*>     live_heaps;

    struct sigaction            prev_sigbus{};
    struct sigaction            prev_sigsegv{};
    std::once_flag              wp_once;
    std::once_flag              atfork_once;

    GlobalChunkPool() noexcept {
        void* bm = os_vm_reserve(kChunkBitmapBytes, /*noreserve=*/true);
        void* cb = os_vm_reserve(kChunkBitmapBytes, /*noreserve=*/true);
        if (!bm || !cb) std::abort();
        bitmap              = static_cast<std::atomic<std::uint64_t>*>(bm);
        continuation_bitmap = static_cast<std::atomic<std::uint64_t>*>(cb);
        g_continuation_bitmap_ptr.store(reinterpret_cast<const std::uint64_t*>(cb), std::memory_order_release);
        g_chunk_bitmap_ptr.store(reinterpret_cast<const std::uint64_t*>(bm), std::memory_order_release);
    }

    ~GlobalChunkPool() = default;

    void set_continuation_bit(std::uintptr_t chunk_base) noexcept {
        const std::uintptr_t idx = chunk_base >> kChunkShift;
        if (DCT8_LIKELY(idx < DCT8_CHUNK_BITMAP_BITS)) {
            continuation_bitmap[idx >> 6].fetch_or(1ULL << (idx & 63U), std::memory_order_release);
        }
    }

    void clear_continuation_bit(std::uintptr_t chunk_base) noexcept {
        const std::uintptr_t idx = chunk_base >> kChunkShift;
        if (DCT8_LIKELY(idx < DCT8_CHUNK_BITMAP_BITS)) {
            continuation_bitmap[idx >> 6].fetch_and(~(1ULL << (idx & 63U)), std::memory_order_release);
        }
    }

    bool is_continuation_idx(std::uintptr_t idx) const noexcept {
        if (DCT8_UNLIKELY(idx >= DCT8_CHUNK_BITMAP_BITS)) return false;
        const std::uint64_t w = continuation_bitmap[idx >> 6].load(std::memory_order_acquire);
        return ((w >> (idx & 63U)) & 1ULL) != 0ULL;
    }

    ChunkHeader* resolve_continuation_head(std::uintptr_t addr) const noexcept {
        std::uintptr_t idx = addr >> kChunkShift;
        if (DCT8_UNLIKELY(idx >= DCT8_CHUNK_BITMAP_BITS)) {
            return find_multi_span_interior(addr);
        }
        if (!is_continuation_idx(idx)) return nullptr;
        while (idx > 0 && is_continuation_idx(idx)) {
            --idx;
        }
        const std::uint64_t w = bitmap[idx >> 6].load(std::memory_order_acquire);
        if (((w >> (idx & 63U)) & 1ULL) == 0ULL) return nullptr;
        auto* cl = reinterpret_cast<ChunkLayout*>(idx << kChunkShift);
        if (cl->header.magic == kChunkMagic && cl->header.kind == kChunkLargeSpan) {
            return &cl->header;
        }
        return nullptr;
    }

    bool rehash_la57_locked(std::size_t new_cap) noexcept {
        auto* tbl = static_cast<La57Table*>(std::calloc(1U, sizeof(La57Table)));
        if (!tbl) return false;
        auto* entries = static_cast<std::atomic<std::uintptr_t>*>(
            std::calloc(new_cap, sizeof(std::atomic<std::uintptr_t>)));
        if (!entries) {
            std::free(tbl);
            return false;
        }
        tbl->cap     = new_cap;
        tbl->entries = entries;

        La57Table*        old  = la57_cur.load(std::memory_order_relaxed);
        const std::size_t mask = new_cap - 1U;
        if (old != nullptr) {
            for (std::size_t i = 0; i < old->cap; ++i) {
                const std::uintptr_t val = old->entries[i].load(std::memory_order_relaxed);
                if (val == kLa57Empty || val == kLa57Tombstone) continue;
                const std::size_t h0 = ((val >> kChunkShift) * 11400714819323198485ULL) & mask;
                for (std::size_t p = 0; p < new_cap; ++p) {
                    const std::size_t s = (h0 + p) & mask;
                    if (entries[s].load(std::memory_order_relaxed) == kLa57Empty) {
                        entries[s].store(val, std::memory_order_relaxed);
                        break;
                    }
                }
            }
            old->retired_next = la57_retired;
            la57_retired      = old;
        }
        la57_tombstones = 0;
        la57_cur.store(tbl, std::memory_order_release);
        return true;
    }

    bool set_chunk_bit(std::uintptr_t chunk_base) noexcept {
        const std::uintptr_t idx = chunk_base >> kChunkShift;
        if (DCT8_LIKELY(idx < DCT8_CHUNK_BITMAP_BITS)) {
            bitmap[idx >> 6].fetch_or(1ULL << (idx & 63U), std::memory_order_release);
            return true;
        }
        // LA57 (> 48-bit VA) dynamically growing open-addressed table (lock-free readers, OOM-safe).
        std::lock_guard<std::mutex> lk(la57_mtx);
        La57Table*                  cur = la57_cur.load(std::memory_order_relaxed);
        if (cur != nullptr) {
            const std::size_t mask = cur->cap - 1U;
            const std::size_t h0   = (idx * 11400714819323198485ULL) & mask;
            for (std::size_t i = 0; i < cur->cap; ++i) {
                const std::uintptr_t v = cur->entries[(h0 + i) & mask].load(std::memory_order_relaxed);
                if (v == chunk_base) return true;
                if (v == kLa57Empty) break;
            }
        }
        if (cur == nullptr || (la57_live + la57_tombstones + 1U) * 2U > cur->cap
            || la57_tombstones * 4U > cur->cap) {
            const std::size_t new_cap =
                (cur == nullptr) ? kLa57InitCap : ((la57_live * 4U >= cur->cap) ? (cur->cap * 2U) : cur->cap);
            if (!rehash_la57_locked(new_cap)) return false;
            cur = la57_cur.load(std::memory_order_relaxed);
        }
        const std::size_t mask = cur->cap - 1U;
        const std::size_t h0   = (idx * 11400714819323198485ULL) & mask;
        for (std::size_t i = 0; i < cur->cap; ++i) {
            const std::size_t    slot = (h0 + i) & mask;
            const std::uintptr_t v    = cur->entries[slot].load(std::memory_order_relaxed);
            if (v == chunk_base) return true;
            if (v == kLa57Empty || v == kLa57Tombstone) {
                if (v == kLa57Tombstone && la57_tombstones > 0) --la57_tombstones;
                cur->entries[slot].store(chunk_base, std::memory_order_release);
                ++la57_live;
                return true;
            }
        }
        return false;
    }

    void clear_chunk_bit(std::uintptr_t chunk_base) noexcept {
        const std::uintptr_t idx = chunk_base >> kChunkShift;
        if (DCT8_LIKELY(idx < DCT8_CHUNK_BITMAP_BITS)) {
            bitmap[idx >> 6].fetch_and(~(1ULL << (idx & 63U)), std::memory_order_release);
            return;
        }
        std::lock_guard<std::mutex> lk(la57_mtx);
        La57Table*                  cur = la57_cur.load(std::memory_order_relaxed);
        if (!cur) return;
        const std::size_t mask = cur->cap - 1U;
        const std::size_t h0   = (idx * 11400714819323198485ULL) & mask;
        for (std::size_t i = 0; i < cur->cap; ++i) {
            const std::size_t    slot = (h0 + i) & mask;
            const std::uintptr_t v    = cur->entries[slot].load(std::memory_order_relaxed);
            if (v == chunk_base) {
                cur->entries[slot].store(kLa57Tombstone, std::memory_order_release);
                if (la57_live > 0) --la57_live;
                ++la57_tombstones;
                if (la57_tombstones * 4U > cur->cap) {
                    (void)rehash_la57_locked(cur->cap);
                }
                return;
            }
            if (v == kLa57Empty) return;
        }
    }

    bool lookup_la57(std::uintptr_t chunk_base) const noexcept {
        const La57Table* cur = la57_cur.load(std::memory_order_acquire);
        if (DCT8_LIKELY(!cur)) return false;
        const std::uintptr_t idx  = chunk_base >> kChunkShift;
        const std::size_t    mask = cur->cap - 1U;
        const std::size_t    h0   = (idx * 11400714819323198485ULL) & mask;
        for (std::size_t i = 0; i < cur->cap; ++i) {
            const std::uintptr_t v = cur->entries[(h0 + i) & mask].load(std::memory_order_acquire);
            if (v == chunk_base) return true;
            if (v == kLa57Empty) return false;
        }
        return false;
    }

    bool register_multi_span(ChunkHeader* ch, std::uintptr_t start, std::uintptr_t end) noexcept {
        std::lock_guard<std::mutex> lk(multi_span_mtx);
        MultiSpanTable*             cur = multi_span_cur.load(std::memory_order_relaxed);
        if (cur != nullptr) {
            for (std::size_t i = 0; i < cur->cap; ++i) {
                if (cur->entries[i].header.load(std::memory_order_relaxed) == nullptr) {
                    cur->entries[i].start.store(start, std::memory_order_relaxed);
                    cur->entries[i].end.store(end, std::memory_order_relaxed);
                    cur->entries[i].header.store(ch, std::memory_order_release);
                    g_has_multi_chunk_spans.fetch_add(1U, std::memory_order_release);
                    return true;
                }
            }
        }
        const std::size_t new_cap = (cur == nullptr) ? kMultiInitCap : (cur->cap * 2U);
        auto*             tbl     = static_cast<MultiSpanTable*>(std::calloc(1U, sizeof(MultiSpanTable)));
        if (!tbl) return false;
        auto* entries = static_cast<MultiChunkSpanEntry*>(std::calloc(new_cap, sizeof(MultiChunkSpanEntry)));
        if (!entries) {
            std::free(tbl);
            return false;
        }
        tbl->cap     = new_cap;
        tbl->entries = entries;

        std::size_t w = 0;
        if (cur != nullptr) {
            for (std::size_t i = 0; i < cur->cap; ++i) {
                ChunkHeader* existing = cur->entries[i].header.load(std::memory_order_relaxed);
                if (!existing) continue;
                entries[w].start.store(cur->entries[i].start.load(std::memory_order_relaxed),
                                       std::memory_order_relaxed);
                entries[w].end.store(cur->entries[i].end.load(std::memory_order_relaxed),
                                     std::memory_order_relaxed);
                entries[w].header.store(existing, std::memory_order_relaxed);
                ++w;
            }
            cur->retired_next  = multi_span_retired;
            multi_span_retired = cur;
        }
        entries[w].start.store(start, std::memory_order_relaxed);
        entries[w].end.store(end, std::memory_order_relaxed);
        entries[w].header.store(ch, std::memory_order_relaxed);
        multi_span_cur.store(tbl, std::memory_order_release);
        g_has_multi_chunk_spans.fetch_add(1U, std::memory_order_release);
        return true;
    }

    void unregister_multi_span(ChunkHeader* ch) noexcept {
        std::lock_guard<std::mutex> lk(multi_span_mtx);
        MultiSpanTable*             cur = multi_span_cur.load(std::memory_order_relaxed);
        if (!cur) return;
        for (std::size_t i = 0; i < cur->cap; ++i) {
            if (cur->entries[i].header.load(std::memory_order_relaxed) == ch) {
                cur->entries[i].header.store(nullptr, std::memory_order_release);
                cur->entries[i].end.store(0, std::memory_order_relaxed);
                cur->entries[i].start.store(0, std::memory_order_relaxed);
                g_has_multi_chunk_spans.fetch_sub(1U, std::memory_order_release);
                return;
            }
        }
    }

    ChunkHeader* find_multi_span_interior(std::uintptr_t addr) const noexcept {
        if (g_has_multi_chunk_spans.load(std::memory_order_acquire) == 0) return nullptr;
        const MultiSpanTable* cur = multi_span_cur.load(std::memory_order_acquire);
        if (!cur) return nullptr;
        for (std::size_t i = 0; i < cur->cap; ++i) {
            ChunkHeader* ch = cur->entries[i].header.load(std::memory_order_acquire);
            if (!ch) continue;
            const std::uintptr_t hi = cur->entries[i].end.load(std::memory_order_acquire);
            const std::uintptr_t lo = cur->entries[i].start.load(std::memory_order_acquire);
            if (hi > lo && addr >= lo && addr < hi) {
                if (cur->entries[i].header.load(std::memory_order_acquire) == ch) {
                    return ch;
                }
            }
        }
        return nullptr;
    }

    ChunkHeader* reserve_fresh_normal_chunk_locked() noexcept {
        std::uintptr_t chunk_addr = 0;
        if (super_slab.remaining > 0) {
            chunk_addr = super_slab.next_chunk;
            super_slab.next_chunk += kChunkSize;
            --super_slab.remaining;
        } else {
            // Ramp super-reservation batch size smoothly: 1 chunk (4 MiB) -> 4 (16 MiB) -> 16 (64 MiB).
            std::size_t batch_chunks = 1;
            if (total_chunks_allocated >= 8) batch_chunks = 16;
            else if (total_chunks_allocated >= 2) batch_chunks = 4;

            void* p = os_vm_reserve_aligned(batch_chunks * kChunkSize, kChunkSize, /*noreserve=*/true);
            if (!p && batch_chunks > 1) {
                batch_chunks = 1;
                p            = os_vm_reserve_aligned(kChunkSize, kChunkSize, /*noreserve=*/true);
            }
            if (!p) return nullptr;
            chunk_addr = reinterpret_cast<std::uintptr_t>(p);
            if (batch_chunks > 1) {
                super_slab.next_chunk = chunk_addr + kChunkSize;
                super_slab.remaining  = batch_chunks - 1U;
            }
        }
        ++total_chunks_allocated;

        auto* cl = reinterpret_cast<ChunkLayout*>(chunk_addr);
        // Header pages are demand-zeroed by OS; initialize ChunkHeader & BlockMeta addresses.
        ChunkHeader* ch       = &cl->header;
        ch->magic             = kChunkMagic;
        ch->kind              = kChunkNormal;
        ch->pages_discarded   = 0;
        ch->in_warm_cache     = 0;
        ch->in_discard_list   = 0;
        ch->owner_heap_id     = 0;
        ch->span_chunks       = 1;
        ch->mmap_bytes        = kChunkSize;
        ch->free_lo           = (~0ULL << kHeaderBlocks); // blocks 5..63 free
        ch->free_hi           = ~0ULL;                    // blocks 64..127 free
        ch->alloc_count       = 0;
        for (std::size_t b = kHeaderBlocks; b < kBlocksPerChunk; ++b) {
            BlockMeta& m      = cl->metas[b];
            m.block_addr      = chunk_addr + (b << kBlockShift);
            m.owner_heap_id   = 0;
            m.block_kind      = kBlockFree;
            m.capacity        = 0;
            m.wp_state.store(kWpNursery, std::memory_order_relaxed);
            m.touched_epoch.store(0, std::memory_order_relaxed);
            m.needs_finalize.store(0, std::memory_order_relaxed);
            m.pinned.store(0, std::memory_order_relaxed);
            m.work_state.store(kWorkIdle, std::memory_order_relaxed);
            m.manual_state.store(0, std::memory_order_relaxed);
        }
        // Publish initialized ChunkHeader BEFORE marking chunk_bitmap bit visible!
        if (!set_chunk_bit(chunk_addr)) {
            ch->magic = 0;
            os_vm_discard_pages(reinterpret_cast<void*>(chunk_addr), kChunkSize);
            return nullptr;
        }
        return ch;
    }

    static bool test_free_bit(const ChunkHeader* ch, std::size_t b) noexcept {
        if (b < 64) return ((ch->free_lo >> b) & 1ULL) != 0;
        return ((ch->free_hi >> (b - 64U)) & 1ULL) != 0;
    }

    static void clear_free_range(ChunkHeader* ch, std::size_t start, std::size_t count) noexcept {
        for (std::size_t k = 0; k < count; ++k) {
            const std::size_t b = start + k;
            if (b < 64) ch->free_lo &= ~(1ULL << b);
            else ch->free_hi &= ~(1ULL << (b - 64U));
        }
        ch->alloc_count += static_cast<std::uint32_t>(count);
    }

    static void set_free_range(ChunkHeader* ch, std::size_t start, std::size_t count) noexcept {
        for (std::size_t k = 0; k < count; ++k) {
            const std::size_t b = start + k;
            if (b < 64) ch->free_lo |= (1ULL << b);
            else ch->free_hi |= (1ULL << (b - 64U));
        }
        ch->alloc_count -= static_cast<std::uint32_t>(count);
    }

    static int find_free_run(const ChunkHeader* ch, std::size_t count) noexcept {
        if (count == 0 || count > kDataBlocksPerChunk) return -1;
        if (kDataBlocksPerChunk - ch->alloc_count < count) return -1;
        if (count == 1) {
            if (ch->free_lo != 0) return static_cast<int>(std::countr_zero(ch->free_lo));
            if (ch->free_hi != 0) return 64 + static_cast<int>(std::countr_zero(ch->free_hi));
            return -1;
        }
        std::size_t run = 0;
        std::size_t beg = kHeaderBlocks;
        for (std::size_t b = kHeaderBlocks; b < kBlocksPerChunk; ++b) {
            if (test_free_bit(ch, b)) {
                if (run == 0) beg = b;
                if (++run == count) return static_cast<int>(beg);
            } else {
                run = 0;
            }
        }
        return -1;
    }

    static void remove_from_vec(InternalVec<ChunkHeader*>& v, ChunkHeader* ch) noexcept {
        for (std::size_t i = 0; i < v.size(); ++i) {
            if (v[i] == ch) {
                v[i] = v.back();
                v.pop_back();
                return;
            }
        }
    }

    static void wp_signal_handler(int sig, siginfo_t* info, void* uctx) noexcept;
};

GlobalChunkPool& global_pool() noexcept {
    static GlobalChunkPool* pool = []() noexcept {
        void* mem = std::malloc(sizeof(GlobalChunkPool));
        if (!mem) std::abort();
        return ::new (mem) GlobalChunkPool();
    }();
    return *pool;
}

void GlobalChunkPool::wp_signal_handler(int sig, siginfo_t* info, void* uctx) noexcept {
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(info ? info->si_addr : nullptr);
    const std::uint64_t* bm   = g_chunk_bitmap_ptr.load(std::memory_order_acquire);
    if (addr != 0 && bm != nullptr) {
        const std::uintptr_t idx    = addr >> kChunkShift;
        bool                 in_map = false;
        if (idx < DCT8_CHUNK_BITMAP_BITS) {
            const std::uint64_t w = __atomic_load_n(&bm[idx >> 6], __ATOMIC_ACQUIRE);
            in_map                = ((w >> (idx & 63U)) & 1ULL) != 0;
        } else {
            in_map = global_pool().lookup_la57(addr & ~kChunkMask);
        }

        if (in_map) {
            ChunkLayout* cl = nullptr;
            const std::uint64_t* cbm = g_continuation_bitmap_ptr.load(std::memory_order_acquire);
            if (cbm != nullptr && idx < DCT8_CHUNK_BITMAP_BITS
                && ((__atomic_load_n(&cbm[idx >> 6], __ATOMIC_ACQUIRE) >> (idx & 63U)) & 1ULL) != 0ULL) {
                std::uintptr_t head_idx = idx;
                while (head_idx > 0
                       && ((__atomic_load_n(&cbm[head_idx >> 6], __ATOMIC_ACQUIRE) >> (head_idx & 63U)) & 1ULL) != 0ULL) {
                    --head_idx;
                }
                cl = reinterpret_cast<ChunkLayout*>(head_idx << kChunkShift);
            } else if (idx >= DCT8_CHUNK_BITMAP_BITS) {
                ChunkHeader* mhead = global_pool().find_multi_span_interior(addr);
                cl = mhead ? chunk_layout_from_addr(reinterpret_cast<std::uintptr_t>(mhead))
                           : chunk_layout_from_addr(addr);
            } else {
                cl = chunk_layout_from_addr(addr);
            }
            if (cl->header.magic == kChunkMagic) {
                if (cl->header.kind == kChunkNormal) {
                    const std::size_t bi = block_idx_from_addr(addr);
                    if (bi >= kHeaderBlocks) {
                        BlockMeta* m = &cl->metas[bi];
                        if (m->block_kind == kBlockSpanFollower && m->span_blocks > 0
                            && bi >= kHeaderBlocks + m->span_blocks) {
                            m = &cl->metas[bi - m->span_blocks];
                        }
                        const std::uint8_t st = m->wp_state.load(std::memory_order_acquire);
                        if (st == kWpMatureClean || st == kWpMatureDirty) {
                            const std::size_t nb =
                                (m->block_kind == kBlockSpanHead && m->span_blocks > 0) ? m->span_blocks : 1U;
                            ::mprotect(reinterpret_cast<void*>(m->block_addr), nb * kBlockSize,
                                       PROT_READ | PROT_WRITE);
                            for (std::size_t k = 0; k < nb; ++k) {
                                m[k].wp_state.store(kWpMatureDirty, std::memory_order_release);
                            }
                            g_wp_tripped_hints[m->owner_heap_id & (kWpHintBuckets - 1U)].store(
                                1U, std::memory_order_release);
                            return;
                        }
                    }
                } else if (cl->header.kind == kChunkLargeSpan) {
                    const std::uint8_t st = cl->header.large_wp_state.load(std::memory_order_acquire);
                    if (st == kWpMatureClean || st == kWpMatureDirty) {
                        const std::uintptr_t p0 = reinterpret_cast<std::uintptr_t>(cl) + kChunkHeaderBytes;
                        const std::size_t    sz = cl->header.mmap_bytes - kChunkHeaderBytes;
                        ::mprotect(reinterpret_cast<void*>(p0), sz, PROT_READ | PROT_WRITE);
                        cl->header.large_wp_state.store(kWpMatureDirty, std::memory_order_release);
                        g_wp_tripped_hints[cl->header.owner_heap_id & (kWpHintBuckets - 1U)].store(
                            1U, std::memory_order_release);
                        return;
                    }
                }
            }
        }
    }

    // Non-DCT8 fault: chain to previous handler, or restore SIG_DFL and re-raise!
    GlobalChunkPool& gp   = global_pool();
    struct sigaction* prev = (sig == SIGBUS) ? &gp.prev_sigbus : &gp.prev_sigsegv;
    if ((prev->sa_flags & SA_SIGINFO) != 0) {
        if (prev->sa_sigaction != nullptr) {
            prev->sa_sigaction(sig, info, uctx);
            return;
        }
    } else if (prev->sa_handler != SIG_DFL && prev->sa_handler != SIG_IGN && prev->sa_handler != nullptr) {
        prev->sa_handler(sig);
        return;
    }

    // Defect #3 fix: restore SIG_DFL and raise(sig) instead of std::_Exit!
    struct sigaction dfl{};
    dfl.sa_handler = SIG_DFL;
    sigemptyset(&dfl.sa_mask);
    dfl.sa_flags = 0;
    ::sigaction(sig, &dfl, nullptr);
    ::raise(sig);
}

void atfork_prepare() noexcept {
    GlobalChunkPool& gp = global_pool();
    gp.heaps_mtx.lock();
    for (dct8_heap* h : gp.live_heaps) {
        heap_atfork_prepare(h);
    }
    gp.pool_mtx.lock();
    gp.la57_mtx.lock();
    gp.multi_span_mtx.lock();
    gp.ledger_mtx.lock();
}

void atfork_parent() noexcept {
    GlobalChunkPool& gp = global_pool();
    gp.ledger_mtx.unlock();
    gp.multi_span_mtx.unlock();
    gp.la57_mtx.unlock();
    gp.pool_mtx.unlock();
    for (std::size_t i = gp.live_heaps.size(); i > 0; --i) {
        heap_atfork_parent(gp.live_heaps[i - 1U]);
    }
    gp.heaps_mtx.unlock();
}

void atfork_child() noexcept {
    GlobalChunkPool& gp = global_pool();
    gp.ledger_mtx.unlock();
    gp.multi_span_mtx.unlock();
    gp.la57_mtx.unlock();
    gp.pool_mtx.unlock();
    for (std::size_t i = gp.live_heaps.size(); i > 0; --i) {
        heap_atfork_child(gp.live_heaps[i - 1U]);
    }
    gp.heaps_mtx.unlock();
}

} // namespace

const std::uint64_t* global_chunk_bitmap() noexcept {
    const std::uint64_t* bm = g_chunk_bitmap_ptr.load(std::memory_order_acquire);
    if (DCT8_LIKELY(bm != nullptr)) return bm;
    return reinterpret_cast<const std::uint64_t*>(global_pool().bitmap);
}

const std::uint64_t* global_continuation_bitmap() noexcept {
    const std::uint64_t* cb = g_continuation_bitmap_ptr.load(std::memory_order_acquire);
    if (DCT8_LIKELY(cb != nullptr)) return cb;
    return reinterpret_cast<const std::uint64_t*>(global_pool().continuation_bitmap);
}

ChunkHeader* pool_resolve_continuation_head(std::uintptr_t addr) noexcept {
    return global_pool().resolve_continuation_head(addr);
}

std::uint32_t alloc_heap_id() noexcept {
    ensure_atfork_registered();
    std::uint32_t id = global_pool().next_hid.fetch_add(1U, std::memory_order_relaxed);
    if (id == 0) id = global_pool().next_hid.fetch_add(1U, std::memory_order_relaxed);
    return id;
}

void ensure_write_watch_installed() noexcept {
    GlobalChunkPool& gp = global_pool();
    std::call_once(gp.wp_once, [&gp]() noexcept {
        struct sigaction sa{};
        sa.sa_sigaction = &GlobalChunkPool::wp_signal_handler;
        sa.sa_flags     = SA_SIGINFO | SA_RESTART;
        sigemptyset(&sa.sa_mask);
        ::sigaction(SIGBUS, &sa, &gp.prev_sigbus);
        ::sigaction(SIGSEGV, &sa, &gp.prev_sigsegv);
    });
}

void ensure_atfork_registered() noexcept {
    GlobalChunkPool& gp = global_pool();
    std::call_once(gp.atfork_once, []() noexcept {
        ::pthread_atfork(&atfork_prepare, &atfork_parent, &atfork_child);
    });
}

BlockMeta* pool_alloc_blocks(std::uint32_t heap_id, std::size_t count_blocks) noexcept {
    if (count_blocks == 0 || count_blocks > kDataBlocksPerChunk) return nullptr;
    GlobalChunkPool&            gp = global_pool();
    std::lock_guard<std::mutex> lk(gp.pool_mtx);

    ChunkHeader* chosen = nullptr;
    int          beg    = -1;

    // 1. Search partial chunks (LIFO for cache locality).
    for (std::size_t i = gp.partial_chunks.size(); i > 0; --i) {
        ChunkHeader* ch = gp.partial_chunks[i - 1U];
        beg             = GlobalChunkPool::find_free_run(ch, count_blocks);
        if (beg >= 0) {
            chosen = ch;
            break;
        }
    }

    // 2. Pop from warm empty cache (16 MiB) -> discarded empty list -> fresh OS chunk.
    if (!chosen) {
        if (!gp.warm_empty_chunks.empty()) {
            chosen                = gp.warm_empty_chunks.back();
            gp.warm_empty_chunks.pop_back();
            chosen->in_warm_cache = 0;
        } else if (!gp.discarded_empty_chunks.empty()) {
            chosen                  = gp.discarded_empty_chunks.back();
            gp.discarded_empty_chunks.pop_back();
            chosen->in_discard_list = 0;
            chosen->pages_discarded = 0;
        } else {
            chosen = gp.reserve_fresh_normal_chunk_locked();
            if (!chosen) return nullptr;
        }
        beg = static_cast<int>(kHeaderBlocks);
        gp.partial_chunks.push_back(chosen);
    }

    GlobalChunkPool::clear_free_range(chosen, static_cast<std::size_t>(beg), count_blocks);
    if (chosen->alloc_count == kDataBlocksPerChunk) {
        GlobalChunkPool::remove_from_vec(gp.partial_chunks, chosen);
    }

    auto*      cl   = chunk_layout_from_addr(reinterpret_cast<std::uintptr_t>(chosen));
    BlockMeta* head = &cl->metas[beg];
    if (count_blocks == 1) {
        head->owner_heap_id = heap_id;
        head->block_kind    = kBlockStride;
        head->span_blocks   = 1;
        head->wp_state.store(kWpNursery, std::memory_order_relaxed);
        head->touched_epoch.store(0, std::memory_order_relaxed);
        head->needs_finalize.store(0, std::memory_order_relaxed);
        head->pinned.store(0, std::memory_order_relaxed);
        head->work_state.store(kWorkIdle, std::memory_order_relaxed);
        head->manual_state.store(0, std::memory_order_relaxed);
        head->manual_ledger = nullptr;
        head->in_heap_list  = 0;
    } else {
        for (std::size_t k = 0; k < count_blocks; ++k) {
            BlockMeta& m      = cl->metas[static_cast<std::size_t>(beg) + k];
            m.owner_heap_id   = heap_id;
            m.block_kind      = (k == 0) ? kBlockSpanHead : kBlockSpanFollower;
            m.span_blocks     = static_cast<std::uint8_t>((k == 0) ? count_blocks : k);
            m.capacity        = (k == 0) ? 1 : 0;
            m.wp_state.store(kWpNursery, std::memory_order_relaxed);
            m.touched_epoch.store(0, std::memory_order_relaxed);
            m.needs_finalize.store(0, std::memory_order_relaxed);
            m.pinned.store(0, std::memory_order_relaxed);
            m.work_state.store(kWorkIdle, std::memory_order_relaxed);
            m.manual_state.store(0, std::memory_order_relaxed);
            m.manual_ledger   = nullptr;
            m.in_heap_list    = 0;
        }
    }
    return head;
}

std::size_t pool_alloc_block_batch(std::uint32_t heap_id, BlockMeta** out, std::size_t max_count) noexcept {
    if (!out || max_count == 0) return 0;
    GlobalChunkPool& gp  = global_pool();
    std::size_t      got = 0;

    // Hold pool_mtx ONLY while claiming chunk bitmap bits; initialize BlockMeta outside the lock!
    {
        std::lock_guard<std::mutex> lk(gp.pool_mtx);
        while (got < max_count) {
            ChunkHeader* chosen = nullptr;
            if (!gp.partial_chunks.empty()) {
                chosen = gp.partial_chunks.back();
            } else if (!gp.warm_empty_chunks.empty()) {
                chosen                = gp.warm_empty_chunks.back();
                gp.warm_empty_chunks.pop_back();
                chosen->in_warm_cache = 0;
                gp.partial_chunks.push_back(chosen);
            } else if (!gp.discarded_empty_chunks.empty()) {
                chosen                  = gp.discarded_empty_chunks.back();
                gp.discarded_empty_chunks.pop_back();
                chosen->in_discard_list = 0;
                chosen->pages_discarded = 0;
                gp.partial_chunks.push_back(chosen);
            } else {
                chosen = gp.reserve_fresh_normal_chunk_locked();
                if (!chosen) break;
                gp.partial_chunks.push_back(chosen);
            }

            auto* cl = chunk_layout_from_addr(reinterpret_cast<std::uintptr_t>(chosen));
            while (got < max_count) {
                int beg = -1;
                if (chosen->free_lo != 0ULL) {
                    beg = static_cast<int>(std::countr_zero(chosen->free_lo));
                    chosen->free_lo &= ~(1ULL << beg);
                } else if (chosen->free_hi != 0ULL) {
                    const int hb = static_cast<int>(std::countr_zero(chosen->free_hi));
                    chosen->free_hi &= ~(1ULL << hb);
                    beg = 64 + hb;
                } else {
                    break;
                }
                ++chosen->alloc_count;
                out[got++] = &cl->metas[beg];
            }
            if (chosen->alloc_count == kDataBlocksPerChunk) {
                GlobalChunkPool::remove_from_vec(gp.partial_chunks, chosen);
            }
        }
    }

    for (std::size_t i = 0; i < got; ++i) {
        BlockMeta* m      = out[i];
        m->owner_heap_id  = heap_id;
        m->block_kind     = kBlockStride;
        m->span_blocks    = 1;
        m->wp_state.store(kWpNursery, std::memory_order_relaxed);
        m->touched_epoch.store(0, std::memory_order_relaxed);
        m->needs_finalize.store(0, std::memory_order_relaxed);
        m->pinned.store(0, std::memory_order_relaxed);
        m->work_state.store(kWorkIdle, std::memory_order_relaxed);
        m->manual_state.store(0, std::memory_order_relaxed);
        m->manual_ledger  = nullptr;
        m->in_heap_list   = 0;
    }
    return got;
}

void pool_free_block_list(BlockMeta* const* blocks, std::size_t count, bool clear_cards) noexcept {
    if (!blocks || count == 0) return;
    for (std::size_t i = 0; i < count; ++i) {
        BlockMeta* m = blocks[i];
        if (!m) continue;
        const std::uintptr_t blk_addr = m->block_addr;
        ChunkLayout*         cl       = chunk_layout_from_addr(blk_addr);
        const std::size_t    bi       = block_idx_from_addr(blk_addr);
        if (bi < kHeaderBlocks || bi >= kBlocksPerChunk) continue;
        if (m->wp_state.load(std::memory_order_relaxed) == kWpMatureClean) {
            os_vm_protect(reinterpret_cast<void*>(blk_addr), kBlockSize, /*writable=*/true);
        }
        m->owner_heap_id = 0;
        m->block_kind    = kBlockFree;
        m->capacity      = 0;
        m->live_slots    = 0;
        m->span_blocks   = 0;
        m->reclaim_mode  = DCT8_RECLAIM_TRACED;
        m->finalize_fn   = nullptr;
        m->trace_fn      = nullptr;
        m->owner_slot    = nullptr;
        m->eden_slot.store(nullptr, std::memory_order_relaxed);
        m->manual_ledger = nullptr;
        m->in_heap_list  = 0;
        m->wp_state.store(kWpNursery, std::memory_order_relaxed);
        m->touched_epoch.store(0, std::memory_order_relaxed);
        m->needs_finalize.store(0, std::memory_order_relaxed);
        m->pinned.store(0, std::memory_order_relaxed);
        m->manual_state.store(0, std::memory_order_relaxed);
        if (clear_cards) {
            std::memset(&cl->cards[bi * kCardsPerBlock], 0, kCardsPerBlock);
        }
    }

    GlobalChunkPool& gp = global_pool();
    ChunkHeader*     stack_discard[16];
    std::size_t      stack_discard_cnt = 0;
    InternalVec<ChunkHeader*> heap_discard;
    {
        std::lock_guard<std::mutex> lk(gp.pool_mtx);
        for (std::size_t i = 0; i < count; ++i) {
            BlockMeta* m = blocks[i];
            if (!m) continue;
            const std::uintptr_t blk_addr = m->block_addr;
            ChunkLayout*         cl       = chunk_layout_from_addr(blk_addr);
            const std::size_t    bi       = block_idx_from_addr(blk_addr);
            if (bi < kHeaderBlocks || bi >= kBlocksPerChunk) continue;
            ChunkHeader* ch       = &cl->header;
            const bool   was_full = (ch->alloc_count == kDataBlocksPerChunk);
            GlobalChunkPool::set_free_range(ch, bi, 1U);
            if (ch->alloc_count == 0) {
                if (!was_full) GlobalChunkPool::remove_from_vec(gp.partial_chunks, ch);
                if (gp.warm_empty_chunks.size() < kWarmEmptyChunks) {
                    ch->in_warm_cache = 1;
                    gp.warm_empty_chunks.push_back(ch);
                } else if (stack_discard_cnt < 16) {
                    stack_discard[stack_discard_cnt++] = ch;
                } else {
                    heap_discard.push_back(ch);
                }
            } else if (was_full) {
                gp.partial_chunks.push_back(ch);
            }
        }
    }

    // Issue madvise RSS return OUTSIDE pool_mtx so allocating threads never stall on kernel VM locks.
    if (stack_discard_cnt > 0 || !heap_discard.empty()) {
        auto discard_one = [](ChunkHeader* ch) noexcept {
            const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(ch) & ~kChunkMask;
            os_vm_discard_pages(reinterpret_cast<void*>(base + kChunkHeaderBytes), kMaxSpanBytes);
            ch->pages_discarded = 1;
            ch->in_discard_list = 1;
        };
        for (std::size_t i = 0; i < stack_discard_cnt; ++i) discard_one(stack_discard[i]);
        for (ChunkHeader* ch : heap_discard) discard_one(ch);

        std::lock_guard<std::mutex> lk(gp.pool_mtx);
        for (std::size_t i = 0; i < stack_discard_cnt; ++i) gp.discarded_empty_chunks.push_back(stack_discard[i]);
        for (ChunkHeader* ch : heap_discard) gp.discarded_empty_chunks.push_back(ch);
    }
}

void pool_free_blocks(BlockMeta* head, std::size_t count_blocks, bool clear_cards) noexcept {
    if (!head || count_blocks == 0) return;
    const std::uintptr_t blk_addr = head->block_addr;
    ChunkLayout*         cl       = chunk_layout_from_addr(blk_addr);
    const std::size_t    beg      = block_idx_from_addr(blk_addr);
    if (beg < kHeaderBlocks || beg + count_blocks > kBlocksPerChunk) return;

    // Reset metadata & discard cards before returning blocks to chunk bitmap.
    for (std::size_t k = 0; k < count_blocks; ++k) {
        BlockMeta& m = cl->metas[beg + k];
        if (m.wp_state.load(std::memory_order_relaxed) == kWpMatureClean) {
            os_vm_protect(reinterpret_cast<void*>(m.block_addr), kBlockSize, /*writable=*/true);
        }
        m.owner_heap_id = 0;
        m.block_kind    = kBlockFree;
        m.capacity      = 0;
        m.live_slots    = 0;
        m.span_blocks   = 0;
        m.reclaim_mode  = DCT8_RECLAIM_TRACED;
        m.finalize_fn   = nullptr;
        m.trace_fn      = nullptr;
        m.owner_slot    = nullptr;
        m.eden_slot.store(nullptr, std::memory_order_relaxed);
        m.manual_ledger = nullptr;
        m.in_heap_list  = 0;
        m.wp_state.store(kWpNursery, std::memory_order_relaxed);
        m.touched_epoch.store(0, std::memory_order_relaxed);
        m.needs_finalize.store(0, std::memory_order_relaxed);
        m.pinned.store(0, std::memory_order_relaxed);
        m.manual_state.store(0, std::memory_order_relaxed);
        if (clear_cards) {
            std::memset(&cl->cards[(beg + k) * kCardsPerBlock], 0, kCardsPerBlock);
        }
    }

    // Coalesced Tier 3 spans (>= 64 KiB) return physical RSS immediately via madvise.
    if (count_blocks >= 2) {
        os_vm_discard_pages(reinterpret_cast<void*>(blk_addr), count_blocks * kBlockSize);
    }

    GlobalChunkPool& gp         = global_pool();
    ChunkHeader*     to_discard = nullptr;
    {
        std::lock_guard<std::mutex> lk(gp.pool_mtx);
        ChunkHeader*                ch       = &cl->header;
        const bool                  was_full = (ch->alloc_count == kDataBlocksPerChunk);
        GlobalChunkPool::set_free_range(ch, beg, count_blocks);

        if (ch->alloc_count == 0) {
            if (!was_full) {
                GlobalChunkPool::remove_from_vec(gp.partial_chunks, ch);
            }
            if (gp.warm_empty_chunks.size() < kWarmEmptyChunks) {
                ch->in_warm_cache = 1;
                gp.warm_empty_chunks.push_back(ch);
            } else {
                to_discard = ch;
            }
        } else if (was_full) {
            gp.partial_chunks.push_back(ch);
        }
    }

    if (to_discard != nullptr) {
        // Return 96.1% physical RSS to OS outside pool_mtx without munmap ABA races!
        os_vm_discard_pages(reinterpret_cast<void*>(reinterpret_cast<std::uintptr_t>(cl) + kChunkHeaderBytes),
                            kMaxSpanBytes);
        to_discard->pages_discarded = 1;
        to_discard->in_discard_list = 1;
        std::lock_guard<std::mutex> lk(gp.pool_mtx);
        gp.discarded_empty_chunks.push_back(to_discard);
    }
}

ChunkHeader* pool_alloc_large_span(std::uint32_t heap_id,
                                   std::size_t   payload_bytes,
                                   std::size_t   align) noexcept {
    const std::size_t eff_align = std::max<std::size_t>(align < 16U ? 16U : align, 16U);
    const std::size_t payload_off = align_up(kChunkHeaderBytes, eff_align);
    if (payload_bytes > (static_cast<std::size_t>(-1) - payload_off - kChunkSize)) return nullptr;
    const std::size_t total_bytes = align_up(payload_off + payload_bytes, kChunkSize);
    const std::size_t span_chunks = total_bytes >> kChunkShift;

    void* p = os_vm_reserve_aligned(total_bytes, kChunkSize, /*noreserve=*/true);
    if (!p) return nullptr;

    const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(p);
    auto*                cl   = reinterpret_cast<ChunkLayout*>(base);
    ChunkHeader*         ch   = &cl->header;
    ch->magic                 = kChunkMagic;
    ch->kind                  = kChunkLargeSpan;
    ch->pages_discarded       = 0;
    ch->owner_heap_id         = heap_id;
    ch->span_chunks           = static_cast<std::uint32_t>(span_chunks);
    ch->mmap_bytes            = total_bytes;
    ch->large_payload_addr    = base + payload_off;
    ch->large_payload_bytes   = payload_bytes;
    ch->large_marked_epoch.store(0, std::memory_order_relaxed);
    ch->large_wp_state.store(kWpNursery, std::memory_order_relaxed);
    ch->large_needs_finalize.store(0, std::memory_order_relaxed);
    ch->large_manual_state.store(0, std::memory_order_relaxed);
    ch->large_manual_ledger   = nullptr;
    ch->large_eden_slot.store(nullptr, std::memory_order_relaxed);

    GlobalChunkPool& gp = global_pool();
    // Publish continuation_bitmap bits for [B + 4 MiB .. B + span_size) BEFORE publishing chunk_bitmap!
    for (std::size_t k = 1; k < span_chunks; ++k) {
        gp.set_continuation_bit(base + k * kChunkSize);
    }
    if (span_chunks > 1) {
        if (!gp.register_multi_span(ch, base, base + total_bytes)) {
            for (std::size_t k = 1; k < span_chunks; ++k) {
                gp.clear_continuation_bit(base + k * kChunkSize);
            }
            os_vm_release(p, total_bytes);
            return nullptr;
        }
    }
    for (std::size_t k = 0; k < span_chunks; ++k) {
        if (!gp.set_chunk_bit(base + k * kChunkSize)) {
            for (std::size_t j = 0; j < k; ++j) {
                gp.clear_chunk_bit(base + j * kChunkSize);
            }
            if (span_chunks > 1) {
                gp.unregister_multi_span(ch);
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);
            for (std::size_t j = 1; j < span_chunks; ++j) {
                gp.clear_continuation_bit(base + j * kChunkSize);
            }
            os_vm_release(p, total_bytes);
            return nullptr;
        }
    }
    return ch;
}

void pool_free_large_span(ChunkHeader* ch) noexcept {
    if (!ch || ch->kind != kChunkLargeSpan) return;
    const std::uintptr_t base        = reinterpret_cast<std::uintptr_t>(ch) & ~kChunkMask;
    const std::size_t    mmap_bytes  = ch->mmap_bytes;
    const std::uint32_t  span_chunks = ch->span_chunks;

    GlobalChunkPool& gp = global_pool();
    for (std::size_t k = 0; k < span_chunks; ++k) {
        gp.clear_chunk_bit(base + k * kChunkSize);
    }
    if (span_chunks > 1) {
        gp.unregister_multi_span(ch);
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    for (std::size_t k = 1; k < span_chunks; ++k) {
        gp.clear_continuation_bit(base + k * kChunkSize);
    }
    os_vm_discard_pages(reinterpret_cast<void*>(base), mmap_bytes);
    os_vm_release(reinterpret_cast<void*>(base), mmap_bytes);
}

ChunkHeader* pool_find_large_span_interior(std::uintptr_t addr) noexcept {
    return global_pool().find_multi_span_interior(addr);
}

void pool_register_heap(dct8_heap* heap) noexcept {
    GlobalChunkPool&            gp = global_pool();
    std::lock_guard<std::mutex> lk(gp.heaps_mtx);
    gp.live_heaps.push_back(heap);
}

void pool_unregister_heap(dct8_heap* heap) noexcept {
    GlobalChunkPool&            gp = global_pool();
    std::lock_guard<std::mutex> lk(gp.heaps_mtx);
    for (std::size_t i = 0; i < gp.live_heaps.size(); ++i) {
        if (gp.live_heaps[i] == heap) {
            gp.live_heaps[i] = gp.live_heaps.back();
            gp.live_heaps.pop_back();
            return;
        }
    }
}

// ----------------------------------------------------------------------------
// Lock-Free Refcounted ManualLedger & Lock-Free MANUAL Block Reclamation
// ----------------------------------------------------------------------------
ManualLedger* alloc_manual_ledger() noexcept {
    void* mem = nullptr;
    if (::posix_memalign(&mem, alignof(ManualLedger), sizeof(ManualLedger)) != 0 || !mem) std::abort();
    return ::new (mem) ManualLedger{};
}

void orphan_manual_ledger(ManualLedger* ledger) noexcept {
    if (!ledger) return;
    GlobalChunkPool&            gp = global_pool();
    std::lock_guard<std::mutex> lk(gp.ledger_mtx);
    if (ledger->orphaned.exchange(1U, std::memory_order_acq_rel) == 0U) {
        ledger->next_orphaned    = gp.orphaned_ledgers_head;
        gp.orphaned_ledgers_head = ledger;
    }
}

void release_manual_ledger(ManualLedger* ledger) noexcept {
    if (!ledger) return;
    if (ledger->active_refs.fetch_sub(1U, std::memory_order_acq_rel) == 1U) {
        if (ledger->orphaned.load(std::memory_order_acquire) != 0U) {
            GlobalChunkPool&            gp = global_pool();
            std::lock_guard<std::mutex> lk(gp.ledger_mtx);
            ManualLedger**              pp = &gp.orphaned_ledgers_head;
            while (*pp != nullptr) {
                if (*pp == ledger) {
                    *pp = ledger->next_orphaned;
                    break;
                }
                pp = &(*pp)->next_orphaned;
            }
        }
        ledger->~ManualLedger();
        std::free(ledger);
    }
}

std::uint64_t read_orphaned_manual_bytes() noexcept {
    GlobalChunkPool&            gp = global_pool();
    std::lock_guard<std::mutex> lk(gp.ledger_mtx);
    std::uint64_t               total = 0;
    for (ManualLedger* l = gp.orphaned_ledgers_head; l != nullptr; l = l->next_orphaned) {
        const std::int64_t v = l->live_bytes.load(std::memory_order_relaxed);
        if (v > 0) total += static_cast<std::uint64_t>(v);
    }
    return total;
}

void retire_manual_block(BlockMeta* m, std::uint32_t alloc_count, bool orphaned) noexcept {
    if (!m || m->reclaim_mode != DCT8_RECLAIM_MANUAL) return;
    ManualLedger* ledger = m->manual_ledger;
    if (ledger && alloc_count > 0) {
        ledger->live_bytes.fetch_add(
            static_cast<std::int64_t>(alloc_count) * static_cast<std::int64_t>(m->byte_stride),
            std::memory_order_relaxed);
    }

    std::uint64_t cur = m->manual_state.load(std::memory_order_acquire);
    for (;;) {
        if ((cur & kManualRetired) != 0) return; // Already retired (e.g. by fork child)
        std::uint64_t next = cur | (static_cast<std::uint64_t>(alloc_count) << kManualAllocShift) | kManualRetired;
        if (orphaned) next |= kManualOrphaned;
        const std::uint32_t freed = static_cast<std::uint32_t>(cur & kManualFreedMask);
        const bool          reclaim_now = (freed >= alloc_count);
        if (reclaim_now) next |= kManualReclaimed;
        if (m->manual_state.compare_exchange_weak(cur, next, std::memory_order_acq_rel, std::memory_order_acquire)) {
            if (reclaim_now) {
                const std::size_t nblks = (m->block_kind == kBlockSpanHead && m->span_blocks > 0) ? m->span_blocks : 1U;
                pool_free_blocks(m, nblks, /*clear_cards=*/false);
                release_manual_ledger(ledger);
            }
            return;
        }
    }
}

void reclaim_manual_large_span(ChunkHeader* ch) noexcept {
    if (!ch || ch->kind != kChunkLargeSpan || ch->large_reclaim_mode != DCT8_RECLAIM_MANUAL) return;
    const std::uint64_t prev = ch->large_manual_state.fetch_or(kManualReclaimed, std::memory_order_acq_rel);
    if ((prev & kManualReclaimed) != 0) return;
    ManualLedger* ledger = ch->large_manual_ledger;
    if (ledger) {
        ledger->live_bytes.fetch_sub(static_cast<std::int64_t>(ch->large_payload_bytes), std::memory_order_relaxed);
    }
    pool_free_large_span(ch);
    release_manual_ledger(ledger);
}

} // namespace dct8::detail

extern "C" {

uint8_t dct8_in_managed_pool_slow(const void* ptr) {
    if (!ptr) return 0U;
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(ptr);
    if ((addr >> dct8::detail::kChunkShift) >= DCT8_CHUNK_BITMAP_BITS) {
        if (dct8::detail::global_pool().lookup_la57(addr & ~dct8::detail::kChunkMask)) return 1U;
    }
    if (dct8::detail::g_has_multi_chunk_spans.load(std::memory_order_acquire) != 0U) {
        if (dct8::detail::pool_find_large_span_interior(addr) != nullptr) return 1U;
    }
    return 0U;
}

uint8_t dct8_in_managed_pool(const void* ptr) {
    if (!ptr) return 0U;
    const std::uint64_t* bm = dct8::detail::g_chunk_bitmap_ptr.load(std::memory_order_acquire);
    if (DCT8_UNLIKELY(!bm)) return 0U;
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(ptr);
    const std::uintptr_t idx  = addr >> dct8::detail::kChunkShift;
    if (DCT8_UNLIKELY(idx >= DCT8_CHUNK_BITMAP_BITS)) {
        return dct8_in_managed_pool_slow(ptr);
    }
    const std::uint64_t word = __atomic_load_n(&bm[idx >> 6], __ATOMIC_ACQUIRE);
    if (((word >> (idx & 63U)) & 1ULL) != 0ULL) return 1U;
    if (DCT8_UNLIKELY(dct8::detail::g_has_multi_chunk_spans.load(std::memory_order_acquire) != 0U)) {
        return dct8::detail::pool_find_large_span_interior(addr) != nullptr ? 1U : 0U;
    }
    return 0U;
}

void dct8_manual_free(void* ptr) {
    if (!ptr) return;
    if (!dct8_in_managed_pool(ptr)) return;

    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(ptr);
    if (dct8::detail::ChunkHeader* cont_head = dct8::detail::pool_resolve_continuation_head(addr)) {
        if (cont_head->large_reclaim_mode == DCT8_RECLAIM_MANUAL
            && addr >= cont_head->large_payload_addr
            && addr < cont_head->large_payload_addr + cont_head->large_payload_bytes) {
            dct8::detail::reclaim_manual_large_span(cont_head);
        }
        return;
    }

    auto* cl = dct8::detail::chunk_layout_from_addr(addr);
    if (cl->header.magic != dct8::detail::kChunkMagic) return;
    if (cl->header.kind == dct8::detail::kChunkLargeSpan) {
        if (cl->header.large_reclaim_mode == DCT8_RECLAIM_MANUAL
            && addr >= cl->header.large_payload_addr
            && addr < cl->header.large_payload_addr + cl->header.large_payload_bytes) {
            dct8::detail::reclaim_manual_large_span(&cl->header);
        }
        return;
    }

    if (cl->header.kind != dct8::detail::kChunkNormal) return;
    const std::size_t bi = dct8::detail::block_idx_from_addr(addr);
    if (bi < dct8::detail::kHeaderBlocks) return; // Reject < 160 KiB header!

    dct8::detail::BlockMeta* m = &cl->metas[bi];
    if (m->block_kind == dct8::detail::kBlockSpanFollower && m->span_blocks > 0
        && bi >= dct8::detail::kHeaderBlocks + m->span_blocks) {
        m = &cl->metas[bi - m->span_blocks];
    }
    if (m->block_kind == dct8::detail::kBlockFree || m->reclaim_mode != DCT8_RECLAIM_MANUAL) return;

    // Never dereference owner_heap! Update refcounted ledger and single 64-bit manual_state atomically.
    dct8::detail::ManualLedger* ledger = m->manual_ledger;
    const std::size_t           obj_bytes =
        (m->block_kind == dct8::detail::kBlockSpanHead) ? m->span_payload_bytes : m->byte_stride;
    if (ledger) {
        ledger->live_bytes.fetch_sub(static_cast<std::int64_t>(obj_bytes), std::memory_order_relaxed);
    }

    const std::uint64_t prev = m->manual_state.fetch_add(1ULL, std::memory_order_acq_rel);
    const std::uint64_t cur  = prev + 1ULL;
    if ((cur & dct8::detail::kManualRetired) != 0ULL) {
        const std::uint32_t freed = static_cast<std::uint32_t>(cur & dct8::detail::kManualFreedMask);
        const std::uint32_t alloc = static_cast<std::uint32_t>((cur >> dct8::detail::kManualAllocShift) & 0xFFFFU);
        if (freed >= alloc) {
            const std::uint64_t claimed =
                m->manual_state.fetch_or(dct8::detail::kManualReclaimed, std::memory_order_acq_rel);
            if ((claimed & dct8::detail::kManualReclaimed) == 0ULL) {
                const std::size_t nblks =
                    (m->block_kind == dct8::detail::kBlockSpanHead && m->span_blocks > 0) ? m->span_blocks : 1U;
                dct8::detail::pool_free_blocks(m, nblks, /*clear_cards=*/false);
                dct8::detail::release_manual_ledger(ledger);
            }
        }
    }
}

void dct8_mark_block_finalizable(const void* ptr) {
    if (!ptr) return;
    if (!dct8_in_managed_pool(ptr)) return;

    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(ptr);
    if (dct8::detail::ChunkHeader* cont_head = dct8::detail::pool_resolve_continuation_head(addr)) {
        if (cont_head->large_reclaim_mode == DCT8_RECLAIM_TRACED_LAZY_FIN) {
            cont_head->large_needs_finalize.store(1U, std::memory_order_release);
        }
        return;
    }

    auto* cl = dct8::detail::chunk_layout_from_addr(addr);
    if (cl->header.magic != dct8::detail::kChunkMagic) return;
    if (cl->header.kind == dct8::detail::kChunkLargeSpan) {
        if (cl->header.large_reclaim_mode == DCT8_RECLAIM_TRACED_LAZY_FIN) {
            cl->header.large_needs_finalize.store(1U, std::memory_order_release);
        }
        return;
    }
    if (cl->header.kind != dct8::detail::kChunkNormal) return;
    const std::size_t bi = dct8::detail::block_idx_from_addr(addr);
    if (bi < dct8::detail::kHeaderBlocks) return;

    dct8::detail::BlockMeta* m = &cl->metas[bi];
    if (m->block_kind == dct8::detail::kBlockSpanFollower && m->span_blocks > 0
        && bi >= dct8::detail::kHeaderBlocks + m->span_blocks) {
        m = &cl->metas[bi - m->span_blocks];
    }
    if (m->reclaim_mode == DCT8_RECLAIM_TRACED_LAZY_FIN) {
        m->needs_finalize.store(1U, std::memory_order_release);
    }
}

} // extern "C"
