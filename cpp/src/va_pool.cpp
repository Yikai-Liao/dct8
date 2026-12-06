// SPDX-License-Identifier: MIT
// Unbounded 4 MiB Self-Describing Aligned Chunk Pool, 8 MiB chunk_bitmap + Lock-Free CAS
// 2-Level ChunkRadix (57-bit LA57 VA), SC Reader-Epoch Drain (Formal Bug #4), Lock-Free MANUAL
// Block Reclamation, & POSIX fork() Safety.
#include "internal.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstring>
#include <mutex>
#include <pthread.h>
#include <sched.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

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

inline void cpu_yield_hint() noexcept {
#if defined(__aarch64__) || defined(_M_ARM64)
    asm volatile("yield");
#elif defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#else
    ::sched_yield();
#endif
}

} // namespace

const std::array<std::uint32_t, kMaxMediumWords + 1> kRecip24 = make_recip24_table();

// ----------------------------------------------------------------------------
// Global Process-Wide State (Never Moves Once Initialized)
// ----------------------------------------------------------------------------
std::atomic<const std::uint64_t*>        g_chunk_bitmap_ptr{nullptr};
std::atomic<std::atomic<ChunkRadixL2*>*> g_radix_l1_ptr{nullptr};
alignas(64) std::uint32_t                g_has_multi_chunk_spans_raw = 0;
std::atomic<std::uint64_t>               g_large_span_state{0};
std::atomic<std::uint32_t>               g_active_heap_count{0};
ReaderEpochShard                         g_large_span_readers[READER_EPOCH_SHARDS]{};

namespace {

inline constexpr std::size_t CHUNK_RADIX_L1_BYTES = CHUNK_RADIX_L1_ENTRIES * sizeof(std::atomic<ChunkRadixL2*>);
inline constexpr std::size_t CHUNK_RADIX_L2_BYTES = sizeof(ChunkRadixL2);

struct SuperSlab {
    std::uintptr_t next_chunk = 0;
    std::size_t    remaining  = 0;
};

struct GlobalChunkPool {
    std::atomic<std::uint64_t>*    bitmap   = nullptr;
    std::atomic<ChunkRadixL2*>*    radix_l1 = nullptr;
    std::atomic<std::uint32_t>     next_hid{1};

    std::mutex                     pool_mtx;
    InternalVec<ChunkHeader*>      partial_chunks;
    InternalVec<ChunkHeader*>      warm_empty_chunks;
    InternalVec<ChunkHeader*>      discarded_empty_chunks;
    SuperSlab                      super_slab{};
    std::size_t                    total_chunks_allocated = 0;

    std::mutex                     ledger_mtx;
    ManualLedger*                  orphaned_ledgers_head = nullptr;

    std::mutex                     heaps_mtx;
    InternalVec<dct8_heap*>        live_heaps;

    std::once_flag                 atfork_once;

    GlobalChunkPool() noexcept {
        void* bm = os_vm_reserve(kChunkBitmapBytes, /*noreserve=*/true);
        void* l1 = os_vm_reserve(CHUNK_RADIX_L1_BYTES, /*noreserve=*/true);
        if (!bm || !l1) std::abort();
        bitmap   = static_cast<std::atomic<std::uint64_t>*>(bm);
        radix_l1 = static_cast<std::atomic<ChunkRadixL2*>*>(l1);
        g_radix_l1_ptr.store(radix_l1, std::memory_order_release);
        g_chunk_bitmap_ptr.store(reinterpret_cast<const std::uint64_t*>(bm), std::memory_order_release);
    }

    ~GlobalChunkPool() = default;

    ChunkRadixL2* ensure_radix_l2(std::uintptr_t i1) noexcept {
        ChunkRadixL2* cur = radix_l1[i1].load(std::memory_order_acquire);
        if (DCT8_LIKELY(cur != nullptr)) return cur;
        void* mem = os_vm_reserve(CHUNK_RADIX_L2_BYTES, /*noreserve=*/true);
        if (!mem) return nullptr;
        auto*         fresh    = static_cast<ChunkRadixL2*>(mem);
        ChunkRadixL2* expected = nullptr;
        if (radix_l1[i1].compare_exchange_strong(expected, fresh, std::memory_order_acq_rel,
                                                 std::memory_order_acquire)) {
            return fresh;
        }
        os_vm_release(mem, CHUNK_RADIX_L2_BYTES);
        return expected;
    }

    bool radix_set_range(std::uintptr_t base, std::size_t span_chunks, ChunkHeader* head) noexcept {
        for (std::size_t k = 0; k < span_chunks; ++k) {
            const std::uintptr_t idx = (base >> kChunkShift) + k;
            if (DCT8_UNLIKELY(idx >= (std::uintptr_t{1} << CHUNK_RADIX_INDEX_BITS))) {
                radix_clear_range(base, k);
                return false;
            }
            ChunkRadixL2* l2 = ensure_radix_l2(idx >> CHUNK_RADIX_L2_BITS);
            if (DCT8_UNLIKELY(!l2)) {
                radix_clear_range(base, k);
                return false;
            }
            l2->entries[idx & CHUNK_RADIX_L2_MASK].store(head, std::memory_order_release);
        }
        return true;
    }

    void radix_clear_range(std::uintptr_t base, std::size_t span_chunks) noexcept {
        for (std::size_t k = 0; k < span_chunks; ++k) {
            const std::uintptr_t idx = (base >> kChunkShift) + k;
            if (DCT8_UNLIKELY(idx >= (std::uintptr_t{1} << CHUNK_RADIX_INDEX_BITS))) continue;
            ChunkRadixL2* l2 = radix_l1[idx >> CHUNK_RADIX_L2_BITS].load(std::memory_order_acquire);
            if (l2 != nullptr) {
                l2->entries[idx & CHUNK_RADIX_L2_MASK].store(nullptr, std::memory_order_release);
            }
        }
    }

    void set_chunk_bitmap_bit(std::uintptr_t chunk_base) noexcept {
        const std::uintptr_t idx = chunk_base >> kChunkShift;
        if (DCT8_LIKELY(idx < DCT8_CHUNK_BITMAP_BITS)) {
            bitmap[idx >> 6].fetch_or(1ULL << (idx & 63U), std::memory_order_seq_cst);
        }
    }

    void clear_chunk_bitmap_bit(std::uintptr_t chunk_base) noexcept {
        const std::uintptr_t idx = chunk_base >> kChunkShift;
        if (DCT8_LIKELY(idx < DCT8_CHUNK_BITMAP_BITS)) {
            bitmap[idx >> 6].fetch_and(~(1ULL << (idx & 63U)), std::memory_order_seq_cst);
        }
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

        auto*        cl     = reinterpret_cast<ChunkLayout*>(chunk_addr);
        ChunkHeader* ch     = &cl->header;
        ch->magic           = kChunkMagic;
        ch->kind            = kChunkNormal;
        ch->pages_discarded = 0;
        ch->in_warm_cache   = 0;
        ch->in_discard_list = 0;
        ch->owner_heap_id   = 0;
        ch->span_chunks     = 1;
        ch->mmap_bytes      = kChunkSize;
        ch->free_lo         = (~0ULL << kHeaderBlocks); // blocks 5..63 free
        ch->free_hi         = ~0ULL;                    // blocks 64..127 free
        ch->alloc_count     = 0;
        for (std::size_t b = kHeaderBlocks; b < kBlocksPerChunk; ++b) {
            BlockMeta& m       = cl->metas[b];
            m.block_addr       = chunk_addr + (b << kBlockShift);
            m.span_bytes       = 0;
            m.owner_heap_id.store(0, std::memory_order_relaxed);
            m.recip24          = 0;
            m.block_kind.store(kBlockFree, std::memory_order_relaxed);
            m.capacity         = 0;
            m.wp_state         = kWpNursery;
            m.touched_epoch    = 0;
            m.in_mark_queue    = 0;
            m.needs_lazy_sweep    = 0;
            m.mark_clean          = 1;
            m.alloc_bits_deferred = 0;
            m.used_alloc_words    = 0;
            m.needs_finalize.store(0, std::memory_order_relaxed);
            m.manual_state.store(0, std::memory_order_relaxed);
        }
        // Publish ChunkRadix entry BEFORE marking chunk_bitmap bit visible!
        if (!radix_set_range(chunk_addr, 1U, ch)) {
            ch->magic = 0;
            os_vm_discard_pages(reinterpret_cast<void*>(chunk_addr), kChunkSize);
            return nullptr;
        }
        set_chunk_bitmap_bit(chunk_addr);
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
};

GlobalChunkPool& global_pool() noexcept {
    static GlobalChunkPool* pool = []() noexcept {
        void* mem = std::malloc(sizeof(GlobalChunkPool));
        if (!mem) std::abort();
        return ::new (mem) GlobalChunkPool();
    }();
    return *pool;
}

void reset_block_meta_free(BlockMeta& m) noexcept {
    m.owner_heap_id.store(0, std::memory_order_release);
    m.block_kind.store(kBlockFree, std::memory_order_release);
    m.span_bytes       = 0;
    m.recip24          = 0;
    m.capacity         = 0;
    m.live_slots       = 0;
    m.span_blocks      = 0;
    m.reclaim_mode     = DCT8_RECLAIM_TRACED;
    m.finalize_fn      = nullptr;
    m.trace_fn         = nullptr;
    m.manual_ledger    = nullptr;
    m.next_block       = nullptr;
    m.next_gen         = nullptr;
    m.next_recycle     = nullptr;
    m.fast_full_tag    = 0;
    m.in_heap_list     = 0;
    m.wp_state         = kWpNursery;
    m.touched_epoch    = 0;
    m.in_mark_queue    = 0;
    m.needs_lazy_sweep = 0;
    m.survive_age         = 0;
    m.is_recycled         = 0;
    m.alloc_bits_deferred = 0;
    if (m.mark_clean != 0U) {
        const std::size_t uw = std::min<std::size_t>(m.used_alloc_words, kSlotWords);
        for (std::size_t i = 0; i < uw; ++i) m.alloc_bits[i] = 0ULL;
    }
    m.used_alloc_words = 0;
    m.needs_finalize.store(0, std::memory_order_relaxed);
    m.manual_state.store(0, std::memory_order_relaxed);
}

void atfork_prepare() noexcept {
    GlobalChunkPool& gp = global_pool();
    gp.heaps_mtx.lock();
    gp.pool_mtx.lock();
    gp.ledger_mtx.lock();
}

void atfork_parent() noexcept {
    GlobalChunkPool& gp = global_pool();
    gp.ledger_mtx.unlock();
    gp.pool_mtx.unlock();
    gp.heaps_mtx.unlock();
}

void atfork_child() noexcept {
    GlobalChunkPool& gp = global_pool();
    gp.ledger_mtx.unlock();
    gp.pool_mtx.unlock();
    for (std::size_t i = gp.live_heaps.size(); i > 0; --i) {
        heap_atfork_child(gp.live_heaps[i - 1U]);
    }
    gp.heaps_mtx.unlock();
}

BlockMeta* resolve_from_chunk_header(std::uintptr_t addr, ChunkHeader* ch) noexcept {
    if (!ch || ch->magic != kChunkMagic) return nullptr;
    if (ch->kind == kChunkLargeSpan) {
        auto*      head_cl = chunk_layout_from_addr(reinterpret_cast<std::uintptr_t>(ch));
        BlockMeta* m       = &head_cl->metas[kHeaderBlocks];
        return ((addr - m->block_addr) < m->span_bytes) ? m : nullptr;
    }
    if (ch->kind != kChunkNormal) return nullptr;
    const std::size_t bi = block_idx_from_addr(addr);
    if (DCT8_UNLIKELY(bi < kHeaderBlocks)) return nullptr;
    auto*      cl = chunk_layout_from_addr(addr);
    BlockMeta* m  = &cl->metas[bi];
    if (m->block_kind.load(std::memory_order_acquire) == kBlockSpanFollower && m->span_blocks > 0
        && bi >= kHeaderBlocks + m->span_blocks) {
        m = &cl->metas[bi - m->span_blocks];
    }
    return m;
}

// Formal Bug #4: safely resolve a cross-thread candidate pointer to its owning BlockMeta
// without ever racing against `pool_free_large_span` -> `os_vm_release` (`munmap`).
// Common path (no live kLargeSpan, 48-bit VA): 2 acquire loads total (bm + block_kind), 0 RMWs.
DCT8_INLINE BlockMeta* resolve_managed_block_guarded(std::uintptr_t        addr,
                                                     LargeSpanReaderGuard& guard,
                                                     std::uint8_t&         bk_out) noexcept {
    const std::uint64_t  st0 = g_large_span_state.load(std::memory_order_acquire);
    const std::uint64_t* bm  = g_chunk_bitmap_ptr.load(std::memory_order_relaxed);
    if (DCT8_UNLIKELY(!bm)) return nullptr;

    const std::uintptr_t idx = addr >> kChunkShift;
    if (DCT8_UNLIKELY((st0 & 0xFFFFFFFFULL) != 0ULL || idx >= DCT8_CHUNK_BITMAP_BITS)) {
        guard.enter();
        BlockMeta* m = resolve_from_chunk_header(addr, radix_lookup_inline(addr));
        if (!m) return nullptr;
        bk_out = m->block_kind.load(std::memory_order_acquire);
        return m;
    }

    const std::uint64_t word = __atomic_load_n(&bm[idx >> 6], __ATOMIC_ACQUIRE);
    if (DCT8_UNLIKELY(((word >> (idx & 63U)) & 1ULL) == 0ULL)) return nullptr;
    if (DCT8_UNLIKELY(g_large_span_state.load(std::memory_order_relaxed) != st0)) {
        guard.enter();
        BlockMeta* m = resolve_from_chunk_header(addr, radix_lookup_inline(addr));
        if (!m) return nullptr;
        bk_out = m->block_kind.load(std::memory_order_acquire);
        return m;
    }

    const std::size_t bi = block_idx_from_addr(addr);
    if (DCT8_UNLIKELY(bi < kHeaderBlocks)) return nullptr;
    auto*        cl = chunk_layout_from_addr(addr);
    BlockMeta*   m  = &cl->metas[bi];
    std::uint8_t bk = m->block_kind.load(std::memory_order_acquire);
    if (DCT8_UNLIKELY(bk == kBlockSpanFollower && m->span_blocks > 0 && bi >= kHeaderBlocks + m->span_blocks)) {
        m  = &cl->metas[bi - m->span_blocks];
        bk = m->block_kind.load(std::memory_order_acquire);
    }
    bk_out = bk;
    return m;
}

ChunkHeader* acquire_empty_chunk_locked(GlobalChunkPool& gp) noexcept {
    ChunkHeader* chosen = nullptr;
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
    }
    if (chosen) gp.partial_chunks.push_back(chosen);
    return chosen;
}

void init_claimed_stride_block(BlockMeta* m, std::uint32_t heap_id) noexcept {
    m->span_blocks      = 1;
    m->span_bytes       = 0;
    m->wp_state         = kWpNursery;
    m->touched_epoch    = 0;
    m->in_mark_queue    = 0;
    m->needs_lazy_sweep = 0;
    m->in_heap_list     = 0;
    m->next_block       = nullptr;
    m->next_gen         = nullptr;
    m->next_recycle     = nullptr;
    m->manual_ledger    = nullptr;
    m->needs_finalize.store(0, std::memory_order_relaxed);
    m->manual_state.store(0, std::memory_order_relaxed);
    m->block_kind.store(kBlockStride, std::memory_order_release);
    m->owner_heap_id.store(heap_id, std::memory_order_release);
}

void return_chunk_blocks_locked(GlobalChunkPool&               gp,
                                ChunkHeader*                   ch,
                                std::size_t                    beg,
                                std::size_t                    count_blocks,
                                SmallInternalVec<ChunkHeader*, 16>& to_discard) noexcept {
    const bool was_full = (ch->alloc_count == kDataBlocksPerChunk);
    GlobalChunkPool::set_free_range(ch, beg, count_blocks);
    if (ch->alloc_count == 0) {
        if (!was_full) GlobalChunkPool::remove_from_vec(gp.partial_chunks, ch);
        ch->in_warm_cache = 1;
        gp.warm_empty_chunks.push_back(ch);
        if (gp.warm_empty_chunks.size() > WARM_EMPTY_CHUNKS_HIGH) {
            const std::size_t excess = gp.warm_empty_chunks.size() - WARM_EMPTY_CHUNKS_LOW;
            for (std::size_t k = 0; k < excess; ++k) {
                ChunkHeader* old_ch   = gp.warm_empty_chunks[k];
                old_ch->in_warm_cache = 0;
                to_discard.push_back(old_ch);
            }
            for (std::size_t k = 0; k < WARM_EMPTY_CHUNKS_LOW; ++k) {
                gp.warm_empty_chunks[k] = gp.warm_empty_chunks[k + excess];
            }
            gp.warm_empty_chunks.resize(WARM_EMPTY_CHUNKS_LOW);
        }
    } else if (was_full) {
        gp.partial_chunks.push_back(ch);
    }
}

void discard_empty_chunks_unlocked(GlobalChunkPool& gp, SmallInternalVec<ChunkHeader*, 16>& to_discard) noexcept {
    if (to_discard.empty()) return;
    for (ChunkHeader* ch : to_discard) {
        const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(ch) & ~kChunkMask;
        os_vm_discard_pages(reinterpret_cast<void*>(base + kChunkHeaderBytes), kMaxSpanBytes);
        ch->pages_discarded = 1;
        ch->in_discard_list = 1;
    }
    std::lock_guard<std::mutex> lk(gp.pool_mtx);
    for (ChunkHeader* ch : to_discard) gp.discarded_empty_chunks.push_back(ch);
}

} // namespace

const std::uint64_t* global_chunk_bitmap() noexcept {
    const std::uint64_t* bm = g_chunk_bitmap_ptr.load(std::memory_order_acquire);
    if (DCT8_LIKELY(bm != nullptr)) return bm;
    return reinterpret_cast<const std::uint64_t*>(global_pool().bitmap);
}

const std::uint32_t* global_has_multi_chunk_spans_ptr() noexcept {
    return &g_has_multi_chunk_spans_raw;
}

std::uint32_t alloc_heap_id() noexcept {
    ensure_atfork_registered();
    for (;;) {
        const std::uint32_t id = global_pool().next_hid.fetch_add(1U, std::memory_order_relaxed);
        if (DCT8_LIKELY(id != 0U && id != PARCEL_OWNER_ID)) return id;
    }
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

    // 2. Pop from warm empty cache -> discarded empty list -> fresh OS chunk.
    if (!chosen) {
        chosen = acquire_empty_chunk_locked(gp);
        if (!chosen) return nullptr;
        beg = static_cast<int>(kHeaderBlocks);
    }

    GlobalChunkPool::clear_free_range(chosen, static_cast<std::size_t>(beg), count_blocks);
    if (chosen->alloc_count == kDataBlocksPerChunk) {
        GlobalChunkPool::remove_from_vec(gp.partial_chunks, chosen);
    }

    auto*      cl   = chunk_layout_from_addr(reinterpret_cast<std::uintptr_t>(chosen));
    BlockMeta* head = &cl->metas[beg];
    if (count_blocks == 1) {
        init_claimed_stride_block(head, heap_id);
    } else {
        for (std::size_t k = 0; k < count_blocks; ++k) {
            BlockMeta& m       = cl->metas[static_cast<std::size_t>(beg) + k];
            init_claimed_stride_block(&m, heap_id);
            m.span_blocks      = static_cast<std::uint8_t>((k == 0) ? count_blocks : k);
            m.recip24          = 0;
            m.capacity         = (k == 0) ? 1 : 0;
            m.bitmap_words     = (k == 0) ? 1 : 0;
            m.alloc_bits[0]       = (k == 0) ? 1ULL : 0ULL;
            m.mark_bits[0]        = 0ULL;
            m.pending_slots[0]    = 0ULL;
            m.mark_clean          = 0;
            m.alloc_bits_deferred = 0;
            m.used_alloc_words    = 0;
            m.block_kind.store((k == 0) ? kBlockSpanHead : kBlockSpanFollower, std::memory_order_release);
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
            ChunkHeader* chosen = gp.partial_chunks.empty() ? acquire_empty_chunk_locked(gp) : gp.partial_chunks.back();
            if (!chosen) break;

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
        init_claimed_stride_block(out[i], heap_id);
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
        reset_block_meta_free(*m);
        if (clear_cards) std::memset(&cl->cards[bi * kCardsPerBlock], 0, kCardsPerBlock);
    }

    GlobalChunkPool&                  gp = global_pool();
    SmallInternalVec<ChunkHeader*, 16> to_discard;
    {
        std::lock_guard<std::mutex> lk(gp.pool_mtx);
        for (std::size_t i = 0; i < count; ++i) {
            BlockMeta* m = blocks[i];
            if (!m) continue;
            const std::uintptr_t blk_addr = m->block_addr;
            ChunkLayout*         cl       = chunk_layout_from_addr(blk_addr);
            const std::size_t    bi       = block_idx_from_addr(blk_addr);
            if (bi < kHeaderBlocks || bi >= kBlocksPerChunk) continue;
            return_chunk_blocks_locked(gp, &cl->header, bi, 1U, to_discard);
        }
    }
    discard_empty_chunks_unlocked(gp, to_discard);
}

void pool_free_blocks(BlockMeta* head, std::size_t count_blocks, bool clear_cards) noexcept {
    if (!head || count_blocks == 0) return;
    const std::uintptr_t blk_addr = head->block_addr;
    ChunkLayout*         cl       = chunk_layout_from_addr(blk_addr);
    const std::size_t    beg      = block_idx_from_addr(blk_addr);
    if (beg < kHeaderBlocks || beg + count_blocks > kBlocksPerChunk) return;

    for (std::size_t k = 0; k < count_blocks; ++k) {
        reset_block_meta_free(cl->metas[beg + k]);
        if (clear_cards) std::memset(&cl->cards[(beg + k) * kCardsPerBlock], 0, kCardsPerBlock);
    }
    // Coalesced Tier-3 spans (>= 64 KiB) return physical RSS immediately via madvise.
    if (count_blocks >= 2) {
        os_vm_discard_pages(reinterpret_cast<void*>(blk_addr), count_blocks * kBlockSize);
    }

    GlobalChunkPool&                  gp = global_pool();
    SmallInternalVec<ChunkHeader*, 16> to_discard;
    {
        std::lock_guard<std::mutex> lk(gp.pool_mtx);
        return_chunk_blocks_locked(gp, &cl->header, beg, count_blocks, to_discard);
    }
    discard_empty_chunks_unlocked(gp, to_discard);
}

BlockMeta* pool_alloc_large_span(std::uint32_t   heap_id,
                                 std::size_t     payload_bytes,
                                 std::size_t     align,
                                 const TypeDesc* td,
                                 ManualLedger*   manual_ledger) noexcept {
    // Enforce align <= 32 KiB (kBlockSize): kChunkHeaderBytes (160 KiB) is 32 KiB-aligned, so
    // payload_off == kChunkHeaderBytes < 4 MiB always holds and card marks never hit user payload!
    if (align > kBlockSize || (align != 0U && (align & (align - 1U)) != 0U)) return nullptr;
    const std::size_t payload_off = kChunkHeaderBytes;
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

    // Unified BlockMeta at metas[5] (recip24 == 0, 64-bit span_bytes) — fully initialized BEFORE publish!
    BlockMeta& m       = cl->metas[kHeaderBlocks];
    m.block_addr       = base + payload_off;
    m.span_bytes       = payload_bytes;
    m.recip24          = 0;
    m.capacity         = 1;
    m.bitmap_words     = 1;
    m.alloc_bits[0]    = 1ULL;
    m.mark_bits[0]     = 0ULL;
    m.pending_slots[0] = 0ULL;
    m.span_blocks      = 0;
    m.wp_state         = kWpNursery;
    m.touched_epoch    = 0;
    m.in_mark_queue    = 0;
    m.needs_lazy_sweep    = 0;
    m.mark_clean          = 0;
    m.alloc_bits_deferred = 0;
    m.used_alloc_words    = 0;
    m.survive_age         = 0;
    m.is_recycled         = 0;
    m.in_heap_list        = 0;
    m.next_block       = nullptr;
    m.next_gen         = nullptr;
    m.next_recycle     = nullptr;
    m.manual_ledger    = manual_ledger;
    if (td != nullptr) {
        m.type_id       = td->type_id;
        m.reclaim_mode  = td->reclaim_mode;
        m.scan_kind     = td->scan_kind;
        m.is_noscan     = td->is_noscan;
        m.slot_ptr_mask = td->bitmap64;
        m.scan_aux      = td->scan_aux;
        m.trace_fn      = td->trace_fn;
        m.finalize_fn   = td->finalize_fn;
        m.needs_finalize.store(
            (td->reclaim_mode == DCT8_RECLAIM_TRACED && td->finalize_fn != nullptr) ? 1U : 0U,
            std::memory_order_relaxed);
    } else {
        m.needs_finalize.store(0, std::memory_order_relaxed);
    }
    m.manual_state.store(0, std::memory_order_relaxed);
    m.block_kind.store(kBlockLargeSpan, std::memory_order_relaxed);
    m.owner_heap_id.store(heap_id, std::memory_order_relaxed);

    GlobalChunkPool& gp = global_pool();
    // Formal Bug #4 publish order: state(seq+1, active+1) + count -> ChunkRadix -> chunk_bitmap!
    g_large_span_state.fetch_add((1ULL << 32) | 1ULL, std::memory_order_seq_cst);
    __atomic_fetch_add(&g_has_multi_chunk_spans_raw, 1U, __ATOMIC_SEQ_CST);
    if (!gp.radix_set_range(base, span_chunks, ch)) {
        __atomic_fetch_sub(&g_has_multi_chunk_spans_raw, 1U, __ATOMIC_SEQ_CST);
        g_large_span_state.fetch_sub(1ULL, std::memory_order_seq_cst);
        os_vm_release(p, total_bytes);
        return nullptr;
    }
    for (std::size_t k = 0; k < span_chunks; ++k) {
        gp.set_chunk_bitmap_bit(base + k * kChunkSize);
    }
    return &m;
}

void pool_free_large_span(BlockMeta* m) noexcept {
    if (!m || m->block_kind.load(std::memory_order_acquire) != kBlockLargeSpan) return;
    ChunkLayout*         cl          = chunk_layout_from_addr(m->block_addr);
    ChunkHeader*         ch          = &cl->header;
    if (ch->kind != kChunkLargeSpan) return;
    const std::uintptr_t base        = reinterpret_cast<std::uintptr_t>(cl);
    const std::size_t    mmap_bytes  = ch->mmap_bytes;
    const std::uint32_t  span_chunks = ch->span_chunks;

    GlobalChunkPool& gp = global_pool();
    // Formal Bug #4 drain order: bump seq -> clear bitmap + radix -> seq_cst fence -> drain active readers -> munmap -> dec active!
    g_large_span_state.fetch_add(1ULL << 32, std::memory_order_seq_cst);
    for (std::size_t k = 0; k < span_chunks; ++k) {
        gp.clear_chunk_bitmap_bit(base + k * kChunkSize);
    }
    gp.radix_clear_range(base, span_chunks);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    for (std::size_t s = 0; s < READER_EPOCH_SHARDS; ++s) {
        std::uint32_t spins = 0;
        while (g_large_span_readers[s].active.load(std::memory_order_seq_cst) != 0U) {
            if (++spins < 64U) cpu_yield_hint();
            else ::sched_yield();
        }
    }
    os_vm_release(reinterpret_cast<void*>(base), mmap_bytes);
    __atomic_fetch_sub(&g_has_multi_chunk_spans_raw, 1U, __ATOMIC_SEQ_CST);
    g_large_span_state.fetch_sub(1ULL, std::memory_order_seq_cst);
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
        const std::uint32_t freed       = static_cast<std::uint32_t>(cur & kManualFreedMask);
        const bool          reclaim_now = (freed >= alloc_count);
        if (reclaim_now) next |= kManualReclaimed;
        if (m->manual_state.compare_exchange_weak(cur, next, std::memory_order_acq_rel, std::memory_order_acquire)) {
            if (reclaim_now) {
                const std::size_t nblks =
                    (m->block_kind.load(std::memory_order_relaxed) == kBlockSpanHead && m->span_blocks > 0)
                        ? m->span_blocks
                        : 1U;
                pool_free_blocks(m, nblks, /*clear_cards=*/false);
                release_manual_ledger(ledger);
            }
            return;
        }
    }
}

DCT8_NOINLINE static void manual_free_reclaim_block(BlockMeta* m, std::uint8_t bk, ManualLedger* ledger) noexcept {
    const std::uint64_t claimed = m->manual_state.fetch_or(kManualReclaimed, std::memory_order_acq_rel);
    if ((claimed & kManualReclaimed) == 0ULL) {
        const std::size_t nblks = (bk == kBlockSpanHead && m->span_blocks > 0) ? m->span_blocks : 1U;
        pool_free_blocks(m, nblks, /*clear_cards=*/false);
        release_manual_ledger(ledger);
    }
}

DCT8_NOINLINE static void manual_free_span_or_follower(std::uintptr_t addr,
                                                       ChunkLayout*   cl,
                                                       std::size_t    bi,
                                                       BlockMeta*     m,
                                                       std::uint8_t   bk) noexcept {
    if (bk == kBlockSpanFollower && m->span_blocks > 0 && bi >= kHeaderBlocks + m->span_blocks) {
        m  = &cl->metas[bi - m->span_blocks];
        bk = m->block_kind.load(std::memory_order_acquire);
    }
    if (bk != kBlockSpanHead || m->reclaim_mode != DCT8_RECLAIM_MANUAL) return;
    if ((addr - m->block_addr) >= m->span_bytes) return;
    ManualLedger* ledger = m->manual_ledger;
    if (ledger) {
        ledger->live_bytes.fetch_sub(static_cast<std::int64_t>(m->span_bytes), std::memory_order_relaxed);
    }
    const std::uint64_t cur = m->manual_state.fetch_add(1ULL, std::memory_order_acq_rel) + 1ULL;
    if ((cur & kManualRetired) != 0ULL) {
        const std::uint32_t freed = static_cast<std::uint32_t>(cur & kManualFreedMask);
        const std::uint32_t alloc = static_cast<std::uint32_t>((cur >> kManualAllocShift) & 0xFFFFU);
        if (freed >= alloc) manual_free_reclaim_block(m, bk, ledger);
    }
}

DCT8_NOINLINE static void manual_free_slow(void* ptr) noexcept {
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(ptr);
    LargeSpanReaderGuard guard;
    std::uint8_t         bk = kBlockFree;
    BlockMeta*           m  = resolve_managed_block_guarded(addr, guard, bk);
    if (!m || bk == kBlockFree || m->reclaim_mode != DCT8_RECLAIM_MANUAL) return;

    if (bk == kBlockLargeSpan) {
        if ((addr - m->block_addr) >= m->span_bytes) return;
        const std::uint64_t prev = m->manual_state.fetch_or(kManualReclaimed, std::memory_order_acq_rel);
        if ((prev & kManualReclaimed) != 0ULL) return;
        ManualLedger* ledger = m->manual_ledger;
        if (ledger) {
            ledger->live_bytes.fetch_sub(static_cast<std::int64_t>(m->span_bytes), std::memory_order_relaxed);
        }
        guard.release();
        pool_free_large_span(m);
        release_manual_ledger(ledger);
        return;
    }
    if (m->recip24 == 0U && (addr - m->block_addr) >= m->span_bytes) return;
    ManualLedger*     ledger    = m->manual_ledger;
    const std::size_t obj_bytes = (m->recip24 == 0U) ? m->span_bytes : m->byte_stride;
    if (ledger) {
        ledger->live_bytes.fetch_sub(static_cast<std::int64_t>(obj_bytes), std::memory_order_relaxed);
    }
    const std::uint64_t cur = m->manual_state.fetch_add(1ULL, std::memory_order_acq_rel) + 1ULL;
    if ((cur & kManualRetired) != 0ULL) {
        const std::uint32_t freed = static_cast<std::uint32_t>(cur & kManualFreedMask);
        const std::uint32_t alloc = static_cast<std::uint32_t>((cur >> kManualAllocShift) & 0xFFFFU);
        if (freed >= alloc) manual_free_reclaim_block(m, bk, ledger);
    }
}

} // namespace dct8::detail

extern "C" {

uint8_t dct8_in_managed_pool_slow(const void* ptr) {
    if (!ptr) return 0U;
    return dct8::detail::radix_lookup_inline(reinterpret_cast<std::uintptr_t>(ptr)) != nullptr ? 1U : 0U;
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
    return static_cast<uint8_t>((word >> (idx & 63U)) & 1ULL);
}

void dct8_manual_free(void* ptr) {
    if (DCT8_UNLIKELY(!ptr)) return;
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(ptr);
    const std::uint64_t  st0  = dct8::detail::g_large_span_state.load(std::memory_order_acquire);
    const std::uint64_t* bm   = dct8::detail::g_chunk_bitmap_ptr.load(std::memory_order_relaxed);
    const std::uintptr_t idx  = addr >> dct8::detail::kChunkShift;
    if (DCT8_UNLIKELY(!bm || (st0 & 0xFFFFFFFFULL) != 0ULL || idx >= DCT8_CHUNK_BITMAP_BITS)) {
        dct8::detail::manual_free_slow(ptr);
        return;
    }
    const std::uint64_t word = __atomic_load_n(&bm[idx >> 6], __ATOMIC_ACQUIRE);
    if (DCT8_UNLIKELY(((word >> (idx & 63U)) & 1ULL) == 0ULL)) return;
    if (DCT8_UNLIKELY(dct8::detail::g_large_span_state.load(std::memory_order_relaxed) != st0)) {
        dct8::detail::manual_free_slow(ptr);
        return;
    }

    const std::size_t bi = dct8::detail::block_idx_from_addr(addr);
    if (DCT8_UNLIKELY(bi < dct8::detail::kHeaderBlocks)) return;
    auto*                    cl = dct8::detail::chunk_layout_from_addr(addr);
    dct8::detail::BlockMeta* m  = &cl->metas[bi];
    const std::uint8_t       bk = m->block_kind.load(std::memory_order_acquire);
    if (DCT8_UNLIKELY(bk != dct8::detail::kBlockStride)) {
        if (bk != dct8::detail::kBlockFree) {
            dct8::detail::manual_free_span_or_follower(addr, cl, bi, m, bk);
        }
        return;
    }
    if (DCT8_UNLIKELY(m->reclaim_mode != DCT8_RECLAIM_MANUAL)) return;

    dct8::detail::ManualLedger* ledger = m->manual_ledger;
    if (DCT8_LIKELY(ledger != nullptr)) {
        ledger->live_bytes.fetch_sub(static_cast<std::int64_t>(m->byte_stride), std::memory_order_relaxed);
    }

    const std::uint64_t cur = m->manual_state.fetch_add(1ULL, std::memory_order_acq_rel) + 1ULL;
    if (DCT8_UNLIKELY((cur & dct8::detail::kManualRetired) != 0ULL)) {
        const std::uint32_t freed = static_cast<std::uint32_t>(cur & dct8::detail::kManualFreedMask);
        const std::uint32_t alloc = static_cast<std::uint32_t>((cur >> dct8::detail::kManualAllocShift) & 0xFFFFU);
        if (freed >= alloc) {
            dct8::detail::manual_free_reclaim_block(m, bk, ledger);
        }
    }
}

void dct8_mark_block_finalizable(const void* ptr) {
    if (!ptr) return;
    const std::uintptr_t               addr = reinterpret_cast<std::uintptr_t>(ptr);
    dct8::detail::LargeSpanReaderGuard guard;
    std::uint8_t                       bk = dct8::detail::kBlockFree;
    dct8::detail::BlockMeta*           m  = dct8::detail::resolve_managed_block_guarded(addr, guard, bk);
    if (!m || bk == dct8::detail::kBlockFree) return;
    if (DCT8_UNLIKELY(m->recip24 == 0U && (addr - m->block_addr) >= m->span_bytes)) return;
    if (m->reclaim_mode == DCT8_RECLAIM_TRACED_LAZY_FIN) {
        m->needs_finalize.store(1U, std::memory_order_release);
    }
}

void dct8_write_barrier_slot_slow(const void* slot_addr) {
    if (!slot_addr) return;
    const std::uintptr_t               addr = reinterpret_cast<std::uintptr_t>(slot_addr);
    dct8::detail::LargeSpanReaderGuard guard;
    std::uint8_t                       bk = dct8::detail::kBlockFree;
    dct8::detail::BlockMeta*           m  = dct8::detail::resolve_managed_block_guarded(addr, guard, bk);
    if (!m || bk == dct8::detail::kBlockFree) return;
    if (DCT8_UNLIKELY(bk == dct8::detail::kBlockLargeSpan)) {
        auto* head_cl = dct8::detail::chunk_layout_from_addr(m->block_addr);
        head_cl->cards[dct8::detail::LARGE_HEAD_CARD_IDX] = 1U;
        return;
    }
    if (DCT8_UNLIKELY(m->recip24 == 0U && (addr - m->block_addr) >= m->span_bytes)) return;
    dct8_write_barrier_unchecked(slot_addr);
}

} // extern "C"
