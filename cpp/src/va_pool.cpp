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
    ManualLedger*                  all_ledgers_head = nullptr;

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
            ChunkRadixL2*        l2  = nullptr;
            if (DCT8_UNLIKELY(idx >= (std::uintptr_t{1} << CHUNK_RADIX_INDEX_BITS)
                              || !(l2 = ensure_radix_l2(idx >> CHUNK_RADIX_L2_BITS)))) {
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

    template <bool Set>
    void update_chunk_bitmap_range(std::uintptr_t base, std::size_t span_chunks) noexcept {
        for (std::size_t k = 0; k < span_chunks; ++k) {
            const std::uintptr_t idx = (base >> kChunkShift) + k;
            if (DCT8_LIKELY(idx < DCT8_CHUNK_BITMAP_BITS)) {
                const std::uint64_t mask = 1ULL << (idx & 63U);
                if constexpr (Set) bitmap[idx >> 6].fetch_or(mask, std::memory_order_seq_cst);
                else bitmap[idx >> 6].fetch_and(~mask, std::memory_order_seq_cst);
            }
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
            std::size_t batch = (total_chunks_allocated >= 8U) ? 16U : ((total_chunks_allocated >= 2U) ? 4U : 1U);
            void*       p     = os_vm_reserve_aligned(batch * kChunkSize, kChunkSize, /*noreserve=*/true);
            if (!p && batch > 1U) { batch = 1U; p = os_vm_reserve_aligned(kChunkSize, kChunkSize, /*noreserve=*/true); }
            if (!p) return nullptr;
            chunk_addr            = reinterpret_cast<std::uintptr_t>(p);
            super_slab.next_chunk = chunk_addr + kChunkSize;
            super_slab.remaining  = batch - 1U;
        }
        ++total_chunks_allocated;

        auto*        cl     = reinterpret_cast<ChunkLayout*>(chunk_addr);
        ChunkHeader* ch     = &cl->header;
        ch->magic           = kChunkMagic;
        ch->kind            = kChunkNormal;
        ch->span_chunks     = 1;
        ch->mmap_bytes      = kChunkSize;
        ch->free_lo         = (~0ULL << kHeaderBlocks); // blocks 5..63 free
        ch->free_hi         = ~0ULL;                    // blocks 64..127 free
        for (std::size_t b = kHeaderBlocks; b < kBlocksPerChunk; ++b) {
            BlockMeta& m = cl->metas[b];
            m.block_addr = chunk_addr + (b << kBlockShift);
            m.mark_clean = 1;
            m.ext_slot   = EXT_BIN_NONE;
        }
        // Publish ChunkRadix entry BEFORE marking chunk_bitmap bit visible!
        if (!radix_set_range(chunk_addr, 1U, ch)) {
            ch->magic = 0;
            os_vm_discard_pages(reinterpret_cast<void*>(chunk_addr), kChunkSize);
            return nullptr;
        }
        update_chunk_bitmap_range<true>(chunk_addr, 1U);
        return ch;
    }

    template <bool Set>
    static void update_free_range(ChunkHeader* ch, std::size_t start, std::size_t count) noexcept {
        for (std::size_t k = 0; k < count; ++k) {
            const std::size_t   b = start + k;
            std::uint64_t&      w = (b < 64) ? ch->free_lo : ch->free_hi;
            const std::uint64_t m = 1ULL << (b & 63U);
            if constexpr (Set) w |= m;
            else w &= ~m;
        }
        ch->alloc_count = Set ? (ch->alloc_count - static_cast<std::uint32_t>(count))
                              : (ch->alloc_count + static_cast<std::uint32_t>(count));
    }

    static int find_free_run(const ChunkHeader* ch, std::size_t count) noexcept {
        if (count == 0 || count > kDataBlocksPerChunk || kDataBlocksPerChunk - ch->alloc_count < count) return -1;
        if (count == 1) {
            if (ch->free_lo != 0) return static_cast<int>(std::countr_zero(ch->free_lo));
            return (ch->free_hi != 0) ? (64 + static_cast<int>(std::countr_zero(ch->free_hi))) : -1;
        }
        std::size_t run = 0, beg = kHeaderBlocks;
        for (std::size_t b = kHeaderBlocks; b < kBlocksPerChunk; ++b) {
            const bool free_b = (((b < 64 ? ch->free_lo >> b : ch->free_hi >> (b - 64U)) & 1ULL) != 0ULL);
            if (free_b) {
                if (run == 0) beg = b;
                if (++run == count) return static_cast<int>(beg);
            } else {
                run = 0;
            }
        }
        return -1;
    }

    template <typename T>
    static void remove_from_vec(InternalVec<T>& v, T val) noexcept {
        for (std::size_t i = 0; i < v.size(); ++i) {
            if (v[i] == val) { v[i] = v.back(); v.pop_back(); return; }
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

void atfork_unlock_ledgers_and_pool(GlobalChunkPool& gp) noexcept {
    for (ManualLedger* l = gp.all_ledgers_head; l != nullptr; l = l->all_next) l->mtx.unlock();
    gp.ledger_mtx.unlock();
    gp.pool_mtx.unlock();
}

void atfork_prepare() noexcept {
    GlobalChunkPool& gp = global_pool();
    gp.heaps_mtx.lock();
    gp.pool_mtx.lock();
    gp.ledger_mtx.lock();
    for (ManualLedger* l = gp.all_ledgers_head; l != nullptr; l = l->all_next) l->mtx.lock();
}

void atfork_parent() noexcept {
    GlobalChunkPool& gp = global_pool();
    atfork_unlock_ledgers_and_pool(gp);
    gp.heaps_mtx.unlock();
}

void atfork_child() noexcept {
    GlobalChunkPool& gp = global_pool();
    atfork_unlock_ledgers_and_pool(gp);
    for (std::size_t i = gp.live_heaps.size(); i > 0; --i) heap_atfork_child(gp.live_heaps[i - 1U]);
    gp.heaps_mtx.unlock();
}

enum class FastLookup : std::uint8_t { Miss, Hit, Slow };

// Formal Bug #4 fast normal-chunk lookup: 2 acquire loads (st0 + bm), 0 RMWs.
DCT8_INLINE FastLookup resolve_normal_meta_fast(std::uintptr_t addr, const std::uint64_t* bm, BlockMeta*& m_out) noexcept {
    const std::uint64_t  st0 = g_large_span_state.load(std::memory_order_acquire);
    const std::uintptr_t idx = addr >> kChunkShift;
    if (DCT8_UNLIKELY(!bm || (st0 & 0xFFFFFFFFULL) != 0ULL || idx >= DCT8_CHUNK_BITMAP_BITS)) return FastLookup::Slow;
    const std::uint64_t word = __atomic_load_n(&bm[idx >> 6], __ATOMIC_ACQUIRE);
    if (DCT8_UNLIKELY(((word >> (idx & 63U)) & 1ULL) == 0ULL)) return FastLookup::Miss;
    if (DCT8_UNLIKELY(g_large_span_state.load(std::memory_order_relaxed) != st0)) return FastLookup::Slow;
    const std::size_t bi = block_idx_from_addr(addr);
    if (DCT8_UNLIKELY(bi < kHeaderBlocks)) return FastLookup::Miss;
    m_out = &chunk_layout_from_addr(addr)->metas[bi];
    return FastLookup::Hit;
}

DCT8_INLINE BlockMeta* resolve_follower_head(std::uintptr_t addr, BlockMeta* m, std::uint8_t& bk) noexcept {
    const std::size_t bi = block_idx_from_addr(addr);
    if (DCT8_UNLIKELY(bk == kBlockSpanFollower && m->span_blocks > 0U && bi >= kHeaderBlocks + m->span_blocks)) {
        m  = &chunk_layout_from_addr(addr)->metas[bi - m->span_blocks];
        bk = m->block_kind.load(std::memory_order_acquire);
    }
    return m;
}

DCT8_INLINE BlockMeta* resolve_guarded_slow(std::uintptr_t addr, LargeSpanReaderGuard& guard, std::uint8_t& bk_out) noexcept {
    guard.enter();
    BlockMeta* m = resolve_from_chunk_header(addr, radix_lookup_inline(addr));
    if (!m) return nullptr;
    bk_out = m->block_kind.load(std::memory_order_acquire);
    return m;
}

DCT8_INLINE BlockMeta* resolve_managed_block_guarded(std::uintptr_t        addr,
                                                     LargeSpanReaderGuard& guard,
                                                     std::uint8_t&         bk_out) noexcept {
    const std::uint64_t* bm = g_chunk_bitmap_ptr.load(std::memory_order_acquire);
    if (DCT8_UNLIKELY(!bm)) return nullptr;
    BlockMeta*       m  = nullptr;
    std::uint8_t     bk = kBlockFree;
    const FastLookup r  = resolve_normal_meta_fast(addr, bm, m);
    if (DCT8_LIKELY(r == FastLookup::Hit)) {
        bk     = m->block_kind.load(std::memory_order_acquire);
        m      = resolve_follower_head(addr, m, bk);
        bk_out = bk;
        return m;
    }
    return (r == FastLookup::Miss) ? nullptr : resolve_guarded_slow(addr, guard, bk_out);
}

ChunkHeader* acquire_empty_chunk_locked(GlobalChunkPool& gp) noexcept {
    auto pop = [](InternalVec<ChunkHeader*>& v) noexcept { ChunkHeader* c = v.back(); v.pop_back(); return c; };
    ChunkHeader* chosen = !gp.warm_empty_chunks.empty()        ? pop(gp.warm_empty_chunks)
                          : !gp.discarded_empty_chunks.empty() ? pop(gp.discarded_empty_chunks)
                                                               : gp.reserve_fresh_normal_chunk_locked();
    if (chosen) gp.partial_chunks.push_back(chosen);
    return chosen;
}

void init_claimed_stride_block(BlockMeta* m, std::uint32_t heap_id) noexcept {
    m->span_blocks = 1;
    m->block_kind.store(kBlockStride, std::memory_order_release);
    m->owner_heap_id.store(heap_id, std::memory_order_release);
}

void return_chunk_blocks_locked(GlobalChunkPool& gp, ChunkHeader* ch, std::size_t beg, std::size_t count_blocks,
                                SmallInternalVec<ChunkHeader*, 16>& to_discard) noexcept {
    const bool was_full = (ch->alloc_count == kDataBlocksPerChunk);
    GlobalChunkPool::update_free_range<true>(ch, beg, count_blocks);
    if (ch->alloc_count == 0) {
        if (!was_full) GlobalChunkPool::remove_from_vec(gp.partial_chunks, ch);
        gp.warm_empty_chunks.push_back(ch);
        if (gp.warm_empty_chunks.size() > WARM_EMPTY_CHUNKS_HIGH) {
            const std::size_t excess = gp.warm_empty_chunks.size() - WARM_EMPTY_CHUNKS_LOW;
            for (std::size_t k = 0; k < excess; ++k) to_discard.push_back(gp.warm_empty_chunks[k]);
            gp.warm_empty_chunks.erase(gp.warm_empty_chunks.begin(),
                                       gp.warm_empty_chunks.begin() + static_cast<std::ptrdiff_t>(excess));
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

std::uint32_t alloc_heap_id() noexcept {
    GlobalChunkPool& gp = global_pool();
    std::call_once(gp.atfork_once, []() noexcept { ::pthread_atfork(&atfork_prepare, &atfork_parent, &atfork_child); });
    for (;;) {
        const std::uint32_t id = gp.next_hid.fetch_add(1U, std::memory_order_relaxed);
        if (DCT8_LIKELY(id != 0U && id != PARCEL_OWNER_ID)) return id;
    }
}

BlockMeta* pool_alloc_blocks(std::uint32_t heap_id, std::size_t count_blocks) noexcept {
    if (count_blocks == 0 || count_blocks > kDataBlocksPerChunk) return nullptr;
    GlobalChunkPool&            gp = global_pool();
    std::lock_guard<std::mutex> lk(gp.pool_mtx);

    ChunkHeader* chosen = nullptr;
    int          beg    = -1;
    for (std::size_t i = gp.partial_chunks.size(); i > 0; --i) {
        if ((beg = GlobalChunkPool::find_free_run(gp.partial_chunks[i - 1U], count_blocks)) >= 0) {
            chosen = gp.partial_chunks[i - 1U];
            break;
        }
    }
    if (!chosen) {
        if (!(chosen = acquire_empty_chunk_locked(gp))) return nullptr;
        beg = static_cast<int>(kHeaderBlocks);
    }

    GlobalChunkPool::update_free_range<false>(chosen, static_cast<std::size_t>(beg), count_blocks);
    if (chosen->alloc_count == kDataBlocksPerChunk) {
        GlobalChunkPool::remove_from_vec(gp.partial_chunks, chosen);
    }

    auto*      cl   = chunk_layout_from_addr(reinterpret_cast<std::uintptr_t>(chosen));
    BlockMeta* head = &cl->metas[beg];
    if (count_blocks == 1) {
        init_claimed_stride_block(head, heap_id);
    } else {
        for (std::size_t k = 0; k < count_blocks; ++k) {
            BlockMeta& m      = cl->metas[static_cast<std::size_t>(beg) + k];
            m.span_blocks     = static_cast<std::uint8_t>((k == 0) ? count_blocks : k);
            m.recip24         = 0U;
            m.capacity        = (k == 0) ? 1U : 0U;
            m.bitmap_words    = (k == 0) ? 1U : 0U;
            m.alloc_bits[0]   = (k == 0) ? 1ULL : 0ULL;
            m.mark_bits[0]    = m.pending_slots[0] = 0ULL;
            m.mark_clean      = m.alloc_bits_deferred = m.used_alloc_words = 0U;
            m.block_kind.store((k == 0) ? kBlockSpanHead : kBlockSpanFollower, std::memory_order_release);
            m.owner_heap_id.store(heap_id, std::memory_order_release);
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
                std::uint64_t& fw = (chosen->free_lo != 0ULL) ? chosen->free_lo : chosen->free_hi;
                if (fw == 0ULL) break;
                const int beg = static_cast<int>(std::countr_zero(fw)) + ((&fw == &chosen->free_hi) ? 64 : 0);
                fw &= (fw - 1ULL);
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
    if (!blocks || count == 0U) return;
    for (std::size_t i = 0; i < count; ++i) {
        BlockMeta* m = blocks[i];
        if (!m) continue;
        const std::size_t bi = block_idx_from_addr(m->block_addr);
        if (bi < kHeaderBlocks || bi >= kBlocksPerChunk) continue;
        reset_block_meta_common(*m, /*full_reset=*/true);
        if (clear_cards) std::memset(&chunk_layout_from_addr(m->block_addr)->cards[bi * kCardsPerBlock], 0, kCardsPerBlock);
    }

    GlobalChunkPool&                   gp = global_pool();
    SmallInternalVec<ChunkHeader*, 16> to_discard;
    {
        std::lock_guard<std::mutex> lk(gp.pool_mtx);
        for (std::size_t i = 0; i < count; ++i) {
            if (BlockMeta* m = blocks[i]) {
                const std::size_t bi = block_idx_from_addr(m->block_addr);
                if (bi >= kHeaderBlocks && bi < kBlocksPerChunk) {
                    return_chunk_blocks_locked(gp, &chunk_layout_from_addr(m->block_addr)->header, bi, 1U, to_discard);
                }
            }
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
        reset_block_meta_common(cl->metas[beg + k], /*full_reset=*/true);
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

BlockMeta* pool_alloc_large_span(std::uint32_t      heap_id,
                                 std::size_t        payload_bytes,
                                 std::size_t        align,
                                 const BlockLayout& lay,
                                 ManualLedger*      manual_ledger) noexcept {
    // Enforce align <= 32 KiB (kBlockSize): kChunkHeaderBytes (160 KiB) is 32 KiB-aligned, so
    // payload_off == kChunkHeaderBytes < 4 MiB always holds and card marks never hit user payload!
    if (align > kBlockSize || (align != 0U && (align & (align - 1U)) != 0U)) return nullptr;
    if (payload_bytes > (static_cast<std::size_t>(-1) - kChunkHeaderBytes - kChunkSize)) return nullptr;
    const std::size_t total_bytes = align_up(kChunkHeaderBytes + payload_bytes, kChunkSize);
    const std::size_t span_chunks = total_bytes >> kChunkShift;

    void* p = os_vm_reserve_aligned(total_bytes, kChunkSize, /*noreserve=*/true);
    if (!p) return nullptr;

    const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(p);
    auto*                cl   = reinterpret_cast<ChunkLayout*>(base);
    ChunkHeader*         ch   = &cl->header;
    ch->magic                 = kChunkMagic;
    ch->kind                  = kChunkLargeSpan;
    ch->owner_heap_id         = heap_id;
    ch->span_chunks           = static_cast<std::uint32_t>(span_chunks);
    ch->mmap_bytes            = total_bytes;

    // Unified BlockMeta at metas[5] (OS anonymous pages are already zero-filled).
    BlockMeta& m    = cl->metas[kHeaderBlocks];
    m.block_addr    = base + kChunkHeaderBytes;
    m.capacity = m.bitmap_words = 1U;
    m.alloc_bits[0]             = 1ULL;
    m.ext_slot                  = EXT_BIN_NONE;
    init_span_layout_meta(m, lay, payload_bytes, manual_ledger);
    if (manual_ledger != nullptr) link_abandoned_manual_span(manual_ledger, &m);
    m.block_kind.store(kBlockLargeSpan, std::memory_order_release);
    m.owner_heap_id.store(heap_id, std::memory_order_release);

    GlobalChunkPool& gp = global_pool();
    // Formal Bug #4 publish order: state(seq+1, active+1) + count -> ChunkRadix -> chunk_bitmap!
    g_large_span_state.fetch_add((1ULL << 32) | 1ULL, std::memory_order_seq_cst);
    __atomic_fetch_add(&g_has_multi_chunk_spans_raw, 1U, __ATOMIC_SEQ_CST);
    if (!gp.radix_set_range(base, span_chunks, ch)) {
        __atomic_fetch_sub(&g_has_multi_chunk_spans_raw, 1U, __ATOMIC_SEQ_CST);
        g_large_span_state.fetch_sub(1ULL, std::memory_order_seq_cst);
        if (manual_ledger != nullptr) {
            std::lock_guard<std::mutex> lk(manual_ledger->mtx);
            manual_list_remove(manual_ledger->abandoned_head, &m);
        }
        os_vm_release(p, total_bytes);
        return nullptr;
    }
    gp.update_chunk_bitmap_range<true>(base, span_chunks);
    return &m;
}

void drain_large_span_readers() noexcept {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    for (std::size_t s = 0; s < READER_EPOCH_SHARDS; ++s) {
        std::uint32_t spins = 0;
        while (g_large_span_readers[s].active.load(std::memory_order_seq_cst) != 0U) {
            if (++spins < 64U) cpu_yield_hint();
            else ::sched_yield();
        }
    }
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
    gp.update_chunk_bitmap_range<false>(base, span_chunks);
    gp.radix_clear_range(base, span_chunks);
    drain_large_span_readers();
    os_vm_release(reinterpret_cast<void*>(base), mmap_bytes);
    __atomic_fetch_sub(&g_has_multi_chunk_spans_raw, 1U, __ATOMIC_SEQ_CST);
    g_large_span_state.fetch_sub(1ULL, std::memory_order_seq_cst);
}

void pool_register_heap(dct8_heap* heap) noexcept {
    std::lock_guard<std::mutex> lk(global_pool().heaps_mtx);
    global_pool().live_heaps.push_back(heap);
}

void pool_unregister_heap(dct8_heap* heap) noexcept {
    std::lock_guard<std::mutex> lk(global_pool().heaps_mtx);
    GlobalChunkPool::remove_from_vec(global_pool().live_heaps, heap);
}

// ----------------------------------------------------------------------------
// Refcounted ManualLedger, Lazy Stats, & 0-Atomic Local / 1-Atomic Remote MANUAL
// ----------------------------------------------------------------------------
ManualLedger* alloc_manual_ledger() noexcept {
    void* mem = aligned_malloc_raw(sizeof(ManualLedger), alignof(ManualLedger));
    if (!mem) std::abort();
    auto*                       ledger = ::new (mem) ManualLedger{};
    GlobalChunkPool&            gp     = global_pool();
    std::lock_guard<std::mutex> lk(gp.ledger_mtx);
    intrusive_list_push<ManualLedger, &ManualLedger::all_next, &ManualLedger::all_prev>(gp.all_ledgers_head, ledger);
    return ledger;
}

void release_manual_ledger(ManualLedger* ledger) noexcept {
    if (!ledger || ledger->active_refs.fetch_sub(1U, std::memory_order_acq_rel) != 1U) return;
    {
        GlobalChunkPool&            gp = global_pool();
        std::lock_guard<std::mutex> lk(gp.ledger_mtx);
        intrusive_list_remove<ManualLedger, &ManualLedger::all_next, &ManualLedger::all_prev>(gp.all_ledgers_head, ledger);
    }
    ledger->~ManualLedger();
    std::free(ledger);
}

void link_abandoned_manual_span(ManualLedger* ledger, BlockMeta* sp) noexcept {
    if (!ledger || !sp) return;
    sp->owner_tls.store(nullptr, std::memory_order_relaxed);
    sp->remote_state.store((1ULL << MANUAL_NEEDED_SHIFT) | MANUAL_ABANDONED, std::memory_order_release);
    std::lock_guard<std::mutex> lk(ledger->mtx);
    manual_list_push(ledger->abandoned_head, sp);
}

std::uint64_t sum_abandoned_manual_bytes(ManualLedger* ledger) noexcept {
    if (!ledger) return 0ULL;
    std::lock_guard<std::mutex> lk(ledger->mtx);
    std::uint64_t               total = 0ULL;
    for (BlockMeta* m = ledger->abandoned_head; m != nullptr; m = m->manual_next) {
        const std::uint64_t rs = m->remote_state.load(std::memory_order_acquire);
        if ((rs & MANUAL_RECLAIMED) != 0ULL) continue;
        if (m->recip24 == 0U) {
            total += m->span_bytes;
        } else {
            const std::uint32_t rf     = static_cast<std::uint32_t>(rs & MANUAL_REMOTE_FREED_MASK);
            const std::uint32_t needed = static_cast<std::uint32_t>((rs >> MANUAL_NEEDED_SHIFT) & MANUAL_NEEDED_MASK);
            if (needed > rf) total += static_cast<std::uint64_t>(needed - rf) * m->byte_stride;
        }
    }
    return total;
}

std::uint64_t read_orphaned_manual_bytes() noexcept {
    GlobalChunkPool&            gp = global_pool();
    std::lock_guard<std::mutex> lk(gp.ledger_mtx);
    std::uint64_t               total = 0ULL;
    for (ManualLedger* l = gp.all_ledgers_head; l != nullptr; l = l->all_next) {
        if (l->orphaned.load(std::memory_order_acquire) != 0U) total += sum_abandoned_manual_bytes(l);
    }
    return total;
}

void abandon_manual_block(ThreadSlot& tls, BlockMeta* m, std::uint32_t used) noexcept {
    const bool was_closed = (m->local_alloc_closed != 0U);
    manual_list_remove(tls.owned_manual_head, m);
    if (was_closed) --tls.owned_manual_closed_count;
    m->local_alloc_closed = 0U;
    m->manual_bin_kind    = MANUAL_BIN_NONE;
    m->manual_bin_idx     = 0U;
    m->owner_tls.store(nullptr, std::memory_order_release);

    const std::uint32_t needed = (used > m->local_freed) ? (used - m->local_freed) : 0U;
    if (needed == 0U
        || static_cast<std::uint32_t>(m->remote_state.load(std::memory_order_acquire) & MANUAL_REMOTE_FREED_MASK) >= needed) {
        tls_recycle_local_manual_block(&tls, m);
        return;
    }

    ManualLedger* const ledger = m->manual_ledger;
    if (DCT8_UNLIKELY(!ledger)) return;
    const std::uint64_t aband_bits = (static_cast<std::uint64_t>(needed) << MANUAL_NEEDED_SHIFT) | MANUAL_ABANDONED;
    bool                reclaim    = false;
    ledger->active_refs.fetch_add(1U, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(ledger->mtx);
        manual_list_push(ledger->abandoned_head, m);
        const std::uint64_t prev = m->remote_state.fetch_or(aband_bits, std::memory_order_acq_rel);
        if (static_cast<std::uint32_t>(prev & MANUAL_REMOTE_FREED_MASK) >= needed) {
            manual_list_remove(ledger->abandoned_head, m);
            reclaim = true;
        }
    }
    if (reclaim) {
        tls_recycle_local_manual_block(&tls, m);
        release_manual_ledger(ledger);
    }
}

namespace {

DCT8_INLINE bool manual_audit_claim_slot(BlockMeta* m, std::uintptr_t addr) noexcept {
#if DCT8_MANUAL_AUDIT_DF
    const std::uint32_t slot =
        static_cast<std::uint32_t>((static_cast<std::uint64_t>((addr & kBlockMask) >> 3) * m->recip24) >> 24);
    if (DCT8_UNLIKELY(slot >= m->capacity)) return false;
    const std::uint64_t sbit = 1ULL << (slot & 63U);
    return (__atomic_fetch_or(&m->mark_bits[slot >> 6], sbit, __ATOMIC_ACQ_REL) & sbit) == 0ULL;
#else
    (void)m; (void)addr;
    return true;
#endif
}

DCT8_INLINE const std::uint64_t* fast_chunk_bitmap(ThreadSlot* tls) noexcept {
    return DCT8_LIKELY(tls != nullptr) ? tls->hot.chunk_bitmap : g_chunk_bitmap_ptr.load(std::memory_order_acquire);
}

DCT8_NOINLINE void reclaim_local_manual_block(ThreadSlot* tls, BlockMeta* m) noexcept {
    manual_list_remove(tls->owned_manual_head, m);
    --tls->owned_manual_closed_count;
    tls_recycle_local_manual_block(tls, m);
}

DCT8_NOINLINE void reclaim_abandoned_block(BlockMeta* m, std::uint8_t bk, LargeSpanReaderGuard* guard) noexcept {
    ManualLedger* const ledger = m->manual_ledger;
    if (ledger != nullptr) { std::lock_guard<std::mutex> lk(ledger->mtx); manual_list_remove(ledger->abandoned_head, m); }
    if (bk == kBlockLargeSpan) {
        if (guard) guard->release();
        pool_free_large_span(m);
    } else if (bk == kBlockStride) {
        tls_recycle_local_manual_block(current_thread_slot_try(), m);
    } else {
        const std::size_t nblks = (bk == kBlockSpanHead && m->span_blocks > 0U) ? m->span_blocks : 1U;
        for (std::size_t k = 0; k < nblks; ++k) m[k].block_kind.store(kBlockFree, std::memory_order_seq_cst);
        if (guard) guard->release();
        drain_large_span_readers();
        pool_free_blocks(m, nblks, /*clear_cards=*/false);
    }
    release_manual_ledger(ledger);
}

DCT8_NOINLINE void manual_free_single_span(BlockMeta* m, std::uint8_t bk, LargeSpanReaderGuard* guard) noexcept {
    std::uint64_t expected = (1ULL << MANUAL_NEEDED_SHIFT) | MANUAL_ABANDONED;
    if (m->remote_state.compare_exchange_strong(expected, expected | MANUAL_RECLAIMED,
                                                std::memory_order_acq_rel, std::memory_order_acquire)) {
        reclaim_abandoned_block(m, bk, guard);
    }
}

DCT8_INLINE void manual_free_local_run(ThreadSlot* tls, BlockMeta* m, std::uint32_t n) noexcept {
    const std::uint32_t lf = (m->local_freed += n);
    if (DCT8_UNLIKELY(m->local_alloc_closed != 0U && lf >= m->local_alloc_closed)) reclaim_local_manual_block(tls, m);
}

DCT8_INLINE void manual_free_remote_run(BlockMeta* m, std::uint32_t run_count) noexcept {
    const std::uint64_t before = m->remote_state.fetch_add(run_count, std::memory_order_acq_rel);
    if (DCT8_UNLIKELY((before & MANUAL_ABANDONED) != 0ULL)) {
        const std::uint32_t prev_rf = static_cast<std::uint32_t>(before & MANUAL_REMOTE_FREED_MASK);
        const std::uint32_t needed  = static_cast<std::uint32_t>((before >> MANUAL_NEEDED_SHIFT) & MANUAL_NEEDED_MASK);
        if (DCT8_UNLIKELY(prev_rf < needed && (static_cast<std::uint64_t>(prev_rf) + run_count) >= needed)) {
            reclaim_abandoned_block(m, kBlockStride, nullptr);
        }
    }
}

DCT8_INLINE void manual_free_stride_run(ThreadSlot* cur_tls, BlockMeta* m, std::uint32_t run_count) noexcept {
    if (DCT8_LIKELY(cur_tls != nullptr && m->owner_tls.load(std::memory_order_relaxed) == cur_tls)) {
        manual_free_local_run(cur_tls, m, run_count);
    } else {
        manual_free_remote_run(m, run_count);
    }
}

DCT8_NOINLINE void manual_free_span_or_follower(std::uintptr_t addr, BlockMeta* m, std::uint8_t bk) noexcept {
    LargeSpanReaderGuard guard(/*enter_now=*/true);
    bk = m->block_kind.load(std::memory_order_acquire);
    m  = resolve_follower_head(addr, m, bk);
    if (bk != kBlockSpanHead || m->reclaim_mode != DCT8_RECLAIM_MANUAL || (addr - m->block_addr) >= m->span_bytes) return;
    manual_free_single_span(m, bk, &guard);
}

DCT8_NOINLINE void manual_free_slow(std::uintptr_t addr) noexcept {
    LargeSpanReaderGuard guard;
    std::uint8_t         bk = kBlockFree;
    BlockMeta*           m  = resolve_guarded_slow(addr, guard, bk);
    if (!m || bk == kBlockFree || m->reclaim_mode != DCT8_RECLAIM_MANUAL) return;
    if (bk == kBlockStride) {
        if (DCT8_LIKELY(manual_audit_claim_slot(m, addr))) manual_free_stride_run(current_thread_slot_try(), m, 1U);
    } else if ((addr - m->block_addr) < m->span_bytes) {
        manual_free_single_span(m, bk, &guard);
    }
}

} // namespace

} // namespace dct8::detail

extern "C" {

uint8_t dct8_in_managed_pool_slow(const void* ptr) {
    return ptr && dct8::detail::radix_lookup_inline(reinterpret_cast<std::uintptr_t>(ptr)) != nullptr ? 1U : 0U;
}

uint8_t dct8_in_managed_pool(const void* ptr) {
    if (!ptr) return 0U;
    const std::uint64_t* bm = dct8::detail::g_chunk_bitmap_ptr.load(std::memory_order_acquire);
    if (DCT8_UNLIKELY(!bm)) return 0U;
    const std::uintptr_t idx = reinterpret_cast<std::uintptr_t>(ptr) >> dct8::detail::kChunkShift;
    if (DCT8_UNLIKELY(idx >= DCT8_CHUNK_BITMAP_BITS)) return dct8_in_managed_pool_slow(ptr);
    return static_cast<uint8_t>((__atomic_load_n(&bm[idx >> 6], __ATOMIC_ACQUIRE) >> (idx & 63U)) & 1ULL);
}

void dct8_manual_free(void* ptr) {
    if (DCT8_UNLIKELY(!ptr)) return;
    using namespace dct8::detail;
    const std::uintptr_t addr    = reinterpret_cast<std::uintptr_t>(ptr);
    ThreadSlot* const    cur_tls = current_thread_slot_try();
    BlockMeta*           m       = nullptr;
    const FastLookup     r       = resolve_normal_meta_fast(addr, fast_chunk_bitmap(cur_tls), m);
    if (DCT8_UNLIKELY(r != FastLookup::Hit)) {
        if (r == FastLookup::Slow) manual_free_slow(addr);
        return;
    }
    if (DCT8_LIKELY(cur_tls != nullptr && m->owner_tls.load(std::memory_order_relaxed) == cur_tls)) {
        if (DCT8_LIKELY(manual_audit_claim_slot(m, addr))) manual_free_local_run(cur_tls, m, 1U);
        return;
    }
    const std::uint8_t bk = m->block_kind.load(std::memory_order_acquire);
    if (DCT8_UNLIKELY(bk != kBlockStride)) {
        if (bk != kBlockFree) manual_free_span_or_follower(addr, m, bk);
        return;
    }
    if (DCT8_LIKELY(m->reclaim_mode == DCT8_RECLAIM_MANUAL && manual_audit_claim_slot(m, addr))) {
        manual_free_remote_run(m, 1U);
    }
}

void dct8_manual_free_n(void* const* ptrs, size_t count) {
    if (DCT8_UNLIKELY(!ptrs || count == 0U)) return;
    using namespace dct8::detail;
    ThreadSlot* const    cur_tls = current_thread_slot_try();
    const std::uint64_t* bm      = fast_chunk_bitmap(cur_tls);
    if (DCT8_UNLIKELY(!bm)) return;

    BlockMeta*     run_m   = nullptr;
    std::uintptr_t run_blk = 0U;
    std::uint32_t  run_cnt = 0U;
    auto flush_run = [&]() noexcept {
        if (DCT8_LIKELY(run_cnt > 0U)) {
            manual_free_stride_run(cur_tls, std::exchange(run_m, nullptr), std::exchange(run_cnt, 0U));
        }
    };
    auto push_stride = [&](BlockMeta* m, std::uintptr_t addr) noexcept {
        if (DCT8_UNLIKELY(!manual_audit_claim_slot(m, addr))) return;
        if (m == run_m) { ++run_cnt; return; }
        flush_run();
        run_m = m; run_blk = m->block_addr; run_cnt = 1U;
    };

    for (std::size_t i = 0; i < count; ++i) {
        if (DCT8_UNLIKELY(!ptrs[i])) continue;
        const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(ptrs[i]);
        if (DCT8_LIKELY(run_m != nullptr && (addr ^ run_blk) < kBlockSize)) {
            if (DCT8_LIKELY(manual_audit_claim_slot(run_m, addr))) ++run_cnt;
            continue;
        }
        BlockMeta*       m = nullptr;
        const FastLookup r = resolve_normal_meta_fast(addr, bm, m);
        if (DCT8_UNLIKELY(r == FastLookup::Miss)) continue;
        if (DCT8_UNLIKELY(r == FastLookup::Slow)) {
            LargeSpanReaderGuard guard;
            std::uint8_t         bk = kBlockFree;
            m = resolve_guarded_slow(addr, guard, bk);
            if (!m || bk == kBlockFree || m->reclaim_mode != DCT8_RECLAIM_MANUAL) continue;
            if (bk == kBlockStride) push_stride(m, addr);
            else if ((addr - m->block_addr) < m->span_bytes) { flush_run(); manual_free_single_span(m, bk, &guard); }
            continue;
        }
        if (DCT8_LIKELY(cur_tls != nullptr && m->owner_tls.load(std::memory_order_relaxed) == cur_tls)) {
            push_stride(m, addr);
            continue;
        }
        const std::uint8_t bk = m->block_kind.load(std::memory_order_acquire);
        if (DCT8_UNLIKELY(bk != kBlockStride)) {
            if (bk != kBlockFree) { flush_run(); manual_free_span_or_follower(addr, m, bk); }
            continue;
        }
        if (DCT8_LIKELY(m->reclaim_mode == DCT8_RECLAIM_MANUAL)) push_stride(m, addr);
    }
    flush_run();
}

void dct8_mark_block_finalizable(const void* ptr) {
    if (!ptr) return;
    using namespace dct8::detail;
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(ptr);
    LargeSpanReaderGuard guard;
    std::uint8_t         bk = kBlockFree;
    BlockMeta*           m  = resolve_managed_block_guarded(addr, guard, bk);
    if (!m || bk == kBlockFree || (m->recip24 == 0U && (addr - m->block_addr) >= m->span_bytes)) return;
    if (m->reclaim_mode == DCT8_RECLAIM_TRACED_LAZY_FIN) m->needs_finalize.store(1U, std::memory_order_release);
}

void dct8_write_barrier_slot_slow(const void* slot_addr) {
    if (!slot_addr) return;
    using namespace dct8::detail;
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(slot_addr);
    LargeSpanReaderGuard guard;
    std::uint8_t         bk = kBlockFree;
    BlockMeta*           m  = resolve_managed_block_guarded(addr, guard, bk);
    if (!m || bk == kBlockFree) return;
    if (DCT8_UNLIKELY(bk == kBlockLargeSpan)) {
        chunk_layout_from_addr(m->block_addr)->cards[LARGE_HEAD_CARD_IDX] = 1U;
    } else if (m->recip24 != 0U || (addr - m->block_addr) < m->span_bytes) {
        dct8_write_barrier_unchecked(slot_addr);
    }
}

} // extern "C"
