// SPDX-License-Identifier: MIT
// DCT8 v2 Core Single-Owner (`Send + !Sync`) Heap Engine & Layer-1 C-ABI Exports:
// - Single-owner attach/detach (same-thread nested O(1), concurrent second-thread traps via abort)
// - Unified 32 B ExtBin[64] ([0..19] Tier-2 geometric, [20..63] small/RAII/interpose + eviction recycle)
// - `.rodata` TypeSpec<T> + single 2/3-register cpp_alloc_slow entry point
// - Intrusive BlockMeta lists, pure non-atomic Highway SIMD mark + Lazy Sweep, & zero-copy parcels
#include "internal.hpp"

#include <cassert>
#include <chrono>
#include <pthread.h>

namespace dct8::detail {

// Compile-Time ABI Layout Drift Assertions (Single Authority: <dct8/jit_abi.h>)
static_assert(sizeof(dct8_bump_bin) == 16 && offsetof(dct8_bump_bin, cursor) == 0
                  && offsetof(dct8_bump_bin, limit) == 8,
              "dct8_bump_bin layout mismatch");
static_assert(sizeof(dct8_thread_hot) == 320 && offsetof(dct8_thread_hot, chunk_bitmap) == 0
                  && offsetof(dct8_thread_hot, host_tls_ctx) == 8 && offsetof(dct8_thread_hot, active_heap) == 16
                  && offsetof(dct8_thread_hot, has_multi_chunk_spans) == 24
                  && offsetof(dct8_thread_hot, reserved_) == 32 && offsetof(dct8_thread_hot, bins) == 64
                  && offsetof(dct8_thread_hot, bins) + 3 * sizeof(dct8_bump_bin) + 8 <= 127
                  && offsetof(dct8_thread_hot, bins) + 15 * sizeof(dct8_bump_bin) == 304,
              "dct8_thread_hot ABI layout mismatch");
static_assert(sizeof(dct8_parcel) == 16 && offsetof(dct8_parcel, root) == 0 && offsetof(dct8_parcel, blocks) == 8,
              "dct8_parcel ABI layout mismatch");
static_assert(sizeof(ExtBin) == 32 && alignof(ExtBin) == 32 && offsetof(ExtBin, cursor) == 0
                  && offsetof(ExtBin, limit) == 16 && offsetof(ExtBin, tag) == 24
                  && offsetof(ThreadSlot, hot) == 0,
              "ExtBin / ThreadSlot layout mismatch");

struct RootWalkerEntry {
    std::uint32_t       id  = 0;
    dct8_root_walker_fn fn  = nullptr;
    void*               ctx = nullptr;
};

inline constexpr TypeDesc UNTYPED_TYPE_DESC{
    0U, DCT8_NO_HOT_BIN, 0U, 0U, 8U, DCT8_RECLAIM_TRACED, DCT8_SCAN_CONSERVATIVE, 0U, 0U, 0ULL, 0ULL, nullptr, nullptr};
inline constexpr TypeSpec INTERPOSE_SPEC{0U, 8U, DCT8_SCAN_CONSERVATIVE, EXT_BIN_NONE, 0ULL, nullptr, nullptr};

template <typename T, std::size_t Cap>
struct LockFreeSlotPool {
    struct alignas(64) Slot { std::atomic<T*> ptr{nullptr}; };
    Slot                       slots[Cap]{};
    std::atomic<std::uint32_t> count{0};

    T* pop() noexcept {
        if (count.load(std::memory_order_acquire) == 0U) return nullptr;
        for (std::size_t i = 0; i < Cap; ++i) {
            if (slots[i].ptr.load(std::memory_order_relaxed) != nullptr) {
                if (T* p = slots[i].ptr.exchange(nullptr, std::memory_order_acq_rel)) {
                    count.fetch_sub(1U, std::memory_order_relaxed);
                    return p;
                }
            }
        }
        return nullptr;
    }

    bool push(T* p) noexcept {
        for (std::size_t i = 0; i < Cap; ++i) {
            T* exp = nullptr;
            if (slots[i].ptr.load(std::memory_order_relaxed) == nullptr
                && slots[i].ptr.compare_exchange_strong(exp, p, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                count.fetch_add(1U, std::memory_order_release);
                return true;
            }
        }
        return false;
    }
};

static thread_local InternalVec<SavedOuterFrame> g_attach_overflow;

static inline std::size_t push_attach_frame(ThreadSlot* tls, SavedOuterFrame fr) noexcept {
    if (DCT8_LIKELY(tls->attach_frame_cnt < 8U)) {
        tls->attach_frames[tls->attach_frame_cnt] = fr;
        return tls->attach_frame_cnt++;
    }
    g_attach_overflow.push_back(fr);
    return 8U + g_attach_overflow.size() - 1U;
}

static inline std::uint64_t push_switch_frame(ThreadSlot* tls) noexcept {
    SavedOuterFrame fr{tls->hot.active_heap, static_cast<std::uint8_t>(tls->hot.active_heap != nullptr ? 3 : 1)};
    if (DCT8_UNLIKELY(fr.kind == 3)) tls->trim_all_bins();
    return (static_cast<std::uint64_t>(push_attach_frame(tls, fr) + 1U) << 8) | static_cast<std::uint64_t>(fr.kind);
}

static inline bool pop_attach_frame(ThreadSlot* tls, std::uint64_t token, SavedOuterFrame& out) noexcept {
    const std::size_t idx = static_cast<std::size_t>(token >> 8) - 1U;
    if (DCT8_LIKELY(idx < 8U && tls->attach_frame_cnt == idx + 1U)) { out = tls->attach_frames[--tls->attach_frame_cnt]; return true; }
    if (idx >= 8U && tls->attach_frame_cnt == 8U && g_attach_overflow.size() == (idx - 8U) + 1U) {
        out = g_attach_overflow.back();
        g_attach_overflow.pop_back();
        return true;
    }
    return false;
}

static std::uint64_t now_ns() noexcept {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

static inline BlockLayout make_layout(std::uint16_t bstride, dct8_type_id type_id, std::uint8_t reclaim_mode,
                                      std::uint8_t scan_kind, std::uint64_t ptr_mask, std::uint64_t scan_aux,
                                      dct8_trace_fn trace_fn, dct8_finalize_fn finalize_fn,
                                      std::uint8_t ext_slot = EXT_BIN_NONE) noexcept {
    const bool          noscan = (scan_kind == DCT8_SCAN_POINTER_FREE) || (scan_kind == DCT8_SCAN_BITMAP64 && ptr_mask == 0ULL);
    const std::uint64_t eff_pm = (scan_kind == DCT8_SCAN_BITMAP64 && !noscan) ? ptr_mask : 0ULL;
    const std::uint8_t  slot   = (ext_slot != EXT_BIN_NONE)
                                     ? ext_slot
                                     : compute_ext_slot_for_block(bstride, scan_kind, finalize_fn != nullptr, eff_pm);
    return {bstride, type_id, reclaim_mode, scan_kind, slot, static_cast<std::uint8_t>(noscan ? 1U : 0U),
            eff_pm, scan_aux, trace_fn, finalize_fn};
}

static inline bool matches_layout(const BlockMeta* m, const BlockLayout& lay) noexcept {
    return m->byte_stride == lay.bstride && m->type_id == lay.type_id && m->reclaim_mode == lay.reclaim_mode
           && m->scan_kind == lay.scan_kind && m->slot_ptr_mask == lay.ptr_mask && m->scan_aux == lay.scan_aux
           && m->trace_fn == lay.trace_fn && m->finalize_fn == lay.finalize_fn;
}

static inline std::uint64_t compute_fast_full_tag(std::uint32_t heap_id, const BlockLayout& lay) noexcept {
    if (lay.type_id != 0U || lay.finalize_fn != nullptr || lay.scan_kind == DCT8_SCAN_CALLBACK
        || lay.scan_kind == DCT8_SCAN_CONTIGUOUS_RANGE || lay.scan_kind == DCT8_SCAN_TAGGED_SLOTS) {
        return 0ULL;
    }
    return (static_cast<std::uint64_t>(heap_id) << 20) | (static_cast<std::uint64_t>(lay.bstride >> 3) << 4)
           | (lay.is_noscan ? 2ULL : 1ULL);
}

static inline std::uint64_t layer1_ext_tag(dct8_type_id type_id, std::uint16_t bstride, int med_idx) noexcept {
    if (type_id == 0U) {
        return (med_idx >= 0) ? ext_trivial_tag(64U + static_cast<std::uint32_t>(med_idx), DCT8_SCAN_CONSERVATIVE, 0ULL)
                              : ext_trivial_tag(static_cast<std::uint32_t>(bstride >> 3), DCT8_SCAN_CONSERVATIVE, 0ULL);
    }
    return (1ULL << 63U) | (static_cast<std::uint64_t>(type_id) << 32U) | (static_cast<std::uint64_t>(bstride) << 1U);
}

// Find next contiguous free slot run in a recycled or collision-evicted stride block.
static std::pair<std::uint32_t, std::uint32_t> find_free_slot_run(BlockMeta* m) noexcept {
    const std::uint32_t cap = m->capacity;
    const std::uint32_t M   = m->bitmap_words;
    std::uint32_t       wi  = m->search_word;

    if (cap >= 128U) {
        while (wi < M) {
            const std::uint32_t trail_free = static_cast<std::uint32_t>(std::countl_zero(m->alloc_bits[wi]));
            if (trail_free == 0U) { ++wi; continue; }
            const std::uint32_t s_beg = (wi << 6) + (64U - trail_free);
            std::uint32_t       wj    = wi + 1U;
            while (wj < M && m->alloc_bits[wj] == 0ULL) ++wj;
            const std::uint32_t s_end = std::min(cap, wj << 6);
            m->search_word            = static_cast<std::uint16_t>(wj);
            if (s_end > s_beg && (s_end - s_beg) >= 32U) return {s_beg, s_end};
            wi = wj;
        }
        m->search_word = static_cast<std::uint16_t>(M);
        return {cap, cap};
    }

    const std::uint32_t min_run = (cap >= 8U) ? 2U : 1U;
    for (std::uint32_t s = wi << 6; s < cap;) {
        const std::uint64_t free_w = (~m->alloc_bits[s >> 6]) >> (s & 63U);
        if (free_w == 0ULL) { s = ((s >> 6) + 1U) << 6; continue; }
        const std::uint32_t s_beg = s + static_cast<std::uint32_t>(std::countr_zero(free_w));
        if (s_beg >= cap) break;
        std::uint32_t s_end = s_beg;
        while (s_end < cap) {
            if (const std::uint64_t occ = m->alloc_bits[s_end >> 6] >> (s_end & 63U); occ != 0ULL) {
                s_end = std::min(cap, s_end + static_cast<std::uint32_t>(std::countr_zero(occ)));
                break;
            }
            s_end = std::min(cap, ((s_end >> 6) + 1U) << 6);
        }
        if (s_end - s_beg >= min_run) { m->search_word = static_cast<std::uint16_t>(s_end >> 6); return {s_beg, s_end}; }
        s = s_end;
    }
    m->search_word = static_cast<std::uint16_t>(M);
    return {cap, cap};
}

static void configure_stride_block(BlockMeta* m, std::uint32_t heap_id, const BlockLayout& lay,
                                   bool private_builder = false, bool skip_zero_alloc_bits = false) noexcept {
    const std::uint16_t w      = static_cast<std::uint16_t>(lay.bstride >> 3);
    const std::uint16_t cap    = static_cast<std::uint16_t>(kBlockSize / lay.bstride);
    const std::uint16_t bwords = static_cast<std::uint16_t>((cap + 63U) >> 6);
    const std::size_t   start  = skip_zero_alloc_bits ? bwords : 0U;

    const bool same_layout = (m->mark_clean != 0U && m->byte_stride == lay.bstride && m->recip24 != 0U
                              && m->span_blocks == 1U && m->reclaim_mode == lay.reclaim_mode
                              && m->scan_kind == lay.scan_kind && m->slot_ptr_mask == lay.ptr_mask
                              && m->scan_aux == lay.scan_aux && m->trace_fn == lay.trace_fn
                              && m->finalize_fn == lay.finalize_fn && m->manual_ledger == nullptr);

    if (m->mark_clean != 0U) {
        for (std::size_t i = start, uw = std::min<std::size_t>(m->used_alloc_words, kSlotWords); i < uw; ++i) {
            m->alloc_bits[i] = 0ULL;
        }
    } else if (lay.reclaim_mode != DCT8_RECLAIM_MANUAL) {
        for (std::size_t i = start; i < kSlotWords; ++i) m->alloc_bits[i] = 0ULL;
        for (std::size_t i = 0; i < kSlotWords; ++i) { m->mark_bits[i] = 0ULL; m->pending_slots[i] = 0ULL; }
        m->mark_clean = 1U;
    }
#if DCT8_MANUAL_AUDIT_DF
    if (lay.reclaim_mode == DCT8_RECLAIM_MANUAL) {
        for (std::size_t i = 0; i < bwords; ++i) m->mark_bits[i] = 0ULL;
        m->mark_clean = 0U;
    }
#endif

    if (!same_layout || lay.reclaim_mode == DCT8_RECLAIM_MANUAL) {
        init_span_layout_meta(*m, lay, 0U, nullptr);
        m->span_blocks  = 1U;
        m->word_stride  = w;
        m->byte_stride  = lay.bstride;
        m->bitmap_words = bwords;
        m->recip24      = kRecip24[w];
        m->remote_state.store(0ULL, std::memory_order_relaxed);
    } else {
        m->needs_finalize.store((lay.reclaim_mode == DCT8_RECLAIM_TRACED && lay.finalize_fn != nullptr) ? 1U : 0U,
                                std::memory_order_relaxed);
    }

    m->capacity = cap;
    m->type_id  = lay.type_id;
    m->ext_slot = lay.ext_slot;
    m->live_slots = m->search_word = 0U;
    m->is_recycled = m->survive_age = m->in_mark_queue = m->touched_epoch = 0U;
    m->needs_lazy_sweep = m->alloc_bits_deferred = m->used_alloc_words = 0U;
    m->wp_state                                                        = kWpNursery;
    if (lay.reclaim_mode != DCT8_RECLAIM_MANUAL) {
        const std::memory_order ord = private_builder ? std::memory_order_relaxed : std::memory_order_release;
        m->block_kind.store(kBlockStride, ord);
        m->owner_heap_id.store(heap_id, ord);
    }
}

static void close_or_abandon_manual_block(ThreadSlot& tls, BlockMeta* m, std::uint32_t used) noexcept {
    m->manual_bin_kind = MANUAL_BIN_NONE;
    m->manual_bin_idx  = 0U;
    if (m->local_freed >= used
        || (m->remote_state.load(std::memory_order_acquire) & MANUAL_REMOTE_FREED_MASK) != 0ULL) {
        abandon_manual_block(tls, m, used);
        return;
    }
    if (tls.owned_manual_closed_count >= OWNED_MANUAL_CLOSED_CAP) {
        for (BlockMeta* cm = tls.owned_manual_head; cm != nullptr;) {
            BlockMeta* nxt = cm->manual_next;
            if (cm->local_alloc_closed != 0U
                && (cm->local_freed >= cm->local_alloc_closed
                    || (cm->remote_state.load(std::memory_order_acquire) & MANUAL_REMOTE_FREED_MASK) != 0ULL)) {
                abandon_manual_block(tls, cm, cm->local_alloc_closed);
            }
            cm = nxt;
        }
        if (tls.owned_manual_closed_count >= OWNED_MANUAL_CLOSED_CAP) { abandon_manual_block(tls, m, used); return; }
    }
    m->local_alloc_closed = used;
    ++tls.owned_manual_closed_count;
}

static void run_all_allocated_finalizers(BlockMeta* m) noexcept {
    if (!m->finalize_fn || m->needs_finalize.load(std::memory_order_acquire) == 0U) return;
    if (m->recip24 == 0U) { m->finalize_fn(reinterpret_cast<void*>(m->block_addr)); return; }
    finish_lazy_sweep(m);
    for (std::size_t i = 0; i < m->bitmap_words; ++i) {
        for (std::uint64_t bits = m->alloc_bits[i]; bits != 0ULL; bits &= (bits - 1ULL)) {
            m->finalize_fn(reinterpret_cast<void*>(m->block_addr + ((i << 6) + std::countr_zero(bits)) * m->byte_stride));
        }
    }
}

static inline std::uint32_t slot_index_fast(const BlockMeta* m, std::uintptr_t c, std::uintptr_t e, std::uint32_t span_end) noexcept {
    if (c >= e) return span_end;
    if (c <= m->block_addr) return 0U;
    const std::uint32_t word_off = static_cast<std::uint32_t>((c - m->block_addr) >> 3);
    return static_cast<std::uint32_t>((static_cast<std::uint64_t>(word_off) * m->recip24) >> 24);
}

static void trim_one_traced_bin_raw(ThreadSlot& tls, std::uintptr_t& cursor, std::uintptr_t& limit, BinMeta& bm) noexcept {
    BlockMeta* const     m        = std::exchange(bm.meta, nullptr);
    const std::uint32_t  span_end = std::exchange(bm.span_end, 0U);
    const std::uintptr_t c        = std::exchange(cursor, std::uintptr_t{0});
    const std::uintptr_t e        = std::exchange(limit, std::uintptr_t{0});
    if (!m) return;
    if (m->reclaim_mode == DCT8_RECLAIM_MANUAL) {
        close_or_abandon_manual_block(tls, m, slot_index_fast(m, c, e, span_end));
    } else if (m->alloc_bits_deferred != 0U) {
        const std::uint32_t used = slot_index_fast(m, c, e, span_end);
        if (used > 0U) set_slot_range_bits(m->alloc_bits, 0U, used);
        m->used_alloc_words    = static_cast<std::uint8_t>((used + 63U) >> 6);
        m->alloc_bits_deferred = 0U;
        m->fast_full_tag       = 0ULL;
    } else if (c != 0U && c < e) {
        const std::uint32_t cur_slot = slot_index_fast(m, c, e, span_end);
        clear_slot_range_bits(m->alloc_bits, cur_slot, span_end);
        if (m->mark_clean != 0U && m->is_recycled == 0U) m->used_alloc_words = static_cast<std::uint8_t>((cur_slot + 63U) >> 6);
        m->fast_full_tag = 0ULL;
    }
}

template <typename Fn>
static inline void for_each_dirty_bin(ThreadSlot& tls, Fn&& fn) noexcept {
    for (std::uint32_t mh = std::exchange(tls.dirty_hot, 0U); mh != 0U; mh &= (mh - 1U)) {
        const std::size_t i = static_cast<std::size_t>(std::countr_zero(mh));
        fn(tls.hot.bins[i].cursor, tls.hot.bins[i].limit, static_cast<std::uint64_t*>(nullptr), tls.hot_meta[i]);
    }
    for (std::uint64_t me = std::exchange(tls.dirty_ext_bins, 0ULL); me != 0ULL; me &= (me - 1ULL)) {
        const std::size_t i = static_cast<std::size_t>(std::countr_zero(me));
        fn(tls.ext_bins[i].cursor, tls.ext_bins[i].limit, &tls.ext_bins[i].tag, tls.ext_meta[i]);
    }
}

void ThreadSlot::trim_all_bins() noexcept {
    for_each_dirty_bin(*this, [this](std::uintptr_t& c, std::uintptr_t& l, std::uint64_t* tag, BinMeta& bm) noexcept {
        trim_one_traced_bin_raw(*this, c, l, bm);
        if (tag) *tag = 0ULL;
    });
}

void ThreadSlot::drop_all_traced_bins_fast() noexcept {
    for_each_dirty_bin(*this, [](std::uintptr_t& c, std::uintptr_t& l, std::uint64_t* tag, BinMeta& bm) noexcept {
        c = l = 0U;
        bm.meta     = nullptr;
        bm.span_end = 0U;
        if (tag) *tag = 0ULL;
    });
}

void ThreadSlot::abandon_owned_manual_blocks(ManualLedger* filter_ledger) noexcept {
    for (BlockMeta* m = owned_manual_head; m != nullptr;) {
        BlockMeta* nxt = m->manual_next;
        if (!filter_ledger || m->manual_ledger == filter_ledger) abandon_manual_block(*this, m, m->local_alloc_closed);
        m = nxt;
    }
}

static LockFreeSlotPool<BlockMeta, 8> g_clean_batch_pool{};

static void flush_clean_block_range(BlockMeta* const* blocks, std::size_t count) noexcept {
    for (std::size_t pos = 0U; pos < count;) {
        const std::size_t chunk = std::min<std::size_t>(count - pos, 8U);
        BlockMeta*        head  = nullptr;
        for (std::size_t i = 0; i < chunk; ++i) { blocks[pos + i]->next_block = head; head = blocks[pos + i]; }
        if (!g_clean_batch_pool.push(head)) {
            for (std::size_t i = 0; i < chunk; ++i) blocks[pos + i]->next_block = nullptr;
            pool_free_block_list(blocks + pos, count - pos, /*clear_cards=*/false);
            return;
        }
        pos += chunk;
    }
}

void ThreadSlot::drain_block_mag() noexcept {
    if (block_mag_cnt > 0U) { flush_clean_block_range(block_mag, block_mag_cnt); block_mag_cnt = 0U; }
}

static BlockMeta* tls_pop_clean_block(ThreadSlot* tls, std::uint32_t heap_id, bool skip_owner_store = false) noexcept {
    if (DCT8_UNLIKELY(!tls)) return pool_alloc_blocks(heap_id, 1U);
    if (tls->block_mag_cnt == 0U) {
        if (BlockMeta* chain = g_clean_batch_pool.pop()) {
            std::size_t got = 0U;
            while (chain != nullptr) { tls->block_mag[got++] = chain; chain = std::exchange(chain->next_block, nullptr); }
            tls->block_mag_cnt = static_cast<std::uint8_t>(got);
        } else {
            const std::size_t got = pool_alloc_block_batch(0U, tls->block_mag, 8U);
            tls->block_mag_cnt    = static_cast<std::uint8_t>(got);
            if (DCT8_UNLIKELY(got == 0U)) return nullptr;
        }
    }
    BlockMeta* m = tls->block_mag[--tls->block_mag_cnt];
    if (!skip_owner_store) m->owner_heap_id.store(heap_id, std::memory_order_release);
    return m;
}

static void tls_push_clean_block(ThreadSlot* tls, BlockMeta* m, bool clear_cards = false,
                                 bool from_parcel_drop = false) noexcept {
    if (DCT8_UNLIKELY(!tls)) { pool_free_blocks(m, 1U, clear_cards); return; }
    if (clear_cards) std::memset(block_cards_ptr(m), 0, kCardsPerBlock);
    if (tls->block_mag_cnt >= TLS_BLOCK_MAG_CAP) {
        const std::size_t keep = tls->block_mag_cnt - 8U;
        flush_clean_block_range(tls->block_mag + keep, 8U);
        tls->block_mag_cnt = static_cast<std::uint8_t>(keep);
    }
    if (from_parcel_drop && m->mark_clean != 0U) {
        if (DCT8_UNLIKELY(m->finalize_fn != nullptr)) m->finalize_fn = nullptr;
        m->next_block                        = nullptr;
        tls->block_mag[tls->block_mag_cnt++] = m;
        return;
    }
    reset_block_meta_common(*m, /*full_reset=*/false);
    tls->block_mag[tls->block_mag_cnt++] = m;
}

void tls_recycle_local_manual_block(ThreadSlot* tls, BlockMeta* m) noexcept {
    tls_push_clean_block(tls, m, /*clear_cards=*/false);
}

static void free_span(BlockMeta* sp, bool clear_cards) noexcept {
    if (sp->block_kind.load(std::memory_order_relaxed) == kBlockLargeSpan) pool_free_large_span(sp);
    else pool_free_blocks(sp, sp->span_blocks, clear_cards);
}

static bool is_span_dirty(const BlockMeta* sp) noexcept {
    if (sp->block_kind.load(std::memory_order_relaxed) == kBlockLargeSpan) {
        return chunk_layout_from_addr(sp->block_addr)->cards[LARGE_HEAD_CARD_IDX] != 0U;
    }
    for (std::size_t k = 0; k < sp->span_blocks; ++k) {
        if (simd_has_dirty_cards(block_cards_ptr(sp + k)) != 0U) return true;
    }
    return false;
}

static void seal_mature(BlockMeta* m, std::uint8_t card_val) noexcept {
    if (m->is_noscan != 0U) { m->wp_state = kWpMatureNoScan; return; }
    if (DCT8_LIKELY(m->recip24 != 0U)) {
        if (card_val == 0U) simd_clear_block_cards(block_cards_ptr(m));
        else std::memset(block_cards_ptr(m), card_val, kCardsPerBlock);
    } else if (m->block_kind.load(std::memory_order_relaxed) == kBlockLargeSpan) {
        chunk_layout_from_addr(m->block_addr)->cards[LARGE_HEAD_CARD_IDX] = card_val;
    } else {
        for (std::size_t k = 0; k < m->span_blocks; ++k) {
            if (card_val == 0U) simd_clear_block_cards(block_cards_ptr(m + k));
            else std::memset(block_cards_ptr(m + k), card_val, kCardsPerBlock);
        }
    }
    m->wp_state = kWpMatureClean;
}

static void relabel_span_owner(BlockMeta* sp, std::uint32_t new_owner) noexcept {
    const std::uint8_t bk = sp->block_kind.load(std::memory_order_relaxed);
    if (bk == kBlockSpanHead) {
        for (std::size_t k = 1; k < sp->span_blocks; ++k) sp[k].owner_heap_id.store(new_owner, std::memory_order_release);
    } else if (bk == kBlockLargeSpan) {
        chunk_layout_from_addr(sp->block_addr)->header.owner_heap_id = new_owner;
    }
    sp->owner_heap_id.store(new_owner, std::memory_order_release);
}

static inline bool resolve_size_tier(std::size_t req_bytes, std::size_t req_align, std::size_t& eff_bytes,
                                     std::size_t& eff_align, std::uint16_t& bstride, int& med_idx) noexcept {
    if (DCT8_UNLIKELY(req_align == 0U || (req_align & (req_align - 1U)) != 0U || req_align > kBlockSize)) return false;
    eff_bytes                 = std::max<std::size_t>(req_bytes, kMinStrideBytes);
    eff_align                 = std::max<std::size_t>(req_align, 8U);
    const std::size_t raw_str = align_up(eff_bytes, eff_align);
    bstride                   = 0U;
    med_idx                   = -1;
    if (raw_str <= kMaxSmallSize) {
        bstride = static_cast<std::uint16_t>(raw_str);
    } else if (raw_str <= kMaxMediumBytes && (med_idx = tier2_class_index(eff_bytes, eff_align)) >= 0) {
        bstride = TIER2_SIZE_CLASSES[static_cast<std::size_t>(med_idx)];
    }
    return true;
}

DCT8_INLINE std::uintptr_t ensure_stack_top(ThreadSlot& tls) noexcept {
    if (DCT8_UNLIKELY(tls.stack_top == 0U)) tls.stack_top = os_thread_stack_top();
    return tls.stack_top;
}

} // namespace dct8::detail

// ============================================================================
// Core Single-Owner (`Send + !Sync`) `struct dct8_heap` (Zero Mutexes!)
// ============================================================================
struct dct8_heap {
    using BlockMeta   = dct8::detail::BlockMeta;
    using BlockLayout = dct8::detail::BlockLayout;
    using ThreadSlot  = dct8::detail::ThreadSlot;
    using TypeDesc    = dct8::detail::TypeDesc;
    using TypeSpec    = dct8::detail::TypeSpec;
    using MarkContext = dct8::detail::MarkContext;

    static constexpr std::size_t INLINE_ROOT_CAP = 32U;

    std::atomic<ThreadSlot*>    owner_tls_{nullptr};
    std::uint32_t               attach_depth_              = 0;
    std::uint32_t               heap_id_                   = 0;
    const std::uintptr_t*       sp_hi_                     = nullptr;
    dct8_heap_config            cfg_{};
    dct8::detail::ManualLedger* manual_ledger_             = nullptr;
    bool                        is_parcel_builder_         = false;
    bool                        allow_adaptive_expand_     = true;
    std::size_t                 resolved_collect_bytes_    = 0;
    std::size_t                 effective_collect_bytes_   = 2ULL << 20;
    std::size_t                 bytes_since_gc_            = 0;
    std::uintptr_t              min_addr_                  = ~std::uintptr_t{0};
    std::uintptr_t              max_addr_                  = 0;
    bool                        has_persistent_roots_      = false;
    bool                        has_mature_finalizers_     = false;
    std::uint8_t                epoch_                     = 1;
    std::size_t                 live_roots_                = 0;
    std::size_t                 active_finalizable_blocks_ = 0;
    std::size_t                 manual_blocks_ever_        = 0;
    std::size_t                 mature_count_              = 0;
    std::size_t                 empty_count_               = 0;
    std::size_t                 major_mature_threshold_    = 512;
    std::uint64_t               last_gc_end_ns_            = 0;
    dct8_heap_stats             stats_{};

    BlockMeta*    all_blocks_                                      = nullptr;
    BlockMeta*    spans_head_                                      = nullptr;
    BlockMeta*    nursery_head_                                    = nullptr;
    BlockMeta*    mature_head_                                     = nullptr;
    BlockMeta*    free_any_                                        = nullptr;
    BlockMeta*    free_by_w_[dct8::detail::kMaxSmallWords + 1]{};
    std::uint64_t free_dirty_mask_                                 = 0;

    BlockMeta*                                    rec_ext_[dct8::detail::EXT_BIN_COUNT]{};
    std::uint64_t                                 rec_dirty_ext_ = 0;
    dct8::detail::SmallInternalVec<BlockMeta*, 4> rec_by_type_;

    std::uintptr_t                                                   inline_roots_[INLINE_ROOT_CAP]{};
    std::size_t                                                      inline_roots_used_ = 0;
    dct8::detail::InternalVec<std::uintptr_t*>                       root_slabs_;
    std::size_t                                                      root_slab_pos_ = 0;
    dct8::detail::InternalVec<std::uintptr_t*>                       free_root_slots_;
    dct8::detail::SmallInternalVec<dct8::detail::RootWalkerEntry, 2> root_walkers_;
    std::uint32_t                                                    next_walker_id_ = 1;

    dct8::detail::SmallInternalVec<TypeDesc, 4> types_;
    std::uint16_t                               next_hot_bin_ = 0;

    bool should_clear_cards() const noexcept { return cfg_.barrier_mode == DCT8_BARRIER_CARD_TABLE; }
    dct8::detail::ManualLedger* ensure_manual_ledger() noexcept {
        if (DCT8_UNLIKELY(!manual_ledger_)) manual_ledger_ = dct8::detail::alloc_manual_ledger();
        return manual_ledger_;
    }

    explicit dct8_heap(const dct8_heap_config* cfg_in, bool parcel_builder = false) noexcept
        : is_parcel_builder_(parcel_builder) {
        heap_id_ = dct8::detail::alloc_heap_id();
        if (cfg_in) cfg_ = *cfg_in;
        if (parcel_builder) cfg_.barrier_mode = DCT8_BARRIER_NONE;

        const auto&         sizing  = dct8::detail::detected_cache_sizing();
        const std::uint32_t n_heaps = parcel_builder
                                          ? 1U
                                          : (dct8::detail::g_active_heap_count.fetch_add(1U, std::memory_order_relaxed) + 1U);
        std::size_t auto_budget = sizing.default_eden_bytes;
        if (n_heaps > 1U) {
            auto_budget = std::min(auto_budget, dct8::detail::align_block_size(
                                                    std::max<std::size_t>(std::size_t{256ULL << 10}, sizing.l2_bytes / n_heaps)));
        }
        constexpr std::size_t MIN_AUTO_BYTES = 8U * dct8::detail::kBlockSize;
        const std::size_t     explicit_cfg   = (cfg_.collect_bytes != 0) ? cfg_.collect_bytes : cfg_.eden_bytes;
        resolved_collect_bytes_ = (explicit_cfg != 0)
                                      ? std::max(dct8::detail::align_block_size(explicit_cfg), MIN_AUTO_BYTES)
                                      : auto_budget;
        allow_adaptive_expand_   = (explicit_cfg == 0) || (resolved_collect_bytes_ >= (sizing.default_collect_bytes >> 1));
        effective_collect_bytes_ = resolved_collect_bytes_;
        if (!parcel_builder) dct8::detail::pool_register_heap(this);
    }

    ~dct8_heap() {
        if (!is_parcel_builder_) {
            dct8::detail::pool_unregister_heap(this);
            dct8::detail::g_active_heap_count.fetch_sub(1U, std::memory_order_relaxed);
        }
        assert(live_roots_ == 0 && "dct8::root<T> must be destroyed before dct8::heap");

        ThreadSlot* cur_owner = owner_tls_.load(std::memory_order_acquire);
        ThreadSlot* self_tls  = dct8::detail::current_thread_slot_try();
        if (cur_owner != nullptr) {
            if (cur_owner != self_tls) std::abort();
            if (self_tls->hot.active_heap == this) { self_tls->trim_all_bins(); self_tls->hot.active_heap = nullptr; }
            owner_tls_.store(nullptr, std::memory_order_release);
            attach_depth_ = 0;
        }
        if (self_tls != nullptr && manual_ledger_ != nullptr) self_tls->abandon_owned_manual_blocks(manual_ledger_);

        const bool clear_cards = should_clear_cards();
        if (active_finalizable_blocks_ > 0) {
            for (BlockMeta* m = all_blocks_; m != nullptr; m = m->next_block) {
                if (m->capacity > 0 && m->finalize_fn != nullptr) dct8::detail::run_all_allocated_finalizers(m);
            }
        }
        BlockMeta*  buf[64];
        std::size_t cnt = 0U;
        for (BlockMeta* m = all_blocks_; m != nullptr;) {
            BlockMeta* nxt = m->next_block;
            if (self_tls != nullptr) dct8::detail::tls_push_clean_block(self_tls, m, clear_cards);
            else {
                buf[cnt++] = m;
                if (cnt == 64U) { dct8::detail::pool_free_block_list(buf, cnt, clear_cards); cnt = 0U; }
            }
            m = nxt;
        }
        if (cnt > 0U) dct8::detail::pool_free_block_list(buf, cnt, clear_cards);
        for (BlockMeta* sp = spans_head_; sp != nullptr;) {
            BlockMeta* nxt = sp->next_block;
            if (sp->finalize_fn != nullptr) dct8::detail::run_all_allocated_finalizers(sp);
            dct8::detail::free_span(sp, clear_cards);
            sp = nxt;
        }
        for (std::uintptr_t* slab : root_slabs_) std::free(slab);
        if (auto* ml = std::exchange(manual_ledger_, nullptr)) {
            ml->orphaned.store(1U, std::memory_order_release);
            dct8::detail::release_manual_ledger(ml);
        }
    }

    // Intrusive Empty & Unified Recyclable List Helpers
    void update_bounds(std::uintptr_t lo, std::uintptr_t hi) noexcept {
        if (lo < min_addr_) min_addr_ = lo;
        if (hi > max_addr_) max_addr_ = hi;
    }

    void account_span_bounds(const BlockMeta* sp) noexcept {
        if (sp->block_kind.load(std::memory_order_relaxed) == dct8::detail::kBlockSpanHead) {
            const std::size_t sz = static_cast<std::size_t>(sp->span_blocks) * dct8::detail::kBlockSize;
            update_bounds(sp->block_addr, sp->block_addr + sz);
            bytes_since_gc_ += sz;
        } else {
            auto*                cl   = dct8::detail::chunk_layout_from_addr(sp->block_addr);
            const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(cl);
            update_bounds(base, base + cl->header.mmap_bytes);
            bytes_since_gc_ += cl->header.mmap_bytes;
        }
    }

    void push_empty_block(std::uint16_t w, BlockMeta* m) noexcept {
        if (w >= 2U && w <= dct8::detail::kMaxSmallWords) {
            m->next_gen = free_by_w_[w]; free_by_w_[w] = m; free_dirty_mask_ |= (1ULL << w);
        } else {
            m->next_gen = free_any_; free_any_ = m;
        }
        ++empty_count_;
    }

    void reset_block_to_empty(BlockMeta* m) noexcept {
        if (m->needs_lazy_sweep != 0U) { m->fast_full_tag = 0ULL; m->needs_lazy_sweep = 0U; }
        m->wp_state = dct8::detail::kWpNursery;
        m->capacity = m->live_slots = 0U;
        m->survive_age = m->is_recycled = m->in_mark_queue = 0U;
        push_empty_block(m->word_stride, m);
    }

    BlockMeta* pop_empty_matching(std::uint16_t w, bool is_small) noexcept {
        if (!is_small || (free_dirty_mask_ & (1ULL << w)) == 0ULL) return nullptr;
        BlockMeta* m  = free_by_w_[w];
        free_by_w_[w] = std::exchange(m->next_gen, nullptr);
        if (!free_by_w_[w]) free_dirty_mask_ &= ~(1ULL << w);
        --empty_count_;
        return m;
    }

    BlockMeta* pop_empty_any() noexcept {
        if (free_any_ != nullptr) {
            BlockMeta* m = free_any_;
            free_any_    = std::exchange(m->next_gen, nullptr);
            --empty_count_;
            return m;
        }
        return (free_dirty_mask_ != 0ULL)
                   ? pop_empty_matching(static_cast<std::uint16_t>(std::countr_zero(free_dirty_mask_)), true)
                   : nullptr;
    }

    void clear_all_empty_lists() noexcept {
        free_any_ = nullptr;
        for (std::uint64_t mf = std::exchange(free_dirty_mask_, 0ULL); mf != 0ULL; mf &= (mf - 1ULL)) {
            free_by_w_[std::countr_zero(mf)] = nullptr;
        }
        empty_count_ = 0;
    }

    void clear_all_recyclable() noexcept {
        for (std::uint64_t m = std::exchange(rec_dirty_ext_, 0ULL); m != 0ULL; m &= (m - 1ULL)) {
            rec_ext_[std::countr_zero(m)] = nullptr;
        }
        for (BlockMeta*& head : rec_by_type_) head = nullptr;
    }

    void push_recyclable(BlockMeta* rm) noexcept {
        if (rm->type_id != 0U) {
            BlockMeta*& head = rec_by_type_[rm->type_id - 1U];
            rm->next_recycle = head;
            head             = rm;
        } else if (rm->ext_slot < dct8::detail::EXT_BIN_COUNT) {
            rm->next_recycle       = rec_ext_[rm->ext_slot];
            rec_ext_[rm->ext_slot] = rm;
            rec_dirty_ext_ |= (1ULL << rm->ext_slot);
        }
    }

    BlockMeta* pop_recyclable_matching(const BlockLayout& lay) noexcept {
        BlockMeta** head_p = nullptr;
        if (lay.type_id != 0U) {
            head_p = &rec_by_type_[lay.type_id - 1U];
        } else if (lay.ext_slot < dct8::detail::EXT_BIN_COUNT && (rec_dirty_ext_ & (1ULL << lay.ext_slot)) != 0ULL) {
            head_p = &rec_ext_[lay.ext_slot];
        } else {
            return nullptr;
        }
        for (BlockMeta** pp = head_p; *pp != nullptr; pp = &(*pp)->next_recycle) {
            BlockMeta* cand = *pp;
            if ((lay.type_id != 0U) ? (cand->byte_stride == lay.bstride) : dct8::detail::matches_layout(cand, lay)) {
                *pp = std::exchange(cand->next_recycle, nullptr);
                if (lay.type_id == 0U && !*head_p) rec_dirty_ext_ &= ~(1ULL << lay.ext_slot);
                cand->survive_age = 0U;
                return cand;
            }
        }
        return nullptr;
    }

    // Deterministic Layer-1 Type Registration
    const TypeDesc* find_type(dct8_type_id tid) const noexcept {
        if (tid == 0U) return &dct8::detail::UNTYPED_TYPE_DESC;
        return (static_cast<std::size_t>(tid - 1U) < types_.size()) ? &types_[tid - 1U] : nullptr;
    }

    dct8_type_handle register_type(const dct8_type_meta* meta) noexcept {
        constexpr dct8_type_handle INVALID{DCT8_INVALID_TYPE, DCT8_NO_HOT_BIN, 0};
        if (!meta || meta->reclaim_mode > DCT8_RECLAIM_MANUAL || meta->scan_kind > DCT8_SCAN_CALLBACK) return INVALID;
        if (meta->align != 0 && ((meta->align & (meta->align - 1U)) != 0 || meta->align > 32768U)) return INVALID;
        if (meta->reclaim_mode == DCT8_RECLAIM_MANUAL && (meta->finalize_fn || meta->trace_fn)) return INVALID;
        if (meta->reclaim_mode == DCT8_RECLAIM_TRACED_LAZY_FIN && !meta->finalize_fn) return INVALID;
        if ((meta->scan_kind == DCT8_SCAN_CALLBACK) != (meta->trace_fn != nullptr)) return INVALID;
        if (meta->scan_kind == DCT8_SCAN_CONTIGUOUS_RANGE
            && ((meta->scan.range.count_offset != 0xFFFFU && meta->scan.range.count_bytes != 4U
                 && meta->scan.range.count_bytes != 8U)
                || (meta->byte_size > 0 && meta->scan.range.start_offset > meta->byte_size))) {
            return INVALID;
        }
        if (meta->scan_kind == DCT8_SCAN_TAGGED_SLOTS) {
            const std::uint8_t bps = meta->scan.tagged.bits_per_slot;
            if ((bps != 1U && bps != 2U && bps != 4U)
                || static_cast<std::size_t>(meta->scan.tagged.max_slots) * bps > 64U
                || meta->scan.tagged.ptr_tag >= (1U << bps)) {
                return INVALID;
            }
        }

        const std::uint16_t eff_align = (meta->align == 0) ? 8U : meta->align;
        std::uint32_t       stride    = 0;
        if (meta->byte_size > 0) {
            std::size_t eb = 0, ea = 0; std::uint16_t bs = 0; int mi = -1;
            dct8::detail::resolve_size_tier(meta->byte_size, eff_align, eb, ea, bs, mi);
            stride = (bs > 0U) ? bs : static_cast<std::uint32_t>(dct8::detail::align_up(eb, ea));
        }
        const bool want_hot = (meta->flags & DCT8_TYPE_HOT_BIN) != 0U;
        if (want_hot && (meta->byte_size == 0 || stride > dct8::detail::kMaxSmallSize || next_hot_bin_ >= DCT8_HOT_BIN_COUNT)) {
            return INVALID;
        }
        if (types_.size() + 1U >= 0xFFFFU) return INVALID;

        const std::uint16_t hot_bin  = want_hot ? next_hot_bin_++ : static_cast<std::uint16_t>(DCT8_NO_HOT_BIN);
        const std::uint64_t bm64     = (meta->scan_kind == DCT8_SCAN_BITMAP64) ? meta->scan.bitmap64 : 0ULL;
        const std::uint8_t  noscan   = (meta->scan_kind == DCT8_SCAN_POINTER_FREE
                                        || (meta->scan_kind == DCT8_SCAN_BITMAP64 && bm64 == 0ULL))
                                           ? 1U
                                           : 0U;
        const std::uint64_t scan_aux =
            (meta->scan_kind == DCT8_SCAN_CONTIGUOUS_RANGE)
                ? dct8::detail::pack_scan_range(meta->scan.range.start_offset, meta->scan.range.count_offset,
                                                meta->scan.range.count_bytes)
                : ((meta->scan_kind == DCT8_SCAN_TAGGED_SLOTS)
                       ? dct8::detail::pack_scan_tagged(meta->scan.tagged.tag_offset, meta->scan.tagged.slots_offset,
                                                        meta->scan.tagged.bits_per_slot, meta->scan.tagged.ptr_tag,
                                                        meta->scan.tagged.max_slots)
                       : 0ULL);
        const TypeDesc td{static_cast<dct8_type_id>(types_.size() + 1U),
                          hot_bin, meta->byte_size, stride, eff_align, meta->reclaim_mode, meta->scan_kind,
                          meta->flags, noscan, bm64, scan_aux, meta->trace_fn, meta->finalize_fn};
        types_.push_back(td);
        rec_by_type_.push_back(nullptr);
        return {td.type_id, td.hot_bin, td.stride_bytes};
    }

    // Off-Heap Roots & Custom VM Root Walkers
    std::uintptr_t* alloc_root_slot(std::uintptr_t init_val) noexcept {
        has_persistent_roots_ = true;
        ++live_roots_;
        std::uintptr_t* slot = nullptr;
        if (!free_root_slots_.empty()) {
            slot = free_root_slots_.back();
            free_root_slots_.pop_back();
        } else if (inline_roots_used_ < INLINE_ROOT_CAP) {
            slot = &inline_roots_[inline_roots_used_++];
        } else {
            if (root_slabs_.empty() || root_slab_pos_ >= 4096U) {
                auto* slab = static_cast<std::uintptr_t*>(std::calloc(4096U, sizeof(std::uintptr_t)));
                if (!slab) std::abort();
                root_slabs_.push_back(slab);
                root_slab_pos_ = 0U;
            }
            slot = &root_slabs_.back()[root_slab_pos_++];
        }
        *slot = init_val;
        return slot;
    }

    void free_root_slot(std::uintptr_t* slot) noexcept {
        if (!slot) return;
        *slot = 0U; free_root_slots_.push_back(slot);
        if (live_roots_ > 0U) --live_roots_;
    }

    std::uint32_t add_root_walker(dct8_root_walker_fn fn, void* ctx) noexcept {
        if (!fn) return 0U;
        has_persistent_roots_ = true;
        const std::uint32_t id = next_walker_id_++;
        root_walkers_.push_back({id, fn, ctx});
        return id;
    }

    void remove_root_walker(std::uint32_t walker_id) noexcept {
        for (std::size_t i = 0; i < root_walkers_.size(); ++i) {
            if (root_walkers_[i].id == walker_id) { root_walkers_[i] = root_walkers_.back(); root_walkers_.pop_back(); return; }
        }
    }

    // Single-Owner Attach / Detach & Ephemeral Fast Reset
    void attach_owner(ThreadSlot* tls, const std::uintptr_t* sp_hi) noexcept {
        if (owner_tls_.load(std::memory_order_acquire) == tls) { ++attach_depth_; return; }
        ThreadSlot* expected = nullptr;
        if (DCT8_UNLIKELY(!owner_tls_.compare_exchange_strong(expected, tls, std::memory_order_acq_rel, std::memory_order_acquire))) {
            std::abort();
        }
        attach_depth_ = 1U;
        sp_hi_        = sp_hi;
    }

    void fast_reset_all() noexcept {
        const bool clear_cards = should_clear_cards();
        clear_all_empty_lists();
        clear_all_recyclable();
        nursery_head_ = nullptr;
        mature_head_  = nullptr;
        mature_count_ = 0;
        for (BlockMeta* m = all_blocks_; m != nullptr; m = m->next_block) {
            if (clear_cards) dct8::detail::simd_clear_block_cards(dct8::detail::block_cards_ptr(m));
            if (m->mark_clean != 0U) m->used_alloc_words = static_cast<std::uint8_t>(m->bitmap_words);
            reset_block_to_empty(m);
        }
        for (BlockMeta* sp = spans_head_; sp != nullptr;) {
            BlockMeta* nxt = sp->next_block;
            dct8::detail::free_span(sp, clear_cards);
            sp = nxt;
        }
        spans_head_              = nullptr;
        bytes_since_gc_          = 0;
        stats_.traced_live_bytes = 0;
    }

    void detach_owner(ThreadSlot* tls) noexcept {
        if (attach_depth_ > 1U) { --attach_depth_; return; }
        const bool ephemeral = !is_parcel_builder_ && !has_persistent_roots_ && live_roots_ == 0U
                               && root_walkers_.empty() && active_finalizable_blocks_ == 0U && manual_blocks_ever_ == 0U;
        if (ephemeral) {
            tls->drop_all_traced_bins_fast();
            tls->hot.active_heap = nullptr;
            if (all_blocks_ != nullptr || spans_head_ != nullptr) fast_reset_all();
        } else {
            tls->trim_all_bins();
            if (manual_ledger_ != nullptr) tls->abandon_owned_manual_blocks(manual_ledger_);
            tls->hot.active_heap = nullptr;
        }
        attach_depth_ = 0U;
        sp_hi_        = nullptr;
        owner_tls_.store(nullptr, std::memory_order_release);
    }

    // Block Acquisition, Zero-Leak Eviction Recycling, & Allocation Paths
    void maybe_collect_on_alloc(ThreadSlot& tls) noexcept {
        if (DCT8_UNLIKELY(bytes_since_gc_ >= effective_collect_bytes_)) collect_attached(tls, /*force_major=*/false);
    }

    void evict_bin(ThreadSlot& tls, std::uintptr_t& cursor, std::uintptr_t& limit, std::uint64_t* tag,
                   dct8::detail::BinMeta& bm) noexcept {
        BlockMeta* m = bm.meta;
        if (!m) { cursor = 0U; limit = 0U; if (tag) *tag = 0ULL; return; }
        const bool          is_traced = (m->reclaim_mode != DCT8_RECLAIM_MANUAL);
        const std::uint32_t span_end  = bm.span_end;
        const std::uint32_t cur_slot  = (is_traced && (m->alloc_bits_deferred != 0U || (cursor != 0U && cursor < limit)))
                                            ? dct8::detail::slot_index_fast(m, cursor, limit, span_end)
                                            : span_end;
        const std::uint32_t rem_slots = (span_end > cur_slot) ? (span_end - cur_slot) : 0U;
        const bool          was_rec   = (m->is_recycled != 0U);

        dct8::detail::trim_one_traced_bin_raw(tls, cursor, limit, bm);
        if (tag) *tag = 0ULL;
        if (!is_traced || m->capacity == 0U || m->wp_state != dct8::detail::kWpNursery) return;

        const std::uint32_t min_keep = (m->capacity >= 128U) ? 32U : ((m->capacity >= 8U) ? 2U : 1U);
        if (rem_slots >= min_keep) {
            m->is_recycled            = 1U;
            const std::uint16_t cur_w = static_cast<std::uint16_t>(cur_slot >> 6);
            m->search_word            = was_rec ? std::min<std::uint16_t>(m->search_word, cur_w) : cur_w;
            const std::size_t rem_b   = static_cast<std::size_t>(rem_slots) * m->byte_stride;
            bytes_since_gc_           = (bytes_since_gc_ > rem_b) ? (bytes_since_gc_ - rem_b) : 0U;
            push_recyclable(m);
        } else if (was_rec && m->search_word < m->bitmap_words) {
            push_recyclable(m);
        }
    }

    BlockMeta* acquire_traced_stride_block(ThreadSlot& tls, const BlockLayout& lay, bool& is_recycled_out) noexcept {
        is_recycled_out = false;
        if (DCT8_LIKELY(is_parcel_builder_ && all_blocks_ == nullptr)) {
            BlockMeta* m = dct8::detail::tls_pop_clean_block(&tls, heap_id_, /*skip_owner_store=*/true);
            if (!m) return nullptr;
            dct8::detail::configure_stride_block(m, heap_id_, lay, /*private_builder=*/true);
            m->fast_full_tag = 0ULL;
            m->in_heap_list  = 1U;
            m->next_block = m->next_gen = nullptr;
            all_blocks_ = nursery_head_ = m;
            min_addr_                   = m->block_addr;
            max_addr_                   = m->block_addr + dct8::detail::kBlockSize;
            bytes_since_gc_             = dct8::detail::kBlockSize;
            if (lay.finalize_fn != nullptr) ++active_finalizable_blocks_;
            return m;
        }

        const std::uint16_t w        = static_cast<std::uint16_t>(lay.bstride >> 3);
        const std::uint64_t want_tag = dct8::detail::compute_fast_full_tag(heap_id_, lay);
        auto prep_empty = [&](BlockMeta* m) noexcept {
            if (want_tag != 0ULL && m->fast_full_tag == want_tag && m->slot_ptr_mask == lay.ptr_mask
                && m->scan_kind == lay.scan_kind && m->needs_lazy_sweep == 0U) {
                m->capacity   = static_cast<std::uint16_t>(dct8::detail::kBlockSize / lay.bstride);
                m->ext_slot   = lay.ext_slot;
                m->live_slots = m->search_word = 0U;
                m->is_recycled = m->survive_age = m->in_mark_queue = 0U;
            } else {
                dct8::detail::configure_stride_block(m, heap_id_, lay, is_parcel_builder_, !is_parcel_builder_);
                m->fast_full_tag = 0ULL;
            }
            m->next_gen   = nursery_head_;
            nursery_head_ = m;
            if (lay.finalize_fn != nullptr) ++active_finalizable_blocks_;
            bytes_since_gc_ += dct8::detail::kBlockSize;
        };

        if (BlockMeta* m = pop_empty_matching(w, w <= dct8::detail::kMaxSmallWords)) { prep_empty(m); return m; }
        if (BlockMeta* m = pop_empty_any()) { prep_empty(m); return m; }
        if (BlockMeta* rec = pop_recyclable_matching(lay)) { is_recycled_out = true; return rec; }
        BlockMeta* m = dct8::detail::tls_pop_clean_block(&tls, heap_id_, /*skip_owner_store=*/true);
        if (!m) return nullptr;
        update_bounds(m->block_addr, m->block_addr + dct8::detail::kBlockSize);
        m->in_heap_list = 1U;
        m->next_block   = all_blocks_;
        all_blocks_     = m;
        prep_empty(m);
        return m;
    }

    BlockMeta* acquire_manual_stride_block(ThreadSlot& tls, std::uint16_t bstride, dct8_type_id type_id,
                                           std::uint8_t bin_kind, std::uint8_t bin_idx) noexcept {
        BlockMeta* m = dct8::detail::tls_pop_clean_block(&tls, heap_id_, /*skip_owner_store=*/true);
        if (!m) return nullptr;
        auto* ml = ensure_manual_ledger();
        ++manual_blocks_ever_;
        m->block_kind.store(dct8::detail::kBlockFree, std::memory_order_relaxed);
        dct8::detail::configure_stride_block(
            m, heap_id_,
            dct8::detail::make_layout(bstride, type_id, DCT8_RECLAIM_MANUAL, DCT8_SCAN_POINTER_FREE, 0ULL, 0ULL,
                                      nullptr, nullptr, dct8::detail::EXT_BIN_NONE),
            /*private_builder=*/false, /*skip_zero_alloc_bits=*/false);
        m->fast_full_tag      = 0ULL;
        m->manual_ledger      = ml;
        m->local_freed = m->local_alloc_closed = 0U;
        m->manual_bin_kind                     = bin_kind;
        m->manual_bin_idx                      = bin_idx;
        m->owner_tls.store(&tls, std::memory_order_relaxed);
        dct8::detail::manual_list_push(tls.owned_manual_head, m);
        m->owner_heap_id.store(heap_id_, std::memory_order_release);
        m->block_kind.store(dct8::detail::kBlockStride, std::memory_order_release);
        return m;
    }

    void* alloc_tier3_or_large(const BlockLayout& lay, std::size_t eff_bytes, std::size_t eff_align) noexcept {
        const std::size_t al       = std::max<std::size_t>(eff_align, 16U);
        const std::size_t bytes    = std::max<std::size_t>(eff_bytes, 16U);
        const bool        is_tier3 = (al <= dct8::detail::kBlockSize && bytes <= dct8::detail::kMaxSpanBytes);

        dct8::detail::ManualLedger* ml = nullptr;
        if (lay.reclaim_mode == DCT8_RECLAIM_MANUAL) {
            ml = ensure_manual_ledger();
            ml->active_refs.fetch_add(1U, std::memory_order_relaxed);
        }

        BlockMeta*  sp    = nullptr;
        std::size_t nblks = 0;
        if (is_tier3) {
            nblks = dct8::detail::align_up(bytes, dct8::detail::kBlockSize) >> dct8::detail::kBlockShift;
            sp    = dct8::detail::pool_alloc_blocks(heap_id_, nblks);
        } else {
            sp = dct8::detail::pool_alloc_large_span(heap_id_, bytes, al, lay, ml);
        }
        if (!sp) {
            if (ml != nullptr) dct8::detail::release_manual_ledger(ml);
            return nullptr;
        }
        if (is_tier3) {
            if (ml != nullptr) sp->block_kind.store(dct8::detail::kBlockFree, std::memory_order_relaxed);
            sp->span_blocks = static_cast<std::uint8_t>(nblks);
            dct8::detail::init_span_layout_meta(*sp, lay, bytes, ml);
            if (ml != nullptr) {
                dct8::detail::link_abandoned_manual_span(ml, sp);
                sp->block_kind.store(dct8::detail::kBlockSpanHead, std::memory_order_release);
            }
        }
        if (ml != nullptr) { ++manual_blocks_ever_; return reinterpret_cast<void*>(sp->block_addr); }

        account_span_bounds(sp);
        if (lay.finalize_fn != nullptr) ++active_finalizable_blocks_;
        sp->touched_epoch = epoch_;
        sp->next_block    = spans_head_;
        spans_head_       = sp;
        return reinterpret_cast<void*>(sp->block_addr);
    }

    std::uintptr_t claim_recycled_run(BlockMeta* m, std::uintptr_t& cursor, std::uintptr_t& limit,
                                      dct8::detail::BinMeta& bm, std::uint16_t bstride) noexcept {
        dct8::detail::finish_lazy_sweep(m);
        auto [s_beg, s_end] = dct8::detail::find_free_slot_run(m);
        if (s_beg >= s_end) return 0U;
        bytes_since_gc_ += static_cast<std::size_t>(s_end - s_beg) * bstride;
        dct8::detail::set_slot_range_bits(m->alloc_bits, s_beg, s_end);
        if (m->mark_clean != 0U) {
            m->used_alloc_words = std::max<std::uint8_t>(m->used_alloc_words, static_cast<std::uint8_t>((s_end + 63U) >> 6));
        }
        const std::uintptr_t p0 = m->block_addr + static_cast<std::size_t>(s_beg) * bstride;
        cursor                  = p0;
        limit                   = m->block_addr + static_cast<std::size_t>(s_end) * bstride;
        bm.span_end             = s_end;
        return p0;
    }

    std::uintptr_t refill_traced_bin_raw(ThreadSlot& tls, std::uintptr_t& bin_cursor, std::uintptr_t& bin_limit,
                                         std::uint64_t* bin_tag, dct8::detail::BinMeta& bm, const BlockLayout& lay) noexcept {
        maybe_collect_on_alloc(tls);

        if (BlockMeta* cur_m = bm.meta) {
            if (!dct8::detail::matches_layout(cur_m, lay)) {
                evict_bin(tls, bin_cursor, bin_limit, bin_tag, bm);
            } else if (bin_cursor != 0U && bin_cursor + lay.bstride <= bin_limit) {
                return bin_cursor; // Equivalent BlockLayout (only tag differed): reuse in-place!
            } else if (cur_m->is_recycled != 0U && cur_m->search_word < cur_m->bitmap_words) {
                if (const std::uintptr_t p0 = claim_recycled_run(cur_m, bin_cursor, bin_limit, bm, lay.bstride)) return p0;
            } else if (cur_m->alloc_bits_deferred != 0U) {
                dct8::detail::trim_one_traced_bin_raw(tls, bin_cursor, bin_limit, bm);
                if (bin_tag) *bin_tag = 0ULL;
            }
        }

        const std::uint64_t fast_tag = dct8::detail::compute_fast_full_tag(heap_id_, lay);
        for (;;) {
            bool       is_recycled = false;
            BlockMeta* m           = acquire_traced_stride_block(tls, lay, is_recycled);
            if (!m) return 0U;
            __atomic_store_n(&bm.meta, m, __ATOMIC_RELAXED);
            if (!is_recycled) {
                if (is_parcel_builder_ && m->mark_clean != 0U) {
                    m->alloc_bits_deferred = 1U;
                    m->fast_full_tag       = 0ULL;
                } else if (fast_tag == 0ULL || m->fast_full_tag != fast_tag) {
                    dct8::detail::fill_alloc_bits_full(m->alloc_bits, m->capacity);
                    m->used_alloc_words = static_cast<std::uint8_t>(m->bitmap_words);
                    m->fast_full_tag    = fast_tag;
                }
                const std::uintptr_t p0 = m->block_addr;
                bin_cursor              = p0;
                bin_limit               = p0 + static_cast<std::size_t>(m->capacity) * lay.bstride;
                bm.span_end             = m->capacity;
                return p0;
            }
            if (const std::uintptr_t p0 = claim_recycled_run(m, bin_cursor, bin_limit, bm, lay.bstride)) return p0;
        }
    }

    template <typename DirtyMask>
    void* alloc_traced_in_bin(ThreadSlot& tls, std::uintptr_t& cursor, std::uintptr_t& limit, std::uint64_t* tag,
                              dct8::detail::BinMeta& bm, std::uint64_t want_tag, const BlockLayout& lay,
                              DirtyMask& dirty_mask, DirtyMask dirty_bit) noexcept {
        const bool hit = tag ? (*tag == want_tag)
                             : (bm.meta != nullptr && bm.meta->type_id == lay.type_id && bm.meta->byte_stride == lay.bstride);
        if (hit && cursor != 0U && cursor + lay.bstride <= limit) {
            const std::uintptr_t p = cursor;
            cursor                 = p + lay.bstride;
            return reinterpret_cast<void*>(p);
        }
        const std::uintptr_t p = refill_traced_bin_raw(tls, cursor, limit, tag, bm, lay);
        if (!p) return nullptr;
        dirty_mask |= dirty_bit;
        if (tag) *tag = want_tag;
        cursor = p + lay.bstride;
        return reinterpret_cast<void*>(p);
    }

    void* alloc_traced_in_ext_bin(ThreadSlot& tls, std::uint8_t slot, std::uint64_t tag, const BlockLayout& lay) noexcept {
        return alloc_traced_in_bin(tls, tls.ext_bins[slot].cursor, tls.ext_bins[slot].limit, &tls.ext_bins[slot].tag,
                                   tls.ext_meta[slot], tag, lay, tls.dirty_ext_bins, std::uint64_t{1} << slot);
    }

    void* alloc_manual_in_bin(ThreadSlot& tls, std::uintptr_t& cursor, std::uintptr_t& limit, std::uint64_t* tag,
                              dct8::detail::BinMeta& bm, std::uint16_t bstride, dct8_type_id type_id,
                              std::uint64_t want_tag, std::uint8_t bin_kind, std::uint8_t bin_idx) noexcept {
        auto reset_cursor = [&](BlockMeta* m) noexcept {
            cursor      = m->block_addr + bstride;
            limit       = m->block_addr + static_cast<std::size_t>(m->capacity) * bstride;
            bm.span_end = m->capacity;
            return reinterpret_cast<void*>(m->block_addr);
        };
        if (BlockMeta* cur_m = bm.meta) {
            if (cur_m->reclaim_mode == DCT8_RECLAIM_MANUAL && cur_m->byte_stride == bstride
                && cur_m->type_id == type_id && (!tag || *tag == want_tag)) {
                if (cursor != 0U && cursor + bstride <= limit) {
                    const std::uintptr_t p = cursor;
                    cursor                 = p + bstride;
                    return reinterpret_cast<void*>(p);
                }
                const std::uint32_t used = dct8::detail::slot_index_fast(cur_m, cursor, limit, bm.span_end);
                if (cur_m->local_freed == used && cur_m->remote_state.load(std::memory_order_relaxed) == 0ULL) {
                    cur_m->local_freed = 0U;
#if DCT8_MANUAL_AUDIT_DF
                    for (std::size_t i = 0; i < cur_m->bitmap_words; ++i) cur_m->mark_bits[i] = 0ULL;
#endif
                    return reset_cursor(cur_m);
                }
                bm.meta = nullptr; bm.span_end = 0U; cursor = limit = 0U;
                if (tag) *tag = 0ULL;
                dct8::detail::close_or_abandon_manual_block(tls, cur_m, used);
            } else {
                evict_bin(tls, cursor, limit, tag, bm);
            }
        }
        BlockMeta* m = acquire_manual_stride_block(tls, bstride, type_id, bin_kind, bin_idx);
        if (!m) return nullptr;
        if (tag) *tag = want_tag;
        bm.meta       = m;
        return reset_cursor(m);
    }

    void* alloc_from_spec(ThreadSlot& tls, const TypeSpec* spec, std::size_t dyn_bytes, std::size_t dyn_align = 0) noexcept {
        const std::uint64_t scan_aux = (spec->scan_kind == DCT8_SCAN_CONTIGUOUS_RANGE) ? spec->ptr_mask : 0ULL;
        const std::uint64_t ptr_mask = (spec->scan_kind == DCT8_SCAN_BITMAP64) ? spec->ptr_mask : 0ULL;

        std::uint16_t bstride = 0;
        int           med_idx = -1;
        std::uint8_t  slot    = dct8::detail::EXT_BIN_NONE;
        if (dyn_bytes == 0U && dyn_align == 0U && spec->fast_slot < dct8::detail::EXT_BIN_COUNT) {
            bstride = static_cast<std::uint16_t>(spec->stride);
            slot    = spec->fast_slot;
            med_idx = (slot < dct8::detail::EXT_TIER2_COUNT) ? static_cast<int>(slot) : -1;
        } else {
            std::size_t eff_bytes = 0, eff_align = 0;
            const std::size_t req_align = (dyn_align > 0U) ? std::max<std::size_t>(dyn_align, spec->align) : spec->align;
            if (!dct8::detail::resolve_size_tier((dyn_bytes > 0U) ? dyn_bytes : spec->stride, req_align,
                                                 eff_bytes, eff_align, bstride, med_idx)) {
                return nullptr;
            }
            if (bstride == 0U) {
                maybe_collect_on_alloc(tls);
                return alloc_tier3_or_large(
                    dct8::detail::make_layout(0U, 0U, DCT8_RECLAIM_TRACED, spec->scan_kind, ptr_mask, scan_aux,
                                              spec->trace_fn, spec->finalize_fn),
                    eff_bytes, eff_align);
            }
            slot = (med_idx >= 0) ? static_cast<std::uint8_t>(med_idx)
                                  : dct8::detail::ext_small_slot(
                                        bstride >> 3, spec->scan_kind, spec->finalize_fn != nullptr, ptr_mask);
        }
        return alloc_traced_in_ext_bin(
            tls, slot, dct8::detail::ext_bin_tag_for_spec(spec, bstride, med_idx),
            dct8::detail::make_layout(bstride, 0U, DCT8_RECLAIM_TRACED, spec->scan_kind, ptr_mask, scan_aux,
                                      spec->trace_fn, spec->finalize_fn, slot));
    }

    void* alloc_from_type(ThreadSlot& tls, dct8_type_id type_id, std::size_t dyn_bytes, std::size_t dyn_align) noexcept {
        const TypeDesc* td = find_type(type_id);
        if (!td) return nullptr;
        std::size_t   eff_bytes = 0, eff_align = 0;
        std::uint16_t bstride   = 0;
        int           med_idx   = -1;
        const std::size_t req_align = (dyn_align > 0) ? std::max<std::size_t>(dyn_align, td->align) : td->align;
        if (!dct8::detail::resolve_size_tier((dyn_bytes > 0) ? dyn_bytes : td->byte_size, req_align,
                                             eff_bytes, eff_align, bstride, med_idx)) {
            return nullptr;
        }
        if (bstride == 0U) {
            if (td->reclaim_mode != DCT8_RECLAIM_MANUAL) maybe_collect_on_alloc(tls);
            return alloc_tier3_or_large(
                dct8::detail::make_layout(0U, td->type_id, td->reclaim_mode, td->scan_kind, td->bitmap64, td->scan_aux,
                                          td->trace_fn, td->finalize_fn),
                eff_bytes, eff_align);
        }

        const bool         use_hot   = (td->hot_bin < DCT8_HOT_BIN_COUNT && dyn_bytes == 0 && bstride == td->stride_bytes);
        const bool         is_manual = (td->reclaim_mode == DCT8_RECLAIM_MANUAL);
        const std::uint8_t slot =
            (med_idx >= 0) ? static_cast<std::uint8_t>(med_idx)
                           : dct8::detail::ext_small_slot(bstride >> 3, is_manual ? DCT8_SCAN_POINTER_FREE : td->scan_kind,
                                                          td->finalize_fn != nullptr, is_manual ? td->type_id : td->bitmap64);
        if (is_manual) {
            void* p = use_hot
                          ? alloc_manual_in_bin(tls, tls.hot.bins[td->hot_bin].cursor, tls.hot.bins[td->hot_bin].limit,
                                                nullptr, tls.hot_meta[td->hot_bin], bstride, td->type_id, 0ULL,
                                                dct8::detail::MANUAL_BIN_HOT, static_cast<std::uint8_t>(td->hot_bin))
                          : alloc_manual_in_bin(tls, tls.ext_bins[slot].cursor, tls.ext_bins[slot].limit, &tls.ext_bins[slot].tag,
                                                tls.ext_meta[slot], bstride, td->type_id,
                                                dct8::detail::layer1_ext_tag(td->type_id, bstride, med_idx),
                                                dct8::detail::MANUAL_BIN_EXT, slot);
            if (p) { if (use_hot) tls.dirty_hot |= (1U << td->hot_bin); else tls.dirty_ext_bins |= (1ULL << slot); }
            return p;
        }
        const auto lay = dct8::detail::make_layout(
            bstride, td->type_id, td->reclaim_mode, td->scan_kind, td->bitmap64, td->scan_aux, td->trace_fn, td->finalize_fn, slot);
        if (use_hot) {
            return alloc_traced_in_bin(tls, tls.hot.bins[td->hot_bin].cursor, tls.hot.bins[td->hot_bin].limit,
                                       nullptr, tls.hot_meta[td->hot_bin], 0ULL, lay, tls.dirty_hot,
                                       std::uint32_t{1} << td->hot_bin);
        }
        return alloc_traced_in_ext_bin(tls, slot, dct8::detail::layer1_ext_tag(td->type_id, bstride, med_idx), lay);
    }

    // Pure Single-Owner Non-Atomic Mark + Lazy Sweep GC
    struct RootWalkerBatch {
        const MarkContext* ctx;
        std::uintptr_t     buf[64];
        std::size_t        cnt = 0;
        void flush() noexcept { if (cnt > 0U) { dct8::detail::simd_scan_root_range(*ctx, buf, buf + cnt); cnt = 0U; } }
    };

    static void root_walker_mark_trampoline(void* mark_ctx, const void* child_ptr) {
        if (!child_ptr) return;
        auto* b = static_cast<RootWalkerBatch*>(mark_ctx);
        b->buf[b->cnt++] = reinterpret_cast<std::uintptr_t>(child_ptr);
        if (DCT8_UNLIKELY(b->cnt == 64U)) b->flush();
    }

    void promote_and_seal_nursery() noexcept {
        if (cfg_.barrier_mode != DCT8_BARRIER_CARD_TABLE) return;
        for (BlockMeta* m = nursery_head_; m != nullptr;) {
            BlockMeta* nxt = m->next_gen;
            if (m->capacity > 0U && m->live_slots > 0U) {
                m->next_gen = mature_head_; mature_head_ = m; ++mature_count_;
                dct8::detail::seal_mature(m, 0U);
                if (m->finalize_fn && m->needs_finalize.load(std::memory_order_acquire) != 0U) has_mature_finalizers_ = true;
            } else {
                reset_block_to_empty(m);
            }
            m = nxt;
        }
        nursery_head_ = nullptr;
        clear_all_recyclable();
        for (BlockMeta* m = mature_head_; m != nullptr; m = m->next_gen) dct8::detail::seal_mature(m, 0U);
        for (BlockMeta* sp = spans_head_; sp != nullptr; sp = sp->next_block) dct8::detail::seal_mature(sp, 0U);
    }

    void run_collection_core(const std::uintptr_t* jb_lo, const std::uintptr_t* jb_hi,
                             const std::uintptr_t* sp_lo, const std::uintptr_t* sp_hi, bool force_major) noexcept {
        const std::uint64_t t0 = dct8::detail::now_ns();
        if (epoch_ >= 254U) {
            epoch_ = 1U;
            for (BlockMeta* m = all_blocks_; m != nullptr; m = m->next_block) { dct8::detail::finish_lazy_sweep(m); m->touched_epoch = 0U; }
            for (BlockMeta* sp = spans_head_; sp != nullptr; sp = sp->next_block) sp->touched_epoch = 0U;
        } else {
            ++epoch_;
        }
        bytes_since_gc_ = 0U;
        clear_all_recyclable();

        bool has_mat_span = false;
        for (const BlockMeta* sp = spans_head_; mature_count_ == 0U && sp != nullptr && !has_mat_span; sp = sp->next_block) {
            has_mat_span = (sp->wp_state != dct8::detail::kWpNursery);
        }
        const bool gen_mode   = (cfg_.barrier_mode == DCT8_BARRIER_CARD_TABLE);
        const bool want_major = !gen_mode || force_major || has_mature_finalizers_
                                || (mature_count_ > std::max<std::size_t>(256U, major_mature_threshold_));
        const bool is_minor   = !want_major && (mature_count_ > 0U || has_mat_span);

        dct8::detail::SmallInternalVec<BlockMeta*, 64> mark_q;
        const std::uint64_t                            start_lg = dct8::detail::g_large_span_state.load(std::memory_order_acquire);
        MarkContext root_ctx{heap_id_,
                             (max_addr_ > min_addr_) ? min_addr_ : 0U,
                             (max_addr_ > min_addr_) ? (max_addr_ - min_addr_) : 0U,
                             dct8::detail::global_chunk_bitmap(), start_lg, epoch_, is_minor, &mark_q, nullptr};

        {
            dct8::detail::LargeSpanReaderGuard reader_guard(/*enter_now=*/(start_lg & 0xFFFFFFFFULL) != 0ULL);
            if (inline_roots_used_ > 0U) dct8::detail::simd_scan_root_range(root_ctx, inline_roots_, inline_roots_ + inline_roots_used_);
            for (std::size_t i = 0; i < root_slabs_.size(); ++i) {
                const std::size_t len = (i + 1U == root_slabs_.size()) ? root_slab_pos_ : 4096U;
                if (len > 0U) dct8::detail::simd_scan_root_range(root_ctx, root_slabs_[i], root_slabs_[i] + len);
            }
            if (!root_walkers_.empty()) {
                RootWalkerBatch rw_batch{&root_ctx, {}, 0U};
                for (const auto& rw : root_walkers_) rw.fn(rw.ctx, &root_walker_mark_trampoline, &rw_batch);
                rw_batch.flush();
            }
            if (jb_lo && jb_hi) dct8::detail::simd_scan_raw_range(root_ctx, jb_lo, jb_hi);
            if (sp_lo && sp_hi && sp_lo < sp_hi) dct8::detail::simd_scan_raw_range(root_ctx, sp_lo, sp_hi);

            if (is_minor) {
                for (BlockMeta* m = mature_head_; m != nullptr; m = m->next_gen) {
                    if (m->is_noscan == 0U && dct8::detail::simd_has_dirty_cards(dct8::detail::block_cards_ptr(m)) != 0U
                        && !dct8::detail::simd_scan_dirty_mature_block(root_ctx, m)) {
                        dct8::detail::seal_mature(m, 0U);
                    }
                }
                for (BlockMeta* sp = spans_head_; sp != nullptr; sp = sp->next_block) {
                    if (sp->is_noscan != 0U || sp->wp_state == dct8::detail::kWpNursery || !dct8::detail::is_span_dirty(sp)) continue;
                    bool        saw_young = false;
                    MarkContext span_ctx  = root_ctx;
                    span_ctx.saw_young    = &saw_young;
                    dct8::detail::simd_scan_object_payload(span_ctx, sp->block_addr, sp->span_bytes, sp->scan_kind,
                                                           sp->slot_ptr_mask, sp->scan_aux, sp->trace_fn);
                    if (!saw_young) dct8::detail::seal_mature(sp, 0U);
                }
            }

            while (!mark_q.empty()) {
                BlockMeta* m = mark_q.back();
                mark_q.pop_back();
                m->in_mark_queue = 0U;
                if (DCT8_UNLIKELY(m->recip24 == 0U)) {
                    dct8::detail::simd_scan_object_payload(root_ctx, m->block_addr, m->span_bytes, m->scan_kind,
                                                           m->slot_ptr_mask, m->scan_aux, m->trace_fn);
                } else {
                    dct8::detail::simd_scan_stride_wavefront(root_ctx, m);
                }
            }
        }

        // 2. Lazy Sweep + Deterministic Finalization
        BlockMeta*  new_nursery = nullptr;
        BlockMeta*  new_mature  = is_minor ? mature_head_ : nullptr;
        std::size_t new_mat_cnt = is_minor ? mature_count_ : 0U;
        std::size_t live_bytes = 0U, scanned_nursery = 0U, freed_nursery = 0U;
        bool        any_mature_fin = false;

        if (is_minor) {
            for (BlockMeta* m = mature_head_; m != nullptr; m = m->next_gen) {
                live_bytes += static_cast<std::size_t>(m->live_slots) * m->byte_stride;
                if (m->finalize_fn && m->needs_finalize.load(std::memory_order_acquire) != 0U) any_mature_fin = true;
            }
        }

        auto sweep_stride_list = [&](BlockMeta* head) noexcept {
            for (BlockMeta* m = head; m != nullptr;) {
                BlockMeta*         nxt    = m->next_gen;
                const std::uint8_t old_wp = m->wp_state;
                if (old_wp == dct8::detail::kWpNursery) ++scanned_nursery;
                const bool is_fin = m->finalize_fn && (m->needs_finalize.load(std::memory_order_acquire) != 0U);

                if (m->touched_epoch != epoch_) {
                    if (old_wp == dct8::detail::kWpNursery) ++freed_nursery;
                    if (DCT8_UNLIKELY(is_fin)) dct8::detail::run_all_allocated_finalizers(m);
                    if (m->finalize_fn != nullptr) { --active_finalizable_blocks_; m->finalize_fn = nullptr; }
                    reset_block_to_empty(m);
                    m = nxt;
                    continue;
                }

                std::uint16_t live = m->live_slots;
                if (DCT8_UNLIKELY(is_fin)) {
                    live = dct8::detail::simd_sweep_block(m, /*run_finalizers=*/true);
                } else {
                    m->needs_lazy_sweep = m->is_recycled = 1U;
                    m->fast_full_tag                     = 0ULL;
                    m->search_word                       = 0U;
                }
                if (m->survive_age < 250U) ++m->survive_age;

                if (gen_mode && (old_wp != dct8::detail::kWpNursery || (m->survive_age >= 3U && live > ((m->capacity * 3U) / 5U)))) {
                    if (is_fin) any_mature_fin = true;
                    if (old_wp == dct8::detail::kWpNursery) dct8::detail::seal_mature(m, 1U);
                    m->next_gen = new_mature; new_mature = m; ++new_mat_cnt;
                } else {
                    m->next_gen = new_nursery; new_nursery = m;
                    if (live <= (m->capacity / 2U)) push_recyclable(m);
                }
                live_bytes += static_cast<std::size_t>(live) * m->byte_stride;
                m = nxt;
            }
        };

        sweep_stride_list(nursery_head_);
        if (!is_minor) sweep_stride_list(mature_head_);
        nursery_head_ = new_nursery;
        mature_head_  = new_mature;
        mature_count_ = new_mat_cnt;

        const bool clear_cards = should_clear_cards();
        BlockMeta* new_spans   = nullptr;
        for (BlockMeta* sp = spans_head_; sp != nullptr;) {
            BlockMeta* nxt   = sp->next_block;
            const bool alive = (is_minor && sp->wp_state != dct8::detail::kWpNursery) || (sp->touched_epoch == epoch_);
            if (alive) {
                if (!is_minor && gen_mode) {
                    if (nursery_head_ == nullptr) dct8::detail::seal_mature(sp, 0U);
                    else if (sp->wp_state == dct8::detail::kWpNursery) dct8::detail::seal_mature(sp, 1U);
                }
                if (sp->finalize_fn && sp->needs_finalize.load(std::memory_order_acquire) != 0U
                    && sp->wp_state != dct8::detail::kWpNursery) {
                    any_mature_fin = true;
                }
                sp->next_block = new_spans; new_spans = sp;
                live_bytes += sp->span_bytes;
            } else {
                if (sp->finalize_fn != nullptr) {
                    if (sp->needs_finalize.load(std::memory_order_acquire) != 0U) {
                        sp->finalize_fn(reinterpret_cast<void*>(sp->block_addr));
                    }
                    --active_finalizable_blocks_;
                }
                dct8::detail::free_span(sp, clear_cards);
            }
            sp = nxt;
        }
        spans_head_            = new_spans;
        has_mature_finalizers_ = any_mature_fin;

        if (force_major && gen_mode) promote_and_seal_nursery();
        if (!is_minor) major_mature_threshold_ = std::max<std::size_t>(512U, mature_count_ * 2U);

        const std::size_t keep_empty = std::max<std::size_t>(64U, effective_collect_bytes_ >> dct8::detail::kBlockShift);
        if (empty_count_ > keep_empty) {
            dct8::detail::InternalVec<BlockMeta*> to_return;
            to_return.reserve(empty_count_ - keep_empty);
            for (std::size_t k = 0, ex = empty_count_ - keep_empty; k < ex; ++k) {
                BlockMeta* eb = pop_empty_any();
                if (!eb) break;
                eb->in_heap_list = 0U;
                to_return.push_back(eb);
            }
            for (BlockMeta** pp = &all_blocks_; *pp != nullptr;) {
                if ((*pp)->in_heap_list == 0U) *pp = (*pp)->next_block;
                else pp = &(*pp)->next_block;
            }
            if (!to_return.empty()) dct8::detail::pool_free_block_list(to_return.data(), to_return.size(), clear_cards);
        }

        const auto&         sizing      = dct8::detail::detected_cache_sizing();
        const std::size_t   max_t       = allow_adaptive_expand_
                                              ? std::max(resolved_collect_bytes_ * 4U, sizing.default_collect_bytes * 3U)
                                              : (resolved_collect_bytes_ * 2U);
        std::size_t         next_t      = std::clamp(live_bytes * 4U, resolved_collect_bytes_, max_t);
        const std::uint64_t end_ns      = dct8::detail::now_ns();
        const std::uint64_t pause       = end_ns - t0;
        const bool          low_reclaim = is_minor && (scanned_nursery >= 4U) && (freed_nursery * 4U < scanned_nursery);
        const bool          high_pause  = (last_gc_end_ns_ > 0 && t0 > last_gc_end_ns_) && (pause * 5ULL > (t0 - last_gc_end_ns_));
        if (low_reclaim || high_pause) {
            next_t = std::min(max_t, std::max(next_t, allow_adaptive_expand_ ? (effective_collect_bytes_ + (effective_collect_bytes_ >> 1)) : max_t));
        } else if (allow_adaptive_expand_ && last_gc_end_ns_ > 0 && t0 > last_gc_end_ns_ && effective_collect_bytes_ > next_t) {
            next_t = effective_collect_bytes_;
        }
        last_gc_end_ns_          = end_ns;
        effective_collect_bytes_ = next_t;
        ++stats_.collections;
        if (is_minor) ++stats_.minor_collections; else ++stats_.major_collections;
        stats_.traced_live_bytes = live_bytes;
        stats_.last_pause_ns     = pause;
        if (pause > stats_.max_pause_ns) stats_.max_pause_ns = pause;
    }

    DCT8_NOINLINE void collect_attached(ThreadSlot& tls, bool force_major) noexcept {
        if (tls.in_gc_internal) return;
        tls.in_gc_internal = true;
        tls.trim_all_bins();
        jmp_buf reg_snapshot;
        (void)_setjmp(reg_snapshot);
        std::uintptr_t sp_marker = 0;
        asm volatile("" : "+m"(sp_marker));
        const std::uintptr_t  st     = dct8::detail::ensure_stack_top(tls);
        const std::uintptr_t  lo_val = reinterpret_cast<std::uintptr_t>(&sp_marker);
        const std::uintptr_t  hi_val = reinterpret_cast<std::uintptr_t>(sp_hi_);
        const std::uintptr_t* eff_hi = (st > lo_val + 64U && (hi_val == 0U || hi_val > st - 64U))
                                           ? reinterpret_cast<const std::uintptr_t*>(st - 64U)
                                           : sp_hi_;
        const auto* jb_lo = reinterpret_cast<const std::uintptr_t*>(&reg_snapshot);
        run_collection_core(jb_lo, jb_lo + (sizeof(jmp_buf) / sizeof(std::uintptr_t)), &sp_marker, eff_hi, force_major);
        tls.in_gc_internal = false;
    }

    void collect() noexcept {
        ThreadSlot* tls = dct8::detail::current_thread_slot_try();
        if (tls && tls->in_gc_internal) return;
        if (tls && tls->hot.active_heap == this) { collect_attached(*tls, /*force_major=*/true); return; }
        ThreadSlot* self     = tls ? tls : dct8::detail::current_thread_slot_get();
        ThreadSlot* expected = nullptr;
        const bool  claimed  = owner_tls_.compare_exchange_strong(expected, self, std::memory_order_acq_rel, std::memory_order_acquire);
        if (!claimed && expected != self) std::abort();
        run_collection_core(nullptr, nullptr, nullptr, nullptr, /*force_major=*/true);
        if (claimed) owner_tls_.store(nullptr, std::memory_order_release);
    }

    void read_stats(dct8_heap_stats* out) const noexcept {
        if (!out) return;
        dct8_heap_stats st  = stats_;
        std::uint64_t   man = 0ULL;
        if (manual_ledger_ != nullptr) {
            man += dct8::detail::sum_abandoned_manual_bytes(manual_ledger_);
            if (ThreadSlot* t = owner_tls_.load(std::memory_order_acquire); t != nullptr) {
                for (BlockMeta* m = t->owned_manual_head; m != nullptr; m = m->manual_next) {
                    if (m->manual_ledger != manual_ledger_) continue;
                    const std::uint32_t rf = static_cast<std::uint32_t>(
                        m->remote_state.load(std::memory_order_acquire) & dct8::detail::MANUAL_REMOTE_FREED_MASK);
                    const std::uint64_t freed_b = (static_cast<std::uint64_t>(m->local_freed) + rf) * m->byte_stride;
                    std::uint64_t       used_b  = 0ULL;
                    if (m->local_alloc_closed != 0U) {
                        used_b = static_cast<std::uint64_t>(m->local_alloc_closed) * m->byte_stride;
                    } else if (m->manual_bin_kind != dct8::detail::MANUAL_BIN_NONE) {
                        const std::uintptr_t cur = (m->manual_bin_kind == dct8::detail::MANUAL_BIN_HOT)
                                                       ? t->hot.bins[m->manual_bin_idx].cursor
                                                       : t->ext_bins[m->manual_bin_idx].cursor;
                        if (cur >= m->block_addr && cur <= m->block_addr + dct8::detail::kBlockSize) used_b = cur - m->block_addr;
                    }
                    if (used_b > freed_b) man += (used_b - freed_b);
                }
            }
        }
        st.manual_live_bytes = man; *out = st;
    }

    void rollback_failed_ctor(void* ptr) noexcept {
        if (!ptr) return;
        const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(ptr);
        BlockMeta*           m    = dct8::detail::resolve_from_chunk_header(addr, dct8::detail::radix_lookup_inline(addr));
        if (!m) return;
        const std::uint8_t bk = m->block_kind.load(std::memory_order_relaxed);
        if (bk == dct8::detail::kBlockStride) {
            if (DCT8_UNLIKELY(m->alloc_bits_deferred != 0U)) {
                dct8::detail::set_slot_range_bits(m->alloc_bits, 0U, m->capacity);
                m->alloc_bits_deferred = 0U;
                m->used_alloc_words    = static_cast<std::uint8_t>(m->bitmap_words);
            }
            const std::uint32_t slot = static_cast<std::uint32_t>(
                (static_cast<std::uint64_t>((addr & dct8::detail::kBlockMask) >> 3) * m->recip24) >> 24);
            if (slot < m->capacity) { m->alloc_bits[slot >> 6] &= ~(1ULL << (slot & 63U)); m->fast_full_tag = 0ULL; }
        } else if (bk == dct8::detail::kBlockSpanHead || bk == dct8::detail::kBlockLargeSpan) {
            m->needs_finalize.store(0U, std::memory_order_relaxed);
            m->is_noscan = 1U;
        }
    }

    // Zero-Copy Parcel Seal & O(1) Adopt
#ifndef NDEBUG
    void debug_verify_no_parcel_escape(void* root) const noexcept {
        dct8::detail::LargeSpanReaderGuard guard(/*enter_now=*/true);
        auto check_ptr = [&](std::uintptr_t cand) noexcept {
            if (cand == 0U) return;
            BlockMeta* target = dct8::detail::resolve_from_chunk_header(cand, dct8::detail::radix_lookup_inline(cand));
            if (!target || target->reclaim_mode == DCT8_RECLAIM_MANUAL) return;
            const std::uint32_t owner = target->owner_heap_id.load(std::memory_order_acquire);
            assert((owner == 0U || owner == heap_id_) && "dct8::parcel escape violation!");
        };
        if (root != nullptr) {
            const std::uintptr_t raddr = reinterpret_cast<std::uintptr_t>(root);
            assert(dct8::detail::radix_lookup_inline(raddr) != nullptr && "parcel root must be in parcel builder!");
            check_ptr(raddr);
        }
        for (BlockMeta* m = all_blocks_; m != nullptr; m = m->next_block) {
            if (m->capacity == 0U || m->is_noscan != 0U || m->scan_kind != DCT8_SCAN_BITMAP64) continue;
            dct8::detail::finish_lazy_sweep(m);
            for (std::size_t sw = 0; sw < m->bitmap_words; ++sw) {
                for (std::uint64_t am = m->alloc_bits[sw]; am != 0ULL; am &= (am - 1ULL)) {
                    const auto* words = reinterpret_cast<const std::uint64_t*>(
                        m->block_addr + ((sw << 6) + std::countr_zero(am)) * m->byte_stride);
                    for (std::uint64_t pm = m->slot_ptr_mask; pm != 0ULL; pm &= (pm - 1ULL)) {
                        const std::size_t f = static_cast<std::size_t>(std::countr_zero(pm));
                        if (f < m->word_stride) check_ptr(static_cast<std::uintptr_t>(words[f]));
                    }
                }
            }
        }
    }
#endif

    dct8_parcel seal_parcel(void* root) noexcept {
        assert(live_roots_ == 0U && "dct8::root<T> must not outlive dct8::pack()");
#ifndef NDEBUG
        debug_verify_no_parcel_escape(root);
#endif
        BlockMeta* parcel_head = nullptr;
        for (BlockMeta* m = all_blocks_; m != nullptr;) {
            BlockMeta* nxt      = m->next_block;
            bool       has_live = (m->capacity > 0U);
            if (DCT8_UNLIKELY(has_live && m->needs_lazy_sweep != 0U)) { dct8::detail::finish_lazy_sweep(m); has_live = (m->live_slots > 0U); }
            if (DCT8_UNLIKELY(!has_live)) {
                dct8::detail::pool_free_blocks(m, 1U, /*clear_cards=*/false);
            } else {
                m->owner_heap_id.store(dct8::detail::PARCEL_OWNER_ID, std::memory_order_release);
                m->type_id      = 0U;
                m->ext_slot     = dct8::detail::compute_ext_slot_for_block(m->byte_stride, m->scan_kind, m->finalize_fn != nullptr, m->slot_ptr_mask);
                m->in_heap_list = 0U;
                if (DCT8_UNLIKELY(m->mark_clean == 0U)) {
                    m->wp_state = dct8::detail::kWpNursery; m->touched_epoch = 0U; m->in_mark_queue = 0U;
                    m->survive_age = 0U; m->fast_full_tag = 0ULL;
                }
                m->next_gen = nullptr; m->next_recycle = nullptr; m->next_block = parcel_head; parcel_head = m;
            }
            m = nxt;
        }
        for (BlockMeta* sp = spans_head_; sp != nullptr;) {
            BlockMeta* nxt = sp->next_block;
            dct8::detail::relabel_span_owner(sp, dct8::detail::PARCEL_OWNER_ID);
            sp->type_id = 0U;
            sp->wp_state = dct8::detail::kWpNursery;
            sp->touched_epoch = sp->in_mark_queue = 0U;
            sp->next_gen = sp->next_recycle = nullptr;
            sp->next_block = parcel_head;
            parcel_head    = sp;
            sp             = nxt;
        }

        all_blocks_ = spans_head_ = nursery_head_ = mature_head_ = nullptr;
        mature_count_ = 0U;
        if (DCT8_UNLIKELY(empty_count_ != 0U || free_any_ != nullptr || free_dirty_mask_ != 0ULL)) clear_all_empty_lists();
        if (DCT8_UNLIKELY(rec_dirty_ext_ != 0ULL || !rec_by_type_.empty())) clear_all_recyclable();
        if (DCT8_UNLIKELY(!types_.empty())) { types_.clear(); rec_by_type_.clear(); next_hot_bin_ = 0U; }
        min_addr_ = ~std::uintptr_t{0}; max_addr_ = 0U; bytes_since_gc_ = 0U; active_finalizable_blocks_ = 0U;
        has_mature_finalizers_ = has_persistent_roots_ = false;
        if (DCT8_UNLIKELY(stats_.collections != 0U || stats_.traced_live_bytes != 0U)) stats_ = {};
        return dct8_parcel{root, parcel_head};
    }

    void* adopt_parcel(dct8_parcel* parcel) noexcept {
        if (!parcel) return nullptr;
        void*      root = std::exchange(parcel->root, nullptr);
        BlockMeta* head = static_cast<BlockMeta*>(std::exchange(parcel->blocks, nullptr));
        if (!head) return root;
        if (ThreadSlot* cur = owner_tls_.load(std::memory_order_acquire); cur && cur != dct8::detail::current_thread_slot_try()) {
            std::abort();
        }
        for (BlockMeta* m = head; m != nullptr;) {
            BlockMeta* nxt = m->next_block;
            m->touched_epoch = m->survive_age = m->in_mark_queue = m->needs_lazy_sweep = 0U;
            m->wp_state      = dct8::detail::kWpNursery;
            m->fast_full_tag = 0ULL;
            m->next_gen = m->next_recycle = nullptr;
            if (m->finalize_fn != nullptr) ++active_finalizable_blocks_;

            if (m->recip24 == 0U) {
                dct8::detail::relabel_span_owner(m, heap_id_);
                account_span_bounds(m);
                m->next_block = spans_head_; spans_head_ = m;
            } else {
                m->owner_heap_id.store(heap_id_, std::memory_order_release);
                m->in_heap_list = 1U;
                update_bounds(m->block_addr, m->block_addr + dct8::detail::kBlockSize);
                bytes_since_gc_ += dct8::detail::kBlockSize;
                m->next_block = all_blocks_; all_blocks_ = m;
                m->next_gen   = nursery_head_; nursery_head_ = m;
            }
            m = nxt;
        }
        return root;
    }
};

// ============================================================================
// Per-Thread TLS Lifecycle, Parcel Builder Pool, & Layer-2 Compiled Slow Paths
// ============================================================================
namespace dct8::detail {

namespace {

struct ParcelHeapPool : LockFreeSlotPool<dct8_heap, 8> {
    ~ParcelHeapPool() {
        while (dct8_heap* h = pop()) { h->~dct8_heap(); std::free(h); }
    }
};

ParcelHeapPool& parcel_heap_pool() noexcept { static ParcelHeapPool pool; return pool; }

dct8_heap* acquire_parcel_builder(ThreadSlot* tls) noexcept {
    if (dct8_heap* cached = std::exchange(tls->parcel_heap_cache, nullptr)) return cached;
    if (dct8_heap* pooled = parcel_heap_pool().pop()) return pooled;
    void* mem = aligned_malloc_raw(sizeof(dct8_heap), alignof(dct8_heap));
    return mem ? ::new (mem) dct8_heap(nullptr, /*parcel_builder=*/true) : nullptr;
}

void release_parcel_builder(ThreadSlot* tls, dct8_heap* b) noexcept {
    if (DCT8_LIKELY(tls != nullptr && tls->parcel_heap_cache == nullptr && b->is_parcel_builder_)) {
        tls->parcel_heap_cache = b;
    } else if (!b->is_parcel_builder_ || !parcel_heap_pool().push(b)) {
        b->~dct8_heap();
        std::free(b);
    }
}

void on_thread_exit(ThreadSlot* tls) noexcept {
    if (!tls) return;
    tls->trim_all_bins();
    if (dct8_heap* h = tls->hot.active_heap) { h->attach_depth_ = 1U; h->detach_owner(tls); }
    // Strictly clear owner_tls and abandon ALL owned MANUAL blocks BEFORE Apple ARM64 g_tls_pool reuse!
    tls->abandon_owned_manual_blocks(nullptr);
    if (dct8_heap* ph = std::exchange(tls->parcel_heap_cache, nullptr)) {
        if (!parcel_heap_pool().push(ph)) { ph->~dct8_heap(); std::free(ph); }
    }
    tls->drain_block_mag();
}

void init_thread_slot(ThreadSlot* tls) noexcept {
    tls->hot.chunk_bitmap          = global_chunk_bitmap();
    tls->hot.active_heap           = nullptr;
    tls->hot.has_multi_chunk_spans = &g_has_multi_chunk_spans_raw;
    tls->stack_top                 = 0U;
    tls->parcel_heap_cache         = nullptr;
    tls->owned_manual_head         = nullptr;
    tls->owned_manual_closed_count = 0U;
    tls->block_mag_cnt = tls->attach_frame_cnt = 0U;
}

} // namespace

#if DCT8_FAST_APPLE_ARM64_TSD
std::atomic<pthread_key_t> g_tsd_key_fast{0};
namespace {
LockFreeSlotPool<ThreadSlot, 32> g_tls_pool{};
pthread_key_t ensure_tsd_key() noexcept {
    struct KeyHolder {
        pthread_key_t key = 0;
        KeyHolder() noexcept {
            if (::pthread_key_create(
                    &key, +[](void* p) {
                        if (!p) return;
                        auto* s = static_cast<ThreadSlot*>(p);
                        on_thread_exit(s);
                        s->hot.active_heap = nullptr; s->hot.host_tls_ctx = nullptr; s->stack_top = 0; s->in_gc_internal = false;
                        if (!g_tls_pool.push(s)) { s->~ThreadSlot(); std::free(s); }
                    }) != 0) std::abort();
            g_tsd_key_fast.store(key, std::memory_order_release);
        }
    };
    static KeyHolder holder;
    return holder.key;
}
} // namespace

DCT8_NOINLINE ThreadSlot* current_thread_slot_get() noexcept {
    const pthread_key_t  k        = ensure_tsd_key();
    const std::uintptr_t tsd_base = __arm_rsr64("tpidrro_el0") & ~std::uintptr_t{7};
    if (auto* existing = static_cast<ThreadSlot*>(reinterpret_cast<void**>(tsd_base)[k])) return existing;
    ThreadSlot* st = g_tls_pool.pop();
    if (DCT8_UNLIKELY(!st)) {
        void* mem = aligned_malloc_raw(sizeof(ThreadSlot), alignof(ThreadSlot));
        if (!mem) std::abort();
        st = ::new (mem) ThreadSlot{};
    }
    init_thread_slot(st);
    ::pthread_setspecific(k, st);
    return st;
}
#else
DCT8_HIDDEN constinit thread_local ThreadSlot g_portable_tls{};
namespace {
struct PortableTlsCleanup { bool armed = false; ~PortableTlsCleanup() { if (armed) on_thread_exit(&g_portable_tls); } };
thread_local PortableTlsCleanup g_portable_tls_cleanup{};
} // namespace

DCT8_NOINLINE ThreadSlot* current_thread_slot_get() noexcept {
    if (DCT8_UNLIKELY(g_portable_tls.hot.chunk_bitmap == nullptr)) {
        init_thread_slot(&g_portable_tls);
        g_portable_tls_cleanup.armed = true;
    }
    return &g_portable_tls;
}
#endif

void heap_atfork_child(dct8_heap* heap) noexcept {
    if (!heap) return;
    ThreadSlot* owner = heap->owner_tls_.load(std::memory_order_relaxed);
    if (owner != nullptr && owner != current_thread_slot_try()) {
        owner->trim_all_bins();
        owner->abandon_owned_manual_blocks(nullptr);
        owner->drain_block_mag();
        heap->owner_tls_.store(nullptr, std::memory_order_relaxed);
        heap->attach_depth_ = 0U;
        heap->sp_hi_        = nullptr;
    }
}

DCT8_NOINLINE void* interpose_alloc_slow(std::size_t bytes, std::size_t align) noexcept {
    ThreadSlot* tls = current_thread_slot_try();
    if (DCT8_LIKELY(!tls || !tls->hot.active_heap || tls->in_gc_internal)) {
        return aligned_malloc_raw(bytes, align);
    }
    return tls->hot.active_heap->alloc_from_spec(*tls, &INTERPOSE_SPEC, bytes, std::max<std::size_t>(align, 8U));
}

void* cpp_alloc_slow(dct8_thread_hot* tls_hot, const TypeSpec* spec, std::size_t dyn_bytes) noexcept {
    auto* tls = reinterpret_cast<ThreadSlot*>(tls_hot);
    return (DCT8_LIKELY(tls && tls->hot.active_heap && spec)) ? tls->hot.active_heap->alloc_from_spec(*tls, spec, dyn_bytes) : nullptr;
}

void cpp_rollback_failed_ctor(dct8_heap_t* heap, void* ptr) noexcept {
    if (heap && ptr) heap->rollback_failed_ctor(ptr);
}

void* cpp_allocator_alloc(dct8_heap_t* expected_heap, const TypeSpec* spec, std::size_t bytes) noexcept {
    ThreadSlot* tls = current_thread_slot_try();
    if (DCT8_UNLIKELY(!tls || !expected_heap || tls->hot.active_heap != expected_heap || !spec)) std::abort();
    return expected_heap->alloc_from_spec(*tls, spec, bytes);
}

void cpp_write_barrier_slot(const void* slot_addr) noexcept {
    if (DCT8_UNLIKELY(!slot_addr)) return;
    if (DCT8_UNLIKELY(__atomic_load_n(&g_has_multi_chunk_spans_raw, __ATOMIC_RELAXED) != 0U)) {
        ::dct8_write_barrier_slot_slow(slot_addr);
        return;
    }
    if (ThreadSlot* tls = current_thread_slot_try()) {
        if (DCT8_LIKELY(::dct8_in_managed_pool_hot(&tls->hot, slot_addr) != 0U)) ::dct8_write_barrier_unchecked(slot_addr);
        return;
    }
    if (::dct8_in_managed_pool(slot_addr) != 0U) ::dct8_write_barrier_unchecked(slot_addr);
}

static std::uint64_t attach_with_tls(ThreadSlot* tls, dct8_heap_t* heap, std::uintptr_t stack_hi_hint) noexcept {
    if (tls->hot.active_heap == heap) {
        ++heap->attach_depth_;
        return (static_cast<std::uint64_t>(push_attach_frame(tls, SavedOuterFrame{heap, 2}) + 1U) << 8) | 2ULL;
    }
#if !defined(NDEBUG) || defined(__SANITIZE_ADDRESS__) \
    || (defined(__has_feature) && __has_feature(address_sanitizer))
    constexpr std::uintptr_t DEFAULT_STACK_WINDOW = 32768U;
#else
    constexpr std::uintptr_t DEFAULT_STACK_WINDOW = 4096U;
#endif
    const std::uintptr_t fp_addr   = reinterpret_cast<std::uintptr_t>(__builtin_frame_address(0));
    const std::uintptr_t base_hint = (stack_hi_hint > fp_addr) ? stack_hi_hint : (fp_addr + DEFAULT_STACK_WINDOW);
    const std::uintptr_t hi_addr   = (tls->stack_top > fp_addr + 64U) ? std::min<std::uintptr_t>(base_hint, tls->stack_top - 64U) : base_hint;
    const std::uint64_t  tok       = push_switch_frame(tls);
    heap->attach_owner(tls, reinterpret_cast<const std::uintptr_t*>(hi_addr));
    tls->hot.active_heap = heap;
    return tok;
}

std::uint64_t cpp_scope_enter(dct8_heap_t* heap, std::uintptr_t stack_hi_hint,
                              dct8_thread_hot** tls_out, ExtBin** ext_bins_out) noexcept {
    if (DCT8_UNLIKELY(!heap)) std::abort();
    ThreadSlot* tls = ensure_thread_slot();
    *tls_out        = &tls->hot;
    *ext_bins_out   = tls->ext_bins;
    return attach_with_tls(tls, heap, stack_hi_hint);
}

dct8_heap_t* cpp_parcel_scope_enter(dct8_thread_hot** tls_out, ExtBin** ext_bins_out, std::uint64_t* token_out) noexcept {
    ThreadSlot* tls     = ensure_thread_slot();
    dct8_heap*  builder = acquire_parcel_builder(tls);
    if (DCT8_UNLIKELY(!builder)) return nullptr;
    *token_out = push_switch_frame(tls);
    builder->owner_tls_.store(tls, std::memory_order_relaxed);
    builder->attach_depth_ = 1U;
    builder->sp_hi_        = nullptr;
    tls->hot.active_heap   = builder;
    *tls_out               = &tls->hot;
    *ext_bins_out          = tls->ext_bins;
    return builder;
}

dct8_parcel cpp_parcel_scope_seal(dct8_heap_t* builder, std::uint64_t token, void* root) noexcept {
    if (DCT8_UNLIKELY(!builder)) return {nullptr, nullptr};
    ThreadSlot*     tls = current_thread_slot_try();
    SavedOuterFrame fr{};
    if (DCT8_LIKELY(tls != nullptr && pop_attach_frame(tls, token, fr))) {
        tls->trim_all_bins();
        tls->hot.active_heap = (fr.kind == 3) ? fr.prev_heap : nullptr;
    }
    builder->attach_depth_ = 0U;
    builder->sp_hi_        = nullptr;
    builder->owner_tls_.store(nullptr, std::memory_order_relaxed);
    dct8_parcel result = builder->seal_parcel(root);
    release_parcel_builder(tls, builder);
    return result;
}

} // namespace dct8::detail

// ============================================================================
// Layer 1 C-ABI Exports
// ============================================================================
extern "C" {

dct8_heap_t* dct8_heap_create(const dct8_heap_config* cfg) {
    void* mem = dct8::detail::aligned_malloc_raw(sizeof(dct8_heap), alignof(dct8_heap));
    return mem ? ::new (mem) dct8_heap(cfg, false) : nullptr;
}
void dct8_heap_destroy(dct8_heap_t* heap) { if (heap) { heap->~dct8_heap(); std::free(heap); } }
void dct8_heap_collect(dct8_heap_t* heap) { if (heap) heap->collect(); }
void dct8_heap_stats_read(const dct8_heap_t* heap, dct8_heap_stats* out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    if (!heap) out->manual_live_bytes = dct8::detail::read_orphaned_manual_bytes();
    else heap->read_stats(out);
}
dct8_type_handle dct8_register_type(dct8_heap_t* heap, const dct8_type_meta* meta) {
    return heap ? heap->register_type(meta) : dct8_type_handle{DCT8_INVALID_TYPE, DCT8_NO_HOT_BIN, 0};
}
dct8_thread_hot* dct8_tls_hot(void) { return &dct8::detail::ensure_thread_slot()->hot; }
uint64_t dct8_thread_attach(dct8_heap_t* heap, uintptr_t stack_hi_hint) {
    return heap ? dct8::detail::attach_with_tls(dct8::detail::ensure_thread_slot(), heap, stack_hi_hint) : 0ULL;
}
void dct8_thread_detach(uint64_t attach_token) {
    if (attach_token == 0ULL) return;
    dct8::detail::ThreadSlot*     tls = dct8::detail::current_thread_slot_try();
    dct8::detail::SavedOuterFrame fr{};
    if (!tls || !dct8::detail::pop_attach_frame(tls, attach_token, fr)) return;
    if (fr.kind == 2) {
        if (tls->hot.active_heap && tls->hot.active_heap->attach_depth_ > 1U) --tls->hot.active_heap->attach_depth_;
        return;
    }
    if (dct8_heap* cur = tls->hot.active_heap) {
        if (fr.kind == 3 && cur->attach_depth_ > 1U) { tls->trim_all_bins(); --cur->attach_depth_; }
        else cur->detach_owner(tls);
    }
    if (fr.kind == 3 && fr.prev_heap != nullptr) tls->hot.active_heap = fr.prev_heap;
}
dct8_heap_t* dct8_parcel_begin(void) { return dct8::detail::acquire_parcel_builder(dct8::detail::ensure_thread_slot()); }
dct8_parcel dct8_parcel_seal(dct8_heap_t* builder, void* root) {
    if (!builder) return {nullptr, nullptr};
    if (builder->owner_tls_.load(std::memory_order_acquire) != nullptr) std::abort();
    dct8_parcel result = builder->seal_parcel(root);
    dct8::detail::release_parcel_builder(dct8::detail::current_thread_slot_try(), builder);
    return result;
}
void dct8_parcel_drop(dct8_parcel* parcel) {
    if (DCT8_UNLIKELY(!parcel)) return;
    parcel->root = nullptr;
    auto* head   = static_cast<dct8::detail::BlockMeta*>(std::exchange(parcel->blocks, nullptr));
    if (DCT8_UNLIKELY(!head)) return;
    dct8::detail::ThreadSlot* tls = dct8::detail::ensure_thread_slot();
    for (dct8::detail::BlockMeta* m = head; m != nullptr;) {
        dct8::detail::BlockMeta* nxt = m->next_block;
        if (DCT8_UNLIKELY(m->finalize_fn != nullptr)) dct8::detail::run_all_allocated_finalizers(m);
        const std::uint8_t bk = m->block_kind.load(std::memory_order_relaxed);
        if (DCT8_UNLIKELY(bk == dct8::detail::kBlockLargeSpan || bk == dct8::detail::kBlockSpanHead)) {
            dct8::detail::free_span(m, /*clear_cards=*/false);
        } else {
            dct8::detail::tls_push_clean_block(tls, m, /*clear_cards=*/false, /*from_parcel_drop=*/true);
        }
        m = nxt;
    }
}
void* dct8_parcel_adopt(dct8_heap_t* dst_heap, dct8_parcel* parcel) { return (dst_heap && parcel) ? dst_heap->adopt_parcel(parcel) : nullptr; }
void* dct8_alloc_slow(dct8_thread_hot* tls_hot, dct8_type_id type_id) {
    auto* tls = tls_hot ? reinterpret_cast<dct8::detail::ThreadSlot*>(tls_hot) : dct8::detail::current_thread_slot_try();
    return (tls && tls->hot.active_heap) ? tls->hot.active_heap->alloc_from_type(*tls, type_id, 0, 0) : nullptr;
}
void* dct8_alloc_bytes(dct8_thread_hot* tls_hot, dct8_type_id type_id, size_t bytes, size_t align) {
    auto* tls = tls_hot ? reinterpret_cast<dct8::detail::ThreadSlot*>(tls_hot) : dct8::detail::current_thread_slot_try();
    return (tls && tls->hot.active_heap) ? tls->hot.active_heap->alloc_from_type(*tls, type_id, bytes, align) : nullptr;
}
uintptr_t* dct8_root_alloc(dct8_heap_t* heap, uintptr_t init_ptr) { return heap ? heap->alloc_root_slot(init_ptr) : nullptr; }
void       dct8_root_free(dct8_heap_t* heap, uintptr_t* slot) { if (heap && slot) heap->free_root_slot(slot); }
void       dct8_root_set(dct8_heap_t* heap, uintptr_t* slot, uintptr_t new_ptr) { if (heap && slot) *slot = new_ptr; }
uint32_t   dct8_add_root_walker(dct8_heap_t* heap, dct8_root_walker_fn fn, void* ctx) { return heap ? heap->add_root_walker(fn, ctx) : 0U; }
void       dct8_remove_root_walker(dct8_heap_t* heap, uint32_t walker_id) { if (heap && walker_id != 0U) heap->remove_root_walker(walker_id); }

} // extern "C"
