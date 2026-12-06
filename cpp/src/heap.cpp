// SPDX-License-Identifier: MIT
// DCT8 v2 Core Single-Owner (`Send + !Sync`) Heap Engine & Layer-1 C-ABI Exports:
// - Single-owner attach/detach (same-thread nested O(1), concurrent second-thread traps via abort)
// - Intrusive BlockMeta lists (zero std::vector for block ownership) & unified recip24==0 spans
// - Pure non-atomic Highway SIMD mark + zero-pause Lazy Sweep (deterministic RAII finalizers)
// - Zero-copy cross-thread `dct8_parcel_{begin,seal,drop,adopt}` & automatic `edge<T>` barrier
#include "internal.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cassert>
#include <chrono>
#include <cstring>
#include <pthread.h>
#include <utility>

namespace dct8::detail {

// ----------------------------------------------------------------------------
// Compile-Time ABI Layout Drift Assertions (Single Authority: <dct8/jit_abi.h>)
// ----------------------------------------------------------------------------
static_assert(sizeof(dct8_bump_bin) == 16, "dct8_bump_bin must be 16 B");
static_assert(offsetof(dct8_bump_bin, cursor) == 0, "dct8_bump_bin::cursor must be at +0");
static_assert(offsetof(dct8_bump_bin, limit) == 8, "dct8_bump_bin::limit must be at +8");

static_assert(sizeof(dct8_thread_hot) == 320, "dct8_thread_hot must be exactly 320 B (5 cache lines)");
static_assert(offsetof(dct8_thread_hot, chunk_bitmap) == 0, "chunk_bitmap must be at +0");
static_assert(offsetof(dct8_thread_hot, host_tls_ctx) == 8, "host_tls_ctx must be at +8");
static_assert(offsetof(dct8_thread_hot, active_heap) == 16, "active_heap must be at +16");
static_assert(offsetof(dct8_thread_hot, has_multi_chunk_spans) == 24, "has_multi_chunk_spans must be at +24");
static_assert(offsetof(dct8_thread_hot, reserved_) == 32, "reserved_ must be at +32");
static_assert(offsetof(dct8_thread_hot, bins) == 64, "bins[0] must be at +64 (cache-line isolated)");
static_assert(offsetof(dct8_thread_hot, bins) + 3 * sizeof(dct8_bump_bin) + 8 <= 127,
              "bins[0..3] must fit within x86_64 disp8 (+127) off R_TLS=rbx");
static_assert(offsetof(dct8_thread_hot, bins) + 15 * sizeof(dct8_bump_bin) == 304,
              "bins[15] must be at +304 (<= ARM64 LDP +504 imm)");

static_assert(sizeof(dct8_parcel) == 16, "dct8_parcel must be 16 B");
static_assert(offsetof(dct8_parcel, root) == 0, "dct8_parcel::root must be at +0");
static_assert(offsetof(dct8_parcel, blocks) == 8, "dct8_parcel::blocks must be at +8");

static_assert(sizeof(CppScanBin) == 32, "CppScanBin must be 32 B");
static_assert(offsetof(CppScanBin, cursor) == 0, "CppScanBin::cursor must be at +0");
static_assert(offsetof(CppScanBin, limit) == 16, "CppScanBin::limit must be at +16");
static_assert(offsetof(CppScanBin, ptr_mask) == 24, "CppScanBin::ptr_mask must be at +24");
static_assert(sizeof(CppFinBin) == 32, "CppFinBin must be 32 B");
static_assert(offsetof(CppFinBin, cursor) == 0, "CppFinBin::cursor must be at +0");
static_assert(offsetof(CppFinBin, limit) == 16, "CppFinBin::limit must be at +16");
static_assert(offsetof(CppFinBin, tag) == 24, "CppFinBin::tag must be at +24");
static_assert(offsetof(ThreadSlot, hot) == 0, "dct8_thread_hot must be embedded at +0 of ThreadSlot");
static_assert(offsetof(CppFastBins, scan) == 0, "CppFastBins::scan must be at +0");
static_assert(offsetof(CppFastBins, noscan) == sizeof(CppScanBin) * (kMaxSmallWords + 1),
              "CppFastBins::noscan offset mismatch with gc.hpp view");
static_assert(offsetof(CppFastBins, fin)
                  == align_up(sizeof(CppScanBin) * (kMaxSmallWords + 1)
                                  + sizeof(dct8_bump_bin) * (kMaxSmallWords + 1),
                              alignof(CppFinBin)),
              "CppFastBins::fin offset mismatch with gc.hpp view");

struct RootWalkerEntry {
    std::uint32_t       id  = 0;
    dct8_root_walker_fn fn  = nullptr;
    void*               ctx = nullptr;
};

struct CppFinTypeKey {
    std::uint32_t    stride_bytes;
    std::uint16_t    align;
    std::uint8_t     scan_kind;
    std::uint64_t    ptr_mask;
    dct8_finalize_fn finalize_fn;
    dct8_trace_fn    trace_fn;
    dct8_type_id     type_id;
};

// Internal bitmask to distinguish C++ internal types (never colliding with deterministic Layer-1 IDs 1..32767)
inline constexpr dct8_type_id kInternalTypeBit      = 0x8000U;
inline constexpr dct8_type_id VEC_NOSCAN_TYPE_ID    = kInternalTypeBit | 0U;
inline constexpr dct8_type_id VEC_PTR_RANGE_TYPE_ID = kInternalTypeBit | 1U;

inline constexpr TypeDesc UNTYPED_TYPE_DESC = []() constexpr {
    TypeDesc td{};
    td.type_id      = 0;
    td.reclaim_mode = DCT8_RECLAIM_TRACED;
    td.scan_kind    = DCT8_SCAN_CONSERVATIVE;
    td.align        = 8;
    return td;
}();

inline constexpr TypeDesc VEC_NOSCAN_TYPE_DESC = []() constexpr {
    TypeDesc td{};
    td.type_id      = VEC_NOSCAN_TYPE_ID;
    td.reclaim_mode = DCT8_RECLAIM_TRACED;
    td.scan_kind    = DCT8_SCAN_POINTER_FREE;
    td.is_noscan    = 1;
    td.align        = 16;
    return td;
}();

inline constexpr TypeDesc VEC_PTR_RANGE_TYPE_DESC = []() constexpr {
    TypeDesc td{};
    td.type_id      = VEC_PTR_RANGE_TYPE_ID;
    td.reclaim_mode = DCT8_RECLAIM_TRACED;
    td.scan_kind    = DCT8_SCAN_CONTIGUOUS_RANGE;
    td.scan_aux     = (static_cast<std::uint64_t>(16U))
                      | (static_cast<std::uint64_t>(0U) << 16)
                      | (static_cast<std::uint64_t>(8U) << 32);
    td.align        = 16;
    return td;
}();

// Cold overflow stack only used for nesting depth > 8 (inline 8 frames live inside ThreadSlot!).
static thread_local InternalVec<SavedOuterFrame> g_attach_overflow;

static inline std::size_t push_attach_frame(ThreadSlot* tls, SavedOuterFrame fr) noexcept {
    if (DCT8_LIKELY(tls->attach_frame_cnt < 8U)) {
        const std::size_t idx          = tls->attach_frame_cnt++;
        tls->attach_frames[idx]        = fr;
        return idx;
    }
    const std::size_t idx = 8U + g_attach_overflow.size();
    g_attach_overflow.push_back(fr);
    return idx;
}

static inline bool pop_attach_frame(ThreadSlot* tls, std::uint64_t token, SavedOuterFrame& out) noexcept {
    const std::size_t expected_idx = static_cast<std::size_t>(token >> 8) - 1U;
    if (DCT8_LIKELY(expected_idx < 8U && tls->attach_frame_cnt == expected_idx + 1U)) {
        out = tls->attach_frames[--tls->attach_frame_cnt];
        return true;
    }
    if (expected_idx >= 8U && tls->attach_frame_cnt == 8U
        && g_attach_overflow.size() == (expected_idx - 8U) + 1U) {
        out = g_attach_overflow.back();
        g_attach_overflow.pop_back();
        return true;
    }
    return false;
}

static std::uint64_t now_ns() noexcept {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

// Find next contiguous free slot run in a recycled stride block.
// For Tier-1 small blocks (cap >= 128), use Immix clean-line granularity (whole 64-slot zero words,
// 1..4 KiB per line) so Swiss-cheese fragmented blocks never thrash dct8_alloc_slow!
// For Tier-2 medium blocks (cap < 128), scan bit-level runs (skipping 1-slot holes when cap >= 8).
static std::pair<std::uint32_t, std::uint32_t> find_free_slot_run(BlockMeta* m) noexcept {
    const std::uint32_t cap = m->capacity;
    const std::uint32_t M   = m->bitmap_words;
    std::uint32_t       wi  = m->search_word;

    if (cap >= 128U) {
        while (wi < M) {
            if (m->alloc_bits[wi] == 0ULL) {
                const std::uint32_t s_beg = wi << 6;
                std::uint32_t       wj    = wi + 1U;
                while (wj < M && m->alloc_bits[wj] == 0ULL) ++wj;
                const std::uint32_t s_end = std::min(cap, wj << 6);
                m->search_word            = wj;
                if (s_end - s_beg >= 32U) return {s_beg, s_end};
                wi = wj;
                continue;
            }
            ++wi;
        }
        m->search_word = M;
        return {cap, cap};
    }

    const std::uint32_t min_run = (cap >= 8U) ? 2U : 1U;

    while (wi < M) {
        std::uint64_t free_mask = ~m->alloc_bits[wi];
        while (free_mask != 0ULL) {
            const std::uint32_t b0    = static_cast<std::uint32_t>(std::countr_zero(free_mask));
            const std::uint32_t s_beg = (wi << 6) + b0;
            if (s_beg >= cap) {
                m->search_word = M;
                return {cap, cap};
            }
            const std::uint64_t shifted_occ = m->alloc_bits[wi] >> b0;
            if (shifted_occ != 0ULL) {
                const std::uint32_t run   = static_cast<std::uint32_t>(std::countr_zero(shifted_occ));
                const std::uint32_t s_end = std::min(cap, s_beg + run);
                if (s_end - s_beg >= min_run) {
                    m->search_word = wi;
                    return {s_beg, s_end};
                }
                const std::uint32_t next_b = b0 + run;
                if (next_b >= 64U) break;
                free_mask &= (~0ULL << next_b);
                continue;
            }
            std::uint32_t s_end = std::min(cap, (wi + 1U) << 6);
            std::uint32_t wj    = wi + 1U;
            while (wj < M && s_end < cap) {
                const std::uint64_t occ = m->alloc_bits[wj];
                if (occ == 0ULL) {
                    s_end = std::min(cap, (wj + 1U) << 6);
                    ++wj;
                } else {
                    s_end = std::min(cap, s_end + static_cast<std::uint32_t>(std::countr_zero(occ)));
                    break;
                }
            }
            if (s_end - s_beg >= min_run) {
                m->search_word = wj;
                return {s_beg, s_end};
            }
            wi = wj;
            goto next_word;
        }
        ++wi;
    next_word:;
    }
    m->search_word = M;
    return {cap, cap};
}

static void configure_stride_block(BlockMeta*       m,
                                   std::uint32_t    heap_id,
                                   std::uint16_t    bstride,
                                   dct8_type_id     type_id,
                                   std::uint8_t     reclaim_mode,
                                   std::uint8_t     scan_kind,
                                   std::uint64_t    ptr_mask,
                                   std::uint64_t    scan_aux,
                                   dct8_trace_fn    trace_fn,
                                   dct8_finalize_fn finalize_fn,
                                   ManualLedger*    manual_ledger,
                                   bool             private_builder      = false,
                                   bool             skip_zero_alloc_bits = false) noexcept {
    const std::uint16_t w      = static_cast<std::uint16_t>(bstride >> 3);
    const std::uint16_t cap    = static_cast<std::uint16_t>(kBlockSize / bstride);
    const bool          noscan = (scan_kind == DCT8_SCAN_POINTER_FREE)
                                 || (scan_kind == DCT8_SCAN_BITMAP64 && ptr_mask == 0ULL);
    const std::uint64_t eff_pm = noscan ? 0ULL : ptr_mask;

    const std::uint16_t bwords = static_cast<std::uint16_t>((cap + 63U) >> 6);
    if (DCT8_LIKELY(m->mark_clean != 0U && m->byte_stride == bstride && m->reclaim_mode == reclaim_mode
                    && m->scan_kind == scan_kind && m->slot_ptr_mask == eff_pm && m->scan_aux == scan_aux
                    && m->trace_fn == trace_fn && m->finalize_fn == finalize_fn && m->manual_ledger == manual_ledger)) {
        const std::size_t uw    = std::min<std::size_t>(m->used_alloc_words, kSlotWords);
        const std::size_t start = skip_zero_alloc_bits ? bwords : 0U;
        for (std::size_t i = start; i < uw; ++i) m->alloc_bits[i] = 0ULL;
        m->capacity            = cap;
        m->type_id             = type_id;
        m->is_recycled         = 0U;
        m->survive_age         = 0U;
        m->live_slots          = 0U;
        m->search_word         = 0U;
        m->in_mark_queue       = 0U;
        m->touched_epoch       = 0U;
        m->needs_lazy_sweep    = 0U;
        m->alloc_bits_deferred = 0U;
        m->used_alloc_words    = 0U;
        m->wp_state            = kWpNursery;
        m->needs_finalize.store(
            (reclaim_mode == DCT8_RECLAIM_TRACED && finalize_fn != nullptr) ? 1U : 0U,
            std::memory_order_relaxed);
        if (private_builder) {
            m->block_kind.store(kBlockStride, std::memory_order_relaxed);
            m->owner_heap_id.store(heap_id, std::memory_order_relaxed);
        } else {
            m->block_kind.store(kBlockStride, std::memory_order_release);
            m->owner_heap_id.store(heap_id, std::memory_order_release);
        }
        return;
    }

    if (m->mark_clean != 0U) {
        const std::size_t uw    = std::min<std::size_t>(m->used_alloc_words, kSlotWords);
        const std::size_t start = skip_zero_alloc_bits ? bwords : 0U;
        for (std::size_t i = start; i < uw; ++i) m->alloc_bits[i] = 0ULL;
    } else {
        const std::size_t start = skip_zero_alloc_bits ? bwords : 0U;
        for (std::size_t i = start; i < kSlotWords; ++i) m->alloc_bits[i] = 0ULL;
        for (std::size_t i = 0; i < kSlotWords; ++i) {
            m->mark_bits[i]     = 0ULL;
            m->pending_slots[i] = 0ULL;
        }
        m->mark_clean = 1U;
    }
    m->alloc_bits_deferred = 0U;
    m->used_alloc_words    = 0U;

    m->span_bytes       = 0;
    m->span_blocks      = 1;
    m->word_stride      = w;
    m->byte_stride      = bstride;
    m->capacity         = cap;
    m->bitmap_words     = bwords;
    m->recip24          = kRecip24[w];
    m->type_id          = type_id;
    m->reclaim_mode     = reclaim_mode;
    m->scan_kind        = scan_kind;
    m->slot_ptr_mask    = eff_pm;
    m->scan_aux         = scan_aux;
    m->trace_fn         = trace_fn;
    m->finalize_fn      = finalize_fn;
    m->is_noscan        = noscan ? 1U : 0U;
    m->is_recycled      = 0U;
    m->survive_age      = 0U;
    m->live_slots       = 0U;
    m->search_word      = 0U;
    m->manual_ledger    = manual_ledger;
    m->in_mark_queue    = 0U;
    m->touched_epoch    = 0U;
    m->needs_lazy_sweep = 0U;
    m->wp_state         = kWpNursery;
    m->needs_finalize.store(
        (reclaim_mode == DCT8_RECLAIM_TRACED && finalize_fn != nullptr) ? 1U : 0U,
        std::memory_order_relaxed);
    m->manual_state.store(0ULL, std::memory_order_relaxed);
    if (private_builder) {
        m->block_kind.store(kBlockStride, std::memory_order_relaxed);
        m->owner_heap_id.store(heap_id, std::memory_order_relaxed);
    } else {
        m->block_kind.store(kBlockStride, std::memory_order_release);
        m->owner_heap_id.store(heap_id, std::memory_order_release);
    }
}

static void run_all_allocated_finalizers(BlockMeta* m) noexcept {
    if (!m->finalize_fn || m->needs_finalize.load(std::memory_order_acquire) == 0U) return;
    if (m->recip24 == 0U) {
        m->finalize_fn(reinterpret_cast<void*>(m->block_addr));
        return;
    }
    finish_lazy_sweep(m);
    const std::size_t      M       = m->bitmap_words;
    const std::size_t      bstride = m->byte_stride;
    const std::uintptr_t   base    = m->block_addr;
    const dct8_finalize_fn fn      = m->finalize_fn;
    for (std::size_t i = 0; i < M; ++i) {
        std::uint64_t bits = m->alloc_bits[i];
        if (bits == ~0ULL) {
            std::uintptr_t p = base + (i << 6) * bstride;
            for (std::size_t k = 0; k < 64U; ++k, p += bstride) {
                fn(reinterpret_cast<void*>(p));
            }
            continue;
        }
        while (bits != 0ULL) {
            const std::size_t b = static_cast<std::size_t>(std::countr_zero(bits));
            bits &= (bits - 1ULL);
            fn(reinterpret_cast<void*>(base + ((i << 6) + b) * bstride));
        }
    }
}

static inline std::uint32_t slot_index_fast(const BlockMeta* m, std::uintptr_t c, std::uintptr_t e, std::uint32_t span_end) noexcept {
    if (c >= e) return span_end;
    if (c <= m->block_addr) return 0U;
    const std::uint32_t word_off = static_cast<std::uint32_t>((c - m->block_addr) >> 3);
    return static_cast<std::uint32_t>((static_cast<std::uint64_t>(word_off) * m->recip24) >> 24);
}

static void trim_one_traced_bin_raw(std::uintptr_t& cursor,
                                    std::uintptr_t& limit,
                                    BinMeta&        bm,
                                    bool            orphan_manual) noexcept {
    if (BlockMeta* m = bm.meta) {
        const std::uintptr_t c = cursor;
        const std::uintptr_t e = limit;
        if (m->reclaim_mode == DCT8_RECLAIM_MANUAL) {
            const std::uint32_t used_slots = slot_index_fast(m, c, e, bm.span_end);
            retire_manual_block(m, used_slots, orphan_manual);
        } else if (m->alloc_bits_deferred != 0U) {
            const std::uint32_t used = slot_index_fast(m, c, e, bm.span_end);
            if (used > 0U) {
                set_slot_range_bits(m->alloc_bits, 0U, used);
            }
            m->used_alloc_words    = static_cast<std::uint8_t>((used + 63U) >> 6);
            m->alloc_bits_deferred = 0U;
            m->fast_full_tag       = 0ULL;
            bm.span_end            = used;
        } else if (c != 0 && c < e) {
            const std::uint32_t cur_slot = slot_index_fast(m, c, e, bm.span_end);
            clear_slot_range_bits(m->alloc_bits, cur_slot, bm.span_end);
            if (m->mark_clean != 0U && m->is_recycled == 0U) {
                m->used_alloc_words = static_cast<std::uint8_t>((cur_slot + 63U) >> 6);
            }
            m->fast_full_tag = 0ULL;
            bm.span_end      = cur_slot;
        }
        __atomic_store_n(&bm.meta, static_cast<BlockMeta*>(nullptr), __ATOMIC_RELAXED);
        bm.span_end    = 0;
        bm.alloc_start = 0;
    }
    __atomic_store_n(&cursor, std::uintptr_t{0}, __ATOMIC_RELAXED);
    limit = 0;
}

static void trim_one_traced_bin(dct8_bump_bin& bin, BinMeta& bm, bool orphan_manual) noexcept {
    trim_one_traced_bin_raw(bin.cursor, bin.limit, bm, orphan_manual);
}

void ThreadSlot::trim_all_bins(bool orphan_manual) noexcept {
    std::uint32_t mh = std::exchange(dirty_hot, 0U);
    while (mh != 0U) {
        const std::size_t idx = static_cast<std::size_t>(std::countr_zero(mh));
        mh &= (mh - 1U);
        trim_one_traced_bin(hot.bins[idx], hot_meta[idx], orphan_manual);
    }
    std::uint32_t mm = std::exchange(dirty_medium, 0U);
    while (mm != 0U) {
        const std::size_t idx = static_cast<std::size_t>(std::countr_zero(mm));
        mm &= (mm - 1U);
        trim_one_traced_bin(medium_bins[idx], medium_meta[idx], orphan_manual);
    }
    std::uint64_t m0 = std::exchange(cpp_bins.dirty_untyped, 0ULL);
    while (m0 != 0ULL) {
        const std::size_t w = static_cast<std::size_t>(std::countr_zero(m0));
        m0 &= (m0 - 1ULL);
        trim_one_traced_bin(cpp_bins.untyped[w], cpp_bins.untyped_meta[w], orphan_manual);
    }
    std::uint64_t m1 = std::exchange(cpp_bins.dirty_scan, 0ULL);
    while (m1 != 0ULL) {
        const std::size_t w = static_cast<std::size_t>(std::countr_zero(m1));
        m1 &= (m1 - 1ULL);
        trim_one_traced_bin_raw(cpp_bins.scan[w].cursor, cpp_bins.scan[w].limit, cpp_bins.scan_meta[w], orphan_manual);
        cpp_bins.scan[w].ptr_mask = 0ULL;
    }
    std::uint64_t m2 = std::exchange(cpp_bins.dirty_noscan, 0ULL);
    while (m2 != 0ULL) {
        const std::size_t w = static_cast<std::size_t>(std::countr_zero(m2));
        m2 &= (m2 - 1ULL);
        trim_one_traced_bin(cpp_bins.noscan[w], cpp_bins.noscan_meta[w], orphan_manual);
    }
    if (cpp_bins.fin_meta.meta != nullptr) {
        trim_one_traced_bin_raw(cpp_bins.fin.cursor, cpp_bins.fin.limit, cpp_bins.fin_meta, orphan_manual);
        cpp_bins.fin.tag = nullptr;
    }
}

void ThreadSlot::drop_all_traced_bins_fast() noexcept {
    std::uint32_t mh = std::exchange(dirty_hot, 0U);
    while (mh != 0U) {
        const std::size_t idx = static_cast<std::size_t>(std::countr_zero(mh));
        mh &= (mh - 1U);
        if (hot_meta[idx].meta && hot_meta[idx].meta->reclaim_mode == DCT8_RECLAIM_MANUAL) {
            trim_one_traced_bin(hot.bins[idx], hot_meta[idx], false);
        } else {
            __atomic_store_n(&hot.bins[idx].cursor, std::uintptr_t{0}, __ATOMIC_RELAXED);
            hot.bins[idx].limit = 0;
            __atomic_store_n(&hot_meta[idx].meta, static_cast<BlockMeta*>(nullptr), __ATOMIC_RELEASE);
            hot_meta[idx].span_end    = 0;
            hot_meta[idx].alloc_start = 0;
        }
    }
    std::uint32_t mm = std::exchange(dirty_medium, 0U);
    while (mm != 0U) {
        const std::size_t idx = static_cast<std::size_t>(std::countr_zero(mm));
        mm &= (mm - 1U);
        if (medium_meta[idx].meta && medium_meta[idx].meta->reclaim_mode == DCT8_RECLAIM_MANUAL) {
            trim_one_traced_bin(medium_bins[idx], medium_meta[idx], false);
        } else {
            __atomic_store_n(&medium_bins[idx].cursor, std::uintptr_t{0}, __ATOMIC_RELAXED);
            medium_bins[idx].limit = 0;
            __atomic_store_n(&medium_meta[idx].meta, static_cast<BlockMeta*>(nullptr), __ATOMIC_RELEASE);
            medium_meta[idx].span_end    = 0;
            medium_meta[idx].alloc_start = 0;
        }
    }
    std::uint64_t m0 = std::exchange(cpp_bins.dirty_untyped, 0ULL);
    while (m0 != 0ULL) {
        const std::size_t w = static_cast<std::size_t>(std::countr_zero(m0));
        m0 &= (m0 - 1ULL);
        cpp_bins.untyped[w]      = {0, 0};
        cpp_bins.untyped_meta[w] = {};
    }
    std::uint64_t m1 = std::exchange(cpp_bins.dirty_scan, 0ULL);
    while (m1 != 0ULL) {
        const std::size_t w = static_cast<std::size_t>(std::countr_zero(m1));
        m1 &= (m1 - 1ULL);
        cpp_bins.scan[w]      = {};
        cpp_bins.scan_meta[w] = {};
    }
    std::uint64_t m2 = std::exchange(cpp_bins.dirty_noscan, 0ULL);
    while (m2 != 0ULL) {
        const std::size_t w = static_cast<std::size_t>(std::countr_zero(m2));
        m2 &= (m2 - 1ULL);
        cpp_bins.noscan[w]      = {0, 0};
        cpp_bins.noscan_meta[w] = {};
    }
    cpp_bins.fin      = {};
    cpp_bins.fin_meta = {};
}

struct BlockBatchFlusher {
    BlockMeta*  buf[64];
    std::size_t cnt = 0;
    bool        clear_cards = false;

    void push(BlockMeta* m) noexcept {
        buf[cnt++] = m;
        if (cnt == 64U) flush();
    }
    void flush() noexcept {
        if (cnt > 0U) {
            pool_free_block_list(buf, cnt, clear_cards);
            cnt = 0U;
        }
    }
    ~BlockBatchFlusher() { flush(); }
};

// Lock-free global clean-block transfer cache (cache-line padded slots, bounded 8 x 8 = 64 blocks = 2 MiB max).
// Eliminates pool_mtx & cross-core false sharing on asymmetric producer->consumer parcel pipelines!
struct CleanBatchPool {
    static constexpr std::size_t SLOTS = 8U;
    struct alignas(64) Slot {
        std::atomic<BlockMeta*> head{nullptr};
    };
    Slot slots[SLOTS]{};

    BlockMeta* pop_chain() noexcept {
        for (std::size_t i = 0; i < SLOTS; ++i) {
            if (slots[i].head.load(std::memory_order_relaxed) != nullptr) {
                if (BlockMeta* h = slots[i].head.exchange(nullptr, std::memory_order_acq_rel)) {
                    return h;
                }
            }
        }
        return nullptr;
    }

    bool push_chain(BlockMeta* head) noexcept {
        for (std::size_t i = 0; i < SLOTS; ++i) {
            BlockMeta* exp = nullptr;
            if (slots[i].head.load(std::memory_order_relaxed) == nullptr
                && slots[i].head.compare_exchange_strong(exp, head, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                return true;
            }
        }
        return false;
    }
};

static CleanBatchPool g_clean_batch_pool{};

static void flush_clean_block_range(BlockMeta* const* blocks, std::size_t count) noexcept {
    if (count == 0U) return;
    constexpr std::size_t MAX_CHAIN = 8U;
    std::size_t           pos       = 0U;
    while (pos < count) {
        const std::size_t chunk = std::min<std::size_t>(count - pos, MAX_CHAIN);
        BlockMeta*        head  = nullptr;
        for (std::size_t i = 0; i < chunk; ++i) {
            BlockMeta* m  = blocks[pos + i];
            m->next_block = head;
            head          = m;
        }
        if (!g_clean_batch_pool.push_chain(head)) {
            for (std::size_t i = 0; i < chunk; ++i) blocks[pos + i]->next_block = nullptr;
            pool_free_block_list(blocks + pos, count - pos, /*clear_cards=*/false);
            return;
        }
        pos += chunk;
    }
}

void ThreadSlot::drain_block_mag() noexcept {
    if (block_mag_cnt > 0U) {
        flush_clean_block_range(block_mag, block_mag_cnt);
        block_mag_cnt = 0U;
    }
}

static BlockMeta* tls_pop_clean_block(ThreadSlot* tls, std::uint32_t heap_id, bool skip_owner_store = false) noexcept {
    if (DCT8_LIKELY(tls != nullptr)) {
        if (tls->block_mag_cnt == 0U) {
            if (BlockMeta* chain = g_clean_batch_pool.pop_chain()) {
                std::size_t got = 0U;
                while (chain != nullptr) {
                    BlockMeta* nxt           = chain->next_block;
                    chain->next_block        = nullptr;
                    tls->block_mag[got++]    = chain;
                    chain                    = nxt;
                }
                tls->block_mag_cnt = static_cast<std::uint8_t>(got);
            } else {
                constexpr std::size_t REFILL_BATCH = 8U;
                const std::size_t     got          = pool_alloc_block_batch(0U, tls->block_mag, REFILL_BATCH);
                tls->block_mag_cnt                 = static_cast<std::uint8_t>(got);
                if (DCT8_UNLIKELY(got == 0U)) return nullptr;
            }
        }
        BlockMeta* m = tls->block_mag[--tls->block_mag_cnt];
        if (!skip_owner_store) m->owner_heap_id.store(heap_id, std::memory_order_release);
        return m;
    }
    return pool_alloc_blocks(heap_id, 1U);
}

static void tls_push_clean_block(ThreadSlot*        tls,
                                 BlockMeta*         m,
                                 BlockBatchFlusher* fallback,
                                 bool               clear_cards      = false,
                                 bool               from_parcel_drop = false) noexcept {
    if (DCT8_LIKELY(tls != nullptr)) {
        if (clear_cards) {
            std::memset(block_cards_ptr(m), 0, kCardsPerBlock);
        }
        if (tls->block_mag_cnt >= TLS_BLOCK_MAG_CAP) {
            constexpr std::size_t FLUSH_COUNT = 8U;
            const std::size_t     keep        = tls->block_mag_cnt - FLUSH_COUNT;
            flush_clean_block_range(tls->block_mag + keep, FLUSH_COUNT);
            tls->block_mag_cnt = static_cast<std::uint8_t>(keep);
        }
        if (from_parcel_drop && m->mark_clean != 0U) {
            // Parcel block already has owner_heap_id == PARCEL_OWNER_ID (!= any heap_id) and clean links:
            // avoid cross-core RFO invalidations on CL0/CL4; producer's configure_stride_block resets alloc_bits!
            if (DCT8_UNLIKELY(m->finalize_fn != nullptr)) m->finalize_fn = nullptr;
            m->next_block                        = nullptr;
            tls->block_mag[tls->block_mag_cnt++] = m;
            return;
        }
        m->owner_heap_id.store(0U, std::memory_order_relaxed);
        m->block_kind.store(kBlockFree, std::memory_order_relaxed);
        m->finalize_fn         = nullptr;
        m->trace_fn            = nullptr;
        m->fast_full_tag       = 0ULL;
        m->capacity            = 0U;
        m->needs_lazy_sweep    = 0U;
        m->alloc_bits_deferred = 0U;
        if (m->mark_clean != 0U) {
            const std::size_t uw = std::min<std::size_t>(m->used_alloc_words, kSlotWords);
            for (std::size_t i = 0; i < uw; ++i) m->alloc_bits[i] = 0ULL;
        }
        m->used_alloc_words                  = 0U;
        m->next_block                        = nullptr;
        m->next_gen                          = nullptr;
        m->next_recycle                      = nullptr;
        tls->block_mag[tls->block_mag_cnt++] = m;
        return;
    }
    if (fallback != nullptr) fallback->push(m);
    else pool_free_blocks(m, 1U, clear_cards);
}

static void set_span_cards(const BlockMeta* sp, std::uint8_t val) noexcept {
    if (sp->block_kind.load(std::memory_order_relaxed) == kBlockLargeSpan) {
        chunk_layout_from_addr(sp->block_addr)->cards[LARGE_HEAD_CARD_IDX] = val;
        return;
    }
    for (std::size_t k = 0; k < sp->span_blocks; ++k) {
        if (val == 0U) simd_clear_block_cards(block_cards_ptr(sp + k));
        else std::memset(block_cards_ptr(sp + k), val, kCardsPerBlock);
    }
}

DCT8_INLINE std::uintptr_t ensure_stack_top(ThreadSlot& tls) noexcept {
    if (DCT8_UNLIKELY(tls.stack_top == 0U)) {
        tls.stack_top = os_thread_stack_top();
    }
    return tls.stack_top;
}

} // namespace dct8::detail

// ============================================================================
// Core Single-Owner (`Send + !Sync`) `struct dct8_heap` (Zero Mutexes!)
// ============================================================================
struct dct8_heap {
    using BlockMeta   = dct8::detail::BlockMeta;
    using ThreadSlot  = dct8::detail::ThreadSlot;
    using TypeDesc    = dct8::detail::TypeDesc;
    using MarkContext = dct8::detail::MarkContext;

    static constexpr std::size_t INLINE_ROOT_CAP = 32U;

    // Single-owner ownership gate (acquire/release exchange on attach/detach; concurrent 2nd thread aborts!)
    std::atomic<ThreadSlot*>     owner_tls_{nullptr};
    std::uint32_t                attach_depth_ = 0;
    std::uint32_t                heap_id_      = 0;
    const std::uintptr_t*        sp_hi_        = nullptr;
    dct8_heap_config             cfg_{};
    dct8::detail::ManualLedger*  manual_ledger_ = nullptr;
    bool                         is_parcel_builder_     = false;
    bool                         allow_adaptive_expand_ = true;

    std::size_t                  resolved_collect_bytes_  = 0;
    std::size_t                  effective_collect_bytes_ = 2ULL << 20;
    std::size_t                  bytes_since_gc_          = 0;
    std::uintptr_t               min_addr_                = ~std::uintptr_t{0};
    std::uintptr_t               max_addr_                = 0;

    bool                         has_persistent_roots_    = false;
    bool                         has_large_spans_         = false;
    bool                         has_mature_finalizers_   = false;
    std::uint8_t                 epoch_                   = 1;
    std::size_t                  live_roots_              = 0;
    std::size_t                  active_span_count_       = 0;
    std::size_t                  active_finalizable_blocks_ = 0;
    std::size_t                  manual_blocks_ever_      = 0;
    std::size_t                  mature_count_            = 0;
    std::size_t                  empty_count_             = 0;
    std::size_t                  major_mature_threshold_  = 512;
    std::uint64_t                last_gc_end_ns_          = 0;
    dct8_heap_stats              stats_{};

    // Intrusive BlockMeta ownership lists (ZERO std::vector for blocks!)
    BlockMeta*                   all_blocks_    = nullptr; // next_block: all 1-block stride blocks
    BlockMeta*                   spans_head_    = nullptr; // next_block: all recip24==0 Tier-3 & kLargeSpan
    BlockMeta*                   nursery_head_  = nullptr; // next_gen: nursery stride blocks
    BlockMeta*                   mature_head_   = nullptr; // next_gen: mature stride blocks
    BlockMeta*                   free_any_      = nullptr; // next_gen: empty stride blocks (any stride)
    BlockMeta*                   free_by_w_[dct8::detail::kMaxSmallWords + 1]{}; // next_gen: empty by word_stride
    std::uint64_t                free_dirty_mask_ = 0;

    // Intrusive recyclable lists (next_recycle: zero heap allocation!)
    BlockMeta*                   rec_untyped_[dct8::detail::kMaxSmallWords + 1]{};
    BlockMeta*                   rec_scan_[dct8::detail::kMaxSmallWords + 1]{};
    BlockMeta*                   rec_noscan_[dct8::detail::kMaxSmallWords + 1]{};
    std::uint64_t                rec_dirty_untyped_ = 0;
    std::uint64_t                rec_dirty_scan_    = 0;
    std::uint64_t                rec_dirty_noscan_  = 0;
    BlockMeta*                   rec_fin_           = nullptr;
    BlockMeta*                   rec_vec_noscan_    = nullptr;
    BlockMeta*                   rec_vec_ptr_range_ = nullptr;
    dct8::detail::SmallInternalVec<BlockMeta*, 4> rec_by_type_;
    dct8::detail::InternalVec<BlockMeta*>         rec_by_internal_type_;

    // Off-heap roots (inline 32-slot fast buffer + 4096-slot overflow slabs) & VM root walkers
    std::uintptr_t               inline_roots_[INLINE_ROOT_CAP]{};
    std::size_t                  inline_roots_used_ = 0;
    dct8::detail::InternalVec<std::uintptr_t*>                      root_slabs_;
    std::size_t                  root_slab_pos_ = 0;
    dct8::detail::InternalVec<std::uintptr_t*>                      free_root_slots_;
    dct8::detail::SmallInternalVec<dct8::detail::RootWalkerEntry, 2> root_walkers_;
    std::uint32_t                next_walker_id_ = 1;

    // Deterministic Layer-1 type registry & C++ Layer-2 internal type cache
    dct8::detail::SmallInternalVec<TypeDesc, 4>                     types_;
    std::uint16_t                next_hot_bin_ = 0;
    dct8::detail::InternalVec<TypeDesc>                     internal_types_;
    dct8::detail::InternalVec<dct8::detail::CppFinTypeKey>  cpp_type_cache_;

    bool should_clear_cards() const noexcept {
        return cfg_.barrier_mode == DCT8_BARRIER_CARD_TABLE;
    }

    dct8::detail::ManualLedger* ensure_manual_ledger() noexcept {
        if (DCT8_UNLIKELY(!manual_ledger_)) {
            manual_ledger_ = dct8::detail::alloc_manual_ledger();
        }
        return manual_ledger_;
    }

    explicit dct8_heap(const dct8_heap_config* cfg_in, bool parcel_builder = false) noexcept
        : is_parcel_builder_(parcel_builder) {
        heap_id_ = dct8::detail::alloc_heap_id();
        if (cfg_in) cfg_ = *cfg_in;
        if (parcel_builder) {
            cfg_.barrier_mode = DCT8_BARRIER_NONE;
        }

        const auto&         sizing  = dct8::detail::detected_cache_sizing();
        const std::uint32_t n_heaps = parcel_builder
                                          ? 1U
                                          : (dct8::detail::g_active_heap_count.fetch_add(1U, std::memory_order_relaxed) + 1U);
        std::size_t auto_budget = sizing.default_eden_bytes;
        if (n_heaps > 1U) {
            const std::size_t l2_share = dct8::detail::align_block_size(
                std::max<std::size_t>(std::size_t{256ULL << 10}, sizing.l2_bytes / n_heaps));
            auto_budget = std::min(auto_budget, l2_share);
        }
        // 8-block (256 KiB) minimum automatic GC granularity prevents zero-reclamation thrashing
        // across multi-bin 32 KiB Immix cohorts (matching v1's 8-block credit batch).
        constexpr std::size_t MIN_AUTO_COLLECT_BYTES = 8U * dct8::detail::kBlockSize;
        if (cfg_.collect_bytes != 0) {
            resolved_collect_bytes_ =
                std::max(dct8::detail::align_block_size(cfg_.collect_bytes), MIN_AUTO_COLLECT_BYTES);
        } else if (cfg_.eden_bytes != 0) {
            resolved_collect_bytes_ =
                std::max(dct8::detail::align_block_size(cfg_.eden_bytes), MIN_AUTO_COLLECT_BYTES);
        } else {
            resolved_collect_bytes_ = auto_budget;
        }
        allow_adaptive_expand_   = (cfg_.collect_bytes == 0 && cfg_.eden_bytes == 0)
                                   || (resolved_collect_bytes_ >= (sizing.default_collect_bytes >> 1));
        effective_collect_bytes_ = resolved_collect_bytes_;

        if (!parcel_builder) {
            dct8::detail::pool_register_heap(this);
        }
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
            if (cur_owner != self_tls) std::abort(); // Destroying heap while attached to another thread!
            if (self_tls->hot.active_heap == this) {
                self_tls->trim_all_bins(/*orphan_manual=*/true);
                self_tls->hot.active_heap = nullptr;
            }
            owner_tls_.store(nullptr, std::memory_order_release);
            attach_depth_ = 0;
        }

        const bool clear_cards = should_clear_cards();
        if (active_finalizable_blocks_ > 0) {
            for (BlockMeta* m = all_blocks_; m != nullptr; m = m->next_block) {
                if (m->capacity > 0 && m->finalize_fn != nullptr) {
                    dct8::detail::run_all_allocated_finalizers(m);
                }
            }
        }

        // Return all 1-block stride blocks to TLS magazine (zero pool_mtx lock) or GlobalChunkPool fallback.
        {
            dct8::detail::BlockBatchFlusher flusher{{}, 0U, clear_cards};
            for (BlockMeta* m = all_blocks_; m != nullptr;) {
                BlockMeta* nxt = m->next_block;
                dct8::detail::tls_push_clean_block(self_tls, m, &flusher, clear_cards);
                m = nxt;
            }
        }
        all_blocks_   = nullptr;
        nursery_head_ = nullptr;
        mature_head_  = nullptr;

        // Free all Tier-3 & >4 MiB kLargeSpan spans
        for (BlockMeta* sp = spans_head_; sp != nullptr;) {
            BlockMeta* nxt = sp->next_block;
            if (sp->finalize_fn != nullptr) {
                dct8::detail::run_all_allocated_finalizers(sp);
            }
            if (sp->block_kind.load(std::memory_order_relaxed) == dct8::detail::kBlockLargeSpan) {
                dct8::detail::pool_free_large_span(sp);
            } else {
                dct8::detail::pool_free_blocks(sp, sp->span_blocks, clear_cards);
            }
            sp = nxt;
        }
        spans_head_ = nullptr;

        for (std::uintptr_t* slab : root_slabs_) std::free(slab);
        root_slabs_.clear();
        free_root_slots_.clear();

        if (manual_ledger_ != nullptr) {
            dct8::detail::ManualLedger* ml = std::exchange(manual_ledger_, nullptr);
            dct8::detail::orphan_manual_ledger(ml);
            dct8::detail::release_manual_ledger(ml);
        }
    }

    // ------------------------------------------------------------------------
    // Intrusive Empty & Recyclable List Helpers
    // ------------------------------------------------------------------------
    void update_bounds(std::uintptr_t lo, std::uintptr_t hi) noexcept {
        if (lo < min_addr_) min_addr_ = lo;
        if (hi > max_addr_) max_addr_ = hi;
    }

    void push_empty_block(std::uint16_t w, BlockMeta* m) noexcept {
        if (w >= 2U && w <= dct8::detail::kMaxSmallWords) {
            m->next_gen    = free_by_w_[w];
            free_by_w_[w]  = m;
            free_dirty_mask_ |= (1ULL << w);
        } else {
            m->next_gen = free_any_;
            free_any_   = m;
        }
        ++empty_count_;
    }

    BlockMeta* pop_empty_matching(std::uint16_t w, bool is_small) noexcept {
        if (is_small && (free_dirty_mask_ & (1ULL << w)) != 0ULL) {
            BlockMeta* m  = free_by_w_[w];
            free_by_w_[w] = m->next_gen;
            m->next_gen   = nullptr;
            if (!free_by_w_[w]) free_dirty_mask_ &= ~(1ULL << w);
            --empty_count_;
            return m;
        }
        return nullptr;
    }

    BlockMeta* pop_empty_any() noexcept {
        if (free_any_ != nullptr) {
            BlockMeta* m = free_any_;
            free_any_    = m->next_gen;
            m->next_gen  = nullptr;
            --empty_count_;
            return m;
        }
        if (free_dirty_mask_ != 0ULL) {
            const std::size_t ow = static_cast<std::size_t>(std::countr_zero(free_dirty_mask_));
            BlockMeta*        m  = free_by_w_[ow];
            free_by_w_[ow]       = m->next_gen;
            m->next_gen          = nullptr;
            if (!free_by_w_[ow]) free_dirty_mask_ &= ~(1ULL << ow);
            --empty_count_;
            return m;
        }
        return nullptr;
    }

    void clear_all_empty_lists() noexcept {
        free_any_        = nullptr;
        std::uint64_t mf = std::exchange(free_dirty_mask_, 0ULL);
        while (mf != 0ULL) {
            free_by_w_[std::countr_zero(mf)] = nullptr;
            mf &= (mf - 1ULL);
        }
        empty_count_ = 0;
    }

    BlockMeta*& type_recyclable_head(dct8_type_id tid) noexcept {
        if (tid == dct8::detail::VEC_NOSCAN_TYPE_ID) return rec_vec_noscan_;
        if (tid == dct8::detail::VEC_PTR_RANGE_TYPE_ID) return rec_vec_ptr_range_;
        if ((tid & dct8::detail::kInternalTypeBit) != 0U) {
            return rec_by_internal_type_[(tid & ~dct8::detail::kInternalTypeBit) - 2U];
        }
        return rec_by_type_[tid - 1U];
    }

    void clear_all_recyclable() noexcept {
        std::uint64_t m = std::exchange(rec_dirty_untyped_, 0ULL);
        while (m != 0ULL) {
            rec_untyped_[std::countr_zero(m)] = nullptr;
            m &= (m - 1ULL);
        }
        m = std::exchange(rec_dirty_scan_, 0ULL);
        while (m != 0ULL) {
            rec_scan_[std::countr_zero(m)] = nullptr;
            m &= (m - 1ULL);
        }
        m = std::exchange(rec_dirty_noscan_, 0ULL);
        while (m != 0ULL) {
            rec_noscan_[std::countr_zero(m)] = nullptr;
            m &= (m - 1ULL);
        }
        rec_fin_           = nullptr;
        rec_vec_noscan_    = nullptr;
        rec_vec_ptr_range_ = nullptr;
        for (BlockMeta*& head : rec_by_type_) head = nullptr;
        for (BlockMeta*& head : rec_by_internal_type_) head = nullptr;
    }

    void push_recyclable(BlockMeta* rm) noexcept {
        if (rm->type_id != 0U) {
            BlockMeta*& head = type_recyclable_head(rm->type_id);
            rm->next_recycle = head;
            head             = rm;
        } else if (rm->finalize_fn != nullptr) {
            rm->next_recycle = rec_fin_;
            rec_fin_         = rm;
        } else if (rm->reclaim_mode == DCT8_RECLAIM_TRACED && rm->word_stride <= dct8::detail::kMaxSmallWords) {
            const std::size_t w = rm->word_stride;
            if (rm->is_noscan != 0U) {
                rm->next_recycle = rec_noscan_[w];
                rec_noscan_[w]   = rm;
                rec_dirty_noscan_ |= (1ULL << w);
            } else if (rm->scan_kind == DCT8_SCAN_CONSERVATIVE) {
                rm->next_recycle = rec_untyped_[w];
                rec_untyped_[w]  = rm;
                rec_dirty_untyped_ |= (1ULL << w);
            } else if (rm->scan_kind == DCT8_SCAN_BITMAP64) {
                rm->next_recycle = rec_scan_[w];
                rec_scan_[w]     = rm;
                rec_dirty_scan_ |= (1ULL << w);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Type Registration & Internal C++ Type Cache
    // ------------------------------------------------------------------------
    const TypeDesc* find_type(dct8_type_id tid) const noexcept {
        if (tid == 0U) return &dct8::detail::UNTYPED_TYPE_DESC;
        if (tid == dct8::detail::VEC_NOSCAN_TYPE_ID) return &dct8::detail::VEC_NOSCAN_TYPE_DESC;
        if (tid == dct8::detail::VEC_PTR_RANGE_TYPE_ID) return &dct8::detail::VEC_PTR_RANGE_TYPE_DESC;
        if ((tid & dct8::detail::kInternalTypeBit) != 0U) {
            const std::size_t idx = static_cast<std::size_t>(tid & ~dct8::detail::kInternalTypeBit);
            return (idx >= 2U && (idx - 2U) < internal_types_.size()) ? &internal_types_[idx - 2U] : nullptr;
        }
        const std::size_t idx = static_cast<std::size_t>(tid - 1U);
        return (idx < types_.size()) ? &types_[idx] : nullptr;
    }

    dct8_type_handle register_type(const dct8_type_meta* meta) noexcept {
        constexpr dct8_type_handle INVALID_HANDLE{DCT8_INVALID_TYPE, DCT8_NO_HOT_BIN, 0};
        if (!meta) return INVALID_HANDLE;
        if (meta->reclaim_mode > DCT8_RECLAIM_MANUAL) return INVALID_HANDLE;
        if (meta->scan_kind > DCT8_SCAN_CALLBACK) return INVALID_HANDLE;
        if (meta->align != 0 && ((meta->align & (meta->align - 1U)) != 0 || meta->align > 32768U)) {
            return INVALID_HANDLE;
        }
        if (meta->reclaim_mode == DCT8_RECLAIM_MANUAL) {
            if (meta->finalize_fn != nullptr || meta->trace_fn != nullptr) return INVALID_HANDLE;
        } else if (meta->reclaim_mode == DCT8_RECLAIM_TRACED_LAZY_FIN) {
            if (meta->finalize_fn == nullptr) return INVALID_HANDLE;
        }
        if (meta->scan_kind == DCT8_SCAN_CALLBACK) {
            if (meta->trace_fn == nullptr) return INVALID_HANDLE;
        } else if (meta->trace_fn != nullptr) {
            return INVALID_HANDLE;
        }
        if (meta->scan_kind == DCT8_SCAN_CONTIGUOUS_RANGE) {
            if (meta->scan.range.count_offset != 0xFFFFU && meta->scan.range.count_bytes != 4U
                && meta->scan.range.count_bytes != 8U) {
                return INVALID_HANDLE;
            }
            if (meta->byte_size > 0 && meta->scan.range.start_offset > meta->byte_size) return INVALID_HANDLE;
        } else if (meta->scan_kind == DCT8_SCAN_TAGGED_SLOTS) {
            const std::uint8_t bps = meta->scan.tagged.bits_per_slot;
            if (bps != 1U && bps != 2U && bps != 4U) return INVALID_HANDLE;
            if (static_cast<std::size_t>(meta->scan.tagged.max_slots) * bps > 64U) return INVALID_HANDLE;
            if (meta->scan.tagged.ptr_tag >= (1U << bps)) return INVALID_HANDLE;
        }

        const std::uint16_t eff_align = (meta->align == 0) ? 8U : meta->align;
        std::uint32_t       stride    = 0;
        if (meta->byte_size > 0) {
            const std::size_t raw = dct8::detail::align_up(
                std::max<std::size_t>(meta->byte_size, dct8::detail::kMinStrideBytes),
                std::max<std::size_t>(eff_align, 8U));
            if (raw <= dct8::detail::kMaxSmallSize) {
                stride = static_cast<std::uint32_t>(raw);
            } else if (raw <= dct8::detail::kMaxMediumBytes) {
                const int ci = dct8::detail::medium_class_index(raw, eff_align);
                stride       = (ci >= 0) ? dct8::detail::kMediumSizeClasses[static_cast<std::size_t>(ci)]
                                         : static_cast<std::uint32_t>(raw);
            } else {
                stride = static_cast<std::uint32_t>(raw);
            }
        }

        const bool want_hot = (meta->flags & DCT8_TYPE_HOT_BIN) != 0U;
        if (want_hot && (meta->byte_size == 0 || stride > dct8::detail::kMaxSmallSize)) {
            return INVALID_HANDLE;
        }

        if (types_.size() + 1U >= static_cast<std::size_t>(dct8::detail::kInternalTypeBit)) return INVALID_HANDLE;
        std::uint16_t hot_bin = DCT8_NO_HOT_BIN;
        if (want_hot) {
            if (next_hot_bin_ >= DCT8_HOT_BIN_COUNT) return INVALID_HANDLE;
            hot_bin = next_hot_bin_++;
        }

        TypeDesc td{};
        td.type_id      = static_cast<dct8_type_id>(types_.size() + 1U);
        td.hot_bin      = hot_bin;
        td.byte_size    = meta->byte_size;
        td.stride_bytes = stride;
        td.align        = eff_align;
        td.reclaim_mode = meta->reclaim_mode;
        td.scan_kind    = meta->scan_kind;
        td.flags        = meta->flags;
        td.bitmap64     = (meta->scan_kind == DCT8_SCAN_BITMAP64) ? meta->scan.bitmap64 : 0ULL;
        td.is_noscan    = (meta->scan_kind == DCT8_SCAN_POINTER_FREE
                           || (meta->scan_kind == DCT8_SCAN_BITMAP64 && td.bitmap64 == 0ULL))
                              ? 1U
                              : 0U;
        if (meta->scan_kind == DCT8_SCAN_CONTIGUOUS_RANGE) {
            td.scan_aux = dct8::detail::pack_scan_range(
                meta->scan.range.start_offset, meta->scan.range.count_offset, meta->scan.range.count_bytes);
        } else if (meta->scan_kind == DCT8_SCAN_TAGGED_SLOTS) {
            td.scan_aux = dct8::detail::pack_scan_tagged(
                meta->scan.tagged.tag_offset, meta->scan.tagged.slots_offset, meta->scan.tagged.bits_per_slot,
                meta->scan.tagged.ptr_tag, meta->scan.tagged.max_slots);
        }
        td.trace_fn    = meta->trace_fn;
        td.finalize_fn = meta->finalize_fn;

        types_.push_back(td);
        rec_by_type_.push_back(nullptr);
        return {td.type_id, td.hot_bin, td.stride_bytes};
    }

    dct8_type_id get_or_register_cpp_type(std::uint32_t    stride_bytes,
                                          std::uint16_t    align,
                                          std::uint8_t     scan_kind,
                                          std::uint64_t    ptr_mask,
                                          dct8_finalize_fn finalize_fn,
                                          dct8_trace_fn    trace_fn) noexcept {
        for (const auto& k : cpp_type_cache_) {
            if (k.stride_bytes == stride_bytes && k.align == align && k.scan_kind == scan_kind
                && k.ptr_mask == ptr_mask && k.finalize_fn == finalize_fn && k.trace_fn == trace_fn) {
                return k.type_id;
            }
        }
        const dct8_type_id tid = static_cast<dct8_type_id>(dct8::detail::kInternalTypeBit | (internal_types_.size() + 2U));
        TypeDesc           td{};
        td.type_id      = tid;
        td.byte_size    = stride_bytes;
        td.stride_bytes = stride_bytes;
        td.align        = align;
        td.reclaim_mode = DCT8_RECLAIM_TRACED;
        td.scan_kind    = scan_kind;
        td.bitmap64     = ptr_mask;
        td.is_noscan    = (scan_kind == DCT8_SCAN_POINTER_FREE
                           || (scan_kind == DCT8_SCAN_BITMAP64 && ptr_mask == 0ULL))
                              ? 1U
                              : 0U;
        td.finalize_fn  = finalize_fn;
        td.trace_fn     = trace_fn;
        internal_types_.push_back(td);
        rec_by_internal_type_.push_back(nullptr);
        cpp_type_cache_.push_back({stride_bytes, align, scan_kind, ptr_mask, finalize_fn, trace_fn, tid});
        return tid;
    }

    // ------------------------------------------------------------------------
    // Off-Heap Roots & Custom VM Root Walkers (Zero Mutexes!)
    // ------------------------------------------------------------------------
    std::uintptr_t* alloc_root_slot(std::uintptr_t init_val) noexcept {
        has_persistent_roots_ = true;
        ++live_roots_;
        std::uintptr_t* slot = nullptr;
        if (!free_root_slots_.empty()) {
            slot = free_root_slots_.back();
            free_root_slots_.pop_back();
            *slot = init_val;
        } else if (inline_roots_used_ < INLINE_ROOT_CAP) {
            slot                      = &inline_roots_[inline_roots_used_++];
            *slot                     = init_val;
        } else {
            if (root_slabs_.empty() || root_slab_pos_ >= 4096U) {
                auto* slab = static_cast<std::uintptr_t*>(std::calloc(4096U, sizeof(std::uintptr_t)));
                if (!slab) std::abort();
                slab[0] = init_val;
                root_slabs_.push_back(slab);
                root_slab_pos_ = 1U;
                slot           = &slab[0];
            } else {
                slot  = &root_slabs_.back()[root_slab_pos_++];
                *slot = init_val;
            }
        }
        return slot;
    }

    void free_root_slot(std::uintptr_t* slot) noexcept {
        if (!slot) return;
        *slot = 0U;
        free_root_slots_.push_back(slot);
        if (live_roots_ > 0U) --live_roots_;
    }

    void set_root_slot(std::uintptr_t* slot, std::uintptr_t new_ptr) noexcept {
        if (slot) *slot = new_ptr;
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
            if (root_walkers_[i].id == walker_id) {
                root_walkers_[i] = root_walkers_.back();
                root_walkers_.pop_back();
                return;
            }
        }
    }

    // ------------------------------------------------------------------------
    // Single-Owner Attach / Detach & Ephemeral Fast Reset
    // ------------------------------------------------------------------------
    void attach_owner(ThreadSlot* tls, const std::uintptr_t* sp_hi) noexcept {
        ThreadSlot* cur = owner_tls_.load(std::memory_order_acquire);
        if (cur == tls) {
            ++attach_depth_;
            return;
        }
        ThreadSlot* expected = nullptr;
        if (DCT8_UNLIKELY(!owner_tls_.compare_exchange_strong(
                expected, tls, std::memory_order_acq_rel, std::memory_order_acquire))) {
            // Concurrent attach from a second thread violates single-owner (!Sync) contract!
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
            if (m->needs_lazy_sweep != 0U) {
                m->fast_full_tag    = 0ULL;
                m->needs_lazy_sweep = 0U;
            }
            m->wp_state      = dct8::detail::kWpNursery;
            m->capacity      = 0;
            m->live_slots    = 0;
            m->survive_age   = 0;
            m->is_recycled   = 0;
            m->in_mark_queue = 0;
            if (m->mark_clean != 0U) m->used_alloc_words = static_cast<std::uint8_t>(m->bitmap_words);
            push_empty_block(m->word_stride, m);
        }

        for (BlockMeta* sp = spans_head_; sp != nullptr;) {
            BlockMeta* nxt = sp->next_block;
            if (sp->block_kind.load(std::memory_order_relaxed) == dct8::detail::kBlockLargeSpan) {
                dct8::detail::pool_free_large_span(sp);
            } else {
                dct8::detail::pool_free_blocks(sp, sp->span_blocks, clear_cards);
            }
            sp = nxt;
        }
        spans_head_               = nullptr;
        active_span_count_        = 0;
        has_large_spans_          = false;
        bytes_since_gc_           = 0;
        stats_.traced_live_bytes  = 0;
    }

    void detach_owner(ThreadSlot* tls) noexcept {
        if (attach_depth_ > 1U) {
            --attach_depth_;
            return;
        }
        const bool ephemeral_eligible =
            !is_parcel_builder_ && !has_persistent_roots_ && live_roots_ == 0U && root_walkers_.empty()
            && active_finalizable_blocks_ == 0U && manual_blocks_ever_ == 0U;

        if (ephemeral_eligible) {
            tls->drop_all_traced_bins_fast();
            tls->hot.active_heap = nullptr;
            if (all_blocks_ != nullptr || spans_head_ != nullptr) {
                fast_reset_all();
            }
        } else {
            tls->trim_all_bins(/*orphan_manual=*/false);
            tls->hot.active_heap = nullptr;
        }
        attach_depth_ = 0U;
        sp_hi_        = nullptr;
        owner_tls_.store(nullptr, std::memory_order_release);
    }

    // ------------------------------------------------------------------------
    // Block Acquisition (Tier 1, Tier 2, Tier 3, & >4 MiB kLargeSpan)
    // ------------------------------------------------------------------------
    BlockMeta* pop_recyclable_matching(std::uint16_t    w,
                                       std::uint16_t    bstride,
                                       bool             is_small,
                                       bool             is_noscan,
                                       dct8_type_id     type_id,
                                       std::uint8_t     reclaim_mode,
                                       std::uint8_t     scan_kind,
                                       std::uint64_t    ptr_mask,
                                       std::uint64_t    scan_aux,
                                       dct8_trace_fn    trace_fn,
                                       dct8_finalize_fn finalize_fn) noexcept {
        if (type_id != 0U) {
            BlockMeta** pp = &type_recyclable_head(type_id);
            while (*pp != nullptr) {
                BlockMeta* cand = *pp;
                if (cand->byte_stride == bstride) {
                    *pp                = cand->next_recycle;
                    cand->next_recycle = nullptr;
                    cand->survive_age  = 0U;
                    return cand;
                }
                pp = &cand->next_recycle;
            }
            return nullptr;
        }
        if (finalize_fn != nullptr) {
            BlockMeta** pp = &rec_fin_;
            while (*pp != nullptr) {
                BlockMeta* cand = *pp;
                if (cand->byte_stride == bstride && cand->reclaim_mode == reclaim_mode
                    && cand->finalize_fn == finalize_fn && cand->scan_kind == scan_kind
                    && cand->slot_ptr_mask == (is_noscan ? 0ULL : ptr_mask)
                    && cand->scan_aux == scan_aux && cand->trace_fn == trace_fn) {
                    *pp                = cand->next_recycle;
                    cand->next_recycle = nullptr;
                    cand->survive_age  = 0U;
                    return cand;
                }
                pp = &cand->next_recycle;
            }
            return nullptr;
        }
        if (!is_small || reclaim_mode != DCT8_RECLAIM_TRACED) return nullptr;

        if (is_noscan && (rec_dirty_noscan_ & (1ULL << w)) != 0ULL) {
            BlockMeta* cand  = rec_noscan_[w];
            rec_noscan_[w]   = cand->next_recycle;
            cand->next_recycle = nullptr;
            if (!rec_noscan_[w]) rec_dirty_noscan_ &= ~(1ULL << w);
            cand->survive_age = 0U;
            return cand;
        }
        if (scan_kind == DCT8_SCAN_CONSERVATIVE && (rec_dirty_untyped_ & (1ULL << w)) != 0ULL) {
            BlockMeta* cand   = rec_untyped_[w];
            rec_untyped_[w]   = cand->next_recycle;
            cand->next_recycle = nullptr;
            if (!rec_untyped_[w]) rec_dirty_untyped_ &= ~(1ULL << w);
            cand->survive_age = 0U;
            return cand;
        }
        if (!is_noscan && scan_kind == DCT8_SCAN_BITMAP64 && (rec_dirty_scan_ & (1ULL << w)) != 0ULL) {
            BlockMeta** pp = &rec_scan_[w];
            while (*pp != nullptr) {
                BlockMeta* cand = *pp;
                if (cand->slot_ptr_mask == ptr_mask) {
                    *pp                = cand->next_recycle;
                    cand->next_recycle = nullptr;
                    if (!rec_scan_[w]) rec_dirty_scan_ &= ~(1ULL << w);
                    cand->survive_age = 0U;
                    return cand;
                }
                pp = &cand->next_recycle;
            }
        }
        return nullptr;
    }

    BlockMeta* acquire_traced_stride_block(ThreadSlot&      tls,
                                           std::uint16_t    bstride,
                                           dct8_type_id     type_id,
                                           std::uint8_t     reclaim_mode,
                                           std::uint8_t     scan_kind,
                                           std::uint64_t    ptr_mask,
                                           std::uint64_t    scan_aux,
                                           dct8_trace_fn    trace_fn,
                                           dct8_finalize_fn finalize_fn,
                                           bool&            is_recycled_out) noexcept {
        is_recycled_out = false;
        if (DCT8_LIKELY(is_parcel_builder_ && all_blocks_ == nullptr)) {
            BlockMeta* m = dct8::detail::tls_pop_clean_block(&tls, heap_id_, /*skip_owner_store=*/true);
            if (!m) return nullptr;
            dct8::detail::configure_stride_block(m, heap_id_, bstride, type_id, reclaim_mode, scan_kind,
                                                 ptr_mask, scan_aux, trace_fn, finalize_fn, nullptr,
                                                 /*private_builder=*/true);
            m->fast_full_tag = 0ULL;
            m->in_heap_list  = 1U;
            m->next_block    = nullptr;
            m->next_gen      = nullptr;
            all_blocks_      = m;
            nursery_head_    = m;
            min_addr_        = m->block_addr;
            max_addr_        = m->block_addr + dct8::detail::kBlockSize;
            bytes_since_gc_  = dct8::detail::kBlockSize;
            if (finalize_fn != nullptr) ++active_finalizable_blocks_;
            return m;
        }
        const std::uint16_t w       = static_cast<std::uint16_t>(bstride >> 3);
        const bool          is_small = (w <= dct8::detail::kMaxSmallWords);
        const bool          is_noscan = (scan_kind == DCT8_SCAN_POINTER_FREE)
                                        || (scan_kind == DCT8_SCAN_BITMAP64 && ptr_mask == 0ULL);

        const std::uint64_t want_tag =
            (type_id == 0U && finalize_fn == nullptr && scan_kind != DCT8_SCAN_CALLBACK
             && scan_kind != DCT8_SCAN_CONTIGUOUS_RANGE && scan_kind != DCT8_SCAN_TAGGED_SLOTS)
                ? ((static_cast<std::uint64_t>(heap_id_) << 20) | (static_cast<std::uint64_t>(w) << 4)
                   | (is_noscan ? 2ULL : 1ULL))
                : 0ULL;

        auto prep_empty = [&](BlockMeta* m) noexcept {
            if (want_tag != 0ULL && m->fast_full_tag == want_tag
                && m->slot_ptr_mask == (is_noscan ? 0ULL : ptr_mask)
                && m->scan_kind == scan_kind && m->needs_lazy_sweep == 0U) {
                m->capacity      = static_cast<std::uint16_t>(dct8::detail::kBlockSize / bstride);
                m->is_recycled   = 0U;
                m->survive_age   = 0U;
                m->live_slots    = 0U;
                m->search_word   = 0U;
                m->in_mark_queue = 0U;
            } else {
                dct8::detail::configure_stride_block(m, heap_id_, bstride, type_id, reclaim_mode, scan_kind,
                                                     ptr_mask, scan_aux, trace_fn, finalize_fn, nullptr,
                                                     is_parcel_builder_, /*skip_zero_alloc_bits=*/!is_parcel_builder_);
                m->fast_full_tag = 0ULL;
            }
            m->next_gen   = nursery_head_;
            nursery_head_ = m;
            if (finalize_fn != nullptr) ++active_finalizable_blocks_;
        };

        // 1. L2-warm exact-stride empty block (zero memset/bitmap init when fast_full_tag matches!)
        if (BlockMeta* m = pop_empty_matching(w, is_small)) {
            prep_empty(m);
            bytes_since_gc_ += dct8::detail::kBlockSize;
            return m;
        }

        // 2. Any cached empty block (always beats fragmented Swiss-cheese recycled blocks!)
        if (BlockMeta* m = pop_empty_any()) {
            prep_empty(m);
            bytes_since_gc_ += dct8::detail::kBlockSize;
            return m;
        }

        // 3. Recyclable partially-live nursery block (swept lazily right before refill;
        //    bytes_since_gc_ charged in refill_traced_bin_raw only once a free run is claimed!)
        if (BlockMeta* rec = pop_recyclable_matching(w, bstride, is_small, is_noscan, type_id, reclaim_mode, scan_kind,
                                                     ptr_mask, scan_aux, trace_fn, finalize_fn)) {
            is_recycled_out = true;
            return rec;
        }

        // 4. Carve fresh 32 KiB block from zero-lock TLS magazine / lock-free CleanBatchPool!
        BlockMeta* m = dct8::detail::tls_pop_clean_block(&tls, heap_id_, /*skip_owner_store=*/true);
        if (!m) return nullptr;
        update_bounds(m->block_addr, m->block_addr + dct8::detail::kBlockSize);
        m->in_heap_list = 1U;
        m->next_block   = all_blocks_;
        all_blocks_     = m;
        prep_empty(m);
        bytes_since_gc_ += dct8::detail::kBlockSize;
        return m;
    }

    BlockMeta* acquire_manual_stride_block(std::uint16_t bstride, dct8_type_id type_id) noexcept {
        BlockMeta* m = dct8::detail::pool_alloc_blocks(heap_id_, 1U);
        if (!m) return nullptr;
        auto* ml = ensure_manual_ledger();
        ++manual_blocks_ever_;
        ml->active_refs.fetch_add(1U, std::memory_order_relaxed);
        dct8::detail::configure_stride_block(m, heap_id_, bstride, type_id, DCT8_RECLAIM_MANUAL,
                                             DCT8_SCAN_POINTER_FREE, 0ULL, 0ULL, nullptr, nullptr, ml);
        return m;
    }

    void* alloc_tier3_or_large(ThreadSlot& tls, const TypeDesc* td, std::size_t bytes, std::size_t align) noexcept {
        const std::size_t eff_align = std::max<std::size_t>(align < 16U ? 16U : align, td->align);
        const std::size_t eff_bytes = std::max<std::size_t>(bytes, 16U);

        // Tier 3: coalesced 32 KiB spans up to 3,936 KiB (recip24 == 0, 64-bit span_bytes!)
        if (eff_align <= dct8::detail::kBlockSize && eff_bytes <= dct8::detail::kMaxSpanBytes) {
            const std::size_t nblks =
                dct8::detail::align_up(eff_bytes, dct8::detail::kBlockSize) >> dct8::detail::kBlockShift;
            BlockMeta* sp = dct8::detail::pool_alloc_blocks(heap_id_, nblks);
            if (!sp) return nullptr;

            sp->span_blocks      = static_cast<std::uint8_t>(nblks);
            sp->span_bytes       = eff_bytes;
            sp->recip24          = 0U;
            sp->capacity         = 1U;
            sp->bitmap_words     = 1U;
            sp->alloc_bits[0]    = 1ULL;
            sp->mark_bits[0]     = 0ULL;
            sp->pending_slots[0] = 0ULL;
            sp->type_id          = td->type_id;
            sp->reclaim_mode     = td->reclaim_mode;
            sp->scan_kind        = td->scan_kind;
            sp->is_noscan        = td->is_noscan;
            sp->slot_ptr_mask    = td->bitmap64;
            sp->scan_aux         = td->scan_aux;
            sp->trace_fn         = td->trace_fn;
            sp->finalize_fn      = td->finalize_fn;
            sp->needs_finalize.store(
                (td->reclaim_mode == DCT8_RECLAIM_TRACED && td->finalize_fn != nullptr) ? 1U : 0U,
                std::memory_order_relaxed);

            if (td->reclaim_mode == DCT8_RECLAIM_MANUAL) {
                auto* ml = ensure_manual_ledger();
                ++manual_blocks_ever_;
                ml->active_refs.fetch_add(1U, std::memory_order_relaxed);
                ml->live_bytes.fetch_add(static_cast<std::int64_t>(eff_bytes), std::memory_order_relaxed);
                sp->manual_ledger = ml;
                sp->manual_state.store((1ULL << dct8::detail::kManualAllocShift) | dct8::detail::kManualRetired,
                                       std::memory_order_release);
                return reinterpret_cast<void*>(sp->block_addr);
            }

            update_bounds(sp->block_addr, sp->block_addr + nblks * dct8::detail::kBlockSize);
            ++active_span_count_;
            if (td->finalize_fn != nullptr) ++active_finalizable_blocks_;
            sp->touched_epoch = epoch_;
            sp->next_block    = spans_head_;
            spans_head_       = sp;
            bytes_since_gc_ += nblks * dct8::detail::kBlockSize;
            (void)tls;
            return reinterpret_cast<void*>(sp->block_addr);
        }

        // Unbounded > 3,936 KiB kLargeSpan (unified BlockMeta at metas[5], recip24 == 0, 64-bit span_bytes!)
        dct8::detail::ManualLedger* ml = nullptr;
        if (td->reclaim_mode == DCT8_RECLAIM_MANUAL) {
            ml = ensure_manual_ledger();
            ml->active_refs.fetch_add(1U, std::memory_order_relaxed);
            ml->live_bytes.fetch_add(static_cast<std::int64_t>(eff_bytes), std::memory_order_relaxed);
        }
        BlockMeta* sp = dct8::detail::pool_alloc_large_span(heap_id_, eff_bytes, eff_align, td, ml);
        if (!sp) {
            if (ml != nullptr) {
                ml->live_bytes.fetch_sub(static_cast<std::int64_t>(eff_bytes), std::memory_order_relaxed);
                dct8::detail::release_manual_ledger(ml);
            }
            return nullptr;
        }
        if (td->reclaim_mode == DCT8_RECLAIM_MANUAL) {
            ++manual_blocks_ever_;
            return reinterpret_cast<void*>(sp->block_addr);
        }

        auto*                cl   = dct8::detail::chunk_layout_from_addr(sp->block_addr);
        const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(cl);
        update_bounds(base, base + cl->header.mmap_bytes);
        ++active_span_count_;
        has_large_spans_ = true;
        if (td->finalize_fn != nullptr) ++active_finalizable_blocks_;
        sp->touched_epoch = epoch_;
        sp->next_block    = spans_head_;
        spans_head_       = sp;
        bytes_since_gc_ += cl->header.mmap_bytes;
        return reinterpret_cast<void*>(sp->block_addr);
    }

    // ------------------------------------------------------------------------
    // Bin Refill with Lazy Sweep
    // ------------------------------------------------------------------------
    void maybe_collect_on_alloc(ThreadSlot& tls) noexcept {
        if (DCT8_UNLIKELY(bytes_since_gc_ >= effective_collect_bytes_)) {
            collect_attached(tls, /*force_major=*/false);
        }
    }

    std::uintptr_t refill_traced_bin_raw(ThreadSlot&            tls,
                                         std::uintptr_t&        bin_cursor,
                                         std::uintptr_t&        bin_limit,
                                         dct8::detail::BinMeta& bm,
                                         std::uint16_t          bstride,
                                         dct8_type_id           type_id,
                                         std::uint8_t           reclaim_mode,
                                         std::uint8_t           scan_kind,
                                         std::uint64_t          ptr_mask,
                                         std::uint64_t          scan_aux,
                                         dct8_trace_fn          trace_fn,
                                         dct8_finalize_fn       finalize_fn) noexcept {
        maybe_collect_on_alloc(tls);

        if (BlockMeta* cur_m = bm.meta) {
            const bool compatible = (cur_m->byte_stride == bstride) && (cur_m->type_id == type_id)
                                    && (cur_m->reclaim_mode == reclaim_mode) && (cur_m->scan_kind == scan_kind)
                                    && (cur_m->slot_ptr_mask == (scan_kind == DCT8_SCAN_POINTER_FREE ? 0ULL : ptr_mask))
                                    && (cur_m->scan_aux == scan_aux) && (cur_m->trace_fn == trace_fn)
                                    && (cur_m->finalize_fn == finalize_fn);
            if (!compatible) {
                dct8::detail::trim_one_traced_bin_raw(bin_cursor, bin_limit, bm, /*orphan_manual=*/false);
            } else if (cur_m->is_recycled != 0U && cur_m->search_word < cur_m->bitmap_words) {
                dct8::detail::finish_lazy_sweep(cur_m);
                auto [s_beg, s_end] = dct8::detail::find_free_slot_run(cur_m);
                if (s_beg < s_end) {
                    dct8::detail::set_slot_range_bits(cur_m->alloc_bits, s_beg, s_end);
                    const std::uintptr_t p0 = cur_m->block_addr + static_cast<std::size_t>(s_beg) * bstride;
                    bin_cursor              = p0;
                    bin_limit               = cur_m->block_addr + static_cast<std::size_t>(s_end) * bstride;
                    bm.span_end             = s_end;
                    return p0;
                }
            } else if (cur_m->alloc_bits_deferred != 0U || (bin_cursor != 0U && bin_cursor < bin_limit)) {
                dct8::detail::trim_one_traced_bin_raw(bin_cursor, bin_limit, bm, /*orphan_manual=*/false);
            }
        }

        const std::uint16_t w = static_cast<std::uint16_t>(bstride >> 3);
        const bool          is_noscan =
            (scan_kind == DCT8_SCAN_POINTER_FREE) || (scan_kind == DCT8_SCAN_BITMAP64 && ptr_mask == 0ULL);
        const std::uint64_t fast_tag =
            (type_id == 0U && finalize_fn == nullptr && scan_kind != DCT8_SCAN_CALLBACK
             && scan_kind != DCT8_SCAN_CONTIGUOUS_RANGE && scan_kind != DCT8_SCAN_TAGGED_SLOTS)
                ? ((static_cast<std::uint64_t>(heap_id_) << 20) | (static_cast<std::uint64_t>(w) << 4)
                   | (is_noscan ? 2ULL : 1ULL))
                : 0ULL;

        for (;;) {
            bool       is_recycled = false;
            BlockMeta* m           = acquire_traced_stride_block(
                tls, bstride, type_id, reclaim_mode, scan_kind, ptr_mask, scan_aux, trace_fn, finalize_fn, is_recycled);
            if (!m) return 0;
            __atomic_store_n(&bm.meta, m, __ATOMIC_RELAXED);

            if (!is_recycled) {
                if (is_parcel_builder_ && m->mark_clean != 0U) {
                    // Defer alloc_bits[0..used) materialization until trim so short parcels skip 176B set + 168B clear!
                    m->alloc_bits_deferred = 1U;
                    m->fast_full_tag       = 0ULL;
                } else if (fast_tag == 0ULL || m->fast_full_tag != fast_tag) {
                    dct8::detail::fill_alloc_bits_full(m->alloc_bits, m->capacity);
                    m->used_alloc_words = static_cast<std::uint8_t>(m->bitmap_words);
                    m->fast_full_tag    = fast_tag;
                }
                const std::uintptr_t p0 = m->block_addr;
                bin_cursor              = p0;
                bin_limit               = p0 + static_cast<std::size_t>(m->capacity) * bstride;
                bm.span_end             = m->capacity;
                return p0;
            }

            // Lazily sweep recycled non-finalizable block in L1 right before refilling!
            dct8::detail::finish_lazy_sweep(m);
            auto [s_beg, s_end] = dct8::detail::find_free_slot_run(m);
            if (s_beg < s_end) {
                bytes_since_gc_ += (dct8::detail::kBlockSize >> 1);
                dct8::detail::set_slot_range_bits(m->alloc_bits, s_beg, s_end);
                const std::uintptr_t p0 = m->block_addr + static_cast<std::size_t>(s_beg) * bstride;
                bin_cursor              = p0;
                bin_limit               = m->block_addr + static_cast<std::size_t>(s_end) * bstride;
                bm.span_end             = s_end;
                return p0;
            }
        }
    }

    std::uintptr_t refill_traced_bin(ThreadSlot&            tls,
                                     dct8_bump_bin&         bin,
                                     dct8::detail::BinMeta& bm,
                                     std::uint16_t          bstride,
                                     dct8_type_id           type_id,
                                     std::uint8_t           reclaim_mode,
                                     std::uint8_t           scan_kind,
                                     std::uint64_t          ptr_mask,
                                     std::uint64_t          scan_aux,
                                     dct8_trace_fn          trace_fn,
                                     dct8_finalize_fn       finalize_fn) noexcept {
        return refill_traced_bin_raw(tls, bin.cursor, bin.limit, bm, bstride, type_id, reclaim_mode, scan_kind,
                                     ptr_mask, scan_aux, trace_fn, finalize_fn);
    }

    void* alloc_from_type(ThreadSlot& tls, dct8_type_id type_id, std::size_t dyn_bytes, std::size_t dyn_align) noexcept {
        const TypeDesc* td = find_type(type_id);
        if (!td) return nullptr;

        const std::size_t req_bytes = (dyn_bytes > 0) ? dyn_bytes : td->byte_size;
        const std::size_t req_align = (dyn_align > 0) ? std::max<std::size_t>(dyn_align, td->align) : td->align;
        if (req_align == 0 || (req_align & (req_align - 1U)) != 0 || req_align > dct8::detail::kBlockSize) {
            return nullptr;
        }

        const std::size_t eff_bytes  = std::max<std::size_t>(req_bytes, dct8::detail::kMinStrideBytes);
        const std::size_t eff_align  = std::max<std::size_t>(req_align, 8U);
        const std::size_t raw_stride = dct8::detail::align_up(eff_bytes, eff_align);

        if (raw_stride > dct8::detail::kMaxMediumBytes) {
            if (td->reclaim_mode != DCT8_RECLAIM_MANUAL) maybe_collect_on_alloc(tls);
            return alloc_tier3_or_large(tls, td, eff_bytes, eff_align);
        }

        std::uint16_t bstride = 0;
        int           med_idx = -1;
        if (raw_stride <= dct8::detail::kMaxSmallSize) {
            bstride = static_cast<std::uint16_t>(raw_stride);
        } else {
            med_idx = dct8::detail::medium_class_index(eff_bytes, eff_align);
            if (med_idx < 0) {
                if (td->reclaim_mode != DCT8_RECLAIM_MANUAL) maybe_collect_on_alloc(tls);
                return alloc_tier3_or_large(tls, td, eff_bytes, eff_align);
            }
            bstride = dct8::detail::kMediumSizeClasses[static_cast<std::size_t>(med_idx)];
        }

        if (td->reclaim_mode == DCT8_RECLAIM_MANUAL) {
            if (td->hot_bin < DCT8_HOT_BIN_COUNT && dyn_bytes == 0 && bstride == td->stride_bytes) {
                dct8_bump_bin&         bin = tls.hot.bins[td->hot_bin];
                dct8::detail::BinMeta& bm  = tls.hot_meta[td->hot_bin];
                if (bm.meta && bm.meta->type_id == td->type_id && bm.meta->byte_stride == bstride) {
                    const std::uintptr_t p    = bin.cursor;
                    const std::uintptr_t next = p + bstride;
                    if (p != 0U && next <= bin.limit) {
                        __atomic_store_n(&bin.cursor, next, __ATOMIC_RELAXED);
                        return reinterpret_cast<void*>(p);
                    }
                }
                if (bm.meta) {
                    const std::uint32_t used = static_cast<std::uint32_t>((bin.cursor - bm.meta->block_addr) / bstride);
                    dct8::detail::retire_manual_block(bm.meta, used, /*orphaned=*/false);
                    __atomic_store_n(&bm.meta, static_cast<BlockMeta*>(nullptr), __ATOMIC_RELEASE);
                }
                BlockMeta* m = acquire_manual_stride_block(bstride, td->type_id);
                if (!m) return nullptr;
                tls.dirty_hot |= (1U << td->hot_bin);
                __atomic_store_n(&bin.cursor, m->block_addr + bstride, __ATOMIC_RELAXED);
                bin.limit   = m->block_addr + static_cast<std::size_t>(m->capacity) * bstride;
                bm.span_end = m->capacity;
                __atomic_store_n(&bm.meta, m, __ATOMIC_RELEASE);
                return reinterpret_cast<void*>(m->block_addr);
            }
            const std::size_t slot_idx =
                (med_idx >= 0) ? static_cast<std::size_t>(med_idx)
                               : (static_cast<std::size_t>(bstride >> 4) % dct8::detail::kMediumClassCount);
            dct8_bump_bin&         bin = tls.medium_bins[slot_idx];
            dct8::detail::BinMeta& bm  = tls.medium_meta[slot_idx];
            if (bm.meta && bm.meta->reclaim_mode == DCT8_RECLAIM_MANUAL && bm.meta->byte_stride == bstride) {
                const std::uintptr_t p    = bin.cursor;
                const std::uintptr_t next = p + bstride;
                if (p != 0 && next <= bin.limit) {
                    __atomic_store_n(&bin.cursor, next, __ATOMIC_RELAXED);
                    return reinterpret_cast<void*>(p);
                }
            }
            if (bm.meta) dct8::detail::trim_one_traced_bin(bin, bm, /*orphan_manual=*/false);
            BlockMeta* m = acquire_manual_stride_block(bstride, td->type_id);
            if (!m) return nullptr;
            tls.dirty_medium |= (1U << slot_idx);
            __atomic_store_n(&bin.cursor, m->block_addr + bstride, __ATOMIC_RELAXED);
            bin.limit   = m->block_addr + static_cast<std::size_t>(m->capacity) * bstride;
            bm.span_end = m->capacity;
            __atomic_store_n(&bm.meta, m, __ATOMIC_RELEASE);
            return reinterpret_cast<void*>(m->block_addr);
        }

        if (td->hot_bin < DCT8_HOT_BIN_COUNT && dyn_bytes == 0 && bstride == td->stride_bytes) {
            dct8_bump_bin&         bin = tls.hot.bins[td->hot_bin];
            dct8::detail::BinMeta& bm  = tls.hot_meta[td->hot_bin];
            if (bm.meta && bm.meta->type_id == td->type_id && bm.meta->byte_stride == bstride) {
                const std::uintptr_t p    = bin.cursor;
                const std::uintptr_t next = p + bstride;
                if (p != 0U && next <= bin.limit) {
                    bin.cursor = next;
                    return reinterpret_cast<void*>(p);
                }
            }
            const std::uintptr_t p = refill_traced_bin(
                tls, bin, bm, bstride, td->type_id, td->reclaim_mode, td->scan_kind, td->bitmap64, td->scan_aux,
                td->trace_fn, td->finalize_fn);
            if (!p) return nullptr;
            tls.dirty_hot |= (1U << td->hot_bin);
            bin.cursor = p + bstride;
            return reinterpret_cast<void*>(p);
        }

        const std::size_t mslot =
            (med_idx >= 0) ? static_cast<std::size_t>(med_idx)
                           : (static_cast<std::size_t>(bstride >> 4) % dct8::detail::kMediumClassCount);
        dct8_bump_bin&         bin = tls.medium_bins[mslot];
        dct8::detail::BinMeta& bm  = tls.medium_meta[mslot];
        if (bm.meta && bm.meta->type_id == td->type_id && bm.meta->byte_stride == bstride
            && bm.meta->reclaim_mode == td->reclaim_mode) {
            const std::uintptr_t p    = bin.cursor;
            const std::uintptr_t next = p + bstride;
            if (p != 0 && next <= bin.limit) {
                bin.cursor = next;
                return reinterpret_cast<void*>(p);
            }
        }
        const std::uintptr_t p = refill_traced_bin(
            tls, bin, bm, bstride, td->type_id, td->reclaim_mode, td->scan_kind, td->bitmap64, td->scan_aux,
            td->trace_fn, td->finalize_fn);
        if (!p) return nullptr;
        tls.dirty_medium |= (1U << mslot);
        bin.cursor = p + bstride;
        return reinterpret_cast<void*>(p);
    }

    // ------------------------------------------------------------------------
    // Pure Single-Owner Non-Atomic Mark + Lazy Sweep GC
    // ------------------------------------------------------------------------
    struct RootWalkerBatch {
        const MarkContext* ctx;
        std::uintptr_t     buf[64];
        std::size_t        cnt = 0;

        void flush() noexcept {
            if (cnt > 0U) {
                dct8::detail::simd_scan_root_range(*ctx, buf, buf + cnt);
                cnt = 0U;
            }
        }
    };

    static void root_walker_mark_trampoline(void* mark_ctx, const void* child_ptr) {
        if (!child_ptr) return;
        auto* b       = static_cast<RootWalkerBatch*>(mark_ctx);
        b->buf[b->cnt++] = reinterpret_cast<std::uintptr_t>(child_ptr);
        if (DCT8_UNLIKELY(b->cnt == 64U)) b->flush();
    }

    void promote_and_seal_nursery() noexcept {
        if (cfg_.barrier_mode != DCT8_BARRIER_CARD_TABLE) return;
        for (BlockMeta* m = nursery_head_; m != nullptr;) {
            BlockMeta* nxt = m->next_gen;
            if (m->capacity > 0U && m->live_slots > 0U) {
                m->next_gen  = mature_head_;
                mature_head_ = m;
                ++mature_count_;
                if (m->is_noscan == 0U) {
                    dct8::detail::simd_clear_block_cards(dct8::detail::block_cards_ptr(m));
                    m->wp_state = dct8::detail::kWpMatureClean;
                } else {
                    m->wp_state = dct8::detail::kWpMatureNoScan;
                }
                if (m->finalize_fn != nullptr && m->needs_finalize.load(std::memory_order_acquire) != 0U) {
                    has_mature_finalizers_ = true;
                }
            } else {
                const std::uint16_t pw = m->word_stride;
                m->capacity            = 0U;
                m->wp_state            = dct8::detail::kWpNursery;
                push_empty_block(pw, m);
            }
            m = nxt;
        }
        nursery_head_ = nullptr;
        clear_all_recyclable();

        for (BlockMeta* m = mature_head_; m != nullptr; m = m->next_gen) {
            if (m->is_noscan == 0U) {
                dct8::detail::simd_clear_block_cards(dct8::detail::block_cards_ptr(m));
                m->wp_state = dct8::detail::kWpMatureClean;
            }
        }
        for (BlockMeta* sp = spans_head_; sp != nullptr; sp = sp->next_block) {
            if (sp->is_noscan == 0U) {
                dct8::detail::set_span_cards(sp, 0U);
                sp->wp_state = dct8::detail::kWpMatureClean;
            } else {
                sp->wp_state = dct8::detail::kWpMatureNoScan;
            }
        }
    }

    void run_collection_core(const std::uintptr_t* jb_lo,
                             const std::uintptr_t* jb_hi,
                             const std::uintptr_t* sp_lo,
                             const std::uintptr_t* sp_hi,
                             bool                  force_major) noexcept {
        const std::uint64_t t0 = dct8::detail::now_ns();

        if (epoch_ >= 254U) {
            epoch_ = 1U;
            for (BlockMeta* m = all_blocks_; m != nullptr; m = m->next_block) {
                dct8::detail::finish_lazy_sweep(m);
                m->touched_epoch = 0U;
            }
            for (BlockMeta* sp = spans_head_; sp != nullptr; sp = sp->next_block) {
                sp->touched_epoch = 0U;
            }
        } else {
            ++epoch_;
        }
        bytes_since_gc_ = 0U;
        clear_all_recyclable();

        bool has_mat_span = false;
        if (mature_count_ == 0U) {
            for (const BlockMeta* sp = spans_head_; sp != nullptr; sp = sp->next_block) {
                if (sp->wp_state != dct8::detail::kWpNursery) {
                    has_mat_span = true;
                    break;
                }
            }
        }
        const bool gen_mode   = (cfg_.barrier_mode == DCT8_BARRIER_CARD_TABLE);
        const bool want_major = !gen_mode || force_major || has_mature_finalizers_
                                || (mature_count_ > std::max<std::size_t>(256U, major_mature_threshold_));
        const bool is_minor   = !want_major && (mature_count_ > 0U || has_mat_span);

        // 1. Pure Non-Atomic Highway SIMD Mark (zero seq_cst RMWs when no kLargeSpan is active!)
        dct8::detail::SmallInternalVec<BlockMeta*, 64> mark_q;
        const std::uint64_t                            start_lg =
            dct8::detail::g_large_span_state.load(std::memory_order_acquire);
        MarkContext root_ctx{};
        root_ctx.heap_id           = heap_id_;
        root_ctx.min_addr          = (max_addr_ > min_addr_) ? min_addr_ : 0U;
        root_ctx.addr_span         = (max_addr_ > min_addr_) ? (max_addr_ - min_addr_) : 0U;
        root_ctx.chunk_bitmap      = dct8::detail::global_chunk_bitmap();
        root_ctx.start_large_state = start_lg;
        root_ctx.live_epoch        = epoch_;
        root_ctx.minor_gc          = is_minor;
        root_ctx.local_q           = &mark_q;

        {
            dct8::detail::LargeSpanReaderGuard reader_guard(/*enter_now=*/(start_lg & 0xFFFFFFFFULL) != 0ULL);

            if (inline_roots_used_ > 0U) {
                dct8::detail::simd_scan_root_range(root_ctx, inline_roots_, inline_roots_ + inline_roots_used_);
            }
            const std::size_t n_slabs = root_slabs_.size();
            for (std::size_t i = 0; i < n_slabs; ++i) {
                const std::size_t len = (i + 1U == n_slabs) ? root_slab_pos_ : 4096U;
                if (len > 0U) dct8::detail::simd_scan_root_range(root_ctx, root_slabs_[i], root_slabs_[i] + len);
            }
            if (!root_walkers_.empty()) {
                RootWalkerBatch rw_batch{&root_ctx, {}, 0U};
                for (const auto& rw : root_walkers_) {
                    rw.fn(rw.ctx, &root_walker_mark_trampoline, &rw_batch);
                }
                rw_batch.flush();
            }
            if (jb_lo != nullptr && jb_hi != nullptr) {
                dct8::detail::simd_scan_raw_range(root_ctx, jb_lo, jb_hi);
            }
            if (sp_lo != nullptr && sp_hi != nullptr && sp_lo < sp_hi) {
                dct8::detail::simd_scan_raw_range(root_ctx, sp_lo, sp_hi);
            }

            if (is_minor) {
                for (BlockMeta* m = mature_head_; m != nullptr; m = m->next_gen) {
                    if (m->is_noscan == 0U
                        && dct8::detail::simd_has_dirty_cards(dct8::detail::block_cards_ptr(m)) != 0U) {
                        const bool has_young = dct8::detail::simd_scan_dirty_mature_block(root_ctx, m);
                        if (!has_young) {
                            dct8::detail::simd_clear_block_cards(dct8::detail::block_cards_ptr(m));
                            m->wp_state = dct8::detail::kWpMatureClean;
                        }
                    }
                }
                for (BlockMeta* sp = spans_head_; sp != nullptr; sp = sp->next_block) {
                    if (sp->is_noscan != 0U || sp->wp_state == dct8::detail::kWpNursery) continue;
                    const bool is_large =
                        (sp->block_kind.load(std::memory_order_relaxed) == dct8::detail::kBlockLargeSpan);
                    bool dirty = false;
                    if (is_large) {
                        auto* cl = dct8::detail::chunk_layout_from_addr(sp->block_addr);
                        dirty    = (cl->cards[dct8::detail::LARGE_HEAD_CARD_IDX] != 0U);
                    } else {
                        for (std::size_t k = 0; k < sp->span_blocks; ++k) {
                            if (dct8::detail::simd_has_dirty_cards(dct8::detail::block_cards_ptr(sp + k)) != 0U) {
                                dirty = true;
                                break;
                            }
                        }
                    }
                    if (!dirty) continue;
                    bool        saw_young = false;
                    MarkContext span_ctx  = root_ctx;
                    span_ctx.saw_young    = &saw_young;
                    dct8::detail::simd_scan_object_payload(span_ctx, sp->block_addr, sp->span_bytes, sp->scan_kind,
                                                           sp->slot_ptr_mask, sp->scan_aux, sp->trace_fn);
                    if (!saw_young) {
                        dct8::detail::set_span_cards(sp, 0U);
                        sp->wp_state = dct8::detail::kWpMatureClean;
                    }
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
        } // ~LargeSpanReaderGuard exits BEFORE sweep may call pool_free_large_span!

        // 2. Lazy Sweep + Deterministic Finalization
        BlockMeta*  new_nursery_head   = nullptr;
        BlockMeta*  new_mature_head    = is_minor ? mature_head_ : nullptr;
        std::size_t new_mature_count   = is_minor ? mature_count_ : 0U;
        std::size_t live_payload_bytes = 0U;
        std::size_t scanned_nursery    = 0U;
        std::size_t freed_nursery      = 0U;
        bool        any_mature_fin     = false;

        if (is_minor) {
            for (BlockMeta* m = mature_head_; m != nullptr; m = m->next_gen) {
                live_payload_bytes += static_cast<std::size_t>(m->live_slots) * m->byte_stride;
                if (m->finalize_fn != nullptr && m->needs_finalize.load(std::memory_order_acquire) != 0U) {
                    any_mature_fin = true;
                }
            }
        }

        auto sweep_stride_list = [&](BlockMeta* head) noexcept {
            for (BlockMeta* m = head; m != nullptr;) {
                BlockMeta*         nxt    = m->next_gen;
                const std::uint8_t old_wp = m->wp_state;
                if (old_wp == dct8::detail::kWpNursery) ++scanned_nursery;
                const bool is_finalizable =
                    (m->finalize_fn != nullptr) && (m->needs_finalize.load(std::memory_order_acquire) != 0U);

                if (m->touched_epoch != epoch_) {
                    // 100% dead block: finalize if armed, then O(1) recycle!
                    if (old_wp == dct8::detail::kWpNursery) ++freed_nursery;
                    if (DCT8_UNLIKELY(is_finalizable)) {
                        dct8::detail::run_all_allocated_finalizers(m);
                    }
                    if (m->finalize_fn != nullptr) {
                        --active_finalizable_blocks_;
                        m->finalize_fn = nullptr;
                    }
                    const std::uint16_t pw = m->word_stride;
                    if (m->needs_lazy_sweep != 0U) {
                        m->fast_full_tag    = 0ULL;
                        m->needs_lazy_sweep = 0U;
                    }
                    m->wp_state    = dct8::detail::kWpNursery;
                    m->live_slots  = 0U;
                    m->survive_age = 0U;
                    m->capacity    = 0U;
                    m->is_recycled = 0U;
                    push_empty_block(pw, m);
                    m = nxt;
                    continue;
                }

                // Partially/fully live block:
                std::uint16_t live = m->live_slots;
                if (DCT8_UNLIKELY(is_finalizable)) {
                    // Synchronous sweep & dead-slot RAII finalizers before collect() returns!
                    live = dct8::detail::simd_sweep_block(m, /*run_finalizers=*/true);
                } else {
                    // Lazy Sweep: 0 ns sweep pause; bitmaps swapped on next refill or GC visit!
                    m->needs_lazy_sweep = 1U;
                    m->is_recycled      = 1U;
                    m->fast_full_tag    = 0ULL;
                    m->search_word      = 0U;
                }

                if (m->survive_age < 250U) ++m->survive_age;

                // Monotonic generational invariant: once a block is mature, it NEVER demotes back to
                // nursery while alive (preventing unremembered mature->demoted-nursery edges on Minor GC!).
                const bool should_be_mature =
                    gen_mode
                    && (old_wp != dct8::detail::kWpNursery
                        || (m->survive_age >= 3U && live > ((m->capacity * 3U) / 5U)));

                if (should_be_mature) {
                    if (is_finalizable) any_mature_fin = true;
                    if (old_wp == dct8::detail::kWpNursery) {
                        if (m->is_noscan == 0U) {
                            // Freshly promoted from nursery: dirty all 64 cards so next Minor GC scans pre-promotion edges!
                            std::memset(dct8::detail::block_cards_ptr(m), 1, dct8::detail::kCardsPerBlock);
                            m->wp_state = dct8::detail::kWpMatureClean;
                        } else {
                            m->wp_state = dct8::detail::kWpMatureNoScan;
                        }
                    }
                    m->next_gen     = new_mature_head;
                    new_mature_head = m;
                    ++new_mature_count;
                } else {
                    m->next_gen      = new_nursery_head;
                    new_nursery_head = m;
                    if (live <= (m->capacity / 2U)) {
                        push_recyclable(m);
                    }
                }
                live_payload_bytes += static_cast<std::size_t>(live) * m->byte_stride;
                m = nxt;
            }
        };

        sweep_stride_list(nursery_head_);
        if (!is_minor) {
            sweep_stride_list(mature_head_);
        }
        nursery_head_ = new_nursery_head;
        mature_head_  = new_mature_head;
        mature_count_ = new_mature_count;

        // 3. Unified sweep of recip24 == 0 spans (Tier-3 & >4 MiB kLargeSpan)
        const bool clear_cards    = should_clear_cards();
        BlockMeta* new_spans_head = nullptr;
        bool       any_large      = false;
        for (BlockMeta* sp = spans_head_; sp != nullptr;) {
            BlockMeta* nxt      = sp->next_block;
            const bool is_large = (sp->block_kind.load(std::memory_order_relaxed) == dct8::detail::kBlockLargeSpan);
            const bool alive =
                (is_minor && sp->wp_state != dct8::detail::kWpNursery) || (sp->touched_epoch == epoch_);
            if (alive) {
                if (!is_minor && gen_mode) {
                    if (sp->is_noscan == 0U) {
                        if (nursery_head_ == nullptr) {
                            dct8::detail::set_span_cards(sp, 0U);
                        } else if (sp->wp_state == dct8::detail::kWpNursery) {
                            dct8::detail::set_span_cards(sp, 1U);
                        }
                        sp->wp_state = dct8::detail::kWpMatureClean;
                    } else {
                        sp->wp_state = dct8::detail::kWpMatureNoScan;
                    }
                }
                if (sp->finalize_fn != nullptr && sp->needs_finalize.load(std::memory_order_acquire) != 0U
                    && sp->wp_state != dct8::detail::kWpNursery) {
                    any_mature_fin = true;
                }
                sp->next_block = new_spans_head;
                new_spans_head = sp;
                if (is_large) any_large = true;
                live_payload_bytes += sp->span_bytes;
            } else {
                if (sp->finalize_fn != nullptr) {
                    if (sp->needs_finalize.load(std::memory_order_acquire) != 0U) {
                        sp->finalize_fn(reinterpret_cast<void*>(sp->block_addr));
                    }
                    --active_finalizable_blocks_;
                }
                --active_span_count_;
                if (is_large) {
                    dct8::detail::pool_free_large_span(sp);
                } else {
                    dct8::detail::pool_free_blocks(sp, sp->span_blocks, clear_cards);
                }
            }
            sp = nxt;
        }
        spans_head_            = new_spans_head;
        has_large_spans_       = any_large;
        has_mature_finalizers_ = any_mature_fin;

        if (force_major && gen_mode) {
            promote_and_seal_nursery();
        }
        if (!is_minor) {
            major_mature_threshold_ = std::max<std::size_t>(512U, mature_count_ * 2U);
        }

        // Return excess empty blocks to GlobalChunkPool so empty 4 MiB chunks discard physical RSS!
        const std::size_t keep_empty_limit =
            std::max<std::size_t>(64U, effective_collect_bytes_ >> dct8::detail::kBlockShift);
        if (empty_count_ > keep_empty_limit) {
            const std::size_t                     excess = empty_count_ - keep_empty_limit;
            dct8::detail::InternalVec<BlockMeta*> to_return;
            to_return.reserve(excess);
            for (std::size_t k = 0; k < excess; ++k) {
                BlockMeta* eb = pop_empty_any();
                if (!eb) break;
                eb->in_heap_list = 0U;
                to_return.push_back(eb);
            }
            BlockMeta** pp = &all_blocks_;
            while (*pp != nullptr) {
                if ((*pp)->in_heap_list == 0U) {
                    *pp = (*pp)->next_block;
                } else {
                    pp = &(*pp)->next_block;
                }
            }
            if (!to_return.empty()) {
                dct8::detail::pool_free_block_list(to_return.data(), to_return.size(), clear_cards);
            }
        }

        // Adaptive nursery/collect threshold sizing (caps explicit collect_bytes strictly at 2x to prevent GC thrash)
        const auto&         sizing = dct8::detail::detected_cache_sizing();
        const std::size_t   min_t  = resolved_collect_bytes_;
        const std::size_t   max_t  = allow_adaptive_expand_
                                         ? std::max(resolved_collect_bytes_ * 4U, sizing.default_collect_bytes * 3U)
                                         : (resolved_collect_bytes_ * 2U);
        std::size_t         next_t = std::clamp(live_payload_bytes * 4U, min_t, max_t);
        const std::uint64_t end_ns      = dct8::detail::now_ns();
        const std::uint64_t pause       = end_ns - t0;
        const bool          low_reclaim = is_minor && (scanned_nursery >= 4U)
                                          && (freed_nursery * 4U < scanned_nursery);
        const bool          high_pause  = (last_gc_end_ns_ > 0 && t0 > last_gc_end_ns_)
                                          && (pause * 5ULL > (t0 - last_gc_end_ns_));
        if (low_reclaim || high_pause) {
            const std::size_t grown = allow_adaptive_expand_
                                          ? (effective_collect_bytes_ + (effective_collect_bytes_ >> 1))
                                          : max_t;
            next_t = std::min(max_t, std::max(next_t, grown));
        } else if (allow_adaptive_expand_ && last_gc_end_ns_ > 0 && t0 > last_gc_end_ns_
                   && effective_collect_bytes_ > next_t) {
            next_t = effective_collect_bytes_;
        }
        last_gc_end_ns_          = end_ns;
        effective_collect_bytes_ = next_t;

        ++stats_.collections;
        if (is_minor) ++stats_.minor_collections;
        else ++stats_.major_collections;
        stats_.traced_live_bytes = live_payload_bytes;
        stats_.last_pause_ns     = pause;
        if (pause > stats_.max_pause_ns) stats_.max_pause_ns = pause;
    }

    DCT8_NOINLINE void collect_attached(ThreadSlot& tls, bool force_major) noexcept {
        if (tls.in_gc_internal) return;
        tls.in_gc_internal = true;
        tls.trim_all_bins(/*orphan_manual=*/false);

        jmp_buf reg_snapshot;
        (void)_setjmp(reg_snapshot);
        std::uintptr_t sp_marker = 0;
        asm volatile("" : "+m"(sp_marker));

        const std::uintptr_t st     = dct8::detail::ensure_stack_top(tls);
        const std::uintptr_t lo_val = reinterpret_cast<std::uintptr_t>(&sp_marker);
        const std::uintptr_t hi_val = reinterpret_cast<std::uintptr_t>(sp_hi_);
        const std::uintptr_t* eff_hi = sp_hi_;
        if (st > lo_val + 64U && (hi_val == 0U || hi_val > st - 64U)) {
            eff_hi = reinterpret_cast<const std::uintptr_t*>(st - 64U);
        }

        const auto* jb_lo = reinterpret_cast<const std::uintptr_t*>(&reg_snapshot);
        const auto* jb_hi = jb_lo + (sizeof(jmp_buf) / sizeof(std::uintptr_t));
        run_collection_core(jb_lo, jb_hi, &sp_marker, eff_hi, force_major);

        tls.in_gc_internal = false;
    }

    void collect() noexcept {
        ThreadSlot* tls = dct8::detail::current_thread_slot_try();
        if (tls && tls->in_gc_internal) return;
        if (tls && tls->hot.active_heap == this) {
            collect_attached(*tls, /*force_major=*/true);
            return;
        }
        // Unattached explicit collect(): acquire single-owner gate cleanly (aborts if owned by another thread!)
        ThreadSlot* self     = tls ? tls : dct8::detail::current_thread_slot_get();
        ThreadSlot* expected = nullptr;
        if (!owner_tls_.compare_exchange_strong(expected, self, std::memory_order_acq_rel, std::memory_order_acquire)) {
            if (expected != self) std::abort();
            // Same thread owns this heap in an outer nested scope (bins already trimmed when inner scope entered)
            run_collection_core(nullptr, nullptr, nullptr, nullptr, /*force_major=*/true);
            return;
        }
        run_collection_core(nullptr, nullptr, nullptr, nullptr, /*force_major=*/true);
        owner_tls_.store(nullptr, std::memory_order_release);
    }

    void read_stats(dct8_heap_stats* out) const noexcept {
        if (!out) return;
        dct8_heap_stats st  = stats_;
        std::int64_t    man = manual_ledger_ ? manual_ledger_->live_bytes.load(std::memory_order_relaxed) : 0;

        if (manual_ledger_ != nullptr) {
            ThreadSlot* t = owner_tls_.load(std::memory_order_acquire);
            if (t != nullptr && t->hot.active_heap == this) {
                auto add_bins = [&](const dct8_bump_bin* bins, const dct8::detail::BinMeta* metas, std::size_t n) {
                    for (std::size_t i = 0; i < n; ++i) {
                        BlockMeta* m = __atomic_load_n(&metas[i].meta, __ATOMIC_ACQUIRE);
                        if (m && m->owner_heap_id.load(std::memory_order_relaxed) == heap_id_
                            && m->reclaim_mode == DCT8_RECLAIM_MANUAL) {
                            const std::uintptr_t cur  = __atomic_load_n(&bins[i].cursor, __ATOMIC_RELAXED);
                            const std::uintptr_t base = m->block_addr;
                            if (cur >= base && cur <= base + dct8::detail::kBlockSize) {
                                man += static_cast<std::int64_t>(cur - base);
                            }
                        }
                    }
                };
                add_bins(t->hot.bins, t->hot_meta, DCT8_HOT_BIN_COUNT);
                add_bins(t->medium_bins, t->medium_meta, dct8::detail::kMediumClassCount);
            }
        }
        st.manual_live_bytes = (man > 0) ? static_cast<std::uint64_t>(man) : 0ULL;
        *out                 = st;
    }

    void rollback_failed_ctor(void* ptr) noexcept {
        if (!ptr) return;
        const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(ptr);
        auto*                ch   = dct8::detail::radix_lookup_inline(addr);
        if (!ch || ch->magic != dct8::detail::kChunkMagic) return;
        if (ch->kind == dct8::detail::kChunkLargeSpan) {
            auto*      head_cl = dct8::detail::chunk_layout_from_addr(reinterpret_cast<std::uintptr_t>(ch));
            BlockMeta* m       = &head_cl->metas[dct8::detail::kHeaderBlocks];
            m->needs_finalize.store(0U, std::memory_order_relaxed);
            m->is_noscan = 1U;
            return;
        }
        if (ch->kind != dct8::detail::kChunkNormal) return;
        BlockMeta* m = dct8::detail::block_meta_from_addr(addr);
        if (!m) return;
        const std::uint8_t bk = m->block_kind.load(std::memory_order_relaxed);
        if (bk == dct8::detail::kBlockStride) {
            if (DCT8_UNLIKELY(m->alloc_bits_deferred != 0U)) {
                dct8::detail::set_slot_range_bits(m->alloc_bits, 0U, m->capacity);
                m->alloc_bits_deferred = 0U;
                m->used_alloc_words    = static_cast<std::uint8_t>(m->bitmap_words);
            }
            const std::uint32_t word_off = static_cast<std::uint32_t>((addr & dct8::detail::kBlockMask) >> 3);
            const std::uint32_t slot =
                static_cast<std::uint32_t>((static_cast<std::uint64_t>(word_off) * m->recip24) >> 24);
            if (slot < m->capacity) {
                m->alloc_bits[slot >> 6] &= ~(1ULL << (slot & 63U));
                m->fast_full_tag = 0ULL;
            }
        } else if (bk == dct8::detail::kBlockSpanHead) {
            m->needs_finalize.store(0U, std::memory_order_relaxed);
            m->is_noscan = 1U;
        }
    }

    // ------------------------------------------------------------------------
    // Zero-Copy Parcel Seal & O(1) Adopt
    // ------------------------------------------------------------------------
#ifndef NDEBUG
    void debug_verify_no_parcel_escape(void* root) const noexcept {
        dct8::detail::LargeSpanReaderGuard guard(/*enter_now=*/true);
        auto check_ptr = [&](std::uintptr_t cand) noexcept {
            if (cand == 0U) return;
            auto* ch = dct8::detail::radix_lookup_inline(cand);
            if (!ch || ch->magic != dct8::detail::kChunkMagic) return;
            const BlockMeta* target = nullptr;
            if (ch->kind == dct8::detail::kChunkLargeSpan) {
                auto* head_cl = dct8::detail::chunk_layout_from_addr(reinterpret_cast<std::uintptr_t>(ch));
                target        = &head_cl->metas[dct8::detail::kHeaderBlocks];
                if ((cand - target->block_addr) >= target->span_bytes) return;
            } else if (ch->kind == dct8::detail::kChunkNormal) {
                const std::size_t bi = dct8::detail::block_idx_from_addr(cand);
                if (bi < dct8::detail::kHeaderBlocks) return;
                auto* cl = dct8::detail::chunk_layout_from_addr(cand);
                target   = &cl->metas[bi];
                if (target->block_kind.load(std::memory_order_acquire) == dct8::detail::kBlockSpanFollower
                    && target->span_blocks > 0 && bi >= dct8::detail::kHeaderBlocks + target->span_blocks) {
                    target = &cl->metas[bi - target->span_blocks];
                }
            }
            if (!target || target->reclaim_mode == DCT8_RECLAIM_MANUAL) return;
            const std::uint32_t owner = target->owner_heap_id.load(std::memory_order_acquire);
            assert((owner == 0U || owner == heap_id_)
                   && "dct8::parcel escape violation: parcel object references another managed heap!");
        };
        if (root != nullptr) {
            const std::uintptr_t raddr = reinterpret_cast<std::uintptr_t>(root);
            auto*                ch    = dct8::detail::radix_lookup_inline(raddr);
            assert(ch != nullptr && "dct8::parcel root must be allocated inside the parcel builder scope!");
            check_ptr(raddr);
        }
        for (BlockMeta* m = all_blocks_; m != nullptr; m = m->next_block) {
            if (m->capacity == 0U || m->is_noscan != 0U || m->scan_kind != DCT8_SCAN_BITMAP64) continue;
            dct8::detail::finish_lazy_sweep(m);
            for (std::size_t sw = 0; sw < m->bitmap_words; ++sw) {
                std::uint64_t am = m->alloc_bits[sw];
                while (am != 0ULL) {
                    const std::size_t    b     = static_cast<std::size_t>(std::countr_zero(am));
                    am &= (am - 1ULL);
                    const std::uintptr_t base  = m->block_addr + ((sw << 6) + b) * m->byte_stride;
                    const auto*          words = reinterpret_cast<const std::uint64_t*>(base);
                    std::uint64_t        pm    = m->slot_ptr_mask;
                    while (pm != 0ULL) {
                        const std::size_t f = static_cast<std::size_t>(std::countr_zero(pm));
                        pm &= (pm - 1ULL);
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
            if (DCT8_UNLIKELY(has_live && m->needs_lazy_sweep != 0U)) {
                dct8::detail::finish_lazy_sweep(m);
                has_live = (m->live_slots > 0U);
            }
            if (DCT8_UNLIKELY(!has_live)) {
                dct8::detail::pool_free_blocks(m, 1U, /*clear_cards=*/false);
            } else {
                m->owner_heap_id.store(dct8::detail::PARCEL_OWNER_ID, std::memory_order_release);
                m->type_id      = 0U;
                m->in_heap_list = 0U;
                if (DCT8_UNLIKELY(m->mark_clean == 0U)) {
                    m->wp_state      = dct8::detail::kWpNursery;
                    m->touched_epoch = 0U;
                    m->in_mark_queue = 0U;
                    m->survive_age   = 0U;
                    m->fast_full_tag = 0ULL;
                }
                m->next_gen     = nullptr;
                m->next_recycle = nullptr;
                m->next_block   = parcel_head;
                parcel_head     = m;
            }
            m = nxt;
        }

        for (BlockMeta* sp = spans_head_; sp != nullptr;) {
            BlockMeta* nxt = sp->next_block;
            sp->owner_heap_id.store(dct8::detail::PARCEL_OWNER_ID, std::memory_order_release);
            sp->type_id       = 0U;
            sp->wp_state      = dct8::detail::kWpNursery;
            sp->touched_epoch = 0U;
            sp->in_mark_queue = 0U;
            sp->next_gen      = nullptr;
            sp->next_recycle  = nullptr;
            const std::uint8_t bk = sp->block_kind.load(std::memory_order_relaxed);
            if (bk == dct8::detail::kBlockSpanHead) {
                for (std::size_t k = 1; k < sp->span_blocks; ++k) {
                    sp[k].owner_heap_id.store(dct8::detail::PARCEL_OWNER_ID, std::memory_order_release);
                }
            } else if (bk == dct8::detail::kBlockLargeSpan) {
                dct8::detail::chunk_layout_from_addr(sp->block_addr)->header.owner_heap_id =
                    dct8::detail::PARCEL_OWNER_ID;
            }
            sp->next_block = parcel_head;
            parcel_head    = sp;
            sp             = nxt;
        }

        // Reset builder heap state cleanly for zero-malloc reuse (skip cold clears when already empty!)
        all_blocks_   = nullptr;
        spans_head_   = nullptr;
        nursery_head_ = nullptr;
        mature_head_  = nullptr;
        mature_count_ = 0U;
        if (DCT8_UNLIKELY(empty_count_ != 0U || free_any_ != nullptr || free_dirty_mask_ != 0ULL)) {
            clear_all_empty_lists();
        }
        if (DCT8_UNLIKELY((rec_dirty_untyped_ | rec_dirty_scan_ | rec_dirty_noscan_) != 0ULL || rec_fin_ != nullptr
                          || !rec_by_type_.empty() || !rec_by_internal_type_.empty())) {
            clear_all_recyclable();
        }
        if (DCT8_UNLIKELY(!types_.empty())) {
            types_.clear();
            rec_by_type_.clear();
            next_hot_bin_ = 0U;
        }
        if (DCT8_UNLIKELY(!internal_types_.empty())) {
            internal_types_.clear();
            rec_by_internal_type_.clear();
            cpp_type_cache_.clear();
        }
        min_addr_                  = ~std::uintptr_t{0};
        max_addr_                  = 0U;
        bytes_since_gc_            = 0U;
        active_span_count_         = 0U;
        active_finalizable_blocks_ = 0U;
        has_large_spans_           = false;
        has_mature_finalizers_     = false;
        has_persistent_roots_      = false;
        if (DCT8_UNLIKELY(stats_.collections != 0U || stats_.traced_live_bytes != 0U)) {
            stats_ = {};
        }

        return dct8_parcel{root, parcel_head};
    }

    void* adopt_parcel(dct8_parcel* parcel) noexcept {
        if (!parcel) return nullptr;
        void*      root = std::exchange(parcel->root, nullptr);
        BlockMeta* head = static_cast<BlockMeta*>(std::exchange(parcel->blocks, nullptr));
        if (!head) return root;

        // Verify single-owner contract: dst_heap must be unattached or owned by current thread!
        ThreadSlot* cur_owner = owner_tls_.load(std::memory_order_acquire);
        ThreadSlot* self_tls  = dct8::detail::current_thread_slot_try();
        if (cur_owner != nullptr && cur_owner != self_tls) std::abort();

        for (BlockMeta* m = head; m != nullptr;) {
            BlockMeta*         nxt = m->next_block;
            const std::uint8_t bk  = m->block_kind.load(std::memory_order_relaxed);
            m->touched_epoch       = 0U;
            m->wp_state            = dct8::detail::kWpNursery;
            m->survive_age         = 0U;
            m->in_mark_queue       = 0U;
            m->needs_lazy_sweep    = 0U;
            m->fast_full_tag       = 0ULL;
            m->next_gen            = nullptr;
            m->next_recycle        = nullptr;
            if (m->finalize_fn != nullptr) ++active_finalizable_blocks_;

            if (m->recip24 == 0U) {
                if (bk == dct8::detail::kBlockSpanHead) {
                    for (std::size_t k = 1; k < m->span_blocks; ++k) {
                        m[k].owner_heap_id.store(heap_id_, std::memory_order_release);
                    }
                    m->owner_heap_id.store(heap_id_, std::memory_order_release);
                    update_bounds(m->block_addr, m->block_addr + m->span_blocks * dct8::detail::kBlockSize);
                    bytes_since_gc_ += m->span_blocks * dct8::detail::kBlockSize;
                } else {
                    auto* cl               = dct8::detail::chunk_layout_from_addr(m->block_addr);
                    cl->header.owner_heap_id = heap_id_;
                    m->owner_heap_id.store(heap_id_, std::memory_order_release);
                    const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(cl);
                    update_bounds(base, base + cl->header.mmap_bytes);
                    has_large_spans_ = true;
                    bytes_since_gc_ += cl->header.mmap_bytes;
                }
                ++active_span_count_;
                m->next_block = spans_head_;
                spans_head_   = m;
            } else {
                m->owner_heap_id.store(heap_id_, std::memory_order_release);
                m->in_heap_list = 1U;
                update_bounds(m->block_addr, m->block_addr + dct8::detail::kBlockSize);
                bytes_since_gc_ += dct8::detail::kBlockSize;
                m->next_block = all_blocks_;
                all_blocks_   = m;
                m->next_gen   = nursery_head_;
                nursery_head_ = m;
            }
            m = nxt;
        }
        return root;
    }
};

// ============================================================================
// Per-Thread TLS Lifecycle (Apple ARM64 Fast TSD & Portable constinit ELF TLS)
// ============================================================================
namespace dct8::detail {

namespace {

struct ParcelHeapPool {
    static constexpr std::size_t CAP = 8;
    struct alignas(64) Slot {
        std::atomic<dct8_heap*> ptr{nullptr};
    };
    Slot slots[CAP]{};

    ~ParcelHeapPool() {
        for (std::size_t i = 0; i < CAP; ++i) {
            if (dct8_heap* h = slots[i].ptr.exchange(nullptr, std::memory_order_acq_rel)) {
                h->~dct8_heap();
                std::free(h);
            }
        }
    }

    dct8_heap* pop() noexcept {
        for (std::size_t i = 0; i < CAP; ++i) {
            if (slots[i].ptr.load(std::memory_order_relaxed) != nullptr) {
                if (dct8_heap* h = slots[i].ptr.exchange(nullptr, std::memory_order_acq_rel)) {
                    return h;
                }
            }
        }
        return nullptr;
    }

    bool push(dct8_heap* h) noexcept {
        for (std::size_t i = 0; i < CAP; ++i) {
            dct8_heap* exp = nullptr;
            if (slots[i].ptr.load(std::memory_order_relaxed) == nullptr
                && slots[i].ptr.compare_exchange_strong(exp, h, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                return true;
            }
        }
        return false;
    }
};

ParcelHeapPool& parcel_heap_pool() noexcept {
    static ParcelHeapPool pool;
    return pool;
}

void on_thread_exit(ThreadSlot* tls) noexcept {
    if (!tls) return;
    tls->trim_all_bins(/*orphan_manual=*/true);
    if (dct8_heap* h = tls->hot.active_heap) {
        h->attach_depth_ = 1U;
        h->detach_owner(tls);
    }
    if (dct8_heap* ph = std::exchange(tls->parcel_heap_cache, nullptr)) {
        if (!parcel_heap_pool().push(ph)) {
            ph->~dct8_heap();
            std::free(ph);
        }
    }
    tls->drain_block_mag();
}

void init_thread_slot(ThreadSlot* tls) noexcept {
    tls->hot.chunk_bitmap          = global_chunk_bitmap();
    tls->hot.active_heap           = nullptr;
    tls->hot.has_multi_chunk_spans = global_has_multi_chunk_spans_ptr();
    tls->stack_top                 = 0;
    tls->parcel_heap_cache         = nullptr;
    tls->block_mag_cnt             = 0;
    tls->attach_frame_cnt          = 0;
}

} // namespace

#if DCT8_FAST_APPLE_ARM64_TSD
std::atomic<pthread_key_t> g_tsd_key_fast{0};
namespace {
constexpr std::size_t      TLS_POOL_SIZE = 32;
std::atomic<ThreadSlot*>   g_tls_pool[TLS_POOL_SIZE]{};
std::atomic<std::uint32_t> g_tls_pool_count{0};

ThreadSlot* pop_recycled_thread_slot() noexcept {
    if (g_tls_pool_count.load(std::memory_order_acquire) == 0U) return nullptr;
    for (std::size_t i = 0; i < TLS_POOL_SIZE; ++i) {
        if (g_tls_pool[i].load(std::memory_order_relaxed) != nullptr) {
            if (ThreadSlot* s = g_tls_pool[i].exchange(nullptr, std::memory_order_acq_rel)) {
                g_tls_pool_count.fetch_sub(1U, std::memory_order_relaxed);
                return s;
            }
        }
    }
    return nullptr;
}

bool push_recycled_thread_slot(ThreadSlot* s) noexcept {
    for (std::size_t i = 0; i < TLS_POOL_SIZE; ++i) {
        ThreadSlot* exp = nullptr;
        if (g_tls_pool[i].load(std::memory_order_relaxed) == nullptr
            && g_tls_pool[i].compare_exchange_strong(exp, s, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            g_tls_pool_count.fetch_add(1U, std::memory_order_release);
            return true;
        }
    }
    return false;
}

pthread_key_t ensure_tsd_key() noexcept {
    struct KeyHolder {
        pthread_key_t key = 0;
        KeyHolder() noexcept {
            if (::pthread_key_create(
                    &key, +[](void* p) {
                        if (p) {
                            auto* s = static_cast<ThreadSlot*>(p);
                            on_thread_exit(s);
                            s->hot.active_heap  = nullptr;
                            s->hot.host_tls_ctx = nullptr;
                            s->stack_top        = 0;
                            s->in_gc_internal   = false;
                            if (!push_recycled_thread_slot(s)) {
                                s->~ThreadSlot();
                                std::free(s);
                            }
                        }
                    })
                != 0) {
                std::abort();
            }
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
    if (auto* existing = static_cast<ThreadSlot*>(reinterpret_cast<void**>(tsd_base)[k])) {
        return existing;
    }
    ThreadSlot* st = pop_recycled_thread_slot();
    if (DCT8_UNLIKELY(!st)) {
        void* mem = nullptr;
        if (::posix_memalign(&mem, alignof(ThreadSlot), sizeof(ThreadSlot)) != 0) std::abort();
        st = ::new (mem) ThreadSlot{};
    }
    init_thread_slot(st);
    ::pthread_setspecific(k, st);
    return st;
}
#else
DCT8_HIDDEN constinit thread_local ThreadSlot g_portable_tls{};
namespace {

struct PortableTlsCleanup {
    bool armed = false;
    ~PortableTlsCleanup() {
        if (armed) on_thread_exit(&g_portable_tls);
    }
};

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

// ----------------------------------------------------------------------------
// POSIX fork() Heap Hook (called from va_pool.cpp pthread_atfork)
// ----------------------------------------------------------------------------
void heap_atfork_child(dct8_heap* heap) noexcept {
    if (!heap) return;
    ThreadSlot* cur_tls = current_thread_slot_try();
    ThreadSlot* owner   = heap->owner_tls_.load(std::memory_order_relaxed);
    if (owner != nullptr && owner != cur_tls) {
        // Dead parent thread owned this heap: retire & orphan its open MANUAL blocks so child frees reclaim!
        owner->trim_all_bins(/*orphan_manual=*/true);
        owner->drain_block_mag();
        heap->owner_tls_.store(nullptr, std::memory_order_relaxed);
        heap->attach_depth_ = 0U;
        heap->sp_hi_        = nullptr;
    }
}

// ----------------------------------------------------------------------------
// Interposition & Layer-2 Compiled Slow Paths
// ----------------------------------------------------------------------------
DCT8_NOINLINE void* interpose_alloc_slow(std::size_t bytes, std::size_t align) noexcept {
    ThreadSlot* tls = current_thread_slot_try();
    if (DCT8_LIKELY(!tls || !tls->hot.active_heap || tls->in_gc_internal)) {
        if (align > alignof(std::max_align_t)) {
            void* p = nullptr;
            if (::posix_memalign(&p, align, std::max<std::size_t>(bytes, 8U)) != 0) return nullptr;
            return p;
        }
        return std::malloc(std::max<std::size_t>(bytes, 1U));
    }

    dct8_heap*        heap       = tls->hot.active_heap;
    const std::size_t eff_align  = std::max<std::size_t>(align < 8U ? 8U : align, 8U);
    const std::size_t aligned_sz = align_up(std::max<std::size_t>(bytes, kMinStrideBytes), eff_align);

    if (aligned_sz <= kMaxSmallSize && eff_align <= kMaxSmallSize) {
        const std::uint16_t  w   = static_cast<std::uint16_t>(aligned_sz >> 3);
        dct8_bump_bin&       bin = tls->cpp_bins.untyped[w];
        const std::uintptr_t p   = bin.cursor;
        if (p != 0 && p + aligned_sz <= bin.limit) {
            bin.cursor = p + aligned_sz;
            return reinterpret_cast<void*>(p);
        }
        const std::uintptr_t np = heap->refill_traced_bin(
            *tls, bin, tls->cpp_bins.untyped_meta[w], static_cast<std::uint16_t>(aligned_sz), 0, DCT8_RECLAIM_TRACED,
            DCT8_SCAN_CONSERVATIVE, ~0ULL, 0ULL, nullptr, nullptr);
        if (!np) return nullptr;
        tls->cpp_bins.dirty_untyped |= (1ULL << w);
        bin.cursor = np + aligned_sz;
        return reinterpret_cast<void*>(np);
    }

    return heap->alloc_from_type(*tls, 0, bytes, eff_align);
}

void* cpp_alloc_typed_slow(dct8_thread_hot* tls_hot,
                           std::size_t      stride,
                           std::uint64_t    ptr_mask,
                           bool             is_noscan) noexcept {
    auto* tls = reinterpret_cast<ThreadSlot*>(tls_hot);
    if (DCT8_UNLIKELY(!tls || !tls->hot.active_heap)) return nullptr;
    dct8_heap*          heap = tls->hot.active_heap;
    const std::uint16_t w    = static_cast<std::uint16_t>(stride >> 3);
    if (is_noscan) {
        dct8_bump_bin&       bin = tls->cpp_bins.noscan[w];
        const std::uintptr_t p   = heap->refill_traced_bin(
            *tls, bin, tls->cpp_bins.noscan_meta[w], static_cast<std::uint16_t>(stride), 0, DCT8_RECLAIM_TRACED,
            DCT8_SCAN_POINTER_FREE, 0ULL, 0ULL, nullptr, nullptr);
        if (!p) return nullptr;
        tls->cpp_bins.dirty_noscan |= (1ULL << w);
        bin.cursor = p + stride;
        return reinterpret_cast<void*>(p);
    }
    CppScanBin&          bin = tls->cpp_bins.scan[w];
    const std::uintptr_t p   = heap->refill_traced_bin_raw(
        *tls, bin.cursor, bin.limit, tls->cpp_bins.scan_meta[w], static_cast<std::uint16_t>(stride), 0,
        DCT8_RECLAIM_TRACED, DCT8_SCAN_BITMAP64, ptr_mask, 0ULL, nullptr, nullptr);
    if (!p) return nullptr;
    tls->cpp_bins.dirty_scan |= (1ULL << w);
    bin.ptr_mask = ptr_mask;
    bin.cursor   = p + stride;
    return reinterpret_cast<void*>(p);
}

void* cpp_alloc_fin_slow(dct8_thread_hot* tls_hot,
                         std::size_t      stride,
                         std::size_t      align,
                         std::uint8_t     scan_kind,
                         std::uint64_t    ptr_mask,
                         dct8_finalize_fn finalize_fn,
                         const void*      fin_tag) noexcept {
    (void)align;
    auto* tls = reinterpret_cast<ThreadSlot*>(tls_hot);
    if (DCT8_UNLIKELY(!tls || !tls->hot.active_heap)) return nullptr;
    dct8_heap*           heap = tls->hot.active_heap;
    CppFinBin&           bin  = tls->cpp_bins.fin;
    const std::uintptr_t p    = heap->refill_traced_bin_raw(
        *tls, bin.cursor, bin.limit, tls->cpp_bins.fin_meta, static_cast<std::uint16_t>(stride), 0,
        DCT8_RECLAIM_TRACED, scan_kind, ptr_mask, 0ULL, nullptr, finalize_fn);
    if (!p) return nullptr;
    bin.tag    = fin_tag;
    bin.cursor = p + stride;
    return reinterpret_cast<void*>(p);
}

void* cpp_alloc_general(dct8_thread_hot* tls_hot,
                        std::size_t      bytes,
                        std::size_t      align,
                        std::uint8_t     scan_kind,
                        std::uint64_t    ptr_mask,
                        dct8_finalize_fn finalize_fn,
                        dct8_trace_fn    trace_fn) noexcept {
    auto* tls = reinterpret_cast<ThreadSlot*>(tls_hot);
    if (DCT8_UNLIKELY(!tls || !tls->hot.active_heap)) return nullptr;
    if (DCT8_UNLIKELY(align > kBlockSize || (align != 0U && (align & (align - 1U)) != 0U))) return nullptr;
    dct8_heap*          heap      = tls->hot.active_heap;
    const std::uint16_t eff_align = static_cast<std::uint16_t>(std::max<std::size_t>(align < 8U ? 8U : align, 8U));
    const std::size_t   raw       = align_up(std::max<std::size_t>(bytes, kMinStrideBytes), eff_align);
    if (finalize_fn == nullptr && trace_fn == nullptr) {
        if (scan_kind == DCT8_SCAN_POINTER_FREE || (scan_kind == DCT8_SCAN_BITMAP64 && ptr_mask == 0ULL)) {
            return heap->alloc_from_type(*tls, VEC_NOSCAN_TYPE_ID, bytes, eff_align);
        }
        const std::size_t   words     = raw >> 3;
        const std::uint64_t full_mask = (words >= 64U) ? ~0ULL : ((1ULL << words) - 1ULL);
        if (scan_kind == DCT8_SCAN_CONSERVATIVE || (scan_kind == DCT8_SCAN_BITMAP64 && ptr_mask == full_mask)) {
            return heap->alloc_from_type(*tls, 0, bytes, eff_align);
        }
    }
    const dct8_type_id tid = heap->get_or_register_cpp_type(
        static_cast<std::uint32_t>(raw), eff_align, scan_kind, ptr_mask, finalize_fn, trace_fn);
    return heap->alloc_from_type(*tls, tid, bytes, eff_align);
}

void* cpp_alloc_vec_buf(dct8_thread_hot* tls_hot,
                        std::size_t      bytes,
                        std::size_t      align,
                        std::uint8_t     vec_kind,
                        dct8_trace_fn    trace_fn) noexcept {
    auto* tls = reinterpret_cast<ThreadSlot*>(tls_hot);
    if (DCT8_UNLIKELY(!tls || !tls->hot.active_heap)) return nullptr;
    dct8_heap*   heap = tls->hot.active_heap;
    dct8_type_id tid  = VEC_NOSCAN_TYPE_ID;
    if (vec_kind == 1U) {
        tid = VEC_PTR_RANGE_TYPE_ID;
    } else if (vec_kind == 2U) {
        tid = heap->get_or_register_cpp_type(0U, 16U, DCT8_SCAN_CALLBACK, 0ULL, nullptr, trace_fn);
    }
    return heap->alloc_from_type(*tls, tid, bytes, align);
}

void cpp_rollback_failed_ctor(dct8_heap_t* heap, void* ptr) noexcept {
    if (heap && ptr) heap->rollback_failed_ctor(ptr);
}

void* cpp_allocator_alloc(dct8_heap_t* expected_heap,
                          std::size_t  bytes,
                          std::size_t  align,
                          bool         is_noscan) noexcept {
    ThreadSlot* tls = current_thread_slot_try();
    if (DCT8_UNLIKELY(!tls || !expected_heap || tls->hot.active_heap != expected_heap)) {
        std::abort();
    }
    const dct8_type_id tid = is_noscan ? VEC_NOSCAN_TYPE_ID : static_cast<dct8_type_id>(0);
    return expected_heap->alloc_from_type(*tls, tid, bytes, align);
}

void cpp_write_barrier_slot(const void* slot_addr) noexcept {
    if (DCT8_UNLIKELY(!slot_addr)) return;
    if (DCT8_UNLIKELY(__atomic_load_n(&g_has_multi_chunk_spans_raw, __ATOMIC_RELAXED) != 0U)) {
        ::dct8_write_barrier_slot_slow(slot_addr);
        return;
    }
    ThreadSlot* tls = current_thread_slot_try();
    if (DCT8_LIKELY(tls != nullptr)) {
        if (DCT8_LIKELY(::dct8_in_managed_pool_hot(&tls->hot, slot_addr) != 0U)) {
            ::dct8_write_barrier_unchecked(slot_addr);
        }
        return;
    }
    if (::dct8_in_managed_pool(slot_addr) != 0U) {
        ::dct8_write_barrier_unchecked(slot_addr);
    }
}

struct CppFastBinsView;

static std::uint64_t attach_with_tls(ThreadSlot* tls, dct8_heap_t* heap, std::uintptr_t stack_hi_hint) noexcept {
    SavedOuterFrame fr{};

    if (tls->hot.active_heap == heap) {
        ++heap->attach_depth_;
        fr.kind               = 2;
        fr.prev_heap          = heap;
        const std::size_t idx = push_attach_frame(tls, fr);
        return (static_cast<std::uint64_t>(idx + 1U) << 8) | 2ULL;
    }

#if !defined(NDEBUG) || defined(__SANITIZE_ADDRESS__) \
    || (defined(__has_feature) && __has_feature(address_sanitizer))
    // Unoptimized Debug & ASan stack redzones can expand caller frames beyond 4 KiB.
    constexpr std::uintptr_t DEFAULT_STACK_WINDOW = 32768U;
#else
    constexpr std::uintptr_t DEFAULT_STACK_WINDOW = 4096U;
#endif
    const std::uintptr_t fp_addr   = reinterpret_cast<std::uintptr_t>(__builtin_frame_address(0));
    const std::uintptr_t base_hint = (stack_hi_hint > fp_addr) ? stack_hi_hint : (fp_addr + DEFAULT_STACK_WINDOW);
    const std::uintptr_t hi_addr =
        (tls->stack_top > fp_addr + 64U) ? std::min<std::uintptr_t>(base_hint, tls->stack_top - 64U) : base_hint;

    if (tls->hot.active_heap != nullptr) {
        fr.kind      = 3;
        fr.prev_heap = tls->hot.active_heap;
        tls->trim_all_bins(/*orphan_manual=*/false);
    } else {
        fr.kind      = 1;
        fr.prev_heap = nullptr;
    }
    const std::size_t idx = push_attach_frame(tls, fr);

    heap->attach_owner(tls, reinterpret_cast<const std::uintptr_t*>(hi_addr));
    tls->hot.active_heap = heap;
    return (static_cast<std::uint64_t>(idx + 1U) << 8) | static_cast<std::uint64_t>(fr.kind);
}

std::uint64_t cpp_scope_enter(dct8_heap_t*      heap,
                              std::uintptr_t    stack_hi_hint,
                              dct8_thread_hot** tls_out,
                              CppFastBinsView** fast_bins_out) noexcept {
    if (DCT8_UNLIKELY(!heap)) std::abort();
    ThreadSlot* tls = current_thread_slot_try();
    if (DCT8_UNLIKELY(!tls)) tls = current_thread_slot_get();
    *tls_out       = &tls->hot;
    *fast_bins_out = reinterpret_cast<CppFastBinsView*>(&tls->cpp_bins);
    return attach_with_tls(tls, heap, stack_hi_hint);
}

static void* alloc_heap_storage() noexcept {
    if constexpr (alignof(dct8_heap) <= alignof(std::max_align_t)) {
        return std::malloc(sizeof(dct8_heap));
    } else {
        void* mem = nullptr;
        return (::posix_memalign(&mem, alignof(dct8_heap), sizeof(dct8_heap)) == 0) ? mem : nullptr;
    }
}

dct8_heap_t* cpp_parcel_scope_enter(dct8_thread_hot** tls_out,
                                    CppFastBinsView** fast_bins_out,
                                    std::uint64_t*    token_out) noexcept {
    ThreadSlot* tls = current_thread_slot_try();
    if (DCT8_UNLIKELY(!tls)) tls = current_thread_slot_get();
    dct8_heap* builder = std::exchange(tls->parcel_heap_cache, nullptr);
    if (DCT8_UNLIKELY(!builder)) {
        builder = parcel_heap_pool().pop();
        if (DCT8_UNLIKELY(!builder)) {
            void* mem = alloc_heap_storage();
            if (!mem) return nullptr;
            builder = ::new (mem) dct8_heap(nullptr, /*parcel_builder=*/true);
        }
    }

    SavedOuterFrame fr{};
    if (DCT8_UNLIKELY(tls->hot.active_heap != nullptr)) {
        fr.kind      = 3;
        fr.prev_heap = tls->hot.active_heap;
        tls->trim_all_bins(/*orphan_manual=*/false);
    } else {
        fr.kind      = 1;
        fr.prev_heap = nullptr;
    }
    const std::size_t idx = push_attach_frame(tls, fr);

    // Builder is thread-private until sealed: skip cross-thread CASAL/LDAR on owner_tls_!
    builder->owner_tls_.store(tls, std::memory_order_relaxed);
    builder->attach_depth_ = 1U;
    builder->sp_hi_        = nullptr;
    tls->hot.active_heap   = builder;

    *tls_out       = &tls->hot;
    *fast_bins_out = reinterpret_cast<CppFastBinsView*>(&tls->cpp_bins);
    *token_out     = (static_cast<std::uint64_t>(idx + 1U) << 8) | static_cast<std::uint64_t>(fr.kind);
    return builder;
}

dct8_parcel cpp_parcel_scope_seal(dct8_heap_t* builder, std::uint64_t token, void* root) noexcept {
    if (DCT8_UNLIKELY(!builder)) return {nullptr, nullptr};
    ThreadSlot*     tls = current_thread_slot_try();
    SavedOuterFrame fr{};
    if (DCT8_LIKELY(tls != nullptr && pop_attach_frame(tls, token, fr))) {
        tls->trim_all_bins(/*orphan_manual=*/false);
        tls->hot.active_heap = (fr.kind == 3) ? fr.prev_heap : nullptr;
    }
    builder->attach_depth_ = 0U;
    builder->sp_hi_        = nullptr;
    builder->owner_tls_.store(nullptr, std::memory_order_relaxed);

    dct8_parcel result = builder->seal_parcel(root);
    if (DCT8_LIKELY(tls != nullptr && tls->parcel_heap_cache == nullptr)) {
        tls->parcel_heap_cache = builder;
    } else if (!parcel_heap_pool().push(builder)) {
        builder->~dct8_heap();
        std::free(builder);
    }
    return result;
}

} // namespace dct8::detail

// ============================================================================
// Layer 1 C-ABI Exports (Merged Directly into heap.cpp; jit_abi.cpp Deleted!)
// ============================================================================
extern "C" {

dct8_heap_t* dct8_heap_create(const dct8_heap_config* cfg) {
    void* mem = dct8::detail::alloc_heap_storage();
    if (!mem) return nullptr;
    return ::new (mem) dct8_heap(cfg, /*parcel_builder=*/false);
}

void dct8_heap_destroy(dct8_heap_t* heap) {
    if (!heap) return;
    heap->~dct8_heap();
    std::free(heap);
}

void dct8_heap_collect(dct8_heap_t* heap) {
    if (heap) heap->collect();
}

void dct8_heap_stats_read(const dct8_heap_t* heap, dct8_heap_stats* out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    if (!heap) {
        out->manual_live_bytes = dct8::detail::read_orphaned_manual_bytes();
        return;
    }
    heap->read_stats(out);
}

dct8_type_handle dct8_register_type(dct8_heap_t* heap, const dct8_type_meta* meta) {
    if (!heap) return {DCT8_INVALID_TYPE, DCT8_NO_HOT_BIN, 0};
    return heap->register_type(meta);
}

dct8_thread_hot* dct8_tls_hot(void) {
    if (auto* tls = dct8::detail::current_thread_slot_try()) return &tls->hot;
    return &dct8::detail::current_thread_slot_get()->hot;
}

uint64_t dct8_thread_attach(dct8_heap_t* heap, uintptr_t stack_hi_hint) {
    if (!heap) return 0ULL;
    dct8::detail::ThreadSlot* tls = dct8::detail::current_thread_slot_try();
    if (DCT8_UNLIKELY(!tls)) tls = dct8::detail::current_thread_slot_get();
    return dct8::detail::attach_with_tls(tls, heap, stack_hi_hint);
}

void dct8_thread_detach(uint64_t attach_token) {
    if (attach_token == 0ULL) return;
    dct8::detail::ThreadSlot*      tls = dct8::detail::current_thread_slot_try();
    dct8::detail::SavedOuterFrame  fr{};
    if (!tls || !dct8::detail::pop_attach_frame(tls, attach_token, fr)) return;

    if (fr.kind == 2) {
        if (tls->hot.active_heap && tls->hot.active_heap->attach_depth_ > 1U) {
            --tls->hot.active_heap->attach_depth_;
        }
        return;
    }

    if (dct8_heap* cur = tls->hot.active_heap) {
        if (fr.kind == 3 && cur->attach_depth_ > 1U) {
            // Re-entered same heap across a different heap on this thread: trim bins before restoring outer!
            tls->trim_all_bins(/*orphan_manual=*/false);
            --cur->attach_depth_;
        } else {
            cur->detach_owner(tls);
        }
    }

    if (fr.kind == 3 && fr.prev_heap != nullptr) {
        tls->hot.active_heap = fr.prev_heap;
    }
}

dct8_heap_t* dct8_parcel_begin(void) {
    dct8::detail::ThreadSlot* tls = dct8::detail::current_thread_slot_try();
    if (DCT8_UNLIKELY(!tls)) tls = dct8::detail::current_thread_slot_get();
    if (dct8_heap* cached = std::exchange(tls->parcel_heap_cache, nullptr)) {
        return cached;
    }
    if (dct8_heap* pooled = dct8::detail::parcel_heap_pool().pop()) {
        return pooled;
    }
    void* mem = dct8::detail::alloc_heap_storage();
    if (!mem) return nullptr;
    return ::new (mem) dct8_heap(nullptr, /*parcel_builder=*/true);
}

dct8_parcel dct8_parcel_seal(dct8_heap_t* builder, void* root) {
    if (!builder) return {nullptr, nullptr};
    // Enforce detach-before-seal so TLS active_heap & g_attach_stack never retain a sealed/cached builder.
    if (builder->owner_tls_.load(std::memory_order_acquire) != nullptr) std::abort();
    dct8::detail::ThreadSlot* tls    = dct8::detail::current_thread_slot_try();
    dct8_parcel               result = builder->seal_parcel(root);
    if (tls && tls->parcel_heap_cache == nullptr && builder->is_parcel_builder_) {
        tls->parcel_heap_cache = builder;
    } else if (builder->is_parcel_builder_ && dct8::detail::parcel_heap_pool().push(builder)) {
        // Returned to lock-free parcel builder pool for cross-thread reuse.
    } else {
        builder->~dct8_heap();
        std::free(builder);
    }
    return result;
}

void dct8_parcel_drop(dct8_parcel* parcel) {
    if (DCT8_UNLIKELY(!parcel)) return;
    parcel->root = nullptr;
    auto* head   = static_cast<dct8::detail::BlockMeta*>(std::exchange(parcel->blocks, nullptr));
    if (DCT8_UNLIKELY(!head)) return;

    dct8::detail::ThreadSlot* tls = dct8::detail::current_thread_slot_try();
    if (DCT8_UNLIKELY(!tls)) tls = dct8::detail::current_thread_slot_get();
    for (dct8::detail::BlockMeta* m = head; m != nullptr;) {
        dct8::detail::BlockMeta* nxt = m->next_block;
        if (DCT8_UNLIKELY(m->finalize_fn != nullptr)) {
            dct8::detail::run_all_allocated_finalizers(m);
        }
        const std::uint8_t bk = m->block_kind.load(std::memory_order_relaxed);
        if (DCT8_UNLIKELY(bk == dct8::detail::kBlockLargeSpan)) {
            dct8::detail::pool_free_large_span(m);
        } else if (DCT8_UNLIKELY(bk == dct8::detail::kBlockSpanHead)) {
            dct8::detail::pool_free_blocks(m, m->span_blocks, /*clear_cards=*/false);
        } else {
            dct8::detail::tls_push_clean_block(tls, m, nullptr, /*clear_cards=*/false, /*from_parcel_drop=*/true);
        }
        m = nxt;
    }
}

void* dct8_parcel_adopt(dct8_heap_t* dst_heap, dct8_parcel* parcel) {
    if (!dst_heap || !parcel) return nullptr;
    return dst_heap->adopt_parcel(parcel);
}

void* dct8_alloc_slow(dct8_thread_hot* tls_hot, dct8_type_id type_id) {
    auto* tls = tls_hot ? reinterpret_cast<dct8::detail::ThreadSlot*>(tls_hot)
                        : dct8::detail::current_thread_slot_try();
    if (!tls || !tls->hot.active_heap) return nullptr;
    return tls->hot.active_heap->alloc_from_type(*tls, type_id, 0, 0);
}

void* dct8_alloc_bytes(dct8_thread_hot* tls_hot, dct8_type_id type_id, size_t bytes, size_t align) {
    auto* tls = tls_hot ? reinterpret_cast<dct8::detail::ThreadSlot*>(tls_hot)
                        : dct8::detail::current_thread_slot_try();
    if (!tls || !tls->hot.active_heap) return nullptr;
    return tls->hot.active_heap->alloc_from_type(*tls, type_id, bytes, align);
}

uintptr_t* dct8_root_alloc(dct8_heap_t* heap, uintptr_t init_ptr) {
    return heap ? heap->alloc_root_slot(init_ptr) : nullptr;
}

void dct8_root_free(dct8_heap_t* heap, uintptr_t* slot) {
    if (heap && slot) heap->free_root_slot(slot);
}

void dct8_root_set(dct8_heap_t* heap, uintptr_t* slot, uintptr_t new_ptr) {
    if (heap && slot) heap->set_root_slot(slot, new_ptr);
}

uint32_t dct8_add_root_walker(dct8_heap_t* heap, dct8_root_walker_fn fn, void* ctx) {
    return heap ? heap->add_root_walker(fn, ctx) : 0U;
}

void dct8_remove_root_walker(dct8_heap_t* heap, uint32_t walker_id) {
    if (heap && walker_id != 0U) heap->remove_root_walker(walker_id);
}

} // extern "C"
