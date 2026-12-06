// SPDX-License-Identifier: MIT
// DCT8 1.0 Core Heap Engine:
// - Deterministic type registration & exclusive reclaim modes (TRACED / TRACED_LAZY_FIN / MANUAL)
// - 3-Tier allocation (Tier 1 <=256B, Tier 2 320B..8KiB geometric Immix, Tier 3 >8KiB spans + >4MiB kLargeSpan)
// - Thread-local Eden collection + parallel spin-then-park STW + Dekker-safe dct8_foreign_call
// - Signal-free full default (BARRIER_NONE), card-table generational (BARRIER_CARD_TABLE),
//   and opt-in MMU write-watch (BARRIER_WRITE_WATCH)
#include "internal.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <pthread.h>
#include <sched.h>
#include <utility>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h> // Only _mm_pause() in spin-wait
#endif

#if defined(__APPLE__) && defined(__aarch64__)
#include <arm_acle.h>
#define DCT8_FAST_APPLE_ARM64_TSD 1
#else
#define DCT8_FAST_APPLE_ARM64_TSD 0
#endif

namespace dct8::detail {

struct SavedOuterFrame {
    dct8_heap*      prev_heap = nullptr;
    HeapAttachment* prev_att  = nullptr;
    SavedTlsBins*   saved     = nullptr;
    std::uint8_t    kind      = 0; // 1 = root, 2 = same-heap nested, 3 = diff-heap nested
};

struct RootWalkerEntry {
    std::uint32_t       id  = 0;
    dct8_root_walker_fn fn  = nullptr;
    void*               ctx = nullptr;
};

struct alignas(64) HeapAttachment {
    dct8_heap*                          owner               = nullptr;
    ThreadSlot*                         tls                 = nullptr;
    HeapAttachment*                     next_slot           = nullptr;
    const std::uintptr_t*               sp_hi               = nullptr;
    std::atomic<const std::uintptr_t*>  safepoint_sp_lo{nullptr};
    jmp_buf                             reg_snapshot{};
    std::atomic<bool>                   active{false};
    std::atomic<bool>                   in_foreign{false};
    std::atomic<bool>                   in_gc_helper{false};
    std::size_t                         assigned_worker_id  = ~std::size_t{0};
    std::size_t                         nesting             = 0;
    int                                 last_cpu_id         = -1;
    std::uint8_t                        eden_epoch          = 1;
    std::size_t                         eden_bytes          = 0;
    std::size_t                         eden_collect_bytes  = 0;
    std::size_t                         local_credit_bytes  = 0;
    std::atomic<std::size_t>            eden_collections{0};
    std::atomic<std::uint64_t>          eden_total_pause_ns{0};
    std::atomic<std::uint64_t>          eden_max_pause_ns{0};
    std::atomic<std::uint64_t>          eden_last_pause_ns{0};

    InternalVec<BlockMeta*>             eden_blocks;
    InternalVec<BlockMeta*>             eden_tier3_spans;
    InternalVec<ChunkHeader*>           eden_large_spans;
    InternalVec<BlockMeta*>             eden_mark_q;
    InternalVec<BlockMeta*>             eden_tier3_q;
    InternalVec<ChunkHeader*>           eden_large_q;
    InternalVec<BlockMeta*>             eden_rec_scan[kMaxSmallWords + 1];
    InternalVec<BlockMeta*>             eden_rec_noscan[kMaxSmallWords + 1];
    InternalVec<BlockMeta*>             owned_free_by_w[kMaxSmallWords + 1];
    InternalVec<BlockMeta*>             owned_free_any;

    void clear_owned_free() noexcept {
        assert(eden_tier3_spans.empty() && eden_large_spans.empty()
               && "eden Tier-3 / kLargeSpan spans must be freed or drained before clear_owned_free");
        local_credit_bytes = 0;
        eden_bytes         = 0;
        eden_blocks.clear();
        owned_free_any.clear();
        for (std::size_t w = 1; w <= kMaxSmallWords; ++w) {
            owned_free_by_w[w].clear();
            eden_rec_scan[w].clear();
            eden_rec_noscan[w].clear();
        }
    }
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
inline constexpr dct8_type_id kInternalTypeBit = 0x8000U;

static std::uint64_t now_ns() noexcept {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

static std::pair<std::uint32_t, std::uint32_t> find_free_slot_run(BlockMeta* m) noexcept {
    const std::uint32_t cap = m->capacity;
    const std::uint32_t M   = m->bitmap_words;
    std::uint32_t       wi  = m->search_word;

    while (wi < M) {
        const std::uint64_t free_mask = ~m->alloc_bits[wi];
        if (free_mask != 0ULL) {
            const std::uint32_t b0    = static_cast<std::uint32_t>(std::countr_zero(free_mask));
            const std::uint32_t s_beg = (wi << 6) + b0;
            if (s_beg >= cap) {
                m->search_word = M;
                return {cap, cap};
            }
            const std::uint64_t shifted_occ = m->alloc_bits[wi] >> b0;
            if (shifted_occ != 0ULL) {
                const std::uint32_t run = static_cast<std::uint32_t>(std::countr_zero(shifted_occ));
                m->search_word          = wi;
                return {s_beg, std::min(cap, s_beg + run)};
            }
            std::uint32_t s_end = std::min(cap, (wi + 1U) << 6);
            ++wi;
            while (wi < M && s_end < cap) {
                const std::uint64_t occ = m->alloc_bits[wi];
                if (occ == 0ULL) {
                    s_end = std::min(cap, (wi + 1U) << 6);
                    ++wi;
                } else {
                    s_end = std::min(cap, s_end + static_cast<std::uint32_t>(std::countr_zero(occ)));
                    break;
                }
            }
            m->search_word = wi;
            return {s_beg, s_end};
        }
        ++wi;
    }
    m->search_word = M;
    return {cap, cap};
}

static void configure_stride_block(BlockMeta*         m,
                                   std::uint32_t      heap_id,
                                   std::uint16_t      bstride,
                                   dct8_type_id       type_id,
                                   std::uint8_t       reclaim_mode,
                                   std::uint8_t       scan_kind,
                                   std::uint64_t      ptr_mask,
                                   std::uint64_t      scan_aux,
                                   dct8_trace_fn      trace_fn,
                                   dct8_finalize_fn   finalize_fn,
                                   ManualLedger*      manual_ledger) noexcept {
    const std::uint16_t w      = static_cast<std::uint16_t>(bstride >> 3);
    const std::uint16_t cap    = static_cast<std::uint16_t>(kBlockSize / bstride);
    const std::uint16_t bwords = static_cast<std::uint16_t>((cap + 63U) >> 6);
    const bool          noscan = (scan_kind == DCT8_SCAN_POINTER_FREE)
                                 || (scan_kind == DCT8_SCAN_BITMAP64 && ptr_mask == 0ULL);

    for (std::uint16_t i = 0; i < bwords; ++i) {
        m->alloc_bits[i] = 0ULL;
        m->mark_bits[i].store(0ULL, std::memory_order_relaxed);
        m->pending_slots[i].store(0ULL, std::memory_order_relaxed);
    }

    m->owner_heap_id  = heap_id;
    m->block_kind     = kBlockStride;
    m->span_blocks    = 1;
    m->word_stride    = w;
    m->byte_stride    = bstride;
    m->capacity       = cap;
    m->bitmap_words   = bwords;
    m->recip24        = kRecip24[w];
    m->type_id        = type_id;
    m->reclaim_mode   = reclaim_mode;
    m->scan_kind      = scan_kind;
    m->slot_ptr_mask  = noscan ? 0ULL : ptr_mask;
    m->scan_aux       = scan_aux;
    m->trace_fn       = trace_fn;
    m->finalize_fn    = finalize_fn;
    m->is_noscan      = noscan ? 1U : 0U;
    m->is_recycled    = 0;
    m->survive_age    = 0;
    m->live_slots     = 0;
    m->search_word    = 0;
    m->manual_ledger  = manual_ledger;
    m->work_state.store(kWorkIdle, std::memory_order_relaxed);
    m->touched_epoch.store(0, std::memory_order_relaxed);
    m->pinned.store(0, std::memory_order_relaxed);
    m->wp_state.store(kWpNursery, std::memory_order_relaxed);
    m->needs_finalize.store(
        (reclaim_mode == DCT8_RECLAIM_TRACED && finalize_fn != nullptr) ? 1U : 0U,
        std::memory_order_relaxed);
    m->manual_state.store(0ULL, std::memory_order_relaxed);
}

static void trim_one_traced_bin(dct8_bump_bin& bin, BinMeta& bm, bool orphan_manual) noexcept {
    if (BlockMeta* m = bm.meta) {
        const std::uintptr_t c = bin.cursor;
        const std::uintptr_t e = bin.limit;
        if (m->reclaim_mode == DCT8_RECLAIM_MANUAL) {
            const std::uint32_t used_slots =
                (c >= m->block_addr) ? static_cast<std::uint32_t>((c - m->block_addr) / m->byte_stride) : 0U;
            retire_manual_block(m, used_slots, orphan_manual);
        } else if (c != 0 && c < e) {
            const std::uint32_t cur_slot = static_cast<std::uint32_t>((c - m->block_addr) / m->byte_stride);
            clear_slot_range_bits(m->alloc_bits, cur_slot, bm.span_end);
            m->fast_full_tag = 0;
            bm.span_end      = cur_slot;
        }
        __atomic_store_n(&bm.meta, static_cast<BlockMeta*>(nullptr), __ATOMIC_RELEASE);
        bm.span_end    = 0;
        bm.alloc_start = 0;
    }
    __atomic_store_n(&bin.cursor, std::uintptr_t{0}, __ATOMIC_RELAXED);
    bin.limit = 0;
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
        trim_one_traced_bin(cpp_bins.scan[w], cpp_bins.scan_meta[w], orphan_manual);
        cpp_bins.scan_masks[w] = 0ULL;
    }
    std::uint64_t m2 = std::exchange(cpp_bins.dirty_noscan, 0ULL);
    while (m2 != 0ULL) {
        const std::size_t w = static_cast<std::size_t>(std::countr_zero(m2));
        m2 &= (m2 - 1ULL);
        trim_one_traced_bin(cpp_bins.noscan[w], cpp_bins.noscan_meta[w], orphan_manual);
    }
    if (cpp_bins.fin_meta.meta != nullptr) {
        trim_one_traced_bin(cpp_bins.fin_bin, cpp_bins.fin_meta, orphan_manual);
        cpp_bins.fin_tag = nullptr;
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
        cpp_bins.scan[w]       = {0, 0};
        cpp_bins.scan_meta[w]  = {};
        cpp_bins.scan_masks[w] = 0ULL;
    }
    std::uint64_t m2 = std::exchange(cpp_bins.dirty_noscan, 0ULL);
    while (m2 != 0ULL) {
        const std::size_t w = static_cast<std::size_t>(std::countr_zero(m2));
        m2 &= (m2 - 1ULL);
        cpp_bins.noscan[w]      = {0, 0};
        cpp_bins.noscan_meta[w] = {};
    }
    cpp_bins.fin_bin  = {0, 0};
    cpp_bins.fin_meta = {};
    cpp_bins.fin_tag  = nullptr;
}

// Per-thread attach stack (unbounded dynamic vector; supports arbitrary nested scopes)
struct ThreadAttachStack {
    InternalVec<SavedOuterFrame> frames;
};

static thread_local ThreadAttachStack g_attach_stack{};

} // namespace dct8::detail

// ============================================================================
// Core `struct dct8_heap` Definition (Layer 1 & Layer 2 Backing Heap)
// ============================================================================
struct dct8_heap {
    using BlockMeta      = dct8::detail::BlockMeta;
    using ChunkHeader    = dct8::detail::ChunkHeader;
    using HeapAttachment = dct8::detail::HeapAttachment;
    using ThreadSlot     = dct8::detail::ThreadSlot;
    using TypeDesc       = dct8::detail::TypeDesc;
    using MarkContext    = dct8::detail::MarkContext;

    std::uint32_t           heap_id_       = 0;
    dct8_heap_config        cfg_{};
    std::atomic<dct8::detail::ManualLedger*> manual_ledger_{nullptr};

    std::size_t             resolved_collect_bytes_ = 0;
    std::size_t             resolved_eden_bytes_    = 0;
    bool                    allow_adaptive_expand_  = true;

    std::atomic<std::uintptr_t> min_addr_{~std::uintptr_t{0}};
    std::atomic<std::uintptr_t> max_addr_{0};

    std::atomic<std::size_t> bytes_since_gc_{0};
    std::atomic<std::size_t> effective_collect_bytes_{16ULL << 20};
    std::atomic<bool>        gc_requested_{false};
    std::atomic<bool>        gc_in_progress_{false};
    std::atomic<bool>        has_persistent_roots_{false};
    std::atomic<bool>        shared_roots_dirty_{false};
    std::atomic<bool>        needs_root_seal_{false};
    std::atomic<bool>        has_large_spans_{false};
    std::atomic<std::size_t> live_roots_{0};
    std::atomic<std::size_t> active_finalizable_blocks_{0};
    std::atomic<std::size_t> manual_blocks_ever_{0};
    std::atomic<std::uint64_t> traced_live_bytes_{0};

    std::uint8_t             epoch_                  = 1;
    bool                     cur_is_minor_           = false;
    bool                     force_major_next_       = false;
    bool                     has_mature_finalizers_  = false;
    std::size_t              major_mature_threshold_ = 512;
    std::uint64_t            last_gc_end_ns_         = 0;
    std::uint64_t            cur_gc_start_ns_        = 0;

    mutable std::mutex       mtx_;
    std::condition_variable  cv_gc_done_;
    std::atomic<std::size_t> active_threads_{0};
    std::atomic<std::size_t> parked_waiters_{0};
    std::atomic<std::uint32_t> gc_cycle_id_{0};
    std::atomic<std::uint32_t> helper_arrivals_{0};
    std::atomic<std::uint32_t> mark_event_{0};
    std::atomic<std::uint32_t> ulock_waiters_{0};
    dct8_heap_stats          stats_{};

    std::atomic<std::size_t>   par_num_workers_{1};
    std::atomic<std::uint32_t> parallel_phase_{0};
    std::atomic<int>           active_mark_workers_{0};
    std::atomic<std::uint32_t> workers_finished_mark_{0};
    std::atomic<std::uint32_t> workers_finished_sweep_{0};
    std::atomic<std::size_t>   sweep_cursor_{0};
    std::mutex                 worklist_mtx_;
    std::atomic<std::size_t>   shared_worklist_len_{0};
    dct8::detail::InternalVec<BlockMeta*>   shared_worklist_;
    dct8::detail::InternalVec<BlockMeta*>   shared_tier3_work_;
    dct8::detail::InternalVec<ChunkHeader*> shared_large_work_;

    std::atomic<HeapAttachment*>            slots_head_{nullptr};
    std::atomic<std::size_t>                num_slots_{0};
    dct8::detail::InternalVec<HeapAttachment*> slot_snapshot_;

    // Off-heap roots (with slot recycling) & VM root walkers
    dct8::detail::InternalVec<std::uintptr_t*> root_slabs_;
    std::size_t                                root_slab_pos_ = 0;
    dct8::detail::InternalVec<std::uintptr_t*> free_root_slots_;
    dct8::detail::InternalVec<dct8::detail::RootWalkerEntry> root_walkers_;
    std::uint32_t                              next_walker_id_ = 1;

    // Deterministic type registry (index 0 = untyped conservative; 1..N = Layer-1 registered types)
    mutable std::mutex                         type_mtx_;
    dct8::detail::InternalVec<TypeDesc>        types_;
    std::uint16_t                              next_hot_bin_ = 0;
    // Internal C++ Layer-2 types (vec<T> and non-trivial ~T()) kept separate from Layer-1 IDs
    dct8::detail::InternalVec<TypeDesc>        internal_types_;
    dct8::detail::InternalVec<dct8::detail::CppFinTypeKey> cpp_type_cache_;
    dct8_type_id                               vec_noscan_type_id_    = 0;
    dct8_type_id                               vec_ptr_range_type_id_ = 0;

    // Traced block ownership (protected by block_mtx_)
    std::mutex                                 block_mtx_;
    dct8::detail::InternalVec<BlockMeta*>      all_blocks_;
    dct8::detail::InternalVec<BlockMeta*>      nursery_blocks_;
    dct8::detail::InternalVec<BlockMeta*>      mature_blocks_;
    dct8::detail::InternalVec<BlockMeta*>      dirty_mature_snapshot_;
    dct8::detail::InternalVec<std::uint8_t>    clean_upgrade_flags_;
    dct8::detail::InternalVec<BlockMeta*>      to_unprotect_blocks_;
    dct8::detail::InternalVec<BlockMeta*>      next_nursery_blocks_;
    dct8::detail::InternalVec<BlockMeta*>      next_mature_blocks_;
    dct8::detail::InternalVec<BlockMeta*>      empty_blocks_;
    dct8::detail::InternalVec<BlockMeta*>      recyclable_untyped_[dct8::detail::kMaxSmallWords + 1];
    dct8::detail::InternalVec<BlockMeta*>      recyclable_scan_[dct8::detail::kMaxSmallWords + 1];
    dct8::detail::InternalVec<BlockMeta*>      recyclable_noscan_[dct8::detail::kMaxSmallWords + 1];
    dct8::detail::InternalVec<dct8::detail::InternalVec<BlockMeta*>> recyclable_by_type_;
    dct8::detail::InternalVec<dct8::detail::InternalVec<BlockMeta*>> recyclable_by_internal_type_;
    dct8::detail::InternalVec<BlockMeta*>      tier3_spans_;
    dct8::detail::InternalVec<ChunkHeader*>    large_spans_;

    dct8::detail::ManualLedger* ensure_manual_ledger() noexcept {
        auto* l = manual_ledger_.load(std::memory_order_acquire);
        if (DCT8_LIKELY(l != nullptr)) return l;
        std::lock_guard<std::mutex> lk(type_mtx_);
        l = manual_ledger_.load(std::memory_order_relaxed);
        if (!l) {
            l = dct8::detail::alloc_manual_ledger();
            manual_ledger_.store(l, std::memory_order_release);
        }
        return l;
    }

    explicit dct8_heap(const dct8_heap_config* cfg_in) noexcept {
        heap_id_ = dct8::detail::alloc_heap_id();
        if (cfg_in) cfg_ = *cfg_in;

        if (cfg_.barrier_mode == DCT8_BARRIER_WRITE_WATCH) {
            dct8::detail::ensure_write_watch_installed();
        }
        dct8::detail::g_wp_tripped_hints[heap_id_ & (dct8::detail::kWpHintBuckets - 1U)].store(
            0U, std::memory_order_relaxed);

        const auto&         topo    = dct8::detail::detected_cache_topology();
        const std::uint32_t n_heaps = dct8::detail::g_active_heap_count.fetch_add(1U, std::memory_order_relaxed) + 1U;
        resolved_collect_bytes_     = (cfg_.collect_bytes != 0)
                                          ? dct8::detail::align_block_size(cfg_.collect_bytes)
                                          : topo.default_collect_bytes;
        std::size_t auto_eden       = topo.default_eden_bytes;
        if (n_heaps > 1U) {
            const std::size_t l2_share = dct8::detail::align_block_size(
                std::max<std::size_t>(std::size_t{256ULL << 10}, topo.l2_per_cluster_bytes / n_heaps));
            auto_eden = std::min(auto_eden, l2_share);
        }
        resolved_eden_bytes_ = (cfg_.eden_bytes != 0)
                                   ? dct8::detail::align_block_size(cfg_.eden_bytes)
                                   : std::min(resolved_collect_bytes_, auto_eden);
        allow_adaptive_expand_  = (cfg_.collect_bytes == 0)
                                  || (resolved_collect_bytes_ >= (topo.default_collect_bytes >> 1));
        effective_collect_bytes_.store(resolved_collect_bytes_, std::memory_order_relaxed);

        // Slot 0 = untyped conservative (used by dct8::interpose / untyped allocations)
        TypeDesc untyped{};
        untyped.type_id      = 0;
        untyped.reclaim_mode = DCT8_RECLAIM_TRACED;
        untyped.scan_kind    = DCT8_SCAN_CONSERVATIVE;
        untyped.align        = 8;
        types_.push_back(untyped);
        recyclable_by_type_.emplace_back();

        // Pre-populate built-in Layer-2 vec<T> internal types (indices 0 and 1 under kInternalTypeBit)
        {
            TypeDesc v_noscan{};
            v_noscan.type_id      = dct8::detail::kInternalTypeBit | 0U;
            v_noscan.reclaim_mode = DCT8_RECLAIM_TRACED;
            v_noscan.scan_kind    = DCT8_SCAN_POINTER_FREE;
            v_noscan.is_noscan    = 1;
            v_noscan.align        = 16;
            internal_types_.push_back(v_noscan);
            recyclable_by_internal_type_.emplace_back();
            vec_noscan_type_id_ = v_noscan.type_id;

            TypeDesc v_ptrs{};
            v_ptrs.type_id      = dct8::detail::kInternalTypeBit | 1U;
            v_ptrs.reclaim_mode = DCT8_RECLAIM_TRACED;
            v_ptrs.scan_kind    = DCT8_SCAN_CONTIGUOUS_RANGE;
            v_ptrs.scan_aux     = dct8::detail::pack_scan_range(16U, 0U, 8U);
            v_ptrs.align        = 16;
            internal_types_.push_back(v_ptrs);
            recyclable_by_internal_type_.emplace_back();
            vec_ptr_range_type_id_ = v_ptrs.type_id;
        }

        dct8::detail::pool_register_heap(this);
    }

    ~dct8_heap() {
        dct8::detail::pool_unregister_heap(this);
        dct8::detail::g_active_heap_count.fetch_sub(1U, std::memory_order_relaxed);

        // Debug builds verify all root<T> handles were destroyed before heap destruction.
        assert(live_roots_.load(std::memory_order_acquire) == 0
               && "dct8::root<T> must be destroyed before dct8::heap");

        std::lock_guard<std::mutex> lk(mtx_);
        std::lock_guard<std::mutex> blk_lk(block_mtx_);

        unprotect_all_mature_locked();

        if (auto* tls = dct8::detail::current_thread_slot_try()) {
            if (tls->last_heap_id == heap_id_) {
                tls->last_heap_id = 0;
                tls->last_att     = nullptr;
            }
            if (tls->active_heap == this) {
                tls->trim_all_bins(/*orphan_manual=*/true);
                tls->active_heap = nullptr;
                tls->active_att  = nullptr;
                __atomic_store_n(&tls->hot.safepoint_flag, 0U, __ATOMIC_RELEASE);
            }
        }

        // Drain all slots and free ThreadSlot attachments.
        for (HeapAttachment* s = slots_head_.load(std::memory_order_relaxed); s != nullptr;) {
            HeapAttachment* nxt = s->next_slot;
            if (s->tls && s->tls->active_heap == this) {
                s->tls->trim_all_bins(/*orphan_manual=*/true);
                s->tls->active_heap = nullptr;
                s->tls->active_att  = nullptr;
            }
            drain_slot_eden_to_global_locked(s);
            s->~HeapAttachment();
            std::free(s);
            s = nxt;
        }
        slots_head_.store(nullptr, std::memory_order_relaxed);

        // Run finalizers for all still-live traced objects before batch-returning blocks to ChunkPool.
        for (BlockMeta* m : all_blocks_) {
            if (m->capacity > 0 && m->finalize_fn != nullptr
                && m->needs_finalize.load(std::memory_order_acquire) != 0U) {
                run_all_allocated_finalizers(m);
            }
        }
        if (!all_blocks_.empty()) {
            dct8::detail::pool_free_block_list(all_blocks_.data(), all_blocks_.size());
        }
        all_blocks_.clear();
        nursery_blocks_.clear();
        mature_blocks_.clear();
        empty_blocks_.clear();

        for (BlockMeta* sp : tier3_spans_) {
            if (sp->finalize_fn != nullptr && sp->needs_finalize.load(std::memory_order_acquire) != 0U) {
                sp->finalize_fn(reinterpret_cast<void*>(sp->block_addr + sp->span_payload_offset));
            }
            dct8::detail::pool_free_blocks(sp, sp->span_blocks);
        }
        tier3_spans_.clear();

        for (ChunkHeader* ch : large_spans_) {
            if (ch->large_finalize_fn != nullptr
                && ch->large_needs_finalize.load(std::memory_order_acquire) != 0U) {
                ch->large_finalize_fn(reinterpret_cast<void*>(ch->large_payload_addr));
            }
            dct8::detail::pool_free_large_span(ch);
        }
        large_spans_.clear();

        for (std::uintptr_t* slab : root_slabs_) std::free(slab);
        root_slabs_.clear();
        free_root_slots_.clear();

        // Orphan manual ledger (if any MANUAL blocks were ever allocated) so live objects reclaim lock-free!
        if (auto* ml = manual_ledger_.exchange(nullptr, std::memory_order_acq_rel)) {
            dct8::detail::orphan_manual_ledger(ml);
            dct8::detail::release_manual_ledger(ml);
        }
    }

    void update_bounds(std::uintptr_t lo, std::uintptr_t hi) noexcept {
        std::uintptr_t cur_min = min_addr_.load(std::memory_order_relaxed);
        while (lo < cur_min
               && !min_addr_.compare_exchange_weak(cur_min, lo, std::memory_order_release, std::memory_order_relaxed)) {
        }
        std::uintptr_t cur_max = max_addr_.load(std::memory_order_relaxed);
        while (hi > cur_max
               && !max_addr_.compare_exchange_weak(cur_max, hi, std::memory_order_release, std::memory_order_relaxed)) {
        }
    }

    MarkContext make_mark_ctx(std::uint8_t               live_epoch,
                              bool                       minor_gc,
                              bool                       pin_blocks,
                              bool                       single_worker,
                              HeapAttachment*            filter_eden,
                              dct8::detail::InternalVec<BlockMeta*>*   local_q,
                              dct8::detail::InternalVec<BlockMeta*>*   tier3_q,
                              dct8::detail::InternalVec<ChunkHeader*>* large_q) const noexcept {
        const std::uintptr_t lo = min_addr_.load(std::memory_order_acquire);
        const std::uintptr_t hi = max_addr_.load(std::memory_order_acquire);
        MarkContext ctx{};
        ctx.heap_id         = heap_id_;
        ctx.min_addr        = (hi > lo) ? lo : 0U;
        ctx.addr_span       = (hi > lo) ? (hi - lo) : 0U;
        ctx.chunk_bitmap        = dct8::detail::global_chunk_bitmap();
        ctx.continuation_bitmap = dct8::detail::global_continuation_bitmap();
        ctx.live_epoch          = live_epoch;
        ctx.minor_gc        = minor_gc;
        ctx.pin_blocks      = pin_blocks;
        ctx.single_worker   = single_worker;
        ctx.has_large_spans = has_large_spans_.load(std::memory_order_acquire);
        ctx.filter_eden     = filter_eden;
        ctx.local_q         = local_q;
        ctx.tier3_q         = tier3_q;
        ctx.large_q         = large_q;
        return ctx;
    }

    static void run_all_allocated_finalizers(BlockMeta* m) noexcept {
        const std::size_t M       = m->bitmap_words;
        const std::size_t bstride = m->byte_stride;
        for (std::size_t i = 0; i < M; ++i) {
            std::uint64_t bits = m->alloc_bits[i];
            while (bits != 0ULL) {
                const std::size_t b = static_cast<std::size_t>(std::countr_zero(bits));
                bits &= (bits - 1ULL);
                m->finalize_fn(reinterpret_cast<void*>(m->block_addr + ((i << 6) + b) * bstride));
            }
        }
    }

    static void run_dead_block_finalizers(BlockMeta* m, std::uint8_t live_epoch) noexcept {
        if (!m->finalize_fn || m->needs_finalize.load(std::memory_order_acquire) == 0U) return;
        const std::size_t M       = m->bitmap_words;
        const std::size_t bstride = m->byte_stride;
        const bool        untouched = (m->touched_epoch.load(std::memory_order_relaxed) != live_epoch);
        for (std::size_t i = 0; i < M; ++i) {
            const std::uint64_t marked = untouched ? 0ULL : m->mark_bits[i].load(std::memory_order_relaxed);
            std::uint64_t       dead   = m->alloc_bits[i] & ~marked;
            while (dead != 0ULL) {
                const std::size_t b = static_cast<std::size_t>(std::countr_zero(dead));
                dead &= (dead - 1ULL);
                m->finalize_fn(reinterpret_cast<void*>(m->block_addr + ((i << 6) + b) * bstride));
            }
        }
    }

    const TypeDesc* find_type(dct8_type_id tid) const noexcept {
        if ((tid & dct8::detail::kInternalTypeBit) != 0U) {
            const std::size_t idx = static_cast<std::size_t>(tid & ~dct8::detail::kInternalTypeBit);
            return (idx < internal_types_.size()) ? &internal_types_[idx] : nullptr;
        }
        return (tid < types_.size()) ? &types_[tid] : nullptr;
    }

    dct8_type_handle register_type(const dct8_type_meta* meta) noexcept {
        constexpr dct8_type_handle kInvalid{DCT8_INVALID_TYPE, DCT8_NO_HOT_BIN, 0};
        if (!meta) return kInvalid;
        if (meta->reclaim_mode > DCT8_RECLAIM_MANUAL) return kInvalid;
        if (meta->scan_kind > DCT8_SCAN_CALLBACK) return kInvalid;
        if (meta->align != 0 && ((meta->align & (meta->align - 1U)) != 0 || meta->align > 32768U)) {
            return kInvalid;
        }
        // Mutually exclusive reclaim_mode validation
        if (meta->reclaim_mode == DCT8_RECLAIM_MANUAL) {
            if (meta->finalize_fn != nullptr || meta->trace_fn != nullptr) return kInvalid;
        } else if (meta->reclaim_mode == DCT8_RECLAIM_TRACED_LAZY_FIN) {
            if (meta->finalize_fn == nullptr) return kInvalid;
        }
        // scan_kind validation
        if (meta->scan_kind == DCT8_SCAN_CALLBACK) {
            if (meta->trace_fn == nullptr) return kInvalid;
        } else if (meta->trace_fn != nullptr) {
            return kInvalid;
        }
        if (meta->scan_kind == DCT8_SCAN_CONTIGUOUS_RANGE) {
            if (meta->scan.range.count_offset != 0xFFFFU
                && meta->scan.range.count_bytes != 4U
                && meta->scan.range.count_bytes != 8U) {
                return kInvalid;
            }
            if (meta->byte_size > 0 && meta->scan.range.start_offset > meta->byte_size) return kInvalid;
        } else if (meta->scan_kind == DCT8_SCAN_TAGGED_SLOTS) {
            const std::uint8_t bps = meta->scan.tagged.bits_per_slot;
            if (bps != 1U && bps != 2U && bps != 4U) return kInvalid;
            if (static_cast<std::size_t>(meta->scan.tagged.max_slots) * bps > 64U) return kInvalid;
            if (meta->scan.tagged.ptr_tag >= (1U << bps)) return kInvalid;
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
                stride = (ci >= 0) ? dct8::detail::kMediumSizeClasses[static_cast<std::size_t>(ci)]
                                   : static_cast<std::uint32_t>(raw);
            } else {
                stride = static_cast<std::uint32_t>(raw);
            }
        }

        const bool want_hot = (meta->flags & DCT8_TYPE_HOT_BIN) != 0U;
        if (want_hot && (meta->byte_size == 0 || stride > dct8::detail::kMaxSmallSize)) {
            return kInvalid;
        }

        std::lock_guard<std::mutex> tlk(type_mtx_);
        if (types_.size() >= static_cast<std::size_t>(dct8::detail::kInternalTypeBit)) return kInvalid;
        std::uint16_t hot_bin = DCT8_NO_HOT_BIN;
        if (want_hot) {
            if (next_hot_bin_ >= DCT8_HOT_BIN_COUNT) return kInvalid;
            hot_bin = next_hot_bin_++;
        }

        TypeDesc td{};
        td.type_id      = static_cast<dct8_type_id>(types_.size());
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
        {
            std::lock_guard<std::mutex> blk_lk(block_mtx_);
            recyclable_by_type_.emplace_back();
        }
        return {td.type_id, td.hot_bin, td.stride_bytes};
    }

    // Internal C++ Layer-2 type memoization (kept separate from deterministic Layer-1 type IDs)
    dct8_type_id get_or_register_cpp_type(std::uint32_t    stride_bytes,
                                          std::uint16_t    align,
                                          std::uint8_t     scan_kind,
                                          std::uint64_t    ptr_mask,
                                          dct8_finalize_fn finalize_fn,
                                          dct8_trace_fn    trace_fn) noexcept {
        std::lock_guard<std::mutex> tlk(type_mtx_);
        for (const auto& k : cpp_type_cache_) {
            if (k.stride_bytes == stride_bytes && k.align == align && k.scan_kind == scan_kind
                && k.ptr_mask == ptr_mask && k.finalize_fn == finalize_fn && k.trace_fn == trace_fn) {
                return k.type_id;
            }
        }
        const dct8_type_id tid = static_cast<dct8_type_id>(dct8::detail::kInternalTypeBit | internal_types_.size());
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
        {
            std::lock_guard<std::mutex> blk_lk(block_mtx_);
            recyclable_by_internal_type_.emplace_back();
        }
        cpp_type_cache_.push_back({stride_bytes, align, scan_kind, ptr_mask, finalize_fn, trace_fn, tid});
        return tid;
    }

    dct8::detail::InternalVec<BlockMeta*>& type_recyclable_vec_locked(dct8_type_id tid) noexcept {
        if ((tid & dct8::detail::kInternalTypeBit) != 0U) {
            return recyclable_by_internal_type_[tid & ~dct8::detail::kInternalTypeBit];
        }
        return recyclable_by_type_[tid];
    }

    // ------------------------------------------------------------------------
    // Write-Watch & Card-Table Helpers
    // ------------------------------------------------------------------------
    static void batch_mprotect_blocks(dct8::detail::InternalVec<BlockMeta*>& blks,
                                      bool                                   writable,
                                      dct8::detail::WpBlockState             new_state) noexcept {
        if (blks.empty()) return;
        if (blks.size() > 1) {
            std::sort(blks.begin(), blks.end(),
                      [](const BlockMeta* a, const BlockMeta* b) { return a->block_addr < b->block_addr; });
        }
        std::size_t i = 0;
        while (i < blks.size()) {
            const std::uintptr_t run_start = blks[i]->block_addr;
            std::uintptr_t       run_end   = run_start + dct8::detail::kBlockSize;
            blks[i]->wp_state.store(new_state, std::memory_order_release);
            ++i;
            while (i < blks.size() && blks[i]->block_addr == run_end) {
                blks[i]->wp_state.store(new_state, std::memory_order_release);
                run_end += dct8::detail::kBlockSize;
                ++i;
            }
            dct8::detail::os_vm_protect(reinterpret_cast<void*>(run_start), run_end - run_start, writable);
        }
    }

    void unprotect_all_mature_locked() noexcept {
        if (cfg_.barrier_mode == DCT8_BARRIER_WRITE_WATCH) {
            dct8::detail::InternalVec<BlockMeta*> clean_list;
            for (BlockMeta* m : mature_blocks_) {
                if (m->wp_state.load(std::memory_order_relaxed) == dct8::detail::kWpMatureClean) {
                    clean_list.push_back(m);
                } else {
                    m->wp_state.store(dct8::detail::kWpNursery, std::memory_order_relaxed);
                }
            }
            batch_mprotect_blocks(clean_list, /*writable=*/true, dct8::detail::kWpNursery);
            for (BlockMeta* sp : tier3_spans_) {
                if (sp->wp_state.load(std::memory_order_relaxed) == dct8::detail::kWpMatureClean) {
                    dct8::detail::os_vm_protect(reinterpret_cast<void*>(sp->block_addr),
                                                sp->span_blocks * dct8::detail::kBlockSize, /*writable=*/true);
                }
                for (std::size_t k = 0; k < sp->span_blocks; ++k) {
                    sp[k].wp_state.store(dct8::detail::kWpNursery, std::memory_order_relaxed);
                }
            }
            for (ChunkHeader* ch : large_spans_) {
                if (ch->large_wp_state.load(std::memory_order_relaxed) == dct8::detail::kWpMatureClean) {
                    const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(ch) & ~dct8::detail::kChunkMask;
                    dct8::detail::os_vm_protect(reinterpret_cast<void*>(base + dct8::detail::kChunkHeaderBytes),
                                                ch->mmap_bytes - dct8::detail::kChunkHeaderBytes, /*writable=*/true);
                }
                ch->large_wp_state.store(dct8::detail::kWpNursery, std::memory_order_relaxed);
            }
        } else {
            for (BlockMeta* m : mature_blocks_) {
                m->wp_state.store(dct8::detail::kWpNursery, std::memory_order_relaxed);
            }
            for (BlockMeta* sp : tier3_spans_) {
                sp->wp_state.store(dct8::detail::kWpNursery, std::memory_order_relaxed);
            }
            for (ChunkHeader* ch : large_spans_) {
                ch->large_wp_state.store(dct8::detail::kWpNursery, std::memory_order_relaxed);
            }
        }
        mature_blocks_.clear();
        dct8::detail::g_wp_tripped_hints[heap_id_ & (dct8::detail::kWpHintBuckets - 1U)].store(
            0U, std::memory_order_relaxed);
    }

    // ------------------------------------------------------------------------
    // Off-Heap Roots & Walkers
    // ------------------------------------------------------------------------
    void note_root_mutation(std::uintptr_t ptr_val) noexcept {
        if (ptr_val == 0) return;
        if (active_threads_.load(std::memory_order_acquire) > 1) {
            shared_roots_dirty_.store(true, std::memory_order_release);
        } else {
            needs_root_seal_.store(true, std::memory_order_release);
        }
    }

    std::uintptr_t* alloc_root_slot(std::uintptr_t init_val) noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        has_persistent_roots_.store(true, std::memory_order_relaxed);
        live_roots_.fetch_add(1U, std::memory_order_relaxed);
        if (init_val != 0) {
            if (active_threads_.load(std::memory_order_relaxed) > 1) {
                shared_roots_dirty_.store(true, std::memory_order_release);
            } else {
                needs_root_seal_.store(true, std::memory_order_release);
            }
        }
        std::uintptr_t* slot = nullptr;
        if (!free_root_slots_.empty()) {
            slot = free_root_slots_.back();
            free_root_slots_.pop_back();
        } else {
            if (root_slabs_.empty() || root_slab_pos_ >= 4096U) {
                auto* slab = static_cast<std::uintptr_t*>(std::calloc(4096U, sizeof(std::uintptr_t)));
                if (!slab) std::abort();
                root_slabs_.push_back(slab);
                root_slab_pos_ = 0;
            }
            slot = &root_slabs_.back()[root_slab_pos_++];
        }
        *slot = init_val;
        return slot;
    }

    void free_root_slot(std::uintptr_t* slot) noexcept {
        if (!slot) return;
        std::lock_guard<std::mutex> lk(mtx_);
        *slot = 0;
        free_root_slots_.push_back(slot);
        live_roots_.fetch_sub(1U, std::memory_order_relaxed);
    }

    void set_root_slot(std::uintptr_t* slot, std::uintptr_t new_ptr) noexcept {
        if (!slot) return;
        *slot = new_ptr;
        if (new_ptr != 0) note_root_mutation(new_ptr);
    }

    std::uint32_t add_root_walker(dct8_root_walker_fn fn, void* ctx) noexcept {
        if (!fn) return 0;
        std::lock_guard<std::mutex> lk(mtx_);
        has_persistent_roots_.store(true, std::memory_order_release);
        shared_roots_dirty_.store(true, std::memory_order_release);
        const std::uint32_t id = next_walker_id_++;
        root_walkers_.push_back({id, fn, ctx});
        return id;
    }

    void remove_root_walker(std::uint32_t walker_id) noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        for (std::size_t i = 0; i < root_walkers_.size(); ++i) {
            if (root_walkers_[i].id == walker_id) {
                root_walkers_[i] = root_walkers_.back();
                root_walkers_.pop_back();
                return;
            }
        }
    }

    // ------------------------------------------------------------------------
    // Thread Attach / Detach / Eden Helpers
    // ------------------------------------------------------------------------
    bool can_use_local_eden() const noexcept {
        if (shared_roots_dirty_.load(std::memory_order_acquire)
            || needs_root_seal_.load(std::memory_order_acquire)) {
            return false;
        }
        if (has_persistent_roots_.load(std::memory_order_acquire)) {
            if (cfg_.barrier_mode != DCT8_BARRIER_WRITE_WATCH) return false;
            if (dct8::detail::g_wp_tripped_hints[heap_id_ & (dct8::detail::kWpHintBuckets - 1U)].load(
                    std::memory_order_acquire)
                != 0U) {
                return false;
            }
        }
        return true;
    }

    void broadcast_safepoint_flag(std::uint32_t val) noexcept {
        for (HeapAttachment* s = slots_head_.load(std::memory_order_acquire); s != nullptr; s = s->next_slot) {
            if (s->active.load(std::memory_order_acquire)) {
                if (ThreadSlot* t = __atomic_load_n(&s->tls, __ATOMIC_ACQUIRE)) {
                    __atomic_store_n(&t->hot.safepoint_flag, val, __ATOMIC_RELEASE);
                }
            }
        }
    }

    HeapAttachment* acquire_attachment(ThreadSlot& tls, const std::uintptr_t* sp_hi) noexcept {
        if (tls.last_heap_id == heap_id_ && tls.last_att != nullptr
            && !gc_in_progress_.load(std::memory_order_acquire)) {
            HeapAttachment* s        = tls.last_att;
            bool            expected = false;
            if (s->active.compare_exchange_strong(expected, true, std::memory_order_seq_cst)) {
                if (!gc_in_progress_.load(std::memory_order_seq_cst)) {
                    __atomic_store_n(&s->tls, &tls, __ATOMIC_RELEASE);
                    s->sp_hi = sp_hi;
                    s->safepoint_sp_lo.store(nullptr, std::memory_order_relaxed);
                    s->in_foreign.store(false, std::memory_order_relaxed);
                    s->in_gc_helper.store(false, std::memory_order_relaxed);
                    s->nesting = 1;
                    const std::size_t new_act = active_threads_.fetch_add(1U, std::memory_order_acq_rel) + 1U;
                    const auto&       topo    = dct8::detail::detected_cache_topology();
                    if (cfg_.eden_bytes == 0 && topo.is_heterogeneous) {
                        std::size_t cbase = 0, cmax = 0;
                        int         cid = -1;
                        dct8::detail::query_current_cpu_eden_targets(topo, new_act, cbase, cmax, cid);
                        if (cid != s->last_cpu_id) {
                            s->last_cpu_id        = cid;
                            s->eden_collect_bytes = std::min(resolved_collect_bytes_, cbase);
                        }
                    }
                    __atomic_store_n(&tls.hot.safepoint_flag,
                                     gc_requested_.load(std::memory_order_seq_cst) ? 1U : 0U, __ATOMIC_RELEASE);
                    return s;
                }
                s->active.store(false, std::memory_order_seq_cst);
                helper_arrivals_.fetch_add(1U, std::memory_order_seq_cst);
                ulock_notify_one(helper_arrivals_);
            }
        }

        std::unique_lock<std::mutex> lk(mtx_);
        if (gc_in_progress_.load(std::memory_order_seq_cst)) {
            parked_waiters_.fetch_add(1U, std::memory_order_seq_cst);
            cv_gc_done_.wait(lk, [&] { return !gc_in_progress_.load(std::memory_order_seq_cst); });
            parked_waiters_.fetch_sub(1U, std::memory_order_acq_rel);
        }

        HeapAttachment* chosen = nullptr;
        for (HeapAttachment* s = slots_head_.load(std::memory_order_acquire); s != nullptr; s = s->next_slot) {
            bool expected = false;
            if (s->active.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
                chosen = s;
                break;
            }
        }
        if (!chosen) {
            void* mem = nullptr;
            if (::posix_memalign(&mem, alignof(HeapAttachment), sizeof(HeapAttachment)) != 0) std::abort();
            chosen            = ::new (mem) HeapAttachment{};
            chosen->owner     = this;
            chosen->active.store(true, std::memory_order_relaxed);
            chosen->next_slot = slots_head_.load(std::memory_order_relaxed);
            slots_head_.store(chosen, std::memory_order_release);
            num_slots_.fetch_add(1U, std::memory_order_release);
        }
        __atomic_store_n(&chosen->tls, &tls, __ATOMIC_RELEASE);
        chosen->sp_hi = sp_hi;
        chosen->safepoint_sp_lo.store(nullptr, std::memory_order_relaxed);
        chosen->in_foreign.store(false, std::memory_order_relaxed);
        chosen->in_gc_helper.store(false, std::memory_order_relaxed);
        chosen->nesting = 1;

        const std::size_t new_act = active_threads_.fetch_add(1U, std::memory_order_acq_rel) + 1U;
        const auto&       topo    = dct8::detail::detected_cache_topology();
        if (cfg_.eden_bytes == 0) {
            std::size_t cbase = 0, cmax = 0;
            dct8::detail::query_current_cpu_eden_targets(topo, new_act, cbase, cmax, chosen->last_cpu_id);
            chosen->eden_collect_bytes = std::min(resolved_collect_bytes_, cbase);
        } else {
            chosen->last_cpu_id        = dct8::detail::query_current_cpu_id();
            chosen->eden_collect_bytes = resolved_eden_bytes_;
        }

        tls.last_heap_id = heap_id_;
        tls.last_att     = chosen;
        __atomic_store_n(&tls.hot.safepoint_flag, gc_requested_.load(std::memory_order_acquire) ? 1U : 0U,
                         __ATOMIC_RELEASE);
        return chosen;
    }

    void drain_slot_eden_to_global_locked(HeapAttachment* s) noexcept {
        s->local_credit_bytes = 0;
        s->eden_bytes         = 0;
        for (BlockMeta* m : s->eden_blocks) {
            m->eden_slot = nullptr;
            m->touched_epoch.store(0, std::memory_order_relaxed);
            if (m->capacity == 0) empty_blocks_.push_back(m);
            else nursery_blocks_.push_back(m);
        }
        s->eden_blocks.clear();
        for (std::size_t w = 1; w <= dct8::detail::kMaxSmallWords; ++w) {
            s->eden_rec_scan[w].clear();
            s->eden_rec_noscan[w].clear();
        }
        for (BlockMeta* sp : s->eden_tier3_spans) {
            sp->eden_slot = nullptr;
            sp->touched_epoch.store(0, std::memory_order_relaxed);
            tier3_spans_.push_back(sp);
        }
        s->eden_tier3_spans.clear();
        for (ChunkHeader* ch : s->eden_large_spans) {
            ch->large_eden_slot = nullptr;
            ch->large_marked_epoch.store(0, std::memory_order_relaxed);
            large_spans_.push_back(ch);
        }
        s->eden_large_spans.clear();

        for (BlockMeta* m : s->owned_free_any) {
            m->eden_slot = nullptr;
            m->capacity  = 0;
            empty_blocks_.push_back(m);
        }
        s->owned_free_any.clear();
        for (std::size_t w = 1; w <= dct8::detail::kMaxSmallWords; ++w) {
            for (BlockMeta* m : s->owned_free_by_w[w]) {
                m->eden_slot = nullptr;
                m->capacity  = 0;
                empty_blocks_.push_back(m);
            }
            s->owned_free_by_w[w].clear();
        }
    }

    void fast_reset_all_locked() noexcept {
        std::lock_guard<std::mutex> blk_lk(block_mtx_);
        unprotect_all_mature_locked();
        for (HeapAttachment* s = slots_head_.load(std::memory_order_relaxed); s != nullptr; s = s->next_slot) {
            for (BlockMeta* sp : s->eden_tier3_spans) dct8::detail::pool_free_blocks(sp, sp->span_blocks);
            s->eden_tier3_spans.clear();
            for (ChunkHeader* ch : s->eden_large_spans) dct8::detail::pool_free_large_span(ch);
            s->eden_large_spans.clear();
            s->clear_owned_free();
        }
        empty_blocks_.clear();
        nursery_blocks_.clear();
        for (std::size_t w = 1; w <= dct8::detail::kMaxSmallWords; ++w) {
            recyclable_untyped_[w].clear();
            recyclable_scan_[w].clear();
            recyclable_noscan_[w].clear();
        }
        for (auto& v : recyclable_by_type_) v.clear();
        for (auto& v : recyclable_by_internal_type_) v.clear();

        for (std::size_t i = all_blocks_.size(); i > 0; --i) {
            BlockMeta* m   = all_blocks_[i - 1U];
            m->capacity    = 0;
            m->eden_slot   = nullptr;
            m->live_slots  = 0;
            m->survive_age = 0;
            empty_blocks_.push_back(m);
        }
        for (BlockMeta* sp : tier3_spans_) dct8::detail::pool_free_blocks(sp, sp->span_blocks);
        tier3_spans_.clear();
        for (ChunkHeader* ch : large_spans_) dct8::detail::pool_free_large_span(ch);
        large_spans_.clear();
        has_large_spans_.store(false, std::memory_order_relaxed);
        bytes_since_gc_.store(0, std::memory_order_relaxed);
        traced_live_bytes_.store(0, std::memory_order_relaxed);
    }

    void seal_shared_roots_locked() noexcept {
        prep_parallel_collection_locked(1, /*force_major=*/true);
        run_parallel_mark_worker(0, 1);
        run_finalizers_before_sweep_locked();
        run_parallel_sweep_worker();
        finish_parallel_collection_locked();

        if (cfg_.barrier_mode == DCT8_BARRIER_NONE) {
            needs_root_seal_.store(false, std::memory_order_release);
            gc_requested_.store(false, std::memory_order_release);
            return;
        }

        std::lock_guard<std::mutex> blk_lk(block_mtx_);
        for (HeapAttachment* s = slots_head_.load(std::memory_order_relaxed); s != nullptr; s = s->next_slot) {
            drain_slot_eden_to_global_locked(s);
        }
        dct8::detail::InternalVec<BlockMeta*> to_prot;
        for (BlockMeta* m : nursery_blocks_) {
            if (m->capacity > 0 && m->live_slots > 0) {
                m->eden_slot = nullptr;
                mature_blocks_.push_back(m);
                if (m->is_noscan == 0U) {
                    if (cfg_.barrier_mode == DCT8_BARRIER_WRITE_WATCH) {
                        to_prot.push_back(m);
                    } else {
                        dct8::detail::simd_clear_block_cards(dct8::detail::block_cards_ptr(m));
                        m->wp_state.store(dct8::detail::kWpMatureClean, std::memory_order_release);
                    }
                } else {
                    m->wp_state.store(dct8::detail::kWpMatureNoScan, std::memory_order_relaxed);
                }
            } else {
                m->capacity = 0;
                empty_blocks_.push_back(m);
            }
        }
        nursery_blocks_.clear();
        for (std::size_t w = 1; w <= dct8::detail::kMaxSmallWords; ++w) {
            recyclable_untyped_[w].clear();
            recyclable_scan_[w].clear();
            recyclable_noscan_[w].clear();
        }
        for (auto& v : recyclable_by_type_) v.clear();
        for (auto& v : recyclable_by_internal_type_) v.clear();

        for (BlockMeta* m : mature_blocks_) {
            m->eden_slot = nullptr;
            if (m->is_noscan == 0U
                && m->wp_state.load(std::memory_order_relaxed) != dct8::detail::kWpMatureClean) {
                if (cfg_.barrier_mode == DCT8_BARRIER_WRITE_WATCH) {
                    to_prot.push_back(m);
                } else {
                    dct8::detail::simd_clear_block_cards(dct8::detail::block_cards_ptr(m));
                    m->wp_state.store(dct8::detail::kWpMatureClean, std::memory_order_release);
                }
            }
        }
        if (cfg_.barrier_mode == DCT8_BARRIER_WRITE_WATCH) {
            batch_mprotect_blocks(to_prot, /*writable=*/false, dct8::detail::kWpMatureClean);
            for (BlockMeta* sp : tier3_spans_) {
                sp->eden_slot = nullptr;
                if (sp->is_noscan == 0U
                    && sp->wp_state.load(std::memory_order_relaxed) != dct8::detail::kWpMatureClean) {
                    for (std::size_t k = 0; k < sp->span_blocks; ++k) {
                        sp[k].wp_state.store(dct8::detail::kWpMatureClean, std::memory_order_release);
                    }
                    dct8::detail::os_vm_protect(reinterpret_cast<void*>(sp->block_addr),
                                                sp->span_blocks * dct8::detail::kBlockSize, /*writable=*/false);
                } else if (sp->is_noscan != 0U) {
                    sp->wp_state.store(dct8::detail::kWpMatureNoScan, std::memory_order_relaxed);
                }
            }
            for (ChunkHeader* ch : large_spans_) {
                ch->large_eden_slot = nullptr;
                if (ch->large_is_noscan == 0U
                    && ch->large_wp_state.load(std::memory_order_relaxed) != dct8::detail::kWpMatureClean) {
                    ch->large_wp_state.store(dct8::detail::kWpMatureClean, std::memory_order_release);
                    const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(ch) & ~dct8::detail::kChunkMask;
                    dct8::detail::os_vm_protect(reinterpret_cast<void*>(base + dct8::detail::kChunkHeaderBytes),
                                                ch->mmap_bytes - dct8::detail::kChunkHeaderBytes, /*writable=*/false);
                } else if (ch->large_is_noscan != 0U) {
                    ch->large_wp_state.store(dct8::detail::kWpMatureNoScan, std::memory_order_relaxed);
                }
            }
        } else if (cfg_.barrier_mode == DCT8_BARRIER_CARD_TABLE) {
            for (BlockMeta* sp : tier3_spans_) {
                sp->eden_slot = nullptr;
                if (sp->is_noscan == 0U) {
                    for (std::size_t k = 0; k < sp->span_blocks; ++k) {
                        dct8::detail::simd_clear_block_cards(dct8::detail::block_cards_ptr(sp + k));
                    }
                    sp->wp_state.store(dct8::detail::kWpMatureClean, std::memory_order_release);
                } else {
                    sp->wp_state.store(dct8::detail::kWpMatureNoScan, std::memory_order_relaxed);
                }
            }
            constexpr std::size_t kDefLargeCard = dct8::detail::kChunkHeaderBytes >> dct8::detail::kCardShift;
            for (ChunkHeader* ch : large_spans_) {
                ch->large_eden_slot = nullptr;
                if (ch->large_is_noscan == 0U) {
                    auto* cl = dct8::detail::chunk_layout_from_addr(reinterpret_cast<std::uintptr_t>(ch));
                    __atomic_store_n(&cl->cards[dct8::detail::large_span_head_card_idx(ch)],
                                     static_cast<std::uint8_t>(0U), __ATOMIC_RELAXED);
                    __atomic_store_n(&cl->cards[kDefLargeCard], static_cast<std::uint8_t>(0U), __ATOMIC_RELAXED);
                    ch->large_wp_state.store(dct8::detail::kWpMatureClean, std::memory_order_release);
                } else {
                    ch->large_wp_state.store(dct8::detail::kWpMatureNoScan, std::memory_order_relaxed);
                }
            }
        }
        needs_root_seal_.store(false, std::memory_order_release);
        gc_requested_.store(false, std::memory_order_release);
    }

    void release_attachment(ThreadSlot& tls, HeapAttachment* slot) noexcept {
        tls.active_heap = nullptr;
        tls.active_att  = nullptr;
        __atomic_store_n(&tls.hot.safepoint_flag, 0U, __ATOMIC_RELEASE);

        std::unique_lock<std::mutex> lk(mtx_);
        if (!has_persistent_roots_.load(std::memory_order_relaxed)
            && live_roots_.load(std::memory_order_relaxed) == 0
            && root_walkers_.empty()
            && active_finalizable_blocks_.load(std::memory_order_relaxed) == 0
            && manual_blocks_ever_.load(std::memory_order_relaxed) == 0
            && !gc_requested_.load(std::memory_order_relaxed)
            && !gc_in_progress_.load(std::memory_order_relaxed)
            && num_slots_.load(std::memory_order_relaxed) == 1
            && active_threads_.load(std::memory_order_relaxed) == 1
            && mature_blocks_.empty()
            && tier3_spans_.empty()
            && large_spans_.empty()
            && slot->eden_tier3_spans.empty()
            && slot->eden_large_spans.empty()) {
            // O(blocks) ephemeral fast-reset (zero tracing, preserves L2-warm per-stride LIFO blocks!)
            tls.drop_all_traced_bins_fast();
            slot->clear_owned_free();
            empty_blocks_.clear();
            nursery_blocks_.clear();
            for (std::size_t i = all_blocks_.size(); i > 0; --i) {
                BlockMeta*         m      = all_blocks_[i - 1U];
                const std::uint16_t prev_w = m->word_stride;
                m->capacity               = 0;
                m->eden_slot              = nullptr;
                m->owner_slot             = slot;
                if (prev_w >= 2 && prev_w <= dct8::detail::kMaxSmallWords) {
                    slot->owned_free_by_w[prev_w].push_back(m);
                } else {
                    slot->owned_free_any.push_back(m);
                }
            }
            bytes_since_gc_.store(0, std::memory_order_relaxed);
            traced_live_bytes_.store(0, std::memory_order_relaxed);
            slot->nesting = 0;
            __atomic_store_n(&slot->tls, static_cast<ThreadSlot*>(nullptr), __ATOMIC_RELEASE);
            active_threads_.fetch_sub(1U, std::memory_order_release);
            slot->active.store(false, std::memory_order_release);
            return;
        }

        lk.unlock();
        tls.trim_all_bins(/*orphan_manual=*/false);
        lk.lock();
        if (slot->local_credit_bytes > 0) {
            bytes_since_gc_.fetch_add(slot->local_credit_bytes, std::memory_order_relaxed);
            slot->local_credit_bytes = 0;
        }
        {
            std::lock_guard<std::mutex> blk_lk(block_mtx_);
            drain_slot_eden_to_global_locked(slot);
        }
        slot->nesting = 0;
        __atomic_store_n(&slot->tls, static_cast<ThreadSlot*>(nullptr), __ATOMIC_RELEASE);
        const std::size_t rem = active_threads_.fetch_sub(1U, std::memory_order_acq_rel) - 1U;
        slot->active.store(false, std::memory_order_seq_cst);

        if (gc_requested_.load(std::memory_order_seq_cst) || gc_in_progress_.load(std::memory_order_seq_cst)) {
            helper_arrivals_.fetch_add(1U, std::memory_order_seq_cst);
            ulock_notify_one(helper_arrivals_);
        } else if (rem == 0) {
            if (!has_persistent_roots_.load(std::memory_order_relaxed)
                && live_roots_.load(std::memory_order_relaxed) == 0
                && root_walkers_.empty()
                && active_finalizable_blocks_.load(std::memory_order_relaxed) == 0) {
                fast_reset_all_locked();
            } else if (needs_root_seal_.load(std::memory_order_acquire)
                       && !shared_roots_dirty_.load(std::memory_order_acquire)
                       && cfg_.barrier_mode != DCT8_BARRIER_NONE
                       && dct8::detail::g_wp_tripped_hints[heap_id_ & (dct8::detail::kWpHintBuckets - 1U)].load(
                              std::memory_order_acquire)
                              == 0U) {
                seal_shared_roots_locked();
            }
        }
    }

    // ------------------------------------------------------------------------
    // Thread-Local Lock-Free Eden Collection
    // ------------------------------------------------------------------------
    DCT8_NOINLINE void collect_thread_local_eden(ThreadSlot& tls, HeapAttachment* slot) noexcept {
        tls.in_gc_internal = true;
        tls.trim_all_bins(/*orphan_manual=*/false);

        (void)_setjmp(slot->reg_snapshot);
        std::uintptr_t sp_marker = 0;
        asm volatile("" : "+m"(sp_marker));

        if (!can_use_local_eden() || gc_requested_.load(std::memory_order_acquire)) {
            if (slot->eden_bytes > 0) {
                const std::size_t b   = std::exchange(slot->eden_bytes, 0);
                const std::size_t cur = bytes_since_gc_.fetch_add(b, std::memory_order_relaxed) + b;
                if (cur >= effective_collect_bytes_.load(std::memory_order_relaxed)) {
                    gc_requested_.store(true, std::memory_order_release);
                    broadcast_safepoint_flag(1U);
                }
            }
            if (gc_requested_.load(std::memory_order_acquire)) {
                safepoint_and_collect(slot, &sp_marker);
            }
            tls.in_gc_internal = false;
            return;
        }

        const std::uint64_t t0      = dct8::detail::now_ns();
        std::uint8_t        next_ep = slot->eden_epoch;
        if (next_ep >= 254U) {
            next_ep = 1U;
            for (BlockMeta* m : slot->eden_blocks) m->touched_epoch.store(0, std::memory_order_relaxed);
            for (BlockMeta* sp : slot->eden_tier3_spans) sp->touched_epoch.store(0, std::memory_order_relaxed);
            for (ChunkHeader* ch : slot->eden_large_spans) ch->large_marked_epoch.store(0, std::memory_order_relaxed);
        } else {
            ++next_ep;
        }
        slot->eden_epoch = next_ep;
        slot->eden_bytes = 0;

        for (std::size_t w = 1; w <= dct8::detail::kMaxSmallWords; ++w) {
            slot->eden_rec_scan[w].clear();
            slot->eden_rec_noscan[w].clear();
        }
        slot->eden_mark_q.clear();
        slot->eden_tier3_q.clear();
        slot->eden_large_q.clear();

        MarkContext root_ctx = make_mark_ctx(next_ep, /*minor_gc=*/false, /*pin_blocks=*/true,
                                             /*single_worker=*/true, slot, &slot->eden_mark_q,
                                             &slot->eden_tier3_q, &slot->eden_large_q);
        MarkContext obj_ctx  = root_ctx;
        obj_ctx.pin_blocks   = false;

        const auto* jb_lo = reinterpret_cast<const std::uintptr_t*>(&slot->reg_snapshot);
        const auto* jb_hi = jb_lo + (sizeof(jmp_buf) / sizeof(std::uintptr_t));
        dct8::detail::simd_scan_raw_range(root_ctx, jb_lo, jb_hi);
        if (&sp_marker < slot->sp_hi) {
            dct8::detail::simd_scan_raw_range(root_ctx, &sp_marker, slot->sp_hi);
        }

        while (!slot->eden_mark_q.empty() || !slot->eden_tier3_q.empty() || !slot->eden_large_q.empty()) {
            while (!slot->eden_large_q.empty()) {
                ChunkHeader* ch = slot->eden_large_q.back();
                slot->eden_large_q.pop_back();
                dct8::detail::simd_scan_object_payload(obj_ctx, ch->large_payload_addr, ch->large_payload_bytes,
                                                       ch->large_scan_kind, ch->large_ptr_mask, ch->large_scan_aux,
                                                       ch->large_trace_fn);
            }
            while (!slot->eden_tier3_q.empty()) {
                BlockMeta* sp = slot->eden_tier3_q.back();
                slot->eden_tier3_q.pop_back();
                dct8::detail::simd_scan_object_payload(obj_ctx, sp->block_addr + sp->span_payload_offset,
                                                       sp->span_payload_bytes, sp->scan_kind, sp->slot_ptr_mask,
                                                       sp->scan_aux, sp->trace_fn);
            }
            if (!slot->eden_mark_q.empty()) {
                BlockMeta* m = slot->eden_mark_q.back();
                slot->eden_mark_q.pop_back();
                dct8::detail::simd_scan_stride_wavefront(obj_ctx, m);
            }
        }

        // Run dead finalizers on Eden blocks BEFORE sweeping!
        std::size_t fin_blocks_seen = 0;
        for (BlockMeta* m : slot->eden_blocks) {
            if (m->finalize_fn != nullptr && m->needs_finalize.load(std::memory_order_acquire) != 0U) {
                ++fin_blocks_seen;
                run_dead_block_finalizers(m, next_ep);
            }
        }
        for (BlockMeta* sp : slot->eden_tier3_spans) {
            if (sp->touched_epoch.load(std::memory_order_relaxed) != next_ep && sp->finalize_fn != nullptr
                && sp->needs_finalize.load(std::memory_order_acquire) != 0U) {
                sp->finalize_fn(reinterpret_cast<void*>(sp->block_addr + sp->span_payload_offset));
            }
        }
        for (ChunkHeader* ch : slot->eden_large_spans) {
            if (ch->large_marked_epoch.load(std::memory_order_relaxed) != next_ep && ch->large_finalize_fn != nullptr
                && ch->large_needs_finalize.load(std::memory_order_acquire) != 0U) {
                ch->large_finalize_fn(reinterpret_cast<void*>(ch->large_payload_addr));
            }
        }

        // Sweep Eden blocks back into L2-warm owned_free_by_w!
        std::size_t e_write    = 0;
        std::size_t live_bytes = 0;
        for (std::size_t i = 0; i < slot->eden_blocks.size(); ++i) {
            BlockMeta* m          = slot->eden_blocks[i];
            const bool was_pinned = m->pinned.load(std::memory_order_relaxed) != 0U
                                        ? (m->pinned.exchange(0U, std::memory_order_relaxed) != 0U)
                                        : false;
            if (m->capacity == 0 || m->touched_epoch.load(std::memory_order_relaxed) != next_ep) {
                if (m->finalize_fn != nullptr) {
                    active_finalizable_blocks_.fetch_sub(1U, std::memory_order_relaxed);
                    m->finalize_fn = nullptr;
                }
                const std::uint16_t pw = m->word_stride;
                m->live_slots          = 0;
                m->survive_age         = 0;
                m->capacity            = 0;
                m->eden_slot           = nullptr;
                if (pw >= 2 && pw <= dct8::detail::kMaxSmallWords) slot->owned_free_by_w[pw].push_back(m);
                else slot->owned_free_any.push_back(m);
                continue;
            }
            const std::uint16_t live = dct8::detail::simd_sweep_block(m, /*run_finalizers=*/false);
            if (live == 0 && !was_pinned) {
                if (m->finalize_fn != nullptr) {
                    active_finalizable_blocks_.fetch_sub(1U, std::memory_order_relaxed);
                    m->finalize_fn = nullptr;
                }
                const std::uint16_t pw = m->word_stride;
                m->survive_age         = 0;
                m->capacity            = 0;
                m->eden_slot           = nullptr;
                if (pw >= 2 && pw <= dct8::detail::kMaxSmallWords) slot->owned_free_by_w[pw].push_back(m);
                else slot->owned_free_any.push_back(m);
                continue;
            }
            slot->eden_blocks[e_write++] = m;
            live_bytes += static_cast<std::size_t>(live) * m->byte_stride;
            if (live <= (m->capacity / 2U) && m->type_id == 0 && m->finalize_fn == nullptr
                && m->word_stride <= dct8::detail::kMaxSmallWords) {
                if (m->is_noscan != 0U) slot->eden_rec_noscan[m->word_stride].push_back(m);
                else slot->eden_rec_scan[m->word_stride].push_back(m);
            }
        }
        slot->eden_blocks.resize(e_write);

        std::size_t t3_write = 0;
        for (BlockMeta* sp : slot->eden_tier3_spans) {
            if (sp->touched_epoch.load(std::memory_order_relaxed) == next_ep) {
                slot->eden_tier3_spans[t3_write++] = sp;
                live_bytes += sp->span_payload_bytes;
            } else {
                if (sp->finalize_fn != nullptr) active_finalizable_blocks_.fetch_sub(1U, std::memory_order_relaxed);
                dct8::detail::pool_free_blocks(sp, sp->span_blocks);
            }
        }
        slot->eden_tier3_spans.resize(t3_write);

        std::size_t ls_write = 0;
        for (ChunkHeader* ch : slot->eden_large_spans) {
            if (ch->large_marked_epoch.load(std::memory_order_relaxed) == next_ep) {
                slot->eden_large_spans[ls_write++] = ch;
                live_bytes += ch->large_payload_bytes;
            } else {
                if (ch->large_finalize_fn != nullptr) {
                    active_finalizable_blocks_.fetch_sub(1U, std::memory_order_relaxed);
                }
                dct8::detail::pool_free_large_span(ch);
            }
        }
        slot->eden_large_spans.resize(ls_write);

        traced_live_bytes_.store(live_bytes, std::memory_order_relaxed);

        const auto&       topo      = dct8::detail::detected_cache_topology();
        const std::size_t cur_act   = active_threads_.load(std::memory_order_relaxed);
        std::size_t       core_base = resolved_eden_bytes_;
        std::size_t       core_max  = topo.max_eden_bytes;
        if (cfg_.eden_bytes == 0) {
            dct8::detail::query_current_cpu_eden_targets(topo, cur_act, core_base, core_max, slot->last_cpu_id);
        }
        const std::size_t base_eden = (fin_blocks_seen >= 8) ? topo.dtor_eden_bytes : core_base;
        const std::size_t min_eden  = std::min<std::size_t>(resolved_collect_bytes_, base_eden);
        const std::size_t max_eden  = std::max<std::size_t>(min_eden, std::min<std::size_t>(resolved_collect_bytes_, core_max));
        const std::size_t mult      = (live_bytes >= (core_base >> 1)) ? 12UL : ((live_bytes >= (core_base >> 2)) ? 8UL : 5UL);
        slot->eden_collect_bytes    = std::clamp<std::size_t>(live_bytes * mult, min_eden, max_eden);

        const std::uint64_t pause = dct8::detail::now_ns() - t0;
        slot->eden_collections.fetch_add(1U, std::memory_order_relaxed);
        slot->eden_total_pause_ns.fetch_add(pause, std::memory_order_relaxed);
        slot->eden_last_pause_ns.store(pause, std::memory_order_relaxed);
        std::uint64_t prev_max = slot->eden_max_pause_ns.load(std::memory_order_relaxed);
        while (pause > prev_max
               && !slot->eden_max_pause_ns.compare_exchange_weak(prev_max, pause, std::memory_order_relaxed)) {
        }

        tls.in_gc_internal = false;
    }

    // ------------------------------------------------------------------------
    // Block Acquisition for Tier 1, Tier 2, Tier 3, and kLargeSpan
    // ------------------------------------------------------------------------
    void account_alloc_credit(HeapAttachment* slot, std::size_t credit, bool local_eden) noexcept {
        if (local_eden && slot) {
            slot->eden_bytes += credit;
            return;
        }
        constexpr std::size_t kCreditBatch = 8U * dct8::detail::kBlockSize;
        if (slot) {
            slot->local_credit_bytes += credit + std::exchange(slot->eden_bytes, 0);
            if (slot->local_credit_bytes < kCreditBatch) return;
            credit = std::exchange(slot->local_credit_bytes, 0);
        }
        const std::size_t cur_b = bytes_since_gc_.fetch_add(credit, std::memory_order_relaxed) + credit;
        if (cur_b >= effective_collect_bytes_.load(std::memory_order_relaxed)) {
            gc_requested_.store(true, std::memory_order_release);
            broadcast_safepoint_flag(1U);
        }
    }

    BlockMeta* acquire_traced_stride_block(HeapAttachment*  slot,
                                           std::uint16_t    bstride,
                                           dct8_type_id     type_id,
                                           std::uint8_t     reclaim_mode,
                                           std::uint8_t     scan_kind,
                                           std::uint64_t    ptr_mask,
                                           std::uint64_t    scan_aux,
                                           dct8_trace_fn    trace_fn,
                                           dct8_finalize_fn finalize_fn,
                                           bool&            is_recycled_out) noexcept {
        is_recycled_out             = false;
        const std::uint16_t w       = static_cast<std::uint16_t>(bstride >> 3);
        const bool          is_small = (w <= dct8::detail::kMaxSmallWords);
        const bool          is_noscan = (scan_kind == DCT8_SCAN_POINTER_FREE)
                                        || (scan_kind == DCT8_SCAN_BITMAP64 && ptr_mask == 0ULL);
        const bool          local_eden = (slot != nullptr) && can_use_local_eden();

        const std::uint64_t want_tag =
            (type_id == 0 && finalize_fn == nullptr && scan_kind != DCT8_SCAN_CALLBACK
             && scan_kind != DCT8_SCAN_CONTIGUOUS_RANGE && scan_kind != DCT8_SCAN_TAGGED_SLOTS)
                ? ((static_cast<std::uint64_t>(heap_id_) << 20) | (static_cast<std::uint64_t>(w) << 4)
                   | (is_noscan ? 2ULL : 1ULL))
                : 0ULL;

        auto prep_empty = [&](BlockMeta* m) noexcept {
            m->owner_slot = slot;
            m->eden_slot  = local_eden ? slot : nullptr;
            if (want_tag != 0ULL && m->fast_full_tag == want_tag && m->slot_ptr_mask == (is_noscan ? 0ULL : ptr_mask)
                && m->scan_kind == scan_kind) {
                m->capacity    = static_cast<std::uint16_t>(dct8::detail::kBlockSize / bstride);
                m->is_recycled = 0;
                m->survive_age = 0;
                m->live_slots  = 0;
                m->search_word = 0;
                m->pinned.store(0, std::memory_order_relaxed);
            } else {
                dct8::detail::configure_stride_block(m, heap_id_, bstride, type_id, reclaim_mode, scan_kind, ptr_mask,
                                                     scan_aux, trace_fn, finalize_fn, nullptr);
                m->fast_full_tag = 0;
            }
            if (finalize_fn != nullptr) {
                active_finalizable_blocks_.fetch_add(1U, std::memory_order_relaxed);
            }
        };

        // 1. Thread-local L2-warm owned free list (zero lock!)
        if (slot) {
            if (is_small && !slot->owned_free_by_w[w].empty()) {
                BlockMeta* m = slot->owned_free_by_w[w].back();
                slot->owned_free_by_w[w].pop_back();
                prep_empty(m);
                if (local_eden) slot->eden_blocks.push_back(m);
                account_alloc_credit(slot, dct8::detail::kBlockSize, local_eden);
                return m;
            }
            if (local_eden && is_small && type_id == 0 && finalize_fn == nullptr) {
                auto& lrec = is_noscan ? slot->eden_rec_noscan[w] : slot->eden_rec_scan[w];
                for (std::size_t i = lrec.size(); i > 0; --i) {
                    BlockMeta* cand = lrec[i - 1U];
                    if (is_noscan || (cand->scan_kind == scan_kind && cand->slot_ptr_mask == ptr_mask)) {
                        lrec[i - 1U] = lrec.back();
                        lrec.pop_back();
                        is_recycled_out = true;
                        account_alloc_credit(slot, dct8::detail::kBlockSize >> 1, local_eden);
                        return cand;
                    }
                }
            }
            if (!slot->owned_free_any.empty()) {
                BlockMeta* m = slot->owned_free_any.back();
                slot->owned_free_any.pop_back();
                prep_empty(m);
                if (local_eden) slot->eden_blocks.push_back(m);
                account_alloc_credit(slot, dct8::detail::kBlockSize, local_eden);
                return m;
            }
            for (std::size_t ow = dct8::detail::kMaxSmallWords; ow >= 2; --ow) {
                if (!slot->owned_free_by_w[ow].empty()) {
                    BlockMeta* m = slot->owned_free_by_w[ow].back();
                    slot->owned_free_by_w[ow].pop_back();
                    prep_empty(m);
                    if (local_eden) slot->eden_blocks.push_back(m);
                    account_alloc_credit(slot, dct8::detail::kBlockSize, local_eden);
                    return m;
                }
            }
        }

        // 2. Shared heap recyclable / empty pool
        BlockMeta*  chosen = nullptr;
        std::size_t credit = 0;
        {
            std::lock_guard<std::mutex> lk(block_mtx_);
            if (!local_eden) {
                if (type_id != 0) {
                    auto& tvec = type_recyclable_vec_locked(type_id);
                    for (std::size_t i = tvec.size(); i > 0; --i) {
                        if (tvec[i - 1U]->byte_stride == bstride) {
                            chosen        = tvec[i - 1U];
                            tvec[i - 1U]  = tvec.back();
                            tvec.pop_back();
                            chosen->survive_age = 0;
                            is_recycled_out     = true;
                            credit              = dct8::detail::kBlockSize >> 1;
                            break;
                        }
                    }
                } else if (is_small && finalize_fn == nullptr) {
                    if (is_noscan && !recyclable_noscan_[w].empty()) {
                        chosen = recyclable_noscan_[w].back();
                        recyclable_noscan_[w].pop_back();
                        chosen->survive_age = 0;
                        is_recycled_out     = true;
                        credit              = dct8::detail::kBlockSize >> 1;
                    } else if (scan_kind == DCT8_SCAN_CONSERVATIVE && !recyclable_untyped_[w].empty()) {
                        chosen = recyclable_untyped_[w].back();
                        recyclable_untyped_[w].pop_back();
                        chosen->survive_age = 0;
                        is_recycled_out     = true;
                        credit              = dct8::detail::kBlockSize >> 1;
                    } else if (!is_noscan && scan_kind == DCT8_SCAN_BITMAP64) {
                        auto& svec = recyclable_scan_[w];
                        for (std::size_t i = svec.size(); i > 0; --i) {
                            if (svec[i - 1U]->slot_ptr_mask == ptr_mask) {
                                chosen       = svec[i - 1U];
                                svec[i - 1U] = svec.back();
                                svec.pop_back();
                                chosen->survive_age = 0;
                                is_recycled_out     = true;
                                credit              = dct8::detail::kBlockSize >> 1;
                                break;
                            }
                        }
                    }
                }
            }
            if (!chosen && !empty_blocks_.empty()) {
                chosen = empty_blocks_.back();
                empty_blocks_.pop_back();
                if (!local_eden) nursery_blocks_.push_back(chosen);
                credit = dct8::detail::kBlockSize;
                if (slot) {
                    const std::size_t slot_eden =
                        slot->eden_collect_bytes > 0 ? slot->eden_collect_bytes : resolved_eden_bytes_;
                    const std::size_t min_keep   = active_threads_.load(std::memory_order_relaxed);
                    const std::size_t grab_limit = std::clamp<std::size_t>((slot_eden >> dct8::detail::kBlockShift) / 8U, 1U, 7U);
                    std::size_t       grabbed    = 0;
                    while (grabbed < grab_limit && empty_blocks_.size() > min_keep) {
                        BlockMeta* eb  = empty_blocks_.back();
                        empty_blocks_.pop_back();
                        eb->owner_slot = slot;
                        eb->eden_slot  = nullptr;
                        if (!local_eden) nursery_blocks_.push_back(eb);
                        if (is_small && eb->word_stride == w) slot->owned_free_by_w[w].push_back(eb);
                        else slot->owned_free_any.push_back(eb);
                        ++grabbed;
                    }
                }
            }
        }
        if (chosen) {
            if (!is_recycled_out) {
                prep_empty(chosen);
                if (local_eden) slot->eden_blocks.push_back(chosen);
            } else {
                chosen->owner_slot = slot;
                chosen->eden_slot  = nullptr;
            }
            account_alloc_credit(slot, credit, local_eden);
            return chosen;
        }

        // 3. Carve fresh 32 KiB block(s) from unbounded 4 MiB ChunkPool in a single lock acquisition!
        const std::size_t slot_eden =
            (slot && slot->eden_collect_bytes > 0) ? slot->eden_collect_bytes : resolved_eden_bytes_;
        const std::size_t batch_cnt =
            slot ? std::clamp<std::size_t>((slot_eden >> dct8::detail::kBlockShift) / 8U, 2U, 8U) : 1U;

        BlockMeta*        batch[8]{};
        const std::size_t got = dct8::detail::pool_alloc_block_batch(heap_id_, batch, batch_cnt);
        if (got == 0) return nullptr;

        BlockMeta* first_m = batch[0];
        update_bounds(first_m->block_addr, first_m->block_addr + dct8::detail::kBlockSize);
        prep_empty(first_m);
        if (local_eden) slot->eden_blocks.push_back(first_m);

        for (std::size_t i = 1; i < got; ++i) {
            BlockMeta* em = batch[i];
            update_bounds(em->block_addr, em->block_addr + dct8::detail::kBlockSize);
            em->owner_slot = slot;
            em->eden_slot  = nullptr;
            em->capacity   = 0;
        }
        {
            std::lock_guard<std::mutex> lk(block_mtx_);
            all_blocks_.push_back(first_m);
            first_m->in_heap_list = 1;
            if (!local_eden) nursery_blocks_.push_back(first_m);
            for (std::size_t i = 1; i < got; ++i) {
                BlockMeta* em    = batch[i];
                em->in_heap_list = 1;
                all_blocks_.push_back(em);
                if (!local_eden) nursery_blocks_.push_back(em);
                if (slot) slot->owned_free_any.push_back(em);
                else empty_blocks_.push_back(em);
            }
        }
        account_alloc_credit(slot, dct8::detail::kBlockSize, local_eden);
        return first_m;
    }

    BlockMeta* acquire_manual_stride_block(std::uint16_t bstride, dct8_type_id type_id) noexcept {
        BlockMeta* m = dct8::detail::pool_alloc_blocks(heap_id_, 1U);
        if (!m) return nullptr;
        auto* ml = ensure_manual_ledger();
        manual_blocks_ever_.fetch_add(1U, std::memory_order_relaxed);
        ml->active_refs.fetch_add(1U, std::memory_order_relaxed);
        dct8::detail::configure_stride_block(m, heap_id_, bstride, type_id, DCT8_RECLAIM_MANUAL,
                                             DCT8_SCAN_POINTER_FREE, 0ULL, 0ULL, nullptr, nullptr, ml);
        return m;
    }

    void* alloc_tier3_or_large(ThreadSlot&     tls,
                               HeapAttachment* slot,
                               const TypeDesc* td,
                               std::size_t     bytes,
                               std::size_t     align) noexcept {
        const std::size_t eff_align = std::max<std::size_t>(align < 16U ? 16U : align, td->align);
        const std::size_t eff_bytes = std::max<std::size_t>(bytes, 16U);

        // Tier 3: coalesced 32 KiB spans up to 3,936 KiB (when align <= 32 KiB)
        if (eff_align <= dct8::detail::kBlockSize && eff_bytes <= dct8::detail::kMaxSpanBytes) {
            const std::size_t nblks =
                dct8::detail::align_up(eff_bytes, dct8::detail::kBlockSize) >> dct8::detail::kBlockShift;
            BlockMeta* sp = dct8::detail::pool_alloc_blocks(heap_id_, nblks);
            if (!sp) return nullptr;

            sp->block_kind          = dct8::detail::kBlockSpanHead;
            sp->span_blocks         = static_cast<std::uint8_t>(nblks);
            sp->capacity            = 1;
            sp->type_id             = td->type_id;
            sp->reclaim_mode        = td->reclaim_mode;
            sp->scan_kind           = td->scan_kind;
            sp->is_noscan           = td->is_noscan;
            sp->slot_ptr_mask       = td->bitmap64;
            sp->scan_aux            = td->scan_aux;
            sp->trace_fn            = td->trace_fn;
            sp->finalize_fn         = td->finalize_fn;
            sp->span_payload_offset = 0;
            sp->span_payload_bytes  = static_cast<std::uint32_t>(eff_bytes);
            sp->needs_finalize.store(
                (td->reclaim_mode == DCT8_RECLAIM_TRACED && td->finalize_fn != nullptr) ? 1U : 0U,
                std::memory_order_relaxed);

            if (td->reclaim_mode == DCT8_RECLAIM_MANUAL) {
                auto* ml = ensure_manual_ledger();
                manual_blocks_ever_.fetch_add(1U, std::memory_order_relaxed);
                ml->active_refs.fetch_add(1U, std::memory_order_relaxed);
                ml->live_bytes.fetch_add(static_cast<std::int64_t>(eff_bytes), std::memory_order_relaxed);
                sp->manual_ledger = ml;
                // 1 allocated slot, already retired -> single dct8_manual_free reclaims immediately!
                sp->manual_state.store((1ULL << dct8::detail::kManualAllocShift) | dct8::detail::kManualRetired,
                                       std::memory_order_release);
                return reinterpret_cast<void*>(sp->block_addr);
            }

            update_bounds(sp->block_addr, sp->block_addr + nblks * dct8::detail::kBlockSize);
            if (td->finalize_fn != nullptr) active_finalizable_blocks_.fetch_add(1U, std::memory_order_relaxed);

            const bool local_eden = (slot != nullptr) && can_use_local_eden();
            if (local_eden) {
                sp->eden_slot = slot;
                sp->touched_epoch.store(slot->eden_epoch, std::memory_order_relaxed);
                slot->eden_tier3_spans.push_back(sp);
                slot->eden_bytes += nblks * dct8::detail::kBlockSize;
            } else {
                sp->eden_slot = nullptr;
                sp->touched_epoch.store(epoch_, std::memory_order_relaxed);
                {
                    std::lock_guard<std::mutex> lk(block_mtx_);
                    tier3_spans_.push_back(sp);
                }
                account_alloc_credit(slot, nblks * dct8::detail::kBlockSize, /*local_eden=*/false);
            }
            (void)tls;
            return reinterpret_cast<void*>(sp->block_addr);
        }

        // Unbounded > 3,936 KiB (or align > 32 KiB) kLargeSpan 4 MiB-aligned OS mmap!
        ChunkHeader* ch = dct8::detail::pool_alloc_large_span(heap_id_, eff_bytes, eff_align);
        if (!ch) return nullptr;
        ch->large_type_id      = td->type_id;
        ch->large_reclaim_mode = td->reclaim_mode;
        ch->large_scan_kind    = td->scan_kind;
        ch->large_is_noscan    = td->is_noscan;
        ch->large_ptr_mask     = td->bitmap64;
        ch->large_scan_aux     = td->scan_aux;
        ch->large_trace_fn     = td->trace_fn;
        ch->large_finalize_fn  = td->finalize_fn;
        ch->large_needs_finalize.store(
            (td->reclaim_mode == DCT8_RECLAIM_TRACED && td->finalize_fn != nullptr) ? 1U : 0U,
            std::memory_order_relaxed);

        if (td->reclaim_mode == DCT8_RECLAIM_MANUAL) {
            auto* ml = ensure_manual_ledger();
            manual_blocks_ever_.fetch_add(1U, std::memory_order_relaxed);
            ml->active_refs.fetch_add(1U, std::memory_order_relaxed);
            ml->live_bytes.fetch_add(static_cast<std::int64_t>(eff_bytes), std::memory_order_relaxed);
            ch->large_manual_ledger = ml;
            return reinterpret_cast<void*>(ch->large_payload_addr);
        }

        const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(ch) & ~dct8::detail::kChunkMask;
        update_bounds(base, base + ch->mmap_bytes);
        has_large_spans_.store(true, std::memory_order_release);
        if (td->finalize_fn != nullptr) active_finalizable_blocks_.fetch_add(1U, std::memory_order_relaxed);

        const bool local_eden = (slot != nullptr) && can_use_local_eden();
        if (local_eden) {
            ch->large_eden_slot = slot;
            ch->large_marked_epoch.store(slot->eden_epoch, std::memory_order_relaxed);
            slot->eden_large_spans.push_back(ch);
            slot->eden_bytes += ch->mmap_bytes;
        } else {
            ch->large_eden_slot = nullptr;
            ch->large_marked_epoch.store(epoch_, std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> lk(block_mtx_);
                large_spans_.push_back(ch);
            }
            account_alloc_credit(slot, ch->mmap_bytes, /*local_eden=*/false);
        }
        return reinterpret_cast<void*>(ch->large_payload_addr);
    }

    // ------------------------------------------------------------------------
    // Bin Refill Entry Points (Hot Bins, Medium Bins, C++ Fast Bins)
    // ------------------------------------------------------------------------
    void check_safepoint_or_eden(ThreadSlot& tls, HeapAttachment* slot) noexcept {
        if (DCT8_UNLIKELY(gc_requested_.load(std::memory_order_acquire))) {
            enter_safepoint_internal(tls, slot);
        } else if (slot && DCT8_UNLIKELY(slot->eden_bytes >= slot->eden_collect_bytes)) {
            collect_thread_local_eden(tls, slot);
        }
    }

    std::uintptr_t refill_traced_bin(ThreadSlot&      tls,
                                     HeapAttachment*  slot,
                                     dct8_bump_bin&   bin,
                                     dct8::detail::BinMeta& bm,
                                     std::uint16_t    bstride,
                                     dct8_type_id     type_id,
                                     std::uint8_t     reclaim_mode,
                                     std::uint8_t     scan_kind,
                                     std::uint64_t    ptr_mask,
                                     std::uint64_t    scan_aux,
                                     dct8_trace_fn    trace_fn,
                                     dct8_finalize_fn finalize_fn) noexcept {
        check_safepoint_or_eden(tls, slot);

        // If switching away from an existing block with remaining unused bump slots, trim it first.
        if (BlockMeta* cur_m = bm.meta) {
            const bool compatible = (cur_m->byte_stride == bstride) && (cur_m->type_id == type_id)
                                    && (cur_m->reclaim_mode == reclaim_mode) && (cur_m->scan_kind == scan_kind)
                                    && (cur_m->slot_ptr_mask == (scan_kind == DCT8_SCAN_POINTER_FREE ? 0ULL : ptr_mask))
                                    && (cur_m->finalize_fn == finalize_fn);
            if (!compatible) {
                dct8::detail::trim_one_traced_bin(bin, bm, /*orphan_manual=*/false);
            } else if (cur_m->is_recycled != 0U && cur_m->search_word < cur_m->bitmap_words) {
                auto [s_beg, s_end] = dct8::detail::find_free_slot_run(cur_m);
                if (s_beg < s_end) {
                    dct8::detail::set_slot_range_bits(cur_m->alloc_bits, s_beg, s_end);
                    const std::uintptr_t p0 = cur_m->block_addr + static_cast<std::size_t>(s_beg) * bstride;
                    bin.cursor              = p0;
                    bin.limit               = cur_m->block_addr + static_cast<std::size_t>(s_end) * bstride;
                    bm.span_end             = s_end;
                    return p0;
                }
            }
        }

        const std::uint16_t w = static_cast<std::uint16_t>(bstride >> 3);
        const bool          is_noscan =
            (scan_kind == DCT8_SCAN_POINTER_FREE) || (scan_kind == DCT8_SCAN_BITMAP64 && ptr_mask == 0ULL);
        const std::uint64_t fast_tag =
            (type_id == 0 && finalize_fn == nullptr && scan_kind != DCT8_SCAN_CALLBACK
             && scan_kind != DCT8_SCAN_CONTIGUOUS_RANGE && scan_kind != DCT8_SCAN_TAGGED_SLOTS)
                ? ((static_cast<std::uint64_t>(heap_id_) << 20) | (static_cast<std::uint64_t>(w) << 4)
                   | (is_noscan ? 2ULL : 1ULL))
                : 0ULL;

        for (;;) {
            bool       is_recycled = false;
            BlockMeta* m           = acquire_traced_stride_block(
                slot, bstride, type_id, reclaim_mode, scan_kind, ptr_mask, scan_aux, trace_fn, finalize_fn, is_recycled);
            if (!m) return 0;
            __atomic_store_n(&bm.meta, m, __ATOMIC_RELEASE);

            if (!is_recycled) {
                if (fast_tag == 0ULL || m->fast_full_tag != fast_tag) {
                    dct8::detail::set_slot_range_bits(m->alloc_bits, 0U, m->capacity);
                    m->fast_full_tag = fast_tag;
                }
                const std::uintptr_t p0 = m->block_addr;
                bin.cursor              = p0;
                bin.limit               = p0 + static_cast<std::size_t>(m->capacity) * bstride;
                bm.span_end             = m->capacity;
                return p0;
            }

            auto [s_beg, s_end] = dct8::detail::find_free_slot_run(m);
            if (s_beg < s_end) {
                dct8::detail::set_slot_range_bits(m->alloc_bits, s_beg, s_end);
                const std::uintptr_t p0 = m->block_addr + static_cast<std::size_t>(s_beg) * bstride;
                bin.cursor              = p0;
                bin.limit               = m->block_addr + static_cast<std::size_t>(s_end) * bstride;
                bm.span_end             = s_end;
                return p0;
            }
        }
    }

    void* alloc_from_type(ThreadSlot& tls, dct8_type_id type_id, std::size_t dyn_bytes, std::size_t dyn_align) noexcept {
        const TypeDesc* td = find_type(type_id);
        if (!td) return nullptr;

        const std::size_t req_bytes = (dyn_bytes > 0) ? dyn_bytes : td->byte_size;
        const std::size_t req_align = (dyn_align > 0) ? std::max<std::size_t>(dyn_align, td->align) : td->align;
        if (req_align == 0 || (req_align & (req_align - 1U)) != 0) return nullptr;

        const std::size_t eff_bytes = std::max<std::size_t>(req_bytes, dct8::detail::kMinStrideBytes);
        const std::size_t eff_align = std::max<std::size_t>(req_align, 8U);
        const std::size_t raw_stride = dct8::detail::align_up(eff_bytes, eff_align);

        // Tier 3 or kLargeSpan (> 8 KiB)
        if (raw_stride > dct8::detail::kMaxMediumBytes) {
            if (td->reclaim_mode != DCT8_RECLAIM_MANUAL) {
                check_safepoint_or_eden(tls, tls.active_att);
            }
            return alloc_tier3_or_large(tls, tls.active_att, td, eff_bytes, eff_align);
        }

        // Compute Tier 1 or Tier 2 stride
        std::uint16_t bstride = 0;
        int           med_idx = -1;
        if (raw_stride <= dct8::detail::kMaxSmallSize) {
            bstride = static_cast<std::uint16_t>(raw_stride);
        } else {
            med_idx = dct8::detail::medium_class_index(eff_bytes, eff_align);
            if (med_idx < 0) {
                if (td->reclaim_mode != DCT8_RECLAIM_MANUAL) {
                    check_safepoint_or_eden(tls, tls.active_att);
                }
                return alloc_tier3_or_large(tls, tls.active_att, td, eff_bytes, eff_align);
            }
            bstride = dct8::detail::kMediumSizeClasses[static_cast<std::size_t>(med_idx)];
        }

        // MANUAL mode (Tier 1 or Tier 2)
        if (td->reclaim_mode == DCT8_RECLAIM_MANUAL) {
            if (td->hot_bin < DCT8_HOT_BIN_COUNT && dyn_bytes == 0 && bstride == td->stride_bytes) {
                dct8_bump_bin&         bin = tls.hot.bins[td->hot_bin];
                dct8::detail::BinMeta& bm  = tls.hot_meta[td->hot_bin];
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
            // Non-hot MANUAL Tier 1/2: use medium_bins slot (or 0..19)
            const std::size_t slot_idx =
                (med_idx >= 0) ? static_cast<std::size_t>(med_idx) : (static_cast<std::size_t>(bstride >> 4) % dct8::detail::kMediumClassCount);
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

        // TRACED / TRACED_LAZY_FIN: Hot bin fast path
        if (td->hot_bin < DCT8_HOT_BIN_COUNT && dyn_bytes == 0 && bstride == td->stride_bytes) {
            tls.dirty_hot |= (1U << td->hot_bin);
            dct8_bump_bin& bin = tls.hot.bins[td->hot_bin];
            const std::uintptr_t p = refill_traced_bin(
                tls, tls.active_att, bin, tls.hot_meta[td->hot_bin], bstride, td->type_id, td->reclaim_mode,
                td->scan_kind, td->bitmap64, td->scan_aux, td->trace_fn, td->finalize_fn);
            if (!p) return nullptr;
            bin.cursor = p + bstride;
            return reinterpret_cast<void*>(p);
        }

        // TRACED / TRACED_LAZY_FIN: Medium / non-hot typed bin
        const std::size_t mslot =
            (med_idx >= 0) ? static_cast<std::size_t>(med_idx) : (static_cast<std::size_t>(bstride >> 4) % dct8::detail::kMediumClassCount);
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
        tls.dirty_medium |= (1U << mslot);
        const std::uintptr_t p = refill_traced_bin(
            tls, tls.active_att, bin, bm, bstride, td->type_id, td->reclaim_mode, td->scan_kind, td->bitmap64,
            td->scan_aux, td->trace_fn, td->finalize_fn);
        if (!p) return nullptr;
        bin.cursor = p + bstride;
        return reinterpret_cast<void*>(p);
    }

    // ------------------------------------------------------------------------
    // Hybrid User-Space Spin-Then-Park Parallel Safepoint & STW Collection
    // ------------------------------------------------------------------------
    bool all_active_threads_parked() const noexcept {
        for (HeapAttachment* s = slots_head_.load(std::memory_order_acquire); s != nullptr; s = s->next_slot) {
            if (!s->active.load(std::memory_order_acquire)) continue;
            if (s->in_foreign.load(std::memory_order_acquire)) continue;
            if (!s->in_gc_helper.load(std::memory_order_acquire)) return false;
        }
        return true;
    }

    template <typename Pred>
    static bool spin_yield_wait(Pred&& pred) noexcept {
        for (int i = 0; i < 16384; ++i) {
            if (pred()) return true;
#if defined(__aarch64__)
            asm volatile("yield");
#elif defined(__x86_64__) || defined(_M_X64)
            _mm_pause();
#endif
        }
        for (int i = 0; i < 4096; ++i) {
            if (pred()) return true;
#if defined(__aarch64__)
            asm volatile("isb");
#elif defined(__x86_64__) || defined(_M_X64)
            _mm_pause();
#endif
        }
        for (int r = 0; r < 4; ++r) {
            ::sched_yield();
            for (int i = 0; i < 512; ++i) {
                if (pred()) return true;
#if defined(__aarch64__)
                asm volatile("yield");
#endif
            }
        }
        return pred();
    }

    void ulock_wait(std::atomic<std::uint32_t>& atom, std::uint32_t expected) noexcept {
        ulock_waiters_.fetch_add(1U, std::memory_order_seq_cst);
        if (atom.load(std::memory_order_seq_cst) == expected) {
            atom.wait(expected, std::memory_order_acquire);
        }
        ulock_waiters_.fetch_sub(1U, std::memory_order_relaxed);
    }

    void ulock_notify_one(std::atomic<std::uint32_t>& atom) noexcept {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (DCT8_UNLIKELY(ulock_waiters_.load(std::memory_order_seq_cst) > 0)) {
            atom.notify_one();
        }
    }

    void ulock_notify_all(std::atomic<std::uint32_t>& atom) noexcept {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (DCT8_UNLIKELY(ulock_waiters_.load(std::memory_order_seq_cst) > 0)) {
            atom.notify_all();
        }
    }

    DCT8_NOINLINE void enter_safepoint_internal(ThreadSlot& tls, HeapAttachment* slot) noexcept {
        if (!slot || tls.in_gc_internal) return;
        tls.in_gc_internal = true;
        tls.trim_all_bins(/*orphan_manual=*/false);
        (void)_setjmp(slot->reg_snapshot);
        std::uintptr_t sp_marker = 0;
        asm volatile("" : "+m"(sp_marker));
        safepoint_and_collect(slot, &sp_marker);
        tls.in_gc_internal = false;
    }

    DCT8_NOINLINE void safepoint_and_collect(HeapAttachment* caller_slot, const std::uintptr_t* sp_lo) noexcept {
        if (!gc_requested_.load(std::memory_order_acquire)) return;

        bool       expected_prog = false;
        const bool is_coord      = gc_in_progress_.compare_exchange_strong(
            expected_prog, true, std::memory_order_seq_cst, std::memory_order_acquire);

        if (is_coord) {
            if (!gc_requested_.load(std::memory_order_seq_cst)) {
                gc_in_progress_.store(false, std::memory_order_seq_cst);
                ulock_notify_all(gc_cycle_id_);
                if (parked_waiters_.load(std::memory_order_seq_cst) > 0) {
                    std::lock_guard<std::mutex> lk(mtx_);
                    cv_gc_done_.notify_all();
                }
                return;
            }
            const std::uint32_t my_cycle = gc_cycle_id_.load(std::memory_order_relaxed);
            caller_slot->last_cpu_id     = dct8::detail::query_current_cpu_id();
            caller_slot->safepoint_sp_lo.store(sp_lo, std::memory_order_relaxed);
            caller_slot->in_gc_helper.store(true, std::memory_order_release);

            broadcast_safepoint_flag(1U);

            const std::uint64_t t0 = dct8::detail::now_ns();
            cur_gc_start_ns_       = t0;

            if (!spin_yield_wait([&] { return all_active_threads_parked(); })) {
                while (!all_active_threads_parked()) {
                    const std::uint32_t seen = helper_arrivals_.load(std::memory_order_acquire);
                    if (all_active_threads_parked()) break;
                    ulock_wait(helper_arrivals_, seen);
                }
            }

            std::size_t num_workers         = 1;
            caller_slot->assigned_worker_id = 0;
            for (HeapAttachment* s = slots_head_.load(std::memory_order_acquire); s != nullptr; s = s->next_slot) {
                if (s == caller_slot) continue;
                if (s->active.load(std::memory_order_acquire) && !s->in_foreign.load(std::memory_order_acquire)
                    && s->in_gc_helper.load(std::memory_order_acquire)) {
                    s->assigned_worker_id = num_workers++;
                } else {
                    s->assigned_worker_id = ~std::size_t{0};
                }
            }

            prep_parallel_collection_locked(num_workers, force_major_next_);
            force_major_next_ = false;

            if (num_workers > 1) {
                const std::uint32_t nw32 = static_cast<std::uint32_t>(num_workers);
                parallel_phase_.store((my_cycle << 2) | 1U, std::memory_order_release);
                ulock_notify_all(parallel_phase_);

                run_parallel_mark_worker(0, num_workers);

                if (!spin_yield_wait([&] { return workers_finished_mark_.load(std::memory_order_acquire) == nw32; })) {
                    for (;;) {
                        const std::uint32_t cur = workers_finished_mark_.load(std::memory_order_acquire);
                        if (cur == nw32) break;
                        ulock_wait(workers_finished_mark_, cur);
                    }
                }

                run_finalizers_before_sweep_locked();

                const std::size_t sweep_cnt = cur_is_minor_ ? nursery_blocks_.size() : all_blocks_.size();
                if (sweep_cnt <= 192U) {
                    run_parallel_sweep_worker();
                } else {
                    parallel_phase_.store((my_cycle << 2) | 2U, std::memory_order_release);
                    ulock_notify_all(parallel_phase_);
                    run_parallel_sweep_worker();
                    workers_finished_sweep_.fetch_add(1U, std::memory_order_acq_rel);
                    if (!spin_yield_wait(
                            [&] { return workers_finished_sweep_.load(std::memory_order_acquire) == nw32; })) {
                        for (;;) {
                            const std::uint32_t cur = workers_finished_sweep_.load(std::memory_order_acquire);
                            if (cur == nw32) break;
                            ulock_wait(workers_finished_sweep_, cur);
                        }
                    }
                }
            } else {
                run_parallel_mark_worker(0, 1);
                run_finalizers_before_sweep_locked();
                run_parallel_sweep_worker();
            }

            finish_parallel_collection_locked();

            const std::uint64_t pause = dct8::detail::now_ns() - t0;
            ++stats_.collections;
            if (cur_is_minor_) ++stats_.minor_collections;
            else ++stats_.major_collections;
            stats_.last_pause_ns = pause;
            if (pause > stats_.max_pause_ns) stats_.max_pause_ns = pause;

            for (HeapAttachment* s = slots_head_.load(std::memory_order_relaxed); s != nullptr; s = s->next_slot) {
                if (!s->in_foreign.load(std::memory_order_acquire)) {
                    s->safepoint_sp_lo.store(nullptr, std::memory_order_relaxed);
                }
                s->in_gc_helper.store(false, std::memory_order_release);
            }
            gc_requested_.store(false, std::memory_order_release);
            broadcast_safepoint_flag(0U);
            gc_in_progress_.store(false, std::memory_order_seq_cst);
            gc_cycle_id_.store(my_cycle + 1U, std::memory_order_release);
            parallel_phase_.store(((my_cycle + 1U) << 2), std::memory_order_release);
            ulock_notify_all(parallel_phase_);
            ulock_notify_all(gc_cycle_id_);
            if (parked_waiters_.load(std::memory_order_seq_cst) > 0) {
                std::lock_guard<std::mutex> lk(mtx_);
                cv_gc_done_.notify_all();
            }
        } else {
            const std::uint32_t my_cycle = gc_cycle_id_.load(std::memory_order_acquire);
            if (!gc_in_progress_.load(std::memory_order_acquire) || !gc_requested_.load(std::memory_order_acquire)) {
                return;
            }
            caller_slot->last_cpu_id = dct8::detail::query_current_cpu_id();
            caller_slot->safepoint_sp_lo.store(sp_lo, std::memory_order_relaxed);
            caller_slot->in_gc_helper.store(true, std::memory_order_release);
            helper_arrivals_.fetch_add(1U, std::memory_order_acq_rel);
            ulock_notify_one(helper_arrivals_);

            const std::uint32_t want_p1 = (my_cycle << 2) | 1U;
            if (!spin_yield_wait([&] {
                    return gc_cycle_id_.load(std::memory_order_acquire) != my_cycle
                           || parallel_phase_.load(std::memory_order_acquire) == want_p1;
                })) {
                for (;;) {
                    if (gc_cycle_id_.load(std::memory_order_acquire) != my_cycle) break;
                    const std::uint32_t ph = parallel_phase_.load(std::memory_order_acquire);
                    if (ph == want_p1 || (ph >> 2) != my_cycle) break;
                    ulock_wait(parallel_phase_, ph);
                }
            }

            const std::size_t total_w      = par_num_workers_.load(std::memory_order_acquire);
            const std::size_t my_worker_id = caller_slot->assigned_worker_id;
            if (gc_cycle_id_.load(std::memory_order_acquire) == my_cycle && my_worker_id < total_w) {
                run_parallel_mark_worker(my_worker_id, total_w);
                if (workers_finished_mark_.fetch_add(1U, std::memory_order_acq_rel) + 1U
                    == static_cast<std::uint32_t>(total_w)) {
                    ulock_notify_one(workers_finished_mark_);
                }

                const std::uint32_t want_p2 = (my_cycle << 2) | 2U;
                if (!spin_yield_wait([&] {
                        return gc_cycle_id_.load(std::memory_order_acquire) != my_cycle
                               || parallel_phase_.load(std::memory_order_acquire) == want_p2;
                    })) {
                    for (;;) {
                        if (gc_cycle_id_.load(std::memory_order_acquire) != my_cycle) break;
                        const std::uint32_t ph = parallel_phase_.load(std::memory_order_acquire);
                        if (ph == want_p2 || (ph >> 2) != my_cycle) break;
                        ulock_wait(parallel_phase_, ph);
                    }
                }

                if (gc_cycle_id_.load(std::memory_order_acquire) == my_cycle
                    && parallel_phase_.load(std::memory_order_acquire) == want_p2) {
                    run_parallel_sweep_worker();
                    if (workers_finished_sweep_.fetch_add(1U, std::memory_order_acq_rel) + 1U
                        == static_cast<std::uint32_t>(total_w)) {
                        ulock_notify_one(workers_finished_sweep_);
                    }
                }
            }

            if (!spin_yield_wait([&] { return gc_cycle_id_.load(std::memory_order_acquire) != my_cycle; })) {
                while (gc_cycle_id_.load(std::memory_order_acquire) == my_cycle) {
                    ulock_wait(gc_cycle_id_, my_cycle);
                }
            }
        }
    }

    void prep_parallel_collection_locked(std::size_t num_workers, bool force_major) noexcept {
        block_mtx_.lock();
        if (epoch_ >= 254U) {
            epoch_ = 1U;
            for (BlockMeta* m : all_blocks_) m->touched_epoch.store(0, std::memory_order_relaxed);
            for (BlockMeta* sp : tier3_spans_) sp->touched_epoch.store(0, std::memory_order_relaxed);
            for (ChunkHeader* ch : large_spans_) ch->large_marked_epoch.store(0, std::memory_order_relaxed);
        } else {
            ++epoch_;
        }
        bytes_since_gc_.store(0, std::memory_order_relaxed);

        slot_snapshot_.clear();
        for (HeapAttachment* s = slots_head_.load(std::memory_order_acquire); s != nullptr; s = s->next_slot) {
            slot_snapshot_.push_back(s);
            drain_slot_eden_to_global_locked(s);
        }

        const std::size_t mat_cnt    = mature_blocks_.size();
        bool              has_mat_sp = false;
        if (mat_cnt == 0) {
            for (const BlockMeta* sp : tier3_spans_) {
                if (sp->wp_state.load(std::memory_order_relaxed) != dct8::detail::kWpNursery) {
                    has_mat_sp = true;
                    break;
                }
            }
            if (!has_mat_sp) {
                for (const ChunkHeader* ch : large_spans_) {
                    if (ch->large_wp_state.load(std::memory_order_relaxed) != dct8::detail::kWpNursery) {
                        has_mat_sp = true;
                        break;
                    }
                }
            }
        }
        const bool gen_mode   = (cfg_.barrier_mode != DCT8_BARRIER_NONE);
        const bool want_major = !gen_mode || force_major || has_mature_finalizers_
                                || (mat_cnt > std::max<std::size_t>(256U, major_mature_threshold_));
        cur_is_minor_ = !want_major && (mat_cnt > 0 || has_mat_sp);

        dirty_mature_snapshot_.clear();
        if (cur_is_minor_) {
            if (cfg_.barrier_mode == DCT8_BARRIER_WRITE_WATCH) {
                for (BlockMeta* m : mature_blocks_) {
                    if (m->wp_state.load(std::memory_order_acquire) == dct8::detail::kWpMatureDirty) {
                        dirty_mature_snapshot_.push_back(m);
                    }
                }
            } else {
                // DCT8_BARRIER_CARD_TABLE: check 64 B card line via Highway SIMD!
                for (BlockMeta* m : mature_blocks_) {
                    if (m->is_noscan == 0U
                        && (m->wp_state.load(std::memory_order_relaxed) == dct8::detail::kWpMatureDirty
                            || dct8::detail::simd_has_dirty_cards(dct8::detail::block_cards_ptr(m)) != 0U)) {
                        dirty_mature_snapshot_.push_back(m);
                    }
                }
            }
            clean_upgrade_flags_.assign(dirty_mature_snapshot_.size(), 0);
        }

        shared_worklist_.clear();
        shared_tier3_work_.clear();
        shared_large_work_.clear();
        shared_worklist_len_.store(0, std::memory_order_relaxed);
        par_num_workers_.store(num_workers, std::memory_order_release);
        active_mark_workers_.store(static_cast<int>(num_workers), std::memory_order_relaxed);
        workers_finished_mark_.store(0, std::memory_order_relaxed);
        workers_finished_sweep_.store(0, std::memory_order_relaxed);
        sweep_cursor_.store(0, std::memory_order_relaxed);

        for (std::size_t w = 1; w <= dct8::detail::kMaxSmallWords; ++w) {
            recyclable_untyped_[w].clear();
            recyclable_scan_[w].clear();
            recyclable_noscan_[w].clear();
        }
        for (auto& v : recyclable_by_type_) v.clear();
        for (auto& v : recyclable_by_internal_type_) v.clear();
        if (!cur_is_minor_) empty_blocks_.clear();
        next_nursery_blocks_.clear();
        next_mature_blocks_.clear();
        to_unprotect_blocks_.clear();
    }

    static void root_walker_mark_trampoline(void* mark_ctx, const void* child_ptr) {
        if (!child_ptr) return;
        const auto* ctx = static_cast<const MarkContext*>(mark_ctx);
        dct8::detail::simd_mark_single_ptr(*ctx, reinterpret_cast<std::uintptr_t>(child_ptr));
    }

    void run_parallel_mark_worker(std::size_t worker_id, std::size_t num_workers) noexcept {
        const std::uint8_t next_epoch    = epoch_;
        const bool         minor_gc      = cur_is_minor_;
        const bool         single_worker = (num_workers == 1U);

        dct8::detail::InternalVec<BlockMeta*>   local_q;
        dct8::detail::InternalVec<BlockMeta*>   tier3_q;
        dct8::detail::InternalVec<ChunkHeader*> large_q;
        local_q.reserve(128);

        MarkContext root_ctx = make_mark_ctx(next_epoch, minor_gc, /*pin_blocks=*/false, single_worker, nullptr,
                                             &local_q, &tier3_q, &large_q);
        MarkContext stack_ctx = root_ctx;
        stack_ctx.pin_blocks  = true;

        // 1. Off-heap persistent root slabs
        for (std::size_t i = worker_id; i < root_slabs_.size(); i += num_workers) {
            std::uintptr_t* slab = root_slabs_[i];
            dct8::detail::simd_scan_raw_range(root_ctx, slab, slab + 4096U);
        }

        // 2. Custom VM root walkers (worker 0)
        if (worker_id == 0 && !root_walkers_.empty()) {
            for (const auto& rw : root_walkers_) {
                rw.fn(rw.ctx, &root_walker_mark_trampoline, &root_ctx);
            }
        }

        // 3. Conservative stacks & register snapshots of attached threads
        for (std::size_t i = worker_id; i < slot_snapshot_.size(); i += num_workers) {
            HeapAttachment* s = slot_snapshot_[i];
            if (!s->active.load(std::memory_order_relaxed)) continue;
            const auto* jb_lo = reinterpret_cast<const std::uintptr_t*>(&s->reg_snapshot);
            const auto* jb_hi = jb_lo + (sizeof(jmp_buf) / sizeof(std::uintptr_t));
            dct8::detail::simd_scan_raw_range(stack_ctx, jb_lo, jb_hi);

            const std::uintptr_t* sp_lo = s->safepoint_sp_lo.load(std::memory_order_relaxed);
            if (sp_lo && s->sp_hi && sp_lo < s->sp_hi) {
                dct8::detail::simd_scan_raw_range(stack_ctx, sp_lo, s->sp_hi);
            }
        }

        // 4. Dirty mature blocks / spans (Minor GC remembered set)
        if (minor_gc) {
            const bool use_cards = (cfg_.barrier_mode == DCT8_BARRIER_CARD_TABLE);
            for (std::size_t i = worker_id; i < dirty_mature_snapshot_.size(); i += num_workers) {
                BlockMeta* dm = dirty_mature_snapshot_[i];
                // Freshly-promoted kWpMatureDirty blocks have zeroed cards from their nursery
                // lifetime; scan all live slots before allowing clean upgrade to kWpMatureClean!
                const bool filter_by_cards =
                    use_cards && (dm->wp_state.load(std::memory_order_relaxed) != dct8::detail::kWpMatureDirty);
                const bool has_young = dct8::detail::simd_scan_dirty_mature_block(root_ctx, dm, filter_by_cards);
                if (!has_young) clean_upgrade_flags_[i] = 1;
            }
            if (worker_id == 0) {
                constexpr std::size_t kDefLargeCard = dct8::detail::kChunkHeaderBytes >> dct8::detail::kCardShift;
                for (BlockMeta* sp : tier3_spans_) {
                    if (sp->is_noscan != 0U) continue;
                    const std::uint8_t st = sp->wp_state.load(std::memory_order_acquire);
                    if (st == dct8::detail::kWpNursery) continue;
                    bool dirty = (st == dct8::detail::kWpMatureDirty);
                    if (!dirty && use_cards && st == dct8::detail::kWpMatureClean) {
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
                    dct8::detail::simd_scan_object_payload(span_ctx, sp->block_addr + sp->span_payload_offset,
                                                           sp->span_payload_bytes, sp->scan_kind, sp->slot_ptr_mask,
                                                           sp->scan_aux, sp->trace_fn);
                    if (!saw_young) {
                        if (use_cards) {
                            for (std::size_t k = 0; k < sp->span_blocks; ++k) {
                                dct8::detail::simd_clear_block_cards(dct8::detail::block_cards_ptr(sp + k));
                            }
                            sp->wp_state.store(dct8::detail::kWpMatureClean, std::memory_order_release);
                        } else {
                            for (std::size_t k = 0; k < sp->span_blocks; ++k) {
                                sp[k].wp_state.store(dct8::detail::kWpMatureClean, std::memory_order_release);
                            }
                            dct8::detail::os_vm_protect(reinterpret_cast<void*>(sp->block_addr),
                                                        sp->span_blocks * dct8::detail::kBlockSize, /*writable=*/false);
                        }
                    } else {
                        sp->wp_state.store(dct8::detail::kWpMatureDirty, std::memory_order_release);
                    }
                }
                for (ChunkHeader* ch : large_spans_) {
                    if (ch->large_is_noscan != 0U) continue;
                    const std::uint8_t st = ch->large_wp_state.load(std::memory_order_acquire);
                    if (st == dct8::detail::kWpNursery) continue;
                    auto*             cl    = dct8::detail::chunk_layout_from_addr(reinterpret_cast<std::uintptr_t>(ch));
                    const std::size_t hcard = dct8::detail::large_span_head_card_idx(ch);
                    bool              dirty = (st == dct8::detail::kWpMatureDirty);
                    if (!dirty && use_cards && st == dct8::detail::kWpMatureClean) {
                        dirty = (__atomic_load_n(&cl->cards[hcard], __ATOMIC_RELAXED) != 0U)
                                || (__atomic_load_n(&cl->cards[kDefLargeCard], __ATOMIC_RELAXED) != 0U);
                    }
                    if (!dirty) continue;
                    bool        saw_young = false;
                    MarkContext span_ctx  = root_ctx;
                    span_ctx.saw_young    = &saw_young;
                    dct8::detail::simd_scan_object_payload(span_ctx, ch->large_payload_addr, ch->large_payload_bytes,
                                                           ch->large_scan_kind, ch->large_ptr_mask, ch->large_scan_aux,
                                                           ch->large_trace_fn);
                    if (!saw_young) {
                        if (use_cards) {
                            __atomic_store_n(&cl->cards[hcard], static_cast<std::uint8_t>(0U), __ATOMIC_RELAXED);
                            __atomic_store_n(&cl->cards[kDefLargeCard], static_cast<std::uint8_t>(0U), __ATOMIC_RELAXED);
                            ch->large_wp_state.store(dct8::detail::kWpMatureClean, std::memory_order_release);
                        } else {
                            ch->large_wp_state.store(dct8::detail::kWpMatureClean, std::memory_order_release);
                            const std::uintptr_t base =
                                reinterpret_cast<std::uintptr_t>(ch) & ~dct8::detail::kChunkMask;
                            dct8::detail::os_vm_protect(
                                reinterpret_cast<void*>(base + dct8::detail::kChunkHeaderBytes),
                                ch->mmap_bytes - dct8::detail::kChunkHeaderBytes, /*writable=*/false);
                        }
                    } else {
                        ch->large_wp_state.store(dct8::detail::kWpMatureDirty, std::memory_order_release);
                    }
                }
            }
        }

        auto maybe_share_work = [&]() noexcept {
            if (!single_worker && local_q.size() >= 2
                && shared_worklist_len_.load(std::memory_order_relaxed) < num_workers
                && active_mark_workers_.load(std::memory_order_relaxed) < static_cast<int>(num_workers)) {
                std::lock_guard<std::mutex> qlk(worklist_mtx_);
                if (shared_worklist_.size() < num_workers && local_q.size() >= 2) {
                    const std::size_t move_cnt = local_q.size() / 2U;
                    for (std::size_t k = 0; k < move_cnt; ++k) {
                        shared_worklist_.push_back(local_q.back());
                        local_q.pop_back();
                    }
                    shared_worklist_len_.store(
                        shared_worklist_.size() + shared_tier3_work_.size() + shared_large_work_.size(),
                        std::memory_order_release);
                    mark_event_.fetch_add(1U, std::memory_order_release);
                    ulock_notify_all(mark_event_);
                }
            }
        };

        auto try_steal_locked = [&]() noexcept -> bool {
            if (!shared_large_work_.empty()) {
                large_q.push_back(shared_large_work_.back());
                shared_large_work_.pop_back();
            } else if (!shared_tier3_work_.empty()) {
                tier3_q.push_back(shared_tier3_work_.back());
                shared_tier3_work_.pop_back();
            } else if (!shared_worklist_.empty()) {
                const std::size_t steal = std::min<std::size_t>(2U, shared_worklist_.size());
                for (std::size_t k = 0; k < steal; ++k) {
                    local_q.push_back(shared_worklist_.back());
                    shared_worklist_.pop_back();
                }
            } else {
                return false;
            }
            shared_worklist_len_.store(
                shared_worklist_.size() + shared_tier3_work_.size() + shared_large_work_.size(),
                std::memory_order_release);
            return true;
        };

        bool is_working = true;
        for (;;) {
            while (!large_q.empty()) {
                ChunkHeader* ch = large_q.back();
                large_q.pop_back();
                dct8::detail::simd_scan_object_payload(root_ctx, ch->large_payload_addr, ch->large_payload_bytes,
                                                       ch->large_scan_kind, ch->large_ptr_mask, ch->large_scan_aux,
                                                       ch->large_trace_fn);
                maybe_share_work();
            }
            while (!tier3_q.empty()) {
                BlockMeta* sp = tier3_q.back();
                tier3_q.pop_back();
                dct8::detail::simd_scan_object_payload(root_ctx, sp->block_addr + sp->span_payload_offset,
                                                       sp->span_payload_bytes, sp->scan_kind, sp->slot_ptr_mask,
                                                       sp->scan_aux, sp->trace_fn);
                maybe_share_work();
            }
            if (!local_q.empty()) {
                maybe_share_work();
                BlockMeta* m = local_q.back();
                local_q.pop_back();
                dct8::detail::simd_scan_stride_wavefront(root_ctx, m);
                continue;
            }
            if (single_worker) break;

            if (is_working) {
                std::lock_guard<std::mutex> qlk(worklist_mtx_);
                if (try_steal_locked()) continue;
                is_working = false;
                if (active_mark_workers_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    mark_event_.fetch_add(1U, std::memory_order_release);
                    ulock_notify_all(mark_event_);
                    break;
                }
            } else {
                const bool woke = spin_yield_wait([&] {
                    return shared_worklist_len_.load(std::memory_order_acquire) > 0
                           || active_mark_workers_.load(std::memory_order_acquire) == 0;
                });
                if (!woke) {
                    const std::uint32_t ev = mark_event_.load(std::memory_order_acquire);
                    if (shared_worklist_len_.load(std::memory_order_acquire) == 0
                        && active_mark_workers_.load(std::memory_order_acquire) != 0) {
                        ulock_wait(mark_event_, ev);
                    }
                }
                if (shared_worklist_len_.load(std::memory_order_acquire) > 0) {
                    std::lock_guard<std::mutex> qlk(worklist_mtx_);
                    if (!shared_large_work_.empty() || !shared_tier3_work_.empty() || !shared_worklist_.empty()) {
                        active_mark_workers_.fetch_add(1, std::memory_order_acq_rel);
                        is_working = true;
                        try_steal_locked();
                        continue;
                    }
                }
                if (active_mark_workers_.load(std::memory_order_acquire) == 0
                    && shared_worklist_len_.load(std::memory_order_acquire) == 0) {
                    break;
                }
            }
        }

        if (single_worker) {
            workers_finished_mark_.store(1U, std::memory_order_relaxed);
        } else if (worker_id == 0) {
            if (workers_finished_mark_.fetch_add(1U, std::memory_order_acq_rel) + 1U
                == static_cast<std::uint32_t>(num_workers)) {
                ulock_notify_one(workers_finished_mark_);
            }
        }
    }

    void run_finalizers_before_sweep_locked() noexcept {
        if (active_finalizable_blocks_.load(std::memory_order_relaxed) == 0) {
            has_mature_finalizers_ = false;
            return;
        }
        const std::uint8_t next_epoch  = epoch_;
        auto&              target_vec  = cur_is_minor_ ? nursery_blocks_ : all_blocks_;
        bool               any_mature  = false;
        for (BlockMeta* m : target_vec) {
            if (m->capacity == 0 || !m->finalize_fn) continue;
            if (cur_is_minor_ && m->wp_state.load(std::memory_order_relaxed) != dct8::detail::kWpNursery) {
                any_mature = true;
                continue;
            }
            if (m->needs_finalize.load(std::memory_order_acquire) != 0U) {
                run_dead_block_finalizers(m, next_epoch);
            }
            if (m->survive_age >= 1) any_mature = true;
        }
        for (BlockMeta* sp : tier3_spans_) {
            if (!sp->finalize_fn) continue;
            if (cur_is_minor_ && sp->wp_state.load(std::memory_order_relaxed) != dct8::detail::kWpNursery) {
                any_mature = true;
                continue;
            }
            if (sp->touched_epoch.load(std::memory_order_relaxed) != next_epoch
                && sp->needs_finalize.load(std::memory_order_acquire) != 0U) {
                sp->finalize_fn(reinterpret_cast<void*>(sp->block_addr + sp->span_payload_offset));
            }
        }
        for (ChunkHeader* ch : large_spans_) {
            if (!ch->large_finalize_fn) continue;
            if (cur_is_minor_ && ch->large_wp_state.load(std::memory_order_relaxed) != dct8::detail::kWpNursery) {
                any_mature = true;
                continue;
            }
            if (ch->large_marked_epoch.load(std::memory_order_relaxed) != next_epoch
                && ch->large_needs_finalize.load(std::memory_order_acquire) != 0U) {
                ch->large_finalize_fn(reinterpret_cast<void*>(ch->large_payload_addr));
            }
        }
        has_mature_finalizers_ = any_mature;
    }

    void run_parallel_sweep_worker() noexcept {
        const std::uint8_t    next_epoch = epoch_;
        const bool            minor_gc   = cur_is_minor_;
        const bool            gen_mode   = (cfg_.barrier_mode != DCT8_BARRIER_NONE);
        auto&                 target_vec = minor_gc ? nursery_blocks_ : all_blocks_;
        const std::size_t     total      = target_vec.size();
        constexpr std::size_t kSweepBatch = 32;

        dct8::detail::InternalVec<BlockMeta*> loc_empty;
        dct8::detail::InternalVec<BlockMeta*> loc_nursery;
        dct8::detail::InternalVec<BlockMeta*> loc_promoted;
        dct8::detail::InternalVec<BlockMeta*> loc_unprotect;
        dct8::detail::InternalVec<BlockMeta*> loc_rec;

        for (;;) {
            const std::size_t beg = sweep_cursor_.fetch_add(kSweepBatch, std::memory_order_relaxed);
            if (beg >= total) break;
            const std::size_t end = std::min(total, beg + kSweepBatch);

            for (std::size_t i = beg; i < end; ++i) {
                BlockMeta* m = target_vec[i];
                if (m->capacity == 0) {
                    if (!minor_gc) loc_empty.push_back(m);
                    continue;
                }

                const std::uint8_t old_wp     = m->wp_state.load(std::memory_order_relaxed);
                const bool         was_pinned = m->pinned.load(std::memory_order_relaxed) != 0U
                                                    ? (m->pinned.exchange(0U, std::memory_order_relaxed) != 0U)
                                                    : false;

                if (m->touched_epoch.load(std::memory_order_relaxed) != next_epoch) {
                    if (cfg_.barrier_mode == DCT8_BARRIER_WRITE_WATCH && old_wp == dct8::detail::kWpMatureClean) {
                        loc_unprotect.push_back(m);
                    } else if (old_wp != dct8::detail::kWpNursery) {
                        m->wp_state.store(dct8::detail::kWpNursery, std::memory_order_relaxed);
                    }
                    if (m->finalize_fn != nullptr) {
                        active_finalizable_blocks_.fetch_sub(1U, std::memory_order_relaxed);
                        m->finalize_fn = nullptr;
                    }
                    m->live_slots  = 0;
                    m->survive_age = 0;
                    m->capacity    = 0;
                    loc_empty.push_back(m);
                    continue;
                }

                const std::uint16_t live = dct8::detail::simd_sweep_block(m, /*run_finalizers=*/false);
                if (live == 0 && !was_pinned) {
                    if (cfg_.barrier_mode == DCT8_BARRIER_WRITE_WATCH && old_wp == dct8::detail::kWpMatureClean) {
                        loc_unprotect.push_back(m);
                    } else if (old_wp != dct8::detail::kWpNursery) {
                        m->wp_state.store(dct8::detail::kWpNursery, std::memory_order_relaxed);
                    }
                    if (m->finalize_fn != nullptr) {
                        active_finalizable_blocks_.fetch_sub(1U, std::memory_order_relaxed);
                        m->finalize_fn = nullptr;
                    }
                    m->survive_age = 0;
                    m->capacity    = 0;
                    loc_empty.push_back(m);
                    continue;
                }

                if (m->survive_age < 250U) ++m->survive_age;

                const bool should_be_mature =
                    gen_mode && (m->is_noscan == 0U)
                    && ((old_wp != dct8::detail::kWpNursery && live > (m->capacity / 4U))
                        || (m->survive_age >= 3U && live > ((m->capacity * 3U) / 5U)));

                if (should_be_mature) {
                    if (old_wp == dct8::detail::kWpNursery) {
                        m->wp_state.store(dct8::detail::kWpMatureDirty, std::memory_order_release);
                    }
                    loc_promoted.push_back(m);
                } else {
                    if (cfg_.barrier_mode == DCT8_BARRIER_WRITE_WATCH && old_wp == dct8::detail::kWpMatureClean) {
                        loc_unprotect.push_back(m);
                    } else if (old_wp != dct8::detail::kWpNursery) {
                        m->wp_state.store(dct8::detail::kWpNursery, std::memory_order_relaxed);
                    }
                    loc_nursery.push_back(m);
                    if (live <= (m->capacity / 2U)) {
                        loc_rec.push_back(m);
                    }
                }
            }
        }

        {
            std::lock_guard<std::mutex> qlk(worklist_mtx_);
            empty_blocks_.insert(empty_blocks_.end(), loc_empty.begin(), loc_empty.end());
            next_nursery_blocks_.insert(next_nursery_blocks_.end(), loc_nursery.begin(), loc_nursery.end());
            next_mature_blocks_.insert(next_mature_blocks_.end(), loc_promoted.begin(), loc_promoted.end());
            to_unprotect_blocks_.insert(to_unprotect_blocks_.end(), loc_unprotect.begin(), loc_unprotect.end());
            for (BlockMeta* rm : loc_rec) {
                if (rm->type_id != 0) {
                    type_recyclable_vec_locked(rm->type_id).push_back(rm);
                } else if (rm->word_stride <= dct8::detail::kMaxSmallWords && rm->finalize_fn == nullptr) {
                    if (rm->is_noscan != 0U) recyclable_noscan_[rm->word_stride].push_back(rm);
                    else if (rm->scan_kind == DCT8_SCAN_CONSERVATIVE) recyclable_untyped_[rm->word_stride].push_back(rm);
                    else if (rm->scan_kind == DCT8_SCAN_BITMAP64) recyclable_scan_[rm->word_stride].push_back(rm);
                }
            }
        }

        if (par_num_workers_.load(std::memory_order_relaxed) == 1U) {
            workers_finished_sweep_.store(1U, std::memory_order_relaxed);
        }
    }

    void finish_parallel_collection_locked() noexcept {
        const std::uint8_t next_epoch = epoch_;

        if (!to_unprotect_blocks_.empty()) {
            batch_mprotect_blocks(to_unprotect_blocks_, /*writable=*/true, dct8::detail::kWpNursery);
            to_unprotect_blocks_.clear();
        }

        if (cur_is_minor_ && !dirty_mature_snapshot_.empty()) {
            dct8::detail::InternalVec<BlockMeta*> clean_cands;
            for (std::size_t i = 0; i < dirty_mature_snapshot_.size(); ++i) {
                if (clean_upgrade_flags_[i]) clean_cands.push_back(dirty_mature_snapshot_[i]);
            }
            if (!clean_cands.empty()) {
                if (cfg_.barrier_mode == DCT8_BARRIER_WRITE_WATCH) {
                    batch_mprotect_blocks(clean_cands, /*writable=*/false, dct8::detail::kWpMatureClean);
                } else if (cfg_.barrier_mode == DCT8_BARRIER_CARD_TABLE) {
                    for (BlockMeta* m : clean_cands) {
                        dct8::detail::simd_clear_block_cards(dct8::detail::block_cards_ptr(m));
                        m->wp_state.store(dct8::detail::kWpMatureClean, std::memory_order_release);
                    }
                }
            }
        }

        nursery_blocks_.swap(next_nursery_blocks_);
        if (cur_is_minor_) {
            mature_blocks_.insert(mature_blocks_.end(), next_mature_blocks_.begin(), next_mature_blocks_.end());
        } else {
            mature_blocks_.swap(next_mature_blocks_);
            major_mature_threshold_ = std::max<std::size_t>(512U, mature_blocks_.size() * 2U);
        }

        std::size_t active_cnt = 0;
        for (HeapAttachment* s = slots_head_.load(std::memory_order_relaxed); s != nullptr; s = s->next_slot) {
            if (s->active.load(std::memory_order_relaxed)) ++active_cnt;
        }

        std::size_t live_payload_bytes = 0;
        for (BlockMeta* m : nursery_blocks_) live_payload_bytes += static_cast<std::size_t>(m->live_slots) * m->byte_stride;
        for (BlockMeta* m : mature_blocks_) live_payload_bytes += static_cast<std::size_t>(m->live_slots) * m->byte_stride;

        // Sweep Tier 3 spans & return dead spans (with immediate madvise RSS discard!) to ChunkPool.
        std::size_t t3_write = 0;
        for (BlockMeta* sp : tier3_spans_) {
            const bool alive =
                (cur_is_minor_ && sp->wp_state.load(std::memory_order_relaxed) != dct8::detail::kWpNursery)
                || (sp->touched_epoch.load(std::memory_order_relaxed) == next_epoch);
            if (alive) {
                if (!cur_is_minor_ && cfg_.barrier_mode == DCT8_BARRIER_CARD_TABLE) {
                    if (sp->is_noscan == 0U) {
                        for (std::size_t k = 0; k < sp->span_blocks; ++k) {
                            dct8::detail::simd_clear_block_cards(dct8::detail::block_cards_ptr(sp + k));
                        }
                        sp->wp_state.store(dct8::detail::kWpMatureClean, std::memory_order_release);
                    } else {
                        sp->wp_state.store(dct8::detail::kWpMatureNoScan, std::memory_order_relaxed);
                    }
                }
                tier3_spans_[t3_write++] = sp;
                live_payload_bytes += sp->span_payload_bytes;
            } else {
                if (sp->finalize_fn != nullptr) active_finalizable_blocks_.fetch_sub(1U, std::memory_order_relaxed);
                dct8::detail::pool_free_blocks(sp, sp->span_blocks);
            }
        }
        tier3_spans_.resize(t3_write);

        // Sweep >4 MiB kLargeSpans.
        constexpr std::size_t kDefLargeCard = dct8::detail::kChunkHeaderBytes >> dct8::detail::kCardShift;
        std::size_t           ls_write      = 0;
        for (ChunkHeader* ch : large_spans_) {
            const bool alive =
                (cur_is_minor_ && ch->large_wp_state.load(std::memory_order_relaxed) != dct8::detail::kWpNursery)
                || (ch->large_marked_epoch.load(std::memory_order_relaxed) == next_epoch);
            if (alive) {
                if (!cur_is_minor_ && cfg_.barrier_mode == DCT8_BARRIER_CARD_TABLE) {
                    if (ch->large_is_noscan == 0U) {
                        auto* cl = dct8::detail::chunk_layout_from_addr(reinterpret_cast<std::uintptr_t>(ch));
                        __atomic_store_n(&cl->cards[dct8::detail::large_span_head_card_idx(ch)],
                                         static_cast<std::uint8_t>(0U), __ATOMIC_RELAXED);
                        __atomic_store_n(&cl->cards[kDefLargeCard], static_cast<std::uint8_t>(0U), __ATOMIC_RELAXED);
                        ch->large_wp_state.store(dct8::detail::kWpMatureClean, std::memory_order_release);
                    } else {
                        ch->large_wp_state.store(dct8::detail::kWpMatureNoScan, std::memory_order_relaxed);
                    }
                }
                large_spans_[ls_write++] = ch;
                live_payload_bytes += ch->large_payload_bytes;
            } else {
                if (ch->large_finalize_fn != nullptr) {
                    active_finalizable_blocks_.fetch_sub(1U, std::memory_order_relaxed);
                }
                dct8::detail::pool_free_large_span(ch);
            }
        }
        large_spans_.resize(ls_write);
        if (ls_write == 0) has_large_spans_.store(false, std::memory_order_relaxed);

        traced_live_bytes_.store(live_payload_bytes, std::memory_order_relaxed);

        // Return excess empty blocks back to global ChunkPool so empty 4 MiB chunks discard RSS!
        const std::size_t keep_empty_limit = std::max<std::size_t>(
            64U, (effective_collect_bytes_.load(std::memory_order_relaxed) >> dct8::detail::kBlockShift));
        if (empty_blocks_.size() > keep_empty_limit) {
            std::size_t excess = empty_blocks_.size() - keep_empty_limit;
            // Mark blocks being returned so we compact all_blocks_ cleanly
            for (std::size_t k = 0; k < excess; ++k) {
                BlockMeta* eb = empty_blocks_.back();
                empty_blocks_.pop_back();
                eb->in_heap_list = 0;
                dct8::detail::pool_free_blocks(eb, 1U);
            }
            std::size_t ab_w = 0;
            for (BlockMeta* m : all_blocks_) {
                if (m->in_heap_list != 0U) all_blocks_[ab_w++] = m;
            }
            all_blocks_.resize(ab_w);
        }

        const auto&       topo        = dct8::detail::detected_cache_topology();
        const std::size_t min_nursery = (active_cnt <= 1U)
                                            ? std::min(resolved_collect_bytes_, topo.single_thread_nursery_bytes)
                                            : resolved_collect_bytes_;
        const std::size_t max_cap = std::max(resolved_collect_bytes_ * 2U, topo.default_collect_bytes * 3U);
        std::size_t       next_target = std::clamp(live_payload_bytes * 4U, min_nursery, max_cap);
        const std::uint64_t end_ns    = dct8::detail::now_ns();
        if (allow_adaptive_expand_ && cur_gc_start_ns_ > 0 && last_gc_end_ns_ > 0
            && cur_gc_start_ns_ > last_gc_end_ns_) {
            const std::uint64_t pause_ns = end_ns - cur_gc_start_ns_;
            const std::uint64_t mut_ns   = cur_gc_start_ns_ - last_gc_end_ns_;
            const std::size_t   prev_eff = effective_collect_bytes_.load(std::memory_order_relaxed);
            if (pause_ns * 5ULL > mut_ns) {
                next_target = std::min(max_cap, std::max(next_target, prev_eff + (prev_eff >> 1)));
            } else if (prev_eff > next_target) {
                next_target = prev_eff;
            }
        }
        last_gc_end_ns_ = end_ns;
        effective_collect_bytes_.store(next_target, std::memory_order_relaxed);

        // Return up to 50% of empty blocks to L2-affinitized active threads' per-stride LIFO lists.
        if (active_cnt > 0 && !empty_blocks_.empty()) {
            const std::size_t avg_cap =
                (active_cnt == 1U) ? empty_blocks_.size() : std::max<std::size_t>(8U, empty_blocks_.size() / (active_cnt * 2U));
            for (HeapAttachment* s = slots_head_.load(std::memory_order_relaxed); s != nullptr; s = s->next_slot) {
                s->assigned_worker_id = 0; // temporarily count returned blocks
            }
            std::size_t keep_idx = 0;
            for (std::size_t i = 0; i < empty_blocks_.size(); ++i) {
                BlockMeta*      eb = empty_blocks_[i];
                HeapAttachment* ow = eb->owner_slot;
                if (ow && ow->active.load(std::memory_order_relaxed) && ow->assigned_worker_id < avg_cap) {
                    ++ow->assigned_worker_id;
                    if (!can_use_local_eden()) nursery_blocks_.push_back(eb);
                    const std::uint16_t ew = eb->word_stride;
                    if (ew >= 2 && ew <= dct8::detail::kMaxSmallWords) ow->owned_free_by_w[ew].push_back(eb);
                    else ow->owned_free_any.push_back(eb);
                } else {
                    empty_blocks_[keep_idx++] = eb;
                }
            }
            empty_blocks_.resize(keep_idx);
        }

        block_mtx_.unlock();
    }

    void collect() noexcept {
        ThreadSlot* tls = dct8::detail::current_thread_slot_try();
        if (tls && tls->in_gc_internal) return;
        if (!tls || !tls->active_att || tls->active_heap != this) {
            std::unique_lock<std::mutex> lk(mtx_);
            if (active_threads_.load(std::memory_order_acquire) == 0
                && !gc_in_progress_.load(std::memory_order_relaxed)) {
                const std::uint64_t t0 = dct8::detail::now_ns();
                if (cfg_.barrier_mode != DCT8_BARRIER_NONE) {
                    seal_shared_roots_locked();
                } else {
                    prep_parallel_collection_locked(1, /*force_major=*/true);
                    run_parallel_mark_worker(0, 1);
                    run_finalizers_before_sweep_locked();
                    run_parallel_sweep_worker();
                    finish_parallel_collection_locked();
                    gc_requested_.store(false, std::memory_order_release);
                }
                const std::uint64_t pause = dct8::detail::now_ns() - t0;
                ++stats_.collections;
                ++stats_.major_collections;
                stats_.last_pause_ns = pause;
                if (pause > stats_.max_pause_ns) stats_.max_pause_ns = pause;
            }
            return;
        }

        force_major_next_ = true;
        gc_requested_.store(true, std::memory_order_release);
        broadcast_safepoint_flag(1U);
        enter_safepoint_internal(*tls, tls->active_att);
    }

    void read_stats(dct8_heap_stats* out) const noexcept {
        if (!out) return;
        std::lock_guard<std::mutex> lk(mtx_);
        dct8_heap_stats             st = stats_;
        for (HeapAttachment* s = slots_head_.load(std::memory_order_acquire); s != nullptr; s = s->next_slot) {
            const std::size_t ec = s->eden_collections.load(std::memory_order_relaxed);
            if (ec > 0) {
                st.collections += ec;
                st.minor_collections += ec;
                st.last_pause_ns = std::max(st.last_pause_ns, s->eden_last_pause_ns.load(std::memory_order_relaxed));
                st.max_pause_ns  = std::max(st.max_pause_ns, s->eden_max_pause_ns.load(std::memory_order_relaxed));
            }
        }
        st.traced_live_bytes = traced_live_bytes_.load(std::memory_order_relaxed);

        auto*        ml  = manual_ledger_.load(std::memory_order_acquire);
        std::int64_t man = ml ? ml->live_bytes.load(std::memory_order_relaxed) : 0;
        // Include currently active unretired MANUAL bump bins on attached threads
        for (HeapAttachment* s = slots_head_.load(std::memory_order_acquire); s != nullptr; s = s->next_slot) {
            if (!s->active.load(std::memory_order_acquire)) continue;
            ThreadSlot* t = __atomic_load_n(&s->tls, __ATOMIC_ACQUIRE);
            if (!t) continue;
            for (std::size_t i = 0; i < DCT8_HOT_BIN_COUNT; ++i) {
                BlockMeta* m = __atomic_load_n(&t->hot_meta[i].meta, __ATOMIC_ACQUIRE);
                if (m && m->reclaim_mode == DCT8_RECLAIM_MANUAL) {
                    const std::uintptr_t cur  = __atomic_load_n(&t->hot.bins[i].cursor, __ATOMIC_RELAXED);
                    const std::uintptr_t base = m->block_addr;
                    if (cur >= base && cur <= base + dct8::detail::kBlockSize) {
                        man += static_cast<std::int64_t>(cur - base);
                    }
                }
            }
            for (std::size_t i = 0; i < dct8::detail::kMediumClassCount; ++i) {
                BlockMeta* m = __atomic_load_n(&t->medium_meta[i].meta, __ATOMIC_ACQUIRE);
                if (m && m->reclaim_mode == DCT8_RECLAIM_MANUAL) {
                    const std::uintptr_t cur  = __atomic_load_n(&t->medium_bins[i].cursor, __ATOMIC_RELAXED);
                    const std::uintptr_t base = m->block_addr;
                    if (cur >= base && cur <= base + dct8::detail::kBlockSize) {
                        man += static_cast<std::int64_t>(cur - base);
                    }
                }
            }
        }
        st.manual_live_bytes = (man > 0) ? static_cast<std::uint64_t>(man) : 0ULL;
        *out                 = st;
    }

    void rollback_failed_ctor(void* ptr) noexcept {
        if (!ptr) return;
        const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(ptr);
        auto*                cl   = dct8::detail::chunk_layout_from_addr(addr);
        if (cl->header.magic != dct8::detail::kChunkMagic) return;
        if (cl->header.kind == dct8::detail::kChunkLargeSpan) {
            cl->header.large_needs_finalize.store(0, std::memory_order_relaxed);
            cl->header.large_is_noscan = 1;
            return;
        }
        if (cl->header.kind != dct8::detail::kChunkNormal) return;
        BlockMeta* m = dct8::detail::block_meta_from_addr(addr);
        if (!m) return;
        if (m->block_kind == dct8::detail::kBlockStride) {
            const std::uint32_t word_off = static_cast<std::uint32_t>((addr & dct8::detail::kBlockMask) >> 3);
            const std::uint32_t slot =
                static_cast<std::uint32_t>((static_cast<std::uint64_t>(word_off) * m->recip24) >> 24);
            if (slot < m->capacity) {
                m->alloc_bits[slot >> 6] &= ~(1ULL << (slot & 63U));
                m->fast_full_tag = 0;
            }
        } else if (m->block_kind == dct8::detail::kBlockSpanHead) {
            m->needs_finalize.store(0, std::memory_order_relaxed);
            m->is_noscan = 1;
        }
    }
};

// ============================================================================
// Per-Thread TLS Lifecycle (Apple ARM64 Fast TSD & Portable constinit ELF TLS)
// ============================================================================
namespace dct8::detail {

namespace {

void on_thread_exit(ThreadSlot* tls) noexcept {
    if (!tls) return;
    tls->trim_all_bins(/*orphan_manual=*/true);
    if (tls->active_heap != nullptr && tls->active_att != nullptr) {
        tls->active_heap->release_attachment(*tls, tls->active_att);
    }
}

void init_thread_slot(ThreadSlot* tls) noexcept {
    tls->hot.chunk_bitmap = global_chunk_bitmap();
    tls->stack_top        = os_thread_stack_top();
}

} // namespace

#if DCT8_FAST_APPLE_ARM64_TSD
namespace {
pthread_key_t g_tsd_key_fast = 0;

pthread_key_t ensure_tsd_key() noexcept {
    struct KeyHolder {
        pthread_key_t key = 0;
        KeyHolder() noexcept {
            if (::pthread_key_create(
                    &key, +[](void* p) {
                        if (p) {
                            auto* s = static_cast<ThreadSlot*>(p);
                            on_thread_exit(s);
                            s->~ThreadSlot();
                            std::free(s);
                        }
                    })
                != 0) {
                std::abort();
            }
            g_tsd_key_fast = key;
        }
    };
    static KeyHolder holder;
    return holder.key;
}
} // namespace

ThreadSlot* current_thread_slot_try() noexcept {
    const pthread_key_t k = g_tsd_key_fast;
    if (DCT8_UNLIKELY(k == 0)) return nullptr;
    const std::uintptr_t tsd_base = __arm_rsr64("tpidrro_el0") & ~std::uintptr_t{7};
    return static_cast<ThreadSlot*>(reinterpret_cast<void**>(tsd_base)[k]);
}

DCT8_NOINLINE ThreadSlot* current_thread_slot_get() noexcept {
    const pthread_key_t  k        = ensure_tsd_key();
    const std::uintptr_t tsd_base = __arm_rsr64("tpidrro_el0") & ~std::uintptr_t{7};
    if (auto* existing = static_cast<ThreadSlot*>(reinterpret_cast<void**>(tsd_base)[k])) {
        return existing;
    }
    void* mem = nullptr;
    if (::posix_memalign(&mem, alignof(ThreadSlot), sizeof(ThreadSlot)) != 0) std::abort();
    auto* st = ::new (mem) ThreadSlot{};
    init_thread_slot(st);
    ::pthread_setspecific(k, st);
    return st;
}
#else
namespace {
DCT8_HIDDEN constinit thread_local ThreadSlot g_portable_tls{};

struct PortableTlsCleanup {
    bool armed = false;
    ~PortableTlsCleanup() {
        if (armed) on_thread_exit(&g_portable_tls);
    }
};

thread_local PortableTlsCleanup g_portable_tls_cleanup{};
} // namespace

ThreadSlot* current_thread_slot_try() noexcept {
    return g_portable_tls.hot.chunk_bitmap != nullptr ? &g_portable_tls : nullptr;
}

DCT8_NOINLINE ThreadSlot* current_thread_slot_get() noexcept {
    if (DCT8_UNLIKELY(g_portable_tls.hot.chunk_bitmap == nullptr)) {
        init_thread_slot(&g_portable_tls);
        g_portable_tls_cleanup.armed = true;
    }
    return &g_portable_tls;
}
#endif

DCT8_NOINLINE ThreadSlot* current_thread_slot_cached() noexcept {
    if (auto* p = current_thread_slot_try()) return p;
    return current_thread_slot_get();
}

// ----------------------------------------------------------------------------
// POSIX fork() Heap Hooks (called from va_pool.cpp pthread_atfork)
// ----------------------------------------------------------------------------
void heap_atfork_prepare(dct8_heap* heap) noexcept {
    if (!heap) return;
    heap->mtx_.lock();
    heap->type_mtx_.lock();
    heap->block_mtx_.lock();
    heap->worklist_mtx_.lock();
}

void heap_atfork_parent(dct8_heap* heap) noexcept {
    if (!heap) return;
    heap->worklist_mtx_.unlock();
    heap->block_mtx_.unlock();
    heap->type_mtx_.unlock();
    heap->mtx_.unlock();
}

void heap_atfork_child(dct8_heap* heap) noexcept {
    if (!heap) return;
    ThreadSlot* cur_tls = current_thread_slot_try();

    // Prune dead parent threads' attachments & retire/orphan their active MANUAL blocks!
    std::size_t alive_threads = 0;
    for (HeapAttachment* s = heap->slots_head_.load(std::memory_order_relaxed); s != nullptr; s = s->next_slot) {
        if (s->tls == cur_tls && cur_tls != nullptr && cur_tls->active_heap == heap) {
            ++alive_threads;
        } else {
            if (s->tls != nullptr) {
                // Dead parent thread: retire & orphan any open MANUAL blocks so child frees reclaim!
                s->tls->trim_all_bins(/*orphan_manual=*/true);
                s->tls = nullptr;
            }
            heap->drain_slot_eden_to_global_locked(s);
            s->active.store(false, std::memory_order_relaxed);
            s->in_foreign.store(false, std::memory_order_relaxed);
            s->in_gc_helper.store(false, std::memory_order_relaxed);
            s->nesting = 0;
        }
    }
    heap->active_threads_.store(alive_threads, std::memory_order_relaxed);
    heap->gc_in_progress_.store(false, std::memory_order_relaxed);
    heap->gc_requested_.store(false, std::memory_order_relaxed);

    heap->worklist_mtx_.unlock();
    heap->block_mtx_.unlock();
    heap->type_mtx_.unlock();
    heap->mtx_.unlock();
}

// ----------------------------------------------------------------------------
// Interposition & Layer-2 Compiled Slow Paths
// ----------------------------------------------------------------------------
DCT8_NOINLINE void* interpose_alloc_slow(std::size_t bytes, std::size_t align) noexcept {
    ThreadSlot* tls = current_thread_slot_try();
    if (DCT8_LIKELY(!tls || !tls->active_heap || tls->in_gc_internal)) {
        if (align > alignof(std::max_align_t)) {
            void* p = nullptr;
            if (::posix_memalign(&p, align, std::max<std::size_t>(bytes, 8U)) != 0) return nullptr;
            return p;
        }
        return std::malloc(std::max<std::size_t>(bytes, 1U));
    }

    dct8_heap*        heap       = tls->active_heap;
    const std::size_t eff_align  = std::max<std::size_t>(align < 8U ? 8U : align, 8U);
    const std::size_t aligned_sz = align_up(std::max<std::size_t>(bytes, kMinStrideBytes), eff_align);

    if (aligned_sz <= kMaxSmallSize && eff_align <= kMaxSmallSize) {
        const std::uint16_t w = static_cast<std::uint16_t>(aligned_sz >> 3);
        dct8_bump_bin&      bin = tls->cpp_bins.untyped[w];
        const std::uintptr_t p  = bin.cursor;
        if (p != 0 && p + aligned_sz <= bin.limit) {
            bin.cursor = p + aligned_sz;
            return reinterpret_cast<void*>(p);
        }
        tls->cpp_bins.dirty_untyped |= (1ULL << w);
        const std::uintptr_t np = heap->refill_traced_bin(
            *tls, tls->active_att, bin, tls->cpp_bins.untyped_meta[w], static_cast<std::uint16_t>(aligned_sz), 0,
            DCT8_RECLAIM_TRACED, DCT8_SCAN_CONSERVATIVE, ~0ULL, 0ULL, nullptr, nullptr);
        if (!np) return nullptr;
        bin.cursor = np + aligned_sz;
        return reinterpret_cast<void*>(np);
    }

    // Tier 2 (320B..8KiB), Tier 3 (>8KiB), or kLargeSpan (>3936KiB) via type 0 (untyped conservative)!
    return heap->alloc_from_type(*tls, 0, bytes, eff_align);
}

// Compiled Layer-2 C++ helpers declared in <dct8/gc.hpp>
void* cpp_alloc_typed_slow(dct8_thread_hot* tls_hot,
                           std::size_t      stride,
                           std::uint64_t    ptr_mask,
                           bool             is_noscan) noexcept {
    auto* tls = reinterpret_cast<ThreadSlot*>(tls_hot);
    if (DCT8_UNLIKELY(!tls || !tls->active_heap)) return nullptr;
    dct8_heap*          heap = tls->active_heap;
    const std::uint16_t w    = static_cast<std::uint16_t>(stride >> 3);
    if (is_noscan) {
        tls->cpp_bins.dirty_noscan |= (1ULL << w);
        dct8_bump_bin&       bin = tls->cpp_bins.noscan[w];
        const std::uintptr_t p   = heap->refill_traced_bin(
            *tls, tls->active_att, bin, tls->cpp_bins.noscan_meta[w], static_cast<std::uint16_t>(stride), 0,
            DCT8_RECLAIM_TRACED, DCT8_SCAN_POINTER_FREE, 0ULL, 0ULL, nullptr, nullptr);
        if (!p) return nullptr;
        bin.cursor = p + stride;
        return reinterpret_cast<void*>(p);
    }
    tls->cpp_bins.dirty_scan |= (1ULL << w);
    dct8_bump_bin&       bin = tls->cpp_bins.scan[w];
    const std::uintptr_t p   = heap->refill_traced_bin(
        *tls, tls->active_att, bin, tls->cpp_bins.scan_meta[w], static_cast<std::uint16_t>(stride), 0,
        DCT8_RECLAIM_TRACED, DCT8_SCAN_BITMAP64, ptr_mask, 0ULL, nullptr, nullptr);
    if (!p) return nullptr;
    tls->cpp_bins.scan_masks[w] = ptr_mask;
    bin.cursor                  = p + stride;
    return reinterpret_cast<void*>(p);
}

void* cpp_alloc_fin_slow(dct8_thread_hot* tls_hot,
                         std::size_t      stride,
                         std::size_t      align,
                         std::uint8_t     scan_kind,
                         std::uint64_t    ptr_mask,
                         dct8_finalize_fn finalize_fn,
                         const void*      fin_tag) noexcept {
    auto* tls = reinterpret_cast<ThreadSlot*>(tls_hot);
    if (DCT8_UNLIKELY(!tls || !tls->active_heap)) return nullptr;
    dct8_heap*          heap      = tls->active_heap;
    const std::uint16_t eff_align = static_cast<std::uint16_t>(std::max<std::size_t>(align < 8U ? 8U : align, 8U));
    const dct8_type_id  tid       = heap->get_or_register_cpp_type(
        static_cast<std::uint32_t>(stride), eff_align, scan_kind, ptr_mask, finalize_fn, nullptr);
    dct8_bump_bin&       bin = tls->cpp_bins.fin_bin;
    const std::uintptr_t p   = heap->refill_traced_bin(
        *tls, tls->active_att, bin, tls->cpp_bins.fin_meta, static_cast<std::uint16_t>(stride), tid,
        DCT8_RECLAIM_TRACED, scan_kind, ptr_mask, 0ULL, nullptr, finalize_fn);
    if (!p) return nullptr;
    tls->cpp_bins.fin_tag = fin_tag;
    bin.cursor            = p + stride;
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
    if (DCT8_UNLIKELY(!tls || !tls->active_heap)) return nullptr;
    dct8_heap*          heap      = tls->active_heap;
    const std::uint16_t eff_align = static_cast<std::uint16_t>(std::max<std::size_t>(align < 8U ? 8U : align, 8U));
    const std::size_t   raw       = align_up(std::max<std::size_t>(bytes, kMinStrideBytes), eff_align);
    const dct8_type_id  tid       = heap->get_or_register_cpp_type(
        static_cast<std::uint32_t>(raw), eff_align, scan_kind, ptr_mask, finalize_fn, trace_fn);
    return heap->alloc_from_type(*tls, tid, bytes, eff_align);
}

void* cpp_alloc_vec_buf(dct8_thread_hot* tls_hot,
                        std::size_t      bytes,
                        std::size_t      align,
                        std::uint8_t     vec_kind,
                        dct8_trace_fn    trace_fn) noexcept {
    auto* tls = reinterpret_cast<ThreadSlot*>(tls_hot);
    if (DCT8_UNLIKELY(!tls || !tls->active_heap)) return nullptr;
    dct8_heap*   heap = tls->active_heap;
    dct8_type_id tid  = heap->vec_noscan_type_id_;
    if (vec_kind == 1U) {
        tid = heap->vec_ptr_range_type_id_;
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
    // Trap deterministically if unattached or attached to a different heap!
    if (DCT8_UNLIKELY(!tls || !expected_heap || tls->active_heap != expected_heap)) {
        std::abort();
    }
    const std::uint8_t sk = is_noscan ? DCT8_SCAN_POINTER_FREE : DCT8_SCAN_CONSERVATIVE;
    const dct8_type_id tid =
        is_noscan ? expected_heap->vec_noscan_type_id_ : static_cast<dct8_type_id>(0);
    if (tid == 0) {
        return expected_heap->alloc_from_type(*tls, 0, bytes, align);
    }
    (void)sk;
    return expected_heap->alloc_from_type(*tls, tid, bytes, align);
}

void* cpp_scope_fast_bins(dct8_thread_hot* tls_hot) noexcept {
    auto* tls = reinterpret_cast<ThreadSlot*>(tls_hot);
    return tls ? static_cast<void*>(&tls->cpp_bins) : nullptr;
}

} // namespace dct8::detail

// ============================================================================
// C-ABI Heap / Thread / Safepoint / Allocation / Root Exports (called by jit_abi.cpp)
// ============================================================================
namespace dct8::detail {

dct8_heap_t* abi_heap_create(const dct8_heap_config* cfg) noexcept {
    void* mem = nullptr;
    if (::posix_memalign(&mem, alignof(dct8_heap), sizeof(dct8_heap)) != 0) return nullptr;
    return ::new (mem) dct8_heap(cfg);
}

void abi_heap_destroy(dct8_heap_t* heap) noexcept {
    if (!heap) return;
    heap->~dct8_heap();
    std::free(heap);
}

void abi_heap_collect(dct8_heap_t* heap) noexcept {
    if (heap) heap->collect();
}

void abi_heap_stats_read(const dct8_heap_t* heap, dct8_heap_stats* out) noexcept {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    if (!heap) {
        out->manual_live_bytes = read_orphaned_manual_bytes();
        return;
    }
    heap->read_stats(out);
}

dct8_type_handle abi_register_type(dct8_heap_t* heap, const dct8_type_meta* meta) noexcept {
    if (!heap) return {DCT8_INVALID_TYPE, DCT8_NO_HOT_BIN, 0};
    return heap->register_type(meta);
}

dct8_thread_hot* abi_tls_hot() noexcept {
    return &current_thread_slot_get()->hot;
}

std::uint64_t abi_thread_attach(dct8_heap_t* heap, std::uintptr_t stack_hi_hint) noexcept {
    if (!heap) return 0ULL;
    ThreadSlot* tls = current_thread_slot_get();
    auto&       stk = g_attach_stack;

    const std::size_t idx = stk.frames.size();
    stk.frames.push_back(SavedOuterFrame{});
    SavedOuterFrame&  fr  = stk.frames.back();

    if (tls->active_heap == heap && tls->active_att != nullptr) {
        ++tls->active_att->nesting;
        fr.kind      = 2;
        fr.prev_heap = heap;
        fr.prev_att  = tls->active_att;
        fr.saved     = nullptr;
        return (static_cast<std::uint64_t>(idx + 1U) << 8) | 2ULL;
    }

    const std::uintptr_t fp_addr   = reinterpret_cast<std::uintptr_t>(__builtin_frame_address(0));
    const std::uintptr_t base_hint = (stack_hi_hint > fp_addr) ? stack_hi_hint : (fp_addr + 4096U);
    const std::uintptr_t hi_addr =
        (tls->stack_top > fp_addr + 64U) ? std::min<std::uintptr_t>(base_hint, tls->stack_top - 64U) : base_hint;

    if (tls->active_heap != nullptr && tls->active_att != nullptr) {
        // Nested attach to a DIFFERENT heap: trim outer heap's active bins first so outer GC
        // never observes uninitialized bump tails, then park outer attachment in_foreign.
        fr.kind      = 3;
        fr.prev_heap = tls->active_heap;
        fr.prev_att  = tls->active_att;
        fr.saved     = nullptr;

        tls->trim_all_bins(/*orphan_manual=*/false);
        (void)_setjmp(fr.prev_att->reg_snapshot);
        std::uintptr_t sp_outer = 0;
        asm volatile("" : "+m"(sp_outer));
        fr.prev_att->safepoint_sp_lo.store(&sp_outer, std::memory_order_release);
        fr.prev_att->in_foreign.store(true, std::memory_order_seq_cst);
        if (fr.prev_heap->gc_requested_.load(std::memory_order_seq_cst)) {
            fr.prev_heap->helper_arrivals_.fetch_add(1U, std::memory_order_acq_rel);
            fr.prev_heap->ulock_notify_one(fr.prev_heap->helper_arrivals_);
        }
    } else {
        fr.kind      = 1;
        fr.prev_heap = nullptr;
        fr.prev_att  = nullptr;
        fr.saved     = nullptr;
    }

    HeapAttachment* att = heap->acquire_attachment(*tls, reinterpret_cast<const std::uintptr_t*>(hi_addr));
    tls->active_heap    = heap;
    tls->active_att     = att;
    return (static_cast<std::uint64_t>(idx + 1U) << 8) | static_cast<std::uint64_t>(fr.kind);
}

void abi_thread_detach(std::uint64_t attach_token) noexcept {
    if (attach_token == 0ULL) return;
    ThreadSlot* tls = current_thread_slot_try();
    auto&       stk = g_attach_stack;
    if (!tls || stk.frames.empty()) return;

    const std::size_t expected_idx = static_cast<std::size_t>(attach_token >> 8) - 1U;
    if (expected_idx + 1U != stk.frames.size()) return;
    const SavedOuterFrame fr = stk.frames.back();
    stk.frames.pop_back();

    if (fr.kind == 2) {
        if (tls->active_att && tls->active_att->nesting > 0) --tls->active_att->nesting;
        return;
    }

    if (tls->active_heap && tls->active_att) {
        tls->active_heap->release_attachment(*tls, tls->active_att);
    }

    if (fr.kind == 3 && fr.prev_heap && fr.prev_att) {
        // Dekker exit from outer heap's in_foreign state: re-park as foreign while GC runs!
        for (;;) {
            fr.prev_att->in_foreign.store(false, std::memory_order_seq_cst);
            if (!fr.prev_heap->gc_in_progress_.load(std::memory_order_seq_cst)) break;
            fr.prev_att->in_foreign.store(true, std::memory_order_seq_cst);
            fr.prev_heap->helper_arrivals_.fetch_add(1U, std::memory_order_seq_cst);
            fr.prev_heap->ulock_notify_one(fr.prev_heap->helper_arrivals_);
            std::unique_lock<std::mutex> lk(fr.prev_heap->mtx_);
            fr.prev_heap->parked_waiters_.fetch_add(1U, std::memory_order_seq_cst);
            fr.prev_heap->cv_gc_done_.wait(
                lk, [&] { return !fr.prev_heap->gc_in_progress_.load(std::memory_order_seq_cst); });
            fr.prev_heap->parked_waiters_.fetch_sub(1U, std::memory_order_acq_rel);
        }
        fr.prev_att->safepoint_sp_lo.store(nullptr, std::memory_order_release);

        tls->active_heap = fr.prev_heap;
        tls->active_att  = fr.prev_att;
        __atomic_store_n(&tls->hot.safepoint_flag,
                         fr.prev_heap->gc_requested_.load(std::memory_order_acquire) ? 1U : 0U, __ATOMIC_RELEASE);
    }
}

void abi_safepoint(dct8_thread_hot* tls_hot) noexcept {
    auto* tls = reinterpret_cast<ThreadSlot*>(tls_hot ? tls_hot : abi_tls_hot());
    if (DCT8_LIKELY(!tls || !tls->active_heap || !tls->active_att)) return;
    if (DCT8_UNLIKELY(tls->active_heap->gc_requested_.load(std::memory_order_acquire))) {
        tls->active_heap->enter_safepoint_internal(*tls, tls->active_att);
    }
}

// Single Compiled Dekker-Safe Foreign Trampoline (fixes Defect #6 dangling stack frame!)
DCT8_NOINLINE void abi_foreign_call(dct8_thread_hot* tls_hot, void (*fn)(void*), void* ctx) noexcept {
    if (!fn) return;
    ThreadSlot* tls = tls_hot ? reinterpret_cast<ThreadSlot*>(tls_hot) : current_thread_slot_try();
    if (!tls || !tls->active_heap || !tls->active_att) {
        fn(ctx);
        return;
    }

    dct8_heap*      saved_heap = tls->active_heap;
    HeapAttachment* att        = tls->active_att;

    // 1. Capture callee-saved registers & frozen stack watermark inside THIS frame (stays alive across fn!).
    (void)_setjmp(att->reg_snapshot);
    std::uintptr_t sp_freeze = 0;
    asm volatile("" : "+m"(sp_freeze));

    // 2. Trim bins & detach active_heap so dct8::interpose bypasses directly to std::malloc!
    tls->trim_all_bins(/*orphan_manual=*/false);
    tls->active_heap = nullptr;
    __atomic_store_n(&tls->hot.safepoint_flag, 0U, __ATOMIC_RELEASE);

    // 3. Dekker entry: publish sp_freeze + in_foreign = true with seq_cst, then check gc_requested.
    att->safepoint_sp_lo.store(&sp_freeze, std::memory_order_release);
    att->in_foreign.store(true, std::memory_order_seq_cst);
    if (saved_heap->gc_requested_.load(std::memory_order_seq_cst)) {
        saved_heap->helper_arrivals_.fetch_add(1U, std::memory_order_acq_rel);
        saved_heap->ulock_notify_one(saved_heap->helper_arrivals_);
    }

    // 4. Execute foreign / blocking / RT code with 0.0 ns GC interference!
    fn(ctx);

    // 5. Dekker exit: clear in_foreign, check gc_in_progress_; if GC is running, re-park as foreign
    //    so the coordinator's all_active_threads_parked() never stalls waiting on us!
    for (;;) {
        att->in_foreign.store(false, std::memory_order_seq_cst);
        if (!saved_heap->gc_in_progress_.load(std::memory_order_seq_cst)) break;
        att->in_foreign.store(true, std::memory_order_seq_cst);
        saved_heap->helper_arrivals_.fetch_add(1U, std::memory_order_seq_cst);
        saved_heap->ulock_notify_one(saved_heap->helper_arrivals_);
        std::unique_lock<std::mutex> lk(saved_heap->mtx_);
        saved_heap->parked_waiters_.fetch_add(1U, std::memory_order_seq_cst);
        saved_heap->cv_gc_done_.wait(lk, [&] { return !saved_heap->gc_in_progress_.load(std::memory_order_seq_cst); });
        saved_heap->parked_waiters_.fetch_sub(1U, std::memory_order_acq_rel);
    }
    att->safepoint_sp_lo.store(nullptr, std::memory_order_release);
    tls->active_heap = saved_heap;
    __atomic_store_n(&tls->hot.safepoint_flag, saved_heap->gc_requested_.load(std::memory_order_acquire) ? 1U : 0U,
                     __ATOMIC_RELEASE);
}

void* abi_alloc_slow(dct8_thread_hot* tls_hot, dct8_type_id type_id) noexcept {
    ThreadSlot* tls = tls_hot ? reinterpret_cast<ThreadSlot*>(tls_hot) : current_thread_slot_try();
    if (!tls || !tls->active_heap) return nullptr;
    return tls->active_heap->alloc_from_type(*tls, type_id, 0, 0);
}

void* abi_alloc_bytes(dct8_thread_hot* tls_hot, dct8_type_id type_id, std::size_t bytes, std::size_t align) noexcept {
    ThreadSlot* tls = tls_hot ? reinterpret_cast<ThreadSlot*>(tls_hot) : current_thread_slot_try();
    if (!tls || !tls->active_heap) return nullptr;
    return tls->active_heap->alloc_from_type(*tls, type_id, bytes, align);
}

std::uintptr_t* abi_root_alloc(dct8_heap_t* heap, std::uintptr_t init_ptr) noexcept {
    return heap ? heap->alloc_root_slot(init_ptr) : nullptr;
}

void abi_root_free(dct8_heap_t* heap, std::uintptr_t* slot) noexcept {
    if (heap && slot) heap->free_root_slot(slot);
}

void abi_root_set(dct8_heap_t* heap, std::uintptr_t* slot, std::uintptr_t new_ptr) noexcept {
    if (heap && slot) heap->set_root_slot(slot, new_ptr);
}

std::uint32_t abi_add_root_walker(dct8_heap_t* heap, dct8_root_walker_fn fn, void* ctx) noexcept {
    return heap ? heap->add_root_walker(fn, ctx) : 0U;
}

void abi_remove_root_walker(dct8_heap_t* heap, std::uint32_t walker_id) noexcept {
    if (heap && walker_id != 0U) heap->remove_root_walker(walker_id);
}

} // namespace dct8::detail
