// SPDX-License-Identifier: MIT
// Mandatory Google Highway Multi-Target Dynamic-Dispatch SIMD Mark & Sweep Kernels.
// This is the ONLY translation unit in DCT8 that includes <hwy/...>.
#ifndef DCT8_MARK_SWEEP_SIMD_COMMON_INCLUDED
#define DCT8_MARK_SWEEP_SIMD_COMMON_INCLUDED

#include "internal.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstring>
#include <utility>

#endif // DCT8_MARK_SWEEP_SIMD_COMMON_INCLUDED

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "mark_sweep_simd.cpp"
#include "hwy/foreach_target.h" // IWYU pragma: keep
#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();
namespace dct8::detail::HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

inline constexpr std::uint64_t SWAR_EVEN_BITS_2B = 0x5555555555555555ULL;

HWY_INLINE std::uint64_t swar_valid_lanes_2b(std::size_t lim) noexcept {
    if (lim == 0U) return 0ULL;
    if (lim >= 32U) return SWAR_EVEN_BITS_2B;
    return SWAR_EVEN_BITS_2B & ((1ULL << (lim * 2U)) - 1ULL);
}

HWY_INLINE std::uint64_t swar_match_2b(std::uint64_t tags,
                                       std::uint64_t rep_tag_2b,
                                       std::uint64_t valid_lanes_mask) noexcept {
    const std::uint64_t x = tags ^ rep_tag_2b;
    return (~x & (~x >> 1U)) & valid_lanes_mask;
}

HWY_INLINE bool check_chunk_bitmap_fast(const std::uint64_t* bm, std::uintptr_t addr) noexcept {
    const std::uintptr_t idx = addr >> kChunkShift;
    if (HWY_UNLIKELY(idx >= DCT8_CHUNK_BITMAP_BITS)) {
        return ::dct8_in_managed_pool_slow(reinterpret_cast<const void*>(addr)) != 0U;
    }
    const std::uint64_t w = __atomic_load_n(&bm[idx >> 6], __ATOMIC_ACQUIRE);
    return ((w >> (idx & 63U)) & 1ULL) != 0ULL;
}

HWY_INLINE void enqueue_block_work(BlockMeta* m, InternalVec<BlockMeta*>& local_q) noexcept {
    const std::uint32_t prev = m->work_state.exchange(kWorkDirty, std::memory_order_acq_rel);
    if (prev == kWorkIdle) {
        local_q.push_back(m);
    }
}

struct BatchMarkAcc {
    BlockMeta*               m             = nullptr;
    std::uint32_t            sw            = 0;
    std::uint64_t            bits          = 0;
    const MarkContext*       ctx           = nullptr;

    HWY_INLINE void flush() noexcept {
        if (!m || bits == 0) return;
        if (ctx->pin_blocks && m->pinned.load(std::memory_order_relaxed) == 0U) {
            m->pinned.store(1U, std::memory_order_relaxed);
        }
        if (ctx->single_worker) {
            const std::uint64_t existing     = m->mark_bits[sw].load(std::memory_order_relaxed);
            const std::uint64_t newly_marked = bits & ~existing;
            if (newly_marked != 0) {
                m->mark_bits[sw].store(existing | newly_marked, std::memory_order_relaxed);
                if (m->touched_epoch.load(std::memory_order_relaxed) != ctx->live_epoch) {
                    m->touched_epoch.store(ctx->live_epoch, std::memory_order_relaxed);
                }
                if (m->is_noscan == 0U) {
                    const std::uint64_t prev_pend = m->pending_slots[sw].load(std::memory_order_relaxed);
                    m->pending_slots[sw].store(prev_pend | newly_marked, std::memory_order_relaxed);
                    if (prev_pend == 0) {
                        const std::uint32_t prev_ws = m->work_state.load(std::memory_order_relaxed);
                        m->work_state.store(kWorkDirty, std::memory_order_relaxed);
                        if (prev_ws == kWorkIdle) ctx->local_q->push_back(m);
                    }
                }
            }
            bits = 0;
            return;
        }
        const std::uint64_t existing = m->mark_bits[sw].load(std::memory_order_relaxed);
        const std::uint64_t todo     = bits & ~existing;
        if (todo != 0) {
            const std::uint64_t prev         = m->mark_bits[sw].fetch_or(todo, std::memory_order_relaxed);
            const std::uint64_t newly_marked = todo & ~prev;
            if (newly_marked != 0) {
                if (m->touched_epoch.load(std::memory_order_relaxed) != ctx->live_epoch) {
                    m->touched_epoch.store(ctx->live_epoch, std::memory_order_relaxed);
                }
                if (m->is_noscan == 0U) {
                    const std::uint64_t prev_pend =
                        m->pending_slots[sw].fetch_or(newly_marked, std::memory_order_release);
                    if (prev_pend == 0) {
                        enqueue_block_work(m, *ctx->local_q);
                    }
                }
            }
        }
        bits = 0;
    }

    HWY_INLINE void add_stride_block(BlockMeta* dst_m, std::uintptr_t addr) noexcept {
        if (ctx->filter_eden != nullptr && dst_m->eden_slot.load(std::memory_order_relaxed) != ctx->filter_eden) {
            return;
        }
        if (ctx->minor_gc && dst_m->wp_state.load(std::memory_order_relaxed) != kWpNursery) return;
        if (dst_m->reclaim_mode == DCT8_RECLAIM_MANUAL) return;
        if (ctx->saw_young != nullptr && dst_m->wp_state.load(std::memory_order_relaxed) == kWpNursery) {
            *ctx->saw_young = true;
        }

        const std::uint32_t word_off = static_cast<std::uint32_t>((addr & kBlockMask) >> 3);
        const std::uint32_t slot =
            static_cast<std::uint32_t>((static_cast<std::uint64_t>(word_off) * dst_m->recip24) >> 24);
        if (slot >= dst_m->capacity) {
            if (ctx->pin_blocks && dst_m->pinned.load(std::memory_order_relaxed) == 0U) {
                dst_m->pinned.store(1U, std::memory_order_relaxed);
            }
            return;
        }
        const std::uint32_t dsw  = slot >> 6;
        const std::uint64_t sbit = 1ULL << (slot & 63U);
        if ((dst_m->alloc_bits[dsw] & sbit) == 0ULL) {
            if (ctx->pin_blocks && dst_m->pinned.load(std::memory_order_relaxed) == 0U) {
                dst_m->pinned.store(1U, std::memory_order_relaxed);
            }
            return;
        }
        if (dst_m == m && dsw == sw) {
            bits |= sbit;
            return;
        }
        flush();
        m    = dst_m;
        sw   = dsw;
        bits = sbit;
    }

    HWY_INLINE void mark_tier3_span(BlockMeta* head) noexcept {
        if (ctx->filter_eden != nullptr && head->eden_slot.load(std::memory_order_relaxed) != ctx->filter_eden) {
            return;
        }
        if (head->owner_heap_id != ctx->heap_id) return;
        if (head->reclaim_mode == DCT8_RECLAIM_MANUAL) return;
        if (ctx->minor_gc && head->wp_state.load(std::memory_order_relaxed) != kWpNursery) return;
        if (ctx->saw_young != nullptr && head->wp_state.load(std::memory_order_relaxed) == kWpNursery) {
            *ctx->saw_young = true;
        }

        const std::uint8_t prev = ctx->single_worker
                                      ? [&]() noexcept {
                                            const std::uint8_t old = head->touched_epoch.load(std::memory_order_relaxed);
                                            head->touched_epoch.store(ctx->live_epoch, std::memory_order_relaxed);
                                            return old;
                                        }()
                                      : head->touched_epoch.exchange(ctx->live_epoch, std::memory_order_acq_rel);
        if (prev != ctx->live_epoch && head->is_noscan == 0U && ctx->tier3_q != nullptr) {
            ctx->tier3_q->push_back(head);
        }
    }

    HWY_INLINE void mark_large_span(ChunkHeader* ch, std::uintptr_t cand) noexcept {
        if (ctx->filter_eden != nullptr && ch->large_eden_slot.load(std::memory_order_relaxed) != ctx->filter_eden) {
            return;
        }
        if (ch->owner_heap_id != ctx->heap_id) return;
        if (ch->large_reclaim_mode == DCT8_RECLAIM_MANUAL) return;
        if (ctx->minor_gc && ch->large_wp_state.load(std::memory_order_relaxed) != kWpNursery) return;
        if (cand < ch->large_payload_addr || cand >= ch->large_payload_addr + ch->large_payload_bytes) return;
        if (ctx->saw_young != nullptr && ch->large_wp_state.load(std::memory_order_relaxed) == kWpNursery) {
            *ctx->saw_young = true;
        }

        const std::uint8_t prev = ctx->single_worker
                                      ? [&]() noexcept {
                                            const std::uint8_t old =
                                                ch->large_marked_epoch.load(std::memory_order_relaxed);
                                            ch->large_marked_epoch.store(ctx->live_epoch, std::memory_order_relaxed);
                                            return old;
                                        }()
                                      : ch->large_marked_epoch.exchange(ctx->live_epoch, std::memory_order_acq_rel);
        if (prev != ctx->live_epoch && ch->large_is_noscan == 0U && ctx->large_q != nullptr) {
            ctx->large_q->push_back(ch);
        }
    }

    HWY_INLINE void resolve_candidate(std::uintptr_t cand) noexcept {
        if (HWY_UNLIKELY((cand - ctx->min_addr) >= ctx->addr_span)) return;
        if (check_chunk_bitmap_fast(ctx->chunk_bitmap, cand)) {
            // Check parallel continuation_bitmap BEFORE touching ChunkHeader or <160 KiB filter!
            const std::uintptr_t idx = cand >> kChunkShift;
            if (HWY_UNLIKELY(ctx->continuation_bitmap != nullptr && idx < DCT8_CHUNK_BITMAP_BITS
                             && ((__atomic_load_n(&ctx->continuation_bitmap[idx >> 6], __ATOMIC_ACQUIRE)
                                  >> (idx & 63U))
                                 & 1ULL)
                                    != 0ULL)) {
                std::uintptr_t head_idx = idx;
                while (head_idx > 0
                       && ((__atomic_load_n(&ctx->continuation_bitmap[head_idx >> 6], __ATOMIC_ACQUIRE)
                            >> (head_idx & 63U))
                           & 1ULL)
                              != 0ULL) {
                    --head_idx;
                }
                auto* head_cl = reinterpret_cast<ChunkLayout*>(head_idx << kChunkShift);
                if (head_cl->header.magic == kChunkMagic && head_cl->header.kind == kChunkLargeSpan) {
                    mark_large_span(&head_cl->header, cand);
                }
                return;
            }
            if (HWY_UNLIKELY(idx >= DCT8_CHUNK_BITMAP_BITS && ctx->has_large_spans)) {
                if (ChunkHeader* ch = pool_find_large_span_interior(cand)) {
                    mark_large_span(ch, cand);
                    return;
                }
            }
            ChunkLayout* cl = chunk_layout_from_addr(cand);
            if (HWY_LIKELY(cl->header.kind == kChunkNormal)) {
                // Strictly reject chunk metadata header (< 160 KiB, block_idx < 5) on normal chunks!
                const std::size_t bi = block_idx_from_addr(cand);
                if (HWY_UNLIKELY(bi < kHeaderBlocks)) return;
                BlockMeta* dst_m = &cl->metas[bi];
                if (ctx->filter_eden != nullptr
                    && dst_m->eden_slot.load(std::memory_order_relaxed) != ctx->filter_eden) {
                    return;
                }
                if (dst_m->owner_heap_id != ctx->heap_id) return;
                const std::uint8_t bk = dst_m->block_kind;
                if (HWY_LIKELY(bk == kBlockStride)) {
                    add_stride_block(dst_m, cand);
                } else if (bk == kBlockSpanHead) {
                    mark_tier3_span(dst_m);
                } else if (bk == kBlockSpanFollower && dst_m->span_blocks > 0
                           && bi >= kHeaderBlocks + dst_m->span_blocks) {
                    mark_tier3_span(&cl->metas[bi - dst_m->span_blocks]);
                }
                return;
            }
            if (cl->header.kind == kChunkLargeSpan) {
                mark_large_span(&cl->header, cand);
                return;
            }
        }
    }
};

struct CallbackMarkSink {
    BatchMarkAcc* acc;
};

void callback_mark_trampoline(void* mark_ctx, const void* child_ptr) {
    if (!child_ptr) return;
    auto* sink = static_cast<CallbackMarkSink*>(mark_ctx);
    sink->acc->resolve_candidate(reinterpret_cast<std::uintptr_t>(child_ptr));
}

void MarkSinglePtrImpl(const MarkContext& ctx, std::uintptr_t cand) {
    if (cand == 0 || ctx.addr_span == 0) return;
    BatchMarkAcc acc{nullptr, 0, 0, &ctx};
    acc.resolve_candidate(cand);
    acc.flush();
}

#if defined(__SANITIZE_THREAD__) || (defined(__has_feature) && __has_feature(thread_sanitizer))
// Conservative stack scanning intentionally reads arbitrary words in [sp_lo .. sp_hi],
// including ASan redzones and caller-stack output structs mutated by `dct8_foreign_call`
// callbacks while the mutator thread is `in_foreign` (prohibited from writing new GC roots).
// Isolate no_sanitize("thread") strictly to that stack-word load so all heap/root/metadata
// accesses remain 100% TSan-instrumented.
DCT8_NO_ASAN DCT8_NO_TSAN DCT8_NOINLINE std::uintptr_t load_conservative_stack_word(const std::uint64_t* p) noexcept {
    return static_cast<std::uintptr_t>(*p);
}
#endif

DCT8_NO_ASAN void ScanRawRangeImpl(const MarkContext&    ctx,
                                   const std::uintptr_t* lo,
                                   const std::uintptr_t* hi) {
    if (!lo || !hi || lo >= hi || ctx.addr_span == 0) return;

    const std::uintptr_t lo_aligned = (reinterpret_cast<std::uintptr_t>(lo) + 7ULL) & ~std::uintptr_t{7};
    const auto*          p          = reinterpret_cast<const std::uint64_t*>(lo_aligned);
    const auto*          end        = reinterpret_cast<const std::uint64_t*>(
        reinterpret_cast<std::uintptr_t>(hi) & ~std::uintptr_t{7});

    BatchMarkAcc acc{nullptr, 0, 0, &ctx};

#if !defined(__SANITIZE_ADDRESS__) && !(defined(__has_feature) && __has_feature(address_sanitizer)) \
    && !defined(__SANITIZE_THREAD__) && !(defined(__has_feature) && __has_feature(thread_sanitizer))
    const hn::ScalableTag<std::uint64_t> d64;
    const std::size_t                    N      = hn::Lanes(d64);
    const auto                           v_min  = hn::Set(d64, static_cast<std::uint64_t>(ctx.min_addr));
    const auto                           v_span = hn::Set(d64, static_cast<std::uint64_t>(ctx.addr_span));

    constexpr std::size_t kMaxVecLanes = std::max<std::size_t>(16, HWY_MAX_BYTES / sizeof(std::uint64_t));
    alignas(64) std::uint64_t hits[kMaxVecLanes];

    auto process_vec = [&](const auto& v_cand) noexcept {
        const auto in_range = hn::Lt(hn::Sub(v_cand, v_min), v_span);
        if (!hn::AllFalse(d64, in_range)) {
            const std::size_t cnt = hn::CompressStore(v_cand, in_range, d64, hits);
            for (std::size_t i = 0; i < cnt; ++i) {
                acc.resolve_candidate(static_cast<std::uintptr_t>(hits[i]));
            }
        }
    };

    for (; p + 4 * N <= end; p += 4 * N) {
        const auto v0  = hn::LoadU(d64, p);
        const auto v1  = hn::LoadU(d64, p + N);
        const auto v2  = hn::LoadU(d64, p + 2 * N);
        const auto v3  = hn::LoadU(d64, p + 3 * N);
        const auto m0  = hn::Lt(hn::Sub(v0, v_min), v_span);
        const auto m1  = hn::Lt(hn::Sub(v1, v_min), v_span);
        const auto m2  = hn::Lt(hn::Sub(v2, v_min), v_span);
        const auto m3  = hn::Lt(hn::Sub(v3, v_min), v_span);
        const auto any = hn::Or(hn::Or(m0, m1), hn::Or(m2, m3));
        if (HWY_UNLIKELY(!hn::AllFalse(d64, any))) {
            process_vec(v0);
            process_vec(v1);
            process_vec(v2);
            process_vec(v3);
        }
    }
#endif
    for (; p < end; ++p) {
#if defined(__SANITIZE_THREAD__) || (defined(__has_feature) && __has_feature(thread_sanitizer))
        const std::uintptr_t cand = ctx.pin_blocks ? load_conservative_stack_word(p) : static_cast<std::uintptr_t>(*p);
#else
        const std::uintptr_t cand = static_cast<std::uintptr_t>(*p);
#endif
        if (HWY_UNLIKELY((cand - ctx.min_addr) < ctx.addr_span)) {
            acc.resolve_candidate(cand);
        }
    }
    acc.flush();
}

void ScanRootRangeImpl(const MarkContext&    ctx,
                       const std::uintptr_t* lo,
                       const std::uintptr_t* hi) {
    if (!lo || !hi || lo >= hi || ctx.addr_span == 0) return;
    BatchMarkAcc acc{nullptr, 0, 0, &ctx};
    for (const std::uintptr_t* p = lo; p < hi; ++p) {
        const std::uintptr_t cand = __atomic_load_n(p, __ATOMIC_ACQUIRE);
        if (HWY_UNLIKELY((cand - ctx.min_addr) < ctx.addr_span)) {
            acc.resolve_candidate(cand);
        }
    }
    acc.flush();
}

void ScanObjectPayloadImpl(const MarkContext& ctx,
                           std::uintptr_t     slot_base,
                           std::size_t        slot_bytes,
                           std::uint8_t       scan_kind,
                           std::uint64_t      ptr_mask,
                           std::uint64_t      scan_aux,
                           dct8_trace_fn      trace_fn) {
    if (scan_kind == DCT8_SCAN_POINTER_FREE || ctx.addr_span == 0) return;

    if (scan_kind == DCT8_SCAN_CONSERVATIVE) {
        const auto* lo = reinterpret_cast<const std::uintptr_t*>(slot_base);
        const auto* hi = reinterpret_cast<const std::uintptr_t*>(slot_base + (slot_bytes & ~std::size_t{7}));
        ScanRawRangeImpl(ctx, lo, hi);
        return;
    }

    BatchMarkAcc acc{nullptr, 0, 0, &ctx};
    if (scan_kind == DCT8_SCAN_BITMAP64) {
        const auto*   words = reinterpret_cast<const std::uint64_t*>(slot_base);
        std::uint64_t pm    = ptr_mask;
        const std::size_t max_w = slot_bytes >> 3;
        while (pm != 0) {
            const std::uint32_t f = static_cast<std::uint32_t>(std::countr_zero(pm));
            pm &= (pm - 1ULL);
            if (f < max_w) acc.resolve_candidate(static_cast<std::uintptr_t>(words[f]));
        }
    } else if (scan_kind == DCT8_SCAN_CONTIGUOUS_RANGE) {
        const std::uint16_t start_off   = static_cast<std::uint16_t>(scan_aux & 0xFFFFU);
        const std::uint16_t count_off   = static_cast<std::uint16_t>((scan_aux >> 16) & 0xFFFFU);
        const std::uint8_t  count_bytes = static_cast<std::uint8_t>((scan_aux >> 32) & 0xFFU);
        if (start_off < slot_bytes) {
            const std::size_t max_words = (slot_bytes - start_off) / sizeof(std::uintptr_t);
            std::size_t       cnt       = max_words;
            if (count_off != 0xFFFFU && static_cast<std::size_t>(count_off) + count_bytes <= slot_bytes) {
                if (count_bytes == 4) {
                    std::uint32_t c32 = 0;
                    std::memcpy(&c32, reinterpret_cast<const void*>(slot_base + count_off), sizeof(c32));
                    cnt = std::min<std::size_t>(c32, max_words);
                } else if (count_bytes == 8) {
                    std::uint64_t c64 = 0;
                    std::memcpy(&c64, reinterpret_cast<const void*>(slot_base + count_off), sizeof(c64));
                    cnt = std::min<std::size_t>(static_cast<std::size_t>(c64), max_words);
                }
            }
            if (cnt > 0) {
                const auto* lo = reinterpret_cast<const std::uintptr_t*>(slot_base + start_off);
                ScanRawRangeImpl(ctx, lo, lo + cnt);
                return;
            }
        }
    } else if (scan_kind == DCT8_SCAN_TAGGED_SLOTS) {
        const std::uint16_t tag_off       = static_cast<std::uint16_t>(scan_aux & 0xFFFFU);
        const std::uint16_t slots_off     = static_cast<std::uint16_t>((scan_aux >> 16) & 0xFFFFU);
        const std::uint8_t  bits_per_slot = static_cast<std::uint8_t>((scan_aux >> 32) & 0xFFU);
        const std::uint8_t  ptr_tag       = static_cast<std::uint8_t>((scan_aux >> 40) & 0xFFU);
        const std::uint8_t  max_slots     = static_cast<std::uint8_t>((scan_aux >> 48) & 0xFFU);
        if (static_cast<std::size_t>(tag_off) + 8U <= slot_bytes && slots_off < slot_bytes && bits_per_slot > 0) {
            std::uint64_t tags = 0;
            std::memcpy(&tags, reinterpret_cast<const void*>(slot_base + tag_off), sizeof(tags));
            const std::size_t lim   = std::min<std::size_t>(max_slots, (slot_bytes - slots_off) / 8U);
            const auto*       slots = reinterpret_cast<const std::uint64_t*>(slot_base + slots_off);
            if (bits_per_slot == 2U) {
                const std::uint64_t rep_tag_2b       = static_cast<std::uint64_t>(ptr_tag & 3U) * SWAR_EVEN_BITS_2B;
                const std::uint64_t valid_lanes_mask = swar_valid_lanes_2b(lim);
                std::uint64_t       pm               = swar_match_2b(tags, rep_tag_2b, valid_lanes_mask);
                while (pm != 0ULL) {
                    const std::size_t i = static_cast<std::size_t>(std::countr_zero(pm)) >> 1U;
                    pm &= (pm - 1ULL);
                    acc.resolve_candidate(static_cast<std::uintptr_t>(slots[i]));
                }
            } else {
                const std::uint64_t tmask = (1ULL << bits_per_slot) - 1ULL;
                for (std::size_t i = 0; i < lim; ++i) {
                    if (((tags >> (i * bits_per_slot)) & tmask) == ptr_tag) {
                        acc.resolve_candidate(static_cast<std::uintptr_t>(slots[i]));
                    }
                }
            }
        }
    } else if (scan_kind == DCT8_SCAN_CALLBACK && trace_fn != nullptr) {
        CallbackMarkSink sink{&acc};
        trace_fn(reinterpret_cast<const void*>(slot_base), &callback_mark_trampoline, &sink);
    }
    acc.flush();
}

void ScanStrideWavefrontImpl(const MarkContext& ctx, BlockMeta* m) {
    if (!m || m->is_noscan != 0U || ctx.addr_span == 0) return;

    const auto*          payload_words = reinterpret_cast<const std::uint64_t*>(m->block_addr);
    const std::uintptr_t blk_addr      = m->block_addr;
    const std::size_t    M             = m->bitmap_words;
    const std::size_t    wstride       = m->word_stride;
    const std::size_t    bstride       = m->byte_stride;
    const std::uint64_t  pmask_tmpl    = m->slot_ptr_mask;
    const std::uint32_t  recip         = m->recip24;
    const std::uint32_t  cap           = m->capacity;
    const std::uint8_t   skind         = m->scan_kind;

    if (m->touched_epoch.load(std::memory_order_relaxed) != ctx.live_epoch) {
        m->touched_epoch.store(ctx.live_epoch, std::memory_order_relaxed);
    }

    const hn::ScalableTag<std::uint64_t> d64;
    const std::size_t                    N      = hn::Lanes(d64);
    const auto                           v_min  = hn::Set(d64, static_cast<std::uint64_t>(ctx.min_addr));
    const auto                           v_span = hn::Set(d64, static_cast<std::uint64_t>(ctx.addr_span));

    const std::uint64_t full_w_mask  = (wstride >= 64) ? ~0ULL : ((1ULL << wstride) - 1ULL);
    const bool          is_all_words = (skind == DCT8_SCAN_CONSERVATIVE)
                                       || (skind == DCT8_SCAN_BITMAP64 && pmask_tmpl == full_w_mask);
    const bool          use_simd_obj = is_all_words && (wstride >= 8);

    alignas(64) std::uint64_t ext_ptrs[32];
    std::uint64_t             local_marks[kSlotWords];
    std::uint64_t             dirty_marks[kSlotWords];
    std::uint16_t             intra_stack[2048];
    const bool                pow2_w4 = (wstride == 4);

    auto push_intra = [&](std::uint64_t val, std::size_t& intra_sp) noexcept {
        const std::uint32_t dslot =
            pow2_w4 ? static_cast<std::uint32_t>((val & kBlockMask) >> 5)
                    : static_cast<std::uint32_t>((static_cast<std::uint64_t>((val & kBlockMask) >> 3) * recip) >> 24);
        if (dslot < cap) {
            const std::uint32_t dsw  = dslot >> 6;
            const std::uint64_t dbit = 1ULL << (dslot & 63U);
            if ((local_marks[dsw] & dbit) == 0ULL && (m->alloc_bits[dsw] & dbit) != 0ULL) {
                local_marks[dsw] |= dbit;
                dirty_marks[dsw] |= dbit;
                intra_stack[intra_sp++] = static_cast<std::uint16_t>(dslot);
            }
        }
    };

    auto flush_ext = [&](std::size_t& ext_cnt) noexcept {
        BatchMarkAcc acc{nullptr, 0, 0, &ctx};
        for (std::size_t i = 0; i < ext_cnt; ++i) {
            acc.resolve_candidate(static_cast<std::uintptr_t>(ext_ptrs[i]));
        }
        acc.flush();
        ext_cnt = 0;
    };

    auto inspect_word = [&](std::uint64_t val, std::size_t& intra_sp, std::size_t& ext_cnt) noexcept {
        if (HWY_LIKELY((static_cast<std::uintptr_t>(val) - ctx.min_addr) >= ctx.addr_span)) return;
        if (HWY_LIKELY((static_cast<std::uintptr_t>(val) ^ blk_addr) < kBlockSize)) {
            push_intra(val, intra_sp);
            return;
        }
        ext_ptrs[ext_cnt++] = val;
        if (ext_cnt == 32) flush_ext(ext_cnt);
    };

    for (;;) {
        if (ctx.single_worker) {
            m->work_state.store(kWorkRunning, std::memory_order_relaxed);
        } else {
            m->work_state.exchange(kWorkRunning, std::memory_order_acq_rel);
        }

        std::size_t intra_sp = 0;
        std::size_t ext_cnt  = 0;

        for (std::size_t sw = 0; sw < M; ++sw) {
            local_marks[sw] = m->mark_bits[sw].load(std::memory_order_relaxed);
            dirty_marks[sw] = 0ULL;
            if (m->pending_slots[sw].load(std::memory_order_relaxed) == 0ULL) continue;
            std::uint64_t smask = 0ULL;
            if (ctx.single_worker) {
                smask = m->pending_slots[sw].load(std::memory_order_relaxed);
                m->pending_slots[sw].store(0ULL, std::memory_order_relaxed);
            } else {
                smask = m->pending_slots[sw].exchange(0ULL, std::memory_order_acquire);
            }
            local_marks[sw] |= smask;
            while (smask != 0ULL) {
                const std::size_t sbit = static_cast<std::size_t>(std::countr_zero(smask));
                smask &= (smask - 1ULL);
                intra_stack[intra_sp++] = static_cast<std::uint16_t>((sw << 6) + sbit);
            }
        }

        if (use_simd_obj) {
            while (intra_sp > 0) {
                const std::uint32_t cur_slot = intra_stack[--intra_sp];
                const std::uint64_t* obj_w   = payload_words + static_cast<std::size_t>(cur_slot) * wstride;
                std::size_t          f       = 0;
                for (; f + 4 * N <= wstride; f += 4 * N) {
                    const auto v0  = hn::LoadU(d64, obj_w + f);
                    const auto v1  = hn::LoadU(d64, obj_w + f + N);
                    const auto v2  = hn::LoadU(d64, obj_w + f + 2 * N);
                    const auto v3  = hn::LoadU(d64, obj_w + f + 3 * N);
                    const auto m0  = hn::Lt(hn::Sub(v0, v_min), v_span);
                    const auto m1  = hn::Lt(hn::Sub(v1, v_min), v_span);
                    const auto m2  = hn::Lt(hn::Sub(v2, v_min), v_span);
                    const auto m3  = hn::Lt(hn::Sub(v3, v_min), v_span);
                    const auto any = hn::Or(hn::Or(m0, m1), hn::Or(m2, m3));
                    if (HWY_UNLIKELY(!hn::AllFalse(d64, any))) {
                        for (std::size_t k = 0; k < 4 * N; ++k) {
                            inspect_word(obj_w[f + k], intra_sp, ext_cnt);
                        }
                    }
                }
                for (; f < wstride; ++f) {
                    inspect_word(obj_w[f], intra_sp, ext_cnt);
                }
            }
        } else if (is_all_words && wstride == 4) {
            while (intra_sp > 0) {
                const std::uint32_t cur_slot = intra_stack[--intra_sp];
                const std::uint64_t* obj_w   = payload_words + (static_cast<std::size_t>(cur_slot) << 2);
                inspect_word(obj_w[0], intra_sp, ext_cnt);
                inspect_word(obj_w[1], intra_sp, ext_cnt);
                inspect_word(obj_w[2], intra_sp, ext_cnt);
                inspect_word(obj_w[3], intra_sp, ext_cnt);
            }
        } else if (is_all_words && wstride == 3) {
            while (intra_sp > 0) {
                const std::uint32_t cur_slot = intra_stack[--intra_sp];
                const std::uint64_t* obj_w   = payload_words + static_cast<std::size_t>(cur_slot) * 3U;
                inspect_word(obj_w[0], intra_sp, ext_cnt);
                inspect_word(obj_w[1], intra_sp, ext_cnt);
                inspect_word(obj_w[2], intra_sp, ext_cnt);
            }
        } else if (is_all_words && wstride == 2) {
            while (intra_sp > 0) {
                const std::uint32_t cur_slot = intra_stack[--intra_sp];
                const std::uint64_t* obj_w   = payload_words + (static_cast<std::size_t>(cur_slot) << 1);
                inspect_word(obj_w[0], intra_sp, ext_cnt);
                inspect_word(obj_w[1], intra_sp, ext_cnt);
            }
        } else if (skind == DCT8_SCAN_BITMAP64) {
            std::uint8_t  ptr_offs[64];
            std::size_t   n_ptrs = 0;
            std::uint64_t pm     = pmask_tmpl;
            while (pm != 0ULL) {
                ptr_offs[n_ptrs++] = static_cast<std::uint8_t>(std::countr_zero(pm));
                pm &= (pm - 1ULL);
            }
            if (n_ptrs == 1) {
                const std::size_t o0 = ptr_offs[0];
                while (intra_sp > 0) {
                    const std::uint32_t  cur_slot = intra_stack[--intra_sp];
                    const std::uint64_t* obj_w    = payload_words + static_cast<std::size_t>(cur_slot) * wstride;
                    inspect_word(obj_w[o0], intra_sp, ext_cnt);
                }
            } else if (n_ptrs == 2) {
                const std::size_t o0 = ptr_offs[0];
                const std::size_t o1 = ptr_offs[1];
                while (intra_sp > 0) {
                    const std::uint32_t  cur_slot = intra_stack[--intra_sp];
                    const std::uint64_t* obj_w    = payload_words + static_cast<std::size_t>(cur_slot) * wstride;
                    inspect_word(obj_w[o0], intra_sp, ext_cnt);
                    inspect_word(obj_w[o1], intra_sp, ext_cnt);
                }
            } else if (n_ptrs == 3) {
                const std::size_t o0 = ptr_offs[0];
                const std::size_t o1 = ptr_offs[1];
                const std::size_t o2 = ptr_offs[2];
                while (intra_sp > 0) {
                    const std::uint32_t  cur_slot = intra_stack[--intra_sp];
                    const std::uint64_t* obj_w    = payload_words + static_cast<std::size_t>(cur_slot) * wstride;
                    inspect_word(obj_w[o0], intra_sp, ext_cnt);
                    inspect_word(obj_w[o1], intra_sp, ext_cnt);
                    inspect_word(obj_w[o2], intra_sp, ext_cnt);
                }
            } else {
                while (intra_sp > 0) {
                    const std::uint32_t  cur_slot = intra_stack[--intra_sp];
                    const std::uint64_t* obj_w    = payload_words + static_cast<std::size_t>(cur_slot) * wstride;
                    for (std::size_t k = 0; k < n_ptrs; ++k) {
                        inspect_word(obj_w[ptr_offs[k]], intra_sp, ext_cnt);
                    }
                }
            }
        } else if (skind == DCT8_SCAN_CONTIGUOUS_RANGE) {
            const std::uint16_t start_off   = static_cast<std::uint16_t>(m->scan_aux & 0xFFFFU);
            const std::uint16_t count_off   = static_cast<std::uint16_t>((m->scan_aux >> 16) & 0xFFFFU);
            const std::uint8_t  count_bytes = static_cast<std::uint8_t>((m->scan_aux >> 32) & 0xFFU);
            const std::size_t   max_words   = (start_off < bstride) ? ((bstride - start_off) / 8U) : 0U;
            while (intra_sp > 0) {
                const std::uint32_t  cur_slot  = intra_stack[--intra_sp];
                const std::uintptr_t slot_base = blk_addr + static_cast<std::size_t>(cur_slot) * bstride;
                std::size_t          cnt       = max_words;
                if (count_off != 0xFFFFU && static_cast<std::size_t>(count_off) + count_bytes <= bstride) {
                    if (count_bytes == 4) {
                        std::uint32_t c32 = 0;
                        std::memcpy(&c32, reinterpret_cast<const void*>(slot_base + count_off), sizeof(c32));
                        cnt = std::min<std::size_t>(c32, max_words);
                    } else if (count_bytes == 8) {
                        std::uint64_t c64 = 0;
                        std::memcpy(&c64, reinterpret_cast<const void*>(slot_base + count_off), sizeof(c64));
                        cnt = std::min<std::size_t>(static_cast<std::size_t>(c64), max_words);
                    }
                }
                const auto* ptrs = reinterpret_cast<const std::uint64_t*>(slot_base + start_off);
                for (std::size_t i = 0; i < cnt; ++i) {
                    inspect_word(ptrs[i], intra_sp, ext_cnt);
                }
            }
        } else if (skind == DCT8_SCAN_TAGGED_SLOTS) {
            const std::uint16_t tag_off       = static_cast<std::uint16_t>(m->scan_aux & 0xFFFFU);
            const std::uint16_t slots_off     = static_cast<std::uint16_t>((m->scan_aux >> 16) & 0xFFFFU);
            const std::uint8_t  bits_per_slot = static_cast<std::uint8_t>((m->scan_aux >> 32) & 0xFFU);
            const std::uint8_t  ptr_tag       = static_cast<std::uint8_t>((m->scan_aux >> 40) & 0xFFU);
            const std::uint8_t  max_slots     = static_cast<std::uint8_t>((m->scan_aux >> 48) & 0xFFU);
            const std::size_t   lim =
                (slots_off < bstride) ? std::min<std::size_t>(max_slots, (bstride - slots_off) / 8U) : 0U;
            if (static_cast<std::size_t>(tag_off) + 8U <= bstride && lim > 0U && bits_per_slot == 2U) {
                const std::uint64_t rep_tag_2b       = static_cast<std::uint64_t>(ptr_tag & 3U) * SWAR_EVEN_BITS_2B;
                const std::uint64_t valid_lanes_mask = swar_valid_lanes_2b(lim);
                while (intra_sp > 0) {
                    const std::uint32_t  cur_slot  = intra_stack[--intra_sp];
                    const std::uintptr_t slot_base = blk_addr + static_cast<std::size_t>(cur_slot) * bstride;
                    std::uint64_t        tags      = 0;
                    std::memcpy(&tags, reinterpret_cast<const void*>(slot_base + tag_off), sizeof(tags));
                    std::uint64_t pm = swar_match_2b(tags, rep_tag_2b, valid_lanes_mask);
                    if (pm != 0ULL) {
                        const auto* slots = reinterpret_cast<const std::uint64_t*>(slot_base + slots_off);
                        do {
                            const std::size_t i = static_cast<std::size_t>(std::countr_zero(pm)) >> 1U;
                            pm &= (pm - 1ULL);
                            inspect_word(slots[i], intra_sp, ext_cnt);
                        } while (pm != 0ULL);
                    }
                }
            } else if (static_cast<std::size_t>(tag_off) + 8U <= bstride && lim > 0U && bits_per_slot > 0U) {
                const std::uint64_t tmask = (1ULL << bits_per_slot) - 1ULL;
                while (intra_sp > 0) {
                    const std::uint32_t  cur_slot  = intra_stack[--intra_sp];
                    const std::uintptr_t slot_base = blk_addr + static_cast<std::size_t>(cur_slot) * bstride;
                    std::uint64_t        tags      = 0;
                    std::memcpy(&tags, reinterpret_cast<const void*>(slot_base + tag_off), sizeof(tags));
                    const auto* slots = reinterpret_cast<const std::uint64_t*>(slot_base + slots_off);
                    for (std::size_t i = 0; i < lim; ++i) {
                        if (((tags >> (i * bits_per_slot)) & tmask) == ptr_tag) {
                            inspect_word(slots[i], intra_sp, ext_cnt);
                        }
                    }
                }
            } else {
                intra_sp = 0;
            }
        } else if (skind == DCT8_SCAN_CALLBACK && m->trace_fn != nullptr) {
            BatchMarkAcc cb_acc{nullptr, 0, 0, &ctx};
            CallbackMarkSink sink{&cb_acc};
            while (intra_sp > 0) {
                const std::uint32_t  cur_slot  = intra_stack[--intra_sp];
                const std::uintptr_t slot_base = blk_addr + static_cast<std::size_t>(cur_slot) * bstride;
                m->trace_fn(reinterpret_cast<const void*>(slot_base), &callback_mark_trampoline, &sink);
            }
            cb_acc.flush();
        } else {
            while (intra_sp > 0) {
                const std::uint32_t cur_slot = intra_stack[--intra_sp];
                const std::uint64_t* obj_w   = payload_words + static_cast<std::size_t>(cur_slot) * wstride;
                for (std::size_t f = 0; f < wstride; ++f) {
                    inspect_word(obj_w[f], intra_sp, ext_cnt);
                }
            }
        }

        if (ext_cnt > 0) flush_ext(ext_cnt);

        if (ctx.single_worker) {
            for (std::size_t sw = 0; sw < M; ++sw) {
                if (dirty_marks[sw] != 0ULL) {
                    const std::uint64_t cur = m->mark_bits[sw].load(std::memory_order_relaxed);
                    m->mark_bits[sw].store(cur | dirty_marks[sw], std::memory_order_relaxed);
                }
            }
            if (m->work_state.load(std::memory_order_relaxed) == kWorkRunning) {
                m->work_state.store(kWorkIdle, std::memory_order_relaxed);
                break;
            }
        } else {
            for (std::size_t sw = 0; sw < M; ++sw) {
                if (dirty_marks[sw] != 0ULL) {
                    m->mark_bits[sw].fetch_or(dirty_marks[sw], std::memory_order_relaxed);
                }
            }
            std::uint32_t expected = kWorkRunning;
            if (m->work_state.compare_exchange_strong(expected, kWorkIdle, std::memory_order_acq_rel,
                                                      std::memory_order_relaxed)) {
                break;
            }
        }
    }
}

std::uint8_t HasDirtyCardsImpl(const std::uint8_t* block_cards) {
    const hn::ScalableTag<std::uint8_t> d8;
    const std::size_t                   N    = hn::Lanes(d8);
    auto                                acc  = hn::Zero(d8);
    std::size_t                         i    = 0;
    for (; i + N <= kCardsPerBlock; i += N) {
        acc = hn::Or(acc, hn::LoadU(d8, block_cards + i));
    }
    std::uint8_t any = hn::AllFalse(d8, hn::Ne(acc, hn::Zero(d8))) ? 0U : 1U;
    for (; i < kCardsPerBlock; ++i) any |= block_cards[i];
    return any != 0U ? 1U : 0U;
}

void ClearBlockCardsImpl(std::uint8_t* block_cards) {
    const hn::ScalableTag<std::uint8_t> d8;
    const std::size_t                   N = hn::Lanes(d8);
    const auto                          z = hn::Zero(d8);
    std::size_t                         i = 0;
    for (; i + N <= kCardsPerBlock; i += N) {
        hn::StoreU(z, d8, block_cards + i);
    }
    for (; i < kCardsPerBlock; ++i) block_cards[i] = 0U;
}

bool ScanDirtyMatureBlockImpl(const MarkContext& ctx, BlockMeta* m) {
    if (!m || m->is_noscan != 0U || ctx.addr_span == 0) return false;
    const std::size_t   M       = m->bitmap_words;
    const std::size_t   bstride = m->byte_stride;
    const std::uint8_t* cards   = block_cards_ptr(m);
    bool                has_y   = false;

    auto check_young_target = [&](std::uintptr_t target, BatchMarkAcc& acc) noexcept {
        if ((target - ctx.min_addr) >= ctx.addr_span) return;
        if (check_chunk_bitmap_fast(ctx.chunk_bitmap, target)) {
            const std::uintptr_t idx = target >> kChunkShift;
            if (HWY_UNLIKELY(ctx.continuation_bitmap != nullptr && idx < DCT8_CHUNK_BITMAP_BITS
                             && ((__atomic_load_n(&ctx.continuation_bitmap[idx >> 6], __ATOMIC_ACQUIRE)
                                  >> (idx & 63U))
                                 & 1ULL)
                                    != 0ULL)) {
                std::uintptr_t head_idx = idx;
                while (head_idx > 0
                       && ((__atomic_load_n(&ctx.continuation_bitmap[head_idx >> 6], __ATOMIC_ACQUIRE)
                            >> (head_idx & 63U))
                           & 1ULL)
                              != 0ULL) {
                    --head_idx;
                }
                auto* head_cl = reinterpret_cast<ChunkLayout*>(head_idx << kChunkShift);
                if (head_cl->header.magic == kChunkMagic && head_cl->header.kind == kChunkLargeSpan
                    && head_cl->header.owner_heap_id == ctx.heap_id
                    && head_cl->header.large_wp_state.load(std::memory_order_relaxed) == kWpNursery) {
                    has_y = true;
                    acc.mark_large_span(&head_cl->header, target);
                }
                return;
            }
            if (HWY_UNLIKELY(idx >= DCT8_CHUNK_BITMAP_BITS && ctx.has_large_spans)) {
                if (ChunkHeader* ch = pool_find_large_span_interior(target)) {
                    if (ch->owner_heap_id == ctx.heap_id
                        && ch->large_wp_state.load(std::memory_order_relaxed) == kWpNursery) {
                        has_y = true;
                        acc.mark_large_span(ch, target);
                    }
                    return;
                }
            }
            ChunkLayout* cl = chunk_layout_from_addr(target);
            if (cl->header.kind == kChunkNormal) {
                const std::size_t bi = block_idx_from_addr(target);
                if (bi < kHeaderBlocks) return;
                BlockMeta* dst_m = &cl->metas[bi];
                if (dst_m->owner_heap_id != ctx.heap_id || dst_m->reclaim_mode == DCT8_RECLAIM_MANUAL) return;
                if (dst_m->block_kind == kBlockSpanFollower && dst_m->span_blocks > 0
                    && bi >= kHeaderBlocks + dst_m->span_blocks) {
                    dst_m = &cl->metas[bi - dst_m->span_blocks];
                }
                if (dst_m->wp_state.load(std::memory_order_relaxed) == kWpNursery) {
                    has_y = true;
                    if (dst_m->block_kind == kBlockStride) acc.add_stride_block(dst_m, target);
                    else if (dst_m->block_kind == kBlockSpanHead) acc.mark_tier3_span(dst_m);
                }
            } else if (cl->header.kind == kChunkLargeSpan) {
                if (cl->header.owner_heap_id == ctx.heap_id
                    && cl->header.large_wp_state.load(std::memory_order_relaxed) == kWpNursery) {
                    has_y = true;
                    acc.mark_large_span(&cl->header, target);
                }
            }
        }
    };

    const std::uint64_t full_w_mask =
        (m->word_stride >= 64U) ? ~0ULL : ((1ULL << m->word_stride) - 1ULL);
    const bool scan_all_words =
        (m->scan_kind == DCT8_SCAN_CONSERVATIVE)
        || (m->scan_kind == DCT8_SCAN_BITMAP64 && m->slot_ptr_mask == full_w_mask);
    std::uint8_t  ptr_offs[64];
    std::size_t   n_ptrs           = 0;
    bool          is_tagged_2b     = false;
    std::uint16_t tagged_tag_off   = 0;
    std::uint16_t tagged_slots_off = 0;
    std::uint64_t tagged_rep_2b    = 0;
    std::uint64_t tagged_valid_2b  = 0;
    if (!scan_all_words && m->scan_kind == DCT8_SCAN_BITMAP64) {
        std::uint64_t pm = m->slot_ptr_mask;
        while (pm != 0ULL) {
            ptr_offs[n_ptrs++] = static_cast<std::uint8_t>(std::countr_zero(pm));
            pm &= (pm - 1ULL);
        }
    } else if (!scan_all_words && m->scan_kind == DCT8_SCAN_TAGGED_SLOTS) {
        const std::uint16_t toff = static_cast<std::uint16_t>(m->scan_aux & 0xFFFFU);
        const std::uint16_t soff = static_cast<std::uint16_t>((m->scan_aux >> 16) & 0xFFFFU);
        const std::uint8_t  bps  = static_cast<std::uint8_t>((m->scan_aux >> 32) & 0xFFU);
        const std::uint8_t  ptag = static_cast<std::uint8_t>((m->scan_aux >> 40) & 0xFFU);
        const std::uint8_t  msl  = static_cast<std::uint8_t>((m->scan_aux >> 48) & 0xFFU);
        if (bps == 2U && static_cast<std::size_t>(toff) + 8U <= bstride && soff < bstride) {
            const std::size_t lim = std::min<std::size_t>(msl, (bstride - soff) / 8U);
            is_tagged_2b          = true;
            tagged_tag_off        = toff;
            tagged_slots_off      = soff;
            tagged_rep_2b         = static_cast<std::uint64_t>(ptag & 3U) * SWAR_EVEN_BITS_2B;
            tagged_valid_2b       = swar_valid_lanes_2b(lim);
        }
    }

    BatchMarkAcc acc{nullptr, 0, 0, &ctx};
    for (std::size_t sw = 0; sw < M; ++sw) {
        std::uint64_t amask = m->alloc_bits[sw];
        while (amask != 0ULL) {
            const std::size_t sbit     = static_cast<std::size_t>(std::countr_zero(amask));
            amask &= (amask - 1ULL);
            const std::size_t slot_idx = (sw << 6) + sbit;
            const std::size_t slot_off = slot_idx * bstride;
            if (cards[slot_off >> kCardShift] == 0U) {
                // Also check ending card if object straddles a 512 B card boundary.
                if (cards[(slot_off + bstride - 1U) >> kCardShift] == 0U) continue;
            }
            const std::uintptr_t slot_base = m->block_addr + slot_off;
            if (scan_all_words) {
                const auto* obj_w = reinterpret_cast<const std::uint64_t*>(slot_base);
                for (std::size_t f = 0; f < m->word_stride; ++f) {
                    check_young_target(static_cast<std::uintptr_t>(obj_w[f]), acc);
                }
            } else if (m->scan_kind == DCT8_SCAN_BITMAP64) {
                const auto* obj_w = reinterpret_cast<const std::uint64_t*>(slot_base);
                for (std::size_t k = 0; k < n_ptrs; ++k) {
                    check_young_target(static_cast<std::uintptr_t>(obj_w[ptr_offs[k]]), acc);
                }
            } else if (is_tagged_2b) {
                std::uint64_t tags = 0;
                std::memcpy(&tags, reinterpret_cast<const void*>(slot_base + tagged_tag_off), sizeof(tags));
                std::uint64_t pm = swar_match_2b(tags, tagged_rep_2b, tagged_valid_2b);
                if (pm != 0ULL) {
                    const auto* slots = reinterpret_cast<const std::uint64_t*>(slot_base + tagged_slots_off);
                    do {
                        const std::size_t idx = static_cast<std::size_t>(std::countr_zero(pm)) >> 1U;
                        pm &= (pm - 1ULL);
                        check_young_target(static_cast<std::uintptr_t>(slots[idx]), acc);
                    } while (pm != 0ULL);
                }
            } else {
                // CONTIGUOUS_RANGE, TAGGED_SLOTS, or CALLBACK: scan exact children under minor_gc ctx!
                MarkContext child_ctx = ctx;
                child_ctx.saw_young   = &has_y;
                ScanObjectPayloadImpl(child_ctx, slot_base, bstride, m->scan_kind, m->slot_ptr_mask, m->scan_aux,
                                      m->trace_fn);
            }
        }
    }
    acc.flush();
    return has_y;
}

std::uint16_t SweepBlockImpl(BlockMeta* m, bool run_finalizers) {
    const std::size_t M       = m->bitmap_words;
    std::uint64_t*    alloc   = m->alloc_bits;
    const bool        do_fin  = run_finalizers && (m->finalize_fn != nullptr)
                                && (m->needs_finalize.load(std::memory_order_acquire) != 0U);
    const std::size_t bstride = m->byte_stride;

    std::uint16_t live = 0;
    for (std::size_t i = 0; i < M; ++i) {
        const std::uint64_t v = m->mark_bits[i].load(std::memory_order_relaxed);
        if (HWY_UNLIKELY(do_fin)) {
            std::uint64_t dead = alloc[i] & ~v;
            while (dead != 0ULL) {
                const std::size_t b = static_cast<std::size_t>(std::countr_zero(dead));
                dead &= (dead - 1ULL);
                const std::size_t slot_idx = (i << 6) + b;
                m->finalize_fn(reinterpret_cast<void*>(m->block_addr + slot_idx * bstride));
            }
        }
        alloc[i] = v;
        live += static_cast<std::uint16_t>(std::popcount(v));
        if (v != 0ULL) m->mark_bits[i].store(0ULL, std::memory_order_relaxed);
        if (m->pending_slots[i].load(std::memory_order_relaxed) != 0ULL) {
            m->pending_slots[i].store(0ULL, std::memory_order_relaxed);
        }
    }
    m->fast_full_tag = 0;
    m->live_slots    = live;
    m->is_recycled   = (live > 0) ? 1U : 0U;
    m->search_word   = 0;
    m->work_state.store(kWorkIdle, std::memory_order_relaxed);
    return live;
}

const char* TargetNameImpl() {
    return hwy::TargetName(HWY_TARGET);
}

} // namespace dct8::detail::HWY_NAMESPACE
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace dct8::detail {

HWY_EXPORT(MarkSinglePtrImpl);
HWY_EXPORT(ScanRawRangeImpl);
HWY_EXPORT(ScanRootRangeImpl);
HWY_EXPORT(ScanObjectPayloadImpl);
HWY_EXPORT(ScanStrideWavefrontImpl);
HWY_EXPORT(HasDirtyCardsImpl);
HWY_EXPORT(ClearBlockCardsImpl);
HWY_EXPORT(ScanDirtyMatureBlockImpl);
HWY_EXPORT(SweepBlockImpl);
HWY_EXPORT(TargetNameImpl);

void simd_mark_single_ptr(const MarkContext& ctx, std::uintptr_t cand) noexcept {
    HWY_DYNAMIC_DISPATCH(MarkSinglePtrImpl)(ctx, cand);
}

void simd_scan_raw_range(const MarkContext&    ctx,
                         const std::uintptr_t* lo,
                         const std::uintptr_t* hi) noexcept {
    HWY_DYNAMIC_DISPATCH(ScanRawRangeImpl)(ctx, lo, hi);
}

void simd_scan_root_range(const MarkContext&    ctx,
                          const std::uintptr_t* lo,
                          const std::uintptr_t* hi) noexcept {
    HWY_DYNAMIC_DISPATCH(ScanRootRangeImpl)(ctx, lo, hi);
}

void simd_scan_object_payload(const MarkContext& ctx,
                              std::uintptr_t     slot_base,
                              std::size_t        slot_bytes,
                              std::uint8_t       scan_kind,
                              std::uint64_t      ptr_mask,
                              std::uint64_t      scan_aux,
                              dct8_trace_fn      trace_fn) noexcept {
    HWY_DYNAMIC_DISPATCH(ScanObjectPayloadImpl)(ctx, slot_base, slot_bytes, scan_kind, ptr_mask, scan_aux, trace_fn);
}

void simd_scan_stride_wavefront(const MarkContext& ctx, BlockMeta* m) noexcept {
    HWY_DYNAMIC_DISPATCH(ScanStrideWavefrontImpl)(ctx, m);
}

std::uint8_t simd_has_dirty_cards(const std::uint8_t* block_cards) noexcept {
    return HWY_DYNAMIC_DISPATCH(HasDirtyCardsImpl)(block_cards);
}

void simd_clear_block_cards(std::uint8_t* block_cards) noexcept {
    HWY_DYNAMIC_DISPATCH(ClearBlockCardsImpl)(block_cards);
}

bool simd_scan_dirty_mature_block(const MarkContext& ctx, BlockMeta* m) noexcept {
    return HWY_DYNAMIC_DISPATCH(ScanDirtyMatureBlockImpl)(ctx, m);
}

std::uint16_t simd_sweep_block(BlockMeta* m, bool run_finalizers) noexcept {
    return HWY_DYNAMIC_DISPATCH(SweepBlockImpl)(m, run_finalizers);
}

const char* simd_target_name() noexcept {
    return HWY_DYNAMIC_DISPATCH(TargetNameImpl)();
}

} // namespace dct8::detail
#endif
