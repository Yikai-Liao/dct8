// SPDX-License-Identifier: MIT
// DCT8 Layer 0 Compiled Implementation: Demand-Paged Lexical Arena
// - 4 MiB per-thread slices (1,024 concurrent threads in 4 GiB cage)
// - Thread-exit slice recycling + OS page discard (fixes 0.x slice leak)
// - Graceful RLIMIT_AS downscaling + unbounded overflow chunks
#include "dct8/lexical_arena.hpp"
#include "internal.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <mutex>

namespace dct8::detail {

LexicalCageBounds g_lexical_cage_bounds{};

namespace {

inline constexpr std::size_t kLexDefaultCageBytes = lexical_arena::kDefaultCageBytes; // 4 GiB
inline constexpr std::size_t kLexSliceBytes       = lexical_arena::kSliceBytes;       // 4 MiB
inline constexpr std::size_t kLexMaxSlices        = kLexDefaultCageBytes / kLexSliceBytes; // 1024

struct LexicalCage {
    std::uint8_t* base       = nullptr;
    std::size_t   size       = 0;
    std::size_t   max_slices = 0;

    std::mutex    mtx;
    std::size_t   next_fresh = 0;
    std::uint32_t free_count = 0;
    std::uint32_t free_stack[kLexMaxSlices]{};

    LexicalCage() noexcept {
        // Gracefully downscale under restrictive RLIMIT_AS / ulimit -v.
        for (std::size_t try_bytes = kLexDefaultCageBytes; try_bytes >= kLexSliceBytes; try_bytes >>= 1) {
            void* p = os_vm_reserve(try_bytes, /*noreserve=*/true);
            if (p != nullptr) {
                base       = static_cast<std::uint8_t*>(p);
                size       = try_bytes;
                max_slices = try_bytes / kLexSliceBytes;
                g_lexical_cage_bounds.base.store(reinterpret_cast<std::uintptr_t>(base), std::memory_order_relaxed);
                g_lexical_cage_bounds.size.store(size, std::memory_order_release);
                break;
            }
        }
    }

    ~LexicalCage() {
        // Intentionally leak VA reservation at process exit so late thread destructors
        // never race against static destruction order.
    }

    bool acquire_slice(std::uint8_t*& out_base, std::uint32_t& out_idx) noexcept {
        if (!base || max_slices == 0) return false;
        std::lock_guard<std::mutex> lk(mtx);
        if (free_count > 0) {
            out_idx  = free_stack[--free_count];
            out_base = base + static_cast<std::size_t>(out_idx) * kLexSliceBytes;
            return true;
        }
        if (next_fresh < max_slices) {
            out_idx  = static_cast<std::uint32_t>(next_fresh++);
            out_base = base + static_cast<std::size_t>(out_idx) * kLexSliceBytes;
            return true;
        }
        return false;
    }

    void release_slice(std::uint32_t idx) noexcept {
        if (!base || idx >= max_slices) return;
        // Return any touched physical RSS pages to OS on thread exit.
        os_vm_discard_pages(base + static_cast<std::size_t>(idx) * kLexSliceBytes, kLexSliceBytes);
        std::lock_guard<std::mutex> lk(mtx);
        if (free_count < kLexMaxSlices) {
            free_stack[free_count++] = idx;
        }
    }
};

LexicalCage& lexical_cage() noexcept {
    static LexicalCage* cage = []() noexcept {
        void* mem = std::malloc(sizeof(LexicalCage));
        if (!mem) std::abort();
        return ::new (mem) LexicalCage();
    }();
    return *cage;
}

// Hot TLS bump pointers live in a constinit, trivially-destructible TLS object
// so lexical_tls_hot() compiles to a single TLS offset with zero init guard.
constinit thread_local LexicalTlsHot g_lexical_tls_hot{nullptr, nullptr, 0, 0, 0};

struct LexicalTlsCold {
    LexicalTlsHot*     hot        = nullptr;
    std::uint32_t      slice_idx  = ~std::uint32_t{0};
    bool               owns_mmap  = false;
    std::size_t        high_water = 0;
    InternalVec<void*> overflow{};

    void ensure_init(LexicalTlsHot* h) noexcept {
        if (h->initialized) return;
        hot            = h;
        h->initialized = 1;

        std::uint8_t* slice_ptr = nullptr;
        std::uint32_t idx       = ~std::uint32_t{0};
        if (lexical_cage().acquire_slice(slice_ptr, idx)) {
            slice_idx            = idx;
            owns_mmap            = false;
            const auto base_addr = reinterpret_cast<std::uintptr_t>(slice_ptr);
            h->slice_base        = base_addr;
            h->cur               = reinterpret_cast<LexicalSlot*>(base_addr);
            h->end               = reinterpret_cast<LexicalSlot*>(base_addr + kLexSliceBytes);
            return;
        }

        // Cage exhausted (> 1,024 live threads) or RLIMIT_AS prevented cage reservation:
        // try a standalone 4 MiB mmap slice; if even that fails, stay in overflow-only mode.
        void* standalone = os_vm_reserve(kLexSliceBytes, /*noreserve=*/true);
        if (standalone != nullptr) {
            owns_mmap            = true;
            const auto base_addr = reinterpret_cast<std::uintptr_t>(standalone);
            h->slice_base        = base_addr;
            h->cur               = reinterpret_cast<LexicalSlot*>(base_addr);
            h->end               = reinterpret_cast<LexicalSlot*>(base_addr + kLexSliceBytes);
        }
    }

    ~LexicalTlsCold() {
        for (void* p : overflow) std::free(p);
        overflow.clear();
        if (hot != nullptr && hot->slice_base != 0) {
            if (owns_mmap) {
                os_vm_release(reinterpret_cast<void*>(hot->slice_base), kLexSliceBytes);
            } else if (slice_idx != ~std::uint32_t{0}) {
                lexical_cage().release_slice(slice_idx);
            }
            *hot = {nullptr, nullptr, 0, 0, 0};
        }
    }
};

LexicalTlsCold& lexical_tls_cold() noexcept {
    thread_local LexicalTlsCold cold{};
    return cold;
}

} // namespace

LexicalTlsHot* lexical_tls_hot() noexcept {
    return &g_lexical_tls_hot;
}

void lexical_init_tls_slow(LexicalTlsHot* tls) noexcept {
    lexical_tls_cold().ensure_init(tls);
}

void* lexical_alloc_slow(LexicalTlsHot* tls, std::size_t bytes, std::size_t align) noexcept {
    auto& cold = lexical_tls_cold();
    cold.ensure_init(tls);

    if (align == 0 || (align & (align - 1U)) != 0) return nullptr;
    const std::size_t eff_align = std::max<std::size_t>(align, 8U);
    const std::size_t sz        = (bytes == 0) ? eff_align : bytes;
    const std::size_t pad_guard = std::max<std::size_t>(eff_align, 64U);
    if (sz > (static_cast<std::size_t>(-1) - pad_guard)) return nullptr;

    // Retry fast slice bump after lazy init or align > 64; always preserve 64 B alignment on tls->cur!
    const std::uintptr_t cur_a = reinterpret_cast<std::uintptr_t>(tls->cur);
    const std::uintptr_t end_a = reinterpret_cast<std::uintptr_t>(tls->end);
    if (cur_a != 0) {
        const std::uintptr_t mask    = eff_align - 1U;
        const std::uintptr_t aligned = (cur_a + mask) & ~mask;
        const std::uintptr_t next    = aligned + sz;
        const std::uintptr_t next64  = (next + 63U) & ~std::uintptr_t{63U};
        if (aligned >= cur_a && next >= aligned && next64 >= next && next64 <= end_a) {
            tls->cur               = reinterpret_cast<LexicalSlot*>(next64);
            const std::size_t used = static_cast<std::size_t>(next64 - tls->slice_base);
            if (used > cold.high_water) cold.high_water = used;
            return reinterpret_cast<void*>(aligned);
        }
    }

    // Unbounded overflow fallback: aligned malloc tracked per-thread, freed at lexical_leave / ~scope.
    const std::size_t posix_align = std::max<std::size_t>(eff_align, sizeof(void*));
    void*             ext         = nullptr;
    if (::posix_memalign(&ext, posix_align, sz) != 0 || ext == nullptr) return nullptr;
    cold.overflow.push_back(ext);
    tls->overflow_depth = static_cast<std::uint32_t>(cold.overflow.size());
    return ext;
}

void lexical_leave_overflow(LexicalTlsHot* tls, std::uint32_t target_overflow) noexcept {
    auto& cold = lexical_tls_cold();
    while (cold.overflow.size() > target_overflow) {
        std::free(cold.overflow.back());
        cold.overflow.pop_back();
    }
    tls->overflow_depth = static_cast<std::uint32_t>(cold.overflow.size());
}

} // namespace dct8::detail

extern "C" {

uint64_t dct8_lexical_enter(void) {
    auto* tls = dct8::detail::lexical_tls_hot();
    if (DCT8_UNLIKELY(!tls->initialized)) {
        dct8::detail::lexical_init_tls_slow(tls);
    }
    const std::uintptr_t cur_a = reinterpret_cast<std::uintptr_t>(tls->cur);
    const std::uint64_t  off   = (cur_a >= tls->slice_base) ? static_cast<std::uint64_t>(cur_a - tls->slice_base) : 0ULL;
    const std::uint64_t  ovf   = static_cast<std::uint64_t>(tls->overflow_depth);
    return (ovf << 40) | (off << 1) | 1ULL;
}

void* dct8_lexical_alloc(size_t bytes, size_t align) {
    auto* tls = dct8::detail::lexical_tls_hot();
    if (align == 0 || (align & (align - 1U)) != 0) return nullptr;
    if (align <= 64U && bytes <= (static_cast<std::size_t>(-1) - 63U)) {
        const std::size_t                stride = (bytes == 0U) ? 64U : ((bytes + 63U) & ~std::size_t{63U});
        dct8::detail::LexicalSlot* const cur    = tls->cur;
        dct8::detail::LexicalSlot* const end    = tls->end;
        const std::uintptr_t             cur_a  = reinterpret_cast<std::uintptr_t>(cur);
        const std::uintptr_t             end_a  = reinterpret_cast<std::uintptr_t>(end);
        if (DCT8_LIKELY(stride <= (end_a - cur_a))) {
            tls->cur = reinterpret_cast<dct8::detail::LexicalSlot*>(cur_a + stride);
            return static_cast<void*>(cur);
        }
    }
    return dct8::detail::lexical_alloc_slow(tls, bytes, align);
}

void dct8_lexical_leave(uint64_t mark) {
    if ((mark & 1ULL) == 0) return;
    auto*               tls        = dct8::detail::lexical_tls_hot();
    const std::size_t   target_off = static_cast<std::size_t>((mark >> 1) & ((1ULL << 39) - 1ULL)) & ~std::size_t{63U};
    const std::uint32_t target_ovf = static_cast<std::uint32_t>(mark >> 40);
    if (tls->slice_base != 0) {
        const std::uintptr_t target_cur = tls->slice_base + target_off;
        if (target_cur <= reinterpret_cast<std::uintptr_t>(tls->cur)) {
            tls->cur = reinterpret_cast<dct8::detail::LexicalSlot*>(target_cur);
        }
    }
    if (DCT8_UNLIKELY(tls->overflow_depth > target_ovf)) {
        dct8::detail::lexical_leave_overflow(tls, target_ovf);
    }
}

uint8_t dct8_lexical_in_cage(const void* ptr) {
    return dct8::lexical_arena::in_cage(ptr) ? 1U : 0U;
}

uintptr_t dct8_lexical_cage_base(void) {
    auto* tls = dct8::detail::lexical_tls_hot();
    if (DCT8_UNLIKELY(!tls->initialized)) {
        dct8::detail::lexical_init_tls_slow(tls);
    }
    return dct8::detail::g_lexical_cage_bounds.base.load(std::memory_order_acquire);
}

} // extern "C"
