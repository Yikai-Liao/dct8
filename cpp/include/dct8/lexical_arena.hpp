// SPDX-License-Identifier: MIT
// ============================================================================
// DCT8 Layer 0: Virtual-Address-Isolated Zero-Scan Lexical Arena
// ----------------------------------------------------------------------------
// Hides: demand-paged scratch VA cage (up to 4 GiB, gracefully downscaled
//   under RLIMIT_AS), recycled 4 MiB per-thread slices (up to 1,024 concurrent
//   threads), and unbounded overflow chunks.
// Caller contract: allocate strictly LIFO (do not allocate from an outer
//   `lexical_scope` while an inner `lexical_scope` is active) and never
//   dereference memory allocated from a `lexical_scope` after it exits.
// Failure semantics: `alloc`/`alloc_array` return nullptr / empty span on OOM,
//   invalid alignment, or arithmetic overflow (noexcept).
// ============================================================================
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

#ifdef __cplusplus
extern "C" {
#endif

/** Unpaired C-ABI lexical arena primitives for JIT code generation. */
uint64_t  dct8_lexical_enter(void);
void*     dct8_lexical_alloc(size_t bytes, size_t align);
void      dct8_lexical_leave(uint64_t mark);
uint8_t   dct8_lexical_in_cage(const void* ptr);
uintptr_t dct8_lexical_cage_base(void);

#ifdef __cplusplus
}
#endif

namespace dct8 {

namespace detail {

struct alignas(64) LexicalSlot {
    std::byte raw[64];
};

struct LexicalTlsHot {
    LexicalSlot*   cur;
    LexicalSlot*   end;
    std::uintptr_t slice_base;
    std::uint32_t  overflow_depth;
    std::uint32_t  initialized;
};

struct LexicalCageBounds {
    std::atomic<std::uintptr_t> base{0};
    std::atomic<std::size_t>    size{0};
};

extern LexicalCageBounds g_lexical_cage_bounds;

#if defined(__GNUC__) || defined(__clang__)
[[gnu::const]] LexicalTlsHot* lexical_tls_hot() noexcept;
#else
LexicalTlsHot* lexical_tls_hot() noexcept;
#endif

void  lexical_init_tls_slow(LexicalTlsHot* tls) noexcept;
void* lexical_alloc_slow(LexicalTlsHot* tls, std::size_t bytes, std::size_t align) noexcept;
void  lexical_leave_overflow(LexicalTlsHot* tls, std::uint32_t target_overflow) noexcept;

[[nodiscard]] inline std::uint64_t lexical_enter() noexcept {
    return ::dct8_lexical_enter();
}

[[nodiscard]] inline void* lexical_alloc(std::size_t bytes, std::size_t align = 64) noexcept {
    return ::dct8_lexical_alloc(bytes, align);
}

inline void lexical_leave(std::uint64_t mark) noexcept {
    ::dct8_lexical_leave(mark);
}

} // namespace detail

class lexical_arena {
public:
    static constexpr std::size_t kDefaultCageBytes = 4ULL << 30; // 4 GiB max demand-paged cage
    static constexpr std::size_t kSliceBytes       = 4ULL << 20; // 4 MiB per-thread slice (1,024 threads)
    static constexpr std::size_t kDefaultAlign     = 64;

    [[nodiscard]] static bool in_cage(const void* ptr) noexcept {
        const std::size_t sz = detail::g_lexical_cage_bounds.size.load(std::memory_order_acquire);
        if (sz == 0) return false;
        const std::uintptr_t base = detail::g_lexical_cage_bounds.base.load(std::memory_order_relaxed);
        return (reinterpret_cast<std::uintptr_t>(ptr) - base) < sz;
    }

    [[nodiscard]] static std::uintptr_t cage_base() noexcept {
        return ::dct8_lexical_cage_base();
    }
};

class lexical_scope {
public:
    lexical_scope() noexcept : tls_(detail::lexical_tls_hot()) {
#if defined(__GNUC__) || defined(__clang__)
        if (__builtin_expect(!tls_->initialized, 0)) {
            detail::lexical_init_tls_slow(tls_);
        }
#else
        if (!tls_->initialized) {
            detail::lexical_init_tls_slow(tls_);
        }
#endif
        saved_cur_ = tls_->cur;
        cur_       = reinterpret_cast<std::uintptr_t>(saved_cur_);
        end_       = reinterpret_cast<std::uintptr_t>(tls_->end);
        saved_ovf_ = tls_->overflow_depth;
    }

    ~lexical_scope() noexcept {
        tls_->cur = saved_cur_;
#if defined(__GNUC__) || defined(__clang__)
        if (__builtin_expect(tls_->overflow_depth > saved_ovf_, 0)) {
            detail::lexical_leave_overflow(tls_, saved_ovf_);
        }
#else
        if (tls_->overflow_depth > saved_ovf_) {
            detail::lexical_leave_overflow(tls_, saved_ovf_);
        }
#endif
    }

    lexical_scope(const lexical_scope&)            = delete;
    lexical_scope& operator=(const lexical_scope&) = delete;
    lexical_scope(lexical_scope&&)                 = delete;
    lexical_scope& operator=(lexical_scope&&)      = delete;

    [[nodiscard]] void* alloc(std::size_t bytes, std::size_t align = 64) noexcept {
        if (align == 0 || (align & (align - 1U)) != 0) return nullptr;
        if (align <= 64U && bytes <= (static_cast<std::size_t>(-1) - 63U)) {
            const std::size_t    stride = (bytes == 0U) ? 64U : ((bytes + 63U) & ~std::size_t{63U});
            const std::uintptr_t cur    = cur_;
#if defined(__GNUC__) || defined(__clang__)
            if (__builtin_expect(stride <= (end_ - cur), 1)) {
#else
            if (stride <= (end_ - cur)) {
#endif
                const std::uintptr_t next = cur + stride;
                cur_                      = next;
                tls_->cur                 = reinterpret_cast<detail::LexicalSlot*>(next);
                return reinterpret_cast<void*>(cur);
            }
        }
        void* p = detail::lexical_alloc_slow(tls_, bytes, align);
        cur_    = reinterpret_cast<std::uintptr_t>(tls_->cur);
        return p;
    }

    template <typename T>
    requires std::is_trivially_destructible_v<T>
    [[nodiscard]] std::span<T> alloc_array(std::size_t count) noexcept {
        if (count == 0) return {};
        if (count > (static_cast<std::size_t>(-1) / sizeof(T))) return {};
        constexpr std::size_t kAlign = alignof(T) > 64U ? alignof(T) : 64U;
        void* p = alloc(count * sizeof(T), kAlign);
        if (!p) return {};
        return std::span<T>(static_cast<T*>(p), count);
    }

private:
    detail::LexicalTlsHot* tls_;
    detail::LexicalSlot*   saved_cur_;
    std::uintptr_t         cur_;
    std::uintptr_t         end_;
    std::uint32_t          saved_ovf_;
};

} // namespace dct8
