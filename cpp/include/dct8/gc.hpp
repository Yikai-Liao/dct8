// SPDX-License-Identifier: MIT
// ============================================================================
// DCT8 Layer 2: Orthogonal C++20 Single-Owner GC Concepts (`heap`, `scope`,
// `gc<T>`, `edge<T>`, `root<T>`, `parcel<T>`, `vec<T>`, `allocator<T>`)
// ----------------------------------------------------------------------------
// Hides: unbounded 4 MiB self-describing chunks, 2-level ChunkRadix, Stride-
//   Immix/medium/large/kLargeSpan allocation, non-atomic Highway SIMD mark,
//   lazy sweep, and zero-copy cross-thread parcel transfer.
// Caller contract: each `heap` is single-owner (`Send + !Sync`); move an
//   unattached `heap` or transfer self-contained graphs via `dct8::pack` /
//   `parcel<T>` / `scope::adopt`; keep `gc<T>`/`vec<T>` on scoped stacks or
//   inside the same heap; store off-heap refs in `root<T>` (destroyed before
//   `heap`); use `edge<T>` or `scope::write` for mature->young generational
//   writes.
// Failure semantics: allocating calls throw `std::bad_alloc` with ctor-throw
//   rollback; concurrent second-thread attach or wrong-heap `allocator` traps
//   (`std::abort`) rather than silently corrupting memory.
// ============================================================================
#pragma once

#include "dct8/jit_abi.h"

#define DCT8_HAS_CARD_GENERATIONAL_CPP 1

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>

namespace dct8 {

class heap;
class scope;
template <typename T> class gc;
template <typename T> class edge;
template <typename T> class root;
template <typename T> class parcel;
template <typename T> requires std::is_trivially_destructible_v<T> class vec;
template <typename T> class allocator;

namespace detail {
struct ParcelPackAccess;
} // namespace detail

enum class collection_mode : std::uint8_t {
    full,         // Default: DCT8_BARRIER_NONE (signal-free full mark-sweep)
    generational, // Signal-free card-table generational (pair with edge<T> / scope::write / vec)
};

struct heap_options {
    std::size_t     max_bytes     = 0;
    std::size_t     collect_bytes = 0;
    std::size_t     eden_bytes    = 0;
    collection_mode mode          = collection_mode::full;
};

struct heap_stats {
    std::uint64_t collections       = 0;
    std::uint64_t minor_collections = 0;
    std::uint64_t major_collections = 0;
    std::uint64_t traced_live_bytes = 0;
    std::uint64_t manual_live_bytes = 0;
    std::uint64_t last_pause_ns     = 0;
    std::uint64_t max_pause_ns      = 0;
};

namespace detail {

// Unified 32 B cache-line-friendly extended TLS bump bin: cursor (+0) isolated from
// limit (+16) and collision-free 64-bit tag (+24) to prevent 8B STR -> 16B LDP STLF stalls.
// [0..19]: direct-mapped Tier-2 geometric sizes (320 B..8 KiB, 0% collision);
// [20..63]: small (<= 256 B) trivial + RAII + interpose slots.
inline constexpr std::uint8_t EXT_TIER2_COUNT    = 20U;
inline constexpr std::uint8_t EXT_SMALL_BASE     = 20U;
inline constexpr std::uint8_t EXT_SMALL_COUNT    = 44U;
inline constexpr std::uint8_t EXT_NOSCAN_BASE    = 18U; // w in [2..32] -> [20..50]
inline constexpr std::uint8_t EXT_INTERPOSE_BASE = 31U; // w in [2..32] -> [33..63]
inline constexpr std::uint8_t EXT_BIN_COUNT      = 64U;
inline constexpr std::uint8_t EXT_BIN_NONE       = 0xFFU;

inline constexpr std::array<std::uint16_t, EXT_TIER2_COUNT> TIER2_SIZE_CLASSES = {
    320,  384,  448,  512,  640,  768,  896,  1024, 1280, 1536,
    1792, 2048, 2560, 3072, 3584, 4096, 5120, 6144, 7168, 8192,
};

struct alignas(32) ExtBin {
    std::uintptr_t cursor = 0;
    std::uint64_t  pad_   = 0;
    std::uintptr_t limit  = 0;
    std::uint64_t  tag    = 0;
};

struct TypeSpec {
    std::uint32_t    stride      = 0;
    std::uint16_t    align       = 8;
    std::uint8_t     scan_kind   = DCT8_SCAN_CONSERVATIVE;
    std::uint8_t     fast_slot   = EXT_BIN_NONE;
    std::uint64_t    ptr_mask    = 0;
    dct8_finalize_fn finalize_fn = nullptr;
    dct8_trace_fn    trace_fn    = nullptr;
};

static_assert(sizeof(ExtBin) == 32 && sizeof(TypeSpec) == 32, "ExtBin and TypeSpec must be 32 B");

inline constexpr int tier2_class_index(std::size_t bytes, std::size_t align) noexcept {
    const std::size_t eff_align = align < 8U ? 8U : align;
    for (std::size_t i = 0; i < EXT_TIER2_COUNT; ++i) {
        const std::size_t cls = TIER2_SIZE_CLASSES[i];
        if (cls >= bytes && (cls & (eff_align - 1U)) == 0U) return static_cast<int>(i);
    }
    return -1;
}

inline constexpr std::uint8_t ext_small_slot(std::uint32_t w,
                                             std::uint8_t  scan_kind,
                                             bool          has_fin,
                                             std::uint64_t ptr_mask) noexcept {
    if (!has_fin && w >= 2U && w <= 32U) {
        if (scan_kind == DCT8_SCAN_POINTER_FREE) return static_cast<std::uint8_t>(EXT_NOSCAN_BASE + w);
        if (scan_kind == DCT8_SCAN_CONSERVATIVE && ptr_mask == 0ULL) {
            return static_cast<std::uint8_t>(EXT_INTERPOSE_BASE + w);
        }
    }
    std::uint64_t h = static_cast<std::uint64_t>(w)
                      + (has_fin ? (29ULL + static_cast<std::uint64_t>(scan_kind) * 7ULL)
                                 : (17ULL + static_cast<std::uint64_t>(scan_kind) * 5ULL));
    if (ptr_mask != 0ULL) h += ((ptr_mask * 0x9E3779B97F4A7C15ULL) >> 56U);
    return static_cast<std::uint8_t>(EXT_SMALL_BASE + (h % EXT_SMALL_COUNT));
}

// Lossless 64-bit tag for trivial small/Tier-2 bins (bit 0 == 0, bits 48..63 == 0).
inline constexpr std::uint64_t ext_trivial_tag(std::uint32_t code,
                                               std::uint8_t  scan_kind,
                                               std::uint64_t ptr_mask) noexcept {
    return (ptr_mask << 16U) | (static_cast<std::uint64_t>(scan_kind) << 8U)
           | (static_cast<std::uint64_t>(code) << 1U);
}

inline std::uint64_t ext_bin_tag_for_spec(const TypeSpec* spec,
                                          std::uint16_t   bstride,
                                          int             med_idx) noexcept {
    if (spec->finalize_fn == nullptr && spec->trace_fn == nullptr) {
        if (med_idx < 0 && bstride <= 256U) {
            if (spec->scan_kind == DCT8_SCAN_POINTER_FREE || spec->scan_kind == DCT8_SCAN_CONSERVATIVE) {
                return ext_trivial_tag(static_cast<std::uint32_t>(bstride >> 3), spec->scan_kind, 0ULL);
            }
            if (spec->scan_kind == DCT8_SCAN_BITMAP64) {
                return ext_trivial_tag(static_cast<std::uint32_t>(bstride >> 3), DCT8_SCAN_BITMAP64, spec->ptr_mask);
            }
        } else if (med_idx >= 0
                   && (spec->scan_kind == DCT8_SCAN_POINTER_FREE || spec->scan_kind == DCT8_SCAN_CONSERVATIVE)) {
            return ext_trivial_tag(64U + static_cast<std::uint32_t>(med_idx), spec->scan_kind, 0ULL);
        }
    }
    return reinterpret_cast<std::uintptr_t>(spec) | 1ULL;
}

// Compiled Layer-2 slow paths (defined in cpp/src/heap.cpp)
void*         cpp_alloc_slow(dct8_thread_hot* tls, const TypeSpec* spec, std::size_t dyn_bytes = 0) noexcept;
void          cpp_rollback_failed_ctor(dct8_heap_t* heap, void* ptr) noexcept;
void*         cpp_allocator_alloc(dct8_heap_t* expected_heap, const TypeSpec* spec, std::size_t bytes) noexcept;
std::uint64_t cpp_scope_enter(dct8_heap_t* heap, std::uintptr_t stack_hi_hint, dct8_thread_hot** tls_out, ExtBin** ext_bins_out) noexcept;
dct8_heap_t*  cpp_parcel_scope_enter(dct8_thread_hot** tls_out, ExtBin** ext_bins_out, std::uint64_t* token_out) noexcept;
dct8_parcel   cpp_parcel_scope_seal(dct8_heap_t* builder, std::uint64_t token, void* root) noexcept;
void          cpp_write_barrier_slot(const void* slot_addr) noexcept;

// Handle traits
template <template <typename> class Tpl, typename T> inline constexpr bool IS_INST_RAW = false;
template <template <typename> class Tpl, typename U> inline constexpr bool IS_INST_RAW<Tpl, Tpl<U>> = true;
template <template <typename> class Tpl, typename T> inline constexpr bool IS_INST_V = IS_INST_RAW<Tpl, std::remove_cvref_t<T>>;
template <typename T> inline constexpr bool IS_VEC_RAW = false;
template <typename T> inline constexpr bool IS_VEC_RAW<vec<T>> = true;
template <typename T> inline constexpr bool IS_VEC_V = IS_VEC_RAW<std::remove_cvref_t<T>>;

// ----------------------------------------------------------------------------
// C++20 `[dcl.init.aggr]/16` Exact Arity-32 `consteval` Pointer Projection
// ----------------------------------------------------------------------------
struct UProbe {
    template <typename T> operator T() const noexcept;
};

template <typename Derived>
struct BaseProbe {
    template <typename B>
    requires (!std::is_same_v<std::remove_cvref_t<B>, Derived> && std::is_base_of_v<std::remove_cvref_t<B>, Derived>)
    operator B() const noexcept;
};

template <typename T, std::size_t... Is>
consteval bool can_nested_braced_probe(std::index_sequence<Is...>) {
    return requires { T{{((void)Is, UProbe{})}...}; };
}

template <typename T, std::size_t... Tail>
consteval bool has_base_at_n(std::index_sequence<Tail...>) {
    return requires { T{BaseProbe<T>{}, {((void)Tail, UProbe{})}...}; };
}

template <typename T, std::size_t N = 32>
consteval std::size_t detect_exact_arity() {
    if constexpr (N == 0) return 0;
    else if constexpr (can_nested_braced_probe<T>(std::make_index_sequence<N>{})
                       && !can_nested_braced_probe<T>(std::make_index_sequence<N + 1>{})) {
        return has_base_at_n<T>(std::make_index_sequence<N - 1>{}) ? 0 : N;
    } else return detect_exact_arity<T, N - 1>();
}

template <typename T> consteval bool type_has_any_ptr();
template <typename... Fs> consteval bool any_field_has_ptr() { return (type_has_any_ptr<Fs>() || ...); }

template <std::size_t N, typename T, typename Fn>
constexpr decltype(auto) visit_aggregate_n(T& obj, Fn&& fn) {
    if constexpr (N == 1) { auto& [f0] = obj; return fn(f0); }
    else if constexpr (N == 2) { auto& [f0, f1] = obj; return fn(f0, f1); }
    else if constexpr (N == 3) { auto& [f0, f1, f2] = obj; return fn(f0, f1, f2); }
    else if constexpr (N == 4) { auto& [f0, f1, f2, f3] = obj; return fn(f0, f1, f2, f3); }
    else if constexpr (N == 5) { auto& [f0, f1, f2, f3, f4] = obj; return fn(f0, f1, f2, f3, f4); }
    else if constexpr (N == 6) { auto& [f0, f1, f2, f3, f4, f5] = obj; return fn(f0, f1, f2, f3, f4, f5); }
    else if constexpr (N == 7) { auto& [f0, f1, f2, f3, f4, f5, f6] = obj; return fn(f0, f1, f2, f3, f4, f5, f6); }
    else if constexpr (N == 8) { auto& [f0, f1, f2, f3, f4, f5, f6, f7] = obj; return fn(f0, f1, f2, f3, f4, f5, f6, f7); }
    else if constexpr (N == 9) { auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8] = obj; return fn(f0, f1, f2, f3, f4, f5, f6, f7, f8); }
    else if constexpr (N == 10) { auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9] = obj; return fn(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9); }
    else if constexpr (N == 11) { auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10] = obj; return fn(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10); }
    else if constexpr (N == 12) { auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11] = obj; return fn(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11); }
    else if constexpr (N == 13) { auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12] = obj; return fn(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12); }
    else if constexpr (N == 14) { auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13] = obj; return fn(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13); }
    else if constexpr (N == 15) { auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14] = obj; return fn(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14); }
    else if constexpr (N == 16) { auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15] = obj; return fn(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15); }
    else if constexpr (N == 17) { auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16] = obj; return fn(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16); }
    else if constexpr (N == 18) { auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17] = obj; return fn(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17); }
    else if constexpr (N == 19) { auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18] = obj; return fn(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18); }
    else if constexpr (N == 20) { auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19] = obj; return fn(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19); }
    else if constexpr (N == 21) { auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20] = obj; return fn(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20); }
    else if constexpr (N == 22) { auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21] = obj; return fn(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21); }
    else if constexpr (N == 23) { auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22] = obj; return fn(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22); }
    else if constexpr (N == 24) { auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23] = obj; return fn(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23); }
    else if constexpr (N == 25) { auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23, f24] = obj; return fn(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23, f24); }
    else if constexpr (N == 26) { auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23, f24, f25] = obj; return fn(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23, f24, f25); }
    else if constexpr (N == 27) { auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23, f24, f25, f26] = obj; return fn(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23, f24, f25, f26); }
    else if constexpr (N == 28) { auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23, f24, f25, f26, f27] = obj; return fn(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23, f24, f25, f26, f27); }
    else if constexpr (N == 29) { auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23, f24, f25, f26, f27, f28] = obj; return fn(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23, f24, f25, f26, f27, f28); }
    else if constexpr (N == 30) { auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23, f24, f25, f26, f27, f28, f29] = obj; return fn(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23, f24, f25, f26, f27, f28, f29); }
    else if constexpr (N == 31) { auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23, f24, f25, f26, f27, f28, f29, f30] = obj; return fn(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23, f24, f25, f26, f27, f28, f29, f30); }
    else if constexpr (N == 32) { auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23, f24, f25, f26, f27, f28, f29, f30, f31] = obj; return fn(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23, f24, f25, f26, f27, f28, f29, f30, f31); }
}

template <typename T>
consteval bool is_direct_ptr_word() {
    return std::is_pointer_v<T> || IS_INST_V<gc, T> || IS_INST_V<edge, T> || IS_VEC_V<T>;
}

template <typename T>
consteval bool type_has_any_ptr() {
    using U = std::remove_all_extents_t<std::remove_cvref_t<T>>;
    if constexpr (IS_INST_V<gc, U> || IS_INST_V<edge, U> || IS_VEC_V<U>) return true;
    else if constexpr (std::is_pointer_v<U>) return !std::is_function_v<std::remove_pointer_t<U>>;
    else if constexpr (std::is_void_v<U> || std::is_scalar_v<U> || std::is_empty_v<U>) return false;
    else if constexpr (sizeof(U) < sizeof(void*)) return false;
    else if constexpr (std::is_aggregate_v<U> && !std::is_union_v<U>) {
        constexpr std::size_t N = detect_exact_arity<U>();
        if constexpr (N >= 1 && N <= 32) {
            return decltype([](U* p) {
                return visit_aggregate_n<N>(*p, [](auto&... fs) {
                    return std::bool_constant<any_field_has_ptr<decltype(fs)...>()>{};
                });
            }(nullptr))::value;
        }
        return true;
    } else return true;
}

template <typename T>
std::uint64_t compute_type_ptr_mask() noexcept {
    if constexpr (!type_has_any_ptr<T>()) return 0ULL;
    else if constexpr (sizeof(T) > 512U) return ~0ULL;
    else if constexpr (is_direct_ptr_word<T>()) return 1ULL;
    else if constexpr (std::is_aggregate_v<T> && !std::is_union_v<T>) {
        constexpr std::size_t N = detect_exact_arity<T>();
        if constexpr (N >= 1 && N <= 32) {
            alignas(T) std::byte buf[sizeof(T)]{};
            T*                   dummy = reinterpret_cast<T*>(buf);
            const std::uintptr_t base  = reinterpret_cast<std::uintptr_t>(dummy);
            std::uint64_t        mask  = 0ULL;
            auto                 inspect = [&](const auto& f) noexcept {
                using F = std::remove_cvref_t<decltype(f)>;
                if constexpr (type_has_any_ptr<F>()) {
                    const std::size_t w0 = (reinterpret_cast<std::uintptr_t>(&f) - base) >> 3;
                    if constexpr (is_direct_ptr_word<F>()) { if (w0 < 64U) mask |= (1ULL << w0); }
                    else if constexpr (!std::is_array_v<F> && sizeof(F) <= 512U) {
                        if (w0 < 64U) mask |= (compute_type_ptr_mask<F>() << w0);
                    } else {
                        for (std::size_t k = 0, wn = (sizeof(F) + 7U) >> 3; k < wn && (w0 + k) < 64U; ++k) {
                            mask |= (1ULL << (w0 + k));
                        }
                    }
                }
            };
            visit_aggregate_n<N>(*dummy, [&](const auto&... fs) noexcept { (inspect(fs), ...); });
            return mask;
        }
    }
    const std::size_t words = (sizeof(T) + 7U) >> 3;
    return (words >= 64U) ? ~0ULL : ((1ULL << words) - 1ULL);
}

template <typename T> consteval bool is_exact_word_aligned_aggregate();

template <typename F>
consteval bool field_supports_consteval_mask() {
    using U = std::remove_cvref_t<F>;
    if constexpr (std::is_empty_v<U> || alignof(U) != sizeof(void*) || sizeof(U) < sizeof(void*)
                  || (sizeof(U) % sizeof(void*)) != 0U) return false;
    else if constexpr (!type_has_any_ptr<U>() || is_direct_ptr_word<U>() || std::is_array_v<U>) return true;
    else return is_exact_word_aligned_aggregate<U>();
}

template <typename T>
consteval bool is_exact_word_aligned_aggregate() {
    if constexpr (!std::is_aggregate_v<T> || std::is_union_v<T> || !std::is_standard_layout_v<T>
                  || alignof(T) != sizeof(void*) || sizeof(T) > 512U || (sizeof(T) % sizeof(void*)) != 0U) {
        return false;
    } else {
        constexpr std::size_t N = detect_exact_arity<T>();
        if constexpr (N < 1 || N > 32) {
            return false;
        } else {
            return decltype([](T* p) {
                return visit_aggregate_n<N>(*p, [](auto&... fs) {
                    constexpr bool        ALL_OK = (field_supports_consteval_mask<decltype(fs)>() && ...);
                    constexpr std::size_t SUM_SZ = (sizeof(std::remove_cvref_t<decltype(fs)>) + ...);
                    return std::bool_constant<ALL_OK && (SUM_SZ == sizeof(T))>{};
                });
            }(nullptr))::value;
        }
    }
}

template <typename T>
inline constexpr bool HAS_CONSTEVAL_PTR_MASK =
    !type_has_any_ptr<T>() || (sizeof(T) > 512U) || is_direct_ptr_word<T>() || is_exact_word_aligned_aggregate<T>();

template <typename T> consteval std::uint64_t consteval_type_ptr_mask() noexcept;

template <typename... Fs>
consteval std::uint64_t consteval_fields_mask() noexcept {
    std::uint64_t mask = 0ULL;
    std::size_t   w0   = 0U;
    auto          step = [&]<typename F>() {
        using U = std::remove_cvref_t<F>;
        constexpr std::size_t WORD_COUNT = sizeof(U) / sizeof(void*);
        if constexpr (type_has_any_ptr<U>()) {
            if constexpr (is_direct_ptr_word<U>()) { if (w0 < 64U) mask |= (1ULL << w0); }
            else if constexpr (!std::is_array_v<U> && is_exact_word_aligned_aggregate<U>()) {
                if (w0 < 64U) mask |= (consteval_type_ptr_mask<U>() << w0);
            } else {
                for (std::size_t k = 0; k < WORD_COUNT && (w0 + k) < 64U; ++k) mask |= (1ULL << (w0 + k));
            }
        }
        w0 += WORD_COUNT;
    };
    (step.template operator()<Fs>(), ...);
    return mask;
}

template <typename T>
consteval std::uint64_t consteval_type_ptr_mask() noexcept {
    if constexpr (!type_has_any_ptr<T>()) return 0ULL;
    else if constexpr (sizeof(T) > 512U) return ~0ULL;
    else if constexpr (is_direct_ptr_word<T>()) return 1ULL;
    else if constexpr (is_exact_word_aligned_aggregate<T>()) {
        constexpr std::size_t N = detect_exact_arity<T>();
        return decltype([](T* p) {
            return visit_aggregate_n<N>(*p, [](auto&... fs) {
                return std::integral_constant<std::uint64_t, consteval_fields_mask<decltype(fs)...>()>{};
            });
        }(nullptr))::value;
    }
    return 0ULL;
}

template <typename T>
inline const std::uint64_t kTypePtrMask =
    HAS_CONSTEVAL_PTR_MASK<T> ? consteval_type_ptr_mask<T>()
                              : (type_has_any_ptr<T>() ? compute_type_ptr_mask<T>() : 0ULL);

template <typename T>
[[gnu::always_inline]] inline std::uint64_t get_type_ptr_mask() noexcept {
    if constexpr (HAS_CONSTEVAL_PTR_MASK<T>) return consteval_type_ptr_mask<T>();
    return kTypePtrMask<T>;
}

// Per-Type `.rodata` `TypeSpec` Emission (`constexpr` when consteval-projectable, runtime fallback otherwise)
template <typename T>
consteval std::size_t compute_type_stride() noexcept {
    constexpr std::size_t EFF_ALIGN = alignof(T) > 8U ? alignof(T) : 8U;
    constexpr std::size_t RAW       = ((sizeof(T) > 16U ? sizeof(T) : 16U) + EFF_ALIGN - 1U) & ~(EFF_ALIGN - 1U);
    if constexpr (RAW > 256U && RAW <= 8192U) {
        constexpr int MI = tier2_class_index(RAW, EFF_ALIGN);
        if constexpr (MI >= 0) return static_cast<std::size_t>(TIER2_SIZE_CLASSES[static_cast<std::size_t>(MI)]);
    }
    return RAW;
}

template <typename T>
constexpr TypeSpec build_type_spec(std::uint64_t ptr_mask) noexcept {
    constexpr std::size_t   STRIDE_SZ = compute_type_stride<T>();
    constexpr std::uint32_t STRIDE32  = (STRIDE_SZ <= 0xFFFFFFFFULL) ? static_cast<std::uint32_t>(STRIDE_SZ) : 0U;
    constexpr std::uint16_t ALIGN     = (alignof(T) > 32768U) ? 0xFFFFU : static_cast<std::uint16_t>(alignof(T) > 8U ? alignof(T) : 8U);
    constexpr std::uint8_t  SCAN_KIND = static_cast<std::uint8_t>(
        !type_has_any_ptr<T>() ? DCT8_SCAN_POINTER_FREE : (sizeof(T) <= 512U ? DCT8_SCAN_BITMAP64 : DCT8_SCAN_CONSERVATIVE));
    constexpr dct8_finalize_fn FIN =
        std::is_trivially_destructible_v<T> ? nullptr : +[](void* q) { static_cast<T*>(q)->~T(); };
    const std::uint64_t eff_mask = (SCAN_KIND == DCT8_SCAN_BITMAP64) ? ptr_mask : 0ULL;
    std::uint8_t        slot     = EXT_BIN_NONE;
    if constexpr (STRIDE_SZ <= 256U) {
        slot = ext_small_slot(static_cast<std::uint32_t>(STRIDE_SZ >> 3), SCAN_KIND, FIN != nullptr, eff_mask);
    } else if constexpr (STRIDE_SZ <= 8192U) {
        constexpr int MI = tier2_class_index(STRIDE_SZ, alignof(T) > 8U ? alignof(T) : 8U);
        if constexpr (MI >= 0) slot = static_cast<std::uint8_t>(MI);
    }
    return TypeSpec{STRIDE32, ALIGN, SCAN_KIND, slot, eff_mask, FIN, nullptr};
}

template <typename T>
inline constexpr bool HAS_CONSTEVAL_SPEC =
    HAS_CONSTEVAL_PTR_MASK<T> || !(std::is_aggregate_v<T> && !std::is_union_v<T>);

template <typename T>
consteval std::uint64_t consteval_spec_ptr_mask() noexcept {
    if constexpr (HAS_CONSTEVAL_PTR_MASK<T>) return consteval_type_ptr_mask<T>();
    constexpr std::size_t WORDS = (sizeof(T) + 7U) >> 3;
    return (WORDS >= 64U) ? ~0ULL : ((1ULL << WORDS) - 1ULL);
}

template <typename T>
struct TypeSpecHolder {
    static inline constexpr TypeSpec SPEC = build_type_spec<T>(consteval_spec_ptr_mask<T>());
};

template <typename T>
[[gnu::always_inline]] inline const TypeSpec& type_spec_of() noexcept {
    if constexpr (HAS_CONSTEVAL_SPEC<T>) return TypeSpecHolder<T>::SPEC;
    static const TypeSpec SPEC = build_type_spec<T>(compute_type_ptr_mask<T>());
    return SPEC;
}

template <typename T, typename... Args>
consteval bool is_nothrow_in_place() noexcept {
    if constexpr (std::is_constructible_v<T, Args...>) return std::is_nothrow_constructible_v<T, Args...>;
    return noexcept(::new (std::declval<void*>()) T{std::declval<Args>()...});
}

template <typename T, typename... Args>
[[gnu::always_inline]] inline T* construct_in_place(void* mem, Args&&... args) {
    if constexpr (std::is_constructible_v<T, Args...>) return ::new (mem) T(std::forward<Args>(args)...);
    return ::new (mem) T{std::forward<Args>(args)...};
}

} // namespace detail

// Compile-time safety trait for `heap::run(fn)` return types
template <typename T>
struct is_heap_independent
    : std::bool_constant<
          std::is_void_v<T> || detail::IS_INST_V<root, T> || detail::IS_INST_V<parcel, T>
          || (!detail::is_direct_ptr_word<std::remove_cvref_t<T>>()
              && (std::is_arithmetic_v<T> || std::is_enum_v<T> || std::is_empty_v<T>
                  || (std::is_aggregate_v<T> && std::is_trivially_copyable_v<T> && !detail::type_has_any_ptr<T>())))> {};

template <typename A, typename B>
struct is_heap_independent<std::pair<A, B>>
    : std::bool_constant<is_heap_independent<std::remove_cvref_t<A>>::value && is_heap_independent<std::remove_cvref_t<B>>::value> {};
template <typename... Ts>
struct is_heap_independent<std::tuple<Ts...>>
    : std::bool_constant<(is_heap_independent<std::remove_cvref_t<Ts>>::value && ...)> {};
template <typename T>
struct is_heap_independent<std::optional<T>> : std::bool_constant<is_heap_independent<std::remove_cvref_t<T>>::value> {};
template <typename T, std::size_t N>
struct is_heap_independent<std::array<T, N>> : std::bool_constant<is_heap_independent<std::remove_cvref_t<T>>::value> {};
template <typename T>
inline constexpr bool is_heap_independent_v = is_heap_independent<std::remove_cvref_t<T>>::value;

// ============================================================================
// 1. `dct8::gc<T>` — 8 B Trivially Destructible Managed Reference (No Implicit T*)
// ============================================================================
template <typename T>
class gc {
public:
    using element_type = T;
    constexpr gc() noexcept = default;
    constexpr gc(std::nullptr_t) noexcept : ptr_(nullptr) {}
    constexpr explicit gc(T* raw) noexcept : ptr_(raw) {}
    template <typename U> requires std::is_convertible_v<U*, T*>
    constexpr gc(gc<U> other) noexcept : ptr_(other.get()) {}
    template <typename U> requires std::is_convertible_v<U*, T*>
    constexpr explicit gc(edge<U> other) noexcept;

    [[nodiscard]] constexpr T* get() const noexcept { return ptr_; }
    [[nodiscard]] constexpr T* operator->() const noexcept { return ptr_; }
    [[nodiscard]] constexpr T& operator*() const noexcept { return *ptr_; }
    [[nodiscard]] constexpr explicit operator bool() const noexcept { return ptr_ != nullptr; }
    friend constexpr bool operator==(gc a, gc b) noexcept { return a.ptr_ == b.ptr_; }
    friend constexpr bool operator==(gc a, std::nullptr_t) noexcept { return a.ptr_ == nullptr; }

private:
    T* ptr_ = nullptr;
};

static_assert(sizeof(gc<int>) == sizeof(void*) && std::is_trivially_copyable_v<gc<int>>, "gc<T> must be 8 B trivial");

// ============================================================================
// 1b. `dct8::edge<T>` — 8 B Trivially Destructible Member Reference with Auto Card Barrier
// ============================================================================
/**
 * Managed object member reference with automatic 512 B card-table write barrier.
 *
 * Notes
 * -----
 * Both `operator=(gc<T>)` and explicit `operator=(const edge&)` emit `cpp_write_barrier_slot(this)`
 * when non-null (safely no-oping on stack/`malloc` and routing `> 4 MiB` `kLargeSpan` continuation
 * chunks via `ChunkRadix` onto `head_chunk->cards[320]`). Assigning `nullptr` skips the barrier.
 */
template <typename T>
class edge {
public:
    using element_type = T;
    constexpr edge() noexcept = default;
    constexpr explicit edge(std::nullptr_t) noexcept : ptr_(nullptr) {}
    constexpr explicit edge(gc<T> p) noexcept : ptr_(p.get()) {}
    constexpr explicit edge(T* raw) noexcept : ptr_(raw) {}
    template <typename U> requires std::is_convertible_v<U*, T*>
    constexpr explicit edge(gc<U> other) noexcept : ptr_(other.get()) {}
    edge(const edge&) noexcept = default;
    ~edge() noexcept           = default;

    edge& operator=(std::nullptr_t) noexcept { ptr_ = nullptr; return *this; }
    edge& operator=(gc<T> p) noexcept { return assign_raw(p.get()); }
    edge& operator=(const edge& other) noexcept { return assign_raw(other.ptr_); }
    template <typename U> requires std::is_convertible_v<U*, T*>
    edge& operator=(const edge<U>& other) noexcept { return assign_raw(other.get()); }

    [[nodiscard]] constexpr gc<T> as_gc() const noexcept { return gc<T>(ptr_); }
    [[nodiscard]] constexpr T*    get() const noexcept { return ptr_; }
    [[nodiscard]] constexpr T*    operator->() const noexcept { return ptr_; }
    [[nodiscard]] constexpr T&    operator*() const noexcept { return *ptr_; }
    [[nodiscard]] constexpr explicit operator bool() const noexcept { return ptr_ != nullptr; }
    friend constexpr bool operator==(edge a, edge b) noexcept { return a.ptr_ == b.ptr_; }
    friend constexpr bool operator==(edge a, gc<T> b) noexcept { return a.ptr_ == b.get(); }
    friend constexpr bool operator==(edge a, std::nullptr_t) noexcept { return a.ptr_ == nullptr; }

private:
    edge& assign_raw(T* p) noexcept {
        ptr_ = p;
        if (ptr_ != nullptr) detail::cpp_write_barrier_slot(this);
        return *this;
    }
    T* ptr_ = nullptr;
};

template <typename T> template <typename U> requires std::is_convertible_v<U*, T*>
constexpr gc<T>::gc(edge<U> other) noexcept : ptr_(other.get()) {}

static_assert(sizeof(edge<int>) == sizeof(void*) && std::is_trivially_destructible_v<edge<int>>, "edge<T> must be 8 B");

// ============================================================================
// 1c. `dct8::parcel<T>` — 16 B Move-Only Zero-Copy Cross-Thread Graph Transfer
// ============================================================================
/**
 * Self-contained, move-only (`Send`) handle owning an intrusive list of detached blocks.
 *
 * Notes
 * -----
 * Built via `dct8::pack(fn)` on a producer thread and either inspected/dropped directly
 * on a consumer thread or spliced into a destination `dct8::heap` in O(1) via `scope::adopt`.
 */
template <typename T>
class parcel {
public:
    using element_type = T;
    constexpr parcel() noexcept      = default;
    parcel(const parcel&)            = delete;
    parcel& operator=(const parcel&) = delete;
    parcel(parcel&& other) noexcept : raw_(std::exchange(other.raw_, dct8_parcel{nullptr, nullptr})) {}
    parcel& operator=(parcel&& other) noexcept {
        if (this != &other) { reset(); raw_ = std::exchange(other.raw_, dct8_parcel{nullptr, nullptr}); }
        return *this;
    }
    ~parcel() { reset(); }

    void reset() noexcept { if (raw_.blocks || raw_.root) ::dct8_parcel_drop(&raw_); }
    [[nodiscard]] T*       get() noexcept { return static_cast<T*>(raw_.root); }
    [[nodiscard]] const T* get() const noexcept { return static_cast<const T*>(raw_.root); }
    [[nodiscard]] T*       operator->() noexcept { return get(); }
    [[nodiscard]] const T* operator->() const noexcept { return get(); }
    [[nodiscard]] T&       operator*() noexcept { return *get(); }
    [[nodiscard]] const T& operator*() const noexcept { return *get(); }
    [[nodiscard]] explicit operator bool() const noexcept { return raw_.root != nullptr; }
    [[nodiscard]] dct8_parcel release_raw() noexcept { return std::exchange(raw_, dct8_parcel{nullptr, nullptr}); }

private:
    friend class scope;
    friend struct detail::ParcelPackAccess;
    explicit parcel(dct8_parcel raw) noexcept : raw_(raw) {}
    dct8_parcel raw_{nullptr, nullptr};
};

static_assert(sizeof(parcel<int>) == 16, "parcel<T> must be 16 bytes");

// ============================================================================
// 2. `dct8::root<T>` — Move-Only Persistent Off-Heap GC Root
// ============================================================================
template <typename T>
class root {
public:
    using element_type = T;
    root() noexcept              = default;
    root(const root&)            = delete;
    root& operator=(const root&) = delete;
    root(root&& o) noexcept : heap_(std::exchange(o.heap_, nullptr)), slot_(std::exchange(o.slot_, nullptr)) {}
    root& operator=(root&& o) noexcept {
        if (this != &o) { release(); heap_ = std::exchange(o.heap_, nullptr); slot_ = std::exchange(o.slot_, nullptr); }
        return *this;
    }
    ~root() { release(); }

    root& operator=(gc<T> p) noexcept { reset(p); return *this; }
    void  reset(gc<T> p = {}) noexcept { if (heap_ && slot_) ::dct8_root_set(heap_, slot_, reinterpret_cast<std::uintptr_t>(p.get())); }
    [[nodiscard]] root<T> clone() const { return (heap_ && slot_) ? root<T>(heap_, ::dct8_root_alloc(heap_, *slot_)) : root<T>{}; }
    [[nodiscard]] gc<T>   as_gc() const noexcept { return gc<T>(get()); }
    [[nodiscard]] T*      get() const noexcept { return slot_ ? reinterpret_cast<T*>(*slot_) : nullptr; }
    [[nodiscard]] T*      operator->() const noexcept { return get(); }
    [[nodiscard]] T&      operator*() const noexcept { return *get(); }
    [[nodiscard]] explicit operator bool() const noexcept { return get() != nullptr; }

private:
    friend class scope;
    friend class heap;
    root(dct8_heap_t* h, std::uintptr_t* s) noexcept : heap_(h), slot_(s) {}
    void release() noexcept {
        if (heap_ && slot_) { ::dct8_root_free(heap_, slot_); heap_ = nullptr; slot_ = nullptr; }
    }
    dct8_heap_t*    heap_ = nullptr;
    std::uintptr_t* slot_ = nullptr;
};

// ============================================================================
// 3. `dct8::scope` — Non-Copyable, Non-Movable, Stack-Only Capability Token
// ============================================================================
class scope {
public:
    scope(const scope&)            = delete;
    scope& operator=(const scope&) = delete;
    scope(scope&&)                 = delete;
    scope& operator=(scope&&)      = delete;

    /**
     * Allocate and construct a managed object of type `T` inside this scope's heap.
     *
     * Parameters
     * ----------
     * args : Args&&...
     *     Arguments forwarded to `T`'s constructor or aggregate brace initializer.
     *
     * Returns
     * -------
     * gc<T>
     *     Managed handle pointing to the newly constructed object.
     *
     * Throws
     * ------
     * std::bad_alloc on OOM or unsupported alignment (> 32 KiB); propagates any exception
     * thrown by `T`'s constructor after rolling back the slot's allocation/finalizer state.
     */
    template <typename T, typename... Args>
    [[nodiscard]] gc<T> make(Args&&... args) {
        constexpr std::size_t   STRIDE  = detail::compute_type_stride<T>();
        constexpr int           MED_IDX = (STRIDE > 256U && STRIDE <= 8192U)
                                              ? detail::tier2_class_index(STRIDE, alignof(T) > 8U ? alignof(T) : 8U)
                                              : -1;
        const detail::TypeSpec& spec    = detail::type_spec_of<T>();

        void* mem = nullptr;
        if constexpr (STRIDE <= 256U || MED_IDX >= 0) {
            const std::uint64_t  tag  = detail::ext_bin_tag_for_spec(&spec, static_cast<std::uint16_t>(STRIDE), MED_IDX);
            detail::ExtBin&      bin  = ext_bins_[spec.fast_slot];
            const std::uintptr_t p    = bin.cursor;
            const std::uintptr_t next = p + STRIDE;
#if defined(__GNUC__) || defined(__clang__)
            if (__builtin_expect(next <= bin.limit && bin.tag == tag, 1)) {
#else
            if (next <= bin.limit && bin.tag == tag) {
#endif
                bin.cursor = next;
                mem        = reinterpret_cast<void*>(p);
            } else {
                mem = detail::cpp_alloc_slow(tls_, &spec);
            }
        } else {
            mem = detail::cpp_alloc_slow(tls_, &spec, (STRIDE > 0xFFFFFFFFULL) ? STRIDE : 0U);
        }

        if (!mem) throw std::bad_alloc{};
        if constexpr (detail::is_nothrow_in_place<T, Args...>()) {
            return gc<T>(detail::construct_in_place<T>(mem, std::forward<Args>(args)...));
        } else {
            try {
                return gc<T>(detail::construct_in_place<T>(mem, std::forward<Args>(args)...));
            } catch (...) {
                detail::cpp_rollback_failed_ctor(heap_, mem);
                throw;
            }
        }
    }

    /**
     * Store a value into a managed object's slot or member field and mark its generational card.
     *
     * Parameters
     * ----------
     * owner : const Owner* | Owner* | gc<Owner> | const root<Owner>&
     *     Head pointer or handle to the owning object (no-op if null).
     * slot / member : Slot& | Field Owner::*
     *     Target slot reference or pointer-to-data-member inside `*owner`.
     * val : Val&&
     *     Value assigned into the target field.
     */
    template <typename Owner, typename Slot, typename Val>
    void write(const Owner* owner, Slot& slot, Val&& val) const noexcept {
        slot = std::forward<Val>(val);
        if (owner != nullptr) ::dct8_write_barrier(tls_, owner);
    }
    template <typename Owner, typename Slot, typename Val>
    void write(gc<Owner> owner, Slot& slot, Val&& val) const noexcept {
        slot = std::forward<Val>(val);
        if (const Owner* p = owner.get()) ::dct8_write_barrier_unchecked(p);
    }
    template <typename Owner, typename Slot, typename Val>
    void write(const root<Owner>& owner, Slot& slot, Val&& val) const noexcept {
        slot = std::forward<Val>(val);
        if (const Owner* p = owner.get()) ::dct8_write_barrier_unchecked(p);
    }
    template <typename Owner, typename Field, typename Val>
    void write(Owner* owner, Field Owner::*member, Val&& val) const noexcept {
        if (owner != nullptr) write(static_cast<const Owner*>(owner), owner->*member, std::forward<Val>(val));
    }
    template <typename Owner, typename Field, typename Val>
    void write(gc<Owner> owner, Field Owner::*member, Val&& val) const noexcept {
        if (Owner* p = owner.get()) write(owner, p->*member, std::forward<Val>(val));
    }
    template <typename Owner, typename Field, typename Val>
    void write(const root<Owner>& owner, Field Owner::*member, Val&& val) const noexcept {
        if (Owner* p = owner.get()) write(owner, p->*member, std::forward<Val>(val));
    }

    template <typename T>
    [[nodiscard]] root<T> pin(gc<T> p) {
        std::uintptr_t* slot = ::dct8_root_alloc(heap_, reinterpret_cast<std::uintptr_t>(p.get()));
        if (!slot) throw std::bad_alloc{};
        return root<T>(heap_, slot);
    }

    /**
     * Splice a self-contained `parcel<T>` into this heap in O(1) without copying objects.
     *
     * Parameters
     * ----------
     * p : parcel<T>&&
     *     Consumed parcel whose blocks are relabeled and spliced into the active heap.
     *
     * Returns
     * -------
     * gc<T>
     *     Managed root reference valid within this scope (null if `p` was empty).
     */
    template <typename T>
    [[nodiscard]] gc<T> adopt(parcel<T>&& p) noexcept {
        return gc<T>(static_cast<T*>(::dct8_parcel_adopt(heap_, &p.raw_)));
    }

    void collect() noexcept { ::dct8_heap_collect(heap_); }

private:
    friend class heap;
    friend struct detail::ParcelPackAccess;
    template <typename T> friend class allocator;
    template <typename T> requires std::is_trivially_destructible_v<T> friend class vec;

    struct ParcelScopeTag {};
    explicit scope(dct8_heap_t* h, std::uintptr_t stack_hi_hint) noexcept
        : heap_(h), token_(detail::cpp_scope_enter(h, stack_hi_hint, &tls_, &ext_bins_)) {}
    explicit scope(ParcelScopeTag, dct8_heap_t* h, std::uint64_t tok, dct8_thread_hot* tls, detail::ExtBin* eb) noexcept
        : heap_(h), token_(tok), tls_(tls), ext_bins_(eb) {}
    ~scope() { if (token_ != 0ULL) ::dct8_thread_detach(token_); }

    dct8_heap_t*     heap_;
    std::uint64_t    token_;
    dct8_thread_hot* tls_;
    detail::ExtBin*  ext_bins_;
};

// ============================================================================
// 4. `dct8::heap` — Isolated Local Tracing GC Heap (Signal-Free Default)
// ============================================================================
class heap {
public:
    explicit heap(heap_options opts = {}) {
        dct8_heap_config cfg{opts.max_bytes, opts.collect_bytes, opts.eden_bytes,
                             static_cast<std::uint8_t>(opts.mode == collection_mode::generational
                                                           ? DCT8_BARRIER_CARD_TABLE
                                                           : DCT8_BARRIER_NONE),
                             {}};
        raw_ = ::dct8_heap_create(&cfg);
        if (!raw_) throw std::bad_alloc{};
    }
    ~heap() { if (raw_) ::dct8_heap_destroy(raw_); }
    heap(const heap&)            = delete;
    heap& operator=(const heap&) = delete;

    /**
     * Move-construct a single-owner heap (`Send` transfer between threads).
     *
     * Parameters
     * ----------
     * other : heap&&
     *     Source unattached heap whose handle is transferred (`other` becomes empty).
     */
    heap(heap&& other) noexcept : raw_(std::exchange(other.raw_, nullptr)) {}
    heap& operator=(heap&& other) noexcept {
        if (this != &other) { if (raw_) ::dct8_heap_destroy(raw_); raw_ = std::exchange(other.raw_, nullptr); }
        return *this;
    }

    template <typename Fn>
    auto run(Fn&& fn) {
        scope s(raw_, 0U);
        auto  invoke = [&]() -> decltype(auto) {
            if constexpr (std::is_invocable_v<Fn, scope&>) return std::forward<Fn>(fn)(s);
            else return std::forward<Fn>(fn)();
        };
        using R = std::remove_cvref_t<decltype(invoke())>;
        if constexpr (std::is_void_v<R>) invoke();
        else if constexpr (detail::IS_INST_V<gc, R>) return s.pin(invoke());
        else {
            static_assert(is_heap_independent_v<R>,
                          "dct8::heap::run() return type must be void, gc<T>, root<T>, parcel<T>, or POD.");
            return invoke();
        }
    }

    void collect() noexcept { if (raw_) ::dct8_heap_collect(raw_); }

    [[nodiscard]] heap_stats stats() const noexcept {
        dct8_heap_stats st{};
        if (raw_) ::dct8_heap_stats_read(raw_, &st);
        return {st.collections, st.minor_collections, st.major_collections, st.traced_live_bytes,
                st.manual_live_bytes, st.last_pause_ns, st.max_pause_ns};
    }

    [[nodiscard]] dct8_heap_t*       raw_handle() noexcept { return raw_; }
    [[nodiscard]] const dct8_heap_t* raw_handle() const noexcept { return raw_; }

private:
    dct8_heap_t* raw_ = nullptr;
};

namespace detail {
struct ParcelPackAccess {
    template <typename Fn>
    [[nodiscard]] static auto pack_impl(Fn&& fn) {
        using Ret = std::remove_cvref_t<std::invoke_result_t<Fn, scope&>>;
        static_assert(IS_INST_V<gc, Ret>, "dct8::pack(fn) callback must return dct8::gc<T>.");
        dct8_thread_hot* tls = nullptr;
        ExtBin*          eb  = nullptr;
        std::uint64_t    tok = 0ULL;
        dct8_heap_t*     b   = cpp_parcel_scope_enter(&tls, &eb, &tok);
        if (!b) throw std::bad_alloc{};
        struct Rollback {
            dct8_heap_t* h;
            ~Rollback() {
                if (h) { dct8_parcel ab = ::dct8_parcel_seal(h, nullptr); ::dct8_parcel_drop(&ab); }
            }
        } rb{b};
        scope s(scope::ParcelScopeTag{}, b, tok, tls, eb);
        Ret   res = std::forward<Fn>(fn)(s);
        s.token_  = 0ULL;
        rb.h      = nullptr;
        return parcel<typename Ret::element_type>(cpp_parcel_scope_seal(b, tok, res.get()));
    }
};
} // namespace detail

/**
 * Build a self-contained, zero-copy cross-thread `parcel<T>` in an isolated builder scope.
 *
 * Parameters
 * ----------
 * fn : Fn&&
 *     Callable invoked with `dct8::scope&`, returning `dct8::gc<T>` pointing to the root.
 *
 * Returns
 * -------
 * parcel<T>
 *     Move-only 16-byte handle owning all blocks allocated during `fn`.
 */
template <typename Fn>
[[nodiscard]] auto pack(Fn&& fn) {
    return detail::ParcelPackAccess::pack_impl(std::forward<Fn>(fn));
}

// ============================================================================
// 5. `dct8::vec<T>` — 8 B Move-Only Trivially Destructible GC Vector
// ============================================================================
template <typename T>
requires std::is_trivially_destructible_v<T>
class vec {
    struct alignas(16) Header {
        std::size_t size;
        std::size_t cap;
    };
    static_assert(sizeof(Header) == 16, "vec<T> inline header must be 16 B");

    static constexpr std::size_t  DATA_OFFSET = alignof(T) > sizeof(Header) ? alignof(T) : sizeof(Header);
    static constexpr std::size_t  BUF_ALIGN   = alignof(T) > 16U ? alignof(T) : 16U;
    static constexpr std::uint8_t VEC_KIND =
        !detail::type_has_any_ptr<T>()
            ? 0U
            : ((sizeof(T) == sizeof(void*) && DATA_OFFSET == 16U && detail::is_direct_ptr_word<T>()) ? 1U : 2U);

    static void trace_composite_elements(const void* slot_base, dct8_mark_fn mark, void* mark_ctx) {
        const auto*       hdr  = static_cast<const Header*>(slot_base);
        const auto*       base = static_cast<const std::byte*>(slot_base) + DATA_OFFSET;
        const std::size_t n    = hdr->size;
        if constexpr (alignof(T) >= alignof(std::uintptr_t)) {
            if constexpr (sizeof(T) <= 512U) {
                const std::uint64_t mask = detail::get_type_ptr_mask<T>();
                for (std::size_t i = 0; i < n; ++i) {
                    const auto* words = reinterpret_cast<const std::uintptr_t*>(base + i * sizeof(T));
                    for (std::uint64_t pm = mask; pm != 0ULL; pm &= (pm - 1ULL)) {
                        const std::uintptr_t w = words[std::countr_zero(pm)];
                        if (w != 0) mark(mark_ctx, reinterpret_cast<const void*>(w));
                    }
                }
            } else {
                for (std::size_t i = 0, wpe = sizeof(T) / sizeof(std::uintptr_t); i < n; ++i) {
                    const auto* words = reinterpret_cast<const std::uintptr_t*>(base + i * sizeof(T));
                    for (std::size_t w = 0; w < wpe; ++w) if (words[w]) mark(mark_ctx, reinterpret_cast<const void*>(words[w]));
                }
            }
        } else {
            constexpr std::size_t STEP = alignof(T) >= 4U ? alignof(T) : 1U;
            for (std::size_t off = 0, tot = n * sizeof(T); off + sizeof(std::uintptr_t) <= tot; off += STEP) {
                std::uintptr_t word = 0;
                std::memcpy(&word, base + off, sizeof(word));
                if (word != 0) mark(mark_ctx, reinterpret_cast<const void*>(word));
            }
        }
    }

    static constexpr detail::TypeSpec VEC_SPEC{
        0U,
        (BUF_ALIGN > 32768U) ? 0xFFFFU : static_cast<std::uint16_t>(BUF_ALIGN),
        static_cast<std::uint8_t>(VEC_KIND == 0U ? DCT8_SCAN_POINTER_FREE
                                                 : (VEC_KIND == 1U ? DCT8_SCAN_CONTIGUOUS_RANGE : DCT8_SCAN_CALLBACK)),
        detail::EXT_BIN_NONE,
        (VEC_KIND == 1U) ? (16ULL | (0ULL << 16U) | (8ULL << 32U)) : 0ULL,
        nullptr,
        (VEC_KIND == 2U) ? &trace_composite_elements : nullptr,
    };

    static Header* alloc_header(scope& s, std::size_t cap) {
        if (cap == 0) return nullptr;
        if (cap > ((static_cast<std::size_t>(-1) - DATA_OFFSET) / sizeof(T))) throw std::bad_alloc{};
        void* raw = detail::cpp_alloc_slow(s.tls_, &VEC_SPEC, DATA_OFFSET + cap * sizeof(T));
        if (!raw) throw std::bad_alloc{};
        return ::new (raw) Header{0, cap};
    }

    template <bool Move, typename SrcPtr>
    static void transfer_elems(T* dst, SrcPtr src, std::size_t n) {
        if constexpr (std::is_trivially_copyable_v<T>) std::memcpy(dst, src, n * sizeof(T));
        else if constexpr (Move) for (std::size_t i = 0; i < n; ++i) ::new (dst + i) T(std::move(src[i]));
        else for (std::size_t i = 0; i < n; ++i) ::new (dst + i) T(src[i]);
    }

    T*       elem_ptr() noexcept { return reinterpret_cast<T*>(reinterpret_cast<std::byte*>(hdr_) + DATA_OFFSET); }
    const T* elem_ptr() const noexcept { return reinterpret_cast<const T*>(reinterpret_cast<const std::byte*>(hdr_) + DATA_OFFSET); }

public:
    constexpr vec() noexcept   = default;
    vec(const vec&)            = delete;
    vec& operator=(const vec&) = delete;
    vec(vec&& other) noexcept : hdr_(std::exchange(other.hdr_, nullptr)) {}
    vec& operator=(vec&& other) noexcept {
        if (this != &other) {
            hdr_ = std::exchange(other.hdr_, nullptr);
            if (hdr_ != nullptr) detail::cpp_write_barrier_slot(&hdr_);
        }
        return *this;
    }
    ~vec() = default;

    [[nodiscard]] static vec<T> with_capacity(scope& s, std::size_t cap) {
        vec<T> v;
        if (cap > 0) v.hdr_ = alloc_header(s, cap);
        return v;
    }

    [[nodiscard]] static vec<T> with_size(scope& s, std::size_t n) {
        vec<T> v = with_capacity(s, n);
        if (n > 0) { for (std::size_t i = 0; i < n; ++i) ::new (v.elem_ptr() + i) T{}; v.hdr_->size = n; }
        return v;
    }

    [[nodiscard]] static vec<T> filled(scope& s, std::size_t n, const T& value) {
        vec<T> v = with_capacity(s, n);
        if (n > 0) {
            for (std::size_t i = 0; i < n; ++i) ::new (v.elem_ptr() + i) T(value);
            v.hdr_->size = n;
            if constexpr (detail::type_has_any_ptr<T>()) ::dct8_write_barrier_unchecked(v.hdr_);
        }
        return v;
    }

    [[nodiscard]] vec<T> clone(scope& s) const requires std::is_copy_constructible_v<T> {
        vec<T> out;
        if (!hdr_ || hdr_->size == 0) return out;
        out.hdr_ = alloc_header(s, hdr_->size);
        transfer_elems<false>(out.elem_ptr(), elem_ptr(), hdr_->size);
        out.hdr_->size = hdr_->size;
        if constexpr (detail::type_has_any_ptr<T>()) ::dct8_write_barrier_unchecked(out.hdr_);
        return out;
    }

    void reserve(scope& s, std::size_t new_cap) {
        if (new_cap <= capacity()) return;
        Header*           nh = alloc_header(s, new_cap);
        const std::size_t n  = size();
        if (n > 0) {
            transfer_elems<true>(reinterpret_cast<T*>(reinterpret_cast<std::byte*>(nh) + DATA_OFFSET), elem_ptr(), n);
            nh->size = n;
        }
        hdr_ = nh;
        detail::cpp_write_barrier_slot(&hdr_);
        if constexpr (detail::type_has_any_ptr<T>()) ::dct8_write_barrier_unchecked(hdr_);
    }

    template <typename... Args>
    T& emplace_back(scope& s, Args&&... args) {
        const std::size_t n = size();
        if (n == capacity()) reserve(s, (n == 0) ? 4U : (n * 2U));
        T* dst = ::new (elem_ptr() + n) T(std::forward<Args>(args)...);
        hdr_->size = n + 1U;
        if constexpr (detail::type_has_any_ptr<T>()) ::dct8_write_barrier_unchecked(hdr_);
        return *dst;
    }

    void push_back(scope& s, const T& v) { (void)emplace_back(s, v); }
    void push_back(scope& s, T&& v) { (void)emplace_back(s, std::move(v)); }
    void pop_back() noexcept { if (hdr_ && hdr_->size > 0) --hdr_->size; }
    void clear() noexcept { if (hdr_) hdr_->size = 0; }

    [[nodiscard]] std::size_t        size() const noexcept { return hdr_ ? hdr_->size : 0U; }
    [[nodiscard]] std::size_t        capacity() const noexcept { return hdr_ ? hdr_->cap : 0U; }
    [[nodiscard]] bool               empty() const noexcept { return size() == 0U; }
    [[nodiscard]] T*                 data() noexcept { return hdr_ ? elem_ptr() : nullptr; }
    [[nodiscard]] const T*           data() const noexcept { return hdr_ ? elem_ptr() : nullptr; }
    [[nodiscard]] T&                 operator[](std::size_t i) noexcept { return elem_ptr()[i]; }
    [[nodiscard]] const T&           operator[](std::size_t i) const noexcept { return elem_ptr()[i]; }
    [[nodiscard]] T*                 begin() noexcept { return data(); }
    [[nodiscard]] T*                 end() noexcept { return data() ? data() + hdr_->size : nullptr; }
    [[nodiscard]] const T*           begin() const noexcept { return data(); }
    [[nodiscard]] const T*           end() const noexcept { return data() ? data() + hdr_->size : nullptr; }
    [[nodiscard]] std::span<T>       span() noexcept { return {data(), size()}; }
    [[nodiscard]] std::span<const T> span() const noexcept { return {data(), size()}; }

private:
    Header* hdr_ = nullptr;
};

static_assert(sizeof(vec<int>) == sizeof(void*) && std::is_trivially_destructible_v<vec<int>>
                  && !std::is_copy_constructible_v<vec<int>>,
              "vec<T> must be 8 B move-only trivially destructible");

// ============================================================================
// 6. `dct8::allocator<T>` — Explicitly Heap-Bound STL Allocator
// ============================================================================
template <typename T>
class allocator {
    static constexpr bool NOSCAN = !detail::type_has_any_ptr<T>() && std::is_trivially_destructible_v<T>;
    static constexpr detail::TypeSpec ALLOC_SPEC{
        0U,
        (alignof(T) > 32768U) ? 0xFFFFU : static_cast<std::uint16_t>(alignof(T) > 8U ? alignof(T) : 8U),
        static_cast<std::uint8_t>(NOSCAN ? DCT8_SCAN_POINTER_FREE : DCT8_SCAN_CONSERVATIVE),
        detail::EXT_BIN_NONE,
        0ULL,
        nullptr,
        nullptr,
    };

public:
    using value_type = T;
    explicit allocator(scope& s) noexcept : heap_(s.heap_) {}
    template <typename U> constexpr allocator(const allocator<U>& other) noexcept : heap_(other.heap_) {}

    [[nodiscard]] T* allocate(std::size_t n) {
        if (n == 0) return nullptr;
        if (n > (static_cast<std::size_t>(-1) / sizeof(T))) throw std::bad_alloc{};
        void* p = detail::cpp_allocator_alloc(heap_, &ALLOC_SPEC, n * sizeof(T));
        if (!p) throw std::bad_alloc{};
        return static_cast<T*>(p);
    }
    void deallocate(T*, std::size_t) noexcept {}
    template <typename U> [[nodiscard]] bool operator==(const allocator<U>& other) const noexcept { return heap_ == other.heap_; }

private:
    template <typename U> friend class allocator;
    dct8_heap_t* heap_;
};

} // namespace dct8
