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
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <new>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>

namespace dct8 {

class heap;
class scope;

template <typename T>
class gc;

template <typename T>
class edge;

template <typename T>
class root;

template <typename T>
class parcel;

template <typename T>
requires std::is_trivially_destructible_v<T>
class vec;

template <typename T>
class allocator;

namespace detail {
struct ParcelPackAccess;
} // namespace detail

enum class collection_mode : std::uint8_t {
    full,         // Default: DCT8_BARRIER_NONE (signal-free full mark-sweep)
    generational, // Signal-free card-table generational (pair with scope::write / dct8::vec)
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

// Compiled Layer-2 slow paths (defined in cpp/src/heap.cpp)
// 32 B cache-line-aligned bins: cursor (+0) is separated from limit (+16) and mask/tag (+24)
// so 8B STR to cursor never triggers an ARM64/x86 16B LDP store-to-load forwarding stall!
struct alignas(32) CppScanBin {
    std::uintptr_t cursor;
    std::uint64_t  pad_;
    std::uintptr_t limit;
    std::uint64_t  ptr_mask;
};

struct alignas(32) CppFinBin {
    std::uintptr_t cursor;
    std::uint64_t  pad_;
    std::uintptr_t limit;
    const void*    tag;
};

struct CppFastBinsView {
    CppScanBin    scan[33];
    dct8_bump_bin noscan[33];
    CppFinBin     fin;
};

// Guaranteed-unique per-type non-const identity tag (immune to LTO / --icf=all folding)
template <typename T>
inline char kFinTypeTag = 0;

void*         cpp_alloc_typed_slow(dct8_thread_hot* tls,
                                   std::size_t      stride,
                                   std::uint64_t    ptr_mask,
                                   bool             is_noscan) noexcept;
void*         cpp_alloc_fin_slow(dct8_thread_hot* tls,
                                 std::size_t      stride,
                                 std::size_t      align,
                                 std::uint8_t     scan_kind,
                                 std::uint64_t    ptr_mask,
                                 dct8_finalize_fn finalize_fn,
                                 const void*      fin_tag) noexcept;
void*         cpp_alloc_general(dct8_thread_hot* tls,
                                std::size_t      bytes,
                                std::size_t      align,
                                std::uint8_t     scan_kind,
                                std::uint64_t    ptr_mask,
                                dct8_finalize_fn finalize_fn,
                                dct8_trace_fn    trace_fn) noexcept;
void*         cpp_alloc_vec_buf(dct8_thread_hot* tls,
                                std::size_t      bytes,
                                std::size_t      align,
                                std::uint8_t     vec_kind,
                                dct8_trace_fn    trace_fn) noexcept;
void          cpp_rollback_failed_ctor(dct8_heap_t* heap, void* ptr) noexcept;
void*         cpp_allocator_alloc(dct8_heap_t* expected_heap,
                                  std::size_t  bytes,
                                  std::size_t  align,
                                  bool         is_noscan) noexcept;
std::uint64_t cpp_scope_enter(dct8_heap_t*      heap,
                              std::uintptr_t    stack_hi_hint,
                              dct8_thread_hot** tls_out,
                              CppFastBinsView** fast_bins_out) noexcept;
dct8_heap_t*  cpp_parcel_scope_enter(dct8_thread_hot** tls_out,
                                     CppFastBinsView** fast_bins_out,
                                     std::uint64_t*    token_out) noexcept;
dct8_parcel   cpp_parcel_scope_seal(dct8_heap_t*  builder,
                                    std::uint64_t token,
                                    void*         root) noexcept;
void          cpp_write_barrier_slot(const void* slot_addr) noexcept;

// Type traits for DCT8 handles
template <typename T>
struct is_gc_handle : std::false_type {};
template <typename T>
struct is_gc_handle<gc<T>> : std::true_type {};
template <typename T>
inline constexpr bool is_gc_v = is_gc_handle<std::remove_cvref_t<T>>::value;

template <typename T>
struct is_edge_handle : std::false_type {};
template <typename T>
struct is_edge_handle<edge<T>> : std::true_type {};
template <typename T>
inline constexpr bool is_edge_v = is_edge_handle<std::remove_cvref_t<T>>::value;

template <typename T>
struct is_root_handle : std::false_type {};
template <typename T>
struct is_root_handle<root<T>> : std::true_type {};
template <typename T>
inline constexpr bool is_root_v = is_root_handle<std::remove_cvref_t<T>>::value;

template <typename T>
struct is_parcel_handle : std::false_type {};
template <typename T>
struct is_parcel_handle<parcel<T>> : std::true_type {};
template <typename T>
inline constexpr bool is_parcel_v = is_parcel_handle<std::remove_cvref_t<T>>::value;

template <typename T>
struct is_vec_handle : std::false_type {};
template <typename T>
struct is_vec_handle<vec<T>> : std::true_type {};
template <typename T>
inline constexpr bool is_vec_v = is_vec_handle<std::remove_cvref_t<T>>::value;

// ----------------------------------------------------------------------------
// C++20 `[dcl.init.aggr]/16` Exact Arity-32 `consteval` Pointer Projection
// ----------------------------------------------------------------------------
// Non-constexpr conversion operators intentionally stay undefined (unevaluated
// `requires` context only; avoids `-Wundefined-inline` under `-Werror`).
struct UProbe {
    template <typename T>
    operator T() const noexcept;
};

template <typename Derived>
struct BaseProbe {
    template <typename B>
    requires (!std::is_same_v<std::remove_cvref_t<B>, Derived>
              && std::is_base_of_v<std::remove_cvref_t<B>, Derived>)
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
    if constexpr (N == 0) {
        return 0;
    } else if constexpr (can_nested_braced_probe<T>(std::make_index_sequence<N>{})
                         && !can_nested_braced_probe<T>(std::make_index_sequence<N + 1>{})) {
        return has_base_at_n<T>(std::make_index_sequence<N - 1>{}) ? 0 : N;
    } else {
        return detect_exact_arity<T, N - 1>();
    }
}

template <typename T>
consteval bool type_has_any_ptr();

template <typename... Fs>
consteval bool any_field_has_ptr() {
    return (type_has_any_ptr<Fs>() || ...);
}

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
consteval bool type_has_any_ptr() {
    using U = std::remove_all_extents_t<std::remove_cvref_t<T>>;
    if constexpr (is_gc_v<U> || is_edge_v<U> || is_vec_v<U>) {
        return true;
    } else if constexpr (std::is_pointer_v<U>) {
        return !std::is_function_v<std::remove_pointer_t<U>>;
    } else if constexpr (std::is_void_v<U> || std::is_scalar_v<U> || std::is_empty_v<U>) {
        return false;
    } else if constexpr (sizeof(U) < sizeof(void*)) {
        return false;
    } else if constexpr (std::is_aggregate_v<U> && !std::is_union_v<U>) {
        constexpr std::size_t N = detect_exact_arity<U>();
        if constexpr (N >= 1 && N <= 32) {
            return decltype([](U* p) {
                return visit_aggregate_n<N>(*p, [](auto&... fs) {
                    return std::bool_constant<any_field_has_ptr<decltype(fs)...>()>{};
                });
            }(nullptr))::value;
        } else {
            return true;
        }
    } else {
        return true;
    }
}

template <typename T>
std::uint64_t compute_type_ptr_mask() noexcept {
    if constexpr (!type_has_any_ptr<T>()) {
        return 0ULL;
    } else if constexpr (sizeof(T) > 512U) {
        return ~0ULL;
    } else if constexpr (std::is_pointer_v<T> || is_gc_v<T> || is_edge_v<T> || is_vec_v<T>) {
        return 1ULL;
    } else if constexpr (std::is_aggregate_v<T> && !std::is_union_v<T>) {
        constexpr std::size_t N = detect_exact_arity<T>();
        if constexpr (N >= 1 && N <= 32) {
            alignas(T) std::byte buf[sizeof(T)]{};
            T*                   dummy = reinterpret_cast<T*>(buf);
            const std::uintptr_t base  = reinterpret_cast<std::uintptr_t>(dummy);
            std::uint64_t        mask  = 0ULL;

            auto inspect = [&](const auto& f) noexcept {
                using F = std::remove_cvref_t<decltype(f)>;
                if constexpr (type_has_any_ptr<F>()) {
                    const std::size_t off = reinterpret_cast<std::uintptr_t>(&f) - base;
                    const std::size_t w0  = off >> 3;
                    const std::size_t wn  = (sizeof(F) + 7U) >> 3;
                    if constexpr (std::is_pointer_v<F> || is_gc_v<F> || is_edge_v<F> || is_vec_v<F>) {
                        if (w0 < 64U) mask |= (1ULL << w0);
                    } else if constexpr (!std::is_array_v<F> && sizeof(F) <= 512U) {
                        if (w0 < 64U) mask |= (compute_type_ptr_mask<F>() << w0);
                    } else {
                        for (std::size_t k = 0; k < wn && (w0 + k) < 64U; ++k) mask |= (1ULL << (w0 + k));
                    }
                }
            };

            visit_aggregate_n<N>(*dummy, [&](const auto&... fs) noexcept { (inspect(fs), ...); });
            return mask;
        } else {
            const std::size_t words = (sizeof(T) + 7U) >> 3;
            return (words >= 64U) ? ~0ULL : ((1ULL << words) - 1ULL);
        }
    } else {
        const std::size_t words = (sizeof(T) + 7U) >> 3;
        return (words >= 64U) ? ~0ULL : ((1ULL << words) - 1ULL);
    }
}

template <typename T>
consteval bool is_exact_word_aligned_aggregate();

template <typename F>
consteval bool field_supports_consteval_mask() {
    using U = std::remove_cvref_t<F>;
    if constexpr (std::is_empty_v<U> || alignof(U) != sizeof(void*)
                  || sizeof(U) < sizeof(void*) || (sizeof(U) % sizeof(void*)) != 0U) {
        return false;
    } else if constexpr (!type_has_any_ptr<U>() || std::is_pointer_v<U> || is_gc_v<U> || is_edge_v<U> || is_vec_v<U>
                         || std::is_array_v<U>) {
        return true;
    } else {
        return is_exact_word_aligned_aggregate<U>();
    }
}

template <typename T>
consteval bool is_exact_word_aligned_aggregate() {
    if constexpr (!std::is_aggregate_v<T> || std::is_union_v<T> || !std::is_standard_layout_v<T>
                  || alignof(T) != sizeof(void*) || sizeof(T) > 512U
                  || (sizeof(T) % sizeof(void*)) != 0U) {
        return false;
    } else {
        constexpr std::size_t N = detect_exact_arity<T>();
        if constexpr (N < 1 || N > 32) {
            return false;
        } else {
            return decltype([](T* p) {
                return visit_aggregate_n<N>(*p, [](auto&... fs) {
                    constexpr bool ALL_OK = (field_supports_consteval_mask<decltype(fs)>() && ...);
                    constexpr std::size_t SUM_SZ =
                        (sizeof(std::remove_cvref_t<decltype(fs)>) + ...);
                    return std::bool_constant<ALL_OK && (SUM_SZ == sizeof(T))>{};
                });
            }(nullptr))::value;
        }
    }
}

template <typename T>
inline constexpr bool HAS_CONSTEVAL_PTR_MASK =
    !type_has_any_ptr<T>() || (sizeof(T) > 512U) || std::is_pointer_v<T> || is_gc_v<T> || is_edge_v<T> || is_vec_v<T>
    || is_exact_word_aligned_aggregate<T>();

template <typename T>
consteval std::uint64_t consteval_type_ptr_mask() noexcept;

template <typename... Fs>
consteval std::uint64_t consteval_fields_mask() noexcept {
    std::uint64_t mask = 0ULL;
    std::size_t   w0   = 0U;
    auto          step = [&]<typename F>() {
        using U = std::remove_cvref_t<F>;
        constexpr std::size_t WORD_COUNT = sizeof(U) / sizeof(void*);
        if constexpr (type_has_any_ptr<U>()) {
            if constexpr (std::is_pointer_v<U> || is_gc_v<U> || is_edge_v<U> || is_vec_v<U>) {
                if (w0 < 64U) mask |= (1ULL << w0);
            } else if constexpr (!std::is_array_v<U> && is_exact_word_aligned_aggregate<U>()) {
                if (w0 < 64U) mask |= (consteval_type_ptr_mask<U>() << w0);
            } else {
                for (std::size_t k = 0; k < WORD_COUNT && (w0 + k) < 64U; ++k) {
                    mask |= (1ULL << (w0 + k));
                }
            }
        }
        w0 += WORD_COUNT;
    };
    (step.template operator()<Fs>(), ...);
    return mask;
}

template <typename T>
consteval std::uint64_t consteval_type_ptr_mask() noexcept {
    if constexpr (!type_has_any_ptr<T>()) {
        return 0ULL;
    } else if constexpr (sizeof(T) > 512U) {
        return ~0ULL;
    } else if constexpr (std::is_pointer_v<T> || is_gc_v<T> || is_edge_v<T> || is_vec_v<T>) {
        return 1ULL;
    } else if constexpr (is_exact_word_aligned_aggregate<T>()) {
        constexpr std::size_t N = detect_exact_arity<T>();
        return decltype([](T* p) {
            return visit_aggregate_n<N>(*p, [](auto&... fs) {
                return std::integral_constant<std::uint64_t, consteval_fields_mask<decltype(fs)...>()>{};
            });
        }(nullptr))::value;
    } else {
        return 0ULL;
    }
}

template <typename T>
inline const std::uint64_t kTypePtrMask =
    HAS_CONSTEVAL_PTR_MASK<T> ? consteval_type_ptr_mask<T>()
                              : (type_has_any_ptr<T>() ? compute_type_ptr_mask<T>() : 0ULL);

template <typename T>
[[gnu::always_inline]] inline std::uint64_t get_type_ptr_mask() noexcept {
    if constexpr (HAS_CONSTEVAL_PTR_MASK<T>) {
        return consteval_type_ptr_mask<T>();
    } else {
        return kTypePtrMask<T>;
    }
}

} // namespace detail

// ----------------------------------------------------------------------------
// Compile-time safety trait for `heap::run(fn)` return types
// ----------------------------------------------------------------------------
template <typename T>
struct is_heap_independent
    : std::bool_constant<
          std::is_void_v<T> || detail::is_root_v<T> || detail::is_parcel_v<T>
          || (!std::is_pointer_v<T> && !detail::is_gc_v<T> && !detail::is_edge_v<T> && !detail::is_vec_v<T>
              && (std::is_arithmetic_v<T> || std::is_enum_v<T> || std::is_empty_v<T>
                  || (std::is_aggregate_v<T> && std::is_trivially_copyable_v<T>
                      && !detail::type_has_any_ptr<T>())))> {};

template <typename A, typename B>
struct is_heap_independent<std::pair<A, B>>
    : std::bool_constant<is_heap_independent<std::remove_cvref_t<A>>::value
                         && is_heap_independent<std::remove_cvref_t<B>>::value> {};

template <typename... Ts>
struct is_heap_independent<std::tuple<Ts...>>
    : std::bool_constant<(is_heap_independent<std::remove_cvref_t<Ts>>::value && ...)> {};

template <typename T>
struct is_heap_independent<std::optional<T>>
    : std::bool_constant<is_heap_independent<std::remove_cvref_t<T>>::value> {};

template <typename T, std::size_t N>
struct is_heap_independent<std::array<T, N>>
    : std::bool_constant<is_heap_independent<std::remove_cvref_t<T>>::value> {};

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

    template <typename U>
    requires std::is_convertible_v<U*, T*>
    constexpr gc(gc<U> other) noexcept : ptr_(other.get()) {}

    template <typename U>
    requires std::is_convertible_v<U*, T*>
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

static_assert(sizeof(gc<int>) == sizeof(void*), "gc<T> must be 8 bytes");
static_assert(std::is_trivially_destructible_v<gc<int>>, "gc<T> must be trivially destructible");
static_assert(std::is_trivially_copyable_v<gc<int>>, "gc<T> must be trivially copyable");

// ============================================================================
// 1b. `dct8::edge<T>` — 8 B Trivially Destructible Member Reference with Auto Card Barrier
// ============================================================================
/**
 * Managed object member reference with automatic 512 B card-table write barrier.
 *
 * Notes
 * -----
 * Stores an 8-byte raw pointer with zero destructor overhead (`is_trivially_destructible_v`).
 * Both `operator=(gc<T>)` and explicit copy-assignment `operator=(const edge&)` emit
 * `detail::cpp_write_barrier_slot(this)` whenever the stored pointer is non-null, safely
 * no-oping on stack or `malloc` slots and resolving `> 4 MiB` `kLargeSpan` continuation
 * chunks via `ChunkRadix` onto `head_chunk->cards[320]`. Assigning `nullptr` skips the barrier.
 */
template <typename T>
class edge {
public:
    using element_type = T;

    constexpr edge() noexcept = default;
    constexpr explicit edge(std::nullptr_t) noexcept : ptr_(nullptr) {}
    constexpr explicit edge(gc<T> p) noexcept : ptr_(p.get()) {}
    constexpr explicit edge(T* raw) noexcept : ptr_(raw) {}

    template <typename U>
    requires std::is_convertible_v<U*, T*>
    constexpr explicit edge(gc<U> other) noexcept : ptr_(other.get()) {}

    edge(const edge&) noexcept = default;
    ~edge() noexcept           = default;

    edge& operator=(std::nullptr_t) noexcept {
        ptr_ = nullptr;
        return *this;
    }

    edge& operator=(gc<T> p) noexcept {
        ptr_ = p.get();
        if (ptr_ != nullptr) detail::cpp_write_barrier_slot(this);
        return *this;
    }

    template <typename U>
    requires std::is_convertible_v<U*, T*>
    edge& operator=(gc<U> p) noexcept {
        ptr_ = p.get();
        if (ptr_ != nullptr) detail::cpp_write_barrier_slot(this);
        return *this;
    }

    edge& operator=(const edge& other) noexcept {
        ptr_ = other.ptr_;
        if (ptr_ != nullptr) detail::cpp_write_barrier_slot(this);
        return *this;
    }

    template <typename U>
    requires std::is_convertible_v<U*, T*>
    edge& operator=(const edge<U>& other) noexcept {
        ptr_ = other.get();
        if (ptr_ != nullptr) detail::cpp_write_barrier_slot(this);
        return *this;
    }

    [[nodiscard]] constexpr gc<T> as_gc() const noexcept { return gc<T>(ptr_); }
    [[nodiscard]] constexpr T*    get() const noexcept { return ptr_; }
    [[nodiscard]] constexpr T*    operator->() const noexcept { return ptr_; }
    [[nodiscard]] constexpr T&    operator*() const noexcept { return *ptr_; }
    [[nodiscard]] constexpr explicit operator bool() const noexcept { return ptr_ != nullptr; }

    friend constexpr bool operator==(edge a, edge b) noexcept { return a.ptr_ == b.ptr_; }
    friend constexpr bool operator==(edge a, gc<T> b) noexcept { return a.ptr_ == b.get(); }
    friend constexpr bool operator==(edge a, std::nullptr_t) noexcept { return a.ptr_ == nullptr; }

private:
    T* ptr_ = nullptr;
};

template <typename T>
template <typename U>
requires std::is_convertible_v<U*, T*>
constexpr gc<T>::gc(edge<U> other) noexcept : ptr_(other.get()) {}

static_assert(sizeof(edge<int>) == sizeof(void*), "edge<T> must be 8 bytes");
static_assert(std::is_trivially_destructible_v<edge<int>>, "edge<T> must be trivially destructible");

// ============================================================================
// 1c. `dct8::parcel<T>` — 16 B Move-Only Zero-Copy Cross-Thread Graph Transfer
// ============================================================================
/**
 * Self-contained, move-only (`Send`) handle owning an intrusive list of detached blocks.
 *
 * Notes
 * -----
 * Built via `dct8::pack(fn)` on a producer thread and either inspected/dropped directly
 * on a consumer thread (running any RAII `~T()` finalizers before returning blocks to the
 * global chunk pool) or spliced into a destination `dct8::heap` in O(1) via `scope::adopt`.
 */
template <typename T>
class parcel {
public:
    using element_type = T;

    constexpr parcel() noexcept = default;
    parcel(const parcel&)            = delete;
    parcel& operator=(const parcel&) = delete;

    parcel(parcel&& other) noexcept
        : raw_(std::exchange(other.raw_, dct8_parcel{nullptr, nullptr})) {}

    parcel& operator=(parcel&& other) noexcept {
        if (this != &other) {
            reset();
            raw_ = std::exchange(other.raw_, dct8_parcel{nullptr, nullptr});
        }
        return *this;
    }

    ~parcel() { reset(); }

    void reset() noexcept {
        if (raw_.blocks != nullptr || raw_.root != nullptr) {
            ::dct8_parcel_drop(&raw_);
        }
    }

    [[nodiscard]] T*       get() noexcept { return static_cast<T*>(raw_.root); }
    [[nodiscard]] const T* get() const noexcept { return static_cast<const T*>(raw_.root); }
    [[nodiscard]] T*       operator->() noexcept { return get(); }
    [[nodiscard]] const T* operator->() const noexcept { return get(); }
    [[nodiscard]] T&       operator*() noexcept { return *get(); }
    [[nodiscard]] const T& operator*() const noexcept { return *get(); }
    [[nodiscard]] explicit operator bool() const noexcept { return raw_.root != nullptr; }

    [[nodiscard]] dct8_parcel release_raw() noexcept {
        return std::exchange(raw_, dct8_parcel{nullptr, nullptr});
    }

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

    root() noexcept = default;

    root(const root&)            = delete;
    root& operator=(const root&) = delete;

    root(root&& other) noexcept
        : heap_(std::exchange(other.heap_, nullptr)), slot_(std::exchange(other.slot_, nullptr)) {}

    root& operator=(root&& other) noexcept {
        if (this != &other) {
            release();
            heap_ = std::exchange(other.heap_, nullptr);
            slot_ = std::exchange(other.slot_, nullptr);
        }
        return *this;
    }

    ~root() { release(); }

    root& operator=(gc<T> p) noexcept {
        reset(p);
        return *this;
    }

    void reset(gc<T> p = {}) noexcept {
        if (heap_ && slot_) {
            ::dct8_root_set(heap_, slot_, reinterpret_cast<std::uintptr_t>(p.get()));
        }
    }

    [[nodiscard]] root<T> clone() const {
        if (!heap_ || !slot_) return {};
        return root<T>(heap_, ::dct8_root_alloc(heap_, *slot_));
    }

    [[nodiscard]] gc<T> as_gc() const noexcept { return gc<T>(get()); }
    [[nodiscard]] T*    get() const noexcept { return slot_ ? reinterpret_cast<T*>(*slot_) : nullptr; }
    [[nodiscard]] T*    operator->() const noexcept { return get(); }
    [[nodiscard]] T&    operator*() const noexcept { return *get(); }
    [[nodiscard]] explicit operator bool() const noexcept { return get() != nullptr; }

private:
    friend class scope;
    friend class heap;

    root(dct8_heap_t* h, std::uintptr_t* s) noexcept : heap_(h), slot_(s) {}

    void release() noexcept {
        if (heap_ && slot_) {
            ::dct8_root_free(heap_, slot_);
            heap_ = nullptr;
            slot_ = nullptr;
        }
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

    template <typename T, typename... Args>
    [[nodiscard]] gc<T> make(Args&&... args) {
        constexpr std::size_t kEffAlign = alignof(T) > 8U ? alignof(T) : 8U;
        constexpr std::size_t kRawSize  = sizeof(T) > 16U ? sizeof(T) : 16U;
        constexpr std::size_t kStride   = (kRawSize + kEffAlign - 1U) & ~(kEffAlign - 1U);
        constexpr bool        kIsNoscan = !detail::type_has_any_ptr<T>() && std::is_trivially_destructible_v<T>;

        void* mem = nullptr;
        if constexpr (kStride <= 256U && std::is_trivially_destructible_v<T>) {
            constexpr std::size_t kW = kStride >> 3;
            if constexpr (kIsNoscan) {
                dct8_bump_bin&       bin  = fast_bins_->noscan[kW];
                const std::uintptr_t p    = bin.cursor;
                const std::uintptr_t next = p + kStride;
#if defined(__GNUC__) || defined(__clang__)
                if (__builtin_expect(next <= bin.limit, 1)) {
#else
                if (next <= bin.limit) {
#endif
                    bin.cursor = next;
                    mem        = reinterpret_cast<void*>(p);
                } else {
                    mem = detail::cpp_alloc_typed_slow(tls_, kStride, 0ULL, true);
                }
            } else {
                const std::uint64_t  mask = detail::get_type_ptr_mask<T>();
                detail::CppScanBin&  bin  = fast_bins_->scan[kW];
                const std::uintptr_t p    = bin.cursor;
                const std::uintptr_t next = p + kStride;
#if defined(__GNUC__) || defined(__clang__)
                if (__builtin_expect(next <= bin.limit && bin.ptr_mask == mask, 1)) {
#else
                if (next <= bin.limit && bin.ptr_mask == mask) {
#endif
                    bin.cursor = next;
                    mem        = reinterpret_cast<void*>(p);
                } else {
                    mem = detail::cpp_alloc_typed_slow(tls_, kStride, mask, false);
                }
            }
        } else if constexpr (kStride <= 256U && !std::is_trivially_destructible_v<T>) {
            constexpr dct8_finalize_fn kFin = +[](void* q) { static_cast<T*>(q)->~T(); };
            const void* const          tag  = &detail::kFinTypeTag<T>;
            detail::CppFinBin&         bin  = fast_bins_->fin;
            const std::uintptr_t       p    = bin.cursor;
            const std::uintptr_t       next = p + kStride;
#if defined(__GNUC__) || defined(__clang__)
            if (__builtin_expect(next <= bin.limit && bin.tag == tag, 1)) {
#else
            if (next <= bin.limit && bin.tag == tag) {
#endif
                bin.cursor = next;
                mem        = reinterpret_cast<void*>(p);
            } else {
                constexpr std::uint8_t kScanKind =
                    detail::type_has_any_ptr<T>() ? DCT8_SCAN_BITMAP64 : DCT8_SCAN_POINTER_FREE;
                const std::uint64_t mask = (kScanKind == DCT8_SCAN_BITMAP64) ? detail::get_type_ptr_mask<T>() : 0ULL;
                mem = detail::cpp_alloc_fin_slow(tls_, kStride, alignof(T), kScanKind, mask, kFin, tag);
            }
        } else {
            constexpr std::uint8_t kScanKind =
                kIsNoscan ? DCT8_SCAN_POINTER_FREE
                          : (kStride <= 512U ? DCT8_SCAN_BITMAP64 : DCT8_SCAN_CONSERVATIVE);
            const std::uint64_t mask = (kScanKind == DCT8_SCAN_BITMAP64) ? detail::get_type_ptr_mask<T>() : 0ULL;
            dct8_finalize_fn    fin  = nullptr;
            if constexpr (!std::is_trivially_destructible_v<T>) {
                fin = +[](void* q) { static_cast<T*>(q)->~T(); };
            }
            mem = detail::cpp_alloc_general(tls_, sizeof(T), alignof(T), kScanKind, mask, fin, nullptr);
        }

        if (!mem) throw std::bad_alloc{};

        T* obj = nullptr;
        try {
            if constexpr (std::is_constructible_v<T, Args...>) {
                obj = ::new (mem) T(std::forward<Args>(args)...);
            } else {
                obj = ::new (mem) T{std::forward<Args>(args)...};
            }
        } catch (...) {
            detail::cpp_rollback_failed_ctor(heap_, mem);
            throw;
        }
        return gc<T>(obj);
    }

    /**
     * Store a value into a managed object's slot and mark its generational card.
     *
     * Parameters
     * ----------
     * owner : const Owner* | gc<Owner> | const root<Owner>&
     *     Head address of the owning object whose field is being mutated.
     * slot : Slot&
     *     Reference to the target slot inside `*owner` (e.g. an array element).
     * val : Val&&
     *     Value assigned into `slot`.
     *
     * Notes
     * -----
     * Required when writing young pointers into mature objects under
     * `collection_mode::generational` (`DCT8_BARRIER_CARD_TABLE`). `gc<Owner>`
     * and `root<Owner>` overloads emit the 3-instruction unchecked card mark;
     * raw `const Owner*` overloads check managed-pool membership first so
     * non-managed owners safely no-op.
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

    /**
     * Store a value into a member field of a managed object and mark its generational card.
     *
     * Parameters
     * ----------
     * owner : Owner* | gc<Owner> | const root<Owner>&
     *     Head pointer or handle to the owning object (no-op if null).
     * member : Field Owner::*
     *     Pointer-to-data-member identifying the mutated field of `*owner`.
     * val : Val&&
     *     Value assigned into `owner->*member`.
     *
     * Notes
     * -----
     * Required when writing young pointers into mature objects under
     * `collection_mode::generational` (`DCT8_BARRIER_CARD_TABLE`). `gc<Owner>`
     * and `root<Owner>` overloads emit the 3-instruction unchecked card mark;
     * raw `Owner*` overloads check managed-pool membership first.
     */
    template <typename Owner, typename Field, typename Val>
    void write(Owner* owner, Field Owner::*member, Val&& val) const noexcept {
        if (owner != nullptr) {
            owner->*member = std::forward<Val>(val);
            ::dct8_write_barrier(tls_, owner);
        }
    }

    template <typename Owner, typename Field, typename Val>
    void write(gc<Owner> owner, Field Owner::*member, Val&& val) const noexcept {
        if (Owner* p = owner.get()) {
            p->*member = std::forward<Val>(val);
            ::dct8_write_barrier_unchecked(p);
        }
    }

    template <typename Owner, typename Field, typename Val>
    void write(const root<Owner>& owner, Field Owner::*member, Val&& val) const noexcept {
        if (Owner* p = owner.get()) {
            p->*member = std::forward<Val>(val);
            ::dct8_write_barrier_unchecked(p);
        }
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
        void* raw = ::dct8_parcel_adopt(heap_, &p.raw_);
        return gc<T>(static_cast<T*>(raw));
    }

    void collect() noexcept { ::dct8_heap_collect(heap_); }

private:
    friend class heap;
    friend struct detail::ParcelPackAccess;
    template <typename T>
    friend class allocator;
    template <typename T>
    requires std::is_trivially_destructible_v<T>
    friend class vec;

    struct ParcelScopeTag {};

    explicit scope(dct8_heap_t* h, std::uintptr_t stack_hi_hint) noexcept
        : heap_(h),
          token_(detail::cpp_scope_enter(h, stack_hi_hint, &tls_, &fast_bins_)) {}

    explicit scope(ParcelScopeTag,
                   dct8_heap_t*             h,
                   std::uint64_t            tok,
                   dct8_thread_hot*         tls,
                   detail::CppFastBinsView* fast_bins) noexcept
        : heap_(h), token_(tok), tls_(tls), fast_bins_(fast_bins) {}

    ~scope() {
        if (token_ != 0ULL) ::dct8_thread_detach(token_);
    }

    dct8_heap_t*             heap_;
    std::uint64_t            token_;
    dct8_thread_hot*         tls_;
    detail::CppFastBinsView* fast_bins_;
};

// ============================================================================
// 4. `dct8::heap` — Isolated Local Tracing GC Heap (Signal-Free Default)
// ============================================================================
class heap {
public:
    explicit heap(heap_options opts = {}) {
        dct8_heap_config cfg{};
        cfg.max_bytes     = opts.max_bytes;
        cfg.collect_bytes = opts.collect_bytes;
        cfg.eden_bytes    = opts.eden_bytes;
        cfg.barrier_mode  = (opts.mode == collection_mode::generational)
                                ? static_cast<std::uint8_t>(DCT8_BARRIER_CARD_TABLE)
                                : static_cast<std::uint8_t>(DCT8_BARRIER_NONE);
        raw_ = ::dct8_heap_create(&cfg);
        if (!raw_) throw std::bad_alloc{};
    }

    ~heap() {
        if (raw_) ::dct8_heap_destroy(raw_);
    }

    heap(const heap&)            = delete;
    heap& operator=(const heap&) = delete;

    /**
     * Move-construct a single-owner heap (`Send` transfer between threads).
     *
     * Parameters
     * ----------
     * other : heap&&
     *     Source unattached heap whose handle is transferred (`other` becomes empty).
     *
     * Notes
     * -----
     * Existing `root<T>` handles remain valid because the underlying `dct8_heap_t*`
     * address is unchanged.
     */
    heap(heap&& other) noexcept : raw_(std::exchange(other.raw_, nullptr)) {}

    heap& operator=(heap&& other) noexcept {
        if (this != &other) {
            if (raw_) ::dct8_heap_destroy(raw_);
            raw_ = std::exchange(other.raw_, nullptr);
        }
        return *this;
    }

    // Compile-time safe: R must be void, gc<T> (auto-pinned to root<T>), root<T>, or heap-independent POD!
    template <typename Fn>
    auto run(Fn&& fn) {
        scope s(raw_, 0U);
        if constexpr (std::is_invocable_v<Fn, scope&>) {
            using R = std::remove_cvref_t<std::invoke_result_t<Fn, scope&>>;
            if constexpr (std::is_void_v<R>) {
                std::forward<Fn>(fn)(s);
            } else if constexpr (detail::is_gc_v<R>) {
                auto p = std::forward<Fn>(fn)(s);
                return s.pin(p);
            } else {
                static_assert(is_heap_independent_v<R>,
                              "dct8::heap::run() return type must be void, gc<T> (auto-pinned to root<T>), "
                              "root<T>, or a heap-independent value type (no unpinned gc<T>/vec<T>/raw pointers).");
                return std::forward<Fn>(fn)(s);
            }
        } else {
            using R = std::remove_cvref_t<std::invoke_result_t<Fn>>;
            if constexpr (std::is_void_v<R>) {
                std::forward<Fn>(fn)();
            } else if constexpr (detail::is_gc_v<R>) {
                auto p = std::forward<Fn>(fn)();
                return s.pin(p);
            } else {
                static_assert(is_heap_independent_v<R>,
                              "dct8::heap::run() return type must be void, gc<T> (auto-pinned to root<T>), "
                              "root<T>, or a heap-independent value type (no unpinned gc<T>/vec<T>/raw pointers).");
                return std::forward<Fn>(fn)();
            }
        }
    }

    void collect() noexcept {
        if (raw_) ::dct8_heap_collect(raw_);
    }

    [[nodiscard]] heap_stats stats() const noexcept {
        dct8_heap_stats raw_st{};
        if (raw_) ::dct8_heap_stats_read(raw_, &raw_st);
        return {
            raw_st.collections,
            raw_st.minor_collections,
            raw_st.major_collections,
            raw_st.traced_live_bytes,
            raw_st.manual_live_bytes,
            raw_st.last_pause_ns,
            raw_st.max_pause_ns,
        };
    }

    [[nodiscard]] dct8_heap_t* raw_handle() noexcept { return raw_; }
    [[nodiscard]] const dct8_heap_t* raw_handle() const noexcept { return raw_; }

private:
    dct8_heap_t* raw_ = nullptr;
};

namespace detail {

struct ParcelPackAccess {
    template <typename Fn>
    [[nodiscard]] static auto pack_impl(Fn&& fn) {
        using Ret = std::remove_cvref_t<std::invoke_result_t<Fn, scope&>>;
        static_assert(is_gc_v<Ret>, "dct8::pack(fn) callback must return dct8::gc<T>.");
        using T = typename Ret::element_type;

        dct8_thread_hot* tls = nullptr;
        CppFastBinsView* fb  = nullptr;
        std::uint64_t    tok = 0ULL;
        dct8_heap_t*     builder = cpp_parcel_scope_enter(&tls, &fb, &tok);
        if (!builder) throw std::bad_alloc{};

        struct ParcelRollback {
            dct8_heap_t* h;
            ~ParcelRollback() {
                if (h != nullptr) {
                    dct8_parcel aborted = ::dct8_parcel_seal(h, nullptr);
                    ::dct8_parcel_drop(&aborted);
                }
            }
        } rollback{builder};

        scope s(scope::ParcelScopeTag{}, builder, tok, tls, fb);
        Ret   res     = std::forward<Fn>(fn)(s);
        s.token_      = 0ULL; // Normal path detaches & seals in one fused call below.
        rollback.h    = nullptr;
        return parcel<T>(cpp_parcel_scope_seal(builder, tok, res.get()));
    }
};

} // namespace detail

/**
 * Build a self-contained, zero-copy cross-thread `parcel<T>` in an isolated builder scope.
 *
 * Parameters
 * ----------
 * fn : Fn&&
 *     Callable invoked with `dct8::scope&`, returning `dct8::gc<T>` pointing to the root
 *     object allocated inside the parcel builder scope.
 *
 * Returns
 * -------
 * parcel<T>
 *     Move-only 16-byte handle owning all blocks allocated during `fn`.
 *
 * Throws
 * ------
 * std::bad_alloc or any exception propagated from `fn` (partial allocations are finalized
 * and released deterministically on unwind).
 */
template <typename Fn>
[[nodiscard]] auto pack(Fn&& fn) {
    return detail::ParcelPackAccess::pack_impl(std::forward<Fn>(fn));
}

// ============================================================================
// 5. `dct8::vec<T>` — 8 B Move-Only Trivially Destructible GC Vector
//    Inline 16 B `{size_t size, size_t cap}` header (zero 4 GiB cap, 16 B SIMD aligned!)
// ============================================================================
template <typename T>
requires std::is_trivially_destructible_v<T>
class vec {
    struct alignas(16) Header {
        std::size_t size;
        std::size_t cap;
    };
    static_assert(sizeof(Header) == 16, "vec<T> inline header must be 16 B");

    static constexpr std::size_t kDataOffset = alignof(T) > sizeof(Header) ? alignof(T) : sizeof(Header);
    static constexpr std::size_t kBufAlign   = alignof(T) > 16U ? alignof(T) : 16U;

    static constexpr std::uint8_t kVecKind =
        !detail::type_has_any_ptr<T>()
            ? 0U
            : ((sizeof(T) == sizeof(void*) && kDataOffset == 16U
                && (std::is_pointer_v<T> || detail::is_gc_v<T> || detail::is_edge_v<T> || detail::is_vec_v<T>))
                   ? 1U
                   : 2U);

    static void trace_composite_elements(const void* slot_base, dct8_mark_fn mark, void* mark_ctx) {
        const auto*       hdr        = static_cast<const Header*>(slot_base);
        const auto*       base_bytes = static_cast<const std::byte*>(slot_base) + kDataOffset;
        const std::size_t n          = hdr->size;
        if constexpr (alignof(T) >= alignof(std::uintptr_t)) {
            if constexpr (sizeof(T) <= 512U) {
                const std::uint64_t mask = detail::get_type_ptr_mask<T>();
                for (std::size_t i = 0; i < n; ++i) {
                    const auto*   words = reinterpret_cast<const std::uintptr_t*>(base_bytes + i * sizeof(T));
                    std::uint64_t pm    = mask;
                    while (pm != 0ULL) {
                        const unsigned f = static_cast<unsigned>(__builtin_ctzll(pm));
                        pm &= (pm - 1ULL);
                        if (words[f] != 0) mark(mark_ctx, reinterpret_cast<const void*>(words[f]));
                    }
                }
            } else {
                const std::size_t words_per_elem = sizeof(T) / sizeof(std::uintptr_t);
                for (std::size_t i = 0; i < n; ++i) {
                    const auto* words = reinterpret_cast<const std::uintptr_t*>(base_bytes + i * sizeof(T));
                    for (std::size_t w = 0; w < words_per_elem; ++w) {
                        if (words[w] != 0) mark(mark_ctx, reinterpret_cast<const void*>(words[w]));
                    }
                }
            }
        } else {
            // Sub-word-aligned type (e.g. non-aggregate alignof(T)==4, sizeof(T)==12):
            // scan strictly within [0, n * sizeof(T)) via std::memcpy to avoid misaligned UB / over-read.
            const std::size_t total_bytes = n * sizeof(T);
            constexpr std::size_t kStep   = alignof(T) >= 4U ? alignof(T) : 1U;
            for (std::size_t off = 0; off + sizeof(std::uintptr_t) <= total_bytes; off += kStep) {
                std::uintptr_t word = 0;
                std::memcpy(&word, base_bytes + off, sizeof(word));
                if (word != 0) mark(mark_ctx, reinterpret_cast<const void*>(word));
            }
        }
    }

    static Header* alloc_header(scope& s, std::size_t cap) {
        if (cap == 0) return nullptr;
        if (cap > ((static_cast<std::size_t>(-1) - kDataOffset) / sizeof(T))) throw std::bad_alloc{};
        const std::size_t total = kDataOffset + cap * sizeof(T);
        dct8_trace_fn     tfn   = (kVecKind == 2U) ? &trace_composite_elements : nullptr;
        void*             raw   = detail::cpp_alloc_vec_buf(s.tls_, total, kBufAlign, kVecKind, tfn);
        if (!raw) throw std::bad_alloc{};
        auto* h = ::new (raw) Header{0, cap};
        return h;
    }

    T* elem_ptr() noexcept {
        return reinterpret_cast<T*>(reinterpret_cast<std::byte*>(hdr_) + kDataOffset);
    }
    const T* elem_ptr() const noexcept {
        return reinterpret_cast<const T*>(reinterpret_cast<const std::byte*>(hdr_) + kDataOffset);
    }

public:
    constexpr vec() noexcept = default;
    vec(const vec&)            = delete;
    vec& operator=(const vec&) = delete;

    vec(vec&& other) noexcept : hdr_(std::exchange(other.hdr_, nullptr)) {}
    vec& operator=(vec&& other) noexcept {
        if (this != &other) {
            hdr_ = std::exchange(other.hdr_, nullptr);
            if (hdr_ != nullptr) {
                detail::cpp_write_barrier_slot(&hdr_);
            }
        }
        return *this;
    }

    ~vec() = default; // Trivially destructible: O(0) drop!

    [[nodiscard]] static vec<T> with_capacity(scope& s, std::size_t cap) {
        vec<T> v;
        if (cap > 0) v.hdr_ = alloc_header(s, cap);
        return v;
    }

    [[nodiscard]] static vec<T> with_size(scope& s, std::size_t n) {
        vec<T> v;
        if (n > 0) {
            v.hdr_ = alloc_header(s, n);
            T* dst = v.elem_ptr();
            for (std::size_t i = 0; i < n; ++i) ::new (dst + i) T{};
            v.hdr_->size = n;
        }
        return v;
    }

    [[nodiscard]] static vec<T> filled(scope& s, std::size_t n, const T& value) {
        vec<T> v;
        if (n > 0) {
            v.hdr_ = alloc_header(s, n);
            T* dst = v.elem_ptr();
            for (std::size_t i = 0; i < n; ++i) ::new (dst + i) T(value);
            v.hdr_->size = n;
            if constexpr (detail::type_has_any_ptr<T>()) {
                ::dct8_write_barrier_unchecked(v.hdr_);
            }
        }
        return v;
    }

    [[nodiscard]] vec<T> clone(scope& s) const requires std::is_copy_constructible_v<T> {
        vec<T> out;
        if (!hdr_ || hdr_->size == 0) return out;
        const std::size_t n = hdr_->size;
        out.hdr_            = alloc_header(s, n);
        T*       dst        = out.elem_ptr();
        const T* src        = elem_ptr();
        if constexpr (std::is_trivially_copyable_v<T>) {
            std::memcpy(dst, src, n * sizeof(T));
        } else {
            for (std::size_t i = 0; i < n; ++i) ::new (dst + i) T(src[i]);
        }
        out.hdr_->size = n;
        if constexpr (detail::type_has_any_ptr<T>()) {
            ::dct8_write_barrier_unchecked(out.hdr_);
        }
        return out;
    }

    void reserve(scope& s, std::size_t new_cap) {
        const std::size_t cur_cap = capacity();
        if (new_cap <= cur_cap) return;
        Header*           nh  = alloc_header(s, new_cap);
        const std::size_t n   = size();
        if (n > 0) {
            T* dst = reinterpret_cast<T*>(reinterpret_cast<std::byte*>(nh) + kDataOffset);
            T* src = elem_ptr();
            if constexpr (std::is_trivially_copyable_v<T>) {
                std::memcpy(dst, src, n * sizeof(T));
            } else {
                for (std::size_t i = 0; i < n; ++i) ::new (dst + i) T(std::move(src[i]));
            }
            nh->size = n;
        }
        hdr_ = nh;
        detail::cpp_write_barrier_slot(&hdr_);
        if constexpr (detail::type_has_any_ptr<T>()) {
            ::dct8_write_barrier_unchecked(hdr_);
        }
    }

    template <typename... Args>
    T& emplace_back(scope& s, Args&&... args) {
        const std::size_t n   = size();
        const std::size_t cap = capacity();
        if (n == cap) {
            const std::size_t next_cap = (cap == 0) ? 4U : (cap * 2U);
            reserve(s, next_cap);
        }
        T* dst = elem_ptr() + n;
        ::new (dst) T(std::forward<Args>(args)...);
        hdr_->size = n + 1U;
        if constexpr (detail::type_has_any_ptr<T>()) {
            ::dct8_write_barrier_unchecked(hdr_);
        }
        return *dst;
    }

    void push_back(scope& s, const T& v) { (void)emplace_back(s, v); }
    void push_back(scope& s, T&& v) { (void)emplace_back(s, std::move(v)); }

    void pop_back() noexcept {
        if (hdr_ && hdr_->size > 0) --hdr_->size;
    }

    void clear() noexcept {
        if (hdr_) hdr_->size = 0;
    }

    [[nodiscard]] std::size_t size() const noexcept { return hdr_ ? hdr_->size : 0U; }
    [[nodiscard]] std::size_t capacity() const noexcept { return hdr_ ? hdr_->cap : 0U; }
    [[nodiscard]] bool        empty() const noexcept { return size() == 0U; }
    [[nodiscard]] T*          data() noexcept { return hdr_ ? elem_ptr() : nullptr; }
    [[nodiscard]] const T*    data() const noexcept { return hdr_ ? elem_ptr() : nullptr; }
    [[nodiscard]] T&          operator[](std::size_t i) noexcept { return elem_ptr()[i]; }
    [[nodiscard]] const T&    operator[](std::size_t i) const noexcept { return elem_ptr()[i]; }
    [[nodiscard]] T*          begin() noexcept { return data(); }
    [[nodiscard]] T*          end() noexcept { return data() ? data() + hdr_->size : nullptr; }
    [[nodiscard]] const T*    begin() const noexcept { return data(); }
    [[nodiscard]] const T*    end() const noexcept { return data() ? data() + hdr_->size : nullptr; }
    [[nodiscard]] std::span<T>       span() noexcept { return {data(), size()}; }
    [[nodiscard]] std::span<const T> span() const noexcept { return {data(), size()}; }

private:
    Header* hdr_ = nullptr;
};

static_assert(sizeof(vec<int>) == sizeof(void*), "vec<T> must be 8 bytes");
static_assert(std::is_trivially_destructible_v<vec<int>>, "vec<T> must be trivially destructible");
static_assert(!std::is_copy_constructible_v<vec<int>>, "vec<T> must be move-only");

// ============================================================================
// 6. `dct8::allocator<T>` — Explicitly Heap-Bound STL Allocator
// ============================================================================
template <typename T>
class allocator {
public:
    using value_type = T;

    explicit allocator(scope& s) noexcept : heap_(s.heap_) {}

    template <typename U>
    constexpr allocator(const allocator<U>& other) noexcept : heap_(other.heap_) {}

    [[nodiscard]] T* allocate(std::size_t n) {
        if (n == 0) return nullptr;
        if (n > (static_cast<std::size_t>(-1) / sizeof(T))) throw std::bad_alloc{};
        constexpr bool kNoscan = !detail::type_has_any_ptr<T>() && std::is_trivially_destructible_v<T>;
        void* p = detail::cpp_allocator_alloc(heap_, n * sizeof(T), alignof(T), kNoscan);
        if (!p) throw std::bad_alloc{};
        return static_cast<T*>(p);
    }

    void deallocate(T*, std::size_t) noexcept {}

    template <typename U>
    [[nodiscard]] bool operator==(const allocator<U>& other) const noexcept {
        return heap_ == other.heap_;
    }

private:
    template <typename U>
    friend class allocator;

    dct8_heap_t* heap_;
};

} // namespace dct8
