// SPDX-License-Identifier: MIT
// ============================================================================
// DCT8 Layer 2: Six Orthogonal C++20 GC Concepts (`heap`, `scope`, `gc<T>`,
// `root<T>`, `vec<T>`, `allocator<T>`)
// ----------------------------------------------------------------------------
// Hides: unbounded 4 MiB self-describing chunks, Stride-Immix/medium/large/
//   kLargeSpan allocation, Highway SIMD GC, and parallel safepoints.
// Caller contract: keep `gc<T>`/`vec<T>` on scoped stacks or inside the same
//   heap; store off-heap refs in `root<T>` (destroyed before `heap`); wrap
//   blocking/C calls in `scope::unmanaged(fn)`.
// Failure semantics: allocating calls throw `std::bad_alloc` with ctor-throw
//   rollback; wrong-heap `allocator::allocate()` traps (`std::abort`) rather
//   than silently corrupting memory.
// ============================================================================
#pragma once

#include "dct8/jit_abi.h"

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
class root;

template <typename T>
requires std::is_trivially_destructible_v<T>
class vec;

template <typename T>
class allocator;

enum class collection_mode : std::uint8_t {
    full,                     // Default: DCT8_BARRIER_NONE (0 signals, LLDB/ASan/CUDA/Python-safe)
    generational_write_watch, // Explicit opt-in: lazy MMU PROT_READ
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

// Type traits for DCT8 handles
template <typename T>
struct is_gc_handle : std::false_type {};
template <typename T>
struct is_gc_handle<gc<T>> : std::true_type {};
template <typename T>
inline constexpr bool is_gc_v = is_gc_handle<std::remove_cvref_t<T>>::value;

template <typename T>
struct is_root_handle : std::false_type {};
template <typename T>
struct is_root_handle<root<T>> : std::true_type {};
template <typename T>
inline constexpr bool is_root_v = is_root_handle<std::remove_cvref_t<T>>::value;

template <typename T>
struct is_vec_handle : std::false_type {};
template <typename T>
struct is_vec_handle<vec<T>> : std::true_type {};
template <typename T>
inline constexpr bool is_vec_v = is_vec_handle<std::remove_cvref_t<T>>::value;

// ----------------------------------------------------------------------------
// C++20 `[dcl.init.aggr]/16` Exact Arity-32 `consteval` Pointer Projection
// ----------------------------------------------------------------------------
struct universal_probe {
    template <typename T>
    constexpr operator T() const noexcept;
};

template <typename T, std::size_t... Is>
consteval bool can_paren_probe(std::index_sequence<Is...>) {
    return requires { T{((void)Is, universal_probe{})...}; };
}

#define DCT8_EB_1  {}
#define DCT8_EB_2  DCT8_EB_1, {}
#define DCT8_EB_3  DCT8_EB_2, {}
#define DCT8_EB_4  DCT8_EB_3, {}
#define DCT8_EB_5  DCT8_EB_4, {}
#define DCT8_EB_6  DCT8_EB_5, {}
#define DCT8_EB_7  DCT8_EB_6, {}
#define DCT8_EB_8  DCT8_EB_7, {}
#define DCT8_EB_9  DCT8_EB_8, {}
#define DCT8_EB_10 DCT8_EB_9, {}
#define DCT8_EB_11 DCT8_EB_10, {}
#define DCT8_EB_12 DCT8_EB_11, {}
#define DCT8_EB_13 DCT8_EB_12, {}
#define DCT8_EB_14 DCT8_EB_13, {}
#define DCT8_EB_15 DCT8_EB_14, {}
#define DCT8_EB_16 DCT8_EB_15, {}
#define DCT8_EB_17 DCT8_EB_16, {}
#define DCT8_EB_18 DCT8_EB_17, {}
#define DCT8_EB_19 DCT8_EB_18, {}
#define DCT8_EB_20 DCT8_EB_19, {}
#define DCT8_EB_21 DCT8_EB_20, {}
#define DCT8_EB_22 DCT8_EB_21, {}
#define DCT8_EB_23 DCT8_EB_22, {}
#define DCT8_EB_24 DCT8_EB_23, {}
#define DCT8_EB_25 DCT8_EB_24, {}
#define DCT8_EB_26 DCT8_EB_25, {}
#define DCT8_EB_27 DCT8_EB_26, {}
#define DCT8_EB_28 DCT8_EB_27, {}
#define DCT8_EB_29 DCT8_EB_28, {}
#define DCT8_EB_30 DCT8_EB_29, {}
#define DCT8_EB_31 DCT8_EB_30, {}
#define DCT8_EB_32 DCT8_EB_31, {}
#define DCT8_EB_33 DCT8_EB_32, {}

#define DCT8_EB_CHECK(N, NP1) \
    if constexpr (requires { T{DCT8_EB_##N}; } && !requires { T{DCT8_EB_##NP1}; }) return N; else

template <typename T>
consteval std::size_t detect_arity_empty_braces() {
    DCT8_EB_CHECK(32, 33) DCT8_EB_CHECK(31, 32) DCT8_EB_CHECK(30, 31) DCT8_EB_CHECK(29, 30)
    DCT8_EB_CHECK(28, 29) DCT8_EB_CHECK(27, 28) DCT8_EB_CHECK(26, 27) DCT8_EB_CHECK(25, 26)
    DCT8_EB_CHECK(24, 25) DCT8_EB_CHECK(23, 24) DCT8_EB_CHECK(22, 23) DCT8_EB_CHECK(21, 22)
    DCT8_EB_CHECK(20, 21) DCT8_EB_CHECK(19, 20) DCT8_EB_CHECK(18, 19) DCT8_EB_CHECK(17, 18)
    DCT8_EB_CHECK(16, 17) DCT8_EB_CHECK(15, 16) DCT8_EB_CHECK(14, 15) DCT8_EB_CHECK(13, 14)
    DCT8_EB_CHECK(12, 13) DCT8_EB_CHECK(11, 12) DCT8_EB_CHECK(10, 11) DCT8_EB_CHECK(9, 10)
    DCT8_EB_CHECK(8, 9)   DCT8_EB_CHECK(7, 8)   DCT8_EB_CHECK(6, 7)   DCT8_EB_CHECK(5, 6)
    DCT8_EB_CHECK(4, 5)   DCT8_EB_CHECK(3, 4)   DCT8_EB_CHECK(2, 3)   DCT8_EB_CHECK(1, 2)
    return 0;
}

template <typename T, std::size_t N = 32>
consteval std::size_t detect_arity_probe() {
    if constexpr (N == 0) {
        return 0;
    } else if constexpr (can_paren_probe<T>(std::make_index_sequence<N>{})
                         && !can_paren_probe<T>(std::make_index_sequence<N + 1>{})) {
        return N;
    } else {
        return detect_arity_probe<T, N - 1>();
    }
}

template <typename T>
consteval std::size_t detect_exact_arity() {
    constexpr std::size_t eb = detect_arity_empty_braces<T>();
    if constexpr (eb > 0) return eb;
    else return detect_arity_probe<T>();
}

template <typename T>
consteval bool type_has_any_ptr();

template <typename... Fs>
consteval bool any_field_has_ptr() {
    return (type_has_any_ptr<Fs>() || ...);
}

#define DCT8_APPLY_FIELDS(OBJ, FN, ...) \
    do {                                \
        auto& [__VA_ARGS__] = (OBJ);    \
        (FN)(__VA_ARGS__);              \
    } while (false)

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

#undef DCT8_APPLY_FIELDS
#undef DCT8_EB_CHECK
#undef DCT8_EB_1
#undef DCT8_EB_2
#undef DCT8_EB_3
#undef DCT8_EB_4
#undef DCT8_EB_5
#undef DCT8_EB_6
#undef DCT8_EB_7
#undef DCT8_EB_8
#undef DCT8_EB_9
#undef DCT8_EB_10
#undef DCT8_EB_11
#undef DCT8_EB_12
#undef DCT8_EB_13
#undef DCT8_EB_14
#undef DCT8_EB_15
#undef DCT8_EB_16
#undef DCT8_EB_17
#undef DCT8_EB_18
#undef DCT8_EB_19
#undef DCT8_EB_20
#undef DCT8_EB_21
#undef DCT8_EB_22
#undef DCT8_EB_23
#undef DCT8_EB_24
#undef DCT8_EB_25
#undef DCT8_EB_26
#undef DCT8_EB_27
#undef DCT8_EB_28
#undef DCT8_EB_29
#undef DCT8_EB_30
#undef DCT8_EB_31
#undef DCT8_EB_32
#undef DCT8_EB_33

template <typename T>
consteval bool type_has_any_ptr() {
    using U = std::remove_all_extents_t<std::remove_cvref_t<T>>;
    if constexpr (is_gc_v<U> || is_vec_v<U>) {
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
    } else if constexpr (std::is_pointer_v<T> || is_gc_v<T> || is_vec_v<T>) {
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
                    if constexpr (std::is_pointer_v<F> || is_gc_v<F> || is_vec_v<F>) {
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
    } else if constexpr (!type_has_any_ptr<U>() || std::is_pointer_v<U> || is_gc_v<U> || is_vec_v<U>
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
    !type_has_any_ptr<T>() || (sizeof(T) > 512U) || std::is_pointer_v<T> || is_gc_v<T> || is_vec_v<T>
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
            if constexpr (std::is_pointer_v<U> || is_gc_v<U> || is_vec_v<U>) {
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
    } else if constexpr (std::is_pointer_v<T> || is_gc_v<T> || is_vec_v<T>) {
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
          std::is_void_v<T> || detail::is_root_v<T>
          || (!std::is_pointer_v<T> && !detail::is_gc_v<T> && !detail::is_vec_v<T>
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
    constexpr gc() noexcept = default;
    constexpr gc(std::nullptr_t) noexcept : ptr_(nullptr) {}
    constexpr explicit gc(T* raw) noexcept : ptr_(raw) {}

    template <typename U>
    requires std::is_convertible_v<U*, T*>
    constexpr gc(gc<U> other) noexcept : ptr_(other.get()) {}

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
// 2. `dct8::root<T>` — Move-Only Persistent Off-Heap GC Root
// ============================================================================
template <typename T>
class root {
public:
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

    template <typename T>
    [[nodiscard]] root<T> pin(gc<T> p) {
        std::uintptr_t* slot = ::dct8_root_alloc(heap_, reinterpret_cast<std::uintptr_t>(p.get()));
        if (!slot) throw std::bad_alloc{};
        return root<T>(heap_, slot);
    }

    template <typename Fn>
    decltype(auto) unmanaged(Fn&& fn) {
        using R = std::invoke_result_t<Fn>;
        if constexpr (std::is_void_v<R>) {
            struct Ctx {
                Fn&                fn;
                std::exception_ptr ep{};
            } ctx{fn};
            ::dct8_foreign_call(
                tls_,
                +[](void* raw) {
                    auto* c = static_cast<Ctx*>(raw);
                    try {
                        std::forward<Fn>(c->fn)();
                    } catch (...) {
                        c->ep = std::current_exception();
                    }
                },
                &ctx);
            if (ctx.ep) std::rethrow_exception(ctx.ep);
        } else if constexpr (std::is_reference_v<R>) {
            using Ptr = std::add_pointer_t<std::remove_reference_t<R>>;
            struct Ctx {
                Fn&                fn;
                Ptr                result = nullptr;
                std::exception_ptr ep{};
            } ctx{fn};
            ::dct8_foreign_call(
                tls_,
                +[](void* raw) {
                    auto* c = static_cast<Ctx*>(raw);
                    try {
                        c->result = std::addressof(std::forward<Fn>(c->fn)());
                    } catch (...) {
                        c->ep = std::current_exception();
                    }
                },
                &ctx);
            if (ctx.ep) std::rethrow_exception(ctx.ep);
            return static_cast<R>(*ctx.result);
        } else {
            struct Ctx {
                Fn&                  fn;
                std::optional<R>     result{};
                std::exception_ptr   ep{};
            } ctx{fn};
            ::dct8_foreign_call(
                tls_,
                +[](void* raw) {
                    auto* c = static_cast<Ctx*>(raw);
                    try {
                        c->result.emplace(std::forward<Fn>(c->fn)());
                    } catch (...) {
                        c->ep = std::current_exception();
                    }
                },
                &ctx);
            if (ctx.ep) std::rethrow_exception(ctx.ep);
            return R(std::move(*ctx.result));
        }
    }

    void collect() noexcept { ::dct8_heap_collect(heap_); }

    void safepoint() noexcept {
#if defined(__GNUC__) || defined(__clang__)
        if (__builtin_expect(__atomic_load_n(&tls_->safepoint_flag, __ATOMIC_RELAXED) != 0U, 0)) {
            ::dct8_safepoint(tls_);
        }
#else
        if (tls_->safepoint_flag != 0U) ::dct8_safepoint(tls_);
#endif
    }

private:
    friend class heap;
    template <typename T>
    friend class allocator;
    template <typename T>
    requires std::is_trivially_destructible_v<T>
    friend class vec;

    explicit scope(dct8_heap_t* h, std::uintptr_t stack_hi_hint) noexcept
        : heap_(h),
          token_(detail::cpp_scope_enter(h, stack_hi_hint, &tls_, &fast_bins_)) {}

    ~scope() { ::dct8_thread_detach(token_); }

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
        cfg.barrier_mode  = (opts.mode == collection_mode::generational_write_watch)
                                ? static_cast<std::uint8_t>(DCT8_BARRIER_WRITE_WATCH)
                                : static_cast<std::uint8_t>(DCT8_BARRIER_NONE);
        raw_ = ::dct8_heap_create(&cfg);
        if (!raw_) throw std::bad_alloc{};
    }

    ~heap() {
        if (raw_) ::dct8_heap_destroy(raw_);
    }

    heap(const heap&)            = delete;
    heap& operator=(const heap&) = delete;

    // Compile-time safe: R must be void, gc<T> (auto-pinned to root<T>), root<T>, or heap-independent POD!
    template <typename Fn>
    auto run(Fn&& fn) {
        const std::uintptr_t hint = reinterpret_cast<std::uintptr_t>(&fn) + 4096U;
        scope                s(raw_, hint);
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

    void collect() noexcept { ::dct8_heap_collect(raw_); }

    [[nodiscard]] heap_stats stats() const noexcept {
        dct8_heap_stats raw_st{};
        ::dct8_heap_stats_read(raw_, &raw_st);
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
                && (std::is_pointer_v<T> || detail::is_gc_v<T> || detail::is_vec_v<T>))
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
        if (this != &other) hdr_ = std::exchange(other.hdr_, nullptr);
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
