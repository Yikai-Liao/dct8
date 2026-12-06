// SPDX-License-Identifier: MIT
// Layer 1 C-ABI Entry Points & Compile-Time ABI Layout Drift Verification.
#include "dct8/jit_abi.h"
#include "internal.hpp"

#include <cstddef>

namespace dct8::detail {

// Retained-Copy Mechanical ABI Drift Assertions (Single Authority: <dct8/jit_abi.h>)
static_assert(sizeof(dct8_bump_bin) == 16, "dct8_bump_bin must be 16 B");
static_assert(offsetof(dct8_bump_bin, cursor) == 0, "dct8_bump_bin::cursor must be at +0");
static_assert(offsetof(dct8_bump_bin, limit) == 8, "dct8_bump_bin::limit must be at +8");

static_assert(sizeof(dct8_thread_hot) == 320, "dct8_thread_hot must be exactly 320 B (5 cache lines)");
static_assert(offsetof(dct8_thread_hot, safepoint_flag) == 0, "safepoint_flag must be at +0");
static_assert(offsetof(dct8_thread_hot, pad0_) == 4, "pad0_ must be at +4");
static_assert(offsetof(dct8_thread_hot, chunk_bitmap) == 8, "chunk_bitmap must be at +8");
static_assert(offsetof(dct8_thread_hot, host_tls_ctx) == 16, "host_tls_ctx must be at +16");
static_assert(offsetof(dct8_thread_hot, reserved_) == 24, "reserved_ must be at +24");
static_assert(offsetof(dct8_thread_hot, bins) == 64, "bins[0] must be at +64 (cache-line isolated)");
static_assert(offsetof(dct8_thread_hot, bins) + 3 * sizeof(dct8_bump_bin) + 8 <= 127,
              "bins[0..3] must fit within x86_64 disp8 (+127) off R_TLS=rbx");
static_assert(offsetof(dct8_thread_hot, bins) + 15 * sizeof(dct8_bump_bin) == 304,
              "bins[15] must be at +304 (<= ARM64 LDP +504 imm)");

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

// Internal C++ implementations provided by heap.cpp
dct8_heap_t*     abi_heap_create(const dct8_heap_config* cfg) noexcept;
void             abi_heap_destroy(dct8_heap_t* heap) noexcept;
void             abi_heap_collect(dct8_heap_t* heap) noexcept;
void             abi_heap_stats_read(const dct8_heap_t* heap, dct8_heap_stats* out) noexcept;
dct8_type_handle abi_register_type(dct8_heap_t* heap, const dct8_type_meta* meta) noexcept;
dct8_thread_hot* abi_tls_hot() noexcept;
std::uint64_t    abi_thread_attach(dct8_heap_t* heap, std::uintptr_t stack_hi_hint) noexcept;
void             abi_thread_detach(std::uint64_t attach_token) noexcept;
void             abi_safepoint(dct8_thread_hot* tls) noexcept;
void             abi_foreign_call(dct8_thread_hot* tls, void (*fn)(void*), void* ctx) noexcept;
void*            abi_alloc_slow(dct8_thread_hot* tls, dct8_type_id type_id) noexcept;
void*            abi_alloc_bytes(dct8_thread_hot* tls, dct8_type_id type_id, std::size_t bytes, std::size_t align) noexcept;
std::uintptr_t*  abi_root_alloc(dct8_heap_t* heap, std::uintptr_t init_ptr) noexcept;
void             abi_root_free(dct8_heap_t* heap, std::uintptr_t* slot) noexcept;
void             abi_root_set(dct8_heap_t* heap, std::uintptr_t* slot, std::uintptr_t new_ptr) noexcept;
std::uint32_t    abi_add_root_walker(dct8_heap_t* heap, dct8_root_walker_fn fn, void* ctx) noexcept;
void             abi_remove_root_walker(dct8_heap_t* heap, std::uint32_t walker_id) noexcept;

} // namespace dct8::detail

extern "C" {

dct8_heap_t* dct8_heap_create(const dct8_heap_config* cfg) {
    return dct8::detail::abi_heap_create(cfg);
}

void dct8_heap_destroy(dct8_heap_t* heap) {
    dct8::detail::abi_heap_destroy(heap);
}

void dct8_heap_collect(dct8_heap_t* heap) {
    dct8::detail::abi_heap_collect(heap);
}

void dct8_heap_stats_read(const dct8_heap_t* heap, dct8_heap_stats* out) {
    dct8::detail::abi_heap_stats_read(heap, out);
}

dct8_type_handle dct8_register_type(dct8_heap_t* heap, const dct8_type_meta* meta) {
    return dct8::detail::abi_register_type(heap, meta);
}

dct8_thread_hot* dct8_tls_hot(void) {
    return dct8::detail::abi_tls_hot();
}

uint64_t dct8_thread_attach(dct8_heap_t* heap, uintptr_t stack_hi_hint) {
    return dct8::detail::abi_thread_attach(heap, stack_hi_hint);
}

void dct8_thread_detach(uint64_t attach_token) {
    dct8::detail::abi_thread_detach(attach_token);
}

void dct8_safepoint(dct8_thread_hot* tls) {
    dct8::detail::abi_safepoint(tls);
}

void dct8_foreign_call(dct8_thread_hot* tls, void (*fn)(void*), void* ctx) {
    dct8::detail::abi_foreign_call(tls, fn, ctx);
}

void* dct8_alloc_slow(dct8_thread_hot* tls, dct8_type_id type_id) {
    return dct8::detail::abi_alloc_slow(tls, type_id);
}

void* dct8_alloc_bytes(dct8_thread_hot* tls, dct8_type_id type_id, size_t bytes, size_t align) {
    return dct8::detail::abi_alloc_bytes(tls, type_id, bytes, align);
}

uintptr_t* dct8_root_alloc(dct8_heap_t* heap, uintptr_t init_ptr) {
    return dct8::detail::abi_root_alloc(heap, init_ptr);
}

void dct8_root_free(dct8_heap_t* heap, uintptr_t* slot) {
    dct8::detail::abi_root_free(heap, slot);
}

void dct8_root_set(dct8_heap_t* heap, uintptr_t* slot, uintptr_t new_ptr) {
    dct8::detail::abi_root_set(heap, slot, new_ptr);
}

uint32_t dct8_add_root_walker(dct8_heap_t* heap, dct8_root_walker_fn fn, void* ctx) {
    return dct8::detail::abi_add_root_walker(heap, fn, ctx);
}

void dct8_remove_root_walker(dct8_heap_t* heap, uint32_t walker_id) {
    dct8::detail::abi_remove_root_walker(heap, walker_id);
}

} // extern "C"
