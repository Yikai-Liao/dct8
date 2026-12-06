// SPDX-License-Identifier: MIT
// DCT8 Layer 3 (`dct8::interpose`, `libdct8_interpose.a`):
// Single-TU opt-in global ::operator new / ::operator delete interposition.
// Active ONLY while the calling thread is inside a `dct8::scope`;
// unmanaged and real-time threads bypass directly to std::malloc / std::free with 0.0 ns GC interference.
#include "internal.hpp"

#include <cstdlib>
#include <new>

namespace {

[[noreturn]] DCT8_NOINLINE void throw_bad_alloc_cold() {
    throw std::bad_alloc{};
}

DCT8_INLINE void* fast_interpose_alloc(std::size_t sz, std::size_t align) noexcept {
    using namespace dct8::detail;
    ThreadSlot* tls = current_thread_slot_try();
    if (DCT8_LIKELY(tls != nullptr && tls->hot.active_heap != nullptr && !tls->in_gc_internal)) {
        if (DCT8_LIKELY(align <= 8U)) {
            const std::size_t aligned_sz = (sz <= kMinStrideBytes) ? kMinStrideBytes : ((sz + 7U) & ~std::size_t{7});
            const std::size_t w          = aligned_sz >> 3;
            if (DCT8_LIKELY(w <= kMaxSmallWords)) {
                dct8_bump_bin&       bin  = tls->cpp_bins.untyped[w];
                const std::uintptr_t p    = bin.cursor;
                const std::uintptr_t next = p + aligned_sz;
                if (DCT8_LIKELY(next <= bin.limit)) {
                    bin.cursor = next;
                    return reinterpret_cast<void*>(p);
                }
            }
        }
        return interpose_alloc_slow(sz, align);
    }
    if (align > alignof(std::max_align_t)) {
        void* p = nullptr;
        if (::posix_memalign(&p, align, sz < 8U ? 8U : sz) != 0) return nullptr;
        return p;
    }
    return std::malloc(sz == 0 ? 1U : sz);
}

DCT8_INLINE void fast_interpose_free(void* p) noexcept {
    if (!p) return;
    if (::dct8_in_managed_pool(p) != 0U) return;
    std::free(p);
}

} // namespace

void* operator new(std::size_t sz) {
    void* p = fast_interpose_alloc(sz, 8U);
    if (DCT8_UNLIKELY(!p)) throw_bad_alloc_cold();
    return p;
}

void* operator new[](std::size_t sz) {
    void* p = fast_interpose_alloc(sz, 8U);
    if (DCT8_UNLIKELY(!p)) throw_bad_alloc_cold();
    return p;
}

void* operator new(std::size_t sz, const std::nothrow_t&) noexcept {
    return fast_interpose_alloc(sz, 8U);
}

void* operator new[](std::size_t sz, const std::nothrow_t&) noexcept {
    return fast_interpose_alloc(sz, 8U);
}

void* operator new(std::size_t sz, std::align_val_t al) {
    void* p = fast_interpose_alloc(sz, static_cast<std::size_t>(al));
    if (DCT8_UNLIKELY(!p)) throw_bad_alloc_cold();
    return p;
}

void* operator new[](std::size_t sz, std::align_val_t al) {
    void* p = fast_interpose_alloc(sz, static_cast<std::size_t>(al));
    if (DCT8_UNLIKELY(!p)) throw_bad_alloc_cold();
    return p;
}

void* operator new(std::size_t sz, std::align_val_t al, const std::nothrow_t&) noexcept {
    return fast_interpose_alloc(sz, static_cast<std::size_t>(al));
}

void* operator new[](std::size_t sz, std::align_val_t al, const std::nothrow_t&) noexcept {
    return fast_interpose_alloc(sz, static_cast<std::size_t>(al));
}

void operator delete(void* p) noexcept {
    fast_interpose_free(p);
}

void operator delete[](void* p) noexcept {
    fast_interpose_free(p);
}

void operator delete(void* p, std::size_t) noexcept {
    fast_interpose_free(p);
}

void operator delete[](void* p, std::size_t) noexcept {
    fast_interpose_free(p);
}

void operator delete(void* p, std::align_val_t) noexcept {
    fast_interpose_free(p);
}

void operator delete[](void* p, std::align_val_t) noexcept {
    fast_interpose_free(p);
}

void operator delete(void* p, std::size_t, std::align_val_t) noexcept {
    fast_interpose_free(p);
}

void operator delete[](void* p, std::size_t, std::align_val_t) noexcept {
    fast_interpose_free(p);
}

void operator delete(void* p, const std::nothrow_t&) noexcept {
    fast_interpose_free(p);
}

void operator delete[](void* p, const std::nothrow_t&) noexcept {
    fast_interpose_free(p);
}

void operator delete(void* p, std::align_val_t, const std::nothrow_t&) noexcept {
    fast_interpose_free(p);
}

void operator delete[](void* p, std::align_val_t, const std::nothrow_t&) noexcept {
    fast_interpose_free(p);
}
