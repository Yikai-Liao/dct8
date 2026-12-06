// SPDX-License-Identifier: MIT
// OS Virtual Memory Abstraction & Lightweight L2 Cache Sizing.
// Isolates all POSIX mmap/munmap/madvise, mach_vm_map, and L2 sysctl/sysconf calls.
#include "internal.hpp"

#include <algorithm>
#include <cstring>
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <sys/sysctl.h>
#endif

namespace dct8::detail {

namespace {

inline constexpr std::size_t FALLBACK_L2_BYTES = 4ULL << 20;

int mmap_anon_flags(bool noreserve) noexcept {
    int flags = MAP_PRIVATE | MAP_ANONYMOUS;
#if defined(MAP_NORESERVE)
    if (noreserve) flags |= MAP_NORESERVE;
#else
    (void)noreserve;
#endif
    return flags;
}

#if defined(__APPLE__)
std::uint64_t query_sysctl_u64(const char* name) noexcept {
    std::uint64_t val64 = 0;
    std::size_t   len   = sizeof(val64);
    if (::sysctlbyname(name, &val64, &len, nullptr, 0) == 0) {
        if (len == sizeof(std::uint64_t)) return val64;
        if (len == sizeof(std::uint32_t)) {
            std::uint32_t val32 = 0;
            std::memcpy(&val32, &val64, sizeof(val32));
            return val32;
        }
    }
    return 0;
}
#elif defined(__linux__)
inline constexpr std::uintptr_t LINUX_HINT_MIN_ADDR = 1ULL << 24;
std::atomic<std::uintptr_t>     g_linux_aligned_hint{0};
#endif

std::size_t query_l2_bytes() noexcept {
    std::size_t l2 = 0;
#if defined(__APPLE__)
    l2 = static_cast<std::size_t>(query_sysctl_u64("hw.perflevel0.l2cachesize"));
    if (l2 == 0U) l2 = static_cast<std::size_t>(query_sysctl_u64("hw.l2cachesize"));
#elif defined(_SC_LEVEL2_CACHE_SIZE)
    const long sc = ::sysconf(_SC_LEVEL2_CACHE_SIZE);
    if (sc > 0) l2 = static_cast<std::size_t>(sc);
#endif
    if (l2 == 0U) l2 = FALLBACK_L2_BYTES;
    return std::clamp<std::size_t>(l2, std::size_t{512ULL << 10}, std::size_t{64ULL << 20});
}

CacheSizing probe_cache_sizing() noexcept {
    const std::size_t l2 = query_l2_bytes();
    CacheSizing       s{};
    s.l2_bytes           = l2;
    s.default_eden_bytes = align_block_size(
        std::clamp<std::size_t>(l2 >> 1, std::size_t{512ULL << 10}, std::size_t{2ULL << 20}));
    s.max_eden_bytes = align_block_size(
        std::clamp<std::size_t>((l2 * 3U) / 4U,
                                std::max<std::size_t>(s.default_eden_bytes * 4U, std::size_t{16ULL << 20}),
                                std::size_t{32ULL << 20}));
    s.dtor_eden_bytes = align_block_size(
        std::clamp<std::size_t>(l2 >> 1, s.default_eden_bytes * 2U, std::size_t{8ULL << 20}));
    s.single_thread_nursery_bytes = align_block_size(
        std::clamp<std::size_t>((l2 * 3U) / 4U, std::size_t{4ULL << 20}, std::size_t{16ULL << 20}));
    s.default_collect_bytes = align_block_size(
        std::clamp<std::size_t>(l2 * 2U, std::size_t{16ULL << 20}, std::size_t{64ULL << 20}));
    return s;
}

} // namespace

void* os_vm_reserve(std::size_t bytes, bool noreserve) noexcept {
    if (bytes == 0) return nullptr;
    void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, mmap_anon_flags(noreserve), -1, 0);
    return (p == MAP_FAILED) ? nullptr : p;
}

void* os_vm_reserve_aligned(std::size_t bytes, std::size_t align, bool noreserve) noexcept {
    if (bytes == 0 || align == 0 || (align & (align - 1U)) != 0) return nullptr;
    const std::size_t page      = os_vm_page_size();
    const std::size_t eff_align = std::max(align, page);
    const std::size_t eff_bytes = align_up(bytes, page);
    const int         flags     = mmap_anon_flags(noreserve);

    if (eff_align <= page) {
        void* direct = ::mmap(nullptr, eff_bytes, PROT_READ | PROT_WRITE, flags, -1, 0);
        return (direct == MAP_FAILED) ? nullptr : direct;
    }

    // Super-page aligned requests (e.g. 4 MiB chunks):
    // - macOS: single zero-munmap mach_vm_map with exact alignment mask.
    // - Linux: dynamically seeded rolling aligned mmap hint (never hardcoded, no MAP_FIXED / MADV_HUGEPAGE).
#if defined(__APPLE__)
    {
        mach_vm_address_t   addr = 0;
        const kern_return_t kr   = ::mach_vm_map(
            mach_task_self(),
            &addr,
            static_cast<mach_vm_size_t>(eff_bytes),
            static_cast<mach_vm_offset_t>(eff_align - 1U),
            VM_FLAGS_ANYWHERE,
            MEMORY_OBJECT_NULL,
            0,
            FALSE,
            VM_PROT_READ | VM_PROT_WRITE,
            VM_PROT_READ | VM_PROT_WRITE,
            VM_INHERIT_COPY);
        if (kr == KERN_SUCCESS && addr != 0U) {
            const std::uintptr_t got = static_cast<std::uintptr_t>(addr);
            if ((got & (eff_align - 1U)) == 0U) return reinterpret_cast<void*>(got);
            ::mach_vm_deallocate(mach_task_self(), addr, static_cast<mach_vm_size_t>(eff_bytes));
        }
    }
#elif defined(__linux__)
    {
        const std::size_t step = align_up(eff_bytes, eff_align);
        std::uintptr_t    top  = g_linux_aligned_hint.load(std::memory_order_relaxed);
        if (top > step) {
            const std::uintptr_t aligned_top = top & ~(eff_align - 1U);
            if (aligned_top > step) {
                const std::uintptr_t cand = aligned_top - step;
                if (cand >= LINUX_HINT_MIN_ADDR) {
                    (void)g_linux_aligned_hint.compare_exchange_strong(
                        top, cand, std::memory_order_relaxed, std::memory_order_relaxed);
                    void* p = ::mmap(reinterpret_cast<void*>(cand), eff_bytes,
                                     PROT_READ | PROT_WRITE, flags, -1, 0);
                    if (p != MAP_FAILED) {
                        const std::uintptr_t got = reinterpret_cast<std::uintptr_t>(p);
                        if ((got & (eff_align - 1U)) == 0U) {
                            if (got != cand) g_linux_aligned_hint.store(got, std::memory_order_relaxed);
                            return p;
                        }
                        ::munmap(p, eff_bytes);
                        g_linux_aligned_hint.store(0U, std::memory_order_relaxed);
                    } else {
                        g_linux_aligned_hint.store(0U, std::memory_order_relaxed);
                    }
                }
            }
        }
    }
#endif

    // Portable aligned fallback: trim slack from one over-allocated reservation and seed Linux hint.
    if (eff_bytes > (static_cast<std::size_t>(-1) - eff_align)) return nullptr;
    const std::size_t total = eff_bytes + eff_align;
    void*             raw   = ::mmap(nullptr, total, PROT_READ | PROT_WRITE, flags, -1, 0);
    if (raw == MAP_FAILED) return nullptr;

    const std::uintptr_t raw_addr     = reinterpret_cast<std::uintptr_t>(raw);
    const std::uintptr_t aligned_addr = (raw_addr + eff_align - 1U) & ~(eff_align - 1U);
    const std::size_t    lead         = aligned_addr - raw_addr;
    const std::size_t    trail        = (raw_addr + total) - (aligned_addr + eff_bytes);

    if (lead > 0) ::munmap(reinterpret_cast<void*>(raw_addr), lead);
    if (trail > 0) ::munmap(reinterpret_cast<void*>(aligned_addr + eff_bytes), trail);
#if defined(__linux__)
    if (aligned_addr >= LINUX_HINT_MIN_ADDR) {
        g_linux_aligned_hint.store(aligned_addr, std::memory_order_relaxed);
    }
#endif
    return reinterpret_cast<void*>(aligned_addr);
}

void os_vm_release(void* ptr, std::size_t bytes) noexcept {
    if (ptr && bytes > 0) {
        ::munmap(ptr, bytes);
#if defined(__linux__)
        if (bytes >= kChunkSize) {
            const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(ptr);
            if ((base & kChunkMask) == 0U) {
                std::uintptr_t expected = base;
                (void)g_linux_aligned_hint.compare_exchange_strong(
                    expected, base + align_up(bytes, kChunkSize),
                    std::memory_order_relaxed, std::memory_order_relaxed);
            }
        }
#endif
    }
}

void os_vm_discard_pages(void* ptr, std::size_t bytes) noexcept {
    if (!ptr || bytes == 0) return;
    const std::size_t    page  = os_vm_page_size();
    const std::uintptr_t start = (reinterpret_cast<std::uintptr_t>(ptr) + page - 1U) & ~(page - 1U);
    const std::uintptr_t end   = (reinterpret_cast<std::uintptr_t>(ptr) + bytes) & ~(page - 1U);
    if (end <= start) return;
#if defined(__APPLE__)
#if defined(MADV_FREE_REUSABLE)
    ::madvise(reinterpret_cast<void*>(start), end - start, MADV_FREE_REUSABLE);
#else
    ::madvise(reinterpret_cast<void*>(start), end - start, MADV_FREE);
#endif
#elif defined(MADV_DONTNEED)
    ::madvise(reinterpret_cast<void*>(start), end - start, MADV_DONTNEED);
#endif
}

std::size_t os_vm_page_size() noexcept {
    static const std::size_t PAGE_BYTES = []() noexcept -> std::size_t {
        const long sz = ::sysconf(_SC_PAGESIZE);
        return (sz > 0) ? static_cast<std::size_t>(sz) : 4096U;
    }();
    return PAGE_BYTES;
}

std::uintptr_t os_thread_stack_top() noexcept {
#if defined(__APPLE__)
    return reinterpret_cast<std::uintptr_t>(::pthread_get_stackaddr_np(::pthread_self()));
#elif defined(__linux__)
    pthread_attr_t attr;
    if (::pthread_getattr_np(::pthread_self(), &attr) == 0) {
        void*       stk_addr = nullptr;
        std::size_t stk_sz   = 0;
        const int   rc       = ::pthread_attr_getstack(&attr, &stk_addr, &stk_sz);
        ::pthread_attr_destroy(&attr);
        if (rc == 0 && stk_addr != nullptr && stk_sz > 0) {
            return reinterpret_cast<std::uintptr_t>(stk_addr) + stk_sz;
        }
    }
    return ~std::uintptr_t{0} - 64U;
#else
    return ~std::uintptr_t{0} - 64U;
#endif
}

const CacheSizing& detected_cache_sizing() noexcept {
    static const CacheSizing SIZING = probe_cache_sizing();
    return SIZING;
}

void query_eden_targets(const CacheSizing& sizing,
                        std::size_t        active_threads,
                        std::size_t&       base_out,
                        std::size_t&       max_out) noexcept {
    const std::uint32_t n_heaps = std::max<std::uint32_t>(1U, g_active_heap_count.load(std::memory_order_relaxed));
    const std::size_t   eff_sh  = std::max<std::size_t>(1U, std::max<std::size_t>(active_threads, n_heaps));
    const std::size_t   share   = align_block_size(
        std::clamp<std::size_t>((sizing.l2_bytes * 3U) / (4U * eff_sh),
                                std::size_t{256ULL << 10}, std::size_t{2ULL << 20}));
    base_out = std::min(sizing.default_eden_bytes, share);
    max_out  = (n_heaps > 1U)
                   ? std::max(base_out, std::min(sizing.max_eden_bytes, share * 2U))
                   : sizing.max_eden_bytes;
}

} // namespace dct8::detail
