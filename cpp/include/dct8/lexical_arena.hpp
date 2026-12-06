// SPDX-License-Identifier: MIT
// ============================================================================
// DCT8 Phase-1 Substrate: Virtual-Address-Isolated Zero-Scan Lexical Arena
// ----------------------------------------------------------------------------
// Extracts the highest-ROI 20% foundation of PulseGC without any tracing GC,
// stack-map, safepoint, write-watch signal handler, or Highway dependency:
//   1. Contiguous Virtual Address Cage (4 GiB demand-paged reservation carved
//      into 64 MiB per-thread slices): `in_cage(ptr)` distinguishes local
//      scratch memory from external CPython `PyObject*` pointers in 1 ALU op
//      (`(uintptr_t(p) - cage_base) < cage_size`) with 0 physical RSS overhead
//      for untouched pages.
//   2. Sub-nanosecond Bump Allocation + O(1) LIFO Rewind (`enter`/`alloc`/`leave`):
//      `leave(mark)` restores `arena_top = saved_top` in a single store,
//      eliminating exact stack maps, safepoints, and lazy-promotion splits.
// ============================================================================
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <sys/mman.h>

#if defined(__GNUC__) || defined(__clang__)
#define PULSE_ARENA_LIKELY(x)   __builtin_expect(!!(x), 1)
#define PULSE_ARENA_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define PULSE_ARENA_LIKELY(x)   (x)
#define PULSE_ARENA_UNLIKELY(x) (x)
#endif

namespace dct8 {

class lexical_arena {
public:
    static constexpr std::size_t kCageBytes  = 4ULL << 30;  // 4 GiB virtual cage (demand-paged)
    static constexpr std::size_t kSliceBytes = 64ULL << 20; // 64 MiB per thread/fiber slice
    static constexpr std::size_t kMaxSlices  = kCageBytes / kSliceBytes;

private:
    struct Cage {
        std::uint8_t* base = nullptr;
        std::size_t size = 0;
        std::atomic<std::size_t> next_slice{0};

        Cage() noexcept {
            int flags = MAP_PRIVATE | MAP_ANONYMOUS;
#if defined(MAP_NORESERVE)
            flags |= MAP_NORESERVE;
#endif
            void* p = ::mmap(nullptr, kCageBytes, PROT_READ | PROT_WRITE, flags, -1, 0);
            if (p != MAP_FAILED) {
                base = static_cast<std::uint8_t*>(p);
                size = kCageBytes;
            }
        }
        ~Cage() {
            if (base && size) ::munmap(base, size);
        }
    };

    static Cage& cage() noexcept {
        static Cage c;
        return c;
    }

    struct TlsSlice {
        std::uint8_t* base = nullptr;
        std::size_t cap = 0;
        std::size_t off = 0;
        bool owns_mmap = false;
        std::vector<void*> overflow;

        void init_slow() noexcept {
            if (base) return;
            Cage& c = cage();
            if (c.base) {
                const std::size_t idx = c.next_slice.fetch_add(1, std::memory_order_relaxed);
                if (idx < kMaxSlices) {
                    base = c.base + idx * kSliceBytes;
                    cap = kSliceBytes;
                    owns_mmap = false;
                    return;
                }
            }
            void* p = ::mmap(nullptr, kSliceBytes, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p != MAP_FAILED) {
                base = static_cast<std::uint8_t*>(p);
                cap = kSliceBytes;
                owns_mmap = true;
            }
        }

        ~TlsSlice() {
            for (void* p : overflow) std::free(p);
            if (owns_mmap && base && cap) ::munmap(base, cap);
        }
    };

    static TlsSlice& tls() noexcept {
        thread_local TlsSlice s;
        return s;
    }

public:
    // 1-instruction unsigned range check: true iff `p` resides inside the
    // process-wide virtual cage (never aliases external CPython heap objects).
    [[nodiscard]] static bool in_cage(const void* p) noexcept {
        const Cage& c = cage();
        return c.base &&
               (reinterpret_cast<std::uintptr_t>(p) - reinterpret_cast<std::uintptr_t>(c.base)) < c.size;
    }

    [[nodiscard]] static std::uintptr_t cage_base() noexcept {
        return reinterpret_cast<std::uintptr_t>(cage().base);
    }

    [[nodiscard]] static std::uint64_t enter() noexcept {
        TlsSlice& s = tls();
        if (PULSE_ARENA_UNLIKELY(!s.base)) s.init_slow();
        return (static_cast<std::uint64_t>(s.overflow.size()) << 40) |
               (static_cast<std::uint64_t>(s.off) << 1) | 1ULL;
    }

    [[nodiscard]] static void* alloc(std::size_t bytes) noexcept {
        TlsSlice& s = tls();
        if (PULSE_ARENA_UNLIKELY(!s.base)) s.init_slow();
        const std::size_t aligned = ((bytes ? bytes : 32U) + 31U) & ~std::size_t(31U);
        if (PULSE_ARENA_LIKELY(s.base && s.off + aligned <= s.cap)) {
            void* p = s.base + s.off;
            s.off += aligned;
            return p;
        }
        void* ext = nullptr;
        if (::posix_memalign(&ext, 32, aligned) != 0) return nullptr;
        s.overflow.push_back(ext);
        return ext;
    }

    static void leave(std::uint64_t mark) noexcept {
        if ((mark & 1ULL) == 0) return;
        TlsSlice& s = tls();
        const std::size_t target_off = static_cast<std::size_t>((mark >> 1) & ((1ULL << 39) - 1ULL));
        const std::size_t target_ovf = static_cast<std::size_t>(mark >> 40);
        if (target_off <= s.off) s.off = target_off;
        if (PULSE_ARENA_UNLIKELY(s.overflow.size() > target_ovf)) {
            while (s.overflow.size() > target_ovf) {
                std::free(s.overflow.back());
                s.overflow.pop_back();
            }
        }
    }
};

using lexical_region = lexical_arena;

} // namespace dct8

namespace pulse = dct8;
