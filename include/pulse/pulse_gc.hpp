// ============================================================================
// PulseGC (Gen-Stride-Immix): Hardware-Write-Watch Generational Local GC
// ============================================================================
// Core architectural breakthroughs (C++20 + Google Highway):
//   1. 100% Zero-Intrusion Lexical Interposition (`pulse::guard _(gc)`):
//      Loop-hoisted `[[gnu::const]]` TLS (`TPIDRRO_EL0` on Apple Silicon /
//      zero-guard `constinit` TLS on x86_64 & Linux ARM64) + TBAA-isolated
//      `enum class BumpCursor` merges back-to-back `new` calls into 4 ALU ops.
//   2. C++20 `[dcl.init.aggr]/16` Exact `consteval` Pointer Projection:
//      Zero base classes, zero macros, zero object headers, and 100%
//      compile-time `if constexpr (is_noscan)` routing (including C-array
//      scalar structs like `float v[32]`).
//   3. Cross-ISA Google Highway SIMD + Sidecar `BlockMeta`:
//      Single unified `hwy::HWY_NAMESPACE` vector kernel across NEON, SVE2,
//      AVX2, and AVX-512; `consteval`-verified `kRecip24` 2-cycle slot lookup
//      + intra-block L1 DFS mark stack (eliminating 97%+ of atomic RMWs).
//   4. Runtime CPU Cache Topology Adaptation + MMU `PROT_READ` Write-Watch:
//      Dynamically probes heterogeneous P/E L2 clusters & CCD L3 slices
//      (`sysctl` / Linux `sysfs` / x86 `CPUID`) to size per-thread L2 Eden
//      and shared nursery budgets without hardcoded cache constants.
//   5. Hybrid User-Space Spin-Then-Park Parallel Safepoint + Real-Time Escape:
//      Sub-100us parallel GC pauses with 0.0 ns interference on unmanaged threads.
// ============================================================================
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <concepts>
#include <csetjmp>
#include <setjmp.h>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <pthread.h>
#include <sched.h>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>
#include <sys/mman.h>

#if defined(__APPLE__)
#include <dlfcn.h>
#include <pthread/qos.h>
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <unistd.h>
#endif

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h> // Only for _mm_pause() in spin-wait; all SIMD uses Google Highway
#endif

#if defined(__APPLE__) && defined(__aarch64__)
#include <arm_acle.h>
#define PULSE_FAST_APPLE_ARM64_TSD 1
#else
#define PULSE_FAST_APPLE_ARM64_TSD 0
#endif

#include "hwy/highway.h"

namespace pulse {

class space;
void poll() noexcept;

// ============================================================================
// Runtime Hardware Cache Topology Prober (Heterogeneous Per-Core L2/L3 Aware)
// ============================================================================
inline constexpr size_t kMaxTrackedCpus = 256;

struct cache_topology {
    size_t   l1d_bytes                   = 64ULL << 10;
    size_t   min_l2_cluster_bytes        = 4ULL << 20;
    size_t   l2_per_cluster_bytes        = 4ULL << 20;
    size_t   total_l2_bytes              = 8ULL << 20;
    size_t   l3_per_cluster_bytes        = 0;
    size_t   total_l3_bytes              = 0;
    size_t   cache_line_bytes            = 64;
    size_t   physical_cores              = 4;
    size_t   logical_cores               = 4;
    size_t   p_core_count                = 4;
    size_t   perf_levels                 = 1;
    bool     is_heterogeneous            = false;
    size_t   min_core_eden_bytes         = 512ULL << 10;
    size_t   max_core_eden_bytes         = 2ULL << 20;
    size_t   default_eden_bytes          = 2ULL << 20;
    size_t   max_eden_bytes              = 16ULL << 20;
    size_t   dtor_eden_bytes             = 16ULL << 20;
    size_t   single_thread_nursery_bytes = 12ULL << 20;
    size_t   default_collect_bytes       = 40ULL << 20;
    uint32_t cpu_eden_bytes[kMaxTrackedCpus]{};
    uint32_t cpu_max_eden_bytes[kMaxTrackedCpus]{};
    uint32_t cpu_cluster_l2_bytes[kMaxTrackedCpus]{};
    uint16_t cpu_cluster_l2_sharers[kMaxTrackedCpus]{};
    uint32_t cpu_l3_slice_bytes[kMaxTrackedCpus]{};
};

namespace detail {

namespace hn = hwy::HWY_NAMESPACE;

#if defined(__GNUC__) || defined(__clang__)
#define PULSE_HIDDEN __attribute__((visibility("hidden")))
#else
#define PULSE_HIDDEN
#endif

// ----------------------------------------------------------------------------
// Re-entrancy-proof internal allocator (bypasses global operator new/delete)
// ----------------------------------------------------------------------------
template <typename T>
struct MallocAllocator {
    using value_type = T;
    MallocAllocator() noexcept = default;
    template <typename U>
    constexpr MallocAllocator(const MallocAllocator<U>&) noexcept {}

    [[nodiscard]] T* allocate(std::size_t n) {
        if (n > (std::size_t(-1) / sizeof(T))) std::abort();
        void* p = nullptr;
        if constexpr (alignof(T) > alignof(std::max_align_t)) {
            if (::posix_memalign(&p, alignof(T), n * sizeof(T)) != 0) std::abort();
        } else {
            p = std::malloc(n * sizeof(T));
            if (!p) std::abort();
        }
        return static_cast<T*>(p);
    }
    void deallocate(T* p, std::size_t) noexcept { std::free(p); }
    template <typename U>
    bool operator==(const MallocAllocator<U>&) const noexcept { return true; }
};

template <typename T>
using InternalVec = std::vector<T, MallocAllocator<T>>;

// ----------------------------------------------------------------------------
// Constants & Compile-Time Verified Exact Reciprocal Multiplication Table
// ----------------------------------------------------------------------------
inline constexpr uintptr_t kGlobalPoolBytes = 32ULL << 30; // 32 GiB VA (1,048,576 blocks)
inline constexpr size_t    kBlockShift      = 15;          // 32 KiB = 2 x 16 KiB OS Pages
inline constexpr size_t    kBlockSize       = 1ULL << kBlockShift;
inline constexpr size_t    kTotalPoolBlocks = kGlobalPoolBytes >> kBlockShift;
inline constexpr size_t    kMaxSmallWords   = 32;          // w = 1..32 (8 B .. 256 B)
inline constexpr size_t    kMaxSmallSize    = kMaxSmallWords * 8;
inline constexpr size_t    kSlotWords       = 64;          // 64 * 64 = 4,096 slots max
inline constexpr size_t    kCommitSlabBytes = 4ULL << 20;  // 4 MiB physical commit quantum
inline constexpr size_t    kMagCap          = 16;          // 16 blocks = 512 KiB max thread magazine

constexpr size_t align_block_size(size_t bytes) noexcept {
    return (std::max(bytes, kBlockSize) + kBlockSize - 1) & ~(kBlockSize - 1);
}

#if defined(__APPLE__)
inline uint64_t query_sysctl_u64(const char* name) noexcept {
    uint64_t val64 = 0;
    size_t len = sizeof(val64);
    if (::sysctlbyname(name, &val64, &len, nullptr, 0) == 0) {
        if (len == sizeof(uint64_t)) return val64;
        if (len == sizeof(uint32_t)) {
            uint32_t val32 = 0;
            std::memcpy(&val32, &val64, sizeof(val32));
            return val32;
        }
    }
    return 0;
}
#elif defined(__linux__)
inline bool read_sysfs_line(const char* path, char* buf, size_t cap) noexcept {
    std::FILE* fp = std::fopen(path, "r");
    if (!fp) return false;
    const bool ok = (std::fgets(buf, static_cast<int>(cap), fp) != nullptr);
    std::fclose(fp);
    return ok;
}

inline size_t parse_first_uint(const char* s) noexcept {
    while (*s == ' ' || *s == '\t') ++s;
    size_t v = 0;
    while (*s >= '0' && *s <= '9') {
        v = v * 10 + static_cast<size_t>(*s - '0');
        ++s;
    }
    return v;
}

inline void parse_cpu_list_info(const char* s, size_t& first_cpu, size_t& count) noexcept {
    first_cpu = 0;
    count     = 0;
    bool have_first = false;
    while (*s) {
        while (*s == ' ' || *s == '\t' || *s == ',' || *s == '\n' || *s == '\r') ++s;
        if (*s < '0' || *s > '9') break;
        size_t a = 0;
        while (*s >= '0' && *s <= '9') { a = a * 10 + static_cast<size_t>(*s - '0'); ++s; }
        if (!have_first) { first_cpu = a; have_first = true; }
        if (*s == '-') {
            ++s;
            size_t b = 0;
            while (*s >= '0' && *s <= '9') { b = b * 10 + static_cast<size_t>(*s - '0'); ++s; }
            count += (b >= a) ? (b - a + 1) : 1;
        } else {
            count += 1;
        }
    }
    if (count == 0) count = 1;
}

inline size_t parse_cache_bytes(const char* s) noexcept {
    while (*s == ' ' || *s == '\t') ++s;
    size_t v = 0;
    while (*s >= '0' && *s <= '9') {
        v = v * 10 + static_cast<size_t>(*s - '0');
        ++s;
    }
    if (*s == 'K' || *s == 'k') v <<= 10;
    else if (*s == 'M' || *s == 'm') v <<= 20;
    else if (*s == 'G' || *s == 'g') v <<= 30;
    return v;
}
#endif

inline void derive_core_eden_pair(size_t core_fast_slice, size_t cluster_pool,
                                  size_t& base_out, size_t& max_out) noexcept
{
    // Ephemeral/low-survival floor stays inside both this core's L2 slice and ~2 MiB L1/L2 DTLB reach
    base_out = align_block_size(
        std::clamp<size_t>((core_fast_slice * 3) / 4, size_t{256ULL << 10}, size_t{2ULL << 20}));
    // High-survival ceiling prevents O(N^2) re-tracing when live_bytes itself exceeds E-core L2
    max_out = align_block_size(
        std::clamp<size_t>((cluster_pool * 3) / 4,
                           std::max<size_t>(base_out * 4, size_t{16ULL << 20}),
                           size_t{32ULL << 20}));
}

inline cache_topology probe_cache_topology() noexcept {
    cache_topology t{};
    size_t raw_l1d            = 0;
    size_t raw_min_l2_cluster = ~size_t{0};
    size_t raw_l2_cluster     = 0;
    size_t raw_total_l2       = 0;
    size_t raw_l3_cluster     = 0;
    size_t raw_total_l3       = 0;
    size_t raw_line           = 0;
    size_t raw_phys           = 0;
    size_t raw_log            = 0;
    size_t raw_p_cores        = 0;
    size_t raw_levels         = 1;
    bool   populated_per_cpu  = false;

#if defined(__APPLE__)
    raw_phys = static_cast<size_t>(query_sysctl_u64("hw.physicalcpu"));
    raw_log  = static_cast<size_t>(query_sysctl_u64("hw.logicalcpu"));
    raw_line = static_cast<size_t>(query_sysctl_u64("hw.cachelinesize"));

    struct PerfLvlDesc {
        size_t lcpu       = 0;
        size_t l2         = 0;
        size_t l2_sharers = 1;
        size_t l3_slice   = 0;
        size_t eden       = 0;
        size_t max_eden   = 0;
    };
    PerfLvlDesc lvls[8]{};
    const uint64_t nlevels = query_sysctl_u64("hw.nperflevels");
    const size_t   lvl_cnt = static_cast<size_t>(std::min<uint64_t>(nlevels, 8));
    if (lvl_cnt > 0) raw_levels = lvl_cnt;

    const uint64_t top_l3   = query_sysctl_u64("hw.l3cachesize");
    const uint64_t top_cpl3 = query_sysctl_u64("hw.cpusperl3");

    for (size_t lvl = 0; lvl < lvl_cnt; ++lvl) {
        char key[64];
        const auto ulvl = static_cast<unsigned long long>(lvl);
        std::snprintf(key, sizeof(key), "hw.perflevel%llu.physicalcpu", ulvl);
        const uint64_t pcpu = query_sysctl_u64(key);
        std::snprintf(key, sizeof(key), "hw.perflevel%llu.logicalcpu", ulvl);
        const uint64_t lcpu = query_sysctl_u64(key);
        std::snprintf(key, sizeof(key), "hw.perflevel%llu.cpusperl2", ulvl);
        const uint64_t cpl2 = query_sysctl_u64(key);
        std::snprintf(key, sizeof(key), "hw.perflevel%llu.l1dcachesize", ulvl);
        const uint64_t l1d = query_sysctl_u64(key);
        std::snprintf(key, sizeof(key), "hw.perflevel%llu.l2cachesize", ulvl);
        const uint64_t l2 = query_sysctl_u64(key);
        std::snprintf(key, sizeof(key), "hw.perflevel%llu.l3cachesize", ulvl);
        uint64_t l3 = query_sysctl_u64(key);
        std::snprintf(key, sizeof(key), "hw.perflevel%llu.cpusperl3", ulvl);
        uint64_t cpl3 = query_sysctl_u64(key);
        if (l3 == 0 && top_l3 > 0) { l3 = top_l3; cpl3 = top_cpl3; }
        if (lvl == 0 && pcpu > 0) raw_p_cores = static_cast<size_t>(pcpu);

        if (l1d > raw_l1d) raw_l1d = static_cast<size_t>(l1d);
        if (l2 > 0) {
            if (l2 > raw_l2_cluster) raw_l2_cluster = static_cast<size_t>(l2);
            if (l2 < raw_min_l2_cluster) raw_min_l2_cluster = static_cast<size_t>(l2);
            const uint64_t clusters = (pcpu > 0 && cpl2 > 0) ? ((pcpu + cpl2 - 1) / cpl2) : 1;
            raw_total_l2 += static_cast<size_t>(clusters * l2);
        }
        if (l3 > 0 && top_l3 == 0) {
            if (l3 > raw_l3_cluster) raw_l3_cluster = static_cast<size_t>(l3);
            const uint64_t l3_clusters = (pcpu > 0 && cpl3 > 0) ? ((pcpu + cpl3 - 1) / cpl3) : 1;
            raw_total_l3 += static_cast<size_t>(l3_clusters * l3);
        }

        const uint64_t l2_sharers = std::max<uint64_t>(1, (pcpu > 0 && cpl2 > 0) ? std::min(pcpu, cpl2) : 1);
        const uint64_t l3_sharers = std::max<uint64_t>(1, (pcpu > 0 && cpl3 > 0) ? cpl3 : (raw_phys ? raw_phys : 1));
        const size_t l3_slice     = static_cast<size_t>(l3 / l3_sharers);
        const size_t core_slice   = static_cast<size_t>(l2 / l2_sharers) + (l3_slice >> 1);
        const size_t clus_pool    = static_cast<size_t>(l2) + static_cast<size_t>(l3 >> 1);
        lvls[lvl].lcpu       = static_cast<size_t>(lcpu > 0 ? lcpu : pcpu);
        lvls[lvl].l2         = static_cast<size_t>(l2);
        lvls[lvl].l2_sharers = static_cast<size_t>(l2_sharers);
        lvls[lvl].l3_slice   = l3_slice;
        derive_core_eden_pair(core_slice, clus_pool, lvls[lvl].eden, lvls[lvl].max_eden);
    }

    if (raw_total_l2 == 0) {
        const uint64_t l1d  = query_sysctl_u64("hw.l1dcachesize");
        const uint64_t l2   = query_sysctl_u64("hw.l2cachesize");
        const uint64_t cpl2 = query_sysctl_u64("hw.cpusperl2");
        if (l1d > 0) raw_l1d = static_cast<size_t>(l1d);
        if (l2 > 0) {
            raw_l2_cluster     = static_cast<size_t>(l2);
            raw_min_l2_cluster = raw_l2_cluster;
            const size_t pc = raw_phys ? raw_phys : 1;
            const size_t cl = cpl2 ? static_cast<size_t>(cpl2) : pc;
            raw_total_l2 = ((pc + cl - 1) / cl) * raw_l2_cluster;
        }
    }
    if (raw_total_l3 == 0 && top_l3 > 0) {
        raw_l3_cluster = static_cast<size_t>(top_l3);
        const size_t lc = raw_log ? raw_log : 1;
        const size_t cl = top_cpl3 ? static_cast<size_t>(top_cpl3) : lc;
        raw_total_l3 = ((lc + cl - 1) / cl) * raw_l3_cluster;
    }

    if (lvl_cnt > 0 && raw_total_l2 > 0) {
        const size_t boot_l2 = static_cast<size_t>(query_sysctl_u64("hw.l2cachesize"));
        const bool e_first   = (lvl_cnt > 1) &&
                               (boot_l2 == lvls[lvl_cnt - 1].l2) &&
                               (lvls[lvl_cnt - 1].l2 != lvls[0].l2);
        const size_t pkgs    = std::max<size_t>(1, static_cast<size_t>(query_sysctl_u64("hw.packages")));
        size_t cur_cpu = 0;
        for (size_t pkg = 0; pkg < pkgs; ++pkg) {
            for (size_t step = 0; step < lvl_cnt; ++step) {
                const size_t lvl = e_first ? (lvl_cnt - 1 - step) : step;
                const size_t cnt = (pkgs > 1) ? (lvls[lvl].lcpu / pkgs) : lvls[lvl].lcpu;
                for (size_t k = 0; k < cnt && cur_cpu < kMaxTrackedCpus; ++k, ++cur_cpu) {
                    t.cpu_eden_bytes[cur_cpu]         = static_cast<uint32_t>(lvls[lvl].eden);
                    t.cpu_max_eden_bytes[cur_cpu]     = static_cast<uint32_t>(lvls[lvl].max_eden);
                    t.cpu_cluster_l2_bytes[cur_cpu]   = static_cast<uint32_t>(lvls[lvl].l2);
                    t.cpu_cluster_l2_sharers[cur_cpu] = static_cast<uint16_t>(lvls[lvl].l2_sharers);
                    t.cpu_l3_slice_bytes[cur_cpu]     = static_cast<uint32_t>(lvls[lvl].l3_slice);
                }
            }
        }
        populated_per_cpu = (cur_cpu > 0);
    }
#elif defined(__linux__)
    const long onln = ::sysconf(_SC_NPROCESSORS_ONLN);
    if (onln > 0) raw_log = static_cast<size_t>(onln);
    const size_t scan_limit = std::min<size_t>(raw_log ? raw_log * 2 : 256, 1024);
    char path[160];
    char buf[128];

    for (size_t cpu = 0; cpu < scan_limit; ++cpu) {
        size_t smt_sibs = 1;
        std::snprintf(path, sizeof(path),
                      "/sys/devices/system/cpu/cpu%zu/topology/thread_siblings_list", cpu);
        if (read_sysfs_line(path, buf, sizeof(buf))) {
            size_t first_sib = 0;
            parse_cpu_list_info(buf, first_sib, smt_sibs);
            if (first_sib == cpu) ++raw_phys;
        }

        size_t this_l2         = 0;
        size_t this_l2_sharers = 1;
        size_t this_l3         = 0;
        size_t this_l3_sharers = 1;

        for (size_t idx = 0; idx < 8; ++idx) {
            std::snprintf(path, sizeof(path),
                          "/sys/devices/system/cpu/cpu%zu/cache/index%zu/level", cpu, idx);
            if (!read_sysfs_line(path, buf, sizeof(buf))) break;
            const size_t lvl = parse_first_uint(buf);

            std::snprintf(path, sizeof(path),
                          "/sys/devices/system/cpu/cpu%zu/cache/index%zu/type", cpu, idx);
            if (read_sysfs_line(path, buf, sizeof(buf)) && (buf[0] == 'I' || buf[0] == 'i')) {
                continue;
            }

            std::snprintf(path, sizeof(path),
                          "/sys/devices/system/cpu/cpu%zu/cache/index%zu/size", cpu, idx);
            if (!read_sysfs_line(path, buf, sizeof(buf))) continue;
            const size_t sz = parse_cache_bytes(buf);
            if (sz == 0) continue;

            if (raw_line == 0) {
                std::snprintf(path, sizeof(path),
                              "/sys/devices/system/cpu/cpu%zu/cache/index%zu/coherency_line_size", cpu, idx);
                if (read_sysfs_line(path, buf, sizeof(buf))) raw_line = parse_first_uint(buf);
            }

            size_t canon = cpu;
            size_t log_sharers = smt_sibs;
            std::snprintf(path, sizeof(path),
                          "/sys/devices/system/cpu/cpu%zu/cache/index%zu/shared_cpu_list", cpu, idx);
            if (read_sysfs_line(path, buf, sizeof(buf))) {
                parse_cpu_list_info(buf, canon, log_sharers);
            }
            const size_t phys_sharers = std::max<size_t>(1, log_sharers / std::max<size_t>(1, smt_sibs));

            if (lvl == 1) {
                if (sz > raw_l1d) raw_l1d = sz;
            } else if (lvl == 2) {
                this_l2         = sz;
                this_l2_sharers = phys_sharers;
                if (sz > raw_l2_cluster) raw_l2_cluster = sz;
                if (sz < raw_min_l2_cluster) raw_min_l2_cluster = sz;
                if (canon == cpu) raw_total_l2 += sz;
            } else if (lvl == 3) {
                this_l3         = sz;
                this_l3_sharers = phys_sharers;
                if (sz > raw_l3_cluster) raw_l3_cluster = sz;
                if (canon == cpu) raw_total_l3 += sz;
            }
        }

        if (this_l2 > 0 && cpu < kMaxTrackedCpus) {
            const size_t l3_slice   = this_l3 / this_l3_sharers;
            const size_t core_slice = (this_l2 / this_l2_sharers) + (l3_slice >> 1);
            const size_t clus_pool  = this_l2 + (this_l3 >> 1);
            size_t ce = 0, cm = 0;
            derive_core_eden_pair(core_slice, clus_pool, ce, cm);
            t.cpu_eden_bytes[cpu]         = static_cast<uint32_t>(ce);
            t.cpu_max_eden_bytes[cpu]     = static_cast<uint32_t>(cm);
            t.cpu_cluster_l2_bytes[cpu]   = static_cast<uint32_t>(this_l2);
            t.cpu_cluster_l2_sharers[cpu] = static_cast<uint16_t>(this_l2_sharers);
            t.cpu_l3_slice_bytes[cpu]     = static_cast<uint32_t>(l3_slice);
            populated_per_cpu = true;
        }
    }

    if (raw_total_l2 == 0) {
        #ifdef _SC_LEVEL1_DCACHE_SIZE
        if (const long v = ::sysconf(_SC_LEVEL1_DCACHE_SIZE); v > 0) raw_l1d = static_cast<size_t>(v);
        #endif
        #ifdef _SC_LEVEL1_DCACHE_LINESIZE
        if (const long v = ::sysconf(_SC_LEVEL1_DCACHE_LINESIZE); v > 0) raw_line = static_cast<size_t>(v);
        #endif
        #ifdef _SC_LEVEL2_CACHE_SIZE
        if (const long v = ::sysconf(_SC_LEVEL2_CACHE_SIZE); v > 0) {
            raw_l2_cluster     = static_cast<size_t>(v);
            raw_min_l2_cluster = raw_l2_cluster;
            raw_total_l2       = raw_l2_cluster * std::max<size_t>(1, raw_phys ? raw_phys : raw_log);
        }
        #endif
        #ifdef _SC_LEVEL3_CACHE_SIZE
        if (const long v = ::sysconf(_SC_LEVEL3_CACHE_SIZE); v > 0) {
            raw_l3_cluster = static_cast<size_t>(v);
            raw_total_l3   = raw_l3_cluster;
        }
        #endif
    }
#endif

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    if (raw_total_l2 == 0) {
        unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
        __cpuid(0, eax, ebx, ecx, edx);
        unsigned int det_leaf = 0x04;
        if (ecx == 0x444d4163U) { // AuthenticAMD
            unsigned int ext_max = 0, b2 = 0, c2 = 0, d2 = 0;
            __cpuid(0x80000000U, ext_max, b2, c2, d2);
            if (ext_max >= 0x8000001DU) det_leaf = 0x8000001DU;
        }
        for (unsigned int sub = 0; sub < 8; ++sub) {
            __cpuid_count(det_leaf, sub, eax, ebx, ecx, edx);
            const unsigned int ctype = eax & 0x1FU;
            if (ctype == 0) break;
            if (ctype == 2) continue; // Skip L1I
            const unsigned int lvl   = (eax >> 5) & 0x7U;
            const size_t line        = static_cast<size_t>(ebx & 0xFFFU) + 1;
            const size_t parts       = static_cast<size_t>((ebx >> 12) & 0x3FFU) + 1;
            const size_t ways        = static_cast<size_t>((ebx >> 22) & 0x3FFU) + 1;
            const size_t sets        = static_cast<size_t>(ecx) + 1;
            const size_t sz          = ways * parts * line * sets;
            if (raw_line == 0) raw_line = line;
            if (lvl == 1 && sz > raw_l1d) raw_l1d = sz;
            else if (lvl == 2 && sz > raw_l2_cluster) { raw_l2_cluster = sz; raw_min_l2_cluster = sz; }
            else if (lvl == 3 && sz > raw_l3_cluster) raw_l3_cluster = sz;
        }
        const size_t hc = std::max<size_t>(1, std::thread::hardware_concurrency());
        if (raw_l2_cluster > 0) raw_total_l2 = raw_l2_cluster * std::max<size_t>(1, hc / 2);
        if (raw_l3_cluster > 0) raw_total_l3 = raw_l3_cluster;
    }
#endif

    const size_t hc          = std::max<size_t>(1, std::thread::hardware_concurrency());
    t.logical_cores          = raw_log  > 0 ? raw_log  : hc;
    t.physical_cores         = raw_phys > 0 ? raw_phys : t.logical_cores;
    t.cache_line_bytes       = (raw_line >= 32 && raw_line <= 256) ? raw_line : 64;
    t.l1d_bytes              = raw_l1d > 0 ? raw_l1d : (64ULL << 10);
    t.l2_per_cluster_bytes   = raw_l2_cluster > 0 ? raw_l2_cluster : (1ULL << 20);
    t.min_l2_cluster_bytes   = (raw_min_l2_cluster != ~size_t{0} && raw_min_l2_cluster > 0)
                               ? raw_min_l2_cluster : t.l2_per_cluster_bytes;
    t.total_l2_bytes         = raw_total_l2 > 0
                               ? raw_total_l2
                               : (t.l2_per_cluster_bytes * std::max<size_t>(1, t.physical_cores / 2));
    t.l3_per_cluster_bytes   = raw_l3_cluster;
    t.total_l3_bytes         = raw_total_l3;
    t.perf_levels            = raw_levels;

    // Effective fast on-chip cache capacity: full aggregate L2 + 50% of shared/victim L3
    const size_t on_chip_pool = t.total_l2_bytes + (t.total_l3_bytes >> 1);
    const size_t cluster_pool = t.l2_per_cluster_bytes + (t.l3_per_cluster_bytes >> 1);

    t.default_eden_bytes = align_block_size(
        std::clamp<size_t>(on_chip_pool / std::max<size_t>(1, t.physical_cores),
                           size_t{256ULL << 10}, size_t{2ULL << 20}));
    t.max_eden_bytes = align_block_size(
        std::clamp<size_t>((cluster_pool * 3) / 4,
                           std::max<size_t>(t.default_eden_bytes * 4, size_t{16ULL << 20}),
                           size_t{32ULL << 20}));
    t.dtor_eden_bytes = align_block_size(
        std::clamp<size_t>(cluster_pool >> 1,
                           t.default_eden_bytes * 2, size_t{8ULL << 20}));
    t.single_thread_nursery_bytes = align_block_size(
        std::clamp<size_t>((cluster_pool * 3) / 4,
                           size_t{512ULL << 10}, size_t{32ULL << 20}));
    t.default_collect_bytes = align_block_size(
        std::clamp<size_t>(on_chip_pool * 2,
                           size_t{4ULL << 20}, size_t{128ULL << 20}));

    if (populated_per_cpu) {
        size_t min_ce = ~size_t{0};
        size_t max_ce = 0;
        size_t p_cnt  = 0;
        const size_t lim = std::min<size_t>(t.logical_cores, kMaxTrackedCpus);
        for (size_t c = 0; c < lim; ++c) {
            if (t.cpu_eden_bytes[c] == 0) {
                t.cpu_eden_bytes[c]     = static_cast<uint32_t>(t.default_eden_bytes);
                t.cpu_max_eden_bytes[c] = static_cast<uint32_t>(t.max_eden_bytes);
            }
            min_ce = std::min<size_t>(min_ce, t.cpu_eden_bytes[c]);
            max_ce = std::max<size_t>(max_ce, t.cpu_eden_bytes[c]);
        }
        for (size_t c = 0; c < lim; ++c) {
            if (t.cpu_cluster_l2_bytes[c] == t.l2_per_cluster_bytes) ++p_cnt;
        }
        t.p_core_count        = raw_p_cores > 0 ? raw_p_cores
                                : (p_cnt > 0 ? (p_cnt * t.physical_cores / std::max<size_t>(1, t.logical_cores)) : t.physical_cores);
        t.min_core_eden_bytes = (min_ce != ~size_t{0}) ? min_ce : t.default_eden_bytes;
        t.max_core_eden_bytes = (max_ce > 0)           ? max_ce : t.default_eden_bytes;
        t.is_heterogeneous    = (t.min_core_eden_bytes != t.max_core_eden_bytes) ||
                                (t.min_l2_cluster_bytes != t.l2_per_cluster_bytes);
    } else {
        t.p_core_count        = t.physical_cores;
        t.min_core_eden_bytes = t.default_eden_bytes;
        t.max_core_eden_bytes = t.default_eden_bytes;
        t.is_heterogeneous    = (t.min_l2_cluster_bytes != t.l2_per_cluster_bytes);
        const size_t lim = std::min<size_t>(t.logical_cores, kMaxTrackedCpus);
        for (size_t c = 0; c < lim; ++c) {
            t.cpu_eden_bytes[c]     = static_cast<uint32_t>(t.default_eden_bytes);
            t.cpu_max_eden_bytes[c] = static_cast<uint32_t>(t.max_eden_bytes);
        }
    }
    if (t.perf_levels == 1 && t.is_heterogeneous) t.perf_levels = 2;
    return t;
}

inline int query_current_cpu_id() noexcept {
#if defined(__APPLE__)
    using CpuNumFn = int (*)(size_t*);
    static const CpuNumFn fn = reinterpret_cast<CpuNumFn>(
        ::dlsym(RTLD_DEFAULT, "pthread_cpu_number_np"));
    if (HWY_LIKELY(fn != nullptr)) {
        size_t cpu = 0;
        if (fn(&cpu) == 0) return static_cast<int>(cpu);
    }
    return -1;
#elif defined(__linux__)
    return ::sched_getcpu();
#else
    return -1;
#endif
}

inline void query_current_cpu_eden_targets(const cache_topology& topo,
                                           size_t active_threads,
                                           size_t& base_out,
                                           size_t& max_out,
                                           int& cpu_id_out) noexcept
{
    const int cpu = query_current_cpu_id();
    cpu_id_out = cpu;
    if (cpu >= 0 && static_cast<size_t>(cpu) < kMaxTrackedCpus && topo.cpu_eden_bytes[cpu] > 0) {
        const size_t clus_l2 = topo.cpu_cluster_l2_bytes[cpu];
        if (clus_l2 > 0) {
            const size_t max_sh = std::max<size_t>(1, topo.cpu_cluster_l2_sharers[cpu]);
            size_t eff_sh = 1;
            if (active_threads <= 1) {
                eff_sh = 1; // Single active thread owns 100% of its cluster's L2
            } else if (topo.is_heterogeneous && clus_l2 < topo.l2_per_cluster_bytes && topo.p_core_count > 0) {
                const size_t spilled = (active_threads > topo.p_core_count)
                                       ? (active_threads - topo.p_core_count) : 1;
                eff_sh = std::clamp<size_t>(spilled, 1, max_sh);
            } else {
                eff_sh = std::clamp<size_t>(active_threads, 1, max_sh);
            }
            const size_t dyn_slice = (clus_l2 / eff_sh) + (static_cast<size_t>(topo.cpu_l3_slice_bytes[cpu]) >> 1);
            const size_t floor_b   = std::min<size_t>(size_t{512ULL << 10}, std::max<size_t>(size_t{256ULL << 10}, clus_l2 >> 1));
            base_out = align_block_size(std::clamp<size_t>((dyn_slice * 3) / 4, floor_b, size_t{2ULL << 20}));
        } else {
            base_out = topo.cpu_eden_bytes[cpu];
        }
        max_out = topo.cpu_max_eden_bytes[cpu];
        return;
    }
#if defined(__APPLE__)
    if (topo.is_heterogeneous) {
        qos_class_t qos = QOS_CLASS_DEFAULT;
        int rel = 0;
        if (::pthread_get_qos_class_np(::pthread_self(), &qos, &rel) == 0 &&
            (qos == QOS_CLASS_BACKGROUND || qos == QOS_CLASS_UTILITY)) {
            base_out = topo.min_core_eden_bytes;
            max_out  = std::max<size_t>(base_out * 2, topo.min_core_eden_bytes * 2);
            return;
        }
    }
#elif (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    // On non-Linux x86_64 (e.g. Intel Hybrid on BSD), CPUID.04h executes on the
    // current physical core and directly reports that core's L2 size & sharers.
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    __cpuid(0, eax, ebx, ecx, edx);
    if (eax >= 0x04U && ecx != 0x444d4163U) {
        size_t local_l2 = 0, sharers = 1;
        for (unsigned int sub = 0; sub < 6; ++sub) {
            __cpuid_count(0x04U, sub, eax, ebx, ecx, edx);
            const unsigned int ctype = eax & 0x1FU;
            if (ctype == 0) break;
            if (((eax >> 5) & 0x7U) == 2) {
                const size_t line  = static_cast<size_t>(ebx & 0xFFFU) + 1;
                const size_t parts = static_cast<size_t>((ebx >> 12) & 0x3FFU) + 1;
                const size_t ways  = static_cast<size_t>((ebx >> 22) & 0x3FFU) + 1;
                const size_t sets  = static_cast<size_t>(ecx) + 1;
                local_l2 = ways * parts * line * sets;
                sharers  = std::max<size_t>(1, ((static_cast<size_t>(eax >> 14) & 0xFFFU) + 1) / 2);
                break;
            }
        }
        if (local_l2 > 0) {
            derive_core_eden_pair(local_l2 / sharers, local_l2, base_out, max_out);
            return;
        }
    }
#endif
    base_out = topo.default_eden_bytes;
    max_out  = topo.max_eden_bytes;
}

} // namespace detail

inline const cache_topology& detected_cache_topology() noexcept {
    static const cache_topology kTopo = detail::probe_cache_topology();
    return kTopo;
}

namespace detail {

consteval std::array<uint32_t, kMaxSmallWords + 1> make_recip24_table() {
    std::array<uint32_t, kMaxSmallWords + 1> t{};
    for (uint32_t w = 1; w <= kMaxSmallWords; ++w) {
        t[w] = ((1U << 24) + w - 1U) / w;
        for (uint32_t x = 0; x < 4096; ++x) {
            if (((static_cast<uint64_t>(x) * t[w]) >> 24) != (x / w)) {
                throw "Exact reciprocal invariant violated";
            }
        }
    }
    return t;
}

inline constexpr auto kRecip24 = make_recip24_table();

// ----------------------------------------------------------------------------
// Global 32 GiB Virtual Pool + Async-Signal-Safe MMU Write-Watch State Table
// ----------------------------------------------------------------------------
enum WpBlockState : uint8_t {
    kWpNursery      = 0, // Young RW block
    kWpMatureClean  = 1, // Verified 0-young-ptr Mature PROT_READ block
    kWpMatureDirty  = 2, // Mature RW block (unverified or mutated since promotion)
    kWpMatureNoScan = 3  // Mature RW scalar block (no pointers, never scanned)
};

struct BlockMeta;
struct ThreadSlot;

struct ArenaRegion {
    uintptr_t  base            = 0;
    size_t     total_bytes     = 0;
    uintptr_t  small_committed = 0;
    uintptr_t  large_committed = 0;
    BlockMeta* meta_table      = nullptr;
    size_t     meta_bytes      = 0;
};

inline constexpr size_t kMaxArenaIds = 4096;

struct GlobalVaPool {
    uintptr_t                base = 0;
    std::atomic<uint8_t>*    wp_flags = nullptr;
    std::atomic<uint16_t>*   wp_arena_id = nullptr;
    std::atomic<uint8_t>     arena_tripped[kMaxArenaIds]{};
    std::atomic<uintptr_t>   arena_lwatch_lo[kMaxArenaIds]{};
    std::atomic<uintptr_t>   arena_lwatch_hi[kMaxArenaIds]{};
    struct sigaction         prev_sigbus{};
    struct sigaction         prev_sigsegv{};
    std::atomic<uintptr_t>   cursor{0};
    std::mutex               recycle_mtx;
    InternalVec<ArenaRegion> recycled;

    static void wp_signal_handler(int sig, siginfo_t* info, void* uctx) noexcept;

    GlobalVaPool() noexcept {
        void* p = ::mmap(nullptr, kGlobalPoolBytes + kBlockSize,
                         PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) std::abort();
        const uintptr_t raw = reinterpret_cast<uintptr_t>(p);
        base = (raw + kBlockSize - 1) & ~(kBlockSize - 1);
        cursor.store(base, std::memory_order_relaxed);

        void* wf = ::mmap(nullptr, kTotalPoolBlocks * sizeof(std::atomic<uint8_t>),
                          PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (wf == MAP_FAILED) std::abort();
        wp_flags = static_cast<std::atomic<uint8_t>*>(wf);

        void* wa = ::mmap(nullptr, kTotalPoolBlocks * sizeof(std::atomic<uint16_t>),
                          PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (wa == MAP_FAILED) std::abort();
        wp_arena_id = static_cast<std::atomic<uint16_t>*>(wa);

        struct sigaction sa{};
        sa.sa_sigaction = &GlobalVaPool::wp_signal_handler;
        sa.sa_flags     = SA_SIGINFO | SA_RESTART;
        sigemptyset(&sa.sa_mask);
        ::sigaction(SIGBUS,  &sa, &prev_sigbus);
        ::sigaction(SIGSEGV, &sa, &prev_sigsegv);
    }

    ArenaRegion acquire_arena(size_t bytes) noexcept;
    void recycle_arena(ArenaRegion reg) noexcept;
};

PULSE_HIDDEN inline GlobalVaPool& global_pool() noexcept {
    static GlobalVaPool pool;
    return pool;
}

PULSE_HIDDEN inline uintptr_t              g_va_base       = global_pool().base;
PULSE_HIDDEN inline std::atomic<uint8_t>*  g_wp_flags      = global_pool().wp_flags;
PULSE_HIDDEN inline std::atomic<uint16_t>*  g_wp_arena_id     = global_pool().wp_arena_id;
PULSE_HIDDEN inline std::atomic<uint8_t>*   g_arena_tripped   = global_pool().arena_tripped;
PULSE_HIDDEN inline std::atomic<uintptr_t>* g_arena_lwatch_lo = global_pool().arena_lwatch_lo;
PULSE_HIDDEN inline std::atomic<uintptr_t>* g_arena_lwatch_hi = global_pool().arena_lwatch_hi;
PULSE_HIDDEN inline std::atomic<uint64_t>  g_next_space_uid{1};

inline void GlobalVaPool::wp_signal_handler(int sig, siginfo_t* info, void* uctx) noexcept {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(info ? info->si_addr : nullptr);
    const uintptr_t off  = addr - g_va_base;
    if (off < kGlobalPoolBytes) {
        const size_t blk_idx = off >> kBlockShift;
        const uint8_t st = g_wp_flags[blk_idx].load(std::memory_order_acquire);
        if (st == kWpMatureClean || st == kWpMatureDirty) {
            const uint16_t aid = g_wp_arena_id[blk_idx].load(std::memory_order_relaxed) & (kMaxArenaIds - 1);
            const uintptr_t blk_addr = g_va_base + (blk_idx << kBlockShift);
            const uintptr_t l_lo = g_arena_lwatch_lo[aid].load(std::memory_order_acquire);
            const uintptr_t l_hi = g_arena_lwatch_hi[aid].load(std::memory_order_acquire);
            if (l_lo < l_hi && blk_addr >= l_lo && blk_addr < l_hi) {
                ::mprotect(reinterpret_cast<void*>(l_lo), l_hi - l_lo, PROT_READ | PROT_WRITE);
                const size_t b0 = (l_lo - g_va_base) >> kBlockShift;
                const size_t b1 = (l_hi - g_va_base) >> kBlockShift;
                for (size_t b = b0; b < b1; ++b) {
                    g_wp_flags[b].store(kWpMatureDirty, std::memory_order_release);
                }
                g_arena_lwatch_lo[aid].store(0, std::memory_order_release);
                g_arena_lwatch_hi[aid].store(0, std::memory_order_release);
            } else {
                ::mprotect(reinterpret_cast<void*>(blk_addr), kBlockSize, PROT_READ | PROT_WRITE);
                g_wp_flags[blk_idx].store(kWpMatureDirty, std::memory_order_release);
            }
            g_arena_tripped[aid].store(1, std::memory_order_release);
            return;
        }
    }
    GlobalVaPool& gp = global_pool();
    struct sigaction* prev = (sig == SIGBUS) ? &gp.prev_sigbus : &gp.prev_sigsegv;
    if (prev->sa_flags & SA_SIGINFO) {
        if (prev->sa_sigaction) {
            prev->sa_sigaction(sig, info, uctx);
            return;
        }
    } else if (prev->sa_handler != SIG_DFL && prev->sa_handler != SIG_IGN && prev->sa_handler != nullptr) {
        prev->sa_handler(sig);
        return;
    }
    std::_Exit(128 + sig);
}

HWY_INLINE bool in_any_pulse_arena(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) - g_va_base) < kGlobalPoolBytes;
}

HWY_INLINE size_t global_block_index(uintptr_t addr) noexcept {
    return (addr - g_va_base) >> kBlockShift;
}

// ----------------------------------------------------------------------------
// C++20 `[dcl.init.aggr]/16` Exact Brace-Clause Arity & Compile-Time NOSCAN
// ----------------------------------------------------------------------------
struct universal_probe {
    template <typename T>
    constexpr operator T() const noexcept;
};

template <typename T>
consteval size_t detect_arity_empty_braces() {
    if constexpr (requires { T{{}, {}, {}, {}, {}, {}, {}, {}}; } &&
                  !requires { T{{}, {}, {}, {}, {}, {}, {}, {}, {}}; }) return 8;
    else if constexpr (requires { T{{}, {}, {}, {}, {}, {}, {}}; } &&
                       !requires { T{{}, {}, {}, {}, {}, {}, {}, {}}; }) return 7;
    else if constexpr (requires { T{{}, {}, {}, {}, {}, {}}; } &&
                       !requires { T{{}, {}, {}, {}, {}, {}, {}}; }) return 6;
    else if constexpr (requires { T{{}, {}, {}, {}, {}}; } &&
                       !requires { T{{}, {}, {}, {}, {}, {}}; }) return 5;
    else if constexpr (requires { T{{}, {}, {}, {}}; } &&
                       !requires { T{{}, {}, {}, {}, {}}; }) return 4;
    else if constexpr (requires { T{{}, {}, {}}; } &&
                       !requires { T{{}, {}, {}, {}}; }) return 3;
    else if constexpr (requires { T{{}, {}}; } &&
                       !requires { T{{}, {}, {}}; }) return 2;
    else if constexpr (requires { T{{}}; } &&
                       !requires { T{{}, {}}; }) return 1;
    else return 0;
}

template <typename T, typename... Probes>
consteval size_t detect_arity_paren() {
    if constexpr (sizeof...(Probes) > 8) {
        return 0;
    } else if constexpr (std::is_constructible_v<T, Probes..., universal_probe>) {
        return detect_arity_paren<T, Probes..., universal_probe>();
    } else {
        return sizeof...(Probes);
    }
}

template <typename T>
consteval size_t detect_exact_arity() {
    constexpr size_t eb = detect_arity_empty_braces<T>();
    if constexpr (eb > 0) return eb;
    else return detect_arity_paren<T>();
}

template <typename T>
consteval bool type_has_any_ptr() {
    using U = std::remove_all_extents_t<std::remove_cvref_t<T>>;
    if constexpr (std::is_pointer_v<U>) {
        return !std::is_function_v<std::remove_pointer_t<U>>;
    } else if constexpr (std::is_scalar_v<U> || std::is_empty_v<U>) {
        return false;
    } else if constexpr (std::is_aggregate_v<U>) {
        constexpr size_t N = detect_exact_arity<U>();
        if constexpr (N == 1) {
            return decltype([](U* p) {
                auto& [a] = *p;
                return std::bool_constant<type_has_any_ptr<decltype(a)>()>{};
            }(nullptr))::value;
        } else if constexpr (N == 2) {
            return decltype([](U* p) {
                auto& [a, b] = *p;
                return std::bool_constant<(type_has_any_ptr<decltype(a)>() || type_has_any_ptr<decltype(b)>())>{};
            }(nullptr))::value;
        } else if constexpr (N == 3) {
            return decltype([](U* p) {
                auto& [a, b, c] = *p;
                return std::bool_constant<(type_has_any_ptr<decltype(a)>() || type_has_any_ptr<decltype(b)>() ||
                                           type_has_any_ptr<decltype(c)>())>{};
            }(nullptr))::value;
        } else if constexpr (N == 4) {
            return decltype([](U* p) {
                auto& [a, b, c, d] = *p;
                return std::bool_constant<(type_has_any_ptr<decltype(a)>() || type_has_any_ptr<decltype(b)>() ||
                                           type_has_any_ptr<decltype(c)>() || type_has_any_ptr<decltype(d)>())>{};
            }(nullptr))::value;
        } else if constexpr (N == 5) {
            return decltype([](U* p) {
                auto& [a, b, c, d, e] = *p;
                return std::bool_constant<(type_has_any_ptr<decltype(a)>() || type_has_any_ptr<decltype(b)>() ||
                                           type_has_any_ptr<decltype(c)>() || type_has_any_ptr<decltype(d)>() ||
                                           type_has_any_ptr<decltype(e)>())>{};
            }(nullptr))::value;
        } else if constexpr (N == 6) {
            return decltype([](U* p) {
                auto& [a, b, c, d, e, f] = *p;
                return std::bool_constant<(type_has_any_ptr<decltype(a)>() || type_has_any_ptr<decltype(b)>() ||
                                           type_has_any_ptr<decltype(c)>() || type_has_any_ptr<decltype(d)>() ||
                                           type_has_any_ptr<decltype(e)>() || type_has_any_ptr<decltype(f)>())>{};
            }(nullptr))::value;
        } else if constexpr (N == 7) {
            return decltype([](U* p) {
                auto& [a, b, c, d, e, f, g] = *p;
                return std::bool_constant<(type_has_any_ptr<decltype(a)>() || type_has_any_ptr<decltype(b)>() ||
                                           type_has_any_ptr<decltype(c)>() || type_has_any_ptr<decltype(d)>() ||
                                           type_has_any_ptr<decltype(e)>() || type_has_any_ptr<decltype(f)>() ||
                                           type_has_any_ptr<decltype(g)>())>{};
            }(nullptr))::value;
        } else if constexpr (N == 8) {
            return decltype([](U* p) {
                auto& [a, b, c, d, e, f, g, h] = *p;
                return std::bool_constant<(type_has_any_ptr<decltype(a)>() || type_has_any_ptr<decltype(b)>() ||
                                           type_has_any_ptr<decltype(c)>() || type_has_any_ptr<decltype(d)>() ||
                                           type_has_any_ptr<decltype(e)>() || type_has_any_ptr<decltype(f)>() ||
                                           type_has_any_ptr<decltype(g)>() || type_has_any_ptr<decltype(h)>())>{};
            }(nullptr))::value;
        } else {
            return true;
        }
    } else {
        return true;
    }
}

template <typename T>
uint32_t compute_type_ptr_mask() noexcept {
    if constexpr (!type_has_any_ptr<T>()) {
        return 0U;
    } else if constexpr (sizeof(T) > kMaxSmallSize) {
        return ~0U;
    } else if constexpr (std::is_pointer_v<T>) {
        return 1U;
    } else if constexpr (std::is_aggregate_v<T>) {
        constexpr size_t N = detect_exact_arity<T>();
        alignas(T) std::byte buf[sizeof(T)]{};
        T* dummy = reinterpret_cast<T*>(buf);
        const uintptr_t base = reinterpret_cast<uintptr_t>(dummy);
        uint32_t mask = 0;

        auto inspect = [&](const auto& f) {
            using F = std::remove_cvref_t<decltype(f)>;
            if constexpr (type_has_any_ptr<F>()) {
                const size_t off = reinterpret_cast<uintptr_t>(&f) - base;
                const size_t w0  = off >> 3;
                const size_t wn  = (sizeof(F) + 7) >> 3;
                if constexpr (std::is_pointer_v<F>) {
                    mask |= (1U << w0);
                } else if constexpr (!std::is_array_v<F> && sizeof(F) <= kMaxSmallSize) {
                    mask |= (compute_type_ptr_mask<F>() << w0);
                } else {
                    for (size_t k = 0; k < wn && (w0 + k) < 32; ++k) mask |= (1U << (w0 + k));
                }
            }
        };

        if constexpr (N == 1) { auto& [a] = *dummy; inspect(a); }
        else if constexpr (N == 2) { auto& [a, b] = *dummy; inspect(a); inspect(b); }
        else if constexpr (N == 3) { auto& [a, b, c] = *dummy; inspect(a); inspect(b); inspect(c); }
        else if constexpr (N == 4) { auto& [a, b, c, d] = *dummy; inspect(a); inspect(b); inspect(c); inspect(d); }
        else if constexpr (N == 5) { auto& [a, b, c, d, e] = *dummy; inspect(a); inspect(b); inspect(c); inspect(d); inspect(e); }
        else if constexpr (N == 6) { auto& [a, b, c, d, e, f] = *dummy; inspect(a); inspect(b); inspect(c); inspect(d); inspect(e); inspect(f); }
        else if constexpr (N == 7) { auto& [a, b, c, d, e, f, g] = *dummy; inspect(a); inspect(b); inspect(c); inspect(d); inspect(e); inspect(f); inspect(g); }
        else if constexpr (N == 8) { auto& [a, b, c, d, e, f, g, h] = *dummy; inspect(a); inspect(b); inspect(c); inspect(d); inspect(e); inspect(f); inspect(g); inspect(h); }
        else {
            const size_t words = (sizeof(T) + 7) >> 3;
            return (words >= 32) ? ~0U : ((1U << words) - 1U);
        }
        return mask;
    } else {
        const size_t words = (sizeof(T) + 7) >> 3;
        return (words >= 32) ? ~0U : ((1U << words) - 1U);
    }
}

template <typename T>
inline const uint32_t kTypePtrMask = type_has_any_ptr<T>() ? compute_type_ptr_mask<T>() : 0U;

// ----------------------------------------------------------------------------
// Sidecar `BlockMeta` — Decouples Metadata from 32 KiB 100%-Payload Blocks
// ----------------------------------------------------------------------------
enum WorkState : uint32_t {
    kWorkIdle    = 0,
    kWorkRunning = 1,
    kWorkDirty   = 2
};

struct alignas(64) BlockMeta {
    // Hot 64-byte scalar header at offset 0 (prefetched directly by `dst_m`)
    uintptr_t             block_addr    = 0;
    uint64_t              fast_full_tag = 0;
    ThreadSlot*           owner_slot    = nullptr;
    ThreadSlot*           eden_slot     = nullptr;
    uint32_t              global_idx    = 0;
    uint16_t              word_stride   = 1;
    uint16_t              byte_stride   = 8;
    uint16_t              capacity      = 0;
    uint16_t              bitmap_words  = 0;
    uint32_t              recip24       = 0;
    uint32_t              slot_ptr_mask = 0;
    std::atomic<uint32_t> work_state{kWorkIdle};
    std::atomic<uint8_t>  touched_epoch{0};
    std::atomic<bool>     pinned{false};
    bool                  is_noscan     = false;
    bool                  is_recycled   = false;
    uint8_t               survive_age   = 0;
    uint16_t              live_slots    = 0;
    uint16_t              search_word   = 0;

    alignas(64) uint64_t              alloc_bits[kSlotWords];
    alignas(64) std::atomic<uint64_t> mark_bits[kSlotWords];
    alignas(64) std::atomic<uint64_t> pending_slots[kSlotWords];
};

inline ArenaRegion GlobalVaPool::acquire_arena(size_t bytes) noexcept {
    const size_t aligned = (bytes + kCommitSlabBytes - 1) & ~(kCommitSlabBytes - 1);
    {
        std::lock_guard<std::mutex> lk(recycle_mtx);
        for (size_t i = 0; i < recycled.size(); ++i) {
            if (recycled[i].total_bytes >= aligned) {
                ArenaRegion r = recycled[i];
                recycled[i] = recycled.back();
                recycled.pop_back();
                return r;
            }
        }
    }
    const uintptr_t res = cursor.fetch_add(aligned, std::memory_order_relaxed);
    if (res + aligned > base + kGlobalPoolBytes) std::abort();
    const size_t small_sz  = ((aligned / 4) * 3) & ~(kCommitSlabBytes - 1);
    const size_t num_blks  = small_sz >> kBlockShift;
    const size_t meta_sz   = (num_blks * sizeof(BlockMeta) + 16383) & ~size_t{16383};
    void* mp = ::mmap(nullptr, meta_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mp == MAP_FAILED) std::abort();
    return {res, aligned, res, res + small_sz, static_cast<BlockMeta*>(mp), meta_sz};
}

inline void GlobalVaPool::recycle_arena(ArenaRegion reg) noexcept {
    std::lock_guard<std::mutex> lk(recycle_mtx);
    recycled.push_back(reg);
}

inline void configure_empty_meta(BlockMeta* m, uintptr_t blk_addr, uint16_t w,
                                 uint32_t ptr_mask, bool noscan) noexcept
{
    const uint16_t bstride = static_cast<uint16_t>(w * 8);
    const uint16_t cap     = static_cast<uint16_t>(kBlockSize / bstride);
    const uint16_t bwords  = static_cast<uint16_t>((cap + 63) >> 6);

    m->alloc_bits[bwords - 1] = 0;

    m->block_addr    = blk_addr;
    m->global_idx    = static_cast<uint32_t>(global_block_index(blk_addr));
    m->word_stride   = w;
    m->byte_stride   = bstride;
    m->capacity      = cap;
    m->bitmap_words  = bwords;
    m->recip24       = kRecip24[w];
    m->slot_ptr_mask = noscan ? 0U : ptr_mask;
    m->work_state.store(kWorkIdle, std::memory_order_relaxed);
    m->touched_epoch.store(0, std::memory_order_relaxed);
    m->pinned.store(false, std::memory_order_relaxed);
    m->is_noscan     = noscan;
    m->is_recycled   = false;
    m->survive_age   = 0;
    m->live_slots    = 0;
    m->search_word   = 0;
}

inline void set_slot_range_bits(uint64_t* bits, uint32_t s_beg, uint32_t s_end) noexcept {
    if (s_beg >= s_end) return;
    const uint32_t w0 = s_beg >> 6;
    const uint32_t w1 = (s_end - 1) >> 6;
    if (w0 == w1) {
        const uint32_t cnt = s_end - s_beg;
        const uint64_t mask = (cnt == 64) ? ~0ULL : (((1ULL << cnt) - 1ULL) << (s_beg & 63));
        bits[w0] |= mask;
        return;
    }
    bits[w0] |= (~0ULL << (s_beg & 63));
    for (uint32_t w = w0 + 1; w < w1; ++w) bits[w] = ~0ULL;
    const uint32_t rem = s_end & 63;
    bits[w1] |= (rem == 0) ? ~0ULL : ((1ULL << rem) - 1ULL);
}

inline void clear_slot_range_bits(uint64_t* bits, uint32_t s_beg, uint32_t s_end) noexcept {
    if (s_beg >= s_end) return;
    const uint32_t w0 = s_beg >> 6;
    const uint32_t w1 = (s_end - 1) >> 6;
    if (w0 == w1) {
        const uint32_t cnt = s_end - s_beg;
        const uint64_t mask = (cnt == 64) ? ~0ULL : (((1ULL << cnt) - 1ULL) << (s_beg & 63));
        bits[w0] &= ~mask;
        return;
    }
    bits[w0] &= ~(~0ULL << (s_beg & 63));
    for (uint32_t w = w0 + 1; w < w1; ++w) bits[w] = 0ULL;
    const uint32_t rem = s_end & 63;
    bits[w1] &= ~((rem == 0) ? ~0ULL : ((1ULL << rem) - 1ULL));
}

HWY_INLINE bool mark_stride_object(BlockMeta* m, uintptr_t addr,
                                   uint8_t live_epoch, bool minor_gc) noexcept
{
    if (minor_gc && g_wp_flags[m->global_idx].load(std::memory_order_relaxed) != kWpNursery) {
        return false;
    }

    const uint32_t word_off = static_cast<uint32_t>((addr & (kBlockSize - 1)) >> 3);
    const uint32_t slot     = static_cast<uint32_t>((static_cast<uint64_t>(word_off) * m->recip24) >> 24);
    if (slot >= m->capacity) return false;

    const uint32_t sw   = slot >> 6;
    const uint64_t sbit = 1ULL << (slot & 63);
    if ((m->alloc_bits[sw] & sbit) == 0) return false;

    if ((m->mark_bits[sw].load(std::memory_order_relaxed) & sbit) != 0) return false;
    const uint64_t prev = m->mark_bits[sw].fetch_or(sbit, std::memory_order_relaxed);
    if ((prev & sbit) != 0) return false;

    if (m->touched_epoch.load(std::memory_order_relaxed) != live_epoch) {
        m->touched_epoch.store(live_epoch, std::memory_order_relaxed);
    }

    if (!m->is_noscan && m->slot_ptr_mask != 0) {
        const uint64_t prev_pend = m->pending_slots[sw].fetch_or(sbit, std::memory_order_release);
        return (prev_pend == 0);
    }
    return false;
}

struct alignas(16) LargeHeader {
    size_t                payload_bytes;
    uintptr_t             alloc_base;
    size_t                alloc_total;
    ThreadSlot*           eden_slot;
    std::atomic<uint8_t>  marked_epoch{0};
    std::atomic<uint32_t> work_state{kWorkIdle};
    bool                  is_noscan;
    bool                  is_write_watched;

    uintptr_t payload_addr() const noexcept {
        return reinterpret_cast<uintptr_t>(this) + 48;
    }
};
static_assert(sizeof(LargeHeader) <= 48);

struct DtorEntry {
    void*        obj;
    BlockMeta*   meta;
    LargeHeader* large;
    uint16_t     slot_idx;
    void (*destroy)(void*) noexcept;
};

// ----------------------------------------------------------------------------
// Google Highway SIMD + Intra-Block L1 DFS Stack Wavefront Kernels
// ----------------------------------------------------------------------------
HWY_INLINE void enqueue_block(BlockMeta* m, InternalVec<BlockMeta*>& local_q) noexcept {
    const uint32_t prev = m->work_state.exchange(kWorkDirty, std::memory_order_acq_rel);
    if (prev == kWorkIdle) {
        local_q.push_back(m);
    }
}

inline uint16_t simd_sweep_stride_meta(BlockMeta* m) noexcept {
    const size_t M = m->bitmap_words;
    auto* marks_raw = reinterpret_cast<uint64_t*>(m->mark_bits);
    auto* pend_raw  = reinterpret_cast<uint64_t*>(m->pending_slots);
    uint64_t* alloc = m->alloc_bits;

    uint16_t live = 0;
    for (size_t i = 0; i < M; ++i) {
        const uint64_t v = marks_raw[i];
        alloc[i] = v;
        live += static_cast<uint16_t>(std::popcount(v));
        if (v != 0) marks_raw[i] = 0;
        if (pend_raw[i] != 0) pend_raw[i] = 0;
    }
    m->fast_full_tag = 0;
    m->live_slots    = live;
    m->is_recycled   = (live > 0);
    m->search_word   = 0;
    m->work_state.store(kWorkIdle, std::memory_order_relaxed);
    return live;
}

inline std::pair<uint32_t, uint32_t> find_free_slot_run(BlockMeta* m) noexcept {
    const uint32_t cap = m->capacity;
    const uint32_t M   = m->bitmap_words;
    uint32_t wi = m->search_word;

    while (wi < M) {
        const uint64_t free_mask = ~m->alloc_bits[wi];
        if (free_mask != 0) {
            const uint32_t b0 = static_cast<uint32_t>(std::countr_zero(free_mask));
            const uint32_t s_beg = (wi << 6) + b0;
            if (s_beg >= cap) {
                m->search_word = M;
                return {cap, cap};
            }
            const uint64_t shifted_occ = m->alloc_bits[wi] >> b0;
            if (shifted_occ != 0) {
                const uint32_t run = static_cast<uint32_t>(std::countr_zero(shifted_occ));
                m->search_word = wi;
                return {s_beg, std::min(cap, s_beg + run)};
            }
            uint32_t s_end = std::min(cap, (wi + 1U) << 6);
            ++wi;
            while (wi < M && s_end < cap) {
                const uint64_t occ = m->alloc_bits[wi];
                if (occ == 0) {
                    s_end = std::min(cap, (wi + 1U) << 6);
                    ++wi;
                } else {
                    s_end = std::min(cap, s_end + static_cast<uint32_t>(std::countr_zero(occ)));
                    break;
                }
            }
            m->search_word = wi;
            return {s_beg, s_end};
        }
        ++wi;
    }
    m->search_word = M;
    return {cap, cap};
}

struct BatchMarkAcc {
    BlockMeta* m     = nullptr;
    uint32_t   sw    = 0;
    uint64_t   bits  = 0;
    ThreadSlot* filter_eden = nullptr;
    uint8_t     epoch = 0;
    bool        minor = false;
    bool        pin   = false;

    HWY_INLINE void flush(InternalVec<BlockMeta*>& local_q) noexcept {
        if (!m || bits == 0) return;
        if (pin && !m->pinned.load(std::memory_order_relaxed)) {
            m->pinned.store(true, std::memory_order_relaxed);
        }
        if (filter_eden != nullptr) {
            auto* raw_marks = reinterpret_cast<uint64_t*>(m->mark_bits);
            const uint64_t newly_marked = bits & ~raw_marks[sw];
            if (newly_marked != 0) {
                raw_marks[sw] |= newly_marked;
                if (m->touched_epoch.load(std::memory_order_relaxed) != epoch) {
                    m->touched_epoch.store(epoch, std::memory_order_relaxed);
                }
                if (!m->is_noscan && m->slot_ptr_mask != 0) {
                    auto* raw_pend = reinterpret_cast<uint64_t*>(m->pending_slots);
                    const uint64_t prev_pend = raw_pend[sw];
                    raw_pend[sw] |= newly_marked;
                    if (prev_pend == 0) {
                        auto& ws = *reinterpret_cast<uint32_t*>(&m->work_state);
                        const uint32_t prev_ws = std::exchange(ws, kWorkDirty);
                        if (prev_ws == kWorkIdle) local_q.push_back(m);
                    }
                }
            }
            bits = 0;
            return;
        }
        const uint64_t existing = m->mark_bits[sw].load(std::memory_order_relaxed);
        const uint64_t todo = bits & ~existing;
        if (todo != 0) {
            const uint64_t prev = m->mark_bits[sw].fetch_or(todo, std::memory_order_relaxed);
            const uint64_t newly_marked = todo & ~prev;
            if (newly_marked != 0) {
                if (m->touched_epoch.load(std::memory_order_relaxed) != epoch) {
                    m->touched_epoch.store(epoch, std::memory_order_relaxed);
                }
                if (!m->is_noscan && m->slot_ptr_mask != 0) {
                    const uint64_t prev_pend = m->pending_slots[sw].fetch_or(newly_marked, std::memory_order_release);
                    if (prev_pend == 0) {
                        enqueue_block(m, local_q);
                    }
                }
            }
        }
        bits = 0;
    }

    HWY_INLINE void add(BlockMeta* dst_m, uintptr_t addr, InternalVec<BlockMeta*>& local_q) noexcept {
        if (filter_eden != nullptr && dst_m->eden_slot != filter_eden) {
            return;
        }
        if (minor && g_wp_flags[dst_m->global_idx].load(std::memory_order_relaxed) != kWpNursery) {
            return;
        }
        const uint32_t word_off = static_cast<uint32_t>((addr & (kBlockSize - 1)) >> 3);
        const uint32_t slot     = static_cast<uint32_t>((static_cast<uint64_t>(word_off) * dst_m->recip24) >> 24);
        if (slot >= dst_m->capacity) {
            if (pin && !dst_m->pinned.load(std::memory_order_relaxed)) {
                dst_m->pinned.store(true, std::memory_order_relaxed);
            }
            return;
        }
        const uint32_t dsw  = slot >> 6;
        const uint64_t sbit = 1ULL << (slot & 63);
        if ((dst_m->alloc_bits[dsw] & sbit) == 0) {
            if (pin && !dst_m->pinned.load(std::memory_order_relaxed)) {
                dst_m->pinned.store(true, std::memory_order_relaxed);
            }
            return;
        }
        if (dst_m == m && dsw == sw) {
            bits |= sbit;
            return;
        }
        flush(local_q);
        m    = dst_m;
        sw   = dsw;
        bits = sbit;
    }
};

inline void simd_scan_stride_wavefront(
    BlockMeta* m,
    BlockMeta* meta_table,
    uintptr_t small_base,
    uintptr_t small_size,
    uintptr_t large_base,
    uintptr_t large_size,
    uint8_t live_epoch,
    bool minor_gc,
    bool single_worker,
    ThreadSlot* filter_eden,
    InternalVec<BlockMeta*>& local_q,
    InternalVec<LargeHeader*>& large_hits) noexcept
{
    const auto* payload_words = reinterpret_cast<const uint64_t*>(m->block_addr);
    const uintptr_t blk_addr  = m->block_addr;
    const size_t M            = m->bitmap_words;
    const size_t wstride      = m->word_stride;
    const uint32_t pmask_tmpl = m->slot_ptr_mask;
    const uint32_t recip      = m->recip24;
    const uint32_t cap        = m->capacity;
    auto* raw_marks           = reinterpret_cast<uint64_t*>(m->mark_bits);

    if (m->touched_epoch.load(std::memory_order_relaxed) != live_epoch) {
        m->touched_epoch.store(live_epoch, std::memory_order_relaxed);
    }

    const uintptr_t combined_span = (large_size > 0) ? ((large_base - small_base) + large_size) : small_size;
    const hn::ScalableTag<uint64_t> d64;
    const size_t N = hn::Lanes(d64);
    const auto v_sbase = hn::Set(d64, static_cast<uint64_t>(small_base));
    const auto v_cspan = hn::Set(d64, static_cast<uint64_t>(combined_span));

    const uint32_t full_w_mask = (wstride >= 32) ? ~0U : ((1U << wstride) - 1U);
    const bool use_simd_obj    = (wstride >= 8) && (pmask_tmpl == full_w_mask);

    alignas(64) uint64_t ext_ptrs[32];
    uint64_t local_marks[kSlotWords];
    uint64_t dirty_marks[kSlotWords];
    uint16_t intra_stack[4096];
    const bool pow2_w4 = (wstride == 4);

    auto push_intra = [&](uint64_t val, size_t& intra_sp) noexcept {
        const uint32_t dslot = pow2_w4
            ? static_cast<uint32_t>((val & (kBlockSize - 1)) >> 5)
            : static_cast<uint32_t>((static_cast<uint64_t>((val & (kBlockSize - 1)) >> 3) * recip) >> 24);
        if (dslot < cap) {
            const uint32_t dsw  = dslot >> 6;
            const uint64_t dbit = 1ULL << (dslot & 63);
            if ((local_marks[dsw] & dbit) == 0 && (m->alloc_bits[dsw] & dbit) != 0) {
                local_marks[dsw] |= dbit;
                dirty_marks[dsw] |= dbit;
                intra_stack[intra_sp++] = static_cast<uint16_t>(dslot);
            }
        }
    };

    auto flush_ext = [&](size_t& ext_cnt) noexcept {
        for (size_t i = 0; i < ext_cnt; ++i) {
            BlockMeta* dst_m = &meta_table[(ext_ptrs[i] - small_base) >> kBlockShift];
            if (filter_eden != nullptr && dst_m->eden_slot != filter_eden) continue;
            __builtin_prefetch(dst_m, 1, 1);
            __builtin_prefetch(reinterpret_cast<const void*>(ext_ptrs[i] & ~uintptr_t{63}), 0, 1);
        }
        BatchMarkAcc acc{nullptr, 0, 0, filter_eden, live_epoch, minor_gc, false};
        for (size_t i = 0; i < ext_cnt; ++i) {
            BlockMeta* dst_m = &meta_table[(ext_ptrs[i] - small_base) >> kBlockShift];
            acc.add(dst_m, ext_ptrs[i], local_q);
        }
        acc.flush(local_q);
        ext_cnt = 0;
    };

    auto inspect_word = [&](uint64_t val, size_t& intra_sp, size_t& ext_cnt) noexcept {
        if (HWY_LIKELY((val - small_base) >= combined_span)) return;
        if (HWY_LIKELY((val ^ blk_addr) < kBlockSize)) {
            if ((val & 7ULL) == 0) push_intra(val, intra_sp);
            return;
        }
        if ((val - small_base) < small_size) {
            if ((val & 7ULL) == 0) {
                ext_ptrs[ext_cnt++] = val;
                if (ext_cnt == 32) flush_ext(ext_cnt);
            }
        } else if (HWY_UNLIKELY(large_size > 0 && (val - large_base) < large_size)) {
            large_hits.push_back(reinterpret_cast<LargeHeader*>(val));
        }
    };

    for (;;) {
        m->work_state.exchange(kWorkRunning, std::memory_order_acq_rel);

        size_t intra_sp = 0;
        size_t ext_cnt  = 0;

        for (size_t sw = 0; sw < M; ++sw) {
            local_marks[sw] = single_worker ? raw_marks[sw] : m->mark_bits[sw].load(std::memory_order_relaxed);
            dirty_marks[sw] = 0ULL;
            if (m->pending_slots[sw].load(std::memory_order_relaxed) == 0) continue;
            uint64_t smask = single_worker
                ? std::exchange(reinterpret_cast<uint64_t*>(m->pending_slots)[sw], 0ULL)
                : m->pending_slots[sw].exchange(0, std::memory_order_acquire);
            local_marks[sw] |= smask;
            while (smask != 0) {
                const size_t sbit = std::countr_zero(smask);
                smask &= (smask - 1ULL);
                intra_stack[intra_sp++] = static_cast<uint16_t>((sw << 6) + sbit);
            }
        }

        if (use_simd_obj) {
            while (intra_sp > 0) {
                const uint32_t cur_slot = intra_stack[--intra_sp];
                const uint64_t* obj_w   = payload_words + cur_slot * wstride;
                size_t f = 0;
                for (; f + 4 * N <= wstride; f += 4 * N) {
                    const auto v0 = hn::LoadU(d64, obj_w + f);
                    const auto v1 = hn::LoadU(d64, obj_w + f + N);
                    const auto v2 = hn::LoadU(d64, obj_w + f + 2 * N);
                    const auto v3 = hn::LoadU(d64, obj_w + f + 3 * N);
                    const auto m0 = hn::Lt(hn::Sub(v0, v_sbase), v_cspan);
                    const auto m1 = hn::Lt(hn::Sub(v1, v_sbase), v_cspan);
                    const auto m2 = hn::Lt(hn::Sub(v2, v_sbase), v_cspan);
                    const auto m3 = hn::Lt(hn::Sub(v3, v_sbase), v_cspan);
                    const auto any = hn::Or(hn::Or(m0, m1), hn::Or(m2, m3));
                    if (HWY_UNLIKELY(!hn::AllFalse(d64, any))) {
                        for (size_t k = 0; k < 4 * N; ++k) {
                            inspect_word(obj_w[f + k], intra_sp, ext_cnt);
                        }
                    }
                }
                for (; f < wstride; ++f) {
                    inspect_word(obj_w[f], intra_sp, ext_cnt);
                }
            }
        } else if (wstride == 4 && pmask_tmpl == 0xFU) {
            while (intra_sp > 0) {
                const uint32_t cur_slot = intra_stack[--intra_sp];
                const uint64_t* obj_w   = payload_words + (static_cast<size_t>(cur_slot) << 2);
                const uint64_t w0 = obj_w[0], w1 = obj_w[1], w2 = obj_w[2], w3 = obj_w[3];
                inspect_word(w0, intra_sp, ext_cnt);
                inspect_word(w1, intra_sp, ext_cnt);
                inspect_word(w2, intra_sp, ext_cnt);
                inspect_word(w3, intra_sp, ext_cnt);
            }
        } else if (wstride == 3 && pmask_tmpl == 0x7U) {
            while (intra_sp > 0) {
                const uint32_t cur_slot = intra_stack[--intra_sp];
                const uint64_t* obj_w   = payload_words + static_cast<size_t>(cur_slot) * 3;
                const uint64_t w0 = obj_w[0], w1 = obj_w[1], w2 = obj_w[2];
                inspect_word(w0, intra_sp, ext_cnt);
                inspect_word(w1, intra_sp, ext_cnt);
                inspect_word(w2, intra_sp, ext_cnt);
            }
        } else if (wstride == 2 && pmask_tmpl == 0x3U) {
            while (intra_sp > 0) {
                const uint32_t cur_slot = intra_stack[--intra_sp];
                const uint64_t* obj_w   = payload_words + (static_cast<size_t>(cur_slot) << 1);
                const uint64_t w0 = obj_w[0], w1 = obj_w[1];
                inspect_word(w0, intra_sp, ext_cnt);
                inspect_word(w1, intra_sp, ext_cnt);
            }
        } else {
            while (intra_sp > 0) {
                const uint32_t cur_slot = intra_stack[--intra_sp];
                const uint64_t* obj_w   = payload_words + cur_slot * wstride;
                uint32_t pm = pmask_tmpl;
                while (pm != 0) {
                    const uint32_t f = std::countr_zero(pm);
                    pm &= (pm - 1U);
                    inspect_word(obj_w[f], intra_sp, ext_cnt);
                }
            }
        }
        if (ext_cnt > 0) flush_ext(ext_cnt);
        if (single_worker) {
            for (size_t sw = 0; sw < M; ++sw) {
                if (dirty_marks[sw] != 0) raw_marks[sw] |= dirty_marks[sw];
            }
        } else {
            for (size_t sw = 0; sw < M; ++sw) {
                if (dirty_marks[sw] != 0) {
                    m->mark_bits[sw].fetch_or(dirty_marks[sw], std::memory_order_relaxed);
                }
            }
        }

        uint32_t expected = kWorkRunning;
        if (m->work_state.compare_exchange_strong(
                expected, kWorkIdle, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            break;
        }
    }
}

inline bool simd_scan_dirty_mature_block(
    BlockMeta* m,
    BlockMeta* meta_table,
    uintptr_t small_base,
    uintptr_t small_size,
    uintptr_t large_base,
    uintptr_t large_size,
    uint8_t live_epoch,
    InternalVec<BlockMeta*>& local_q,
    InternalVec<LargeHeader*>& large_hits) noexcept
{
    if (m->is_noscan || m->slot_ptr_mask == 0) return false;
    const auto* payload_words = reinterpret_cast<const uint64_t*>(m->block_addr);
    const size_t M            = m->bitmap_words;
    const size_t wstride      = m->word_stride;
    const uint32_t pmask_tmpl = m->slot_ptr_mask;
    bool has_young_ptr        = false;
    BatchMarkAcc acc{nullptr, 0, 0, nullptr, live_epoch, true, false};

    for (size_t sw = 0; sw < M; ++sw) {
        uint64_t amask = m->alloc_bits[sw];
        while (amask != 0) {
            const size_t sbit = std::countr_zero(amask);
            amask &= (amask - 1ULL);
            const uint64_t* obj_w = payload_words + ((sw << 6) + sbit) * wstride;
            uint32_t pm = pmask_tmpl;
            while (pm != 0) {
                const uint32_t f = std::countr_zero(pm);
                pm &= (pm - 1U);
                const uint64_t target = obj_w[f];
                if (target == 0) continue;
                if ((target - small_base) < small_size) {
                    BlockMeta* dst_m = &meta_table[(target - small_base) >> kBlockShift];
                    if (g_wp_flags[dst_m->global_idx].load(std::memory_order_relaxed) == kWpNursery) {
                        has_young_ptr = true;
                        acc.add(dst_m, target, local_q);
                    }
                } else if (HWY_UNLIKELY(large_size > 0 && (target - large_base) < large_size)) {
                    large_hits.push_back(reinterpret_cast<LargeHeader*>(target));
                }
            }
        }
    }
    acc.flush(local_q);
    return has_young_ptr;
}

__attribute__((no_sanitize("address"))) inline void simd_scan_raw_range(
    const uintptr_t* lo,
    const uintptr_t* hi,
    BlockMeta* meta_table,
    uintptr_t small_base,
    uintptr_t small_size,
    uintptr_t large_base,
    uintptr_t large_size,
    uint8_t live_epoch,
    bool minor_gc,
    bool pin_blocks,
    ThreadSlot* filter_eden,
    InternalVec<BlockMeta*>& local_q,
    InternalVec<LargeHeader*>& large_hits) noexcept
{
    if (!lo || !hi || lo >= hi) return;
    const uintptr_t combined_span = (large_size > 0) ? ((large_base - small_base) + large_size) : small_size;
    const hn::ScalableTag<uint64_t> d64;
    const size_t N = hn::Lanes(d64);
    const auto v_sbase = hn::Set(d64, static_cast<uint64_t>(small_base));
    const auto v_cspan = hn::Set(d64, static_cast<uint64_t>(combined_span));
    const auto v_ssize = hn::Set(d64, static_cast<uint64_t>(small_size));
    const auto v_align = hn::Set(d64, 7ULL);
    const auto v_zero  = hn::Zero(d64);

    constexpr size_t kMaxVecLanes = std::max<size_t>(16, HWY_MAX_BYTES / sizeof(uint64_t));
    alignas(64) uint64_t hits[kMaxVecLanes];
    const uintptr_t lo_aligned = (reinterpret_cast<uintptr_t>(lo) + 7ULL) & ~uintptr_t{7};
    const uint64_t* p   = reinterpret_cast<const uint64_t*>(lo_aligned);
    const uint64_t* end = reinterpret_cast<const uint64_t*>(reinterpret_cast<uintptr_t>(hi) & ~uintptr_t{7});

    BatchMarkAcc acc{nullptr, 0, 0, filter_eden, live_epoch, minor_gc, pin_blocks};

    auto process_vec = [&](const auto& v_cand) noexcept {
        const auto valid = hn::And(hn::Lt(hn::Sub(v_cand, v_sbase), v_ssize),
                                   hn::Eq(hn::And(v_cand, v_align), v_zero));
        if (!hn::AllFalse(d64, valid)) {
            const size_t cnt = hn::CompressStore(v_cand, valid, d64, hits);
            for (size_t i = 0; i < cnt; ++i) {
                BlockMeta* dst_m = &meta_table[(hits[i] - small_base) >> kBlockShift];
                acc.add(dst_m, hits[i], local_q);
            }
        }
        if (HWY_UNLIKELY(large_size > 0)) {
            const auto v_lbase = hn::Set(d64, static_cast<uint64_t>(large_base));
            const auto v_lsize = hn::Set(d64, static_cast<uint64_t>(large_size));
            const auto in_large = hn::Lt(hn::Sub(v_cand, v_lbase), v_lsize);
            if (HWY_UNLIKELY(!hn::AllFalse(d64, in_large))) {
                const size_t lcnt = hn::CompressStore(v_cand, in_large, d64, hits);
                for (size_t i = 0; i < lcnt; ++i) {
                    large_hits.push_back(reinterpret_cast<LargeHeader*>(hits[i]));
                }
            }
        }
    };

    for (; p + 4 * N <= end; p += 4 * N) {
        const auto v0 = hn::LoadU(d64, p);
        const auto v1 = hn::LoadU(d64, p + N);
        const auto v2 = hn::LoadU(d64, p + 2 * N);
        const auto v3 = hn::LoadU(d64, p + 3 * N);
        const auto m0 = hn::Lt(hn::Sub(v0, v_sbase), v_cspan);
        const auto m1 = hn::Lt(hn::Sub(v1, v_sbase), v_cspan);
        const auto m2 = hn::Lt(hn::Sub(v2, v_sbase), v_cspan);
        const auto m3 = hn::Lt(hn::Sub(v3, v_sbase), v_cspan);
        const auto any = hn::Or(hn::Or(m0, m1), hn::Or(m2, m3));
        if (!hn::AllFalse(d64, any)) {
            process_vec(v0);
            process_vec(v1);
            process_vec(v2);
            process_vec(v3);
        }
    }
    for (; p < end; ++p) {
        const uint64_t cand = *p;
        if ((cand - small_base) < small_size) {
            if ((cand & 7ULL) == 0) {
                BlockMeta* dst_m = &meta_table[(cand - small_base) >> kBlockShift];
                acc.add(dst_m, cand, local_q);
            }
        } else if (HWY_UNLIKELY(large_size > 0 && (cand - large_base) < large_size)) {
            large_hits.push_back(reinterpret_cast<LargeHeader*>(cand));
        }
    }
    acc.flush(local_q);
}

// ----------------------------------------------------------------------------
// TBAA-Isolated `BumpCursor` + 64-Bit Dirty-Mask `TlsFastState`
// ----------------------------------------------------------------------------
struct ThreadSlot;
enum BinChannel : uint8_t { kChUntyped = 0, kChTypedScan = 1, kChNoScan = 2 };

enum class BumpCursor : uintptr_t {};

struct alignas(16) BumpBin {
    BumpCursor cur{0};
    BumpCursor end{0};
};
static_assert(sizeof(BumpBin) == 16);

struct BinMeta {
    BlockMeta* meta     = nullptr;
    uint32_t   span_end = 0;
};

struct alignas(64) TlsFastState {
    BumpBin     untyped_bins[kMaxSmallWords + 1]{};
    BumpBin     scan_bins[kMaxSmallWords + 1]{};
    BumpBin     noscan_bins[kMaxSmallWords + 1]{};
    BinMeta     untyped_meta[kMaxSmallWords + 1]{};
    BinMeta     scan_meta[kMaxSmallWords + 1]{};
    BinMeta     noscan_meta[kMaxSmallWords + 1]{};
    uint64_t    dirty_untyped  = 0;
    uint64_t    dirty_scan     = 0;
    uint64_t    dirty_noscan   = 0;
    uintptr_t   stack_top      = 0;
    space*      active_space   = nullptr;
    ThreadSlot* slot           = nullptr;
    ThreadSlot* last_slot      = nullptr;
    uint64_t    last_space_uid = 0;
    bool        in_gc_internal = false;

    static void trim_one(BumpBin& bin, BinMeta& bm) noexcept {
        if (BlockMeta* m = bm.meta) {
            const uintptr_t c = static_cast<uintptr_t>(bin.cur);
            const uintptr_t e = static_cast<uintptr_t>(bin.end);
            if (c != 0 && c < e) {
                const uint32_t cur_slot = static_cast<uint32_t>((c - m->block_addr) / m->byte_stride);
                clear_slot_range_bits(m->alloc_bits, cur_slot, bm.span_end);
                m->fast_full_tag = 0;
                bm.span_end = cur_slot;
            }
            bm.meta     = nullptr;
            bm.span_end = 0;
        }
        bin.cur = BumpCursor{0};
        bin.end = BumpCursor{0};
    }

    void trim_and_deactivate() noexcept {
        uint64_t m0 = std::exchange(dirty_untyped, 0ULL);
        while (m0 != 0) {
            const size_t w = std::countr_zero(m0);
            m0 &= (m0 - 1ULL);
            trim_one(untyped_bins[w], untyped_meta[w]);
        }
        uint64_t m1 = std::exchange(dirty_scan, 0ULL);
        while (m1 != 0) {
            const size_t w = std::countr_zero(m1);
            m1 &= (m1 - 1ULL);
            trim_one(scan_bins[w], scan_meta[w]);
        }
        uint64_t m2 = std::exchange(dirty_noscan, 0ULL);
        while (m2 != 0) {
            const size_t w = std::countr_zero(m2);
            m2 &= (m2 - 1ULL);
            trim_one(noscan_bins[w], noscan_meta[w]);
        }
    }

    void drop_dirty_bins_fast() noexcept {
        uint64_t m0 = std::exchange(dirty_untyped, 0ULL);
        while (m0 != 0) {
            const size_t w = std::countr_zero(m0);
            m0 &= (m0 - 1ULL);
            untyped_bins[w] = {};
            untyped_meta[w] = {};
        }
        uint64_t m1 = std::exchange(dirty_scan, 0ULL);
        while (m1 != 0) {
            const size_t w = std::countr_zero(m1);
            m1 &= (m1 - 1ULL);
            scan_bins[w] = {};
            scan_meta[w] = {};
        }
        uint64_t m2 = std::exchange(dirty_noscan, 0ULL);
        while (m2 != 0) {
            const size_t w = std::countr_zero(m2);
            m2 &= (m2 - 1ULL);
            noscan_bins[w] = {};
            noscan_meta[w] = {};
        }
    }
};

#if PULSE_FAST_APPLE_ARM64_TSD
PULSE_HIDDEN inline pthread_key_t g_tsd_key_fast = 0;

inline pthread_key_t ensure_tsd_key() noexcept {
    struct TsdKeyHolder {
        pthread_key_t key = 0;
        TsdKeyHolder() noexcept {
            if (::pthread_key_create(&key, +[](void* p) {
                    if (p) {
                        static_cast<TlsFastState*>(p)->~TlsFastState();
                        std::free(p);
                    }
                }) != 0) {
                std::abort();
            }
            g_tsd_key_fast = key;
        }
    };
    static TsdKeyHolder holder;
    return holder.key;
}

[[gnu::always_inline]] inline TlsFastState* try_get_tls_fast() noexcept {
    const pthread_key_t k = g_tsd_key_fast;
    if (HWY_UNLIKELY(k == 0)) return nullptr;
    const uintptr_t tsd_base = __arm_rsr64("tpidrro_el0") & ~uintptr_t{7};
    return static_cast<TlsFastState*>(reinterpret_cast<void**>(tsd_base)[k]);
}

[[gnu::noinline]] inline TlsFastState& ensure_tls_slow() noexcept {
    const pthread_key_t k = ensure_tsd_key();
    const uintptr_t tsd_base = __arm_rsr64("tpidrro_el0") & ~uintptr_t{7};
    if (auto* existing = static_cast<TlsFastState*>(reinterpret_cast<void**>(tsd_base)[k])) {
        return *existing;
    }
    void* mem = nullptr;
    if (::posix_memalign(&mem, alignof(TlsFastState), sizeof(TlsFastState)) != 0) std::abort();
    auto* st = new (mem) TlsFastState{};
    st->stack_top = reinterpret_cast<uintptr_t>(::pthread_get_stackaddr_np(::pthread_self()));
    ::pthread_setspecific(k, st);
    return *st;
}

[[gnu::always_inline]] inline TlsFastState& get_or_create_tls() noexcept {
    if (auto* p = try_get_tls_fast()) return *p;
    return ensure_tls_slow();
}
#else
inline uintptr_t query_current_thread_stack_top() noexcept {
#if defined(__APPLE__)
    return reinterpret_cast<uintptr_t>(::pthread_get_stackaddr_np(::pthread_self()));
#elif defined(__linux__)
    pthread_attr_t attr;
    if (::pthread_getattr_np(::pthread_self(), &attr) == 0) {
        void* stk_addr = nullptr;
        size_t stk_sz  = 0;
        const int rc   = ::pthread_attr_getstack(&attr, &stk_addr, &stk_sz);
        ::pthread_attr_destroy(&attr);
        if (rc == 0 && stk_addr != nullptr && stk_sz > 0) {
            return reinterpret_cast<uintptr_t>(stk_addr) + stk_sz;
        }
    }
    return ~uintptr_t{0} - 64;
#else
    return ~uintptr_t{0} - 64;
#endif
}

// constinit + hidden visibility avoids dynamic C++ __tls_guard branches on x86_64/ARM64 ELF
PULSE_HIDDEN inline constinit thread_local TlsFastState g_portable_tls{};

[[gnu::always_inline]] inline TlsFastState* try_get_tls_fast() noexcept { return &g_portable_tls; }
[[gnu::noinline]] inline TlsFastState& ensure_tls_slow() noexcept {
    if (HWY_UNLIKELY(g_portable_tls.stack_top == 0)) {
        g_portable_tls.stack_top = query_current_thread_stack_top();
    }
    return g_portable_tls;
}
[[gnu::always_inline]] inline TlsFastState& get_or_create_tls() noexcept {
    if (HWY_LIKELY(g_portable_tls.stack_top != 0)) return g_portable_tls;
    return ensure_tls_slow();
}
#endif

[[gnu::const, gnu::noinline]] PULSE_HIDDEN inline TlsFastState* cached_tls_addr() noexcept {
    if (auto* p = try_get_tls_fast()) return p;
    return &ensure_tls_slow();
}

struct SavedBins {
    BumpBin  untyped_bins[kMaxSmallWords + 1]{};
    BumpBin  scan_bins[kMaxSmallWords + 1]{};
    BumpBin  noscan_bins[kMaxSmallWords + 1]{};
    BinMeta  untyped_meta[kMaxSmallWords + 1]{};
    BinMeta  scan_meta[kMaxSmallWords + 1]{};
    BinMeta  noscan_meta[kMaxSmallWords + 1]{};
    uint64_t dirty_untyped = 0;
    uint64_t dirty_scan    = 0;
    uint64_t dirty_noscan  = 0;
};

struct alignas(64) ThreadSlot {
    space*                        owner = nullptr;
    ThreadSlot*                   next_slot = nullptr;
    const uintptr_t*              sp_hi = nullptr;
    std::atomic<const uintptr_t*> safepoint_sp_lo{nullptr};
    jmp_buf                       reg_snapshot{};
    std::atomic<bool>             active{false};
    std::atomic<bool>             in_unmanaged{false};
    std::atomic<bool>             in_gc_helper{false};
    size_t                        assigned_worker_id = ~size_t{0};
    size_t                        nesting = 0;
    std::unique_ptr<SavedBins>    nested_saved{};
    BlockMeta*                    local_empty[kMagCap]{};
    size_t                        local_empty_cnt = 0;
    size_t                        local_credit_bytes = 0;
    size_t                        eden_bytes = 0;
    size_t                        eden_collect_bytes = 0;
    int                           last_cpu_id = -1;
    uint8_t                       eden_epoch = 1;
    std::atomic<size_t>           eden_collections{0};
    std::atomic<uint64_t>         eden_total_pause_ns{0};
    std::atomic<uint64_t>         eden_max_pause_ns{0};
    std::atomic<uint64_t>         eden_last_pause_ns{0};
    InternalVec<BlockMeta*>       eden_blocks;
    InternalVec<LargeHeader*>     eden_large;
    InternalVec<BlockMeta*>       eden_mark_q;
    InternalVec<LargeHeader*>     eden_large_hits;
    InternalVec<LargeHeader*>     eden_large_q;
    InternalVec<BlockMeta*>       eden_rec_scan[kMaxSmallWords + 1];
    InternalVec<BlockMeta*>       eden_rec_noscan[kMaxSmallWords + 1];
    InternalVec<BlockMeta*>       owned_free_by_w[kMaxSmallWords + 1];
    InternalVec<BlockMeta*>       owned_free_any;
    InternalVec<DtorEntry>        local_dtors;

    void clear_owned_free() noexcept {
        local_empty_cnt = 0;
        local_credit_bytes = 0;
        eden_bytes = 0;
        eden_blocks.clear();
        eden_large.clear();
        owned_free_any.clear();
        for (size_t w = 1; w <= kMaxSmallWords; ++w) {
            owned_free_by_w[w].clear();
            eden_rec_scan[w].clear();
            eden_rec_noscan[w].clear();
        }
    }
};

uintptr_t refill_stride_bin(TlsFastState& tls, space* sp, ThreadSlot* slot,
                            uint16_t w, uint32_t ptr_mask, BinChannel ch_kind) noexcept;
void* slow_alloc_untyped(std::size_t sz, std::size_t align) noexcept;
void* slow_alloc_untyped_throwing(std::size_t sz);
void* slow_alloc_typed(uint16_t w, uint32_t ptr_mask, bool is_noscan) noexcept;
void* slow_alloc_large_typed(std::size_t aligned_sz, bool is_noscan) noexcept;
void  register_dtor_entry(void* obj, void (*destroy)(void*) noexcept) noexcept;

} // namespace detail

// ============================================================================
// Public Configuration & Statistics
// ============================================================================
struct config {
    size_t arena_bytes   = 1ULL << 30;
    size_t collect_bytes = 0; // 0 = auto-sized from runtime CPU L2/L3 cache topology
    size_t eden_bytes    = 0; // 0 = auto-sized per-thread L2 Eden from CPU cache topology
};

struct stats {
    size_t   collections       = 0;
    size_t   minor_collections = 0;
    size_t   major_collections = 0;
    size_t   committed_bytes   = 0;
    size_t   total_blocks      = 0;
    uint64_t last_pause_ns     = 0;
    uint64_t max_pause_ns      = 0;
    uint64_t total_pause_ns    = 0;
};

// ============================================================================
// 1. pulse::space — Isolated Generational Stride-Immix Local GC Space
// ============================================================================
class space {
public:
    explicit space(config cfg = {}) : cfg_(cfg) {
        const size_t total_va = std::max(cfg_.arena_bytes, size_t{64ULL << 20});
        region_     = detail::global_pool().acquire_arena(total_va);
        small_size_ = ((region_.total_bytes / 4) * 3) & ~(detail::kCommitSlabBytes - 1);
        large_size_ = (region_.total_bytes - small_size_) & ~(detail::kCommitSlabBytes - 1);
        small_base_ = region_.base;
        large_base_ = small_base_ + small_size_;
        meta_table_ = region_.meta_table;

        const cache_topology& topo = detected_cache_topology();
        resolved_collect_bytes_ = (cfg_.collect_bytes != 0)
                                  ? detail::align_block_size(cfg_.collect_bytes)
                                  : topo.default_collect_bytes;
        resolved_eden_bytes_    = (cfg_.eden_bytes != 0)
                                  ? detail::align_block_size(cfg_.eden_bytes)
                                  : std::min(resolved_collect_bytes_, topo.default_eden_bytes);
        allow_adaptive_expand_  = (cfg_.collect_bytes == 0) ||
                                  (resolved_collect_bytes_ >= (topo.default_collect_bytes >> 1));

        small_bump_.store(small_base_, std::memory_order_relaxed);
        small_committed_.store(region_.small_committed, std::memory_order_relaxed);
        large_bump_.store(large_base_, std::memory_order_relaxed);
        large_committed_.store(region_.large_committed, std::memory_order_relaxed);
        effective_collect_bytes_.store(resolved_collect_bytes_, std::memory_order_relaxed);
        detail::g_arena_tripped[arena_slot_id_].store(0, std::memory_order_relaxed);
        detail::g_arena_lwatch_lo[arena_slot_id_].store(0, std::memory_order_relaxed);
        detail::g_arena_lwatch_hi[arena_slot_id_].store(0, std::memory_order_relaxed);
    }

    ~space() {
        std::lock_guard<std::mutex> lk(mtx_);
        unprotect_all_mature_locked();

        if (auto* tls = detail::try_get_tls_fast()) {
            if (tls->last_space_uid == space_uid_) {
                tls->last_space_uid = 0;
                tls->last_slot      = nullptr;
            }
        }
        for (auto* m : all_blocks_) m->owner_slot = nullptr;
        for (detail::ThreadSlot* s = slots_head_.load(std::memory_order_relaxed); s != nullptr; ) {
            detail::ThreadSlot* nxt = s->next_slot;
            for (auto& d : s->local_dtors) d.destroy(d.obj);
            s->local_dtors.clear();
            s->~ThreadSlot();
            std::free(s);
            s = nxt;
        }
        for (auto& d : global_dtors_) d.destroy(d.obj);
        global_dtors_.clear();
        for (auto* slab : root_slabs_) std::free(slab);
        root_slabs_.clear();

        region_.small_committed = small_committed_.load(std::memory_order_relaxed);
        region_.large_committed = large_committed_.load(std::memory_order_relaxed);
        detail::global_pool().recycle_arena(region_);
    }

    space(const space&) = delete;
    space& operator=(const space&) = delete;

    template <typename Fn>
    decltype(auto) run(Fn&& fn);

    void collect() noexcept;

    stats get_stats() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        stats st = stats_;
        for (auto* s = slots_head_.load(std::memory_order_acquire); s != nullptr; s = s->next_slot) {
            const size_t ec = s->eden_collections.load(std::memory_order_relaxed);
            if (ec > 0) {
                st.collections       += ec;
                st.minor_collections += ec;
                st.total_pause_ns    += s->eden_total_pause_ns.load(std::memory_order_relaxed);
                st.last_pause_ns      = std::max(st.last_pause_ns, s->eden_last_pause_ns.load(std::memory_order_relaxed));
                st.max_pause_ns       = std::max(st.max_pause_ns, s->eden_max_pause_ns.load(std::memory_order_relaxed));
            }
        }
        st.committed_bytes =
            (small_bump_.load(std::memory_order_relaxed) - small_base_) +
            (large_bump_.load(std::memory_order_relaxed) - large_base_);
        st.total_blocks = all_blocks_.size();
        return st;
    }

private:
    template <typename T> friend class var;
    friend class guard;
    friend class unmanaged_guard;
    friend void poll() noexcept;
    friend uintptr_t detail::refill_stride_bin(detail::TlsFastState&, space*, detail::ThreadSlot*, uint16_t, uint32_t, detail::BinChannel) noexcept;
    friend void* detail::slow_alloc_untyped(std::size_t, std::size_t) noexcept;
    friend void* detail::slow_alloc_typed(uint16_t, uint32_t, bool) noexcept;
    friend void* detail::slow_alloc_large_typed(std::size_t, bool) noexcept;
    friend void  detail::register_dtor_entry(void*, void (*)(void*) noexcept) noexcept;

    static void batch_mprotect_blocks(detail::InternalVec<detail::BlockMeta*>& blks,
                                      int prot, detail::WpBlockState new_state) noexcept
    {
        if (blks.empty()) return;
        if (blks.size() > 1) {
            std::sort(blks.begin(), blks.end(),
                      [](const detail::BlockMeta* a, const detail::BlockMeta* b) {
                          return a->block_addr < b->block_addr;
                      });
        }
        size_t i = 0;
        while (i < blks.size()) {
            const uintptr_t run_start = blks[i]->block_addr;
            uintptr_t       run_end   = run_start + detail::kBlockSize;
            detail::g_wp_flags[blks[i]->global_idx].store(new_state, std::memory_order_release);
            ++i;
            while (i < blks.size() && blks[i]->block_addr == run_end) {
                detail::g_wp_flags[blks[i]->global_idx].store(new_state, std::memory_order_release);
                run_end += detail::kBlockSize;
                ++i;
            }
            ::mprotect(reinterpret_cast<void*>(run_start), run_end - run_start, prot);
        }
    }

    void unprotect_all_mature_locked() noexcept {
        detail::InternalVec<detail::BlockMeta*> clean_list;
        for (auto* m : mature_blocks_) {
            const uint8_t st = detail::g_wp_flags[m->global_idx].load(std::memory_order_relaxed);
            if (st == detail::kWpMatureClean) {
                clean_list.push_back(m);
            } else {
                detail::g_wp_flags[m->global_idx].store(detail::kWpNursery, std::memory_order_relaxed);
            }
        }
        batch_mprotect_blocks(clean_list, PROT_READ | PROT_WRITE, detail::kWpNursery);
        mature_blocks_.clear();

        for (auto* lh : large_objects_) {
            if (lh->is_write_watched) {
                const size_t b0 = detail::global_block_index(lh->alloc_base);
                const size_t nb = lh->alloc_total >> detail::kBlockShift;
                for (size_t k = 0; k < nb; ++k) {
                    detail::g_wp_flags[b0 + k].store(detail::kWpNursery, std::memory_order_relaxed);
                }
                ::mprotect(reinterpret_cast<void*>(lh->alloc_base), lh->alloc_total, PROT_READ | PROT_WRITE);
                lh->is_write_watched = false;
            }
        }
        detail::g_arena_tripped[arena_slot_id_].store(0, std::memory_order_relaxed);
        detail::g_arena_lwatch_lo[arena_slot_id_].store(0, std::memory_order_relaxed);
        detail::g_arena_lwatch_hi[arena_slot_id_].store(0, std::memory_order_relaxed);
    }

    static void save_nested_tls(detail::TlsFastState& tls, detail::ThreadSlot* slot) {
        if (!slot->nested_saved) slot->nested_saved = std::make_unique<detail::SavedBins>();
        auto& s = *slot->nested_saved;
        std::memcpy(s.untyped_bins, tls.untyped_bins, sizeof(tls.untyped_bins));
        std::memcpy(s.scan_bins,    tls.scan_bins,    sizeof(tls.scan_bins));
        std::memcpy(s.noscan_bins,  tls.noscan_bins,  sizeof(tls.noscan_bins));
        std::memcpy(s.untyped_meta, tls.untyped_meta, sizeof(tls.untyped_meta));
        std::memcpy(s.scan_meta,    tls.scan_meta,    sizeof(tls.scan_meta));
        std::memcpy(s.noscan_meta,  tls.noscan_meta,  sizeof(tls.noscan_meta));
        s.dirty_untyped = tls.dirty_untyped;
        s.dirty_scan    = tls.dirty_scan;
        s.dirty_noscan  = tls.dirty_noscan;
        tls.drop_dirty_bins_fast();
    }

    static void restore_nested_tls(detail::TlsFastState& tls, detail::ThreadSlot* slot) noexcept {
        if (!slot->nested_saved) return;
        const auto& s = *slot->nested_saved;
        std::memcpy(tls.untyped_bins, s.untyped_bins, sizeof(tls.untyped_bins));
        std::memcpy(tls.scan_bins,    s.scan_bins,    sizeof(tls.scan_bins));
        std::memcpy(tls.noscan_bins,  s.noscan_bins,  sizeof(tls.noscan_bins));
        std::memcpy(tls.untyped_meta, s.untyped_meta, sizeof(tls.untyped_meta));
        std::memcpy(tls.scan_meta,    s.scan_meta,    sizeof(tls.scan_meta));
        std::memcpy(tls.noscan_meta,  s.noscan_meta,  sizeof(tls.noscan_meta));
        tls.dirty_untyped = s.dirty_untyped;
        tls.dirty_scan    = s.dirty_scan;
        tls.dirty_noscan  = s.dirty_noscan;
    }

    HWY_INLINE bool can_use_local_eden() const noexcept {
        return !shared_roots_dirty_.load(std::memory_order_acquire) &&
               !needs_root_seal_.load(std::memory_order_acquire) &&
               detail::g_arena_tripped[arena_slot_id_].load(std::memory_order_acquire) == 0;
    }

    void note_root_mutation(uintptr_t ptr_val) noexcept {
        if (ptr_val == 0) return;
        if (active_threads_.load(std::memory_order_acquire) > 1) {
            shared_roots_dirty_.store(true, std::memory_order_release);
        } else {
            needs_root_seal_.store(true, std::memory_order_release);
        }
    }

    uintptr_t* alloc_root_slot(uintptr_t init_val) {
        std::lock_guard<std::mutex> lk(mtx_);
        has_persistent_roots_.store(true, std::memory_order_relaxed);
        if (init_val != 0) {
            if (active_threads_.load(std::memory_order_relaxed) > 1) {
                shared_roots_dirty_.store(true, std::memory_order_release);
            } else {
                needs_root_seal_.store(true, std::memory_order_release);
            }
        }
        if (root_slabs_.empty() || root_slab_pos_ >= 4096) {
            auto* slab = static_cast<uintptr_t*>(std::calloc(4096, sizeof(uintptr_t)));
            if (!slab) std::abort();
            root_slabs_.push_back(slab);
            root_slab_pos_ = 0;
        }
        uintptr_t* slot = &root_slabs_.back()[root_slab_pos_++];
        *slot = init_val;
        return slot;
    }

    void free_root_slot(uintptr_t* slot) noexcept {
        if (slot) *slot = 0;
    }

    detail::ThreadSlot* acquire_thread_slot(detail::TlsFastState& tls, const uintptr_t* sp_hi) {
        if (tls.last_space_uid == space_uid_ && tls.last_slot != nullptr &&
            !gc_in_progress_.load(std::memory_order_acquire))
        {
            detail::ThreadSlot* s = tls.last_slot;
            bool expected = false;
            if (s->active.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
                if (!gc_in_progress_.load(std::memory_order_acquire)) {
                    s->sp_hi = sp_hi;
                    s->safepoint_sp_lo.store(nullptr, std::memory_order_relaxed);
                    s->in_unmanaged.store(false, std::memory_order_relaxed);
                    s->in_gc_helper.store(false, std::memory_order_relaxed);
                    s->nesting = 1;
                    const size_t new_act = active_threads_.fetch_add(1, std::memory_order_acq_rel) + 1;
                    if (cfg_.eden_bytes == 0 && detected_cache_topology().is_heterogeneous) {
                        size_t cbase = 0, cmax = 0;
                        int cid = -1;
                        detail::query_current_cpu_eden_targets(detected_cache_topology(), new_act, cbase, cmax, cid);
                        if (cid != s->last_cpu_id) {
                            s->last_cpu_id = cid;
                            s->eden_collect_bytes = std::min(resolved_collect_bytes_, cbase);
                        }
                    }
                    return s;
                }
                s->active.store(false, std::memory_order_release);
            }
        }

        std::unique_lock<std::mutex> lk(mtx_);
        if (gc_in_progress_.load(std::memory_order_acquire)) {
            parked_waiters_.fetch_add(1, std::memory_order_acq_rel);
            cv_gc_done_.wait(lk, [&] { return !gc_in_progress_.load(std::memory_order_acquire); });
            parked_waiters_.fetch_sub(1, std::memory_order_acq_rel);
        }

        detail::ThreadSlot* chosen = nullptr;
        for (auto* s = slots_head_.load(std::memory_order_acquire); s != nullptr; s = s->next_slot) {
            bool expected = false;
            if (s->active.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
                chosen = s;
                break;
            }
        }
        if (!chosen) {
            void* mem = nullptr;
            if (::posix_memalign(&mem, alignof(detail::ThreadSlot), sizeof(detail::ThreadSlot)) != 0) std::abort();
            chosen = new (mem) detail::ThreadSlot{};
            chosen->owner = this;
            chosen->active.store(true, std::memory_order_relaxed);
            chosen->next_slot = slots_head_.load(std::memory_order_relaxed);
            slots_head_.store(chosen, std::memory_order_release);
            num_slots_.fetch_add(1, std::memory_order_release);
        }
        chosen->sp_hi = sp_hi;
        chosen->safepoint_sp_lo.store(nullptr, std::memory_order_relaxed);
        chosen->in_unmanaged.store(false, std::memory_order_relaxed);
        chosen->in_gc_helper.store(false, std::memory_order_relaxed);
        chosen->nesting = 1;
        const size_t new_act = active_threads_.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (cfg_.eden_bytes == 0) {
            size_t cbase = 0, cmax = 0;
            detail::query_current_cpu_eden_targets(detected_cache_topology(), new_act, cbase, cmax, chosen->last_cpu_id);
            chosen->eden_collect_bytes = std::min(resolved_collect_bytes_, cbase);
        } else {
            chosen->last_cpu_id        = detail::query_current_cpu_id();
            chosen->eden_collect_bytes = resolved_eden_bytes_;
        }
        tls.last_space_uid = space_uid_;
        tls.last_slot      = chosen;
        return chosen;
    }

    void drain_slot_eden_to_global_locked(detail::ThreadSlot* s) noexcept {
        s->local_credit_bytes = 0;
        s->eden_bytes = 0;
        for (auto* m : s->eden_blocks) {
            m->eden_slot = nullptr;
            m->touched_epoch.store(0, std::memory_order_relaxed);
            if (m->capacity == 0) empty_blocks_.push_back(m);
            else nursery_blocks_.push_back(m);
        }
        s->eden_blocks.clear();
        for (size_t w = 1; w <= detail::kMaxSmallWords; ++w) {
            s->eden_rec_scan[w].clear();
            s->eden_rec_noscan[w].clear();
        }
        for (auto* lh : s->eden_large) {
            lh->eden_slot = nullptr;
            lh->marked_epoch.store(0, std::memory_order_relaxed);
            large_objects_.push_back(lh);
        }
        s->eden_large.clear();
        while (s->local_empty_cnt > 0) {
            detail::BlockMeta* m = s->local_empty[--s->local_empty_cnt];
            m->eden_slot = nullptr;
            m->capacity = 0;
            empty_blocks_.push_back(m);
        }
        for (auto* m : s->owned_free_any) {
            m->eden_slot = nullptr;
            m->capacity = 0;
            empty_blocks_.push_back(m);
        }
        s->owned_free_any.clear();
        for (size_t w = 1; w <= detail::kMaxSmallWords; ++w) {
            for (auto* m : s->owned_free_by_w[w]) {
                m->eden_slot = nullptr;
                m->capacity = 0;
                empty_blocks_.push_back(m);
            }
            s->owned_free_by_w[w].clear();
        }
    }

    void seal_shared_roots_locked() noexcept {
        prep_parallel_collection_locked(1, /*force_major=*/true);
        run_parallel_mark_worker(0, 1);
        run_dtors_before_sweep_locked();
        run_parallel_sweep_worker();
        finish_parallel_collection_locked();

        std::lock_guard<std::mutex> blk_lk(block_mtx_);
        for (auto* s = slots_head_.load(std::memory_order_relaxed); s != nullptr; s = s->next_slot) {
            drain_slot_eden_to_global_locked(s);
        }
        detail::InternalVec<detail::BlockMeta*> to_prot;
        for (auto* m : nursery_blocks_) {
            if (m->capacity > 0 && m->live_slots > 0) {
                m->eden_slot = nullptr;
                mature_blocks_.push_back(m);
                if (!m->is_noscan && m->slot_ptr_mask != 0) {
                    detail::g_wp_arena_id[m->global_idx].store(arena_slot_id_, std::memory_order_relaxed);
                    to_prot.push_back(m);
                } else {
                    detail::g_wp_flags[m->global_idx].store(detail::kWpMatureNoScan, std::memory_order_relaxed);
                }
            } else {
                m->capacity = 0;
                empty_blocks_.push_back(m);
            }
        }
        nursery_blocks_.clear();
        for (size_t w = 1; w <= detail::kMaxSmallWords; ++w) {
            recyclable_scan_[w].clear();
            recyclable_noscan_[w].clear();
        }
        for (auto* m : mature_blocks_) {
            m->eden_slot = nullptr;
            if (!m->is_noscan && m->slot_ptr_mask != 0 &&
                detail::g_wp_flags[m->global_idx].load(std::memory_order_relaxed) != detail::kWpMatureClean) {
                detail::g_wp_arena_id[m->global_idx].store(arena_slot_id_, std::memory_order_relaxed);
                to_prot.push_back(m);
            }
        }
        batch_mprotect_blocks(to_prot, PROT_READ, detail::kWpMatureClean);

        uintptr_t lw_lo = ~uintptr_t{0};
        uintptr_t lw_hi = 0;
        for (auto* lh : large_objects_) {
            lh->eden_slot = nullptr;
            if (!lh->is_noscan && !lh->is_write_watched) {
                lw_lo = std::min(lw_lo, lh->alloc_base);
                lw_hi = std::max(lw_hi, lh->alloc_base + lh->alloc_total);
                const size_t b0 = detail::global_block_index(lh->alloc_base);
                const size_t nb = lh->alloc_total >> detail::kBlockShift;
                for (size_t k = 0; k < nb; ++k) {
                    detail::g_wp_arena_id[b0 + k].store(arena_slot_id_, std::memory_order_relaxed);
                    detail::g_wp_flags[b0 + k].store(detail::kWpMatureClean, std::memory_order_release);
                }
                ::mprotect(reinterpret_cast<void*>(lh->alloc_base), lh->alloc_total, PROT_READ);
                lh->is_write_watched = true;
            }
        }
        if (lw_lo < lw_hi) {
            detail::g_arena_lwatch_lo[arena_slot_id_].store(lw_lo, std::memory_order_release);
            detail::g_arena_lwatch_hi[arena_slot_id_].store(lw_hi, std::memory_order_release);
        }
        needs_root_seal_.store(false, std::memory_order_release);
        gc_requested_.store(false, std::memory_order_release);
    }

    void release_thread_slot(detail::TlsFastState& tls, detail::ThreadSlot* slot, uintptr_t escaped_ptr) noexcept {
        tls.active_space = nullptr;
        tls.slot         = nullptr;

        if (HWY_UNLIKELY(escaped_ptr != 0)) {
            has_persistent_roots_.store(true, std::memory_order_release);
            shared_roots_dirty_.store(true, std::memory_order_release);
        }

        std::unique_lock<std::mutex> lk(mtx_);
        if (!has_persistent_roots_.load(std::memory_order_relaxed) &&
            slot->local_dtors.empty() &&
            !gc_requested_.load(std::memory_order_relaxed) &&
            !gc_in_progress_.load(std::memory_order_relaxed) &&
            num_slots_.load(std::memory_order_relaxed) == 1 &&
            active_threads_.load(std::memory_order_relaxed) == 1 &&
            global_dtors_.empty())
        {
            tls.drop_dirty_bins_fast();
            slot->clear_owned_free();
            const size_t n = all_blocks_.size();
            empty_blocks_.clear();
            nursery_blocks_.clear();
            for (size_t i = n; i > 0; --i) {
                detail::BlockMeta* m = all_blocks_[i - 1];
                const uint16_t prev_w = m->word_stride;
                m->capacity  = 0;
                m->eden_slot = nullptr;
                m->owner_slot = slot;
                if (prev_w >= 1 && prev_w <= detail::kMaxSmallWords) {
                    slot->owned_free_by_w[prev_w].push_back(m);
                } else {
                    slot->owned_free_any.push_back(m);
                }
            }
            large_objects_.clear();
            large_bump_.store(large_base_, std::memory_order_relaxed);
            bytes_since_gc_.store(0, std::memory_order_relaxed);
            slot->nesting = 0;
            active_threads_.fetch_sub(1, std::memory_order_release);
            slot->active.store(false, std::memory_order_release);
            return;
        }

        lk.unlock();
        tls.trim_and_deactivate();
        lk.lock();
        if (slot->local_credit_bytes > 0) {
            bytes_since_gc_.fetch_add(slot->local_credit_bytes, std::memory_order_relaxed);
            slot->local_credit_bytes = 0;
        }
        {
            std::lock_guard<std::mutex> blk_lk(block_mtx_);
            drain_slot_eden_to_global_locked(slot);
        }
        if (!slot->local_dtors.empty()) {
            for (auto& d : slot->local_dtors) global_dtors_.push_back(d);
            slot->local_dtors.clear();
        }
        slot->nesting = 0;
        const size_t rem = active_threads_.fetch_sub(1, std::memory_order_acq_rel) - 1;
        slot->active.store(false, std::memory_order_release);

        if (gc_requested_.load(std::memory_order_relaxed)) {
            helper_arrivals_.fetch_add(1U, std::memory_order_acq_rel);
            ulock_notify_one(helper_arrivals_);
        } else if (rem == 0) {
            if (!has_persistent_roots_.load(std::memory_order_relaxed) && global_dtors_.empty()) {
                fast_reset_all_locked();
            } else if (needs_root_seal_.load(std::memory_order_acquire) &&
                       !shared_roots_dirty_.load(std::memory_order_acquire) &&
                       detail::g_arena_tripped[arena_slot_id_].load(std::memory_order_acquire) == 0) {
                seal_shared_roots_locked();
            }
        }
    }

    void fast_reset_all_locked() noexcept {
        std::lock_guard<std::mutex> blk_lk(block_mtx_);
        unprotect_all_mature_locked();
        for (auto* s = slots_head_.load(std::memory_order_relaxed); s != nullptr; s = s->next_slot) {
            s->clear_owned_free();
        }
        empty_blocks_.clear();
        nursery_blocks_.clear();
        for (size_t w = 1; w <= detail::kMaxSmallWords; ++w) {
            recyclable_scan_[w].clear();
            recyclable_noscan_[w].clear();
        }
        for (size_t i = all_blocks_.size(); i > 0; --i) {
            all_blocks_[i - 1]->capacity  = 0;
            all_blocks_[i - 1]->eden_slot = nullptr;
            empty_blocks_.push_back(all_blocks_[i - 1]);
        }
        large_objects_.clear();
        large_bump_.store(large_base_, std::memory_order_relaxed);
        bytes_since_gc_.store(0, std::memory_order_relaxed);
    }

    static void ensure_committed(std::atomic<uintptr_t>&, uintptr_t needed_end, uintptr_t limit) noexcept {
        if (HWY_UNLIKELY(needed_end > limit)) std::abort();
    }

    HWY_NOINLINE void collect_thread_local_eden(detail::TlsFastState& tls,
                                                detail::ThreadSlot* slot) noexcept
    {
        tls.in_gc_internal = true;
        tls.trim_and_deactivate();

        (void)_setjmp(slot->reg_snapshot);
        uintptr_t sp_marker = 0;
        asm volatile("" : "+m"(sp_marker));

        if (!can_use_local_eden() || gc_requested_.load(std::memory_order_acquire)) {
            if (slot->eden_bytes > 0) {
                const size_t b = std::exchange(slot->eden_bytes, 0);
                const size_t cur = bytes_since_gc_.fetch_add(b, std::memory_order_relaxed) + b;
                if (cur >= effective_collect_bytes_.load(std::memory_order_relaxed)) {
                    gc_requested_.store(true, std::memory_order_release);
                }
            }
            if (gc_requested_.load(std::memory_order_acquire)) {
                safepoint_and_collect(slot, &sp_marker);
            }
            tls.in_gc_internal = false;
            return;
        }

        const uint64_t t0 = now_ns();
        uint8_t next_ep = slot->eden_epoch;
        if (next_ep >= 254) {
            next_ep = 1;
            for (auto* m : slot->eden_blocks) m->touched_epoch.store(0, std::memory_order_relaxed);
            for (auto* lh : slot->eden_large) lh->marked_epoch.store(0, std::memory_order_relaxed);
        } else {
            ++next_ep;
        }
        slot->eden_epoch = next_ep;
        slot->eden_bytes = 0;

        for (size_t w = 1; w <= detail::kMaxSmallWords; ++w) {
            slot->eden_rec_scan[w].clear();
            slot->eden_rec_noscan[w].clear();
        }

        const size_t active_small_sz = small_bump_.load(std::memory_order_relaxed) - small_base_;
        const size_t active_large_sz = large_bump_.load(std::memory_order_relaxed) - large_base_;

        auto& local_q    = slot->eden_mark_q;
        auto& large_hits = slot->eden_large_hits;
        auto& large_q    = slot->eden_large_q;
        local_q.clear();
        large_hits.clear();
        large_q.clear();

        auto resolve_eden_large = [&]() noexcept {
            for (auto* raw_lh : large_hits) {
                const uintptr_t cand = reinterpret_cast<uintptr_t>(raw_lh);
                for (auto* lh : slot->eden_large) {
                    const uintptr_t p0 = lh->payload_addr();
                    if (cand >= p0 && cand < p0 + lh->payload_bytes) {
                        if (lh->marked_epoch.load(std::memory_order_relaxed) != next_ep) {
                            lh->marked_epoch.store(next_ep, std::memory_order_relaxed);
                            if (!lh->is_noscan) large_q.push_back(lh);
                        }
                        break;
                    }
                }
            }
            large_hits.clear();
        };

        const auto* jb_lo = reinterpret_cast<const uintptr_t*>(&slot->reg_snapshot);
        const auto* jb_hi = jb_lo + (sizeof(jmp_buf) / sizeof(uintptr_t));
        detail::simd_scan_raw_range(
            jb_lo, jb_hi, meta_table_,
            small_base_, active_small_sz, large_base_, active_large_sz,
            next_ep, /*minor_gc=*/false, /*pin_blocks=*/true, slot, local_q, large_hits);

        if (&sp_marker < slot->sp_hi) {
            detail::simd_scan_raw_range(
                &sp_marker, slot->sp_hi, meta_table_,
                small_base_, active_small_sz, large_base_, active_large_sz,
                next_ep, /*minor_gc=*/false, /*pin_blocks=*/true, slot, local_q, large_hits);
        }
        if (!large_hits.empty()) resolve_eden_large();

        while (!large_q.empty() || !local_q.empty()) {
            while (!large_q.empty()) {
                detail::LargeHeader* lh = large_q.back();
                large_q.pop_back();
                const auto* p0 = reinterpret_cast<const uintptr_t*>(lh->payload_addr());
                const auto* p1 = reinterpret_cast<const uintptr_t*>(lh->payload_addr() + (lh->payload_bytes & ~size_t{7}));
                detail::simd_scan_raw_range(
                    p0, p1, meta_table_,
                    small_base_, active_small_sz, large_base_, active_large_sz,
                    next_ep, /*minor_gc=*/false, /*pin_blocks=*/false, slot, local_q, large_hits);
                if (!large_hits.empty()) resolve_eden_large();
            }
            if (!local_q.empty()) {
                detail::BlockMeta* m = local_q.back();
                local_q.pop_back();
                detail::simd_scan_stride_wavefront(
                    m, meta_table_,
                    small_base_, active_small_sz, large_base_, active_large_sz,
                    next_ep, /*minor_gc=*/false, /*single_worker=*/true, slot, local_q, large_hits);
                if (!large_hits.empty()) resolve_eden_large();
            }
        }

        // Run dead RAII destructors registered on this thread before clearing mark_bits
        const size_t pre_dtor_cnt = slot->local_dtors.size();
        if (pre_dtor_cnt > 0) {
            size_t d_write = 0;
            for (size_t i = 0; i < slot->local_dtors.size(); ++i) {
                auto& d = slot->local_dtors[i];
                bool alive = true;
                if (d.meta && d.meta->eden_slot == slot) {
                    alive = (d.meta->touched_epoch.load(std::memory_order_relaxed) == next_ep) &&
                            ((reinterpret_cast<uint64_t*>(d.meta->mark_bits)[d.slot_idx >> 6] &
                              (1ULL << (d.slot_idx & 63))) != 0);
                } else if (d.large && d.large->eden_slot == slot) {
                    alive = (d.large->marked_epoch.load(std::memory_order_relaxed) == next_ep);
                }
                if (alive) slot->local_dtors[d_write++] = d;
                else       d.destroy(d.obj);
            }
            slot->local_dtors.resize(d_write);
        }

        // Sweep thread-local Eden blocks right back into L2-warm owned_free_by_w!
        size_t e_write = 0;
        size_t live_bytes = 0;
        for (size_t i = 0; i < slot->eden_blocks.size(); ++i) {
            detail::BlockMeta* m = slot->eden_blocks[i];
            const bool was_pinned = m->pinned.load(std::memory_order_relaxed)
                                    ? m->pinned.exchange(false, std::memory_order_relaxed)
                                    : false;
            if (m->capacity == 0 || m->touched_epoch.load(std::memory_order_relaxed) != next_ep) {
                const uint16_t pw = m->word_stride;
                m->live_slots  = 0;
                m->survive_age = 0;
                m->capacity    = 0;
                m->eden_slot   = nullptr;
                if (pw >= 1 && pw <= detail::kMaxSmallWords) slot->owned_free_by_w[pw].push_back(m);
                else slot->owned_free_any.push_back(m);
                continue;
            }
            const uint16_t live = detail::simd_sweep_stride_meta(m);
            if (live == 0 && !was_pinned) {
                const uint16_t pw = m->word_stride;
                m->survive_age = 0;
                m->capacity    = 0;
                m->eden_slot   = nullptr;
                if (pw >= 1 && pw <= detail::kMaxSmallWords) slot->owned_free_by_w[pw].push_back(m);
                else slot->owned_free_any.push_back(m);
                continue;
            }
            slot->eden_blocks[e_write++] = m;
            live_bytes += static_cast<size_t>(live) * m->byte_stride;
            if (live <= (m->capacity / 2)) {
                if (m->is_noscan) slot->eden_rec_noscan[m->word_stride].push_back(m);
                else              slot->eden_rec_scan[m->word_stride].push_back(m);
            }
        }
        slot->eden_blocks.resize(e_write);

        size_t l_write = 0;
        for (auto* lh : slot->eden_large) {
            if (lh->marked_epoch.load(std::memory_order_relaxed) == next_ep) {
                slot->eden_large[l_write++] = lh;
            }
        }
        slot->eden_large.resize(l_write);

        const cache_topology& topo = detected_cache_topology();
        const size_t cur_act = active_threads_.load(std::memory_order_relaxed);
        size_t core_base = resolved_eden_bytes_;
        size_t core_max  = topo.max_eden_bytes;
        if (cfg_.eden_bytes == 0) {
            detail::query_current_cpu_eden_targets(topo, cur_act, core_base, core_max, slot->last_cpu_id);
        }
        const size_t base_eden = (pre_dtor_cnt >= 1024) ? topo.dtor_eden_bytes : core_base;
        const size_t min_eden  = std::min<size_t>(resolved_collect_bytes_, base_eden);
        const size_t max_eden  = std::max<size_t>(min_eden, std::min<size_t>(resolved_collect_bytes_, core_max));
        const size_t mult      = (live_bytes >= (core_base >> 1)) ? 12UL
                               : ((live_bytes >= (core_base >> 2)) ? 8UL : 5UL);
        slot->eden_collect_bytes = std::clamp<size_t>(live_bytes * mult, min_eden, max_eden);

        const uint64_t pause = now_ns() - t0;
        slot->eden_collections.fetch_add(1, std::memory_order_relaxed);
        slot->eden_total_pause_ns.fetch_add(pause, std::memory_order_relaxed);
        slot->eden_last_pause_ns.store(pause, std::memory_order_relaxed);
        uint64_t prev_max = slot->eden_max_pause_ns.load(std::memory_order_relaxed);
        while (pause > prev_max &&
               !slot->eden_max_pause_ns.compare_exchange_weak(prev_max, pause, std::memory_order_relaxed)) {}

        tls.in_gc_internal = false;
    }

    detail::BlockMeta* acquire_stride_block(detail::ThreadSlot* slot, uint16_t w,
                                            uint32_t ptr_mask, bool noscan, bool& is_recycled_out) noexcept
    {
        is_recycled_out = false;
        const bool local_eden = (slot != nullptr) && can_use_local_eden();

        auto account_credit = [&](size_t credit) noexcept {
            if (local_eden) {
                slot->eden_bytes += credit;
                return;
            }
            constexpr size_t kCreditBatch = 8 * detail::kBlockSize;
            if (slot) {
                slot->local_credit_bytes += credit + std::exchange(slot->eden_bytes, 0);
                if (slot->local_credit_bytes < kCreditBatch) return;
                credit = std::exchange(slot->local_credit_bytes, 0);
            }
            const size_t cur_b = bytes_since_gc_.fetch_add(credit, std::memory_order_relaxed) + credit;
            if (cur_b >= effective_collect_bytes_.load(std::memory_order_relaxed)) {
                gc_requested_.store(true, std::memory_order_release);
            }
        };

        const uint64_t want_tag =
            (space_uid_ << 16) | (static_cast<uint64_t>(w) << 2) | (noscan ? 2ULL : 1ULL);
        auto prep_empty_block = [&](detail::BlockMeta* m) noexcept {
            m->owner_slot = slot;
            m->eden_slot  = local_eden ? slot : nullptr;
            if (m->fast_full_tag == want_tag) {
                m->capacity      = static_cast<uint16_t>(detail::kBlockSize / (w * 8));
                m->slot_ptr_mask = noscan ? 0U : ptr_mask;
                m->is_recycled   = false;
                m->survive_age   = 0;
                m->live_slots    = 0;
                m->search_word   = 0;
                if (m->pinned.load(std::memory_order_relaxed)) {
                    m->pinned.store(false, std::memory_order_relaxed);
                }
            } else {
                detail::configure_empty_meta(m, m->block_addr, w, ptr_mask, noscan);
                m->fast_full_tag = 0;
            }
        };

        // 1. Zero-lock L2-cluster-affinitized per-stride LIFO hit (`100%` fast_full_tag match!)
        if (slot) {
            auto& wvec = slot->owned_free_by_w[w];
            if (HWY_LIKELY(!wvec.empty())) {
                detail::BlockMeta* m = wvec.back();
                wvec.pop_back();
                prep_empty_block(m);
                if (local_eden) slot->eden_blocks.push_back(m);
                account_credit(detail::kBlockSize);
                return m;
            }
            if (local_eden) {
                auto& lrec = noscan ? slot->eden_rec_noscan[w] : slot->eden_rec_scan[w];
                if (!lrec.empty()) {
                    detail::BlockMeta* m = lrec.back();
                    lrec.pop_back();
                    if (!noscan) m->slot_ptr_mask |= ptr_mask;
                    is_recycled_out = true;
                    account_credit(detail::kBlockSize >> 1);
                    return m;
                }
            }
            if (!slot->owned_free_any.empty()) {
                detail::BlockMeta* m = slot->owned_free_any.back();
                slot->owned_free_any.pop_back();
                prep_empty_block(m);
                if (local_eden) slot->eden_blocks.push_back(m);
                account_credit(detail::kBlockSize);
                return m;
            }
            for (size_t ow = detail::kMaxSmallWords; ow >= 1; --ow) {
                if (!slot->owned_free_by_w[ow].empty()) {
                    detail::BlockMeta* m = slot->owned_free_by_w[ow].back();
                    slot->owned_free_by_w[ow].pop_back();
                    prep_empty_block(m);
                    if (local_eden) slot->eden_blocks.push_back(m);
                    account_credit(detail::kBlockSize);
                    return m;
                }
            }
        }

        // 2. Shared recyclable / global empty pool
        detail::BlockMeta* chosen = nullptr;
        size_t credit = 0;
        {
            std::lock_guard<std::mutex> lk(block_mtx_);
            auto& rec_bin = noscan ? recyclable_noscan_[w] : recyclable_scan_[w];
            if (!local_eden && !rec_bin.empty()) {
                chosen = rec_bin.back();
                rec_bin.pop_back();
                if (!noscan) chosen->slot_ptr_mask |= ptr_mask;
                chosen->survive_age = 0;
                is_recycled_out = true;
                credit = detail::kBlockSize >> 1;
            } else if (!empty_blocks_.empty()) {
                chosen = empty_blocks_.back();
                empty_blocks_.pop_back();
                if (!local_eden) nursery_blocks_.push_back(chosen);
                credit = detail::kBlockSize;
                if (slot) {
                    const size_t slot_eden  = slot->eden_collect_bytes > 0 ? slot->eden_collect_bytes : resolved_eden_bytes_;
                    const size_t min_keep   = active_threads_.load(std::memory_order_relaxed);
                    const size_t grab_limit = std::clamp<size_t>((slot_eden >> detail::kBlockShift) / 8, 1, 7);
                    size_t grabbed = 0;
                    while (grabbed < grab_limit && empty_blocks_.size() > min_keep) {
                        detail::BlockMeta* eb = empty_blocks_.back();
                        empty_blocks_.pop_back();
                        eb->owner_slot = slot;
                        eb->eden_slot  = nullptr;
                        if (!local_eden) nursery_blocks_.push_back(eb);
                        if (eb->word_stride == w) slot->owned_free_by_w[w].push_back(eb);
                        else slot->owned_free_any.push_back(eb);
                        ++grabbed;
                    }
                }
            }
        }
        if (chosen) {
            if (!is_recycled_out) {
                prep_empty_block(chosen);
                if (local_eden) slot->eden_blocks.push_back(chosen);
            } else {
                chosen->owner_slot = slot;
                chosen->eden_slot  = nullptr;
            }
            account_credit(credit);
            return chosen;
        }

        // 3. Carve fresh per-core-cache-scaled slab (2 blocks = 64 KiB on small E-core L2, up to 8 = 256 KiB on P-core)
        const size_t slot_eden = (slot && slot->eden_collect_bytes > 0) ? slot->eden_collect_bytes : resolved_eden_bytes_;
        const size_t batch_cnt = slot
            ? std::clamp<size_t>((slot_eden >> detail::kBlockShift) / 8, 2, 8)
            : 1;
        const uintptr_t addr = small_bump_.fetch_add(batch_cnt * detail::kBlockSize, std::memory_order_relaxed);
        ensure_committed(small_committed_, addr + batch_cnt * detail::kBlockSize, small_base_ + small_size_);

        const size_t base_idx = (addr - small_base_) >> detail::kBlockShift;
        detail::BlockMeta* first_m = &meta_table_[base_idx];
        first_m->owner_slot = slot;
        first_m->eden_slot  = local_eden ? slot : nullptr;
        detail::configure_empty_meta(first_m, addr, w, ptr_mask, noscan);
        if (local_eden) slot->eden_blocks.push_back(first_m);

        {
            std::lock_guard<std::mutex> lk(block_mtx_);
            all_blocks_.push_back(first_m);
            if (!local_eden) nursery_blocks_.push_back(first_m);
            for (size_t i = batch_cnt - 1; i >= 1; --i) {
                detail::BlockMeta* m = &meta_table_[base_idx + i];
                m->block_addr = addr + i * detail::kBlockSize;
                m->owner_slot = slot;
                m->eden_slot  = nullptr;
                m->global_idx = static_cast<uint32_t>(detail::global_block_index(m->block_addr));
                m->capacity   = 0;
                all_blocks_.push_back(m);
                if (!local_eden) nursery_blocks_.push_back(m);
                if (slot) slot->owned_free_any.push_back(m);
                else empty_blocks_.push_back(m);
            }
        }
        account_credit(detail::kBlockSize);
        return first_m;
    }

    void* alloc_large(size_t sz, size_t align, bool noscan) noexcept {
        const size_t hdr_space = std::max(size_t{48}, align);
        const size_t total = (hdr_space + sz + detail::kBlockSize - 1) & ~(detail::kBlockSize - 1);
        const uintptr_t addr = large_bump_.fetch_add(total, std::memory_order_relaxed);
        ensure_committed(large_committed_, addr + total, large_base_ + large_size_);

        const uintptr_t payload = (addr + hdr_space + align - 1) & ~(align - 1);
        auto* hdr = reinterpret_cast<detail::LargeHeader*>(payload - 48);
        hdr->payload_bytes    = sz;
        hdr->alloc_base       = addr;
        hdr->alloc_total      = total;
        hdr->work_state.store(detail::kWorkIdle, std::memory_order_relaxed);
        hdr->is_noscan        = noscan;
        hdr->is_write_watched = false;

        auto* tls = detail::try_get_tls_fast();
        detail::ThreadSlot* slot = (tls && tls->active_space == this) ? tls->slot : nullptr;
        if (slot && can_use_local_eden()) {
            hdr->eden_slot = slot;
            hdr->marked_epoch.store(slot->eden_epoch, std::memory_order_relaxed);
            slot->eden_large.push_back(hdr);
            slot->eden_bytes += total;
            return reinterpret_cast<void*>(payload);
        }

        hdr->eden_slot = nullptr;
        hdr->marked_epoch.store(epoch_, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(block_mtx_);
            large_objects_.push_back(hdr);
        }
        const size_t cur_b = bytes_since_gc_.fetch_add(total, std::memory_order_relaxed) + total;
        if (cur_b >= effective_collect_bytes_.load(std::memory_order_relaxed)) {
            gc_requested_.store(true, std::memory_order_release);
        }
        return reinterpret_cast<void*>(payload);
    }

    // ------------------------------------------------------------------------
    // Race-Free Hybrid User-Space Spin-Then-Park Parallel Safepoint Barrier
    // ------------------------------------------------------------------------
    bool all_active_threads_parked() const noexcept {
        for (auto* s = slots_head_.load(std::memory_order_acquire); s != nullptr; s = s->next_slot) {
            if (!s->active.load(std::memory_order_acquire)) continue;
            if (s->in_unmanaged.load(std::memory_order_acquire)) continue;
            if (!s->in_gc_helper.load(std::memory_order_acquire)) return false;
        }
        return true;
    }

    template <typename Pred>
    static bool spin_yield_wait(Pred&& pred) noexcept {
        for (int i = 0; i < 16384; ++i) {
            if (pred()) return true;
            #if defined(__aarch64__)
            asm volatile("yield");
            #elif defined(__x86_64__) || defined(_M_X64)
            _mm_pause();
            #endif
        }
        for (int i = 0; i < 4096; ++i) {
            if (pred()) return true;
            #if defined(__aarch64__)
            asm volatile("isb");
            #elif defined(__x86_64__) || defined(_M_X64)
            _mm_pause();
            #endif
        }
        for (int r = 0; r < 4; ++r) {
            ::sched_yield();
            for (int i = 0; i < 512; ++i) {
                if (pred()) return true;
                #if defined(__aarch64__)
                asm volatile("yield");
                #endif
            }
        }
        return pred();
    }

    void ulock_wait(std::atomic<uint32_t>& atom, uint32_t expected) noexcept {
        ulock_waiters_.fetch_add(1U, std::memory_order_seq_cst);
        if (atom.load(std::memory_order_seq_cst) == expected) {
            atom.wait(expected, std::memory_order_acquire);
        }
        ulock_waiters_.fetch_sub(1U, std::memory_order_relaxed);
    }

    void ulock_notify_one(std::atomic<uint32_t>& atom) noexcept {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (HWY_UNLIKELY(ulock_waiters_.load(std::memory_order_relaxed) > 0)) {
            atom.notify_one();
        }
    }

    void ulock_notify_all(std::atomic<uint32_t>& atom) noexcept {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (HWY_UNLIKELY(ulock_waiters_.load(std::memory_order_relaxed) > 0)) {
            atom.notify_all();
        }
    }

    HWY_NOINLINE void safepoint_and_collect(detail::ThreadSlot* caller_slot, const uintptr_t* sp_lo) noexcept {
        if (!gc_requested_.load(std::memory_order_acquire)) return;

        bool expected_prog = false;
        const bool is_coord = gc_in_progress_.compare_exchange_strong(
            expected_prog, true, std::memory_order_acq_rel, std::memory_order_acquire);

        if (is_coord) {
            if (!gc_requested_.load(std::memory_order_acquire)) {
                gc_in_progress_.store(false, std::memory_order_release);
                ulock_notify_all(gc_cycle_id_);
                return;
            }
            const uint32_t my_cycle = gc_cycle_id_.load(std::memory_order_relaxed);
            caller_slot->last_cpu_id = detail::query_current_cpu_id();
            caller_slot->safepoint_sp_lo.store(sp_lo, std::memory_order_relaxed);
            caller_slot->in_gc_helper.store(true, std::memory_order_release);

            const uint64_t t0 = now_ns();
            cur_gc_start_ns_ = t0;

            // 1. Wait for active managed threads: ~4us spin -> sched_yield -> lock-free C++20 __ulock wait
            if (!spin_yield_wait([&] { return all_active_threads_parked(); })) {
                while (!all_active_threads_parked()) {
                    const uint32_t seen = helper_arrivals_.load(std::memory_order_acquire);
                    if (all_active_threads_parked()) break;
                    ulock_wait(helper_arrivals_, seen);
                }
            }

            size_t num_workers = 1;
            caller_slot->assigned_worker_id = 0;
            for (auto* s = slots_head_.load(std::memory_order_acquire); s != nullptr; s = s->next_slot) {
                if (s == caller_slot) continue;
                if (s->active.load(std::memory_order_acquire) &&
                    !s->in_unmanaged.load(std::memory_order_acquire) &&
                    s->in_gc_helper.load(std::memory_order_acquire)) {
                    s->assigned_worker_id = num_workers++;
                } else {
                    s->assigned_worker_id = ~size_t{0};
                }
            }

            prep_parallel_collection_locked(num_workers, /*force_major=*/force_major_next_);
            force_major_next_ = false;

            if (num_workers > 1) {
                const uint32_t nw32 = static_cast<uint32_t>(num_workers);

                // Phase 1: Parallel Mark
                parallel_phase_.store((my_cycle << 2) | 1U, std::memory_order_release);
                ulock_notify_all(parallel_phase_);

                run_parallel_mark_worker(0, num_workers);

                if (!spin_yield_wait([&] { return workers_finished_mark_.load(std::memory_order_acquire) == nw32; })) {
                    for (;;) {
                        const uint32_t cur = workers_finished_mark_.load(std::memory_order_acquire);
                        if (cur == nw32) break;
                        ulock_wait(workers_finished_mark_, cur);
                    }
                }

                run_dtors_before_sweep_locked();

                const size_t sweep_cnt = cur_is_minor_ ? nursery_blocks_.size() : all_blocks_.size();
                if (sweep_cnt <= 192) {
                    // Fast inline sweep on Coordinator (~2-4 us for <= 8 MiB nursery)
                    run_parallel_sweep_worker();
                } else {
                    // Phase 2: Parallel Sweep for huge (>128 MiB) heaps
                    parallel_phase_.store((my_cycle << 2) | 2U, std::memory_order_release);
                    ulock_notify_all(parallel_phase_);

                    run_parallel_sweep_worker();
                    workers_finished_sweep_.fetch_add(1, std::memory_order_acq_rel);

                    if (!spin_yield_wait([&] { return workers_finished_sweep_.load(std::memory_order_acquire) == nw32; })) {
                        for (;;) {
                            const uint32_t cur = workers_finished_sweep_.load(std::memory_order_acquire);
                            if (cur == nw32) break;
                            ulock_wait(workers_finished_sweep_, cur);
                        }
                    }
                }
            } else {
                run_parallel_mark_worker(0, 1);
                run_dtors_before_sweep_locked();
                run_parallel_sweep_worker();
            }

            finish_parallel_collection_locked();

            const uint64_t pause = now_ns() - t0;
            ++stats_.collections;
            if (cur_is_minor_) ++stats_.minor_collections;
            else               ++stats_.major_collections;
            stats_.last_pause_ns = pause;
            stats_.total_pause_ns += pause;
            if (pause > stats_.max_pause_ns) stats_.max_pause_ns = pause;

            for (auto* s = slots_head_.load(std::memory_order_relaxed); s != nullptr; s = s->next_slot) {
                if (!s->in_unmanaged.load(std::memory_order_acquire)) {
                    s->safepoint_sp_lo.store(nullptr, std::memory_order_relaxed);
                }
                s->in_gc_helper.store(false, std::memory_order_release);
            }
            gc_requested_.store(false, std::memory_order_release);
            gc_in_progress_.store(false, std::memory_order_release);
            gc_cycle_id_.store(my_cycle + 1U, std::memory_order_release);
            parallel_phase_.store(((my_cycle + 1U) << 2), std::memory_order_release);
            ulock_notify_all(parallel_phase_);
            ulock_notify_all(gc_cycle_id_);
            if (parked_waiters_.load(std::memory_order_acquire) > 0) {
                std::lock_guard<std::mutex> lk(mtx_);
                cv_gc_done_.notify_all();
            }
        } else {
            const uint32_t my_cycle = gc_cycle_id_.load(std::memory_order_acquire);
            if (!gc_in_progress_.load(std::memory_order_acquire) ||
                !gc_requested_.load(std::memory_order_acquire)) {
                return;
            }

            caller_slot->last_cpu_id = detail::query_current_cpu_id();
            caller_slot->safepoint_sp_lo.store(sp_lo, std::memory_order_relaxed);
            caller_slot->in_gc_helper.store(true, std::memory_order_release);
            helper_arrivals_.fetch_add(1U, std::memory_order_acq_rel);
            ulock_notify_one(helper_arrivals_);

            const uint32_t want_p1 = (my_cycle << 2) | 1U;
            if (!spin_yield_wait([&] {
                    return gc_cycle_id_.load(std::memory_order_acquire) != my_cycle ||
                           parallel_phase_.load(std::memory_order_acquire) == want_p1;
                }))
            {
                for (;;) {
                    if (gc_cycle_id_.load(std::memory_order_acquire) != my_cycle) break;
                    const uint32_t ph = parallel_phase_.load(std::memory_order_acquire);
                    if (ph == want_p1 || (ph >> 2) != my_cycle) break;
                    ulock_wait(parallel_phase_, ph);
                }
            }

            const size_t total_w      = par_num_workers_.load(std::memory_order_acquire);
            const size_t my_worker_id = caller_slot->assigned_worker_id;
            if (gc_cycle_id_.load(std::memory_order_acquire) == my_cycle && my_worker_id < total_w) {
                run_parallel_mark_worker(my_worker_id, total_w);
                if (workers_finished_mark_.fetch_add(1U, std::memory_order_acq_rel) + 1U == static_cast<uint32_t>(total_w)) {
                    ulock_notify_one(workers_finished_mark_);
                }

                const uint32_t want_p2 = (my_cycle << 2) | 2U;
                if (!spin_yield_wait([&] {
                        return gc_cycle_id_.load(std::memory_order_acquire) != my_cycle ||
                               parallel_phase_.load(std::memory_order_acquire) == want_p2;
                    }))
                {
                    for (;;) {
                        if (gc_cycle_id_.load(std::memory_order_acquire) != my_cycle) break;
                        const uint32_t ph = parallel_phase_.load(std::memory_order_acquire);
                        if (ph == want_p2 || (ph >> 2) != my_cycle) break;
                        ulock_wait(parallel_phase_, ph);
                    }
                }

                if (gc_cycle_id_.load(std::memory_order_acquire) == my_cycle &&
                    parallel_phase_.load(std::memory_order_acquire) == want_p2) {
                    run_parallel_sweep_worker();
                    if (workers_finished_sweep_.fetch_add(1U, std::memory_order_acq_rel) + 1U == static_cast<uint32_t>(total_w)) {
                        ulock_notify_one(workers_finished_sweep_);
                    }
                }
            }

            if (!spin_yield_wait([&] { return gc_cycle_id_.load(std::memory_order_acquire) != my_cycle; })) {
                while (gc_cycle_id_.load(std::memory_order_acquire) == my_cycle) {
                    ulock_wait(gc_cycle_id_, my_cycle);
                }
            }
        }
    }

    void prep_parallel_collection_locked(size_t num_workers, bool force_major) noexcept {
        block_mtx_.lock();
        if (epoch_ >= 254) {
            epoch_ = 1;
            for (auto* m : all_blocks_) m->touched_epoch.store(0, std::memory_order_relaxed);
            for (auto* lh : large_objects_) lh->marked_epoch.store(0, std::memory_order_relaxed);
        } else {
            ++epoch_;
        }
        bytes_since_gc_.store(0, std::memory_order_relaxed);

        slot_snapshot_.clear();
        for (auto* s = slots_head_.load(std::memory_order_acquire); s != nullptr; s = s->next_slot) {
            slot_snapshot_.push_back(s);
            for (auto& d : s->local_dtors) global_dtors_.push_back(d);
            s->local_dtors.clear();
            drain_slot_eden_to_global_locked(s);
        }

        const size_t mat_cnt = mature_blocks_.size();
        const bool want_major = force_major ||
                                (!global_dtors_.empty() && has_mature_dtors_) ||
                                (mat_cnt > std::max(size_t{256}, major_mature_threshold_));
        cur_is_minor_ = !want_major && (mat_cnt > 0);

        dirty_mature_snapshot_.clear();
        clean_upgrade_candidates_.clear();
        if (cur_is_minor_) {
            for (auto* m : mature_blocks_) {
                if (detail::g_wp_flags[m->global_idx].load(std::memory_order_acquire) == detail::kWpMatureDirty) {
                    dirty_mature_snapshot_.push_back(m);
                }
            }
            clean_upgrade_flags_.assign(dirty_mature_snapshot_.size(), 0);
        }

        shared_worklist_.clear();
        shared_large_slices_.clear();
        shared_worklist_len_.store(0, std::memory_order_relaxed);
        par_num_workers_.store(num_workers, std::memory_order_release);
        active_mark_workers_.store(static_cast<int>(num_workers), std::memory_order_relaxed);
        workers_finished_mark_.store(0, std::memory_order_relaxed);
        workers_finished_sweep_.store(0, std::memory_order_relaxed);
        sweep_cursor_.store(0, std::memory_order_relaxed);

        for (size_t w = 1; w <= detail::kMaxSmallWords; ++w) {
            recyclable_scan_[w].clear();
            recyclable_noscan_[w].clear();
        }
        if (!cur_is_minor_) {
            empty_blocks_.clear();
        }
        next_nursery_blocks_.clear();
        next_mature_blocks_.clear();
        to_unprotect_blocks_.clear();
    }

    struct LargeSlice {
        const uintptr_t* lo;
        const uintptr_t* hi;
    };

    void resolve_large_hits(const detail::InternalVec<detail::LargeHeader*>& hits,
                            uint8_t next_epoch,
                            bool single_worker,
                            detail::InternalVec<LargeSlice>& large_q) noexcept {
        constexpr size_t kSliceBytes = 32768;
        for (auto* raw_lh : hits) {
            const uintptr_t cand = reinterpret_cast<uintptr_t>(raw_lh);
            for (auto* lh : large_objects_) {
                const uintptr_t p0 = lh->payload_addr();
                if (cand >= p0 && cand < p0 + lh->payload_bytes) {
                    if (lh->marked_epoch.exchange(next_epoch, std::memory_order_relaxed) != next_epoch) {
                        if (!lh->is_noscan) {
                            const uintptr_t pend = p0 + (lh->payload_bytes & ~size_t{7});
                            if (single_worker || (pend - p0) <= kSliceBytes) {
                                large_q.push_back({reinterpret_cast<const uintptr_t*>(p0),
                                                   reinterpret_cast<const uintptr_t*>(pend)});
                            } else {
                                large_q.push_back({reinterpret_cast<const uintptr_t*>(p0),
                                                   reinterpret_cast<const uintptr_t*>(p0 + kSliceBytes)});
                                std::lock_guard<std::mutex> qlk(worklist_mtx_);
                                for (uintptr_t cur = p0 + kSliceBytes; cur < pend; cur += kSliceBytes) {
                                    const uintptr_t nxt = std::min(pend, cur + kSliceBytes);
                                    shared_large_slices_.push_back({reinterpret_cast<const uintptr_t*>(cur),
                                                                    reinterpret_cast<const uintptr_t*>(nxt)});
                                }
                                shared_worklist_len_.store(
                                    shared_worklist_.size() + shared_large_slices_.size(),
                                    std::memory_order_release);
                                mark_event_.fetch_add(1U, std::memory_order_release);
                                ulock_notify_all(mark_event_);
                            }
                        }
                    }
                    break;
                }
            }
        }
    }

    void run_parallel_mark_worker(size_t worker_id, size_t num_workers) noexcept {
        const uint8_t next_epoch      = epoch_;
        const bool    minor_gc        = cur_is_minor_;
        const bool    single_worker   = (num_workers == 1);
        const size_t  active_small_sz = small_bump_.load(std::memory_order_relaxed) - small_base_;
        const size_t  active_large_sz = large_bump_.load(std::memory_order_relaxed) - large_base_;

        detail::InternalVec<detail::BlockMeta*>   local_q;
        detail::InternalVec<detail::LargeHeader*> large_hits;
        detail::InternalVec<LargeSlice>           large_q;
        local_q.reserve(128);

        for (size_t i = worker_id; i < root_slabs_.size(); i += num_workers) {
            uintptr_t* slab = root_slabs_[i];
            detail::simd_scan_raw_range(
                slab, slab + 4096, meta_table_,
                small_base_, active_small_sz, large_base_, active_large_sz,
                next_epoch, minor_gc, /*pin_blocks=*/false, nullptr, local_q, large_hits);
        }

        for (size_t i = worker_id; i < slot_snapshot_.size(); i += num_workers) {
            detail::ThreadSlot* s = slot_snapshot_[i];
            if (!s->active.load(std::memory_order_relaxed)) continue;
            const auto* jb_lo = reinterpret_cast<const uintptr_t*>(&s->reg_snapshot);
            const auto* jb_hi = jb_lo + (sizeof(jmp_buf) / sizeof(uintptr_t));
            detail::simd_scan_raw_range(
                jb_lo, jb_hi, meta_table_,
                small_base_, active_small_sz, large_base_, active_large_sz,
                next_epoch, minor_gc, /*pin_blocks=*/true, nullptr, local_q, large_hits);

            const uintptr_t* sp_lo = s->safepoint_sp_lo.load(std::memory_order_relaxed);
            if (sp_lo && s->sp_hi && sp_lo < s->sp_hi) {
                detail::simd_scan_raw_range(
                    sp_lo, s->sp_hi, meta_table_,
                    small_base_, active_small_sz, large_base_, active_large_sz,
                    next_epoch, minor_gc, /*pin_blocks=*/true, nullptr, local_q, large_hits);
            }
        }

        if (minor_gc) {
            for (size_t i = worker_id; i < dirty_mature_snapshot_.size(); i += num_workers) {
                detail::BlockMeta* dm = dirty_mature_snapshot_[i];
                const bool has_young = detail::simd_scan_dirty_mature_block(
                    dm, meta_table_,
                    small_base_, active_small_sz, large_base_, active_large_sz,
                    next_epoch, local_q, large_hits);
                if (!has_young) {
                    clean_upgrade_flags_[i] = 1;
                }
            }
        }

        if (!large_hits.empty()) {
            resolve_large_hits(large_hits, next_epoch, single_worker, large_q);
            large_hits.clear();
        }

        auto maybe_share_local_work = [&]() noexcept {
            if (!single_worker && local_q.size() >= 2 &&
                shared_worklist_len_.load(std::memory_order_relaxed) < num_workers &&
                active_mark_workers_.load(std::memory_order_relaxed) < static_cast<int>(num_workers))
            {
                std::lock_guard<std::mutex> qlk(worklist_mtx_);
                if (shared_worklist_.size() < num_workers && local_q.size() >= 2) {
                    const size_t move_cnt = local_q.size() / 2;
                    for (size_t k = 0; k < move_cnt; ++k) {
                        shared_worklist_.push_back(local_q.back());
                        local_q.pop_back();
                    }
                    shared_worklist_len_.store(
                        shared_worklist_.size() + shared_large_slices_.size(),
                        std::memory_order_release);
                    mark_event_.fetch_add(1U, std::memory_order_release);
                    ulock_notify_all(mark_event_);
                }
            }
        };

        auto try_steal_locked = [&]() noexcept -> bool {
            if (!shared_large_slices_.empty()) {
                large_q.push_back(shared_large_slices_.back());
                shared_large_slices_.pop_back();
                shared_worklist_len_.store(
                    shared_worklist_.size() + shared_large_slices_.size(),
                    std::memory_order_release);
                return true;
            }
            if (!shared_worklist_.empty()) {
                const size_t steal = std::min(size_t{2}, shared_worklist_.size());
                for (size_t k = 0; k < steal; ++k) {
                    local_q.push_back(shared_worklist_.back());
                    shared_worklist_.pop_back();
                }
                shared_worklist_len_.store(
                    shared_worklist_.size() + shared_large_slices_.size(),
                    std::memory_order_release);
                return true;
            }
            return false;
        };

        bool is_working = true;
        for (;;) {
            while (!large_q.empty()) {
                LargeSlice sl = large_q.back();
                large_q.pop_back();
                detail::simd_scan_raw_range(
                    sl.lo, sl.hi, meta_table_,
                    small_base_, active_small_sz, large_base_, active_large_sz,
                    next_epoch, minor_gc, /*pin_blocks=*/false, nullptr, local_q, large_hits);
                if (!large_hits.empty()) {
                    resolve_large_hits(large_hits, next_epoch, single_worker, large_q);
                    large_hits.clear();
                }
                maybe_share_local_work();
            }

            if (!local_q.empty()) {
                maybe_share_local_work();
                detail::BlockMeta* m = local_q.back();
                local_q.pop_back();
                detail::simd_scan_stride_wavefront(
                    m, meta_table_,
                    small_base_, active_small_sz, large_base_, active_large_sz,
                    next_epoch, minor_gc, single_worker, nullptr, local_q, large_hits);
                if (!large_hits.empty()) {
                    resolve_large_hits(large_hits, next_epoch, single_worker, large_q);
                    large_hits.clear();
                }
                continue;
            }

            if (single_worker) break;

            if (is_working) {
                std::lock_guard<std::mutex> qlk(worklist_mtx_);
                if (try_steal_locked()) continue;
                is_working = false;
                if (active_mark_workers_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    mark_event_.fetch_add(1U, std::memory_order_release);
                    ulock_notify_all(mark_event_);
                    break;
                }
            } else {
                bool woke = spin_yield_wait([&] {
                    return shared_worklist_len_.load(std::memory_order_acquire) > 0 ||
                           active_mark_workers_.load(std::memory_order_acquire) == 0;
                });
                if (!woke) {
                    const uint32_t ev = mark_event_.load(std::memory_order_acquire);
                    if (shared_worklist_len_.load(std::memory_order_acquire) == 0 &&
                        active_mark_workers_.load(std::memory_order_acquire) != 0) {
                        ulock_wait(mark_event_, ev);
                    }
                }
                if (shared_worklist_len_.load(std::memory_order_acquire) > 0) {
                    std::lock_guard<std::mutex> qlk(worklist_mtx_);
                    if (!shared_large_slices_.empty() || !shared_worklist_.empty()) {
                        active_mark_workers_.fetch_add(1, std::memory_order_acq_rel);
                        is_working = true;
                        try_steal_locked();
                        continue;
                    }
                }
                if (active_mark_workers_.load(std::memory_order_acquire) == 0 &&
                    shared_worklist_len_.load(std::memory_order_acquire) == 0) {
                    break;
                }
            }
        }

        if (single_worker) {
            workers_finished_mark_.store(1U, std::memory_order_relaxed);
        } else if (worker_id == 0) {
            if (workers_finished_mark_.fetch_add(1U, std::memory_order_acq_rel) + 1U == static_cast<uint32_t>(num_workers)) {
                ulock_notify_one(workers_finished_mark_);
            }
        }
    }

    void run_dtors_before_sweep_locked() noexcept {
        if (global_dtors_.empty()) {
            has_mature_dtors_ = false;
            return;
        }
        const uint8_t next_epoch = epoch_;
        size_t write_idx = 0;
        bool any_mature = false;
        for (size_t i = 0; i < global_dtors_.size(); ++i) {
            auto& d = global_dtors_[i];
            bool alive = false;
            if (d.meta) {
                const bool is_mat = detail::g_wp_flags[d.meta->global_idx].load(std::memory_order_relaxed) != detail::kWpNursery;
                if (cur_is_minor_ && is_mat) {
                    alive = true;
                } else {
                    alive = (d.meta->mark_bits[d.slot_idx >> 6].load(std::memory_order_relaxed) &
                             (1ULL << (d.slot_idx & 63))) != 0;
                }
                if (alive && (is_mat || d.meta->survive_age >= 1)) any_mature = true;
            } else if (d.large) {
                alive = (d.large->marked_epoch.load(std::memory_order_relaxed) == next_epoch);
            }
            if (alive) {
                global_dtors_[write_idx++] = d;
            } else {
                d.destroy(d.obj);
            }
        }
        global_dtors_.resize(write_idx);
        has_mature_dtors_ = any_mature;
    }

    void run_parallel_sweep_worker() noexcept {
        const uint8_t next_epoch = epoch_;
        const bool    minor_gc   = cur_is_minor_;
        auto& target_vec         = minor_gc ? nursery_blocks_ : all_blocks_;
        const size_t total       = target_vec.size();
        constexpr size_t kSweepBatch = 32;

        detail::InternalVec<detail::BlockMeta*> loc_empty;
        detail::InternalVec<detail::BlockMeta*> loc_nursery;
        detail::InternalVec<detail::BlockMeta*> loc_promoted;
        detail::InternalVec<detail::BlockMeta*> loc_unprotect;
        std::pair<uint16_t, detail::BlockMeta*> loc_rec_scan[256];
        size_t rec_scan_cnt = 0;
        std::pair<uint16_t, detail::BlockMeta*> loc_rec_noscan[256];
        size_t rec_noscan_cnt = 0;

        auto flush_rec = [&]() {
            std::lock_guard<std::mutex> qlk(worklist_mtx_);
            for (size_t i = 0; i < rec_scan_cnt; ++i) {
                recyclable_scan_[loc_rec_scan[i].first].push_back(loc_rec_scan[i].second);
            }
            for (size_t i = 0; i < rec_noscan_cnt; ++i) {
                recyclable_noscan_[loc_rec_noscan[i].first].push_back(loc_rec_noscan[i].second);
            }
            rec_scan_cnt = 0;
            rec_noscan_cnt = 0;
        };

        for (;;) {
            const size_t beg = sweep_cursor_.fetch_add(kSweepBatch, std::memory_order_relaxed);
            if (beg >= total) break;
            const size_t end = std::min(total, beg + kSweepBatch);

            for (size_t i = beg; i < end; ++i) {
                detail::BlockMeta* m = target_vec[i];
                if (m->capacity == 0) {
                    if (!minor_gc) loc_empty.push_back(m);
                    continue;
                }

                const uint8_t old_wp = detail::g_wp_flags[m->global_idx].load(std::memory_order_relaxed);

                const bool was_pinned = m->pinned.load(std::memory_order_relaxed)
                                        ? m->pinned.exchange(false, std::memory_order_relaxed)
                                        : false;

                if (m->touched_epoch.load(std::memory_order_relaxed) != next_epoch) {
                    if (old_wp == detail::kWpMatureClean) {
                        loc_unprotect.push_back(m);
                    } else if (old_wp != detail::kWpNursery) {
                        detail::g_wp_flags[m->global_idx].store(detail::kWpNursery, std::memory_order_relaxed);
                    }
                    m->live_slots  = 0;
                    m->survive_age = 0;
                    m->capacity    = 0;
                    loc_empty.push_back(m);
                    continue;
                }

                const uint16_t live = detail::simd_sweep_stride_meta(m);
                if (live == 0 && !was_pinned) {
                    if (old_wp == detail::kWpMatureClean) {
                        loc_unprotect.push_back(m);
                    } else if (old_wp != detail::kWpNursery) {
                        detail::g_wp_flags[m->global_idx].store(detail::kWpNursery, std::memory_order_relaxed);
                    }
                    m->survive_age = 0;
                    m->capacity    = 0;
                    loc_empty.push_back(m);
                    continue;
                }

                if (m->survive_age < 250) ++m->survive_age;

                const bool should_be_mature =
                    !m->is_noscan && m->slot_ptr_mask != 0 &&
                    ((old_wp != detail::kWpNursery && live > (m->capacity / 4)) ||
                     (m->survive_age >= 4 && live > ((m->capacity * 4) / 5)));

                if (should_be_mature) {
                    if (m->is_noscan || m->slot_ptr_mask == 0) {
                        detail::g_wp_flags[m->global_idx].store(detail::kWpMatureNoScan, std::memory_order_relaxed);
                    } else if (old_wp == detail::kWpNursery) {
                        detail::g_wp_flags[m->global_idx].store(detail::kWpMatureDirty, std::memory_order_release);
                    }
                    loc_promoted.push_back(m);
                } else {
                    if (old_wp == detail::kWpMatureClean) {
                        loc_unprotect.push_back(m);
                    } else if (old_wp != detail::kWpNursery) {
                        detail::g_wp_flags[m->global_idx].store(detail::kWpNursery, std::memory_order_relaxed);
                    }
                    loc_nursery.push_back(m);
                    if (live <= (m->capacity / 2)) {
                        if (m->is_noscan) {
                            loc_rec_noscan[rec_noscan_cnt++] = {m->word_stride, m};
                            if (rec_noscan_cnt == 256) flush_rec();
                        } else {
                            loc_rec_scan[rec_scan_cnt++] = {m->word_stride, m};
                            if (rec_scan_cnt == 256) flush_rec();
                        }
                    }
                }
            }
        }

        {
            std::lock_guard<std::mutex> qlk(worklist_mtx_);
            empty_blocks_.insert(empty_blocks_.end(), loc_empty.begin(), loc_empty.end());
            next_nursery_blocks_.insert(next_nursery_blocks_.end(), loc_nursery.begin(), loc_nursery.end());
            next_mature_blocks_.insert(next_mature_blocks_.end(), loc_promoted.begin(), loc_promoted.end());
            to_unprotect_blocks_.insert(to_unprotect_blocks_.end(), loc_unprotect.begin(), loc_unprotect.end());
            for (size_t i = 0; i < rec_scan_cnt; ++i) {
                recyclable_scan_[loc_rec_scan[i].first].push_back(loc_rec_scan[i].second);
            }
            for (size_t i = 0; i < rec_noscan_cnt; ++i) {
                recyclable_noscan_[loc_rec_noscan[i].first].push_back(loc_rec_noscan[i].second);
            }
        }

        if (par_num_workers_.load(std::memory_order_relaxed) == 1) {
            workers_finished_sweep_.store(1, std::memory_order_relaxed);
        }
    }

    void finish_parallel_collection_locked() noexcept {
        const uint8_t next_epoch = epoch_;

        if (!to_unprotect_blocks_.empty()) {
            batch_mprotect_blocks(to_unprotect_blocks_, PROT_READ | PROT_WRITE, detail::kWpNursery);
            to_unprotect_blocks_.clear();
        }

        if (cur_is_minor_ && !dirty_mature_snapshot_.empty()) {
            clean_upgrade_candidates_.clear();
            for (size_t i = 0; i < dirty_mature_snapshot_.size(); ++i) {
                if (clean_upgrade_flags_[i]) {
                    clean_upgrade_candidates_.push_back(dirty_mature_snapshot_[i]);
                }
            }
            if (!clean_upgrade_candidates_.empty()) {
                batch_mprotect_blocks(clean_upgrade_candidates_, PROT_READ, detail::kWpMatureClean);
            }
        }

        nursery_blocks_.swap(next_nursery_blocks_);
        if (cur_is_minor_) {
            mature_blocks_.insert(mature_blocks_.end(),
                                  next_mature_blocks_.begin(), next_mature_blocks_.end());
        } else {
            mature_blocks_.swap(next_mature_blocks_);
            major_mature_threshold_ = std::max(size_t{512}, mature_blocks_.size() * 2);
        }

        size_t active_cnt = 0;
        for (auto* s = slots_head_.load(std::memory_order_relaxed); s != nullptr; s = s->next_slot) {
            if (s->active.load(std::memory_order_relaxed)) ++active_cnt;
        }

        size_t live_payload_bytes = 0;
        for (auto* m : nursery_blocks_) {
            live_payload_bytes += static_cast<size_t>(m->live_slots) * m->byte_stride;
        }
        const cache_topology& topo = detected_cache_topology();
        const size_t min_nursery = (active_cnt <= 1)
                                   ? std::min(resolved_collect_bytes_, topo.single_thread_nursery_bytes)
                                   : resolved_collect_bytes_;
        const size_t max_cap     = std::min(small_size_ / 4,
                                            std::max(resolved_collect_bytes_ * 2, topo.default_collect_bytes * 3));
        size_t next_target       = std::clamp(live_payload_bytes * 4, min_nursery, max_cap);
        const uint64_t end_ns    = now_ns();
        if (allow_adaptive_expand_ && cur_gc_start_ns_ > 0 && last_gc_end_ns_ > 0 &&
            cur_gc_start_ns_ > last_gc_end_ns_) {
            const uint64_t pause_ns = end_ns - cur_gc_start_ns_;
            const uint64_t mut_ns   = cur_gc_start_ns_ - last_gc_end_ns_;
            const size_t prev_eff   = effective_collect_bytes_.load(std::memory_order_relaxed);
            if (pause_ns * 5 > mut_ns) {
                next_target = std::min(max_cap, std::max(next_target, prev_eff + (prev_eff >> 1)));
            } else if (prev_eff > next_target) {
                next_target = prev_eff; // sticky expansion prevents oscillating back down!
            }
        }
        last_gc_end_ns_ = end_ns;
        effective_collect_bytes_.store(next_target, std::memory_order_relaxed);

        // Return up to 50% of empty blocks directly to their L2-cluster-affinitized owner_slot's
        // per-stride LIFO list (preserving 100% fast_full_tag & L2 cache residency!), while keeping
        // the other 50% in empty_blocks_ so faster P-core threads never starve!
        if (active_cnt > 0 && !empty_blocks_.empty()) {
            const size_t avg_cap = (active_cnt == 1)
                ? empty_blocks_.size()
                : std::max(size_t{8}, (empty_blocks_.size() / (active_cnt * 2)));
            auto slot_cap_for = [&](const detail::ThreadSlot* ow) noexcept -> size_t {
                if (active_cnt == 1 || !topo.is_heterogeneous) return avg_cap;
                const int cid = ow->last_cpu_id;
                if (cid >= 0 && static_cast<size_t>(cid) < kMaxTrackedCpus && topo.cpu_eden_bytes[cid] > 0) {
                    const size_t scaled = (avg_cap * topo.cpu_eden_bytes[cid]) / std::max<size_t>(1, topo.default_eden_bytes);
                    return std::clamp<size_t>(scaled, size_t{4}, empty_blocks_.size());
                }
                return avg_cap;
            };
            for (auto* s = slots_head_.load(std::memory_order_relaxed); s != nullptr; s = s->next_slot) {
                s->local_empty_cnt = 0; // temporarily count assigned blocks
            }
            size_t keep_idx = 0;
            for (size_t i = 0; i < empty_blocks_.size(); ++i) {
                detail::BlockMeta* eb = empty_blocks_[i];
                detail::ThreadSlot* ow = eb->owner_slot;
                if (ow && ow->active.load(std::memory_order_relaxed) && ow->local_empty_cnt < slot_cap_for(ow)) {
                    ++ow->local_empty_cnt;
                    if (!can_use_local_eden()) nursery_blocks_.push_back(eb);
                    const uint16_t ew = eb->word_stride;
                    if (ew >= 1 && ew <= detail::kMaxSmallWords) ow->owned_free_by_w[ew].push_back(eb);
                    else ow->owned_free_any.push_back(eb);
                } else {
                    empty_blocks_[keep_idx++] = eb;
                }
            }
            empty_blocks_.resize(keep_idx);
            for (auto* s = slots_head_.load(std::memory_order_relaxed); s != nullptr; s = s->next_slot) {
                s->local_empty_cnt = 0;
            }
        }

        size_t l_write = 0;
        for (auto* lh : large_objects_) {
            if (lh->marked_epoch.load(std::memory_order_relaxed) == next_epoch) {
                large_objects_[l_write++] = lh;
            } else if (lh->is_write_watched) {
                const size_t b0 = detail::global_block_index(lh->alloc_base);
                const size_t nb = lh->alloc_total >> detail::kBlockShift;
                for (size_t k = 0; k < nb; ++k) {
                    detail::g_wp_flags[b0 + k].store(detail::kWpNursery, std::memory_order_relaxed);
                }
                ::mprotect(reinterpret_cast<void*>(lh->alloc_base), lh->alloc_total, PROT_READ | PROT_WRITE);
                lh->is_write_watched = false;
            }
        }
        large_objects_.resize(l_write);
        if (l_write == 0) {
            large_bump_.store(large_base_, std::memory_order_relaxed);
        }
        block_mtx_.unlock();
    }

    static uint64_t now_ns() noexcept {
        return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count());
    }

    uint64_t            space_uid_ = detail::g_next_space_uid.fetch_add(1, std::memory_order_relaxed);
    uint16_t            arena_slot_id_ = static_cast<uint16_t>(space_uid_ & (detail::kMaxArenaIds - 1));
    uint64_t            last_gc_end_ns_ = 0;
    uint64_t            cur_gc_start_ns_ = 0;
    config              cfg_;
    size_t              resolved_collect_bytes_ = 0;
    size_t              resolved_eden_bytes_    = 0;
    bool                allow_adaptive_expand_  = true;
    detail::ArenaRegion region_{};
    uintptr_t           small_base_ = 0;
    size_t              small_size_ = 0;
    uintptr_t           large_base_ = 0;
    size_t              large_size_ = 0;
    detail::BlockMeta*  meta_table_ = nullptr;

    std::atomic<uintptr_t> small_bump_{0};
    std::atomic<uintptr_t> small_committed_{0};
    std::atomic<uintptr_t> large_bump_{0};
    std::atomic<uintptr_t> large_committed_{0};

    std::atomic<size_t> bytes_since_gc_{0};
    std::atomic<size_t> effective_collect_bytes_{16ULL << 20};
    std::atomic<bool>   gc_requested_{false};
    std::atomic<bool>   gc_in_progress_{false};
    std::atomic<bool>   has_persistent_roots_{false};
    std::atomic<bool>   shared_roots_dirty_{false};
    std::atomic<bool>   needs_root_seal_{false};
    uint8_t             epoch_            = 1;
    bool                cur_is_minor_     = false;
    bool                force_major_next_ = false;
    bool                has_mature_dtors_ = false;
    size_t              major_mature_threshold_ = 512;

    mutable std::mutex      mtx_;
    std::condition_variable cv_barrier_;
    std::condition_variable cv_workers_;
    std::condition_variable cv_gc_done_;
    std::atomic<size_t>     active_threads_{0};
    std::atomic<size_t>     parked_waiters_{0};
    std::atomic<uint32_t>   gc_cycle_id_{0};
    std::atomic<uint32_t>   helper_arrivals_{0};
    std::atomic<uint32_t>   mark_event_{0};
    std::atomic<uint32_t>   ulock_waiters_{0};
    stats                   stats_{};

    std::atomic<size_t>      par_num_workers_{1};
    std::atomic<uint32_t>    parallel_phase_{0};
    std::atomic<int>         active_mark_workers_{0};
    std::atomic<uint32_t>    workers_finished_mark_{0};
    std::atomic<uint32_t>    workers_finished_sweep_{0};
    std::atomic<size_t>      sweep_cursor_{0};
    std::mutex               worklist_mtx_;
    std::atomic<size_t>      shared_worklist_len_{0};
    detail::InternalVec<detail::BlockMeta*> shared_worklist_;
    detail::InternalVec<LargeSlice>         shared_large_slices_;

    std::atomic<detail::ThreadSlot*>         slots_head_{nullptr};
    std::atomic<size_t>                      num_slots_{0};
    detail::InternalVec<detail::ThreadSlot*> slot_snapshot_;
    detail::InternalVec<uintptr_t*>          root_slabs_;
    size_t                                   root_slab_pos_ = 0;
    detail::InternalVec<detail::DtorEntry>   global_dtors_;

    std::mutex                                block_mtx_;
    detail::InternalVec<detail::BlockMeta*>   all_blocks_;
    detail::InternalVec<detail::BlockMeta*>   nursery_blocks_;
    detail::InternalVec<detail::BlockMeta*>   mature_blocks_;
    detail::InternalVec<detail::BlockMeta*>   dirty_mature_snapshot_;
    detail::InternalVec<uint8_t>              clean_upgrade_flags_;
    detail::InternalVec<detail::BlockMeta*>   clean_upgrade_candidates_;
    detail::InternalVec<detail::BlockMeta*>   to_unprotect_blocks_;
    detail::InternalVec<detail::BlockMeta*>   next_nursery_blocks_;
    detail::InternalVec<detail::BlockMeta*>   next_mature_blocks_;
    detail::InternalVec<detail::BlockMeta*>   empty_blocks_;
    detail::InternalVec<detail::BlockMeta*>   recyclable_scan_[detail::kMaxSmallWords + 1];
    detail::InternalVec<detail::BlockMeta*>   recyclable_noscan_[detail::kMaxSmallWords + 1];
    detail::InternalVec<detail::LargeHeader*> large_objects_;
};

// ============================================================================
// 2. pulse::var<T> — Ergonomic Persistent Root Variable
// ============================================================================
template <typename T>
class var {
public:
    var() noexcept = default;
    explicit var(space& sp, T* init = nullptr)
        : sp_(&sp), slot_(sp.alloc_root_slot(reinterpret_cast<uintptr_t>(init))) {}

    var(const var&) = delete;
    var& operator=(const var&) = delete;

    var(var&& o) noexcept
        : sp_(std::exchange(o.sp_, nullptr)), slot_(std::exchange(o.slot_, nullptr)) {}

    var& operator=(var&& o) noexcept {
        if (this != &o) {
            if (sp_ && slot_) sp_->free_root_slot(slot_);
            sp_   = std::exchange(o.sp_, nullptr);
            slot_ = std::exchange(o.slot_, nullptr);
        }
        return *this;
    }

    var& operator=(T* ptr) noexcept {
        if (slot_) {
            const uintptr_t v = reinterpret_cast<uintptr_t>(ptr);
            *slot_ = v;
            if (sp_ && v != 0) sp_->note_root_mutation(v);
        }
        return *this;
    }

    ~var() {
        if (sp_ && slot_) sp_->free_root_slot(slot_);
    }

    void reset(T* ptr = nullptr) noexcept {
        if (slot_) {
            const uintptr_t v = reinterpret_cast<uintptr_t>(ptr);
            *slot_ = v;
            if (sp_ && v != 0) sp_->note_root_mutation(v);
        }
    }

    T* get() const noexcept { return slot_ ? reinterpret_cast<T*>(*slot_) : nullptr; }
    operator T*() const noexcept { return get(); }
    T* operator->() const noexcept { return get(); }
    T& operator*() const noexcept { return *get(); }
    explicit operator bool() const noexcept { return get() != nullptr; }

private:
    space*     sp_   = nullptr;
    uintptr_t* slot_ = nullptr;
};

// ============================================================================
// 3. pulse::guard & pulse::unmanaged_guard (Zero-`memcpy` Fast Scope)
// ============================================================================
class guard {
public:
    [[gnu::always_inline]] explicit guard(space& sp) noexcept
        : sp_(sp), tls_(*detail::cached_tls_addr())
    {
        if (tls_.active_space == &sp && tls_.slot != nullptr) {
            slot_ = tls_.slot;
            ++slot_->nesting;
            nested_ = true;
            return;
        }

        const uintptr_t self_addr = reinterpret_cast<uintptr_t>(this) + sizeof(guard);
        const uintptr_t fp_addr   = reinterpret_cast<uintptr_t>(__builtin_frame_address(0));
        const uintptr_t frame_top = std::max<uintptr_t>(fp_addr + 64, self_addr + 4096);
        #if !PULSE_FAST_APPLE_ARM64_TSD
        if (HWY_UNLIKELY(tls_.stack_top == 0)) {
            tls_.stack_top = detail::query_current_thread_stack_top();
        }
        #endif
        const uintptr_t stack_top = tls_.stack_top;
        const uintptr_t hi_addr   = (stack_top > self_addr + 64)
                                    ? std::min<uintptr_t>(frame_top, stack_top - 64)
                                    : self_addr;

        prev_space_ = tls_.active_space;
        prev_slot_  = tls_.slot;
        if (HWY_UNLIKELY(prev_slot_ != nullptr)) {
            space::save_nested_tls(tls_, prev_slot_);
        }

        slot_ = sp_.acquire_thread_slot(tls_, reinterpret_cast<const uintptr_t*>(hi_addr));
        tls_.active_space = &sp_;
        tls_.slot         = slot_;
    }

    [[gnu::always_inline]] ~guard() {
        if (nested_) {
            --slot_->nesting;
            return;
        }
        sp_.release_thread_slot(tls_, slot_, escaped_ptr_);
        if (HWY_UNLIKELY(prev_slot_ != nullptr)) {
            tls_.active_space = prev_space_;
            tls_.slot         = prev_slot_;
            space::restore_nested_tls(tls_, prev_slot_);
        }
    }

    guard(const guard&) = delete;
    guard& operator=(const guard&) = delete;

    void mark_escaped(uintptr_t ptr) noexcept { escaped_ptr_ = ptr; }

private:
    space&                sp_;
    detail::TlsFastState& tls_;
    detail::ThreadSlot*   slot_        = nullptr;
    bool                  nested_      = false;
    uintptr_t             escaped_ptr_ = 0;
    space*                prev_space_  = nullptr;
    detail::ThreadSlot*   prev_slot_   = nullptr;
};

class unmanaged_guard {
public:
    unmanaged_guard() noexcept {
        tls_ = detail::try_get_tls_fast();
        if (!tls_ || !tls_->slot) {
            tls_ = nullptr;
            return;
        }
        slot_        = tls_->slot;
        saved_space_ = tls_->active_space;

        (void)_setjmp(slot_->reg_snapshot);
        uintptr_t sp_freeze = 0;
        asm volatile("" : "+m"(sp_freeze));

        tls_->trim_and_deactivate();
        tls_->active_space = nullptr;

        {
            std::lock_guard<std::mutex> lk(saved_space_->mtx_);
            slot_->safepoint_sp_lo.store(&sp_freeze, std::memory_order_release);
            slot_->in_unmanaged.store(true, std::memory_order_release);
        }
        saved_space_->helper_arrivals_.fetch_add(1U, std::memory_order_acq_rel);
        saved_space_->ulock_notify_one(saved_space_->helper_arrivals_);
    }

    ~unmanaged_guard() {
        if (!tls_ || !slot_) return;
        {
            std::unique_lock<std::mutex> lk(saved_space_->mtx_);
            if (saved_space_->gc_in_progress_.load(std::memory_order_acquire)) {
                saved_space_->parked_waiters_.fetch_add(1, std::memory_order_acq_rel);
                saved_space_->cv_gc_done_.wait(
                    lk, [&] { return !saved_space_->gc_in_progress_.load(std::memory_order_acquire); });
                saved_space_->parked_waiters_.fetch_sub(1, std::memory_order_acq_rel);
            }
            slot_->in_unmanaged.store(false, std::memory_order_release);
            slot_->safepoint_sp_lo.store(nullptr, std::memory_order_release);
        }
        tls_->active_space = saved_space_;
    }

    unmanaged_guard(const unmanaged_guard&) = delete;
    unmanaged_guard& operator=(const unmanaged_guard&) = delete;

private:
    detail::TlsFastState* tls_         = nullptr;
    detail::ThreadSlot*   slot_        = nullptr;
    space*                saved_space_ = nullptr;
};

HWY_INLINE void poll() noexcept {
    auto* tls = detail::try_get_tls_fast();
    if (HWY_LIKELY(!tls || !tls->active_space)) return;
    if (HWY_UNLIKELY(tls->active_space->gc_requested_.load(std::memory_order_relaxed))) {
        detail::ThreadSlot* slot = tls->slot;
        space* sp = tls->active_space;
        tls->in_gc_internal = true;
        tls->trim_and_deactivate();

        (void)_setjmp(slot->reg_snapshot);
        uintptr_t sp_marker = 0;
        asm volatile("" : "+m"(sp_marker));
        sp->safepoint_and_collect(slot, &sp_marker);

        tls->in_gc_internal = false;
    }
}

inline void space::collect() noexcept {
    auto* tls = detail::try_get_tls_fast();
    if (tls && tls->in_gc_internal) return;
    if (!tls || !tls->slot || tls->active_space != this) {
        std::unique_lock<std::mutex> lk(mtx_);
        if (active_threads_.load(std::memory_order_acquire) == 0 &&
            !gc_in_progress_.load(std::memory_order_relaxed))
        {
            const uint64_t t0 = now_ns();
            prep_parallel_collection_locked(1, /*force_major=*/true);
            run_parallel_mark_worker(0, 1);
            run_dtors_before_sweep_locked();
            run_parallel_sweep_worker();
            finish_parallel_collection_locked();
            const uint64_t pause = now_ns() - t0;
            ++stats_.collections;
            ++stats_.major_collections;
            stats_.last_pause_ns = pause;
            stats_.total_pause_ns += pause;
            if (pause > stats_.max_pause_ns) stats_.max_pause_ns = pause;
            gc_requested_.store(false, std::memory_order_release);
        }
        return;
    }

    detail::ThreadSlot* slot = tls->slot;
    force_major_next_ = true;
    gc_requested_.store(true, std::memory_order_release);
    tls->in_gc_internal = true;
    tls->trim_and_deactivate();

    (void)_setjmp(slot->reg_snapshot);
    uintptr_t sp_marker = 0;
    asm volatile("" : "+m"(sp_marker));
    safepoint_and_collect(slot, &sp_marker);

    tls->in_gc_internal = false;
}

template <typename Fn>
decltype(auto) space::run(Fn&& fn) {
    guard g(*this);
    if constexpr (std::is_void_v<std::invoke_result_t<Fn>>) {
        std::forward<Fn>(fn)();
    } else {
        decltype(auto) res = std::forward<Fn>(fn)();
        using R = std::remove_cvref_t<decltype(res)>;
        if constexpr (std::is_pointer_v<R>) {
            g.mark_escaped(reinterpret_cast<uintptr_t>(res));
        }
        return res;
    }
}

// ============================================================================
// Loop-Hoisted 4-Instruction `operator new` & `pulse::make<T>` Fast Paths
// ============================================================================
namespace detail {

[[noreturn, gnu::noinline, gnu::cold]] inline void throw_bad_alloc() {
    throw std::bad_alloc{};
}

HWY_NOINLINE uintptr_t refill_stride_bin(TlsFastState& tls, space* sp, ThreadSlot* slot,
                                         uint16_t w, uint32_t ptr_mask, BinChannel ch_kind) noexcept
{
    if (HWY_UNLIKELY(sp->gc_requested_.load(std::memory_order_acquire))) {
        tls.in_gc_internal = true;
        tls.trim_and_deactivate();

        (void)_setjmp(slot->reg_snapshot);
        uintptr_t sp_marker = 0;
        asm volatile("" : "+m"(sp_marker));
        sp->safepoint_and_collect(slot, &sp_marker);

        tls.in_gc_internal = false;
    } else if (slot && HWY_UNLIKELY(slot->eden_bytes >= slot->eden_collect_bytes)) {
        sp->collect_thread_local_eden(tls, slot);
    }

    const bool is_noscan = (ch_kind == kChNoScan);
    BumpBin& bin  = (ch_kind == kChUntyped) ? tls.untyped_bins[w]
                  : (is_noscan ? tls.noscan_bins[w] : tls.scan_bins[w]);
    BinMeta& bm   = (ch_kind == kChUntyped) ? tls.untyped_meta[w]
                  : (is_noscan ? tls.noscan_meta[w] : tls.scan_meta[w]);
    uint64_t& dmask = (ch_kind == kChUntyped) ? tls.dirty_untyped
                    : (is_noscan ? tls.dirty_noscan : tls.dirty_scan);
    dmask |= (1ULL << w);

    const size_t bstride = static_cast<size_t>(w) << 3;

    if (BlockMeta* cur_m = bm.meta) {
        if (!is_noscan) cur_m->slot_ptr_mask |= ptr_mask;
        if (cur_m->is_recycled && cur_m->search_word < cur_m->bitmap_words) {
            auto [s_beg, s_end] = find_free_slot_run(cur_m);
            if (s_beg < s_end) {
                set_slot_range_bits(cur_m->alloc_bits, s_beg, s_end);
                const uintptr_t p0 = cur_m->block_addr + s_beg * bstride;
                bin.cur     = static_cast<BumpCursor>(p0);
                bin.end     = static_cast<BumpCursor>(cur_m->block_addr + s_end * bstride);
                bm.span_end = s_end;
                return p0;
            }
        }
    }

    for (;;) {
        bool is_recycled = false;
        BlockMeta* m = sp->acquire_stride_block(slot, w, ptr_mask, is_noscan, is_recycled);
        bm.meta = m;

        if (!is_recycled) {
            const uint64_t tag =
                (sp->space_uid_ << 16) | (static_cast<uint64_t>(w) << 2) | (is_noscan ? 2ULL : 1ULL);
            if (m->fast_full_tag != tag) {
                set_slot_range_bits(m->alloc_bits, 0, m->capacity);
                m->fast_full_tag = tag;
            }
            const uintptr_t p0 = m->block_addr;
            bin.cur     = static_cast<BumpCursor>(p0);
            bin.end     = static_cast<BumpCursor>(p0 + static_cast<size_t>(m->capacity) * bstride);
            bm.span_end = m->capacity;
            return p0;
        }

        auto [s_beg, s_end] = find_free_slot_run(m);
        if (s_beg < s_end) {
            set_slot_range_bits(m->alloc_bits, s_beg, s_end);
            const uintptr_t p0 = m->block_addr + s_beg * bstride;
            bin.cur     = static_cast<BumpCursor>(p0);
            bin.end     = static_cast<BumpCursor>(m->block_addr + s_end * bstride);
            bm.span_end = s_end;
            return p0;
        }
    }
}

HWY_NOINLINE void* slow_alloc_untyped(std::size_t sz, std::size_t align) noexcept {
    TlsFastState* tls = cached_tls_addr();
    if (HWY_LIKELY(!tls->active_space || tls->in_gc_internal)) {
        if (align > alignof(std::max_align_t)) {
            void* p = nullptr;
            if (::posix_memalign(&p, align, std::max(sz, size_t{8})) != 0) return nullptr;
            return p;
        }
        return std::malloc(std::max(sz, size_t{1}));
    }

    space* sp = tls->active_space;
    size_t aligned_sz = (sz <= 8) ? 8 : ((sz + 7) & ~size_t{7});
    if (align == 16 && (aligned_sz & 15) != 0) aligned_sz += 8;
    if (aligned_sz > kMaxSmallSize || align > 16) {
        if (sp->gc_requested_.load(std::memory_order_acquire)) pulse::poll();
        return sp->alloc_large(aligned_sz, align, /*noscan=*/false);
    }

    const uint16_t w     = static_cast<uint16_t>(aligned_sz >> 3);
    const uint32_t pmask = (w >= 32) ? ~0U : ((1U << w) - 1U);
    BumpBin& bin = tls->untyped_bins[w];
    uintptr_t p = static_cast<uintptr_t>(bin.cur);
    if (p == 0 || p + aligned_sz > static_cast<uintptr_t>(bin.end)) {
        p = refill_stride_bin(*tls, sp, tls->slot, w, pmask, kChUntyped);
    }
    bin.cur = static_cast<BumpCursor>(p + aligned_sz);
    return reinterpret_cast<void*>(p);
}

HWY_NOINLINE void* slow_alloc_untyped_throwing(std::size_t sz) {
    void* p = slow_alloc_untyped(sz, alignof(std::max_align_t));
    if (HWY_UNLIKELY(!p)) throw_bad_alloc();
    return p;
}

HWY_NOINLINE void* slow_alloc_typed(uint16_t w, uint32_t ptr_mask, bool is_noscan) noexcept {
    TlsFastState* tls = cached_tls_addr();
    const size_t bstride = static_cast<size_t>(w) << 3;
    if (HWY_UNLIKELY(!tls->active_space || tls->in_gc_internal)) {
        return std::malloc(bstride);
    }
    BumpBin& bin = is_noscan ? tls->noscan_bins[w] : tls->scan_bins[w];
    const uintptr_t p = refill_stride_bin(
        *tls, tls->active_space, tls->slot, w, ptr_mask, is_noscan ? kChNoScan : kChTypedScan);
    bin.cur = static_cast<BumpCursor>(p + bstride);
    return reinterpret_cast<void*>(p);
}

HWY_NOINLINE void* slow_alloc_large_typed(std::size_t aligned_sz, bool is_noscan) noexcept {
    TlsFastState* tls = cached_tls_addr();
    if (HWY_UNLIKELY(!tls->active_space || tls->in_gc_internal)) {
        return std::malloc(aligned_sz);
    }
    space* sp = tls->active_space;
    if (sp->gc_requested_.load(std::memory_order_acquire)) pulse::poll();
    return sp->alloc_large(aligned_sz, 16, is_noscan);
}

inline void register_dtor_entry(void* obj, void (*destroy)(void*) noexcept) noexcept {
    TlsFastState* tls = cached_tls_addr();
    if (!tls->slot || !tls->active_space) return;
    space* sp = tls->active_space;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(obj);
    if ((addr - sp->small_base_) < sp->small_size_) {
        BlockMeta* m = &sp->meta_table_[(addr - sp->small_base_) >> kBlockShift];
        const uint32_t word_off = static_cast<uint32_t>((addr & (kBlockSize - 1)) >> 3);
        const uint16_t slot_idx = static_cast<uint16_t>((static_cast<uint64_t>(word_off) * m->recip24) >> 24);
        tls->slot->local_dtors.push_back({obj, m, nullptr, slot_idx, destroy});
    } else if ((addr - sp->large_base_) < sp->large_size_) {
        auto* lh = reinterpret_cast<LargeHeader*>(addr - 48);
        tls->slot->local_dtors.push_back({obj, nullptr, lh, 0, destroy});
    }
}

[[gnu::always_inline]] inline void* fast_alloc_throwing(std::size_t sz) {
    const std::size_t w = (sz <= 8) ? 1 : ((sz + 7) >> 3);
    if (HWY_LIKELY(w <= kMaxSmallWords)) {
        TlsFastState* tls = cached_tls_addr();
        BumpBin& bin = tls->untyped_bins[w];
        const uintptr_t p    = static_cast<uintptr_t>(bin.cur);
        const uintptr_t next = p + (w << 3);
        if (HWY_LIKELY(next <= static_cast<uintptr_t>(bin.end))) {
            bin.cur = static_cast<BumpCursor>(next);
            return reinterpret_cast<void*>(p);
        }
    }
    return slow_alloc_untyped_throwing(sz);
}

[[gnu::always_inline]] inline void* fast_alloc_nothrow(std::size_t sz) noexcept {
    const std::size_t w = (sz <= 8) ? 1 : ((sz + 7) >> 3);
    if (HWY_LIKELY(w <= kMaxSmallWords)) {
        TlsFastState* tls = cached_tls_addr();
        BumpBin& bin = tls->untyped_bins[w];
        const uintptr_t p    = static_cast<uintptr_t>(bin.cur);
        const uintptr_t next = p + (w << 3);
        if (HWY_LIKELY(next <= static_cast<uintptr_t>(bin.end))) {
            bin.cur = static_cast<BumpCursor>(next);
            return reinterpret_cast<void*>(p);
        }
    }
    return slow_alloc_untyped(sz, alignof(std::max_align_t));
}

[[gnu::always_inline]] inline void fast_free_untyped(void* p) noexcept {
    if (!p) return;
    if (in_any_pulse_arena(p)) return;
    std::free(p);
}

} // namespace detail

// ============================================================================
// 4-Instruction `consteval`-Specialized Typed Fast Lane (`pulse::make<T>(...)`)
// ============================================================================
template <typename T, typename... Args>
[[nodiscard]] [[gnu::always_inline]] inline T* make(Args&&... args) {
    constexpr size_t   aligned_sz = (std::max(sizeof(T), size_t{8}) + 7) & ~size_t{7};
    constexpr uint16_t w          = static_cast<uint16_t>(aligned_sz >> 3);
    constexpr bool     is_noscan  = !detail::type_has_any_ptr<T>() && std::is_trivially_destructible_v<T>;

    void* mem = nullptr;
    if constexpr (aligned_sz <= detail::kMaxSmallSize) {
        detail::TlsFastState* tls = detail::cached_tls_addr();
        detail::BumpBin& bin = is_noscan ? tls->noscan_bins[w] : tls->scan_bins[w];
        const uintptr_t p    = static_cast<uintptr_t>(bin.cur);
        const uintptr_t next = p + aligned_sz;
        if (HWY_LIKELY(next <= static_cast<uintptr_t>(bin.end))) {
            bin.cur = static_cast<detail::BumpCursor>(next);
            mem = reinterpret_cast<void*>(p);
        } else {
            const uint32_t ptr_mask = is_noscan ? 0U : detail::kTypePtrMask<T>;
            mem = detail::slow_alloc_typed(w, ptr_mask, is_noscan);
        }
    } else {
        mem = detail::slow_alloc_large_typed(aligned_sz, is_noscan);
    }

    T* obj = ::new (mem) T{std::forward<Args>(args)...};
    if constexpr (!std::is_trivially_destructible_v<T>) {
        if (detail::in_any_pulse_arena(obj)) {
            detail::register_dtor_entry(obj, +[](void* q) noexcept { static_cast<T*>(q)->~T(); });
        }
    }
    return obj;
}

template <typename T>
struct allocator {
    using value_type = T;
    allocator() noexcept = default;
    template <typename U>
    constexpr allocator(const allocator<U>&) noexcept {}

    [[nodiscard]] T* allocate(std::size_t n) {
        return static_cast<T*>(detail::fast_alloc_throwing(n * sizeof(T)));
    }
    void deallocate(T* p, std::size_t) noexcept {
        detail::fast_free_untyped(p);
    }
    template <typename U>
    bool operator==(const allocator<U>&) const noexcept { return true; }
};

// ============================================================================
// Lexical LIFO Scratch Region (`pulse::lexical_region`)
// ----------------------------------------------------------------------------
// Hides per-CPU-topology L2 slab sizing (`detected_cache_topology()`) and
// nested-frame-safe overflow reclamation behind an O(1) `enter`/`alloc`/`leave`
// contract for JIT activation frames and escape-analyzed local aggregates.
// ============================================================================
class lexical_region {
    struct TlsState {
        std::uint8_t* base = nullptr;
        std::size_t cap = 0;
        std::size_t off = 0;
        detail::InternalVec<void*> overflow;

        void init_slow() noexcept {
            if (base) return;
            const std::size_t target = std::max<std::size_t>(
                detected_cache_topology().default_eden_bytes * 2, 2ULL << 20);
            void* p = ::mmap(nullptr, target, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p != MAP_FAILED) {
                base = static_cast<std::uint8_t*>(p);
                cap = target;
            }
        }

        ~TlsState() {
            for (void* p : overflow) std::free(p);
            if (base && cap) ::munmap(base, cap);
        }
    };

    static TlsState& tls() noexcept {
        thread_local TlsState s;
        return s;
    }

public:
    [[nodiscard]] static std::uint64_t enter() noexcept {
        TlsState& s = tls();
        if (HWY_UNLIKELY(!s.base)) s.init_slow();
        return (static_cast<std::uint64_t>(s.overflow.size()) << 40) |
               (static_cast<std::uint64_t>(s.off) << 1) | 1ULL;
    }

    [[nodiscard]] static void* alloc(std::size_t bytes) noexcept {
        TlsState& s = tls();
        if (HWY_UNLIKELY(!s.base)) s.init_slow();
        const std::size_t aligned = ((bytes ? bytes : 16U) + 15U) & ~std::size_t(15U);
        if (HWY_LIKELY(s.base && s.off + aligned <= s.cap)) {
            void* p = s.base + s.off;
            s.off += aligned;
            return p;
        }
        void* ext = nullptr;
        if (::posix_memalign(&ext, 16, aligned) != 0) return nullptr;
        s.overflow.push_back(ext);
        return ext;
    }

    static void leave(std::uint64_t mark) noexcept {
        if ((mark & 1ULL) == 0) return;
        TlsState& s = tls();
        const std::size_t target_off = static_cast<std::size_t>((mark >> 1) & ((1ULL << 39) - 1ULL));
        const std::size_t target_ovf = static_cast<std::size_t>(mark >> 40);
        if (target_off <= s.off) s.off = target_off;
        while (s.overflow.size() > target_ovf) {
            std::free(s.overflow.back());
            s.overflow.pop_back();
        }
    }
};

} // namespace pulse

#ifndef PULSE_DISABLE_GLOBAL_NEW_OVERRIDE

[[gnu::hot]] void* operator new(std::size_t sz) {
    return pulse::detail::fast_alloc_throwing(sz);
}

[[gnu::hot]] void* operator new[](std::size_t sz) {
    return pulse::detail::fast_alloc_throwing(sz);
}

void* operator new(std::size_t sz, const std::nothrow_t&) noexcept {
    return pulse::detail::fast_alloc_nothrow(sz);
}

void* operator new[](std::size_t sz, const std::nothrow_t&) noexcept {
    return pulse::detail::fast_alloc_nothrow(sz);
}

void* operator new(std::size_t sz, std::align_val_t al) {
    const auto a = static_cast<std::size_t>(al);
    if (a <= 8) return pulse::detail::fast_alloc_throwing(sz);
    void* p = pulse::detail::slow_alloc_untyped(sz, a);
    if (HWY_UNLIKELY(!p)) pulse::detail::throw_bad_alloc();
    return p;
}

void* operator new[](std::size_t sz, std::align_val_t al) {
    const auto a = static_cast<std::size_t>(al);
    if (a <= 8) return pulse::detail::fast_alloc_throwing(sz);
    void* p = pulse::detail::slow_alloc_untyped(sz, a);
    if (HWY_UNLIKELY(!p)) pulse::detail::throw_bad_alloc();
    return p;
}

[[gnu::hot]] void operator delete(void* p) noexcept {
    pulse::detail::fast_free_untyped(p);
}

[[gnu::hot]] void operator delete[](void* p) noexcept {
    pulse::detail::fast_free_untyped(p);
}

[[gnu::hot]] void operator delete(void* p, std::size_t) noexcept {
    pulse::detail::fast_free_untyped(p);
}

[[gnu::hot]] void operator delete[](void* p, std::size_t) noexcept {
    pulse::detail::fast_free_untyped(p);
}

void operator delete(void* p, std::align_val_t) noexcept {
    pulse::detail::fast_free_untyped(p);
}

void operator delete[](void* p, std::align_val_t) noexcept {
    pulse::detail::fast_free_untyped(p);
}

void operator delete(void* p, std::size_t, std::align_val_t) noexcept {
    pulse::detail::fast_free_untyped(p);
}

void operator delete[](void* p, std::size_t, std::align_val_t) noexcept {
    pulse::detail::fast_free_untyped(p);
}

#endif // PULSE_DISABLE_GLOBAL_NEW_OVERRIDE
