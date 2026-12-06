// SPDX-License-Identifier: MIT
// OS Virtual Memory Abstraction & Runtime Hardware Cache Topology Prober.
// Isolates all POSIX mmap/munmap/mprotect/madvise and CPU sysctl/sysfs/CPUID calls.
#include "internal.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>

#if defined(__APPLE__)
#include <dlfcn.h>
#include <pthread/qos.h>
#include <sys/sysctl.h>
#endif

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#endif

namespace dct8::detail {

namespace {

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
bool read_sysfs_line(const char* path, char* buf, std::size_t cap) noexcept {
    std::FILE* fp = std::fopen(path, "r");
    if (!fp) return false;
    const bool ok = (std::fgets(buf, static_cast<int>(cap), fp) != nullptr);
    std::fclose(fp);
    return ok;
}

std::size_t parse_first_uint(const char* s) noexcept {
    while (*s == ' ' || *s == '\t') ++s;
    std::size_t v = 0;
    while (*s >= '0' && *s <= '9') {
        v = v * 10 + static_cast<std::size_t>(*s - '0');
        ++s;
    }
    return v;
}

void parse_cpu_list_info(const char* s, std::size_t& first_cpu, std::size_t& count) noexcept {
    first_cpu       = 0;
    count           = 0;
    bool have_first = false;
    while (*s) {
        while (*s == ' ' || *s == '\t' || *s == ',' || *s == '\n' || *s == '\r') ++s;
        if (*s < '0' || *s > '9') break;
        std::size_t a = 0;
        while (*s >= '0' && *s <= '9') {
            a = a * 10 + static_cast<std::size_t>(*s - '0');
            ++s;
        }
        if (!have_first) {
            first_cpu  = a;
            have_first = true;
        }
        if (*s == '-') {
            ++s;
            std::size_t b = 0;
            while (*s >= '0' && *s <= '9') {
                b = b * 10 + static_cast<std::size_t>(*s - '0');
                ++s;
            }
            count += (b >= a) ? (b - a + 1U) : 1U;
        } else {
            count += 1U;
        }
    }
    if (count == 0) count = 1;
}

std::size_t parse_cache_bytes(const char* s) noexcept {
    while (*s == ' ' || *s == '\t') ++s;
    std::size_t v = 0;
    while (*s >= '0' && *s <= '9') {
        v = v * 10 + static_cast<std::size_t>(*s - '0');
        ++s;
    }
    if (*s == 'K' || *s == 'k') v <<= 10;
    else if (*s == 'M' || *s == 'm') v <<= 20;
    else if (*s == 'G' || *s == 'g') v <<= 30;
    return v;
}
#endif

void derive_core_eden_pair(std::size_t  core_fast_slice,
                           std::size_t  cluster_pool,
                           std::size_t& base_out,
                           std::size_t& max_out) noexcept {
    base_out = align_block_size(
        std::clamp<std::size_t>((core_fast_slice * 3U) / 4U, std::size_t{256ULL << 10}, std::size_t{2ULL << 20}));
    max_out = align_block_size(
        std::clamp<std::size_t>((cluster_pool * 3U) / 4U,
                                std::max<std::size_t>(base_out * 4U, std::size_t{16ULL << 20}),
                                std::size_t{32ULL << 20}));
}

CacheTopology probe_cache_topology() noexcept {
    CacheTopology t{};
    std::size_t   raw_l1d            = 0;
    std::size_t   raw_min_l2_cluster = ~std::size_t{0};
    std::size_t   raw_l2_cluster     = 0;
    std::size_t   raw_total_l2       = 0;
    std::size_t   raw_l3_cluster     = 0;
    std::size_t   raw_total_l3       = 0;
    std::size_t   raw_line           = 0;
    std::size_t   raw_phys           = 0;
    std::size_t   raw_log            = 0;
    std::size_t   raw_p_cores        = 0;
    std::size_t   raw_levels         = 1;
    bool          populated_per_cpu  = false;

#if defined(__APPLE__)
    raw_phys = static_cast<std::size_t>(query_sysctl_u64("hw.physicalcpu"));
    raw_log  = static_cast<std::size_t>(query_sysctl_u64("hw.logicalcpu"));
    raw_line = static_cast<std::size_t>(query_sysctl_u64("hw.cachelinesize"));

    struct PerfLvlDesc {
        std::size_t lcpu       = 0;
        std::size_t l2         = 0;
        std::size_t l2_sharers = 1;
        std::size_t l3_slice   = 0;
        std::size_t eden       = 0;
        std::size_t max_eden   = 0;
    };
    PerfLvlDesc       lvls[8]{};
    const std::uint64_t nlevels = query_sysctl_u64("hw.nperflevels");
    const std::size_t   lvl_cnt = static_cast<std::size_t>(std::min<std::uint64_t>(nlevels, 8));
    if (lvl_cnt > 0) raw_levels = lvl_cnt;

    const std::uint64_t top_l3   = query_sysctl_u64("hw.l3cachesize");
    const std::uint64_t top_cpl3 = query_sysctl_u64("hw.cpusperl3");

    for (std::size_t lvl = 0; lvl < lvl_cnt; ++lvl) {
        char               key[64];
        const auto         ulvl = static_cast<unsigned long long>(lvl);
        std::snprintf(key, sizeof(key), "hw.perflevel%llu.physicalcpu", ulvl);
        const std::uint64_t pcpu = query_sysctl_u64(key);
        std::snprintf(key, sizeof(key), "hw.perflevel%llu.logicalcpu", ulvl);
        const std::uint64_t lcpu = query_sysctl_u64(key);
        std::snprintf(key, sizeof(key), "hw.perflevel%llu.cpusperl2", ulvl);
        const std::uint64_t cpl2 = query_sysctl_u64(key);
        std::snprintf(key, sizeof(key), "hw.perflevel%llu.l1dcachesize", ulvl);
        const std::uint64_t l1d = query_sysctl_u64(key);
        std::snprintf(key, sizeof(key), "hw.perflevel%llu.l2cachesize", ulvl);
        const std::uint64_t l2 = query_sysctl_u64(key);
        std::snprintf(key, sizeof(key), "hw.perflevel%llu.l3cachesize", ulvl);
        std::uint64_t l3 = query_sysctl_u64(key);
        std::snprintf(key, sizeof(key), "hw.perflevel%llu.cpusperl3", ulvl);
        std::uint64_t cpl3 = query_sysctl_u64(key);
        if (l3 == 0 && top_l3 > 0) {
            l3   = top_l3;
            cpl3 = top_cpl3;
        }
        if (lvl == 0 && pcpu > 0) raw_p_cores = static_cast<std::size_t>(pcpu);

        if (l1d > raw_l1d) raw_l1d = static_cast<std::size_t>(l1d);
        if (l2 > 0) {
            if (l2 > raw_l2_cluster) raw_l2_cluster = static_cast<std::size_t>(l2);
            if (l2 < raw_min_l2_cluster) raw_min_l2_cluster = static_cast<std::size_t>(l2);
            const std::uint64_t clusters = (pcpu > 0 && cpl2 > 0) ? ((pcpu + cpl2 - 1U) / cpl2) : 1U;
            raw_total_l2 += static_cast<std::size_t>(clusters * l2);
        }
        if (l3 > 0 && top_l3 == 0) {
            if (l3 > raw_l3_cluster) raw_l3_cluster = static_cast<std::size_t>(l3);
            const std::uint64_t l3_clusters = (pcpu > 0 && cpl3 > 0) ? ((pcpu + cpl3 - 1U) / cpl3) : 1U;
            raw_total_l3 += static_cast<std::size_t>(l3_clusters * l3);
        }

        const std::uint64_t l2_sharers = std::max<std::uint64_t>(1, (pcpu > 0 && cpl2 > 0) ? std::min(pcpu, cpl2) : 1);
        const std::uint64_t l3_sharers = std::max<std::uint64_t>(1, (pcpu > 0 && cpl3 > 0) ? cpl3 : (raw_phys ? raw_phys : 1));
        const std::size_t   l3_slice   = static_cast<std::size_t>(l3 / l3_sharers);
        const std::size_t   core_slice = static_cast<std::size_t>(l2 / l2_sharers) + (l3_slice >> 1);
        const std::size_t   clus_pool  = static_cast<std::size_t>(l2) + static_cast<std::size_t>(l3 >> 1);
        lvls[lvl].lcpu                 = static_cast<std::size_t>(lcpu > 0 ? lcpu : pcpu);
        lvls[lvl].l2                   = static_cast<std::size_t>(l2);
        lvls[lvl].l2_sharers           = static_cast<std::size_t>(l2_sharers);
        lvls[lvl].l3_slice             = l3_slice;
        derive_core_eden_pair(core_slice, clus_pool, lvls[lvl].eden, lvls[lvl].max_eden);
    }

    if (raw_total_l2 == 0) {
        const std::uint64_t l1d  = query_sysctl_u64("hw.l1dcachesize");
        const std::uint64_t l2   = query_sysctl_u64("hw.l2cachesize");
        const std::uint64_t cpl2 = query_sysctl_u64("hw.cpusperl2");
        if (l1d > 0) raw_l1d = static_cast<std::size_t>(l1d);
        if (l2 > 0) {
            raw_l2_cluster     = static_cast<std::size_t>(l2);
            raw_min_l2_cluster = raw_l2_cluster;
            const std::size_t pc = raw_phys ? raw_phys : 1;
            const std::size_t cl = cpl2 ? static_cast<std::size_t>(cpl2) : pc;
            raw_total_l2         = ((pc + cl - 1U) / cl) * raw_l2_cluster;
        }
    }
    if (raw_total_l3 == 0 && top_l3 > 0) {
        raw_l3_cluster       = static_cast<std::size_t>(top_l3);
        const std::size_t lc = raw_log ? raw_log : 1;
        const std::size_t cl = top_cpl3 ? static_cast<std::size_t>(top_cpl3) : lc;
        raw_total_l3         = ((lc + cl - 1U) / cl) * raw_l3_cluster;
    }

    if (lvl_cnt > 0 && raw_total_l2 > 0) {
        const std::size_t boot_l2 = static_cast<std::size_t>(query_sysctl_u64("hw.l2cachesize"));
        const bool        e_first = (lvl_cnt > 1) && (boot_l2 == lvls[lvl_cnt - 1].l2)
                                    && (lvls[lvl_cnt - 1].l2 != lvls[0].l2);
        const std::size_t pkgs    = std::max<std::size_t>(1, static_cast<std::size_t>(query_sysctl_u64("hw.packages")));
        std::size_t       cur_cpu = 0;
        for (std::size_t pkg = 0; pkg < pkgs; ++pkg) {
            for (std::size_t step = 0; step < lvl_cnt; ++step) {
                const std::size_t lvl = e_first ? (lvl_cnt - 1 - step) : step;
                const std::size_t cnt = (pkgs > 1) ? (lvls[lvl].lcpu / pkgs) : lvls[lvl].lcpu;
                for (std::size_t k = 0; k < cnt && cur_cpu < kMaxTrackedCpus; ++k, ++cur_cpu) {
                    t.cpu_eden_bytes[cur_cpu]         = static_cast<std::uint32_t>(lvls[lvl].eden);
                    t.cpu_max_eden_bytes[cur_cpu]     = static_cast<std::uint32_t>(lvls[lvl].max_eden);
                    t.cpu_cluster_l2_bytes[cur_cpu]   = static_cast<std::uint32_t>(lvls[lvl].l2);
                    t.cpu_cluster_l2_sharers[cur_cpu] = static_cast<std::uint16_t>(lvls[lvl].l2_sharers);
                    t.cpu_l3_slice_bytes[cur_cpu]     = static_cast<std::uint32_t>(lvls[lvl].l3_slice);
                }
            }
        }
        populated_per_cpu = (cur_cpu > 0);
    }
#elif defined(__linux__)
    const long onln = ::sysconf(_SC_NPROCESSORS_ONLN);
    if (onln > 0) raw_log = static_cast<std::size_t>(onln);
    const std::size_t scan_limit = std::min<std::size_t>(raw_log ? raw_log * 2U : 256U, 1024U);
    char              path[160];
    char              buf[128];

    for (std::size_t cpu = 0; cpu < scan_limit; ++cpu) {
        std::size_t smt_sibs = 1;
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%zu/topology/thread_siblings_list", cpu);
        if (read_sysfs_line(path, buf, sizeof(buf))) {
            std::size_t first_sib = 0;
            parse_cpu_list_info(buf, first_sib, smt_sibs);
            if (first_sib == cpu) ++raw_phys;
        }

        std::size_t this_l2         = 0;
        std::size_t this_l2_sharers = 1;
        std::size_t this_l3         = 0;
        std::size_t this_l3_sharers = 1;

        for (std::size_t idx = 0; idx < 8; ++idx) {
            std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%zu/cache/index%zu/level", cpu, idx);
            if (!read_sysfs_line(path, buf, sizeof(buf))) break;
            const std::size_t lvl = parse_first_uint(buf);

            std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%zu/cache/index%zu/type", cpu, idx);
            if (read_sysfs_line(path, buf, sizeof(buf)) && (buf[0] == 'I' || buf[0] == 'i')) {
                continue;
            }

            std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%zu/cache/index%zu/size", cpu, idx);
            if (!read_sysfs_line(path, buf, sizeof(buf))) continue;
            const std::size_t sz = parse_cache_bytes(buf);
            if (sz == 0) continue;

            if (raw_line == 0) {
                std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%zu/cache/index%zu/coherency_line_size",
                              cpu, idx);
                if (read_sysfs_line(path, buf, sizeof(buf))) raw_line = parse_first_uint(buf);
            }

            std::size_t canon       = cpu;
            std::size_t log_sharers = smt_sibs;
            std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%zu/cache/index%zu/shared_cpu_list",
                          cpu, idx);
            if (read_sysfs_line(path, buf, sizeof(buf))) {
                parse_cpu_list_info(buf, canon, log_sharers);
            }
            const std::size_t phys_sharers = std::max<std::size_t>(1, log_sharers / std::max<std::size_t>(1, smt_sibs));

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
            const std::size_t l3_slice   = this_l3 / this_l3_sharers;
            const std::size_t core_slice = (this_l2 / this_l2_sharers) + (l3_slice >> 1);
            const std::size_t clus_pool  = this_l2 + (this_l3 >> 1);
            std::size_t       ce         = 0;
            std::size_t       cm         = 0;
            derive_core_eden_pair(core_slice, clus_pool, ce, cm);
            t.cpu_eden_bytes[cpu]         = static_cast<std::uint32_t>(ce);
            t.cpu_max_eden_bytes[cpu]     = static_cast<std::uint32_t>(cm);
            t.cpu_cluster_l2_bytes[cpu]   = static_cast<std::uint32_t>(this_l2);
            t.cpu_cluster_l2_sharers[cpu] = static_cast<std::uint16_t>(this_l2_sharers);
            t.cpu_l3_slice_bytes[cpu]     = static_cast<std::uint32_t>(l3_slice);
            populated_per_cpu             = true;
        }
    }

    if (raw_total_l2 == 0) {
#ifdef _SC_LEVEL1_DCACHE_SIZE
        if (const long v = ::sysconf(_SC_LEVEL1_DCACHE_SIZE); v > 0) raw_l1d = static_cast<std::size_t>(v);
#endif
#ifdef _SC_LEVEL1_DCACHE_LINESIZE
        if (const long v = ::sysconf(_SC_LEVEL1_DCACHE_LINESIZE); v > 0) raw_line = static_cast<std::size_t>(v);
#endif
#ifdef _SC_LEVEL2_CACHE_SIZE
        if (const long v = ::sysconf(_SC_LEVEL2_CACHE_SIZE); v > 0) {
            raw_l2_cluster     = static_cast<std::size_t>(v);
            raw_min_l2_cluster = raw_l2_cluster;
            raw_total_l2       = raw_l2_cluster * std::max<std::size_t>(1, raw_phys ? raw_phys : raw_log);
        }
#endif
#ifdef _SC_LEVEL3_CACHE_SIZE
        if (const long v = ::sysconf(_SC_LEVEL3_CACHE_SIZE); v > 0) {
            raw_l3_cluster = static_cast<std::size_t>(v);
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
            if (ctype == 2) continue;
            const unsigned int lvl   = (eax >> 5) & 0x7U;
            const std::size_t  line  = static_cast<std::size_t>(ebx & 0xFFFU) + 1U;
            const std::size_t  parts = static_cast<std::size_t>((ebx >> 12) & 0x3FFU) + 1U;
            const std::size_t  ways  = static_cast<std::size_t>((ebx >> 22) & 0x3FFU) + 1U;
            const std::size_t  sets  = static_cast<std::size_t>(ecx) + 1U;
            const std::size_t  sz    = ways * parts * line * sets;
            if (raw_line == 0) raw_line = line;
            if (lvl == 1 && sz > raw_l1d) raw_l1d = sz;
            else if (lvl == 2 && sz > raw_l2_cluster) {
                raw_l2_cluster     = sz;
                raw_min_l2_cluster = sz;
            } else if (lvl == 3 && sz > raw_l3_cluster) {
                raw_l3_cluster = sz;
            }
        }
        const std::size_t hc = std::max<std::size_t>(1, std::thread::hardware_concurrency());
        if (raw_l2_cluster > 0) raw_total_l2 = raw_l2_cluster * std::max<std::size_t>(1, hc / 2);
        if (raw_l3_cluster > 0) raw_total_l3 = raw_l3_cluster;
    }
#endif

    const std::size_t hc   = std::max<std::size_t>(1, std::thread::hardware_concurrency());
    t.logical_cores        = raw_log > 0 ? raw_log : hc;
    t.physical_cores       = raw_phys > 0 ? raw_phys : t.logical_cores;
    t.cache_line_bytes     = (raw_line >= 32 && raw_line <= 256) ? raw_line : 64;
    t.l1d_bytes            = raw_l1d > 0 ? raw_l1d : (64ULL << 10);
    t.l2_per_cluster_bytes = raw_l2_cluster > 0 ? raw_l2_cluster : (1ULL << 20);
    t.min_l2_cluster_bytes = (raw_min_l2_cluster != ~std::size_t{0} && raw_min_l2_cluster > 0)
                                 ? raw_min_l2_cluster
                                 : t.l2_per_cluster_bytes;
    t.total_l2_bytes       = raw_total_l2 > 0
                                 ? raw_total_l2
                                 : (t.l2_per_cluster_bytes * std::max<std::size_t>(1, t.physical_cores / 2));
    t.l3_per_cluster_bytes = raw_l3_cluster;
    t.total_l3_bytes       = raw_total_l3;
    t.perf_levels          = raw_levels;

    const std::size_t on_chip_pool = t.total_l2_bytes + (t.total_l3_bytes >> 1);
    const std::size_t cluster_pool = t.l2_per_cluster_bytes + (t.l3_per_cluster_bytes >> 1);

    t.default_eden_bytes = align_block_size(
        std::clamp<std::size_t>(on_chip_pool / std::max<std::size_t>(1, t.physical_cores),
                                std::size_t{256ULL << 10}, std::size_t{2ULL << 20}));
    t.max_eden_bytes = align_block_size(
        std::clamp<std::size_t>((cluster_pool * 3U) / 4U,
                                std::max<std::size_t>(t.default_eden_bytes * 4U, std::size_t{16ULL << 20}),
                                std::size_t{32ULL << 20}));
    t.dtor_eden_bytes = align_block_size(
        std::clamp<std::size_t>(cluster_pool >> 1, t.default_eden_bytes * 2U, std::size_t{8ULL << 20}));
    t.single_thread_nursery_bytes = align_block_size(
        std::clamp<std::size_t>((cluster_pool * 3U) / 4U, std::size_t{512ULL << 10}, std::size_t{32ULL << 20}));
    t.default_collect_bytes = align_block_size(
        std::clamp<std::size_t>(on_chip_pool * 2U, std::size_t{4ULL << 20}, std::size_t{128ULL << 20}));

    if (populated_per_cpu) {
        std::size_t       min_ce = ~std::size_t{0};
        std::size_t       max_ce = 0;
        std::size_t       p_cnt  = 0;
        const std::size_t lim    = std::min<std::size_t>(t.logical_cores, kMaxTrackedCpus);
        for (std::size_t c = 0; c < lim; ++c) {
            if (t.cpu_eden_bytes[c] == 0) {
                t.cpu_eden_bytes[c]     = static_cast<std::uint32_t>(t.default_eden_bytes);
                t.cpu_max_eden_bytes[c] = static_cast<std::uint32_t>(t.max_eden_bytes);
            }
            min_ce = std::min<std::size_t>(min_ce, t.cpu_eden_bytes[c]);
            max_ce = std::max<std::size_t>(max_ce, t.cpu_eden_bytes[c]);
        }
        for (std::size_t c = 0; c < lim; ++c) {
            if (t.cpu_cluster_l2_bytes[c] == t.l2_per_cluster_bytes) ++p_cnt;
        }
        t.p_core_count = raw_p_cores > 0
                             ? raw_p_cores
                             : (p_cnt > 0 ? (p_cnt * t.physical_cores / std::max<std::size_t>(1, t.logical_cores))
                                          : t.physical_cores);
        t.min_core_eden_bytes = (min_ce != ~std::size_t{0}) ? min_ce : t.default_eden_bytes;
        t.max_core_eden_bytes = (max_ce > 0) ? max_ce : t.default_eden_bytes;
        t.is_heterogeneous    = (t.min_core_eden_bytes != t.max_core_eden_bytes)
                                || (t.min_l2_cluster_bytes != t.l2_per_cluster_bytes);
    } else {
        t.p_core_count        = t.physical_cores;
        t.min_core_eden_bytes = t.default_eden_bytes;
        t.max_core_eden_bytes = t.default_eden_bytes;
        t.is_heterogeneous    = (t.min_l2_cluster_bytes != t.l2_per_cluster_bytes);
        const std::size_t lim = std::min<std::size_t>(t.logical_cores, kMaxTrackedCpus);
        for (std::size_t c = 0; c < lim; ++c) {
            t.cpu_eden_bytes[c]     = static_cast<std::uint32_t>(t.default_eden_bytes);
            t.cpu_max_eden_bytes[c] = static_cast<std::uint32_t>(t.max_eden_bytes);
        }
    }
    if (t.perf_levels == 1 && t.is_heterogeneous) t.perf_levels = 2;
    return t;
}

} // namespace

void* os_vm_reserve(std::size_t bytes, bool noreserve) noexcept {
    if (bytes == 0) return nullptr;
    void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, mmap_anon_flags(noreserve), -1, 0);
    return (p == MAP_FAILED) ? nullptr : p;
}

void* os_vm_reserve_aligned(std::size_t bytes, std::size_t align, bool noreserve) noexcept {
    if (bytes == 0 || align == 0 || (align & (align - 1U)) != 0) return nullptr;
    const std::size_t page = os_vm_page_size();
    const std::size_t eff_align = std::max(align, page);
    const std::size_t eff_bytes = align_up(bytes, page);
    const int         flags     = mmap_anon_flags(noreserve);

    // Page-aligned (or smaller) requests succeed in a single mmap syscall.
    if (eff_align <= page) {
        void* direct = ::mmap(nullptr, eff_bytes, PROT_READ | PROT_WRITE, flags, -1, 0);
        return (direct == MAP_FAILED) ? nullptr : direct;
    }

    // Super-page aligned requests (e.g. 4 MiB chunks): skip hopeless speculative mmap+munmap
    // to avoid a wasted TLB shootdown, and trim slack from one over-allocated reservation.
    if (eff_bytes > (static_cast<std::size_t>(-1) - eff_align)) return nullptr;
    const std::size_t total = eff_bytes + eff_align;
    void* raw = ::mmap(nullptr, total, PROT_READ | PROT_WRITE, flags, -1, 0);
    if (raw == MAP_FAILED) return nullptr;

    const std::uintptr_t raw_addr     = reinterpret_cast<std::uintptr_t>(raw);
    const std::uintptr_t aligned_addr = (raw_addr + eff_align - 1U) & ~(eff_align - 1U);
    const std::size_t    lead         = aligned_addr - raw_addr;
    const std::size_t    trail        = (raw_addr + total) - (aligned_addr + eff_bytes);

    if (lead > 0) ::munmap(reinterpret_cast<void*>(raw_addr), lead);
    if (trail > 0) ::munmap(reinterpret_cast<void*>(aligned_addr + eff_bytes), trail);
    return reinterpret_cast<void*>(aligned_addr);
}

void os_vm_release(void* ptr, std::size_t bytes) noexcept {
    if (ptr && bytes > 0) {
        ::munmap(ptr, bytes);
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

bool os_vm_protect(void* ptr, std::size_t bytes, bool writable) noexcept {
    if (!ptr || bytes == 0) return true;
    const int prot = writable ? (PROT_READ | PROT_WRITE) : PROT_READ;
    return ::mprotect(ptr, bytes, prot) == 0;
}

std::size_t os_vm_page_size() noexcept {
    static const std::size_t kPage = []() noexcept -> std::size_t {
        const long sz = ::sysconf(_SC_PAGESIZE);
        return (sz > 0) ? static_cast<std::size_t>(sz) : 4096U;
    }();
    return kPage;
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

const CacheTopology& detected_cache_topology() noexcept {
    static const CacheTopology kTopo = probe_cache_topology();
    return kTopo;
}

int query_current_cpu_id() noexcept {
#if defined(__APPLE__)
    using CpuNumFn = int (*)(std::size_t*);
    static const CpuNumFn fn = reinterpret_cast<CpuNumFn>(::dlsym(RTLD_DEFAULT, "pthread_cpu_number_np"));
    if (DCT8_LIKELY(fn != nullptr)) {
        std::size_t cpu = 0;
        if (fn(&cpu) == 0) return static_cast<int>(cpu);
    }
    return -1;
#elif defined(__linux__)
    return ::sched_getcpu();
#else
    return -1;
#endif
}

void query_current_cpu_eden_targets(const CacheTopology& topo,
                                    std::size_t          active_threads,
                                    std::size_t&         base_out,
                                    std::size_t&         max_out,
                                    int&                 cpu_id_out) noexcept {
    const int           cpu     = query_current_cpu_id();
    const std::uint32_t n_heaps = std::max<std::uint32_t>(1U, g_active_heap_count.load(std::memory_order_relaxed));
    const std::size_t   eff_act = std::max<std::size_t>(active_threads, static_cast<std::size_t>(n_heaps));
    cpu_id_out                  = cpu;

    auto apply_multi_heap_cap = [&](std::size_t l2_ref) noexcept {
        if (n_heaps <= 1U) return;
        const std::size_t heap_share =
            align_block_size(std::max<std::size_t>(std::size_t{256ULL << 10}, l2_ref / n_heaps));
        base_out = std::min(base_out, heap_share);
        max_out  = std::max(base_out, std::min(max_out, heap_share * 2U));
    };

    if (cpu >= 0 && static_cast<std::size_t>(cpu) < kMaxTrackedCpus && topo.cpu_eden_bytes[cpu] > 0) {
        const std::size_t clus_l2 = topo.cpu_cluster_l2_bytes[cpu];
        if (clus_l2 > 0) {
            const std::size_t max_sh = std::max<std::size_t>(1, topo.cpu_cluster_l2_sharers[cpu]);
            std::size_t       eff_sh = 1;
            if (eff_act <= 1) {
                eff_sh = 1;
            } else if (topo.is_heterogeneous && clus_l2 < topo.l2_per_cluster_bytes && topo.p_core_count > 0) {
                const std::size_t spilled =
                    (eff_act > topo.p_core_count) ? (eff_act - topo.p_core_count) : 1;
                eff_sh = std::clamp<std::size_t>(spilled, 1, max_sh);
            } else {
                eff_sh = std::clamp<std::size_t>(eff_act, 1, max_sh);
            }
            const std::size_t dyn_slice =
                (clus_l2 / eff_sh) + (static_cast<std::size_t>(topo.cpu_l3_slice_bytes[cpu]) >> 1);
            const std::size_t floor_b = std::min<std::size_t>(
                std::size_t{512ULL << 10}, std::max<std::size_t>(std::size_t{256ULL << 10}, clus_l2 >> 1));
            base_out = align_block_size(std::clamp<std::size_t>((dyn_slice * 3U) / 4U, floor_b, std::size_t{2ULL << 20}));
        } else {
            base_out = topo.cpu_eden_bytes[cpu];
        }
        max_out = topo.cpu_max_eden_bytes[cpu];
        apply_multi_heap_cap(clus_l2 > 0 ? clus_l2 : topo.l2_per_cluster_bytes);
        return;
    }
#if defined(__APPLE__)
    if (topo.is_heterogeneous) {
        qos_class_t qos = QOS_CLASS_DEFAULT;
        int         rel = 0;
        if (::pthread_get_qos_class_np(::pthread_self(), &qos, &rel) == 0
            && (qos == QOS_CLASS_BACKGROUND || qos == QOS_CLASS_UTILITY)) {
            base_out = topo.min_core_eden_bytes;
            max_out  = std::max<std::size_t>(base_out * 2U, topo.min_core_eden_bytes * 2U);
            apply_multi_heap_cap(topo.min_l2_cluster_bytes);
            return;
        }
    }
#endif
    base_out = topo.default_eden_bytes;
    max_out  = topo.max_eden_bytes;
    apply_multi_heap_cap(topo.l2_per_cluster_bytes);
}

} // namespace dct8::detail
