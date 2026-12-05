# PulseGC (`Gen-Stride-Immix`)

**PulseGC** is a zero-intrusion, header-only **C++20 + [Google Highway](https://github.com/google/highway)** local garbage collector built around the **Two-Tier Hardware Write-Watched Generational Stride-Immix (`Gen-Stride-Immix`)** architecture.

It lets you opt specific lexical scopes (`pulse::guard _(gc)`) or persistent handles (`pulse::var<T>`) into high-throughput automatic memory management while keeping **100% plain C++ structs and classes** (zero base classes, zero macros, zero object headers, raw `T*` pointers, unmodified `new` / `delete` / STL containers) and **0.0 ns pause interference** on unmanaged real-time threads.

## Key Architectural Innovations

1. **4-Instruction Loop-Hoisted Fast Path (`TPIDRRO_EL0` / `constinit` TLS + TBAA Isolation)**
   - Reads thread-local bins via Apple Silicon's user-mode `TPIDRRO_EL0` register (or zero-guard `constinit` hidden TLS on x86_64 & Linux ARM64) wrapped in `[[gnu::const, gnu::noinline]]` so the compiler hoists TLS resolution out of allocation loops.
   - Isolates bump cursors behind `enum class BumpCursor : uintptr_t {}` so C++20 strict-aliasing (`-fstrict-aliasing`) proves user field stores never alias allocator state—compiling consecutive `new` calls down to **4 single-cycle ALU instructions with 0 memory loads**.
2. **Heterogeneous Per-Core L2/L3 Topology Adaptation + Hardware Write-Watched Eden**
   - Dynamically probes per-core and per-cluster cache geometry at runtime (`sysctl` `hw.perflevel*` on macOS, `/sys/devices/system/cpu/cpu*/cache` on Linux, `CPUID` on x86_64) with zero hardcoded cache constants—building a per-logical-CPU Eden table (`pulse::detected_cache_topology()`).
   - Tracks live cluster occupancy and thread migration across asymmetric P/E cores or multi-CCD X3D slices (`pthread_cpu_number_np` on macOS, vDSO `sched_getcpu()` on Linux), scaling each worker's Thread-Local L2 Eden (`512 KiB–2.0 MiB` on Apple M4 E/P cores) to stay within both its cluster L2 slice and L1/L2 DTLB reach while allowing high-survival ceilings (`16–32 MiB`) to prevent `O(N^2)` re-tracing.
   - Single-threaded persistent root graphs (`pulse::var<T>`) are sealed with hardware MMU `mprotect(..., PROT_READ)` write-watches when entering parallel scopes: read-only shared graphs keep **3–9 us zero-STW thread-local Eden collections**, while the first cross-thread pointer publication traps via `SA_SIGINFO` and transitions transparently to parallel safepoint collection.
3. **Unified Cross-ISA Google Highway SIMD Wavefront**
   - Single portable `hwy::HWY_NAMESPACE` (`hn::ScalableTag<uint64_t>`) vector kernel automatically compiles to optimal NEON/SVE2 on ARM64 and AVX2/AVX-512 on x86_64 via `-mcpu=native` / `-march=native` with zero ISA-specific vector branches.
4. **Compile-Time C++20 `[dcl.init.aggr]/16` Pointer Projection (`NOSCAN`)**
   - Uses empty-brace aggregate arity detection (`T{{}, ...}`) and unevaluated structured bindings (`consteval bool type_has_any_ptr<T>()`) to statically route pointer-free types (including C-array structs like `float v[32]`) into zero-scan `NOSCAN` blocks without macros or reflection annotations.
5. **Sidecar `BlockMeta` + L1 Intra-Block DFS + Hybrid Real-Time Isolation**
   - Decouples 64-byte cache-line-aligned scalar headers and bitmaps from 100%-payload 32 KiB `StrideBlock`s, using a `consteval`-verified 24-bit exact reciprocal table (`kRecip24`) for 2-cycle slot indexing and non-atomic stack-buffered mark bitmaps.
   - Combines user-space `yield`/`isb` spinning with waiter-gated C++20 `std::atomic<uint32_t>::wait` (`__ulock`), while threads outside `pulse::guard` (or inside `pulse::unmanaged_guard`) achieve **0.0 ns GC pause interference**.

## Quick Start

```cpp
#include "pulse/pulse_gc.hpp"
#include <vector>

// 100% unmodified plain C++20 struct — no base class, no header, raw T*
struct GraphNode {
    int64_t    weight;
    GraphNode* left;
    GraphNode* right;
};

struct Embedding128 {
    float v[32]; // Statically detected as pointer-free NOSCAN at compile time
};

int main() {
    pulse::space gc;
    pulse::var<GraphNode> persistent_root(gc);

    {
        pulse::guard _(gc); // Lexical opt-in: unmodified `new` & STL containers are GC-managed

        auto* a = new GraphNode{1, nullptr, nullptr};
        auto* b = new GraphNode{2, a, nullptr};
        a->right = b; // Cyclic graph — reclaimed automatically without leaks

        // Optional typed fast lane: compile-time NOSCAN routing + non-trivial ~T() support
        auto* emb = pulse::make<Embedding128>();
        (void)emb;

        persistent_root = a;

        {
            pulse::unmanaged_guard rt; // Temporarily detach for hard-real-time / external heap calls
            auto* sys_buf = new int[64];
            delete[] sys_buf;
        }
    }
    gc.collect();
}
```

## Benchmarks vs. Official Microsoft `mimalloc` & Go 1.27 (Apple M4)

Measured on Apple M4 (`AppleClang 21.0.0 -std=c++20 -O3 -mcpu=apple-m4 -DNDEBUG` + full LTO `INTERPROCEDURAL_OPTIMIZATION`, Google Highway `1.4.0`) linking **genuine upstream [Microsoft `mimalloc`](https://github.com/microsoft/mimalloc)** (`<mimalloc.h>`, steel-manned inline `mi_malloc_small` + sized `mi_free_size` + `mi_stl_allocator` across both latest **`v3.7.1`** and classic **`v2.2.4`**), macOS **Apple `libmalloc`**, and **Go 1.27.1 `Green Tea GC`** (`GOGC=100` default / `GOGC=400`):

| Workload (Threads / Total Objects) | PulseGC (`raw new`) | PulseGC (`pulse::make`) | Microsoft `mimalloc v3.7.1` | Microsoft `mimalloc v2.2.4` | Apple `libmalloc` | Go 1.27 `GreenTeaGC` (`100` / `400`) | PulseGC vs. Real `mimalloc` & Go |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **W1 Ephemeral AST** (8T, 16.38M) | **1,591.14 M/s** *(shared: 1,438.95)* | **1,591.14 M/s** | 641.30 M/s | 704.41 M/s | 190.50 M/s | 109.42 / 190.82 M/s | **2.26x–2.48x** vs `mimalloc` · **14.5x** vs Go |
| **W2a BinaryTrees** (1T, 8.45M, `3.2 us` avg pause) | 425.11 M/s | **451.94 M/s** | 220.61 M/s | 184.16 M/s | 54.08 M/s | 27.77 / 79.70 M/s | **2.05x–2.45x** vs `mimalloc` · **16.3x** vs Go |
| **W2b BinaryTrees** (8T, 33.60M, `5.1 us` avg pause) | 1,509.17 M/s *(1,657.96)* | **1,589.73 M/s** *(1,659.91)* | 833.65 M/s | 772.50 M/s | 168.68 M/s | 85.18 / 187.08 M/s | **1.91x–2.15x** vs `mimalloc` · **18.7x** vs Go |
| **W3 Cross-Thread 64-Batch** (4P→4C, 16.00M) | **774.69 M/s** *(784.47)* | **774.69 M/s** | 356.50 M/s | 453.03 M/s | 163.96 M/s | 76.38 / 109.79 M/s | **1.73x–2.17x** vs `mimalloc` · **10.1x** vs Go |
| **W4 262K-Live Cyclic Window** (8T, 16.00M) | **1,391.45 M/s** *(1,477.57)* | **1,391.45 M/s** | 1,109.61 M/s | 1,162.86 M/s | 269.50 M/s | 108.04 / 167.90 M/s | **1.25x–1.27x** vs `mimalloc` · **12.9x** vs Go |
| **W5 Hetero + 128B Scalar** (8T, 12.80M, `55 us` pause) | **1,299.79 M/s** *(1,362.63)* | **1,461.55 M/s** | 1,094.33 M/s | 1,159.20 M/s | 290.22 M/s | 62.52 / 117.62 M/s | **1.19x–1.34x** vs `mimalloc` · **23.4x** vs Go |
| **W6 RAII `~T()` Finalizer Mix** (8T, 12.00M) | 679.61 M/s | **679.61 M/s** | Manual tracking required | Manual tracking required | Manual tracking required | 26.10 / 31.04 M/s | **26.04x** vs Go `AddCleanup` |
| **W8 Multi-Parent Cyclic DAG** (8T, 39.32M) | **2,860.71 M/s** | **2,860.71 M/s** | 239.23 M/s *(`shared_ptr`)* · 7.32 M/s *(Dedup)* | 325.72 M/s *(`shared_ptr`)* · 640.98 M/s *(Dedup)* | 17.58 M/s | 61.57 / 148.06 M/s | **8.8x–12.0x** vs `mimalloc+shared_ptr` · **46.5x** vs Go |

### Hard Real-Time Unmanaged Thread Isolation (W7)

6 GC worker threads churning cyclic graphs concurrently alongside 2 unmanaged real-time DSP/HFT compute threads:

| Runtime & Isolation Mechanism | P50 Tick Latency | P99 Tick Latency | P99.9 Tick Latency | P99.99 Tick Latency | Max Tick Latency |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **PulseGC Unmanaged C++ Thread** | **1.79 us** | **2.88 us** | **2.96 us** | **6.79 us** *(12.12 us)* | **6.79 us** *(17.25 us)* |
| **Go 1.27.1 `GreenTeaGC` (`GOGC=100`, `LockOSThread`)** | 5.67 us | 76.75 us | 1,223.67 us | 2,888.33 us | >3,000 us |
| **Go 1.27.1 `GreenTeaGC` (`GOGC=400`, `LockOSThread`)** | 3.50 us | 25.33 us | 377.08 us | 2,686.96 us | >2,800 us |

## Build & Run

`CMakeLists.txt` automatically links a system-installed `mimalloc` if found, or fetches upstream `microsoft/mimalloc` (`v3.7.1` by default, configurable via `-DPULSEGC_MIMALLOC_TAG=v2.2.4` or `-DPULSEGC_MIMALLOC_SOURCE_DIR=/path/to/mimalloc`) via CMake `FetchContent`:

```bash
# Install Google Highway (macOS Homebrew or Ubuntu apt)
# macOS: brew install highway
# Linux: sudo apt-get install libhwy-dev

cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8

# Run 6-part correctness, MMU PROT_READ write-watch & 8-thread concurrency tests
ctest --test-dir build --output-on-failure

# Run W1-W8 C++20 benchmark suite (linked against official upstream microsoft/mimalloc)
./build/bench_cpp

# Optional: benchmark against mimalloc v2.2.4
cmake -B build_mi2 -DCMAKE_BUILD_TYPE=Release -DPULSEGC_MIMALLOC_TAG=v2.2.4
cmake --build build_mi2 -j 8
./build_mi2/bench_cpp

# Optional: run Go 1.27+ comparison suite
go run bench/bench_go.go
```

## License

Released under the [MIT License](LICENSE).
