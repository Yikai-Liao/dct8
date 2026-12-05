# PulseGC (`Gen-Stride-Immix`)

**PulseGC** is a zero-intrusion, header-only **C++20 + [Google Highway](https://github.com/google/highway)** local garbage collector built around the **Generational Stride-Immix (`Gen-Stride-Immix`)** architecture.

It lets you opt specific lexical scopes (`pulse::guard _(gc)`) or persistent handles (`pulse::var<T>`) into high-throughput automatic memory management while keeping **100% plain C++ structs and classes** (zero base classes, zero macros, zero object headers, raw `T*` pointers, unmodified `new` / `delete` / STL containers) and **0.0 ns pause interference** on unmanaged real-time threads.

## Key Architectural Innovations

1. **4-Instruction Loop-Hoisted Fast Path (`TPIDRRO_EL0` + TBAA Isolation)**
   - Reads thread-local bins via Apple Silicon's user-mode `TPIDRRO_EL0` register wrapped in `[[gnu::const, gnu::noinline]]` so the compiler hoists TLS resolution out of allocation loops.
   - Isolates bump cursors behind `enum class BumpCursor : uintptr_t {}` so C++20 strict-aliasing (`-fstrict-aliasing`) proves user field stores never alias allocator state—compiling consecutive `new` calls down to **4 single-cycle ARM64 instructions with 0 memory loads**.
2. **Compile-Time C++20 `[dcl.init.aggr]/16` Pointer Projection (`NOSCAN`)**
   - Uses empty-brace aggregate arity detection (`T{{}, ...}`) and unevaluated structured bindings (`consteval bool type_has_any_ptr<T>()`) to statically route pointer-free types (including C-array structs like `float v[32]`) into zero-scan `NOSCAN` blocks without macros or reflection annotations.
3. **Sidecar `BlockMeta` + Highway SIMD Wavefront + L1 Intra-Block DFS**
   - Decouples bitmaps from 100%-payload 32 KiB `StrideBlock`s, using a `consteval`-verified 24-bit exact reciprocal table (`kRecip24`) for 2-cycle slot indexing.
   - Traverses >99% intra-block edges in a private L1 DFS stack (`intra_stack[4096]`), batches cross-block edges with 32-way dual-prefetch Google Highway SIMD filtering, and coalesces worklist wakeups on `0 -> non-zero` release sequences.
4. **Zero-Software-Barrier Generational Nursery (`MMU PROT_READ` Write-Watch)**
   - Raw C++ pointer mutations (`node->next = child;`) execute **zero software write-barrier instructions**.
   - Dense surviving blocks promote to the Mature generation, coalesce `mprotect(..., PROT_READ)`, and trap cross-generational mutations transparently via async-signal-safe `SA_SIGINFO` write-watch handlers.
5. **Single-Barrier Parallel Safepoint & Real-Time Thread Isolation**
   - Combines waiter-gated C++20 `std::atomic<uint32_t>::wait` (`__ulock`), cooperative `isb`/`sched_yield` spinning, inline coordinator sweep, and `owner_slot` L2-affinitized block magazines.
   - Threads outside `pulse::guard` (or inside `pulse::unmanaged_guard`) never participate in safepoints, achieving **0.0 ns GC pause interference**.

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

## Benchmarks (Apple M4, 10-Core ARM64)

Measured on Apple M4 (`AppleClang 21.0.0 -std=c++20 -O3 -mcpu=apple-m4 -DNDEBUG`, Google Highway `1.4.0`) against 3-list sharded **Mimalloc-3List** (32 MiB segments, 64 KiB pages, `free` / `local_free` / `xthread_free`), macOS **Apple `libmalloc`**, and **Go 1.27.1 `Green Tea GC`** (`GOGC=100` default and `GOGC=400`):

| Workload (Threads / Total Objects) | PulseGC (`raw new`) | PulseGC (`pulse::make`) | Mimalloc-3List | Apple `libmalloc` | Go 1.27 `GreenTeaGC` (`100` / `400`) | PulseGC Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **W1 Ephemeral AST** (8T, 16.38M) | **1,485.13 M/s** *(shared: 809.75)* | **1,485.13 M/s** | 585.00 M/s | 176.73 M/s | 109.42 / 190.82 M/s | **2.54x** vs Mimalloc · **13.57x** vs Go |
| **W2a BinaryTrees** (1T, 8.45M) | **392.59 M/s** | 370.22 M/s *(peak 420.91)* | 140.53 M/s | 45.69 M/s | 27.77 / 79.70 M/s | **2.79x** vs Mimalloc · **14.14x** vs Go |
| **W2b BinaryTrees** (8T, 33.60M) | 914.14 M/s | **1,190.44 M/s** | 620.19 M/s | 165.03 M/s | 85.18 / 187.08 M/s | **1.92x** vs Mimalloc · **13.98x** vs Go |
| **W3 Cross-Thread 64-Batch** (4P→4C, 16.00M) | **708.74 M/s** | **708.74 M/s** | 358.54 M/s | 163.10 M/s | 76.38 / 109.79 M/s | **1.98x** vs Mimalloc · **9.28x** vs Go |
| **W4 262K-Live Cyclic Window** (8T, 16.00M) | **1,004.48 M/s** | **1,004.48 M/s** | 468.61 M/s | 325.61 M/s | 108.04 / 167.90 M/s | **2.14x** vs Mimalloc · **9.30x** vs Go |
| **W5 Hetero + 128B Scalar** (8T, 12.80M) | 704.62 M/s *(peak 752.46)* | **805.70 M/s** *(peak 853.72)* | 779.95 M/s | 272.84 M/s | 62.52 / 117.62 M/s | **1.03x–1.22x** vs Mimalloc · **12.89x** vs Go |
| **W6 RAII `~T()` Finalizer Mix** (8T, 12.00M) | 721.10 M/s | **721.10 M/s** | Manual tracking required | Manual tracking required | 26.10 / 31.04 M/s | **27.63x** vs Go `AddCleanup` |
| **W8 Multi-Parent Cyclic DAG** (8T, 39.32M) | **2,607.44 M/s** | **2,607.44 M/s** | 207.45 M/s *(`shared_ptr`)* · 429.59 M/s *(FlatHash)* | 14.51 M/s | 61.57 / 148.06 M/s | **12.57x** vs `Mimalloc+shared_ptr` · **42.35x** vs Go |

### Hard Real-Time Unmanaged Thread Isolation (W7)

6 GC worker threads churning cyclic graphs concurrently alongside 2 unmanaged real-time DSP/HFT compute threads:

| Runtime & Isolation Mechanism | P50 Tick Latency | P99 Tick Latency | P99.9 Tick Latency | P99.99 Tick Latency |
| :--- | ---: | ---: | ---: | ---: |
| **PulseGC Unmanaged C++ Thread** | **1.75 us** | **2.88 us** | **2.88 us** | **48.04 us** *(best: 5.42 us)* |
| **Go 1.27.1 `GreenTeaGC` (`GOGC=100`, `LockOSThread`)** | 5.67 us | 76.75 us | 1,223.67 us | 2,888.33 us |
| **Go 1.27.1 `GreenTeaGC` (`GOGC=400`, `LockOSThread`)** | 3.50 us | 25.33 us | 377.08 us | 2,686.96 us |

## Build & Run

```bash
# Install Google Highway (macOS Homebrew or Ubuntu apt)
# macOS: brew install highway
# Linux: sudo apt-get install libhwy-dev

cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8

# Run 6-part correctness, MMU PROT_READ write-watch & 8-thread concurrency tests
./build/test_pulse_gc

# Run W1-W8 C++20 benchmark suite
./build/bench_cpp

# Optional: run Go 1.27+ comparison suite
go run bench/bench_go.go
```

## License

Released under the [MIT License](LICENSE).
