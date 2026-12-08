<h1 align="center">DCT8</h1>

<p align="center">
  <strong>Zero-intrusion generational local GC and a demand-paged virtual-cage lexical arena.</strong><br>
  Compiled C++20 / C11 + Google Highway memory substrate with 100% signal-free inline card-table barriers and zero pause interference on unmanaged real-time threads.
</p>

<p align="center">
  <a href="https://github.com/Yikai-Liao/dct8/actions/workflows/ci.yml"><img src="https://github.com/Yikai-Liao/dct8/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/Yikai-Liao/dct8/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/C%2B%2B-20-00599C.svg" alt="C++20">
</p>

## Why DCT8

Manual allocators (`malloc`, `mimalloc`) keep allocation fast but push cyclic-graph lifetime tracking and per-node deallocation onto the caller, while process-wide garbage collectors force intrusive base classes or stop-the-world pauses across real-time threads. DCT8 resolves this trade-off with decoupled layers: a demand-paged virtual-cage bump arena (`dct8::lexical_arena`) for deterministic LIFO frames and a lexically scoped, 100% signal-free generational Stride-Immix collector (`dct8::heap` / `<dct8/jit_abi.h>`) for plain C++20 structs and dynamic-language VMs.

- **Zero-dependency virtual-cage arena.** `<dct8/lexical_arena.hpp>` reserves one 4 GiB demand-paged virtual cage (`MAP_NORESERVE`) split into 64 MiB per-thread slices, classifying cage pointers in 1 ALU op (`in_cage`) and rewinding frames in a single store (`enter` / `alloc` / `leave`) with zero Highway, signal, or GC coupling (powering [`v16`](https://github.com/Yikai-Liao/v16) JIT frames).
- **Zero-intrusion plain structs.** `<dct8/dct8.hpp>` requires no base classes, no object headers, and no user macros. C++20 `consteval` aggregate inspection computes exact pointer bitmasks and routes pointer-free structs statically to `NOSCAN` blocks.
- **Signal-free inline card-table barriers.** Every 4 MiB self-describing chunk places an 8 KiB card table at chunk `+0` (`512 B/card` = 1 cache line per 32 KiB block), enabling 3-instruction non-atomic write barriers (`dct8::edge<T>` / `scope::write` / `dct8_write_barrier_unchecked`) with zero `mprotect` syscalls and zero `SIGSEGV`/`SIGBUS` handlers.
- **Single-owner (`Send + !Sync`) real-time isolation & zero-copy `parcel<T>`.** Every `dct8::heap` is single-owner with zero cross-thread stop-the-world pauses (`0.0 ns` interference on all other threads); transfer self-contained cyclic graphs across threads without copying via `dct8::pack` / `parcel<T>` / `scope::adopt`.
- **Portable SIMD, lazy sweep, and cache topology.** A pure non-atomic Google Highway (`hwy::HWY_NAMESPACE`) wavefront kernel covers ARM64 NEON/SVE2 and x86_64 AVX2/AVX-512 with zero-pause lazy sweep on non-finalizable blocks and L2-aware multi-heap sizing.

## Quick start

```cmake
include(FetchContent)
FetchContent_Declare(
    dct8
    GIT_REPOSITORY https://github.com/Yikai-Liao/dct8.git
    GIT_TAG        main
)
FetchContent_MakeAvailable(dct8)

target_link_libraries(my_app PRIVATE dct8::dct8)
```

```cpp
#include <dct8/dct8.hpp>

struct GraphNode {
    int64_t             weight;
    dct8::gc<GraphNode> left;
    dct8::gc<GraphNode> right;
};

struct Embedding128 {
    float v[32]; // Statically routed to NOSCAN at compile time
};

int main() {
    dct8::heap gc; // Single-owner (Send + !Sync), signal-free default

    auto persistent = gc.run([&](dct8::scope& s) {
        auto a = s.make<GraphNode>(1, nullptr, nullptr);
        auto b = s.make<GraphNode>(2, a, nullptr);
        a->right = b; // Cyclic graphs are reclaimed automatically
        auto emb = s.make<Embedding128>();
        emb->v[0] = 1.0f;
        return a; // Auto-pinned to dct8::root<GraphNode>
    });

    gc.collect();
}
```

| API | Use |
|---|---|
| `dct8::lexical_scope` / `lexical_arena` | 4 GiB virtual-cage bump allocator with `in_cage(ptr)` and single-store RAII LIFO rewind |
| `dct8::heap` | Single-owner (`Send + !Sync`) signal-free Stride-Immix local GC heap with lazy sweep |
| `dct8::scope` / `heap::run` | Stack-only capability token; `s.make<T>(args...)` allocates with `NOSCAN` routing & RAII `~T()` |
| `dct8::edge<T>` / `scope::write` | 8 B member reference with automatic 512 B card-table write barrier (or explicit barrier) |
| `dct8::root<T>` | Move-only persistent off-heap root pinned across collections |
| `dct8::pack` / `parcel<T>` / `scope::adopt` | Zero-copy cross-thread graph transfer (16 B move-only parcel, O(1) adopt or drop) |

See [getting started](docs/guide/getting-started.md) for standalone `<dct8/lexical_arena.hpp>`, Layer-1 `<dct8/jit_abi.h>`, and opt-in `dct8::interpose` link target usage.

## Performance

Pull requests run paired AB/BA commit benchmarks and shuffled multi-block peer comparisons against full-strength upstream `microsoft/mimalloc` (`mi_malloc_small` + sized `mi_free_size`) and system `malloc`/`free` across 8 verified workloads — reporting physical latency (`ns/item` for homogeneous arena and tree streams, call latency plus `rt_p99_us` / `rt_max_us` tail metrics for generational, cyclic DAG, heterogeneous `NOSCAN`+RAII, cross-thread handoff, and real-time isolation regimes). See the [benchmark protocol](docs/development/benchmarking.md) for commands and anti-cheat oracle rules.

[![Main performance trend](https://raw.githubusercontent.com/Yikai-Liao/dct8/benchmark-data/preview.svg)](docs/development/benchmarking.md)

## When to use something else

- **Deterministic per-object destruction without `make<T>`:** raw `operator new` inside `dct8::guard` does not track C++ destructors automatically; use `dct8::make<T>` or standard RAII (`std::unique_ptr`).
- **Hard 32-bit or non-POSIX virtual-memory environments:** `lexical_arena` and `heap` rely on 64-bit virtual address reservations (`mmap` / `mach_vm_map`); Windows support is tracked on the [roadmap](ROADMAP.md).
- **Compacting / moving GC for extreme long-lived fragmentation:** DCT8 keeps addresses non-moving for plain C++ `T*` compatibility and relies on Immix-style slot recycling rather than relocation.

## Status by language

Each language package is versioned and released independently ([`RELEASING.md`](RELEASING.md)).

| Capability | C++20 (`cpp/`) | Rust (`rust/dct8/`) |
|---|---|---|
| 4 GiB virtual-cage `lexical_arena` | Implemented | Implemented (`LexicalCage` + `DualBank`) |
| Signal-free card-table generational `heap` | Implemented | Planned |
| Compile-time `NOSCAN` projection & finalizers | Implemented | Planned |
| Unmanaged real-time thread isolation | Implemented | Planned |

See the [roadmap](ROADMAP.md) for the planned native Rust crate design and acceptance criteria.

## Learn more

| Topic | Document |
|---|---|
| Getting started, CMake FetchContent, and API guide | [`docs/guide/getting-started.md`](docs/guide/getting-started.md) |
| Virtual-cage, reachability, card-barrier, destructor, and RT isolation contracts | [`conformance/semantics.md`](conformance/semantics.md) |
| C++20 engine architecture, `BlockMeta` layout, Highway wavefront, and safepoints | [`docs/design/engine.md`](docs/design/engine.md) |
| Benchmarks, physical metrics, `mimalloc` peer anchor, and Core SLOC | [`docs/development/benchmarking.md`](docs/development/benchmarking.md) |
| All documentation and single-owner index | [`docs/README.md`](docs/README.md) |

## Contributing

Bug reports, measurements on other CPUs, and PRs are welcome, including AI-assisted contributions reviewed and owned by a human contributor. Read [`CONTRIBUTING.md`](CONTRIBUTING.md) first. Commits use Conventional Commits and are signed off under the [Developer Certificate of Origin](https://developercertificate.org/) (`git commit -s`).

## License

DCT8 is licensed under the [MIT License](LICENSE).
