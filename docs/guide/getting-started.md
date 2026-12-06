# Getting started

DCT8 1.0 is a compiled C++20 / C11 memory substrate (`libdct8.a` + opt-in `libdct8_interpose.a`) providing a demand-paged lexical scratch arena (`<dct8/lexical_arena.hpp>`), a language-neutral VM/JIT substrate (`<dct8/jit_abi.h>`), and an isolated local tracing garbage collector (`<dct8/gc.hpp>`) built over unbounded 4 MiB self-describing chunks. See [architecture v1](../design/architecture-v1.md) for the exact build targets and layer contracts.

## Requirements

- C++20 compiler (Clang 15+ or GCC 11+ on macOS ARM64 or Linux x86_64/ARM64).
- CMake 3.22+.
- [Google Highway](https://github.com/google/highway) (mandatory `PRIVATE` dependency of `dct8::dct8`, isolated inside `cpp/src/mark_sweep_simd.cpp` with `HWY_DYNAMIC_DISPATCH`; discovered via CMake config, `pkg-config`, or fetched automatically by CMake).

## Install with CMake FetchContent

```cmake
include(FetchContent)
FetchContent_Declare(
    dct8
    GIT_REPOSITORY https://github.com/Yikai-Liao/dct8.git
    GIT_TAG        main
)
FetchContent_MakeAvailable(dct8)

# Core library (Layers 0, 1, 2 — never overrides global ::operator new/delete)
target_link_libraries(my_app PRIVATE dct8::dct8)

# Optional Layer 3: opt-in scoped ::operator new/delete interposition
# target_link_libraries(my_app PRIVATE dct8::interpose)
```

## Choose an API

| You want to | Use |
|---|---|
| Allocate 64-byte-aligned RAII LIFO scratch with O(1) rewind | `<dct8/lexical_arena.hpp>` (`dct8::lexical_scope`, `dct8::lexical_arena::in_cage`) |
| Drive a dynamic-language JIT or VM heap from C11/C++20 | `<dct8/jit_abi.h>` (`dct8_heap_create`, `dct8_register_type`, `dct8_thread_hot`, `dct8_manual_free`) |
| Create an isolated signal-free local C++20 GC heap | `<dct8/gc.hpp>` (`dct8::heap`, `heap::run([](dct8::scope& s) { ... })`) |
| Allocate managed objects with compile-time `NOSCAN` routing and `~T()` | `s.make<T>(args...)` -> `dct8::gc<T>` |
| Pin a persistent off-heap root across collections | `s.pin(p)` -> `dct8::root<T>` (or return `gc<T>` from `heap::run`) |
| Use a trivially destructible GC-backed dynamic array | `dct8::vec<T>` (`with_size`, `filled`, `emplace_back`, `clone`) |
| Bind an STL container to a specific GC heap | `dct8::allocator<T>(s)` |
| Escape a managed scope for blocking I/O or real-time work | `s.unmanaged([&] { ... })` |
| Route unmodified `new` / `delete` inside `heap::run` | Link `dct8::interpose` (0.0 ns bypass on unmanaged threads) |

## Using `dct8::lexical_scope` (Layer 0)

```cpp
#include <dct8/lexical_arena.hpp>
#include <cassert>

void run_jit_frame() {
    dct8::lexical_scope scratch;
    auto tile = scratch.alloc_array<double>(1024); // 64 B aligned for Highway SIMD
    assert(dct8::lexical_arena::in_cage(tile.data()));
    tile[0] = 42.0;
} // Single-store LIFO rewind; 4 MiB thread slices recycle on thread exit
```

## Using `dct8::heap` and `dct8::scope` (Layer 2)

```cpp
#include <dct8/dct8.hpp>

struct GraphNode {
    int64_t             weight;
    dct8::gc<GraphNode> left;
    dct8::gc<GraphNode> right;
};

struct Embedding128 {
    float v[32]; // Automatically routed to NOSCAN at compile time
};

int main() {
    dct8::heap gc; // Default: signal-free collection_mode::full (zero SIGSEGV/SIGBUS)

    auto persistent = gc.run([&](dct8::scope& s) {
        auto a = s.make<GraphNode>(1, nullptr, nullptr);
        auto b = s.make<GraphNode>(2, a, nullptr);
        a->right = b; // Cyclic graphs are reclaimed automatically

        auto emb = s.make<Embedding128>();
        emb->v[0] = 1.0f;
        return a; // Auto-pinned to dct8::root<GraphNode>
    });

    gc.collect();
} // `persistent` is destroyed before `gc`
```

## Opt-in generational card-table GC and `dct8::interpose`

Pass `dct8::heap_options{.mode = dct8::collection_mode::generational}` to opt into signal-free, `mprotect`-free generational Minor GC backed by per-chunk 512 B software card tables, and route mature-to-young pointer writes through `s.write(owner, &Owner::field, val)` (or `s.write(owner, owner->slot, val)` — 3 instructions on `gc<T>`/`root<T>`). Link `dct8::interpose` instead of `dct8::dct8` only in executables that want unmodified `new`/`delete` inside `dct8::scope` routed into the active heap.
