# Getting started

DCT8 is a header-only C++20 memory substrate providing a zero-dependency 4 GiB virtual-cage lexical arena (`dct8::lexical_arena`) and an isolated, hardware write-watched generational garbage collector (`dct8::space`) for plain C++ structs and classes. See [shared semantics](../../conformance/semantics.md) for the exact memory and isolation contracts.

## Requirements

- C++20 compiler (Clang or GCC on macOS ARM64 or Linux x86_64/ARM64).
- CMake 3.22+.
- [Google Highway](https://github.com/google/highway) (required by `<dct8/dct8.hpp>`; discovered via CMake config, `pkg-config`, or fetched automatically by CMake). `<dct8/lexical_arena.hpp>` has zero Highway dependency and can be included directly from `cpp/include` without linking Highway.

## Install with CMake FetchContent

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

For consumers that only need `<dct8/lexical_arena.hpp>` (such as JIT runtimes), adding `cpp/include` to the include path avoids both Google Highway and global `operator new` interposition.

## Choose an API

| You want to | Use |
|---|---|
| Allocate sub-nanosecond LIFO scratch inside a 4 GiB isolated virtual cage | `dct8::lexical_arena::enter()` / `alloc(bytes)` / `leave(mark)` |
| Test in 1 ALU op whether a pointer belongs to the lexical cage | `dct8::lexical_arena::in_cage(ptr)` |
| Create an isolated local GC heap | `dct8::space gc(dct8::config{...})` |
| Route unmodified `new` / `delete` in a lexical scope into `gc` | `dct8::guard _(gc)` or `gc.run([&] { ... })` |
| Pin a persistent root across collections | `dct8::var<T> root(gc)` |
| Allocate with compile-time `NOSCAN` routing and RAII `~T()` finalization | `dct8::make<T>(args...)` |
| Escape a managed scope for blocking I/O or real-time work | `dct8::unmanaged_guard _` |
| Cooperate with parallel safepoints inside non-allocating spin loops | `dct8::poll()` |

## Using `dct8::lexical_arena`

```cpp
#include <dct8/lexical_arena.hpp>
#include <cassert>
#include <cstdint>

void run_jit_frame() {
    const std::uint64_t mark = dct8::lexical_arena::enter();
    auto* buf = static_cast<std::uint64_t*>(dct8::lexical_arena::alloc(256));
    assert(dct8::lexical_arena::in_cage(buf));
    buf[0] = 42;
    dct8::lexical_arena::leave(mark); // Single-store LIFO rewind
}
```

## Using `dct8::space` (zero-intrusion tracing GC)

```cpp
#include <dct8/dct8.hpp>

struct GraphNode {
    int64_t    weight;
    GraphNode* left;
    GraphNode* right;
};

struct Embedding128 {
    float v[32]; // Automatically routed to NOSCAN at compile time
};

int main() {
    dct8::space gc;
    dct8::var<GraphNode> persistent_root(gc);

    {
        dct8::guard _(gc);
        auto* a = new GraphNode{1, nullptr, nullptr};
        auto* b = new GraphNode{2, a, nullptr};
        a->right = b; // Cyclic graphs are reclaimed automatically

        auto* emb = dct8::make<Embedding128>();
        emb->v[0] = 1.0f;
        persistent_root = a;
    }

    gc.collect();
}
```

## Disabling global `operator new` override

Define `DCT8_DISABLE_GLOBAL_NEW_OVERRIDE` before including `<dct8/dct8.hpp>` if you want to opt out of global `operator new`/`delete` interposition and allocate exclusively through `dct8::make<T>(...)` and `dct8::allocator<T>`.

## Legacy `pulse` compatibility

Through 0.x, `<pulse/lexical_arena.hpp>`, `<pulse/pulse_gc.hpp>`, `namespace pulse`, and the CMake aliases `pulsegc::pulsegc` and `pulse_gc` remain available as thin forwarding aliases. New code should include `<dct8/dct8.hpp>` or `<dct8/lexical_arena.hpp>` and link `dct8::dct8`.
