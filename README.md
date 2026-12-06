# DCT8 (`Gen-Stride-Immix` + 4 GiB `lexical_arena`)

**DCT8** (formerly `PulseGC`) is a zero-intrusion, header-only **C++20 + [Google Highway](https://github.com/google/highway)** memory substrate providing:

1. **`dct8::lexical_arena` (`<dct8/lexical_arena.hpp>`)** — Zero-dependency 4 GiB virtual-address-isolated bump arena with 1-ALU `in_cage(ptr)` pointer classification and single-store `enter()`/`alloc()`/`leave()` LIFO rewind (powering [`v16`](https://github.com/Yikai-Liao/v16) JIT frames).
2. **`dct8::space` (`<dct8/dct8.hpp>`)** — Hardware write-watched generational Stride-Immix local garbage collector (`Gen-Stride-Immix`) for plain C++20 structs and classes (zero base classes, zero object headers, zero macros, `0.0 ns` pause interference on unmanaged real-time threads).

Legacy `<pulse/lexical_arena.hpp>`, `<pulse/pulse_gc.hpp>`, and `namespace pulse` aliases remain provided for drop-in source compatibility.

## Quick Start

```cpp
#include <dct8/dct8.hpp>

struct GraphNode {
    int64_t    weight;
    GraphNode* left;
    GraphNode* right;
};

struct Embedding128 {
    float v[32]; // Statically routed to NOSCAN at compile time
};

int main() {
    dct8::space gc;
    dct8::var<GraphNode> persistent_root(gc);

    {
        dct8::guard _(gc);
        auto* a = new GraphNode{1, nullptr, nullptr};
        auto* b = new GraphNode{2, a, nullptr};
        a->right = b; // Cyclic graph reclaimed automatically
        auto* emb = dct8::make<Embedding128>();
        (void)emb;
        persistent_root = a;
    }
    gc.collect();
}
```

## Build, Verify & Benchmark (`Foundry`)

```bash
# Install Foundry CLI & check governance gates
bun install
bun run --silent tools check

# Build & run C++20 correctness, MMU write-watch & concurrency tests
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8
ctest --test-dir build --output-on-failure -V

# Paired A/B regression gate vs HEAD & peer benchmark vs Microsoft mimalloc v3.7.1
bun run --silent tools compare commit HEAD --pairs 15
bun run --silent tools compare peers --blocks 5
```

## License

Released under the [MIT License](LICENSE).
