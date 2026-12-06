# Roadmap

This page tracks unfinished work and its acceptance conditions. Current behavior belongs in [getting started](docs/guide/getting-started.md), the [engine reference](docs/design/engine.md), and [shared semantics](conformance/semantics.md); remove an item once it lands or is rejected.

## C++20 engine

- **Header modularization within `cpp/include/dct8/`:** split internal subsystems of `dct8.hpp` (topology probing, MMU write-watch pool, Highway wavefront marking, safepoint coordination) into internal detail headers under `cpp/include/dct8/detail/` while keeping `<dct8/dct8.hpp>` as the single public entry point and staying within the `tracing-gc-budget` Core SLOC ceiling. Done when paired benchmarks show zero regression and all governance and CTest gates pass.
- **Sanitizer & stress CI lanes:** add ASan/UBSan/TSan and multi-core `mprotect` race stress coverage for non-interposed builds (`DCT8_DISABLE_GLOBAL_NEW_OVERRIDE`) and `lexical_arena` thread-churn overflow paths.
- **Windows virtual-memory and write-watch backend:** map `lexical_arena` onto `VirtualAlloc(MEM_RESERVE)` and `dct8::space` write-watch sealing onto `VirtualProtect` + vectored exception handling (or `MEM_WRITE_WATCH`). Done when Windows CI passes the full conformance suite without regressing POSIX fast paths.
- **Retire legacy `pulse` aliases before 1.0:** keep `<pulse/lexical_arena.hpp>`, `<pulse/pulse_gc.hpp>`, `namespace pulse`, and CMake aliases `pulsegc::pulsegc` / `pulse_gc` through 0.x, and remove them on the 1.0 release with migration notes.

## Rust implementation (planned)

A native Rust port in `rust/dct8/` is planned to provide the same two-layer memory model with idiomatic Rust safety contracts:

1. **`rust/dct8/` virtual-cage `LexicalArena`:** 4 GiB demand-paged virtual cage with 64 MiB per-thread slices, 1-ALU `in_cage(ptr)` check, and LIFO `enter`/`alloc`/`leave` frames exposing safe scoped borrows and overflow fallback.
2. **Typed local GC space (`dct8::Space`):** explicit-root generational Stride-Immix space with `Trace` / `NoScan` traits (no global `#[global_allocator]` interposition), hardware write-watch dirty tracking, and unmanaged thread isolation.
3. **Cross-language conformance & benchmarks:** register `[code.languages.rust]` in `policy.toml` and add Rust worker targets in `bench/rust/` once the crate builds and passes the shared contracts in [`conformance/semantics.md`](conformance/semantics.md).

## Benchmark tooling

- **Peak RSS & pause-tail tracking:** record resident memory and per-collection pause percentiles alongside `ns/item` and call latency across all generational scenarios.
- **Broader peer baselines:** evaluate additional C/C++ memory peers (such as Boehm BDWGC in cyclic graph regimes) under identical verification oracles once pinned via CMake FetchContent.

## Not planned

- **Global process-wide stop-the-world GC:** DCT8 spaces remain lexically scoped and thread-local/isolated so unmanaged real-time threads experience zero pause interference.
- **Exact moving/compacting collector for unmodified C++ pointers:** conservative stack/register scanning and plain C++ `T*` pointers require non-moving slots; fragmentation is managed via Immix-style line/slot recycling instead of object relocation.
