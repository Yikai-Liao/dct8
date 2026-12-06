# Roadmap

This page tracks unfinished work and its acceptance conditions. Current 0.x behavior lives in [getting started](docs/guide/getting-started.md), the [engine reference](docs/design/engine.md), and [shared semantics](conformance/semantics.md); the finalized 1.0 layered design and C11/C++20 contracts live in [architecture v1](docs/design/architecture-v1.md). Remove an item once it lands or is rejected.

## Phase 1: DCT8 1.0 compiled core and legacy retirement

- **Compiled static library architecture (`libdct8.a` + `libdct8_interpose.a`):** Replace the monolithic 0.x header-only `dct8.hpp` with two CMake targets (`dct8::dct8` and link-only `dct8::interpose`), mandatory unconditional Google Highway with multi-target dynamic dispatch (`HWY_DYNAMIC_DISPATCH` for portable x86_64 AVX2/AVX-512 and ARM64 NEON/SVE2) in `cpp/src/mark_sweep_simd.cpp`, unbounded 4 MiB self-describing chunks + `chunk_bitmap` (+ LA57 fallback), separate `.cpp` translation units for parallel/incremental build speed, and the thin public headers `<dct8/{lexical_arena.hpp,jit_abi.h,gc.hpp}>` specified in [architecture v1](docs/design/architecture-v1.md). Done when all audited 0.x defects listed in [architecture v1](docs/design/architecture-v1.md) are fixed, `policy.toml` enforces header hygiene, paired benchmarks show zero regression, and all governance and CTest gates pass.
- **Direct deletion of legacy `pulse` and 0.x APIs (no compatibility shim):** Directly delete `<pulse/*.hpp>`, `namespace pulse`, CMake aliases `pulsegc::pulsegc` / `pulse_gc`, and 0.x `dct8::{space, guard, unmanaged_guard, var, make}` upon landing 1.0, updating tests, benchmarks, and docs in the same release with zero deprecated transition headers.
- **Sanitizer, `fork()`, and stress CI lanes:** Add ASan/UBSan/TSan, POSIX `fork()` (`pthread_atfork`), lock-free orphaned `MANUAL` reclamation, and multi-core `mprotect` write-watch stress coverage in `cpp/tests/`.

## Phase 2: V16 JIT substrate validation (Phases 2a and 2b)

- **Phase 2a (`DCT8_RECLAIM_MANUAL` hot-bin validation):** Validate V16 per-thread `dct8_heap_t` integration, deterministic hot-bin ordering, on-demand self-describing chunk RSS behavior, `chunk_bitmap` membership lookups, and cross-thread lock-free `dct8_manual_free` reclamation under single-thread and free-threaded CPython 3.15/3.15t workloads, micro-tuning `MANUAL` stats and slow paths without adding new public APIs.
- **Phase 2b (`DCT8_RECLAIM_TRACED_LAZY_FIN` bulk sweep validation):** Validate O(0) bitmap bulk sweep for `needs_finalize == 0` blocks and conditional `dct8_mark_block_finalizable` finalization on closed-region tree and graph allocations with zero new public APIs.

## Phase 3: Production UAF audit, platform expansion, and Rust port

- **`dct8::interpose` production UAF audit (`<dct8/interpose.hpp>`):** Add `process_shield` and `freed_bits`-backed temporal memory safety auditing on top of `libdct8_interpose.a` for C/C++ production diagnostics.
- **Windows virtual-memory and write-watch backend:** Map Layer 0 (`lexical_arena`) and Layer 1/2 self-describing aligned chunks + `chunk_bitmap` onto `VirtualAlloc(MEM_RESERVE)` and opt-in write-watch sealing onto `VirtualProtect` + vectored exception handling (or `MEM_WRITE_WATCH`). Done when Windows CI passes the full conformance suite without regressing POSIX fast paths.
- **Native Rust implementation (`rust/dct8/`):** Provide safe Rust bindings and/or native implementations over the same virtual-cage Layer 0 (`LexicalArena`) and Layer 1 (`jit_abi.h` / typed local GC `Heap` with `Trace` and `NoScan` traits, no `#[global_allocator]` interposition), then register `[code.languages.rust]` in `policy.toml` and add `bench/rust/` workers once conformance passes [`conformance/semantics.md`](conformance/semantics.md).
- **Benchmark tooling expansion:** Track peak RSS and per-collection pause percentiles alongside `ns/item` and call latency, and evaluate additional pinned C/C++ peers (such as Boehm BDWGC in cyclic graph regimes) under identical verification oracles.

## Not planned

- **Global process-wide stop-the-world GC:** DCT8 heaps remain scoped and thread-isolated so unmanaged real-time threads experience zero pause interference.
- **Optional no-Highway build mode:** Google Highway is a mandatory core dependency for SIMD marking and sweeping.
- **Exact moving/compacting collector for unmodified C++ pointers:** Conservative stack/register scanning and plain C++ pointers require non-moving slots; fragmentation is managed via three-tier Stride-Immix/geometric/span recycling instead of object relocation.
