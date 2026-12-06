# Memory and GC semantics

This document defines the virtual-cage, lexical-scope, reachability, write-watch, destructor, and thread-isolation guarantees shared across DCT8 implementations (C++20 today in `cpp/`, and the planned native Rust port in `rust/dct8/`).

## Two-layer memory model

DCT8 separates two independent memory substrates with distinct guarantees and dependency boundaries:

1. **Virtual-address-isolated lexical arena (`lexical_arena` / `lexical_region`)**: a demand-paged bump allocator with O(1) LIFO rewind and O(1) pointer-membership classification, with zero tracing-GC, SIMD, or signal-handler dependencies.
2. **Local generational tracing GC (`space`)**: an isolated, non-moving Stride-Immix garbage collector scoped to explicit lexical regions, with hardware write-watched generational barriers and zero pause interference on unmanaged threads.

## Lexical arena contract

- **Demand-paged virtual cage:** the process reserves one contiguous 4 GiB virtual address range (`MAP_NORESERVE` on POSIX) partitioned into 64 MiB per-thread slices (`kMaxSlices = 64`). Untouched pages consume zero physical RSS.
- **One-operation pointer classification (`in_cage`):** `in_cage(ptr)` returns `true` if and only if `ptr` falls inside the process virtual cage via an unsigned range test `(uintptr_t(p) - cage_base) < cage_size`. Pointers inside the cage never alias external host or runtime heap objects (such as CPython `PyObject*` allocations).
- **Alignment:** every allocation from `alloc(bytes)` is aligned to 32 bytes (with a minimum 32-byte stride for zero-byte requests).
- **LIFO frame rewind (`enter` / `alloc` / `leave`):** `enter()` captures an opaque mark encoding both the current slice bump offset and the overflow vector depth. `leave(mark)` rewinds the slice offset in a single store and frees any overflow allocations made since `mark`. Nested frames preserve all outer allocations intact; after `leave(outer)`, subsequent `alloc()` calls reuse the rewound slice addresses.
- **Overflow fallback:** if a thread exceeds its 64 MiB slice (or the 64-slice process cage is exhausted), allocations fall back transparently to 32-byte aligned heap storage tracked per thread and freed deterministically by `leave(mark)` or thread exit. Overflow allocations are outside the 4 GiB cage (`in_cage` returns `false`).
- **Zero hidden runtime coupling:** `lexical_arena` never installs signal handlers, never registers threads with a collector, and never depends on Google Highway or `dct8::space`.

## Tracing GC space contract

### Isolation and lexical interposition

- Each `space` owns an isolated virtual region carved from a process-wide 32 GiB virtual pool (3/4 small-object Stride-Immix space, 1/4 large-object space, 4 MiB physical commit slabs). Multiple `space` instances do not share object graphs or safepoint barriers.
- A thread participates in a `space` only while inside an active `guard` (or `space::run(...)`). Nested `guard` objects targeting the same `space` increment a nesting depth; nested guards targeting a different `space` save and restore the outer thread-local bins cleanly.
- In C++20, unless `DCT8_DISABLE_GLOBAL_NEW_OVERRIDE` (or legacy `PULSE_DISABLE_GLOBAL_NEW_OVERRIDE`) is defined, global `operator new` / `operator delete` route allocations on guarded threads into the active `space` and forward allocations on unguarded threads directly to the system allocator. `operator delete` on a pointer owned by a `space` is a safe no-op; `operator delete` on an external pointer forwards to `std::free`.
- `make<T>(args...)` allocates directly from typed `scan` or `noscan` bins on guarded threads (and falls back to `std::malloc` outside a guard).

### Reachability and non-moving slots

- **Non-moving addresses:** live objects are never relocated, so raw pointers (`T*`) and cyclic graphs remain address-stable for the object's lifetime.
- **Root sources:** collection treats as live roots (a) all persistent `var<T>` handles owned by the `space`, (b) conservative stack words and callee-saved registers (`_setjmp` snapshot) of threads participating in the `space`, and (c) dirty mature blocks recorded by the write-watch barrier during minor collections.
- **Cyclic and multi-parent graphs:** arbitrary reference cycles and multi-parent DAGs become unreachable and are reclaimed automatically once no root path reaches them.
- **Exact pointer projection (`make<T>`):** compile-time pointer inspection classifies each type as `NOSCAN` only when the type contains no pointer subobjects and is trivially destructible. Pointer-bearing aggregates, private-field classes, and non-trivially-destructible types are never misclassified as `NOSCAN`. Untyped `operator new` allocations scan all pointer-aligned words conservatively.

### Hardware write-watch generational soundness

- Surviving small-object blocks that age into the mature generation are sealed read-only (`mprotect(..., PROT_READ)`).
- Any raw store into a sealed mature block traps to the write-watch signal handler (`SIGSEGV` / `SIGBUS`), which checks the faulting address against the global virtual-pool bitmap, unprotects the block (`PROT_READ | PROT_WRITE`), and marks it dirty in the remembered set.
- Faults outside DCT8's managed virtual pool are forwarded immediately to any previously installed signal handler or re-raised with `SIG_DFL`; DCT8 never swallows unrelated application faults.
- Subsequent minor collections scan every dirty mature block so young objects referenced only from mature objects always survive.

### Destructors and finalization

- Objects constructed via `make<T>(args...)` whose type is non-trivially destructible (`!std::is_trivially_destructible_v<T>`) have their destructor registered with the owning `space`.
- Each registered destructor runs at most once, before the slot is swept and recycled, and every surviving object's destructor runs deterministically when `~space()` destroys the space.
- Raw `operator new` does not carry type information to the allocator and therefore does not register C++ destructors automatically; use `make<T>` whenever RAII finalization is required.

### Real-time unmanaged thread isolation

- Threads that never enter a `guard` for a `space`, and guarded threads currently inside an `unmanaged_guard`, are never paused by safepoints or collections of that `space`.
- `unmanaged_guard` snapshots registers and stack bounds on entry, detaches the thread from the active `space` so external `new`/`delete` hit the system allocator directly, and waits on re-entry only if a collection is actively running when the guard ends.
- Cooperative long-running loops inside a `guard` that do not allocate should call `dct8::poll()` periodically so parallel collections do not wait indefinitely for that thread to reach an allocation safepoint.

### Space and cache-topology bounds

- When `config::collect_bytes == 0` or `config::eden_bytes == 0`, DCT8 probes runtime CPU L1/L2/L3 cache topology (including heterogeneous P-core / E-core clusters) to size per-CPU Eden and shared collection thresholds, rounding all budgets to multiples of the 32 KiB block size.
- Explicit `arena_bytes` (minimum 64 MiB), `collect_bytes`, and `eden_bytes` override automatic sizing while preserving block-size alignment.

## Language adapters

### C++20 (`cpp/`)

The C++20 implementation in `cpp/include/dct8/` is header-only and implements the full contract above, plus drop-in compatibility headers `<pulse/lexical_arena.hpp>`, `<pulse/pulse_gc.hpp>`, and `namespace pulse = dct8` throughout 0.x.

### Rust (`rust/dct8/`, planned)

The planned Rust port will implement the same virtual-cage `LexicalArena` contract (4 GiB demand-paged cage, 64 MiB slices, 1-ALU `in_cage`, O(1) LIFO rewind) and an explicit-root generational Stride-Immix `Space` using Rust's `Trace` / `NoScan` traits rather than global allocator interposition or conservative C++ stack scanning. Idiomatic ownership and drop semantics will be documented in `rust/dct8/` when implementation begins.
