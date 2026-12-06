# Memory and GC semantics

This document defines the virtual-cage, lexical-scope, reachability, generational card-barrier, destructor, and thread-isolation guarantees shared across DCT8 implementations (C++20 today in `cpp/`, and the planned native Rust port in `rust/dct8/`).

## Two-layer memory model

DCT8 separates two independent memory substrates with distinct guarantees and dependency boundaries:

1. **Virtual-address-isolated lexical arena (`lexical_arena` / `lexical_region`)**: a demand-paged bump allocator with O(1) LIFO rewind and O(1) pointer-membership classification, with zero tracing-GC, SIMD, or signal-handler dependencies.
2. **Local generational tracing GC (`heap` / `dct8_heap_t`)**: an isolated, non-moving, 100% signal-free Stride-Immix garbage collector scoped to explicit lexical regions, with inline per-chunk software card-table generational barriers and zero pause interference on unmanaged threads.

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
- **Root sources:** collection treats as live roots (a) all persistent `root<T>` / `dct8_root_alloc` handles and VM root walkers owned by the heap, (b) conservative stack words and callee-saved registers (`_setjmp` snapshot) of threads attached to the heap, and (c) dirty mature blocks recorded by the inline per-chunk card table during minor collections.
- **Cyclic and multi-parent graphs:** arbitrary reference cycles and multi-parent DAGs become unreachable and are reclaimed automatically once no root path reaches them.
- **Exact pointer projection (`make<T>`):** compile-time pointer inspection classifies each type as `NOSCAN` only when the type contains no pointer subobjects and is trivially destructible. Pointer-bearing aggregates, private-field classes, and non-trivially-destructible types are never misclassified as `NOSCAN`. Untyped `operator new` allocations scan all pointer-aligned words conservatively.

### Signal-free card-table generational soundness

- DCT8 is 100% signal-free and `mprotect`-free across all modes (`collection_mode::full` / `DCT8_BARRIER_NONE` and `collection_mode::generational` / `DCT8_BARRIER_CARD_TABLE`). DCT8 never installs `SIGSEGV`/`SIGBUS` handlers and never marks heap pages read-only, keeping kernel syscalls (`read`/`recv`), LLDB, ASan, TSan, CUDA, and embedded host runtimes free of unexpected faults.
- Each 4 MiB self-describing chunk places an 8 KiB card table (`512 B/card` = `64 B` / 1 cache line per 32 KiB block) at chunk offset `+0`. Under `collection_mode::generational` (C++20 via `scope::write(owner, ...)`), or `DCT8_BARRIER_CARD_TABLE` (C11/JIT via `dct8_write_barrier` / `dct8_write_barrier_unchecked`), mutating a pointer field in a mature object marks its head card in 3 instructions.
- Blocks freshly auto-promoted from nursery to mature have all 64 cards marked dirty until scanned cleanly, guaranteeing pre-promotion old-to-young references are never missed. Explicit `collect()` promotes all surviving nursery objects and clears mature cards cleanly since the nursery is empty.
- Subsequent minor collections scan every mature block with at least one dirty card (via Highway SIMD) so young objects referenced only from mature objects always survive.
- Alignment requests exceeding the 32 KiB block size (`align > 32768`) are rejected (`nullptr`), guaranteeing every `kLargeSpan` object payload starts inside head chunk 0 (`offset = 160 KiB < 4 MiB`) so card writes never alias user payload bytes.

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
