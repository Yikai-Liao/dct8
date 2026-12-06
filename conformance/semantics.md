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

## Tracing GC heap contract

### Single-owner (`Send + !Sync`) isolation and lexical interposition

- Each `dct8::heap` (`dct8_heap_t`) is **single-owner (`Send + !Sync`)** and owns an isolated graph backed by on-demand 4 MiB self-describing chunks carved from a process-wide virtual pool (`ChunkRadix` + 8 MiB `chunk_bitmap`, zero upfront multi-GiB VA ceiling). An unattached `dct8::heap` is movable (`heap(heap&&)`) across threads while preserving existing `root<T>` handles; attaching a heap concurrently from a second thread traps deterministically via `std::abort()`.
- A thread participates in a `heap` only while inside an active `heap::run(...)` / `dct8::scope` (or `dct8_thread_attach` / `dct8_thread_detach`). Nested same-thread scopes on the same heap increment attach depth in O(1); nested scopes targeting a different heap trim active bins and restore the outer heap cleanly on exit.
- Linking `dct8::dct8` never overrides global `::operator new` / `::operator delete`. Opting in by linking `dct8::interpose` routes global `operator new` / `operator delete` inside an active `dct8::scope` into that heap while bypassing external threads directly to the system allocator (`0.0 ns` interference). `operator delete` on a managed pointer is a safe no-op; on an external pointer it forwards to `std::free`.
- `scope::make<T>(args...)` allocates directly from typed `scan`, `noscan`, or finalizable bins with compile-time pointer projection and exception-safe ctor-throw rollback.
- **Zero-copy cross-thread transfer (`dct8::parcel<T>`):** self-contained graphs (including cycles, Tier-3 spans, `> 4 MiB` `kLargeSpan`s, and RAII `~T()` objects) are constructed inside `dct8::pack(fn)` (`dct8_parcel_begin` / `dct8_parcel_seal`) and transferred across threads without copying. Consumers either drop `parcel<T>` directly (running any live RAII finalizers before returning blocks to the global chunk pool) or splice its blocks into a destination heap in O(1) via `scope::adopt(parcel<T>&&)`.

### Reachability, non-moving slots, and lazy sweep

- **Non-moving addresses:** live objects are never relocated, so raw pointers (`T*`), `gc<T>`, `edge<T>`, and cyclic graphs remain address-stable for the object's lifetime.
- **Root sources:** collection treats as live roots (a) all persistent `root<T>` / `dct8_root_alloc` handles and VM root walkers owned by the heap, (b) conservative stack words and callee-saved registers (`_setjmp` snapshot) of the owning attached thread, and (c) dirty mature blocks recorded by the inline per-chunk card table during minor collections.
- **Cyclic and multi-parent graphs:** arbitrary reference cycles and multi-parent DAGs become unreachable and are reclaimed automatically once no root path reaches them.
- **Exact pointer projection (`make<T>`):** compile-time pointer inspection classifies each type as `NOSCAN` only when the type contains no pointer subobjects (`T*`, `gc<T>`, `edge<T>`, `vec<T>`) and is trivially destructible. Pointer-bearing aggregates, private-field classes, and non-trivially-destructible types are never misclassified as `NOSCAN`. Untyped `operator new` allocations scan all pointer-aligned words conservatively.
- **Lazy sweep:** dead blocks (`touched_epoch != gc_epoch`) are freed in O(1) immediately after marking. Partially live non-finalizable blocks defer bitmap sweeping (`needs_lazy_sweep = 1`) until bin refill (skipping 1-slot holes) or the next GC visit, giving 0 ns sweep pause on non-finalizable live blocks.

### Signal-free card-table generational soundness

- DCT8 is 100% signal-free and `mprotect`-free across all modes (`collection_mode::full` / `DCT8_BARRIER_NONE` and `collection_mode::generational` / `DCT8_BARRIER_CARD_TABLE`). DCT8 never installs `SIGSEGV`/`SIGBUS` handlers and never marks heap pages read-only, keeping kernel syscalls (`read`/`recv`), LLDB, ASan, TSan, CUDA, and embedded host runtimes free of unexpected faults.
- Each 4 MiB self-describing chunk places an 8 KiB card table (`512 B/card` = `64 B` / 1 cache line per 32 KiB block) at chunk offset `+0`. Under `collection_mode::generational` (C++20 via `dct8::edge<T>` member references or `scope::write(owner, ...)`), or `DCT8_BARRIER_CARD_TABLE` (C11/JIT via `dct8_write_barrier` / `dct8_write_barrier_unchecked`), mutating a pointer field in a mature object marks its card with a plain non-atomic byte store.
- `dct8::edge<T>` (8 B, trivially destructible) defines both `operator=(gc<T>)` and explicit copy-assignment `operator=(const edge&)`, safely no-oping on stack/`malloc` slots and routing continuation chunks of `> 4 MiB` `kLargeSpan`s via `ChunkRadix` onto `head_chunk->cards[320]` (`metas[5]`).
- Mature promotion is monotonic: once a block enters the mature generation it stays mature until 100% dead, and blocks freshly auto-promoted from nursery have all 64 cards marked dirty until scanned cleanly, guaranteeing pre-promotion old-to-young references are never missed. Explicit `collect()` promotes surviving nursery objects and clears mature cards cleanly since the nursery is empty.
- Subsequent minor collections scan every mature block with at least one dirty card (via Highway SIMD, checking every card spanned by objects `> 512 B`) so young objects referenced only from mature objects always survive.
- Alignment requests exceeding the 32 KiB block size (`align > 32768`) are rejected (`nullptr`), guaranteeing every `kLargeSpan` object payload starts inside head chunk 0 (`offset = 160 KiB < 4 MiB`) so card writes never alias user payload bytes.

### Destructors and finalization

- Objects constructed via `scope::make<T>(args...)` whose type is non-trivially destructible (`!std::is_trivially_destructible_v<T>`) have their destructor registered with the owning `heap`.
- Each registered destructor runs at most once: dead slots in finalizable blocks (`finalize_fn != nullptr && (!lazy_fin || needs_finalize)`) execute deterministically before `collect()` returns (and inside `dct8_parcel_drop` / `~heap()`), never deferred into lazy sweep.
- Raw `operator new` does not carry type information to the allocator and therefore does not register C++ destructors automatically; use `scope::make<T>` whenever RAII finalization is required.

### Real-time unmanaged thread isolation

- Because every `dct8::heap` is single-owner (`Send + !Sync`) with zero cross-thread stop-the-world coordinator, collections on one thread never pause, signal, or synchronize with any other thread — eliminating `safepoint_flag`, `dct8_safepoint`, `dct8_foreign_call`, and `scope::unmanaged()` completely.
- Cross-thread `dct8_manual_free`, `dct8_mark_block_finalizable`, `dct8_write_barrier_slot_slow`, and conservative stack scans of foreign pointers are protected against concurrent `kLargeSpan` `munmap` via a lightweight sequentially-consistent reader-epoch drain in `pool_free_large_span`.

### Heap and cache-topology bounds

- When `heap_options::collect_bytes == 0` and `eden_bytes == 0`, DCT8 probes runtime CPU L2 cache size and scales automatic budgets by `active_heap_count` (rounding all budgets to multiples of the 32 KiB block size).
- Explicit `collect_bytes` and `eden_bytes` override automatic sizing while preserving block-size alignment and an 8-block (256 KiB) minimum automatic GC granularity across multi-bin cohorts.

## Language adapters

### C++20 (`cpp/`)

The C++20 implementation in `cpp/` builds compiled static libraries (`dct8::dct8` and opt-in `dct8::interpose`) with thin public headers `<dct8/lexical_arena.hpp>`, `<dct8/jit_abi.h>`, `<dct8/gc.hpp>`, and `<dct8/dct8.hpp>`.

### Rust (`rust/dct8/`, planned)

The planned Rust port will implement the same virtual-cage `LexicalArena` contract (4 GiB demand-paged cage, 64 MiB slices, 1-ALU `in_cage`, O(1) LIFO rewind) and an explicit-root generational Stride-Immix `Space` using Rust's `Trace` / `NoScan` traits rather than global allocator interposition or conservative C++ stack scanning. Idiomatic ownership and drop semantics will be documented in `rust/dct8/` when implementation begins.
