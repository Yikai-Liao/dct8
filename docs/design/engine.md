# Engine reference

This page owns the C++20 engine architecture, memory layout, and internal invariants in `cpp/include/dct8/`. Public guarantees live in [shared semantics](../../conformance/semantics.md); mechanical boundary checks live in [`policy.toml`](../../policy.toml).

## Vocabulary

| Term | Meaning |
|---|---|
| Virtual cage | The 4 GiB demand-paged reservation owned by `dct8::lexical_arena`, carved into 64 MiB per-thread slices. |
| Global VA pool | The 32 GiB virtual address reservation (`kGlobalPoolBytes`) shared across `dct8::space` arenas, backed by a flat sidecar `BlockMeta` table indexed by `(addr - small_base) >> 15`. |
| Stride-Immix block | A 32 KiB (`kBlockShift = 15`, two 16 KiB pages) fixed-stride allocation block holding uniform slots of `8 * w` bytes (`w = 1..32`, covering 8 B to 256 B). |
| Sidecar `BlockMeta` | Cache-line-aligned (`alignas(64)`) metadata storing `alloc_bits`, `mark_bits`, `slot_ptr_mask`, reciprocal division multiplier `recip24`, generation age, and write-watch state outside object payloads. |
| Eden | Thread-local young allocation budget auto-sized per logical CPU from runtime L1/L2/L3 cache topology (`cache_topology`). |
| Write-watch barrier | Hardware `mprotect(..., PROT_READ)` sealing of mature blocks paired with a `SA_SIGINFO` signal handler that unprotects and records mutated blocks without software write barriers. |
| Wavefront | Google Highway (`hwy::HWY_NAMESPACE`) vectorized marking loop scanning candidate pointer words across ARM64 NEON/SVE2 and x86_64 AVX2/AVX-512. |

## Knowledge boundaries

| Owner | Complete responsibility | Consumers need to know |
|---|---|---|
| `cpp/include/dct8/lexical_arena.hpp` | 4 GiB demand-paged virtual cage, 64 MiB TLS slices, 1-ALU `in_cage`, 32-byte aligned bump `alloc`, overflow fallback, and single-store LIFO `enter`/`leave` | Zero Highway, signal, or tracing-GC dependencies; enforced by `lexical-arena-zero-deps` in `policy.toml` |
| `cpp/include/dct8/dct8.hpp` | `cache_topology` prober, `GlobalVaPool` + MMU write-watch signal handler, `consteval` aggregate pointer projection, `BlockMeta` Stride-Immix allocator, Highway SIMD wavefront marking/sweeping, spin-then-park parallel safepoints, `space`/`var`/`guard`/`unmanaged_guard`/`make`/`allocator`, and optional global `operator new`/`delete` interposition | Public types in `namespace dct8` and public guarantees in [shared semantics](../../conformance/semantics.md) |
| `cpp/include/pulse/*.hpp` | 3-line compatibility forwarding headers to `<dct8/*.hpp>` | Zero logic; slated for retirement at 1.0 |

## Subsystem architecture

### 1. Zero-scan lexical arena (`lexical_arena.hpp`)

- Reserves a single 4 GiB virtual range via `mmap(MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE)` in a process-wide singleton `Cage`.
- Each thread lazily claims one 64 MiB slice via `next_slice.fetch_add(1, relaxed)`. If 64 slices are exhausted, a thread falls back to an independent 64 MiB `mmap` freed on thread exit.
- `enter()` packs `(overflow.size() << 40) | (off << 1) | 1` into a `uint64_t` mark. `alloc(bytes)` rounds up to a 32-byte multiple, bumps `s.off` in place on the fast path, and falls back to `posix_memalign(32, aligned)` pushed onto `s.overflow` when the slice is full. `leave(mark)` restores `s.off` in one store and frees overflow entries above `target_ovf`.
- `in_cage(ptr)` executes a single unsigned subtraction and comparison against `kCageBytes` without touching thread-local state.

### 2. Loop-hoisted TLS and TBAA-isolated bump bins (`dct8.hpp`)

- On Apple Silicon (`__APPLE__ && __aarch64__`), `TlsFastState*` is cached in a dedicated `pthread_key_t` slot accessed via `[[gnu::const]]` `TPIDRRO_EL0` reads; on Linux ARM64 and x86_64, zero-guard `constinit` `thread_local` storage is used.
- Each `BumpBin` stores `cur` and `end` as `enum class BumpCursor : uintptr_t`, preventing strict-aliasing reloads across adjacent user struct writes so consecutive `new` or `make<T>` calls hoist into a 4-instruction bump sequence.
- Three independent bin arrays separate untyped (`operator new`), typed pointer-bearing (`make<T>` scan), and typed pointer-free (`make<T>` `NOSCAN`) allocations per 8-byte word stride (`w = 1..32`). Large allocations (`> 256 B` or alignment `> 16 B`) go to the dedicated 1/4 large-object region with an aligned `LargeHeader`.

### 3. Compile-time pointer projection (`consteval`)

- C++20 aggregate initialization probing (`[dcl.init.aggr]/16`, `universal_probe`) determines `type_has_any_ptr<T>()` and computes the exact word-level pointer bitmask `kTypePtrMask<T>` at compile time without requiring base classes, traits, or user macros.
- Scalar arrays (such as `float v[32]`) and trivially destructible pointer-free structs route statically via `if constexpr (is_noscan)` to `noscan_bins`, skipping mark-phase interior scanning completely.
- Non-aggregate classes with private fields are classified conservatively as pointer-bearing so reachable pointers are never missed.

### 4. Sidecar `BlockMeta`, reciprocal slot lookup, and Highway wavefront

- Small objects carry zero per-object header bytes. Given any candidate pointer `addr` inside `[small_base_, small_base_ + small_size_)`, its `BlockMeta*` is at `meta_table_[(addr - small_base_) >> 15]`, and its slot index within the 32 KiB block is computed in two cycles via a `consteval`-verified 24-bit fixed-point reciprocal table `kRecip24`: `(word_off * m->recip24) >> 24`.
- Marking runs a single portable Google Highway (`hwy::HWY_NAMESPACE`) kernel across NEON, SVE2, AVX2, and AVX-512, paired with an intra-block L1 DFS stack (`BatchMarkAcc`) that collapses atomic RMWs on dense block traversal.
- Sweeping (`simd_sweep_stride_meta`) computes free slot runs directly on the 64-word sidecar bitmaps (`alloc_bits` / `mark_bits`) and recycles partially live blocks Immix-style without relocating live objects.

### 5. Hardware write-watch generational Eden and cache topology

- `probe_cache_topology()` queries `sysctl` (macOS), Linux `sysfs`, or x86 `CPUID` to discover physical/logical core counts, heterogeneous P/E L2 cluster sizes, and L3 slices, populating per-CPU Eden targets (`cpu_eden_bytes[cpu]`).
- When a thread's Eden fills, a minor collection runs without scanning clean mature blocks. Blocks surviving past the promotion age are sealed `PROT_READ` (`kWpMatureClean`).
- On the first raw C++ `T*` store into a sealed mature block, `GlobalVaPool::wp_signal_handler` verifies the address lies inside an armed arena, calls `mprotect(..., PROT_READ | PROT_WRITE)`, marks the block dirty, and returns so the faulting store retries cleanly. Non-DCT8 faults chain immediately to the previous handler or `SIG_DFL`.

### 6. Parallel spin-then-park safepoints and real-time escape

- Multi-threaded `space` collections request a safepoint via `gc_requested_` and coordinate active `ThreadSlot`s with a short user-space spin before parking (`ulock` / condition variable).
- Each participating thread captures registers with `_setjmp` and records its stack low-water mark before assisting parallel mark and sweep workers.
- Threads without an active `guard`, or inside `unmanaged_guard`, are absent from the active safepoint participant set and therefore experience zero pause interference.
