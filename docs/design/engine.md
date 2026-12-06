# Engine reference

This page owns the C++20 engine architecture, memory layout, and internal invariants in `cpp/include/dct8/`. Public guarantees live in [shared semantics](../../conformance/semantics.md); mechanical boundary checks live in [`policy.toml`](../../policy.toml).

## Vocabulary

| Term | Meaning |
|---|---|
| Virtual cage | The 4 GiB demand-paged reservation owned by `dct8::lexical_arena`, carved into 64 MiB per-thread slices. |
| Global chunk pool | Unbounded 4 MiB self-describing aligned chunks (`DCT8_CHUNK_SHIFT = 22`) indexed by an 8 MiB `MAP_NORESERVE` `chunk_bitmap` and a lock-free CAS-installed 2-level `ChunkRadix` (`19b L1` + lazy `16b L2`). |
| Stride-Immix block | A 32 KiB (`kBlockShift = 15`, two 16 KiB pages) fixed-stride allocation block holding uniform slots (`16..256 B` Tier 1, `320 B..8 KiB` geometric Tier 2), or coalesced Tier-3 / `> 4 MiB` `kLargeSpan` (`recip24 == 0`). |
| Inline `BlockMeta` | Cache-line-aligned (`alignas(64)`, exact 1,024 B) metadata at chunk `+32 KiB..+160 KiB` storing non-atomic `alloc_bits`/`mark_bits`/`pending_slots`, `slot_ptr_mask`, `recip24` (`0` => single-object span with 64-bit `span_bytes`), intrusive `next_block`/`next_gen`/`next_recycle` links, and `needs_lazy_sweep`. |
| Card-table barrier | Signal-free, `mprotect`-free inline 8 KiB per-chunk card table (`512 B/card`, 64 B / 1 cache line per 32 KiB block) updated via non-atomic `dct8_write_barrier_unchecked`, `dct8::edge<T>`, or `scope::write`. |
| Wavefront | Pure non-atomic Google Highway (`hwy::HWY_NAMESPACE`, `HWY_DYNAMIC_DISPATCH`) vectorized marking loop scanning candidate pointer words across ARM64 NEON/SVE2 and x86_64 AVX2/AVX-512. |

## Knowledge boundaries

| Owner | Complete responsibility | Consumers need to know |
|---|---|---|
| `cpp/include/dct8/lexical_arena.hpp` | 4 GiB demand-paged virtual cage, 64 MiB TLS slices, 1-ALU `in_cage`, 32-byte aligned bump `alloc`, overflow fallback, and single-store LIFO `enter`/`leave` | Zero Highway, signal, or tracing-GC dependencies; enforced by `lexical-arena-zero-deps` in `policy.toml` |
| `cpp/include/dct8/{jit_abi.h,gc.hpp,dct8.hpp}` + `cpp/src/*.cpp` | Unbounded 4 MiB self-describing chunk pool, 2-level `ChunkRadix`, Formal Bug #4 SC reader-epoch drain, L2 cache sizing, `consteval` aggregate pointer projection, unified `BlockMeta` Stride-Immix/span allocator, pure non-atomic Highway SIMD wavefront + lazy sweep, inline per-chunk card-table barriers, single-owner `heap`/`scope`/`gc`/`edge`/`root`/`parcel`/`vec`/`allocator`, and opt-in `dct8::interpose` | Public types in `namespace dct8` / `<dct8/jit_abi.h>` and public guarantees in [shared semantics](../../conformance/semantics.md) |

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

### 4. Unified `BlockMeta`, reciprocal slot lookup, non-atomic Highway wavefront, and lazy sweep

- Objects carry zero per-object header bytes. Given a candidate pointer `addr`, `ChunkRadix` resolves its 4 MiB chunk in 2 lock-free loads; on normal chunks, `BlockMeta*` sits inline at `chunk_base + 32 KiB + bi * 1024`, and slot index is computed in two cycles via a `consteval`-verified 24-bit fixed-point reciprocal table `kRecip24`: `(word_off * m->recip24) >> 24`. Tier-3 spans and `> 4 MiB` `kLargeSpan`s share `BlockMeta` with `recip24 = 0` (`metas[5]` for `kLargeSpan`) and a single unsigned range check `(addr - m->block_addr) < m->span_bytes`.
- Marking runs a pure non-atomic Google Highway (`hwy::HWY_NAMESPACE`) kernel across NEON, SVE2, AVX2, and AVX-512 with an intra-block L1 DFS stack (`BatchMarkAcc`), touching `m->touched_epoch = heap->epoch_`.
- Lazy sweep frees 100% dead blocks (`touched_epoch != epoch_`) in O(1), runs dead-slot destructors synchronously on finalizable blocks before `collect()` returns, and sets `m->needs_lazy_sweep = 1` on surviving non-finalizable blocks so `alloc_bits` / `mark_bits` are swapped lazily on bin refill (skipping 1-slot holes).

### 5. Signal-free card-table generational GC and L2 cache sizing

- `probe_cache_sizing()` queries platform L2 cache size (`sysctl` on macOS, `sysconf` on Linux) and scales automatic collection thresholds dynamically against `active_heap_count` (`256 KiB` floor).
- Under `collection_mode::generational` (`DCT8_BARRIER_CARD_TABLE`), minor collections test each mature block's 64-byte card line via Highway SIMD and skip clean mature blocks completely, checking every card spanned by objects `> 512 B`.
- Mutating a pointer field marks its card with a plain non-atomic byte store via `dct8::edge<T>`, `scope::write(...)`, or `dct8_write_barrier_unchecked(owner)` (routing continuation chunks of `> 4 MiB` `kLargeSpan`s onto `head_chunk->cards[320]` via `ChunkRadix`) — zero `mprotect` syscalls and zero `SIGSEGV`/`SIGBUS` handlers.

### 6. Single-owner (`Send + !Sync`) isolation, `parcel<T>`, and Formal Bug #4 epoch drain

- Each `dct8_heap` enforces single-owner attachment via an atomic `owner_tls_` CAS (same-thread nested attach increments `attach_depth_` in O(1); concurrent second-thread attach traps via `std::abort()`), eliminating all cross-thread STW coordination, safepoint flags, and heap mutexes.
- Cross-thread graphs transfer without copying via `dct8::pack(fn) -> dct8::parcel<T>` (relabeling detached intrusive blocks to `PARCEL_OWNER_ID`) and `scope::adopt(parcel<T>&&)` (O(1) block-list splice) or `dct8_parcel_drop` (deterministic RAII finalization + pool return).
- `pool_free_large_span` clears `chunk_bitmap` and `ChunkRadix`, issues a `seq_cst` fence, and drains 16 cache-line-padded `LargeSpanReaderGuard` shards before `munmap`, making cross-thread `dct8_manual_free` / `dct8_mark_block_finalizable` / `dct8_write_barrier_slot_slow` / conservative scans immune to unmap races.
