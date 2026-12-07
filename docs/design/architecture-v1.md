# DCT8 1.0 Layered Architecture and Interface Specification

This document owns the finalized DCT8 1.0 layered architecture, build target boundaries, unbounded 4 MiB self-describing chunk pool, public C11/C++20 interface contracts, internal reclamation invariants, and retained-copy drift table. The current 0.x header-only implementation is documented in [the engine reference](engine.md), public semantic contracts live in [shared semantics](../../conformance/semantics.md), and phase sequencing lives in [the roadmap](../../ROADMAP.md).

## 1. Foundational Engineering Principles

1. **Mandatory, unconditional Google Highway with multi-target dynamic dispatch:** DCT8 depends unconditionally on Google Highway inside its compiled SIMD marking and sweeping unit (`cpp/src/mark_sweep_simd.cpp`), using runtime multi-target dispatch (`HWY_EXPORT` / `HWY_DYNAMIC_DISPATCH`) so portable x86_64 binaries (`DCT8_ENABLE_NATIVE_OPT=OFF`, manylinux wheels) automatically execute **AVX2 (256-bit) / AVX-512 (512-bit)** instead of degrading to SSE2/SSE4. No `no-Highway` build toggle or scalar fallback path is supported. Public headers stay thin and free of `<hwy/...>`, OS/signal headers, `<setjmp.h>`, and `<Python.h>`.
2. **Avoid header-only whenever possible — compile implementations in separate `.cpp` translation units:** Keep `<dct8/{lexical_arena.hpp,jit_abi.h,gc.hpp}>` thin to maximize parallel and incremental compilation speed across downstream consumers. Only class templates (`gc<T>`, `vec<T>`, `allocator<T>`), `constexpr` metadata tables, and tiny inline fast-path helpers live in headers; all non-template implementation lives in separately compiled `cpp/src/*.cpp` translation units packaged into `libdct8.a` and `libdct8_interpose.a`.
3. **Zero global memory cap and zero upfront multi-GiB VA reservation:** Neither Layer 0 nor Layer 1/2 imposes a fixed process-wide VA ceiling. Managed heaps grow dynamically via unbounded 4 MiB self-describing aligned chunks tracked by an 8 MiB `MAP_NORESERVE` `chunk_bitmap` (covering the full 48-bit / 256 TiB address space with LA57 fallback), staying safe under `ulimit -v`, Docker, ASan/TSan, and CUDA while scaling to full OS physical RAM.
4. **Zero backward-compatibility burden for 1.0:** DCT8 1.0 directly deletes the legacy `namespace pulse`, `<pulse/*.hpp>` forwarding headers, CMake aliases `pulsegc::pulsegc` / `pulse_gc`, and 0.x `dct8::{space, guard, unmanaged_guard, var, make}` APIs without shipping a deprecated compatibility shim.
5. **Deep-module design, Single Authority, and first-class x86_64 + ARM64 parity:** Each public layer hides substantial internal complexity behind a minimal, orthogonal, hard-to-misuse concept set. Every layout, ownership, and reclamation rule has one authoritative source with mechanical drift detection for any retained copy. DCT8 has strictly zero `<Python.h>` dependency, treats x86_64 and ARM64 as equal first-class architectures (never optimizing only for Apple Silicon), avoids machine-local paths, and enforces header hygiene and Core Engine SLOC budgets through [`policy.toml`](../../policy.toml).

## 2. Strategic Positioning and Layer Map

DCT8 is a non-moving, unbounded self-describing chunk memory substrate and local generational tracing collector built as a compiled static library (`libdct8.a`). Through thin public headers it serves both C++20 developers (a zero-atomic `shared_ptr` alternative with O(0) bulk destruction and opt-in temporal memory safety) and dynamic language JIT/VM runtimes (V16 and the planned Rust port).

```mermaid
flowchart LR
    subgraph DCT8["DCT8 1.0 (Compiled libdct8.a + Opt-in interpose)"]
        L0["Layer 0: lexical_arena.hpp (64B RAII Scratch)"]
        L1["Layer 1: jit_abi.h (C11/C++20 VM Substrate)"]
        L2["Layer 2: gc.hpp (6-Type C++20 GC API)"]
        L3["Layer 3: dct8::interpose (Link-Only Scoped new/delete)"]
        L1 --> L2
        L2 --> L3
    end
    VM["Dynamic Language VMs (V16, Rust)"] --> L0
    VM --> L1
    CPP["C++20 Applications"] --> L2
    CPP -. "opt-in link" .-> L3
```

## 3. Build Targets, Header Hygiene, and Unbounded Self-Describing Chunks

The 4,331-line 0.x header-only `dct8.hpp` is replaced by two compiled CMake static library targets with strict visibility boundaries.

| CMake target | Artifact | Compiled translation units | Dependencies and responsibility |
|---|---|---|---|
| `dct8::dct8` | `libdct8.a` | `cpp/src/{os_vm,lexical_arena,va_pool,heap,mark_sweep_simd}.cpp` | `PRIVATE` mandatory Google Highway (only `mark_sweep_simd.cpp` includes `<hwy/...>`), `PUBLIC Threads::Threads`, `PRIVATE DCT8_ENABLE_NATIVE_OPT`; C11 ABI exports merged directly into `heap.cpp`; never overrides `::operator new` or `::operator delete` |
| `dct8::interpose` | `libdct8_interpose.a` | `cpp/src/interpose.cpp` | `PUBLIC dct8::dct8`; single-TU explicit link target overriding global `::operator new`/`::operator delete` inside `dct8::scope` with `0.0 ns` bypass for unmanaged and real-time threads; zero separate public header in Phase 1 |

### 3.1 Memory Architecture (Unbounded 4 MiB Chunks + 8 MiB `chunk_bitmap`)

- **Unbounded 4 MiB self-describing aligned chunks (`DCT8_CHUNK_SHIFT = 22`, `DCT8_CHUNK_SIZE = 4 MiB`, `128 × 32 KiB` blocks):** Allocated on demand from OS `mmap` via the internal `cpp/src/os_vm.cpp` boundary (amortized in 64 MiB aligned super-reservations as demand grows; idle threads consume 0 KB VA/RSS and heaps scale seamlessly to full OS physical RAM / 256 TiB+ with zero global cap). Each 4 MiB chunk is simultaneously an exact `2×` multiple of Linux x86_64 **2 MiB Transparent Huge Pages (THP)** (dramatically cutting dTLB misses on multi-GB heaps) and aligned with Apple Silicon 16 KiB pages (`160 KiB` metadata = `10 × 16 KiB` pages). Inside each 4 MiB chunk, blocks `0..4` (`160 KiB`, `3.9%` metadata overhead, leaving `123` usable 32 KiB data blocks = `96.1%`) store all chunk metadata inline:
  - `+0 .. +8191` (`8 KiB`): per-chunk card table (`512 B/card` = `64 B` / 1 cache line per 32 KiB block, enabling single-SIMD dirty-block detection with zero external global card table).
  - `+8192 .. +163839`: `ChunkHeader` (`+8192..+32767`) + `BlockMeta[128]` (`+32768..+163839`, 1,024 B each, storing 32-bit `owner_heap_id`, eliminating both external global `meta_table` reservations and the 256-heap ceiling). Conservative stack scanning and interior-pointer resolution unconditionally reject chunk offsets `< 160 KiB` (`block_idx < 5`) so chunk metadata pointers can never be mistaken for user objects.
  - Empty 4 MiB chunks exceeding a small `16 MiB` warm cache immediately discard data blocks `[5..127]` via `madvise(MADV_DONTNEED)` (Linux) / `MADV_FREE_REUSABLE` (macOS) to return 96.1% physical RSS without `munmap` ABA races on concurrent header reads.
- **Unified `BlockMeta` (`recip24 = 0`, 64-bit `span_bytes`) + Lock-Free CAS 2-Level `ChunkRadix`:** Tier-3 intra-chunk spans (`> 8 KiB..3,936 KiB`) and unbounded multi-MiB `kLargeSpan`s (`> 3,936 KiB`) share one unified `BlockMeta` representation (`metas[5]` for `kLargeSpan`, `capacity = 1`, `recip24 = 0`, 64-bit `span_bytes`) with unsigned bounds validation `(addr - m->block_addr) < m->span_bytes` rejecting Chunk 0 `[0..160 KiB)` & tail padding while accepting continuation chunks `[+4 MiB..+4 MiB + 160 KiB)`. A lock-free CAS-installed 2-level `ChunkRadix` (`19b L1` = 4 MiB `MAP_NORESERVE` + lazy `16b L2` = 512 KiB per 256 GiB band, guarded by `idx < (1ULL << 35)`) replaces `continuation_bitmap`, `La57Table`, and `MultiSpanTable`. `pool_free_large_span` drains active cross-thread readers via a sequentially-consistent reader-epoch counter before `munmap`.
- **8 MiB `MAP_NORESERVE` `chunk_bitmap` (O(1) fast membership across 48-bit / 256 TiB VA + `ChunkRadix` LA57 fallback):** One bit per 4 MiB chunk across `2^48` bytes equals `2^26` bits = **`8 MiB`** `MAP_NORESERVE` (~2 KiB L1D resident for a 64 GiB heap), guarded by `idx < DCT8_CHUNK_BITMAP_BITS` with `dct8_in_managed_pool_slow` dispatching to `ChunkRadix` for LA57 (`>= 2^48`) addresses.
- **L2-aware multi-heap Eden scaling:** Automatic `eden_bytes` (`cfg.eden_bytes == 0`) tracks global `active_heap_count` and partitions cluster L2 (`cluster_L2 / max(1, active_heap_count)`, with a `256 KiB` floor) so multi-heap per-thread hosts (e.g. V16) share L2 cleanly without inflating Eden across concurrent heaps while single-heap workloads retain full L2 budgets.
- **Layer 0 `lexical_arena`:** Uses a demand-paged scratch reservation with recycled **4 MiB** per-thread slices (supporting 1,024 concurrent threads in the 4 GiB cage without hitting a 64-thread Xeon cliff), gracefully scaling down the initial reservation if `RLIMIT_AS` refuses 4 GiB and falling back to unbounded overflow chunks so Layer 0 likewise imposes no hard process memory cap.
- **Thin headers and mechanical boundaries:** `<dct8/dct8.hpp>` shrinks to a ~10-line umbrella header including only `<dct8/lexical_arena.hpp>` and `<dct8/gc.hpp>` (never `interpose`). In Phase 1, `policy.toml` will enforce that `cpp/include/dct8/**/*.{h,hpp}` never includes `^hwy/`, `^sys/mman\.h$`, `^csignal$`, `^signal\.h$`, `^pthread\.h$`, `^setjmp\.h$`, `^sys/sysctl\.h$`, or `^Python\.h$`.

### 3.2 Ten Pre-existing 0.x Defects Eliminated in 1.0

1. **Thread-exit slice leak:** Fixed by returning `lexical_arena` 4 MiB thread slices (1,024 concurrent threads in 4 GiB) to a reusable free pool with `madvise` page discard on thread exit.
2. **Fixed multi-GiB VA pool reservation without `MAP_NORESERVE`:** Replaced by on-demand unbounded 4 MiB self-describing chunks (amortized in 64 MiB aligned OS super-reservations) plus the `8 MiB` `MAP_NORESERVE` `chunk_bitmap`.
3. **`SIG_DFL` handler calling `_Exit` and MMU `mprotect` faults:** Eliminated completely by deleting `WRITE_WATCH` / `mprotect` / `SIGSEGV` handlers; all modes (`DCT8_BARRIER_NONE` and `DCT8_BARRIER_CARD_TABLE`) are 100% signal-free.
4. **Multi-TU link conflicts from header-only global `operator new`:** Eliminated by separating global interposition into the single compiled TU `libdct8_interpose.a`.
5. **Alignment UB for `alignof(T) > 8`:** Fixed with explicit power-of-2 alignment-preserving bin selection and allocation paths.
6. **Cross-thread STW pause interference and dangling `unmanaged_guard` frames:** Eliminated completely by the v2 single-owner (`Send + !Sync`) heap contract + zero-copy `dct8::parcel<T>` / `scope::adopt` cross-thread graph transfer (removing `safepoint_flag`, `dct8_safepoint`, `dct8_foreign_call`, and `scope::unmanaged()` permanently).
7. **256-heap ceiling (`arena_slot_id & 255`):** Eliminated via 32-bit `owner_heap_id` inside each chunk's inline `BlockMeta[128]`.
8. **Shared `scan_bins` pollution:** Eliminated by per-type deterministic registration with explicit mutually exclusive `reclaim_mode` and `scan_kind`.
9. **Unreclaimed large-object region and `257 B–32 KiB` fragmentation hole (98.4% internal waste):** Replaced by three managed allocation tiers — Tier 1 (`<= 256 B` fixed-stride Stride-Immix), Tier 2 (`320 B..8 KiB` geometric Immix), and Tier 3 (`> 8 KiB` 32 KiB spans up to 4 MiB, plus unbounded `kLargeSpan` 4 MiB-aligned OS spans above 4 MiB) — with reclamation across all tiers.
10. **Strict-aliasing UB and `INTERFACE -mcpu=native` flag leakage:** Eliminated by `PRIVATE DCT8_ENABLE_NATIVE_OPT` (defaulting to `${PROJECT_IS_TOP_LEVEL}`, `OFF` when embedded, and applied strictly to scalar `.cpp` TUs — never `mark_sweep_simd.cpp` so Highway `HWY_EXPORT` / `HWY_DYNAMIC_DISPATCH` preserves full multi-ISA runtime dispatch) and strict-aliasing-clean atomic accesses inside compiled library boundaries.

## 4. Layer 0: `<dct8/lexical_arena.hpp>`

Layer 0 exposes 64-byte-aligned, pure RAII scratch memory backed by demand-paged thread slices and unbounded overflow chunks, keeping unpaired `enter()`/`leave(mark)` primitives hidden in `dct8::detail` and the C ABI for JIT code generation.

```cpp
// Hides: demand-paged scratch VA reservation (gracefully scaled under RLIMIT_AS), recycled
//   4 MiB thread slices (1,024 concurrent threads), and unbounded overflow chunks.
// Caller contract: never dereference memory allocated from a `lexical_scope` after it exits.
// Failure semantics: `alloc`/`alloc_array` return nullptr/empty span on OOM or overflow (noexcept).
namespace dct8 {

class lexical_arena {
public:
    static bool in_cage(const void* ptr) noexcept;
    static uintptr_t cage_base() noexcept;
};

class lexical_scope {
public:
    lexical_scope() noexcept;
    ~lexical_scope() noexcept;
    lexical_scope(const lexical_scope&) = delete;
    lexical_scope& operator=(const lexical_scope&) = delete;

    [[nodiscard]] void* alloc(size_t bytes, size_t align = 64) noexcept;
    template <typename T>
    requires std::is_trivially_destructible_v<T>
    [[nodiscard]] std::span<T> alloc_array(size_t count) noexcept; // 64B-aligned for Highway SIMD
};

} // namespace dct8
```

## 5. Layer 1: `<dct8/jit_abi.h>`

Layer 1 is a language-neutral, byte-locked C11/C++20 `extern "C"` contract with zero `<Python.h>` dependency, directly consumable by V16, other dynamic-language VMs, and future Rust bindings.

```c
/* <dct8/jit_abi.h> — Interface Contract:
 * Hides: unbounded 4 MiB self-describing chunks, 8 MiB chunk_bitmap (+ LA57 fallback),
 *   Stride-Immix/medium/large/kLargeSpan tiers, Highway SIMD mark/sweep, inline per-chunk
 *   software card-table barriers (100% signal-free & mprotect-free), lock-free MANUAL
 *   block recycling, and Dekker safepoints.
 * Caller contract: register types deterministically before alloc; emit card marks for CARD_TABLE
 *   traced writes; wrap blocking foreign calls in `dct8_foreign_call` (shared multi-thread heaps);
 *   free MANUAL objects via `dct8_manual_free`.
 * Failure semantics: alloc returns NULL on OOM; invalid type configs return `DCT8_INVALID_TYPE` (0);
 *   `dct8_manual_free`/`dct8_mark_block_finalizable` safely no-op outside DCT8-managed chunks. */
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DCT8_ABI_VERSION        2u
#define DCT8_CHUNK_SHIFT        22u            /* 4 MiB self-describing aligned chunks */
#define DCT8_CHUNK_SIZE         (1ULL << DCT8_CHUNK_SHIFT)
#define DCT8_CHUNK_BITMAP_BITS  (1ULL << 26)   /* 48-bit / 256 TiB VA coverage = 8 MiB bitmap */
#define DCT8_CARD_SHIFT         9u             /* 512 B/card => 64 B (1 cache line) per 32 KiB block */
#define DCT8_HOT_BIN_COUNT    16u     /* bins[15]@+304 <= ARM64 LDP +504 imm */
#define DCT8_NO_HOT_BIN       0xFFFFu
#define DCT8_INVALID_TYPE     0u

/* Allocation lane hint (orthogonal to exclusive reclaim_mode) */
#define DCT8_TYPE_HOT_BIN     (1u << 0)

typedef struct dct8_heap dct8_heap_t;
typedef uint16_t dct8_type_id;

typedef enum dct8_reclaim_mode {
    DCT8_RECLAIM_TRACED          = 0, /* GC marks & sweeps; uses scan_kind + optional finalize_fn */
    DCT8_RECLAIM_TRACED_LAZY_FIN = 1, /* GC marks & sweeps; finalize_fn runs ONLY if block marked finalizable */
    DCT8_RECLAIM_MANUAL          = 2, /* Externally freed via dct8_manual_free; zero GC scan/sweep/finalize */
} dct8_reclaim_mode;

typedef enum dct8_barrier_mode {
    DCT8_BARRIER_CARD_TABLE = 0, /* Generational software card table (zero signal handlers / mprotect) */
    DCT8_BARRIER_NONE       = 1, /* Non-generational full mark-sweep (C++ heap default, zero barriers) */
} dct8_barrier_mode;

typedef enum dct8_scan_kind {
    DCT8_SCAN_POINTER_FREE     = 0,
    DCT8_SCAN_BITMAP64         = 1,
    DCT8_SCAN_CONTIGUOUS_RANGE = 2,
    DCT8_SCAN_TAGGED_SLOTS     = 3, /* Language-neutral 1/2/4-bit tag word + slots[] */
    DCT8_SCAN_CONSERVATIVE     = 4,
    DCT8_SCAN_CALLBACK         = 5,
} dct8_scan_kind;

typedef void (*dct8_mark_fn)(void* mark_ctx, const void* child_ptr);
typedef void (*dct8_trace_fn)(const void* slot_base, dct8_mark_fn mark, void* mark_ctx);
typedef void (*dct8_finalize_fn)(void* slot_base);
typedef void (*dct8_root_walker_fn)(void* walker_ctx, dct8_mark_fn mark, void* mark_ctx);

typedef struct dct8_bump_bin {
    uintptr_t cursor; /* +0 */
    uintptr_t limit;  /* +8 (0 when unrefilled; unsigned next > limit traps to slow path) */
} dct8_bump_bin;      /* sizeof == 16 */

/* Public prefix at +0 of private `ThreadSlot` (single-owner v2 ABI; sizeof == 320 B exact).
 * bins[0] at +64 isolates hot bump cursors from cold header fields; bins[0..3] (+64..+120) fit
 * within x86_64 disp8 (+127) off R_TLS=rbx, and bins[15] (+304) fits within ARM64 LDP +504. */
typedef struct dct8_thread_hot {
    const uint64_t* chunk_bitmap;          /* +0:  immutable 8 MiB MAP_NORESERVE bitmap (48-bit VA) */
    void*           host_tls_ctx;          /* +8:  opaque VM per-thread context */
    dct8_heap_t*    active_heap;           /* +16: currently attached single-owner heap (or NULL) */
    const uint32_t* has_multi_chunk_spans; /* +24: pointer to global live kLargeSpan count */
    uint64_t        reserved_[4];          /* +32..+63: cache-line isolation padding */
    dct8_bump_bin   bins[DCT8_HOT_BIN_COUNT]; /* +64..+319 */
} dct8_thread_hot;

typedef struct dct8_parcel {
    void* root;   /* +0: root object pointer (NULL when empty/consumed) */
    void* blocks; /* +8: opaque intrusive BlockMeta* list */
} dct8_parcel;    /* sizeof == 16 */

typedef struct dct8_type_meta {
    uint32_t       byte_size;     /* Fixed size (0 => variable-size via dct8_alloc_bytes) */
    uint16_t       align;         /* Power-of-2 alignment (0 => 8) */
    uint8_t        reclaim_mode;  /* dct8_reclaim_mode (exclusive; validated at register_type) */
    uint8_t        scan_kind;     /* dct8_scan_kind */
    uint8_t        flags;         /* DCT8_TYPE_HOT_BIN */
    uint8_t        reserved_[3];
    union {
        uint64_t bitmap64;        /* BITMAP64 (relative to slot_base) */
        struct {
            uint16_t start_offset;/* Byte offset from slot_base to first pointer word */
            uint16_t count_offset;/* Byte offset to pointer-word count; 0xFFFF => (slot_bytes-start)/8 */
            uint8_t  count_bytes; /* Width of pointer-word count field: 4 (u32) or 8 (u64) */
            uint8_t  pad_[3];
        } range;                  /* CONTIGUOUS_RANGE (strictly sizeof(void*) word count) */
        struct {
            uint16_t tag_offset;  /* Byte offset from slot_base to tag word */
            uint16_t slots_offset;/* Byte offset from slot_base to raw_slots[0] */
            uint8_t  bits_per_slot; /* 1, 2, or 4 */
            uint8_t  ptr_tag;     /* Tag value identifying traced pointer slot */
            uint8_t  max_slots;   /* <= 32 for 2-bit tags */
            uint8_t  pad_;
        } tagged;                 /* TAGGED_SLOTS */
    } scan;
    dct8_trace_fn    trace_fn;    /* Required iff DCT8_SCAN_CALLBACK */
    dct8_finalize_fn finalize_fn; /* Forbidden on MANUAL; required on TRACED_LAZY_FIN */
} dct8_type_meta;

typedef struct dct8_type_handle {
    dct8_type_id type_id;         /* Deterministic 1, 2, ... order; 0 (DCT8_INVALID_TYPE) on error */
    uint16_t     hot_bin;         /* Deterministic 0..15 for HOT_BIN, or DCT8_NO_HOT_BIN */
    uint32_t     stride_bytes;
} dct8_type_handle;

typedef struct dct8_heap_config {
    size_t   max_bytes;
    size_t   collect_bytes;
    size_t   eden_bytes;
    uint8_t  barrier_mode;        /* dct8_barrier_mode (0 = CARD_TABLE) */
    uint8_t  reserved_[7];
} dct8_heap_config;

typedef struct dct8_heap_stats {
    uint64_t collections, minor_collections, major_collections;
    uint64_t traced_live_bytes, manual_live_bytes;
    uint64_t last_pause_ns, max_pause_ns;
} dct8_heap_stats;

/* Heap Lifecycle & Deterministic Type Registration */
dct8_heap_t*     dct8_heap_create(const dct8_heap_config* cfg);
void             dct8_heap_destroy(dct8_heap_t* heap);
void             dct8_heap_collect(dct8_heap_t* heap);
void             dct8_heap_stats_read(const dct8_heap_t* heap, dct8_heap_stats* out); /* NULL => orphaned MANUAL stats */
dct8_type_handle dct8_register_type(dct8_heap_t* heap, const dct8_type_meta* meta);

/* Single-Owner Thread Attach/Detach & Zero-Copy Cross-Thread Parcels */
dct8_thread_hot* dct8_tls_hot(void);
uint64_t         dct8_thread_attach(dct8_heap_t* heap, uintptr_t stack_hi_hint);
void             dct8_thread_detach(uint64_t attach_token);
dct8_heap_t*     dct8_parcel_begin(void);
dct8_parcel      dct8_parcel_seal(dct8_heap_t* builder, void* root);
void             dct8_parcel_drop(dct8_parcel* parcel);
void*            dct8_parcel_adopt(dct8_heap_t* dst_heap, dct8_parcel* parcel);
void             dct8_write_barrier_slot_slow(const void* slot_addr);

/* Allocation Slow Paths (Tier 1 <=256B, Tier 2 320B..8KiB geometric Immix, Tier 3 >8KiB spans + >4MiB kLargeSpan) */
void*            dct8_alloc_slow(dct8_thread_hot* tls, dct8_type_id type_id);
void*            dct8_alloc_bytes(dct8_thread_hot* tls, dct8_type_id type_id, size_t bytes, size_t align);

/* Off-Heap Roots & Custom VM Root Walkers */
uintptr_t*       dct8_root_alloc(dct8_heap_t* heap, uintptr_t init_ptr);
void             dct8_root_free(dct8_heap_t* heap, uintptr_t* slot);
void             dct8_root_set(dct8_heap_t* heap, uintptr_t* slot, uintptr_t new_ptr);
uint32_t         dct8_add_root_walker(dct8_heap_t* heap, dct8_root_walker_fn fn, void* ctx);
void             dct8_remove_root_walker(dct8_heap_t* heap, uint32_t walker_id);

/* Manual Reclamation & Conditional Finalizer Latch (interior-pointer-safe, out-of-pool no-op) */
void             dct8_manual_free(void* ptr);
void             dct8_mark_block_finalizable(const void* ptr);
uint8_t          dct8_in_managed_pool(const void* ptr);      /* Process-global O(1) chunk_bitmap (+ LA57 fallback) check */
uint8_t          dct8_in_managed_pool_slow(const void* ptr); /* Lock-free LA57 (>= 2^48) slow-table fallback */

static inline uint8_t dct8_in_managed_pool_hot(const dct8_thread_hot* tls, const void* ptr) {
    uintptr_t idx = (uintptr_t)ptr >> DCT8_CHUNK_SHIFT;
    if (__builtin_expect(idx >= DCT8_CHUNK_BITMAP_BITS, 0)) {
        return dct8_in_managed_pool_slow(ptr);
    }
    uint64_t word = __atomic_load_n(&tls->chunk_bitmap[idx >> 6], __ATOMIC_ACQUIRE);
    return (uint8_t)((word >> (idx & 63u)) & 1u);
}

/* 3-instruction zero-TLS non-atomic card mark (and + ubfx + strb) for known DCT8 chunk objects */
static inline void dct8_write_barrier_unchecked(const void* owner) {
    uintptr_t p = (uintptr_t)owner;
    uint8_t* chunk_cards = (uint8_t*)(p & ~(uintptr_t)(DCT8_CHUNK_SIZE - 1u));
    size_t card_idx = (size_t)((p & (uintptr_t)(DCT8_CHUNK_SIZE - 1u)) >> DCT8_CARD_SHIFT);
    chunk_cards[card_idx] = (uint8_t)1u;
}

static inline void dct8_write_barrier(const dct8_thread_hot* tls, const void* owner) {
    if (__builtin_expect(__atomic_load_n(tls->has_multi_chunk_spans, __ATOMIC_ACQUIRE) != 0u, 0)) {
        dct8_write_barrier_slot_slow(owner);
        return;
    }
    if (dct8_in_managed_pool_hot(tls, owner)) {
        dct8_write_barrier_unchecked(owner);
    }
}

#ifdef __cplusplus
}
#endif
```

### 5.1 Core Layer-1 Internal Invariants

- **Mutually exclusive reclamation modes:** `dct8_register_type` validates `dct8_reclaim_mode` strictly (`finalize_fn` is forbidden on `DCT8_RECLAIM_MANUAL` and required on `DCT8_RECLAIM_TRACED_LAZY_FIN`; `trace_fn` is required iff `DCT8_SCAN_CALLBACK`), eliminating double-finalization by construction and removing legacy `dct8_ext_pin` machinery.
- **Zero-TLS inline card marking:** Because every 4 MiB chunk places its `8 KiB` card table at chunk offset `+0..+8191`, marking a known DCT8 object (`dct8_write_barrier_unchecked`) requires only three instructions (`and` + `ubfx` + `strb`), zero `R_TLS` loads, and zero external global card table.
- **Lock-free linearizable `MANUAL` block reclamation:** `dct8_manual_free` never dereferences `owner_heap`; it checks `dct8_in_managed_pool(ptr)`, computes the chunk base `(ptr & ~0x3FFFFFULL)`, and updates the inline `BlockMeta[block_idx]` via a single 64-bit atomic state (`freed_slots[0..31] | kRetired@32 | kOrphaned@33`, or a `seq_cst` retire count paired with `reclaimed.exchange(true)`). Whether the owning thread is live, idle, already exited, or post-`fork()`, exactly one party returns the 32 KiB block lock-free to the global chunk pool once the final live slot is freed (unmapping empty chunks when eligible and clearing their `chunk_bitmap` bits cleanly).
- **POSIX `fork()` safety:** `va_pool.cpp` registers `pthread_atfork` via `std::call_once`: `prepare` acquires global heap-table and chunk locks in deterministic order, while `child` rebuilds mutex state, prunes dead parent `ThreadSlot`s, and retires/orphans active parent `MANUAL` blocks so child frees reclaim blocks cleanly.
- **First-class x86_64 execution geometry and memory ordering:**
  - `cpp/src/mark_sweep_simd.cpp` uses Highway `HWY_EXPORT` / `HWY_DYNAMIC_DISPATCH` so portable x86_64 builds (`DCT8_ENABLE_NATIVE_OPT=OFF`) dynamically dispatch to **AVX2 (256-bit) / AVX-512 (512-bit)** rather than degrading to SSE2/SSE4.
  - `bins[0..3]` occupy offsets `+64..+120 <= disp8 (+127)`, enabling compact 3-byte x86_64 addressing off callee-saved `R_TLS = rbx` (avoiding the extra SIB + REX.B bytes incurred by `r12`).
  - 4 MiB chunk alignment matches Linux x86_64 **2 MiB THP** (`2×`), `chunk_bitmap` handles 48-bit VA natively with lock-free `dct8_in_managed_pool_slow` for Intel **LA57 (57-bit VA)** servers, and x86_64 TSO makes `load_acquire`/`store_release` free plain `mov` instructions (only `dct8_foreign_call` exit requires `xchg` / `seq_cst`).
- **Per-thread VM heaps without cross-thread STW:** Because 4 MiB chunks are allocated lazily on demand and `dct8_register_type` assigns deterministic `type_id` / `hot_bin` indices in registration order, language VMs like V16 can create one private `dct8_heap_t` per thread, share compiled machine code across threads, and avoid cross-thread STW pauses, `dct8_foreign_call`, and `safepoint_flag` polling altogether.

## 6. Layer 2: `<dct8/gc.hpp>` (Orthogonal Single-Owner C++20 Concepts)

Layer 2 exposes eight orthogonal C++20 types (`heap`, `scope`, `gc<T>`, `edge<T>`, `root<T>`, `parcel<T>`, `vec<T>`, `allocator<T>`), all 100% signal-free, `mprotect`-free, and single-owner (`Send + !Sync`) so LLDB, ASan, TSan, CUDA, kernel I/O syscalls, and real-time threads never encounter `SIGSEGV`/`SIGBUS` faults or cross-thread STW pauses. `collection_mode::full` (`DCT8_BARRIER_NONE`, default) needs zero write barriers; `collection_mode::generational` (`DCT8_BARRIER_CARD_TABLE`) enables fast Minor GC paired with automatic `dct8::edge<T>` member references or explicit `scope::write(owner, ...)`.

```cpp
// Hides: non-moving Stride-Immix/medium/large/kLargeSpan allocation, non-atomic Highway SIMD mark,
//   lazy sweep, and zero-copy cross-thread parcel transfer.
// Caller contract: each `heap` is single-owner (`Send + !Sync`); move an unattached `heap` or transfer
//   self-contained graphs via `dct8::pack` / `parcel<T>` / `scope::adopt`; keep `gc<T>`/`vec<T>` on
//   scoped stacks or inside the same heap; store off-heap refs in `root<T>` (destroyed before `heap`).
// Failure semantics: allocating calls throw `std::bad_alloc` with ctor-throw rollback; concurrent
//   second-thread attach or wrong-heap `allocator::allocate()` traps (`std::abort`).
namespace dct8 {

enum class collection_mode : uint8_t {
    full,         // Default: DCT8_BARRIER_NONE (0 signals, 0 write barriers)
    generational, // Opt-in: DCT8_BARRIER_CARD_TABLE (0 signals, use edge<T> or scope::write)
};

class heap {
public:
    explicit heap(heap_options opts = {});
    ~heap(); // Debug builds assert live_roots_ == 0
    heap(const heap&) = delete;
    heap(heap&& other) noexcept;            // Send across threads while unattached
    heap& operator=(heap&& other) noexcept;

    template <typename Fn>
    auto run(Fn&& fn); // Returns void, gc<T> (auto-pinned to root<T>), root<T>, parcel<T>, or POD
    void collect();
    heap_stats stats() const noexcept;
};

class scope { // Capability token: non-copyable, non-movable, stack-only
public:
    template <typename T, typename... Args>
    [[nodiscard]] gc<T> make(Args&&... args);
    template <typename Owner, typename Field, typename Val>
    void write(gc<Owner> owner, Field Owner::*member, Val&& val) const noexcept;
    template <typename T>
    [[nodiscard]] root<T> pin(gc<T> p);
    template <typename T>
    [[nodiscard]] gc<T> adopt(parcel<T>&& p) noexcept; // O(1) zero-copy block splice
    void collect();
};

template <typename T> class gc;     // 8 B, trivially destructible, zero atomic RC
template <typename T> class edge;   // 8 B, trivially destructible, auto card barrier on both operator=
template <typename T> class root;   // Move-only off-heap GC root; explicit `clone()`
template <typename T> class parcel; // 16 B, move-only (`Send`), zero-copy cross-thread graph transfer
template <typename Fn> [[nodiscard]] auto pack(Fn&& fn); // Build `parcel<T>` in isolated builder scope
template <typename T> requires std::is_trivially_destructible_v<T> class vec;
template <typename T> class allocator; // Explicitly bound to `scope&`
} // namespace dct8
```

## 7. Layer 3: `dct8::interpose`

- **Phase 1 (link-only):** Linking `dct8::interpose` (`libdct8_interpose.a`, compiled from `cpp/src/interpose.cpp`) enables scoped global `::operator new`/`::operator delete` routing inside `dct8::scope` with zero overhead on threads outside any scope, requiring no separate public header.
- **Phase 3 (production UAF audit):** Extends `dct8::interpose` with `<dct8/interpose.hpp>` providing `process_shield` and `freed_bits`-backed temporal memory safety auditing for C/C++ applications.

## 8. Pause-Time Profile and the `~6–8 MiB` Sharding Crossover

DCT8 is a **non-moving, single-owner, stop-the-local-thread** tracing collector with zero read barriers and zero cross-thread STW coordination. Its pause time is governed directly by how much live pointer graph sits inside a single `dct8::heap`:

| Single-heap live working set | Typical pause & isolation profile | Recommended architecture |
|---|---|---|
| **`< ~6–8 MiB`** (L2-scale per-thread, per-request, per-actor, or per-compiler-pass heaps) | `~5–80 µs` local GC pauses, `0.00 ns` unmanaged RT-thread interference, `0 µs` `dct8::lexical_scope` LIFO rewind, zero read barriers | Ideal sweet spot for `dct8::heap` (either `collection_mode::full` or `collection_mode::generational`) and Layer 0 `dct8::lexical_scope` |
| **`>= 32–64 MiB+`** (large persistent pointer graphs in one heap) | Minor GC (`collection_mode::generational` + `dct8::edge<T>` / card table) stays bounded to dirty 512 B cards + nursery (`~35–200 µs`), **but Major Mark scales linearly `O(Live)`** (milliseconds to tens of milliseconds for 64 MiB+ pointer-chasing graphs; sweep stays lazy / `O(1)` on dead blocks) | **Shard heaps per thread, session, or task** and transfer subgraphs zero-copy via `dct8::parcel<T>` / `scope::adopt`, or place large manually-owned caches in `DCT8_RECLAIM_MANUAL` rather than stuffing a multi-GB global cache into one `dct8::heap` |

Both regimes are tracked continuously in [`bench/catalog.toml`](../../bench/catalog.toml): `gcbench/generational_trees@t4` and `sliding_window/cyclic_lru_dag@t4` expose `max_pause_us` for L2-scale heaps, while `large_live_pause/persistent_graph_64m@serial` exposes `minor_max_pause_us`, `major_max_pause_us`, and `peak_rss_bytes` on a resident 64 MiB live pointer graph.

## 9. Key Audit Resolutions

Two rounds of red-team/deep-module audits plus user architectural review locked the following structural invariants into DCT8 1.0:

| Audited hazard or shallow abstraction | Structural resolution in DCT8 1.0 |
|---|---|
| Fixed 64 GiB global VA ceiling (`pool_base`/`pool_size`) and 64.6 GiB upfront VA reservation breaking `ulimit -v`, Docker, ASan/TSan, CUDA, and large-RAM servers | Replaced fixed Cage 1 with unbounded 4 MiB self-describing aligned chunks (inline card table + `ChunkHeader` + `BlockMeta[128]`), `kLargeSpan` for `> 4 MiB` objects, immutable `8 MiB` `MAP_NORESERVE` `chunk_bitmap` (+ LA57 fallback), and 3-instruction zero-TLS card marking. |
| Overlapping `dct8_type_meta::flags` allowing `HOST_RC \| CONDITIONAL_FINALIZE` (double-finalization hazard) and redundant `dct8_ext_pin` API | Replaced with mutually exclusive `dct8_reclaim_mode` (`TRACED`, `TRACED_LAZY_FIN`, `MANUAL`) validated at `dct8_register_type` and deleted `dct8_ext_pin`. |
| `257 B–32 KiB` internal fragmentation hole (up to 98.4% waste) for medium objects and `vec<T>` backing stores | Introduced three-tier `dct8_alloc_bytes` (Tier 1 `<= 256 B`, Tier 2 `320 B..8 KiB` geometric Immix, Tier 3 `> 8 KiB` 32 KiB spans + unbounded `> 4 MiB` `kLargeSpan`). |
| Cross-heap UB via ambient TLS `dct8::current_scope()` in `dct8::allocator<T>` | Deleted `dct8::current_scope()`; bound `allocator(scope&)` explicitly to `dct8_heap_t*`, compared `heap_` in `operator==`, and trapped wrong-heap calls via `std::abort()`. |
| Process-shared VM heap deadlock when one thread blocks in foreign code (e.g., `time.sleep`) while another thread triggers STW GC, plus cross-thread `hot_bin` drift | Enabled per-thread `dct8_heap_t` over on-demand 4 MiB chunks with deterministic `dct8_register_type` bin indices and lock-free orphaned `MANUAL` block reclamation. |

## 10. Retained-Copy Drift Registry

Every layout or constant duplicated across translation units or repositories is tracked here so drift fails deterministically at compile or test time.

| Retained copy | Single authority | Reason retained | Mechanical drift check |
|---|---|---|---|
| `dct8_thread_hot` field offsets consumed by V16 JIT | `cpp/include/dct8/jit_abi.h` (zero copy: `_v16` uses `offsetof(...)` directly) | Direct immediate-offset emission in JIT machine code | Bidirectional `static_assert` in `dct8/cpp/src/heap.cpp` and `v16/cpp/include/pyjit/abi_layout.hpp` |
| `BlockMeta` fixed-point reciprocal slot table (`kRecip24`) | `consteval` generator in `cpp/src/va_pool.cpp` | Two-cycle division-free slot index lookup | `static_assert` verification across all strides `w = 1..32` |
| Header dependency boundaries and Core SLOC scope | [`policy.toml`](../../policy.toml) | Automated Foundry AST and SLOC enforcement | `bun run --silent tools check` and CI governance gate |
