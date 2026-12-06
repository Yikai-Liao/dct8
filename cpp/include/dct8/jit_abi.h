/* SPDX-License-Identifier: MIT */
/* <dct8/jit_abi.h> — Layer 1 Language-Neutral C11/C++20 VM Substrate Contract
 * Hides: unbounded 4 MiB self-describing chunks, 8 MiB chunk_bitmap (+ LA57 fallback),
 *   Stride-Immix/medium/large/kLargeSpan tiers, Highway SIMD mark/sweep, inline per-chunk
 *   card-table/MMU barriers, lock-free MANUAL block recycling, and Dekker safepoints.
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

#define DCT8_ABI_VERSION        1u
#define DCT8_CHUNK_SHIFT        22u            /* 4 MiB self-describing aligned chunks */
#define DCT8_CHUNK_SIZE         (1ULL << DCT8_CHUNK_SHIFT)
#define DCT8_CHUNK_BITMAP_BITS  (1ULL << 26)   /* 48-bit / 256 TiB VA coverage = 8 MiB bitmap */
#define DCT8_CHUNK_HEADER_BYTES (5ULL << 15)   /* 160 KiB: 8 KiB cards + ChunkHeader + BlockMeta[128] */
#define DCT8_BLOCK_SHIFT        15u            /* 32 KiB blocks */
#define DCT8_CARD_SHIFT         9u             /* 512 B/card => 64 B (1 cache line) per 32 KiB block */
#define DCT8_HOT_BIN_COUNT      16u            /* bins[15]@+304 <= ARM64 LDP +504 imm */
#define DCT8_NO_HOT_BIN         0xFFFFu
#define DCT8_INVALID_TYPE       0u

/* Allocation lane hint (orthogonal to exclusive reclaim_mode) */
#define DCT8_TYPE_HOT_BIN       (1u << 0)

typedef struct dct8_heap dct8_heap_t;
typedef uint16_t dct8_type_id;

typedef enum dct8_reclaim_mode {
    DCT8_RECLAIM_TRACED          = 0, /* GC marks & sweeps; uses scan_kind + optional finalize_fn */
    DCT8_RECLAIM_TRACED_LAZY_FIN = 1, /* GC marks & sweeps; finalize_fn runs ONLY if block marked finalizable */
    DCT8_RECLAIM_MANUAL          = 2  /* Externally freed via dct8_manual_free; zero GC scan/sweep/finalize */
} dct8_reclaim_mode;

typedef enum dct8_barrier_mode {
    DCT8_BARRIER_CARD_TABLE  = 0, /* Default for JITs: zero signal handlers / mprotect */
    DCT8_BARRIER_WRITE_WATCH = 1, /* Opt-in MMU PROT_READ (C++ generational / interpose) */
    DCT8_BARRIER_NONE        = 2  /* Signal-free non-generational mark-sweep (C++ heap default) */
} dct8_barrier_mode;

typedef enum dct8_scan_kind {
    DCT8_SCAN_POINTER_FREE     = 0,
    DCT8_SCAN_BITMAP64         = 1,
    DCT8_SCAN_CONTIGUOUS_RANGE = 2,
    DCT8_SCAN_TAGGED_SLOTS     = 3, /* Language-neutral 1/2/4-bit tag word + slots[] */
    DCT8_SCAN_CONSERVATIVE     = 4,
    DCT8_SCAN_CALLBACK         = 5
} dct8_scan_kind;

typedef void (*dct8_mark_fn)(void* mark_ctx, const void* child_ptr);
typedef void (*dct8_trace_fn)(const void* slot_base, dct8_mark_fn mark, void* mark_ctx);
typedef void (*dct8_finalize_fn)(void* slot_base);
typedef void (*dct8_root_walker_fn)(void* walker_ctx, dct8_mark_fn mark, void* mark_ctx);

typedef struct dct8_bump_bin {
    uintptr_t cursor; /* +0 */
    uintptr_t limit;  /* +8 (0 when unrefilled; unsigned next > limit traps to slow path) */
} dct8_bump_bin;      /* sizeof == 16 */

/* Public prefix at +0 of private `ThreadSlot`.
 * sizeof == 320 B exact (5 cache lines); bins[0] at +64 prevents false sharing with safepoint_flag@+0.
 * bins[0..3] (+64..+120) fit within x86_64 disp8 (+127) off R_TLS=rbx;
 * bins[15] (+304) fits within ARM64 LDP +504 immediate range. */
typedef struct dct8_thread_hot {
    uint32_t        safepoint_flag; /* +0:  atomic<u32> GC stop flag (non-zero => dct8_safepoint) */
    uint32_t        pad0_;          /* +4 */
    const uint64_t* chunk_bitmap;   /* +8:  immutable 8 MiB MAP_NORESERVE bitmap (256 TiB VA) */
    void*           host_tls_ctx;   /* +16: opaque VM per-thread context */
    uint64_t        reserved_[5];   /* +24..+63: cache-line isolation padding */
    dct8_bump_bin   bins[DCT8_HOT_BIN_COUNT]; /* +64..+319 */
} dct8_thread_hot;

typedef struct dct8_type_meta {
    uint32_t byte_size;    /* Fixed size (0 => variable-size via dct8_alloc_bytes) */
    uint16_t align;        /* Power-of-2 alignment (0 => 8) */
    uint8_t  reclaim_mode; /* dct8_reclaim_mode (exclusive; validated at register_type) */
    uint8_t  scan_kind;    /* dct8_scan_kind */
    uint8_t  flags;        /* DCT8_TYPE_HOT_BIN */
    uint8_t  reserved_[3];
    union {
        uint64_t bitmap64; /* BITMAP64 (relative to slot_base) */
        struct {
            uint16_t start_offset; /* Byte offset from slot_base to first pointer word */
            uint16_t count_offset; /* Byte offset to pointer-word count; 0xFFFF => (slot_bytes-start)/8 */
            uint8_t  count_bytes;  /* Width of pointer-word count field: 4 (u32) or 8 (u64) */
            uint8_t  pad_[3];
        } range; /* CONTIGUOUS_RANGE (strictly sizeof(void*) word count) */
        struct {
            uint16_t tag_offset;    /* Byte offset from slot_base to tag word */
            uint16_t slots_offset;  /* Byte offset from slot_base to raw_slots[0] */
            uint8_t  bits_per_slot; /* 1, 2, or 4 */
            uint8_t  ptr_tag;       /* Tag value identifying traced pointer slot */
            uint8_t  max_slots;     /* <= 32 for 2-bit tags */
            uint8_t  pad_;
        } tagged; /* TAGGED_SLOTS */
    } scan;
    dct8_trace_fn    trace_fn;    /* Required iff DCT8_SCAN_CALLBACK */
    dct8_finalize_fn finalize_fn; /* Forbidden on MANUAL; required on TRACED_LAZY_FIN */
} dct8_type_meta;

typedef struct dct8_type_handle {
    dct8_type_id type_id;      /* Deterministic 1, 2, ... order; 0 (DCT8_INVALID_TYPE) on error */
    uint16_t     hot_bin;      /* Deterministic 0..15 for HOT_BIN, or DCT8_NO_HOT_BIN */
    uint32_t     stride_bytes;
} dct8_type_handle;

typedef struct dct8_heap_config {
    size_t  max_bytes;
    size_t  collect_bytes;
    size_t  eden_bytes;
    uint8_t barrier_mode; /* dct8_barrier_mode (0 = CARD_TABLE) */
    uint8_t reserved_[7];
} dct8_heap_config;

typedef struct dct8_heap_stats {
    uint64_t collections;
    uint64_t minor_collections;
    uint64_t major_collections;
    uint64_t traced_live_bytes;
    uint64_t manual_live_bytes;
    uint64_t last_pause_ns;
    uint64_t max_pause_ns;
} dct8_heap_stats;

/* Heap Lifecycle & Deterministic Type Registration */
dct8_heap_t*     dct8_heap_create(const dct8_heap_config* cfg);
void             dct8_heap_destroy(dct8_heap_t* heap);
void             dct8_heap_collect(dct8_heap_t* heap);
void             dct8_heap_stats_read(const dct8_heap_t* heap, dct8_heap_stats* out); /* NULL => orphaned MANUAL stats */
dct8_type_handle dct8_register_type(dct8_heap_t* heap, const dct8_type_meta* meta);

/* Thread Attach, Safepoints, & Single Compiled Dekker-Safe Foreign Trampoline */
dct8_thread_hot* dct8_tls_hot(void);
uint64_t         dct8_thread_attach(dct8_heap_t* heap, uintptr_t stack_hi_hint);
void             dct8_thread_detach(uint64_t attach_token);
void             dct8_safepoint(dct8_thread_hot* tls);
void             dct8_foreign_call(dct8_thread_hot* tls, void (*fn)(void*), void* ctx);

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
uint8_t          dct8_in_managed_pool(const void* ptr);      /* Process-global O(1) chunk_bitmap (+ LA57 fallback) */
uint8_t          dct8_in_managed_pool_slow(const void* ptr); /* Lock-free LA57 (>= 2^48) slow-table fallback */

static inline uint8_t dct8_in_managed_pool_hot(const dct8_thread_hot* tls, const void* ptr) {
    uintptr_t idx = (uintptr_t)ptr >> DCT8_CHUNK_SHIFT;
#if defined(__GNUC__) || defined(__clang__)
    if (__builtin_expect(idx >= DCT8_CHUNK_BITMAP_BITS, 0)) {
        return dct8_in_managed_pool_slow(ptr);
    }
    uint64_t word = __atomic_load_n(&tls->chunk_bitmap[idx >> 6], __ATOMIC_ACQUIRE);
#else
    if (idx >= DCT8_CHUNK_BITMAP_BITS) {
        return dct8_in_managed_pool_slow(ptr);
    }
    uint64_t word = tls->chunk_bitmap[idx >> 6];
#endif
    return (uint8_t)((word >> (idx & 63u)) & 1u);
}

/* 3-instruction zero-TLS card mark (and + ubfx + strb) for known DCT8 chunk objects.
 * Caller contract: `owner` MUST be the object head (inside the object's head chunk B —
 * never an interior pointer past B + 4 MiB of a >4 MiB kLargeSpan continuation chunk). */
static inline void dct8_write_barrier_unchecked(const void* owner) {
    uintptr_t p = (uintptr_t)owner;
    uint8_t* chunk_cards = (uint8_t*)(p & ~(uintptr_t)(DCT8_CHUNK_SIZE - 1u));
    size_t card_idx = (size_t)((p & (uintptr_t)(DCT8_CHUNK_SIZE - 1u)) >> DCT8_CARD_SHIFT);
#if defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(&chunk_cards[card_idx], (uint8_t)1u, __ATOMIC_RELAXED);
#else
    chunk_cards[card_idx] = (uint8_t)1u;
#endif
}

static inline void dct8_write_barrier(const dct8_thread_hot* tls, const void* owner) {
    if (dct8_in_managed_pool_hot(tls, owner)) {
        dct8_write_barrier_unchecked(owner);
    }
}

#ifdef __cplusplus
}
#endif
