/* SPDX-License-Identifier: MIT */
/* <dct8/jit_abi.h> — Layer 1 Language-Neutral C11/C++20 VM Substrate Contract (ABI v2)
 * Hides: unbounded 4 MiB self-describing chunks, 8 MiB chunk_bitmap + 2-level ChunkRadix (LA57),
 *   Stride-Immix/medium/large/kLargeSpan tiers, non-atomic Highway SIMD mark + lazy sweep,
 *   signal-free per-chunk card-table barriers, zero-copy cross-thread parcels, and lock-free MANUAL.
 * Caller contract: each dct8_heap_t is single-owner (Send + !Sync — attach from at most one thread
 *   at a time; concurrent second-thread attach traps via abort); register types deterministically
 *   before alloc; emit card marks for CARD_TABLE traced writes; transfer traced graphs across
 *   threads via dct8_parcel_{begin,seal,drop,adopt}; free MANUAL objects via dct8_manual_free(_n).
 * Failure semantics: alloc returns NULL on OOM; invalid type configs return `DCT8_INVALID_TYPE` (0);
 *   `dct8_manual_free`/`dct8_manual_free_n`/`dct8_mark_block_finalizable` safely no-op outside DCT8 chunks. */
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
#define DCT8_CARD_SHIFT         9u             /* 512 B/card => 8 KiB cards at chunk +0 */
#define DCT8_HOT_BIN_COUNT      16u            /* bins[15]@+304 <= ARM64 LDP +504 imm */
#define DCT8_NO_HOT_BIN         0xFFFFu
#define DCT8_INVALID_TYPE       0u

/* Allocation lane hint (orthogonal to exclusive reclaim_mode) */
#define DCT8_TYPE_HOT_BIN       (1u << 0)

typedef struct dct8_heap dct8_heap_t;
typedef uint16_t dct8_type_id;

typedef enum dct8_reclaim_mode {
    DCT8_RECLAIM_TRACED          = 0, /* GC marks & lazily sweeps; uses scan_kind + optional finalize_fn */
    DCT8_RECLAIM_TRACED_LAZY_FIN = 1, /* GC marks & sweeps; finalize_fn runs ONLY if block marked finalizable */
    DCT8_RECLAIM_MANUAL          = 2  /* Externally freed via dct8_manual_free; zero GC scan/sweep/finalize */
} dct8_reclaim_mode;

typedef enum dct8_barrier_mode {
    DCT8_BARRIER_CARD_TABLE = 0, /* Signal-free generational card-table barrier (JIT default & C++ generational) */
    DCT8_BARRIER_NONE       = 1  /* Signal-free non-generational mark-sweep (C++ heap default) */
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

/* Public prefix at +0 of private `ThreadSlot` (ABI v2: single-owner Send + !Sync).
 * sizeof == 320 B exact (5 cache lines); bins[0] at +64 isolates bump state from read-mostly header.
 * bins[0..3] (+64..+120) fit within x86_64 disp8 (+127) off R_TLS=rbx;
 * bins[15] (+304) fits within ARM64 LDP +504 immediate range. */
typedef struct dct8_thread_hot {
    const uint64_t* chunk_bitmap;          /* +0:  immutable 8 MiB MAP_NORESERVE bitmap (256 TiB VA) */
    void*           host_tls_ctx;          /* +8:  opaque VM per-thread context */
    dct8_heap_t*    active_heap;           /* +16: currently attached single-owner heap (NULL if unattached) */
    const uint32_t* has_multi_chunk_spans; /* +24: global active >4 MiB kLargeSpan count (0 on fast path) */
    uint64_t        reserved_[4];          /* +32..+63: cache-line isolation padding */
    dct8_bump_bin   bins[DCT8_HOT_BIN_COUNT]; /* +64..+319 */
} dct8_thread_hot;

typedef struct dct8_parcel {
    void* root;   /* +0: root object pointer inside the sealed parcel (may be NULL) */
    void* blocks; /* +8: opaque intrusive BlockMeta list head (zero wrapper malloc) */
} dct8_parcel;    /* sizeof == 16 */

typedef struct dct8_type_meta {
    uint32_t byte_size;    /* Fixed size (0 => variable-size via dct8_alloc_bytes) */
    uint16_t align;        /* Power-of-2 alignment (0 => 8; max 32768) */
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

/* Single-Owner Thread Attach / Detach (same-thread nested O(1); second-thread concurrent traps!) */
dct8_thread_hot* dct8_tls_hot(void);
uint64_t         dct8_thread_attach(dct8_heap_t* heap, uintptr_t stack_hi_hint);
void             dct8_thread_detach(uint64_t attach_token);

/* Zero-Copy Cross-Thread Parcel Transfer (intrusive BlockMeta list, O(1) splice into dst_heap) */
dct8_heap_t*     dct8_parcel_begin(void);
dct8_parcel      dct8_parcel_seal(dct8_heap_t* builder, void* root); /* Caller MUST dct8_thread_detach(builder) first! */
void             dct8_parcel_drop(dct8_parcel* parcel);
void*            dct8_parcel_adopt(dct8_heap_t* dst_heap, dct8_parcel* parcel);

/* Allocation Slow Paths (Tier 1 <=256B, Tier 2 320B..8KiB geometric Immix, Tier 3 >8KiB spans + >4MiB kLargeSpan) */
void*            dct8_alloc_slow(dct8_thread_hot* tls, dct8_type_id type_id);
void*            dct8_alloc_bytes(dct8_thread_hot* tls, dct8_type_id type_id, size_t bytes, size_t align);

/* Off-Heap Roots & Custom VM Root Walkers */
uintptr_t*       dct8_root_alloc(dct8_heap_t* heap, uintptr_t init_ptr);
void             dct8_root_free(dct8_heap_t* heap, uintptr_t* slot);
void             dct8_root_set(dct8_heap_t* heap, uintptr_t* slot, uintptr_t new_ptr);
uint32_t         dct8_add_root_walker(dct8_heap_t* heap, dct8_root_walker_fn fn, void* ctx);
void             dct8_remove_root_walker(dct8_heap_t* heap, uint32_t walker_id);

/* Manual Reclamation, Finalizer Latch, Pool Membership & Slow Slot Barrier */
/**
 * Free one `DCT8_RECLAIM_MANUAL` object (0-atomic on owner thread, 1-atomic cross-thread).
 *
 * Parameters
 * ----------
 * ptr : void*
 *     Object pointer (or NULL / non-DCT8 pointer, which safely no-ops).
 *
 * Notes
 * -----
 * Release builds require at-most-once freeing per stride object (single-object Tier-3 and
 * >4 MiB spans are always double-free-idempotent). Debug builds and `DCT8_AUDIT_DOUBLE_FREE`
 * enforce per-slot double-free idempotency across all MANUAL blocks.
 */
void             dct8_manual_free(void* ptr);

/**
 * Batch-free an array of `DCT8_RECLAIM_MANUAL` pointers with per-block run coalescing.
 *
 * Parameters
 * ----------
 * ptrs : void* const*
 *     Array of pointers; NULL and non-DCT8 entries are skipped automatically.
 * count : size_t
 *     Number of entries in `ptrs`.
 */
void             dct8_manual_free_n(void* const* ptrs, size_t count);
void             dct8_mark_block_finalizable(const void* ptr);
void             dct8_write_barrier_slot_slow(const void* slot_addr);
uint8_t          dct8_in_managed_pool(const void* ptr);      /* Process-global O(1) chunk_bitmap (+ ChunkRadix LA57) */
uint8_t          dct8_in_managed_pool_slow(const void* ptr); /* Lock-free 2-level ChunkRadix (>= 2^48) fallback */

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

/* 3-instruction non-atomic zero-TLS card mark (and + ubfx + strb) for known DCT8 head-chunk objects.
 * Caller contract: `owner` MUST sit inside the object's head chunk B (for continuation chunks of
 * >4 MiB kLargeSpan, use `dct8_write_barrier` or `dct8_write_barrier_slot_slow`). */
static inline void dct8_write_barrier_unchecked(const void* owner) {
    uintptr_t p           = (uintptr_t)owner;
    uint8_t*  chunk_cards = (uint8_t*)(p & ~(uintptr_t)(DCT8_CHUNK_SIZE - 1u));
    size_t    card_idx    = (size_t)((p & (uintptr_t)(DCT8_CHUNK_SIZE - 1u)) >> DCT8_CARD_SHIFT);
    chunk_cards[card_idx] = (uint8_t)1u;
}

static inline void dct8_write_barrier(const dct8_thread_hot* tls, const void* owner) {
#if defined(__GNUC__) || defined(__clang__)
    if (__builtin_expect(__atomic_load_n(tls->has_multi_chunk_spans, __ATOMIC_RELAXED) != 0u, 0)) {
        dct8_write_barrier_slot_slow(owner);
        return;
    }
#else
    if (*tls->has_multi_chunk_spans != 0u) {
        dct8_write_barrier_slot_slow(owner);
        return;
    }
#endif
    if (dct8_in_managed_pool_hot(tls, owner)) {
        dct8_write_barrier_unchecked(owner);
    }
}

#ifdef __cplusplus
}
#endif
