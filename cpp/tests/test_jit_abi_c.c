/* SPDX-License-Identifier: MIT */
/* Pure ISO C11 conformance test for Layer 1 `<dct8/jit_abi.h>`. */
#include "dct8/jit_abi.h"

#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

_Static_assert(sizeof(dct8_bump_bin) == 16, "dct8_bump_bin must be 16 B");
_Static_assert(sizeof(dct8_thread_hot) == 320, "dct8_thread_hot must be 320 B");
_Static_assert(offsetof(dct8_thread_hot, safepoint_flag) == 0, "safepoint_flag@0");
_Static_assert(offsetof(dct8_thread_hot, chunk_bitmap) == 8, "chunk_bitmap@8");
_Static_assert(offsetof(dct8_thread_hot, host_tls_ctx) == 16, "host_tls_ctx@16");
_Static_assert(offsetof(dct8_thread_hot, bins) == 64, "bins@64");

typedef struct c_node {
    uint64_t       val;
    struct c_node* next;
} c_node;

static void foreign_cb(void* ctx) {
    int* counter = (int*)ctx;
    (*counter) += 41;
}

int main(void) {
    dct8_heap_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.barrier_mode  = DCT8_BARRIER_CARD_TABLE;
    cfg.collect_bytes = 256u * 1024u;

    dct8_heap_t* heap = dct8_heap_create(&cfg);
    assert(heap != NULL);

    dct8_type_meta tm_traced;
    memset(&tm_traced, 0, sizeof(tm_traced));
    tm_traced.byte_size     = sizeof(c_node);
    tm_traced.align         = 8;
    tm_traced.reclaim_mode  = DCT8_RECLAIM_TRACED;
    tm_traced.scan_kind     = DCT8_SCAN_BITMAP64;
    tm_traced.flags         = DCT8_TYPE_HOT_BIN;
    tm_traced.scan.bitmap64 = 0x2ULL; /* word 1 = next */

    dct8_type_handle h_traced = dct8_register_type(heap, &tm_traced);
    assert(h_traced.type_id == 1);
    assert(h_traced.hot_bin == 0);
    assert(h_traced.stride_bytes == 16);

    dct8_type_meta tm_manual;
    memset(&tm_manual, 0, sizeof(tm_manual));
    tm_manual.byte_size    = 64;
    tm_manual.align        = 8;
    tm_manual.reclaim_mode = DCT8_RECLAIM_MANUAL;
    tm_manual.scan_kind    = DCT8_SCAN_POINTER_FREE;
    tm_manual.flags        = DCT8_TYPE_HOT_BIN;

    dct8_type_handle h_manual = dct8_register_type(heap, &tm_manual);
    assert(h_manual.type_id == 2);
    assert(h_manual.hot_bin == 1);
    assert(h_manual.stride_bytes == 64);

    dct8_thread_hot* tls = dct8_tls_hot();
    assert(tls != NULL && tls->chunk_bitmap != NULL);

    uint64_t tok = dct8_thread_attach(heap, 0);
    c_node*  n0  = (c_node*)dct8_alloc_slow(tls, h_traced.type_id);
    assert(n0 != NULL);
    assert(dct8_in_managed_pool_hot(tls, n0) == 1);
    n0->val  = 100;
    n0->next = NULL;

    uintptr_t* r = dct8_root_alloc(heap, (uintptr_t)n0);
    assert(r != NULL && *r == (uintptr_t)n0);

    c_node* n1 = (c_node*)dct8_alloc_slow(tls, h_traced.type_id);
    n1->val    = 200;
    n1->next   = NULL;
    n0->next   = n1;
    dct8_write_barrier(tls, n0);

    void* mobj = dct8_alloc_slow(tls, h_manual.type_id);
    assert(mobj != NULL && dct8_in_managed_pool(mobj) == 1);

    /* Formal Bug #2: alignment > 32 KiB (or non-power-of-two) must be rejected cleanly */
    assert(dct8_alloc_bytes(tls, h_manual.type_id, 4096u, 65536u) == NULL);
    assert(dct8_alloc_bytes(tls, h_manual.type_id, 4096u, 24u) == NULL);
    assert(dct8_alloc_bytes(tls, h_traced.type_id, 5u * 1024u * 1024u, 4u * 1024u * 1024u) == NULL);
    void* ok_32k = dct8_alloc_bytes(tls, h_manual.type_id, 5u * 1024u * 1024u, 32768u);
    assert(ok_32k != NULL && (((uintptr_t)ok_32k & 32767u) == 0u));
    assert((((uintptr_t)ok_32k) & ((uintptr_t)DCT8_CHUNK_SIZE - 1u)) == 163840u);
    dct8_manual_free(ok_32k);

    int fval = 1;
    dct8_foreign_call(tls, foreign_cb, &fval);
    assert(fval == 42);

    dct8_heap_collect(heap);
    assert(((c_node*)(*r))->val == 100);
    assert(((c_node*)(*r))->next->val == 200);

    dct8_manual_free(mobj);
    dct8_root_free(heap, r);
    dct8_thread_detach(tok);

    dct8_heap_stats st;
    dct8_heap_stats_read(heap, &st);
    assert(st.collections >= 1);
    assert(st.manual_live_bytes == 0);

    dct8_heap_destroy(heap);
    printf("C11 jit_abi.h conformance test PASSED!\n");
    return 0;
}
