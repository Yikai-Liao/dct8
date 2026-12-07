/* SPDX-License-Identifier: MIT */
/* Pure ISO C11 conformance test for Layer 1 `<dct8/jit_abi.h>`. */
#include "dct8/jit_abi.h"

#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(DCT8_ABI_VERSION == 2u, "DCT8_ABI_VERSION must be 2");
_Static_assert(sizeof(dct8_bump_bin) == 16, "dct8_bump_bin must be 16 B");
_Static_assert(sizeof(dct8_thread_hot) == 320, "dct8_thread_hot must be 320 B");
_Static_assert(sizeof(dct8_parcel) == 16, "dct8_parcel must be 16 B");
_Static_assert(offsetof(dct8_thread_hot, chunk_bitmap) == 0, "chunk_bitmap@0");
_Static_assert(offsetof(dct8_thread_hot, host_tls_ctx) == 8, "host_tls_ctx@8");
_Static_assert(offsetof(dct8_thread_hot, active_heap) == 16, "active_heap@16");
_Static_assert(offsetof(dct8_thread_hot, has_multi_chunk_spans) == 24, "has_multi_chunk_spans@24");
_Static_assert(offsetof(dct8_thread_hot, bins) == 64, "bins@64");

typedef struct c_node {
    uint64_t       val;
    struct c_node* next;
} c_node;

static int g_c_parcel_dtors = 0;
static void c_parcel_fin(void* p) {
    (void)p;
    ++g_c_parcel_dtors;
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
    /* Write barrier slow path on continuation chunk must NOT touch user payload! */
    uint8_t* cont_slot = ((uint8_t*)ok_32k) + (4u * 1024u * 1024u) + 128u;
    *cont_slot         = 0xA5u;
    dct8_write_barrier_slot_slow(cont_slot);
    assert(*cont_slot == 0xA5u);
    dct8_manual_free(ok_32k);

    /* Stack address must be a safe no-op for dct8_write_barrier_slot_slow */
    uint64_t stack_word = 0x12345678ULL;
    dct8_write_barrier_slot_slow(&stack_word);
    assert(stack_word == 0x12345678ULL);

    dct8_heap_collect(heap);
    assert(((c_node*)(*r))->val == 100);
    assert(((c_node*)(*r))->next->val == 200);

    /* C11 parcel begin / seal / adopt / drop test */
    {
        dct8_heap_t* builder = dct8_parcel_begin();
        assert(builder != NULL);
        dct8_type_meta tm_p;
        memset(&tm_p, 0, sizeof(tm_p));
        tm_p.byte_size     = sizeof(c_node);
        tm_p.align         = 8;
        tm_p.reclaim_mode  = DCT8_RECLAIM_TRACED;
        tm_p.scan_kind     = DCT8_SCAN_BITMAP64;
        tm_p.scan.bitmap64 = 0x2ULL;
        tm_p.finalize_fn   = c_parcel_fin;
        dct8_type_handle hp = dct8_register_type(builder, &tm_p);
        assert(hp.type_id != DCT8_INVALID_TYPE);

        uint64_t ptok = dct8_thread_attach(builder, 0);
        c_node*  p0   = (c_node*)dct8_alloc_slow(tls, hp.type_id);
        c_node*  p1   = (c_node*)dct8_alloc_slow(tls, hp.type_id);
        assert(p0 != NULL && p1 != NULL);
        p0->val  = 700;
        p0->next = p1;
        p1->val  = 800;
        p1->next = NULL;
        dct8_thread_detach(ptok);

        dct8_parcel parcel = dct8_parcel_seal(builder, p0);
        assert(parcel.root == p0 && parcel.blocks != NULL);
        g_c_parcel_dtors = 0;
        dct8_parcel_drop(&parcel);
        assert(parcel.root == NULL && parcel.blocks == NULL);
        assert(g_c_parcel_dtors == 2);

        /* Now build a second parcel and adopt it into `heap`! */
        builder = dct8_parcel_begin();
        hp      = dct8_register_type(builder, &tm_p);
        ptok    = dct8_thread_attach(builder, 0);
        c_node* q0 = (c_node*)dct8_alloc_slow(tls, hp.type_id);
        assert(q0 != NULL);
        q0->val  = 999;
        q0->next = NULL;
        dct8_thread_detach(ptok);
        parcel = dct8_parcel_seal(builder, q0);

        c_node* adopted = (c_node*)dct8_parcel_adopt(heap, &parcel);
        assert(adopted == q0 && adopted->val == 999);
        assert(parcel.root == NULL && parcel.blocks == NULL);
        dct8_heap_collect(heap);
        assert(adopted->val == 999);
    }

    dct8_manual_free(mobj);

    /* C11 dct8_manual_free_n batch API: NULL + stack + malloc + chunk header + multi-block + Tier-3 + 5 MiB kLargeSpan */
    {
        dct8_manual_free_n(NULL, 0u);
        void*    empty_batch[1] = {NULL};
        dct8_manual_free_n(empty_batch, 0u);

        void* ext_malloc = malloc(32u);
        assert(ext_malloc != NULL);
        memset(ext_malloc, 0xCC, 32u);

        enum { BATCH_MANUAL_N = 600 }; /* > 512 slots/block for 64 B stride -> spans 2 blocks */
        void* batch[BATCH_MANUAL_N + 8];
        size_t pos = 0u;
        batch[pos++] = NULL;
        batch[pos++] = (void*)&stack_word;
        batch[pos++] = ext_malloc;

        for (int i = 0; i < BATCH_MANUAL_N; ++i) {
            void* p = dct8_alloc_slow(tls, h_manual.type_id);
            assert(p != NULL);
            memset(p, (int)(i & 0xFF), 64u);
            batch[pos++] = p;
        }
        /* Interleave chunk header, Tier-3 (64 KiB), and 5 MiB kLargeSpan (+ duplicate idempotency check) */
        uintptr_t hdr_addr = ((uintptr_t)batch[3]) & ~((uintptr_t)DCT8_CHUNK_SIZE - 1u);
        batch[pos++]       = (void*)(hdr_addr + 4096u);
        void* t3           = dct8_alloc_bytes(tls, h_manual.type_id, 65536u, 16u);
        void* big          = dct8_alloc_bytes(tls, h_manual.type_id, 5u * 1024u * 1024u, 16u);
        assert(t3 != NULL && big != NULL);
        batch[pos++] = t3;
        batch[pos++] = ((uint8_t*)big) + (4u * 1024u * 1024u) + 64u;
        batch[pos++] = big; /* duplicate single-object kLargeSpan free must be idempotent */
        batch[pos++] = NULL;

        dct8_heap_stats mid_st;
        dct8_heap_stats_read(heap, &mid_st);
        assert(mid_st.manual_live_bytes == (uint64_t)BATCH_MANUAL_N * 64u + 65536u + (5u * 1024u * 1024u));

        dct8_manual_free_n(batch, pos);
        dct8_heap_stats_read(heap, &mid_st);
        assert(mid_st.manual_live_bytes == 0u);
        assert(((uint8_t*)ext_malloc)[0] == 0xCCu);
        free(ext_malloc);
    }

    dct8_root_free(heap, r);
    dct8_thread_detach(tok);

    dct8_heap_stats st;
    dct8_heap_stats_read(heap, &st);
    assert(st.collections >= 2);
    assert(st.manual_live_bytes == 0);

    dct8_heap_destroy(heap);
    assert(g_c_parcel_dtors == 3);
    printf("C11 jit_abi.h v2 conformance test PASSED!\n");
    return 0;
}
