/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_cuda_snapshot.c
 * @brief  Qwen4 K80 sequence snapshots (qwen4exp_snapshot.h): the selected sequence's device
 *         state (pn_qwen4exp_cuda_select) to and from host segments.
 *
 * Checkpoint (RECURRENT), per rank and layer in order: GDN conv + delta-rule state; QSA raw-key
 * ring (slot = pos % compress: later positions overwrite the partial block's keys, so the ring
 * cannot be rebuilt by lowering the position) and, with a Q4 / Q8W KV, the fp16 sink and window
 * ring (slot = pos % 256, same reason; K and V). Then the sequence's PLE input ring on each rank
 * of the PLE stage (slot = pos % FC_PLE_RING_TOKENS, same reason) and the host n-gram context.
 * FULL adds, per QSA layer, K and V rows [0, pos) of every KV head as the cache stores them (the
 * caches are [n_head_kv][cap] rows of pn_qwen4exp_kv_row_bytes) and the pooled keys of the
 * completed blocks. The exchange counters are not state: they only order a rank pair's copies
 * and stay as they are.
 *
 * Host memory: a checkpoint is the GDN state (~63 MiB on Qwen4); a FULL image adds the K / V
 * rows (fp32: 40 KiB a token over both ranks; f16 half, Q8_0 / Q8W 17/64 of that), held only
 * while it is exported or restored.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifdef USE_CUDA

#include <stdio.h>
#include <string.h>

#include "qwen4exp_cuda_internal.h"
#include "qwen4exp_forward_cuda.h"

typedef struct pn_qwen4exp_cuda pn_q4c;

/* Forward kind 2 (K80), the dims and split every segment size depends on. cap is not in it: rows
 * are copied per head and re-laid at the destination's cap. */
uint64_t pn_qwen4exp_cuda_layout(const pn_qwen4exp_cuda *g) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    int f[16 + 2 * PN_Q4C_MAX_STAGES];
    int n = 0;
    f[n++] = 2;
    f[n++] = hp->n_layer;
    f[n++] = hp->n_embd;
    f[n++] = hp->hc_count;
    f[n++] = hp->head_dim_k;
    f[n++] = hp->idx_head_dim;
    f[n++] = hp->compress_ratio;
    f[n++] = hp->ssm_state;
    f[n++] = g->idx_f16;
    f[n++] = g->kv_type;
    f[n++] = g->kv_sink;
    f[n++] = g->kv_win;
    f[n++] = g->n_rank;
    f[n++] = g->n_stage;
    f[n++] = g->loc.n_head_kv;
    f[n++] = g->loc.nv;
    f[n++] = g->loc.conv;
    for (int s = 0; s <= g->n_stage; s++)
        f[n++] = g->layer_lo[s];
    return pn_qwen4exp_snap_layout_key(f, n);
}

static void sync_dies(pn_q4c *g) {
    for (int s = 0; s < g->n_stage; s++)
        for (int p = 0; p < g->n_rank; p++)
            fc_sync_ctx(g->die[s][p].ctx);
}

/* Bytes [off, off + n) of a device buffer to dst (host) or from src (host). 0 or -1. */
static int span_io(fc_buffer *b, size_t off, size_t n, void *dst, const void *src) {
    if (!n)
        return 0;
    if (!b || off + n > fc_buffer_size(b))
        return -1;
    fc_buffer *v = off ? fc_buffer_offset_view(b, off) : b;
    if (!v)
        return -1;
    /* queued on the die's stream (the caller syncs the dies); blocking where async is unavailable */
    if (dst) {
        if (fc_buffer_to_cpu_n_async(v, dst, n) != 0)
            fc_buffer_to_cpu_n(v, dst, n);
    } else if (fc_buffer_from_cpu_n_async(v, src, n) != 0) {
        fc_buffer_from_cpu_n(v, src, n);
    }
    if (off)
        fc_buffer_free_view(v);
    return 0;
}

/* Append bytes [off, off + n) of b as a segment. */
static int take_span(pn_qwen4exp_snap *snap, fc_buffer *b, size_t off, size_t n) {
    void *at = pn_qwen4exp_snap_reserve(snap, n);
    return at ? span_io(b, off, n, at, NULL) : -1;
}

/* Write the next segment (exactly n bytes) to bytes [off, off + n) of b. */
static int put_span(pn_qwen4exp_snap_reader *r, fc_buffer *b, size_t off, size_t n) {
    const void *src = pn_qwen4exp_snap_next(r, n);
    return src ? span_io(b, off, n, NULL, src) : -1;
}

/* One pass over every segment in order: take (snap), put (r), or neither: count the bytes a take
 * stores (each segment an 8-byte size, then its bytes), so the snapshot is sized once, exactly. */
typedef struct {
    pn_qwen4exp_snap *snap;
    pn_qwen4exp_snap_reader *r;
    size_t count;
} walk;

static int seg(walk *w, fc_buffer *b, size_t off, size_t n) {
    if (w->snap)
        return take_span(w->snap, b, off, n);
    if (w->r)
        return put_span(w->r, b, off, n);
    w->count += sizeof(uint64_t) + n;
    return 0;
}

/* K / V rows [0, pos) of every head of one QSA layer state, then its completed blocks' pooled keys. */
static int walk_rows(pn_q4c *g, walk *w, pn_q4c_layer_state *st, int pos) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const size_t row = pn_qwen4exp_kv_row_bytes(g->kv_type, hp->head_dim_k);
    const size_t ie = g->idx_f16 ? 2 : sizeof(float);
    int rc = 0;
    for (int h = 0; rc == 0 && h < g->loc.n_head_kv; h++) {
        const size_t off = (size_t)h * (size_t)g->cap * row;
        rc = seg(w, st->k_cache, off, (size_t)pos * row) | seg(w, st->v_cache, off, (size_t)pos * row);
    }
    return rc ? rc : seg(w, st->pool, 0, (size_t)(pos / hp->compress_ratio) *
                                          (size_t)hp->idx_head_dim * ie);
}

static int walk_state(pn_q4c *g, walk *w, int full, int pos) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    int rc = 0;
    for (int p = 0; rc == 0 && p < g->n_rank; p++)
        for (int il = 0; rc == 0 && il < hp->n_layer; il++) {
            pn_q4c_layer_state *st = &g->sq->st[p][il];
            if (hp->is_recurrent[il]) {
                rc = seg(w, st->conv_state, 0, fc_buffer_size(st->conv_state)) |
                     seg(w, st->ssm_state, 0, fc_buffer_size(st->ssm_state));
                continue;
            }
            rc = seg(w, st->raw_ring, 0, fc_buffer_size(st->raw_ring));
            if (rc == 0 && pn_qwen4exp_kv_shadowed(g->kv_type))   /* the fp16 sink + window ring */
                rc = seg(w, st->k_sink, 0, fc_buffer_size(st->k_sink)) |
                     seg(w, st->v_sink, 0, fc_buffer_size(st->v_sink)) |
                     seg(w, st->k_win, 0, fc_buffer_size(st->k_win)) |
                     seg(w, st->v_win, 0, fc_buffer_size(st->v_win));
            if (rc == 0 && full)
                rc = walk_rows(g, w, st, pos);
        }
    for (int p = 0; rc == 0 && p < g->n_rank; p++)
        if (g->sq->ring[p])
            rc = seg(w, g->sq->ring[p], 0, fc_buffer_size(g->sq->ring[p]));
    return rc;
}

/* Fill snap (empty) with the selected sequence's state: sized once, every die's copies queued,
 * then one sync of the dies before anything reads or frees the bytes. 0 or -1. */
static int take(pn_q4c *g, pn_qwen4exp_snap *snap, int full) {
    walk size = { NULL, NULL, sizeof(uint64_t) + sizeof(g->sq->ple_ctx) };
    (void)walk_state(g, &size, full, g->sq->n);
    sync_dies(g);
    walk w = { snap, NULL, 0 };
    int rc = pn_qwen4exp_snap_expect(snap, size.count) != 0 ? -1 : walk_state(g, &w, full, g->sq->n);
    sync_dies(g);
    if (rc == 0)
        rc = pn_qwen4exp_snap_append(snap, &g->sq->ple_ctx, sizeof(g->sq->ple_ctx));
    if (rc != 0)
        fprintf(stderr, "qwen4exp cuda: snapshot failed (host memory or a device copy)\n");
    return rc;
}

pn_qwen4exp_snap *pn_qwen4exp_cuda_snapshot(pn_qwen4exp_cuda *g, pn_qwen4exp_snap_kind kind) {
    if (!g || g->sq->broken || pn_q4c_pipe_refuse(g, "snapshot"))
        return NULL;
    pn_qwen4exp_snap *snap = pn_qwen4exp_snap_new(kind, g->sq->n, pn_qwen4exp_cuda_layout(g));
    if (snap && take(g, snap, kind == PN_QWEN4EXP_SNAP_FULL) != 0) {
        pn_qwen4exp_snap_free(snap);
        snap = NULL;
    }
    return snap;
}

static void *pinned_alloc(void *ud, size_t bytes) { return fc_host_alloc(ud, bytes); }

static void pinned_free(void *ud, void *p) { fc_host_free(ud, p); }

int pn_qwen4exp_cuda_checkpoint(pn_qwen4exp_cuda *g, pn_qwen4exp_snap **into) {
    if (!g || !into || g->sq->broken || pn_q4c_pipe_refuse(g, "checkpoint"))
        return -1;
    const uint64_t layout = pn_qwen4exp_cuda_layout(g);
    if (*into)
        pn_qwen4exp_snap_rewind(*into, PN_QWEN4EXP_SNAP_RECURRENT, g->sq->n, layout);
    else if (!(*into = pn_qwen4exp_snap_new(PN_QWEN4EXP_SNAP_RECURRENT, g->sq->n, layout)))
        return -1;
    g->snap_mem = (pn_qwen4exp_snap_mem){ pinned_alloc, pinned_free, g->die[0][0].ctx };
    pn_qwen4exp_snap_set_mem(*into, &g->snap_mem);
    if (take(g, *into, 0) == 0)
        return 0;
    pn_qwen4exp_snap_free(*into);
    *into = NULL;
    return -1;
}

int pn_qwen4exp_cuda_restore(pn_qwen4exp_cuda *g, const pn_qwen4exp_snap *snap) {
    if (pn_q4c_pipe_refuse(g, "restore"))
        return -1;
    const int pos = pn_qwen4exp_snap_pos(snap);
    const int full = pn_qwen4exp_snap_kind_of(snap) == PN_QWEN4EXP_SNAP_FULL;
    if (!g || !snap || pn_qwen4exp_snap_layout(snap) != pn_qwen4exp_cuda_layout(g) || pos < 0 ||
        pos > g->cap || (!full && (g->sq->broken || pos > g->sq->n))) {
        fprintf(stderr, "qwen4exp cuda: restore: snapshot does not fit this sequence (pos %d, at "
                "%d)\n", pos, g ? g->sq->n : -1);
        return -1;
    }
    /* A full image starts from a clean sequence (zeroed state, exchange counters in step). */
    if (full && pn_qwen4exp_cuda_reset(g) != 0)
        return -1;
    sync_dies(g);
    pn_qwen4exp_snap_reader r;
    pn_qwen4exp_snap_read_begin(&r, snap);
    walk w = { NULL, &r, 0 };
    const void *ctx = NULL;
    int rc = walk_state(g, &w, full, pos);
    if (rc == 0)
        ctx = pn_qwen4exp_snap_next(&r, sizeof(g->sq->ple_ctx));
    sync_dies(g);
    if (rc != 0 || !ctx || !pn_qwen4exp_snap_read_done(&r)) {
        fprintf(stderr, "qwen4exp cuda: restore: snapshot segments do not match; the sequence is "
                "broken until a reset\n");
        g->sq->broken = 1;
        return -1;
    }
    memcpy(&g->sq->ple_ctx, ctx, sizeof(g->sq->ple_ctx));
    g->sq->n = pos;
    /* The MTP head's state is not in a snapshot: its slots below pos are this sequence's own on a
     * checkpoint (stale after a full image), the residual of pos - 1 is lost. Only its drafts'
     * acceptance depends on either. */
    if (g->mtp) {
        g->sq->mtp_n = pos;
        g->sq->mtp_off = 0;
        g->sq->mtp_end = 0;
        g->sq->mtp_q = 0;
        memset(g->sq->mtp_h, 0, (size_t)g->m->hp.hc_count * (size_t)g->m->hp.n_embd * sizeof(float));
    }
    return 0;
}

#endif /* USE_CUDA */
