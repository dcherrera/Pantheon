/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_cuda_devxfer.c
 * @brief  Qwen4 K80 decode: cross-die copies and small uploads ordered on the dies' streams
 *         (`PN_QWEN4_DEV_HANDOFF=1`), so the host thread never waits for a die mid-pass.
 *
 * @status Lever (K80 decode). Off by default.
 * @issues One pass at a time per handle (the serve's model turn).
 * @todo   None
 *
 * WHY. A copy between two dies goes through the host (peer copies between dies of different
 * K80 boards report success and deliver wrong bytes), and today it is blocking: the host syncs
 * the source die, reads, then writes (each blocking host copy also waits for the target die's
 * queued work). A pass's stage hand-offs, PLE shard rows, engram-die embedding / head rows and
 * position uploads each stop the host thread until a die drains, so the next stage's issue (and
 * its GPU work) starts only after. At 1 seat that is most of the ~15 ms per token between
 * segments.
 *
 * HOW. Each copy site (source context, destination buffer) owns a pinned host slot and two
 * events. A copy: the source stream waits until the slot's previous content was consumed
 * (`done`), reads into the slot (async), records `ready`; the destination stream waits on
 * `ready` and writes from the slot (async), records `done`. An upload (host value to a die):
 * the host waits on the slot's `done` (the previous upload from it has run; normally long
 * since), writes the slot, queues the async write, records `done`. Same bytes in the same
 * stream order as the blocking path, so the same bits; only the host stops waiting.
 */
#ifdef USE_CUDA

#include "qwen4exp_cuda_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct pn_qwen4exp_cuda pn_q4c;

#define DX_SLOTS 96

typedef struct {
    fc_cuda_ctx *src_ctx;    /* NULL: an upload */
    fc_cuda_ctx *dst_ctx;
    const fc_buffer *dst;
    void *host;
    size_t cap;
    fc_event *ready;         /* on src_ctx: the slot holds the source's bytes */
    fc_event *done;          /* on dst_ctx: the destination has read the slot */
    int used;
} dx_slot;

struct pn_q4c_dx {
    int on, warned;
    dx_slot s[DX_SLOTS];
    int n;
};

static void slot_free(dx_slot *x) {
    if (x->done && x->used)
        fc_event_sync(x->done);
    fc_event_free(x->ready);
    fc_event_free(x->done);
    if (x->host)
        fc_host_free(x->dst_ctx, x->host);
    memset(x, 0, sizeof(*x));
}

int pn_q4c_dx_init(pn_q4c *g) {
    const char *e = getenv("PN_QWEN4_DEV_HANDOFF");
    if (!(e && e[0] == '1'))
        return 0;
    g->dx = calloc(1, sizeof(*g->dx));
    if (!g->dx)
        return -1;
    g->dx->on = 1;
    return 0;
}

void pn_q4c_dx_free(pn_q4c *g) {
    if (!g || !g->dx)
        return;
    for (int i = 0; i < g->dx->n; i++)
        slot_free(&g->dx->s[i]);
    free(g->dx);
    g->dx = NULL;
}

int pn_qwen4exp_cuda_set_dev_handoff(pn_q4c *g, int on) {
    if (!g)
        return 0;
    pn_q4c_sync_all(g);   /* nothing in flight through either path */
    if (!g->dx && !(g->dx = calloc(1, sizeof(*g->dx))))
        return 0;
    g->dx->on = on != 0;
    return g->dx->on;
}

int pn_q4c_dx_on(const pn_q4c *g) { return g->dx && g->dx->on; }

/* The slot of (src_ctx, dst), at least bytes long, or NULL (the caller takes the blocking path). */
static dx_slot *slot_of(pn_q4c *g, fc_cuda_ctx *src_ctx, fc_cuda_ctx *dst_ctx, const fc_buffer *dst,
                        size_t bytes) {
    struct pn_q4c_dx *D = g->dx;
    dx_slot *x = NULL;
    for (int i = 0; i < D->n && !x; i++)
        if (D->s[i].src_ctx == src_ctx && D->s[i].dst == dst)
            x = &D->s[i];
    if (!x) {
        if (D->n == DX_SLOTS) {
            if (!D->warned++)
                fprintf(stderr, "qwen4exp cuda: device hand-off: %d copy sites in use; the rest "
                        "go through blocking copies\n", DX_SLOTS);
            return NULL;
        }
        x = &D->s[D->n++];
        x->src_ctx = src_ctx;
        x->dst_ctx = dst_ctx;
        x->dst = dst;
        if (!(x->done = fc_event_create_ctx(dst_ctx)) ||
            (src_ctx && !(x->ready = fc_event_create_ctx(src_ctx)))) {
            slot_free(x);
            D->n--;
            return NULL;
        }
    }
    if (x->cap < bytes) {   /* grown once per site in practice: the first pass's size */
        if (x->used)
            fc_event_sync(x->done);
        fc_host_free(x->dst_ctx, x->host);
        x->cap = 0;
        if (!(x->host = fc_host_alloc(dst_ctx, bytes)))
            return NULL;
        x->cap = bytes;
    }
    return x;
}

int pn_q4c_dx_copy(pn_q4c *g, fc_cuda_ctx *src_ctx, fc_buffer *src, fc_cuda_ctx *dst_ctx,
                   fc_buffer *dst, size_t bytes) {
    dx_slot *x = slot_of(g, src_ctx, dst_ctx, dst, bytes);
    if (!x)
        return 1;
    if (x->used && fc_event_wait_ctx(src_ctx, x->done) != 0)
        return -1;
    if (fc_buffer_to_cpu_n_async(src, x->host, bytes) != 0 ||
        fc_event_record_ctx(src_ctx, x->ready) != 0 || fc_event_wait_ctx(dst_ctx, x->ready) != 0 ||
        fc_buffer_from_cpu_n_async(dst, x->host, bytes) != 0 ||
        fc_event_record_ctx(dst_ctx, x->done) != 0)
        return -1;
    x->used = 1;
    return 0;
}

int pn_q4c_dx_upload(pn_q4c *g, fc_cuda_ctx *ctx, fc_buffer *dst, const void *src, size_t bytes) {
    dx_slot *x = slot_of(g, NULL, ctx, dst, bytes);
    if (!x)
        return 1;
    if (x->used && fc_event_sync(x->done) != 0)
        return -1;
    memcpy(x->host, src, bytes);
    if (fc_buffer_from_cpu_n_async(dst, x->host, bytes) != 0 ||
        fc_event_record_ctx(ctx, x->done) != 0)
        return -1;
    x->used = 1;
    return 0;
}

int pn_q4c_upload(pn_q4c *g, fc_cuda_ctx *ctx, fc_buffer *dst, const void *src, size_t bytes) {
    if (pn_q4c_dx_on(g)) {
        const int rc = pn_q4c_dx_upload(g, ctx, dst, src, bytes);
        if (rc <= 0)
            return rc;
    }
    fc_buffer_from_cpu_n(dst, src, bytes);
    return 0;
}

#endif /* USE_CUDA */
