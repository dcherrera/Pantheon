/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_cuda_mtp.c
 * @brief  Qwen4 K80 forward: the MTP block as a draft head (spec §2.8, qwen4/mtp_positions.md).
 *
 * The block runs as one more stage after the trunk (die[n_stage][*], layer index n_layer): on the
 * engram dies when there are n_rank of them (with side they hold token_embd and the lm_head, so
 * the head shares both, and they have the room), else on the last stage's dies. A rank pair splits
 * it as a trunk layer (qwen4exp_cuda_tp.c); the input projection, enorm / hnorm and the head mixer
 * are whole on each rank.
 *
 * A pass of n rows, each row a sequence's head slot q with (token, h): e = token_embd[token],
 * X_s = eh_proj [enorm(e) | hnorm_s(h_s)] per stream, the decoder layer (HC_attn, QSA with the
 * block's own KV and indexer, HC_ffn, MoE), the head mixer (whose fused combine leaves h_out, the
 * next draft step's h), and for draft rows the shared lm_head and the greedy token. The stateful
 * phases go row by row at each row's slot (qwen4exp_cuda_slots.c), so one pass carries several
 * sequences and several slots of one.
 *
 * History: slot q = (token q, trunk h of q - 1), h of -1 = 0; pushed rows wait for the next draft:
 * up to PN_Q4C_MTP_QUEUE run ahead of its first row in the same pass, more (up to PN_Q4C_MTP_BACKLOG,
 * the plain steps between drafts) catch up just before it in passes of their own. Drafts: step 0 =
 * (seed, h of the last committed token) at the sequence's position, step i = (draft i, h_out of step
 * i - 1) one slot on. Draft slots are rewritten by the next catch-up; the indexer's raw-key ring (slot =
 * position % compress_ratio), which drafts past the first would wrap over kept slots, is saved
 * after the first pass and put back after the last.
 *
 * Numerics are the K80 kernels' (not bit-matched to the CPU block): a draft only decides how many
 * verify rows a cycle carries, never a token.
 *
 * @status None
 * @issues The head's state is not in a sequence snapshot (qwen4exp_cuda_snapshot.c restores its
 *         position only).
 * @todo   None
 */
#ifdef USE_CUDA

#include "qwen4exp_forward_cuda.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../formats/gguf_dequant.h"
#include "qwen4exp_cuda_internal.h"

typedef struct pn_qwen4exp_cuda pn_q4c;

#define MTP_PAD ((uint64_t)192 << 20)   /* scratch sized for g->rows, the front's rows, slack */

static size_t hcd_floats(const pn_q4c *g) {
    return (size_t)g->m->hp.hc_count * (size_t)g->m->hp.n_embd;
}

static size_t raw_bytes(const pn_q4c *g) {
    return (size_t)g->m->hp.compress_ratio * (size_t)g->m->hp.idx_head_dim *
           (g->idx_f16 ? 2 : sizeof(float));
}

static uint64_t tensor_bytes(const pn_qwen4exp_tensor *t) {
    if (!t->data || t->n_dims < 1)
        return 0;
    uint64_t rows = 1;
    for (int d = 1; d < t->n_dims; d++)
        rows *= t->ne[d];
    return (uint64_t)pn_gguf_type_size(t->type, (size_t)t->ne[0]) * rows;
}

/* Does the MTP stage sit on the engram dies (shard p = rank p)? */
static int on_shards(const pn_q4c *g) {
    if (!g->side || g->n_shard != g->n_rank)
        return 0;
    for (int i = 0; i < g->n_shard; i++)
        if (!g->shard[i].own_ctx)
            return 0;
    return 1;
}

uint64_t pn_q4c_mtp_bytes(const pn_q4c *g, int i) {
    (void)i;
    if (!g->mtp || !on_shards(g))
        return 0;
    const pn_qwen4exp_layer *l = &g->m->mtp;
    const pn_qwen4exp_tensor *all[] = {
        &l->attn_q, &l->attn_k, &l->attn_v, &l->attn_qkv, &l->attn_output, &l->idx_q_proj,
        &l->idx_k_proj, &l->ffn_gate_inp, &l->ffn_gate_up_exps, &l->ffn_gate_exps, &l->ffn_up_exps,
        &l->ffn_down_exps, &l->ffn_gate_shexp, &l->ffn_up_shexp, &l->ffn_down_shexp };
    const pn_qwen4exp_tensor *whole[] = {
        &l->hc_attn_norm, &l->hc_attn_up, &l->hc_attn_down_inject, &l->hc_attn_down,
        &l->hc_attn_inject, &l->hc_ffn_norm, &l->hc_ffn_up, &l->hc_ffn_down_inject, &l->hc_ffn_down,
        &l->hc_ffn_inject, &l->hc_head_norm, &l->hc_head_down, &l->hc_head_up, &l->eh_proj };
    uint64_t split = 0, b = 0;
    for (size_t k = 0; k < sizeof(all) / sizeof(all[0]); k++)
        split += tensor_bytes(all[k]);
    for (size_t k = 0; k < sizeof(whole) / sizeof(whole[0]); k++)
        b += tensor_bytes(whole[k]);
    /* Q8_0 repacks to fc's 288-B or 272-B super-blocks (about 1.06x the file's 272 / 256) */
    return (split / (uint64_t)g->n_rank + b) * 9 / 8 + MTP_PAD;
}

int pn_q4c_mtp_dies(pn_q4c *g) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const int ms = g->n_stage, last = g->n_stage - 1;
    if (ms >= PN_Q4C_MAX_STAGES || hp->n_layer + 1 > PN_QWEN4EXP_MAX_LAYERS ||
        hp->is_recurrent[hp->n_layer]) {
        fprintf(stderr, "qwen4exp cuda: MTP: no stage slot left, or the block is not sparse "
                "attention\n");
        return -1;
    }
    const int shards = on_shards(g);
    for (int p = 0; p < g->n_rank; p++) {
        pn_q4c_die *dv = &g->die[ms][p];
        dv->ctx = shards ? g->shard[p].ctx : g->die[last][p].ctx;
        dv->device = shards ? g->shard[p].device : g->die[last][p].device;
    }
    g->layer_lo[ms + 1] = hp->n_layer + 1;
    if (g->n_rank == 2)
        fprintf(stderr, "qwen4exp cuda: MTP head on devices %d, %d (%s)\n", g->die[ms][0].device,
                g->die[ms][1].device, shards ? "the engram dies" : "the last stage's dies");
    else
        fprintf(stderr, "qwen4exp cuda: MTP head on device %d (the last stage's die)\n",
                g->die[ms][0].device);
    return 0;
}

int pn_q4c_mtp_upload(pn_q4c *g) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const size_t F = sizeof(float), e = (size_t)hp->n_embd, hcd = hcd_floats(g);
    const size_t rows = (size_t)g->rows;
    if (pn_q4c_mtp_weights_upload(g) != 0)
        return -1;
    g->mtp_host = calloc(rows * hcd, F);
    g->mtp_hbuf = calloc(rows * hcd, F);
    int rc = g->mtp_host && g->mtp_hbuf ? 0 : -1;
    for (int p = 0; rc == 0 && p < g->n_rank; p++) {
        pn_q4c_die *dv = &g->die[g->n_stage][p];
        const size_t mark = pn_q4c_ledger_mark(dv->ctx);
        dv->mtp_en = fc_buffer_alloc_ctx(dv->ctx, rows * e * F);
        dv->mtp_hin = fc_buffer_alloc_ctx(dv->ctx, rows * hcd * F);
        dv->mtp_hn = fc_buffer_alloc_ctx(dv->ctx, rows * hcd * F);
        dv->mtp_cat = fc_buffer_alloc_ctx(dv->ctx, rows * hcd * 2 * F);
        dv->vraw = fc_buffer_alloc_ctx(dv->ctx, (size_t)PN_Q4C_MAX_SEQ * raw_bytes(g));
        if (!dv->mtp_en || !dv->mtp_hin || !dv->mtp_hn || !dv->mtp_cat || !dv->vraw)
            rc = -1;
        pn_q4c_ledger_add(g, dv->ctx, PN_Q4C_MEM_SCRATCH, mark);
    }
    if (rc != 0)
        fprintf(stderr, "qwen4exp cuda: MTP front buffers do not fit\n");
    return rc;
}

void pn_q4c_mtp_free(pn_q4c *g) {
    if (!g->mtp)
        return;
    pn_q4c_mtp_weights_free(g);
    free(g->mtp_host);
    free(g->mtp_hbuf);
    g->mtp_host = g->mtp_hbuf = NULL;
}

int pn_qwen4exp_cuda_has_mtp(const pn_qwen4exp_cuda *g) { return g && g->mtp; }

/* e rows of n tokens into every MTP rank's mtp_en: one row gather where token_embd lives. */
static int mtp_embed(pn_q4c *g, const uint32_t *tokens, int n) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const size_t eb = (size_t)n * (size_t)hp->n_embd * sizeof(float);
    pn_q4c_die *d0 = &g->die[g->n_stage][0];
    fc_cuda_ctx *c = g->side ? g->shard[0].ctx : g->die[0][0].ctx;
    fc_buffer *embd = g->side ? g->shard[0].embd : g->embd;
    fc_buffer *tok = g->side ? g->shard[0].tok : g->die[0][0].sc.tok;
    fc_buffer *mask = g->side ? g->shard[0].mask1 : g->die[0][0].sc.mask1;
    fc_buffer *e = c == d0->ctx ? d0->mtp_en : g->side ? g->shard[0].e : g->die[0][0].sc.e;
    uint64_t *id = (uint64_t *)g->xfer_host;
    for (int t = 0; t < n; t++)
        id[t] = tokens[t];
    fc_buffer_from_cpu_n(tok, id, (size_t)n * sizeof(uint64_t));
    if (fc_ple_gather_q80_ctx(c, embd, tok, e, mask, n, 1, hp->n_embd, 0,
                              (unsigned long long)hp->n_vocab) != 0)
        return -1;
    for (int p = 0; p < g->n_rank; p++) {
        pn_q4c_die *dv = &g->die[g->n_stage][p];
        if ((dv->ctx != c || e != dv->mtp_en) && pn_q4c_xfer(g, c, e, dv->ctx, dv->mtp_en, eb) != 0)
            return -1;
    }
    return 0;
}

/* The rows' top k pairs over the last nd rows of the head mixer's output m: ids / vals [nd][k],
 * full-vocabulary ids, values descending, ties by ascending id (k = 1: the greedy token). Each
 * vocabulary part's top k (on its die), merged on the host. */
static int mtp_topk(pn_q4c *g, int n, int nd, int k, int *ids, float *vals) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const int ms = g->n_stage;
    const size_t mo = (size_t)(n - nd) * (size_t)hp->n_embd * sizeof(float);
    static int idx[FC_PLE_MAX_SHARDS][PN_Q4C_MAX_SEQ * PN_QWEN4EXP_CUDA_MTP_PAIRS];
    static float val[FC_PLE_MAX_SHARDS][PN_Q4C_MAX_SEQ * PN_QWEN4EXP_CUDA_MTP_PAIRS];
    int v0[FC_PLE_MAX_SHARDS];
    const int parts = g->side ? g->n_shard : g->n_rank;
    if (k < 1 || k > PN_QWEN4EXP_CUDA_MTP_PAIRS || nd > PN_Q4C_MAX_SEQ || parts > FC_PLE_MAX_SHARDS)
        return -1;
    for (int i = 0; i < parts; i++) {
        pn_q4c_die *dv = &g->die[ms][g->side ? 0 : i];
        fc_cuda_ctx *c = g->side ? g->shard[i].ctx : dv->ctx;
        const pn_q4c_weight *w = g->side ? &g->shard[i].lm_head : &g->lm_head[i];
        fc_buffer *lg = g->side ? g->shard[i].slot_logits : dv->slot_logits;
        v0[i] = g->side ? g->shard[i].vocab_begin : i * g->loc.vocab;
        const int vn = g->side ? g->shard[i].vocab_end - v0[i] : g->loc.vocab;
        fc_buffer *m = NULL;
        if (g->side && on_shards(g))   /* rank i's head output is on shard i's die */
            m = fc_buffer_offset_view(g->die[ms][i].sc.m, mo);
        else if (g->side) {            /* the head output through the host to the shard */
            fc_sync_ctx(dv->ctx);
            fc_buffer_to_cpu_n(dv->sc.m, g->xfer_host, mo + (size_t)nd * hp->n_embd * sizeof(float));
            fc_buffer_from_cpu_n(g->shard[i].slot_m, (const char *)g->xfer_host + mo,
                                 (size_t)nd * hp->n_embd * sizeof(float));
        } else
            m = fc_buffer_offset_view(dv->sc.m, mo);
        fc_buffer *x = m ? m : g->shard[i].slot_m;
        const int rc = x ? pn_q4c_matvec_n(c, w, x, lg, nd) : -1;
        fc_buffer_free_view(m);
        if (rc != 0 || fc_topk_logits_slots_ctx(c, lg, nd, vn, k, idx[i], val[i]) != 0)
            return -1;
    }
    for (int t = 0; t < nd; t++) {   /* merge the parts' descending lists */
        int at[FC_PLE_MAX_SHARDS] = { 0 };
        for (int j = 0; j < k; j++) {
            int b = -1;
            for (int i = 0; i < parts; i++) {
                if (at[i] >= k)
                    continue;
                const float v = val[i][t * k + at[i]];
                const int id = v0[i] + idx[i][t * k + at[i]];
                if (b < 0 || v > val[b][t * k + at[b]] ||
                    (v == val[b][t * k + at[b]] && id < v0[b] + idx[b][t * k + at[b]]))
                    b = i;
            }
            ids[t * k + j] = v0[b] + idx[b][t * k + at[b]];
            vals[t * k + j] = val[b][t * k + at[b]];
            at[b]++;
        }
    }
    return 0;
}

/* PN_Q4_MTP_RED=pipe (read once, gates only): a prefill-kernel history pass keeps the caller's row_seq /
 * row_pos (the bug a pipelined step's backlog catch-up hit), so the backlog check must fail. 1 on,
 * else 0. */
static int pipe_red(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("PN_Q4_MTP_RED");
        on = v && strcmp(v, "pipe") == 0;
        if (on)
            fprintf(stderr, "qwen4exp cuda: RED PN_Q4_MTP_RED=pipe (gates only)\n");
    }
    return on;
}

/* One MTP pass of n rows (row t: sequence seqs[t], slot pos[t], token tokens[t], its h input row
 * already in every rank's mtp_hin row t). The last nd rows are drafts: their top k pairs into ids /
 * vals [nd][k] and their h_out into mtp_hin rows 0 .. nd - 1 for the next pass. prefill: every row
 * is one sequence's at consecutive slots from pos[0], run with the prefill kernels (as a trunk
 * prefill pass, not row by row). 0 or -1. */
static int mtp_pass(pn_q4c *g, const int *seqs, const int *pos, const uint32_t *tokens, int n,
                    int nd, int k, int *ids, float *vals, int prefill) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const int ms = g->n_stage, hc = hp->hc_count;
    const size_t F = sizeof(float), e = (size_t)hp->n_embd, hcd = hcd_floats(g);
    int cur = 0, rc = 0;
    pn_q4c_seq *sq = g->sq;
    const int *row_seq = g->row_seq, *row_pos = g->row_pos;
    if (pn_q4c_slot_buffers(g) != 0)
        return -1;
    if (prefill) {   /* the trunk's prefill path on the sequence's own state (a pipelined step's
                      * finished group may still be in row_seq: the layers would take it per row) */
        g->sq = &g->seq[seqs[0]];
        if (!pipe_red()) {
            g->row_seq = NULL;
            g->row_pos = NULL;
        }
    } else {
        g->row_seq = seqs;
        g->row_pos = pos;
    }
    for (int p = 0; p < g->n_rank; p++)
        fc_buffer_from_cpu_n(g->die[ms][p].slot_pos, pos, (size_t)n * sizeof(int));
    if (mtp_embed(g, tokens, n) != 0)
        rc = -1;
    for (int p = 0; rc == 0 && p < g->n_rank; p++) {
        pn_q4c_die *dv = &g->die[ms][p];
        fc_cuda_ctx *c = dv->ctx;
        fc_rms_norm_nx_ctx(c, dv->mtp_en, g->mtp_enorm[p], dv->mtp_en, hp->n_embd, hp->rms_eps, n);
        fc_rms_norm_nx_ctx(c, dv->mtp_hin, NULL, dv->mtp_hn, hp->n_embd, hp->rms_eps, n * hc);
        fc_mul_ctx(c, dv->mtp_hn, g->mtp_hnorm[p], dv->mtp_hn, (int)((size_t)n * hcd));
        for (int s = 0; rc == 0 && s < hc; s++)   /* [enorm(e) | hnorm_s(h_s)] per stream */
            rc = fc_buffer_copy_2d_async(dv->mtp_cat, (size_t)s * 2 * e * F, hcd * 2 * F, dv->mtp_en,
                                         0, e * F, e * F, (size_t)n, c);
        if (rc == 0)
            rc = fc_buffer_copy_2d_async(dv->mtp_cat, e * F, 2 * e * F, dv->mtp_hn, 0, e * F, e * F,
                                         (size_t)n * (size_t)hc, c);
        if (rc == 0)
            rc = pn_q4c_matvec_n(c, &g->mtp_eh[p], dv->mtp_cat, dv->sc.X[0], n * hc);
    }
    if (rc == 0)
        rc = pn_q4c_layer_run(g, hp->n_layer, &cur, 0, pos[0], n);
    for (int p = 0; rc == 0 && p < g->n_rank; p++) {
        pn_q4c_die *dv = &g->die[ms][p];
        rc = pn_q4c_mix(g, dv, &g->mtp_head[p], cur, dv->sc.inject[1], NULL, n);
    }
    if (rc == 0 && nd > 0) {
        rc = mtp_topk(g, n, nd, k, ids, vals);
        for (int p = 0; rc == 0 && p < g->n_rank; p++) {   /* the next draft step's h */
            pn_q4c_die *dv = &g->die[ms][p];
            fc_buffer_copy_d2d_ctx(dv->ctx, dv->mtp_hin, 0, dv->sc.X[1 - cur],
                                   (size_t)(n - nd) * hcd * F, (size_t)nd * hcd * F);
        }
    }
    g->row_seq = row_seq;
    g->row_pos = row_pos;
    g->sq = sq;
    if (rc != 0) {
        pn_q4c_sync_all(g);
        fprintf(stderr, "qwen4exp cuda: MTP pass of %d rows failed\n", n);
    }
    return rc;
}

/* Upload n h rows (host, [n][hcd]) into every MTP rank's mtp_hin from row at. */
/* PN_Q4_MTP_RED=hist (read once, gates only): a chunked history pass or a catch-up feeds its rows
 * the h one row late (row t gets h_t, not h_{t-1}), so the drafts must leave the CPU block's. 1 on,
 * else 0. */
static int hist_red(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("PN_Q4_MTP_RED");
        on = v && strcmp(v, "hist") == 0;
        if (on)
            fprintf(stderr, "qwen4exp cuda: RED PN_Q4_MTP_RED=hist (gates only)\n");
    }
    return on;
}

static void hin_upload(pn_q4c *g, const float *h, int at, int n) {
    const size_t hb = hcd_floats(g) * sizeof(float);
    for (int p = 0; p < g->n_rank; p++) {
        fc_buffer *v = fc_buffer_offset_view(g->die[g->n_stage][p].mtp_hin, (size_t)at * hb);
        if (v)
            fc_buffer_from_cpu_n(v, h, (size_t)n * hb);
        fc_buffer_free_view(v);
    }
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

/* A history pass of rows rows that began at t0 (host wall up to its last launch; the next sync pays
 * the rest, so the pass is synced here to book its whole cost). */
static void hist_book(pn_q4c *g, int rows, double t0) {
    for (int p = 0; p < g->n_rank; p++)
        fc_sync_ctx(g->die[g->n_stage][p].ctx);
    g->mtp_hist_ms += now_ms() - t0;
    g->mtp_hist_rows += rows;
    g->mtp_hist_passes++;
}

void pn_qwen4exp_cuda_mtp_hist_stats(const pn_qwen4exp_cuda *g, long *rows, long *passes,
                                     long *skipped, double *ms) {
    if (rows)
        *rows = g ? g->mtp_hist_rows : 0;
    if (passes)
        *passes = g ? g->mtp_hist_passes : 0;
    if (skipped)
        *skipped = g ? g->mtp_hist_skipped : 0;
    if (ms)
        *ms = g ? g->mtp_hist_ms : 0.0;
}

void pn_qwen4exp_cuda_set_mtp_hist(pn_qwen4exp_cuda *g, int window, int slot_rows) {
    if (!g)
        return;
    g->mtp_win = window > 0 ? window : 0;
    g->mtp_slot_hist = slot_rows ? 1 : 0;
}

void pn_qwen4exp_cuda_mtp_prefill_end(pn_qwen4exp_cuda *g, int seq, int end) {
    if (g && seq >= 0 && seq < g->n_seq)
        g->seq[seq].mtp_end = end;
}

int pn_q4c_mtp_window(pn_q4c *g, int n) {
    pn_q4c_seq *q = g->sq;
    if (!g->mtp)
        return q->n + n;
    const int end = q->mtp_end > q->n + n ? q->mtp_end : q->n + n;
    const int fed = q->mtp_off + q->mtp_n + q->mtp_q;
    if (q->mtp_end <= q->n + n)
        q->mtp_end = 0;
    int from = g->mtp_win > 0 ? end - g->mtp_win : 0;
    if (from <= fed && fed == q->n)   /* the head keeps up: every row of the call joins */
        return q->n;
    if (from < q->n)                  /* a head left behind (an aborted prefill) starts over here */
        from = q->n;
    if (from >= q->n + n)             /* the window starts in a later call */
        return q->n + n;
    /* the head starts over at the window, as if the sequence began there: its slots from 0, the h
     * before its first row zero, the indexer's open block empty (its KV and pooled keys are read
     * only below the slot, all of which the window writes) */
    const size_t rb = raw_bytes(g);
    char zero[4096];
    memset(zero, 0, sizeof(zero));
    for (int p = 0; p < g->n_rank; p++)
        for (size_t at = 0; at < rb; at += sizeof(zero)) {
            fc_buffer *v = fc_buffer_offset_view(q->st[p][g->m->hp.n_layer].raw_ring, at);
            if (v)
                fc_buffer_from_cpu_n(v, zero, rb - at < sizeof(zero) ? rb - at : sizeof(zero));
            fc_buffer_free_view(v);
        }
    g->mtp_hist_skipped += from - fed;
    q->mtp_q = 0;
    q->mtp_n = 0;
    q->mtp_off = from;
    memset(q->mtp_h, 0, hcd_floats(g) * sizeof(float));
    return from;
}

/* Sequence seq's held-back rows as passes of their own (consecutive slots, the prefill kernels). 0 or
 * -1 (the sequence's head is then out of step: its caller breaks it). */
static int mtp_catch_up(pn_q4c *g, int seq) {
    pn_q4c_seq *q = &g->seq[seq];
    const size_t hcd = hcd_floats(g);
    int seqs[PN_QWEN4EXP_CUDA_CHUNK], pos[PN_QWEN4EXP_CUDA_CHUNK];
    const int step = g->rows < PN_QWEN4EXP_CUDA_CHUNK ? g->rows : PN_QWEN4EXP_CUDA_CHUNK;
    for (int off = 0; off < q->mtp_q; off += step) {
        const int c = q->mtp_q - off < step ? q->mtp_q - off : step;
        for (int j = 0; j < c; j++) {
            seqs[j] = seq;
            pos[j] = q->mtp_n + j;
        }
        const double t0 = now_ms();
        hin_upload(g, q->mtp_qh + (size_t)(off + hist_red()) * hcd, 0, c - hist_red());
        if (mtp_pass(g, seqs, pos, q->mtp_qtok + off, c, 0, 0, NULL, NULL, !g->mtp_slot_hist) != 0)
            return -1;
        hist_book(g, c, t0);
        q->mtp_n += c;
    }
    q->mtp_q = 0;
    return 0;
}

/* Every sequence's held-back rows (no drafts). 0 or -1. */
static int mtp_flush_all(pn_q4c *g) {
    for (int i = 0; i < g->n_seq; i++)
        if (g->seq[i].mtp_q > 0 && mtp_catch_up(g, i) != 0)
            return -1;
    return 0;
}

/* Sequence seq committed n tokens with their trunk residuals h [n][hcd] (host): a few are held back
 * for the next draft (a full backlog catches up first); more than a queue run now, after it. */
static int take_one(pn_q4c *g, int seq, const uint32_t *tokens, const float *h, int n) {
    pn_q4c_seq *q = &g->seq[seq];
    const size_t hcd = hcd_floats(g), hb = hcd * sizeof(float);
    if (q->mtp_off + q->mtp_n + q->mtp_q + n > g->cap) {
        fprintf(stderr, "qwen4exp cuda: MTP history past the cap\n");
        return -1;
    }
    if (q->mtp_q > 0 && (q->mtp_q + n > PN_Q4C_MTP_BACKLOG || n > PN_Q4C_MTP_QUEUE) &&
        mtp_catch_up(g, seq) != 0)
        return -1;
    if (n <= PN_Q4C_MTP_QUEUE) {   /* wait for the next draft */
        for (int j = 0; j < n; j++) {
            q->mtp_qtok[q->mtp_q] = tokens[j];
            memcpy(q->mtp_qh + (size_t)q->mtp_q * hcd, j == 0 ? q->mtp_h : h + (size_t)(j - 1) * hcd,
                   hb);
            q->mtp_q++;
        }
        memcpy(q->mtp_h, h + (size_t)(n - 1) * hcd, hb);
        return 0;
    }
    int seqs[PN_QWEN4EXP_CUDA_CHUNK], pos[PN_QWEN4EXP_CUDA_CHUNK];
    const int step = g->rows < PN_QWEN4EXP_CUDA_CHUNK ? g->rows : PN_QWEN4EXP_CUDA_CHUNK;
    for (int off = 0; off < n; off += step) {
        const int c = n - off < step ? n - off : step;
        for (int j = 0; j < c; j++) {
            seqs[j] = seq;
            pos[j] = q->mtp_n + j;
        }
        const double t0 = now_ms();
        hin_upload(g, q->mtp_h, 0, 1);   /* row 0: the h before this pass's first token */
        if (c > 1)
            hin_upload(g, h + (size_t)(off + hist_red()) * hcd, 1, c - 1);
        if (mtp_pass(g, seqs, pos, tokens + off, c, 0, 0, NULL, NULL, !g->mtp_slot_hist) != 0)
            return -1;
        hist_book(g, c, t0);
        q->mtp_n += c;
        memcpy(q->mtp_h, h + (size_t)(off + c - 1) * hcd, hb);
    }
    return 0;
}

int pn_q4c_mtp_take_seq(pn_q4c *g, int seq, const uint32_t *tokens, const float *h, int n) {
    return g->mtp && n > 0 ? take_one(g, seq, tokens, h, n) : 0;
}

int pn_q4c_mtp_take(pn_q4c *g, const int *seqs, const uint32_t *tokens, const float *h, int n) {
    if (!g->mtp || n < 1)
        return 0;
    const size_t hcd = hcd_floats(g);
    int one = 1;
    for (int t = 1; t < n; t++)
        one &= seqs[t] == seqs[0];
    if (one)
        return take_one(g, seqs[0], tokens, h, n);
    for (int t = 0; t < n; t++)   /* a batched step: one row per sequence */
        if (take_one(g, seqs[t], tokens + t, h + (size_t)t * hcd, 1) != 0)
            return -1;
    return 0;
}

float *pn_q4c_mtp_hbuf(pn_q4c *g) { return g->mtp ? g->mtp_hbuf : NULL; }

/* The token draft k chains on for row t of a pass's pairs (k = pairs per row): the caller's pick,
 * else the argmax; confs[k] = the argmax's softmax over the top 8. */
static uint32_t draft_choose(const pn_qwen4exp_cuda_draft_opts *o, int i, const int *ids,
                             const float *vals, int k) {
    if (o && o->confs) {
        double z = 0.0;
        for (int j = 0; j < k && j < 8; j++)
            z += exp((double)(vals[j] - vals[0]));
        o->confs[i] = (float)(1.0 / z);
    }
    return o && o->pick ? o->pick(o->pick_ctx, i, ids, vals, k) : (uint32_t)ids[0];
}

/* Drafts for n sequences (o: n = 1 only). Returns the drafts made per sequence, or -1. */
static int draft_run(pn_q4c *g, const int *seqs, const uint32_t *seeds, int n, int depth,
                     uint32_t *drafts, const pn_qwen4exp_cuda_draft_opts *o) {
    const pn_qwen4exp_hparams *hp = g ? &g->m->hp : NULL;
    if (!g || !g->mtp || !seqs || !seeds || !drafts || n < 1 || n > PN_Q4C_MAX_SEQ || depth < 1 ||
        depth >= PN_Q4C_VSEQ_ROWS || (o && n != 1) || pn_q4c_pipe_refuse(g, "MTP draft"))
        return -1;
    for (int i = 0; i < n; i++) {
        const pn_q4c_seq *q = seqs[i] >= 0 && seqs[i] < g->n_seq ? &g->seq[seqs[i]] : NULL;
        if (!q || q->broken || q->mtp_off + q->mtp_n + q->mtp_q != q->n || q->n + depth > g->cap ||
            seeds[i] >= (uint32_t)hp->n_vocab) {
            fprintf(stderr, "qwen4exp cuda: MTP draft: sequence %d refused (head at %d + %d queued "
                    "from %d, sequence at %d)\n", seqs[i], q ? q->mtp_n : -1, q ? q->mtp_q : -1,
                    q ? q->mtp_off : -1, q ? q->n : -1);
            return -1;
        }
    }
    /* a long backlog (plain steps since the last draft) catches up in passes of its own; a queue
     * rides the draft's first pass */
    for (int i = 0; i < n; i++)
        if (g->seq[seqs[i]].mtp_q > PN_Q4C_MTP_QUEUE && mtp_catch_up(g, seqs[i]) != 0)
            return -1;
    int queued = 0;
    for (int i = 0; i < n; i++)
        queued += g->seq[seqs[i]].mtp_q;
    if (queued + n > g->rows) {   /* too many for one pass: the queues run first */
        if (mtp_flush_all(g) != 0)
            return -1;
        queued = 0;
    }
    const int k = o ? PN_QWEN4EXP_CUDA_MTP_PAIRS : 1;
    const size_t hcd = hcd_floats(g), hb = hcd * sizeof(float), rb = raw_bytes(g);
    const int rows = queued + n, ms = g->n_stage;
    int *rseq = malloc((size_t)rows * sizeof(int)), *rpos = malloc((size_t)rows * sizeof(int));
    uint32_t *rtok = malloc((size_t)rows * sizeof(uint32_t));
    int ids[PN_Q4C_MAX_SEQ * PN_QWEN4EXP_CUDA_MTP_PAIRS];
    float vals[PN_Q4C_MAX_SEQ * PN_QWEN4EXP_CUDA_MTP_PAIRS];
    int rc = rseq && rpos && rtok ? 0 : -1;
    /* pass 0: every queued row, then one draft row per sequence (seed, h of its last token) */
    int r = 0;
    for (int i = 0; rc == 0 && i < n; i++) {
        const pn_q4c_seq *q = &g->seq[seqs[i]];
        for (int j = 0; j < q->mtp_q; j++, r++) {
            rseq[r] = seqs[i];
            rpos[r] = q->mtp_n + j;
            rtok[r] = q->mtp_qtok[j];
            memcpy(g->mtp_host + (size_t)r * hcd, q->mtp_qh + (size_t)j * hcd, hb);
        }
    }
    for (int i = 0; rc == 0 && i < n; i++, r++) {
        const pn_q4c_seq *q = &g->seq[seqs[i]];
        rseq[r] = seqs[i];
        rpos[r] = q->n - q->mtp_off;
        rtok[r] = seeds[i];
        memcpy(g->mtp_host + (size_t)r * hcd, q->mtp_h, hb);
    }
    if (rc == 0) {
        hin_upload(g, g->mtp_host, 0, rows);
        rc = mtp_pass(g, rseq, rpos, rtok, rows, n, k, ids, vals, 0);
    }
    for (int i = 0; rc == 0 && i < n; i++) {
        pn_q4c_seq *q = &g->seq[seqs[i]];
        q->mtp_n += q->mtp_q;
        q->mtp_q = 0;
        drafts[(size_t)i * (size_t)depth] = draft_choose(o, 0, ids + (size_t)i * k, vals + (size_t)i * k, k);
    }
    int made = 1;
    if (rc == 0 && o && o->more && depth > 1 && !o->more(o->more_ctx, 1, o->confs ? o->confs[0] : 1.0f))
        depth = 1;
    /* later steps wrap the indexer's raw ring over kept slots: keep it, put it back after */
    const int il = hp->n_layer;
    for (int i = 0; rc == 0 && depth > 1 && i < n; i++)
        for (int p = 0; p < g->n_rank; p++)
            fc_buffer_copy_d2d_ctx(g->die[ms][p].ctx, g->die[ms][p].vraw, (size_t)i * rb,
                                   g->seq[seqs[i]].st[p][il].raw_ring, 0, rb);
    for (int step = 1; rc == 0 && step < depth; step++) {
        for (int i = 0; i < n; i++) {
            rseq[i] = seqs[i];
            rpos[i] = g->seq[seqs[i]].n - g->seq[seqs[i]].mtp_off + step;
            rtok[i] = drafts[(size_t)i * (size_t)depth + (size_t)(step - 1)];
        }
        rc = mtp_pass(g, rseq, rpos, rtok, n, n, k, ids, vals, 0);
        for (int i = 0; rc == 0 && i < n; i++)
            drafts[(size_t)i * (size_t)depth + (size_t)step] =
                draft_choose(o, step, ids + (size_t)i * k, vals + (size_t)i * k, k);
        if (rc == 0)
            made = step + 1;
        if (rc == 0 && o && o->more && step + 1 < depth &&
            !o->more(o->more_ctx, step + 1, o->confs ? o->confs[step] : 1.0f))
            break;
    }
    for (int i = 0; rc == 0 && depth > 1 && i < n; i++)
        for (int p = 0; p < g->n_rank; p++)
            fc_buffer_copy_d2d_ctx(g->die[ms][p].ctx, g->seq[seqs[i]].st[p][il].raw_ring, 0,
                                   g->die[ms][p].vraw, (size_t)i * rb, rb);
    free(rseq);
    free(rpos);
    free(rtok);
    return rc == 0 ? made : -1;
}

int pn_qwen4exp_cuda_mtp_draft(pn_qwen4exp_cuda *g, const int *seqs, const uint32_t *seeds, int n,
                               int depth, uint32_t *drafts) {
    return draft_run(g, seqs, seeds, n, depth, drafts, NULL) == depth ? 0 : -1;
}

int pn_qwen4exp_cuda_mtp_draft_ex(pn_qwen4exp_cuda *g, int seq, uint32_t seed, int depth,
                                  uint32_t *drafts, const pn_qwen4exp_cuda_draft_opts *o) {
    static const pn_qwen4exp_cuda_draft_opts none = { 0 };
    return draft_run(g, &seq, &seed, 1, depth, drafts, o ? o : &none);
}

#endif /* USE_CUDA */
