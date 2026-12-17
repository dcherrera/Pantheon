/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_cuda_slots.c
 * @brief  Qwen4 K80 forward: several sequences on one device copy, and the batched decode step
 *         (one token of each of n sequences in one pass).
 *
 * A batched step is a pass of n token-major rows, row t one token of sequence row_seq[t] at
 * that sequence's own position. Everything that only reads weights runs over the n rows at once,
 * exactly as a prefill pass does (_nx matvecs, the grouped MoE, the HC mixers, the exchanges,
 * the stage hand-offs, the lm_head): those kernels give each row the bits of the one-token
 * kernel. What reads or writes a sequence's state runs row by row with the step kernels on that
 * sequence's buffers: the GDN conv and recurrence, the QSA q/k norm + RoPE, KV append, indexer
 * and decode attention, the PLE layer's conv ring, the engram hash history. So each row's
 * logits are the bits a one-token step of that sequence alone gives.
 *
 * @status None
 * @issues The row-by-row phases cost launches per row (about 2 per GDN layer and 6-8 per QSA
 *         layer); the weight reads, the bulk of a step, are shared.
 * @todo   One launch per phase over consecutive sequences (contiguous state).
 */
#ifdef USE_CUDA

#include "qwen4exp_forward_cuda.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "qwen4exp_cuda_internal.h"

typedef struct pn_qwen4exp_cuda pn_q4c;

/* buf + row * width floats as a view; NULL on failure (free with fc_buffer_free_view). */
static fc_buffer *row_view(fc_buffer *buf, int row, size_t width) {
    return fc_buffer_offset_view(buf, (size_t)row * width * sizeof(float));
}

/* Free a list of views (NULL entries skipped). */
static void free_views(fc_buffer **v, int count) {
    for (int i = 0; i < count; i++)
        fc_buffer_free_view(v[i]);
}

/* Row t of the GDN conv: qkv row -> conv_out row through sequence q's conv state. */
static int gdn_conv_row(pn_q4c *g, pn_q4c_die *dv, const pn_q4c_gdn *d, const pn_q4c_layer_state *st,
                        int t) {
    pn_q4c_scratch *s = &dv->sc;
    const size_t conv = (size_t)g->loc.conv;
    fc_buffer *v[2] = { row_view(s->qkv, t, conv), row_view(s->conv_out, t, conv) };
    const int rc = v[0] && v[1] ? 0 : -1;
    if (rc == 0)
        fc_ssm_conv1d_silu_ctx(dv->ctx, v[0], d->conv1d, st->conv_state, v[1], g->loc.conv,
                               g->m->hp.ssm_conv);
    free_views(v, 2);
    return rc;
}

int pn_q4c_row_pos(const pn_q4c *g, int t) {
    return g->row_pos ? g->row_pos[t] : g->seq[g->row_seq[t]].n;
}

/* Row t of the GDN recurrence on sequence q's state. */
static int gdn_recurrence_row(pn_q4c *g, pn_q4c_die *dv, const pn_q4c_layer_state *st, int t) {
    pn_q4c_scratch *s = &dv->sc;
    const int S = g->m->hp.ssm_state, nv = g->loc.nv;
    const size_t vh = (size_t)nv * (size_t)S;
    fc_buffer *v[6] = { row_view(s->qg, t, vh), row_view(s->kg, t, vh), row_view(s->vg, t, vh),
                        row_view(s->gdec, t, (size_t)nv), row_view(s->beta, t, (size_t)nv),
                        row_view(s->ys, t, vh) };
    int rc = 0;
    for (int i = 0; i < 6; i++)
        rc |= v[i] ? 0 : -1;
    if (rc == 0)
        fc_ssm_recurrence_ctx(dv->ctx, st->ssm_state, v[0], v[1], v[2], v[3], v[4], v[5], nv, S,
                              1.0f / sqrtf((float)S));
    free_views(v, 6);
    return rc;
}

int pn_q4c_gdn_core_rows(pn_q4c *g, pn_q4c_die *dv, int p, int il, int n) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const pn_q4c_gdn *d = &g->layers[p][il].gdn;
    pn_q4c_scratch *s = &dv->sc;
    fc_cuda_ctx *c = dv->ctx;
    const int S = hp->ssm_state, nk = g->loc.nk, nv = g->loc.nv;
    if (pn_q4c_gdn_proj(g, c, d, s, n) != 0)
        return -1;
    /* beta, alpha and each row's qkv feed one of these; rows are different sequences (a verify
     * snapshot reads a row's conv state back, so not then) */
    const int wide = !g->v_snap;
    if (wide)
        pn_q4c_mk_group_begin(g, c, 2);
    fc_sigmoid_ctx(c, s->beta, n * nv);
    if (n == 1)
        fc_ssm_decay_gate_ctx(c, s->alpha, d->dt, d->a, s->gdec, nv);
    else
        fc_ssm_decay_gate_nx_ctx(c, s->alpha, d->dt, d->a, s->gdec, nv, n);
    for (int t = 0; t < n; t++) {
        if (gdn_conv_row(g, dv, d, &g->seq[g->row_seq[t]].st[p][il], t) != 0)
            return -1;
        pn_q4c_verify_keep(g, dv, p, il, t, 0);
    }
    if (wide)
        pn_q4c_mk_group_end(g, c);
    if (n == 1)
        fc_ssm_qknorm_gqa_ctx(c, s->conv_out, s->qg, s->kg, s->vg, nk, nv / nk, S, S * nk, S * nv,
                              hp->rms_eps);
    else
        fc_ssm_qknorm_gqa_nx_ctx(c, s->conv_out, s->qg, s->kg, s->vg, nk, nv / nk, S, S * nk,
                                 S * nv, hp->rms_eps, n);
    if (wide)   /* each row's recurrence on its own sequence's state and output row */
        pn_q4c_mk_group_begin(g, c, 2);
    for (int t = 0; t < n; t++) {
        if (gdn_recurrence_row(g, dv, &g->seq[g->row_seq[t]].st[p][il], t) != 0)
            return -1;
        pn_q4c_verify_keep(g, dv, p, il, t, 1);
    }
    if (wide)
        pn_q4c_mk_group_end(g, c);
    return fc_ssm_gated_norm_gate_ctx(c, s->ys, d->norm, s->z, s->core_l, n * nv, S, hp->rms_eps,
                                      1);
}

/* Row t of the sparse attention: q/k norm + RoPE at the row's position, KV append, the
 * indexer (raw key; past the budget the scores and the selection) and the decode attention into
 * core_l row t. The step's qsa_step on row views and the sequence's caches. */
static int qsa_row(pn_q4c *g, pn_q4c_die *dv, int p, int il, int t) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const pn_q4c_qsa *d = &g->layers[p][il].qsa;
    const pn_q4c_seq *q = &g->seq[g->row_seq[t]];
    const pn_q4c_layer_state *st = &q->st[p][il];
    pn_q4c_scratch *s = &dv->sc;
    fc_cuda_ctx *c = dv->ctx;
    const int hd = hp->head_dim_k, nh = g->loc.n_head, nkv = g->loc.n_head_kv;
    const int pos = pn_q4c_row_pos(g, t);
    const int cr = hp->compress_ratio, budget = hp->idx_top_k / cr;
    const size_t nq = (size_t)nh * (size_t)hd, nk = (size_t)nkv * (size_t)hd;
    enum { Q, K, V, ZQ, KI, QI, CORE, POS, N_VIEWS };
    fc_buffer *v[N_VIEWS] = {
        row_view(s->q, t, nq), row_view(s->k, t, nk), row_view(s->v, t, nk), row_view(s->zq, t, nq),
        row_view(s->ki, t, (size_t)hp->idx_head_dim),
        row_view(s->qi, t, (size_t)hp->idx_n_head * (size_t)hp->idx_head_dim),
        row_view(s->core_l, t, nq), fc_buffer_offset_view(dv->slot_pos, (size_t)t * sizeof(int)) };
    int rc = 0;
    for (int i = 0; i < N_VIEWS; i++)
        rc |= v[i] ? 0 : -1;
    if (rc == 0)
        rc = pn_q4c_qsa_rope_append(g, dv, p, il, st, v[Q], v[K], v[V], pos, v[POS]) ||
             fc_qsa_idx_key_append_ctx(c, v[KI], st->raw_ring, st->pool, g->idx_f16,
                                       d->idx_k_norm, s->rope_freq, v[POS], hp->idx_head_dim,
                                       hp->rope_dim, cr, hp->rms_eps) ? -1 : 0;
    if (rc == 0 && (pos + 1) / cr > budget)
        rc = fc_qsa_idx_score_ctx(c, v[QI], d->idx_q_norm, s->rope_freq, st->pool, g->idx_f16,
                                  s->scores, v[POS], hp->idx_n_head, hp->idx_head_dim,
                                  hp->rope_dim, cr, budget, hp->rms_eps, g->score_grid) ||
             fc_qsa_select_topk_ctx(c, s->scores, s->sel, v[POS], cr, budget) ? -1 : 0;
    if (rc == 0)
        rc = pn_q4c_qsa_attend(g, dv, st, v[Q], v[ZQ], v[POS], v[CORE]);
    free_views(v, N_VIEWS);
    return rc;
}

int pn_q4c_qsa_core_rows(pn_q4c *g, pn_q4c_die *dv, int p, int il, int n) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const pn_q4c_qsa *d = &g->layers[p][il].qsa;
    pn_q4c_scratch *s = &dv->sc;
    fc_cuda_ctx *c = dv->ctx;
    const int cr = hp->compress_ratio, budget = hp->idx_top_k / cr;
    int selects = 0;   /* indexer queries only when some row selects */
    for (int t = 0; t < n; t++)
        selects |= (pn_q4c_row_pos(g, t) + 1) / cr > budget;
    if (pn_q4c_matvec_n(c, &d->q, s->m, s->qfull, n) || pn_q4c_matvec_n(c, &d->k, s->m, s->k, n) ||
        pn_q4c_matvec_n(c, &d->v, s->m, s->v, n) || pn_q4c_matvec_n(c, &d->idx_k, s->m, s->ki, n) ||
        (selects && pn_q4c_matvec_n(c, &d->idx_q, s->m, s->qi, n) != 0))
        return -1;
    fc_attn_qz_split_ctx(c, s->qfull, s->q, s->zq, g->loc.n_head, hp->head_dim_k, n);
    for (int t = 0; t < n; t++)
        if (qsa_row(g, dv, p, il, t) != 0)
            return -1;
    return 0;
}

int pn_q4c_ple_apply_rows(pn_q4c *g, pn_q4c_die *dv, int p, fc_buffer *X, int n) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const size_t hcd = (size_t)hp->hc_count * (size_t)hp->n_embd;
    for (int t = 0; t < n; t++) {
        const pn_q4c_seq *q = &g->seq[g->row_seq[t]];
        fc_buffer *v[2] = { row_view(dv->sc.e, t, (size_t)hp->n_embd), row_view(X, t, hcd) };
        const int rc = !v[0] || !v[1] ||
                       fc_ple_apply_ctx(dv->ctx, &g->ple[p].w, v[0], v[1], q->ring[p],
                                        pn_q4c_row_pos(g, t) % FC_PLE_RING_TOKENS,
                                        dv->sc.ple_scr, 1) != 0;
        free_views(v, 2);
        if (rc)
            return -1;
    }
    return 0;
}

/* The batched step's own buffers: row positions on every trunk die, the logits of every row on
 * the last stage (none with side: the engram dies make each row's logits). Allocated once, with
 * the second sequence. 0 or -1. */
int pn_q4c_slot_buffers(pn_q4c *g) {
    /* an MTP pass carries a position per row, up to a pass of g->rows */
    const size_t n_pos = g->mtp && g->rows > PN_Q4C_MAX_SEQ ? (size_t)g->rows : PN_Q4C_MAX_SEQ;
    for (int s = 0; s < pn_q4c_stages(g); s++)
        for (int r = 0; r < g->n_rank; r++) {
            pn_q4c_die *dv = &g->die[s][r];
            if (!dv->slot_pos && !(dv->slot_pos = fc_buffer_alloc_ctx(dv->ctx, n_pos * sizeof(int))))
                return -1;
            if (s >= g->n_stage - 1 && !g->side && !dv->slot_logits &&
                !(dv->slot_logits = fc_buffer_alloc_ctx(dv->ctx, (size_t)PN_Q4C_MAX_SEQ *
                                                                     (size_t)g->loc.vocab *
                                                                     sizeof(float))))
                return -1;
        }
    const size_t e = (size_t)g->m->hp.n_embd * sizeof(float);
    for (int i = 0; g->side && i < g->n_shard; i++) {
        pn_q4c_shard *sh = &g->shard[i];
        const size_t vb = (size_t)(sh->vocab_end - sh->vocab_begin) * sizeof(float);
        if (!sh->slot_m && !(sh->slot_m = fc_buffer_alloc_ctx(sh->ctx, PN_Q4C_MAX_SEQ * e)))
            return -1;
        if (!sh->slot_logits &&
            !(sh->slot_logits = fc_buffer_alloc_ctx(sh->ctx, PN_Q4C_MAX_SEQ * vb)))
            return -1;
    }
    return 0;
}

/* Device memory every trunk die keeps free after another sequence is allocated (the driver's
 * launch-time use). The sequence is allocated first, so the allocator's real rounding decides,
 * not an estimate; one that leaves a die under this is freed again. */
#define Q4C_SEQ_RESERVE ((size_t)64 << 20)

/* Is every trunk die still at or above the reserve? */
static int seq_room(pn_q4c *g) {
    for (int s = 0; s < pn_q4c_stages(g); s++)
        for (int p = 0; p < g->n_rank; p++) {
            size_t free_b = 0, total_b = 0;
            if (fc_mem_info_ctx(g->die[s][p].ctx, &free_b, &total_b) != 0 ||
                free_b < Q4C_SEQ_RESERVE)
                return 0;
        }
    return 1;
}

int pn_qwen4exp_cuda_seqs(pn_qwen4exp_cuda *g, int n) {
    if (pn_q4c_pipe_refuse(g, "sequence change"))
        return -1;
    if (!g || n < 1 || n > PN_Q4C_MAX_SEQ) {
        fprintf(stderr, "qwen4exp cuda: %d sequences (1 .. %d)\n", n, PN_Q4C_MAX_SEQ);
        return -1;
    }
    pn_q4c_sync_all(g);
    pn_q4c_gr_flush(g);   /* sequences come and go: the graphs' recorded addresses with them */
    for (int i = n; i < g->n_seq; i++)
        pn_q4c_seq_free(g, &g->seq[i]);
    if (g->n_seq > n)
        g->n_seq = n;
    if (g->sq - g->seq >= g->n_seq)
        g->sq = &g->seq[0];
    if (n > 1 && pn_q4c_slot_buffers(g) != 0) {
        fprintf(stderr, "qwen4exp cuda: no device memory for the batched step's buffers\n");
        return -1;
    }
    while (g->n_seq < n) {
        if (pn_q4c_seq_alloc(g, &g->seq[g->n_seq]) != 0 || !seq_room(g)) {
            pn_q4c_seq_free(g, &g->seq[g->n_seq]);   /* a failed alloc has freed itself */
            fprintf(stderr, "qwen4exp cuda: sequence %d does not fit (%zu MiB on the fullest trunk "
                    "die; cap %d)\n", g->n_seq, pn_qwen4exp_cuda_seq_bytes(g) >> 20, g->cap);
            return -1;
        }
        g->n_seq++;
    }
    return 0;
}

int pn_qwen4exp_cuda_n_seq(const pn_qwen4exp_cuda *g) { return g ? g->n_seq : 0; }

int pn_qwen4exp_cuda_select(pn_qwen4exp_cuda *g, int i) {
    if (!g || i < 0 || i >= g->n_seq)
        return -1;
    g->sq = &g->seq[i];
    return 0;
}

/* Bytes of one die's share of a sequence: rank p of stage s. */
static size_t seq_bytes_die(const pn_q4c *g, int s, int p) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const size_t F = sizeof(float), S = (size_t)hp->ssm_state;
    /* the QSA caches in g->kv_type's format (+ the Q4 / Q8W fp16 sink / window), as cuda_new
     * checks the first sequence */
    size_t b = (size_t)pn_qwen4exp_stage_state_bytes(hp, g->n_stage, g->n_rank, s, g->kv_type,
                                                     g->idx_f16, g->cap);
    (void)p;
    for (int il = g->layer_lo[s]; il < g->layer_lo[s + 1]; il++)
        if (hp->is_recurrent[il])
            b += (size_t)g->loc.conv * (size_t)(hp->ssm_conv - 1) * F + S * S * (size_t)g->loc.nv * F;
    if (hp->ple_layer >= 0 && s == g->ple_stage)
        b += (size_t)FC_PLE_RING_TOKENS * (size_t)hp->hc_count * (size_t)hp->n_embd * F;
    return b;
}

size_t pn_qwen4exp_cuda_seq_bytes(const pn_qwen4exp_cuda *g) {
    size_t most = 0;
    for (int s = 0; g && s < g->n_stage; s++)
        for (int p = 0; p < g->n_rank; p++) {
            const size_t b = seq_bytes_die(g, s, p);
            most = b > most ? b : most;
        }
    return most;
}

/* Arguments of a batched step: distinct live sequences with room, tokens in range. 0 or -1. */
static int slots_check(const pn_q4c *g, const int *seqs, const uint32_t *tokens, int n) {
    if (n < 1 || n > g->n_seq || n > g->rows) {
        fprintf(stderr, "qwen4exp cuda: batched step of %d rows (%d sequences, %d scratch rows)\n",
                n, g->n_seq, g->rows);
        return -1;
    }
    for (int t = 0; t < n; t++) {
        const int i = seqs[t];
        int dup = 0;
        for (int u = 0; u < t; u++)
            dup |= seqs[u] == i;
        if (i < 0 || i >= g->n_seq || dup || g->seq[i].broken || g->seq[i].n >= g->cap ||
            tokens[t] >= (uint32_t)g->m->hp.n_vocab) {
            fprintf(stderr, "qwen4exp cuda: batched step: row %d (sequence %d, token %u) refused: "
                    "unknown, repeated, failed before, full or out of range\n", t, i, tokens[t]);
            return -1;
        }
    }
    return 0;
}

/* The head mixer on every row and each rank's lm_head rows over them (slot_logits; with side
 * the lm_head is on the engram dies: slots_side_logits). */
int pn_q4c_slots_head(pn_q4c *g, int cur, int n, int want_logits) {
    const int last = g->n_stage - 1;
    for (int p = 0; p < g->n_rank; p++) {
        pn_q4c_die *dv = &g->die[last][p];
        if (pn_q4c_mix(g, dv, &g->head[p], cur, dv->sc.inject[1], NULL, n) != 0)
            return -1;
        if (want_logits && !g->side &&
            pn_q4c_matvec_n(dv->ctx, &g->lm_head[p], dv->sc.m, dv->slot_logits, n) != 0)
            return -1;
    }
    return 0;
}

/* Side: the rows' logits from the engram dies' lm_head, all rows in one batched matvec per shard
 * (each column's bits are the single matvec's, so each row's are its step's): one copy of the
 * head mixer's rows up, one weight pass, one read per row. 0 or -1. */
static int slots_side_logits(pn_q4c *g, int n, float *logits) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    pn_q4c_die *dv = &g->die[g->n_stage - 1][0];
    const size_t mb = (size_t)n * (size_t)hp->n_embd * sizeof(float);
    const int dx = pn_q4c_dx_on(g);
    if (!dx) {
        fc_sync_ctx(dv->ctx);
        fc_buffer_to_cpu_n(dv->sc.m, g->xfer_host, mb);
    }
    for (int i = 0; i < g->n_shard; i++) {
        pn_q4c_shard *sh = &g->shard[i];
        if (dx) {
            if (pn_q4c_xfer(g, dv->ctx, dv->sc.m, sh->ctx, sh->slot_m, mb) != 0)
                return -1;
        } else {
            fc_buffer_from_cpu_n(sh->slot_m, g->xfer_host, mb);
        }
        if (pn_q4c_matvec_n(sh->ctx, &sh->lm_head, sh->slot_m, sh->slot_logits, n) != 0)
            return -1;
    }
    if (g->topk && pn_q4c_side_topk(g, n, 1, logits) == 0)
        return 0;
    g->tk_n = 0;   /* full rows: nothing to refill */
    for (int i = 0; i < g->n_shard; i++) {
        const pn_q4c_shard *sh = &g->shard[i];
        const size_t vs = (size_t)(sh->vocab_end - sh->vocab_begin);
        fc_sync_ctx(sh->ctx);
        for (int t = 0; t < n; t++) {
            fc_buffer *row = row_view(sh->slot_logits, t, vs);
            if (!row)
                return -1;
            fc_buffer_to_cpu_n(row, logits + (size_t)t * (size_t)hp->n_vocab + (size_t)sh->vocab_begin,
                               vs * sizeof(float));
            fc_buffer_free_view(row);
        }
    }
    return 0;
}

/* The rows' head after the last stage (rows in X[cur] there) and their logits read back. all: sync
 * every die first (a whole step); else only the last stage's and the shards' (the pipelined step,
 * whose next group still runs on the stages before). 0 or -1. */
int pn_q4c_slots_finish(pn_q4c *g, int cur, int n, float *logits, int all) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const int last = g->n_stage - 1;
    pn_q4c_slog_gpu(g, last, 1);
    if (pn_q4c_slots_head(g, cur, n, logits != NULL) != 0 ||
        (logits && g->side && slots_side_logits(g, n, logits) != 0))
        return -1;
    pn_q4c_slog_gpu(g, last, 2);
    pn_q4c_slog_lap(g, PN_Q4L_HEAD);
    if (all) {
        pn_q4c_sync_all(g);
    } else {
        for (int p = 0; p < g->n_rank; p++)
            fc_sync_ctx(g->die[last][p].ctx);
        for (int i = 0; i < g->n_shard; i++)
            fc_sync_ctx(g->shard[i].ctx);
    }
    pn_q4c_slog_lap(g, PN_Q4L_DRAIN);
    const size_t vl = (size_t)g->loc.vocab;
    for (int p = 0; logits && !g->side && p < g->n_rank; p++)
        for (int t = 0; t < n; t++) {
            fc_buffer *row = row_view(g->die[last][p].slot_logits, t, vl);
            if (!row)
                return -1;
            fc_buffer_to_cpu_n(row, logits + (size_t)t * (size_t)hp->n_vocab + (size_t)p * vl,
                               vl * sizeof(float));
            fc_buffer_free_view(row);
        }
    pn_q4c_slog_lap(g, PN_Q4L_READ);
    return 0;
}

/* MTP: a finished batched pass's rows (their residuals in X[1 - cur] of the last stage's rank 0, after
 * the head mixer) join their sequences' head histories. 0 or -1 (the rows' sequences broken). */
static int mtp_history(pn_q4c *g, const int *seqs, const uint32_t *tokens, int cur, int n) {
    float *hm = pn_q4c_mtp_hbuf(g);
    if (!hm)
        return 0;
    const size_t hcd = (size_t)g->m->hp.hc_count * (size_t)g->m->hp.n_embd;
    fc_buffer_to_cpu_n(g->die[g->n_stage - 1][0].sc.X[1 - cur], hm, (size_t)n * hcd * sizeof(float));
    if (pn_q4c_mtp_take(g, seqs, tokens, hm, n) == 0)
        return 0;
    for (int t = 0; t < n; t++)
        g->seq[seqs[t]].broken = 1;
    return -1;
}

int pn_q4c_pipe_refuse(const pn_q4c *g, const char *what) {
    if (pn_q4c_verify_refuse(g, what))
        return -1;
    if (!g || !g->pipe_n)
        return 0;
    fprintf(stderr, "qwen4exp cuda: %s refused: a pipelined group of %d rows is in flight (drain "
            "it first)\n", what, g->pipe_n);
    return -1;
}

int pn_qwen4exp_cuda_step_slots(pn_qwen4exp_cuda *g, const int *seqs, const uint32_t *tokens, int n,
                                float *logits) {
    if (!g || !seqs || !tokens || pn_q4c_pipe_refuse(g, "batched step") ||
        slots_check(g, seqs, tokens, n) != 0)
        return -1;
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    int pos[PN_Q4C_MAX_SEQ], cur = 0;
    for (int t = 0; t < n; t++)
        pos[t] = g->seq[seqs[t]].n;
    if (pn_q4c_slot_buffers(g) != 0)
        return -1;
    pn_q4c_slog_begin(g, "slots", n, pos[0]);
    pn_q4c_gr_pass_begin(g, seqs, n, 0, g->n_stage);
    pn_q4c_slog_gpu(g, 0, 0);
    g->row_seq = seqs;
    for (int s = 0; s < g->n_stage; s++)
        for (int p = 0; p < g->n_rank; p++)
            if (pn_q4c_upload(g, g->die[s][p].ctx, g->die[s][p].slot_pos, pos, (size_t)n * sizeof(int)) != 0)
                goto fail;
    pn_q4c_slog_lap(g, PN_Q4L_SETUP);
    /* side: embed first, as pass() does (shard 0's stream also carries the engram gathers) */
    if (g->side && pn_q4c_embed_rows(g, tokens, n, cur) != 0)
        goto fail;
    pn_q4c_slog_lap(g, PN_Q4L_EMBED);
    if (hp->ple_layer >= 0 && pn_q4c_engram_issue(g, tokens, n) != 0)
        goto fail;
    pn_q4c_slog_lap(g, PN_Q4L_ENGRAM);
    if (pn_q4c_trunk(g, tokens, n, 0, &cur, 0) != 0 || pn_q4c_slots_finish(g, cur, n, logits, 1) != 0 ||
        pn_q4c_mk_check(g) != 0)
        goto fail;
    pn_q4c_slog_end(g);
    pn_q4c_gr_pass_end(g);
    for (int t = 0; t < n; t++)
        g->seq[seqs[t]].n++;
    g->row_seq = NULL;
    return mtp_history(g, seqs, tokens, cur, n);

fail:
    pn_q4c_gr_abort(g);
    pn_q4c_sync_all(g);
    for (int t = 0; t < n; t++)   /* the step may have written part of each row's state */
        g->seq[seqs[t]].broken = 1;
    g->row_seq = NULL;
    return -1;
}

int pn_qwen4exp_cuda_pipe_busy(const pn_qwen4exp_cuda *g) { return g && g->pipe_n > 0; }

/* Upload the rows' positions (their sequences' lengths) to the slot_pos of stages [s0, s1). */
static void pipe_pos(pn_q4c *g, const int *seqs, int n, int s0, int s1) {
    int pos[PN_Q4C_MAX_SEQ];
    for (int t = 0; t < n; t++)
        pos[t] = g->seq[seqs[t]].n;
    for (int s = s0; s < s1; s++)
        for (int p = 0; p < g->n_rank; p++)
            pn_q4c_upload(g, g->die[s][p].ctx, g->die[s][p].slot_pos, pos, (size_t)n * sizeof(int));
}

/* The group in flight (X) finishes its last stage and head while the call's group (Y) runs every
 * stage before it. Issue order: X's hand-off (its sync waits for X's earlier stages, so Y's
 * blocking position upload after it finds those dies idle), Y's embedding and engram gathers, then
 * X's and Y's layers alternately so both stages' dies have work from the start; then X's head.
 * With decode graphs each group keys its own stages, and X's layers all go before Y's setup: a
 * segment is captured whole before another opens (and before Y's blocking uploads), and a
 * replayed stage is one launch per segment, so the dies still overlap. */
int pn_qwen4exp_cuda_step_pipe(pn_qwen4exp_cuda *g, const int *seqs, const uint32_t *tokens, int n,
                               int *done, int *n_done, float *logits) {
    if (!g || !n_done || !done || n < 0 || (n > 0 && (!seqs || !tokens)))
        return -1;
    *n_done = 0;
    if (n > 0 && slots_check(g, seqs, tokens, n) != 0)
        return -1;
    for (int t = 0; t < n; t++)
        for (int u = 0; u < g->pipe_n; u++)
            if (seqs[t] == g->pipe_seqs[u]) {
                fprintf(stderr, "qwen4exp cuda: pipelined step: sequence %d is in flight\n", seqs[t]);
                return -1;
            }
    if (g->n_stage == 1) {   /* nothing to overlap: the group runs whole */
        if (n > 0 && pn_qwen4exp_cuda_step_slots(g, seqs, tokens, n, logits) != 0)
            return -1;
        memcpy(done, seqs, (size_t)n * sizeof(int));
        *n_done = n;
        return 0;
    }
    if (pn_q4c_slot_buffers(g) != 0)
        return -1;
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const int last = g->n_stage - 1, nx = g->pipe_n;
    pn_q4c_tcur *x = &g->pipe_at;
    int ys[PN_Q4C_MAX_SEQ];
    if (n > 0)
        memcpy(ys, seqs, (size_t)n * sizeof(int));
    pn_q4c_tcur y = { 0, g->layer_lo[last], n, 0, 0, 0, 0, ys };
    pn_q4c_slog_begin(g, "pipe", nx + n, n > 0 ? g->seq[ys[0]].n : g->seq[g->pipe_seqs[0]].n);
    if (nx > 0)
        pn_q4c_gr_pass_begin(g, g->pipe_seqs, nx, last, last + 1);
    if (n > 0)
        pn_q4c_gr_pass_begin(g, ys, n, 0, last);
    const int whole = pn_q4c_gr_active(g, last) || (n > 0 && pn_q4c_gr_active(g, 0));
    if (nx > 0) {
        pipe_pos(g, g->pipe_seqs, nx, last, last + 1);
        if (pn_q4c_trunk_layer(g, x) != 0)   /* the hand-off, then X's first last-stage layer */
            goto fail;
        while (whole && x->il < x->end)
            if (pn_q4c_trunk_layer(g, x) != 0)
                goto fail;
    }
    if (n > 0) {
        pipe_pos(g, ys, n, 0, last);
        pn_q4c_slog_lap(g, PN_Q4L_SETUP);
        g->row_seq = ys;
        if (pn_q4c_embed_rows(g, tokens, n, 0) != 0)
            goto fail;
        pn_q4c_slog_lap(g, PN_Q4L_EMBED);
        if (hp->ple_layer >= 0 && pn_q4c_engram_issue(g, tokens, n) != 0)
            goto fail;
        pn_q4c_slog_lap(g, PN_Q4L_ENGRAM);
    }
    while ((nx > 0 && x->il < x->end) || (n > 0 && y.il < y.end)) {
        if (nx > 0 && x->il < x->end && pn_q4c_trunk_layer(g, x) != 0)
            goto fail;
        if (n > 0 && y.il < y.end && pn_q4c_trunk_layer(g, &y) != 0)
            goto fail;
    }
    if (nx > 0) {
        g->row_seq = g->pipe_seqs;
        if (pn_q4c_slots_finish(g, x->cur, nx, logits, 0) != 0)
            goto fail;
        for (int t = 0; t < nx; t++)
            g->seq[g->pipe_seqs[t]].n++;
        if (mtp_history(g, g->pipe_seqs, g->pipe_tok, x->cur, nx) != 0)
            goto fail;
        memcpy(done, g->pipe_seqs, (size_t)nx * sizeof(int));
        *n_done = nx;
    }
    /* X's dies are drained (its hand-off and head); Y's replays are seen by the next call */
    if (pn_q4c_mk_check(g) != 0)
        goto fail;
    pn_q4c_slog_end(g);
    pn_q4c_gr_pass_end(g);
    g->pipe_n = n;
    if (n > 0) {
        memcpy(g->pipe_seqs, ys, (size_t)n * sizeof(int));
        memcpy(g->pipe_tok, tokens, (size_t)n * sizeof(uint32_t));
        g->pipe_at = y;
        g->pipe_at.seqs = g->pipe_seqs;
        g->pipe_at.end = hp->n_layer;
    }
    g->row_seq = NULL;
    return 0;

fail:
    pn_q4c_gr_abort(g);
    pn_q4c_sync_all(g);
    for (int t = 0; t < nx; t++)   /* both groups may have written part of their rows' state */
        g->seq[g->pipe_seqs[t]].broken = 1;
    for (int t = 0; t < n; t++)
        g->seq[ys[t]].broken = 1;
    g->pipe_n = 0;
    g->row_seq = NULL;
    *n_done = 0;
    return -1;
}

#endif /* USE_CUDA */
