/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_cuda_blocks.c
 * @brief  Qwen4 K80 forward: n tokens through each block phase on a rank's die.
 *
 * A layer is split at its exchanges: the core (GDN to the gated output, or QSA to the gated
 * attention; a rank's heads) -> E1 -> the output rows -> E2 -> HC_ffn -> MoE gate / up (a
 * rank's ff rows) -> E3 -> the down rows -> E4 -> the shared gate and routed + shared sum.
 * With one rank the exchanges are no-ops on aliased buffers. Kernels: Qwen3.6's GDN (sigmoid
 * output gate) and MoE, QSA decode (5c) or prefill (5d), the PLE layer and sharded engram
 * gather (5b), the HC mixer (5a). One token (a step, or a one-token prefill pass) runs the
 * step kernels; n > 1 tokens the batched ones over token-major rows: _nx matvecs, the GDN
 * conv / recurrence scans, the chunked QSA prefill (pooled keys of the blocks completing in
 * the pass, then each row's own selection) and the grouped MoE over every row.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifdef USE_CUDA

#include "qwen4exp_cuda_internal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct pn_qwen4exp_cuda pn_q4c;

/* The GDN input projections of n rows of m (qkv, z, beta, alpha): independent ops (one input,
 * four outputs), a megakernel group. 0 or -1. */
int pn_q4c_gdn_proj(pn_q4c *g, fc_cuda_ctx *c, const pn_q4c_gdn *d, pn_q4c_scratch *s, int n) {
    pn_q4c_mk_group_begin(g, c, 1);
    const int rc = pn_q4c_matvec_n(c, &d->qkv, s->m, s->qkv, n) ||
                   pn_q4c_matvec_n(c, &d->z, s->m, s->z, n) ||
                   pn_q4c_matvec_n(c, &d->beta, s->m, s->beta, n) ||
                   pn_q4c_matvec_n(c, &d->alpha, s->m, s->alpha, n);
    pn_q4c_mk_group_end(g, c);
    return rc ? -1 : 0;
}

/* Gated DeltaNet on m -> core_l over the rank's k- and v-heads; n tokens scan the
 * conv and recurrent state in order. */
int pn_q4c_gdn_core(pn_q4c *g, pn_q4c_die *dv, int p, int il, int n) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const pn_q4c_gdn *d = &g->layers[p][il].gdn;
    const pn_q4c_layer_state *st = &g->sq->st[p][il];
    pn_q4c_scratch *s = &dv->sc;
    fc_cuda_ctx *c = dv->ctx;
    const int S = hp->ssm_state, nk = g->loc.nk, nv = g->loc.nv;
    if (g->row_seq)
        return pn_q4c_gdn_core_rows(g, dv, p, il, n);
    if (pn_q4c_gdn_proj(g, c, d, s, n) != 0)
        return -1;
    if (n == 1) {
        pn_q4c_mk_group_begin(g, c, 2);   /* beta, alpha and qkv each feed one of these */
        fc_sigmoid_ctx(c, s->beta, n * nv);
        fc_ssm_decay_gate_ctx(c, s->alpha, d->dt, d->a, s->gdec, nv);
        fc_ssm_conv1d_silu_ctx(c, s->qkv, d->conv1d, st->conv_state, s->conv_out, g->loc.conv,
                               hp->ssm_conv);
        pn_q4c_mk_group_end(g, c);
        fc_ssm_qknorm_gqa_ctx(c, s->conv_out, s->qg, s->kg, s->vg, nk, nv / nk, S, S * nk, S * nv,
                              hp->rms_eps);
        fc_ssm_recurrence_ctx(c, st->ssm_state, s->qg, s->kg, s->vg, s->gdec, s->beta, s->ys, nv,
                              S, 1.0f / sqrtf((float)S));
    } else {
        fc_sigmoid_ctx(c, s->beta, n * nv);
        fc_ssm_decay_gate_nx_ctx(c, s->alpha, d->dt, d->a, s->gdec, nv, n);
        fc_ssm_conv1d_silu_seq_ctx(c, s->qkv, d->conv1d, st->conv_state, s->conv_out, g->loc.conv,
                                   hp->ssm_conv, n, NULL);
        fc_ssm_qknorm_gqa_nx_ctx(c, s->conv_out, s->qg, s->kg, s->vg, nk, nv / nk, S, S * nk,
                                 S * nv, hp->rms_eps, n);
        fc_ssm_recurrence_seq_ctx(c, st->ssm_state, s->qg, s->kg, s->vg, s->gdec, s->beta, s->ys,
                                  nv, S, n, 1.0f / sqrtf((float)S), NULL);
    }
    return fc_ssm_gated_norm_gate_ctx(c, s->ys, d->norm, s->z, s->core_l, n * nv, S, hp->rms_eps,
                                      1);
}

/* G3 replay dump (qwen4exp_replay.c): the indexer's scores and selected blocks, read back to the host. */
static int qsa_dump_selection(fc_cuda_ctx *c, const pn_q4c_scratch *s, int il, int pos, int cr, int budget) {
    const int n_blocks = (pos + 1) / cr;
    float *scores = malloc((size_t)n_blocks * sizeof(float));
    int *sel = malloc((size_t)budget * sizeof(int));
    const int ok = scores && sel;
    if (ok) {
        fc_sync_ctx(c);
        fc_buffer_to_cpu_n(s->scores, scores, (size_t)n_blocks * sizeof(float));
        fc_buffer_to_cpu_n(s->sel, sel, (size_t)budget * sizeof(int));
        pn_qwen4exp_idx_dump(il, pos, n_blocks, scores, sel, budget);
    }
    free(scores);
    free(sel);
    return ok ? 0 : -1;
}

/* The block indexer (whole on every rank): raw key, pooled key on a completed
 * block, and outside the exact shortcut the scores and the top budget blocks. */
static int qsa_indexer(pn_q4c *g, pn_q4c_die *dv, int p, int il, int pos) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const pn_q4c_qsa *d = &g->layers[p][il].qsa;
    const pn_q4c_layer_state *st = &g->sq->st[p][il];
    pn_q4c_scratch *s = &dv->sc;
    fc_cuda_ctx *c = dv->ctx;
    const int cr = hp->compress_ratio, budget = hp->idx_top_k / cr;
    if (pn_q4c_matvec(c, &d->idx_k, s->m, s->ki) ||
        fc_qsa_idx_key_append_ctx(c, s->ki, st->raw_ring, st->pool, g->idx_f16, d->idx_k_norm,
                                  s->rope_freq, s->pos, hp->idx_head_dim, hp->rope_dim, cr,
                                  hp->rms_eps))
        return -1;
    if ((pos + 1) / cr <= budget)   /* every block is selected: dense attention */
        return 0;
    if (pn_q4c_matvec(c, &d->idx_q, s->m, s->qi) ||
        fc_qsa_idx_score_ctx(c, s->qi, d->idx_q_norm, s->rope_freq, st->pool, g->idx_f16,
                             s->scores, s->pos, hp->idx_n_head, hp->idx_head_dim, hp->rope_dim, cr,
                             budget, hp->rms_eps, g->score_grid) ||
        fc_qsa_select_topk_ctx(c, s->scores, s->sel, s->pos, cr, budget))
        return -1;
    if (p == 0 && pn_qwen4exp_idx_dump_on())   /* G3 replay dump: rank 0's selection */
        return qsa_dump_selection(c, s, il, pos, cr, budget);
    return 0;
}

/* One token: sparse attention on m -> core_l at position pos over the rank's heads. */
static int qsa_step(pn_q4c *g, pn_q4c_die *dv, int p, int il, int pos) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const pn_q4c_qsa *d = &g->layers[p][il].qsa;
    const pn_q4c_layer_state *st = &g->sq->st[p][il];
    pn_q4c_scratch *s = &dv->sc;
    fc_cuda_ctx *c = dv->ctx;
    const int hd = hp->head_dim_k, nh = g->loc.n_head;
    if (pn_q4c_matvec(c, &d->q, s->m, s->qfull) || pn_q4c_matvec(c, &d->k, s->m, s->k) ||
        pn_q4c_matvec(c, &d->v, s->m, s->v))
        return -1;
    fc_attn_qz_split_ctx(c, s->qfull, s->q, s->zq, nh, hd, 1);
    if (pn_q4c_qsa_rope_append(g, dv, p, il, st, s->q, s->k, s->v, pos, s->pos) != 0 ||
        qsa_indexer(g, dv, p, il, pos) != 0)
        return -1;
    return pn_q4c_qsa_attend(g, dv, st, s->q, s->zq, s->pos, s->core_l);
}

int pn_q4c_qsa_rope_append(pn_q4c *g, pn_q4c_die *dv, int p, int il, const pn_q4c_layer_state *st,
                           fc_buffer *q, fc_buffer *k, fc_buffer *v, int pos, fc_buffer *dpos) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const pn_q4c_qsa *d = &g->layers[p][il].qsa;
    fc_cuda_ctx *c = dv->ctx;
    const int hd = hp->head_dim_k, nh = g->loc.n_head, nkv = g->loc.n_head_kv;
    if (!g->dpos)
        return fc_attn_qknorm_rope_ctx(c, q, k, d->q_norm, d->k_norm, nh, nkv, hd, hp->rms_eps,
                                       hp->rope_dim, pos, hp->rope_theta) ||
                       pn_q4c_kv_append(g, c, st, k, v, pos)
                   ? -1
                   : 0;
    const int sw = pn_qwen4exp_kv_shadowed(g->kv_type);
    return fc_attn_qknorm_rope_dpos_ctx(c, q, k, d->q_norm, d->k_norm, nh, nkv, hd, hp->rms_eps,
                                        hp->rope_dim, dpos, hp->rope_theta) ||
                   fc_qsa_kv_append_dpos_ctx(c, k, v, st->k_cache, st->v_cache,
                                             sw ? st->k_sink : NULL, sw ? st->v_sink : NULL,
                                             sw ? st->k_win : NULL, sw ? st->v_win : NULL, nkv, hd,
                                             g->cap, dpos, g->kv_sink, g->kv_win, g->kv_type)
               ? -1
               : 0;
}

int pn_q4c_kv_append(pn_q4c *g, fc_cuda_ctx *c, const pn_q4c_layer_state *st, fc_buffer *k,
                     fc_buffer *v, int pos) {
    const int hd = g->m->hp.head_dim_k, nkv = g->loc.n_head_kv;
    if (g->kv_type == PN_QWEN4EXP_KV_Q4) {   /* the Q4 body + its fp16 sink / window */
        fc_attn_kv_append_q4_ctx(c, k, v, st->k_cache, st->v_cache, st->k_sink, st->v_sink,
                                 st->k_win, st->v_win, nkv, hd, g->cap, pos, 1, g->kv_sink,
                                 g->kv_win);
        return 0;
    }
    if (pn_qwen4exp_kv_shadowed(g->kv_type))   /* Q8W: the Q8_0 body + its fp16 sink / window */
        return fc_qsa_kv_append_sw_ctx(c, k, v, st->k_cache, st->v_cache, st->k_sink, st->v_sink,
                                       st->k_win, st->v_win, nkv, hd, g->cap, pos, 1, g->kv_sink,
                                       g->kv_win, g->kv_type);
    return fc_qsa_kv_append_ctx(c, k, v, st->k_cache, st->v_cache, nkv, hd, g->cap, pos, 1,
                                g->kv_type);
}

int pn_q4c_qsa_attend(pn_q4c *g, pn_q4c_die *dv, const pn_q4c_layer_state *st, fc_buffer *q,
                      fc_buffer *zq, fc_buffer *pos, fc_buffer *core) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    pn_q4c_scratch *s = &dv->sc;
    const int hd = hp->head_dim_k, nh = g->loc.n_head, nkv = g->loc.n_head_kv;
    const int cr = hp->compress_ratio, budget = hp->idx_top_k / cr;
    const float scale = 1.0f / sqrtf((float)hd);
    if (pn_qwen4exp_kv_shadowed(g->kv_type))
        return fc_qsa_attn_decode_sw_ctx(dv->ctx, q, zq, st->k_cache, st->v_cache, st->k_sink,
                                         st->v_sink, st->k_win, st->v_win, s->sel, pos, s->m_scr,
                                         s->l_scr, s->acc_scr, core, nh, nkv, hd, g->cap, cr,
                                         budget, g->split_len, g->kv_sink, g->kv_win, scale,
                                         g->kv_type);
    return fc_qsa_attn_decode_kvt_ctx(dv->ctx, q, zq, st->k_cache, st->v_cache, s->sel, pos,
                                      s->m_scr, s->l_scr, s->acc_scr, core, nh, nkv, hd, g->cap,
                                      cr, budget, g->split_len, scale, g->kv_type);
}

/* n > 1 tokens at pos .. pos + n - 1: projections, q/k norm + RoPE and the KV append for every
 * row, then the chunked QSA prefill (pooled keys of the blocks completing here and the raw-key
 * ring, then per row its own selection and the sparse attention), then the sigmoid gate. */
static int qsa_prefill(pn_q4c *g, pn_q4c_die *dv, int p, int il, int pos, int n) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const pn_q4c_qsa *d = &g->layers[p][il].qsa;
    const pn_q4c_layer_state *st = &g->sq->st[p][il];
    pn_q4c_scratch *s = &dv->sc;
    fc_cuda_ctx *c = dv->ctx;
    const int hd = hp->head_dim_k, nh = g->loc.n_head, nkv = g->loc.n_head_kv;
    const int cr = hp->compress_ratio, budget = hp->idx_top_k / cr;
    if (pn_q4c_matvec_n(c, &d->q, s->m, s->qfull, n) || pn_q4c_matvec_n(c, &d->k, s->m, s->k, n) ||
        pn_q4c_matvec_n(c, &d->v, s->m, s->v, n) || pn_q4c_matvec_n(c, &d->idx_k, s->m, s->ki, n))
        return -1;
    /* indexer queries only when some row of the pass selects */
    if ((pos + n) / cr > budget && pn_q4c_matvec_n(c, &d->idx_q, s->m, s->qi, n) != 0)
        return -1;
    fc_attn_qz_split_ctx(c, s->qfull, s->q, s->zq, nh, hd, n);
    fc_qk_rms_norm_ctx(c, s->q, d->q_norm, n * nh, hd, hp->rms_eps);
    fc_qk_rms_norm_ctx(c, s->k, d->k_norm, n * nkv, hd, hp->rms_eps);
    fc_rope_neox_partial_nx_ctx(c, s->q, nh, hd, hp->rope_dim, pos, hp->rope_theta, n);
    fc_rope_neox_partial_nx_ctx(c, s->k, nkv, hd, hp->rope_dim, pos, hp->rope_theta, n);
    if (g->kv_type == PN_QWEN4EXP_KV_Q4)
        fc_attn_kv_append_q4_ctx(c, s->k, s->v, st->k_cache, st->v_cache, st->k_sink, st->v_sink,
                                 st->k_win, st->v_win, nkv, hd, g->cap, pos, n, g->kv_sink,
                                 g->kv_win);
    else if (g->kv_type == PN_QWEN4EXP_KV_Q8W) {
        if (fc_qsa_kv_append_sw_ctx(c, s->k, s->v, st->k_cache, st->v_cache, st->k_sink,
                                    st->v_sink, st->k_win, st->v_win, nkv, hd, g->cap, pos, n,
                                    g->kv_sink, g->kv_win, g->kv_type) != 0)
            return -1;
    } else if (fc_qsa_kv_append_ctx(c, s->k, s->v, st->k_cache, st->v_cache, nkv, hd, g->cap, pos,
                                  n, g->kv_type) != 0)
        return -1;
    const fc_qsa_shape shape = { hp->idx_n_head, hp->idx_head_dim, cr, budget, hp->rope_dim,
                                 hp->rms_eps, g->idx_f16, nh, nkv, hd, g->cap,
                                 1.0f / sqrtf((float)hd), g->kv_type, g->kv_sink, g->kv_win };
    const fc_qsa_prefill_bufs b = { s->ki, s->qi, st->raw_ring, st->pool, d->idx_q_norm,
                                    d->idx_k_norm, s->rope_freq, s->q, st->k_cache, st->v_cache,
                                    s->core_l, s->scores, s->sel, g->score_rows,
                                    g->cap / cr + 1, st->k_sink, st->v_sink, st->k_win,
                                    st->v_win };
    if (fc_qsa_prefill_chunk_ctx(c, &shape, &b, pos, n) != 0)
        return -1;
    fc_sigmoid_ctx(c, s->zq, n * nh * hd);
    fc_mul_ctx(c, s->core_l, s->zq, s->core_l, n * nh * hd);
    return 0;
}

/* Sparse attention on m -> core_l for n tokens from position pos over the rank's heads. */
int pn_q4c_qsa_core(pn_q4c *g, pn_q4c_die *dv, int p, int il, int pos, int n) {
    if (g->row_seq)
        return pn_q4c_qsa_core_rows(g, dv, p, il, n);
    return n == 1 ? qsa_step(g, dv, p, il, pos) : qsa_prefill(g, dv, p, il, pos, n);
}

/* The rank's output rows of ssm_out / o_proj from the gathered core. */
int pn_q4c_out_rows(pn_q4c *g, pn_q4c_die *dv, int p, int il, int n) {
    const pn_q4c_layer *l = &g->layers[p][il];
    const pn_q4c_weight *w = g->m->hp.is_recurrent[il] ? &l->gdn.out : &l->qsa.o;
    return pn_q4c_matvec_n(dv->ctx, w, dv->sc.core_f, dv->sc.half, n);
}

/* buf + off floats as a view; NULL on failure (free with fc_buffer_free_view). */
static fc_buffer *at(fc_buffer *buf, size_t off) {
    return fc_buffer_offset_view(buf, off * sizeof(float));
}

/* Token t's expert selection (top_idx / top_wt rows) read back into dv (a sync). 0 or -1. */
static int read_selection(pn_q4c *g, pn_q4c_die *dv, int t) {
    const size_t k = (size_t)g->m->hp.n_expert_used;
    pn_q4c_scratch *s = &dv->sc;
    fc_sync_ctx(dv->ctx);
    if (t == 0) {
        fc_buffer_to_cpu_n(s->top_idx, dv->top_idx, k * sizeof(int));
        fc_buffer_to_cpu_n(s->top_wt, dv->top_wt, k * sizeof(float));
        return 0;
    }
    fc_buffer *ti = fc_buffer_offset_view(s->top_idx, (size_t)t * k * sizeof(int));
    fc_buffer *tw = at(s->top_wt, (size_t)t * k);
    if (ti && tw) {
        fc_buffer_to_cpu_n(ti, dv->top_idx, k * sizeof(int));
        fc_buffer_to_cpu_n(tw, dv->top_wt, k * sizeof(float));
    }
    fc_buffer_free_view(ti);
    fc_buffer_free_view(tw);
    return ti && tw ? 0 : -1;
}

/* Routed gate / up one expert at a time (the grouped kernels refuse the shape): per token its
 * selection read back and its k rows of hidl filled. */
static int moe_up_fallback(pn_q4c *g, pn_q4c_die *dv, const pn_q4c_moe *d, int n) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    pn_q4c_scratch *s = &dv->sc;
    fc_cuda_ctx *c = dv->ctx;
    const int k = hp->n_expert_used, ffl = g->loc.ff;
    for (int t = 0; t < n; t++) {
        fc_buffer *x = n == 1 ? s->m : at(s->m, (size_t)t * (size_t)hp->n_embd);
        int rc = x ? read_selection(g, dv, t) : -1;
        for (int j = 0; j < k && rc == 0; j++) {
            const int e = dv->top_idx[j];
            fc_buffer *row = n == 1 ? s->hidl_row[j] : at(s->hidl, ((size_t)t * k + j) * ffl);
            rc = !row || e < 0 || e >= hp->n_expert || pn_q4c_matvec(c, &d->gate_exp[e], x, s->sh_gate) ||
                 pn_q4c_matvec(c, &d->up_exp[e], x, s->sh_up) ? -1 : 0;
            if (rc == 0)
                fc_moe_silu_mul_ctx(c, s->sh_gate, s->sh_up, row, ffl);
            if (n > 1)
                fc_buffer_free_view(row);
        }
        if (n > 1)
            fc_buffer_free_view(x);
        if (rc != 0)
            return -1;
    }
    return 0;
}

/* G3 replay dump: the router logits (before the soft-max) and the experts the kernel chose, one token. */
static int router_dump_choice(fc_cuda_ctx *c, const pn_q4c_scratch *s, int il, int pos, int n_expert, int k) {
    float *logits = malloc((size_t)n_expert * sizeof(float));
    int top[64];
    if (!logits || k > 64) {
        free(logits);
        return -1;
    }
    fc_sync_ctx(c);
    fc_buffer_to_cpu_n(s->logits_r, logits, (size_t)n_expert * sizeof(float));
    fc_moe_router_topk_ctx(c, s->logits_r, s->top_idx, s->top_wt, n_expert, k, 1.0f);
    fc_sync_ctx(c);
    fc_buffer_to_cpu_n(s->top_idx, top, (size_t)k * sizeof(int));
    pn_qwen4exp_router_dump(il, pos, n_expert, logits, top, k);
    free(logits);
    return 0;
}

/* Router (whole) and the rank's gate / up rows of the selected experts (hidl rows 0..n*k-1)
 * and of the shared expert (rows n*k ..). */
int pn_q4c_moe_up(pn_q4c *g, pn_q4c_die *dv, int p, int il, int n) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const pn_q4c_moe *d = &g->layers[p][il].moe;
    pn_q4c_scratch *s = &dv->sc;
    fc_cuda_ctx *c = dv->ctx;
    const int k = hp->n_expert_used, ffl = g->loc.ff;
    if (pn_q4c_matvec_n(c, &d->router, s->m, s->logits_r, n) != 0)
        return -1;
    if (n == 1 && p == 0 && pn_qwen4exp_router_dump_on()) {   /* G3 replay dump: rank 0's routing */
        if (router_dump_choice(c, s, il, g->sq->n, hp->n_expert, k) != 0)
            return -1;
    } else if (n == 1)
        fc_moe_router_topk_ctx(c, s->logits_r, s->top_idx, s->top_wt, hp->n_expert, k, 1.0f);
    else
        fc_moe_router_topk_nx_ctx(c, s->logits_r, s->top_idx, s->top_wt, hp->n_expert, k, 1.0f, n);
    if (!d->grouped) {
        if (moe_up_fallback(g, dv, d, n) != 0)
            return -1;
    } else if (n == 1) {
        if (fc_moe_gateup_ctx(c, d->exp_type, d->gate_all, d->up_all, s->m, s->top_idx, s->hidl,
                              k, ffl, hp->n_embd, d->gate_up_stride) != 0)
            return -1;
    } else {
        int done = 0;   /* the dedup kernel reads each selected expert once for the pass */
        const int wmax = fc_moe_dedup_wmax(hp->n_expert, k, n, n);
        if (s->wlist && d->exp_type == GGUF_QUANT_Q8_0 && n * k >= hp->n_expert && wmax > 0 &&
            wmax <= g->dedup_wmax) {
            fc_moe_dedup_build_ctx(c, s->top_idx, s->ecount, s->ereq, hp->n_expert, k, n, n);
            fc_moe_dedup_build_wl_ctx(c, s->ecount, s->wlist, hp->n_expert, wmax);
            done = fc_moe_gateup_q80_dedup_ctx(c, d->gate_all, d->up_all, s->m, s->ereq, s->wlist,
                                               s->hidl, k, ffl, hp->n_embd, d->gate_up_stride,
                                               wmax, n) == 0;
        }
        if (!done && fc_moe_gateup_nx_ctx(c, d->exp_type, d->gate_all, d->up_all, s->m, s->top_idx,
                                          s->hidl, k, ffl, hp->n_embd, d->gate_up_stride, n) != 0)
            return -1;
    }
    fc_buffer *sh = n == 1 ? s->hidl_row[k] : at(s->hidl, (size_t)n * k * ffl);
    fc_buffer *sg = s->sh_gate, *su = s->sh_up;
    pn_q4c_mk_group_begin(g, c, 1);   /* the shared expert's gate and up: one input, two outputs */
    const int rc = !sh || pn_q4c_matvec_n(c, &d->gate_shexp, s->m, sg, n) ||
                   pn_q4c_matvec_n(c, &d->up_shexp, s->m, su, n) ? -1 : 0;
    pn_q4c_mk_group_end(g, c);
    if (rc == 0)
        fc_moe_silu_mul_ctx(c, sg, su, sh, n * g->loc.sff);
    if (n > 1)
        fc_buffer_free_view(sh);
    return rc;
}

/* The rank's down rows over the gathered hidden: routed (mol rows 0..n-1), shared (n..). */
int pn_q4c_moe_down(pn_q4c *g, pn_q4c_die *dv, int p, int il, int n) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const pn_q4c_moe *d = &g->layers[p][il].moe;
    pn_q4c_scratch *s = &dv->sc;
    fc_cuda_ctx *c = dv->ctx;
    const int k = hp->n_expert_used, out = g->loc.out, ff = hp->expert_ff;
    if (d->grouped && n == 1) {
        fc_moe_down_accum_ctx(c, d->exp_type, d->down_all, s->hidf, s->top_idx, s->top_wt, s->mol,
                              k, out, ff, d->down_stride);
    } else if (d->grouped) {
        fc_moe_down_accum_nx_ctx(c, d->exp_type, d->down_all, s->hidf, s->top_idx, s->top_wt,
                                 s->mol, k, out, ff, d->down_stride, n);
    } else {
        for (int t = 0; t < n; t++) {
            fc_buffer *o = n == 1 ? s->mol : at(s->mol, (size_t)t * out);
            /* one token: the selection moe_up read back; else token t's */
            int rc = !o ? -1 : n > 1 ? read_selection(g, dv, t) : 0;
            if (rc == 0)
                fc_buffer_copy_d2d_ctx(c, o, 0, s->zero_e, 0, (size_t)out * sizeof(float));
            for (int j = 0; j < k && rc == 0; j++) {
                fc_buffer *h = n == 1 ? s->hidf_row[j] : at(s->hidf, ((size_t)t * k + j) * ff);
                rc = !h || pn_q4c_matvec(c, &d->down_exp[dv->top_idx[j]], h, s->exp_out) ? -1 : 0;
                if (rc == 0)
                    fc_moe_weighted_add_ctx(c, s->exp_out, o, dv->top_wt[j], out);
                if (n > 1)
                    fc_buffer_free_view(h);
            }
            if (n > 1)
                fc_buffer_free_view(o);
            if (rc != 0)
                return -1;
        }
    }
    if (n == 1)
        return pn_q4c_matvec(c, &d->down_shexp, s->hidf_row[k], s->mol_sh);
    fc_buffer *hs = at(s->hidf, (size_t)n * k * ff), *os = at(s->mol, (size_t)n * out);
    const int rc = hs && os ? pn_q4c_matvec_n(c, &d->down_shexp, hs, os, n) : -1;
    fc_buffer_free_view(hs);
    fc_buffer_free_view(os);
    return rc;
}

/* y = routed + sigmoid(gate . m) * shared, on the gathered rows. */
int pn_q4c_moe_combine(pn_q4c *g, pn_q4c_die *dv, int p, int il, int n) {
    const int e = g->m->hp.n_embd;
    pn_q4c_scratch *s = &dv->sc;
    fc_buffer *gate = g->layers[p][il].moe.gate_inp_shexp;
    if (n == 1) {
        fc_moe_shexp_dot_gate_ctx(dv->ctx, gate, s->m, s->mof_sh, e);
        fc_add_ctx(dv->ctx, s->mof, s->mof_sh, s->y, e);
        return 0;
    }
    fc_buffer *sh = at(s->mof, (size_t)n * e);
    if (!sh)
        return -1;
    fc_moe_shexp_dot_gate_nx_ctx(dv->ctx, gate, s->m, sh, e, n);
    fc_add_ctx(dv->ctx, s->mof, sh, s->y, n * e);
    fc_buffer_free_view(sh);
    return 0;
}

/* The engram rows of n tokens (host hash, in order; a batched step's row t on its own
 * sequence's history) and every shard's gather on its die. */
int pn_q4c_engram_issue(pn_q4c *g, const uint32_t *tokens, int n) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const size_t nh = (size_t)hp->ple_n_heads;
    uint64_t *rows = (uint64_t *)g->xfer_host;   /* n * nh ids fit: xfer_host >= rows * hcd floats */
    for (int t = 0; t < n; t++) {
        pn_qwen4exp_ple_ctx *hist = &(g->row_seq ? &g->seq[g->row_seq[t]] : g->sq)->ple_ctx;
        pn_qwen4exp_ple_rows(hp, hist, tokens[t], rows + (size_t)t * nh);
        pn_qwen4exp_ple_ctx_push(hist, hp, tokens[t]);
    }
    for (int i = 0; i < g->n_shard; i++) {
        pn_q4c_shard *sh = &g->shard[i];
        if (pn_q4c_upload(g, sh->ctx, sh->rows, rows, (size_t)n * nh * sizeof(uint64_t)) != 0)
            return -1;
        const int rc = g->m->engram.coded
                           ? fc_ple_gather_q80r_ctx(sh->ctx, &sh->q80r, sh->rows, sh->part,
                                                    sh->mask, NULL, n, hp->ple_n_heads,
                                                    hp->ple_head_dim, sh->row_begin, sh->row_end)
                           : fc_ple_gather_q80_ctx(sh->ctx, sh->table, sh->rows, sh->part,
                                                   sh->mask, n, hp->ple_n_heads,
                                                   hp->ple_head_dim, sh->row_begin, sh->row_end);
        if (rc != 0)
            return -1;
    }
    return 0;
}

/* The PLE layer on n rows of X on rank p of the PLE stage: every shard's partial lands on dv,
 * the owner select builds the engram vectors, then the layer. */
int pn_q4c_ple_layer(pn_q4c *g, pn_q4c_die *dv, int p, fc_buffer *X, int n) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    pn_q4c_scratch *s = &dv->sc;
    fc_buffer *parts[FC_PLE_MAX_SHARDS], *masks[FC_PLE_MAX_SHARDS];
    const size_t pb = (size_t)n * (size_t)hp->ple_n_heads * (size_t)hp->ple_head_dim * sizeof(float);
    const int zero = 0;
    for (int i = 0; i < g->n_shard; i++) {
        pn_q4c_shard *sh = &g->shard[i];
        parts[i] = sh->ctx == dv->ctx ? sh->part : dv->part[i];
        masks[i] = sh->ctx == dv->ctx ? sh->mask : dv->mask[i];
        if (sh->ctx != dv->ctx &&
            (pn_q4c_xfer(g, sh->ctx, sh->part, dv->ctx, parts[i], pb) != 0 ||
             pn_q4c_xfer(g, sh->ctx, sh->mask, dv->ctx, masks[i], (size_t)n * sizeof(uint64_t)) != 0))
            return -1;
    }
    if (pn_q4c_upload(g, dv->ctx, s->err, &zero, sizeof(int)) != 0)
        return -1;
    if (fc_ple_combine_ctx(dv->ctx, parts, masks, g->n_shard, s->e, s->err, n, hp->ple_n_heads,
                           hp->ple_head_dim) != 0)
        return -1;
    if (g->row_seq)
        return pn_q4c_ple_apply_rows(g, dv, p, X, n);
    return fc_ple_apply_ctx(dv->ctx, &g->ple[p].w, s->e, X, g->sq->ring[p],
                            g->sq->n % FC_PLE_RING_TOKENS, s->ple_scr, n);
}

/* streams <- token_embd[token] (a one-head Q8_0 row gather), copied to every stream. One
 * token gathers into stream 0 of X; n tokens into e, then one strided copy per stream. */
int pn_q4c_embed(pn_q4c *g, fc_cuda_ctx *ctx, fc_buffer *embd, fc_buffer *tok, fc_buffer *mask1,
                 fc_buffer *e, const uint32_t *tokens, int n, fc_buffer *X) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const size_t eb = (size_t)hp->n_embd * sizeof(float), hcb = (size_t)hp->hc_count * eb;
    uint64_t *id = (uint64_t *)g->xfer_host;
    for (int t = 0; t < n; t++)
        id[t] = tokens[t];
    if (pn_q4c_upload(g, ctx, tok, id, (size_t)n * sizeof(uint64_t)) != 0)
        return -1;
    if (n == 1) {
        if (fc_ple_gather_q80_ctx(ctx, embd, tok, X, mask1, 1, 1, hp->n_embd, 0,
                                  (unsigned long long)hp->n_vocab) != 0)
            return -1;
        for (int st = 1; st < hp->hc_count; st++)
            fc_buffer_copy_d2d_ctx(ctx, X, (size_t)st * eb, X, 0, eb);
        return 0;
    }
    if (fc_ple_gather_q80_ctx(ctx, embd, tok, e, mask1, n, 1, hp->n_embd, 0,
                              (unsigned long long)hp->n_vocab) != 0)
        return -1;
    for (int st = 0; st < hp->hc_count; st++)
        if (fc_buffer_copy_2d_async(X, (size_t)st * eb, hcb, e, 0, eb, eb, (size_t)n, ctx) != 0)
            return -1;
    return 0;
}

/* One mixer on n rows of X[cur]. With inject_prev the pending block output y is combined
 * first, fused, into X[1 - cur]; the caller makes that current. */
int pn_q4c_mix(pn_q4c *g, pn_q4c_die *dv, const pn_q4c_hc *w, int cur, fc_buffer *inject_prev,
               fc_buffer *inject_out, int n) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    pn_q4c_scratch *s = &dv->sc;
    const fc_hc_dims dims = { hp->n_embd, hp->hc_count, hp->hc_low_rank, hp->rms_eps };
    const fc_hc_io io = { s->X[cur], inject_prev ? s->y : NULL, inject_prev,
                          inject_prev ? s->X[1 - cur] : NULL, s->m, inject_out, s->xn, s->lo };
    return fc_hc_mix_ctx(dv->ctx, &dims, &w->w, &io, n);
}

#endif /* USE_CUDA */
