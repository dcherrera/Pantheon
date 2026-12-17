/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_forward_cuda.c
 * @brief  Qwen4 K80 forward: embed -> hc streams -> layers over pipeline stages -> head.
 *
 * The same layer loop as the CPU reference (qwen4exp_forward.c) on foundry's
 * kernels: hyper-connection mixers (5a) with the previous block's combine fused into the
 * next mixer, the PLE layer and on-die engram gather (5b), QSA decode (5c), the Qwen3.6
 * GDN kernels with the sigmoid output gate (5d) and the Qwen3.6 MoE kernels. The token
 * embedding is a one-head row gather of token_embd. Only the 16 engram row ids and the
 * position go up per token; the logits come back.
 *
 * Layout: n_stage pipeline stages run the layers in order (an even split); each stage is
 * one die or a rank pair splitting heads and output rows (qwen4exp_cuda_tp.c). The residual
 * X and the pending block output (y, inject) cross a stage boundary, so the math is the same
 * as one die. The engram table is split into row shards (pn_qwen4exp_engram_plan) on the
 * engram dies; each gathers the heads it owns at the start of the step and the partials
 * meet on the PLE stage's dies. Stage hand-offs and engram partials go through the host.
 *
 * Prefill runs passes of up to g->rows tokens through the same layer loop, layer-major: every
 * phase takes the pass's token-major rows at once (qwen4exp_cuda_blocks.c). A step is a pass
 * of one token. Only the last token's logits are computed. A pass that returns nothing (every
 * pass of a prefill but the last) ends without draining, and each stage's position goes up as
 * the pass reaches that stage, so stage s + 1 runs pass c while stage s runs pass c + 1: the
 * hand-off waits for its source die and (a blocking copy) for its destination's previous pass.
 * Every die runs the same kernels on the same inputs in the same order, so the bits are those
 * of passes run one after another.
 *
 * @status Stages x ranks + engram shards; one-token steps and batched prefill passes.
 * @issues None
 * KV cache: fp32, f16 or Q8_0 rows (opts.kv_type; foundry kv_format.cuh). Before the state is
 * allocated each trunk die's need (pn_qwen4exp_stage_state_bytes) is checked against its free
 * memory, so a cap that does not fit is refused with the numbers and the largest cap that would.
 *
 * @todo   Peer copies for the hand-offs on a board; CUDA graphs.
 */
#ifdef USE_CUDA

#include "qwen4exp_forward_cuda.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../formats/gguf_dequant.h"
#include "ingot/codec/ingot_qtensor.h"
#include "qwen35moe_kv_q4.h"
#include "qwen4exp_cuda_internal.h"

#define Q4C_SPLIT_LEN  64
#define Q4C_SCORE_GRID 52
#define Q4C_SCORE_ROWS 32   /* QSA prefill query rows scored per pass (scores [rows][cap / cr]) */

typedef struct pn_qwen4exp_cuda pn_q4c;

static fc_buffer *zeros(fc_cuda_ctx *ctx, size_t bytes) {
    void *z = calloc(1, bytes ? bytes : 1);
    fc_buffer *b = z ? fc_buffer_from_ptr_ctx(ctx, z, bytes ? bytes : 1) : NULL;
    free(z);
    return b;
}

static size_t max_sz(size_t a, size_t b) { return a > b ? a : b; }

#define Q4C_N_SCRATCH 46

/* The plain scratch buffers of s in a fixed order (scratch_alloc sizes them in it). */
static void scratch_list(pn_q4c_scratch *s, fc_buffer ***out) {
    fc_buffer **all[] = { &s->X[0], &s->X[1], &s->m, &s->y, &s->inject[0], &s->inject[1], &s->xn,
                          &s->lo, &s->qkv, &s->z, &s->beta, &s->alpha, &s->gdec, &s->conv_out,
                          &s->qg, &s->kg, &s->vg, &s->ys, &s->qfull, &s->q, &s->zq, &s->k, &s->v,
                          &s->ki, &s->qi, &s->scores, &s->sel, &s->pos, &s->m_scr, &s->l_scr,
                          &s->acc_scr, &s->logits_r, &s->top_idx, &s->top_wt, &s->sh_gate,
                          &s->sh_up, &s->exp_out, &s->e, &s->err, &s->ple_scr, &s->logits, &s->tok,
                          &s->mask1, &s->core_l, &s->hidl, &s->mol };
    _Static_assert(sizeof(all) / sizeof(all[0]) == Q4C_N_SCRATCH, "scratch list size");
    memcpy(out, all, sizeof(all));
}

/* The gathered side of each exchange (its own buffer with a rank pair, else an alias) and
 * the row views. */
static int scratch_views(pn_q4c *g, pn_q4c_die *dv) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    pn_q4c_scratch *s = &dv->sc;
    const size_t F = sizeof(float), e = (size_t)hp->n_embd, k = (size_t)hp->n_expert_used;
    const size_t core = max_sz((size_t)hp->n_head * (size_t)hp->head_dim_k,
                               (size_t)hp->ssm_dt_rank * (size_t)hp->ssm_state);
    const size_t n = (size_t)g->rows;
    if (g->n_rank == 2) {
        s->core_f = fc_buffer_alloc_ctx(dv->ctx, n * core * F);
        s->half = fc_buffer_alloc_ctx(dv->ctx, n * (size_t)g->loc.out * F);
        s->hidf = fc_buffer_alloc_ctx(dv->ctx, n * (k + 1) * (size_t)hp->expert_ff * F);
        s->mof = fc_buffer_alloc_ctx(dv->ctx, n * 2 * e * F);
        if (!s->core_f || !s->half || !s->hidf || !s->mof)
            return -1;
    } else {
        s->core_f = s->core_l;
        s->half = s->y;
        s->hidf = s->hidl;
        s->mof = s->mol;
    }
    for (size_t j = 0; j <= k; j++) {
        s->hidl_row[j] = fc_buffer_offset_view(s->hidl, j * (size_t)g->loc.ff * F);
        s->hidf_row[j] = fc_buffer_offset_view(s->hidf, j * (size_t)hp->expert_ff * F);
        if (!s->hidl_row[j] || !s->hidf_row[j])
            return -1;
    }
    s->mol_sh = fc_buffer_offset_view(s->mol, (size_t)g->loc.out * F);
    s->mof_sh = fc_buffer_offset_view(s->mof, e * F);
    return s->mol_sh && s->mof_sh ? 0 : -1;
}

/* Every scratch buffer of one trunk die, sized for a pass of g->rows tokens and the rank's
 * share; the decode-only pieces (split partials, the step's scores) for one token. */
static int scratch_alloc(pn_q4c *g, pn_q4c_die *dv) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const pn_q4c_local *L = &g->loc;
    pn_q4c_scratch *s = &dv->sc;
    const size_t F = sizeof(float), e = (size_t)hp->n_embd, hcd = (size_t)hp->hc_count * e;
    const size_t S = (size_t)hp->ssm_state, hd = (size_t)hp->head_dim_k, vh = (size_t)L->nv * S;
    const size_t nq = (size_t)L->n_head * hd, nkv = (size_t)L->n_head_kv * hd;
    const size_t ku = (size_t)hp->n_expert_used, budget = (size_t)(hp->idx_top_k / hp->compress_ratio);
    const size_t sp = (size_t)L->n_head * (size_t)g->splits, ffl = (size_t)L->ff;
    const size_t n = (size_t)g->rows, ld = (size_t)g->cap / (size_t)hp->compress_ratio + 1;
    const size_t sr = n > 1 ? (size_t)g->score_rows : 1;
    const size_t bytes[Q4C_N_SCRATCH] = {
        n * hcd * F, n * hcd * F, n * e * F, n * e * F, n * 4 * F, n * 4 * F, n * hcd * F,
        n * (size_t)hp->hc_low_rank * F, n * (size_t)L->conv * F, n * vh * F,
        n * (size_t)L->nv * F, n * (size_t)L->nv * F, n * (size_t)L->nv * F,
        n * (size_t)L->conv * F, n * vh * F, n * vh * F, n * vh * F, n * vh * F, n * 2 * nq * F,
        n * nq * F, n * nq * F, n * nkv * F, n * nkv * F, n * (size_t)hp->idx_head_dim * F,
        n * (size_t)hp->idx_n_head * (size_t)hp->idx_head_dim * F, sr * ld * F,
        sr * budget * sizeof(int), sizeof(int), sp * F, sp * F, sp * hd * F,
        n * (size_t)hp->n_expert * F, n * ku * sizeof(int), n * ku * F,
        n * max_sz(ffl, (size_t)L->sff) * F, n * max_sz(ffl, (size_t)L->sff) * F,
        (size_t)L->out * F, n * e * F, sizeof(int),
        fc_ple_scratch_bytes(hp->hc_count, hp->n_embd, (int)n), (size_t)L->vocab * F,
        n * sizeof(uint64_t), n * sizeof(uint64_t), n * max_sz(nq, vh) * F,
        n * (ku + 1) * ffl * F, n * 2 * (size_t)L->out * F };
    fc_buffer **slot[Q4C_N_SCRATCH];
    scratch_list(s, slot);
    for (size_t i = 0; i < Q4C_N_SCRATCH; i++)
        if (!(*slot[i] = fc_buffer_alloc_ctx(dv->ctx, bytes[i])))
            return -1;
    float freq[128] = { 0 };
    for (int i = 0; i < hp->rope_dim / 2; i++)
        freq[i] = powf(hp->rope_theta, -2.0f * (float)i / (float)hp->rope_dim);
    s->rope_freq = fc_buffer_from_ptr_ctx(dv->ctx, freq, sizeof(freq));
    s->zero_e = zeros(dv->ctx, e * F);
    if (g->dedup_wmax > 0) {   /* expert request lists of a pass (fc_moe_dedup_build) */
        s->ecount = fc_buffer_alloc_ctx(dv->ctx, (size_t)hp->n_expert * sizeof(int32_t));
        s->ereq = fc_buffer_alloc_ctx(dv->ctx, (size_t)hp->n_expert * n * sizeof(int32_t));
        s->wlist = fc_buffer_alloc_ctx(dv->ctx, (size_t)g->dedup_wmax * 2 * sizeof(int32_t));
        if (!s->ecount || !s->ereq || !s->wlist)
            return -1;
    }
    return s->rope_freq && s->zero_e ? scratch_views(g, dv) : -1;
}

static void scratch_free(pn_q4c_scratch *s, int n_rank) {
    for (int j = 0; j <= PN_Q4C_MAX_TOPK; j++) {
        fc_buffer_free_view(s->hidl_row[j]);
        fc_buffer_free_view(s->hidf_row[j]);
    }
    fc_buffer_free_view(s->mol_sh);
    fc_buffer_free_view(s->mof_sh);
    if (n_rank == 2) {
        fc_buffer_free(s->core_f);
        fc_buffer_free(s->half);
        fc_buffer_free(s->hidf);
        fc_buffer_free(s->mof);
    }
    fc_buffer **slot[Q4C_N_SCRATCH];
    scratch_list(s, slot);
    for (size_t i = 0; i < Q4C_N_SCRATCH; i++)
        fc_buffer_free(*slot[i]);
    fc_buffer_free(s->sync);
    fc_buffer_free(s->ecount);
    fc_buffer_free(s->ereq);
    fc_buffer_free(s->wlist);
    fc_buffer_free(s->rope_freq);
    fc_buffer_free(s->zero_e);
    memset(s, 0, sizeof(*s));
}

_Static_assert(PN_QWEN4EXP_KV_FP32 == FC_KV_FP32 && PN_QWEN4EXP_KV_F16 == FC_KV_F16 &&
                   PN_QWEN4EXP_KV_Q8 == FC_KV_Q8 && PN_QWEN4EXP_KV_Q4 == FC_KV_Q4 &&
                   PN_QWEN4EXP_KV_Q8W == FC_KV_Q8W,
               "one KV type numbering with foundry");

#define Q4C_ALLOC_PAD (2u << 20)   /* per state buffer: the driver's allocation granularity */

/* The allocation pad of stage s's state: Q4C_ALLOC_PAD per buffer, 4 per QSA layer (8 with Q4 /
 * Q8W's shadow). */
static uint64_t state_pad(const pn_q4c *g, int s) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    uint64_t n = 0;
    for (int il = g->layer_lo[s]; il < g->layer_lo[s + 1]; il++)
        n += !hp->is_recurrent[il];
    return n * (pn_qwen4exp_kv_shadowed(g->kv_type) ? 8u : 4u) * (uint64_t)Q4C_ALLOC_PAD;
}


/* Bytes a trunk die of stage s holds for a cap-token sequence: the QSA state, plus the QSA
 * prefill score rows (scratch sized by cap). */
static uint64_t cap_bytes(const pn_q4c *g, int s, int cap) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const uint64_t scores = (g->rows > 1 ? (uint64_t)g->score_rows : 1) *
                            ((uint64_t)cap / (uint64_t)hp->compress_ratio + 1) * sizeof(float);
    return pn_qwen4exp_stage_state_bytes(hp, g->n_stage, g->n_rank, s, g->kv_type, g->idx_f16,
                                         cap) + scores;
}

/* The largest cap whose stage-s bytes fit in avail (0 if none). */
static int fit_cap(const pn_q4c *g, int s, uint64_t avail) {
    int lo = 0, hi = 1 << 24;
    while (lo < hi) {
        const int mid = lo + (hi - lo + 1) / 2;
        if (cap_bytes(g, s, mid) <= avail)
            lo = mid;
        else
            hi = mid - 1;
    }
    return lo;
}

/* Per trunk die: the QSA state of its stage at g->cap against its free memory (after the
 * weights and scratch). Prints one line per die; -1 when a die is short. */
static int state_fit(pn_q4c *g) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    int short_die = 0;
    for (int s = 0; s < g->n_stage; s++)
        for (int p = 0; p < g->n_rank; p++) {
            pn_q4c_die *dv = &g->die[s][p];
            size_t free_b = 0, total_b = 0;
            if (fc_mem_info_ctx(dv->ctx, &free_b, &total_b) != 0)
                return -1;
            const uint64_t need = pn_qwen4exp_stage_state_bytes(hp, g->n_stage, g->n_rank, s,
                                                                g->kv_type, g->idx_f16, g->cap);
            const uint64_t pad = state_pad(g, s);
            const uint64_t avail = free_b > pad ? free_b - pad : 0;
            /* the score rows of this cap are already allocated: count them back in */
            const uint64_t sc = cap_bytes(g, s, g->cap) - need;
            const int most = fit_cap(g, s, avail + sc);
            fprintf(stderr, "qwen4exp cuda: die %d (stage %d rank %d): KV %s, cap %d needs %llu MiB "
                    "of QSA state, %zu MiB free; holds up to %d tokens\n", dv->device, s, p,
                    pn_qwen4exp_kv_name(g->kv_type), g->cap, (unsigned long long)(need >> 20),
                    free_b >> 20, most);
            short_die |= need > avail;   /* a stage without QSA layers needs 0 */
        }
    if (short_die)
        fprintf(stderr, "qwen4exp cuda: cap %d with %s KV does not fit (largest per die above)\n",
                g->cap, pn_qwen4exp_kv_name(g->kv_type));
    return short_die ? -1 : 0;
}

/* One rank's zeroed recurrent / cache state of every layer (the rank's heads). 0 or -1. */
static int seq_layers_alloc(pn_q4c *g, pn_q4c_layer_state *layer_st, int p) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const size_t F = sizeof(float), ie = g->idx_f16 ? 2 : F;
    const size_t S = (size_t)hp->ssm_state;
    const size_t kv = (size_t)g->loc.n_head_kv * pn_qwen4exp_kv_row_bytes(g->kv_type, hp->head_dim_k);
    for (int il = 0; il < hp->n_layer + g->mtp; il++) {
        pn_q4c_layer_state *st = &layer_st[il];
        fc_cuda_ctx *c = g->layers[p][il].ctx;
        const size_t mark = pn_q4c_ledger_mark(c);
        if (hp->is_recurrent[il]) {
            st->conv_state = zeros(c, (size_t)g->loc.conv * (size_t)(hp->ssm_conv - 1) * F);
            st->ssm_state = zeros(c, S * S * (size_t)g->loc.nv * F);
            if (!st->conv_state || !st->ssm_state)
                return -1;
            pn_q4c_ledger_add(g, c, PN_Q4C_MEM_STATE, mark);
            continue;
        }
        st->k_cache = zeros(c, kv * (size_t)g->cap);
        st->v_cache = zeros(c, kv * (size_t)g->cap);
        if (pn_qwen4exp_kv_shadowed(g->kv_type)) {   /* fp16 sink + window ring per KV head */
            const size_t hb = (size_t)g->loc.n_head_kv * (size_t)hp->head_dim_k * 2;
            st->k_sink = zeros(c, hb * PN_KVQ4_SINKMAX);
            st->v_sink = zeros(c, hb * PN_KVQ4_SINKMAX);
            st->k_win = zeros(c, hb * PN_KVQ4_WMAX);
            st->v_win = zeros(c, hb * PN_KVQ4_WMAX);
            if (!st->k_sink || !st->v_sink || !st->k_win || !st->v_win)
                return -1;
        }
        st->raw_ring = zeros(c, (size_t)hp->compress_ratio * (size_t)hp->idx_head_dim * ie);
        st->pool = zeros(c, ((size_t)g->cap / (size_t)hp->compress_ratio + 1) *
                                (size_t)hp->idx_head_dim * ie);
        if (!st->k_cache || !st->v_cache || !st->raw_ring || !st->pool)
            return -1;
        pn_q4c_ledger_add(g, c, PN_Q4C_MEM_STATE, mark);
    }
    return 0;
}

int pn_q4c_seq_alloc(pn_q4c *g, pn_q4c_seq *q) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const size_t hcd = (size_t)hp->hc_count * (size_t)hp->n_embd;
    memset(q, 0, sizeof(*q));
    if (g->mtp && (!(q->mtp_h = calloc(hcd, sizeof(float))) ||
                   !(q->mtp_qh = calloc(PN_Q4C_MTP_QUEUE * hcd, sizeof(float)))))
        goto fail;
    for (int p = 0; p < g->n_rank; p++) {
        q->st[p] = calloc((size_t)(hp->n_layer + g->mtp), sizeof(*q->st[p]));
        if (!q->st[p] || seq_layers_alloc(g, q->st[p], p) != 0)
            goto fail;
        if (hp->ple_layer >= 0 &&
            !(q->ring[p] = zeros(g->die[g->ple_stage][p].ctx,
                                 (size_t)FC_PLE_RING_TOKENS * hcd * sizeof(float))))
            goto fail;
    }
    if (hp->ple_layer >= 0)
        pn_qwen4exp_ple_ctx_init(&q->ple_ctx, hp);
    return 0;

fail:
    pn_q4c_seq_free(g, q);
    return -1;
}

void pn_q4c_seq_free(pn_q4c *g, pn_q4c_seq *q) {
    free(q->mtp_h);
    free(q->mtp_qh);
    for (int p = 0; p < 2; p++) {
        for (int il = 0; q->st[p] && il < g->m->hp.n_layer + g->mtp; il++) {
            fc_buffer *b[] = { q->st[p][il].conv_state, q->st[p][il].ssm_state, q->st[p][il].k_cache,
                               q->st[p][il].v_cache, q->st[p][il].raw_ring, q->st[p][il].pool,
                               q->st[p][il].k_sink, q->st[p][il].v_sink, q->st[p][il].k_win,
                               q->st[p][il].v_win };
            for (size_t i = 0; i < sizeof(b) / sizeof(b[0]); i++)
                fc_buffer_free(b[i]);
        }
        free(q->st[p]);
        fc_buffer_free(q->ring[p]);
    }
    memset(q, 0, sizeof(*q));
}

/* A rank's share of every split dim; 0 when a split does not divide evenly. */
static int local_dims(const pn_qwen4exp_hparams *hp, int R, pn_q4c_local *L) {
    L->n_head = hp->n_head / R;
    L->n_head_kv = hp->n_head_kv / R;
    L->nk = hp->ssm_n_group / R;
    L->nv = hp->ssm_dt_rank / R;
    L->conv = 2 * hp->ssm_state * L->nk + L->nv * hp->ssm_state;
    L->ff = hp->expert_ff / R;
    L->sff = hp->shared_ff / R;
    L->out = hp->n_embd / R;
    L->vocab = hp->n_vocab / R;
    return hp->n_head % R == 0 && hp->n_head_kv % R == 0 && hp->ssm_n_group % R == 0 &&
           hp->ssm_dt_rank % hp->ssm_n_group == 0 && hp->expert_ff % R == 0 &&
           hp->n_embd % R == 0 && hp->n_vocab % R == 0 && hp->shared_ff == hp->expert_ff &&
           (L->n_head / (L->n_head_kv ? L->n_head_kv : 1)) == hp->n_head / hp->n_head_kv;
}

static int shapes_ok(const pn_qwen4exp_hparams *hp, const pn_qwen4exp_cuda_opts *o, pn_q4c_local *L) {
    if (hp->head_dim_v != hp->head_dim_k || hp->hc_count < 1 || hp->hc_count > 4 ||
        hp->rope_dim > 256 || hp->ple_n_heads > 32 || hp->n_expert_used > PN_Q4C_MAX_TOPK) {
        fprintf(stderr, "qwen4exp cuda: unsupported shape (head dims %d/%d, hc %d)\n",
                hp->head_dim_k, hp->head_dim_v, hp->hc_count);
        return 0;
    }
    if (o->n_stage < 1 || o->n_stage > PN_Q4C_MAX_STAGES || o->n_stage > hp->n_layer ||
        (o->n_rank != 1 && o->n_rank != 2) || o->n_engram < 0 ||
        o->n_engram > FC_PLE_MAX_SHARDS || o->cap < 1 || !local_dims(hp, o->n_rank, L)) {
        fprintf(stderr, "qwen4exp cuda: bad layout (%d stages x %d ranks, %d engram dies, cap %d)\n",
                o->n_stage, o->n_rank, o->n_engram, o->cap);
        return 0;
    }
    return 1;
}

int pn_q4c_stages(const pn_q4c *g) { return g->n_stage + (g->mtp ? 1 : 0); }

int pn_q4c_gdn_index(const pn_q4c *g, int s, int il) {
    int k = 0;
    for (int j = g->layer_lo[s]; j < il; j++)
        k += g->m->hp.is_recurrent[j];
    return k;
}

int pn_q4c_stage_of(const pn_q4c *g, int il) {
    if (il >= g->m->hp.n_layer)   /* the MTP block */
        return g->n_stage;
    int s = 0;
    while (s + 1 < g->n_stage && il >= g->layer_lo[s + 1])
        s++;
    return s;
}

int pn_q4c_xfer(pn_q4c *g, fc_cuda_ctx *src_ctx, fc_buffer *src, fc_cuda_ctx *dst_ctx,
                fc_buffer *dst, size_t bytes) {
    if (src_ctx == dst_ctx) {
        fc_buffer_copy_d2d_ctx(src_ctx, dst, 0, src, 0, bytes);
        return 0;
    }
    if (pn_q4c_dx_on(g)) {   /* ordered on the two streams: no host wait */
        const int rc = pn_q4c_dx_copy(g, src_ctx, src, dst_ctx, dst, bytes);
        if (rc <= 0)
            return rc;
    }
    fc_sync_ctx(src_ctx);
    fc_buffer_to_cpu_n(src, g->xfer_host, bytes);
    fc_buffer_from_cpu_n(dst, g->xfer_host, bytes);
    return 0;
}

/* Trunk dies (contexts, even layer split) and engram shards (row plan by free memory). */
/* g->dpos: every trunk die has the device-position QSA kernels for the KV type (foundry's
 * fc_qsa_dpos_available_ctx) and PN_QWEN4_DPOS is not 0. */
static void dpos_init(pn_q4c *g) {
    const char *e = getenv("PN_QWEN4_DPOS");
    g->dpos = !(e && e[0] == '0');
    for (int s = 0; g->dpos && s < g->n_stage; s++)
        for (int p = 0; p < g->n_rank; p++)
            g->dpos &= fc_qsa_dpos_available_ctx(g->die[s][p].ctx, g->kv_type);
}

static int dies_init(pn_q4c *g, const pn_qwen4exp_cuda_opts *o) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    g->n_stage = o->n_stage;
    g->n_rank = o->n_rank;
    for (int s = 0; s <= g->n_stage; s++)
        g->layer_lo[s] = s * hp->n_layer / g->n_stage;
    for (int s = 0; s < g->n_stage; s++)
        for (int p = 0; p < g->n_rank; p++) {
            pn_q4c_die *dv = &g->die[s][p];
            dv->device = o->stage_device[s * g->n_rank + p];
            dv->ctx = fc_cuda_init_device_flags(dv->device, g->ctx_flags);
            if (!dv->ctx || !fc_hc_available_ctx(dv->ctx) || !fc_qsa_decode_available_ctx(dv->ctx)) {
                fprintf(stderr, "qwen4exp cuda: device %d or the HC / QSA kernels are not available\n",
                        dv->device);
                return -1;
            }
            if (!fc_qsa_kv_available_ctx(dv->ctx, g->kv_type)) {
                fprintf(stderr, "qwen4exp cuda: device %d has no %s KV kernels (foundry PTX too old)\n",
                        dv->device, pn_qwen4exp_kv_name(g->kv_type));
                return -1;
            }
            if (g->rows > 1 && !fc_qsa_prefill_available_ctx(dv->ctx)) {
                fprintf(stderr, "qwen4exp cuda: device %d has no QSA prefill kernels: prefill runs "
                        "as steps\n", dv->device);
                g->rows = 1;
            }
        }
    if (hp->ple_layer < 0)
        return 0;
    g->ple_stage = pn_q4c_stage_of(g, hp->ple_layer);
    g->n_shard = o->n_engram ? o->n_engram : 1;
    uint64_t cap[FC_PLE_MAX_SHARDS], begin[FC_PLE_MAX_SHARDS + 1];
    /* bytes per row on a die: raw Q8_0, or a coded table's mean (rounded up) */
    uint64_t row_bytes = pn_gguf_type_size(g->m->engram.type, (size_t)hp->ple_head_dim);
    uint64_t rpb = 1;
    if (g->m->engram.coded) {
        uint64_t blocks = 0;
        const uint8_t *area = ingot_qrow_reader_area(g->m->engram.coded, &blocks);
        const uint64_t bytes = 8 * (blocks + 1) + ingot_load_u64(area + 8 * blocks);
        row_bytes = (bytes + g->m->engram.ne[1] - 1) / g->m->engram.ne[1];
        rpb = ingot_qrow_reader_rows_per_block(g->m->engram.coded);
    }
    for (int i = 0; i < g->n_shard; i++) {
        pn_q4c_shard *sh = &g->shard[i];
        size_t free_b = 0, total_b = 0;
        sh->own_ctx = o->n_engram > 0;
        sh->device = sh->own_ctx ? o->engram_device[i] : g->die[g->ple_stage][0].device;
        sh->ctx = sh->own_ctx ? fc_cuda_init_device_flags(sh->device, g->ctx_flags)
                              : g->die[g->ple_stage][0].ctx;
        if (!sh->ctx || fc_mem_info_ctx(sh->ctx, &free_b, &total_b) != 0)
            return -1;
        const uint64_t side = pn_q4c_side_bytes(g, i);   /* embedding / lm_head share */
        cap[i] = (free_b > side ? free_b - side : 0) / row_bytes;
    }
    if (pn_qwen4exp_engram_plan(g->m->engram.ne[1], g->n_shard, cap, begin) != 0)
        return -1;
    for (int i = 1; i < g->n_shard; i++)   /* a coded shard starts at a coded block */
        begin[i] = begin[i] / rpb * rpb;
    for (int i = 0; i < g->n_shard; i++) {
        g->shard[i].row_begin = begin[i];
        g->shard[i].row_end = begin[i + 1];
    }
    return 0;
}

/* Scratch on every trunk die; shard outputs; landing buffers on the PLE stage's dies. */
static int buffers_alloc(pn_q4c *g) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const size_t n = (size_t)g->rows;
    const size_t pb = n * (size_t)hp->ple_n_heads * (size_t)hp->ple_head_dim * sizeof(float);
    for (int s = 0; s < pn_q4c_stages(g); s++)
        for (int p = 0; p < g->n_rank; p++) {
            const size_t mark = pn_q4c_ledger_mark(g->die[s][p].ctx);
            if (scratch_alloc(g, &g->die[s][p]) != 0)
                return -1;
            pn_q4c_ledger_add(g, g->die[s][p].ctx, PN_Q4C_MEM_SCRATCH, mark);
        }
    for (int i = 0; i < g->n_shard; i++) {
        pn_q4c_shard *sh = &g->shard[i];
        const size_t mark = pn_q4c_ledger_mark(sh->ctx);
        sh->rows = fc_buffer_alloc_ctx(sh->ctx, n * 64 * sizeof(uint64_t));
        sh->part = fc_buffer_alloc_ctx(sh->ctx, pb);
        sh->mask = fc_buffer_alloc_ctx(sh->ctx, n * sizeof(uint64_t));
        if (!sh->rows || !sh->part || !sh->mask)
            return -1;
        pn_q4c_ledger_add(g, sh->ctx, PN_Q4C_MEM_SCRATCH, mark);
        for (int p = 0; p < g->n_rank; p++) {
            pn_q4c_die *pd = &g->die[g->ple_stage][p];
            const size_t pm = pn_q4c_ledger_mark(pd->ctx);
            if (sh->ctx != pd->ctx && (!(pd->part[i] = fc_buffer_alloc_ctx(pd->ctx, pb)) ||
                                       !(pd->mask[i] = fc_buffer_alloc_ctx(pd->ctx, n * sizeof(uint64_t)))))
                return -1;
            pn_q4c_ledger_add(g, pd->ctx, PN_Q4C_MEM_SCRATCH, pm);
        }
    }
    return 0;
}

/* Host staging for the largest cross-die copy or host exchange (two parts + full rows) of one
 * token; a pass of n tokens needs n times that. */
static size_t xfer_floats(const pn_qwen4exp_hparams *hp) {
    const size_t core = max_sz((size_t)hp->n_head * (size_t)hp->head_dim_k,
                               (size_t)hp->ssm_dt_rank * (size_t)hp->ssm_state);
    size_t n = (size_t)hp->hc_count * (size_t)hp->n_embd;
    n = max_sz(n, 2 * core);
    n = max_sz(n, 2 * ((size_t)hp->n_expert_used + 1) * (size_t)hp->expert_ff);
    return max_sz(n, 4 * (size_t)hp->n_embd);
}

int pn_qwen4exp_cuda_max_cap(const pn_qwen4exp_cuda *g) {
    const pn_qwen4exp_hparams *hp = g ? &g->m->hp : NULL;
    int most = -1;
    for (int s = 0; hp && s < g->n_stage; s++)
        for (int p = 0; p < g->n_rank; p++) {
            size_t free_b = 0, total_b = 0;
            if (fc_mem_info_ctx(g->die[s][p].ctx, &free_b, &total_b) != 0)
                return -1;
            const uint64_t pad = state_pad(g, s);
            const uint64_t room = (uint64_t)free_b + cap_bytes(g, s, g->cap);   /* + this copy's */
            const int c = fit_cap(g, s, room > pad ? room - pad : 0);
            most = most < 0 || c < most ? c : most;
        }
    return most;
}

pn_qwen4exp_cuda *pn_qwen4exp_cuda_new(const pn_qwen4exp_model *m, const pn_qwen4exp_cuda_opts *o) {
    const pn_qwen4exp_hparams *hp = &m->hp;
    pn_q4c_local loc;
    if (!shapes_ok(hp, o, &loc))
        return NULL;
    pn_q4c *g = calloc(1, sizeof(*g));
    if (!g)
        return NULL;
    g->m = m;
    g->loc = loc;
    g->cap = o->cap;
    g->idx_f16 = o->idx_f16 ? 1 : 0;
    g->kv_type = o->kv_type;
    g->kv_sink = pn_qwen4exp_kv_shadowed(o->kv_type) ? pn_kvq4_sink() : 0;
    g->kv_win = pn_qwen4exp_kv_shadowed(o->kv_type) ? pn_kvq4_win() : 0;
    g->taps = o->taps;
    {   /* PN_QWEN4_PREFILL_OVERLAP=0: the old schedule without a rebuild (an A/B lever) */
        const char *e = getenv("PN_QWEN4_PREFILL_OVERLAP");
        g->serial_prefill = o->serial_prefill || (e && e[0] == '0');
    }
    g->side = !o->trunk_head && o->n_engram > 0 && hp->ple_layer >= 0;
    g->hc_widen = o->hc_widen ? 1 : 0;
    g->moe_q80_wide = o->moe_q80_wide ? 1 : 0;
    g->ctx_flags = o->keep_cublas ? 0 : FC_CTX_NO_CUBLAS;   /* the forward never calls cuBLAS */
    g->split_len = Q4C_SPLIT_LEN;
    g->score_grid = Q4C_SCORE_GRID;
    g->rows = o->chunk > 0 ? o->chunk : PN_QWEN4EXP_CUDA_CHUNK;
    if (g->rows > o->cap)
        g->rows = o->cap;
    /* Q4 / Q8W: a pass appends all its rows before any reads; the fp16 window ring keeps every
     * row's window only for passes of at most WMAX - win rows */
    if (pn_qwen4exp_kv_shadowed(g->kv_type) && g->rows > FC_QSA_Q4_MAX_ROWS(g->kv_win))
        g->rows = FC_QSA_Q4_MAX_ROWS(g->kv_win);
    g->score_rows = g->rows < Q4C_SCORE_ROWS ? g->rows : Q4C_SCORE_ROWS;
    g->dedup_wmax = g->rows > 1 && fc_moe_dedup_wmax(hp->n_expert, hp->n_expert_used, g->rows,
                                                     g->rows) > 0
                        ? fc_moe_dedup_wmax(hp->n_expert, hp->n_expert_used, g->rows, g->rows) : 0;
    g->splits = fc_qsa_attn_splits(hp->compress_ratio, hp->idx_top_k / hp->compress_ratio,
                                   g->split_len);
    const size_t hcd = (size_t)hp->hc_count * (size_t)hp->n_embd;
    if (o->mtp && !m->has_mtp) {
        fprintf(stderr, "qwen4exp cuda: MTP asked for, but the model has no MTP block bound\n");
        goto fail;
    }
    g->mtp = o->mtp ? 1 : 0;
    for (int p = 0; p < o->n_rank; p++) {
        g->layers[p] = calloc((size_t)(hp->n_layer + g->mtp), sizeof(*g->layers[p]));
        if (!g->layers[p])
            goto fail;
    }
    g->xfer_host = calloc((size_t)g->rows * xfer_floats(hp), sizeof(float));
    g->taps_host = g->taps ? calloc((size_t)hp->n_layer * hcd, sizeof(float)) : NULL;
    if (g->splits < 1 || !g->xfer_host || (g->taps && !g->taps_host) || dies_init(g, o) != 0 ||
        (g->mtp && pn_q4c_mtp_dies(g) != 0))
        goto fail;
    pn_q4c_ledger_init(g);
    const int uploaded = pn_q4c_trunk_acquire(g) == 0 && pn_q4c_weights_upload(g) == 0 &&
                         pn_q4c_side_upload(g) == 0;
    pn_q4c_trunk_release(g);   /* a coded trunk's bytes now live on the dies only */
    if (!uploaded || (g->mtp && pn_q4c_mtp_upload(g) != 0) || buffers_alloc(g) != 0)
        goto fail;
    if (state_fit(g) != 0 || pn_q4c_seq_alloc(g, &g->seq[0]) != 0) {
        pn_q4c_ledger_print(g);
        goto fail;
    }
    pn_q4c_ledger_print(g);
    dpos_init(g);
    if (pn_q4c_tp_init(g) != 0 || pn_q4c_slog_open(g) != 0 || pn_q4c_gr_init(g) != 0 ||
        pn_q4c_dx_init(g) != 0)
        goto fail;
    g->n_seq = 1;
    g->sq = &g->seq[0];
    for (int s = 0; s < g->n_stage; s++)
        for (int p = 0; p < g->n_rank; p++)
            fc_sync_ctx(g->die[s][p].ctx);
    return g;

fail:
    fprintf(stderr, "qwen4exp cuda: new failed\n");
    pn_qwen4exp_cuda_free(g);
    return NULL;
}

void pn_qwen4exp_cuda_free(pn_qwen4exp_cuda *g) {
    if (!g)
        return;
    for (int s = 0; s < g->n_stage; s++)
        for (int p = 0; p < g->n_rank; p++)
            if (g->die[s][p].ctx)
                fc_sync_ctx(g->die[s][p].ctx);
    pn_q4c_gr_free(g);            /* graphs and events live on the dies: before the contexts go */
    pn_q4c_dx_free(g);
    pn_q4c_slog_close(g->slog);
    g->slog = NULL;
    pn_q4c_weights_free(g);
    pn_q4c_side_free(g);
    for (int i = 0; i < PN_Q4C_MAX_SEQ; i++)
        pn_q4c_seq_free(g, &g->seq[i]);
    /* every die's buffers, then the contexts (the MTP stage's dies borrow theirs) */
    for (int s = 0; s < PN_Q4C_MAX_STAGES; s++)
        for (int p = 0; p < 2; p++) {
            pn_q4c_die *dv = &g->die[s][p];
            if (!dv->ctx)
                continue;
            for (int i = 0; i < FC_PLE_MAX_SHARDS; i++) {
                fc_buffer_free(dv->part[i]);
                fc_buffer_free(dv->mask[i]);
            }
            scratch_free(&dv->sc, g->n_rank);
            fc_buffer *b[] = { dv->slot_pos, dv->slot_logits, dv->vsnap, dv->vring, dv->vraw,
                               dv->mtp_en, dv->mtp_hin, dv->mtp_hn, dv->mtp_cat };
            for (size_t i = 0; i < sizeof(b) / sizeof(b[0]); i++)
                fc_buffer_free(b[i]);
        }
    pn_q4c_mtp_free(g);
    for (int i = 0; i < g->n_shard; i++) {
        pn_q4c_shard *sh = &g->shard[i];
        fc_buffer_free(sh->rows);
        fc_buffer_free(sh->part);
        fc_buffer_free(sh->mask);
        if (sh->own_ctx && sh->ctx)
            fc_cuda_ctx_free(sh->ctx);
    }
    for (int s = 0; s < g->n_stage; s++)
        for (int p = 0; p < g->n_rank; p++)
            if (g->die[s][p].ctx)
                fc_cuda_ctx_free(g->die[s][p].ctx);
    for (int p = 0; p < 2; p++)
        free(g->layers[p]);
    free(g->taps_host);
    free(g->xfer_host);
    free(g->tk_idx);
    free(g->tk_val);
    free(g->v_h);
    free(g);
}

int pn_qwen4exp_cuda_set_topk(pn_qwen4exp_cuda *g, int k) {
    if (!g || k < 0 || k > FC_TOPK_MAX || (k > 0 && !g->side)) {
        fprintf(stderr, "qwen4exp cuda: set_topk %d: want 0..%d, and the head on the engram dies\n",
                k, FC_TOPK_MAX);
        return -1;
    }
    free(g->tk_idx);
    free(g->tk_val);
    g->tk_idx = NULL;
    g->tk_val = NULL;
    g->topk = 0;
    if (k == 0)
        return 0;
    const size_t pairs = (size_t)g->n_shard * PN_Q4C_MAX_SEQ * (size_t)k;
    g->tk_idx = malloc(pairs * sizeof(int));
    g->tk_val = malloc(pairs * sizeof(float));
    if (!g->tk_idx || !g->tk_val)
        return -1;
    g->topk = k;
    return 0;
}

size_t pn_qwen4exp_cuda_kv_bytes(const pn_qwen4exp_cuda *g, int rank, int il, int which, void *dst,
                                 size_t max) {
    if (!g || rank < 0 || rank >= g->n_rank || il < 0 || il >= g->m->hp.n_layer ||
        g->m->hp.is_recurrent[il] || which < 0 || which > 1)
        return 0;
    const pn_q4c_layer_state *st = &g->sq->st[rank][il];
    fc_buffer *b = which ? st->v_cache : st->k_cache;
    const size_t bytes = (size_t)g->loc.n_head_kv * (size_t)g->cap *
                         pn_qwen4exp_kv_row_bytes(g->kv_type, g->m->hp.head_dim_k);
    if (!b || !dst || bytes > max)
        return 0;
    fc_buffer_to_cpu_n(b, dst, bytes);
    return bytes;
}

const float *pn_qwen4exp_cuda_layer_out(const pn_qwen4exp_cuda *g, int il) {
    if (!g || !g->taps_host || il < 0 || il >= g->m->hp.n_layer)
        return NULL;
    return g->taps_host + (size_t)il * (size_t)g->m->hp.hc_count * (size_t)g->m->hp.n_embd;
}

/* Row `row` of X after trunk layer il (on rank 0's die dv), kept on the host when taps are on. */
static void tap(pn_q4c *g, pn_q4c_die *dv, int il, fc_buffer *X, int row) {
    if (!g->taps || il < 0)
        return;
    const size_t hcd = (size_t)g->m->hp.hc_count * (size_t)g->m->hp.n_embd;
    fc_buffer *x = row ? fc_buffer_offset_view(X, (size_t)row * hcd * sizeof(float)) : X;
    if (!x)
        return;
    fc_sync_ctx(dv->ctx);
    fc_buffer_to_cpu_n(x, g->taps_host + (size_t)il * hcd, hcd * sizeof(float));
    if (row)
        fc_buffer_free_view(x);
}

/* Stage s - 1 -> s, every rank: n rows of the residual X[cur] and, when pending, of the block
 * output y and its inject logits, into the same buffers of the next stage's die. */
static int stage_handoff(pn_q4c *g, int s, int cur, int pending, int n) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const size_t F = sizeof(float), hcd = (size_t)hp->hc_count * (size_t)hp->n_embd;
    const size_t rows = (size_t)n;
    for (int p = 0; p < g->n_rank; p++) {
        pn_q4c_die *a = &g->die[s - 1][p], *b = &g->die[s][p];
        if (pn_q4c_xfer(g, a->ctx, a->sc.X[cur], b->ctx, b->sc.X[cur], rows * hcd * F) != 0)
            return -1;
        if (pending && (pn_q4c_xfer(g, a->ctx, a->sc.y, b->ctx, b->sc.y, rows * (size_t)hp->n_embd * F) ||
                        pn_q4c_xfer(g, a->ctx, a->sc.inject[1], b->ctx, b->sc.inject[1],
                                    rows * (size_t)hp->hc_count * F)))
            return -1;
    }
    return 0;
}

/* buf of rank p's die of stage s */
#define RANKS(s, field) { g->die[s][0].sc.field, g->die[s][1].sc.field }

/* The pieces of a layer (pn_q4c_gr_piece: a decode graph may cover them). Each runs on every
 * rank of stage a->s. */
static int pc_hc_attn(pn_q4c *g, const pn_q4c_piece_arg *a) {
    for (int p = 0; p < g->n_rank; p++) {
        pn_q4c_scratch *sc = &g->die[a->s][p].sc;
        if (pn_q4c_mix(g, &g->die[a->s][p], &g->layers[p][a->il].hc_attn, a->cur,
                       a->pending ? sc->inject[1] : NULL, sc->inject[0], a->n) != 0)
            return -1;
    }
    pn_q4c_slog_lap(g, PN_Q4L_HC);
    return 0;
}

static int pc_gdn(pn_q4c *g, const pn_q4c_piece_arg *a) {
    for (int p = 0; p < g->n_rank; p++)
        if (pn_q4c_gdn_core(g, &g->die[a->s][p], p, a->il, a->n) != 0)
            return -1;
    pn_q4c_slog_lap(g, PN_Q4L_GDN);
    return 0;
}

/* The QSA core (with g->dpos its decode RoPE / KV append read the device position). */
static int pc_qsa(pn_q4c *g, const pn_q4c_piece_arg *a) {
    for (int p = 0; p < g->n_rank; p++)
        if (pn_q4c_qsa_core(g, &g->die[a->s][p], p, a->il, a->pos, a->n) != 0)
            return -1;
    pn_q4c_slog_lap(g, PN_Q4L_QSA);
    return 0;
}

/* E1 -> output rows -> E2 (y). */
static int pc_attn_out(pn_q4c *g, const pn_q4c_piece_arg *a) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const int s = a->s, n = a->n;
    fc_buffer *const c_l[2] = RANKS(s, core_l), *const c_f[2] = RANKS(s, core_f);
    const int rc = hp->is_recurrent[a->il]
                       ? pn_q4c_gather(g, s, 0, c_l, c_f, g->loc.nk * hp->ssm_state,
                                       hp->ssm_dt_rank / hp->ssm_n_group,
                                       hp->ssm_dt_rank * hp->ssm_state, n)
                       : pn_q4c_gather(g, s, 0, c_l, c_f, g->loc.n_head * hp->head_dim_k, 1,
                                       hp->n_head * hp->head_dim_k, n);
    if (rc != 0)
        return -1;
    pn_q4c_slog_lap(g, PN_Q4L_XCHG);
    for (int p = 0; p < g->n_rank; p++)
        if (pn_q4c_out_rows(g, &g->die[s][p], p, a->il, n) != 0)
            return -1;
    pn_q4c_slog_lap(g, PN_Q4L_OUT);
    fc_buffer *const h_l[2] = RANKS(s, half), *const y_f[2] = RANKS(s, y);
    const int rx = pn_q4c_gather(g, s, 1, h_l, y_f, g->loc.out, 1, hp->n_embd, n);
    pn_q4c_slog_lap(g, PN_Q4L_XCHG);
    return rx;
}

static int pc_hc_ffn(pn_q4c *g, const pn_q4c_piece_arg *a) {
    for (int p = 0; p < g->n_rank; p++) {
        pn_q4c_scratch *sc = &g->die[a->s][p].sc;
        if (pn_q4c_mix(g, &g->die[a->s][p], &g->layers[p][a->il].hc_ffn, a->cur, sc->inject[0],
                       sc->inject[1], a->n) != 0)
            return -1;
    }
    pn_q4c_slog_lap(g, PN_Q4L_HC);
    return 0;
}

/* gate / up -> E3 -> down -> E4 -> sum. */
static int pc_moe(pn_q4c *g, const pn_q4c_piece_arg *a) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const int s = a->s, n = a->n, R = g->n_rank, k = hp->n_expert_used;
    for (int p = 0; p < R; p++)
        if (pn_q4c_moe_up(g, &g->die[s][p], p, a->il, n) != 0)
            return -1;
    pn_q4c_slog_lap(g, PN_Q4L_MOE_UP);
    fc_buffer *const hl[2] = RANKS(s, hidl), *const hf[2] = RANKS(s, hidf);
    if (pn_q4c_gather(g, s, 2, hl, hf, g->loc.ff, 1, hp->expert_ff, n * (k + 1)) != 0)
        return -1;
    pn_q4c_slog_lap(g, PN_Q4L_XCHG);
    for (int p = 0; p < R; p++)
        if (pn_q4c_moe_down(g, &g->die[s][p], p, a->il, n) != 0)
            return -1;
    pn_q4c_slog_lap(g, PN_Q4L_MOE_DOWN);
    fc_buffer *const ml[2] = RANKS(s, mol), *const mf[2] = RANKS(s, mof);
    if (pn_q4c_gather(g, s, 3, ml, mf, g->loc.out, 1, hp->n_embd, 2 * n) != 0)
        return -1;
    pn_q4c_slog_lap(g, PN_Q4L_XCHG);
    for (int p = 0; p < R; p++)
        if (pn_q4c_moe_combine(g, &g->die[s][p], p, a->il, n) != 0)
            return -1;
    pn_q4c_slog_lap(g, PN_Q4L_COMBINE);
    return 0;
}

/* Layer il, attention half on n rows from position pos: [PLE] HC_attn -> core -> E1 ->
 * output rows -> E2 (y). The PLE layer's host values (copies, ring slot) break the decode graph's
 * segment. */
static int layer_attn(pn_q4c *g, int il, int *cur, int pending, int pos, int n) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const int s = pn_q4c_stage_of(g, il), R = g->n_rank, last = n - 1;
    const fc_hc_dims dims = { hp->n_embd, hp->hc_count, hp->hc_low_rank, hp->rms_eps };
    if (il == hp->ple_layer) {
        if (pn_q4c_gr_break(g, s) != 0)
            return -1;
        for (int p = 0; p < R; p++) {
            pn_q4c_scratch *sc = &g->die[s][p].sc;
            if (pending && fc_hc_combine_ctx(g->die[s][p].ctx, &dims, sc->X[*cur], sc->y,
                                             sc->inject[1], n) != 0)
                return -1;
        }
        if (pending)
            tap(g, &g->die[s][0], il - 1, g->die[s][0].sc.X[*cur], last);
        for (int p = 0; p < R; p++)
            if (pn_q4c_ple_layer(g, &g->die[s][p], p, g->die[s][p].sc.X[*cur], n) != 0)
                return -1;
        pending = 0;
        pn_q4c_slog_lap(g, PN_Q4L_PLE);
    }
    pn_q4c_piece_arg a = { il, s, *cur, pending, pos, n };
    if (pn_q4c_gr_piece(g, s, pc_hc_attn, &a) != 0)
        return -1;
    if (pending) {
        *cur = 1 - *cur;
        tap(g, &g->die[s][0], il - 1, g->die[s][0].sc.X[*cur], last);
    }
    a.cur = *cur;
    if (pn_q4c_gr_piece(g, s, hp->is_recurrent[il] ? pc_gdn : pc_qsa, &a) != 0)
        return -1;
    return pn_q4c_gr_piece(g, s, pc_attn_out, &a);
}

/* Layer il, FFN half on n rows: HC_ffn (combining y) -> gate / up -> E3 -> down -> E4 -> sum.
 * The MoE output stays pending in (y, inject[1]) for the next mixer. */
static int layer_ffn(pn_q4c *g, int il, int *cur, int n) {
    pn_q4c_piece_arg a = { il, pn_q4c_stage_of(g, il), *cur, 1, 0, n };
    if (pn_q4c_gr_piece(g, a.s, pc_hc_ffn, &a) != 0)
        return -1;
    *cur = 1 - *cur;
    a.cur = *cur;
    return pn_q4c_gr_piece(g, a.s, pc_moe, &a);
}

int pn_q4c_layer_run(pn_q4c *g, int il, int *cur, int pending, int pos, int n) {
    return layer_attn(g, il, cur, pending, pos, n) != 0 || layer_ffn(g, il, cur, n) != 0 ? -1 : 0;
}

void pn_q4c_sync_all(pn_q4c *g) {
    for (int s = 0; s < pn_q4c_stages(g); s++)
        for (int p = 0; p < g->n_rank; p++)
            fc_sync_ctx(g->die[s][p].ctx);
    for (int i = 0; i < g->n_shard; i++)
        fc_sync_ctx(g->shard[i].ctx);
}

/* Embedding of n tokens (on shard 0 with side, else on stage 0 rank 0 and a copy to rank 1). */
int pn_q4c_embed_rows(pn_q4c *g, const uint32_t *tokens, int n, int cur) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const size_t hcd = (size_t)hp->hc_count * (size_t)hp->n_embd * sizeof(float);
    pn_q4c_die *d0 = &g->die[0][0];
    if (g->side)
        return pn_q4c_side_embed(g, tokens, n, cur);
    if (pn_q4c_embed(g, d0->ctx, g->embd, d0->sc.tok, d0->sc.mask1, d0->sc.e, tokens, n,
                     d0->sc.X[cur]) != 0)
        return -1;
    return g->n_rank == 2 ? pn_q4c_xfer(g, d0->ctx, d0->sc.X[cur], g->die[0][1].ctx,
                                        g->die[0][1].sc.X[cur], (size_t)n * hcd)
                          : 0;
}

/* Every layer over the pass rows (embedded here without side; with side the caller embeds first).
 * stage_pos: each stage's dies get pos at its hand-off, after the stages before it are issued (a
 * blocking copy waits for that stage's previous pass, so uploading it up front would drain it). */
int pn_q4c_trunk_layer(pn_q4c *g, pn_q4c_tcur *c) {
    const int il = c->il, s = pn_q4c_stage_of(g, il);
    g->row_seq = c->seqs;
    if (s > 0 && il == g->layer_lo[s]) {
        pn_q4c_slog_gpu(g, s - 1, 1);
        for (int p = 0; c->stage_pos && p < g->n_rank; p++)
            if (pn_q4c_upload(g, g->die[s][p].ctx, g->die[s][p].sc.pos, &c->pos, sizeof(c->pos)) != 0)
                return -1;
        if (stage_handoff(g, s, c->cur, c->pending, c->n) != 0)
            return -1;
        pn_q4c_slog_lap(g, PN_Q4L_HANDOFF);
        pn_q4c_slog_gpu(g, s, 0);
    }
    if (layer_attn(g, il, &c->cur, c->pending, c->pos, c->n) != 0 ||
        layer_ffn(g, il, &c->cur, c->n) != 0) {
        fprintf(stderr, "qwen4exp cuda: %s: layer %d failed\n", c->n == 1 ? "step" : "prefill", il);
        return -1;
    }
    c->pending = 1;
    c->il++;
    return c->il == g->layer_lo[s + 1] ? pn_q4c_gr_break(g, s) : 0;   /* the stage's end */
}

int pn_q4c_trunk(pn_q4c *g, const uint32_t *tokens, int n, int pos, int *cur, int stage_pos) {
    pn_q4c_tcur c = { 0, g->m->hp.n_layer, n, pos, *cur, 0, stage_pos, g->row_seq };
    if (!g->side && pn_q4c_embed_rows(g, tokens, n, *cur) != 0)   /* side: pass() embeds first */
        return -1;
    pn_q4c_slog_lap(g, PN_Q4L_EMBED);
    while (c.il < c.end)
        if (pn_q4c_trunk_layer(g, &c) != 0)
            return -1;
    *cur = c.cur;
    return 0;
}

/* Write zeros over the whole of b (device buffer), in chunks of a host-side zero page. */
static int zero_buffer(fc_buffer *b) {
    static const uint8_t page[1 << 16];
    const size_t size = b ? fc_buffer_size(b) : 0;
    for (size_t at = 0; at < size; at += sizeof(page)) {
        const size_t n = size - at < sizeof(page) ? size - at : sizeof(page);
        fc_buffer *part = fc_buffer_offset_view(b, at);
        if (!part)
            return -1;
        fc_buffer_from_cpu_n(part, page, n);
        fc_buffer_free_view(part);
    }
    return 0;
}

int pn_qwen4exp_cuda_pos(const pn_qwen4exp_cuda *g) { return g->sq->n; }

int pn_q4c_xchg_zero(pn_q4c *g) {
    int rc = 0;
    pn_q4c_sync_all(g);
    for (int s = 0; s < pn_q4c_stages(g); s++)
        for (int p = 0; p < g->n_rank; p++)
            rc |= zero_buffer(g->die[s][p].sc.sync);
    pn_q4c_sync_all(g);
    return rc ? -1 : 0;
}

int pn_qwen4exp_cuda_reset(pn_qwen4exp_cuda *g) {
    if (pn_q4c_pipe_refuse(g, "reset"))
        return -1;
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    pn_q4c_seq *q = g->sq;
    int rc = 0;
    /* Recurrent state, the indexer's partial block and pooled keys, the PLE input ring and the
     * exchange counters start from zero (the counters are the dies', shared by every sequence:
     * nothing is in flight here, so both ranks of a pair stop at the same count, and zero is as
     * good as that).  The K / V caches are not touched: every read of them is bounded by the
     * position, which restarts at 0. */
    for (int p = 0; p < g->n_rank; p++) {
        for (int il = 0; il < hp->n_layer + g->mtp; il++) {
            pn_q4c_layer_state *st = &q->st[p][il];
            rc |= zero_buffer(st->conv_state) | zero_buffer(st->ssm_state) |
                  zero_buffer(st->raw_ring) | zero_buffer(st->pool);
        }
        rc |= zero_buffer(q->ring[p]);
    }
    q->mtp_n = 0;
    q->mtp_q = 0;
    if (q->mtp_h)
        memset(q->mtp_h, 0, (size_t)hp->hc_count * (size_t)hp->n_embd * sizeof(float));
    for (int s = 0; s < pn_q4c_stages(g); s++)
        for (int p = 0; p < g->n_rank; p++)
            rc |= zero_buffer(g->die[s][p].sc.sync);
    pn_q4c_sync_all(g);
    if (rc != 0) {
        fprintf(stderr, "qwen4exp cuda: reset failed\n");
        q->broken = 1;
        return -1;
    }
    if (hp->ple_layer >= 0)
        pn_qwen4exp_ple_ctx_init(&q->ple_ctx, hp);
    q->n = 0;
    q->broken = 0;
    return 0;
}

/* n tokens at the next positions as one pass (n <= g->rows): trunk, then the head mixer on
 * every row (its fused combine is each row's pre-head residual) and the lm_head on the last.
 * drain: sync every die at the end (a step, a prefill's last pass; also whenever anything is
 * read back).
 * 0 or -1; on failure the sequence is broken (exchange counters may be out of step). */
static int pass(pn_q4c *g, const uint32_t *tokens, int n, float *logits, float *h, int drain) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const size_t hcd = (size_t)hp->hc_count * (size_t)hp->n_embd;
    const int pos = g->sq->n, last = g->n_stage - 1;
    int cur = 0;
    pn_q4c_slog_begin(g, n == 1 ? "step" : "prefill", n, pos);
    pn_q4c_gr_pass_begin(g, NULL, n, 0, g->n_stage);
    pn_q4c_slog_gpu(g, 0, 0);
    /* side: the embedding shares shard 0's stream with the engram gather and syncs it, so it
     * goes first; the gathers then run under the first layers instead of ahead of them */
    if (g->side && pn_q4c_embed_rows(g, tokens, n, cur) != 0)
        goto fail;
    pn_q4c_slog_lap(g, PN_Q4L_EMBED);
    if (hp->ple_layer >= 0 && pn_q4c_engram_issue(g, tokens, n) != 0)
        goto fail;
    pn_q4c_slog_lap(g, PN_Q4L_ENGRAM);
    for (int p = 0; p < g->n_rank; p++)   /* the later stages' at their hand-offs */
        if (pn_q4c_upload(g, g->die[0][p].ctx, g->die[0][p].sc.pos, &pos, sizeof(pos)) != 0)
            goto fail;
    pn_q4c_slog_lap(g, PN_Q4L_SETUP);
    if (pn_q4c_trunk(g, tokens, n, pos, &cur, 1) != 0)
        goto fail;
    pn_q4c_slog_gpu(g, last, 1);
    for (int p = 0; p < g->n_rank; p++) {
        pn_q4c_die *dv = &g->die[last][p];
        if (pn_q4c_mix(g, dv, &g->head[p], cur, dv->sc.inject[1], NULL, n) != 0)
            goto fail;
        if (!logits || g->side)
            continue;
        fc_buffer *m_last = n == 1 ? dv->sc.m
                                   : fc_buffer_offset_view(dv->sc.m, (size_t)(n - 1) *
                                                                     (size_t)hp->n_embd * sizeof(float));
        const int rc = m_last ? pn_q4c_matvec(dv->ctx, &g->lm_head[p], m_last, dv->sc.logits) : -1;
        if (n > 1)
            fc_buffer_free_view(m_last);
        if (rc != 0)
            goto fail;
    }
    if (logits && g->side && pn_q4c_side_logits(g, n - 1) != 0)
        goto fail;
    pn_q4c_slog_gpu(g, last, 2);
    pn_q4c_slog_lap(g, PN_Q4L_HEAD);
    cur = 1 - cur;
    tap(g, &g->die[last][0], hp->n_layer - 1, g->die[last][0].sc.X[cur], n - 1);
    /* A prefill pass with nothing to read back leaves its last stages running under the next
     * pass's first ones; the call's last pass drains. */
    /* MTP: every pass's residuals join the head's history (a prefill pass then drains) */
    float *hm = h ? h : pn_q4c_mtp_hbuf(g);
    if (drain || logits || hm || g->taps || g->serial_prefill)
        pn_q4c_sync_all(g);
    pn_q4c_slog_lap(g, PN_Q4L_DRAIN);
    if (hm)
        fc_buffer_to_cpu_n(g->die[last][0].sc.X[cur], hm, (size_t)n * hcd * sizeof(float));
    if (logits && g->side)
        pn_q4c_side_read_logits(g, logits);
    for (int p = 0; logits && !g->side && p < g->n_rank; p++)
        fc_buffer_to_cpu_n(g->die[last][p].sc.logits, logits + (size_t)p * (size_t)g->loc.vocab,
                           (size_t)g->loc.vocab * sizeof(float));
    pn_q4c_slog_lap(g, PN_Q4L_READ);
    if (pn_q4c_mk_check(g) != 0)   /* every die drained: a megakernel abort fails the pass */
        goto fail;
    pn_q4c_slog_end(g);
    pn_q4c_gr_pass_end(g);
    g->sq->n += n;
    if (pn_q4c_mtp_take_seq(g, (int)(g->sq - g->seq), tokens, hm, n) != 0)
        goto fail;
    return 0;

fail:
    pn_q4c_gr_abort(g);
    pn_q4c_sync_all(g);
    g->sq->broken = 1;
    return -1;
}

int pn_qwen4exp_cuda_step(pn_qwen4exp_cuda *g, uint32_t token, float *logits, float *h) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    if (pn_q4c_pipe_refuse(g, "step"))
        return -1;
    if (g->sq->broken || g->sq->n >= g->cap || token >= (uint32_t)hp->n_vocab) {
        fprintf(stderr, "qwen4exp cuda: step: failed before, sequence full or token %u out of range\n",
                token);
        return -1;
    }
    return pass(g, &token, 1, logits, h, 1);
}

int pn_qwen4exp_cuda_prefill(pn_qwen4exp_cuda *g, const uint32_t *tokens, int n, float *logits,
                             float *h) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    if (pn_q4c_pipe_refuse(g, "prefill"))
        return -1;
    if (g->sq->broken || n < 1 || n > g->cap - g->sq->n) {
        fprintf(stderr, "qwen4exp cuda: prefill: failed before, or %d tokens at %d exceed cap %d\n",
                n, g->sq->n, g->cap);
        return -1;
    }
    for (int t = 0; t < n; t++)
        if (tokens[t] >= (uint32_t)hp->n_vocab) {
            fprintf(stderr, "qwen4exp cuda: prefill: token %u out of range\n", tokens[t]);
            return -1;
        }
    const size_t hcd = (size_t)hp->hc_count * (size_t)hp->n_embd;
    for (int off = 0; off < n; off += g->rows) {
        const int c = n - off < g->rows ? n - off : g->rows;
        if (pass(g, tokens + off, c, off + c == n ? logits : NULL,
                 h ? h + (size_t)off * hcd : NULL, off + c == n) != 0)
            return -1;
    }
    return 0;
}

#endif /* USE_CUDA */
