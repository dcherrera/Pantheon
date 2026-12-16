/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_serve.c
 * @brief  Qwen4 engine handle: model + its sequences (K80 forward or CPU reference), state
 *         hand-over, forward adapter, batched decode of several states. See qwen4exp_serve.h.
 *
 * @status Phase 6.4; batched prefill (pn_qwen4exp_prefill); several sequences + batched decode
 *         (pn_qwen4exp_decode_slots) + pipelined decode (pn_qwen4exp_decode_pipe).
 * @issues None
 * @todo   None
 */
#include "qwen4exp_serve.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../core/load_guard.h"
#include "../formats/gguf_ingot.h"
#include "qwen4exp.h"
#include "qwen4exp_forward.h"
#include "qwen4exp_forward_cuda.h"
#include "tensor/tensor.h"

#ifdef USE_CUDA
#include "cuda/fc_cuda.h"
#endif

#define Q4S_STAGES 2
#define Q4S_RANKS 2
#define Q4S_ENGRAM_DIES 2
#define Q4S_K80_DIES (Q4S_STAGES * Q4S_RANKS + Q4S_ENGRAM_DIES)

/* One sequence: who holds it and how far it is. */
typedef struct {
    pn_state *owner;               /* the state that holds the sequence, or NULL */
    int pos;                       /* tokens the sequence holds */
    unsigned gen;                  /* bumped at every reset (so at every change of owner) */
    unsigned long last_use;        /* engine tick of its last step, for the LRU take-over */
    bool pinned;                   /* bound by the batch scheduler: never taken over */
    pn_qwen4exp_session *cpu;      /* the CPU reference's sequence (NULL on the K80) */
} q4s_seq;

struct pn_qwen4exp_engine {
    pn_gguf_file *gguf;
    pn_qwen4exp_model *model;
    int cap;
    bool on_cuda;
    int kv_type;                   /* pn_qwen4exp_kv_type of both forwards */
#ifdef USE_CUDA
    pn_qwen4exp_cuda *cuda;        /* the K80 forward: device copy + the sequences */
#endif
    q4s_seq seq[PN_QWEN4EXP_MAX_SEQ];
    int n_seq;
    unsigned long tick;            /* counts the engine's steps and prefills */
    pn_qwen4exp_snap *ckpt[2 * PN_QWEN4EXP_MAX_SEQ];   /* the scheduler's checkpoints, host:
                                                     * turn i, divergence cap + i */
    float *logits;                 /* [PN_QWEN4EXP_MAX_SEQ][n_vocab]: row i = sequence i's last */
    float *pipe_rows;              /* [PN_QWEN4EXP_MAX_SEQ][n_vocab]: a pipelined call's finished
                                    * rows in their order (made at the first call) */
    int topk;                      /* > 0: K80 rows are top-k rows (pn_qwen4exp_dense_row refills) */
    float *spec_rows;              /* [VERIFY_SEQ_ROWS][n_vocab]: a verify's rows (made at the first) */
};

/* The shard that holds the engram table when the trunk is "<stem>-00001-of-00002.gguf":
 * "<stem>-00002-of-00002.gguf" beside it, if that file exists.  Owned, or NULL. */
static char *sibling_engram_path(const char *path) {
    static const char first[] = "-00001-of-00002.gguf";
    const size_t len = path ? strlen(path) : 0, tail = sizeof(first) - 1;
    if (len < tail || strcmp(path + len - tail, first) != 0)
        return NULL;
    char *sibling = strdup(path);
    if (!sibling)
        return NULL;
    memcpy(sibling + len - tail, "-00002-of-00002.gguf", tail);
    FILE *f = fopen(sibling, "rb");
    if (!f) {
        free(sibling);
        return NULL;
    }
    fclose(f);
    return sibling;
}

static void fill_config(pn_config *cfg, const pn_qwen4exp_hparams *hp, int cap) {
    cfg->modality = PN_MODALITY_TEXT;
    cfg->n_vocab = hp->n_vocab;
    cfg->n_embd = hp->n_embd;
    cfg->n_head = hp->n_head;
    cfg->n_kv_head = hp->n_head_kv;
    cfg->head_dim = hp->head_dim_k;
    cfg->n_layer = hp->n_layer;
    cfg->n_ff = hp->expert_ff;
    cfg->n_ctx = hp->n_ctx_train;
    cfg->rope_theta = hp->rope_theta;
    cfg->rms_norm_eps = hp->rms_eps;
    cfg->rope_dim = hp->rope_dim;
    cfg->n_experts = hp->n_expert;
    cfg->n_experts_used = hp->n_expert_used;
    cfg->ctx_cap = cap;
    cfg->pooling_type = PN_POOLING_NONE;
}

int pn_qwen4exp_k80_kernels_check(bool hc_q80_weights, bool hc_q80_kernels, bool moe_q80_weights,
                                  bool moe_q80h_kernels, char *why, size_t cap) {
    const char *missing = hc_q80_weights && !hc_q80_kernels
                              ? (moe_q80_weights && !moe_q80h_kernels ? "Q8_0 HC and moe_q80h"
                                                                      : "Q8_0 HC")
                          : moe_q80_weights && !moe_q80h_kernels ? "moe_q80h"
                                                                 : NULL;
    if (!missing)
        return 0;
    snprintf(why, cap, "this build's PTX has no %s kernels (a stale foundry fc_cuda_ptx.h); "
             "rebuild with make USE_CUDA=1 (PN_PTX_REGEN=1 regenerates it)", missing);
    return -1;
}

#ifdef USE_CUDA
/* The kernels the trunk's Q8_0 HC mixers and experts need, probed on `die` with a bare context
 * (freed again before the forward opens its own). 0, or -1 with stderr naming what is missing. */
static int k80_kernels_ok(const pn_qwen4exp_model *m, int die) {
    const pn_qwen4exp_layer *l = m->hp.n_layer > 0 ? &m->layers[0] : NULL;
    const bool hc_w = l && l->hc_attn_up.type == GGUF_QUANT_Q8_0;
    const bool moe_w = l && l->ffn_down_exps.type == GGUF_QUANT_Q8_0;
    if (!hc_w && !moe_w)
        return 0;
    fc_cuda_ctx *c = fc_cuda_init_device_flags(die, FC_CTX_NO_CUBLAS);
    const bool hc_k = c && fc_hc_q80_available_ctx(c);
    const bool moe_k = c && fc_moe_q80h_available_ctx(c);
    fc_cuda_ctx_free(c);
    char why[200];
    if (pn_qwen4exp_k80_kernels_check(hc_w, hc_k, moe_w, moe_k, why, sizeof(why)) == 0)
        return 0;
    fprintf(stderr, "qwen4exp: REFUSED on the K80: %s\n", why);
    pn_accel_refusal_note("%s", why);
    return -1;
}

/* The D1 layout on six dies: stage s rank p = dies[2 s + p], then the two engram dies. */
static pn_qwen4exp_cuda *open_k80(const pn_qwen4exp_model *m, int cap, int kv_type,
                                  const int *dies, int n_dies, int mtp) {
    if (!dies || n_dies != Q4S_K80_DIES) {
        fprintf(stderr, "qwen4exp: the K80 layout needs exactly %d dies (2 TP2 stages + 2 engram "
                "dies), got %d\n", Q4S_K80_DIES, n_dies);
        return NULL;
    }
    if (k80_kernels_ok(m, dies[0]) != 0)
        return NULL;
    pn_qwen4exp_cuda_opts o;
    memset(&o, 0, sizeof(o));
    o.n_stage = Q4S_STAGES;
    o.n_rank = Q4S_RANKS;
    for (int i = 0; i < Q4S_STAGES * Q4S_RANKS; i++)
        o.stage_device[i] = dies[i];
    o.n_engram = Q4S_ENGRAM_DIES;
    for (int i = 0; i < Q4S_ENGRAM_DIES; i++)
        o.engram_device[i] = dies[Q4S_STAGES * Q4S_RANKS + i];
    o.cap = cap;
    o.idx_f16 = 1;
    o.kv_type = kv_type;
    o.mtp = mtp;
    return pn_qwen4exp_cuda_new(m, &o);
}
#endif

int pn_qwen4exp_kv_type_of(int kv_format) {
    if (kv_format == PN_KV_FORMAT_FP32)
        return PN_QWEN4EXP_KV_FP32;
    if (kv_format == PN_KV_FORMAT_F16)
        return PN_QWEN4EXP_KV_F16;
    if (kv_format == PN_KV_FORMAT_Q8)
        return PN_QWEN4EXP_KV_Q8;
    if (kv_format == PN_KV_FORMAT_Q4)
        return PN_QWEN4EXP_KV_Q4;
    if (kv_format == PN_KV_FORMAT_Q8W)
        return PN_QWEN4EXP_KV_Q8W;
    const char *env = getenv("QWEN4EXP_KV");
    if (!env || !env[0])
        return PN_QWEN4EXP_KV_F16;   /* David 12-08: f16 is the default, q8w the long-context option */
    const int t = pn_qwen4exp_kv_parse(env);
    if (t < 0)
        fprintf(stderr, "qwen4exp: QWEN4EXP_KV=%s is not fp32, f16, q8, q4 or q8w\n", env);
    return t;
}

uint64_t pn_qwen4exp_die_state_bytes(pn_gguf_file *gguf, int kv_type, int cap, int die,
                                     int n_dies) {
    pn_qwen4exp_hparams hp;
    if (!gguf || n_dies != Q4S_K80_DIES || die < 0 || die >= Q4S_STAGES * Q4S_RANKS ||
        pn_qwen4exp_read_hparams(gguf, &hp) != 0)
        return 0;
    return pn_qwen4exp_stage_state_bytes(&hp, Q4S_STAGES, Q4S_RANKS, die / Q4S_RANKS, kv_type, 1,
                                         cap);
}

/* A CPU reference sequence in the engine's KV type, or NULL. */
static pn_qwen4exp_session *cpu_seq_new(const pn_qwen4exp_engine *e) {
    pn_qwen4exp_session *s = pn_qwen4exp_session_new(e->model, e->cap);
    if (s && pn_qwen4exp_session_set_kv_type(s, e->kv_type) != 0) {
        pn_qwen4exp_session_free(s);
        return NULL;
    }
    return s;
}

pn_qwen4exp_engine *pn_qwen4exp_engine_open(pn_gguf_file *gguf, const char *path,
                                            const char *engram_path, const char *mtp_path,
                                            int cap, int kv_type,
                                            const int *dies, int n_dies, bool use_cuda,
                                            pn_config *cfg) {
    pn_qwen4exp_engine *e = calloc(1, sizeof(*e));
    char *sibling = engram_path ? NULL : sibling_engram_path(path);
    if (!e || cap <= 0 || pn_qwen4exp_kv_row_bytes(kv_type, 256) == 0) {
        if (e && cap > 0)
            fprintf(stderr, "qwen4exp: unknown KV type %d\n", kv_type);
        free(e);
        free(sibling);
        pn_gguf_close(gguf);
        return NULL;
    }
    e->gguf = gguf;
    e->cap = cap;
    e->kv_type = kv_type;
    e->model = pn_qwen4exp_load(gguf, engram_path ? engram_path : sibling);
    free(sibling);
    if (!e->model)
        goto fail;
    e->logits = calloc((size_t)PN_QWEN4EXP_MAX_SEQ * (size_t)e->model->hp.n_vocab, sizeof(float));
    if (!e->logits)
        goto fail;
    if (use_cuda) {
#ifdef USE_CUDA
        if (mtp_path) {   /* the MTP block from its own file (a coded .ingot is fine) */
            pn_gguf_file *gm = pn_gguf_open_any(mtp_path);
            if (!gm || pn_qwen4exp_bind_mtp_file(e->model, gm) != 0) {
                fprintf(stderr, "qwen4exp: MTP file %s does not bind\n", mtp_path);
                if (gm)
                    pn_gguf_close(gm);
                goto fail;
            }
        }
        e->cuda = open_k80(e->model, cap, kv_type, dies, n_dies, mtp_path != NULL);
        if (!e->cuda)
            goto fail;
        e->on_cuda = true;
        /* Decode rows as top-k rows: only k pairs a row cross the ~0.4 GB/s host link, and the
         * sampler refills a row it cannot decide from them (pn_qwen4exp_dense_row), so every pick
         * is the full row's. k well above the serve's top_k (40) lets a sampled row decide
         * without a refill. PN_QWEN4_TOPK=<k> sets k; 0 = full rows. */
        const char *tk = getenv("PN_QWEN4_TOPK");
        const int k = tk ? atoi(tk) : PN_QWEN4EXP_TOPK_DEFAULT;
        if (k > 0 && pn_qwen4exp_cuda_set_topk(e->cuda, k) == 0)
            e->topk = k;
#else
        (void)dies;
        (void)n_dies;
        (void)mtp_path;
        fprintf(stderr, "qwen4exp: this build has no CUDA forward\n");
        goto fail;
#endif
    } else {
        /* The CPU reference reads every weight each token: a coded trunk is decoded whole. */
        if (pn_gguf_acquire(gguf, NULL, NULL, 0) != 0)
            goto fail;
        e->seq[0].cpu = cpu_seq_new(e);
        if (!e->seq[0].cpu)
            goto fail;
    }
    e->n_seq = 1;
    fill_config(cfg, &e->model->hp, cap);
    fprintf(stderr, "engine: qwen4exp: %d layers%s, window %d tokens, KV %s, %s\n",
            e->model->hp.n_layer, e->model->has_mtp ? " + MTP" : "", cap,
            pn_qwen4exp_kv_name(kv_type),
            use_cuda ? "K80 forward (2 TP2 stages + 2 engram dies)" : "CPU reference (fp32)");
    return e;

fail:
    pn_qwen4exp_engine_close(e);
    return NULL;
}

void pn_qwen4exp_engine_close(pn_qwen4exp_engine *e) {
    if (!e)
        return;
    for (int i = 0; i < PN_QWEN4EXP_MAX_SEQ; i++)
        pn_qwen4exp_session_free(e->seq[i].cpu);
    for (int i = 0; i < 2 * PN_QWEN4EXP_MAX_SEQ; i++)
        pn_qwen4exp_snap_free(e->ckpt[i]);
#ifdef USE_CUDA
    pn_qwen4exp_cuda_free(e->cuda);
#endif
    pn_qwen4exp_free(e->model);
    if (e->gguf)
        pn_gguf_close(e->gguf);
    free(e->logits);
    free(e->pipe_rows);
    free(e->spec_rows);
    free(e);
}

bool pn_qwen4exp_engine_on_cuda(const pn_qwen4exp_engine *e) { return e && e->on_cuda; }

int pn_qwen4exp_engine_cap(const pn_qwen4exp_engine *e) { return e ? e->cap : 0; }

/* Sequence i starts over empty. 0 or -1. */
static int engine_reset(pn_qwen4exp_engine *e, int i) {
    e->seq[i].pos = 0;
    e->seq[i].gen++;
#ifdef USE_CUDA
    if (e->cuda) {
        pn_qwen4exp_cuda_select(e->cuda, i);
        return pn_qwen4exp_cuda_reset(e->cuda);
    }
#endif
    pn_qwen4exp_session_free(e->seq[i].cpu);
    e->seq[i].cpu = cpu_seq_new(e);
    return e->seq[i].cpu ? 0 : -1;
}

int pn_qwen4exp_engine_seqs(pn_qwen4exp_engine *e, int n) {
    if (!e || n < 1 || n > PN_QWEN4EXP_MAX_SEQ) {
        fprintf(stderr, "qwen4exp: %d sequences (1 .. %d)\n", n, PN_QWEN4EXP_MAX_SEQ);
        return -1;
    }
    for (int i = n; i < e->n_seq; i++)
        if (e->seq[i].owner) {
            fprintf(stderr, "qwen4exp: sequence %d is held; cannot drop to %d\n", i, n);
            return -1;
        }
    int have = n;
#ifdef USE_CUDA
    if (e->cuda) {
        const int rc = pn_qwen4exp_cuda_seqs(e->cuda, n);
        have = pn_qwen4exp_cuda_n_seq(e->cuda);
        if (rc != 0)
            fprintf(stderr, "qwen4exp: %d of %d sequences fit at window %d (%zu MiB each on the "
                    "fullest trunk die)\n", have, n, e->cap,
                    pn_qwen4exp_cuda_seq_bytes(e->cuda) >> 20);
    }
#endif
    for (int i = n; i < e->n_seq; i++) {
        pn_qwen4exp_session_free(e->seq[i].cpu);
        memset(&e->seq[i], 0, sizeof(e->seq[i]));
    }
    for (int i = e->n_seq; i < have; i++)
        if (!e->on_cuda && !(e->seq[i].cpu = cpu_seq_new(e)))
            have = i;
    e->n_seq = have;
    return have == n ? 0 : -1;
}

int pn_qwen4exp_engine_n_seq(const pn_qwen4exp_engine *e) { return e ? e->n_seq : 0; }

/* Sequence i loses its owner; that state drops to position 0 (it holds nothing now). */
static void displace(pn_qwen4exp_engine *e, int i) {
    if (e->seq[i].owner)
        e->seq[i].owner->pos = 0;
    e->seq[i].owner = NULL;
    e->seq[i].pinned = false;
}

int pn_qwen4exp_engine_reserve_slots(pn_qwen4exp_engine *e, int n) {
    if (!e)
        return -1;
    for (int i = 0; i < e->n_seq; i++)   /* the registry's state (and any other) lets go */
        displace(e, i);
    return pn_qwen4exp_engine_seqs(e, n);
}

/* The sequence state holds, or -1. */
static int seq_of(const pn_qwen4exp_engine *e, const pn_state *state) {
    for (int i = 0; e && state && i < e->n_seq; i++)
        if (e->seq[i].owner == state)
            return i;
    return -1;
}

/* A sequence for state (at position 0, holding none): a free one, else the least recently used
 * that the scheduler has not pinned (its owner drops to position 0); reset, owned by state.
 * free_only: only a free one. The index, or -1. */
static int take_seq(pn_qwen4exp_engine *e, pn_state *state, bool free_only) {
    int i = -1;
    for (int j = 0; j < e->n_seq && i < 0; j++)
        i = e->seq[j].owner ? -1 : j;
    for (int j = 0; j < e->n_seq && i < 0 && !free_only; j++)
        if (!e->seq[j].pinned)
            i = j;
    for (int j = i + 1; j < e->n_seq && i >= 0 && e->seq[i].owner; j++)
        if (!e->seq[j].pinned && e->seq[j].last_use < e->seq[i].last_use)
            i = j;
    if (i < 0 || engine_reset(e, i) != 0)
        return -1;
    displace(e, i);
    e->seq[i].owner = state;
    state->pos = 0;
    return i;
}

int pn_qwen4exp_state_attach(pn_qwen4exp_engine *e, pn_state *state) {
    if (!e || !state)
        return -1;
    state->kv_cache = e;
    state->pos = 0;
    take_seq(e, state, true);   /* none free: the state takes one when it first runs */
    return 0;
}

int pn_qwen4exp_state_bind(pn_state *state, int row) {
    pn_qwen4exp_engine *e = state ? (pn_qwen4exp_engine *)state->kv_cache : NULL;
    if (!e || row < 0 || row >= e->n_seq)
        return -1;
    const int held = seq_of(e, state);
    if (held == row) {
        e->seq[row].pinned = true;
        return 0;
    }
    if (engine_reset(e, row) != 0)
        return -1;
    if (held >= 0)
        displace(e, held);
    displace(e, row);   /* a state that held row before holds nothing now */
    e->seq[row].owner = state;
    e->seq[row].pinned = true;
    state->pos = 0;
    return 0;
}

unsigned pn_qwen4exp_state_seq_gen(const pn_state *state) {
    const pn_qwen4exp_engine *e = state ? (const pn_qwen4exp_engine *)state->kv_cache : NULL;
    const int i = seq_of(e, state);
    return i >= 0 ? e->seq[i].gen : 0;
}

void pn_qwen4exp_state_release(pn_state *state) {
    pn_qwen4exp_engine *e = state ? (pn_qwen4exp_engine *)state->kv_cache : NULL;
    const int i = seq_of(e, state);
    if (i >= 0) {
        e->seq[i].owner = NULL;
        e->seq[i].pinned = false;
    }
    if (state)
        state->kv_cache = NULL;
}

void pn_qwen4exp_state_reset(pn_state *state) {
    pn_qwen4exp_engine *e = state ? (pn_qwen4exp_engine *)state->kv_cache : NULL;
    const int i = seq_of(e, state);
    if (state)
        state->pos = 0;
    if (i >= 0 && engine_reset(e, i) != 0)
        fprintf(stderr, "qwen4exp: reset failed; the next step will refuse\n");
}

/* One token of sequence i on whichever forward the engine runs, logits into its row. 0 or -1. */
static int engine_step(pn_qwen4exp_engine *e, int i, uint32_t token) {
    float *row = e->logits + (size_t)i * (size_t)e->model->hp.n_vocab;
#ifdef USE_CUDA
    if (e->cuda) {
        pn_qwen4exp_cuda_select(e->cuda, i);
        return pn_qwen4exp_cuda_step(e->cuda, token, row, NULL);
    }
#endif
    return pn_qwen4exp_session_step(e->seq[i].cpu, token, row, NULL);
}

/* n tokens of sequence i, the last token's logits into its row. 0 or -1. */
static int engine_prefill(pn_qwen4exp_engine *e, int i, const uint32_t *tokens, int n) {
    float *row = e->logits + (size_t)i * (size_t)e->model->hp.n_vocab;
#ifdef USE_CUDA
    if (e->cuda) {
        pn_qwen4exp_cuda_select(e->cuda, i);
        return pn_qwen4exp_cuda_prefill(e->cuda, tokens, n, row, NULL);
    }
#endif
    return pn_qwen4exp_session_prefill(e->seq[i].cpu, tokens, n, row, NULL);
}

/* The sequence of state on model's engine at the state's position (a state of this model that
 * holds none, at position 0, takes one now), or -1 (*out the engine). */
static int owned(pn_model *model, pn_state *state, const char *what, pn_qwen4exp_engine **out) {
    pn_qwen4exp_engine *e = model ? (pn_qwen4exp_engine *)model->weights : NULL;
    int i = e && state && state->kv_cache == e ? seq_of(e, state) : -1;
    *out = e;
    if (i < 0 && e && state && state->kv_cache == e && state->pos == 0)
        i = take_seq(e, state, false);
    if (i < 0) {
        fprintf(stderr, "qwen4exp: %s: the state holds no sequence of this model (and none can be "
                "taken)\n", what);
        return -1;
    }
    e->seq[i].last_use = ++e->tick;
    if (state->pos != e->seq[i].pos) {
        fprintf(stderr, "qwen4exp: %s: state position %d, sequence at %d (a rewind is not "
                "supported)\n", what, state->pos, e->seq[i].pos);
        return -1;
    }
    return i;
}

/* Sequence i's logits row as a new F32 tensor [n_vocab], or NULL. */
static tm_tensor *logits_tensor(const pn_qwen4exp_engine *e, int i) {
    const size_t nv = (size_t)e->model->hp.n_vocab;
    int64_t shape[1] = { (int64_t)nv };
    tm_tensor *out = tm_empty(shape, 1, TM_F32);
    if (out)
        memcpy(tm_data_f32(out), e->logits + (size_t)i * nv, nv * sizeof(float));
    return out;
}

tm_tensor *pn_qwen4exp_prefill(pn_model *model, const uint32_t *tokens, int n, pn_state *state) {
    pn_qwen4exp_engine *e;
    const int i = owned(model, state, "prefill", &e);
    if (i < 0 || n < 1)
        return NULL;
    if (engine_prefill(e, i, tokens, n) != 0)
        return NULL;
    e->seq[i].pos += n;
    state->pos += n;
    return logits_tensor(e, i);
}

tm_tensor *pn_qwen4exp_forward(pn_model *model, uint32_t token, pn_state *state) {
    pn_qwen4exp_engine *e;
    const int i = owned(model, state, "forward", &e);
    if (i < 0)
        return NULL;
    if (engine_step(e, i, token) != 0)
        return NULL;
    tm_tensor *out = logits_tensor(e, i);
    if (!out)
        return NULL;
    e->seq[i].pos++;
    state->pos++;
    return out;
}

/* One token of each listed sequence: the batched K80 step, or the CPU reference's steps. */
static int engine_step_rows(pn_qwen4exp_engine *e, const int *seqs, const uint32_t *tokens, int n) {
    const size_t nv = (size_t)e->model->hp.n_vocab;
#ifdef USE_CUDA
    if (e->cuda) {
        float *rows = malloc((size_t)n * nv * sizeof(float));
        int rc = rows ? pn_qwen4exp_cuda_step_slots(e->cuda, seqs, tokens, n, rows) : -1;
        for (int u = 0; rc == 0 && u < n; u++)
            memcpy(e->logits + (size_t)seqs[u] * nv, rows + (size_t)u * nv, nv * sizeof(float));
        free(rows);
        return rc;
    }
#endif
    for (int u = 0; u < n; u++)
        if (pn_qwen4exp_session_step(e->seq[seqs[u]].cpu, tokens[u], e->logits + (size_t)seqs[u] * nv,
                                     NULL) != 0)
            return -1;
    return 0;
}

int pn_qwen4exp_decode_slots(pn_model *model, const uint32_t *tokens, pn_state **states, int n,
                             float **logits_out) {
    pn_qwen4exp_engine *e = NULL;
    int seqs[PN_QWEN4EXP_MAX_SEQ];
    if (n < 1 || n > PN_QWEN4EXP_MAX_SEQ)
        return -1;
    for (int u = 0; u < n; u++) {
        if ((seqs[u] = owned(model, states[u], "decode", &e)) < 0)
            return -1;
        for (int v = 0; v < u; v++)
            if (seqs[v] == seqs[u]) {
                fprintf(stderr, "qwen4exp: decode: a state is listed twice\n");
                return -1;
            }
    }
    if (engine_step_rows(e, seqs, tokens, n) != 0)
        return -1;
    for (int u = 0; u < n; u++) {
        e->seq[seqs[u]].pos++;
        states[u]->pos++;
        if (logits_out)
            logits_out[u] = e->logits + (size_t)seqs[u] * (size_t)e->model->hp.n_vocab;
    }
    return 0;
}

bool pn_qwen4exp_owns_state(const pn_model *model) {
    return model && model->forward == pn_qwen4exp_forward && model->weights;
}

bool pn_qwen4exp_topk_rows(const pn_model *model) {
    return pn_qwen4exp_owns_state(model) && ((const pn_qwen4exp_engine *)model->weights)->topk > 0;
}

int pn_qwen4exp_dense_row(void *state_ctx, float *out, int n_vocab) {
#ifdef USE_CUDA
    const pn_state *state = state_ctx;
    const pn_qwen4exp_engine *e = state ? state->kv_cache : NULL;
    const int i = e && e->cuda && e->topk > 0 ? seq_of(e, state) : -1;
    if (i < 0 || n_vocab != e->model->hp.n_vocab)
        return -1;
    return pn_qwen4exp_cuda_dense_row(e->cuda, i, out);
#else
    (void)state_ctx;
    (void)out;
    (void)n_vocab;
    return -1;
#endif
}

bool pn_qwen4exp_mtp_ready(const pn_model *model) {
#ifdef USE_CUDA
    const pn_qwen4exp_engine *e = pn_qwen4exp_owns_state(model) ? model->weights : NULL;
    return e && e->cuda && pn_qwen4exp_cuda_has_mtp(e->cuda);
#else
    (void)model;
    return false;
#endif
}

int pn_qwen4exp_mtp_draft(pn_model *model, pn_state *state, uint32_t seed, int k, uint32_t *drafts) {
#ifdef USE_CUDA
    pn_qwen4exp_engine *e;
    const int i = pn_qwen4exp_mtp_ready(model) ? owned(model, state, "MTP draft", &e) : -1;
    if (i < 0 || pn_qwen4exp_cuda_mtp_draft(e->cuda, &i, &seed, 1, k, drafts) != 0)
        return -1;
    return k;
#else
    (void)model, (void)state, (void)seed, (void)k, (void)drafts;
    return -1;
#endif
}

int pn_qwen4exp_mtp_draft_pick(pn_model *model, pn_state *state, uint32_t seed, int k,
                               uint32_t *drafts, float *confs,
                               int (*more)(void *ctx, int drafted, float conf), void *more_ctx,
                               uint32_t (*pick)(void *ctx, int i, const int *ids, const float *vals,
                                                int n),
                               void *pick_ctx) {
#ifdef USE_CUDA
    pn_qwen4exp_engine *e;
    const int i = pn_qwen4exp_mtp_ready(model) ? owned(model, state, "MTP draft", &e) : -1;
    const pn_qwen4exp_cuda_draft_opts o = { pick, pick_ctx, more, more_ctx, confs };
    return i < 0 ? -1 : pn_qwen4exp_cuda_mtp_draft_ex(e->cuda, i, seed, k, drafts, &o);
#else
    (void)model, (void)state, (void)seed, (void)k, (void)drafts, (void)confs, (void)more;
    (void)more_ctx, (void)pick, (void)pick_ctx;
    return -1;
#endif
}

void pn_qwen4exp_mtp_prefill_end(pn_model *model, pn_state *state, int end) {
#ifdef USE_CUDA
    pn_qwen4exp_engine *e;
    const int i = pn_qwen4exp_mtp_ready(model) ? owned(model, state, "MTP prefill end", &e) : -1;
    if (i >= 0)
        pn_qwen4exp_cuda_mtp_prefill_end(e->cuda, i, end);
#else
    (void)model, (void)state, (void)end;
#endif
}

void pn_qwen4exp_mtp_hist_stats(const pn_model *model, long *rows, long *passes, long *skipped,
                                double *ms) {
#ifdef USE_CUDA
    const pn_qwen4exp_engine *e = pn_qwen4exp_mtp_ready(model) ? model->weights : NULL;
    pn_qwen4exp_cuda_mtp_hist_stats(e ? e->cuda : NULL, rows, passes, skipped, ms);
#else
    (void)model;
    if (rows) *rows = 0;
    if (passes) *passes = 0;
    if (skipped) *skipped = 0;
    if (ms) *ms = 0.0;
#endif
}

void pn_qwen4exp_arm_sampler(const pn_model *model, pn_state *state, pn_sampling_params *sp,
                             float *row) {
    if (!sp || !pn_qwen4exp_topk_rows(model))
        return;
    sp->dense_row = NULL;
    sp->dense_ctx = NULL;
    if (sp->logprobs) {
        if (pn_qwen4exp_dense_row(state, row, model->config.n_vocab) != 0)
            fprintf(stderr, "qwen4exp: logprobs: the full row could not be read; top-k row used\n");
        return;
    }
    sp->dense_row = pn_qwen4exp_dense_row;
    sp->dense_ctx = state;
}

int pn_qwen4exp_spec_verify(pn_model *model, pn_state *state, const uint32_t *toks, int n,
                            float **rows) {
#ifdef USE_CUDA
    pn_qwen4exp_engine *e;
    const int i = pn_qwen4exp_mtp_ready(model) ? owned(model, state, "verify", &e) : -1;
    int seqs[PN_QWEN4EXP_CUDA_VERIFY_SEQ_ROWS];
    if (i < 0 || n < 1 || n > PN_QWEN4EXP_CUDA_VERIFY_SEQ_ROWS)
        return -1;
    const size_t nv = (size_t)e->model->hp.n_vocab;
    if (!e->spec_rows &&
        !(e->spec_rows = malloc((size_t)PN_QWEN4EXP_CUDA_VERIFY_SEQ_ROWS * nv * sizeof(float))))
        return -1;
    for (int r = 0; r < n; r++)
        seqs[r] = i;
    if (pn_qwen4exp_cuda_verify(e->cuda, seqs, toks, n, e->spec_rows, NULL, NULL) != 0)
        return -1;
    *rows = e->spec_rows;
    return 0;
#else
    (void)model, (void)state, (void)toks, (void)n, (void)rows;
    return -1;
#endif
}

int pn_qwen4exp_spec_commit(pn_model *model, pn_state *state, int n_accept) {
#ifdef USE_CUDA
    pn_qwen4exp_engine *e;
    const int i = pn_qwen4exp_mtp_ready(model) ? owned(model, state, "commit", &e) : -1;
    if (i < 0 || pn_qwen4exp_cuda_commit(e->cuda, i, n_accept) != 0)
        return -1;
    e->seq[i].pos += n_accept;
    state->pos += n_accept;
    return 0;
#else
    (void)model, (void)state, (void)n_accept;
    return -1;
#endif
}

bool pn_qwen4exp_pipe_capable(const pn_model *model) {
    /* the K80 layout is always 2 stages (open_k80) */
    return pn_qwen4exp_owns_state(model) &&
           ((const pn_qwen4exp_engine *)model->weights)->on_cuda;
}

bool pn_qwen4exp_pipe_busy(const pn_model *model) {
#ifdef USE_CUDA
    const pn_qwen4exp_engine *e = pn_qwen4exp_owns_state(model) ? model->weights : NULL;
    return e && e->cuda && pn_qwen4exp_cuda_pipe_busy(e->cuda);
#else
    (void)model;
    return false;
#endif
}

int pn_qwen4exp_decode_pipe(pn_model *model, const uint32_t *tokens, pn_state **states, int n,
                            pn_state **done, int *n_done, float **logits_out) {
    pn_qwen4exp_engine *e = pn_qwen4exp_owns_state(model) ? model->weights : NULL;
    int seqs[PN_QWEN4EXP_MAX_SEQ], fin[PN_QWEN4EXP_MAX_SEQ], nf = 0;
    if (!e || !done || !n_done || !logits_out || n < 0 || n > PN_QWEN4EXP_MAX_SEQ ||
        (n > 0 && (!tokens || !states)))
        return -1;
    *n_done = 0;
    for (int u = 0; u < n; u++) {
        if ((seqs[u] = owned(model, states[u], "decode", &e)) < 0)
            return -1;
        for (int v = 0; v < u; v++)
            if (seqs[v] == seqs[u]) {
                fprintf(stderr, "qwen4exp: decode: a state is listed twice\n");
                return -1;
            }
    }
    const size_t nv = (size_t)e->model->hp.n_vocab;
#ifdef USE_CUDA
    if (e->cuda) {
        if (!e->pipe_rows &&
            !(e->pipe_rows = malloc((size_t)PN_QWEN4EXP_MAX_SEQ * nv * sizeof(float))))
            return -1;
        if (pn_qwen4exp_cuda_step_pipe(e->cuda, seqs, tokens, n, fin, &nf, e->pipe_rows) != 0)
            return -1;
        for (int k = 0; k < nf; k++)
            memcpy(e->logits + (size_t)fin[k] * nv, e->pipe_rows + (size_t)k * nv,
                   nv * sizeof(float));
    } else
#endif
    {
        if (n > 0 && engine_step_rows(e, seqs, tokens, n) != 0)
            return -1;
        memcpy(fin, seqs, (size_t)n * sizeof(int));
        nf = n;
    }
    for (int k = 0; k < nf; k++) {
        q4s_seq *q = &e->seq[fin[k]];
        q->pos++;
        if (q->owner)   /* pinned slot states keep their sequence while it is in flight */
            q->owner->pos++;
        done[k] = q->owner;
        logits_out[k] = e->logits + (size_t)fin[k] * nv;
    }
    *n_done = nf;
    return 0;
}

/* ---- snapshots (qwen4exp_snapshot.h) --------------------------------------------------- */

/* Snapshot sequence i at its position, tagged with its generation. */
static pn_qwen4exp_snap *seq_snapshot(pn_qwen4exp_engine *e, int i, pn_qwen4exp_snap_kind kind) {
    pn_qwen4exp_snap *snap = NULL;
#ifdef USE_CUDA
    if (e->cuda) {
        pn_qwen4exp_cuda_select(e->cuda, i);
        snap = pn_qwen4exp_cuda_snapshot(e->cuda, kind);
    } else
#endif
        snap = pn_qwen4exp_session_snapshot(e->seq[i].cpu, kind);
    pn_qwen4exp_snap_set_tag(snap, e->seq[i].gen);
    return snap;
}

/* The forward's restore into sequence i. 0 or -1. */
static int seq_restore(pn_qwen4exp_engine *e, int i, const pn_qwen4exp_snap *snap) {
#ifdef USE_CUDA
    if (e->cuda) {
        pn_qwen4exp_cuda_select(e->cuda, i);
        return pn_qwen4exp_cuda_restore(e->cuda, snap);
    }
#endif
    return pn_qwen4exp_session_restore(e->seq[i].cpu, snap);
}

/* Does a FULL image fit this engine (its layout, its window)? Checked before a sequence is taken,
 * so a blob of another layout never costs a resident conversation. */
static int image_fits(const pn_qwen4exp_engine *e, const pn_qwen4exp_snap *snap) {
    uint64_t layout = 0;
#ifdef USE_CUDA
    if (e->cuda)
        layout = pn_qwen4exp_cuda_layout(e->cuda);
    else
#endif
        layout = e->seq[0].cpu ? pn_qwen4exp_session_layout(e->seq[0].cpu) : 0;
    return layout && pn_qwen4exp_snap_layout(snap) == layout && pn_qwen4exp_snap_pos(snap) > 0 &&
           pn_qwen4exp_snap_pos(snap) <= e->cap;
}

void *pn_qwen4exp_state_snapshot(const pn_state *state, int pos, int full) {
    pn_qwen4exp_engine *e = state ? (pn_qwen4exp_engine *)state->kv_cache : NULL;
    const int i = seq_of(e, state);
    if (i < 0 || e->seq[i].pos != pos || state->pos != pos)
        return NULL;
    return seq_snapshot(e, i, full ? PN_QWEN4EXP_SNAP_FULL : PN_QWEN4EXP_SNAP_RECURRENT);
}

int pn_qwen4exp_state_snapshot_valid(const pn_state *state, const void *snap) {
    const pn_qwen4exp_engine *e = state ? (const pn_qwen4exp_engine *)state->kv_cache : NULL;
    if (!e || !snap)
        return 0;
    if (pn_qwen4exp_snap_kind_of(snap) == PN_QWEN4EXP_SNAP_FULL)
        return 1;
    const int i = seq_of(e, state), p = pn_qwen4exp_snap_pos(snap);
    return i >= 0 && pn_qwen4exp_snap_tag(snap) == e->seq[i].gen && p <= e->seq[i].pos &&
           p <= state->pos;
}

int pn_qwen4exp_state_restore(pn_state *state, const void *snap_v) {
    pn_qwen4exp_engine *e = state ? (pn_qwen4exp_engine *)state->kv_cache : NULL;
    const pn_qwen4exp_snap *snap = snap_v;
    if (!e || !snap)
        return -1;
    const int full = pn_qwen4exp_snap_kind_of(snap) == PN_QWEN4EXP_SNAP_FULL;
    int i = seq_of(e, state);
    if (!full && !pn_qwen4exp_state_snapshot_valid(state, snap)) {
        fprintf(stderr, "qwen4exp: checkpoint at %d does not belong to the state's sequence\n",
                pn_qwen4exp_snap_pos(snap));
        return -1;
    }
    if (full && !image_fits(e, snap)) {
        fprintf(stderr, "qwen4exp: session image does not fit this load (layout or window)\n");
        return -1;
    }
    /* a FULL image starts from an emptied sequence: the state's own, or one it takes */
    if (full && i >= 0 && engine_reset(e, i) != 0)
        return -1;
    if (full && i < 0) {
        state->pos = 0;
        if ((i = take_seq(e, state, false)) < 0)
            return -1;
    }
    if (seq_restore(e, i, snap) != 0) {
        /* the forward refused or broke mid-copy: start over empty rather than serve a mix */
        (void)engine_reset(e, i);
        state->pos = 0;
        return -1;
    }
    e->seq[i].pos = pn_qwen4exp_snap_pos(snap);
    e->seq[i].last_use = ++e->tick;
    state->pos = e->seq[i].pos;
    return 0;
}

int pn_qwen4exp_checkpoint_save(pn_state *state, int ck) {
    pn_qwen4exp_engine *e = state ? (pn_qwen4exp_engine *)state->kv_cache : NULL;
    if (!e || ck < 0 || ck >= 2 * PN_QWEN4EXP_MAX_SEQ)
        return -1;
#ifdef USE_CUDA
    /* the K80 retakes into the checkpoint's own page-locked storage (taken inside a prefill) */
    if (e->cuda) {
        const int i = seq_of(e, state);
        if (i < 0 || e->seq[i].pos != state->pos)
            return -1;
        pn_qwen4exp_cuda_select(e->cuda, i);
        if (pn_qwen4exp_cuda_checkpoint(e->cuda, &e->ckpt[ck]) != 0)
            return -1;
        pn_qwen4exp_snap_set_tag(e->ckpt[ck], e->seq[i].gen);
        return 0;
    }
#endif
    pn_qwen4exp_snap *snap = pn_qwen4exp_state_snapshot(state, state->pos, 0);
    if (!snap)
        return -1;
    pn_qwen4exp_snap_free(e->ckpt[ck]);
    e->ckpt[ck] = snap;
    return 0;
}

int pn_qwen4exp_checkpoint_restore(pn_state *state, int ck, int pos) {
    pn_qwen4exp_engine *e = state ? (pn_qwen4exp_engine *)state->kv_cache : NULL;
    if (!e || ck < 0 || ck >= 2 * PN_QWEN4EXP_MAX_SEQ || !e->ckpt[ck] ||
        pn_qwen4exp_snap_pos(e->ckpt[ck]) != pos)
        return -1;
    return pn_qwen4exp_state_restore(state, e->ckpt[ck]);
}
