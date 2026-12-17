/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_cuda_internal.h
 * @brief  Qwen4 K80 forward: device weights, per-die scratch, stages, rank pairs, shards.
 *
 * A stage is 1 die, or 2 dies (a rank pair on one board) splitting every layer's heads and
 * output rows (tensor parallel, TP2). A rank computes whole output rows only, and the
 * exchanges are gathers (no partial sums), so any layout gives the bits of one die.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_QWEN4EXP_CUDA_INTERNAL_H
#define PN_QWEN4EXP_CUDA_INTERNAL_H

#ifdef USE_CUDA

#include "cuda/fc_cuda.h"
#include "qwen4exp.h"
#include "qwen4exp_snapshot.h"
#include "qwen4exp_forward_cuda.h"

#ifdef __cplusplus
extern "C" {
#endif

#define PN_Q4C_MAX_STAGES 8
#define PN_Q4C_MAX_TOPK   32
#define PN_Q4C_N_XCHG     4    /* exchange sites per layer: E1 core, E2 out, E3 hid, E4 down */
#define PN_Q4C_VROWS      16   /* rows of one verify pass (all its sequences) */
#define PN_Q4C_VSEQ_ROWS  4    /* rows of one sequence in a verify: the seed + 3 drafts */
#define PN_Q4C_MTP_QUEUE  8    /* MTP rows a sequence holds back for the next draft's first pass */

/** A matvec-ready weight: Q8_0 repacked (fc_repack_weight), BF16 / F32 as stored. */
typedef struct {
    fc_buffer *buf;     /* owned */
    int type;           /* GGUF type id */
    int rows, cols, row_stride;
} pn_q4c_weight;

/** One HC mixer on the device: fc_hc_weights plus what it owns. */
typedef struct {
    fc_buffer *gamma, *down, *inject, *up, *inj_view;
    fc_hc_weights w;
} pn_q4c_hc;

/** A rank's routed + shared MoE. grouped = the two-launch expert kernels. */
typedef struct {
    pn_q4c_weight router, gate_shexp, up_shexp, down_shexp;
    fc_buffer *gate_inp_shexp;              /* f32 [n_embd] */
    int grouped;
    fc_buffer *gate_all, *up_all, *down_all; /* grouped: fc_moe_repack layout */
    int exp_type, gate_up_stride, down_stride;
    pn_q4c_weight *gate_exp, *up_exp, *down_exp;   /* [n_expert] dense (fallback) */
} pn_q4c_moe;

/** A rank's GDN layer weights (its k-heads, v-heads and output rows). */
typedef struct {
    pn_q4c_weight qkv, z, beta, alpha, out;
    fc_buffer *conv1d, *dt, *a, *norm;
} pn_q4c_gdn;

/** A rank's QSA layer weights (its heads and output rows; the indexer whole). */
typedef struct {
    pn_q4c_weight q, k, v, o, idx_q, idx_k;
    fc_buffer *q_norm, *k_norm, *idx_q_norm, *idx_k_norm;
} pn_q4c_qsa;

/** The PLE layer's weights in foundry's layout (whole on each rank of the PLE stage). */
typedef struct {
    fc_ple_weights w;
} pn_q4c_ple;

/** One engram shard: table rows [row_begin, row_end) on its die, and its gather output. With
 * g->side the engram dies also hold the token embedding (shard 0) and the lm_head (vocab rows
 * [vocab_begin, vocab_end) on each shard): row gathers and the last matvec, off the trunk dies
 * that hold the KV cache. */
typedef struct {
    fc_cuda_ctx *ctx;       /* the shard's die: a trunk die's, or an engram-only die's */
    int own_ctx;            /* 1: an engram-only die this handle created */
    int device;
    uint64_t row_begin, row_end;
    fc_buffer *table, *rows, *part, *mask;  /* table: raw Q8_0 rows, or the coded block area */
    fc_buffer *image;                       /* coded engram: the row access table image */
    fc_q80r_shard q80r;                     /* coded engram: what fc_ple_gather_q80r reads */
    int vocab_begin, vocab_end;             /* side: this shard's lm_head rows */
    pn_q4c_weight lm_head;                  /* side */
    fc_buffer *m, *logits;                  /* side: the head mixer's output row, the logits */
    fc_buffer *slot_m, *slot_logits;        /* side, batched step: [PN_Q4C_MAX_SEQ] rows of both */
    fc_buffer *embd, *tok, *mask1, *e, *X;  /* side, shard 0: token_embd and its pass rows */
} pn_q4c_shard;

/** Device bytes of one die by what holds them (qwen4exp_cuda_ledger.c): `context` is what
 * the driver took before the first allocation (context, modules, cuBLAS), each class the sum
 * of its fc_buffer allocations, `other` the driver's use beyond both (allocation rounding). */
enum { PN_Q4C_MEM_EMBD, PN_Q4C_MEM_HEAD, PN_Q4C_MEM_PLE, PN_Q4C_MEM_ENGRAM, PN_Q4C_MEM_HC,
       PN_Q4C_MEM_BLOCK, PN_Q4C_MEM_MOE, PN_Q4C_MEM_SCRATCH, PN_Q4C_MEM_STATE, PN_Q4C_MEM_N };
typedef struct {
    size_t total, free_at_init;
    size_t cls[PN_Q4C_MEM_N];
} pn_q4c_ledger;

/** Every device weight of one trunk layer on one rank. */
typedef struct {
    fc_cuda_ctx *ctx;
    pn_q4c_hc hc_attn, hc_ffn;
    pn_q4c_gdn gdn;
    pn_q4c_qsa qsa;
    pn_q4c_moe moe;
} pn_q4c_layer;

/** One layer's per-sequence state on one rank. */
typedef struct {
    fc_buffer *conv_state, *ssm_state;              /* GDN */
    fc_buffer *k_cache, *v_cache, *raw_ring, *pool; /* QSA */
    fc_buffer *k_sink, *v_sink, *k_win, *v_win;     /* Q4 KV: the fp16 shadow */
} pn_q4c_layer_state;

/** Everything one sequence owns (the rest of the handle is shared by every sequence): the
 * layers' recurrent / cache state, the PLE input ring on each rank of the PLE stage, the
 * engram hash history, the position and the failed-step mark. A batched step runs one token
 * of several sequences together (qwen4exp_cuda_slots.c). */
typedef struct {
    pn_q4c_layer_state *st[2];              /* [rank][n_layer (+ 1: the MTP block's, with g->mtp)] */
    fc_buffer *ring[2];                     /* rank p of the PLE stage: the PLE conv ring */
    pn_qwen4exp_ple_ctx ple_ctx;
    int n, broken;
    /* MTP (g->mtp): the head's filled KV slots and the trunk residual of position n - 1 (the
     * next catch-up row's h; zeros at position 0), host [hc * n_embd] */
    int mtp_n;
    float *mtp_h;
    /* rows pushed but not yet run (qwen4exp_cuda_mtp.c): tokens and their h inputs [hc * n_embd] */
    int mtp_q;
    uint32_t mtp_qtok[PN_Q4C_MTP_QUEUE];
    float *mtp_qh;
    /* a verify waiting for its commit (qwen4exp_cuda_verify.c): its rows in the pass, the
     * engram history before it, its index among the pass's sequences */
    int v_rows, v_ord;
    int v_row[PN_Q4C_VSEQ_ROWS];
    pn_qwen4exp_ple_ctx v_ple;
} pn_q4c_seq;

#define PN_Q4C_MAX_SEQ 16

/** A rank's share of the dims TP splits (the whole model when n_rank = 1). */
typedef struct {
    int n_head, n_head_kv;      /* QSA heads */
    int nk, nv, conv;           /* GDN k-heads, v-heads, conv channels */
    int ff, sff;                /* expert / shared ff rows */
    int out;                    /* output rows of o_proj / ssm_out / down: n_embd / n_rank */
    int vocab;                  /* lm_head rows */
} pn_q4c_local;

/** Scratch shared by every layer of the die (all fully overwritten per use), sized for a
 * prefill pass of g->rows tokens (token-major rows; a step uses row 0). The exchange pairs
 * (core_l -> core_f, half -> y, hidl -> hidf, mol -> mof) are the same buffer when the stage
 * has one rank. MoE rows of a pass of n tokens: hidl / hidf = n * k routed rows then n shared
 * rows; mol / mof = n routed rows then n shared rows (for n = 1 the step's layout). */
typedef struct {
    fc_buffer *X[2], *m, *y, *inject[2], *xn, *lo;
    fc_buffer *qkv, *z, *beta, *alpha, *gdec, *conv_out, *qg, *kg, *vg, *ys;
    fc_buffer *qfull, *q, *zq, *k, *v, *ki, *qi, *scores, *sel, *pos;
    fc_buffer *m_scr, *l_scr, *acc_scr;
    fc_buffer *logits_r, *top_idx, *top_wt, *sh_gate, *sh_up, *exp_out;
    fc_buffer *e, *err, *ple_scr, *logits, *tok, *mask1;
    fc_buffer *core_l, *half, *hidl, *mol;            /* this rank's rows */
    fc_buffer *core_f, *hidf, *mof;                   /* gathered (aliases with one rank) */
    fc_buffer *sync;                                  /* exchange counters (rank pairs) */
    fc_buffer *hidl_row[PN_Q4C_MAX_TOPK + 1], *hidf_row[PN_Q4C_MAX_TOPK + 1];  /* views */
    fc_buffer *mol_sh, *mof_sh;                       /* views: the shared expert's row */
    fc_buffer *rope_freq, *zero_e;                    /* initialised, not plain scratch */
    fc_buffer *ecount, *ereq, *wlist;                 /* Q8_0 expert dedup lists, or NULL */
} pn_q4c_scratch;

/** A trunk die (one rank of one stage): its context, scratch, and on the PLE stage the
 * landing buffers of every shard's partial. */
typedef struct {
    fc_cuda_ctx *ctx;
    int device;
    pn_q4c_scratch sc;
    fc_buffer *part[FC_PLE_MAX_SHARDS], *mask[FC_PLE_MAX_SHARDS];
    int top_idx[PN_Q4C_MAX_TOPK];       /* the expert fallback's selection, read back */
    float top_wt[PN_Q4C_MAX_TOPK];
    fc_buffer *slot_pos;                /* batched step: each row's position [rows] (int) */
    fc_buffer *slot_logits;             /* batched step, last stage: [PN_Q4C_MAX_SEQ][loc.vocab] */
    /* verify rollback (qwen4exp_cuda_verify.c): every GDN layer's conv + recurrent state after
     * each row [row][GDN layer of the stage], the PLE ring slots the rows overwrite [row], the
     * QSA indexer rings before the pass [sequence][QSA layer of the stage] */
    fc_buffer *vsnap, *vring, *vraw;
    /* MTP stage (g->mtp, die[g->n_stage][p]): the front's rows */
    fc_buffer *mtp_en, *mtp_hin, *mtp_hn, *mtp_cat;
} pn_q4c_die;

/** One pass's place in the trunk issue: its next layer il (up to end), its rows (seqs: the batched
 * step's row sequences, or NULL), the pass rows' buffer index and whether a MoE output is pending.
 * pn_q4c_trunk runs one from layer 0 to the end; the pipelined step runs two, interleaved. */
typedef struct {
    int il, end, n, pos, cur, pending, stage_pos;
    const int *seqs;
} pn_q4c_tcur;

struct pn_qwen4exp_cuda {
    const pn_qwen4exp_model *m;
    int cap, idx_f16, kv_type, split_len, splits, score_grid, taps;
    int serial_prefill;                     /* 1: drain after every prefill pass (opts) */
    int dpos;                               /* 1: decode QSA RoPE / KV append read the device
                                               position (PN_QWEN4_DPOS=0: the host value) */
    int kv_sink, kv_win;                    /* Q4 / Q8W KV: the shadow's live sink / window */
    pn_qwen4exp_snap_mem snap_mem;          /* checkpoints' page-locked storage (die 0's ctx) */
    int rows;                               /* prefill tokens per pass (scratch rows) */
    int score_rows;                         /* QSA prefill query rows scored per pass */
    int dedup_wmax;                         /* work-list length of the dedup gate/up, 0 = off */
    int n_stage, n_rank, ple_stage;
    int layer_lo[PN_Q4C_MAX_STAGES + 1];    /* stage s runs layers [layer_lo[s], layer_lo[s+1]) */
    int peer[PN_Q4C_MAX_STAGES];            /* 1: the stage's rank pair exchanges on device */
    pn_q4c_local loc;
    pn_q4c_die die[PN_Q4C_MAX_STAGES][2];
    int n_shard;
    pn_q4c_shard shard[FC_PLE_MAX_SHARDS];
    pn_q4c_layer *layers[2];                /* [rank][n_layer] */
    pn_q4c_seq seq[PN_Q4C_MAX_SEQ];         /* sequences [0, n_seq) */
    int n_seq;
    pn_q4c_seq *sq;                         /* the sequence a step / prefill / reset runs on */
    const int *row_seq;                     /* batched step: row t is sequence row_seq[t]; else NULL */
    pn_q4c_hc head[2];                      /* last stage, whole on each rank */
    pn_q4c_weight lm_head[2];               /* last stage, a rank's vocab rows (not with side) */
    fc_buffer *embd;                        /* stage 0 rank 0: token_embd raw rows (not with side) */
    int side;                               /* 1: token_embd + lm_head on the engram dies */
    int hc_widen;                           /* 1: Q8_0 HC mixers as F32 */
    int moe_q80_wide;                       /* 1: Q8_0 experts in the 288-B layout, not 272-B */
    int ctx_flags;                          /* fc_cuda_init_device_flags of every die */
    struct pn_q4c_ingot *ingot;             /* a coded trunk decoding on the dies (load only) */
    pn_q4c_ledger mem_die[PN_Q4C_MAX_STAGES][2], mem_shard[FC_PLE_MAX_SHARDS];
    pn_q4c_ple ple[2];                      /* ple_stage */
    float *taps_host;                       /* [n_layer][hc * n_embd] when taps */
    float *xfer_host;                       /* staging for cross-die copies */
    int topk;                               /* > 0: logits rows read back as their topk largest */
    int *tk_idx;                            /* [n_shard][rows][topk] each shard's pairs (side) */
    float *tk_val;
    int tk_n, tk_slots;                     /* the last top-k read: its rows, from slot_logits */
    int tk_seq[PN_Q4C_MAX_SEQ];             /* its row t's sequence (dense refills) */
    struct pn_q4c_steplog *slog;            /* PN_QWEN4_STEP_LEDGER, or NULL */
    /* the pipelined step's group in flight (pn_qwen4exp_cuda_step_pipe): its rows' sequences and
     * its place in the trunk (the last stage next); pipe_n = 0: none */
    int pipe_n;
    int pipe_seqs[PN_Q4C_MAX_SEQ];
    uint32_t pipe_tok[PN_Q4C_MAX_SEQ];      /* its tokens (the MTP history takes them as it finishes) */
    pn_q4c_tcur pipe_at;
    /* batched rows at given positions (a verify, an MTP pass): row t at row_pos[t]; NULL = each
     * row at its sequence's length */
    const int *row_pos;
    /* verify (qwen4exp_cuda_verify.c): rows of the pass waiting for commits (0: none), whether
     * the GDN rows snapshot their state, the rows the rollback buffers hold, each row's position */
    int v_pending, v_snap, v_cap, v_n;
    int v_pos[PN_Q4C_VROWS], v_slot[PN_Q4C_VROWS];   /* v_slot: the row's snapshot, -1 for a last row */
    uint32_t v_tok[PN_Q4C_VROWS];
    /* MTP block (qwen4exp_cuda_mtp.c): an extra stage g->n_stage after the trunk with its layer at
     * index n_layer; on the engram dies with side (it shares their embedding and lm_head), else on
     * the last stage's dies. Its head mixer and input projection whole on each rank. */
    int mtp;
    pn_q4c_hc mtp_head[2];
    pn_q4c_weight mtp_eh[2];
    fc_buffer *mtp_enorm[2], *mtp_hnorm[2];   /* hnorm: tiled over g->rows rows */
    float *mtp_host;                          /* a pass's h input rows [rows][hc * n_embd] */
    float *mtp_hbuf;                          /* a trunk pass's residuals read back for the head */
    float *v_h;                               /* [VROWS][hc * n_embd]: the verify rows' residuals (MTP) */
    struct pn_q4c_graphs *graphs;           /* decode graphs (qwen4exp_cuda_graph.c) */
    struct pn_q4c_megak *megak;             /* megakernel segments (qwen4exp_cuda_megak.c) */
    struct pn_q4c_dx *dx;                   /* stream-ordered cross-die copies (devxfer.c) */
};

/** The stage that runs trunk layer il. */
int pn_q4c_stage_of(const struct pn_qwen4exp_cuda *g, int il);

/** Copy bytes from src (on src_ctx) to dst (on dst_ctx): device to device on one die,
 * else through the host (src_ctx is synced first). 0 or -1. */
int pn_q4c_xfer(struct pn_qwen4exp_cuda *g, fc_cuda_ctx *src_ctx, fc_buffer *src,
                fc_cuda_ctx *dst_ctx, fc_buffer *dst, size_t bytes);

/**
 * Exchange of stage s's rank pair (qwen4exp_cuda_tp.c): rank p's src holds, per row,
 * `chunks` runs of `width` floats; run r of rank p lands at column r * (row / chunks) +
 * p * width of the `row`-float rows of both ranks' dst. On device (a counter-ordered
 * kernel per rank) when the pair has a peer link, else through the host. A no-op with
 * one rank (dst is src). 0 or -1.
 */
int pn_q4c_gather(struct pn_qwen4exp_cuda *g, int s, int slot, fc_buffer *const src[2],
                  fc_buffer *const dst[2], int width, int chunks, int row, int n);

/** Enable the peer link of every rank pair and zero the exchange counters. 0 or -1. */
int pn_q4c_tp_init(struct pn_qwen4exp_cuda *g);

/* n tokens (positions pos .. pos + n - 1) through the phases of a block on die dv, rank p
 * (qwen4exp_cuda_blocks.c). n = 1 runs the step kernels (QSA decode, single matvecs); n > 1
 * the batched ones (QSA prefill, GDN scans, _nx matvecs and MoE). Each returns 0 or -1 for a
 * refused launch. */
int pn_q4c_gdn_core(struct pn_qwen4exp_cuda *g, pn_q4c_die *dv, int p, int il, int n);
int pn_q4c_qsa_core(struct pn_qwen4exp_cuda *g, pn_q4c_die *dv, int p, int il, int pos, int n);
int pn_q4c_out_rows(struct pn_qwen4exp_cuda *g, pn_q4c_die *dv, int p, int il, int n);
int pn_q4c_moe_up(struct pn_qwen4exp_cuda *g, pn_q4c_die *dv, int p, int il, int n);
int pn_q4c_moe_down(struct pn_qwen4exp_cuda *g, pn_q4c_die *dv, int p, int il, int n);
int pn_q4c_moe_combine(struct pn_qwen4exp_cuda *g, pn_q4c_die *dv, int p, int il, int n);
/* One token's QSA KV in the cache format of g->kv_type (Q4 / Q8W also feed the fp16 sink /
 * window), then its decode attention (pos: the device position, core: the output row). The step
 * and the batched rows share both, each on its sequence's layer state st. 0 or -1. */
int pn_q4c_kv_append(struct pn_qwen4exp_cuda *g, fc_cuda_ctx *c, const pn_q4c_layer_state *st,
                     fc_buffer *k, fc_buffer *v, int pos);
int pn_q4c_qsa_attend(struct pn_qwen4exp_cuda *g, pn_q4c_die *dv, const pn_q4c_layer_state *st,
                      fc_buffer *q, fc_buffer *zq, fc_buffer *pos, fc_buffer *core);
/* Batched step rows (g->row_seq set; qwen4exp_cuda_slots.c): row t of the pass is one token of
 * sequence row_seq[t] at that sequence's position. The weight phases run over every row as a
 * prefill pass does; the phases that read or write a sequence's state run row by row with the
 * step kernels on that sequence's buffers. */
int pn_q4c_gdn_core_rows(struct pn_qwen4exp_cuda *g, pn_q4c_die *dv, int p, int il, int n);
int pn_q4c_qsa_core_rows(struct pn_qwen4exp_cuda *g, pn_q4c_die *dv, int p, int il, int n);
/* One decode row's q / k norm + RoPE and its KV append (layer il, rank p, on st) at position pos:
 * with g->dpos at the device int dpos instead (the same bits; a decode graph then replays it at
 * any position). 0 or -1. */
int pn_q4c_qsa_rope_append(struct pn_qwen4exp_cuda *g, pn_q4c_die *dv, int p, int il,
                           const pn_q4c_layer_state *st, fc_buffer *q, fc_buffer *k, fc_buffer *v,
                           int pos, fc_buffer *dpos);
int pn_q4c_ple_apply_rows(struct pn_qwen4exp_cuda *g, pn_q4c_die *dv, int p, fc_buffer *X, int n);
/** Embedding of n tokens into the pass rows X[cur] (qwen4exp_forward_cuda.c; with side on
 * shard 0, issued before the engram gathers). 0 or -1. */
int pn_q4c_embed_rows(struct pn_qwen4exp_cuda *g, const uint32_t *tokens, int n, int cur);
/** Every layer (without side, the embedding first) (qwen4exp_forward_cuda.c); pos is the first
 * row's position (unused for batched step rows). stage_pos: upload pos to each later stage's dies
 * at its hand-off (a prefill / step pass; the caller uploads stage 0's); 0 for the batched step,
 * which has its own slot_pos. */
int pn_q4c_trunk(struct pn_qwen4exp_cuda *g, const uint32_t *tokens, int n, int pos, int *cur,
                 int stage_pos);
/** Issue layer c->il (after the hand-off when it opens a stage past 0) and advance. 0 or -1. */
int pn_q4c_trunk_layer(struct pn_qwen4exp_cuda *g, pn_q4c_tcur *c);
/** -1 (stderr names what) while a pipelined group is in flight, else 0 (qwen4exp_cuda_slots.c). */
int pn_q4c_pipe_refuse(const struct pn_qwen4exp_cuda *g, const char *what);
/** Sync every trunk and shard die. */
void pn_q4c_sync_all(struct pn_qwen4exp_cuda *g);
/** Allocate sequence q's zeroed state (every rank's layers, the PLE ring). 0 or -1. */
int pn_q4c_seq_alloc(struct pn_qwen4exp_cuda *g, pn_q4c_seq *q);
/** Free sequence q's device state and zero it. */
void pn_q4c_seq_free(struct pn_qwen4exp_cuda *g, pn_q4c_seq *q);

/** The engram row ids of n tokens (host) and every shard's gather on its die. */
int pn_q4c_engram_issue(struct pn_qwen4exp_cuda *g, const uint32_t *tokens, int n);
/** Shard partials to dv, owner select, the PLE layer on X's n rows (rank p's PLE weights). */
int pn_q4c_ple_layer(struct pn_qwen4exp_cuda *g, pn_q4c_die *dv, int p, fc_buffer *X, int n);
/** X streams <- token_embd (raw Q8_0 rows `embd` on ctx)[tokens[t]] for n tokens; tok, mask1
 * and e are ctx's pass scratch. */
int pn_q4c_embed(struct pn_qwen4exp_cuda *g, fc_cuda_ctx *ctx, fc_buffer *embd, fc_buffer *tok,
                 fc_buffer *mask1, fc_buffer *e, const uint32_t *tokens, int n, fc_buffer *X);
/** One HC mixer on n rows of X[cur]; with inject_prev the pending y is combined first, into
 * X[1 - cur] (the caller makes it current). inject_out NULL for the head mixer. */
int pn_q4c_mix(struct pn_qwen4exp_cuda *g, pn_q4c_die *dv, const pn_q4c_hc *w, int cur,
               fc_buffer *inject_prev, fc_buffer *inject_out, int n);

/** Row runs of a tensor: a rank's rows, concatenated in run order. */
#define PN_Q4C_MAX_RUNS 512   /* one per expert at most */
typedef struct {
    int n;
    uint64_t r0[PN_Q4C_MAX_RUNS], len[PN_Q4C_MAX_RUNS];
} pn_q4c_runs;

/** Append run [r0, r0 + len) (qwen4exp_cuda_weights.c). */
void pn_q4c_runs_add(pn_q4c_runs *r, uint64_t r0, uint64_t len);

/** The rows of runs as a matvec-ready weight on ctx. 0 or -1 (stderr names what). */
int pn_q4c_weight_runs(fc_cuda_ctx *ctx, const pn_qwen4exp_tensor *t, const pn_q4c_runs *r,
                       pn_q4c_weight *w, const char *what);

/** The rows of runs of an F32 tensor, as stored, on ctx; for a vector (one row) the runs
 * count elements. NULL on error (stderr). */
fc_buffer *pn_q4c_f32_runs(fc_cuda_ctx *ctx, const pn_qwen4exp_tensor *t, const pn_q4c_runs *r,
                           const char *what);

/** Free a weight and zero it. */
void pn_q4c_weight_free(pn_q4c_weight *w);

/** Rank p's GDN / QSA / MoE weights of layer il on ctx (qwen4exp_cuda_layer_weights.c). */
int pn_q4c_gdn_upload(const struct pn_qwen4exp_cuda *g, fc_cuda_ctx *ctx, int p, int il,
                      pn_q4c_gdn *d);
int pn_q4c_qsa_upload(const struct pn_qwen4exp_cuda *g, fc_cuda_ctx *ctx, int p, int il,
                      pn_q4c_qsa *d);
int pn_q4c_moe_upload(const struct pn_qwen4exp_cuda *g, fc_cuda_ctx *ctx, int p, int il,
                      pn_q4c_moe *d);
void pn_q4c_gdn_free(pn_q4c_gdn *d);
void pn_q4c_qsa_free(pn_q4c_qsa *d);
void pn_q4c_moe_free(pn_q4c_moe *d, int n_expert);

/** Upload every weight of m to its stage's dies. 0 or -1 (stderr names the tensor). */
int pn_q4c_weights_upload(struct pn_qwen4exp_cuda *g);
/** A coded trunk (gguf_ingot.h): decode the tensors outside the layers and the PLE layer before
 * the uploads (weights_upload decodes and releases each other layer itself), and release them all
 * after the side upload. A plain GGUF: nothing to do. acquire: 0 or -1. Each tensor decodes on
 * one of the model's dies, one lane per board, at once (Ingot's kernels; PN_INGOT_DECODE=cpu: on
 * the CPU), back into acquire's host bytes, hash checked; release reports the decode and frees
 * the kernels. */
int pn_q4c_trunk_acquire(struct pn_qwen4exp_cuda *g);
void pn_q4c_trunk_release(struct pn_qwen4exp_cuda *g);

/* Embedding and lm_head on the engram dies (qwen4exp_cuda_side.c). */
/** Bytes shard i will hold besides its engram rows (side weights + side scratch), so the row
 * plan leaves room; 0 without side. */
uint64_t pn_q4c_side_bytes(const struct pn_qwen4exp_cuda *g, int i);
/** Upload the side weights and allocate the side scratch. 0 or -1. */
int pn_q4c_side_upload(struct pn_qwen4exp_cuda *g);
void pn_q4c_side_free(struct pn_qwen4exp_cuda *g);
/** Embed n tokens on shard 0 and land the streams in X[cur] of both stage-0 ranks. 0 or -1. */
int pn_q4c_side_embed(struct pn_qwen4exp_cuda *g, const uint32_t *tokens, int n, int cur);
/** The lm_head of row `row` of the last stage's head output (rank 0's m), each shard its
 * vocab rows; logits read back after sync. 0 or -1. */
int pn_q4c_side_logits(struct pn_qwen4exp_cuda *g, int row);
/** Copy every shard's logits into logits [n_vocab] (after a sync); top-k rows when g->topk. */
void pn_q4c_side_read_logits(struct pn_qwen4exp_cuda *g, float *logits);
/** g->topk > 0: rows [0, n) of each shard's logits (slot_logits when slots, else logits, n = 1)
 * as top-k rows into logits [n][n_vocab]. 0, or -1 (nothing usable written: read full rows). */
int pn_q4c_side_topk(struct pn_qwen4exp_cuda *g, int n, int slots, float *logits);

/* Device memory ledger (qwen4exp_cuda_ledger.c). */
/** Record each die's free memory before the handle allocates anything on it. */
void pn_q4c_ledger_init(struct pn_qwen4exp_cuda *g);
/** Bytes ctx has allocated (fc_ctx_alloc_bytes); a class is the difference of two marks. */
size_t pn_q4c_ledger_mark(fc_cuda_ctx *ctx);
/** Add the allocations of ctx since `mark` to class cls of ctx's die. */
void pn_q4c_ledger_add(struct pn_qwen4exp_cuda *g, fc_cuda_ctx *ctx, int cls, size_t mark);
/** One line per die: driver use split into context, each class and the rest. */
void pn_q4c_ledger_print(struct pn_qwen4exp_cuda *g);

/* Step ledger (qwen4exp_cuda_steplog.c, PN_QWEN4_STEP_LEDGER): host laps by phase, GPU spans,
 * call census per pass. Every hook is one branch while g->slog is NULL. */
enum { PN_Q4L_SETUP = 0, PN_Q4L_EMBED, PN_Q4L_ENGRAM, PN_Q4L_PLE, PN_Q4L_HC, PN_Q4L_GDN,
       PN_Q4L_QSA, PN_Q4L_XCHG, PN_Q4L_OUT, PN_Q4L_MOE_UP, PN_Q4L_MOE_DOWN, PN_Q4L_COMBINE,
       PN_Q4L_HANDOFF, PN_Q4L_HEAD, PN_Q4L_DRAIN, PN_Q4L_READ, PN_Q4L_N };
struct pn_q4c_steplog;
/** Open the ledger when PN_QWEN4_STEP_LEDGER names a file (0 when unset; -1 on failure). */
int pn_q4c_slog_open(struct pn_qwen4exp_cuda *g);
void pn_q4c_slog_close(struct pn_q4c_steplog *L);
void pn_q4c_slog_begin(struct pn_qwen4exp_cuda *g, const char *kind, int n, int pos);
/** Charge the host time and launches since the previous lap to phase. */
void pn_q4c_slog_lap(struct pn_qwen4exp_cuda *g, int phase);
/** GPU point on rank 0's die of stage s: 0 begin, 1 end, 2 head end. */
void pn_q4c_slog_gpu(struct pn_qwen4exp_cuda *g, int s, int which);
void pn_q4c_slog_end(struct pn_qwen4exp_cuda *g);

/* Decode graphs (qwen4exp_cuda_graph.c, PN_QWEN4_GRAPH=0 turns them off). A piece is one
 * position-invariant run of launches on a stage's ranks, issued through pn_q4c_gr_piece: skipped
 * under a replayed graph, recorded (and logged for a direct re-issue) while capturing. */
typedef struct {
    int il, s, cur, pending, pos, n;
} pn_q4c_piece_arg;
typedef int (*pn_q4c_piece_fn)(struct pn_qwen4exp_cuda *g, const pn_q4c_piece_arg *a);
struct pn_q4c_graphs;
int pn_q4c_gr_init(struct pn_qwen4exp_cuda *g);
void pn_q4c_gr_free(struct pn_qwen4exp_cuda *g);
/** Drop every graph (sequences allocated or freed: recorded addresses changed). */
void pn_q4c_gr_flush(struct pn_qwen4exp_cuda *g);
/** Before a decode group runs stages [s0, s1): its key (seqs NULL = the one-sequence step on
 * g->sq; n > 1 with seqs NULL is prefill: no graphs). The pipelined step begins its two groups on
 * their own stages. */
void pn_q4c_gr_pass_begin(struct pn_qwen4exp_cuda *g, const int *seqs, int n, int s0, int s1);
/** After a pass: no stage runs graphs until the next begin (an entry that does not begin, such as
 * prefill or an MTP verify, runs direct). */
void pn_q4c_gr_pass_end(struct pn_qwen4exp_cuda *g);
/** 1 when stage s of this pass runs graphs. */
int pn_q4c_gr_active(const struct pn_qwen4exp_cuda *g, int s);
int pn_q4c_gr_piece(struct pn_qwen4exp_cuda *g, int s, pn_q4c_piece_fn fn, const pn_q4c_piece_arg *a);
/** End stage s's open segment (before host values or the stage's end). One segment is open at a
 * time: a piece of another stage while one is open is refused (the pipelined step issues its
 * groups one after the other while graphs run). 0 or -1. */
int pn_q4c_gr_break(struct pn_qwen4exp_cuda *g, int s);
/** A failed pass: end any open capture, its log dropped; as pn_q4c_gr_pass_end. */
void pn_q4c_gr_abort(struct pn_qwen4exp_cuda *g);
void pn_q4c_gr_stats(const struct pn_qwen4exp_cuda *g, unsigned long long *captures,
                     unsigned long long *replays, unsigned long long *fails);

/** Every held megakernel table's counts into out (tables, bytes, ops, barriers, launches, runs). */
void pn_q4c_gr_mk_tables(const struct pn_qwen4exp_cuda *g, pn_qwen4exp_megak_stats *out);

/* Megakernel segments (qwen4exp_cuda_megak.c, PN_QWEN4_MEGAK=1): the graph code's segments
 * recorded and replayed as one persistent kernel per die. */
struct pn_q4c_megak;
struct fc_megak_tab;
/** eligible: as graphs (device positions, no taps or dumps, grouped experts, device links). */
int pn_q4c_mk_init(struct pn_qwen4exp_cuda *g, int eligible);
void pn_q4c_mk_free(struct pn_qwen4exp_cuda *g);
int pn_q4c_mk_on(const struct pn_qwen4exp_cuda *g);
/** Record stage s's ranks (nothing runs until the table replays). 0 or -1. */
int pn_q4c_mk_begin(struct pn_qwen4exp_cuda *g, int s);
/** The recorded table, or NULL (not recordable: re-issue the segment direct). */
struct fc_megak_tab *pn_q4c_mk_end(struct pn_qwen4exp_cuda *g);
int pn_q4c_mk_launch(struct pn_qwen4exp_cuda *g, struct fc_megak_tab *t);
/** 1 when megakernels run and each table's replay is to be captured into a graph. */
int pn_q4c_mk_graph_items(const struct pn_qwen4exp_cuda *g);
/** A table replayed through its captured graph (the stats count it as a replay). */
void pn_q4c_mk_count_replay(struct pn_qwen4exp_cuda *g);
/** Before a pass succeeds: -1 when a finished replay on any die aborted (logged; megakernels
 * off for the handle from then on), else 0. No sync. */
int pn_q4c_mk_check(struct pn_qwen4exp_cuda *g);
/** Ops issued on c between these are independent (no op reads what another writes): no barrier
 * between them in a recording. level 1: the default groups; 2: the wider ones (an arm). */
void pn_q4c_mk_group_begin(struct pn_qwen4exp_cuda *g, fc_cuda_ctx *c, int level);
void pn_q4c_mk_group_end(struct pn_qwen4exp_cuda *g, fc_cuda_ctx *c);

/* Stream-ordered cross-die copies and uploads (qwen4exp_cuda_devxfer.c, PN_QWEN4_DEV_HANDOFF=1). */
struct pn_q4c_dx;
int pn_q4c_dx_init(struct pn_qwen4exp_cuda *g);
void pn_q4c_dx_free(struct pn_qwen4exp_cuda *g);
int pn_q4c_dx_on(const struct pn_qwen4exp_cuda *g);
/** src (src_ctx) -> dst (dst_ctx) through the site's pinned slot, ordered by events. 0, -1, or 1
 * (no slot: take the blocking path). */
int pn_q4c_dx_copy(struct pn_qwen4exp_cuda *g, fc_cuda_ctx *src_ctx, fc_buffer *src,
                   fc_cuda_ctx *dst_ctx, fc_buffer *dst, size_t bytes);
/** Host bytes to dst on ctx's stream: stream-ordered when the device hand-off is on, else the
 * blocking copy. 0 or -1. */
int pn_q4c_upload(struct pn_qwen4exp_cuda *g, fc_cuda_ctx *ctx, fc_buffer *dst, const void *src,
                  size_t bytes);

/** Drain every die, then zero every die's exchange counters (a pass stopped part way: the ranks
 * of a pair may have stopped at different counts). Every sequence stays valid but the stopped
 * pass's rows. 0 or -1. */
int pn_q4c_xchg_zero(struct pn_qwen4exp_cuda *g);

/** The GDN input projections of n rows (qkv, z, beta, alpha) as one independent group. */
int pn_q4c_gdn_proj(struct pn_qwen4exp_cuda *g, fc_cuda_ctx *c, const pn_q4c_gdn *d,
                    pn_q4c_scratch *s, int n);

/** Free every device weight. NULL-safe pieces. */
void pn_q4c_weights_free(struct pn_qwen4exp_cuda *g);

/** out = W x on W's die (one token). 0 or -1 for an unsupported type. */
int pn_q4c_matvec(fc_cuda_ctx *ctx, const pn_q4c_weight *w, fc_buffer *x, fc_buffer *out);

/** out[t] = W x[t] for n token-major rows (n = 1: pn_q4c_matvec; each row's bits are the
 * single matvec's). 0 or -1 for an unsupported type. */
int pn_q4c_matvec_n(fc_cuda_ctx *ctx, const pn_q4c_weight *w, fc_buffer *x, fc_buffer *out, int n);

/* Batched rows (qwen4exp_cuda_slots.c), shared by the batched step, the verify and the MTP. */
/** The position of batched row t: g->row_pos[t], else its sequence's length. */
int pn_q4c_row_pos(const struct pn_qwen4exp_cuda *g, int t);
/** Allocate the batched step's slot buffers once. 0 or -1. */
int pn_q4c_slot_buffers(struct pn_qwen4exp_cuda *g);
/** The head mixer on the rows in X[cur] of the last stage and, with want_logits and without side,
 * each rank's lm_head rows into its slot_logits. 0 or -1. */
int pn_q4c_slots_head(struct pn_qwen4exp_cuda *g, int cur, int n, int want_logits);
/** The rows' head after the last stage and their logits read back (NULL: none); all = sync every
 * die first. 0 or -1. */
int pn_q4c_slots_finish(struct pn_qwen4exp_cuda *g, int cur, int n, float *logits, int all);
/** Layer il's attention then FFN half on n rows from position pos (qwen4exp_forward_cuda.c):
 * pending = a block output waits in (y, inject[1]) for the first mixer. 0 or -1. */
int pn_q4c_layer_run(struct pn_qwen4exp_cuda *g, int il, int *cur, int pending, int pos, int n);
/** Stages with dies: the trunk's, plus the MTP stage (g->mtp). */
int pn_q4c_stages(const struct pn_qwen4exp_cuda *g);
/** The GDN layers of stage s before layer il (the row snapshots' layer index). */
int pn_q4c_gdn_index(const struct pn_qwen4exp_cuda *g, int s, int il);

/* Verify rollback (qwen4exp_cuda_verify.c). */
/** After row t's GDN conv (which 0) or recurrence (1) of layer il on rank p: keep the state
 * for a commit that stops at that row (a no-op unless g->v_snap). */
void pn_q4c_verify_keep(struct pn_qwen4exp_cuda *g, pn_q4c_die *dv, int p, int il, int t,
                        int which);
/** -1 (stderr names what) while a verify waits for its commits, else 0. */
int pn_q4c_verify_refuse(const struct pn_qwen4exp_cuda *g, const char *what);

/* MTP block (qwen4exp_cuda_mtp.c). */
/** Device bytes the MTP block puts on engram die i besides its KV (weights, front, scratch),
 * so the engram row plan leaves room; 0 without MTP. */
uint64_t pn_q4c_mtp_bytes(const struct pn_qwen4exp_cuda *g, int i);
/** Set up the MTP stage's dies (contexts of the engram dies or the last stage). 0 or -1. */
int pn_q4c_mtp_dies(struct pn_qwen4exp_cuda *g);
/** Upload the MTP block and its front / head and allocate the front's rows. 0 or -1. */
int pn_q4c_mtp_upload(struct pn_qwen4exp_cuda *g);
void pn_q4c_mtp_free(struct pn_qwen4exp_cuda *g);
/** Committed tokens of a pass with their trunk residuals h [n][hc * n_embd] (host) into each row's
 * sequence's MTP history (a no-op without MTP; a batched pass has one row per sequence). 0 or -1. */
int pn_q4c_mtp_take(struct pn_qwen4exp_cuda *g, const int *seqs, const uint32_t *tokens, const float *h,
                    int n);
/** pn_q4c_mtp_take with every row on sequence seq. */
int pn_q4c_mtp_take_seq(struct pn_qwen4exp_cuda *g, int seq, const uint32_t *tokens, const float *h,
                        int n);
/** Host rows for a pass's residuals ([g->rows][hc * n_embd]), or NULL without MTP. */
float *pn_q4c_mtp_hbuf(struct pn_qwen4exp_cuda *g);
/** The MTP block's layer (rank shares, as a trunk layer), its input projection, enorm and head
 * mixer (whole on each rank) onto the MTP stage (qwen4exp_cuda_weights.c). 0 or -1. */
int pn_q4c_mtp_weights_upload(struct pn_qwen4exp_cuda *g);
void pn_q4c_mtp_weights_free(struct pn_qwen4exp_cuda *g);

#ifdef __cplusplus
}
#endif

#endif /* USE_CUDA */

#endif /* PN_QWEN4EXP_CUDA_INTERNAL_H */
