/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_forward_cuda.h
 * @brief  Qwen4 K80 forward: pipeline stages over trunk dies, engram shards; one-token steps,
 *         batched (chunked) prefill, and several sequences with a batched decode step.
 *
 * The handle holds 1 .. 16 sequences on one device copy of the weights (pn_qwen4exp_cuda_seqs);
 * step, prefill, reset and pos run on the selected one (pn_qwen4exp_cuda_select, sequence 0 by
 * default); pn_qwen4exp_cuda_step_slots runs one token of each of several sequences together.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_QWEN4EXP_FORWARD_CUDA_H
#define PN_QWEN4EXP_FORWARD_CUDA_H

#include <stddef.h>
#include <stdint.h>

#include "qwen4exp.h"
#include "qwen4exp_snapshot.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Opaque: the model's device copy plus its sequences' state. */
typedef struct pn_qwen4exp_cuda pn_qwen4exp_cuda;

#define PN_QWEN4EXP_CUDA_MAX_STAGES 8
#define PN_QWEN4EXP_CUDA_MAX_SHARDS 8
#define PN_QWEN4EXP_CUDA_CHUNK      256   /* prefill rows per pass when opts.chunk is 0 */

/** Options of pn_qwen4exp_cuda_new. A device index may repeat (one context per entry). */
typedef struct {
    int n_stage;            /* pipeline stages; stage s runs an even share of the layers in order */
    int n_rank;             /* dies per stage: 1, or 2 (a rank pair, tensor parallel; one board) */
    int stage_device[2 * PN_QWEN4EXP_CUDA_MAX_STAGES];   /* stage s rank p: [s * n_rank + p] */
    int n_engram;           /* engram-only dies; 0 = the table on the PLE layer's die */
    int engram_device[PN_QWEN4EXP_CUDA_MAX_SHARDS];
    int cap;                /* tokens the sequence can hold */
    int idx_f16;            /* 1: f16 indexer keys (llama.cpp's cache type); 0: f32 (the fp32 reference) */
    int kv_type;            /* pn_qwen4exp_kv_type of the K / V caches: 0 fp32 (the reference), 1 f16,
                               2 Q8_0, 3 Q4 + fp16 sink / window shadow (QWEN35_KV_Q4_SINK / _WIN;
                               prefill passes capped at 256 - win rows); pn_qwen4exp_session_set_kv_type
                               is the CPU match */
    int taps;               /* 1: keep each layer's residual of the last step (pn_qwen4exp_cuda_layer_out) */
    int chunk;              /* prefill rows per pass (scratch is sized for it); 0 = PN_QWEN4EXP_CUDA_CHUNK,
                               1 = prefill runs as one-token steps */
    int trunk_head;         /* 1: token_embd on stage 0 rank 0 and lm_head on the last stage (the old
                               placement); 0: both on the engram dies when n_engram > 0 (same bits) */
    int hc_widen;           /* 1: Q8_0 HC mixers widened to F32 at load (the old upload); 0: kept Q8_0
                               when the foundry PTX has the Q8_0 HC kernels (same bits, 1/4 the bytes) */
    int moe_q80_wide;       /* 1: Q8_0 experts in the 288-B super-block (f32 scales, the old upload);
                               0: the 272-B one (fp16 scales: the file's bytes, same bits) when the PTX
                               has the moe_q80h module */
    int keep_cublas;        /* 1: each die's context gets a cuBLAS handle (the old init); 0: none (the
                               forward uses only foundry's kernels; the handle's memory stays free) */
    int serial_prefill;     /* 1: every prefill pass drains before the next (the old schedule; also
                               PN_QWEN4_PREFILL_OVERLAP=0); 0: a pass's later stages run under the
                               next pass's earlier ones (same bits) */
    int mtp;                /* 1: the model's MTP block as a draft head (pn_qwen4exp_bind_mtp_file):
                               on the engram dies when they are n_rank of them (sharing their
                               embedding and lm_head), else on the last stage's dies */
} pn_qwen4exp_cuda_opts;

/**
 * Upload m to the dies of o and start an empty sequence. The model's mmapped tensors are only
 * read during the call.
 *
 * @return  The handle (free with pn_qwen4exp_cuda_free), or NULL (stderr names the cause:
 *          no device, a kernel missing from the PTX, an unsupported weight type, or a cap whose
 *          KV state does not fit a trunk die: each die's line then gives the largest that does)
 *
 * Thread-safe: no (the device). Reentrant: no. Signal-safe: no
 */
pn_qwen4exp_cuda *pn_qwen4exp_cuda_new(const pn_qwen4exp_model *m, const pn_qwen4exp_cuda_opts *o);

/**
 * The largest cap a device copy with these options could hold on the same dies: per trunk die,
 * its free memory now plus what this copy's cap-sized pieces (QSA state, prefill score rows)
 * take, against those pieces at a larger cap; the smallest over the trunk dies. The weights
 * and the other scratch do not depend on the cap, so a reload at the returned cap fits (the
 * same check refuses it otherwise).
 *
 * @return  Tokens, or -1 (no handle, a die that cannot be queried)
 *
 * Thread-safe: no. Reentrant: yes. Signal-safe: no
 */
int pn_qwen4exp_cuda_max_cap(const pn_qwen4exp_cuda *g);

/** Free the device copy and the state. NULL-safe. */
void pn_qwen4exp_cuda_free(pn_qwen4exp_cuda *g);

/**
 * Run one token at the next position: the same math as pn_qwen4exp_session_step
 * on the K80 kernels.
 *
 * @param logits  out [n_vocab] or NULL
 * @param h       out [hc * n_embd] or NULL: the residual before the head mixer
 * @return        0, or -1 (stderr) when the sequence is full, the token is out of range or a
 *                launch was refused
 *
 * Thread-safe: no. Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_cuda_step(pn_qwen4exp_cuda *g, uint32_t token, float *logits, float *h);

/**
 * Run n tokens at the next positions (prefill): passes of up to opts.chunk tokens, each pass
 * layer-major (every layer takes the pass's rows together: GDN as position scans, QSA with the
 * chunked prefill kernels, MoE grouped over the rows, HC / PLE batched). The state afterwards is
 * the state n pn_qwen4exp_cuda_step calls leave. A pass of one token is a step, bit for bit; a
 * longer pass matches the steps to float rounding (its attention sums in another order).
 *
 * @param logits  out [n_vocab] of the last token, or NULL
 * @param h       out [n][hc * n_embd] or NULL: each token's residual before the head mixer
 * @return        0, or -1 (stderr) when the tokens do not fit, one is out of range or a
 *                launch was refused (the sequence is then broken until a reset)
 *
 * Thread-safe: no. Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_cuda_prefill(pn_qwen4exp_cuda *g, const uint32_t *tokens, int n, float *logits,
                             float *h);

/**
 * Start a new empty sequence on the same device copy: zero the recurrent state, the indexer's
 * pooled keys, the PLE ring and the exchange counters, restart the position at 0 and clear a
 * failed-step mark.
 *
 * @return  0, or -1 (stderr) when a buffer could not be cleared; the sequence is then broken
 *
 * Thread-safe: no. Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_cuda_reset(pn_qwen4exp_cuda *g);

/** Tokens the sequence holds (the position the next step runs at). */
int pn_qwen4exp_cuda_pos(const pn_qwen4exp_cuda *g);

/** The layout key its snapshots carry (qwen4exp_snapshot.h). */
uint64_t pn_qwen4exp_cuda_layout(const pn_qwen4exp_cuda *g);

/**
 * Snapshot the selected sequence (pn_qwen4exp_cuda_select) at its position (qwen4exp_snapshot.h,
 * qwen4exp_cuda_snapshot.c): a RECURRENT checkpoint or a FULL image, copied to host memory.
 *
 * @return  The snapshot, or NULL (a broken sequence, host memory)
 *
 * Thread-safe: no. Reentrant: no. Signal-safe: no
 */
pn_qwen4exp_snap *pn_qwen4exp_cuda_snapshot(pn_qwen4exp_cuda *g, pn_qwen4exp_snap_kind kind);

/**
 * A RECURRENT checkpoint of the selected sequence into *into, reused when it is not NULL (it must
 * have come from this call on this g): its page-locked storage is kept, so a checkpoint retaken
 * every turn pins host memory once and copies at DMA speed. Free it with pn_qwen4exp_snap_free
 * before pn_qwen4exp_cuda_free.
 *
 * @return  0, or -1 (*into freed and NULL: a broken sequence, host memory)
 *
 * Thread-safe: no. Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_cuda_checkpoint(pn_qwen4exp_cuda *g, pn_qwen4exp_snap **into);

/**
 * Put a snapshot back into the selected sequence: a checkpoint at p over one holding at least p
 * tokens (rows [0, p) stay), or a FULL image into a reset sequence (p <= cap). Passes from there
 * give the bits the
 * original sequence gave from p with the same pass boundaries.
 *
 * @return  0, or -1 (stderr: another layout, a checkpoint past the sequence; a failed copy
 *          breaks the sequence until a reset)
 *
 * Thread-safe: no. Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_cuda_restore(pn_qwen4exp_cuda *g, const pn_qwen4exp_snap *snap);

/**
 * The residual X [hc][n_embd] after trunk layer il of the last step, or of the last token
 * of the last prefill (opts.taps = 1).
 *
 * @return  The host copy, or NULL without taps or for a bad il
 *
 * Thread-safe: no. Reentrant: yes. Signal-safe: yes
 */
const float *pn_qwen4exp_cuda_layer_out(const pn_qwen4exp_cuda *g, int il);

/**
 * Hold n sequences (1 .. 16): new ones start empty, sequences past n are freed (their state is
 * lost); the selection falls back to sequence 0 when the selected one goes.
 *
 * @return  0, or -1 (stderr) when n is out of range or a new sequence's state does not fit the
 *          dies: allocated, it must leave every trunk die 64 MiB free (the sequences allocated
 *          before it are kept: pn_qwen4exp_cuda_n_seq says how many)
 *
 * Thread-safe: no. Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_cuda_seqs(pn_qwen4exp_cuda *g, int n);

/**
 * Decode graphs on or off (on by default where they apply; PN_QWEN4_GRAPH=0 starts them off). The
 * graphs replay the same launches, so the logits are the same bits either way; a switch drops
 * every graph. captures / replays / fails: segments recorded, replayed, and refused (run direct).
 *
 * @return  1 when graphs now run, 0 when they do not apply to this handle (layout, taps, dumps)
 *
 * Thread-safe: no. Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_cuda_set_graphs(pn_qwen4exp_cuda *g, int on);
void pn_qwen4exp_cuda_graph_stats(const pn_qwen4exp_cuda *g, unsigned long long *captures,
                                  unsigned long long *replays, unsigned long long *fails);
/** The largest one capture's device bytes on one die (free memory before minus after). */
size_t pn_qwen4exp_cuda_graph_cost(const pn_qwen4exp_cuda *g);

/**
 * Decode megakernel segments on or off (off by default; PN_QWEN4_MEGAK=1 starts them on). A
 * segment recorded once runs as one persistent kernel per die, the same kernel bodies in the same
 * order, so the logits are the same bits as direct and graphs. With graphs also on, a segment
 * that does not record runs as a graph. A switch drops every graph and table.
 *
 * @return  1 when megakernels now run, 0 when they do not apply (as graphs; or the dies cannot
 *          load the megakernel)
 *
 * Thread-safe: no. Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_cuda_set_megak(pn_qwen4exp_cuda *g, int on);
typedef struct {
    unsigned long long records, replays, fails, aborts;   /* fails: segments not recordable */
    int tables;                    /* recorded segments held */
    size_t bytes;                  /* their device bytes, every die */
    int ops, barriers, launches, runs;   /* over the held tables: ops, barriers, kernels replayed
                                          * as launches, megakernel launches per replay of all */
} pn_qwen4exp_megak_stats;
void pn_qwen4exp_cuda_megak_stats(const pn_qwen4exp_cuda *g, pn_qwen4exp_megak_stats *out);
/**
 * Cross-die copies (stage hand-offs, PLE shard rows, engram-die embedding / head rows) and the
 * small per-pass uploads ordered on the dies' streams through pinned host slots, so the host never
 * waits for a die mid-pass (off by default; PN_QWEN4_DEV_HANDOFF=1 starts it on). Same bytes in the
 * same stream order: the same logits bits.
 *
 * @return  1 when on, 0 when off
 *
 * Thread-safe: no. Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_cuda_set_dev_handoff(pn_qwen4exp_cuda *g, int on);

/** Megakernel launch knobs (measured arms; a change drops every table). red_timeout: tests
 * only, every barrier waits for one block more than the grid, so the first replay aborts. */
typedef struct {
    int grid;        /* physical blocks per die; 0 = every resident block */
    int barrier;     /* 0 counter, 1 per-block flags */
    int groups;      /* 0 a barrier after every op; 1 the default independent groups; 2 wider */
    int graph_items; /* with graphs on: each table's replay captured once into a graph (its runs,
                      * launches and copies as a few graph nodes), the graph replayed after */
    int red_timeout;
} pn_qwen4exp_megak_knobs;
void pn_qwen4exp_cuda_megak_set_knobs(pn_qwen4exp_cuda *g, const pn_qwen4exp_megak_knobs *k);
void pn_qwen4exp_cuda_megak_get_knobs(const pn_qwen4exp_cuda *g, pn_qwen4exp_megak_knobs *k);

/** Sequences the handle holds. */
int pn_qwen4exp_cuda_n_seq(const pn_qwen4exp_cuda *g);

/** Make sequence i the one step / prefill / reset / pos / layer_out run on. 0, or -1 for a bad i. */
int pn_qwen4exp_cuda_select(pn_qwen4exp_cuda *g, int i);

/** Device bytes of one sequence's state on the trunk die that holds the most of it (at the cap). */
size_t pn_qwen4exp_cuda_seq_bytes(const pn_qwen4exp_cuda *g);

/**
 * One decode token of each of n distinct sequences in one pass: row t is token tokens[t] of
 * sequence seqs[t] at that sequence's position. Weight reads are shared by the rows; each row's
 * logits are the bits pn_qwen4exp_cuda_step of that sequence alone gives. Each sequence
 * advances by one.
 *
 * @param logits  out [n][n_vocab] or NULL
 * @return        0, or -1 (stderr) for a bad, repeated, full or failed sequence, a token out of
 *                range or a refused launch (then every row's sequence is broken until a reset)
 *
 * Thread-safe: no. Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_cuda_step_slots(pn_qwen4exp_cuda *g, const int *seqs, const uint32_t *tokens, int n,
                                float *logits);

/**
 * Pipelined batched step: two groups of sequences in flight at once, so the stages' dies work on
 * different groups at the same time. A call finishes the group in flight (its last stage and the
 * head) while it starts this call's group (n rows as pn_qwen4exp_cuda_step_slots; every stage but
 * the last), and returns the finished group's logits. n = 0 only finishes (drains). Each row's
 * logits are the bits pn_qwen4exp_cuda_step_slots gives it; a sequence advances when its group
 * finishes. While a group is in flight every other step, prefill, reset, checkpoint, restore or
 * sequence change is refused (drain first); a call's sequences must not be in flight. A handle of
 * one stage runs the call's group whole and returns it.
 *
 * @param done    out: the finished group's sequences [<= 16], in the row order of logits
 * @param n_done  out: their count (0: nothing was in flight)
 * @param logits  out [n_done][n_vocab] or NULL
 * @return        0, or -1 (stderr) as pn_qwen4exp_cuda_step_slots (then both groups' sequences are
 *                broken until a reset)
 *
 * Thread-safe: no. Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_cuda_step_pipe(pn_qwen4exp_cuda *g, const int *seqs, const uint32_t *tokens, int n,
                               int *done, int *n_done, float *logits);

/**
 * Logits read-back as top-k rows: with k > 0 every logits row a step, batched step, pipelined
 * step or prefill returns holds its k largest logits (the bits; ties by lower id) at their ids
 * and -inf elsewhere, and only those pairs cross the host link (a full row is ~1 MB: ~2.5 ms
 * at the bank's ~0.4 GB/s). A sampler picks the same token from such a row as from the full one
 * iff it keeps at most k candidates by value and changes no logit before that cut (greedy;
 * top_k <= k with no penalty, bias or mask). k = 0 (the default): full rows. A row with fewer
 * than k finite logits is read in full.
 *
 * @return  0, or -1 (stderr: k outside 0..FC_TOPK_MAX, or the head not on the engram dies)
 *
 * Thread-safe: no. Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_cuda_set_topk(pn_qwen4exp_cuda *g, int k);

/**
 * The full logits row of sequence seq from the last call that returned top-k rows (its row is
 * still on the engram dies until the next step, prefill or pipelined call): the sampler's dense
 * refill (pn_sampling_params.dense_row) for a row its top-k cannot decide.
 *
 * @param out  out [n_vocab]
 * @return     0, or -1 (seq had no top-k row in that call)
 *
 * Thread-safe: no. Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_cuda_dense_row(pn_qwen4exp_cuda *g, int seq, float *out);

/** 1 while a pipelined group is in flight (pn_qwen4exp_cuda_step_pipe), else 0. */
int pn_qwen4exp_cuda_pipe_busy(const pn_qwen4exp_cuda *g);

#define PN_QWEN4EXP_CUDA_VERIFY_ROWS     16   /* rows of one verify pass */
#define PN_QWEN4EXP_CUDA_VERIFY_SEQ_ROWS 4    /* rows of one sequence in it: the seed + 3 drafts */

/**
 * Speculative verify (qwen4exp_cuda_verify.c): rows of one or more sequences in one pass; a
 * sequence's rows are its next tokens in order (its j-th row at its position + j). Row r's logits
 * are the bits pn_qwen4exp_cuda_step gives that token after the sequence's rows before it (the
 * batched step's kernels, the sequence's state carried from row to row). No sequence advances:
 * each sequence of the pass then takes one pn_qwen4exp_cuda_commit, and every other call is
 * refused until all have. f32 / f16 / Q8_0 KV only (the Q4 / Q8W window ring has no rollback).
 * @param logits  out [n][n_vocab] or NULL
 * @param top1    out [n]: each row's greedy token (the host argmax: lowest id on a tie), or NULL
 * @param h       out [n][hc * n_embd]: each row's residual before the head mixer, or NULL
 * @return        0, or -1 (stderr) for bad rows, a pending verify, a pipelined group, a full
 *                sequence or a refused launch (then the rows' sequences are broken)
 * Thread-safe: no. Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_cuda_verify(pn_qwen4exp_cuda *g, const int *seqs, const uint32_t *tokens, int n,
                            float *logits, int *top1, float *h);

/**
 * Keep the first n_accept (1 .. its rows) verify rows of sequence seq: its state becomes the state
 * n_accept steps over those tokens leave, bit for bit, and it advances by n_accept.
 * @return  0, or -1 (stderr) when seq has no verify waiting or n_accept is out of range
 * Thread-safe: no. Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_cuda_commit(pn_qwen4exp_cuda *g, int seq, int n_accept);

/**
 * Test probe: a digest (FNV-1a 64) of what later passes read of sequence seq's state: its
 * length, every GDN layer's conv + recurrent state, the K / V rows [0, n), the pooled keys of the
 * complete blocks, the open block's raw keys, the PLE ring slots of the last 9 positions and the
 * engram history. Two sequences with equal digests step on with equal bits.
 * @return  The digest, or 0 (a bad sequence, host memory)
 * Thread-safe: no. Reentrant: no. Signal-safe: no
 */
uint64_t pn_qwen4exp_cuda_seq_digest(pn_qwen4exp_cuda *g, int seq);

/** 1 when the handle has the MTP head (opts.mtp), else 0. */
int pn_qwen4exp_cuda_has_mtp(const pn_qwen4exp_cuda *g);

/**
 * depth (1 .. PN_QWEN4EXP_CUDA_VERIFY_SEQ_ROWS - 1) greedy MTP drafts for each of n sequences after
 * its seed (the token drawn at its position, not yet stepped). The head keeps its own history: every
 * prefill, step, batched or pipelined step and commit hands it each committed token with its trunk
 * residual (head slot q = (token q, h of q - 1), h of -1 = 0); a few rows wait to run in the next
 * draft's first pass. drafts[i * depth + j] = sequence i's draft j. A draft only
 * steers the verify: a wrong one costs a row, never a token.
 * @return  0, or -1 (stderr: no MTP, the head behind or ahead of its sequence, a refused launch)
 * Thread-safe: no. Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_cuda_mtp_draft(pn_qwen4exp_cuda *g, const int *seqs, const uint32_t *seeds, int n,
                               int depth, uint32_t *drafts);

/**
 * Layer il's K (which 0) or V (1) cache on rank `rank` as stored: [n_head_kv of the rank][cap]
 * rows of pn_qwen4exp_kv_row_bytes(kv_type, head_dim) (Q4: the body). A test probe.
 *
 * @return  Bytes copied into dst, or 0 for a GDN layer, bad arguments or max too small
 *
 * Thread-safe: no. Reentrant: no. Signal-safe: no
 */
size_t pn_qwen4exp_cuda_kv_bytes(const pn_qwen4exp_cuda *g, int rank, int il, int which, void *dst,
                                 size_t max);

#ifdef __cplusplus
}
#endif

#endif /* PN_QWEN4EXP_FORWARD_CUDA_H */
