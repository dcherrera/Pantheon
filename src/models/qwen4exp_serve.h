/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_serve.h
 * @brief  Qwen4 in the serve: the engine's model handle, its sequences, the forward adapter and
 *         the batched decode of several states.
 *
 * A loaded Qwen4 holds 1 .. PN_QWEN4EXP_MAX_SEQ sequences beside one copy of the weights (the
 * K80 forward's device state, or one CPU-reference session each). It opens with one; the batch
 * scheduler grows it to its slot count at load (pn_qwen4exp_engine_seqs, refused when the
 * sequences' state does not fit the dies). A pn_state holds at most one sequence: pn_state_new
 * takes a free one, else the state starts with none and takes one when it first runs at position
 * 0 (a free one, else the least recently used one the scheduler has not pinned; that one's owner
 * drops to position 0). The scheduler binds and pins each slot's state to its row
 * (pn_qwen4exp_state_bind). Each sequence has a generation, bumped at every reset and change of
 * owner (pn_qwen4exp_state_seq_gen), so a saved image can tell it still matches.
 * A sequence prefills from where it stands (pn_qwen4exp_prefill: batched passes on the K80,
 * layer-major on the CPU reference), and pn_qwen4exp_decode_slots steps several states'
 * sequences together (one pass on the K80); pn_qwen4exp_decode_pipe keeps two groups in flight
 * across the K80's stages. Snapshots (qwen4exp_snapshot.h) rewind a sequence to
 * a checkpoint (the prefix cache's turn / system tiers, the scheduler's turn checkpoints) and
 * export / restore a session (FULL image, session_snapshot.h).
 *
 * Layouts (spec §6.2, D1): with CUDA and six dies, 2 trunk stages of a rank pair (TP2, one
 * board each) + 2 engram-only dies; die i of the list is stage i / 2 rank i % 2, the last two
 * are the engram dies. No dies (or no CUDA build) = the fp32 CPU reference.
 *
 * @status Phase 6.4: engine load + forward adapter, tiny model on the CPU path tested; several
 *         sequences + batched decode (tiny model on the CPU path; the K80 batched step by its
 *         bank gate).
 * @issues None
 * @todo   The 7-8 die 1M layouts.
 */
#ifndef PN_QWEN4EXP_SERVE_H
#define PN_QWEN4EXP_SERVE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "../core/engine.h"
#include "../formats/gguf.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Most sequences one loaded model holds (the batch scheduler's slots). */
#define PN_QWEN4EXP_MAX_SEQ 16

/** The loaded model's handle (pn_model.weights). */
typedef struct pn_qwen4exp_engine pn_qwen4exp_engine;

/**
 * Bind the model, fill `cfg` from it and start its forward.
 *
 * @param gguf         the trunk GGUF; the engine owns it from here (closed by close, and on failure)
 * @param engram_path  the engram shard, or NULL to look for the `-00002-of-00002.gguf` beside a
 *                     `-00001-of-00002.gguf` trunk (path), else the table must be in the trunk
 * @param path         the trunk's path (only to find the sibling shard)
 * @param mtp_path     the MTP block's GGUF or .ingot, or NULL: on the K80 the forward then drafts with
 *                     it (pn_qwen4exp_spec_*); the CPU reference ignores it
 * @param cap          tokens the sequence can hold (> 0)
 * @param kv_type      pn_qwen4exp_kv_type of the K / V caches (fp32, f16, Q8_0)
 * @param dies         explicit dies (pn_load_on), or NULL
 * @param n_dies       how many; 6 with a CUDA build = the K80 layout above
 * @param use_cuda     false = the CPU reference whatever the build
 * @param cfg          receives vocabulary, depth, widths, window
 * @return             the engine, or NULL (stderr names the cause: unsupported die count, no
 *                     device, a kernel missing, a file that does not bind)
 *
 * Thread-safe: no. Reentrant: no. Signal-safe: no
 */
pn_qwen4exp_engine *pn_qwen4exp_engine_open(pn_gguf_file *gguf, const char *path,
                                            const char *engram_path, const char *mtp_path,
                                            int cap, int kv_type,
                                            const int *dies, int n_dies, bool use_cuda,
                                            pn_config *cfg);

/**
 * The qwen4exp KV type of a load's pn_kv_format: FP32 -> fp32, F16 -> f16, Q8 -> Q8_0, Q4 -> Q4 +
 * fp16 shadow, Q8W -> Q8_0 + fp16 shadow; DEFAULT -> the QWEN4EXP_KV environment value ("fp32" /
 * "f16" / "q8" / "q4" / "q8w") when
 * set, else f16.
 *
 * @return  The type, or -1 for a bad QWEN4EXP_KV (stderr)
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: no
 */
int pn_qwen4exp_kv_type_of(int kv_format);

/**
 * Device bytes of the KV + indexer state on each die of the K80 layout (die i of n_dies as
 * pn_qwen4exp_engine_open places it) for a cap-token sequence of kv_type, read from the trunk
 * GGUF's header: the serve's per-die admission. Engram-only dies hold none.
 *
 * @return  Bytes; 0 for an engram die, a layout this arch does not run or a non-qwen4exp file
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: no
 */
uint64_t pn_qwen4exp_die_state_bytes(pn_gguf_file *gguf, int kv_type, int cap, int die,
                                     int n_dies);

/**
 * Whether a K80 load has the kernels the catalog's memory and speed numbers assume. Q8_0 HC
 * mixers need foundry's Q8_0 HC kernels (without them each mixer is widened to F32 at upload:
 * 474 MiB more per trunk die, so 4 x 256k Q8W no longer fits); Q8_0 experts need the moe_q80h
 * module. Both come from a regenerated fc_cuda_ptx.h (Makefile: PN_PTX_REGEN). The serve
 * refuses such a load (pn_qwen4exp_engine_open) rather than run it widened.
 *
 * @return  0, or -1 with the reason in `why`
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: yes
 */
int pn_qwen4exp_k80_kernels_check(bool hc_q80_weights, bool hc_q80_kernels, bool moe_q80_weights,
                                  bool moe_q80h_kernels, char *why, size_t cap);

/** Free the forward, the model and the GGUF. NULL-safe. */
void pn_qwen4exp_engine_close(pn_qwen4exp_engine *e);

/** True when the forward runs on the K80 dies. */
bool pn_qwen4exp_engine_on_cuda(const pn_qwen4exp_engine *e);

/** The sequence length the engine was opened with. */
int pn_qwen4exp_engine_cap(const pn_qwen4exp_engine *e);

/**
 * Hold n sequences (1 .. PN_QWEN4EXP_MAX_SEQ), each with room for the engine's cap: new ones
 * start empty; dropping sequences that a state holds is refused.
 *
 * @return  0, or -1 (stderr names how many fit and each one's bytes on the fullest die; the
 *          engine then holds as many as fit, pn_qwen4exp_engine_n_seq)
 *
 * Thread-safe: no. Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_engine_seqs(pn_qwen4exp_engine *e, int n);

/** Sequences the engine holds. */
int pn_qwen4exp_engine_n_seq(const pn_qwen4exp_engine *e);

/**
 * The batch scheduler's load step: every sequence is let go (a state that held one holds nothing
 * from here on: its steps refuse), then the engine holds n free sequences, so the n slot states
 * made next take sequences 0 .. n-1 in order.
 *
 * @return  0, or -1 as pn_qwen4exp_engine_seqs
 *
 * Thread-safe: no. Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_engine_reserve_slots(pn_qwen4exp_engine *e, int n);

/**
 * Make `state` a state of this engine at position 0 (state->kv_cache) and give it the first free
 * sequence, reset to empty; with none free it holds none until it first runs (see above). Pair
 * with pn_qwen4exp_state_release.
 *
 * @return  0, or -1 (stderr)
 *
 * Thread-safe: no. Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_state_attach(pn_qwen4exp_engine *e, pn_state *state);

/** Take the sequence back from `state` (NULL-safe). */
void pn_qwen4exp_state_release(pn_state *state);

/** The generation of the sequence `state` holds (bumped at every reset and change of owner;
 * 0 = it holds none). A saved image of the sequence matches only while this is unchanged. */
unsigned pn_qwen4exp_state_seq_gen(const pn_state *state);

/**
 * Bind and pin `state` (made by pn_state_new on this model) to sequence `row`, empty, position 0:
 * the sequence it held before is freed, and a state that held `row` holds nothing from here on
 * (position 0). A pinned sequence is never taken over by a state that holds none. Only pins when
 * it already holds `row`. The batch scheduler's slot i -> row i.
 *
 * @return  0, or -1 for a state of another model or a row out of range
 *
 * Thread-safe: no. Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_state_bind(pn_state *state, int row);

/** Start `state`'s sequence over (position 0, empty state). */
void pn_qwen4exp_state_reset(pn_state *state);

/** True when model is a loaded Qwen4 (its states hold engine sequences). */
bool pn_qwen4exp_owns_state(const pn_model *model);

/**
 * One decode token for each of n states (each holding its own sequence, at its position): token
 * tokens[u] into states[u]. On the K80 one batched pass (shared weight reads); on the CPU
 * reference one step after another. Each row's logits are the bits pn_qwen4exp_forward of that
 * state alone gives. logits_out[u] -> [n_vocab], valid until that sequence's next step. Each
 * state's pos advances by one.
 *
 * @return  0, or -1 (stderr) when a state holds no sequence, a position drifted, a sequence is
 *          full or the step failed (the K80 then breaks every row's sequence until a reset)
 *
 * Thread-safe: no. Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_decode_slots(pn_model *model, const uint32_t *tokens, pn_state **states, int n,
                             float **logits_out);

/** Logits pairs a K80 decode row carries by default (PN_QWEN4_TOPK overrides; 0 = full rows). */
#define PN_QWEN4EXP_TOPK_DEFAULT 128

/** True when the model's K80 decode rows are top-k rows (PN_QWEN4EXP_TOPK_DEFAULT, or
 * PN_QWEN4_TOPK=<k> at open): -inf outside each row's k largest logits. The sampler then needs
 * pn_qwen4exp_dense_row as its dense_row. */
bool pn_qwen4exp_topk_rows(const pn_model *model);

/**
 * pn_sampling_params.dense_row for a state of a top-k model (state_ctx = the pn_state): its full
 * logits row from its last decode or prefill, read from the dies (valid until its sequence's next
 * engine call).
 *
 * @return  0, or -1 (not a top-k model's state, no top-k row, or n_vocab not the model's)
 *
 * Thread-safe: no. Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_dense_row(void *state_ctx, float *out, int n_vocab);

/**
 * Ready a top-k model's row for the sampler before a draw: with logprobs requested, row becomes
 * the full row now (logprobs are the vocabulary's, not the k's) and sp's dense_row is cleared;
 * else sp's dense_row is pn_qwen4exp_dense_row on state (the sampler refills only what it cannot
 * decide). Not a top-k model: nothing changes.
 *
 * Thread-safe: no. Reentrant: no. Signal-safe: no
 */
void pn_qwen4exp_arm_sampler(const pn_model *model, pn_state *state, pn_sampling_params *sp,
                             float *row);
/** True when the model drafts with an MTP head (the K80 forward opened with an MTP file). */
bool pn_qwen4exp_mtp_ready(const pn_model *model);

/**
 * Speculation for one state (exact: spec_mtp.h). draft: k (1 .. 3) greedy MTP drafts after seed (the
 * token drawn at the state's position, not yet stepped) -> k, or -1. verify: [seed, drafts..] (n <= 4)
 * through one pass at the state's position, each row's logits the bits a plain step of that token
 * gives (*rows = n rows of n_vocab, valid until the next call); nothing advances. commit: keep the
 * first n_accept (1 .. n) rows: the state and its sequence advance by n_accept (and every other call
 * on the model is refused until it). 0 or -1 (stderr).
 *
 * Thread-safe: no. Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_mtp_draft(pn_model *model, pn_state *state, uint32_t seed, int k, uint32_t *drafts);
/** As pn_qwen4exp_mtp_draft, each draft `pick`ed (NULL = the argmax) from the head's top
 *  PN_MTP_PICK_PAIRS pairs and continued while `more` says so; confs[i] = draft i's argmax softmax
 *  over the head's top 8 (the qwen35 contract, qwen35moe.h). Returns the drafts made, or -1. */
int pn_qwen4exp_mtp_draft_pick(pn_model *model, pn_state *state, uint32_t seed, int k,
                               uint32_t *drafts, float *confs,
                               int (*more)(void *ctx, int drafted, float conf), void *more_ctx,
                               uint32_t (*pick)(void *ctx, int i, const int *ids, const float *vals,
                                                int n),
                               void *pick_ctx);
/** The prompt state is about to prefill ends at position end (the serve's sub-range calls): the
 *  head's prefill window (PN_Q4_MTP_HIST_W) counts back from end. No-op without a head. */
void pn_qwen4exp_mtp_prefill_end(pn_model *model, pn_state *state, int end);
/** The MTP head's history totals since load (rows, passes, prompt rows a window skipped, ms);
 *  zeros without a head. */
void pn_qwen4exp_mtp_hist_stats(const pn_model *model, long *rows, long *passes, long *skipped,
                                double *ms);
int pn_qwen4exp_spec_verify(pn_model *model, pn_state *state, const uint32_t *toks, int n,
                            float **rows);
int pn_qwen4exp_spec_commit(pn_model *model, pn_state *state, int n_accept);

/** True when the model's decode pipelines (pn_qwen4exp_decode_pipe keeps a group in flight): the
 * K80 forward with more than one stage. */
bool pn_qwen4exp_pipe_capable(const pn_model *model);

/** True while a pipelined group is in flight (every other engine call refuses until a drain). */
bool pn_qwen4exp_pipe_busy(const pn_model *model);

/**
 * Pipelined decode (pn_qwen4exp_cuda_step_pipe): finish the group in flight and start this call's
 * n states (token tokens[u] into states[u], as pn_qwen4exp_decode_slots), returning the finished
 * group. n = 0 only drains. Each finished row's logits are the bits pn_qwen4exp_decode_slots
 * gives it; a state's pos advances when its group finishes. A model that does not pipeline (CPU
 * reference, one stage) runs the call's group whole and returns it. While a group is in flight
 * every other engine call (prefill, forward, decode_slots, reset, snapshot, restore, checkpoint)
 * refuses: the caller drains first (the batch scheduler holds the GPU turn until it has).
 *
 * @param done        out [<= PN_QWEN4EXP_MAX_SEQ]: the finished group's states
 * @param n_done      out: their count (0: nothing finished)
 * @param logits_out  out [n_done] -> [n_vocab] each, valid until that sequence's next step
 * @return            0, or -1 (stderr) as pn_qwen4exp_decode_slots, a state in flight listed
 *                    again, or a failed step (every row of both groups is then broken until a reset)
 *
 * Thread-safe: no. Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_decode_pipe(pn_model *model, const uint32_t *tokens, pn_state **states, int n,
                            pn_state **done, int *n_done, float **logits_out);

/**
 * pn_forward_fn: one token at state->pos, logits as a new F32 tensor [n_vocab], state->pos + 1.
 * NULL when the state does not hold the sequence, its position drifted, the sequence is full or
 * a step failed.
 *
 * Thread-safe: no. Reentrant: no. Signal-safe: no
 */
tm_tensor *pn_qwen4exp_forward(pn_model *model, uint32_t token, pn_state *state);

/**
 * Prefill: n tokens from state->pos (pn_qwen4exp_cuda_prefill / pn_qwen4exp_session_prefill),
 * the last token's logits as a new F32 tensor [n_vocab], state->pos + n. NULL under the same
 * conditions as pn_qwen4exp_forward (a failed K80 prefill breaks the sequence until a reset).
 *
 * Thread-safe: no. Reentrant: no. Signal-safe: no
 */
tm_tensor *pn_qwen4exp_prefill(pn_model *model, const uint32_t *tokens, int n, pn_state *state);

/**
 * Snapshot the sequence `state` holds, at `pos` (its position and the sequence's): full = 0 a
 * checkpoint (recurrent state only, tagged with the sequence's generation), 1 a FULL image.
 *
 * @return  A pn_qwen4exp_snap, or NULL (the state holds no sequence, wrong position, OOM)
 *
 * Thread-safe: no. Reentrant: no. Signal-safe: no
 */
void *pn_qwen4exp_state_snapshot(const pn_state *state, int pos, int full);

/**
 * Can `snap` be restored into `state` now? A FULL image always; a checkpoint only while the state
 * holds the sequence it was taken from with no reset since, at or past its position.
 *
 * Thread-safe: no. Reentrant: yes. Signal-safe: no
 */
int pn_qwen4exp_state_snapshot_valid(const pn_state *state, const void *snap);

/**
 * Restore: a checkpoint rewinds the state's sequence to its position (state->pos set); a FULL
 * image empties the state's sequence (or takes one, as a first run would) and fills it.
 *
 * @return  0, or -1 (stderr; not valid, another layout, a failed copy: the state is then at 0)
 *
 * Thread-safe: no. Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_state_restore(pn_state *state, const void *snap);

/**
 * The batch scheduler's checkpoints (bs_slots_checkpoint_save / _restore, ENGINE_SEQ): save a
 * checkpoint of `state`'s sequence at its position as checkpoint `ck` (0 .. 2 * MAX_SEQ - 1,
 * replacing the previous one), or restore checkpoint `ck` taken at `pos` into `state`.
 *
 * @return  0, or -1 (bad index, none saved there, another position, not valid any more)
 *
 * Thread-safe: no. Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_checkpoint_save(pn_state *state, int ck);
int pn_qwen4exp_checkpoint_restore(pn_state *state, int ck, int pos);

#ifdef __cplusplus
}
#endif

#endif /* PN_QWEN4EXP_SERVE_H */
