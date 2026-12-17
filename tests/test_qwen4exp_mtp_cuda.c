/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4 speculative decoding on the K80 forward (tiny model, MTP block on):
 *   verify  - four conversations (one with PLE end-of-sequence ids, two past the dense-attention
 *             edge, one crossing it) decode by verify + commit cycles on sequences 0..3, several
 *             sequences per pass, 1-4 rows each, some rows a wrong token, commits that keep 1 .. all
 *             of the true rows. Sequence 4 steps each conversation alone (the reference). Every
 *             verify row whose tokens so far are the conversation's must give the reference's
 *             logits BIT FOR BIT, and after every commit the sequence's state digest
 *             (pn_qwen4exp_cuda_seq_digest) must equal the reference's at that length;
 *   refusals - a second verify or a step while commits are pending, a commit out of range, Q4 /
 *             Q8W KV;
 *   draft   - MTP drafts (depth 1-3) along each conversation vs the CPU MTP block fed the CPU
 *             trunk's h: the greedy draft equal, or the CPU's own top-2 a near tie;
 *   lossless - greedy decode by draft + verify + commit (depth 1-3) gives plain greedy decode's
 *             tokens; with PN_Q4_MTP_TEST_RED=accept the loop keeps every draft unchecked and must
 *             differ (the gate's red, run by tests/host/qwen4exp_mtp_cuda_red.sh with the engine's
 *             PN_Q4_VERIFY_RED arms);
 *   window  - a handle with a prefill window (PN_Q4_MTP_HIST_W) drafts as the CPU block fed only
 *             each long prompt's last tokens;
 *   backlog - two sequences in pipelined steps past the head's backlog, then a draft each vs the CPU
 *             block;
 *   layouts - one die, and 2 TP2 stages + 2 engram dies (devices from QWEN4EXP_G3_DEVICES); KV fp32,
 *             f16, Q8_0.
 * Build (CUDA host): make USE_CUDA=1 tests/test_qwen4exp_mtp_cuda
 */
#include "lib/test.h"
#include "../src/formats/gguf.h"
#include "../src/models/qwen4exp.h"
#include "../src/models/qwen4exp_forward.h"
#include "../src/models/qwen4exp_forward_cuda.h"
#include "../src/models/qwen4exp_mtp.h"
#include "qwen4exp_tiny.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define DIR "build/test_qwen4exp/mtp_cuda"
#define V TINY_N_VOCAB
#define HCD (TINY_HC * TINY_N_EMBD)
#define N_CONV 4
#define N_AFTER 24
#define MAX_PROMPT 64
#define CAP (MAX_PROMPT + N_AFTER + 8)
#define REF N_CONV
#define N_GREEDY 40

static int g_dev[16], g_n_dev = 1;

static void read_devices(void) {
    const char *e = getenv("QWEN4EXP_G3_DEVICES");
    g_n_dev = 0;
    while (e && *e && g_n_dev < 16) {
        g_dev[g_n_dev++] = atoi(e);
        e = strchr(e, ',');
        e = e ? e + 1 : NULL;
    }
    if (g_n_dev == 0)
        g_dev[g_n_dev++] = 0;
}

static pn_qwen4exp_cuda_opts layout(int n_stage, int n_rank, int n_engram, int kv_type) {
    pn_qwen4exp_cuda_opts o;
    memset(&o, 0, sizeof(o));
    o.n_stage = n_stage;
    o.n_rank = n_rank;
    o.n_engram = n_engram;
    for (int i = 0; i < n_stage * n_rank; i++)
        o.stage_device[i] = g_dev[i % g_n_dev];
    for (int i = 0; i < n_engram; i++)
        o.engram_device[i] = g_dev[(n_stage * n_rank + i) % g_n_dev];
    o.cap = CAP;
    o.idx_f16 = 1;
    o.kv_type = kv_type;
    o.mtp = 1;
    return o;
}

static const int PROMPT_LEN[N_CONV] = { 5, 23, 41, 9 };

static uint32_t token_of(int c, int t) {
    if ((c == 1 && (t == 6 || t == 7)) || (c == 2 && t == 30) || (c == 3 && t == 20))
        return TINY_PLE_EOS;
    uint32_t seed = 977u * (uint32_t)(c + 1) + 7919u * (uint32_t)t;
    seed = seed * 1664525u + 1013904223u;
    return (seed >> 8) % V;
}

/* A small deterministic generator for the schedule. */
static uint32_t g_rng = 12345u;
static int rnd(int n) {
    g_rng = g_rng * 1103515245u + 12345u;
    return (int)((g_rng >> 16) % (uint32_t)n);
}

typedef struct {
    float logits[N_CONV][N_AFTER][V];         /* after decode token k */
    uint64_t digest[N_CONV][N_AFTER + 1];     /* after k decode tokens */
} conv_ref;

/* g_split > 0: prefill_conv hands the engine sub-ranges of this many tokens after telling it where
 * the prompt ends (the serve's PN_QWEN4_PREFILL_SUB calls); PN_Q4_MTP_TEST_RED=noend skips the
 * telling, so a window counts back from each call's end and the drafts must leave the CPU block's. */
static int g_split;
/* drafts_vs_cpu drafts at every g_gap-th position (plain steps between: their rows wait in the head's
 * backlog, and past PN_Q4C_MTP_QUEUE of them catch up in passes of their own before the draft). */
static int g_gap = 1;

static int prefill_conv(pn_qwen4exp_cuda *g, int seq, int c, float *h) {
    uint32_t ids[MAX_PROMPT];
    const int L = PROMPT_LEN[c];
    for (int t = 0; t < L; t++)
        ids[t] = token_of(c, t);
    if (pn_qwen4exp_cuda_select(g, seq) || pn_qwen4exp_cuda_reset(g))
        return -1;
    if (g_split <= 0)
        return pn_qwen4exp_cuda_prefill(g, ids, L, NULL, h) ? -1 : 0;
    const char *red = getenv("PN_Q4_MTP_TEST_RED");
    if (!(red && strcmp(red, "noend") == 0))
        pn_qwen4exp_cuda_mtp_prefill_end(g, seq, L);
    for (int at = 0; at < L; at += g_split) {
        const int n = L - at < g_split ? L - at : g_split;
        if (pn_qwen4exp_cuda_prefill(g, ids + at, n, NULL, h ? h + (size_t)at * HCD : NULL) != 0)
            return -1;
    }
    return 0;
}

static int reference(pn_qwen4exp_cuda *g, conv_ref *ref) {
    for (int c = 0; c < N_CONV; c++) {
        if (prefill_conv(g, REF, c, NULL) != 0)
            return -1;
        ref->digest[c][0] = pn_qwen4exp_cuda_seq_digest(g, REF);
        for (int k = 0; k < N_AFTER; k++) {
            if (pn_qwen4exp_cuda_step(g, token_of(c, PROMPT_LEN[c] + k), ref->logits[c][k], NULL) != 0)
                return -1;
            ref->digest[c][k + 1] = pn_qwen4exp_cuda_seq_digest(g, REF);
        }
    }
    return 0;
}

/* Verify + commit cycles until every conversation has N_AFTER tokens. Counts rows whose logits
 * differ, commits whose digest differs, and failed calls. */
static void cycles(pn_qwen4exp_cuda *g, const conv_ref *ref, int *bad_rows, int *bad_digest,
                   int *failed, int *rows_checked, int *partial) {
    static float logits[PN_QWEN4EXP_CUDA_VERIFY_ROWS * V];
    int done[N_CONV] = { 0 };
    for (int cyc = 0; cyc < 400; cyc++) {
        int seqs[PN_QWEN4EXP_CUDA_VERIFY_ROWS], first_wrong[N_CONV], rows_of[N_CONV] = { 0 }, n = 0;
        uint32_t tok[PN_QWEN4EXP_CUDA_VERIFY_ROWS];
        int order[N_CONV] = { 0, 1, 2, 3 }, any = 0;
        for (int i = N_CONV - 1; i > 0; i--) {   /* a shuffled subset */
            const int j = rnd(i + 1), t = order[i];
            order[i] = order[j];
            order[j] = t;
        }
        const int take = 1 + rnd(N_CONV);
        for (int k = 0; k < take; k++) {
            const int c = order[k];
            rows_of[c] = 0;
            if (done[c] >= N_AFTER)
                continue;
            int r = 1 + rnd(PN_QWEN4EXP_CUDA_VERIFY_SEQ_ROWS);
            if (r > N_AFTER - done[c])
                r = N_AFTER - done[c];
            first_wrong[c] = r > 1 && rnd(2) ? 1 + rnd(r - 1) : r;   /* row 0 (the seed) is true */
            for (int j = 0; j < r; j++) {
                const uint32_t t = token_of(c, PROMPT_LEN[c] + done[c] + j);
                seqs[n] = c;
                tok[n++] = j == first_wrong[c] ? (t + 1 + (uint32_t)rnd(V - 1)) % V : t;
            }
            rows_of[c] = r;
            any = 1;
        }
        if (!any) {
            int left = 0;
            for (int c = 0; c < N_CONV; c++)
                left += done[c] < N_AFTER;
            if (!left)
                return;
            continue;
        }
        if (pn_qwen4exp_cuda_verify(g, seqs, tok, n, logits, NULL, NULL) != 0) {
            (*failed)++;
            return;
        }
        int row_in[N_CONV] = { 0 };
        for (int t = 0; t < n; t++) {
            const int c = seqs[t], j = row_in[c]++;
            if (j < first_wrong[c]) {   /* tokens so far all the conversation's */
                (*rows_checked)++;
                if (memcmp(logits + (size_t)t * V, ref->logits[c][done[c] + j], V * sizeof(float)) != 0)
                    (*bad_rows)++;
            }
        }
        for (int c = 0; c < N_CONV; c++) {
            if (!rows_of[c])
                continue;
            const int keep = 1 + rnd(first_wrong[c]);   /* only true rows: 1 .. first_wrong */
            *partial += keep < rows_of[c];
            if (pn_qwen4exp_cuda_commit(g, c, keep) != 0) {
                (*failed)++;
                return;
            }
            done[c] += keep;
            if (pn_qwen4exp_cuda_seq_digest(g, c) != ref->digest[c][done[c]])
                (*bad_digest)++;
        }
    }
}

/* Greedy argmax (lowest id on a tie). */
static int argmax(const float *x, int n) {
    int b = 0;
    for (int i = 1; i < n; i++)
        if (x[i] > x[b])
            b = i;
    return b;
}

/* Greedy decode of conversation 2's prompt on sequence 0: plain steps (ids_plain), then draft +
 * verify + commit at depth d (ids_spec). The loop's red (PN_Q4_MTP_TEST_RED=accept) keeps every
 * draft unchecked. Returns 0, or -1 for a failed call. */
static int greedy_pair(pn_qwen4exp_cuda *g, int depth, uint32_t *ids_plain, uint32_t *ids_spec,
                       long *drafted, long *accepted) {
    static float lg[V], h[MAX_PROMPT * HCD], hv[PN_QWEN4EXP_CUDA_VERIFY_SEQ_ROWS * HCD];
    const int c = 2, L = PROMPT_LEN[c];
    uint32_t ids[MAX_PROMPT];
    const char *red = getenv("PN_Q4_MTP_TEST_RED");
    const int red_accept = red && strcmp(red, "accept") == 0;
    for (int t = 0; t < L; t++)
        ids[t] = token_of(c, t);
    if (pn_qwen4exp_cuda_select(g, 0) || pn_qwen4exp_cuda_reset(g) ||
        pn_qwen4exp_cuda_prefill(g, ids, L, lg, NULL))
        return -1;
    uint32_t tk = (uint32_t)argmax(lg, V);
    for (int k = 0; k < N_GREEDY; k++) {
        ids_plain[k] = tk;
        if (pn_qwen4exp_cuda_step(g, tk, lg, NULL) != 0)
            return -1;
        tk = (uint32_t)argmax(lg, V);
    }
    if (pn_qwen4exp_cuda_reset(g) || pn_qwen4exp_cuda_prefill(g, ids, L, lg, h))
        return -1;
    uint32_t seed = (uint32_t)argmax(lg, V);
    int got = 0;
    while (got < N_GREEDY) {
        uint32_t d[PN_QWEN4EXP_CUDA_VERIFY_SEQ_ROWS], rows[PN_QWEN4EXP_CUDA_VERIFY_SEQ_ROWS];
        int top[PN_QWEN4EXP_CUDA_VERIFY_SEQ_ROWS], seqs[PN_QWEN4EXP_CUDA_VERIFY_SEQ_ROWS] = { 0 };
        const int s0 = 0;
        if (pn_qwen4exp_cuda_mtp_draft(g, &s0, &seed, 1, depth, d) != 0)
            return -1;
        rows[0] = seed;
        for (int j = 0; j < depth; j++)
            rows[j + 1] = d[j];
        if (pn_qwen4exp_cuda_verify(g, seqs, rows, depth + 1, NULL, top, hv) != 0)
            return -1;
        int keep = 1;   /* the seed, then each draft the row before it predicted */
        while (keep <= depth && (red_accept || (uint32_t)top[keep - 1] == rows[keep]))
            keep++;
        *drafted += depth;
        *accepted += keep - 1;
        if (pn_qwen4exp_cuda_commit(g, 0, keep) != 0)
            return -1;
        for (int j = 0; j < keep && got < N_GREEDY; j++)
            ids_spec[got++] = rows[j];
        seed = (uint32_t)top[keep - 1];
    }
    return 0;
}

/* MTP drafts vs the CPU block, along conversation c's tokens: at every position after the prompt
 * the K80 drafts depth 3 from (seed = the conversation's next token); the CPU session + CPU MTP
 * do the same. Counts drafts equal, near ties (CPU top-2 gap < tie) and real misses. win > 0: the
 * handle's prefill window (PN_Q4_MTP_HIST_W); a prompt longer than win feeds the head only its last
 * win tokens, from slot 0 with a zero h, so the CPU block starts there too. */
static void drafts_vs_cpu(pn_qwen4exp_cuda *g, const pn_qwen4exp_model *m, int c, int win,
                          int *same, int *ties, int *miss) {
    enum { D = 3 };
    static float h[(MAX_PROMPT + N_AFTER) * HCD], lg[V], ho[HCD];
    const int L = PROMPT_LEN[c];
    uint32_t ids[MAX_PROMPT + N_AFTER];
    for (int t = 0; t < L + N_AFTER; t++)
        ids[t] = token_of(c, t);
    pn_qwen4exp_session *s = pn_qwen4exp_session_new(m, CAP);
    pn_qwen4exp_mtp *mt = s ? pn_qwen4exp_mtp_new(m, CAP, PN_QWEN4EXP_NUMERICS_FP32) : NULL;
    if (!mt || pn_qwen4exp_session_set_idx_f16(s, 1) != 0 || prefill_conv(g, 0, c, h) != 0) {
        (*miss)++;
        pn_qwen4exp_mtp_free(mt);
        pn_qwen4exp_session_free(s);
        return;
    }
    float zero[HCD] = { 0 };
    /* PN_Q4_MTP_TEST_RED=win: the CPU block takes every prompt row though the handle windows */
    const char *red = getenv("PN_Q4_MTP_TEST_RED");
    const int from = win > 0 && L > win && !(red && strcmp(red, "win") == 0) ? L - win : 0;
    for (int t = 0; t < L; t++) {   /* CPU trunk h and MTP catch-up: slot t = (t_t, h_{t-1}) */
        if (pn_qwen4exp_session_step(s, ids[t], NULL, h + (size_t)t * HCD) != 0 ||
            (t >= from &&
             pn_qwen4exp_mtp_step(mt, ids[t], t > from ? h + (size_t)(t - 1) * HCD : zero, NULL,
                                  NULL) != 0)) {
            (*miss)++;
            goto out;
        }
    }
    for (int k = 0; k < N_AFTER - 1; k++) {
        const int p = L + k, s0 = 0;
        uint32_t d[D];
        static float hp[HCD];
        if (k % g_gap != 0) {   /* a plain step on both, no draft */
            if (pn_qwen4exp_session_step(s, ids[p], NULL, h + (size_t)p * HCD) != 0 ||
                pn_qwen4exp_mtp_step(mt, ids[p], h + (size_t)(p - 1) * HCD, NULL, NULL) != 0 ||
                pn_qwen4exp_cuda_step(g, ids[p], NULL, hp) != 0) {
                (*miss)++;
                goto out;
            }
            continue;
        }
        if (pn_qwen4exp_cuda_mtp_draft(g, &s0, &ids[p], 1, D, d) != 0) {
            (*miss)++;
            goto out;
        }
        /* CPU drafts: step 0 = (t_p, h_{p-1}), then (draft, h_out) */
        const float *hin = h + (size_t)(p - 1) * HCD;
        uint32_t tok = ids[p];
        for (int j = 0; j < D; j++) {
            if (pn_qwen4exp_mtp_step(mt, tok, hin, lg, ho) != 0) {
                (*miss)++;
                goto out;
            }
            const int a = argmax(lg, V);
            float second = -INFINITY;
            for (int i = 0; i < V; i++)
                if (i != a && lg[i] > second)
                    second = lg[i];
            if ((uint32_t)a == d[j])
                (*same)++;
            else if (lg[a] - lg[d[j]] < 1e-3f * fmaxf(1.0f, fabsf(lg[a])) || lg[a] - second < 1e-4f)
                (*ties)++;
            else
                (*miss)++;
            tok = d[j];   /* both continue from the K80's draft, so one miss does not cascade */
            hin = ho;
        }
        /* drop the CPU draft slots, then commit position p on both (a plain step) */
        if (pn_qwen4exp_mtp_truncate(mt, p - from) != 0 ||
            pn_qwen4exp_session_step(s, ids[p], NULL, h + (size_t)p * HCD) != 0 ||
            pn_qwen4exp_mtp_step(mt, ids[p], h + (size_t)(p - 1) * HCD, NULL, NULL) != 0 ||
            pn_qwen4exp_cuda_step(g, ids[p], NULL, hp) != 0) {
            (*miss)++;
            goto out;
        }
    }
out:
    pn_qwen4exp_mtp_free(mt);
    pn_qwen4exp_session_free(s);
}

/* Every check on one layout (an ASSERT returns early; run_layout frees g either way). */
static void layout_checks(pn_qwen4exp_cuda *g, conv_ref *ref, const pn_qwen4exp_model *m,
                          int n_stage, int n_rank, int n_engram, int kv_type) {
    ASSERT_INT_EQ(pn_qwen4exp_cuda_has_mtp(g), 1);
    ASSERT_INT_EQ(pn_qwen4exp_cuda_seqs(g, N_CONV + 1), 0);
    ASSERT_INT_EQ(reference(g, ref), 0);
    int prefilled = 0;
    for (int c = 0; c < N_CONV; c++)
        prefilled += prefill_conv(g, c, c, NULL) == 0 && pn_qwen4exp_cuda_seq_digest(g, c) == ref->digest[c][0];
    ASSERT_INT_EQ(prefilled, N_CONV);
    int bad_rows = 0, bad_digest = 0, failed = 0, checked = 0, partial = 0;
    g_rng = 12345u;
    cycles(g, ref, &bad_rows, &bad_digest, &failed, &checked, &partial);
    printf("  layout %dx%d+%d, %s KV: verify %d rows checked, %d differ; %d commits kept a prefix, "
           "%d digests differ, %d calls failed\n", n_stage, n_rank, n_engram,
           pn_qwen4exp_kv_name(kv_type), checked, bad_rows, partial, bad_digest, failed);
    ASSERT_INT_EQ(failed, 0);
    ASSERT_INT_EQ(bad_rows, 0);
    ASSERT_INT_EQ(bad_digest, 0);
    ASSERT_TRUE(partial > 10 && checked > 100);

    /* refusals: a second verify and a step while a commit is pending; a commit out of range */
    {
        int s1[2] = { 1, 1 };
        uint32_t t1[2] = { 3, 4 };
        ASSERT_INT_EQ(pn_qwen4exp_cuda_verify(g, s1, t1, 2, NULL, NULL, NULL), 0);
        ASSERT_INT_EQ(pn_qwen4exp_cuda_verify(g, s1, t1, 1, NULL, NULL, NULL), -1);
        pn_qwen4exp_cuda_select(g, 1);
        ASSERT_INT_EQ(pn_qwen4exp_cuda_step(g, 3, NULL, NULL), -1);
        ASSERT_INT_EQ(pn_qwen4exp_cuda_commit(g, 1, 3), -1);
        ASSERT_INT_EQ(pn_qwen4exp_cuda_commit(g, 2, 1), -1);
        ASSERT_INT_EQ(pn_qwen4exp_cuda_commit(g, 1, 2), 0);
        int five[5] = { 2, 2, 2, 2, 2 };
        uint32_t t5[5] = { 1, 2, 3, 4, 5 };
        ASSERT_INT_EQ(pn_qwen4exp_cuda_verify(g, five, t5, 5, NULL, NULL, NULL), -1);
    }

    /* drafts vs the CPU block */
    int same = 0, ties = 0, miss = 0;   /* fp32 KV: the CPU block's numerics */
    for (int c = 0; kv_type == PN_QWEN4EXP_KV_FP32 && c < N_CONV; c++)
        drafts_vs_cpu(g, m, c, 0, &same, &ties, &miss);
    printf("  drafts vs CPU MTP: %d equal, %d near ties, %d differ\n", same, ties, miss);
    ASSERT_INT_EQ(miss, 0);
    ASSERT_TRUE(kv_type != PN_QWEN4EXP_KV_FP32 || same > 0);
    /* a draft every 12th position: 11 plain steps' rows catch up before it */
    same = ties = miss = 0;
    g_gap = 12;
    for (int c = 0; kv_type == PN_QWEN4EXP_KV_FP32 && c < N_CONV; c++)
        drafts_vs_cpu(g, m, c, 0, &same, &ties, &miss);
    g_gap = 1;
    printf("  drafts vs CPU MTP, a draft every 12 positions: %d equal, %d near ties, %d differ\n", same,
           ties, miss);
    ASSERT_INT_EQ(miss, 0);
    ASSERT_TRUE(kv_type != PN_QWEN4EXP_KV_FP32 || same > 0);

    /* lossless greedy decode at every depth */
    for (int d = 1; d < PN_QWEN4EXP_CUDA_VERIFY_SEQ_ROWS; d++) {
        uint32_t a[N_GREEDY], b[N_GREEDY];
        long drafted = 0, accepted = 0;
        ASSERT_INT_EQ(greedy_pair(g, d, a, b, &drafted, &accepted), 0);
        int diff = 0;
        for (int k = 0; k < N_GREEDY; k++)
            diff += a[k] != b[k];
        printf("  greedy depth %d: %d of %d ids differ from plain decode (%ld of %ld drafts kept)\n",
               d, diff, N_GREEDY, accepted, drafted);
        ASSERT_INT_EQ(diff, 0);
    }

    /* top-k rows on (the serve's default, the head on the engram dies): a verify still hands full
     * rows, since a top-k refill would read the sequence's last row for each (red topk: FAIL) */
    if (n_engram > 0) {
        const size_t nv = (size_t)m->hp.n_vocab;
        float *rows = malloc(2 * nv * sizeof(float));
        int s2[2] = { 3, 3 }, holes = -1;
        uint32_t t2[2] = { 5, 6 };
        if (rows && pn_qwen4exp_cuda_set_topk(g, 4) == 0 &&
            pn_qwen4exp_cuda_verify(g, s2, t2, 2, rows, NULL, NULL) == 0) {
            holes = 0;
            for (size_t i = 0; i < 2 * nv; i++) {   /* the bits: -ffast-math folds isfinite() to 1 */
                uint32_t u;
                memcpy(&u, &rows[i], sizeof(u));
                holes += (u & 0x7f800000u) == 0x7f800000u;
            }
            (void)pn_qwen4exp_cuda_commit(g, 3, 1);
        }
        (void)pn_qwen4exp_cuda_set_topk(g, 0);
        free(rows);
        printf("  verify with top-k rows on: %d of %zu logits not finite\n", holes, 2 * nv);
        ASSERT_INT_EQ(holes, 0);
    }
}

static void run_layout(const pn_qwen4exp_model *m, int n_stage, int n_rank, int n_engram,
                       int kv_type) {
    const pn_qwen4exp_cuda_opts o = layout(n_stage, n_rank, n_engram, kv_type);
    pn_qwen4exp_cuda *g = pn_qwen4exp_cuda_new(m, &o);
    conv_ref *ref = calloc(1, sizeof(*ref));
    const int ok = g && ref;
    if (ok)
        layout_checks(g, ref, m, n_stage, n_rank, n_engram, kv_type);
    free(ref);
    pn_qwen4exp_cuda_free(g);
    ASSERT_TRUE(ok);
}

/* The prefill window: a handle whose head takes only a prompt's last WIN tokens drafts as the CPU
 * block fed those (WIN 16: prompts 23 and 41 take the window; 16 rows run as one prefill-kernel
 * history pass, 5 and 9 take every row, 9 of them as a prefill-kernel pass too). split > 0: each
 * prompt comes in calls of split tokens with its end told first (prefill_conv), the window still
 * counted back from the prompt's end. */
#define WIN 16
static void run_window(const pn_qwen4exp_model *m, int n_stage, int n_rank, int n_engram, int split) {
    const pn_qwen4exp_cuda_opts o = layout(n_stage, n_rank, n_engram, PN_QWEN4EXP_KV_FP32);
    char w[16];
    snprintf(w, sizeof(w), "%d", WIN);
    setenv("PN_Q4_MTP_HIST_W", w, 1);
    pn_qwen4exp_cuda *g = pn_qwen4exp_cuda_new(m, &o);
    unsetenv("PN_Q4_MTP_HIST_W");
    ASSERT_NOT_NULL(g);
    if (!g)
        return;
    int same = 0, ties = 0, miss = 0;
    long skipped = 0;
    g_split = split;
    if (pn_qwen4exp_cuda_seqs(g, 1) == 0)
        for (int c = 0; c < N_CONV; c++)
            drafts_vs_cpu(g, m, c, WIN, &same, &ties, &miss);
    else
        miss++;
    g_split = 0;
    pn_qwen4exp_cuda_mtp_hist_stats(g, NULL, NULL, &skipped, NULL);
    printf("  layout %dx%d+%d, window %d, calls of %d: drafts vs CPU MTP %d equal, %d near ties, "
           "%d differ; prompt rows skipped %ld\n", n_stage, n_rank, n_engram, WIN, split, same, ties,
           miss, skipped);
    ASSERT_INT_EQ(miss, 0);
    ASSERT_TRUE(same > 0);
    ASSERT_INT_EQ(skipped, (PROMPT_LEN[1] - WIN) + (PROMPT_LEN[2] - WIN));
    pn_qwen4exp_cuda_free(g);
}

/* The head's backlog under the pipelined step (the serve's two-seat decode): sequences 0 and 1 take
 * turns through the pipe for N_PIPE tokens each with no draft, so each one's held rows pass
 * PN_Q4C_MTP_BACKLOG and catch up inside the pipelined call that finishes its group (row_seq still
 * set); then each drafts once (depth 1) vs the CPU block fed the same tokens. Each group is drained
 * (a call of 0 rows) before the next goes in: this layout puts six dies' contexts on two devices,
 * and a K80 cannot preempt one context's waiting exchange for another's, so two groups' exchanges
 * in flight at once can deadlock here (they cannot on a die per context, as served). */
#define N_PIPE 140
#define CAP_PIPE (MAX_PROMPT + N_PIPE + 8)
static void run_pipe_backlog(const pn_qwen4exp_model *m) {
    pn_qwen4exp_cuda_opts o = layout(2, 2, 2, PN_QWEN4EXP_KV_FP32);
    o.cap = CAP_PIPE;
    pn_qwen4exp_cuda *g = pn_qwen4exp_cuda_new(m, &o);
    ASSERT_NOT_NULL(g);
    if (!g)
        return;
    const int conv[2] = { 0, 3 };
    float *h = malloc((size_t)CAP_PIPE * HCD * sizeof(float)), lg[V];
    uint32_t ids[2][CAP_PIPE];
    int failed = pn_qwen4exp_cuda_seqs(g, 2) != 0 || !h, same = 0, ties = 0, miss = 0;
    for (int s = 0; s < 2; s++) {
        for (int t = 0; t < PROMPT_LEN[conv[s]] + N_PIPE + 1; t++)
            ids[s][t] = token_of(conv[s], t);
        failed |= prefill_conv(g, s, conv[s], NULL) != 0;
    }
    /* round k puts sequence k % 2 in flight, then finishes it */
    int done[2], n_done = 0;
    for (int k = 0; !failed && k < 2 * N_PIPE; k++) {
        const int s = k % 2, at = PROMPT_LEN[conv[s]] + k / 2;
        failed |= pn_qwen4exp_cuda_step_pipe(g, &s, &ids[s][at], 1, done, &n_done, NULL) != 0 ||
                  pn_qwen4exp_cuda_step_pipe(g, NULL, NULL, 0, done, &n_done, NULL) != 0 ||
                  n_done != 1 || done[0] != s;
    }
    failed |= pn_qwen4exp_cuda_pipe_busy(g);
    for (int s = 0; !failed && s < 2; s++) {
        const int L = PROMPT_LEN[conv[s]], p = L + N_PIPE;
        pn_qwen4exp_session *ss = pn_qwen4exp_session_new(m, CAP_PIPE);
        pn_qwen4exp_mtp *mt = ss ? pn_qwen4exp_mtp_new(m, CAP_PIPE, PN_QWEN4EXP_NUMERICS_FP32) : NULL;
        failed |= !mt || pn_qwen4exp_session_set_idx_f16(ss, 1) != 0;
        float zero[HCD] = { 0 };
        for (int t = 0; !failed && t < p; t++)
            failed |= pn_qwen4exp_session_step(ss, ids[s][t], NULL, h + (size_t)t * HCD) != 0 ||
                      pn_qwen4exp_mtp_step(mt, ids[s][t], t ? h + (size_t)(t - 1) * HCD : zero, NULL,
                                           NULL) != 0;
        uint32_t d = 0;
        if (!failed && pn_qwen4exp_cuda_mtp_draft(g, &s, &ids[s][p], 1, 1, &d) == 0 &&
            pn_qwen4exp_mtp_step(mt, ids[s][p], h + (size_t)(p - 1) * HCD, lg, NULL) == 0) {
            const int a = argmax(lg, V);
            if ((uint32_t)a == d)
                same++;
            else if (lg[a] - lg[d] < 1e-3f * fmaxf(1.0f, fabsf(lg[a])))
                ties++;
            else
                miss++;
        } else {
            failed = 1;
        }
        pn_qwen4exp_mtp_free(mt);
        pn_qwen4exp_session_free(ss);
    }
    long rows = 0, passes = 0;
    pn_qwen4exp_cuda_mtp_hist_stats(g, &rows, &passes, NULL, NULL);
    printf("  layout 2x2+2, pipelined steps %d x 2 with no draft: drafts vs CPU MTP %d equal, %d near "
           "ties, %d differ; history rows %ld in %ld passes, %d calls failed\n", N_PIPE, same, ties,
           miss, rows, passes, failed);
    ASSERT_INT_EQ(failed, 0);
    ASSERT_INT_EQ(miss, 0);
    ASSERT_INT_EQ(same + ties, 2);
    ASSERT_TRUE(passes > 2);   /* the prompts' rows, then each backlog's catch-up */
    free(h);
    pn_qwen4exp_cuda_free(g);
}

static void test_refuse_shadowed(const pn_qwen4exp_model *m) {
    const pn_qwen4exp_cuda_opts o = layout(1, 1, 0, PN_QWEN4EXP_KV_Q8W);
    pn_qwen4exp_cuda *g = pn_qwen4exp_cuda_new(m, &o);
    ASSERT_NOT_NULL(g);
    if (!g)
        return;
    int s[1] = { 0 };
    uint32_t t[1] = { 7 };
    ASSERT_INT_EQ(pn_qwen4exp_cuda_prefill(g, t, 1, NULL, NULL), 0);
    ASSERT_INT_EQ(pn_qwen4exp_cuda_verify(g, s, t, 1, NULL, NULL, NULL), -1);
    pn_qwen4exp_cuda_free(g);
}

static void test_layouts(void) {
    tiny_opts to = { .mtp_file = 1 };
    tiny_paths p;
    ASSERT_INT_EQ(qwen4exp_tiny_write(DIR, "merged", &to, &p), 0);
    pn_gguf_file *gg = pn_gguf_open(p.trunk), *gm = pn_gguf_open(p.mtp);
    pn_qwen4exp_model *m = gg ? pn_qwen4exp_load(gg, NULL) : NULL;
    ASSERT_NOT_NULL(m);
    ASSERT_NOT_NULL(gm);
    if (m && gm && pn_qwen4exp_bind_mtp_file(m, gm) == 0) {
        gm = NULL;   /* the model owns it */
        for (int kv = PN_QWEN4EXP_KV_FP32; kv <= PN_QWEN4EXP_KV_Q8; kv++) {
            run_layout(m, 1, 1, 0, kv);
            run_layout(m, 2, 2, 2, kv);
        }
        run_window(m, 1, 1, 0, 0);
        run_window(m, 2, 2, 2, 0);
        run_window(m, 1, 1, 0, 7);   /* 23: calls 7 7 7 2, the window from 7; 41: from 25 */
        run_window(m, 2, 2, 2, 7);
        run_pipe_backlog(m);
        test_refuse_shadowed(m);
    } else {
        ASSERT_TRUE(0);
    }
    if (gm)
        pn_gguf_close(gm);
    pn_qwen4exp_free(m);
    pn_gguf_close(gg);
}

int main(void) {
    printf("test_qwen4exp_mtp_cuda\n");
    read_devices();
    RUN_TEST(layouts);
    TEST_REPORT();
    printf("test_qwen4exp_mtp_cuda: %s (%d failing checks)\n", __ft_failed ? "FAIL" : "PASS",
           __ft_failed);
    return __ft_failed > 0 ? 1 : 0;
}
