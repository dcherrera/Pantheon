/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4 batched decode on the K80, real model, six dies (2 TP2 stages + 2 engram dies, die list
 * order). Modes on one device copy:
 *
 *   gate  N_GATE conversations of mixed prompt lengths (the prompt file's ids from different
 *         offsets, repeated to each length) in sequences 0..N-1; the last sequence replays each
 *         alone (reset, the same chunked prefill, n_gen one-token steps, greedy): the reference.
 *         Then n_gen batched steps per conversation teacher-forced on the reference's ids, in
 *         changing subsets of 2..N rows. Per row: logits bit-identical to the reference ("bits"),
 *         else argmax flips (a flip where the reference's top-2 gap is under TIE_GAP is a tie) and
 *         |log-prob delta| of the reference's id. Lines "REFHASH conv=c .. hash=.." (FNV of the
 *         reference's logits rows: equal across two builds iff their one-token steps agree to the
 *         bit), "GATE conv=c L=.. bits=a/b flips=f ties=t lp_max=..", "GATE_RULE PASS|FAIL"
 *         (every row bit-identical).
 *   tput  max(slots) sequences prefilled to L_TP tokens each; for each N in slots: n_gen batched
 *         steps of sequences 0..N-1 (greedy per row), timed; N = 1 also through the one-token
 *         step. Lines "TPUT N=.. ms/step=.. agg_tok/s=.. slot_tok/s=..", "SOLO ms/token=..".
 *   graph decode graphs off vs on (qwen4exp_cuda_graph.c): one sequence per lens entry, prefilled and
 *         checkpointed; per arm (off, on = capture, on = replay) the sequences restored and a fixed
 *         teacher-forced schedule run (the one-token step, batched steps of every / two / one row):
 *         every logits row of the on arms must hash as the off arm's, the replay arm must replay
 *         and capture / refuse nothing. "GRAPH phase=.. off_ms=.. on_ms=.. speedup=..",
 *         "GRAPH_RULE PASS|FAIL".
 *   fit   each die's used MiB at one sequence, then grow the sequences until one does not fit
 *         (pn_qwen4exp_cuda_seqs keeps 64 MiB free per die after each):
 *         "FIT cap=.. seqs=.. seq_mib=..".
 *   pgraph decode graphs on the pipelined and batched steps: for each N in slots, N sequences
 *         prefilled (L_TP - 5c ids) and checkpointed; arms from the checkpoints: pipe graphs off,
 *         pipe graphs on (capture), pipe graphs on (replay), batched graphs off, batched graphs on.
 *         Every row must hash as the first arm's; the replay arm must replay and capture nothing;
 *         no capture may fail. "PGRAPH N=.. arm=.. agg_tok/s=..", "PGRAPH_RULE PASS|FAIL".
 *   pipe  the pipelined step (pn_qwen4exp_cuda_step_pipe) vs the batched step: for each N in
 *         slots, 2N sequences prefilled in pairs (sequence c and N + c get conversation c, L_TP - 5c
 *         ids); n_gen batched steps of 0..N-1 and the same teacher-forced ids through the
 *         pipelined step on N..2N-1 in two groups, timed. Every row's logits must hash as its
 *         twin's, the batched step must be refused while a group is in flight and nothing may be
 *         in flight after the drain. "PIPE N=.. slots_ms=.. pipe_ms=.. speedup=..", "PIPE_RULE".
 * env QWEN4EXP_KV: the KV format (fp32 default, f16, q8, q4, q8w). env QWEN4EXP_TOPK=k: logits
 * rows read back as top-k rows (pn_qwen4exp_cuda_set_topk). gate also prints "TOPKHASH conv=c
 * hash=.." (FNV of each reference row's TOPK_HASH largest (id, value), ties by lower id): equal
 * for a full-row run and a top-k run (k >= TOPK_HASH) iff the top-k rows carry the full rows'
 * candidates bit for bit.
 *   megak decode megakernel segments (qwen4exp_cuda_megak.c) against direct and graphs, graph's
 *         sequences and schedule: arms direct, graph (capture, replay), megakernel (record, replay),
 *         the cheaper-boundary arms (groups off / wider, per-block flags, grids 26 / 39), both on,
 *         and each table's replay inside a captured graph. Every row of every arm must hash as direct's; each replay arm must replay and record /
 *         refuse nothing. Then the timeout red: the first replay aborts, that pass fails, the
 *         handle turns megakernels off and the next arm is exact. "MEGAK phase=.. arm=.. tok/s=..",
 *         "MEGAK arm=.. diff=..", "MEGAK <arm> tables=.. ops=.. launches=.. runs=..",
 *         "MEGAK_RULE PASS|FAIL". env QWEN4EXP_MK_BASIC=1: direct and megakernel record / replay
 *         only, no red (the mutation reds).
 *   pmegak pgraph's schedule with megakernel arms (pipe direct / graph / megakernel; batched
 *         direct / graph / megakernel): "PMEGAK N=.. arm=.. agg_tok/s=..", "PMEGAK_RULE".
 *   dx    the device hand-off (pn_qwen4exp_cuda_set_dev_handoff: cross-die copies and uploads
 *         ordered on the dies' streams) off vs on with direct / graph / megakernel segments, graph
 *         mode's schedule, then the pipelined step at N = 2, 4: every row hashes as direct's;
 *         "DX phase=.. arm=.. tok/s=..", "DX pipe N=.. arm=..", "DX_RULE PASS|FAIL".
 * Every mode prints the per-sequence bytes on the fullest trunk die and each die's used MiB.
 * Argus Assay lines: gate_bits_rows / gate_rows / gate_flips / gate_ties / gate_lp_max (results);
 * agg_tps / slot_tps / step_ms at step=N; solo_tps; fit_seqs, seq_mib, die<i>_mib (results);
 * pipe: slots_tps / pipe_tps at step=N, pipe_diff (result).
 * Usage: qwen4exp_slots_k80 <model.gguf> <engram.gguf> <prompt_ids>
 *        <mode gate|tput|fit|pipe|graph|pgraph|megak|pmegak|dx> <cap>
 *        <lens a,b,..> <n_gen> <slots a,b,..> <chunk> <dies a,b,c,d,e,f>
 *   gate, graph, megak: lens = the conversations' prompt lengths; tput, pipe, pgraph, pmegak:
 *   lens[0] = L_TP;
 *   fit: lens unused.
 */
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../src/formats/gguf.h"
#include "../src/formats/gguf_ingot.h"
#include "../src/models/qwen4exp.h"
#include "../src/models/qwen4exp_forward_cuda.h"
#ifdef USE_CUDA
#include "cuda/fc_cuda.h"
#endif

#define MAX_CONV 8
#define MAX_FILE (1 << 20)
#define TIE_GAP 1e-3f
#define TOPK_HASH 40

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static int read_ints(const char *path, uint32_t *out, int cap) {
    FILE *f = fopen(path, "r");
    if (!f)
        return -1;
    int n = 0, c, in = 0;
    uint32_t v = 0;
    while ((c = fgetc(f)) != EOF) {
        if (c >= '0' && c <= '9') {
            v = v * 10u + (uint32_t)(c - '0');
            in = 1;
        } else {
            if (in && n < cap)
                out[n++] = v;
            v = 0;
            in = 0;
        }
    }
    if (in && n < cap)
        out[n++] = v;
    fclose(f);
    return n;
}

static int parse_list(const char *s, int *out, int cap) {
    int n = 0;
    while (s && *s && n < cap) {
        out[n++] = (int)strtol(s, (char **)&s, 10);
        if (*s == ',')
            s++;
    }
    return n;
}

/* argmax, top-2 gap and the log-prob of id */
static int top(const float *x, int V, float *gap, int id, double *lp_id) {
    int b = 0;
    for (int i = 1; i < V; i++)
        b = x[i] > x[b] ? i : b;
    float second = -FLT_MAX;
    double sum = 0;
    for (int i = 0; i < V; i++) {
        if (i != b && x[i] > second)
            second = x[i];
        sum += exp((double)(x[i] - x[b]));
    }
    *gap = x[b] - second;
    *lp_id = (double)(x[id] - x[b]) - log(sum);
    return b;
}

typedef struct {
    const pn_qwen4exp_model *m;
    pn_qwen4exp_cuda *g;
    const uint32_t *file;
    int nf, V, chunk, n_gen;
} run_ctx;

/* Conversation c's first L ids: the prompt file from offset 977 * c, wrapping. */
static void conv_ids(const run_ctx *r, int c, int L, uint32_t *ids) {
    for (int i = 0; i < L; i++)
        ids[i] = r->file[((size_t)c * 977u + (size_t)i) % (size_t)r->nf];
}

/* Sequence seq <- conversation c's L ids in chunked prefill calls; its last logits into lg. */
static int prefill_seq(run_ctx *r, int seq, int c, int L, uint32_t *ids, float *lg) {
    conv_ids(r, c, L, ids);
    if (pn_qwen4exp_cuda_select(r->g, seq) || pn_qwen4exp_cuda_reset(r->g))
        return -1;
    for (int at = 0; at < L; at += r->chunk) {
        const int n = L - at < r->chunk ? L - at : r->chunk;
        if (pn_qwen4exp_cuda_prefill(r->g, ids + at, n, at + n == L ? lg : NULL, NULL) != 0)
            return -1;
    }
    return 0;
}

typedef struct {
    int bits, rows, flips, ties;
    double lp_max;
} gate_cmp;

static void gate_row(gate_cmp *c, const float *want, const float *got, int V, int id) {
    float ga, gb;
    double la, lb;
    c->rows++;
    if (memcmp(want, got, (size_t)V * sizeof(float)) == 0) {
        c->bits++;
        return;
    }
    const int a = top(want, V, &ga, id, &la), b = top(got, V, &gb, id, &lb);
    c->ties += a != b && ga < TIE_GAP;
    c->flips += a != b && ga >= TIE_GAP;
    c->lp_max = fmax(c->lp_max, fabs(la - lb));
}

static uint64_t row_hash(const float *row, int V);
static uint64_t topk_hash(const float *row, int V, uint64_t h);

/* The reference: each conversation alone on sequence ref, greedy; ids [c][n_gen], logits
 * [c][n_gen][V] (the logits after each fed id). */
static int gate_reference(run_ctx *r, const int *lens, int n_conv, int ref, uint32_t *ids,
                          uint32_t *gen, float *want) {
    const size_t V = (size_t)r->V;
    float *lg = malloc(V * sizeof(float));
    int ok = lg != NULL;
    for (int c = 0; ok && c < n_conv; c++) {
        ok = prefill_seq(r, ref, c, lens[c], ids, lg) == 0;
        for (int t = 0; ok && t < r->n_gen; t++) {
            float gap;
            double lp;
            const float *prev = t == 0 ? lg : want + ((size_t)c * r->n_gen + t - 1) * V;
            gen[c * r->n_gen + t] = (uint32_t)top(prev, r->V, &gap, 0, &lp);
            ok = pn_qwen4exp_cuda_step(r->g, gen[c * r->n_gen + t],
                                       want + ((size_t)c * r->n_gen + t) * V, NULL) == 0;
        }
    }
    free(lg);
    return ok ? 0 : -1;
}

/* Batched steps over sequences 0..n_conv-1 in changing subsets of 2..n_conv rows. */
static int gate_batched(run_ctx *r, int n_conv, const uint32_t *gen, const float *want, gate_cmp *cmp) {
    const size_t V = (size_t)r->V;
    float *rows = malloc((size_t)n_conv * V * sizeof(float));
    int done[MAX_CONV] = { 0 }, left = n_conv * r->n_gen, ok = rows != NULL;
    for (int step = 0; ok && left > 0; step++) {
        int seqs[MAX_CONV], n = 0, width = 2 + step % (n_conv - 1);   /* 2 .. n_conv rows */
        uint32_t tok[MAX_CONV];
        for (int i = 0; i < n_conv && n < width; i++) {
            const int c = (step + i * 3) % n_conv;   /* a rotating order */
            int dup = 0;
            for (int u = 0; u < n; u++)
                dup |= seqs[u] == c;
            if (!dup && done[c] < r->n_gen) {
                seqs[n] = c;
                tok[n++] = gen[c * r->n_gen + done[c]];
            }
        }
        for (int c = 0; n == 0 && c < n_conv; c++)   /* the rotation missed the last ones */
            if (done[c] < r->n_gen) {
                seqs[n] = c;
                tok[n++] = gen[c * r->n_gen + done[c]];
            }
        ok = pn_qwen4exp_cuda_step_slots(r->g, seqs, tok, n, rows) == 0;
        for (int u = 0; ok && u < n; u++) {
            const int c = seqs[u];
            gate_row(&cmp[c], want + ((size_t)c * r->n_gen + done[c]) * V, rows + (size_t)u * V,
                     r->V, (int)gen[c * r->n_gen + done[c]]);
            done[c]++;
            left--;
        }
    }
    free(rows);
    return ok ? 0 : -1;
}

static int run_gate(run_ctx *r, const int *lens, int n_conv) {
    const size_t V = (size_t)r->V;
    int max_len = 0;
    for (int c = 0; c < n_conv; c++)
        max_len = lens[c] > max_len ? lens[c] : max_len;
    uint32_t *ids = malloc((size_t)max_len * sizeof(uint32_t));
    uint32_t *gen = malloc((size_t)n_conv * (size_t)r->n_gen * sizeof(uint32_t));
    float *want = malloc((size_t)n_conv * (size_t)r->n_gen * V * sizeof(float));
    gate_cmp cmp[MAX_CONV];
    memset(cmp, 0, sizeof(cmp));
    int ok = ids && gen && want && n_conv >= 2 &&
             pn_qwen4exp_cuda_seqs(r->g, n_conv + 1) == 0 &&
             gate_reference(r, lens, n_conv, n_conv, ids, gen, want) == 0;
    for (int c = 0; ok && c < n_conv; c++)
        ok = prefill_seq(r, c, c, lens[c], ids, NULL) == 0;
    /* every reference row's bits, for a compare across two builds */
    for (int c = 0; ok && c < n_conv; c++) {
        uint64_t h = 1469598103934665603ull;
        for (int t = 0; t < r->n_gen; t++)
            h = (h ^ row_hash(want + ((size_t)c * r->n_gen + t) * V, r->V)) * 1099511628211ull;
        printf("REFHASH conv=%d L=%d steps=%d hash=%016llx\n", c, lens[c], r->n_gen,
               (unsigned long long)h);
        uint64_t hk = 1469598103934665603ull;
        for (int t = 0; t < r->n_gen; t++)
            hk = topk_hash(want + ((size_t)c * r->n_gen + t) * V, r->V, hk);
        printf("TOPKHASH conv=%d k=%d hash=%016llx\n", c, TOPK_HASH, (unsigned long long)hk);
    }
    ok = ok && gate_batched(r, n_conv, gen, want, cmp) == 0;
    gate_cmp all = { 0 };
    for (int c = 0; ok && c < n_conv; c++) {
        printf("GATE conv=%d L=%d bits=%d/%d flips=%d ties=%d lp_max=%.3e\n", c, lens[c], cmp[c].bits,
               cmp[c].rows, cmp[c].flips, cmp[c].ties, cmp[c].lp_max);
        all.bits += cmp[c].bits;
        all.rows += cmp[c].rows;
        all.flips += cmp[c].flips;
        all.ties += cmp[c].ties;
        all.lp_max = fmax(all.lp_max, cmp[c].lp_max);
    }
    if (ok) {
        printf("@assay result gate_bits_rows=%d gate_rows=%d gate_flips=%d gate_ties=%d "
               "gate_lp_max=%.6g\n", all.bits, all.rows, all.flips, all.ties, all.lp_max);
        printf("GATE_RULE %s (every row bit-identical to the conversation alone)\n",
               all.bits == all.rows ? "PASS" : "FAIL");
    }
    free(ids);
    free(gen);
    free(want);
    return ok ? (all.bits == all.rows ? 0 : 1) : -1;
}

/* Greedy next ids of n rows of logits. */
static void greedy(const float *rows, int n, int V, uint32_t *tok) {
    for (int u = 0; u < n; u++) {
        float gap;
        double lp;
        tok[u] = (uint32_t)top(rows + (size_t)u * V, V, &gap, 0, &lp);
    }
}

static int run_tput(run_ctx *r, int L, const int *slots, int n_slots) {
    const size_t V = (size_t)r->V;
    int most = 0;
    for (int i = 0; i < n_slots; i++)
        most = slots[i] > most ? slots[i] : most;
    uint32_t *ids = malloc((size_t)L * sizeof(uint32_t)), tok[16];
    float *rows = malloc((size_t)most * V * sizeof(float));
    int ok = ids && rows && most >= 1 && most <= 16 && pn_qwen4exp_cuda_seqs(r->g, most) == 0;
    for (int c = 0; ok && c < most; c++)
        ok = prefill_seq(r, c, c, L, ids, rows + (size_t)c * V) == 0;
    double solo = 0;   /* sequence 0 alone through the one-token step: the baseline */
    if (ok) {
        greedy(rows, 1, r->V, tok);
        pn_qwen4exp_cuda_select(r->g, 0);
        for (int t = 0; ok && t < r->n_gen; t++) {
            const double t0 = now();
            ok = pn_qwen4exp_cuda_step(r->g, tok[0], rows, NULL) == 0;
            solo += now() - t0;
            greedy(rows, 1, r->V, tok);
        }
    }
    if (ok) {
        printf("SOLO L=%d ms/token=%.1f tok/s=%.2f\n", L, 1e3 * solo / r->n_gen, r->n_gen / solo);
        printf("@assay metric step=1 solo_tps=%.3f\n", r->n_gen / solo);
    }
    for (int i = 0; ok && i < n_slots; i++) {
        const int n = slots[i];
        int seqs[16];
        for (int u = 0; u < n; u++) {
            seqs[u] = u;
            tok[u] = (uint32_t)((u * 7919 + 17) % 1000 + 1000);   /* any in-range ids; greedy after */
        }
        double dt = 0;
        for (int t = 0; ok && t < r->n_gen; t++) {
            const double t0 = now();
            ok = pn_qwen4exp_cuda_step_slots(r->g, seqs, tok, n, rows) == 0;
            dt += now() - t0;
            greedy(rows, n, r->V, tok);
        }
        if (ok) {
            printf("TPUT N=%d L~%d ms/step=%.1f agg_tok/s=%.2f slot_tok/s=%.2f\n", n, L,
                   1e3 * dt / r->n_gen, n * r->n_gen / dt, r->n_gen / dt);
            printf("@assay metric step=%d agg_tps=%.3f slot_tps=%.3f step_ms=%.3f\n", n,
                   n * r->n_gen / dt, r->n_gen / dt, 1e3 * dt / r->n_gen);
        }
    }
    free(ids);
    free(rows);
    return ok ? 0 : -1;
}

/* FNV-1a over a logits row's bytes. */
static uint64_t row_hash(const float *row, int V) {
    const unsigned char *b = (const unsigned char *)row;
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < (size_t)V * sizeof(float); i++)
        h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

/* h folded with the row's TOPK_HASH largest (id, value bits), largest first, ties by lower id. */
static uint64_t topk_hash(const float *row, int V, uint64_t h) {
    int id[TOPK_HASH];
    int n = 0;
    for (int i = 0; i < V; i++) {
        if (n == TOPK_HASH && !(row[i] > row[id[n - 1]]))
            continue;
        int j = n < TOPK_HASH ? n++ : n - 1;
        while (j > 0 && row[i] > row[id[j - 1]]) {
            id[j] = id[j - 1];
            j--;
        }
        id[j] = i;
    }
    for (int j = 0; j < n; j++) {
        uint32_t v;
        memcpy(&v, &row[id[j]], sizeof(v));
        const uint64_t w[2] = { (uint64_t)id[j], v };
        for (int q = 0; q < 2; q++)
            h = (h ^ w[q]) * 1099511628211ull;
    }
    return h;
}

/* The teacher-forced id of conversation c's step k (in range; the same for both arms). */
static uint32_t pipe_tok(const run_ctx *r, int c, int k) {
    return r->file[((size_t)c * 131u + (size_t)k * 7u + 5u) % (size_t)r->nf] % (uint32_t)r->V;
}

/* The pipelined schedule on sequences base..base+N-1 (conversations 0..N-1): group 0 =
 * conversations [0, N/2), group 1 = [N/2, N); a call starts one group's step k and finishes the
 * other's; the last call (n = 0) drains. Row hashes into h[c * n_gen + k]. refused (when not NULL):
 * whether a batched step was refused while a group was in flight. Seconds, or -1. */
static double pipe_run(run_ctx *r, int base, int N, float *rows, uint64_t *h, int *refused) {
    const int K = r->n_gen, half = N / 2;
    int seqs[16], done[16], n_done = 0, at[2] = { 0, 0 }, ok = 1;
    uint32_t tok[16];
    const double t0 = now();
    for (int call = 0; ok && call <= 2 * K; call++) {
        const int grp = call & 1, lo = grp ? half : 0, hi = grp ? N : half;
        int n = 0;
        if (call < 2 * K)
            for (int c = lo; c < hi; c++, n++) {
                seqs[n] = base + c;
                tok[n] = pipe_tok(r, c, at[grp]);
            }
        ok = pn_qwen4exp_cuda_step_pipe(r->g, seqs, tok, n, done, &n_done, rows) == 0;
        if (ok && refused && call == 1 && pn_qwen4exp_cuda_pipe_busy(r->g)) {
            int s0 = 0;
            uint32_t t0k = pipe_tok(r, 0, 0);
            *refused = pn_qwen4exp_cuda_step_slots(r->g, &s0, &t0k, 1, rows) != 0;
        }
        for (int u = 0; ok && u < n_done; u++) {   /* the finished group's latest started step */
            const int c = done[u] - base, g2 = c >= half;
            h[(size_t)c * K + at[g2] - 1] = row_hash(rows + (size_t)u * r->V, r->V);
        }
        if (n > 0)
            at[grp]++;
    }
    const double dt = now() - t0;
    return ok && !pn_qwen4exp_cuda_pipe_busy(r->g) ? dt : -1;
}

/* n_gen batched steps of sequences base..base+N-1 on the teacher-forced ids; hashes as pipe_run.
 * Seconds, or -1. */
static double slots_run(run_ctx *r, int base, int N, float *rows, uint64_t *h) {
    const int K = r->n_gen;
    int seqs[16];
    uint32_t tok[16];
    double dt = 0;
    for (int k = 0; k < K; k++) {
        for (int c = 0; c < N; c++) {
            seqs[c] = base + c;
            tok[c] = pipe_tok(r, c, k);
        }
        const double t0 = now();
        if (pn_qwen4exp_cuda_step_slots(r->g, seqs, tok, N, rows) != 0)
            return -1;
        dt += now() - t0;
        for (int c = 0; c < N; c++)
            h[(size_t)c * K + k] = row_hash(rows + (size_t)c * r->V, r->V);
    }
    return dt;
}

/* One N of pipe mode (sequences 0..N-1 batched, N..2N-1 pipelined, already prefilled in pairs). */
static int pipe_one(run_ctx *r, int N, float *rows, uint64_t *h_ref, uint64_t *h_pipe,
                    int *diff, int *refused) {
    const int K = r->n_gen, half = N / 2;
    const double t_ref = slots_run(r, 0, N, rows, h_ref);
    const double t_pipe = t_ref < 0 ? -1 : pipe_run(r, N, N, rows, h_pipe, refused);
    const int ok = t_ref >= 0 && t_pipe >= 0;
    for (int i = 0; ok && i < N * K; i++)
        *diff += h_ref[i] != h_pipe[i];
    if (ok) {
        const double ref_tps = N * K / t_ref, pipe_tps = N * K / t_pipe;
        printf("PIPE N=%d groups=%d+%d slots_ms/step=%.1f slots_agg_tok/s=%.2f pipe_agg_tok/s=%.2f "
               "speedup=%.3f diff=%d\n", N, half, N - half, 1e3 * t_ref / K, ref_tps, pipe_tps,
               pipe_tps / ref_tps, *diff);
        printf("@assay metric step=%d slots_tps=%.3f pipe_tps=%.3f speedup=%.3f\n", N, ref_tps,
               pipe_tps, pipe_tps / ref_tps);
    }
    return ok ? 0 : -1;
}

static int run_pipe(run_ctx *r, int L, const int *slots, int n_slots) {
    const size_t V = (size_t)r->V;
    int most = 0, diff = 0, refused = 1, ok = 1;
    for (int i = 0; i < n_slots; i++) {
        most = slots[i] > most ? slots[i] : most;
        ok &= slots[i] >= 2 && slots[i] <= 8;
    }
    uint32_t *ids = malloc((size_t)L * sizeof(uint32_t));
    float *rows = malloc((size_t)most * V * sizeof(float));
    uint64_t *h[2] = { calloc((size_t)most * r->n_gen, 8), calloc((size_t)most * r->n_gen, 8) };
    ok = ok && ids && rows && h[0] && h[1];
    for (int i = 0; ok && i < n_slots; i++) {
        const int N = slots[i];
        ok = pn_qwen4exp_cuda_seqs(r->g, 2 * N) == 0;
        for (int c = 0; ok && c < 2 * N; c++)
            ok = prefill_seq(r, c, c % N, L - 5 * (c % N), ids, rows) == 0;   /* apart in position */
        int d = 0;
        ok = ok && pipe_one(r, N, rows, h[0], h[1], &d, &refused) == 0;
        diff += d;
    }
    printf("@assay result pipe_diff=%d\n", diff);
    const int pass = ok && diff == 0 && refused;
    printf("PIPE_RULE %s (diff=%d refused_while_busy=%d)\n", pass ? "PASS" : "FAIL", diff, refused);
    free(ids);
    free(rows);
    free(h[0]);
    free(h[1]);
    return pass ? 0 : -1;
}

/* ---- graph mode: decode graphs on vs off, same inputs, same process ---- */

#define G_PHASES 5

/* The schedule's phase p: its rows (n, seqs), or the one-sequence step (n = 1, solo = 1). */
static int g_phase(int p, int most, int *seqs, int *solo) {
    static const int sub2[2] = { 1, 3 };
    *solo = 0;
    switch (p) {
    case 0: *solo = 1; seqs[0] = 0; return 1;                 /* seq 0 through the step */
    case 1: for (int u = 0; u < most; u++) seqs[u] = u; return most;
    case 2: if (most < 4) { seqs[0] = 0; return 1; }
            memcpy(seqs, sub2, sizeof(sub2)); return 2;
    case 3: seqs[0] = most > 2 ? 2 : 0; return 1;             /* one row, batched path */
    default: *solo = 1; seqs[0] = most > 2 ? 2 : 0; return 1;
    }
}

/* One arm: every sequence back at its checkpoint, the schedule teacher-forced on fixed ids; the
 * FNV of every logits row into h (phase-major), each phase's ms per step into ms. */
static int g_arm(run_ctx *r, pn_qwen4exp_snap **cp, int most, uint64_t *h, double *ms, float *rows) {
    int at = 0;
    for (int c = 0; c < most; c++)
        if (pn_qwen4exp_cuda_select(r->g, c) || pn_qwen4exp_cuda_restore(r->g, cp[c]))
            return -1;
    for (int p = 0; p < G_PHASES; p++) {
        int seqs[16], solo;
        const int n = g_phase(p, most, seqs, &solo);
        double dt = 0;
        for (int t = 0; t < r->n_gen; t++) {
            uint32_t tok[16];
            for (int u = 0; u < n; u++)
                tok[u] = (uint32_t)((p * 7919 + t * 104729 + seqs[u] * 31 + 1000) % 200000);
            const double t0 = now();
            const int rc = solo ? (pn_qwen4exp_cuda_select(r->g, seqs[0]) ||
                                   pn_qwen4exp_cuda_step(r->g, tok[0], rows, NULL))
                                : pn_qwen4exp_cuda_step_slots(r->g, seqs, tok, n, rows);
            dt += now() - t0;
            if (rc != 0)
                return -1;
            for (int u = 0; u < n; u++)
                h[at++] = row_hash(rows + (size_t)u * (size_t)r->V, r->V);
        }
        ms[p] = 1e3 * dt / r->n_gen;
    }
    return at;
}

/* lens[c]: sequence c's prompt length (put one just under the 2,051-token dense edge so the run
 * crosses it). Arms: graphs off, on (a key's first pass direct, then capture), on (replay).
 * Every row of every arm must hash the same; the replay arm must have replayed and refused
 * nothing. */
static int run_graph(run_ctx *r, const int *lens, int most) {
    const size_t V = (size_t)r->V, n_h = (size_t)G_PHASES * (size_t)most * (size_t)r->n_gen;
    uint32_t *ids = malloc((size_t)65536 * sizeof(uint32_t));
    float *rows = malloc((size_t)most * V * sizeof(float));
    uint64_t *h[3] = { calloc(n_h, 8), calloc(n_h, 8), calloc(n_h, 8) };
    pn_qwen4exp_snap *cp[16] = { 0 };
    double ms[3][G_PHASES] = { { 0 } };
    int ok = ids && rows && h[0] && h[1] && h[2] && most >= 1 && most <= 16 &&
             pn_qwen4exp_cuda_seqs(r->g, most) == 0;
    for (int c = 0; ok && c < most; c++)
        ok = lens[c] <= 65536 && prefill_seq(r, c, c, lens[c], ids, rows) == 0 &&
             pn_qwen4exp_cuda_checkpoint(r->g, &cp[c]) == 0;
    int n_rows[3] = { 0 };
    unsigned long long cap = 0, rep = 0, fail = 0;
    for (int a = 0; ok && a < 3; a++) {
        if (a == 0)
            ok = pn_qwen4exp_cuda_set_graphs(r->g, 0) == 0;
        else if (a == 1)
            ok = pn_qwen4exp_cuda_set_graphs(r->g, 1) == 1;
        ok = ok && (n_rows[a] = g_arm(r, cp, most, h[a], ms[a], rows)) > 0;
        if (a == 1)
            pn_qwen4exp_cuda_graph_stats(r->g, &cap, &rep, &fail);
    }
    unsigned long long cap2 = 0, rep2 = 0, fail2 = 0;
    pn_qwen4exp_cuda_graph_stats(r->g, &cap2, &rep2, &fail2);
    int diff[3] = { 0 };
    for (int a = 1; ok && a < 3; a++)
        for (int i = 0; i < n_rows[0]; i++)
            diff[a] += h[a][i] != h[0][i];
    if (ok) {
        static const char *const name[G_PHASES] = { "step_s0", "slots_all", "slots_2", "slots_1",
                                                    "step_s2" };
        for (int p = 0; p < G_PHASES; p++) {
            int seqs[16], solo;
            const int n = g_phase(p, most, seqs, &solo);
            printf("GRAPH phase=%s rows=%d off_ms=%.2f capture_ms=%.2f on_ms=%.2f speedup=%.3f "
                   "off_tok/s=%.2f on_tok/s=%.2f\n", name[p], n, ms[0][p], ms[1][p], ms[2][p],
                   ms[0][p] / ms[2][p], 1e3 * n / ms[0][p], 1e3 * n / ms[2][p]);
            printf("@assay metric step=%d off_ms=%.3f on_ms=%.3f on_tps=%.3f off_tps=%.3f\n", p,
                   ms[0][p], ms[2][p], 1e3 * n / ms[2][p], 1e3 * n / ms[0][p]);
        }
        printf("GRAPH rows=%d diff_capture=%d diff_replay=%d captures=%llu replays=%llu fails=%llu "
               "replay_arm_captures=%llu replay_arm_fails=%llu\n", n_rows[0], diff[1], diff[2], cap2,
               rep2, fail2, cap2 - cap, fail2 - fail);
        printf("@assay result graph_diff=%d graph_replays=%llu graph_fails=%llu graph_cost_mib=%.1f\n",
               diff[1] + diff[2], rep2 - rep, fail2, pn_qwen4exp_cuda_graph_cost(r->g) / 1048576.0);
    }
    const int pass = ok && n_rows[1] == n_rows[0] && n_rows[2] == n_rows[0] && !diff[1] && !diff[2] &&
                     rep2 > rep && cap2 == cap && fail2 == 0;
    printf("GRAPH_RULE %s\n", pass ? "PASS" : "FAIL");
    for (int c = 0; c < 16; c++)
        pn_qwen4exp_snap_free(cp[c]);
    for (int a = 0; a < 3; a++)
        free(h[a]);
    free(ids);
    free(rows);
    return pass ? 0 : -1;
}

/* ---- pgraph mode: decode graphs on the pipelined and batched steps ---- */

#define PG_ARMS 5

/* One N: sequences 0..N-1 prefilled apart in position and checkpointed. Arms, each from the
 * checkpoints: pipe graphs off; pipe graphs on (a key's first pass direct, then capture, then
 * replays); pipe graphs on again (replay only); batched step graphs off; batched step graphs on.
 * Every row of every arm must hash as the first arm's (the pipelined rows are the batched rows'
 * bits, the pipe gate); the replay arm must replay and capture / refuse nothing. */
static int pgraph_one(run_ctx *r, int N, int L, uint32_t *ids, float *rows, uint64_t *h[PG_ARMS],
                      int *diff) {
    static const char *const name[PG_ARMS] = { "pipe_off", "pipe_capture", "pipe_on", "slots_off",
                                               "slots_on" };
    const int K = r->n_gen;
    pn_qwen4exp_snap *cp[16] = { 0 };
    double t[PG_ARMS] = { 0 };
    unsigned long long st[PG_ARMS + 1][3] = { { 0 } };
    int ok = pn_qwen4exp_cuda_seqs(r->g, N) == 0;
    for (int c = 0; ok && c < N; c++)
        ok = prefill_seq(r, c, c, L - 5 * c, ids, rows) == 0 &&
             pn_qwen4exp_cuda_checkpoint(r->g, &cp[c]) == 0;
    for (int a = 0; ok && a < PG_ARMS; a++) {
        const int on = a == 1 || a == 2 || a == 4;
        if (a != 2)
            ok = pn_qwen4exp_cuda_set_graphs(r->g, on) == on;
        pn_qwen4exp_cuda_graph_stats(r->g, &st[a][0], &st[a][1], &st[a][2]);
        for (int c = 0; ok && c < N; c++)
            ok = pn_qwen4exp_cuda_select(r->g, c) == 0 &&
                 pn_qwen4exp_cuda_restore(r->g, cp[c]) == 0;
        if (ok)
            t[a] = a < 3 ? pipe_run(r, 0, N, rows, h[a], NULL) : slots_run(r, 0, N, rows, h[a]);
        ok = ok && t[a] > 0;
    }
    pn_qwen4exp_cuda_graph_stats(r->g, &st[PG_ARMS][0], &st[PG_ARMS][1], &st[PG_ARMS][2]);
    int d = 0;
    for (int a = 1; ok && a < PG_ARMS; a++)
        for (int i = 0; i < N * K; i++)
            d += h[a][i] != h[0][i];
    /* the replay arm: replays, no captures; no capture refused anywhere */
    const unsigned long long rep_cap = st[3][0] - st[2][0], rep_rep = st[3][1] - st[2][1];
    const unsigned long long fails = st[PG_ARMS][2];
    if (ok) {
        for (int a = 0; a < PG_ARMS; a++)
            printf("PGRAPH N=%d arm=%s agg_tok/s=%.2f ms/token=%.2f\n", N, name[a], N * K / t[a],
                   1e3 * t[a] / K);
        printf("PGRAPH N=%d diff=%d pipe_speedup=%.3f slots_speedup=%.3f replay_arm_captures=%llu "
               "replay_arm_replays=%llu fails=%llu cost_mib=%.1f\n", N, d, t[0] / t[2], t[3] / t[4],
               rep_cap, rep_rep, fails, pn_qwen4exp_cuda_graph_cost(r->g) / 1048576.0);
        printf("@assay metric step=%d pipe_off_tps=%.3f pipe_on_tps=%.3f slots_off_tps=%.3f "
               "slots_on_tps=%.3f\n", N, N * K / t[0], N * K / t[2], N * K / t[3], N * K / t[4]);
    }
    for (int c = 0; c < 16; c++)
        pn_qwen4exp_snap_free(cp[c]);
    *diff += d;
    return ok && rep_cap == 0 && rep_rep > 0 && fails == 0 ? 0 : -1;
}

static int run_pgraph(run_ctx *r, int L, const int *slots, int n_slots) {
    int most = 0, diff = 0, ok = 1;
    for (int i = 0; i < n_slots; i++) {
        most = slots[i] > most ? slots[i] : most;
        ok &= slots[i] >= 2 && slots[i] <= 8;
    }
    uint32_t *ids = malloc((size_t)L * sizeof(uint32_t));
    float *rows = malloc((size_t)most * (size_t)r->V * sizeof(float));
    uint64_t *h[PG_ARMS];
    for (int a = 0; a < PG_ARMS; a++)
        ok &= (h[a] = calloc((size_t)most * (size_t)r->n_gen, 8)) != NULL;
    ok = ok && ids && rows;
    for (int i = 0; ok && i < n_slots; i++)
        ok = pgraph_one(r, slots[i], L, ids, rows, h, &diff) == 0;
    printf("@assay result pgraph_diff=%d\n", diff);
    const int pass = ok && diff == 0;
    printf("PGRAPH_RULE %s (diff=%d)\n", pass ? "PASS" : "FAIL", diff);
    for (int a = 0; a < PG_ARMS; a++)
        free(h[a]);
    free(ids);
    free(rows);
    return pass ? 0 : -1;
}

/* ---- megak / pmegak modes: megakernel segments against direct and graphs ---- */

/* An arm's segment modes and megakernel knobs. rec: the arm records (after it, a replay arm with
 * the same settings must replay only). */
typedef struct {
    const char *name;
    int graphs, megak, rec;
    pn_qwen4exp_megak_knobs k;
} mk_arm;

#define MK_K(groups, grid, barrier) { grid, barrier, groups, 0, 0 }
static const mk_arm mk_arms[] = {
    { "direct", 0, 0, 1, MK_K(1, 0, 0) },   /* rec: sets both modes off */
    { "graph_capture", 1, 0, 1, MK_K(1, 0, 0) },
    { "graph", 1, 0, 0, MK_K(1, 0, 0) },
    { "megak_record", 0, 1, 1, MK_K(1, 0, 0) },
    { "megak", 0, 1, 0, MK_K(1, 0, 0) },
    /* cheaper boundaries (measured arms): groups off / wider, per-block flags, fewer blocks */
    { "mk_groups0_record", 0, 1, 1, MK_K(0, 0, 0) },
    { "mk_groups0", 0, 1, 0, MK_K(0, 0, 0) },
    { "mk_groups2_record", 0, 1, 1, MK_K(2, 0, 0) },
    { "mk_groups2", 0, 1, 0, MK_K(2, 0, 0) },
    { "mk_flags_record", 0, 1, 1, MK_K(1, 0, 1) },
    { "mk_flags", 0, 1, 0, MK_K(1, 0, 1) },
    { "mk_grid26_record", 0, 1, 1, MK_K(1, 26, 0) },
    { "mk_grid26", 0, 1, 0, MK_K(1, 26, 0) },
    { "mk_grid39_record", 0, 1, 1, MK_K(1, 39, 0) },
    { "mk_grid39", 0, 1, 0, MK_K(1, 39, 0) },
    /* both on: megakernel first, a segment that does not record as a graph */
    { "mk_graph_record", 1, 1, 1, MK_K(1, 0, 0) },
    { "mk_graph", 1, 1, 0, MK_K(1, 0, 0) },
    /* each table's replay captured into a graph (its runs and launch items as graph nodes) */
    { "mk_graphitems_record", 1, 1, 1, { 0, 0, 1, 1, 0 } },
    { "mk_graphitems", 1, 1, 0, { 0, 0, 1, 1, 0 } },
};
#define MK_ARMS ((int)(sizeof(mk_arms) / sizeof(mk_arms[0])))

/* Set arm a's modes; a recording arm starts from no tables (a knob change drops them). 0 or -1. */
static int mk_set(run_ctx *r, const mk_arm *a) {
    pn_qwen4exp_megak_knobs k;
    pn_qwen4exp_cuda_megak_get_knobs(r->g, &k);
    if (a->rec || memcmp(&k, &a->k, sizeof(k)) != 0)
        pn_qwen4exp_cuda_megak_set_knobs(r->g, &a->k);
    if (a->rec && pn_qwen4exp_cuda_set_graphs(r->g, a->graphs) != a->graphs)
        return -1;
    return a->rec && pn_qwen4exp_cuda_set_megak(r->g, a->megak) != a->megak ? -1 : 0;
}

/* Replay-arm rule: it replayed and recorded / refused nothing (st0, st1: stats around it). */
static int mk_replay_ok(const mk_arm *a, const pn_qwen4exp_megak_stats *st0,
                        const pn_qwen4exp_megak_stats *st1, unsigned long long gcap,
                        unsigned long long grep_) {
    if (a->rec)
        return 1;
    if (a->megak)   /* graph_items: the graphs of the tables were captured by the record arm */
        return st1->replays > st0->replays && st1->records == st0->records &&
               st1->fails == st0->fails && (!a->k.graph_items || gcap == 0);
    return !a->graphs || (gcap == 0 && grep_ > 0);
}

static void mk_tables(run_ctx *r, const char *tag) {
    pn_qwen4exp_megak_stats st;
    pn_qwen4exp_cuda_megak_stats(r->g, &st);
    printf("MEGAK %s tables=%d kib=%.1f ops=%d barriers=%d launches=%d runs=%d records=%llu "
           "replays=%llu fails=%llu aborts=%llu\n", tag, st.tables, st.bytes / 1024.0, st.ops,
           st.barriers, st.launches, st.runs, st.records, st.replays, st.fails, st.aborts);
}

/* The timeout red on the real model: every barrier waits for one block more than the grid, so
 * the first replay aborts: that pass must fail and the handle must turn megakernels off by itself
 * (the next arm records and replays nothing). The aborted pass's rows are broken, so the
 * sequences are prefilled again (lens) and checkpointed; that arm must hash as direct's.
 * 1 = as required. */
static int mk_abort_red(run_ctx *r, pn_qwen4exp_snap **cp, int most, const int *lens,
                        uint32_t *ids, const uint64_t *h_ref, int n_ref, uint64_t *h, double *ms,
                        float *rows) {
    pn_qwen4exp_megak_knobs k = { 0, 0, 1, 0, 1 };
    pn_qwen4exp_megak_stats st0, st1, st2;
    pn_qwen4exp_cuda_megak_stats(r->g, &st0);
    pn_qwen4exp_cuda_set_graphs(r->g, 0);
    pn_qwen4exp_cuda_megak_set_knobs(r->g, &k);
    const int on = pn_qwen4exp_cuda_set_megak(r->g, 1) == 1;
    const double t0 = now();
    const int failed = g_arm(r, cp, most, h, ms, rows) < 0;
    const double secs = now() - t0;
    pn_qwen4exp_cuda_megak_stats(r->g, &st1);
    k.red_timeout = 0;
    pn_qwen4exp_cuda_megak_set_knobs(r->g, &k);   /* megakernels stay as the abort left them */
    int ok = 1;
    for (int c = 0; ok && c < most; c++)
        ok = pn_qwen4exp_cuda_select(r->g, c) == 0 && pn_qwen4exp_cuda_reset(r->g) == 0 &&
             prefill_seq(r, c, c, lens[c], ids, rows) == 0 &&
             pn_qwen4exp_cuda_checkpoint(r->g, &cp[c]) == 0;
    const int n = ok ? g_arm(r, cp, most, h, ms, rows) : -1;
    pn_qwen4exp_cuda_megak_stats(r->g, &st2);
    int d = 0;
    for (int i = 0; n == n_ref && i < n; i++)
        d += h[i] != h_ref[i];
    const int off = st2.records == st1.records && st2.replays == st1.replays;
    const int pass = on && failed && st1.aborts == st0.aborts + 1 && off && n == n_ref && d == 0;
    printf("MEGAK red=timeout pass_failed=%d aborts=%llu after_s=%.1f megak_off_after=%d "
           "next_arm_rows=%d diff=%d %s\n", failed, st1.aborts - st0.aborts, secs, off, n, d,
           pass ? "FAILS as required" : "WRONG");
    return pass;
}

/* lens as graph mode. Arms (mk_arms) from the same checkpoints; every row of every arm must hash
 * as the direct arm's; each replay arm must replay and record / refuse nothing; then the timeout
 * red. "MEGAK phase=.. arm=.. ms=.. tok/s=..", "MEGAK_RULE PASS|FAIL". */
static int run_megak(run_ctx *r, const int *lens, int most) {
    const size_t V = (size_t)r->V, n_h = (size_t)G_PHASES * (size_t)most * (size_t)r->n_gen;
    uint32_t *ids = malloc((size_t)65536 * sizeof(uint32_t));
    float *rows = malloc((size_t)most * V * sizeof(float));
    uint64_t *h[MK_ARMS + 1];
    double ms[MK_ARMS + 1][G_PHASES] = { { 0 } };
    pn_qwen4exp_snap *cp[16] = { 0 };
    int ok = ids && rows && most >= 1 && most <= 16 && pn_qwen4exp_cuda_seqs(r->g, most) == 0;
    for (int a = 0; a <= MK_ARMS; a++)
        ok &= (h[a] = calloc(n_h, 8)) != NULL;
    for (int c = 0; ok && c < most; c++)
        ok = lens[c] <= 65536 && prefill_seq(r, c, c, lens[c], ids, rows) == 0 &&
             pn_qwen4exp_cuda_checkpoint(r->g, &cp[c]) == 0;
    /* QWEN4EXP_MK_BASIC=1 (the red script): direct and megakernel record / replay only */
    const int basic = getenv("QWEN4EXP_MK_BASIC") != NULL;
    int n_rows[MK_ARMS] = { 0 }, diff = 0, replay_bad = 0;
    for (int a = 0; ok && a < MK_ARMS; a++) {
        if (basic && a != 0 && a != 3 && a != 4)
            continue;
        pn_qwen4exp_megak_stats st0, st1;
        unsigned long long c0, r0, f0, c1, r1, f1;
        ok = mk_set(r, &mk_arms[a]) == 0;
        pn_qwen4exp_cuda_megak_stats(r->g, &st0);
        pn_qwen4exp_cuda_graph_stats(r->g, &c0, &r0, &f0);
        ok = ok && (n_rows[a] = g_arm(r, cp, most, h[a], ms[a], rows)) > 0 &&
             n_rows[a] == n_rows[0];
        pn_qwen4exp_cuda_megak_stats(r->g, &st1);
        pn_qwen4exp_cuda_graph_stats(r->g, &c1, &r1, &f1);
        int d = 0;
        for (int i = 0; ok && i < n_rows[0]; i++)
            d += h[a][i] != h[0][i];
        const int rep_ok = mk_replay_ok(&mk_arms[a], &st0, &st1, c1 - c0, r1 - r0);
        diff += d;
        replay_bad += !rep_ok;
        if (!mk_arms[a].rec && mk_arms[a].megak)
            mk_tables(r, mk_arms[a].name);
        printf("MEGAK arm=%s diff=%d replay_ok=%d records=%llu replays=%llu fails=%llu "
               "graph_captures=%llu graph_replays=%llu\n", mk_arms[a].name, d, rep_ok,
               st1.records - st0.records, st1.replays - st0.replays, st1.fails - st0.fails,
               c1 - c0, r1 - r0);
    }
    if (ok) {
        static const char *const name[G_PHASES] = { "step_s0", "slots_all", "slots_2", "slots_1",
                                                    "step_s2" };
        for (int p = 0; p < G_PHASES; p++) {
            int seqs[16], solo;
            const int n = g_phase(p, most, seqs, &solo);
            for (int a = 0; a < MK_ARMS; a++) {
                if (mk_arms[a].rec || !n_rows[a])
                    continue;
                printf("MEGAK phase=%s rows=%d arm=%s ms=%.2f tok/s=%.2f vs_direct=%.3f "
                       "vs_graph=%.3f\n", name[p], n, mk_arms[a].name, ms[a][p], 1e3 * n / ms[a][p],
                       ms[0][p] / ms[a][p], n_rows[2] ? ms[2][p] / ms[a][p] : 0.0);
                printf("@assay metric step=%d arm_%s_tps=%.3f\n", p, mk_arms[a].name,
                       1e3 * n / ms[a][p]);
            }
        }
    }
    const int red = ok && (basic || mk_abort_red(r, cp, most, lens, ids, h[0], n_rows[0],
                                                 h[MK_ARMS], ms[MK_ARMS], rows));
    printf("@assay result megak_diff=%d megak_replay_bad=%d megak_red_timeout=%d\n", diff,
           replay_bad, red);
    const int pass = ok && diff == 0 && replay_bad == 0 && red;
    printf("MEGAK_RULE %s (diff=%d replay_bad=%d red_timeout=%d)\n", pass ? "PASS" : "FAIL", diff,
           replay_bad, red);
    for (int c = 0; c < 16; c++)
        pn_qwen4exp_snap_free(cp[c]);
    for (int a = 0; a <= MK_ARMS; a++)
        free(h[a]);
    free(ids);
    free(rows);
    return pass ? 0 : -1;
}

/* pmegak: pgraph's schedule with megakernel arms. For each N in slots: N sequences prefilled and
 * checkpointed; arms pipe direct / graph replay / megakernel record / megakernel replay, then the
 * batched step direct / megakernel record / replay. Every row must hash as the first arm's. */
#define PM_ARMS 9
static int pmegak_one(run_ctx *r, int N, int L, uint32_t *ids, float *rows, uint64_t *h[PM_ARMS],
                      int *diff, int *replay_bad) {
    static const struct { const char *name; int pipe, graphs, megak, rec; } arm[PM_ARMS] = {
        { "pipe_direct", 1, 0, 0, 1 }, { "pipe_graph_capture", 1, 1, 0, 1 },
        { "pipe_graph", 1, 1, 0, 0 },  { "pipe_megak_record", 1, 0, 1, 1 },
        { "pipe_megak", 1, 0, 1, 0 },  { "slots_direct", 0, 0, 0, 1 },
        { "slots_graph", 0, 1, 0, 1 }, { "slots_megak_record", 0, 0, 1, 1 },
        { "slots_megak", 0, 0, 1, 0 },
    };
    const int K = r->n_gen;
    pn_qwen4exp_snap *cp[16] = { 0 };
    double t[PM_ARMS] = { 0 };
    int ok = pn_qwen4exp_cuda_seqs(r->g, N) == 0;
    for (int c = 0; ok && c < N; c++)
        ok = prefill_seq(r, c, c, L - 5 * c, ids, rows) == 0 &&
             pn_qwen4exp_cuda_checkpoint(r->g, &cp[c]) == 0;
    for (int a = 0; ok && a < PM_ARMS; a++) {
        pn_qwen4exp_megak_stats st0, st1;
        if (arm[a].rec)
            ok = pn_qwen4exp_cuda_set_graphs(r->g, arm[a].graphs) == arm[a].graphs &&
                 pn_qwen4exp_cuda_set_megak(r->g, arm[a].megak) == arm[a].megak;
        pn_qwen4exp_cuda_megak_stats(r->g, &st0);
        for (int c = 0; ok && c < N; c++)
            ok = pn_qwen4exp_cuda_select(r->g, c) == 0 &&
                 pn_qwen4exp_cuda_restore(r->g, cp[c]) == 0;
        if (ok)
            t[a] = arm[a].pipe ? pipe_run(r, 0, N, rows, h[a], NULL) : slots_run(r, 0, N, rows, h[a]);
        ok = ok && t[a] > 0;
        pn_qwen4exp_cuda_megak_stats(r->g, &st1);
        int d = 0;
        for (int i = 0; ok && i < N * K; i++)
            d += h[a][i] != h[0][i];
        const int rep_ok = arm[a].rec || !arm[a].megak ||
                           (st1.replays > st0.replays && st1.records == st0.records &&
                            st1.fails == st0.fails);
        *diff += d;
        *replay_bad += !rep_ok;
        if (ok)
            printf("PMEGAK N=%d arm=%s agg_tok/s=%.2f ms/token=%.2f diff=%d replay_ok=%d "
                   "records=%llu replays=%llu fails=%llu\n", N, arm[a].name, N * K / t[a],
                   1e3 * t[a] / K, d, rep_ok, st1.records - st0.records, st1.replays - st0.replays,
                   st1.fails - st0.fails);
        if (ok && !arm[a].rec && arm[a].megak)
            mk_tables(r, arm[a].name);
    }
    if (ok)
        printf("@assay metric step=%d pipe_direct_tps=%.3f pipe_graph_tps=%.3f pipe_megak_tps=%.3f "
               "slots_direct_tps=%.3f slots_megak_tps=%.3f\n", N, N * K / t[0], N * K / t[2],
               N * K / t[4], N * K / t[5], N * K / t[8]);
    for (int c = 0; c < 16; c++)
        pn_qwen4exp_snap_free(cp[c]);
    return ok ? 0 : -1;
}

static int run_pmegak(run_ctx *r, int L, const int *slots, int n_slots) {
    int most = 0, diff = 0, replay_bad = 0, ok = 1;
    for (int i = 0; i < n_slots; i++) {
        most = slots[i] > most ? slots[i] : most;
        ok &= slots[i] >= 2 && slots[i] <= 8;
    }
    uint32_t *ids = malloc((size_t)L * sizeof(uint32_t));
    float *rows = malloc((size_t)most * (size_t)r->V * sizeof(float));
    uint64_t *h[PM_ARMS];
    for (int a = 0; a < PM_ARMS; a++)
        ok &= (h[a] = calloc((size_t)most * (size_t)r->n_gen, 8)) != NULL;
    ok = ok && ids && rows;
    for (int i = 0; ok && i < n_slots; i++)
        ok = pmegak_one(r, slots[i], L, ids, rows, h, &diff, &replay_bad) == 0;
    printf("@assay result pmegak_diff=%d pmegak_replay_bad=%d\n", diff, replay_bad);
    const int pass = ok && diff == 0 && replay_bad == 0;
    printf("PMEGAK_RULE %s (diff=%d replay_bad=%d)\n", pass ? "PASS" : "FAIL", diff, replay_bad);
    for (int a = 0; a < PM_ARMS; a++)
        free(h[a]);
    free(ids);
    free(rows);
    return pass ? 0 : -1;
}

/* ---- dx mode: the device hand-off (stream-ordered cross-die copies) off vs on ---- */

/* lens as graph mode. Arms (each from the same checkpoints, the graph mode's schedule): direct,
 * graph (capture, replay), megakernel (record, replay), each with the hand-off off then on; every
 * row must hash as the first arm's. Then the pipelined step at N = 2 and 4 (L = lens[0] / 2,
 * sequences prefilled apart): pipe direct / graph / megakernel, hand-off off and on.
 * "DX phase=.. arm=.. tok/s=..", "DX pipe N=.. arm=..", "DX_RULE PASS|FAIL". */
static int run_dx(run_ctx *r, const int *lens, int most) {
    static const struct { const char *name; int graphs, megak, dx, warm; } arm[] = {
        { "direct", 0, 0, 0, 0 },        { "direct_dx", 0, 0, 1, 0 },
        { "graph_capture", 1, 0, 0, 1 }, { "graph", 1, 0, 0, 0 },
        { "graph_dx", 1, 0, 1, 0 },      { "megak_record", 0, 1, 0, 1 },
        { "megak", 0, 1, 0, 0 },         { "megak_dx", 0, 1, 1, 0 },
    };
    enum { NA = (int)(sizeof(arm) / sizeof(arm[0])) };
    const size_t V = (size_t)r->V, n_h = (size_t)G_PHASES * (size_t)most * (size_t)r->n_gen;
    uint32_t *ids = malloc((size_t)65536 * sizeof(uint32_t));
    float *rows = malloc((size_t)16 * V * sizeof(float));
    uint64_t *h[NA];
    double ms[NA][G_PHASES] = { { 0 } };
    pn_qwen4exp_snap *cp[16] = { 0 };
    int ok = ids && rows && most >= 1 && most <= 16 && pn_qwen4exp_cuda_seqs(r->g, most) == 0;
    for (int a = 0; a < NA; a++)
        ok &= (h[a] = calloc(n_h, 8)) != NULL;
    for (int c = 0; ok && c < most; c++)
        ok = lens[c] <= 65536 && prefill_seq(r, c, c, lens[c], ids, rows) == 0 &&
             pn_qwen4exp_cuda_checkpoint(r->g, &cp[c]) == 0;
    int n_rows[NA] = { 0 }, diff = 0;
    for (int a = 0; ok && a < NA; a++) {
        if (arm[a].warm || a == 0)   /* a new mode: drop its graphs / tables, warm and record again */
            ok = pn_qwen4exp_cuda_set_graphs(r->g, arm[a].graphs) == arm[a].graphs &&
                 pn_qwen4exp_cuda_set_megak(r->g, arm[a].megak) == arm[a].megak;
        ok = ok && pn_qwen4exp_cuda_set_dev_handoff(r->g, arm[a].dx) == arm[a].dx;
        ok = ok && (n_rows[a] = g_arm(r, cp, most, h[a], ms[a], rows)) > 0 && n_rows[a] == n_rows[0];
        int d = 0;
        for (int i = 0; ok && i < n_rows[0]; i++)
            d += h[a][i] != h[0][i];
        diff += d;
        printf("DX arm=%s diff=%d\n", arm[a].name, d);
    }
    static const char *const name[G_PHASES] = { "step_s0", "slots_all", "slots_2", "slots_1", "step_s2" };
    for (int p = 0; ok && p < G_PHASES; p++) {
        int seqs[16], solo;
        const int n = g_phase(p, most, seqs, &solo);
        for (int a = 0; a < NA; a++)
            if (!arm[a].warm) {
                printf("DX phase=%s rows=%d arm=%s ms=%.2f tok/s=%.2f\n", name[p], n, arm[a].name,
                       ms[a][p], 1e3 * n / ms[a][p]);
                printf("@assay metric step=%d dx_%s_tps=%.3f\n", p, arm[a].name, 1e3 * n / ms[a][p]);
            }
    }
    for (int c = 0; c < 16; c++)
        pn_qwen4exp_snap_free(cp[c]);
    /* the pipelined step (the 2-4 seat serve path) */
    static const int Ns[2] = { 2, 4 };
    const int L = lens[0] / 2 > 64 ? lens[0] / 2 : 64;
    for (int ni = 0; ok && ni < 2; ni++) {
        const int N = Ns[ni], K = r->n_gen;
        uint64_t *hp[NA];
        for (int a = 0; a < NA; a++)
            ok &= (hp[a] = calloc((size_t)N * K, 8)) != NULL;
        pn_qwen4exp_snap *pc[16] = { 0 };
        ok = ok && pn_qwen4exp_cuda_seqs(r->g, N) == 0;
        for (int c = 0; ok && c < N; c++)
            ok = prefill_seq(r, c, c, L - 5 * c, ids, rows) == 0 &&
                 pn_qwen4exp_cuda_checkpoint(r->g, &pc[c]) == 0;
        double t[NA] = { 0 };
        for (int a = 0; ok && a < NA; a++) {
            if (arm[a].warm || a == 0)
                ok = pn_qwen4exp_cuda_set_graphs(r->g, arm[a].graphs) == arm[a].graphs &&
                     pn_qwen4exp_cuda_set_megak(r->g, arm[a].megak) == arm[a].megak;
            ok = ok && pn_qwen4exp_cuda_set_dev_handoff(r->g, arm[a].dx) == arm[a].dx;
            for (int c = 0; ok && c < N; c++)
                ok = pn_qwen4exp_cuda_select(r->g, c) == 0 && pn_qwen4exp_cuda_restore(r->g, pc[c]) == 0;
            ok = ok && (t[a] = pipe_run(r, 0, N, rows, hp[a], NULL)) > 0;
            int d = 0;
            for (int i = 0; ok && i < N * K; i++)
                d += hp[a][i] != hp[0][i];
            diff += d;
            if (ok && !arm[a].warm) {
                printf("DX pipe N=%d arm=%s agg_tok/s=%.2f diff=%d\n", N, arm[a].name, N * K / t[a], d);
                printf("@assay metric step=%d dx_pipe_%s_tps=%.3f\n", N, arm[a].name, N * K / t[a]);
            }
        }
        for (int c = 0; c < 16; c++)
            pn_qwen4exp_snap_free(pc[c]);
        for (int a = 0; a < NA; a++)
            free(hp[a]);
    }
    pn_qwen4exp_cuda_set_dev_handoff(r->g, 0);
    printf("@assay result dx_diff=%d\n", diff);
    const int pass = ok && diff == 0;
    printf("DX_RULE %s (diff=%d)\n", pass ? "PASS" : "FAIL", diff);
    for (int a = 0; a < NA; a++)
        free(h[a]);
    free(ids);
    free(rows);
    return pass ? 0 : -1;
}

static void print_dies(const int *dies, int assay);

/* The used MiB of every die at one sequence, then the sequences grown until one does not fit:
 * (used at the end - used at one) / (seqs - 1) is what a slot really costs per die. */
static int run_fit(run_ctx *r, int cap, const int *dies) {
    int n = 1;
    printf("FIT one sequence:\n");
    print_dies(dies, 0);
    while (n < 16 && pn_qwen4exp_cuda_seqs(r->g, n + 1) == 0)
        n++;
    n = pn_qwen4exp_cuda_n_seq(r->g);
    printf("FIT cap=%d seqs=%d seq_mib=%zu\n", cap, n, pn_qwen4exp_cuda_seq_bytes(r->g) >> 20);
    printf("@assay result fit_seqs=%d\n", n);
    return 0;
}

/* Each die's used MiB (and its @assay result line when assay). */
static void print_dies(const int *dies, int assay) {
#ifdef USE_CUDA
    for (int d = 0; d < 6; d++) {
        size_t free_b = 0, total_b = 0;
        if (fc_cuda_probe_device(dies[d], &free_b, &total_b) == 0) {
            printf("  die %d: %zu MiB used of %zu\n", dies[d], (total_b - free_b) >> 20, total_b >> 20);
            if (assay)
                printf("@assay result die%d_mib=%zu\n", d, (total_b - free_b) >> 20);
        }
    }
#else
    (void)dies;
    (void)assay;
#endif
}

int main(int argc, char **argv) {
    if (argc != 11) {
        fprintf(stderr, "usage: %s model engram prompt_ids mode cap lens n_gen slots chunk dies\n",
                argv[0]);
        return 2;
    }
    static uint32_t file[MAX_FILE];
    int lens[MAX_CONV], slots[16], dies[6];
    const char *mode = argv[4];
    const int nf = read_ints(argv[3], file, MAX_FILE), cap = atoi(argv[5]);
    const int nl = parse_list(argv[6], lens, MAX_CONV), n_gen = atoi(argv[7]);
    const int ns = parse_list(argv[8], slots, 16), chunk = atoi(argv[9]);
    if (nf <= 0 || cap < 1 || nl < 1 || n_gen < 1 || ns < 1 || chunk < 1 ||
        parse_list(argv[10], dies, 6) != 6) {
        fprintf(stderr, "bad arguments\n");
        return 2;
    }
    const char *kv_env = getenv("QWEN4EXP_KV");
    const int kv_type = kv_env ? pn_qwen4exp_kv_parse(kv_env) : PN_QWEN4EXP_KV_FP32;
    if (kv_type < 0) {
        fprintf(stderr, "QWEN4EXP_KV=%s: not fp32, f16, q8, q4 or q8w\n", kv_env);
        return 2;
    }
    pn_gguf_file *gg = pn_gguf_open_any(argv[1]);   /* a GGUF or its .ingot (a coded trunk) */
    pn_qwen4exp_model *m = gg ? pn_qwen4exp_load(gg, argv[2]) : NULL;
    if (!m) {
        fprintf(stderr, "model load failed\n");
        return 1;
    }
    pn_qwen4exp_cuda_opts o;
    memset(&o, 0, sizeof(o));
    o.n_stage = 2;
    o.n_rank = 2;
    o.n_engram = 2;
    for (int i = 0; i < 4; i++)
        o.stage_device[i] = dies[i];
    o.engram_device[0] = dies[4];
    o.engram_device[1] = dies[5];
    o.idx_f16 = 1;
    o.kv_type = kv_type;
    o.chunk = chunk;
    o.cap = cap;
    const double t0 = now();
    run_ctx r = { m, pn_qwen4exp_cuda_new(m, &o), file, nf, m->hp.n_vocab, chunk, n_gen };
    if (!r.g) {
        printf("device copy with cap %d does not load\nRESULT FAIL\n", cap);
        return 1;
    }
    const char *tk = getenv("QWEN4EXP_TOPK");
    if (tk && pn_qwen4exp_cuda_set_topk(r.g, atoi(tk)) != 0) {
        printf("QWEN4EXP_TOPK=%s refused\nRESULT FAIL\n", tk);
        return 1;
    }
    printf("logits rows: %s\n", tk ? tk : "full");
    printf("device copy: cap %d, %s KV, pass rows %d, %.1f s; one sequence = %zu MiB on the "
           "fullest trunk die\n", cap, pn_qwen4exp_kv_name(kv_type), chunk, now() - t0,
           pn_qwen4exp_cuda_seq_bytes(r.g) >> 20);
    printf("@assay config kv=%s\n", pn_qwen4exp_kv_name(kv_type));
    printf("@assay result seq_mib=%zu cap=%d\n", pn_qwen4exp_cuda_seq_bytes(r.g) >> 20, cap);
    int rc = -1;
    if (strcmp(mode, "gate") == 0)
        rc = run_gate(&r, lens, nl);
    else if (strcmp(mode, "tput") == 0)
        rc = run_tput(&r, lens[0], slots, ns);
    else if (strcmp(mode, "fit") == 0)
        rc = run_fit(&r, cap, dies);
    else if (strcmp(mode, "pipe") == 0)
        rc = run_pipe(&r, lens[0], slots, ns);
    else if (strcmp(mode, "graph") == 0)
        rc = run_graph(&r, lens, nl);
    else if (strcmp(mode, "pgraph") == 0)
        rc = run_pgraph(&r, lens[0], slots, ns);
    else if (strcmp(mode, "megak") == 0)
        rc = run_megak(&r, lens, nl);
    else if (strcmp(mode, "pmegak") == 0)
        rc = run_pmegak(&r, lens[0], slots, ns);
    else if (strcmp(mode, "dx") == 0)
        rc = run_dx(&r, lens, nl);
    print_dies(dies, 1);
    printf("RESULT %s\n", rc == 0 ? "PASS" : "FAIL");
    pn_qwen4exp_cuda_free(r.g);
    pn_qwen4exp_free(m);
    pn_gguf_close(gg);
    return rc == 0 ? 0 : 1;
}
