/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_cuda_graph.c
 * @brief  Qwen4 K80 decode: each stage's issue as captured CUDA graphs, one per stage segment.
 *
 * @status Lever (K80 decode).
 * @issues One pass at a time per handle (the serve's model turn).
 * @todo   None
 *
 * WHY. A decode step issues ~30 kernels per layer per die from one host thread; a graph
 * replays a recorded run of launches with one call, bit for bit (the same kernels, grids and
 * arguments), so the host issue and the dies' gaps between launches go.
 *
 * HOW. The trunk's issue code runs each position-invariant piece through pn_q4c_gr_piece()
 * and calls pn_q4c_gr_break() before each piece that takes host values (the PLE layer's host
 * copies and ring slot) and at each stage's end (the hand-off copies). The QSA q / k RoPE and KV
 * append read the position from the device (g->dpos), so they stay inside. The pieces between
 * two breaks are one segment. A segment is captured on rank 0's stream with
 * rank 1's stream joined into the capture by an event and rejoined at its end (Qwen3.6's TP
 * stage graphs; two captures open on one thread, one per die, fail on the K80's driver:
 * cuStreamEndCapture 901 / cuGraphInstantiate 900, measured 12-13), so one graph holds both
 * ranks' kernels and launches on rank 0's stream between the same two event fences. The rank
 * pair's exchanges order themselves on device counters, so the graph needs no edge between
 * the ranks. A key's first pass runs each segment direct (every lazy buffer then exists), the
 * second captures it, later passes replay it. The key is what the recorded addresses and
 * branches depend on: the path (one-sequence step or batched step), the rows, each row's
 * sequence and whether it is past the indexer's dense edge. Each stage has its own current key:
 * the pipelined step runs one group on the last stage and another on the stages before it, so
 * an entry holds a group's graphs of every stage and each call replays the stage it runs.
 * Sequences being allocated or freed flush every graph. An instantiated graph takes device
 * memory (measured per capture), and a full serve keeps only GR_RESERVE free on its trunk dies:
 * a capture starts only when both of the stage's dies keep GR_RESERVE plus the largest capture
 * so far, the least recently used keys' graphs freed for it as needed; without that room the
 * segment runs direct. A segment whose capture fails GR_MAX_FAIL times runs direct from then on,
 * and a key's stage with every segment direct is not active (the pipelined step then
 * interleaves its groups, as with graphs off).
 *
 * Megakernel segments (qwen4exp_cuda_megak.c, PN_QWEN4_MEGAK=1) use the same keys, segments and
 * log: per segment the mode is megakernel (recorded on the key's second pass, replayed after),
 * else graph, else direct. A table costs KB, so the tables are bounded by MK_BYTES (least
 * recently used keys' tables freed for a new one), not by the dies' free memory.
 *
 * Off: PN_QWEN4_GRAPH=0, PN_QWEN4_STEP_LEDGER_GPU=1, taps, G3 dumps, a rank pair without a
 * device link (host gathers), a layer without the grouped expert kernels (its fallback reads
 * the routing back), host-position QSA (no device-position kernels: Q4 KV, an older PTX), prefill.
 */
#ifdef USE_CUDA

#include "qwen4exp_cuda_internal.h"
#include "cuda/fc_megak.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct pn_qwen4exp_cuda pn_q4c;

#define GR_ENTRIES 24
#define GR_SEGS 16
#define GR_MAX_FAIL 3
#define GR_LOG 256                        /* pieces per segment (a stage's GDN run: ~6 per layer) */
#define GR_RESERVE ((size_t)64 << 20)     /* as the sequences' reserve: the driver's launch-time use */
#define MK_BYTES ((size_t)32 << 20)       /* every held megakernel table, all dies */

typedef struct {
    int kind, n;                          /* 0 = step, 1 = batched step; rows */
    int seq[PN_Q4C_MAX_SEQ];
    unsigned sparse;                      /* bit t: row t past the dense edge */
} gr_key;

typedef struct {
    int used;
    unsigned long long last;
    gr_key key;
    fc_graph *gr[PN_Q4C_MAX_STAGES][GR_SEGS];
    unsigned char warm[PN_Q4C_MAX_STAGES][GR_SEGS];   /* ran direct once under this key */
    unsigned char bad[PN_Q4C_MAX_STAGES][GR_SEGS];
    unsigned char nseg[PN_Q4C_MAX_STAGES];              /* segments in the key's last pass */
    fc_megak_tab *mk[PN_Q4C_MAX_STAGES][GR_SEGS];
    unsigned char mkbad[PN_Q4C_MAX_STAGES][GR_SEGS];    /* recordings that failed */
} gr_entry;

struct pn_q4c_graphs {
    int on, eligible;
    unsigned long long tick, captures, replays, fails;
    fc_event *fence[PN_Q4C_MAX_STAGES][2];   /* rank p's fence event (on rank p's die) */
    gr_entry e[GR_ENTRIES];
    gr_entry *cur[PN_Q4C_MAX_STAGES];     /* the group's entry on each stage, or NULL (direct) */
    int seg[PN_Q4C_MAX_STAGES];           /* the stage's next segment */
    int open;                             /* 0 none, 1 capturing, 2 replayed, 3 direct, 4 recording */
    int open_stage;                       /* the open segment's stage */
    int n_log;                            /* the capturing segment's pieces, for a re-issue */
    size_t pre[2];                        /* the capturing stage's free bytes per rank at begin */
    size_t cost;                          /* the largest capture's device bytes on one die */
    size_t mk_bytes;                      /* every held megakernel table's device bytes */
    pn_q4c_piece_fn log_fn[GR_LOG];
    pn_q4c_piece_arg log_arg[GR_LOG];
};

static void entry_free(struct pn_q4c_graphs *G, gr_entry *e) {
    for (int s = 0; s < PN_Q4C_MAX_STAGES; s++)
        for (int k = 0; k < GR_SEGS; k++) {
            if (e->gr[s][k])
                fc_graph_free(e->gr[s][k]);
            if (e->mk[s][k]) {
                G->mk_bytes -= fc_megak_tab_bytes(e->mk[s][k]);
                fc_megak_tab_free(e->mk[s][k]);
            }
        }
    memset(e, 0, sizeof(*e));
}

int pn_q4c_gr_init(pn_q4c *g) {
    const char *env = getenv("PN_QWEN4_GRAPH");
    g->graphs = calloc(1, sizeof(*g->graphs));
    if (!g->graphs)
        return -1;
    const char *gl = getenv("PN_QWEN4_STEP_LEDGER_GPU");   /* its events would land in captures */
    int on = g->dpos && !g->taps && !pn_qwen4exp_idx_dump_on() &&
             !pn_qwen4exp_router_dump_on() && !(gl && gl[0] == '1');
    for (int s = 0; on && s < g->n_stage; s++)
        on = g->n_rank == 1 || g->peer[s];
    for (int p = 0; on && p < g->n_rank; p++)
        for (int il = 0; on && il < g->m->hp.n_layer; il++)
            on = g->layers[p][il].moe.grouped;
    for (int s = 0; on && g->n_rank == 2 && s < g->n_stage; s++)
        for (int p = 0; on && p < 2; p++)
            on = (g->graphs->fence[s][p] = fc_event_create_ctx(g->die[s][p].ctx)) != NULL;
    g->graphs->eligible = on;
    g->graphs->on = on && !(env && env[0] == '0');
    return pn_q4c_mk_init(g, on);
}

int pn_qwen4exp_cuda_set_graphs(pn_q4c *g, int on) {
    if (!g || !g->graphs)
        return 0;
    pn_q4c_gr_flush(g);
    g->graphs->on = on && g->graphs->eligible;
    return g->graphs->on;
}

void pn_qwen4exp_cuda_graph_stats(const pn_q4c *g, unsigned long long *captures,
                                  unsigned long long *replays, unsigned long long *fails) {
    pn_q4c_gr_stats(g, captures, replays, fails);
}

size_t pn_qwen4exp_cuda_graph_cost(const pn_q4c *g) {
    return g && g->graphs ? g->graphs->cost : 0;
}

void pn_q4c_gr_flush(pn_q4c *g) {
    if (!g || !g->graphs)
        return;
    for (int i = 0; i < GR_ENTRIES; i++)
        entry_free(g->graphs, &g->graphs->e[i]);
    memset(g->graphs->cur, 0, sizeof(g->graphs->cur));
}

void pn_q4c_gr_free(pn_q4c *g) {
    if (!g || !g->graphs)
        return;
    pn_q4c_gr_flush(g);
    pn_q4c_mk_free(g);
    for (int s = 0; s < PN_Q4C_MAX_STAGES; s++)
        for (int p = 0; p < 2; p++)
            if (g->graphs->fence[s][p])
                fc_event_free(g->graphs->fence[s][p]);
    free(g->graphs);
    g->graphs = NULL;
}

static int key_eq(const gr_key *a, const gr_key *b) {
    if (a->kind != b->kind || a->n != b->n || a->sparse != b->sparse)
        return 0;
    return memcmp(a->seq, b->seq, (size_t)a->n * sizeof(int)) == 0;
}

/* 1 when entry e is some stage's current entry (in use by this call). */
static int entry_current(const struct pn_q4c_graphs *G, const gr_entry *e) {
    for (int s = 0; s < PN_Q4C_MAX_STAGES; s++)
        if (G->cur[s] == e)
            return 1;
    return 0;
}

/* The entry of key k: found, or a free / least recently used one taken over (never another
 * stage's current one). */
static gr_entry *entry_of(struct pn_q4c_graphs *G, const gr_key *k) {
    gr_entry *lru = NULL;
    for (int i = 0; i < GR_ENTRIES; i++) {
        gr_entry *e = &G->e[i];
        if (e->used && key_eq(&e->key, k))
            return e;
        if (entry_current(G, e))
            continue;
        if (!lru || !e->used || (lru->used && e->last < lru->last))
            lru = e;
    }
    entry_free(G, lru);
    lru->used = 1;
    lru->key = *k;
    return lru;
}

/* 1 when every segment of e's stage s runs direct (its recordings and captures failed
 * GR_MAX_FAIL times, or that mode is off). */
static int stage_direct(const pn_q4c *g, const gr_entry *e, int s) {
    if (!e->nseg[s])
        return 0;
    const int mk = pn_q4c_mk_on(g);
    for (int k = 0; k < e->nseg[s] && k < GR_SEGS - 1; k++)
        if ((mk && e->mkbad[s][k] < GR_MAX_FAIL) || (g->graphs->on && e->bad[s][k] < GR_MAX_FAIL))
            return 0;
    return 1;
}

void pn_q4c_gr_pass_begin(pn_q4c *g, const int *seqs, int n, int s0, int s1) {
    struct pn_q4c_graphs *G = g->graphs;
    if (!G)
        return;
    G->open = 0;
    for (int s = s0; s < s1; s++) {
        G->cur[s] = NULL;
        G->seg[s] = 0;
    }
    if (!(G->on || pn_q4c_mk_on(g)) || n < 1 || n > PN_Q4C_MAX_SEQ || (!seqs && n != 1) || s0 >= s1)
        return;
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const int cr = hp->compress_ratio, budget = hp->idx_top_k / cr;
    gr_key k;
    memset(&k, 0, sizeof(k));
    k.kind = seqs ? 1 : 0;
    k.n = n;
    for (int t = 0; t < n; t++) {
        const pn_q4c_seq *q = seqs ? &g->seq[seqs[t]] : g->sq;
        k.seq[t] = (int)(q - g->seq);
        if ((q->n + 1) / cr > budget)
            k.sparse |= 1u << t;
    }
    gr_entry *e = entry_of(G, &k);
    e->last = ++G->tick;
    for (int s = s0; s < s1; s++)
        if (!stage_direct(g, e, s))
            G->cur[s] = e;
}

void pn_q4c_gr_pass_end(pn_q4c *g) {
    struct pn_q4c_graphs *G = g ? g->graphs : NULL;
    if (!G)
        return;
    for (int s = 0; s < PN_Q4C_MAX_STAGES; s++)   /* a whole pass: the stage's segment count */
        if (G->cur[s])
            G->cur[s]->nseg[s] = (unsigned char)G->seg[s];
    G->open = 0;
    memset(G->cur, 0, sizeof(G->cur));
}

/* Stage s's fence from rank `from` to rank `to`: to's stream waits for from's work so far. */
static int fence(pn_q4c *g, int s, int from, int to) {
    struct pn_q4c_graphs *G = g->graphs;
    if (g->n_rank == 1)
        return 0;
    return fc_event_record_ctx(g->die[s][from].ctx, G->fence[s][from]) == 0 &&
                   fc_event_wait_ctx(g->die[s][to].ctx, G->fence[s][from]) == 0
               ? 0
               : -1;
}

/* Free bytes of stage s's dies, per rank. 0 or -1. */
static int stage_free(pn_q4c *g, int s, size_t fr[2]) {
    fr[0] = fr[1] = (size_t)-1;
    for (int p = 0; p < g->n_rank; p++) {
        size_t total = 0;
        if (fc_mem_info_ctx(g->die[s][p].ctx, &fr[p], &total) != 0)
            return -1;
    }
    return 0;
}

static int entry_has_graphs(const gr_entry *e) {
    for (int s = 0; s < PN_Q4C_MAX_STAGES; s++)
        for (int k = 0; k < GR_SEGS; k++)
            if (e->gr[s][k])
                return 1;
    return 0;
}

/* Room for a capture on stage s: both dies keep GR_RESERVE past the largest capture so far,
 * the least recently used keys' graphs (no stage's current key) freed for it. Leaves the free
 * bytes in G->pre. 1 or 0. */
static int capture_room(pn_q4c *g, int s) {
    struct pn_q4c_graphs *G = g->graphs;
    for (;;) {
        if (stage_free(g, s, G->pre) != 0)
            return 0;
        const size_t need = GR_RESERVE + G->cost;
        if (G->pre[0] >= need && G->pre[1] >= need)
            return 1;
        gr_entry *lru = NULL;
        for (int i = 0; i < GR_ENTRIES; i++) {
            gr_entry *x = &G->e[i];
            if (x->used && !entry_current(G, x) && entry_has_graphs(x) && (!lru || x->last < lru->last))
                lru = x;
        }
        if (!lru)
            return 0;
        entry_free(G, lru);
    }
}

static size_t entry_mk_bytes(const gr_entry *e) {
    size_t b = 0;
    for (int s = 0; s < PN_Q4C_MAX_STAGES; s++)
        for (int k = 0; k < GR_SEGS; k++)
            b += e->mk[s][k] ? fc_megak_tab_bytes(e->mk[s][k]) : 0;
    return b;
}

/* Keep the held tables under MK_BYTES: the least recently used keys' (no stage's current key)
 * freed until under it, or none left to free. */
static void mk_room(struct pn_q4c_graphs *G) {
    while (G->mk_bytes > MK_BYTES) {
        gr_entry *lru = NULL;
        for (int i = 0; i < GR_ENTRIES; i++) {
            gr_entry *x = &G->e[i];
            if (x->used && !entry_current(G, x) && entry_mk_bytes(x) && (!lru || x->last < lru->last))
                lru = x;
        }
        if (!lru)
            return;
        entry_free(G, lru);
    }
}

void pn_q4c_gr_mk_tables(const pn_q4c *g, pn_qwen4exp_megak_stats *out) {
    const struct pn_q4c_graphs *G = g ? g->graphs : NULL;
    for (int i = 0; G && i < GR_ENTRIES; i++)
        for (int s = 0; s < PN_Q4C_MAX_STAGES; s++)
            for (int k = 0; k < GR_SEGS; k++) {
                const fc_megak_tab *t = G->e[i].mk[s][k];
                if (!t)
                    continue;
                out->tables++;
                out->bytes += fc_megak_tab_bytes(t);
                out->ops += fc_megak_tab_ops(t);
                out->barriers += fc_megak_tab_barriers(t);
                out->launches += fc_megak_tab_launches(t);
                out->runs += fc_megak_tab_runs(t);
            }
}

/* Launch stage s's segment graph on rank 0's stream, fenced on both sides by rank 1's. */
static int launch(pn_q4c *g, int s, fc_graph *gr) {
    return fence(g, s, 1, 0) != 0 || fc_graph_launch(gr) != 0 || fence(g, s, 0, 1) != 0 ? -1 : 0;
}

/* Replay stage s's segment k table: through its graph when graph_items has captured one (or
 * captures it now, room allowing: the graph is launched as any segment graph), else directly. */
static int mk_replay(pn_q4c *g, int s, gr_entry *e, int k) {
    struct pn_q4c_graphs *G = g->graphs;
    if (e->gr[s][k]) {
        pn_q4c_mk_count_replay(g);
        return launch(g, s, e->gr[s][k]);
    }
    if (!pn_q4c_mk_graph_items(g) || !G->on || e->bad[s][k] >= GR_MAX_FAIL || !capture_room(g, s))
        return pn_q4c_mk_launch(g, e->mk[s][k]);
    if (fc_graph_begin_ctx(g->die[s][0].ctx) != 0)
        return pn_q4c_mk_launch(g, e->mk[s][k]);
    fc_graph *gr = NULL;
    if (fence(g, s, 0, 1) == 0 && fc_megak_launch(e->mk[s][k]) == 0 && fence(g, s, 1, 0) == 0)
        gr = fc_graph_end_ctx(g->die[s][0].ctx);
    else
        fc_graph_free(fc_graph_end_ctx(g->die[s][0].ctx));
    size_t post[2];
    if (gr && stage_free(g, s, post) == 0)
        for (int p = 0; p < g->n_rank; p++)
            if (G->pre[p] > post[p] && G->pre[p] - post[p] > G->cost)
                G->cost = G->pre[p] - post[p];
    if (!gr) {   /* nothing ran: the table replays directly */
        G->fails++;
        if (e->bad[s][k] < 255)
            e->bad[s][k]++;
        return pn_q4c_mk_launch(g, e->mk[s][k]);
    }
    e->gr[s][k] = gr;
    G->captures++;
    pn_q4c_mk_count_replay(g);
    return launch(g, s, gr);
}

/* End the open segment of stage s: a capture becomes its graph and it runs; a failed capture
 * ran nothing, so its pieces are issued direct from the log. 0 or -1. */
int pn_q4c_gr_break(pn_q4c *g, int s) {
    struct pn_q4c_graphs *G = g->graphs;
    if (!G || !G->cur[s] || !G->open || G->open_stage != s)
        return 0;
    const int k = G->seg[s], was = G->open;
    gr_entry *e = G->cur[s];
    G->open = 0;
    if (G->seg[s] + 1 < GR_SEGS)
        G->seg[s]++;
    if (was == 4) {   /* a recording becomes the segment's table and it runs */
        fc_megak_tab *t = pn_q4c_mk_end(g);
        if (t) {
            e->mk[s][k] = t;
            G->mk_bytes += fc_megak_tab_bytes(t);
            return pn_q4c_mk_launch(g, t);
        }
        if (e->mkbad[s][k] < 255)
            e->mkbad[s][k]++;
        fprintf(stderr, "qwen4exp cuda megakernel: stage %d segment %d not recordable (%d rows, "
                "try %d; FC_MEGAK_VERBOSE=1 says why)\n", s, k, e->key.n, e->mkbad[s][k]);
        int rc = 0;
        for (int i = 0; i < G->n_log && rc == 0; i++)
            rc = G->log_fn[i](g, &G->log_arg[i]);
        return rc;
    }
    if (was != 1)
        return 0;
    const int joined = fence(g, s, 1, 0) == 0;   /* rank 1 rejoins rank 0's capture */
    fc_graph *gr = fc_graph_end_ctx(g->die[s][0].ctx);
    size_t post[2];
    const int measured = stage_free(g, s, post) == 0;
    if (joined && gr) {
        for (int p = 0; measured && p < g->n_rank; p++)
            if (G->pre[p] > post[p] && G->pre[p] - post[p] > G->cost)
                G->cost = G->pre[p] - post[p];
        e->gr[s][k] = gr;
        G->captures++;
        return launch(g, s, gr);
    }
    if (gr)
        fc_graph_free(gr);
    G->fails++;
    if (e->bad[s][k] < 255)
        e->bad[s][k]++;
    fprintf(stderr, "qwen4exp cuda graphs: stage %d segment %d capture failed (%d rows, try %d; "
            "%zu / %zu MiB free, largest capture %zu MiB)\n", s, k, e->key.n, e->bad[s][k],
            measured ? post[0] >> 20 : 0, measured && g->n_rank > 1 ? post[1] >> 20 : 0, G->cost >> 20);
    int rc = 0;
    for (int i = 0; i < G->n_log && rc == 0; i++)
        rc = G->log_fn[i](g, &G->log_arg[i]);
    return rc;
}

void pn_q4c_gr_abort(pn_q4c *g) {
    struct pn_q4c_graphs *G = g ? g->graphs : NULL;
    if (!G)
        return;
    if (G->open == 1) {
        fence(g, G->open_stage, 1, 0);
        fc_graph_free(fc_graph_end_ctx(g->die[G->open_stage][0].ctx));
    }
    if (G->open == 4)
        fc_megak_tab_free(fc_megak_record_end_set());
    G->open = 0;   /* as pn_q4c_gr_pass_end, without the segment counts of a part pass */
    memset(G->cur, 0, sizeof(G->cur));
}

int pn_q4c_gr_active(const pn_q4c *g, int s) { return g->graphs && g->graphs->cur[s]; }

/* Open stage s's next segment: replay its table or graph (1), or record / capture it or run
 * direct (0). */
static int seg_open(pn_q4c *g, int s) {
    struct pn_q4c_graphs *G = g->graphs;
    gr_entry *e = G->cur[s];
    const int k = G->seg[s];
    G->open_stage = s;
    G->n_log = 0;
    if (e->mk[s][k] && pn_q4c_mk_on(g)) {
        if (mk_replay(g, s, e, k) != 0)
            return -1;
        G->open = 2;
        return 1;
    }
    if (e->gr[s][k] && G->on) {
        if (launch(g, s, e->gr[s][k]) != 0)
            return -1;
        G->replays++;
        G->open = 2;
        return 1;
    }
    G->open = 3;
    if (!e->warm[s][k]) {   /* the first pass of the key runs direct: lazy buffers exist after it */
        e->warm[s][k] = 1;
        return 0;
    }
    if (k == GR_SEGS - 1)
        return 0;
    if (pn_q4c_mk_on(g) && e->mkbad[s][k] < GR_MAX_FAIL) {
        mk_room(G);
        if (pn_q4c_mk_begin(g, s) == 0) {
            G->open = 4;
            return 0;
        }
        e->mkbad[s][k] = GR_MAX_FAIL;
    }
    if (!G->on || e->bad[s][k] >= GR_MAX_FAIL)
        return 0;
    if (!capture_room(g, s)) {   /* this key's segment runs direct */
        e->bad[s][k] = GR_MAX_FAIL;
        fprintf(stderr, "qwen4exp cuda graphs: stage %d segment %d direct (%d rows): %zu / %zu MiB "
                "free, a capture needs %zu\n", s, k, e->key.n, G->pre[0] >> 20,
                g->n_rank > 1 ? G->pre[1] >> 20 : 0, (GR_RESERVE + G->cost) >> 20);
        return 0;
    }
    if (fc_graph_begin_ctx(g->die[s][0].ctx) != 0)
        return 0;
    if (fence(g, s, 0, 1) != 0) {   /* rank 1 joins the capture */
        fc_graph_free(fc_graph_end_ctx(g->die[s][0].ctx));
        return 0;
    }
    G->open = 1;
    return 0;
}

/* Every mode counts the segment's pieces, so a segment cut at GR_LOG pieces is cut at the same
 * piece in every pass of the key. */
int pn_q4c_gr_piece(pn_q4c *g, int s, pn_q4c_piece_fn fn, const pn_q4c_piece_arg *a) {
    struct pn_q4c_graphs *G = g->graphs;
    if (!G || !G->cur[s])
        return fn(g, a);
    if (G->open && G->open_stage != s) {   /* cut points must not depend on issue order */
        fprintf(stderr, "qwen4exp cuda graphs: stage %d piece while stage %d's segment is open\n",
                s, G->open_stage);
        return -1;
    }
    if (G->open && G->n_log == GR_LOG && pn_q4c_gr_break(g, s) != 0)
        return -1;
    if (!G->open && seg_open(g, s) < 0)
        return -1;
    if (G->open == 1 || G->open == 4) {
        G->log_fn[G->n_log] = fn;
        G->log_arg[G->n_log] = *a;
    }
    G->n_log++;
    return G->open == 2 ? 0 : fn(g, a);
}

void pn_q4c_gr_stats(const pn_q4c *g, unsigned long long *captures, unsigned long long *replays,
                     unsigned long long *fails) {
    const struct pn_q4c_graphs *G = g ? g->graphs : NULL;
    *captures = G ? G->captures : 0;
    *replays = G ? G->replays : 0;
    *fails = G ? G->fails : 0;
}

#endif /* USE_CUDA */
