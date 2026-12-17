/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_cuda_megak.c
 * @brief  Qwen4 K80 decode: a stage segment as one persistent megakernel per die (foundry
 *         fc_megak), the third segment mode beside direct launches and graphs.
 *
 * @status Lever (K80 decode). Off by default (PN_QWEN4_MEGAK=1 turns it on).
 * @issues One pass at a time per handle (the serve's model turn).
 * @todo   None
 *
 * WHY. A graph still pays the device's launch boundary between every two kernels of a
 * segment and costs ~40 MiB per key per die once instantiated; a recorded segment replayed in
 * one persistent kernel per die runs the same kernel bodies with a grid barrier between
 * dependent ops, and its op table costs KB per key.
 *
 * HOW. The segments, keys and cut points are the graph code's (qwen4exp_cuda_graph.c): a key's
 * first pass runs a segment direct, the second records it (fc_megak_record_begin_set over the
 * stage's ranks: each die gets its own table, the rank pair's exchanges stay their device
 * counters, now inside both dies' megakernels), later passes replay it. A segment that does not
 * record falls to a graph (when graphs are on), else direct. Recording runs nothing, so a failed
 * recording is re-issued direct from the segment's log, as a failed capture.
 *
 * Abort. Every wait inside the megakernel is bounded; a timeout sets the die's abort word and
 * the launch stops. Each replay copies the word to the host after its items, and every pass
 * polls it (no extra sync) before it succeeds: an abort fails the pass loudly (its rows are
 * broken, as any failed step), the dies' exchange counters are zeroed (the ranks may have
 * stopped at different counts), the handle runs without megakernels from then on, and it is
 * logged. A replay still running when its pass ends (the pipelined step's earlier stages) is
 * polled by the next pass after its hand-off sync, before that pass returns any row.
 *
 * Knobs (measured arms): PN_QWEN4_MEGAK_GRID (physical blocks; 0 = all resident),
 * PN_QWEN4_MEGAK_BARRIER (counter or flags), PN_QWEN4_MEGAK_GROUPS (0: a barrier after every
 * op; 1, default: the independent groups the issue code marks; 2: also the wider groups),
 * PN_QWEN4_MEGAK_GRAPH=1 (with graphs on: each table's replay captured once into a graph, which
 * then replays it: its megakernel runs and launch items as a few graph nodes, no host issue).
 */
#ifdef USE_CUDA

#include "qwen4exp_cuda_internal.h"
#include "cuda/fc_megak.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct pn_qwen4exp_cuda pn_q4c;

struct pn_q4c_megak {
    int on, eligible, checked, ok;
    pn_qwen4exp_megak_knobs k;
    unsigned long long records, replays, fails, aborts;
};

static int env_int(const char *name, int dflt) {
    const char *v = getenv(name);
    return v && v[0] ? atoi(v) : dflt;
}

int pn_q4c_mk_init(pn_q4c *g, int eligible) {
    g->megak = calloc(1, sizeof(*g->megak));
    if (!g->megak)
        return -1;
    struct pn_q4c_megak *M = g->megak;
    const char *bar = getenv("PN_QWEN4_MEGAK_BARRIER");
    M->eligible = eligible;
    M->k.groups = env_int("PN_QWEN4_MEGAK_GROUPS", 1);
    M->k.grid = env_int("PN_QWEN4_MEGAK_GRID", 0);
    M->k.barrier = bar && strcmp(bar, "flags") == 0 ? 1 : 0;
    M->k.graph_items = env_int("PN_QWEN4_MEGAK_GRAPH", 0);
    if (env_int("PN_QWEN4_MEGAK", 0) == 1)
        pn_qwen4exp_cuda_set_megak(g, 1);
    return 0;
}

void pn_q4c_mk_free(pn_q4c *g) {
    free(g->megak);
    g->megak = NULL;
}

/* The knobs as each die's launch config. */
static void mk_config(pn_q4c *g) {
    const pn_qwen4exp_megak_knobs *k = &g->megak->k;
    fc_megak_cfg c;
    memset(&c, 0, sizeof(c));
    c.grid = k->grid;
    c.barrier = k->barrier;
    c.device_epoch = k->graph_items;   /* a captured replay's epochs come from the device */
    if (k->red_timeout) {   /* a barrier waits for one block more than the grid: ~50 ms, abort */
        c.extra_arrivals = 1;
        c.spin_clocks = 43750000LL;
    }
    for (int s = 0; s < g->n_stage; s++)
        for (int p = 0; p < g->n_rank; p++)
            fc_megak_config_ctx(g->die[s][p].ctx, &c);
}

/* Every die of every stage can run the megakernel (loads its module the first time). */
static int mk_available(pn_q4c *g) {
    struct pn_q4c_megak *M = g->megak;
    if (M->checked)
        return M->ok;
    M->checked = 1;
    M->ok = 1;
    for (int s = 0; M->ok && s < g->n_stage; s++)
        for (int p = 0; M->ok && p < g->n_rank; p++)
            M->ok = fc_megak_available_ctx(g->die[s][p].ctx);
    if (M->ok)
        mk_config(g);
    if (!M->ok)
        fprintf(stderr, "qwen4exp cuda megakernel: unavailable on this layout's dies; off\n");
    return M->ok;
}

int pn_qwen4exp_cuda_set_megak(pn_q4c *g, int on) {
    if (!g || !g->megak)
        return 0;
    pn_q4c_gr_flush(g);
    struct pn_q4c_megak *M = g->megak;
    M->on = on && M->eligible && mk_available(g);
    return M->on;
}

void pn_qwen4exp_cuda_megak_set_knobs(pn_q4c *g, const pn_qwen4exp_megak_knobs *k) {
    if (!g || !g->megak)
        return;
    pn_q4c_gr_flush(g);
    g->megak->k = *k;
    if (g->megak->checked && g->megak->ok)
        mk_config(g);
}

void pn_qwen4exp_cuda_megak_get_knobs(const pn_q4c *g, pn_qwen4exp_megak_knobs *k) {
    memset(k, 0, sizeof(*k));
    if (g && g->megak)
        *k = g->megak->k;
}

int pn_q4c_mk_on(const pn_q4c *g) { return g->megak && g->megak->on; }

int pn_q4c_mk_begin(pn_q4c *g, int s) {
    fc_cuda_ctx *c[2] = { g->die[s][0].ctx, g->n_rank > 1 ? g->die[s][1].ctx : NULL };
    return fc_megak_record_begin_set(c, g->n_rank);
}

fc_megak_tab *pn_q4c_mk_end(pn_q4c *g) {
    fc_megak_tab *t = fc_megak_record_end_set();
    if (t)
        g->megak->records++;
    else
        g->megak->fails++;
    return t;
}

int pn_q4c_mk_launch(pn_q4c *g, fc_megak_tab *t) {
    if (fc_megak_launch(t) != 0) {   /* the pass fails; t is freed with the rest */
        fprintf(stderr, "qwen4exp cuda megakernel: replay refused or failed; the pass fails, "
                "megakernel off for this handle\n");
        pn_q4c_gr_flush(g);
        g->megak->on = 0;
        return -1;
    }
    g->megak->replays++;
    return 0;
}

int pn_q4c_mk_graph_items(const pn_q4c *g) { return pn_q4c_mk_on(g) && g->megak->k.graph_items; }

void pn_q4c_mk_count_replay(pn_q4c *g) { g->megak->replays++; }

int pn_q4c_mk_check(pn_q4c *g) {
    struct pn_q4c_megak *M = g ? g->megak : NULL;
    if (!M || !M->on)
        return 0;
    int bad = 0;
    for (int s = 0; s < g->n_stage; s++)
        for (int p = 0; p < g->n_rank; p++) {
            const int ab = fc_megak_poll(g->die[s][p].ctx);
            if (!ab)
                continue;
            fprintf(stderr, "qwen4exp cuda megakernel: stage %d rank %d aborted at op %d (a wait "
                    "timed out); the pass fails, megakernel off for this handle\n", s, p, ab - 1);
            bad = 1;
        }
    if (!bad)
        return 0;
    M->aborts++;
    pn_q4c_gr_flush(g);
    M->on = 0;
    if (pn_q4c_xchg_zero(g) != 0)   /* the other sequences go on direct / graphs */
        fprintf(stderr, "qwen4exp cuda megakernel: exchange counters not reset\n");
    return -1;
}

void pn_q4c_mk_group_begin(pn_q4c *g, fc_cuda_ctx *c, int level) {
    if (g->megak && g->megak->on && g->megak->k.groups >= level)
        fc_megak_group_begin(c);
}

void pn_q4c_mk_group_end(pn_q4c *g, fc_cuda_ctx *c) {
    if (g->megak && g->megak->on && g->megak->k.groups > 0)
        fc_megak_group_end(c);
}

void pn_qwen4exp_cuda_megak_stats(const pn_q4c *g, pn_qwen4exp_megak_stats *out) {
    memset(out, 0, sizeof(*out));
    const struct pn_q4c_megak *M = g ? g->megak : NULL;
    if (!M)
        return;
    out->records = M->records;
    out->replays = M->replays;
    out->fails = M->fails;
    out->aborts = M->aborts;
    pn_q4c_gr_mk_tables(g, out);
}

#endif /* USE_CUDA */
