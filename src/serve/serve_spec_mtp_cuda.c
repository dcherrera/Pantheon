/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file serve_spec_mtp_cuda.c
 * @brief Implementation of the serve's CUDA MTP cycle (serve_spec_mtp_cuda.h).
 *
 * @status complete
 * @issues None
 * @todo None
 */
#include "serve_spec_mtp_cuda.h"

#ifdef USE_CUDA

#include "../core/engine.h"
#include "../core/spec_mtp.h"
#include "../core/spec_mtp_step.h"
#include "../models/bonsai.h"
#include "../models/qwen35moe.h"
#include "../models/qwen4exp_serve.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

double sg_mtp_cuda_now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static int mtp_cuda_dmax(void)
{
    static int v = -1;
    if (v < 0) {
        const char *env = getenv("QWEN35_MTP_DMAX");
        v = env ? atoi(env) : PN_SPEC_DEPTH_MAX;
        if (v < 0) v = 0;
        if (v > PN_SPEC_DEPTH_MAX) v = PN_SPEC_DEPTH_MAX;
    }
    return v;
}

bool sg_qwen35_cuda_forward(const pn_model *model)
{
    return model && (model->forward == pn_qwen35moe_forward_cuda ||
                     model->forward == pn_bonsai_forward_cuda);
}

bool sg_mtp_cuda_available(pn_model *model)
{
    return (sg_qwen35_cuda_forward(model) && pn_qwen35moe_mtp_ready(model)) ||
           pn_qwen4exp_mtp_ready(model);
}

/* Qwen4: a verify carries at most 4 rows (the seed + 3 drafts; the indexer's raw ring of 4). */
#define Q4_DMAX 3

/* PN_Q4_MTP_PRIORS (default on; "0" = the qwen35 priors scaled by the running ratio): the
 * controller prices a Qwen4 cycle with Qwen4's own measured verify / plain / draft costs. */
static bool q4_own_priors_on(void)
{
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("PN_Q4_MTP_PRIORS");
        v = !(e && atoi(e) == 0);
    }
    return v;
}

int sg_mtp_cuda_begin(sg_mtp_cuda *mtp, const pn_model *model, int max_recent)
{
    uint32_t *keep = mtp->recent;
    int keep_cap = mtp->recent_cap, need = max_recent > 0 ? max_recent : 1;

    memset(mtp, 0, sizeof(*mtp));
    if (keep && keep_cap >= need) {
        mtp->recent = keep;
        mtp->recent_cap = keep_cap;
    } else {
        free(keep);
        mtp->recent = malloc((size_t)need * sizeof(uint32_t));
        mtp->recent_cap = mtp->recent ? need : 0;
    }
    if (!mtp->recent)
        return -1;
    mtp->max_recent = max_recent;
    mtp->model = model;
    const int dmax = mtp_cuda_dmax();
    pn_spec_depth_init(&mtp->depth, pn_qwen4exp_owns_state(model) && dmax > Q4_DMAX ? Q4_DMAX : dmax);
    if (pn_qwen35moe_dense_ffn(model))
        pn_spec_depth_dense_priors(&mtp->depth);
    else if (pn_qwen4exp_owns_state(model) && q4_own_priors_on())
        pn_spec_depth_qwen4_priors(&mtp->depth);
    return 0;
}

typedef struct {
    sg_mtp_cuda *mtp;
    int pos;
} mtp_cuda_more_ctx;

/* The controller's per-draft continue decision from the head's confidence. */
static int mtp_cuda_more(void *ctx, int drafted, float conf)
{
    mtp_cuda_more_ctx *m = (mtp_cuda_more_ctx *)ctx;
    if (drafted >= 1 && drafted <= PN_SPEC_DEPTH_MAX)
        m->mtp->confs[drafted - 1] = conf;
    return pn_spec_depth_more(&m->mtp->depth, m->pos, drafted, m->mtp->confs);
}

/* PN_Q4_MTP_CUT (default on; "0" = off): a Qwen4 cycle stops drafting where the controller's
 * confidence model says a deeper draft does not pay (mtp_cuda_more), as qwen35's does. */
static bool q4_cut_on(void)
{
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("PN_Q4_MTP_CUT");
        v = !(e && atoi(e) == 0);
    }
    return v;
}

/* Up to d drafts after `seed`, cut before the first stop token. Returns the count (0 when
 * the head could not draft: the cycle is then a one-row verify). A sampled request's drafts
 * are coupled to the uniforms their rows will draw with (spec_mtp_couple.h); the window row
 * 0 draws under is recent[0..n_recent). */
static int mtp_cuda_drafts(sg_mtp_cuda *mtp, pn_model *model, pn_state *state, uint32_t seed,
                           int d, int eos_id, int im_end, uint32_t *drafts,
                           pn_sampling_params *params, const uint32_t *recent, int n_recent)
{
    mtp_cuda_more_ctx more = { .mtp = mtp, .pos = state->pos };
    double t0 = sg_mtp_cuda_now_ms();
    if (pn_qwen4exp_owns_state(model)) {   /* Qwen4: as qwen35, coupled and confidence-cut */
        /* the verify draws full rows (q4_spec_step): the plain step's top-k refill is not in them */
        int (*dense)(void *, float *, int) = params ? params->dense_row : NULL;
        if (params)
            params->dense_row = NULL;
        const bool coupled = pn_mtp_couple_begin(&mtp->couple, params, recent, n_recent,
                                                 mtp->max_recent, model->config.n_vocab, d);
        if (params)
            params->dense_row = dense;
        const bool pick = coupled || pn_mtp_couple_probe_on();
        const int n = pn_qwen4exp_mtp_draft_pick(model, state, seed, d, drafts, mtp->confs,
                                                 q4_cut_on() ? mtp_cuda_more : NULL, &more,
                                                 pick ? pn_mtp_couple_pick : NULL,
                                                 pick ? &mtp->couple : NULL);
        if (n < 1) {
            mtp->draft_failures++;
            return 0;
        }
        mtp->ms_draft += sg_mtp_cuda_now_ms() - t0;
        pn_spec_depth_observe_draft(&mtp->depth, n, sg_mtp_cuda_now_ms() - t0);
        for (int i = 0; i < n; i++)
            if ((int)drafts[i] == eos_id || (int)drafts[i] == im_end)
                return i;
        return n;
    }
    bool coupled = pn_mtp_couple_begin(&mtp->couple, params, recent, n_recent, mtp->max_recent,
                                       model->config.n_vocab, d);
    bool pick = coupled || pn_mtp_couple_probe_on();
    int nd = pn_qwen35moe_mtp_draft_pick(model, state, seed, d, drafts, mtp->confs,
                                         mtp_cuda_more, &more,
                                         pick ? pn_mtp_couple_pick : NULL,
                                         pick ? &mtp->couple : NULL);

    if (nd < 1) {
        mtp->draft_failures++;
        return 0;
    }
    mtp->ms_draft += sg_mtp_cuda_now_ms() - t0;
    pn_spec_depth_observe_draft(&mtp->depth, nd, sg_mtp_cuda_now_ms() - t0);
    for (int i = 0; i < nd; i++)
        if ((int)drafts[i] == eos_id || (int)drafts[i] == im_end)
            return i;
    return nd;
}

int sg_mtp_cuda_choose(sg_mtp_cuda *mtp, int pos, int cap)
{
    int d = pn_spec_depth_choose(&mtp->depth, pos);

    if (d > cap)
        d = cap > 0 ? cap : 0;
    return d;
}

/* PN_MTP_RED=1 (gates only): a Qwen4 cycle keeps every draft without the compare, so the stream must
 * differ from plain decode wherever a draft was wrong. */
static int q4_red_accept(void)
{
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("PN_MTP_RED");
        v = e && strcmp(e, "1") == 0;
    }
    return v;
}

/* PN_Q4_VERIFY_RED=topk (gates only): the verify keeps top-k rows and the draws the plain step's
 * refill, which reads the sequence's last row for every row (the bug the full rows prevent). */
static int q4_red_topk(void)
{
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("PN_Q4_VERIFY_RED");
        v = e && strcmp(e, "topk") == 0;
    }
    return v;
}

typedef struct {
    const float *rows;
    int n_vocab;
} q4_rows;

/* pn_mtp_row_fetch_fn over a Qwen4 verify's rows. */
static int q4_fetch_row(void *ctx, int row, float *out)
{
    const q4_rows *r = (const q4_rows *)ctx;
    memcpy(out, r->rows + (size_t)row * (size_t)r->n_vocab, (size_t)r->n_vocab * sizeof(float));
    return 0;
}

/* One Qwen4 cycle's verify, draws and commit (the qwen35 contract, spec_mtp_step.h): [seed, drafts]
 * verified in one pass, each row drawn exactly as the plain decode draws a Qwen4 row (the full row
 * through pn_sample_next_token with the request's sampler, RNG and repeat window; under a tool
 * grammar through pn_mtp_draw_rows_grammar_short, dense), the drafts kept up to the first that
 * differs from its row's draw, the seed + kept drafts committed. Returns the emitted count, or -1. */
/* The k largest of a full row, descending, ties by ascending id (the probe's p). */
static int q4_row_top(const float *row, int n_vocab, int k, int *ids, float *vals)
{
    int m = 0;
    for (int v = 0; v < n_vocab; v++) {
        if (m == k && !(row[v] > vals[k - 1]))
            continue;
        int j = m < k ? m++ : k - 1;
        while (j > 0 && row[v] > vals[j - 1]) {
            ids[j] = ids[j - 1];
            vals[j] = vals[j - 1];
            j--;
        }
        ids[j] = v;
        vals[j] = row[v];
    }
    return m;
}

static int q4_spec_step(pn_model *model, pn_state *state, uint32_t seed, const uint32_t *drafts,
                        int nd, uint32_t *emit, pn_sampling_params *params, uint32_t *recent,
                        int *n_recent, int repeat_window, const pn_mtp_couple *couple,
                        pn_cuda_spec_step_stats *stats)
{
    uint32_t toks[Q4_DMAX + 1];
    float *rows = NULL;
    const int n_vocab = model->config.n_vocab;
    if (nd > Q4_DMAX)
        nd = Q4_DMAX;
    toks[0] = seed;
    for (int i = 0; i < nd; i++)
        toks[i + 1] = drafts[i];
    const double t0 = sg_mtp_cuda_now_ms();
    if (pn_qwen4exp_spec_verify(model, state, toks, nd + 1, &rows) != 0)
        return -1;
    const double t1 = sg_mtp_cuda_now_ms();
    int n_emit = 0, fetched = 0;
    /* the verify's rows are full rows: no top-k refill (the plain step armed one for its own row) */
    int (*dense)(void *, float *, int) = params->dense_row;
    void *dense_ctx = params->dense_ctx;
    if (!q4_red_topk()) {
        params->dense_row = NULL;
        params->dense_ctx = NULL;
    }
    if (params->tool_grammar) {
        float *row = malloc((size_t)n_vocab * sizeof(float));
        q4_rows ctx = { rows, n_vocab };
        n_emit = row ? pn_mtp_draw_rows_grammar_short(q4_fetch_row, &ctx, NULL, toks, nd, row, n_vocab,
                                                      params, recent, n_recent, repeat_window,
                                                      emit, &fetched)
                     : -1;
        free(row);
    } else {
        for (int r = 0; r <= nd; r++) {
            float *row = rows + (size_t)r * (size_t)n_vocab;
            int pi[64], pk = 0;   /* the probe's p: the row before the sampler touches it */
            float pv[64];
            if (r < nd && pn_mtp_couple_probe_on())
                pk = q4_row_top(row, n_vocab, 64, pi, pv);
            uint32_t tok = pn_sample_next_token(row, n_vocab, params, recent, *n_recent);
            if (pk > 0)   /* before the push: the window the row drew under */
                pn_mtp_couple_probe_row(couple, r, pi, pv, pk, recent, *n_recent,
                                        tok == toks[r + 1]);
            if (r < nd && q4_red_accept())
                tok = toks[r + 1];
            pn_mtp_recent_push(recent, n_recent, repeat_window, tok);
            emit[n_emit++] = tok;
            if (r == nd || tok != toks[r + 1])
                break;
        }
    }
    params->dense_row = dense;
    params->dense_ctx = dense_ctx;
    if (n_emit < 1) {   /* the request errors out; the seed's row is a plain step's, keep it so the
                         * verify does not hold every other call on the model */
        (void)pn_qwen4exp_spec_commit(model, state, 1);
        return -1;
    }
    const double t2 = sg_mtp_cuda_now_ms();
    if (pn_qwen4exp_spec_commit(model, state, n_emit) != 0)
        return -1;
    if (stats) {
        stats->rows_drawn += n_emit;
        stats->rows_fetched += fetched;
        stats->ms_forward += t1 - t0;
        stats->ms_draw += t2 - t1;
        stats->ms_commit += sg_mtp_cuda_now_ms() - t2;
    }
    return n_emit;
}

int sg_mtp_cuda_cycle(sg_mtp_cuda *mtp, pn_model *model, pn_state *state, uint32_t seed,
                      int depth, int cap, int eos_id, int im_end, sg_mtp_cut_fn cut,
                      void *cut_ctx, pn_sampling_params *params, const uint32_t *recent,
                      int n_recent, uint32_t *emit)
{
    uint32_t drafts[PN_SPEC_DEPTH_MAX];
    const int pos = state->pos;
    int d = depth >= 0 ? (depth < cap ? depth : (cap > 0 ? cap : 0))
                       : sg_mtp_cuda_choose(mtp, pos, cap), nd = 0;

    if (n_recent > mtp->max_recent)
        n_recent = mtp->max_recent;
    if (recent != mtp->recent)
        memcpy(mtp->recent, recent, (size_t)n_recent * sizeof(uint32_t));
    mtp->couple.n_drafts = 0;
    /* Prompt lookup: up to 4 drafts (the verify's 5 rows) copied from a recurring suffix. */
    uint32_t looked[PN_SPEC_DEPTH_MAX];
    const int lcap = cap < PN_SPEC_DEPTH_MAX ? cap : PN_SPEC_DEPTH_MAX;
    int nl = mtp->lookup && lcap > 0 ? sg_spec_lookup_draft(mtp->lookup, lcap, looked) : 0;
    bool looked_up = false;
    if (nl > 0 && mtp->lookup->mode == 1) {
        memcpy(drafts, looked, (size_t)nl * sizeof(*drafts));
        nd = nl;
        looked_up = true;
    } else {
        if (d > 0)
            nd = mtp_cuda_drafts(mtp, model, state, seed, d, eos_id, im_end, drafts, params,
                                 mtp->recent, n_recent);
        if (nl > 0 && nd >= 1 && sg_spec_lookup_agrees(mtp->lookup, looked[0], drafts[0])) {
            memcpy(drafts, looked, (size_t)nl * sizeof(*drafts));
            nd = nl;
            looked_up = true;
            mtp->couple.n_drafts = 1;   /* only draft 0 is the head's (the probe) */
        }
    }
    if (looked_up)
        for (int i = 0; i < nd; i++)
            if ((int)drafts[i] == eos_id || (int)drafts[i] == im_end) {
                nd = i;
                break;
            }
    if (nd > 0 && cut) {
        int keep = cut(cut_ctx, drafts, nd);
        mtp->grammar_cuts += keep < nd;
        nd = keep < nd ? (keep > 0 ? keep : 0) : nd;
    }
    double t0 = sg_mtp_cuda_now_ms();
    int ne = pn_qwen4exp_owns_state(model)
                 ? q4_spec_step(model, state, seed, drafts, nd, emit, params, mtp->recent,
                                &n_recent, mtp->max_recent, &mtp->couple, &mtp->step)
                 : pn_qwen35moe_cuda_spec_step_ex(model, state, seed, drafts, nd, emit, params,
                                                  mtp->recent, &n_recent, mtp->max_recent,
                                                  &mtp->couple, &mtp->step);
    if (ne < 1)
        return -1;
    const double verify_ms = sg_mtp_cuda_now_ms() - t0;
    mtp->ms_verify += verify_ms;
    pn_spec_depth_observe_verify(&mtp->depth, nd + 1, pos, verify_ms);
    if (looked_up) {
        /* The head's acceptance stays the head's: a lookup cycle books only its own. */
        sg_spec_lookup_report(mtp->lookup, nd, ne - 1);
        mtp->lookup_cycles++;
        mtp->lookup_drafted += nd;
        mtp->lookup_accepted += ne - 1;
    } else if (nd > 0) {
        pn_spec_depth_observe_accept(&mtp->depth, nd, ne - 1, mtp->confs);
    }
    mtp->cycles++;
    mtp->drafted += nd;
    mtp->accepted += ne - 1;
    mtp->depth_hist[nd]++;
    return ne;
}

void sg_mtp_cuda_report(const sg_mtp_cuda *mtp, int generated)
{
    if (mtp->model && pn_qwen4exp_mtp_ready(mtp->model)) {
        /* since the last report: one seat's prefill + decode (the begin comes after the prefill) */
        static long rows0, passes0, skipped0;
        static double ms0;
        long rows, passes, skipped;
        double ms;
        pn_qwen4exp_mtp_hist_stats(mtp->model, &rows, &passes, &skipped, &ms);
        fprintf(stderr, "[spec] mtp-cuda history: rows %ld in %ld passes, %.1f ms, prompt rows "
                        "skipped by the window %ld (since the last report)\n", rows - rows0,
                passes - passes0, ms - ms0, skipped - skipped0);
        rows0 = rows, passes0 = passes, skipped0 = skipped, ms0 = ms;
    }
    if (mtp->cycles == 0) {
        if (mtp->plain_steps)
            fprintf(stderr, "[spec] mtp-cuda request: 0 cycles, plain steps %ld at %.1f ms, "
                            "generated %d\n", mtp->plain_steps,
                    mtp->ms_plain / mtp->plain_steps, generated);
        return;
    }
    fprintf(stderr, "[spec] mtp-cuda request: %ld cycles, %ld drafts, %ld accepted (%.3f), "
                    "%.2f tokens a cycle, depth hist %ld/%ld/%ld/%ld/%ld, draft failures %ld, "
                    "grammar cuts %ld, generated %d, ms/cycle draft %.1f verify %.1f bind %.1f "
                    "cycle %.1f, plain steps %ld at %.1f ms (%ld unfed)\n",
            mtp->cycles, mtp->drafted, mtp->accepted,
            mtp->drafted ? (double)mtp->accepted / (double)mtp->drafted : 0.0,
            (double)(mtp->cycles + mtp->accepted) / (double)mtp->cycles, mtp->depth_hist[0],
            mtp->depth_hist[1], mtp->depth_hist[2], mtp->depth_hist[3], mtp->depth_hist[4],
            mtp->draft_failures, mtp->grammar_cuts, generated, mtp->ms_draft / mtp->cycles,
            mtp->ms_verify / mtp->cycles, mtp->ms_bind / mtp->cycles,
            mtp->ms_cycle / mtp->cycles, mtp->plain_steps,
            mtp->plain_steps ? mtp->ms_plain / mtp->plain_steps : 0.0,
            mtp->plain_feed_misses);
    if (mtp->grammar_rows)
        fprintf(stderr, "[spec] mtp-cuda grammar draw: rows %ld, masked %ld\n",
                mtp->grammar_rows, mtp->grammar_masked);
    fprintf(stderr, "[spec] mtp-cuda verify parts: %ld cycles, ms/cycle forward %.2f draw %.2f "
                    "commit %.2f, rows drawn %ld, dense rows fetched %ld, short cycles %ld\n",
            mtp->cycles, mtp->step.ms_forward / mtp->cycles, mtp->step.ms_draw / mtp->cycles,
            mtp->step.ms_commit / mtp->cycles, mtp->step.rows_drawn, mtp->step.rows_fetched,
            mtp->step.short_cycles);
    if (mtp->lookup_cycles)
        fprintf(stderr, "[spec] mtp-cuda lookup cycles %ld, drafted %ld, accepted %ld\n",
                mtp->lookup_cycles, mtp->lookup_drafted, mtp->lookup_accepted);
    if (mtp->couple.coupled_drafts)
        fprintf(stderr, "[spec] mtp-cuda coupled drafts %ld, argmax drafts %ld\n",
                mtp->couple.coupled_drafts, mtp->couple.argmax_drafts);
    if (pn_mtp_couple_probe_on())   /* the totals since load, after each request */
        pn_mtp_couple_probe_report();
}

void sg_mtp_cuda_end(sg_mtp_cuda *mtp)
{
    free(mtp->recent);
    mtp->recent = NULL;
    mtp->recent_cap = 0;
}

#endif /* USE_CUDA */
