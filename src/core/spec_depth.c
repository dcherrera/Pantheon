/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file spec_depth.c
 * @brief Implementation of the adaptive speculative draft depth (spec_depth.h).
 *
 * @status complete
 * @issues None
 * @todo None
 */
#include "spec_depth.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* K80 TP2 (dies 4-7, pinned 2505/875), verify attention through the decode slots call, per-die
 * CUDA graphs: bench_spec_verify_gate verify+commit of n rows = c + s * pos, the least-squares
 * line through 8k / 19k / 32k (within 1 ms of each). Verify+commit ms at 8k / 19k / 32k:
 * 27.2 / 29.8 / 32.9, 39.5 / 42.1 / 45.9, 53.1 / 60.2 / 69.2, 62.5 / 67.8 / 76.9, 72.2 / 81.3 /
 * 95.1. The third row costs more than the others (the n = 3 matvec shape). */
static const double k_verify_c[PN_SPEC_DEPTH_MAX + 2] = { 0.0, 25.27, 37.24, 47.64, 57.19,
                                                          64.00 };
static const double k_verify_s[PN_SPEC_DEPTH_MAX + 2] = { 0.0, 0.000233, 0.000261, 0.000655,
                                                          0.000588, 0.000936 };
/* The batched decode-slots step at K = 1 (the batched serve's D = 0), same runs:
 * 29.8 / 33.0 / 35.7 ms at 8k / 19k / 32k. */
static const double k_slots_c = 28.02, k_slots_s = 0.000239;
/* QWEN35_SPEC_REFIT=1: the same bench on main 70e1b0e4 + public foundry 74e392a6 (2026-11-26, dies
 * 4-7, pinned 2505/875; QWEN35_GATE_SLOTS_SHARED), the line through 8k / 14k / 32k. Verify+commit:
 * 26.0 / 28.4 / 32.3, 36.3 / 42.2 / 45.5, 46.4 / 50.8 / 63.4, 52.3 / 56.5 / 69.7, 64.6 / 71.1 /
 * 90.2 ms; decode-slots K = 1: 27.8 / 31.3 / 37.4; the single-session step 29.2 / 30.3 / 34.9.
 * Rows 3-5 now cost 6-10 ms less at 8k than the table above, which held the serve at D = 1. */
static const double k_refit_verify_c[PN_SPEC_DEPTH_MAX + 2] = { 0.0, 24.40, 35.26, 40.84, 46.39,
                                                                55.98 };
static const double k_refit_verify_s[PN_SPEC_DEPTH_MAX + 2] = { 0.0, 0.000246, 0.000328,
                                                                0.000686, 0.000708, 0.001042 };
static const double k_refit_slots_c = 25.19, k_refit_slots_s = 0.000377;
static const double k_refit_plain_c = 27.13, k_refit_plain_s = 0.000236;
/* Gate 1, temp 0.7, the 9 prompts measured at every depth: per-position acceptance
 * 0.80 / 0.63 / 0.50 / 0.42 -> conditional 0.80, 0.79, 0.79, 0.84. */
static const double k_accept[PN_SPEC_DEPTH_MAX + 1] = { 1.0, 0.80, 0.79, 0.79, 0.84 };
/* Dense FFN: Qwen3.8-27B Q8_0 on K80 dies 8-11 under TP2 (k80-q38-tp2), bench_spec_verify_gate
 * verify + commit of n rows at depth 518 / 8198 (140.1 / 145.6, 164.1 / 178.5, 178.2 / 199.4,
 * 189.7 / 219.2, 203.8 / 243.6 ms; 2054 within 3% of the line), the line through both; the
 * plain decode-slots step 154.3 ms at 512 (k80-q38-tp2) with the 1-row slope; 8.2 ms an MTP
 * draft (bench_mtp_e2e, k80-q38-mtp-accept). A 5-row verify costs 1.07-1.11x a 4-row one
 * here (the r4c5 tile; the layer split is alike: 333 / 371 ms at 4k), not the 1.62x of the
 * pre-TP2 priors, which kept the controller off D = 4 even at 0.9 acceptance. */
static const double k_dense_verify_c[PN_SPEC_DEPTH_MAX + 2] = { 0.0, 139.77, 163.17, 176.76,
                                                                187.76, 201.06 };
static const double k_dense_verify_s[PN_SPEC_DEPTH_MAX + 2] = { 0.0, 0.000710, 0.001875,
                                                                0.002755, 0.003832, 0.005190 };
static const double k_dense_plain_c = 154.0, k_dense_plain_s = 0.000710;
static const double k_dense_draft = 8.2;

/* Qwen4-35B-A3B on K80 dies 4-9 (2 TP2 stages + 2 engram dies with the MTP head; pinned 2505/875,
 * f16 KV), ~1.8k positions: the engine bench's verify of 2 / 3 / 4 rows 62.7 / 81.1 / 93.1 ms
 * (j-20261215-5474) plus the serve's full-row draws, ~2 ms a row (served d1 verify + draw + commit
 * 66.3-67.5 ms, j-20261215-6370); the served solo plain step 43.0-46.4 ms; a draft pass 7.5 ms, each
 * next 4.8 ms. Slopes: the plain step's (catalog decode 22.4 / 20.4 tok/s at 1.8k / 8k), per row.
 * One row is the plain step's cost (D = 0 is the plain step in the serve); five never run (a Qwen4
 * verify carries at most 4 rows). */
static const double k_q4_verify_c[PN_SPEC_DEPTH_MAX + 2] = { 0.0, 46.0, 65.4, 85.8, 98.4, 1e6 };
static const double k_q4_verify_s[PN_SPEC_DEPTH_MAX + 2] = { 0.0, 0.0007, 0.0014, 0.0021, 0.0028,
                                                             0.0 };
static const double k_q4_plain_c = 43.3, k_q4_plain_s = 0.0007;
static const double k_q4_draft_first = 7.5, k_q4_draft_next = 4.8;

/* QWEN35_SPEC_COST="c1,s1;...;c5,s5;plain_c,plain_s;draft_first,draft_next" */
static void spec_depth_env_costs(pn_spec_depth *c)
{
    const char *p = getenv("QWEN35_SPEC_COST");
    double v[2 * (PN_SPEC_DEPTH_MAX + 3)];
    int n = 0;

    while (p && *p && n < (int)(sizeof(v) / sizeof(v[0]))) {
        char *end = NULL;
        v[n] = strtod(p, &end);
        if (end == p)
            break;
        n++;
        p = (*end == ',' || *end == ';') ? end + 1 : end;
    }
    if (n != (int)(sizeof(v) / sizeof(v[0]))) {
        if (p)
            fprintf(stderr, "spec_depth: QWEN35_SPEC_COST needs %d numbers, got %d — priors kept\n",
                    (int)(sizeof(v) / sizeof(v[0])), n);
        return;
    }
    for (int r = 1; r <= PN_SPEC_DEPTH_MAX + 1; r++) {
        c->verify_c[r] = v[2 * (r - 1)];
        c->verify_s[r] = v[2 * (r - 1) + 1];
    }
    c->env_costs = 1;
    c->plain_c = v[2 * (PN_SPEC_DEPTH_MAX + 1)];
    c->plain_s = v[2 * (PN_SPEC_DEPTH_MAX + 1) + 1];
    c->draft_first = v[2 * (PN_SPEC_DEPTH_MAX + 2)];
    c->draft_next = v[2 * (PN_SPEC_DEPTH_MAX + 2) + 1];
}

void pn_spec_depth_init(pn_spec_depth *c, int dmax)
{
    memset(c, 0, sizeof(*c));
    c->dmax = dmax < 0 ? 0 : dmax > PN_SPEC_DEPTH_MAX ? PN_SPEC_DEPTH_MAX : dmax;
    memcpy(c->verify_c, k_verify_c, sizeof(k_verify_c));
    memcpy(c->verify_s, k_verify_s, sizeof(k_verify_s));
    memcpy(c->accept, k_accept, sizeof(k_accept));
    /* The single-session plain step (model->forward, full logits + host argmax), same runs as
     * the verify priors: 31.9 / 33.2 / 35.7 ms at 8k / 19k / 32k. It runs the verify core with
     * one row, so it shares the verify's attention kernel (the rows kernel gave 0.61 us/pos). */
    c->plain_c = 30.47;
    c->plain_s = 0.000155;
    c->draft_first = 4.5;
    c->draft_next = 4.5;
    c->conf_cal = 1.0;
    c->ratio = 1.0;
    c->plain_ratio = 1.0;
    c->alpha = 0.1;
    const char *probe = getenv("QWEN35_MTP_PLAIN_PROBE");
    c->plain_probe = probe ? atol(probe) : 0;
    const char *refit = getenv("QWEN35_SPEC_REFIT");
    if (!refit || refit[0] == 0 || (refit[0] == '1' && !refit[1])) {  /* default on; "0" = off */
        c->refit = 1;
        memcpy(c->verify_c, k_refit_verify_c, sizeof(k_refit_verify_c));
        memcpy(c->verify_s, k_refit_verify_s, sizeof(k_refit_verify_s));
        c->plain_c = k_refit_plain_c;
        c->plain_s = k_refit_plain_s;
    }
    spec_depth_env_costs(c);
}

static double spec_verify_ms(const pn_spec_depth *c, int n, int pos)
{
    return (c->verify_c[n] + c->verify_s[n] * pos) * c->ratio;
}

static double spec_draft_ms(const pn_spec_depth *c, int d)
{
    return d > 0 ? c->draft_first + (d - 1) * c->draft_next : 0.0;
}

/* Expected tokens of a verify with d drafts at conditional acceptances acc[1..d]. */
static double spec_expected_tokens(const double *acc, int d)
{
    double e = 1.0, p = 1.0;

    for (int i = 1; i <= d; i++) {
        p *= acc[i];
        e += p;
    }
    return e;
}

void pn_spec_depth_dense_priors(pn_spec_depth *c)
{
    c->dense = 1;
    if (c->env_costs)
        return;
    memcpy(c->verify_c, k_dense_verify_c, sizeof(k_dense_verify_c));
    memcpy(c->verify_s, k_dense_verify_s, sizeof(k_dense_verify_s));
    /* The dense plain step is the decode-slots step on both paths. */
    c->plain_c = k_dense_plain_c;
    c->plain_s = k_dense_plain_s;
    c->draft_first = k_dense_draft;
    c->draft_next = k_dense_draft;
}

void pn_spec_depth_qwen4_priors(pn_spec_depth *c)
{
    c->qwen4 = 1;
    if (c->env_costs)
        return;
    memcpy(c->verify_c, k_q4_verify_c, sizeof(k_q4_verify_c));
    memcpy(c->verify_s, k_q4_verify_s, sizeof(k_q4_verify_s));
    c->plain_c = k_q4_plain_c;
    c->plain_s = k_q4_plain_s;
    c->draft_first = k_q4_draft_first;
    c->draft_next = k_q4_draft_next;
}

void pn_spec_depth_d0_is_plain(pn_spec_depth *c)
{
    c->d0_plain = 1;
    if (!c->env_costs && !c->dense && !c->qwen4) {
        c->plain_c = c->refit ? k_refit_slots_c : k_slots_c;
        c->plain_s = c->refit ? k_refit_slots_s : k_slots_s;
    }
}

double pn_spec_depth_plain_rate(const pn_spec_depth *c, int pos)
{
    /* An unobserved plain step follows the verify's ratio: a hot die, or a model the priors
     * were not measured on, slows both alike. */
    double heat = c->plain_seen ? c->plain_ratio : c->ratio;
    return 1.0 / ((c->plain_c + c->plain_s * pos) * heat);
}

double pn_spec_depth_rate(const pn_spec_depth *c, int d, int pos)
{
    if (d == 0 && c->d0_plain)
        return pn_spec_depth_plain_rate(c, pos);
    return spec_expected_tokens(c->accept, d) /
           (spec_draft_ms(c, d) + spec_verify_ms(c, d + 1, pos) + c->extra_ms);
}

int pn_spec_depth_choose(pn_spec_depth *c, int pos)
{
    int best = 0;
    double best_rate = pn_spec_depth_rate(c, 0, pos);

    for (int d = 1; d <= c->dmax; d++) {
        double r = pn_spec_depth_rate(c, d, pos);
        if (r > best_rate) {
            best = d;
            best_rate = r;
        }
    }
    /* The plain step is priced from its prior (scaled by the verify's heat) until one is seen,
     * and re-observed only when chosen: a plain probe keeps that price measured, so a prior
     * that is too slow cannot hold the slot on cycles that lose to the plain step. */
    if (c->d0_plain && c->plain_probe > 0 && best > 0 && ++c->since_plain >= c->plain_probe)
        best = 0;
    if (best == 0)
        c->since_plain = 0;
    c->d0_run = best == 0 ? c->d0_run + 1 : 0;
    /* A D = 0 verify observes no acceptance, so a dip would latch D = 0 for good: while it
     * lasts, let the estimate relax toward the prior so drafting gets re-tried. */
    if (best == 0)
        for (int i = 1; i <= PN_SPEC_DEPTH_MAX; i++)
            c->accept[i] += 0.05 * (k_accept[i] - c->accept[i]);
    return best;
}

int pn_spec_depth_more(const pn_spec_depth *c, int pos, int drafted, const float *confs)
{
    double e = 1.0, p = 1.0;

    if (drafted < 1 || drafted >= c->dmax)
        return 0;
    for (int i = 0; i < drafted; i++) {
        double a = c->conf_cal * confs[i];
        p *= a > 0.99 ? 0.99 : a;
        e += p;
    }
    double stop = e / (spec_draft_ms(c, drafted) + spec_verify_ms(c, drafted + 1, pos) +
                       c->extra_ms);
    for (int d = drafted + 1; d <= c->dmax; d++) {
        p *= c->accept[d];
        e += p;
        if (e / (spec_draft_ms(c, d) + spec_verify_ms(c, d + 1, pos) + c->extra_ms) > stop)
            return 1;
    }
    return 0;
}

int pn_spec_depth_plain_wins(const pn_spec_depth *c, int pos, double optimistic)
{
    pn_spec_depth o = *c;

    for (int i = 1; i <= PN_SPEC_DEPTH_MAX; i++)
        if (o.accept[i] < optimistic)
            o.accept[i] = optimistic;
    for (int d = c->d0_plain ? 1 : 0; d <= o.dmax; d++)
        if (pn_spec_depth_rate(&o, d, pos) >= pn_spec_depth_plain_rate(c, pos))
            return 0;
    return 1;
}

int pn_spec_depth_switch_plain(const pn_spec_depth *c, int pos)
{
    return pn_spec_depth_plain_wins(c, pos, 0.9) ||
           (c->d0_run >= 16 &&
            pn_spec_depth_rate(c, 0, pos) < 0.97 * pn_spec_depth_plain_rate(c, pos));
}

void pn_spec_depth_observe_verify(pn_spec_depth *c, int n, int pos, double ms)
{
    if (n < 1 || n > PN_SPEC_DEPTH_MAX + 1)
        return;
    /* One running ratio observed / modelled, shared by every verify width: a hot die or a
     * context past the fitted range slows every width alike, and widths the loop has not
     * tried lately keep their measured proportions. */
    double model = c->verify_c[n] + c->verify_s[n] * pos;
    if (model > 0.0)
        c->ratio += c->alpha * (ms / model - c->ratio);
}

void pn_spec_depth_observe_plain(pn_spec_depth *c, int pos, double ms)
{
    double model = c->plain_c + c->plain_s * pos;
    if (model <= 0.0)
        return;
    if (c->plain_seen++ == 0)
        c->plain_ratio = c->ratio;   /* start from the verify's heat, not the cold prior */
    c->plain_ratio += c->alpha * (ms / model - c->plain_ratio);
}

void pn_spec_depth_observe_extra(pn_spec_depth *c, double ms)
{
    c->extra_ms += c->alpha * (ms - c->extra_ms);
}

void pn_spec_depth_observe_draft(pn_spec_depth *c, int n, double ms)
{
    if (n < 1)
        return;
    /* The first draft carries the catch-up; split the call by the running ratio. */
    double first = ms - (n - 1) * c->draft_next;
    if (n > 1)
        c->draft_next += c->alpha * ((ms - c->draft_first) / (n - 1) - c->draft_next);
    c->draft_first += c->alpha * ((first > 0.0 ? first : ms / n) - c->draft_first);
}

void pn_spec_depth_observe_accept(pn_spec_depth *c, int drafted, int accepted,
                                  const float *confs)
{
    double acc = 0.0, conf = 0.0;

    /* Draft i was put to the test only if every draft before it landed. */
    for (int i = 1; i <= drafted && i <= PN_SPEC_DEPTH_MAX; i++) {
        if (i > accepted + 1)
            break;
        int hit = i <= accepted;
        c->accept[i] += c->alpha * ((double)hit - c->accept[i]);
        acc += hit;
        conf += confs ? confs[i - 1] : 1.0;
    }
    /* Depths past the drafts went untested: like a D = 0 run, a dip at depth i would latch
     * D < i for good, so they relax toward the prior and get re-tried. */
    for (int i = drafted + 1; i <= PN_SPEC_DEPTH_MAX; i++)
        c->accept[i] += 0.05 * (k_accept[i] - c->accept[i]);
    if (conf > 0.0)
        c->conf_cal += c->alpha * (acc / conf - c->conf_cal);
}
