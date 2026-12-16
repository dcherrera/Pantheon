/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4 MTP head acceptance on the CPU (fp32 numerics) over a real K80 trajectory: does the head's
 * weight format (Q8_0 vs BF16) change how often its depth-1 draft would be kept?
 *
 * The dump (tests/qwen4exp_mtp_k80, PN_Q4_MTP_DUMP) holds, per prompt, its tokens, the trunk residual
 * h of every position and the trunk's top 64 logit pairs after the prompt and after each greedily
 * generated token. The head runs its history over every row q = (t_q, h_{q-1}) (h_{-1} = 0), as the
 * engine feeds it; at every q from the prompt's last position on, its draft for t_{q+1} is scored
 * against the trunk's distribution after q:
 *   greedy   the draft equals the trunk's argmax (a greedy verify keeps it)
 *   argmax   p(draft) under the sampler (T, top_p, top_k): a sampled verify keeps an argmax draft
 *   coupled  the overlap of the trunk's and the head's sampler CDFs (a coupled draft's chance,
 *            spec_mtp_couple.h)
 *   rs       sum min(p, q) (rejection sampling's bound)
 * One head per run: run it once per MTP file and compare the "DRAFT" lines for agreement.
 * window w > 0: the head takes only each prompt's last w rows (from slot 0 with a zero h), as the
 * K80 head's prefill window (PN_Q4_MTP_HIST_W) feeds it.
 * Usage: qwen4exp_mtp_headcheck <trunk.gguf> <engram.gguf> <mtp.gguf> <dump> [T,top_p,top_k [window]]
 * Out: "DRAFT <prompt> <q> <draft>" per scored row, "PROMPT .." per prompt, then
 * "HEAD rows=.. greedy=.. argmax=.. coupled=.. rs=..".
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../include/pantheon.h"
#include "../src/core/engine.h"
#include "../src/core/spec_mtp_couple.h"
#include "../src/formats/gguf.h"
#include "../src/formats/gguf_ingot.h"
#include "../src/models/qwen4exp.h"
#include "../src/models/qwen4exp_mtp.h"

#define K_TRUNK 64
#define K_HEAD 20

/* The k largest of x[0..n), descending, ties by ascending index. */
static int top_pairs(const float *x, int n, int k, uint32_t *ids, float *vals) {
    int m = 0;
    for (int v = 0; v < n; v++) {
        if (m == k && !(x[v] > vals[k - 1]))
            continue;
        int j = m < k ? m++ : k - 1;
        while (j > 0 && x[v] > vals[j - 1]) {
            ids[j] = ids[j - 1];
            vals[j] = vals[j - 1];
            j--;
        }
        ids[j] = (uint32_t)v;
        vals[j] = x[v];
    }
    return m;
}

static int rd(FILE *f, void *p, size_t n) { return fread(p, 1, n, f) == n ? 0 : -1; }

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s trunk engram mtp dump [T,top_p,top_k [window]]\n", argv[0]);
        return 2;
    }
    pn_sampling_params sp;
    memset(&sp, 0, sizeof(sp));
    sp.temperature = 0.6f;
    sp.top_p = 0.95f;
    sp.top_k = 20;
    sp.repeat_penalty = 1.0f;
    if (argc > 5 && sscanf(argv[5], "%f,%f,%d", &sp.temperature, &sp.top_p, &sp.top_k) != 3) {
        fprintf(stderr, "bad sampling %s\n", argv[5]);
        return 2;
    }
    const int win = argc > 6 ? atoi(argv[6]) : 0;
    pn_gguf_file *gg = pn_gguf_open_any(argv[1]), *gm = pn_gguf_open_any(argv[3]);
    pn_qwen4exp_model *m = gg ? pn_qwen4exp_load(gg, argv[2]) : NULL;
    if (!m || !gm || pn_qwen4exp_bind_mtp_file(m, gm) != 0) {
        fprintf(stderr, "model or MTP file load failed\n");
        return 1;
    }
    FILE *f = fopen(argv[4], "rb");
    int32_t hdr[3];
    if (!f || rd(f, hdr, sizeof(hdr)) || hdr[0] != 0x444d3451) {
        fprintf(stderr, "%s: not a Q4MD dump\n", argv[4]);
        return 1;
    }
    const int hcd = hdr[1], V = hdr[2];
    if (hcd != m->hp.hc_count * m->hp.n_embd || V != m->hp.n_vocab) {
        fprintf(stderr, "dump shape %d x %d is not the model's\n", hcd, V);
        return 1;
    }
    float *lg = malloc((size_t)V * sizeof(float)), *zero = calloc((size_t)hcd, sizeof(float));
    long rows = 0;
    double greedy = 0, argmax = 0, coupled = 0, rs = 0;
    for (int prompt = 0;; prompt++) {
        int32_t pg[2];
        if (rd(f, pg, sizeof(pg)))
            break;
        const int P = pg[0], G = pg[1], N = P + G;
        uint32_t *tok = malloc((size_t)N * sizeof(uint32_t));
        float *h = malloc((size_t)N * (size_t)hcd * sizeof(float));
        int32_t (*pid)[K_TRUNK] = malloc((size_t)(G + 1) * sizeof(*pid));
        float (*pval)[K_TRUNK] = malloc((size_t)(G + 1) * sizeof(*pval));
        int bad = !tok || !h || !pid || !pval || rd(f, tok, (size_t)P * sizeof(uint32_t)) ||
                  rd(f, h, (size_t)P * (size_t)hcd * sizeof(float)) || rd(f, pid[0], sizeof(pid[0])) ||
                  rd(f, pval[0], sizeof(pval[0]));
        for (int k = 0; !bad && k < G; k++)
            bad = rd(f, &tok[P + k], sizeof(uint32_t)) ||
                  rd(f, h + (size_t)(P + k) * (size_t)hcd, (size_t)hcd * sizeof(float)) ||
                  rd(f, pid[k + 1], sizeof(pid[0])) || rd(f, pval[k + 1], sizeof(pval[0]));
        pn_qwen4exp_mtp *mt = bad ? NULL : pn_qwen4exp_mtp_new(m, N + 8, PN_QWEN4EXP_NUMERICS_FP32);
        if (!mt) {
            fprintf(stderr, "prompt %d: truncated dump or no MTP state\n", prompt);
            return 1;
        }
        const int from = win > 0 && P > win ? P - win : 0;
        const long rows0 = rows;
        const double greedy0 = greedy, argmax0 = argmax, coupled0 = coupled;
        for (int q = from; q < N; q++) {
            const int scored = q >= P - 1;
            if (pn_qwen4exp_mtp_step(mt, tok[q], q > from ? h + (size_t)(q - 1) * hcd : zero,
                                     scored ? lg : NULL, NULL) != 0) {
                fprintf(stderr, "prompt %d: MTP step %d failed\n", prompt, q);
                return 1;
            }
            if (!scored)
                continue;
            const int e = q - (P - 1);
            uint32_t qi[K_HEAD], ti[K_TRUNK];
            float qv[K_HEAD];
            top_pairs(lg, V, K_HEAD, qi, qv);
            for (int j = 0; j < K_TRUNK; j++)
                ti[j] = (uint32_t)pid[e][j];
            int pi[K_TRUNK], qa[K_HEAD];
            float pp[K_TRUNK], qp[K_HEAD];
            const int Sp = pn_sampler_pairs_final_probs(ti, pval[e], K_TRUNK, V, &sp, NULL, 0, pi, pp,
                                                        K_TRUNK);
            const int Sq = pn_sampler_pairs_final_probs(qi, qv, K_HEAD, V, &sp, NULL, 0, qa, qp, K_HEAD);
            if (Sp < 1 || Sq < 1)
                continue;
            double am = 0, mn = 0;
            for (int a = 0; a < Sp; a++) {
                if ((uint32_t)pi[a] == qi[0])
                    am = pp[a];
                for (int b = 0; b < Sq; b++)
                    if (qa[b] == pi[a])
                        mn += pp[a] < qp[b] ? pp[a] : qp[b];
            }
            rows++;
            greedy += qi[0] == ti[0];
            argmax += am;
            rs += mn;
            coupled += pn_mtp_couple_overlap(pi, pp, Sp, qa, qp, Sq);
            printf("DRAFT %d %d %u\n", prompt, q, qi[0]);
        }
        if (rows > rows0)
            printf("PROMPT %d P=%d from=%d rows=%ld greedy=%.4f argmax=%.4f coupled=%.4f\n", prompt, P,
                   from, rows - rows0, (greedy - greedy0) / (rows - rows0),
                   (argmax - argmax0) / (rows - rows0), (coupled - coupled0) / (rows - rows0));
        pn_qwen4exp_mtp_free(mt);
        free(tok);
        free(h);
        free(pid);
        free(pval);
    }
    fclose(f);
    if (rows == 0) {
        fprintf(stderr, "no rows scored\n");
        return 1;
    }
    printf("HEAD %s rows=%ld greedy=%.4f argmax=%.4f coupled=%.4f rs=%.4f (T %.2f top_p %.2f top_k %d, "
           "window %d)\n", argv[3], rows, greedy / rows, argmax / rows, coupled / rows, rs / rows,
           sp.temperature, sp.top_p, sp.top_k, win);
    free(lg);
    free(zero);
    pn_qwen4exp_free(m);
    pn_gguf_close(gg);
    return 0;
}
