/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4 MTP speculative decoding on the K80, real model, six dies (2 TP2 stages + 2 engram dies,
 * die list order), the MTP head on the engram dies. For each seat count N: N sequences, seat i
 * prefilled with prompt file i (of the list, cycling); then
 *   plain   n_gen greedy tokens per seat: the one-token step at N = 1, the batched step above;
 *   d = ..  the same prompts again, greedy by MTP draft (depth d) + one verify pass of every seat's
 *           seed + drafts + commit of the longest agreeing prefix + the head's catch-up.
 * Every seat's first n_gen tokens must equal plain's (LOSSLESS). Lines:
 *   "PLAIN N=.. ms/token=.. agg_tok/s=.."
 *   "SPEC N=.. d=.. agg_tok/s=.. speedup=.. tok/cycle=.. acc=a1/a2/a3 draft_ms=.. verify_ms=.. commit_ms=.."
 *   (acc: share of cycles whose draft j was kept, given draft j - 1 was), "LOSSLESS N=.. d=.. PASS|FAIL"
 *   and Assay lines. env QWEN4EXP_KV (default f16), PN_Q4_MTP_BENCH_RED=accept (keep every draft
 *   unchecked: LOSSLESS must FAIL), PN_Q4_MTP_HIST_W (the head's prefill window, engine).
 *   PN_Q4_MTP_BENCH_WIN=a,b,.. (default 0): the whole bench once per head history mode on one load:
 *   w > 0 the prefill window w, 0 every row, -1 every row in row-by-row passes (the PR 313 schedule);
 *   lines then lead with "W=w".
 *   "PREFILL N=.. ms=.." is each arm's prefill wall (plain: the head's history at the window, spec: every
 *   pass read back for the caller's h).
 *   PN_Q4_MTP_DUMP=<file>: the 1-seat plain runs also write, per prompt, in order: int32 P, n_gen,
 *   uint32 prompt[P], float h[P][hcd] (the trunk residual of each prompt position), the top 64 logit pairs
 *   after the prompt (int32 ids[64], float vals[64], descending), then per generated token: uint32 token,
 *   float h[hcd], its top 64 pairs. File header: int32 "Q4MD" magic, hcd, n_vocab. For
 *   tests/qwen4exp_mtp_headcheck (BF16 vs Q8_0 head acceptance on the CPU).
 * Usage: qwen4exp_mtp_k80 <trunk> <engram> <mtp> <prompt files a,b,..> <cap> <n_gen> <depths a,b,..>
 *        <seats a,b,..> <chunk> <dies a,b,c,d,e,f>
 */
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

#define MAX_SEAT 4
#define MAX_PROMPTS 16
#define MAX_IDS 65536
#define DMAX (PN_QWEN4EXP_CUDA_VERIFY_SEQ_ROWS - 1)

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

static int argmax(const float *x, int n) {
    int b = 0;
    for (int i = 1; i < n; i++)
        if (x[i] > x[b])
            b = i;
    return b;
}

typedef struct {
    pn_qwen4exp_cuda *g;
    int V, hcd, chunk, n_gen, np, round;   /* round: seat s runs prompt (round * N + s) % np */
    uint32_t *prompt[MAX_PROMPTS];
    int plen[MAX_PROMPTS];
    float *lg, *h;
    FILE *dump;                            /* PN_Q4_MTP_DUMP: this prefill / step's rows go here */
    double prefill_s;                      /* prefill wall, summed */
} bench;

#define DUMP_K 64

/* The k largest of x[0..n), descending, ties by ascending index. */
static void top_pairs(const float *x, int n, int k, int32_t *ids, float *vals) {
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
        ids[j] = v;
        vals[j] = x[v];
    }
}

static void dump_pairs(bench *b, const float *logits) {
    int32_t ids[DUMP_K];
    float vals[DUMP_K];
    top_pairs(logits, b->V, DUMP_K, ids, vals);
    fwrite(ids, sizeof(ids), 1, b->dump);
    fwrite(vals, sizeof(vals), 1, b->dump);
}

/* Sequence s <- prompt i (chunked), its residuals into the MTP head when mtp; *seed = greedy. */
static int prefill(bench *b, int s, int i, int mtp, uint32_t *seed) {
    const uint32_t *ids = b->prompt[i];
    const int L = b->plen[i];
    if (pn_qwen4exp_cuda_select(b->g, s) || pn_qwen4exp_cuda_reset(b->g))
        return -1;
    if (b->dump) {
        const int32_t hdr[2] = { L, b->n_gen };
        fwrite(hdr, sizeof(hdr), 1, b->dump);
        fwrite(ids, sizeof(uint32_t), (size_t)L, b->dump);
    }
    const double t0 = now();
    for (int at = 0; at < L; at += b->chunk) {
        const int n = L - at < b->chunk ? L - at : b->chunk;
        if (pn_qwen4exp_cuda_prefill(b->g, ids + at, n, at + n == L ? b->lg : NULL,
                                     mtp || b->dump ? b->h : NULL))
            return -1;
        if (b->dump)
            fwrite(b->h, (size_t)n * (size_t)b->hcd * sizeof(float), 1, b->dump);
    }
    b->prefill_s += now() - t0;
    *seed = (uint32_t)argmax(b->lg, b->V);
    if (b->dump)
        dump_pairs(b, b->lg);
    return 0;
}

/* Plain greedy: n_gen tokens per seat, ids[s][k]; returns the seconds, or -1. */
static double plain(bench *b, int N, uint32_t ids[MAX_SEAT][1024], FILE *dump) {
    uint32_t tok[MAX_SEAT];
    int seqs[MAX_SEAT];
    float *rows = malloc((size_t)N * (size_t)b->V * sizeof(float));
    b->dump = N == 1 ? dump : NULL;
    for (int s = 0; s < N; s++) {
        seqs[s] = s;
        if (!rows || prefill(b, s, (b->round * N + s) % b->np, 0, &tok[s]) != 0) {
            free(rows);
            b->dump = NULL;
            return -1;
        }
    }
    const double t0 = now();
    for (int k = 0; k < b->n_gen; k++) {
        for (int s = 0; s < N; s++)
            ids[s][k] = tok[s];
        if (N == 1) {
            pn_qwen4exp_cuda_select(b->g, 0);
            if (pn_qwen4exp_cuda_step(b->g, tok[0], rows, b->dump ? b->h : NULL) != 0)
                break;
            if (b->dump) {
                fwrite(&tok[0], sizeof(uint32_t), 1, b->dump);
                fwrite(b->h, (size_t)b->hcd * sizeof(float), 1, b->dump);
                dump_pairs(b, rows);
            }
        } else if (pn_qwen4exp_cuda_step_slots(b->g, seqs, tok, N, rows) != 0)
            break;
        for (int s = 0; s < N; s++)
            tok[s] = (uint32_t)argmax(rows + (size_t)s * (size_t)b->V, b->V);
    }
    const double dt = now() - t0;
    free(rows);
    b->dump = NULL;
    return dt;
}

typedef struct {
    long cycles, rows, reached[DMAX], kept[DMAX];
    double draft_s, verify_s, commit_s, wall_s;
} spec_stats;

/* MTP greedy at depth d: n_gen committed tokens per seat into ids. 0 or -1. */
static int spec(bench *b, int N, int d, uint32_t ids[MAX_SEAT][1024], spec_stats *st) {
    const char *red = getenv("PN_Q4_MTP_BENCH_RED");
    const int red_accept = red && strcmp(red, "accept") == 0;
    uint32_t seed[MAX_SEAT], drafts[MAX_SEAT * DMAX], rows[PN_QWEN4EXP_CUDA_VERIFY_ROWS];
    int seqs[MAX_SEAT], rseq[PN_QWEN4EXP_CUDA_VERIFY_ROWS], top[PN_QWEN4EXP_CUDA_VERIFY_ROWS];
    int got[MAX_SEAT] = { 0 };
    float *hv = malloc((size_t)PN_QWEN4EXP_CUDA_VERIFY_ROWS * (size_t)b->hcd * sizeof(float));
    memset(st, 0, sizeof(*st));
    for (int s = 0; s < N; s++)
        if (!hv || prefill(b, s, (b->round * N + s) % b->np, 1, &seed[s]) != 0) {
            free(hv);
            return -1;
        }
    const double t0 = now();
    int rc = 0;
    for (;;) {
        int n = 0, r = 0;
        for (int s = 0; s < N; s++)
            if (got[s] < b->n_gen)
                seqs[n++] = s;
        if (n == 0)
            break;
        uint32_t sd[MAX_SEAT];
        for (int i = 0; i < n; i++)
            sd[i] = seed[seqs[i]];
        double t1 = now();
        if (pn_qwen4exp_cuda_mtp_draft(b->g, seqs, sd, n, d, drafts) != 0) {
            rc = -1;
            break;
        }
        double t2 = now();
        for (int i = 0; i < n; i++) {
            rseq[r] = seqs[i];
            rows[r++] = sd[i];
            for (int j = 0; j < d; j++) {
                rseq[r] = seqs[i];
                rows[r++] = drafts[i * d + j];
            }
        }
        if (pn_qwen4exp_cuda_verify(b->g, rseq, rows, r, NULL, top, hv) != 0) {
            rc = -1;
            break;
        }
        double t3 = now();
        for (int i = 0; i < n && rc == 0; i++) {
            const int s = seqs[i], base = i * (d + 1);
            int keep = 1;
            while (keep <= d && (red_accept || (uint32_t)top[base + keep - 1] == rows[base + keep])) {
                st->reached[keep - 1]++;
                st->kept[keep - 1]++;
                keep++;
            }
            if (keep <= d)
                st->reached[keep - 1]++;
            if (pn_qwen4exp_cuda_commit(b->g, s, keep) != 0) {
                rc = -1;
                break;
            }
            for (int j = 0; j < keep && got[s] < b->n_gen; j++)
                ids[s][got[s]++] = rows[base + j];
            seed[s] = (uint32_t)top[base + keep - 1];
            st->rows += keep;
        }
        st->cycles++;
        st->draft_s += t2 - t1;
        st->verify_s += t3 - t2;
        st->commit_s += now() - t3;
    }
    st->wall_s = now() - t0;
    free(hv);
    return rc;
}

int main(int argc, char **argv) {
    if (argc != 11) {
        fprintf(stderr, "usage: %s trunk engram mtp prompts cap n_gen depths seats chunk dies\n", argv[0]);
        return 2;
    }
    static uint32_t ids_plain[MAX_SEAT][1024], ids_spec[MAX_SEAT][1024];
    int depths[DMAX], seats[MAX_SEAT], dies[6];
    bench b;
    memset(&b, 0, sizeof(b));
    const int cap = atoi(argv[5]);
    b.n_gen = atoi(argv[6]);
    const int nd = parse_list(argv[7], depths, DMAX), ns = parse_list(argv[8], seats, MAX_SEAT);
    b.chunk = atoi(argv[9]);
    for (char *p = argv[4]; p && *p && b.np < MAX_PROMPTS;) {   /* comma list of id files */
        char path[1024];
        char *e = strchr(p, ',');
        const size_t len = e ? (size_t)(e - p) : strlen(p);
        snprintf(path, sizeof(path), "%.*s", (int)len, p);
        b.prompt[b.np] = malloc(MAX_IDS * sizeof(uint32_t));
        b.plen[b.np] = b.prompt[b.np] ? read_ints(path, b.prompt[b.np], MAX_IDS) : -1;
        if (b.plen[b.np] < 1) {
            fprintf(stderr, "prompt file %s: no ids\n", path);
            return 2;
        }
        b.np++;
        p = e ? e + 1 : NULL;
    }
    if (cap < 1 || b.n_gen < 1 || b.n_gen > 1024 || nd < 1 || ns < 1 || b.chunk < 1 ||
        parse_list(argv[10], dies, 6) != 6) {
        fprintf(stderr, "bad arguments\n");
        return 2;
    }
    const char *kv_env = getenv("QWEN4EXP_KV");
    const int kv_type = pn_qwen4exp_kv_parse(kv_env ? kv_env : "f16");
    pn_gguf_file *gg = pn_gguf_open_any(argv[1]), *gm = pn_gguf_open_any(argv[3]);
    pn_qwen4exp_model *m = gg ? pn_qwen4exp_load(gg, argv[2]) : NULL;
    if (!m || !gm || pn_qwen4exp_bind_mtp_file(m, gm) != 0) {
        fprintf(stderr, "model or MTP file load failed\n");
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
    o.chunk = b.chunk;
    o.cap = cap;
    o.mtp = 1;
    const double t0 = now();
    b.g = pn_qwen4exp_cuda_new(m, &o);
    b.V = m->hp.n_vocab;
    b.hcd = m->hp.hc_count * m->hp.n_embd;
    b.lg = malloc((size_t)b.V * sizeof(float));
    b.h = malloc((size_t)b.chunk * (size_t)b.hcd * sizeof(float));
    int most = 0;
    for (int i = 0; i < ns; i++)
        most = seats[i] > most ? seats[i] : most;
    if (!b.g || !b.lg || !b.h || pn_qwen4exp_cuda_seqs(b.g, most) != 0) {
        printf("device copy with MTP (cap %d, %d sequences) does not load\nRESULT FAIL\n", cap, most);
        return 1;
    }
    printf("device copy + MTP head: cap %d, %s KV, %d sequences, %.1f s\n", cap,
           pn_qwen4exp_kv_name(kv_type), most, now() - t0);
    printf("@assay config kv=%s n_gen=%d prompts=%d\n", pn_qwen4exp_kv_name(kv_type), b.n_gen, b.np);
    int fail = 0;
    const char *dump_path = getenv("PN_Q4_MTP_DUMP");
    FILE *dump = dump_path ? fopen(dump_path, "wb") : NULL;
    if (dump) {
        const int32_t hdr[3] = { 0x444d3451, b.hcd, b.V };   /* "Q4MD" */
        fwrite(hdr, sizeof(hdr), 1, dump);
    } else if (dump_path) {
        fprintf(stderr, "cannot write %s\n", dump_path);
        return 1;
    }
    int wins[8], nw = parse_list(getenv("PN_Q4_MTP_BENCH_WIN") ? getenv("PN_Q4_MTP_BENCH_WIN") : "0",
                                 wins, 8);
    for (int wi = 0; wi < nw; wi++)
    for (int si = 0; si < ns; si++) {
        const int N = seats[si], R = (b.np + N - 1) / N;   /* rounds: every prompt once */
        pn_qwen4exp_cuda_set_mtp_hist(b.g, wins[wi], wins[wi] < 0);
        char wt[24] = "", wk[24] = "";   /* line tag and Assay key prefix per history mode */
        if (nw > 1) {
            snprintf(wt, sizeof(wt), "W=%d ", wins[wi]);
            snprintf(wk, sizeof(wk), "w%s%d_", wins[wi] < 0 ? "m" : "", wins[wi] < 0 ? -wins[wi] : wins[wi]);
        }
        double tp = 0;
        spec_stats acc_st[DMAX];
        int diff[DMAX] = { 0 }, ok = 1;
        memset(acc_st, 0, sizeof(acc_st));
        double pf_plain = 0, pf_spec = 0;
        for (b.round = 0; ok && b.round < R; b.round++) {
            b.prefill_s = 0;
            const double t = plain(&b, N, ids_plain, wi == 0 ? dump : NULL);
            pf_plain += b.prefill_s;
            ok = t >= 0;
            tp += t;
            b.prefill_s = 0;
            for (int di = 0; ok && di < nd; di++) {
                spec_stats st;
                if (spec(&b, N, depths[di], ids_spec, &st) != 0) {
                    ok = 0;
                    break;
                }
                for (int s = 0; s < N; s++)
                    for (int k = 0; k < b.n_gen; k++)
                        diff[di] += ids_spec[s][k] != ids_plain[s][k];
                spec_stats *a = &acc_st[di];
                a->cycles += st.cycles;
                a->rows += st.rows;
                a->draft_s += st.draft_s;
                a->verify_s += st.verify_s;
                a->commit_s += st.commit_s;
                a->wall_s += st.wall_s;
                for (int j = 0; j < DMAX; j++) {
                    a->reached[j] += st.reached[j];
                    a->kept[j] += st.kept[j];
                }
            }
            pf_spec += b.prefill_s;
        }
        printf("%sPREFILL N=%d plain_ms=%.1f spec_ms=%.1f (per round, %d spec arms)\n", wt, N,
               1e3 * pf_plain / R, 1e3 * pf_spec / R, nd);
        printf("@assay result %sn%d_prefill_plain_ms=%.1f\n", wk, N, 1e3 * pf_plain / R);
        if (!ok) {
            printf("N=%d failed (round %d)\n", N, b.round);
            fail = 1;
            continue;
        }
        const double toks = (double)N * (double)b.n_gen * (double)R, plain_tps = toks / tp;
        printf("%sPLAIN N=%d rounds=%d ms/step=%.2f agg_tok/s=%.2f\n", wt, N, R,
               1e3 * tp / ((double)b.n_gen * (double)R), plain_tps);
        printf("@assay result %sn%d_plain_tps=%.3f\n", wk, N, plain_tps);
        for (int di = 0; di < nd; di++) {
            const int d = depths[di];
            const spec_stats *st = &acc_st[di];
            const double tps = toks / st->wall_s, cyc = (double)(st->cycles ? st->cycles : 1);
            char acc[64] = "";
            for (int j = 0; j < d; j++)
                snprintf(acc + strlen(acc), sizeof(acc) - strlen(acc), "%s%.3f", j ? "/" : "",
                         st->reached[j] ? (double)st->kept[j] / (double)st->reached[j] : 0.0);
            printf("%sSPEC N=%d d=%d agg_tok/s=%.2f speedup=%.3f tok/seat_cycle=%.3f acc=%s draft_ms=%.2f "
                   "verify_ms=%.2f commit_ms=%.2f cycles=%ld\n", wt, N, d, tps, tps / plain_tps,
                   (double)st->rows / cyc / (double)N, acc, 1e3 * st->draft_s / cyc,
                   1e3 * st->verify_s / cyc, 1e3 * st->commit_s / cyc, st->cycles);
            printf("%sLOSSLESS N=%d d=%d %s (%d of %.0f ids differ)\n", wt, N, d, diff[di] ? "FAIL" : "PASS",
                   diff[di], toks);
            printf("@assay result %sn%d_d%d_spec_tps=%.3f %sn%d_d%d_speedup=%.4f %sn%d_d%d_tok_per_seat_cycle=%.4f "
                   "%sn%d_d%d_acc1=%.4f %sn%d_d%d_diff=%d\n", wk, N, d, tps, wk, N, d, tps / plain_tps, wk, N, d,
                   (double)st->rows / cyc / (double)N, wk, N, d,
                   st->reached[0] ? (double)st->kept[0] / (double)st->reached[0] : 0.0, wk, N, d, diff[di]);
            fail |= diff[di] != 0;
        }
    }
    if (dump)
        fclose(dump);
    printf("RESULT %s\n", fail ? "FAIL" : "PASS");
    printf("@assay done status=%s\n", fail ? "fail" : "ok");
    pn_qwen4exp_cuda_free(b.g);
    pn_qwen4exp_free(m);
    pn_gguf_close(gg);
    return fail;
}
