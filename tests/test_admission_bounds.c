/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_admission_bounds.c — byte overflow, split-layer accounting and
 * prompt caps including activation scratch.
 */

#include "../src/core/mem/pn_admission.h"
#include "../src/core/mem/pn_host_admission.h"
#include "../src/core/mem/pn_memwatch.h"

#include <stdio.h>
#include <stdlib.h>

static int g_failed = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "  FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); \
        g_failed++; \
    } \
} while (0)

#define MIB(n) ((uint64_t)(n) << 20)

static void test_fit_units_saturates(void)
{
    printf("fit_units_saturates:\n");
    unsetenv("PN_HOST_ADMIT");
    unsetenv("PN_HOST_RESERVE_MB");
    pn_host_admit_test_reset();
    pn_host_admit_test_set_memory(MIB(4096 + 1536), 0);   /* 4 GiB of room */

    /* want * per_unit wraps to 0: 4 units of 4 EiB each read as free. */
    CHECK(pn_host_admit_fit_units(MIB(64), 1ULL << 62, 4, 1) == 0,
          "a wrapped unit product never admits");
    /* fixed + want wraps past UINT64_MAX back under the room. */
    CHECK(pn_host_admit_fit_units(UINT64_MAX - MIB(1), 1, (long)MIB(2), 1) == 0,
          "a wrapped fixed + units sum never admits");
    CHECK(pn_host_admit_fit_units(MIB(4096), 0, 4, 1) == 4,
          "zero-cost units fit at the fixed-cost boundary");
    CHECK(pn_host_admit_fit_units(0, MIB(1024), 5, 5) == 0,
          "a cap below the minimum is refused");
    /* The ordinary cap still lands on the largest fitting count. */
    uint64_t per_tok = 2ull * 28 * 8 * 128 * 4;
    long n = pn_host_admit_fit_units(MIB(64), per_tok, 40000, 256);
    CHECK(n == (long)(MIB(4032) / per_tok), "the largest ring fits");
    CHECK(MIB(64) + (uint64_t)n * per_tok <= MIB(4096), "cap fits");
    pn_host_admit_test_reset();
}

static void test_cost_saturates(void)
{
    printf("cost_saturates:\n");
    /* per_tok * n_prompt wraps: 2 tokens at 2^63 bytes/token read as ~128 KiB. */
    uint64_t huge = (UINT64_MAX >> 1) + 1;   /* 2^63 */
    CHECK(pn_admit_host_cost(2, true, huge) == UINT64_MAX,
          "host cost saturates instead of wrapping");
    CHECK(pn_admit_die_cost(2, true, huge) == UINT64_MAX,
          "die cost saturates instead of wrapping");

    CHECK(pn_admit_die_kv_bytes(huge, true, 2, 1, 2) == huge,
          "a fitting layer share survives whole-model overflow");
    CHECK(pn_admit_die_kv_bytes(UINT64_MAX, true, 1, 2, 3) == UINT64_MAX / 3 * 2,
          "layer scaling preserves the fractional share");
    CHECK(pn_admit_die_kv_bytes(huge, true, 4, 2, 3) == UINT64_MAX,
          "an oversized layer share saturates");

    /* And the gate refuses rather than admitting the wrapped need. */
    unsetenv("PN_HOST_RESERVE_BYTES");
    unsetenv("PN_PSI_FULL_REJECT");
    pn_mem_state st = {0};
    st.host_total_bytes = 64ULL << 30;
    st.host_avail_bytes = 48ULL << 30;
    pn_admit_result r;
    pn_admit_request(2, true, huge, false, -1, 0, &st, &r);
    CHECK(r.verdict == PN_ADMIT_REJECT, "a wrapped request need is refused");
}

static void test_load_need_saturates(void)
{
    printf("load_need_saturates:\n");
    unsetenv("PN_DIE_RESERVE_BYTES");
    uint64_t need = 0;
    uint64_t huge_weights = UINT64_MAX - MIB(1);

    CHECK(!pn_admit_model_load(huge_weights, 4096, true, 0, 12ULL << 30, &need),
          "CPU gate: a wrapped load need is refused");
    CHECK(need == UINT64_MAX, "CPU gate: the need saturates");
    CHECK(!pn_admit_model_load_die(huge_weights, MIB(2), 2048, 12ULL << 30,
                                   &need),
          "GPU gate: a wrapped load need is refused");
    CHECK(need == UINT64_MAX, "GPU gate: the need saturates");
    CHECK(!pn_admit_model_load_die_budgeted(huge_weights, MIB(2), 2048,
                                            12ULL << 30, &need),
          "budgeted GPU gate: a wrapped load need is refused");
    CHECK(need == UINT64_MAX, "budgeted GPU gate: the need saturates");

    uint64_t limit = UINT64_MAX - pn_admit_die_scratch_bytes(2048);
    CHECK(pn_admit_model_load_die_budgeted(limit, 0, 2048, UINT64_MAX, &need),
          "an exact UINT64_MAX sum fits a matching budget");
    CHECK(!pn_admit_model_load_die_budgeted(limit, 1, 2048, UINT64_MAX, &need),
          "one extra byte exceeds even the largest budget");
}

static void test_die_cap_fits_full_cost(void)
{
    printf("die_cap_fits_full_cost:\n");
    unsetenv("PN_HOST_RESERVE_BYTES");
    unsetenv("PN_PSI_FULL_REJECT");
    pn_mem_state st = {0};
    st.host_total_bytes = 8ULL << 30;
    st.host_avail_bytes = 7ULL << 30;      /* host holds the 16k LUT */
    st.n_dies = 1;
    st.per_die_budget[0] = 11ULL << 30;
    st.per_die_free[0] = MIB(64);          /* the die does not */
    pn_admit_result r;
    pn_admit_request(16384, true, 0, false, 0, 0, &st, &r);
    CHECK(r.verdict == PN_ADMIT_CAP, "near-full die caps the prompt");
    CHECK(r.fit_tokens >= 1, "a positive window survives");
    CHECK(pn_admit_die_cost(r.fit_tokens, true, 0) <= st.per_die_free[0],
          "the capped window's FULL die cost fits die free");
    CHECK(pn_admit_die_cost(r.fit_tokens + 1, true, 0) > st.per_die_free[0],
          "the cap is the largest window that fits");
    /* The KV-only solve (die_free / per_tok) overshoots: its window's die
     * cost carries the LUT/4 scratch the solve ignored. */
    uint64_t per_tok = pn_admit_kv_per_token(0, true);
    int kv_only = (int)(st.per_die_free[0] / per_tok);
    CHECK(pn_admit_die_cost(kv_only, true, 0) > st.per_die_free[0],
          "the KV-only window really does overshoot");
    CHECK(r.fit_tokens < kv_only, "the cap lands below the KV-only solve");

    /* A die that cannot hold even one token rejects. */
    st.per_die_free[0] = 1000;
    pn_admit_request(16384, true, 0, false, 0, 0, &st, &r);
    CHECK(r.verdict == PN_ADMIT_REJECT, "no fitting window -> REJECT");
}

int main(void)
{
    printf("test_admission_bounds\n");
    test_fit_units_saturates();
    test_cost_saturates();
    test_load_need_saturates();
    test_die_cap_fits_full_cost();
    if (g_failed) {
        printf("FAILED: %d check(s)\n", g_failed);
        return 1;
    }
    printf("ALL PASS\n");
    return 0;
}
