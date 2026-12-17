#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
# qwen4exp_mtp_cuda_red.sh — the red proof for tests/test_qwen4exp_mtp_cuda (K80 verify + commit,
# MTP drafts, greedy decode by draft + verify). Needs a CUDA host; QWEN4EXP_G3_DEVICES as for the
# test (two dies of one board first for the TP2 layout).
#
# One build; the test runs as is (must PASS), then once per red arm (each must FAIL with the
# test's own verdict; a crash is broken, not red):
#   no_gdn   (PN_Q4_VERIFY_RED) a commit that keeps a prefix leaves the GDN state of the last row
#   no_raw   (PN_Q4_VERIFY_RED) ... leaves the rejected rows' QSA raw-key ring slots
#   no_ple   (PN_Q4_VERIFY_RED) ... leaves the rejected rows' PLE conv ring slots
#   no_hist  (PN_Q4_VERIFY_RED) ... leaves the engram hash history of every row
#   pos      (PN_Q4_VERIFY_RED) every verify row one position late
#   topk     (PN_Q4_VERIFY_RED) a verify with top-k rows on hands top-k rows, not full ones
#   accept   (PN_Q4_MTP_TEST_RED) the greedy loop keeps every draft without the compare
#   hist     (PN_Q4_MTP_RED) a chunked head-history pass feeds its rows the h one row late
#   win      (PN_Q4_MTP_TEST_RED) the CPU block takes every prompt row though the handle windows
#   noend    (PN_Q4_MTP_TEST_RED) a prompt in several calls without its end told: each call windows
#   pipe     (PN_Q4_MTP_RED) a head-history catch-up inside a pipelined step keeps the step's per-row
#            sequences (out of range for its rows): FAIL, or a crash / hang (DIE: the bug as served)
# Each arm runs under timeout ARM_TIMEOUT (900 s).
#
# usage: [ONLY="arm ..."] tests/host/qwen4exp_mtp_cuda_red.sh <foundry dir>
set -u
foundry="$(cd "${1:?foundry dir}" && pwd)"
repo="$(cd "$(dirname "$0")/../.." && pwd)"
t=tests/test_qwen4exp_mtp_cuda
if ! make -C "$repo" FOUNDRY="$foundry" USE_CUDA=1 "$t" -j"${JOBS:-2}" > "$repo/build/mtp_cuda_red_build.log" 2>&1; then
    echo "build failed (build/mtp_cuda_red_build.log): BROKEN"; exit 2
fi
fails=0
arm() {  # arm <name> <env assignment or ""> <expect PASS|FAIL|FAIL_OR_DIE>
    case " green ${ONLY:-$1} " in *" $1 "*) ;; *) return 0 ;; esac
    local log="$repo/build/mtp_cuda_red_$1.log" verdict
    (cd "$repo" && timeout "${ARM_TIMEOUT:-900}" env $2 "./$t") > "$log" 2>&1
    local rc=$?
    verdict=$(grep -o 'test_qwen4exp_mtp_cuda: [A-Z]* ([0-9]* failing checks)' "$log")
    [ -z "$verdict" ] && [ "$3" = FAIL_OR_DIE ] && verdict="died (exit $rc): FAIL_OR_DIE"
    case "$verdict" in
        *"${3%_OR_DIE}"*) echo "$1: $verdict: as expected" ;;
        "") echo "$1: no verdict (crash? see $log): BROKEN"; fails=$((fails + 1)) ;;
        *) echo "$1: $verdict: WRONG (want $3)"; fails=$((fails + 1)) ;;
    esac
}
arm green "" PASS
arm no_gdn PN_Q4_VERIFY_RED=no_gdn FAIL
arm no_raw PN_Q4_VERIFY_RED=no_raw FAIL
arm no_ple PN_Q4_VERIFY_RED=no_ple FAIL
arm no_hist PN_Q4_VERIFY_RED=no_hist FAIL
arm pos PN_Q4_VERIFY_RED=pos FAIL
arm topk PN_Q4_VERIFY_RED=topk FAIL
arm accept PN_Q4_MTP_TEST_RED=accept FAIL
arm hist PN_Q4_MTP_RED=hist FAIL
arm win PN_Q4_MTP_TEST_RED=win FAIL
arm noend PN_Q4_MTP_TEST_RED=noend FAIL
arm pipe PN_Q4_MTP_RED=pipe FAIL_OR_DIE
if [ "$fails" -eq 0 ]; then echo "RED PASS"; else echo "RED FAIL ($fails)"; fi
exit $((fails > 0))
