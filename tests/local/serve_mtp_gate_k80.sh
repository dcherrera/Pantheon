    local t p k
    IFS=, read -r t p k <<< "$SAMPLING"
    [ "$(cat "$d/sampling.txt")" = "\"sampling_defaults\":{\"temperature\":$t,\"top_p\":$p,\"top_k\":$k}" ] ||
        { note "$arm: FAIL serve sampling defaults $(cat "$d/sampling.txt") are not $SAMPLING"; return 1; }
#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# @file serve_mtp_gate_k80.sh
# @brief The serve gate for Qwen4 MTP speculative decoding (--mtp-file): a real `pantheon serve` of
#        Qwen4 on six dies, driven by Argus bench_stream at temperature 0, once per arm:
#          off    no MTP head (the reference)
#          on     --mtp-file <mtp>: a solo decoding seat speculates
#          d1     on, QWEN35_MTP_DMAX=1: depth pinned to 1 (vs the controller's pick)
#          nogram on, PN_MTP_GRAMMAR=0: a tool turn decodes plain
#          red    on, PN_MTP_RED=1: drafts kept unchecked (its hashes MUST differ from off)
#          soff / son / sd1  off / on / d1 at the real sampling defaults: the client sends no temperature,
#                 the serve has SAMPLING as the model's defaults (Qwen4's catalog profile); their speeds
#                 are the real-use numbers. Each also sends 3 seeded requests (reproducible; with TOOLS
#                 2 more, seeded tool turns under the tool grammar): son / sd1
#                 must match soff's hashes (exact under sampling). stopk = son with PN_Q4_VERIFY_RED=topk
#                 (top-k verify rows + the plain row's refill), information only.
#          sold   son on the PR 313 schedule (history row by row, qwen35 priors, no confidence cut, argmax
#                 drafts, every prompt row: PN_Q4_MTP_HIST_ROWS=1 PN_Q4_MTP_PRIORS=0 PN_Q4_MTP_CUT=0
#                 QWEN35_MTP_COUPLE=0 PN_Q4_MTP_HIST_W=0)
#          sw / onw  son / on with the prefill history window PN_Q4_MTP_HIST_W=$HIST_W (0: every row)
#          sled   son with the engine's step ledger (PN_QWEN4_STEP_LEDGER): wall, drain and launches per pass
#                 kind and rows, in gate.txt
#          sprobe / gprobe  son / on with PN_MTP_PROBE=1 (per-draft acceptance: live, argmax, coupled,
#                 rejection-sampling bound; the probe's host work slows them, so their speeds are not used)
#        Phases: solo  seats s1..s4 each alone, a ~1.7k-token prompt, N_GEN tokens;
#                tool  two tool turns on s3 alone with TOOLS (a JSON tool-schema array; the tool grammar
#                      is live);
#                k=2   s1, s2 together (two seats: plain decode, pipelined).
#        Every request's greedy token hash (PN_SERVE_TOKEN_HASH) goes to <out>/<arm>/hashes.txt. GATE PASS
#        needs: every arm but red identical to off; red different; "on" ran MTP cycles that kept drafts
#        ([spec] mtp-cuda request lines); no failed cycle or refusal in a serve log. Per arm and phase the
#        decode tok/s, TTFT and the turn's total time go to <out>/speeds.txt.
#        MTP file "-": the model's own MTP head (--mtp; Qwen3.6), for the same arms on another model.
#
# Usage (staged checkout on the K80 bank, these dies idle):
#   ARGUS_BENCH=<bench_stream> CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,5,6,7,8,9 \
#     tests/local/serve_mtp_gate_k80.sh <model> <mtp file> <dies> <out dir>
# Optional: ARMS ("off on nogram red"), PORT (8417), CTX (32768), KV (f16), N_GEN (128), TOOLS (file).
#           SAMPLING ("0.6,0.95,20": temperature, top_p, top_k), HIST_W (0)
set -u
cd "$(dirname "$0")/../.." || exit 1
model=${1:?model}; mtp=${2:?mtp file}; dies=${3:?dies}; out=${4:?out dir}
bench=${ARGUS_BENCH:?ARGUS_BENCH=<path to Argus bench_stream>}
ARMS=${ARMS:-off on nogram red}; PORT=${PORT:-8417}; CTX=${CTX:-32768}; KV=${KV:-f16}; N_GEN=${N_GEN:-128}
TOOLS=${TOOLS:-}
SAMPLING=${SAMPLING:-0.6,0.95,20}
HIST_W=${HIST_W:-0}
head=(--mtp-file "$mtp")
[ "$mtp" = - ] && head=(--mtp)
mkdir -p "$out" || exit 2

prompt() {  # prompt <file> <bytes> <src> <ask>
    { head -c "$2" "$3" | iconv -c -f UTF-8 -t UTF-8; printf '\n\n%s\n' "$4"; } > "$1"
}
ask='Explain what the code above does, function by function.'
prompt "$out/p1.txt" 6000 src/serve/batch_sched.c "$ask"
prompt "$out/p2.txt" 6000 src/serve/serve_generation.c "$ask"
prompt "$out/p3.txt" 6000 src/models/qwen4exp_forward_cuda.c "$ask"
prompt "$out/p4.txt" 6000 src/serve/openai_chat.c "$ask"
printf 'Find where pn_qwen4exp_cuda_verify is defined in this repository and read that file. Use the tools.\n' \
    > "$out/tool.txt"
printf 'List the files in src/serve, then read batch_sched_spec.c. Use the tools.\n' > "$out/tool2.txt"

fail=0
note() { echo "$*" | tee -a "$out/gate.txt"; }
: > "$out/gate.txt"
: > "$out/speeds.txt"

run_arm() {  # run_arm <arm>: one serve, every phase; hashes into $out/<arm>/hashes.txt
    local arm=$1 d="$out/$1" extra=() envs=() temp=()
    case $arm in
        off) ;;
        on) extra=("${head[@]}") ;;
        d1) extra=("${head[@]}"); envs=(QWEN35_MTP_DMAX=1) ;;
        nogram) extra=("${head[@]}"); envs=(PN_MTP_GRAMMAR=0) ;;
        red) extra=("${head[@]}"); envs=(PN_MTP_RED=1) ;;
        onw) extra=("${head[@]}"); envs=(PN_Q4_MTP_HIST_W="$HIST_W") ;;
        gprobe) extra=("${head[@]}"); envs=(PN_MTP_PROBE=1) ;;
        soff) temp=(--temperature -1) ;;
        son) extra=("${head[@]}"); temp=(--temperature -1) ;;
        sd1) extra=("${head[@]}"); envs=(QWEN35_MTP_DMAX=1); temp=(--temperature -1) ;;
        stopk) extra=("${head[@]}"); envs=(PN_Q4_VERIFY_RED=topk); temp=(--temperature -1) ;;
        sold) extra=("${head[@]}"); temp=(--temperature -1)
              envs=(PN_Q4_MTP_HIST_ROWS=1 PN_Q4_MTP_PRIORS=0 PN_Q4_MTP_CUT=0 QWEN35_MTP_COUPLE=0 PN_Q4_MTP_HIST_W=0) ;;
        sw) extra=("${head[@]}"); envs=(PN_Q4_MTP_HIST_W="$HIST_W"); temp=(--temperature -1) ;;
        sprobe) extra=("${head[@]}"); envs=(PN_MTP_PROBE=1); temp=(--temperature -1) ;;
        sled) extra=("${head[@]}"); envs=(PN_QWEN4_STEP_LEDGER="$d/ledger.tsv"); temp=(--temperature -1) ;;
        *) note "unknown arm $arm"; return 1 ;;
    esac
    rm -rf "$d" && mkdir -p "$d"
    env "${envs[@]}" PN_SERVE_TOKEN_HASH=1 QWEN35_BS_STATS=1 setsid ./pantheon serve \
        --model "$model" --name q4 --dies "$dies" --ctx-cap "$CTX" --kv-type "$KV" --max-sessions 4 \
        --sampling "$SAMPLING" "${extra[@]}" --reasoning-budget 0 --host 127.0.0.1 --port "$PORT" > "$d/serve.log" 2>&1 < /dev/null &
    local pid=$!
    for _ in $(seq 1 1800); do
        kill -0 "$pid" 2>/dev/null || { note "$arm: serve exited"; tail -5 "$d/serve.log"; return 1; }
        curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null && break
        sleep 1
    done
    # the model's defaults as the serve reports them (what a request without a temperature draws with)
    curl -s "http://127.0.0.1:$PORT/admin/models" | grep -o '"sampling_defaults":{[^}]*}' > "$d/sampling.txt"
    client() {  # client <name> <prompt> <session> <max tokens> [tools file]
        exec env ARGUS_BASE="http://127.0.0.1:$PORT/v1" ARGUS_MODEL=q4 ARGUS_MAX_TOKENS="$4" \
            ARGUS_SESSION_ID="$3" ARGUS_BENCH_TOKLOG="$d/$1.tok" ${5:+ARGUS_BENCH_TOOLS="$5"} \
            "$bench" "${temp[@]}" "$2" > "$d/$1.out" 2>&1
    }
    hashes_since() {  # hashes_since <from line> <count>
        for _ in $(seq 1 60); do
            [ "$(tail -n +"$1" "$d/serve.log" | grep -c '^\[serve\] token hash ')" -ge "$2" ] && return 0
            sleep 1
        done
    }
    phase_hashes() {  # phase_hashes <phase> <from line> <count>
        hashes_since "$2" "$3"
        tail -n +"$2" "$d/serve.log" | sed -n 's/^\[serve\] token hash slot=[0-9]* sid=\([^ ]*\) n=\([0-9]*\) fnv1a=\([0-9a-f]*\)$/\1 \2 \3/p' |
            sort | awk -v ph="$1" '{ print ph, $0 }' >> "$d/hashes.txt"
    }
    speed() {  # speed <phase> <client name>: the bench's decode tok/s, tokens, TTFT, the turn's time
        local f
        f=$(grep -o 'DECODE_TPS=[0-9.]*\|TOTAL_TOK=[0-9]*\|TTFT=[0-9.]*s\|TOTAL_TIME=[0-9.]*s' "$d/$2.out" |
            awk -F= '!seen[$1]++' | sort | tr '\n' ' ')
        echo "$arm $1 $2 $(echo "$f" | grep -o 'DECODE_TPS=[^ ]*') $(echo "$f" | grep -o 'TOTAL_TOK=[^ ]*') $(echo "$f" | grep -o 'TTFT=[^ ]*') $(echo "$f" | grep -o 'TOTAL_TIME=[^ ]*')" \
            >> "$out/speeds.txt"
    }
    : > "$d/hashes.txt"
    local from
    from=$(($(wc -l < "$d/serve.log") + 1))
    for i in 1 2 3 4; do
        (client "solo_s$i" "$out/p$i.txt" "s$i" "$N_GEN")
        hashes_since "$from" "$i"
        speed solo "solo_s$i"
    done
    phase_hashes solo "$from" 4
    local n_tool=0
    if [ -n "$TOOLS" ]; then
        from=$(($(wc -l < "$d/serve.log") + 1))
        (client tool_s1 "$out/tool.txt" s3 "$N_GEN" "$TOOLS")   # s1..s4 hold all 4 sessions
        hashes_since "$from" 1
        speed tool tool_s1
        (client tool_s2 "$out/tool2.txt" s3 "$N_GEN" "$TOOLS")
        phase_hashes tool "$from" 2
        speed tool tool_s2
        n_tool=2
    fi
    from=$(($(wc -l < "$d/serve.log") + 1))
    local pids=()
    for i in 1 2; do (client "k2_s$i" "$out/p$i.txt" "s$i" "$N_GEN") & pids+=($!); done
    wait "${pids[@]}"
    phase_hashes k2 "$from" 2
    for i in 1 2; do speed k2 "k2_s$i"; done
    if [ "${arm#s}" != "$arm" ]; then   # seeded sampled requests: reproducible, so MTP must match soff
        : > "$d/seeded.txt"
        for sd in 7 11 13; do
            from=$(($(wc -l < "$d/serve.log") + 1))
            curl -s -o "$d/seeded_$sd.json" -H 'Content-Type: application/json' \
                "http://127.0.0.1:$PORT/v1/chat/completions" -d "{\"model\":\"q4\",\"max_tokens\":$N_GEN,\"seed\":$sd,\"session_id\":\"s4\",\
\"messages\":[{\"role\":\"user\",\"content\":\"Write a short story about a lighthouse keeper and a storm.\"}]}"
            hashes_since "$from" 1
            tail -n +"$from" "$d/serve.log" |
                sed -n 's/^\[serve\] token hash slot=[0-9]* sid=[^ ]* n=\([0-9]*\) fnv1a=\([0-9a-f]*\)$/\1 \2/p' |
                head -1 | sed "s/^/seed$sd /" >> "$d/seeded.txt"
        done
        for sd in 17 19; do   # seeded tool turns: the tool grammar on, under sampling
            [ -n "$TOOLS" ] || break
            from=$(($(wc -l < "$d/serve.log") + 1))
            curl -s -o "$d/seeded_$sd.json" -H 'Content-Type: application/json' \
                "http://127.0.0.1:$PORT/v1/chat/completions" -d "{\"model\":\"q4\",\"max_tokens\":$N_GEN,\"seed\":$sd,\"session_id\":\"s4\",\
\"tools\":$(cat "$TOOLS"),\"messages\":[{\"role\":\"user\",\"content\":\"$(cat "$out/tool.txt")\"}]}"
            hashes_since "$from" 1
            tail -n +"$from" "$d/serve.log" |
                sed -n 's/^\[serve\] token hash slot=[0-9]* sid=[^ ]* n=\([0-9]*\) fnv1a=\([0-9a-f]*\)$/\1 \2/p' |
                head -1 | sed "s/^/toolseed$sd /" >> "$d/seeded.txt"
        done
    fi
    kill -TERM "$pid" 2>/dev/null
    for _ in $(seq 1 60); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -KILL "$pid" 2>/dev/null
    local cycles kept errs want=$((6 + n_tool))
    cycles=$(sed -n 's/.*\[spec\] mtp-cuda request: \([0-9]*\) cycles.*/\1/p' "$d/serve.log" | awk '{ s += $1 } END { print s + 0 }')
    kept=$(sed -n 's/.*cycles, [0-9]* drafts, \([0-9]*\) accepted.*/\1/p' "$d/serve.log" | awk '{ s += $1 } END { print s + 0 }')
    errs=$(grep -Ec 'MTP cycle failed|speculative step failed|refused: a verify waits|decode_slots failed|MTP draft: sequence' "$d/serve.log")
    note "$arm: $(wc -l < "$d/hashes.txt") hashes (want $want), MTP cycles $cycles kept drafts $kept, errors $errs"
    [ -s "$d/ledger.tsv" ] && awk -F'\t' -v a="$arm" '{ k = ""; w = 0; l = 0; d = 0
            for (i = 1; i <= NF; i++) { split($i, f, "="); if (f[1] == "kind") k = f[2]; if (f[1] == "n") k = k "/" f[2]
                if (f[1] == "wall") w = f[2]; if (f[1] == "launches") l = f[2]; if (f[1] == "drain_ms") d = f[2] }
            if (k != "") { s[k] += w; c[k]++; L[k] += l; D[k] += d } }
        END { for (k in s) if (c[k] > 20) printf "  %s ledger %s passes=%d wall_ms=%.2f drain_ms=%.2f launches=%.0f\n",
                  a, k, c[k], s[k] / c[k], D[k] / c[k], L[k] / c[k] }' "$d/ledger.tsv" | sort | tee -a "$out/gate.txt"
    grep '\[spec\] mtp-cuda request\|\[spec\] mtp-cuda history\|\[spec\] mtp-cuda coupled' "$d/serve.log" | sed "s/^/  $arm /" >> "$out/gate.txt"
    grep '^MTP PROBE' "$d/serve.log" | tail -12 | sed "s/^/  $arm /" >> "$out/gate.txt"
    [ "$(wc -l < "$d/hashes.txt")" = "$want" ] || { note "$arm: FAIL hash count"; return 1; }
    [ "$errs" = 0 ] || { note "$arm: FAIL cycle / step errors in serve.log"; return 1; }
    local t p k
    IFS=, read -r t p k <<< "$SAMPLING"
    [ "$(cat "$d/sampling.txt")" = "\"sampling_defaults\":{\"temperature\":$t,\"top_p\":$p,\"top_k\":$k}" ] ||
        { note "$arm: FAIL serve sampling defaults '$(cat "$d/sampling.txt")' are not $SAMPLING"; return 1; }
    case $arm in
        on | d1 | red | son | sd1 | stopk | onw | gprobe | sw | sprobe | sold | sled)
            [ "$cycles" -gt 0 ] && [ "$kept" -gt 0 ] || { note "$arm: FAIL no MTP cycle kept a draft"; return 1; } ;;
        off | soff) [ "$cycles" = 0 ] || { note "$arm: FAIL MTP cycles without a head"; return 1; } ;;
    esac
    return 0
}

ref=""
for arm in $ARMS; do
    run_arm "$arm" || fail=1
    h="$out/$arm/hashes.txt"
    if [ "$arm" = off ]; then
        ref=$h
    elif [ -z "$ref" ]; then
        note "$arm: no off arm to compare with"; fail=1
    elif [ "${arm#s}" != "$arm" ]; then   # sampled: seeded requests vs soff's (stopk: information only)
        s="$out/$arm/seeded.txt"
        if [ "$arm" = soff ]; then   # sampling must be live, or son / sd1 matching it proves nothing
            sref=$s
            want_s=3; [ -z "$TOOLS" ] || want_s=5   # + the seeded tool turns
            [ "$(wc -l < "$s")" = "$want_s" ] || { note "soff: FAIL $(wc -l < "$s") seeded hashes (want $want_s)"; fail=1; }
            [ "$(awk '{ print $3 }' "$s" | sort -u | wc -l)" -ge 2 ] ||
                { note "soff: FAIL seeds 7 / 11 / 13 gave one hash (the draws are not sampled)"; fail=1; }
            if cmp -s <(grep '^solo ' "$ref") <(grep '^solo ' "$h"); then
                note "soff: FAIL solo hashes identical to greedy off (the serve decoded greedy)"; fail=1
            else note "soff: solo hashes differ from greedy off (sampling live)"; fi
        elif [ -z "${sref:-}" ]; then
            note "$arm: no soff arm to compare with"; fail=1
        elif [ "$arm" = stopk ]; then
            if cmp -s "$sref" "$s"; then note "stopk: seeded hashes identical to soff (no refill hit a verify row)"
            else note "stopk: seeded hashes differ from soff (the bug the full verify rows fix)"; fi
        elif [ "$(wc -l < "$s")" = 3 ] && cmp -s "$sref" "$s"; then
            note "$arm: seeded sampled hashes identical to soff"
        else
            note "$arm: FAIL seeded sampled hashes differ from soff:"; diff "$sref" "$s" | tee -a "$out/gate.txt"; fail=1
        fi
    elif [ "$arm" = red ]; then
        if cmp -s "$ref" "$h"; then note "red: FAIL hashes identical to off (the gate cannot fail)"; fail=1
        else note "red: hashes differ from off, as they must"; fi
    elif cmp -s "$ref" "$h"; then
        note "$arm: hashes identical to off"
    else
        note "$arm: FAIL hashes differ from off:"; diff "$ref" "$h" | tee -a "$out/gate.txt"; fail=1
    fi
done
cat "$out/speeds.txt" | tee -a "$out/gate.txt"
note "GATE $([ $fail -eq 0 ] && echo PASS || echo FAIL)"
exit $fail
