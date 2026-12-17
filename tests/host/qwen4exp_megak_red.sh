#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
# qwen4exp_megak_red.sh — the red proof for the Qwen4 decode megakernel segments (qwen4exp_cuda_megak.c and
# foundry's fc_megak): the megak and pmegak modes of tests/qwen4exp_slots_k80 on the real model (direct vs
# megakernel, every logits row's bits). Needs a CUDA host and six dies of three whole boards to run.
#
# Builds the bench once from a copy of HEAD (or of the tree, without git) and the foundry dir under
# build/megak_red/, then per mutation a copy with one file changed and rebuilt (each must FAIL its mode's rule;
# a crash or a build failure is broken):
#   key_no_seq     the segment key ignores which sequence a row is (one sequence's table replayed for another)
#   group_dep      an independent group opened before the MoE router runs on through the top-k and the expert
#                  gate / up that read its output (needed barriers dropped)
#   vg_off         foundry: every recorded op's grid one block short (an op's virtual grid off by one)
#   vb_skip        foundry: the interpreter's virtual-block loop skips each op's last block (PTX rebuilt: needs
#                  nvcc)
#   dx_nowait      dx mode: the device hand-off's destination does not wait for the source's copy
# The timeout red (a barrier that can never fill aborts, the pass fails, the handle falls back) is part of the
# megak mode itself (green).
#
# usage: [ONLY="arm ..."] [STAGE=build|run|both] tests/host/qwen4exp_megak_red.sh <foundry dir> <trunk> <engram>
#        <prompt ids>
#   STAGE=build builds every copy and stops (a build host); STAGE=run runs copies built before into WORK (the
#   K80 host; a missing copy is broken). env LENS (default 4100,2040,3000,1500), N_GEN (16), CAP (16384), DIES,
#   QWEN4EXP_KV; pmegak: PG_L (2048), SLOTS (2,4); PRISTINE = an already built Pantheon checkout to copy instead
#   of building; WORK (default build/megak_red); MAKE_ARGS (extra make variables, e.g. PORTABLE=1); NVCC.
set -u
foundry="$(cd "${1:?foundry dir}" && pwd)"
trunk=${2:-}; engram=${3:-}; prompt=${4:-}
repo="$(cd "$(dirname "$0")/../.." && pwd)"
work="${WORK:-$repo/build/megak_red}"
mkdir -p "$work" && work="$(cd "$work" && pwd)"   # absolute: the builds run under make -C
STAGE=${STAGE:-both}
LENS=${LENS:-4100,2040,3000,1500}; N_GEN=${N_GEN:-16}; CAP=${CAP:-16384}; DIES=${DIES:-0,1,2,3,4,5}
PG_L=${PG_L:-2048}; SLOTS=${SLOTS:-2,4}
gr=src/models/qwen4exp_cuda_graph.c
blk=src/models/qwen4exp_cuda_blocks.c
if [ "$STAGE" != build ] && [ -z "$prompt" ]; then echo "usage: $0 <foundry> <trunk> <engram> <prompt ids>"; exit 2; fi

snapshot() {
    if [ "$(git -C "$repo" rev-parse --show-toplevel 2>/dev/null)" = "$repo" ]; then
        git -C "$repo" archive HEAD | tar -x -C "$1"
    else
        (cd "$repo" && tar -c --exclude=./build --exclude='./tests/test_*[!.][!c]' .) | tar -x -C "$1"
    fi
}
# build <pantheon copy> <foundry dir>
build() {
    # shellcheck disable=SC2086
    make -C "$1" FOUNDRY="$2" USE_CUDA=1 ${MAKE_ARGS:-} tests/qwen4exp_slots_k80 -j"${JOBS:-2}" > "$1/build.log" 2>&1
}
want_arm() { case " green pgreen dxgreen ${ONLY:-key_no_seq group_dep vg_off vb_skip dx_nowait} " in *" $1 "*) return 0 ;; esac; return 1; }

if [ "$STAGE" != run ]; then
    rm -rf "$work" && mkdir -p "$work/pristine" "$work/foundry"
    if [ -n "${PRISTINE:-}" ]; then
        (cd "$PRISTINE" && tar -c --exclude=./build/megak_red .) | tar -x -C "$work/pristine"
    else
        snapshot "$work/pristine"
    fi
    (cd "$foundry" && tar -c --exclude=./build .) | tar -x -C "$work/foundry"
    if ! build "$work/pristine" "$work/foundry"; then
        echo "pristine build failed (see $work/pristine/build.log): BROKEN"; exit 1
    fi
fi

# mutate <arm> <pantheon|foundry> <file> <perl substitution> [ptx]: a built copy for the arm (STAGE != run)
mutate() {
    local name="$1" side="$2" file="$3" sub="$4" ptx="${5:-}" dir="$work/$1"
    [ "$STAGE" = run ] && return 0
    rm -rf "$dir" && mkdir -p "$dir" && cp -a "$work/pristine" "$dir/pantheon"
    local fdy="$work/foundry"
    if [ "$side" = foundry ]; then
        cp -a "$work/foundry" "$dir/foundry"; fdy="$dir/foundry"
        # it links the mutated foundry, and its PTX is regenerated from the copy: both rebuilt
        rm -rf "$dir/pantheon/tests/qwen4exp_slots_k80" "$dir/pantheon/build/ptx"
    fi
    local target="$dir/$side/$file"
    [ "$side" = foundry ] && target="$fdy/$file"
    cp "$target" "$dir/orig"
    perl -0pi -e "$sub" "$target"
    if cmp -s "$dir/orig" "$target"; then echo "$name: mutation did not apply: BROKEN"; return 1; fi
    if [ -n "$ptx" ] && ! make -C "$fdy/cuda_kernels" ${NVCC:+NVCC="$NVCC"} > "$dir/ptx.log" 2>&1; then
        echo "$name: PTX rebuild failed (see $dir/ptx.log): BROKEN"; return 1
    fi
    if ! build "$dir/pantheon" "$fdy"; then echo "$name: build failed (see $dir/pantheon/build.log): BROKEN"; return 1; fi
}

# run <arm> <mode megak|pmegak> <expect PASS|FAIL>
run() {
    local name="$1" mode="$2" want="$3" bin="$work/$1/pantheon/tests/qwen4exp_slots_k80"
    [ "$STAGE" = build ] && return 0
    case "$name" in green|pgreen|dxgreen) bin="$work/pristine/tests/qwen4exp_slots_k80" ;; esac
    if [ ! -x "$bin" ]; then echo "$name: $bin not built: BROKEN"; return 1; fi
    local lens=$LENS slots=1 rule=MEGAK_RULE
    [ "$mode" = pmegak ] && lens=$PG_L slots=$SLOTS rule=PMEGAK_RULE
    [ "$mode" = dx ] && rule=DX_RULE
    local basic=; [ "$name" != green ] && [ "$mode" = megak ] && basic=1
    env ${basic:+QWEN4EXP_MK_BASIC=1} "$bin" "$trunk" "$engram" "$prompt" "$mode" "$CAP" "$lens" "$N_GEN" "$slots" \
        256 "$DIES" > "$work/$name.log" 2>&1
    local verdict
    verdict=$(grep -o "^$rule [A-Z]*" "$work/$name.log")
    grep -E '^MEGAK arm=|^MEGAK red=|^PMEGAK N=[0-9]* arm=|^DX arm=|^DX pipe' "$work/$name.log" | grep -vE 'arm=(direct|pipe_direct|slots_direct) '
    case "$verdict" in
        "$rule $want") echo "$name: $verdict (expected $want) OK" ;;
        *) echo "$name: '${verdict:-no verdict}' (expected $want) WRONG"; return 1 ;;
    esac
}

# arm <name> <mode> <expect> [<side> <file> <substitution> [ptx]]
arm() {
    want_arm "$1" || return 0
    if [ $# -gt 3 ]; then mutate "$1" "$4" "$5" "$6" "${7:-}" || return 1; fi
    run "$1" "$2" "$3"
}

unset QWEN4EXP_MK_BASIC
fail=0
arm green megak PASS || fail=1
arm pgreen pmegak PASS || fail=1
arm key_no_seq megak FAIL pantheon $gr 's{return memcmp\(a->seq, b->seq, \(size_t\)a->n \* sizeof\(int\)\) == 0;}{return 1;}' || fail=1
arm group_dep megak FAIL pantheon $blk 's{(    if \(pn_q4c_matvec_n\(c, &d->router, s->m, s->logits_r, n\) != 0\))}{    pn_q4c_mk_group_begin(g, c, 1);\n$1}' || fail=1
arm vg_off megak FAIL foundry cuda/fc_megak.c 's{    op\.gx = gx;\n}{    op.gx = gx > 1 ? gx - 1 : gx;\n}' || fail=1
arm dxgreen dx PASS || fail=1
arm dx_nowait dx FAIL pantheon src/models/qwen4exp_cuda_devxfer.c 's{ \|\| fc_event_wait_ctx\(dst_ctx, x->ready\) != 0 \|\|\n}{ ||\n}' || fail=1
arm vb_skip megak FAIL foundry cuda_kernels/megak_interp.cu 's{fc_mk_v < fc_mk_nvb; fc_mk_v \+= gridDim\.x\)}{fc_mk_v + 1 < fc_mk_nvb; fc_mk_v += gridDim.x)}' ptx || fail=1
echo "qwen4exp_megak_red: $([ "$STAGE" = build ] && echo BUILT || true) $([ $fail -eq 0 ] && echo PASS || echo FAIL)"
exit $fail
