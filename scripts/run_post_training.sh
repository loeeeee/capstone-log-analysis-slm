#!/usr/bin/env bash
# W4–5 post-training pipeline: filtered teacher data -> SFT set -> LoRA SFT ->
# base vs. SFT eval -> failure mining -> DPO -> DPO eval.
# Same script for the CPU pilot and the 7900 XT run; scale with env vars.
#
#   BASE=Qwen/Qwen2.5-1.5B-Instruct STRATEGY=compatibility_style ./scripts/run_post_training.sh
#   STAGES="sft eval_base eval_sft" ./scripts/run_post_training.sh   # subset of stages
#
# Env (defaults in brackets):
#   BASE [Qwen/Qwen2.5-1.5B-Instruct]  TAG [derived from BASE]
#   ABLATION [outputs/filter_ablation/filter-ablation-v1]  STRATEGY [compatibility_style]
#   RELABEL_POOL [${ABLATION}/filtered/schema_dedup/all_tasks.jsonl; empty disables]
#   ANOMALY_RATIO [1.5; normal:abnormal cap on SFT anomaly targets, empty disables]
#   EVAL_SETS [logeval logeval_anomaly loghub20 nl2query]  EVAL_TAG [none; suffix on eval run ids]
#   WRAP_FRAC [0.3; header-wrapped copies of this fraction of train parsing examples, 0 disables]
#   EXCLUDE_TASKS [none; e.g. rca]  VARIANT [none; suffix for the SFT set and run ids]
#   EPOCHS [3]  EVAL_LIMIT [300; LogEval anomaly always runs in full, 4000 lines]
#   MINE_LIMIT [all]  MINE_SAMPLES [6]  EVAL_BATCH [16]
#   RELABEL_TASKS [anomaly; e.g. anomaly,parsing,rca: repair these tasks from RELABEL_POOL]
#   MAX_PER_SHAPE [none; cap SFT train examples per masked input shape]
#   TASK_CAPS [none; e.g. parsing=300,anomaly=250]
#   TEACHER_PAIRS [0; 1 adds teacher-error pairs (chosen = public answer) to DPO]
#   EXTRA_PAIRS [none; space-separated pairs.jsonl files appended to the mined DPO pairs, e.g. the
#     summary pairs of capstone.training.summary_pairs; set DPO_SUFFIX to keep the plain DPO run]
# Recommended on the pooled qwen data (reports/teacher_data_qwen.md §9):
#   ABLATION=outputs/filter_ablation/filter-ablation-v3-qwen3.8-flash-next STRATEGY=compatibility_judge \
#   RELABEL_TASKS=anomaly,parsing,rca MAX_PER_SHAPE=3 TEACHER_PAIRS=1 ./scripts/run_post_training.sh
#   SEED [unset = config seed 13; set -> passed to SFT/DPO/GRPO and appended to run ids as -s<SEED>]
#   GRPO_POOL [${ABLATION}/filtered/schema_dedup/all_tasks.jsonl]  GRPO_MAX_STEPS [-1 = 1 epoch]
#   STAGES [sft_data sft eval_base eval_sft mine dpo eval_dpo]; optional: grpo eval_grpo
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PY:-$ROOT/.venv/bin/python}"
[ -x "$PY" ] || { echo "error: create .venv and pip install -e '.[dev,training,post]'" >&2; exit 1; }

BASE="${BASE:-Qwen/Qwen2.5-1.5B-Instruct}"
TAG="${TAG:-$(basename "$BASE" | tr 'A-Z' 'a-z' | sed 's/-instruct$//')}"
ABLATION="${ABLATION:-outputs/filter_ablation/filter-ablation-v1}"
STRATEGY="${STRATEGY:-compatibility_style}"
EPOCHS="${EPOCHS:-3}"
EVAL_LIMIT="${EVAL_LIMIT:-300}"
MINE_LIMIT="${MINE_LIMIT:-}"
MINE_SAMPLES="${MINE_SAMPLES:-6}"
EVAL_BATCH="${EVAL_BATCH:-16}"
ANOMALY_RATIO="${ANOMALY_RATIO-1.5}"
WRAP_FRAC="${WRAP_FRAC:-0.3}"
EVAL_SETS="${EVAL_SETS:-logeval logeval_anomaly loghub20 nl2query}"
EVAL_TAG="${EVAL_TAG:-}"   # suffix on eval run ids, e.g. to keep an earlier evaluation
has_set() { [[ " $EVAL_SETS " == *" $1 "* ]]; }
EXCLUDE_TASKS="${EXCLUDE_TASKS:-}"
VARIANT="${VARIANT:-}"
SUF="${VARIANT:+-$VARIANT}"
SEED="${SEED:-}"
SSUF="${SEED:+-s$SEED}"   # seed suffix for model runs (the SFT data set is seed-independent)
SEED_ARGS=(); [ -n "$SEED" ] && SEED_ARGS=(--set seed="$SEED")
STAGES="${STAGES:-sft_data sft eval_base eval_sft mine dpo eval_dpo}"
RELABEL_TASKS="${RELABEL_TASKS:-anomaly}"
MAX_PER_SHAPE="${MAX_PER_SHAPE:-}"
TASK_CAPS="${TASK_CAPS:-}"
TEACHER_PAIRS="${TEACHER_PAIRS:-0}"

SFT_DATA="data/sft/${STRATEGY}${SUF}"
SFT_RUN="sft-v1-${TAG}-${STRATEGY}${SUF}${SSUF}"
DPO_DATA="data/dpo/${SFT_RUN}"
DPO_RUN="dpo-v1-${TAG}-${STRATEGY}${SUF}${SSUF}${DPO_SUFFIX:-}"   # DPO_SUFFIX: DPO-only reruns
GRPO_RUN="grpo-v1-${TAG}-${STRATEGY}${SUF}${SSUF}${GRPO_SUFFIX:-}"
GRPO_POOL="${GRPO_POOL:-${ABLATION}/filtered/schema_dedup/all_tasks.jsonl}"
POOL="${ABLATION}/filtered/compatibility/all_tasks.jsonl"
# anomaly relabel-from-public-label (decision 2026-12-02); RELABEL_POOL= disables it
RELABEL_POOL="${RELABEL_POOL-${ABLATION}/filtered/schema_dedup/all_tasks.jsonl}"

has() { [[ " $STAGES " == *" $1 "* ]]; }

eval_model() {  # $1 run-id prefix, then extra predictor args
    local rid="$1${EVAL_TAG}"; shift
    local run=("$PY" -m capstone.eval.runner --predictor hf --base-model "$BASE" --batch-size "$EVAL_BATCH" "$@")
    if has_set logeval; then
        "${run[@]}" --tasks parsing,diagnosis,summary --set logeval --limit "$EVAL_LIMIT" --seed 7 \
            --run-id "${rid}_logeval"
    fi
    # anomaly: full set (143 abnormal / 4000); a 300-line sample holds only ~10 positives
    if has_set logeval_anomaly; then
        "${run[@]}" --tasks anomaly --set logeval --seed 7 --run-id "${rid}_logeval_anomaly"
    fi
    if has_set loghub20; then
        "${run[@]}" --set loghub20_parsing --limit "$EVAL_LIMIT" --seed 7 --run-id "${rid}_loghub20"
    fi
    if has_set nl2query; then
        "${run[@]}" --set nl2query --seed 7 --run-id "${rid}_nl2query"
    fi
}

if has sft_data; then
    echo "== SFT set from ${ABLATION}/filtered/${STRATEGY} =="
    "$PY" -m capstone.training.sft_data --filtered "${ABLATION}/filtered/${STRATEGY}/all_tasks.jsonl" --out "$SFT_DATA" \
        ${RELABEL_POOL:+--relabel-pool "$RELABEL_POOL"} ${ANOMALY_RATIO:+--anomaly-ratio "$ANOMALY_RATIO"} --wrap-frac "$WRAP_FRAC" \
        ${EXCLUDE_TASKS:+--exclude-tasks "$EXCLUDE_TASKS"} --relabel-tasks "$RELABEL_TASKS" \
        ${MAX_PER_SHAPE:+--max-per-shape "$MAX_PER_SHAPE"} ${TASK_CAPS:+--task-caps "$TASK_CAPS"}
fi
if has sft; then
    echo "== LoRA SFT ($BASE) =="
    "$PY" -m capstone.training.sft --set run_id="$SFT_RUN" --set base_model="$BASE" \
        --set data_dir="$SFT_DATA" --set train.epochs="$EPOCHS" "${SEED_ARGS[@]}"
fi
if has eval_base; then
    echo "== eval: base =="
    eval_model "base-${TAG}"
fi
if has eval_sft; then
    echo "== eval: SFT =="
    eval_model "${SFT_RUN}" --adapter "checkpoints/${SFT_RUN}/adapter"
fi
if has mine; then
    echo "== failure mining for DPO =="
    "$PY" -m capstone.training.dpo_pairs --pool "$POOL" --base-model "$BASE" \
        --adapter "checkpoints/${SFT_RUN}/adapter" --out "$DPO_DATA" --samples "$MINE_SAMPLES" \
        ${MINE_LIMIT:+--limit "$MINE_LIMIT"} ${RELABEL_POOL:+--relabel-pool "$RELABEL_POOL"} \
        --relabel-tasks "$RELABEL_TASKS"
fi
if has dpo; then
    echo "== DPO =="
    PAIRS="${DPO_DATA}/pairs.jsonl"
    if [ "$TEACHER_PAIRS" = "1" ]; then
        [ -n "$RELABEL_POOL" ] || { echo "error: TEACHER_PAIRS=1 needs RELABEL_POOL" >&2; exit 1; }
        "$PY" -m capstone.training.dpo_pairs --teacher-errors --pool "$RELABEL_POOL" \
            --out "${DPO_DATA}/teacher_errors" --relabel-tasks "$RELABEL_TASKS"
        PAIRS="${DPO_DATA}/pairs_with_teacher.jsonl"
        "$PY" -c 'import json,sys
with open(sys.argv[1], "w") as out:
    for p in sys.argv[2:]:
        for line in open(p):
            r = json.loads(line)
            out.write(json.dumps({k: r[k] for k in ("prompt", "chosen", "rejected")}, ensure_ascii=False) + "\n")' \
            "$PAIRS" "${DPO_DATA}/pairs.jsonl" "${DPO_DATA}/teacher_errors/pairs.jsonl"
    fi
    if [ -n "${EXTRA_PAIRS:-}" ]; then
        MERGED_PAIRS="${DPO_DATA}/pairs${DPO_SUFFIX:-_extra}.jsonl"
        cat "$PAIRS" $EXTRA_PAIRS > "$MERGED_PAIRS"
        echo "DPO pairs: $(wc -l < "$PAIRS") mined + extra from $EXTRA_PAIRS = $(wc -l < "$MERGED_PAIRS")"
        PAIRS="$MERGED_PAIRS"
    fi
    "$PY" -m capstone.training.dpo --set run_id="$DPO_RUN" --set base_model="$BASE" \
        --set sft_adapter="checkpoints/${SFT_RUN}/adapter" --set pairs="$PAIRS" "${SEED_ARGS[@]}"
fi
if has eval_dpo; then
    echo "== eval: DPO =="
    eval_model "${DPO_RUN}" --adapter "checkpoints/${SFT_RUN}/adapter" --adapter2 "checkpoints/${DPO_RUN}/adapter"
fi
if has grpo; then
    echo "== GRPO (verifiable rewards) =="
    "$PY" -m capstone.training.grpo --set run_id="$GRPO_RUN" --set base_model="$BASE" \
        --set sft_adapter="checkpoints/${SFT_RUN}/adapter" --set "pools=[\"${GRPO_POOL}\"]" \
        --set train.max_steps="${GRPO_MAX_STEPS:--1}" "${SEED_ARGS[@]}"
fi
if has eval_grpo; then
    echo "== eval: GRPO =="
    eval_model "${GRPO_RUN}" --adapter "checkpoints/${SFT_RUN}/adapter" --adapter2 "checkpoints/${GRPO_RUN}/adapter"
fi
echo "done: stages [$STAGES]"
