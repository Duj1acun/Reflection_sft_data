#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "Usage: bash R_grpo_sft/data_pipeline/run_pipeline.sh <student-config.env>" >&2
    exit 2
fi

CONFIG_FILE="$1"
if [[ ! -f "${CONFIG_FILE}" ]]; then
    echo "[ERROR] config not found: ${CONFIG_FILE}" >&2
    exit 2
fi

# shellcheck disable=SC1090
source "${CONFIG_FILE}"

: "${STUDENT_MODEL:?Set STUDENT_MODEL in config}"
: "${STUDENT_NAME:?Set STUDENT_NAME in config}"
: "${OUTPUT_ROOT:?Set OUTPUT_ROOT in config}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
SOURCE_JSONL="${OUTPUT_ROOT}/00_source/big_math_hard.jsonl"
ROLLOUT_JSONL="${OUTPUT_ROOT}/01_student/${STUDENT_NAME}.jsonl"
TEACHER_JSONL="${OUTPUT_ROOT}/02_teacher/${STUDENT_NAME}__minimax_m3.jsonl"
FINAL_DIR="${OUTPUT_ROOT}/03_sft"

mkdir -p "${OUTPUT_ROOT}/00_source" "${OUTPUT_ROOT}/01_student" "${OUTPUT_ROOT}/02_teacher" "${FINAL_DIR}"

if [[ "${REBUILD_SOURCE:-0}" == "1" || ! -s "${SOURCE_JSONL}" ]]; then
    SOURCE_ARGS=(
        --output "${SOURCE_JSONL}"
        --dataset "${SOURCE_DATASET:-SynthLabsAI/Big-Math-RL-Verified}"
        --split "${SOURCE_SPLIT:-train}"
        --hard-max-solve-rate "${HARD_MAX_SOLVE_RATE:-0.5}"
        --source-limit "${SOURCE_LIMIT:-30000}"
        --order "${SOURCE_ORDER:-shuffle}"
        --seed "${DATA_SEED:-42}"
    )
    if [[ -n "${SOURCE_INPUT_JSONL:-}" ]]; then
        SOURCE_ARGS+=( --input-jsonl "${SOURCE_INPUT_JSONL}" )
    fi
    "${PYTHON_BIN}" -m R_grpo_sft.data_pipeline.prepare_source "${SOURCE_ARGS[@]}"
else
    echo "[source] reuse ${SOURCE_JSONL}"
fi

"${PYTHON_BIN}" -m R_grpo_sft.data_pipeline.generate_student_rollouts \
    --input "${SOURCE_JSONL}" \
    --output "${ROLLOUT_JSONL}" \
    --student-model "${STUDENT_MODEL}" \
    --student-name "${STUDENT_NAME}" \
    --model-family "${MODEL_FAMILY:-auto}" \
    --temperature "${STUDENT_TEMPERATURE:-0.5}" \
    --top-p "${STUDENT_TOP_P:-1.0}" \
    --max-tokens "${STUDENT_MAX_TOKENS:-2048}" \
    --max-model-len "${STUDENT_MAX_MODEL_LEN:-4096}" \
    --tensor-parallel-size "${STUDENT_TP:-1}" \
    --gpu-memory-utilization "${STUDENT_GPU_MEMORY_UTILIZATION:-0.85}" \
    --batch-size "${STUDENT_BATCH_SIZE:-128}" \
    --seed "${DATA_SEED:-42}" \
    --limit "${PIPELINE_LIMIT:-0}"

TEACHER_ARGS=(
    --input "${ROLLOUT_JSONL}"
    --output "${TEACHER_JSONL}"
    --model "${TEACHER_MODEL:-MiniMax-M3}"
    --endpoint "${MINIMAX_ENDPOINT:-https://api.minimax.io/v1/text/chatcompletion_v2}"
    --workers "${TEACHER_WORKERS:-8}"
    --timeout "${TEACHER_TIMEOUT:-180}"
    --max-tokens "${TEACHER_MAX_TOKENS:-4096}"
    --temperature "${TEACHER_TEMPERATURE:-0.2}"
    --retries "${TEACHER_RETRIES:-5}"
    --limit "${PIPELINE_LIMIT:-0}"
)
if [[ "${RETRY_REJECTED:-0}" == "1" ]]; then
    TEACHER_ARGS+=( --retry-rejected )
fi
if [[ "${MINIMAX_USE_JSON_SCHEMA:-0}" == "1" ]]; then
    TEACHER_ARGS+=( --use-json-schema )
fi
"${PYTHON_BIN}" -m R_grpo_sft.data_pipeline.synthesize_teacher "${TEACHER_ARGS[@]}"

BUILD_ARGS=(
    --rollouts "${ROLLOUT_JSONL}"
    --teacher "${TEACHER_JSONL}"
    --output-dir "${FINAL_DIR}"
    --reflective-target "${REFLECTIVE_TARGET:-7632}"
    --perfect-target "${PERFECT_TARGET:-2057}"
    --seed "${DATA_SEED:-42}"
)
if [[ "${STRICT_QUOTAS:-0}" == "1" ]]; then
    BUILD_ARGS+=( --strict-quotas )
fi
"${PYTHON_BIN}" -m R_grpo_sft.data_pipeline.build_sft_data "${BUILD_ARGS[@]}"

VALIDATE_ARGS=(
    --reflection "${FINAL_DIR}/reasoning_outputs.jsonl"
    --perfect "${FINAL_DIR}/reflection_data_prepared_perfect.jsonl"
    --report "${FINAL_DIR}/validation_report.json"
)
if [[ "${STRICT_QUOTAS:-0}" == "1" ]]; then
    VALIDATE_ARGS+=(
        --expected-reflective "${REFLECTIVE_TARGET:-7632}"
        --expected-perfect "${PERFECT_TARGET:-2057}"
    )
fi
if [[ -n "${HELDOUT_JSONL:-}" ]]; then
    IFS=',' read -r -a HELDOUT_FILES <<< "${HELDOUT_JSONL}"
    for heldout in "${HELDOUT_FILES[@]}"; do
        VALIDATE_ARGS+=( --heldout-jsonl "${heldout}" )
    done
fi
"${PYTHON_BIN}" -m R_grpo_sft.data_pipeline.validate_sft_data "${VALIDATE_ARGS[@]}"

echo "[done] Phase 1/2 data: ${FINAL_DIR}"
