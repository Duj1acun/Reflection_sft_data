#!/usr/bin/env bash
# Qwen2.5-1.5B-Instruct 实验流水线（6 阶段，单 GPU 顺序，nohup 后台）
# 与 run_qwen3b_sft_sweep_pipeline.sh 结构同源，区别：
#   - 多了 STAGE 0：plain-prompt math500 baseline（拿到与 3B 66.8% 同口径的 1.5B-Instruct 基准）
#   - BASE 改成 Qwen2.5-1.5B-Instruct，所有输出在独立的 qwen25_1.5b_instruct/ 命名空间
#   - 默认绑定 GPU7（用户指定）
#
# 6 阶段：
#   0. eval_math500_baseline.py            : 纯 base + 普通 prompt (math500_grpo_fixed.jsonl)，无 LoRA，单轮 max_new=3072
#   1. train_phase1_extend.py              : phase1 重训，保留全 ckpt
#   2. eval_compliance_all_qwen3b.py       : phase1 代理筛（脚本名带 qwen3b，但实际全 env 参数化、对任意 Qwen 都 work）
#   3. eval_math500_phase2_math15.py       : phase1 math500 反思 harness 扫描 + 选最佳（含 compliance 下限）
#      + merge_best_math15_adapter.py      : 复制最佳 phase1 LoRA（不合并）
#   4. train_phase2_math15_extend.py       : phase2 续训（从 phase1_sweep/math500_best/best），保留全 ckpt
#   5. eval_math500_phase2_math15.py + merge_best_math15_adapter.py : math500 反思 harness 扫描 + 合并最佳
#
# 用法:
#   bash run_qwen1.5b_instruct_sweep_pipeline.sh          # 默认 GPU7
#   bash run_qwen1.5b_instruct_sweep_pipeline.sh 7
set -eu

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

BASE_15B="/ssd/data/wangruxin/hf_cache/Qwen2.5-1.5B-Instruct"
RUN_LOG_DIR="${RUN_LOG_DIR:-logs/qwen25_1.5b_instruct_sweep/run}"
mkdir -p "${RUN_LOG_DIR}"

GPU="${1:-${CUDA_VISIBLE_DEVICES:-7}}"
TS="$(date '+%Y%m%d_%H%M%S')"
LOG_FILE="${RUN_LOG_DIR}/pipeline_gpu${GPU}_${TS}.log"
PID_FILE="${RUN_LOG_DIR}/pipeline_gpu${GPU}_${TS}.pid"

export CUDA_VISIBLE_DEVICES="${GPU}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
PYTHON_BIN="${PYTHON_BIN:-python}"

setsid nohup bash -c '
set -euo pipefail
cd "'"${SCRIPT_DIR}"'"
PY="'"${PYTHON_BIN}"'"
BASE_15B="'"${BASE_15B}"'"

echo "[$(date "+%F %T")] === STAGE 0/5: plain-prompt baseline math500 (no LoRA, no reflection) ==="
BASE_MODEL="${BASE_15B}" OUTPUT_DIR="logs/math500_qwen1.5b_instruct_baseline_plain" \
  "${PY}" -u eval_math500_baseline.py --tag qwen2.5-1.5b-instruct-base

echo "[$(date "+%F %T")] === STAGE 1/5: phase1 retrain (keep all ckpt) ==="
MODEL_ID="${BASE_15B}" \
OUTPUT_DIR="outputs/qwen25_1.5b_instruct/phase1_sweep" \
LOG_DIR="logs/qwen25_1.5b_instruct_sweep/phase1" \
SAVE_STEPS="50" \
NUM_TRAIN_EPOCHS="1" \
LEARNING_RATE="5e-5" \
WARMUP_RATIO="0.05" \
LORA_R="8" LORA_ALPHA="16" LORA_TARGETS="attn" \
PERFECT_OVERSAMPLE="3" \
"${PY}" -u train_phase1_extend.py

echo "[$(date "+%F %T")] === STAGE 2/5: phase1 screen (compliance within eval_loss window) ==="
MODEL_ID="${BASE_15B}" \
CKPT_DIR="outputs/qwen25_1.5b_instruct/phase1_sweep" \
BEST_DIR="outputs/qwen25_1.5b_instruct/phase1_sweep/best" \
SUMMARY_PATH="logs/qwen25_1.5b_instruct_sweep/phase1/phase1_screen_summary.json" \
"${PY}" -u eval_compliance_all_qwen3b.py

echo "[$(date "+%F %T")] === STAGE 3/5: phase1 math500 sweep + select best (compliance>=60%) ==="
BASE_MODEL_ID="${BASE_15B}" "${PY}" -u eval_math500_phase2_math15.py \
  --no-existing \
  --base-model "${BASE_15B}" \
  --checkpoint-root outputs/qwen25_1.5b_instruct/phase1_sweep \
  --output-dir logs/math500_qwen1.5b_instruct_phase1_sweep_eval \
  --compliance-min 0.30 \
  --w-acc 1.0 --w-direct 0.5 --w-refl 0.5
"${PY}" -u merge_best_math15_adapter.py \
  --base-model "${BASE_15B}" \
  --best-json logs/math500_qwen1.5b_instruct_phase1_sweep_eval/best_checkpoint.json \
  --output-root outputs/qwen25_1.5b_instruct/phase1_sweep/math500_best \
  --skip-merge \
  --overwrite

echo "[$(date "+%F %T")] === STAGE 4/5: phase2 continue from math500-best phase1 (keep all ckpt) ==="
MODEL_ID="${BASE_15B}" \
START_ADAPTER="outputs/qwen25_1.5b_instruct/phase1_sweep/math500_best/best" \
LEARNING_RATE="2e-5" WARMUP_RATIO="0.05" SAVE_STEPS="100" MAX_STEPS="1600" \
OUTPUT_DIR="outputs/qwen25_1.5b_instruct/phase2_sweep" \
LOG_DIR="logs/qwen25_1.5b_instruct_sweep/phase2" \
"${PY}" -u train_phase2_math15_extend.py

echo "[$(date "+%F %T")] === STAGE 5/5: math500 reflection-harness sweep + merge best ==="
BASE_MODEL_ID="${BASE_15B}" "${PY}" -u eval_math500_phase2_math15.py \
  --no-existing \
  --base-model "${BASE_15B}" \
  --checkpoint-root outputs/qwen25_1.5b_instruct/phase2_sweep \
  --output-dir logs/math500_qwen1.5b_instruct_phase2_sweep_eval \
  --compliance-min 0.30 \
  --w-acc 1.0 --w-direct 0.5 --w-refl 0.5
"${PY}" -u merge_best_math15_adapter.py \
  --base-model "${BASE_15B}" \
  --best-json logs/math500_qwen1.5b_instruct_phase2_sweep_eval/best_checkpoint.json \
  --output-root outputs/qwen25_1.5b_instruct/phase2_sweep \
  --overwrite

echo "[$(date "+%F %T")] === PIPELINE DONE -> outputs/qwen25_1.5b_instruct/phase2_sweep/best_merged_hf ==="
' > "${LOG_FILE}" 2>&1 < /dev/null &

PID="$!"
printf '%s\n' "${PID}" > "${PID_FILE}"

cat <<EOF
Started Qwen2.5-1.5B-Instruct sweep pipeline (5 stages, sequential, GPU${GPU}).
  PID : ${PID}
  GPU : ${GPU}
  Log : ${SCRIPT_DIR}/${LOG_FILE}
  PID file : ${SCRIPT_DIR}/${PID_FILE}
Stage outputs:
  stage 0 baseline (plain) : logs/math500_qwen1.5b_instruct_baseline_plain/summary_*.json
  phase1 ckpts             : outputs/qwen25_1.5b_instruct/phase1_sweep/checkpoint-*
  phase1 best              : outputs/qwen25_1.5b_instruct/phase1_sweep/best (+ screen summary in logs/qwen25_1.5b_instruct_sweep/phase1/)
  phase1 math500 sweep     : logs/math500_qwen1.5b_instruct_phase1_sweep_eval/summary.csv
  phase1 math500 best      : outputs/qwen25_1.5b_instruct/phase1_sweep/math500_best/best
  phase2 ckpts             : outputs/qwen25_1.5b_instruct/phase2_sweep/checkpoint-*
  math500 sweep (reflection): logs/math500_qwen1.5b_instruct_phase2_sweep_eval/summary.csv
  RL start (后续用)         : outputs/qwen25_1.5b_instruct/phase2_sweep/best_merged_hf
EOF
