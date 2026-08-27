#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

GPU="${CUDA_VISIBLE_DEVICES:-auto}"
if [[ $# -gt 0 && "${1}" != --* ]]; then
  GPU="${1}"
  shift
fi
RUN_LOG_DIR="${RUN_LOG_DIR:-logs/math500_phase2_math15_eval/run}"
mkdir -p "${RUN_LOG_DIR}"

if [[ "${GPU}" == "auto" ]]; then
  BUSY_UUIDS="$(
    nvidia-smi --query-compute-apps=gpu_uuid,process_name --format=csv,noheader 2>/dev/null \
      | awk -F, '/ray::WorkerDict|verl.trainer.main_ppo/ {gsub(/ /, "", $1); print $1}' \
      | sort -u
  )"
  GPU="$(
    nvidia-smi --query-gpu=index,uuid,memory.free,utilization.gpu --format=csv,noheader,nounits \
      | awk -F, -v busy="${BUSY_UUIDS}" '
          BEGIN {
            n = split(busy, arr, "\n")
            for (i = 1; i <= n; i++) if (arr[i] != "") busy_map[arr[i]] = 1
          }
          {
            gsub(/ /, "", $1); gsub(/ /, "", $2)
            if (!($2 in busy_map) && $3 + 0 > 50000 && $4 + 0 < 30) {
              print $1
              exit
            }
          }'
  )"
fi

if [[ -z "${GPU}" ]]; then
  echo "[ERROR] No non-Ray GPU with >50GB free memory and <30% utilization was found."
  echo "        Re-run with an explicit GPU id if you want to override: bash $0 2 --no-existing"
  exit 1
fi

TS="$(date '+%Y%m%d_%H%M%S')"
LOG_FILE="${RUN_LOG_DIR}/math15_eval_gpu${GPU}_${TS}.log"
PID_FILE="${RUN_LOG_DIR}/math15_eval_gpu${GPU}_${TS}.pid"

export CUDA_VISIBLE_DEVICES="${GPU}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

setsid nohup bash -c '
  set -euo pipefail
  "${PYTHON_BIN:-python}" -u eval_math500_phase2_math15.py "$@"
  "${PYTHON_BIN:-python}" -u merge_best_math15_adapter.py --overwrite
' bash "$@" > "${LOG_FILE}" 2>&1 < /dev/null &
PID="$!"
printf '%s\n' "${PID}" > "${PID_FILE}"

printf 'Started Math1.5 MATH500 evaluation and merge.\n'
printf 'PID: %s\n' "${PID}"
printf 'GPU: %s\n' "${GPU}"
printf 'Log: %s\n' "${SCRIPT_DIR}/${LOG_FILE}"
printf 'PID file: %s\n' "${SCRIPT_DIR}/${PID_FILE}"
