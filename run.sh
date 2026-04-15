#!/usr/bin/env bash
set -euo pipefail

TASKS=(cola sst2 mrpc stsb qqp mnli qnli rte)
OPTIMIZERS=(rank1ema adamw_simple adafactor_simple)
SEEDS_VALUE="${SEEDS:-0}"
read -r -a SEEDS <<< "${SEEDS_VALUE}"

MODE="${MODE:-single}"
TASK="${TASK:-sst2}"
OPTIMIZER="${OPTIMIZER:-rank1ema}"
SEED="${SEED:-0}"
MODEL_NAME="${MODEL_NAME:-FacebookAI/roberta-base}"
LR="${LR:-2e-5}"
BATCH_SIZE="${BATCH_SIZE:-16}"
MAX_LENGTH="${MAX_LENGTH:-128}"
EPOCHS="${EPOCHS:-5}"
DEVICE="${DEVICE:-auto}"
MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-}"
MAX_EVAL_SAMPLES="${MAX_EVAL_SAMPLES:-}"
LOG_EVERY="${LOG_EVERY:-0}"
SAVE_EVERY_N_EPOCHS="${SAVE_EVERY_N_EPOCHS:-1}"
OUTPUT_DIR="${OUTPUT_DIR:-results}"
RESUME="${RESUME:-0}"

mkdir -p "${OUTPUT_DIR}"

run_one() {
  local task="$1"
  local optimizer="$2"
  local seed="$3"
  local out_dir="${OUTPUT_DIR}/${task}__${optimizer}__seed${seed}"
  local out_json="${out_dir}/result.json"

  cmd=(accelerate launch run_roberta_glue.py
    --task "${task}"
    --model-name "${MODEL_NAME}"
    --optimizer "${optimizer}"
    --lr "${LR}"
    --batch-size "${BATCH_SIZE}"
    --max-length "${MAX_LENGTH}"
    --epochs "${EPOCHS}"
    --seed "${seed}"
    --device "${DEVICE}"
    --output "${out_json}"
    --log-every "${LOG_EVERY}"
    --save-every-n-epochs "${SAVE_EVERY_N_EPOCHS}"
  )

  if [[ -n "${MAX_TRAIN_SAMPLES}" ]]; then
    cmd+=(--max-train-samples "${MAX_TRAIN_SAMPLES}")
  fi
  if [[ -n "${MAX_EVAL_SAMPLES}" ]]; then
    cmd+=(--max-eval-samples "${MAX_EVAL_SAMPLES}")
  fi
  if [[ "${RESUME}" == "1" ]]; then
    cmd+=(--resume)
  fi

  echo "Running: task=${task} optimizer=${optimizer} seed=${seed}"
  "${cmd[@]}"
}

if [[ "${MODE}" == "single" ]]; then
  run_one "${TASK}" "${OPTIMIZER}" "${SEED}"
elif [[ "${MODE}" == "task_all_optimizers" ]]; then
  for opt in "${OPTIMIZERS[@]}"; do
    for seed in "${SEEDS[@]}"; do
      run_one "${TASK}" "${opt}" "${seed}"
    done
  done
elif [[ "${MODE}" == "all_tasks" ]]; then
  for task in "${TASKS[@]}"; do
    for opt in "${OPTIMIZERS[@]}"; do
      for seed in "${SEEDS[@]}"; do
        run_one "${task}" "${opt}" "${seed}"
      done
    done
  done
else
  echo "Unknown MODE: ${MODE}" >&2
  exit 1
fi
