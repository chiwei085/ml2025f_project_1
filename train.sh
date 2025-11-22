#!/usr/bin/env bash
set -euo pipefail

# ---------- Paths ----------
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_DIR="${ROOT_DIR}/CardiacSegV2"

MODEL_NAME="swinunetr"
DATA_NAME="chgh"
EXP_NAME="project_train"
DATA_DICT_FILE_NAME="AICUP_training.json"

ROOT_EXP_DIR="$(realpath -m "${WORKSPACE_DIR}/exps/exps/${MODEL_NAME}/${DATA_NAME}/tune_results")"
RUN_DIR="${ROOT_EXP_DIR}/${EXP_NAME}"
DATA_DIR="$(realpath -m "${ROOT_DIR}/dataset")"
DATA_DICTS_JSON="$(realpath -m "${WORKSPACE_DIR}/exps/data_dicts/${DATA_NAME}/${DATA_DICT_FILE_NAME}")"
MODEL_DIR="${RUN_DIR}/models"
LOG_DIR="${RUN_DIR}/logs"
EVAL_DIR="${RUN_DIR}/evals"

export RAY_AIR_LOCAL_CACHE_DIR="${ROOT_DIR}/.ray_cache"
mkdir -p "${RAY_AIR_LOCAL_CACHE_DIR}"

mkdir -p "${RUN_DIR}" "${MODEL_DIR}" "${LOG_DIR}" "${EVAL_DIR}"

if [[ ! -d "${DATA_DIR}" ]]; then
  echo "[ERROR] Dataset not found: ${DATA_DIR}"
  exit 1
fi

if [[ ! -f "${DATA_DICTS_JSON}" ]]; then
  echo "[ERROR] data_dict JSON not found:${DATA_DICTS_JSON}"
  exit 1
fi

RAYIGNORE="${WORKSPACE_DIR}/.rayignore"
if [[ ! -f "${RAYIGNORE}" ]]; then
  cat > "${RAYIGNORE}" <<'EOF'
dataset/**
models/**
logs/**
evals/**
**/*.nii.gz
**/*.pth
**/*.pt
EOF
fi

FINAL_CKPT="${MODEL_DIR}/final_model.pth"
CKPT_ARGS=()
if [[ -f "${FINAL_CKPT}" ]]; then
  CKPT_ARGS+=(--checkpoint "${FINAL_CKPT}")
fi

# ---------- Run ----------
uv run "${WORKSPACE_DIR}/expers/tune.py" \
  --tune_mode train \
  --exp_name "${EXP_NAME}" \
  --data_name "${DATA_NAME}" \
  --data_dir "${DATA_DIR}" \
  --root_exp_dir "${ROOT_EXP_DIR}" \
  --model_name "${MODEL_NAME}" \
  --model_dir "${MODEL_DIR}" \
  --log_dir "${LOG_DIR}" \
  --eval_dir "${EVAL_DIR}" \
  --start_epoch 0 \
  --val_every 10 \
  --max_early_stop_count 30 \
  --max_epoch 300 \
  --data_dicts_json "${DATA_DICTS_JSON}" \
  --pin_memory \
  --out_channels 4 \
  --patch_size 4 \
  --feature_size 32 \
  --drop_rate 0.1 \
  --depths 3 3 9 3 \
  --kernel_size 7 \
  --exp_rate 4 \
  --norm_name layer \
  --a_min -42 \
  --a_max 423 \
  --space_x 0.7 \
  --space_y 0.7 \
  --space_z 1.0 \
  --roi_x 96 \
  --roi_y 96 \
  --roi_z 96 \
  --optim AdamW \
  --lr 1e-4 \
  --weight_decay 1e-4 \
  --use_init_weights \
  --infer_post_process \
  --batch_size 1 \
  --sw_batch_size 1 \
  --workers 2 \
  "${CKPT_ARGS[@]}"
