#!/usr/bin/env bash
set -euo pipefail

# Paths
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_DIR="${ROOT_DIR}/CardiacSegV2"

MODEL_NAME="swinunetr"
DATA_NAME="chgh"
EXP_NAME="project_train"

PRED_IMAGES_DIR="${ROOT_DIR}/myo_pred/chgh/image"
INFER_SCRIPT="${WORKSPACE_DIR}/expers/infer.py"

ROOT_EXP_DIR="$(realpath -m "${WORKSPACE_DIR}/exps/exps/${MODEL_NAME}/${DATA_NAME}/tune_results")"
RUN_DIR="${ROOT_EXP_DIR}/${EXP_NAME}"
DATA_DIR="$(realpath -m "${ROOT_DIR}/dataset/chgh")"
MODEL_DIR="${RUN_DIR}/models"
BEST_CHECKPOINT="${MODEL_DIR}/best_model.pth"
INFER_OUT_DIR="${ROOT_DIR}/myo_pred/chgh/infer"

OUT_CHANNELS=4
PATCH_SIZE=4
FEATURE_SIZE=32
DROP_RATE=0.1
DEPTHS=(3 3 9 3)
KERNEL_SIZE=7
EXP_RATE=4
NORM_NAME="layer"
A_MIN=-42
A_MAX=423
SPACE_X=0.7
SPACE_Y=0.7
SPACE_Z=1.0
ROI_X=96
ROI_Y=96
ROI_Z=96

command -v uv >/dev/null 2>&1 || {
  echo "[ERROR] 'uv' not found. Install uv first: https://docs.astral.sh/uv/." >&2
  exit 1
}

[[ -f "${INFER_SCRIPT}" ]] || {
  echo "[ERROR] Inference script not found: ${INFER_SCRIPT}" >&2
  exit 1
}

[[ -d "${PRED_IMAGES_DIR}" ]] || {
  echo "[ERROR] Image directory not found: ${PRED_IMAGES_DIR}" >&2
  exit 1
}

[[ -f "${BEST_CHECKPOINT}" ]] || {
  echo "[ERROR] Checkpoint not found: ${BEST_CHECKPOINT}" >&2
  exit 1
}

mkdir -p "${INFER_OUT_DIR}"

echo "[INFO] Running inference with uv"
echo "       MODEL_NAME=${MODEL_NAME}"
echo "       DATA_NAME=${DATA_NAME}"
echo "       DATA_DIR=${DATA_DIR}"
echo "       MODEL_DIR=${MODEL_DIR}"
echo "       CHECKPOINT=${BEST_CHECKPOINT}"
echo "       INFER_OUT_DIR=${INFER_OUT_DIR}"
echo "       PRED_IMAGES_DIR=${PRED_IMAGES_DIR}"
echo

found_any=false
while IFS= read -r -d '' img_pth; do
  found_any=true
  echo "[RUN ] ${img_pth}"

  uv run "${INFER_SCRIPT}" \
    --model_name "${MODEL_NAME}" \
    --data_name "${DATA_NAME}" \
    --data_dir "${DATA_DIR}" \
    --model_dir "${MODEL_DIR}" \
    --infer_dir "${INFER_OUT_DIR}" \
    --checkpoint "${BEST_CHECKPOINT}" \
    --img_pth "${img_pth}" \
    --out_channels="${OUT_CHANNELS}" \
    --patch_size="${PATCH_SIZE}" \
    --feature_size="${FEATURE_SIZE}" \
    --drop_rate="${DROP_RATE}" \
    --depths "${DEPTHS[@]}" \
    --kernel_size="${KERNEL_SIZE}" \
    --exp_rate="${EXP_RATE}" \
    --norm_name="${NORM_NAME}" \
    --a_min="${A_MIN}" \
    --a_max="${A_MAX}" \
    --space_x="${SPACE_X}" \
    --space_y="${SPACE_Y}" \
    --space_z="${SPACE_Z}" \
    --roi_x="${ROI_X}" \
    --roi_y="${ROI_Y}" \
    --roi_z="${ROI_Z}" \
    --infer_post_process

  echo "[DONE] ${img_pth}"
  echo
done < <(find "${PRED_IMAGES_DIR}" -maxdepth 1 -type f -print0 | sort -z)

if ! $found_any; then
  echo "[WARN] No files found in ${PRED_IMAGES_DIR} for inference."
fi

echo "[ALL DONE] Inference completed. Outputs: ${INFER_OUT_DIR}"
