#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
cd "${PROJECT_ROOT}"
export PYTHONPATH=.

PY="${PY:-python}"
DEVICE="${DEVICE:-cuda:0}"
SIM_MANIFEST="${SIM_MANIFEST:-datasets/GPR_sim_binary_trace_sample/manifest.csv}"
SIM_VIEW="${SIM_VIEW:-datasets/GPR_sim_scenario_cls_view}"
REAL_ROOT="${REAL_ROOT:-datasets/GPR_void_like_binary_views_kfold_buffered}"
REAL_FOLD_TEMPLATE="${REAL_FOLD_TEMPLATE:-tigpr_binary_void_block5fold_buffer1_fold{fold}}"
OUT_ROOT="${OUT_ROOT:-runs/effb0_simpretrain_gpr3_void_finetune_buffered}"
PRETRAIN_DIR="${PRETRAIN_DIR:-${OUT_ROOT}/sim_scenario_pretrain}"
METHOD_NAME="${METHOD_NAME:-effb0_simpretrain_gpr3_logitadjust}"

mkdir -p "${OUT_ROOT}/logs"

if [[ ! -d "${SIM_VIEW}/train" ]]; then
  "${PY}" scripts/create_manifest_cls_view.py \
    --manifest "${SIM_MANIFEST}" \
    --out "${SIM_VIEW}" \
    --label-col scenario \
    --split-col split \
    --image-col image \
    --domain sim
fi

if [[ ! -s "${PRETRAIN_DIR}/best.pt" ]]; then
  "${PY}" scripts/train_torchvision_cls.py \
    --data "${SIM_VIEW}" \
    --model efficientnet_b0 \
    --out "${PRETRAIN_DIR}" \
    --epochs "${PRETRAIN_EPOCHS:-30}" \
    --imgsz 224 \
    --batch "${PRETRAIN_BATCH:-128}" \
    --workers "${WORKERS:-4}" \
    --device "${DEVICE}" \
    --pretrained \
    --input-mode gpr3 \
    --gpr-physics-aug \
    --loss ce \
    --patience 8 > "${OUT_ROOT}/logs/sim_pretrain.log" 2>&1
fi

for fold in 0 1 2 3 4; do
  data="${REAL_ROOT}/${REAL_FOLD_TEMPLATE/\{fold\}/${fold}}"
  out="${OUT_ROOT}/${METHOD_NAME}_fold${fold}"
  if [[ -s "${out}/train_summary.json" ]]; then
    echo "[skip finetune] fold=${fold}"
    continue
  fi
  "${PY}" scripts/train_torchvision_cls.py \
    --data "${data}" \
    --model efficientnet_b0 \
    --out "${out}" \
    --epochs "${FINETUNE_EPOCHS:-30}" \
    --imgsz 224 \
    --batch "${FINETUNE_BATCH:-128}" \
    --workers "${WORKERS:-4}" \
    --device "${DEVICE}" \
    --init-weights "${PRETRAIN_DIR}/best.pt" \
    --input-mode gpr3 \
    --gpr-physics-aug \
    --loss logit_adjusted_ce \
    --lr "${FINETUNE_LR:-1e-4}" \
    --patience 8 > "${OUT_ROOT}/logs/finetune_fold${fold}.log" 2>&1
done

"${PY}" scripts/eval_void_calibration_threshold_policy.py \
  --runs-root "${OUT_ROOT}" \
  --data-root "${REAL_ROOT}" \
  --fold-template "${REAL_FOLD_TEMPLATE}" \
  --run-template "${METHOD_NAME}_fold{fold}" \
  --methods "${METHOD_NAME}" \
  --folds 0 1 2 3 4 \
  --out-dir "${OUT_ROOT}/threshold_policy_cost" \
  --device "${DEVICE}" \
  --fp-cost "${FP_COST:-1}" \
  --fn-costs ${FN_COSTS:-5 10 20}

echo "[done] sim pretrain -> real buffered void-risk finetune"
