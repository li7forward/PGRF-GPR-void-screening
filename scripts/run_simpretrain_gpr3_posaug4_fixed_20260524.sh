#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
cd "${PROJECT_ROOT}"
export PYTHONPATH=.:scripts

PY="${PY:-python}"
SIM_RAW="datasets/GPR_sim_scenario_cls_view"
SIM_GPR3="datasets/GPR_sim_scenario_cls_view_gpr3"
REAL_GPR3_ROOT="datasets/GPR_void_like_binary_views_kfold_buffered_gpr3_posaug4"
OUT_ROOT="runs/buffered_simpretrain_gpr3_posaug4_20260524"
PRETRAIN_OUT="${OUT_ROOT}/sim_gpr3_effb0_pretrain"
SIM_BACKBONE="${PRETRAIN_OUT}/sim_pretrained_backbone.pth"
mkdir -p "${OUT_ROOT}/logs"

if [[ ! -d "${SIM_RAW}/train" ]]; then
  "${PY}" scripts/create_manifest_cls_view.py \
    --manifest datasets/GPR_sim_binary_trace_sample/manifest.csv \
    --out "${SIM_RAW}" \
    --label-col scenario \
    --split-col split \
    --image-col image \
    --domain sim
fi

if [[ ! -s "${SIM_GPR3}/summary.json" ]]; then
  "${PY}" scripts/create_gpr3_augmented_cls_view.py \
    --data "${SIM_RAW}" \
    --out "${SIM_GPR3}" \
    --positive-class void \
    --positive-augmentations 0 \
    --negative-augmentations 0 \
    --seed 2051
fi

if [[ ! -s "${SIM_BACKBONE}" ]]; then
  "${PY}" scripts/train_sim_pretrain.py \
    --data "${SIM_GPR3}" \
    --model efficientnet_b0 \
    --out "${PRETRAIN_OUT}" \
    --epochs "${PRETRAIN_EPOCHS:-30}" \
    --imgsz 224 \
    --batch "${PRETRAIN_BATCH:-128}" \
    --workers "${WORKERS:-4}" \
    --device "${DEVICE:-cuda:0}" \
    --pretrained \
    --input-mode "${SIM_INPUT_MODE:-rgb}" \
    --selection-metric val_balanced_accuracy \
    --patience "${PRETRAIN_PATIENCE:-8}" > "${OUT_ROOT}/logs/sim_gpr3_pretrain.log" 2>&1
fi

TOTAL_EPOCHS="${TOTAL_EPOCHS:-${FINETUNE_EPOCHS:-35}}"
WARMUP_EPOCHS="${WARMUP_EPOCHS:-5}"

for fold in 0 1 2 3 4; do
  data="${REAL_GPR3_ROOT}/tigpr_binary_void_block5fold_buffer1_fold${fold}_gpr3_posaug4"
  out="${OUT_ROOT}/effb0_simpre_gpr3_costce_fold${fold}"
  log="${OUT_ROOT}/logs/effb0_simpre_gpr3_costce_fold${fold}.log"
  if [[ -s "${out}/train_summary.json" ]]; then
    echo "[skip] effb0_simpre_gpr3_costce_fold${fold}"
    continue
  fi
  echo "[train] effb0_simpre_gpr3_costce_fold${fold}"
  "${PY}" scripts/train_torchvision_cls.py \
    --data "${data}" \
    --model efficientnet_b0 \
    --out "${out}" \
    --epochs "${TOTAL_EPOCHS}" \
    --imgsz 224 \
    --batch "${FINETUNE_BATCH:-128}" \
    --workers "${WORKERS:-4}" \
    --device "${DEVICE:-cuda:0}" \
    --init-weights "${SIM_BACKBONE}" \
    --loss cost_sensitive_ce \
    --training-fn-cost "${TRAINING_FN_COST:-10}" \
    --training-fp-cost 1 \
    --selection-metric val_min_expected_cost \
    --selection-fn-cost "${SELECTION_FN_COST:-10}" \
    --selection-fp-cost 1 \
    --warmup-epochs "${WARMUP_EPOCHS}" \
    --warmup-lr "${WARMUP_LR:-1e-3}" \
    --freeze-backbone-warmup \
    --lr "${FINETUNE_LR:-1e-4}" \
    --backbone-lr "${BACKBONE_LR:-1e-5}" \
    --head-lr "${HEAD_LR:-1e-4}" \
    --patience "${FINETUNE_PATIENCE:-10}" > "${log}" 2>&1
done

"${PY}" scripts/eval_void_calibration_threshold_policy.py \
  --runs-root "${OUT_ROOT}" \
  --data-root "${REAL_GPR3_ROOT}" \
  --fold-template 'tigpr_binary_void_block5fold_buffer1_fold{fold}_gpr3_posaug4' \
  --run-template '{method}_fold{fold}' \
  --methods effb0_simpre_gpr3_costce \
  --folds 0 1 2 3 4 \
  --out-dir "${OUT_ROOT}/threshold_policy" \
  --device "${DEVICE:-cuda:0}" \
  --fp-cost 1 \
  --fn-costs 5 10 20

echo "[done] sim-pretrained gpr3 posaug4 fine-tune"
