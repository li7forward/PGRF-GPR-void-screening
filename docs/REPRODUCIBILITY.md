# Reproducibility Notes

This repository exposes the full experimental flow used for the manuscript.

## 1. Simulation Pre-training

Create a manifest from the device-aligned gprMax simulation set, convert it to ImageFolder format, optionally create the GPR3 channels, and train the simulation backbone:

```bash
python scripts/prepare_gprmax_device_aligned_manifest.py --root /path/to/GPR_sim_device_aligned
python scripts/create_manifest_cls_view.py --manifest manifests/gprmax_device_aligned_manifest.csv --out datasets/GPR_sim_device_aligned_scenario_view --image-col image --label-col scenario --split-col split --domain gprmax_device_aligned
python scripts/create_gpr3_augmented_cls_view.py --data datasets/GPR_sim_device_aligned_scenario_view --out datasets/GPR_sim_device_aligned_scenario_view_gpr3 --positive-class void --positive-augmentations 0 --negative-augmentations 0
python scripts/train_sim_pretrain.py --data datasets/GPR_sim_device_aligned_scenario_view_gpr3 --out runs/sim_gpr3_effb0_pretrain --model efficientnet_b0 --input-mode gpr3 --pretrained
```

## 2. Real-data Fine-tuning

Use the simulation-pretrained backbone to initialize the GPR3 classifier:

```bash
python scripts/train_torchvision_cls.py --data datasets/GPR_void_like_binary_views_kfold_buffered/tigpr_binary_void_block5fold_buffer1_fold0 --model efficientnet_b0 --out runs/effb0_simpre_gpr3_fold0 --input-mode gpr3 --init-weights runs/sim_gpr3_effb0_pretrain/sim_pretrained_backbone.pth --loss cost_sensitive_ce --training-fn-cost 10 --selection-fn-cost 10 --selection-metric val_min_expected_cost
```

For the five-fold simulation pre-training ablation used in the paper, run:

```bash
bash scripts/run_simpretrain_gpr3_posaug4_fixed_20260524.sh
```

## 3. Dual Physics Fusion

The dual model compares a no-augmentation baseline, a physics-augmentation-only baseline, and the simulation-pretrained physics branch:

```bash
python scripts/run_dual_physics_fusion_experiments_20260531.py
```

## 4. Target-adapted PGRF Evaluation

After the RGB and GPR3 target folds are trained:

```bash
python scripts/run_urdd_target_cv_pgrf_20260601.py
python scripts/eval_urdd_target_cv_pgrf_20260601.py
```

The pooled metrics are written to `results/metrics/` by default.

## 5. Real Specimen Validation

Run the fixed PGRF policy on specimen scans:

```bash
python scripts/eval_specimen_pgrf_20260603.py --root . --data datasets/specimen_test_20260603 --out results/specimen_real_20260603
```

The manuscript uses this stage as the final physical specimen verification rather than as an exploratory analysis.
