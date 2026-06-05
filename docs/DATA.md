# Data Layout

The repository intentionally does not include raw GPR scans, trained checkpoints, or FDTD outputs. Put local data under `datasets/` or point the scripts to an external location with environment variables.

## Simulation Dataset

The device-aligned gprMax simulation dataset is expected to follow this layout:

```text
GPR_sim_device_aligned/
  images/
    case_000001.png
  labels/
  meta_json/
    case_000001.json
  proc_npy/
  raw_fdtd_npy/
  raw_npy/
  quality_reports/
```

Each JSON file should contain at least `case_id` and `scenario`. Optional fields such as `eps_concrete`, `sigma_concrete`, and `frequency_hz` are copied into the manifest for auditability.

Create a manifest:

```bash
python scripts/prepare_gprmax_device_aligned_manifest.py \
  --root /path/to/GPR_sim_device_aligned \
  --out manifests/gprmax_device_aligned_manifest.csv \
  --label-mode scenario
```

Create an ImageFolder view:

```bash
python scripts/create_manifest_cls_view.py \
  --manifest manifests/gprmax_device_aligned_manifest.csv \
  --out datasets/GPR_sim_device_aligned_scenario_view \
  --image-col image \
  --label-col scenario \
  --split-col split \
  --domain gprmax_device_aligned
```

## Real GPR Classification Views

Most training scripts use the torchvision `ImageFolder` convention:

```text
datasets/GPR_void_like_binary_views_kfold_buffered/
  tigpr_binary_void_block5fold_buffer1_fold0/
    train/
      non_void/
      void_like/
    val/
      non_void/
      void_like/
    test/
      non_void/
      void_like/
```

The positive class used in the manuscript is `void_like`. False negatives are weighted more heavily than false positives in both training and model selection because the screening task prioritizes defect sensitivity.

## Real Specimen Validation

Real specimen scans are expected to use a manifest-driven folder:

```text
datasets/specimen_test_YYYYMMDD/
  manifest.csv
  scan_001.png
  scan_002.png
```

The manifest must include `image_path` and the binary target label used by `scripts/eval_specimen_pgrf_20260603.py`.

## External Assets

Keep the following files out of git:

- Raw radargrams and large exported B-scans.
- `.pt`, `.pth`, `.onnx`, and other trained checkpoints.
- Raw `.npy`, `.h5`, `.out`, and large gprMax simulation products.
- Private paths, credentials, and unpublished third-party data.
