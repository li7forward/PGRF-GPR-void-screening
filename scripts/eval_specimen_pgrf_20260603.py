import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image


def clip01(x):
    return np.clip(np.asarray(x, dtype=float), 1e-6, 1.0 - 1e-6)


def logit(x):
    x = clip01(x)
    return np.log(x / (1.0 - x))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


def apply_family(family, lam, rgb, phy):
    rgb = np.asarray(rgb, dtype=float)
    phy = np.asarray(phy, dtype=float)
    if family == "rgb_only":
        return rgb
    if family == "gpr3_siminit_only":
        return phy
    if family == "convex_logit":
        return sigmoid((1.0 - lam) * logit(rgb) + lam * logit(phy))
    if family == "phys_up_residual":
        return clip01(rgb + lam * np.maximum(0.0, phy - rgb))
    if family == "phys_down_disagree":
        return clip01(rgb - lam * np.maximum(0.0, rgb - phy))
    if family == "phys_signed_residual":
        return clip01(rgb + lam * (phy - rgb))
    raise ValueError(f"Unknown fusion family: {family}")


def load_model(run_dir, device, build_model, build_transforms):
    summary = json.loads((run_dir / "train_summary.json").read_text())
    args = summary.get("args", {})
    classes = summary["classes"]
    pos_idx = classes.index(args.get("positive_class") or "void_like")
    imgsz = int(args.get("imgsz") or 224)
    input_mode = args.get("input_mode") or "rgb"
    _, eval_tf = build_transforms(imgsz, input_mode=input_mode)
    model = build_model(summary["model"], len(classes), pretrained=False)
    try:
        state = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(run_dir / "best.pt", map_location="cpu")
    model.load_state_dict(state)
    model.to(device).eval()
    return model, eval_tf, pos_idx, {"imgsz": imgsz, "input_mode": input_mode, "classes": classes}


def score_images(model, transform, pos_idx, paths, device):
    tensors = []
    for path in paths:
        with Image.open(path) as im:
            tensors.append(transform(im.convert("RGB")))
    x = torch.stack(tensors, dim=0).to(device)
    with torch.no_grad():
        prob = model(x).softmax(1)[:, pos_idx].detach().cpu().numpy()
    return prob


def save_gray(arr, path):
    arr = np.asarray(arr, dtype=np.float32)
    arr = np.clip(arr, 0.0, 1.0)
    Image.fromarray((arr * 255.0).astype(np.uint8)).save(path)


def save_gpr3_channels(path, sample_id, out_dir, imgsz, normalize01, analytic_signal_time):
    out_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(path) as im:
        resized = im.convert("RGB").resize((imgsz, imgsz), Image.Resampling.BILINEAR)
    raw = np.asarray(resized.convert("L"), dtype=np.float32) / 255.0
    background_removed = raw - raw.mean(axis=1, keepdims=True)
    envelope = np.abs(analytic_signal_time(background_removed))
    raw_n = normalize01(raw)
    bg_n = normalize01(background_removed)
    env_n = normalize01(envelope)
    composite = np.stack([raw_n, bg_n, env_n], axis=-1)
    save_gray(raw_n, out_dir / f"{sample_id}_raw.png")
    save_gray(bg_n, out_dir / f"{sample_id}_bg_removed.png")
    save_gray(env_n, out_dir / f"{sample_id}_envelope.png")
    Image.fromarray((np.clip(composite, 0.0, 1.0) * 255.0).astype(np.uint8)).save(
        out_dir / f"{sample_id}_gpr3_composite.png"
    )


def metric_binary(y, pred):
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": (tp + tn) / max(len(y), 1),
        "target_sensitivity": tp / max(tp + fn, 1),
        "plain_concrete_specificity": tn / max(tn + fp, 1),
        "plain_concrete_fpr": fp / max(tn + fp, 1),
    }


def main():
    parser = argparse.ArgumentParser(description="Run fixed PGRF models on real specimen B-scans.")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    root = args.root
    sys.path.insert(0, str(root.resolve()))
    from scripts.train_torchvision_cls import (
        analytic_signal_time,
        build_model,
        build_transforms,
        normalize01,
    )

    data_dir = args.data or (root / "datasets/specimen_test_20260603")
    out_dir = args.out or (root / "paper_package_q2_optimization_20260531/specimen_real_20260603")
    run_root = root / "runs/urdd_target_adapted_5fold_pgrf_20260601"
    selection_path = (
        root
        / "paper_package_q2_optimization_20260531/tables/urdd_5fold_target_adapted_pgrf_val_selections_20260601.csv"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    manifest = pd.read_csv(data_dir / "manifest.csv")
    manifest["path"] = manifest["image_path"].map(lambda name: str(data_dir / name))
    image_paths = [Path(p) for p in manifest["path"].tolist()]
    selections = pd.read_csv(selection_path)

    rows = []
    first_imgsz = None
    for fold in sorted(selections["fold"].unique()):
        rgb_model, rgb_tf, rgb_pos, rgb_meta = load_model(
            run_root / f"fold{fold}_rgb_costce", device, build_model, build_transforms
        )
        gpr_model, gpr_tf, gpr_pos, gpr_meta = load_model(
            run_root / f"fold{fold}_gpr3_siminit_physaug_costce", device, build_model, build_transforms
        )
        if first_imgsz is None:
            first_imgsz = int(gpr_meta["imgsz"])
        rgb_score = score_images(rgb_model, rgb_tf, rgb_pos, image_paths, device)
        gpr_score = score_images(gpr_model, gpr_tf, gpr_pos, image_paths, device)

        fold_sel = selections[selections["fold"] == fold]
        for _, sel in fold_sel.iterrows():
            method = sel["method"]
            family = sel["family"]
            lam = float(sel["lambda"])
            threshold = float(sel["threshold"])
            fused = apply_family(family, lam, rgb_score, gpr_score)
            pred = (fused >= threshold).astype(int)
            for i, item in manifest.iterrows():
                rows.append(
                    {
                        "fold": int(fold),
                        "sample_id": item["sample_id"],
                        "group": item["group"],
                        "material": item["material"],
                        "scan_id": int(item["scan_id"]),
                        "expected_target_present": int(item["expected_target_present"]),
                        "method": method,
                        "family": family,
                        "lambda": lam,
                        "threshold": threshold,
                        "rgb_score": float(rgb_score[i]),
                        "gpr3_score": float(gpr_score[i]),
                        "score": float(fused[i]),
                        "margin_to_threshold": float(fused[i] - threshold),
                        "pred_target_present": int(pred[i]),
                        "correct_expected": int(pred[i] == int(item["expected_target_present"])),
                    }
                )

    by_fold = pd.DataFrame(rows)
    by_fold.to_csv(out_dir / "specimen_pgrf_by_fold.csv", index=False)

    sample_summary = (
        by_fold.groupby(["method", "sample_id", "group", "material", "scan_id", "expected_target_present"])
        .agg(
            score_mean=("score", "mean"),
            score_std=("score", "std"),
            score_min=("score", "min"),
            score_max=("score", "max"),
            rgb_score_mean=("rgb_score", "mean"),
            gpr3_score_mean=("gpr3_score", "mean"),
            detection_rate=("pred_target_present", "mean"),
            fold_votes_positive=("pred_target_present", "sum"),
            mean_margin_to_threshold=("margin_to_threshold", "mean"),
            correct_rate=("correct_expected", "mean"),
        )
        .reset_index()
    )
    sample_summary["majority_pred_target_present"] = (sample_summary["detection_rate"] >= 0.5).astype(int)
    sample_summary.to_csv(out_dir / "specimen_pgrf_sample_summary.csv", index=False)

    group_summary = (
        by_fold.groupby(["method", "group", "material", "expected_target_present"])
        .agg(
            n_scans=("sample_id", "nunique"),
            n_fold_scan_predictions=("pred_target_present", "size"),
            score_mean=("score", "mean"),
            score_std=("score", "std"),
            rgb_score_mean=("rgb_score", "mean"),
            gpr3_score_mean=("gpr3_score", "mean"),
            detection_rate=("pred_target_present", "mean"),
            correct_rate=("correct_expected", "mean"),
            mean_margin_to_threshold=("margin_to_threshold", "mean"),
        )
        .reset_index()
    )
    group_summary.to_csv(out_dir / "specimen_pgrf_group_summary.csv", index=False)

    metrics = []
    for method, df in sample_summary.groupby("method"):
        metrics.append({"method": method, "level": "sample_majority", **metric_binary(df["expected_target_present"], df["majority_pred_target_present"])})
    for method, df in by_fold.groupby("method"):
        metrics.append({"method": method, "level": "fold_scan", **metric_binary(df["expected_target_present"], df["pred_target_present"])})
    pd.DataFrame(metrics).to_csv(out_dir / "specimen_pgrf_metrics.csv", index=False)

    channel_dir = out_dir / "gpr3_channels"
    for _, item in manifest.iterrows():
        save_gpr3_channels(Path(item["path"]), item["sample_id"], channel_dir, first_imgsz or 224, normalize01, analytic_signal_time)

    manifest.drop(columns=["path"]).to_csv(out_dir / "specimen_manifest_used.csv", index=False)
    print(f"device={device}")
    print(f"wrote {out_dir}")
    print(group_summary[group_summary["method"].isin(["PGRF_global_val_selected", "PGRF_convex_logit"])].to_string(index=False))


if __name__ == "__main__":
    main()
