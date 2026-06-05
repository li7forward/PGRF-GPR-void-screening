import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets

from train_torchvision_cls import build_model, build_transforms


METHOD_MODEL = {
    "effb0_ce": "efficientnet_b0",
    "effb0_weightedce": "efficientnet_b0",
    "effb0_weightedce_aug": "efficientnet_b0",
    "effb0_weightedce_augweak": "efficientnet_b0",
    "effb0_logitadjust": "efficientnet_b0",
    "effb0_ldamweighted": "efficientnet_b0",
    "resnet34_weightedce": "resnet34",
    "convnext_tiny_weightedce": "convnext_tiny",
}


def resolve_model_name(method):
    if method in METHOD_MODEL:
        return METHOD_MODEL[method]
    lowered = method.lower()
    if "effb0" in lowered or "efficientnet_b0" in lowered:
        return "efficientnet_b0"
    if "resnet34" in lowered:
        return "resnet34"
    if "convnext_tiny" in lowered:
        return "convnext_tiny"
    raise KeyError(f"No model mapping for method {method}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Void-risk binary calibration and validation-to-test threshold policy audit."
    )
    parser.add_argument("--runs-root", type=Path, default=Path("runs/torchvision_cls_kfold"))
    parser.add_argument("--data-root", type=Path, default=Path("datasets/GPR_void_like_binary_views_kfold"))
    parser.add_argument("--fold-template", type=str, default="tigpr_binary_void_block5fold_fold{fold}")
    parser.add_argument("--run-template", type=str, default="{method}_fold{fold}")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["effb0_weightedce", "effb0_logitadjust", "effb0_ldamweighted", "resnet34_weightedce"],
    )
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--positive-class", type=str, default="void_like")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--fp-cost", type=float, default=1.0, help="Engineering cost of one false positive inspection.")
    parser.add_argument(
        "--fn-costs",
        nargs="+",
        type=float,
        default=[5.0, 10.0, 20.0],
        help="Engineering costs of one missed void; each value is evaluated against --fp-cost.",
    )
    return parser.parse_args()


def load_split(data_root, split, imgsz, input_mode="rgb"):
    _, eval_tf = build_transforms(imgsz, input_mode=input_mode)
    return datasets.ImageFolder(data_root / split, transform=eval_tf)


@torch.no_grad()
def collect_logits(model, dataset, device, batch_size, workers):
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
    )
    ys = []
    logits_all = []
    paths = []
    model.eval()
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images).detach().cpu()
        logits_all.append(logits)
        ys.extend(targets.numpy().astype(np.int64).tolist())
    paths = [p for p, _ in dataset.samples]
    return np.asarray(ys, dtype=np.int64), torch.cat(logits_all, dim=0).numpy(), paths


def positive_scores(logits, positive_idx, temperature=1.0):
    scaled = torch.tensor(logits, dtype=torch.float32) / float(temperature)
    return scaled.softmax(dim=1)[:, positive_idx].numpy().astype(np.float64)


def fit_temperature(logits, labels):
    logits_t = torch.tensor(logits, dtype=torch.float32)
    labels_t = torch.tensor(labels, dtype=torch.long)
    log_temp = torch.zeros((), requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temp], lr=0.05, max_iter=80, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(0.05, 20.0)
        loss = nn.functional.cross_entropy(logits_t / temp, labels_t)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.exp(log_temp).detach().clamp(0.05, 20.0).item())


def safe_auc(y, scores):
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, scores))


def safe_ap(y, scores):
    if int(np.sum(y)) == 0:
        return None
    return float(average_precision_score(y, scores))


def threshold_metrics(y, scores, threshold):
    pred = (scores >= threshold).astype(np.int64)
    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    pos = tp + fn
    neg = tn + fp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / pos if pos else 0.0
    specificity = tn / neg if neg else 0.0
    fpr = fp / neg if neg else 0.0
    f1 = 2.0 * precision * recall / (precision + recall + 1e-12)
    f05 = 1.25 * precision * recall / (0.25 * precision + recall + 1e-12)
    f2 = 5.0 * precision * recall / (4.0 * precision + recall + 1e-12)
    accuracy = (tp + tn) / len(y) if len(y) else 0.0
    balanced_accuracy = 0.5 * (recall + specificity)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "fpr": float(fpr),
        "f1": float(f1),
        "f0_5": float(f05),
        "f2": float(f2),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "support_positive": int(pos),
        "support_negative": int(neg),
    }


def cost_suffix(fn_cost, fp_cost):
    def fmt(value):
        return f"{float(value):g}".replace(".", "p")

    return f"fn{fmt(fn_cost)}_fp{fmt(fp_cost)}"


def add_cost_fields(row, n, fp_cost, fn_cost):
    row = dict(row)
    suffix = cost_suffix(fn_cost, fp_cost)
    total_cost = float(fp_cost) * row["fp"] + float(fn_cost) * row["fn"]
    row[f"expected_cost_total_{suffix}"] = float(total_cost)
    row[f"expected_cost_per_sample_{suffix}"] = float(total_cost / max(n, 1))
    row[f"expected_cost_per_positive_{suffix}"] = float(total_cost / max(row["support_positive"], 1))
    row[f"bayes_probability_threshold_{suffix}"] = float(fp_cost / (fp_cost + fn_cost))
    return row


def candidate_thresholds(scores):
    unique = np.unique(scores)
    mids = (unique[:-1] + unique[1:]) / 2.0 if len(unique) > 1 else unique
    return np.unique(np.concatenate(([0.0, 0.5, 1.0], unique, mids)))


def choose_policies(y, scores, fp_cost=1.0, fn_costs=(5.0, 10.0, 20.0)):
    rows = [threshold_metrics(y, scores, th) for th in candidate_thresholds(scores)]
    n = len(y)
    fn_costs = tuple(float(c) for c in fn_costs)
    for fn_cost in fn_costs:
        for idx, row in enumerate(rows):
            rows[idx] = add_cost_fields(row, n, fp_cost, fn_cost)

    def best(candidates, key):
        if not candidates:
            return None
        return max(candidates, key=key)

    policies = {
        "default_0_5": best(rows, lambda r: (1.0 if abs(r["threshold"] - 0.5) < 1e-12 else 0.0,)),
        "best_f1": best(rows, lambda r: (r["f1"], r["balanced_accuracy"], r["precision"], -r["fpr"])),
        "best_f0_5_precision_weighted": best(rows, lambda r: (r["f0_5"], r["precision"], r["recall"], -r["fpr"])),
        "best_balanced_accuracy": best(rows, lambda r: (r["balanced_accuracy"], r["f1"], -r["fpr"])),
        "fpr_le_0_10_max_f1": best([r for r in rows if r["fpr"] <= 0.10], lambda r: (r["f1"], r["recall"], r["precision"])),
        "fpr_le_0_05_max_f1": best([r for r in rows if r["fpr"] <= 0.05], lambda r: (r["f1"], r["recall"], r["precision"])),
        "fpr_le_0_10_max_recall": best([r for r in rows if r["fpr"] <= 0.10], lambda r: (r["recall"], r["precision"], r["f1"])),
        "fpr_le_0_05_max_recall": best([r for r in rows if r["fpr"] <= 0.05], lambda r: (r["recall"], r["precision"], r["f1"])),
        "precision_ge_0_50_max_recall": best([r for r in rows if r["precision"] >= 0.50], lambda r: (r["recall"], -r["fpr"], r["f1"])),
        "precision_ge_0_60_max_recall": best([r for r in rows if r["precision"] >= 0.60], lambda r: (r["recall"], -r["fpr"], r["f1"])),
        "utility_recall_minus_2fpr": best(rows, lambda r: (r["recall"] - 2.0 * r["fpr"], r["precision"], r["f1"])),
    }
    for fn_cost in fn_costs:
        suffix = cost_suffix(fn_cost, fp_cost)
        cost_key = f"expected_cost_per_sample_{suffix}"
        bayes_threshold = fp_cost / (fp_cost + fn_cost)
        bayes_row = threshold_metrics(y, scores, bayes_threshold)
        policies[f"bayes_cost_threshold_{suffix}"] = add_cost_fields(bayes_row, n, fp_cost, fn_cost)
        policies[f"min_expected_cost_{suffix}"] = best(
            rows,
            lambda r, key=cost_key: (-r[key], r["recall"], r["precision"], -r["fpr"], r["f1"]),
        )
    return {k: v for k, v in policies.items() if v is not None}, rows


def reliability_bins(y, scores, bins):
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows = []
    ece = 0.0
    mce = 0.0
    n = len(y)
    for idx in range(bins):
        lo, hi = edges[idx], edges[idx + 1]
        mask = (scores >= lo) & (scores <= hi) if idx == bins - 1 else (scores >= lo) & (scores < hi)
        count = int(mask.sum())
        if count:
            conf = float(scores[mask].mean())
            frac = float(y[mask].mean())
            gap = abs(conf - frac)
            ece += count / n * gap
            mce = max(mce, gap)
        else:
            conf, frac, gap = None, None, None
        rows.append({"bin": idx, "lower": float(lo), "upper": float(hi), "count": count, "confidence_mean": conf, "positive_fraction": frac, "abs_gap": gap})
    return rows, float(ece), float(mce)


def score_summary(y, scores, bins):
    rel, ece, mce = reliability_bins(y, scores, bins)
    return {
        "support_positive": int((y == 1).sum()),
        "support_negative": int((y == 0).sum()),
        "roc_auc": safe_auc(y, scores),
        "average_precision": safe_ap(y, scores),
        "brier_score": float(brier_score_loss(y, scores)) if len(y) else None,
        "ece": ece,
        "mce": mce,
        "reliability_bins": rel,
    }


def flatten(prefix, metrics):
    return {f"{prefix}_{k}": v for k, v in metrics.items() if k != "reliability_bins"}


def eval_one(args, method, fold, device):
    model_name = resolve_model_name(method)
    fold_data = args.data_root / args.fold_template.format(fold=fold)
    run_dir = args.runs_root / args.run_template.format(method=method, fold=fold)
    weights = run_dir / "best.pt"
    train_summary_path = run_dir / "train_summary.json"
    input_mode = "rgb"
    if train_summary_path.exists():
        train_summary = json.loads(train_summary_path.read_text(encoding="utf-8"))
        input_mode = train_summary.get("args", {}).get("input_mode", "rgb")
    val_ds = load_split(fold_data, "val", args.imgsz, input_mode=input_mode)
    test_ds = load_split(fold_data, "test", args.imgsz, input_mode=input_mode)
    if val_ds.classes != test_ds.classes:
        raise RuntimeError(f"Class mismatch for fold {fold}: {val_ds.classes} vs {test_ds.classes}")
    if args.positive_class not in val_ds.classes:
        raise RuntimeError(f"Positive class {args.positive_class!r} not in {val_ds.classes}")
    positive_idx = val_ds.classes.index(args.positive_class)
    model = build_model(model_name, len(val_ds.classes), pretrained=False).to(device)
    state = torch.load(weights, map_location=device)
    model.load_state_dict(state)
    y_val_raw, logits_val, paths_val = collect_logits(model, val_ds, device, args.batch, args.workers)
    y_test_raw, logits_test, paths_test = collect_logits(model, test_ds, device, args.batch, args.workers)
    y_val = (y_val_raw == positive_idx).astype(np.int64)
    y_test = (y_test_raw == positive_idx).astype(np.int64)

    temperature = fit_temperature(logits_val, y_val_raw)
    scores = {
        "raw": {
            "val": positive_scores(logits_val, positive_idx, 1.0),
            "test": positive_scores(logits_test, positive_idx, 1.0),
            "temperature": 1.0,
        },
        "temperature": {
            "val": positive_scores(logits_val, positive_idx, temperature),
            "test": positive_scores(logits_test, positive_idx, temperature),
            "temperature": temperature,
        },
    }

    fold_dir = args.out_dir / method / f"fold{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    payload = {
        "method": method,
        "model": model_name,
        "fold": fold,
        "weights": str(weights.resolve()),
        "data": str(fold_data.resolve()),
        "input_mode": input_mode,
        "classes": val_ds.classes,
        "positive_class": args.positive_class,
        "positive_idx": positive_idx,
        "temperature": temperature,
        "cost_matrix": {
            "false_positive_cost": float(args.fp_cost),
            "false_negative_costs": [float(x) for x in args.fn_costs],
            "rule": "predict void-risk when C_FP * (1 - p) <= C_FN * p; calibrated Bayes threshold = C_FP / (C_FP + C_FN)",
        },
        "calibrators": {},
    }
    for calibrator, parts in scores.items():
        val_scores = parts["val"]
        test_scores = parts["test"]
        selected, val_curve = choose_policies(y_val, val_scores, args.fp_cost, args.fn_costs)
        transferred = {
            policy: {
                "selected_on_val": selected_metrics,
                "transferred_to_test": (
                    lambda metrics: {
                        **metrics,
                        **{
                            k: v
                            for k, v in selected_metrics.items()
                            if k.startswith("bayes_probability_threshold_")
                        },
                    }
                )(
                    threshold_metrics(y_test, test_scores, selected_metrics["threshold"])
                ),
            }
            for policy, selected_metrics in selected.items()
        }
        for policy, item in transferred.items():
            for fn_cost in args.fn_costs:
                item["transferred_to_test"] = add_cost_fields(
                    item["transferred_to_test"],
                    len(y_test),
                    args.fp_cost,
                    float(fn_cost),
                )
        payload["calibrators"][calibrator] = {
            "temperature": parts["temperature"],
            "val_summary": score_summary(y_val, val_scores, args.bins),
            "test_summary": score_summary(y_test, test_scores, args.bins),
            "selected_policies": selected,
            "transferred_policies": transferred,
        }
        pd.DataFrame(val_curve).to_csv(fold_dir / f"{calibrator}_val_threshold_curve.csv", index=False)
        pd.DataFrame(
            [
                {"policy": p, **flatten("val", v["selected_on_val"]), **flatten("test", v["transferred_to_test"])}
                for p, v in transferred.items()
            ]
        ).to_csv(fold_dir / f"{calibrator}_transferred_policies.csv", index=False)
        pd.DataFrame(payload["calibrators"][calibrator]["val_summary"]["reliability_bins"]).to_csv(fold_dir / f"{calibrator}_val_reliability.csv", index=False)
        pd.DataFrame(payload["calibrators"][calibrator]["test_summary"]["reliability_bins"]).to_csv(fold_dir / f"{calibrator}_test_reliability.csv", index=False)
        pd.DataFrame(
            {
                "path": paths_test,
                "true": y_test.tolist(),
                "score": test_scores.tolist(),
            }
        ).to_csv(fold_dir / f"{calibrator}_test_predictions.csv", index=False)
        for policy, item in transferred.items():
            row = {
                "method": method,
                "fold": fold,
                "calibrator": calibrator,
                "temperature": parts["temperature"],
                "policy": policy,
            }
            row.update(flatten("val", item["selected_on_val"]))
            row.update(flatten("test", item["transferred_to_test"]))
            row.update(flatten("val_summary", payload["calibrators"][calibrator]["val_summary"]))
            row.update(flatten("test_summary", payload["calibrators"][calibrator]["test_summary"]))
            rows.append(row)
    (fold_dir / "calibration_threshold_policy.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return rows


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    all_rows = []
    for method in args.methods:
        for fold in args.folds:
            print(f"[eval] method={method} fold={fold}", flush=True)
            all_rows.extend(eval_one(args, method, fold, device))
    df = pd.DataFrame(all_rows)
    df.to_csv(args.out_dir / "all_transferred_policies.csv", index=False)
    group_cols = ["method", "calibrator", "policy"]
    metric_cols = [
        "test_precision",
        "test_recall",
        "test_fpr",
        "test_f1",
        "test_f0_5",
        "test_f2",
        "test_balanced_accuracy",
        "test_summary_average_precision",
        "test_summary_brier_score",
        "test_summary_ece",
    ]
    metric_cols.extend(
        sorted(
            col
            for col in df.columns
            if col.startswith("test_expected_cost_per_sample_")
            or col.startswith("test_expected_cost_per_positive_")
        )
    )
    summary_parts = []
    for keys, group in df.groupby(group_cols):
        row = dict(zip(group_cols, keys))
        row["n_folds"] = int(len(group))
        for col in metric_cols:
            row[f"{col}_mean"] = float(group[col].mean())
            row[f"{col}_sd"] = float(group[col].std(ddof=1)) if len(group) > 1 else 0.0
        summary_parts.append(row)
    summary = pd.DataFrame(summary_parts).sort_values(["policy", "method", "calibrator"])
    summary.to_csv(args.out_dir / "summary_by_policy.csv", index=False)
    print(json.dumps({"out_dir": str(args.out_dir), "rows": len(df)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
