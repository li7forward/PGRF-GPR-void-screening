#!/usr/bin/env python3
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

from train_torchvision_cls import (
    build_model,
    build_transforms,
    is_classifier_parameter,
    jsonable,
    set_seed,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Pre-train a GPR3-compatible torchvision backbone on gprMax simulation data."
    )
    parser.add_argument("--data", type=Path, required=True, help="ImageFolder root. Prefer train/val[/test] split folders.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--model",
        type=str,
        default="efficientnet_b0",
        choices=("resnet18", "resnet34", "resnet50", "efficientnet_b0", "convnext_tiny", "swin_t"),
    )
    parser.add_argument("--input-mode", type=str, default="gpr3", choices=("rgb", "gpr3"))
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=2051)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Used only when --data has no train/val folders.")
    parser.add_argument("--pretrained", action="store_true", help="Start from ImageNet weights before simulation pre-training.")
    parser.add_argument(
        "--selection-metric",
        type=str,
        default="val_loss",
        choices=("val_loss", "val_accuracy", "val_balanced_accuracy"),
    )
    parser.add_argument("--backbone-name", type=str, default="sim_pretrained_backbone.pth")
    parser.add_argument("--full-name", type=str, default="best_full_model.pth")
    return parser.parse_args()


def split_indices_by_class(targets, val_ratio, seed):
    rng = np.random.default_rng(seed)
    targets = np.asarray(targets)
    train_idx = []
    val_idx = []
    for cls in np.unique(targets):
        cls_idx = np.flatnonzero(targets == cls)
        rng.shuffle(cls_idx)
        n_val = max(1, int(round(len(cls_idx) * val_ratio))) if len(cls_idx) > 1 else 0
        val_idx.extend(cls_idx[:n_val].tolist())
        train_idx.extend(cls_idx[n_val:].tolist())
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


def make_sim_loaders(args):
    train_tf, eval_tf = build_transforms(args.imgsz, input_mode=args.input_mode)
    train_dir = args.data / "train"
    val_dir = args.data / "val"
    test_dir = args.data / "test"

    if train_dir.is_dir() and val_dir.is_dir():
        train_ds = datasets.ImageFolder(train_dir, transform=train_tf)
        val_ds = datasets.ImageFolder(val_dir, transform=eval_tf)
        test_ds = datasets.ImageFolder(test_dir, transform=eval_tf) if test_dir.is_dir() else None
        if train_ds.classes != val_ds.classes or (test_ds is not None and train_ds.classes != test_ds.classes):
            raise RuntimeError("Class folders differ across simulation train/val/test splits.")
    else:
        base_train = datasets.ImageFolder(args.data, transform=train_tf)
        base_eval = datasets.ImageFolder(args.data, transform=eval_tf)
        train_idx, val_idx = split_indices_by_class(base_train.targets, args.val_ratio, args.seed)
        if not train_idx or not val_idx:
            raise RuntimeError("Could not create a non-empty stratified train/val split from simulation data.")
        train_ds = Subset(base_train, train_idx)
        val_ds = Subset(base_eval, val_idx)
        test_ds = None
        train_ds.classes = base_train.classes
        val_ds.classes = base_train.classes

    loaders = {
        "train": DataLoader(
            train_ds,
            batch_size=args.batch,
            shuffle=True,
            num_workers=args.workers,
            pin_memory=True,
        ),
        "val": DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, pin_memory=True),
    }
    if test_ds is not None:
        loaders["test"] = DataLoader(test_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, pin_memory=True)
    classes = train_ds.classes if hasattr(train_ds, "classes") else train_ds.dataset.classes
    return train_ds, val_ds, test_ds, loaders, classes


def dataset_counts(dataset, num_classes):
    if isinstance(dataset, Subset):
        targets = [dataset.dataset.targets[i] for i in dataset.indices]
    else:
        targets = dataset.targets
    return np.bincount(np.asarray(targets), minlength=num_classes).astype(int).tolist()


@torch.no_grad()
def evaluate(model, loader, criterion, device, num_classes):
    model.eval()
    total_loss = 0.0
    total_seen = 0
    y_true = []
    y_pred = []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, targets)
        pred = logits.argmax(dim=1)
        total_loss += float(loss.item()) * int(targets.numel())
        total_seen += int(targets.numel())
        y_true.extend(targets.detach().cpu().numpy().tolist())
        y_pred.extend(pred.detach().cpu().numpy().tolist())

    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    recalls = []
    for cls in range(num_classes):
        mask = y_true == cls
        recalls.append(float((y_pred[mask] == cls).mean()) if mask.any() else 0.0)
    return {
        "loss": total_loss / max(total_seen, 1),
        "accuracy": float((y_true == y_pred).mean()) if total_seen else 0.0,
        "balanced_accuracy": float(np.mean(recalls)) if recalls else 0.0,
        "num_images": int(total_seen),
    }


def strip_classifier_head(state):
    return {key: value for key, value in state.items() if not is_classifier_parameter(key)}


def score_record(record, metric):
    if metric == "val_loss":
        return -float(record["val_loss"])
    return float(record[metric])


def main():
    args = parse_args()
    set_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    train_ds, val_ds, test_ds, loaders, classes = make_sim_loaders(args)
    model = build_model(args.model, len(classes), args.pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    meta = {
        "model": args.model,
        "data": str(args.data.resolve()),
        "out": str(args.out.resolve()),
        "args": jsonable(vars(args)),
        "classes": classes,
        "class_counts": {
            "train": dataset_counts(train_ds, len(classes)),
            "val": dataset_counts(val_ds, len(classes)),
            "test": dataset_counts(test_ds, len(classes)) if test_ds is not None else None,
        },
    }
    (args.out / "pretrain_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    best_state = None
    best_record = None
    best_score = -float("inf")
    bad_epochs = 0
    history = []
    start = time.time()
    metrics_log = args.out / "epoch_metrics.jsonl"
    metrics_log.write_text("", encoding="utf-8")

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_seen = 0
        for images, targets in loaders["train"]:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * int(targets.numel())
            total_seen += int(targets.numel())
        scheduler.step()

        val_metrics = evaluate(model, loaders["val"], criterion, device, len(classes))
        train_loss = total_loss / max(total_seen, 1)
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_balanced_accuracy": val_metrics["balanced_accuracy"],
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(record)
        with metrics_log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(
            f"Epoch {epoch:03d}/{args.epochs} "
            f"train_loss={record['train_loss']:.6f} "
            f"val_loss={record['val_loss']:.6f} "
            f"val_acc={record['val_accuracy']:.4f} "
            f"val_bal_acc={record['val_balanced_accuracy']:.4f}",
            flush=True,
        )

        score = score_record(record, args.selection_metric)
        if score > best_score:
            best_score = score
            best_record = record
            bad_epochs = 0
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
            torch.save(best_state, args.out / args.full_name)
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"Early stopping at epoch {epoch}", flush=True)
                break

    if best_state is None:
        best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        best_record = history[-1] if history else None

    model.load_state_dict(best_state)
    backbone_state = strip_classifier_head(best_state)
    backbone_path = args.out / args.backbone_name
    torch.save(backbone_state, backbone_path)

    final_val = evaluate(model, loaders["val"], criterion, device, len(classes))
    final_test = evaluate(model, loaders["test"], criterion, device, len(classes)) if test_ds is not None else None
    summary = {
        **meta,
        "best_metric": args.selection_metric,
        "best_score": best_score,
        "best_record": best_record,
        "seconds": time.time() - start,
        "saved_full_model": str((args.out / args.full_name).resolve()),
        "saved_backbone": str(backbone_path.resolve()),
        "saved_backbone_keys": len(backbone_state),
        "history": history,
        "val": final_val,
        "test": final_test,
    }
    (args.out / "pretrain_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved backbone-only weights: {backbone_path}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
