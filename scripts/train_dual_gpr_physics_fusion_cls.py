
import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, models, transforms

from train_torchvision_cls import (
    GPRMultiChannelFeatures,
    GPRPhysicsConsistentAug,
    RiskSensitiveLoss,
    best_binary_operating_points,
    binary_threshold_metrics,
    class_counts,
    imagenet_norm,
    jsonable,
    set_seed,
)


class DualGPRTransform:
    def __init__(self, imgsz, train=False, physics_aug=False, aug_kwargs=None):
        self.resize = transforms.Resize((imgsz, imgsz))
        self.train = bool(train)
        self.physics_aug = GPRPhysicsConsistentAug(**(aug_kwargs or {})) if physics_aug else None
        self.gpr3 = GPRMultiChannelFeatures()
        self.to_tensor = transforms.ToTensor()
        self.norm = imagenet_norm()

    def __call__(self, image):
        image = self.resize(image.convert("RGB"))
        if self.train and self.physics_aug is not None:
            image = self.physics_aug(image)
        rgb = self.norm(self.to_tensor(image))
        gpr3 = self.norm(self.to_tensor(self.gpr3(image)))
        return torch.cat([rgb, gpr3], dim=0)


class EfficientNetB0Feature(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        self.features = model.features
        self.avgpool = model.avgpool
        self.out_dim = model.classifier[-1].in_features

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        return torch.flatten(x, 1)


class DualPhysicsGatedFusion(nn.Module):
    def __init__(self, num_classes=2, pretrained=True, dropout=0.25):
        super().__init__()
        self.rgb = EfficientNetB0Feature(pretrained=pretrained)
        self.phys = EfficientNetB0Feature(pretrained=pretrained)
        dim = self.rgb.out_dim
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Sigmoid(),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(dim * 4),
            nn.Linear(dim * 4, dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, num_classes),
        )

    def forward(self, x):
        rgb_x = x[:, :3]
        phys_x = x[:, 3:]
        fr = self.rgb(rgb_x)
        fp = self.phys(phys_x)
        g = self.gate(torch.cat([fr, fp], dim=1))
        fg = g * fr + (1.0 - g) * fp
        z = torch.cat([fg, torch.abs(fr - fp), fr * fp, g], dim=1)
        return self.classifier(z)


def load_feature_weights(branch, path):
    if path is None:
        return None
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(path, map_location="cpu")
    own = branch.state_dict()
    compatible = {}
    skipped = []
    for k, v in state.items():
        # Full EfficientNet checkpoints use keys such as features.* and avgpool.*.
        if k in own and tuple(v.shape) == tuple(own[k].shape):
            compatible[k] = v
        else:
            skipped.append(k)
    own.update(compatible)
    branch.load_state_dict(own, strict=False)
    return {"path": str(path), "loaded_keys": len(compatible), "skipped_keys": len(skipped)}


def make_loaders(args):
    aug_kwargs = {
        "p": args.gpr_aug_p,
        "max_time_shift": args.gpr_max_time_shift,
        "max_trace_shift": args.gpr_max_trace_shift,
        "noise_std": args.gpr_noise_std,
        "gain_range": tuple(args.gpr_gain_range),
        "clutter_strength": args.gpr_clutter_strength,
        "dielectric_jitter": args.gpr_dielectric_jitter,
        "phase_jitter": args.gpr_phase_jitter,
    }
    train_tf = DualGPRTransform(args.imgsz, train=True, physics_aug=args.gpr_physics_aug, aug_kwargs=aug_kwargs)
    eval_tf = DualGPRTransform(args.imgsz, train=False, physics_aug=False)
    train_ds = datasets.ImageFolder(args.data / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(args.data / "val", transform=eval_tf)
    test_ds = datasets.ImageFolder(args.data / "test", transform=eval_tf)
    sampler = None
    shuffle = True
    if args.weighted_sampler:
        counts = class_counts(train_ds)
        sample_weights = 1.0 / np.maximum(counts[np.asarray(train_ds.targets)], 1.0)
        if args.positive_class in train_ds.classes:
            pos = train_ds.classes.index(args.positive_class)
            sample_weights[np.asarray(train_ds.targets) == pos] *= float(args.sampler_positive_multiplier)
        sampler = WeightedRandomSampler(torch.as_tensor(sample_weights, dtype=torch.double), len(sample_weights), replacement=True)
        shuffle = False
    loaders = {
        "train": DataLoader(train_ds, batch_size=args.batch, shuffle=shuffle, sampler=sampler, num_workers=args.workers, pin_memory=True),
        "val": DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, pin_memory=True),
        "test": DataLoader(test_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, pin_memory=True),
    }
    return train_ds, val_ds, test_ds, loaders


@torch.no_grad()
def collect_scores(model, loader, dataset, device, positive_class):
    model.eval()
    pos_idx = dataset.classes.index(positive_class)
    scores = []
    y_true = []
    offset = 0
    rows = []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        probs = logits.softmax(dim=1)[:, pos_idx].detach().cpu().numpy().astype(float)
        t = (targets.numpy() == pos_idx).astype(int)
        batch_paths = [dataset.samples[i][0] for i in range(offset, offset + len(t))]
        offset += len(t)
        for p, yy, ss in zip(batch_paths, t, probs):
            rows.append({"path": p, "true": int(yy), "score": float(ss)})
        scores.extend(probs.tolist())
        y_true.extend(t.tolist())
    return pd.DataFrame(rows), np.asarray(y_true, dtype=np.int64), np.asarray(scores, dtype=np.float64)


def summarize_binary(y, scores, fp_cost, fn_cost):
    op = best_binary_operating_points(y, scores, fp_cost=fp_cost, fn_cost=fn_cost)
    ap = float(average_precision_score(y, scores)) if y.sum() else None
    roc = float(roc_auc_score(y, scores)) if len(np.unique(y)) > 1 else None
    brier = float(brier_score_loss(y, scores)) if len(np.unique(y)) > 1 else None
    return {"average_precision": ap, "roc_auc": roc, "brier_score": brier, "operating_points": op}


def make_optimizer(model, args):
    return torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)


def parse_args():
    p = argparse.ArgumentParser(description="Dual RGB/GPR3 physics-gated classifier for void-risk screening.")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--imgsz", type=int, default=224)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--seed", type=int, default=2037)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--pretrained", action="store_true")
    p.add_argument("--rgb-init-weights", type=Path, default=None)
    p.add_argument("--phys-init-weights", type=Path, default=None)
    p.add_argument("--loss", type=str, default="cost_sensitive_ce", choices=["ce","weighted_ce","focal","class_balanced_focal","balanced_softmax","logit_adjusted_ce","ldam","ldam_weighted","cost_sensitive_ce"])
    p.add_argument("--positive-class", type=str, default="void_like")
    p.add_argument("--training-fp-cost", type=float, default=1.0)
    p.add_argument("--training-fn-cost", type=float, default=10.0)
    p.add_argument("--selection-fp-cost", type=float, default=1.0)
    p.add_argument("--selection-fn-cost", type=float, default=10.0)
    p.add_argument("--selection-metric", type=str, default="val_min_expected_cost", choices=["val_min_expected_cost","val_average_precision","val_best_f1"])
    p.add_argument("--weighted-sampler", action="store_true")
    p.add_argument("--sampler-positive-multiplier", type=float, default=1.0)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--focal-gamma", type=float, default=2.0)
    p.add_argument("--cb-beta", type=float, default=0.999)
    p.add_argument("--logit-adjust-tau", type=float, default=1.0)
    p.add_argument("--ldam-max-margin", type=float, default=0.5)
    p.add_argument("--ldam-scale", type=float, default=30.0)
    p.add_argument("--gpr-physics-aug", action="store_true")
    p.add_argument("--gpr-aug-p", type=float, default=0.75)
    p.add_argument("--gpr-max-time-shift", type=float, default=0.04)
    p.add_argument("--gpr-max-trace-shift", type=float, default=0.03)
    p.add_argument("--gpr-noise-std", type=float, default=0.025)
    p.add_argument("--gpr-gain-range", type=float, nargs=2, default=(0.85, 1.15))
    p.add_argument("--gpr-clutter-strength", type=float, default=0.18)
    p.add_argument("--gpr-dielectric-jitter", type=float, default=0.10)
    p.add_argument("--gpr-phase-jitter", type=float, default=0.35)
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    train_ds, val_ds, test_ds, loaders = make_loaders(args)
    if train_ds.classes != val_ds.classes or train_ds.classes != test_ds.classes:
        raise RuntimeError("Class folders differ across splits")
    model = DualPhysicsGatedFusion(num_classes=len(train_ds.classes), pretrained=args.pretrained)
    init_report = {"rgb": load_feature_weights(model.rgb, args.rgb_init_weights), "phys": load_feature_weights(model.phys, args.phys_init_weights)}
    model.to(device)
    criterion = RiskSensitiveLoss(
        args.loss,
        train_ds,
        device,
        label_smoothing=args.label_smoothing,
        focal_gamma=args.focal_gamma,
        cb_beta=args.cb_beta,
        logit_adjust_tau=args.logit_adjust_tau,
        ldam_max_margin=args.ldam_max_margin,
        ldam_scale=args.ldam_scale,
        positive_class=args.positive_class,
        training_fp_cost=args.training_fp_cost,
        training_fn_cost=args.training_fn_cost,
    )
    opt = make_optimizer(model, args)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))
    best_state = None
    best_score = -float("inf")
    best_record = None
    bad = 0
    history = []
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_n = 0
        for images, targets in loaders["train"]:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * int(targets.numel())
            total_n += int(targets.numel())
        sched.step()
        _, yv, sv = collect_scores(model, loaders["val"], val_ds, device, args.positive_class)
        val_sum = summarize_binary(yv, sv, args.selection_fp_cost, args.selection_fn_cost)
        best_f1 = val_sum["operating_points"].get("best_f1", {})
        min_cost = val_sum["operating_points"].get("min_expected_cost", {})
        rec = {
            "epoch": epoch,
            "train_loss": total_loss / max(total_n, 1),
            "val_average_precision": val_sum["average_precision"],
            "val_best_f1": best_f1.get("f1"),
            "val_best_f1_threshold": best_f1.get("threshold"),
            "val_min_expected_cost": min_cost.get("expected_cost_per_sample"),
            "val_min_expected_cost_threshold": min_cost.get("threshold"),
            "lr": float(opt.param_groups[0]["lr"]),
        }
        history.append(rec)
        print(json.dumps(rec), flush=True)
        if args.selection_metric == "val_min_expected_cost":
            score = -float(rec["val_min_expected_cost"] if rec["val_min_expected_cost"] is not None else float("inf"))
        elif args.selection_metric == "val_average_precision":
            score = float(rec["val_average_precision"] or -float("inf"))
        else:
            score = float(rec["val_best_f1"] or -float("inf"))
        if score > best_score:
            best_score = score
            best_record = rec
            bad = 0
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save(best_state, args.out / "best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"Early stopping at epoch {epoch}", flush=True)
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    val_pred, yv, sv = collect_scores(model, loaders["val"], val_ds, device, args.positive_class)
    test_pred, yt, st = collect_scores(model, loaders["test"], test_ds, device, args.positive_class)
    val_pred.to_csv(args.out / "val_predictions.csv", index=False)
    test_pred.to_csv(args.out / "test_predictions.csv", index=False)
    val_sum = summarize_binary(yv, sv, args.selection_fp_cost, args.selection_fn_cost)
    test_sum = summarize_binary(yt, st, args.selection_fp_cost, args.selection_fn_cost)
    summary = {
        "model": "dual_physics_gated_fusion_effb0",
        "data": str(args.data.resolve()),
        "out": str(args.out.resolve()),
        "args": jsonable(vars(args)),
        "classes": train_ds.classes,
        "init_weights": init_report,
        "best_metric_record": best_record,
        "seconds": time.time() - start,
        "history": history,
        "val_binary": val_sum,
        "test_binary": test_sum,
    }
    (args.out / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(args.out), "best": best_record, "test_ap": test_sum["average_precision"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
