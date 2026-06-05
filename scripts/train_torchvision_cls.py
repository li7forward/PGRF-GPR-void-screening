import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, models, transforms
from PIL import Image, ImageFilter


def parse_args():
    parser = argparse.ArgumentParser(description="Train torchvision image classifiers on YOLO-style cls folders.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--model",
        type=str,
        default="resnet18",
        choices=("resnet18", "resnet34", "resnet50", "efficientnet_b0", "convnext_tiny", "swin_t"),
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=2037)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup-epochs", type=int, default=0, help="Optional head-only warm-up epochs before full fine-tuning.")
    parser.add_argument("--warmup-lr", type=float, default=1e-3, help="Learning rate for the optional warm-up stage.")
    parser.add_argument("--freeze-backbone-warmup", action="store_true", help="Freeze all non-classifier parameters during warm-up.")
    parser.add_argument("--backbone-lr", type=float, default=None, help="Optional backbone learning rate for full fine-tuning.")
    parser.add_argument("--head-lr", type=float, default=None, help="Optional classifier-head learning rate for full fine-tuning.")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--init-weights", type=Path, default=None, help="Optional checkpoint to initialize the model before training.")
    parser.add_argument("--init-strict", action="store_true", help="Require --init-weights to match the full model, including the classifier head.")
    parser.add_argument(
        "--selection-metric",
        type=str,
        default="val_balanced_accuracy",
        choices=("val_balanced_accuracy", "val_average_precision", "val_best_f1", "val_min_expected_cost"),
        help="Checkpoint selection metric. Use AP/F1/cost for binary void-risk runs.",
    )
    parser.add_argument("--positive-class", type=str, default="void_like")
    parser.add_argument("--selection-fp-cost", type=float, default=1.0)
    parser.add_argument("--selection-fn-cost", type=float, default=10.0)
    parser.add_argument(
        "--input-mode",
        type=str,
        default="rgb",
        choices=("rgb", "gpr3"),
        help="rgb keeps the original 3-channel image; gpr3 builds raw/background-removed/envelope channels.",
    )
    parser.add_argument("--balanced-loss", action="store_true")
    parser.add_argument(
        "--loss",
        type=str,
        default="ce",
        choices=(
            "ce",
            "weighted_ce",
            "focal",
            "class_balanced_focal",
            "balanced_softmax",
            "logit_adjusted_ce",
            "ldam",
            "ldam_weighted",
            "cost_sensitive_ce",
        ),
    )
    parser.add_argument("--training-fp-cost", type=float, default=1.0)
    parser.add_argument("--training-fn-cost", type=float, default=10.0)
    parser.add_argument("--weighted-sampler", action="store_true")
    parser.add_argument("--sampler-positive-multiplier", type=float, default=1.0)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--cb-beta", type=float, default=0.999)
    parser.add_argument("--logit-adjust-tau", type=float, default=1.0)
    parser.add_argument("--ldam-max-margin", type=float, default=0.5)
    parser.add_argument("--ldam-scale", type=float, default=30.0)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument(
        "--gpr-physics-aug",
        action="store_true",
        help="Use conservative GPR physics-consistent B-scan augmentation during training.",
    )
    parser.add_argument("--gpr-aug-p", type=float, default=0.75)
    parser.add_argument("--gpr-max-time-shift", type=float, default=0.04, help="Max vertical time-zero shift as image-height fraction.")
    parser.add_argument("--gpr-max-trace-shift", type=float, default=0.03, help="Max lateral trace shift as image-width fraction.")
    parser.add_argument("--gpr-noise-std", type=float, default=0.025)
    parser.add_argument("--gpr-gain-range", type=float, nargs=2, default=(0.85, 1.15))
    parser.add_argument("--gpr-clutter-strength", type=float, default=0.18)
    parser.add_argument("--gpr-dielectric-jitter", type=float, default=0.10)
    parser.add_argument("--gpr-phase-jitter", type=float, default=0.35)
    return parser.parse_args()


def jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def imagenet_norm():
    return transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))


def normalize01(arr):
    arr = np.asarray(arr, dtype=np.float32)
    lo = float(np.percentile(arr, 1.0))
    hi = float(np.percentile(arr, 99.0))
    if hi <= lo:
        lo = float(arr.min())
        hi = float(arr.max())
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def analytic_signal_time(arr):
    """Numpy Hilbert transform along the A-scan/depth axis."""
    x = np.asarray(arr, dtype=np.float32)
    n = x.shape[0]
    spec = np.fft.fft(x, axis=0)
    filt = np.zeros(n, dtype=np.float32)
    if n % 2 == 0:
        filt[0] = 1.0
        filt[n // 2] = 1.0
        filt[1 : n // 2] = 2.0
    else:
        filt[0] = 1.0
        filt[1 : (n + 1) // 2] = 2.0
    return np.fft.ifft(spec * filt[:, None], axis=0)


class GPRMultiChannelFeatures:
    """Build raw/background-removed/envelope channels from a B-scan image."""

    def __call__(self, image):
        raw = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
        mean_trace = raw.mean(axis=1, keepdims=True)
        background_removed = raw - mean_trace
        envelope = np.abs(analytic_signal_time(background_removed))
        stacked = np.stack(
            [
                normalize01(raw),
                normalize01(background_removed),
                normalize01(envelope),
            ],
            axis=-1,
        )
        return Image.fromarray((stacked * 255.0).astype(np.uint8))


class GPRPhysicsConsistentAug:
    """Physics-informed B-scan perturbations that preserve lateral/depth semantics.

    No flips or random crops are used. The transform perturbs amplitude, mixes a
    background-clutter component, applies a small dielectric time-axis warp, and
    adds a mild phase perturbation along the A-scan/depth axis.
    """

    def __init__(
        self,
        p=0.75,
        max_time_shift=0.04,
        max_trace_shift=0.03,
        noise_std=0.025,
        gain_range=(0.85, 1.15),
        clutter_strength=0.18,
        dielectric_jitter=0.10,
        phase_jitter=0.35,
    ):
        self.p = float(p)
        self.max_time_shift = float(max_time_shift)
        self.max_trace_shift = float(max_trace_shift)
        self.noise_std = float(noise_std)
        self.gain_range = tuple(float(x) for x in gain_range)
        self.clutter_strength = float(clutter_strength)
        self.dielectric_jitter = float(dielectric_jitter)
        self.phase_jitter = float(phase_jitter)

    def __call__(self, image):
        if random.random() > self.p:
            return image
        arr = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
        h, w = arr.shape

        gain = random.uniform(*self.gain_range)
        offset = random.uniform(-0.025, 0.025)
        arr = arr * gain + offset

        max_dy = int(round(self.max_time_shift * h))
        if max_dy > 0:
            dy = random.randint(-max_dy, max_dy)
            if dy != 0:
                fill = float(np.median(arr))
                shifted = np.empty_like(arr)
                if dy > 0:
                    shifted[:dy, :] = fill
                    shifted[dy:, :] = arr[:-dy, :]
                else:
                    shifted[dy:, :] = fill
                    shifted[:dy, :] = arr[-dy:, :]
                arr = shifted

        if self.dielectric_jitter > 0 and random.random() < 0.60:
            eps_scale = 1.0 + random.uniform(-self.dielectric_jitter, self.dielectric_jitter)
            eps_scale = max(0.75, eps_scale)
            y = np.arange(h, dtype=np.float32)
            center = random.uniform(0.15 * h, 0.85 * h)
            width = random.uniform(0.18 * h, 0.45 * h)
            local = np.exp(-0.5 * ((y - center) / max(width, 1.0)) ** 2)
            source_y = y / (1.0 + (np.sqrt(eps_scale) - 1.0) * local)
            warped = np.empty_like(arr)
            for x in range(w):
                warped[:, x] = np.interp(y, source_y, arr[:, x], left=arr[0, x], right=arr[-1, x])
            arr = warped

        max_dx = int(round(self.max_trace_shift * w))
        if max_dx > 0:
            dx = random.randint(-max_dx, max_dx)
            if dx != 0:
                arr = np.roll(arr, shift=dx, axis=1)

        if self.clutter_strength > 0 and random.random() < 0.65:
            mean_trace = arr.mean(axis=1, keepdims=True)
            lateral = np.linspace(0, 2 * np.pi, w, dtype=np.float32)[None, :]
            phase = random.uniform(0.0, 2 * np.pi)
            scale = random.uniform(-self.clutter_strength, self.clutter_strength)
            modulation = 1.0 + 0.35 * np.sin(lateral + phase)
            arr = arr + scale * (mean_trace - mean_trace.mean()) * modulation

        if self.phase_jitter > 0 and random.random() < 0.45:
            analytic = analytic_signal_time(arr - arr.mean(axis=1, keepdims=True))
            phase = random.uniform(-self.phase_jitter, self.phase_jitter)
            shifted = np.real(analytic * np.exp(1j * phase))
            arr = arr.mean(axis=1, keepdims=True) + shifted

        if random.random() < 0.45:
            y = np.linspace(0, 2 * np.pi, h, dtype=np.float32)[:, None]
            phase = random.uniform(0, 2 * np.pi)
            drift = random.uniform(-0.025, 0.025) * np.sin(y + phase)
            arr = arr + drift

        if self.noise_std > 0 and random.random() < 0.65:
            arr = arr + np.random.normal(0.0, self.noise_std, size=arr.shape).astype(np.float32)

        arr = np.clip(arr, 0.0, 1.0)
        out = Image.fromarray((arr * 255.0).astype(np.uint8)).convert("RGB")
        if random.random() < 0.15:
            out = out.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.2, 0.6)))
        return out


def build_transforms(
    imgsz,
    input_mode="rgb",
    gpr_physics_aug=False,
    gpr_aug_p=0.75,
    gpr_max_time_shift=0.04,
    gpr_max_trace_shift=0.03,
    gpr_noise_std=0.025,
    gpr_gain_range=(0.85, 1.15),
    gpr_clutter_strength=0.18,
    gpr_dielectric_jitter=0.10,
    gpr_phase_jitter=0.35,
):
    train_steps = [transforms.Resize((imgsz, imgsz))]
    if gpr_physics_aug:
        train_steps.append(
            GPRPhysicsConsistentAug(
                p=gpr_aug_p,
                max_time_shift=gpr_max_time_shift,
                max_trace_shift=gpr_max_trace_shift,
                noise_std=gpr_noise_std,
                gain_range=gpr_gain_range,
                clutter_strength=gpr_clutter_strength,
                dielectric_jitter=gpr_dielectric_jitter,
                phase_jitter=gpr_phase_jitter,
            )
        )
    if input_mode == "gpr3":
        train_steps.append(GPRMultiChannelFeatures())
    train_steps.extend(
        [
            transforms.ToTensor(),
            imagenet_norm(),
        ]
    )
    train_tf = transforms.Compose(
        train_steps
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((imgsz, imgsz)),
            *([GPRMultiChannelFeatures()] if input_mode == "gpr3" else []),
            transforms.ToTensor(),
            imagenet_norm(),
        ]
    )
    return train_tf, eval_tf


def build_model(name, num_classes, pretrained):
    weights = None
    if pretrained:
        if name == "resnet18":
            weights = models.ResNet18_Weights.IMAGENET1K_V1
        elif name == "resnet34":
            weights = models.ResNet34_Weights.IMAGENET1K_V1
        elif name == "resnet50":
            weights = models.ResNet50_Weights.IMAGENET1K_V1
        elif name == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
        elif name == "convnext_tiny":
            weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1
        elif name == "swin_t":
            weights = models.Swin_T_Weights.IMAGENET1K_V1
    model = getattr(models, name)(weights=weights)
    if hasattr(model, "fc"):
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    elif name.startswith("efficientnet"):
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    elif name.startswith("convnext"):
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    elif name.startswith("swin"):
        in_features = model.head.in_features
        model.head = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"Unsupported model head for {name}")
    return model


def load_initial_weights(model, path, strict=False):
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(path, map_location="cpu")
    if strict:
        model.load_state_dict(state)
        return {
            "path": str(path),
            "strict": True,
            "loaded_keys": len(state),
            "skipped_keys": [],
        }
    model_state = model.state_dict()
    compatible = {
        key: value
        for key, value in state.items()
        if key in model_state and tuple(value.shape) == tuple(model_state[key].shape)
    }
    skipped = [
        key
        for key, value in state.items()
        if key not in model_state or tuple(value.shape) != tuple(model_state[key].shape)
    ]
    model_state.update(compatible)
    model.load_state_dict(model_state, strict=False)
    return {
        "path": str(path),
        "strict": False,
        "loaded_keys": len(compatible),
        "skipped_keys": skipped,
    }


def is_classifier_parameter(name):
    return name.startswith(("fc.", "classifier.", "head."))


def set_backbone_trainable(model, trainable):
    for name, param in model.named_parameters():
        param.requires_grad = bool(trainable) or is_classifier_parameter(name)


def make_optimizer(model, lr, weight_decay, backbone_lr=None, head_lr=None):
    backbone_params = []
    head_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if is_classifier_parameter(name):
            head_params.append(param)
        else:
            backbone_params.append(param)

    groups = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": float(backbone_lr if backbone_lr is not None else lr)})
    if head_params:
        groups.append({"params": head_params, "lr": float(head_lr if head_lr is not None else lr)})
    if not groups:
        raise RuntimeError("No trainable parameters are available for the optimizer.")
    return torch.optim.AdamW(groups, lr=lr, weight_decay=weight_decay)


def count_trainable_parameters(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def class_counts(dataset):
    counts = np.bincount(np.array(dataset.targets), minlength=len(dataset.classes)).astype(np.float64)
    return counts


def inverse_class_weights(dataset, device):
    counts = class_counts(dataset)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=device)


def class_balanced_weights(dataset, beta, device):
    counts = class_counts(dataset)
    effective_num = 1.0 - np.power(beta, counts)
    weights = (1.0 - beta) / np.maximum(effective_num, 1e-12)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=device)


class RiskSensitiveLoss(nn.Module):
    def __init__(
        self,
        loss_name,
        dataset,
        device,
        balanced_loss=False,
        label_smoothing=0.0,
        focal_gamma=2.0,
        cb_beta=0.999,
        logit_adjust_tau=1.0,
        ldam_max_margin=0.5,
        ldam_scale=30.0,
        positive_class="void_like",
        training_fp_cost=1.0,
        training_fn_cost=10.0,
    ):
        super().__init__()
        if balanced_loss and loss_name == "ce":
            loss_name = "weighted_ce"
        self.loss_name = loss_name
        self.focal_gamma = focal_gamma
        self.label_smoothing = label_smoothing
        self.ce_weight = None
        if loss_name == "weighted_ce":
            self.ce_weight = inverse_class_weights(dataset, device)
        elif loss_name == "class_balanced_focal":
            self.ce_weight = class_balanced_weights(dataset, cb_beta, device)
        elif loss_name == "ldam_weighted":
            self.ce_weight = inverse_class_weights(dataset, device)
        elif loss_name == "cost_sensitive_ce":
            positive_idx = dataset.classes.index(positive_class) if positive_class in dataset.classes else len(dataset.classes) - 1
            weights = torch.full((len(dataset.classes),), float(training_fp_cost), dtype=torch.float32, device=device)
            weights[positive_idx] = float(training_fn_cost)
            self.ce_weight = weights / weights.mean().clamp_min(1e-12)
        counts = torch.tensor(class_counts(dataset), dtype=torch.float32, device=device).clamp_min(1.0)
        priors = counts / counts.sum()
        self.log_counts = counts.log()
        self.log_priors = priors.log()
        self.logit_adjust_tau = logit_adjust_tau
        margins = 1.0 / torch.sqrt(torch.sqrt(counts))
        self.ldam_margins = margins * (ldam_max_margin / margins.max())
        self.ldam_scale = ldam_scale

    def forward(self, logits, targets):
        if self.loss_name == "balanced_softmax":
            return nn.functional.cross_entropy(
                logits + self.log_counts,
                targets,
                label_smoothing=self.label_smoothing,
            )
        if self.loss_name == "logit_adjusted_ce":
            return nn.functional.cross_entropy(
                logits + self.logit_adjust_tau * self.log_priors,
                targets,
                label_smoothing=self.label_smoothing,
            )
        if self.loss_name in ("ldam", "ldam_weighted"):
            target_margins = self.ldam_margins[targets].unsqueeze(1)
            adjusted = logits.scatter_add(
                1,
                targets.unsqueeze(1),
                -target_margins,
            )
            return nn.functional.cross_entropy(
                self.ldam_scale * adjusted,
                targets,
                weight=self.ce_weight,
                label_smoothing=self.label_smoothing,
            )
        if self.loss_name in ("focal", "class_balanced_focal"):
            ce = nn.functional.cross_entropy(
                logits,
                targets,
                weight=self.ce_weight,
                reduction="none",
                label_smoothing=self.label_smoothing,
            )
            pt = torch.exp(-ce)
            return ((1.0 - pt) ** self.focal_gamma * ce).mean()
        return nn.functional.cross_entropy(
            logits,
            targets,
            weight=self.ce_weight,
            label_smoothing=self.label_smoothing,
        )


def make_loaders(data_root, imgsz, batch, workers, args=None):
    train_tf, eval_tf = build_transforms(
        imgsz,
        input_mode=args.input_mode if args is not None else "rgb",
        gpr_physics_aug=bool(args.gpr_physics_aug) if args is not None else False,
        gpr_aug_p=args.gpr_aug_p if args is not None else 0.75,
        gpr_max_time_shift=args.gpr_max_time_shift if args is not None else 0.04,
        gpr_max_trace_shift=args.gpr_max_trace_shift if args is not None else 0.03,
        gpr_noise_std=args.gpr_noise_std if args is not None else 0.025,
        gpr_gain_range=args.gpr_gain_range if args is not None else (0.85, 1.15),
        gpr_clutter_strength=args.gpr_clutter_strength if args is not None else 0.18,
        gpr_dielectric_jitter=args.gpr_dielectric_jitter if args is not None else 0.10,
        gpr_phase_jitter=args.gpr_phase_jitter if args is not None else 0.35,
    )
    train_ds = datasets.ImageFolder(data_root / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(data_root / "val", transform=eval_tf)
    test_ds = datasets.ImageFolder(data_root / "test", transform=eval_tf)
    train_sampler = None
    train_shuffle = True
    if args is not None and args.weighted_sampler:
        counts = class_counts(train_ds)
        sample_weights = 1.0 / np.maximum(counts[np.asarray(train_ds.targets)], 1.0)
        if args.positive_class in train_ds.classes:
            positive_idx = train_ds.classes.index(args.positive_class)
            sample_weights[np.asarray(train_ds.targets) == positive_idx] *= float(args.sampler_positive_multiplier)
        train_sampler = WeightedRandomSampler(
            weights=torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(sample_weights),
            replacement=True,
        )
        train_shuffle = False
    loaders = {
        "train": DataLoader(
            train_ds,
            batch_size=batch,
            shuffle=train_shuffle,
            sampler=train_sampler,
            num_workers=workers,
            pin_memory=True,
        ),
        "val": DataLoader(val_ds, batch_size=batch, shuffle=False, num_workers=workers, pin_memory=True),
        "test": DataLoader(test_ds, batch_size=batch, shuffle=False, num_workers=workers, pin_memory=True),
    }
    return train_ds, val_ds, test_ds, loaders


def binary_threshold_metrics(y, scores, threshold):
    pred = (scores >= threshold).astype(np.int64)
    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    f1 = 2.0 * precision * recall / (precision + recall + 1e-12)
    return {
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "fpr": float(fpr),
        "f1": float(f1),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def best_binary_operating_points(y, scores, fp_cost=1.0, fn_cost=10.0):
    if len(y) == 0 or len(np.unique(y)) < 2:
        return {}
    unique = np.unique(scores)
    mids = (unique[:-1] + unique[1:]) / 2.0 if len(unique) > 1 else unique
    thresholds = np.unique(np.concatenate(([0.0, 0.5, 1.0], unique, mids)))
    rows = [binary_threshold_metrics(y, scores, th) for th in thresholds]
    best_f1 = max(rows, key=lambda r: (r["f1"], r["recall"], r["precision"], -r["fpr"]))
    for row in rows:
        row["expected_cost"] = float(fp_cost) * row["fp"] + float(fn_cost) * row["fn"]
        row["expected_cost_per_sample"] = row["expected_cost"] / max(len(y), 1)
    min_cost = min(rows, key=lambda r: (r["expected_cost_per_sample"], -r["recall"], -r["precision"], r["fpr"]))
    return {"best_f1": best_f1, "min_expected_cost": min_cost}


@torch.no_grad()
def evaluate(
    model,
    loader,
    device,
    classes,
    include_predictions=False,
    positive_class=None,
    fp_cost=1.0,
    fn_cost=10.0,
):
    model.eval()
    y_true = []
    y_pred = []
    confidences = []
    positive_scores = []
    prediction_rows = []
    positive_idx = classes.index(positive_class) if positive_class in classes else None
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        probs = logits.softmax(dim=1)
        conf, pred = probs.max(dim=1)
        y_true.extend(targets.numpy().tolist())
        y_pred.extend(pred.cpu().numpy().tolist())
        confidences.extend(conf.cpu().numpy().tolist())
        if positive_idx is not None:
            positive_scores.extend(probs[:, positive_idx].detach().cpu().numpy().astype(float).tolist())

    labels = list(range(len(classes)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    per_class = {}
    recalls = []
    precisions = []
    for idx, name in enumerate(classes):
        tp = int(cm[idx, idx])
        support = int(cm[idx].sum())
        predicted = int(cm[:, idx].sum())
        recall = tp / support if support else 0.0
        precision = tp / predicted if predicted else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        recalls.append(recall)
        precisions.append(precision)
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    confusion = {
        classes[i]: {classes[j]: int(cm[i, j]) for j in labels}
        for i in labels
    }
    prediction_counts = {classes[i]: int(cm[:, i].sum()) for i in labels}
    payload = {
        "num_images": len(y_true),
        "accuracy": float(np.mean(np.array(y_true) == np.array(y_pred))) if y_true else 0.0,
        "balanced_accuracy": float(np.mean(recalls)) if recalls else 0.0,
        "macro_precision": float(np.mean(precisions)) if precisions else 0.0,
        "classes": classes,
        "per_class": per_class,
        "confusion": confusion,
        "prediction_counts": prediction_counts,
        "mean_confidence": float(np.mean(confidences)) if confidences else 0.0,
    }
    if positive_idx is not None:
        y_binary = (np.asarray(y_true, dtype=np.int64) == positive_idx).astype(np.int64)
        scores = np.asarray(positive_scores, dtype=np.float64)
        payload["positive_class"] = positive_class
        payload["positive_idx"] = positive_idx
        payload["average_precision"] = float(average_precision_score(y_binary, scores)) if y_binary.sum() else None
        payload["operating_points"] = best_binary_operating_points(y_binary, scores, fp_cost=fp_cost, fn_cost=fn_cost)
    if include_predictions:
        payload["predictions"] = [
            {
                "true": classes[int(t)],
                "pred": classes[int(p)],
                "confidence": float(c),
            }
            for t, p, c in zip(y_true, y_pred, confidences)
        ]
    return payload


def main():
    args = parse_args()
    set_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    train_ds, val_ds, test_ds, loaders = make_loaders(args.data, args.imgsz, args.batch, args.workers, args)
    if train_ds.classes != val_ds.classes or train_ds.classes != test_ds.classes:
        raise RuntimeError("Class folders differ across train/val/test splits.")

    model = build_model(args.model, len(train_ds.classes), args.pretrained)
    init_report = None
    if args.init_weights is not None:
        init_report = load_initial_weights(model, args.init_weights, strict=args.init_strict)
    model = model.to(device)
    criterion = RiskSensitiveLoss(
        args.loss,
        train_ds,
        device,
        balanced_loss=args.balanced_loss,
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
    best_state = None
    best_score = -float("inf")
    best_metric_record = None
    bad_epochs = 0
    history = []
    start = time.time()
    warmup_epochs = max(0, min(int(args.warmup_epochs), int(args.epochs)))
    full_epochs = max(0, int(args.epochs) - warmup_epochs)
    stages = []
    if warmup_epochs > 0:
        stages.append(("warmup_head", warmup_epochs))
    if full_epochs > 0:
        stages.append(("full_finetune", full_epochs))
    global_epoch = 0
    stop_training = False

    for stage_name, stage_epochs in stages:
        if stage_name == "warmup_head":
            set_backbone_trainable(model, not args.freeze_backbone_warmup)
            optimizer = make_optimizer(model, args.warmup_lr, args.weight_decay)
        else:
            set_backbone_trainable(model, True)
            optimizer = make_optimizer(
                model,
                args.lr,
                args.weight_decay,
                backbone_lr=args.backbone_lr,
                head_lr=args.head_lr,
            )
            if warmup_epochs > 0:
                bad_epochs = 0
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(stage_epochs, 1))
        stage_header = {
            "stage": stage_name,
            "epochs": stage_epochs,
            "trainable_parameters": count_trainable_parameters(model),
            "lrs": [float(group["lr"]) for group in optimizer.param_groups],
        }
        print(json.dumps(stage_header), flush=True)

        for stage_epoch in range(1, stage_epochs + 1):
            global_epoch += 1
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

            val_metrics = evaluate(
                model,
                loaders["val"],
                device,
                train_ds.classes,
                positive_class=args.positive_class,
                fp_cost=args.selection_fp_cost,
                fn_cost=args.selection_fn_cost,
            )
            train_loss = total_loss / max(total_seen, 1)
            operating = val_metrics.get("operating_points", {})
            best_f1 = operating.get("best_f1", {})
            min_cost = operating.get("min_expected_cost", {})
            record = {
                "epoch": global_epoch,
                "stage": stage_name,
                "stage_epoch": stage_epoch,
                "train_loss": train_loss,
                "val_accuracy": val_metrics["accuracy"],
                "val_balanced_accuracy": val_metrics["balanced_accuracy"],
                "val_average_precision": val_metrics.get("average_precision"),
                "val_best_f1": best_f1.get("f1"),
                "val_best_f1_threshold": best_f1.get("threshold"),
                "val_min_expected_cost": min_cost.get("expected_cost_per_sample"),
                "val_min_expected_cost_threshold": min_cost.get("threshold"),
                "lrs": [float(group["lr"]) for group in optimizer.param_groups],
            }
            history.append(record)
            print(json.dumps(record), flush=True)

            if args.selection_metric == "val_min_expected_cost":
                score = -float(min_cost.get("expected_cost_per_sample", float("inf")))
            else:
                value = record.get(args.selection_metric)
                score = float(value) if value is not None else -float("inf")
            if score > best_score:
                best_score = score
                best_metric_record = record
                bad_epochs = 0
                best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                torch.save(best_state, args.out / "best.pt")
            else:
                bad_epochs += 1
                if bad_epochs >= args.patience:
                    print(f"Early stopping at epoch {global_epoch} ({stage_name})", flush=True)
                    stop_training = True
                    break
        if stop_training:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    val_metrics = evaluate(
        model,
        loaders["val"],
        device,
        train_ds.classes,
        positive_class=args.positive_class,
        fp_cost=args.selection_fp_cost,
        fn_cost=args.selection_fn_cost,
    )
    test_metrics = evaluate(
        model,
        loaders["test"],
        device,
        train_ds.classes,
        positive_class=args.positive_class,
        fp_cost=args.selection_fp_cost,
        fn_cost=args.selection_fn_cost,
    )
    summary = {
        "model": args.model,
        "data": str(args.data.resolve()),
        "out": str(args.out.resolve()),
        "args": jsonable(vars(args)),
        "classes": train_ds.classes,
        "pretrained": args.pretrained,
        "init_weights": init_report,
        "balanced_loss": args.balanced_loss,
        "loss": args.loss,
        "selection_metric": args.selection_metric,
        "training_schedule": {
            "warmup_epochs": warmup_epochs,
            "full_finetune_epochs": full_epochs,
            "freeze_backbone_warmup": bool(args.freeze_backbone_warmup),
            "lr": args.lr,
            "warmup_lr": args.warmup_lr,
            "backbone_lr": args.backbone_lr,
            "head_lr": args.head_lr,
        },
        "best_selection_score": best_score,
        "best_metric_record": best_metric_record,
        "seconds": time.time() - start,
        "history": history,
        "val": val_metrics,
        "test": test_metrics,
    }
    (args.out / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.out / "detailed_val.json").write_text(json.dumps(val_metrics, indent=2), encoding="utf-8")
    (args.out / "detailed_test.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
