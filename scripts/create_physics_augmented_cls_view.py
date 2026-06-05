#!/usr/bin/env python3
import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from torchvision import datasets

from train_torchvision_cls import GPRMultiChannelFeatures, GPRPhysicsConsistentAug


def parse_args():
    parser = argparse.ArgumentParser(
        description="Materialize an ImageFolder view with optional GPR3 features and physics-informed class-targeted augmentation."
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--feature-mode", type=str, default="rgb", choices=("rgb", "gpr3"))
    parser.add_argument("--positive-class", type=str, default="void_like")
    parser.add_argument("--positive-augmentations", type=int, default=4)
    parser.add_argument("--negative-augmentations", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2041)
    parser.add_argument("--gpr-max-time-shift", type=float, default=0.04)
    parser.add_argument("--gpr-max-trace-shift", type=float, default=0.03)
    parser.add_argument("--gpr-noise-std", type=float, default=0.025)
    parser.add_argument("--gpr-clutter-strength", type=float, default=0.18)
    parser.add_argument("--gpr-dielectric-jitter", type=float, default=0.10)
    parser.add_argument("--gpr-phase-jitter", type=float, default=0.35)
    return parser.parse_args()


def safe_stem(path):
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in path.stem)


def build_output(image, feature_mode, gpr3_builder):
    image = image.convert("RGB")
    if feature_mode == "gpr3":
        return gpr3_builder(image)
    return image


def save_image(image, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, quality=95)


def materialize_split(src_root, out_root, split, args, gpr3_builder, aug_builder):
    src_split = src_root / split
    dataset = datasets.ImageFolder(src_split)
    counts = Counter()
    originals = 0
    augmentations = 0
    suffix = "gpr3" if args.feature_mode == "gpr3" else "rgb"

    for src_path, class_idx in dataset.samples:
        src = Path(src_path)
        label = dataset.classes[class_idx]
        with Image.open(src) as image:
            image = image.convert("RGB")
            dst = out_root / split / label / f"{safe_stem(src)}__{suffix}.jpg"
            save_image(build_output(image, args.feature_mode, gpr3_builder), dst)
            counts[(split, label)] += 1
            originals += 1

            n_aug = 0
            if split == "train":
                n_aug = args.positive_augmentations if label == args.positive_class else args.negative_augmentations
            for aug_idx in range(n_aug):
                aug_img = aug_builder(image)
                aug_dst = out_root / split / label / f"{safe_stem(src)}__physaug{aug_idx:02d}_{suffix}.jpg"
                save_image(build_output(aug_img, args.feature_mode, gpr3_builder), aug_dst)
                counts[(split, label)] += 1
                augmentations += 1

    return {
        "classes": dataset.classes,
        "counts": {
            split_name: {label: int(counts[(split_name, label)]) for label in dataset.classes}
            for split_name in ("train", "val", "test")
        },
        "originals": originals,
        "augmentations": augmentations,
    }


def main():
    args = parse_args()
    if args.positive_augmentations < 0 or args.negative_augmentations < 0:
        raise ValueError("Augmentation counts must be non-negative.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True, exist_ok=True)

    gpr3_builder = GPRMultiChannelFeatures()
    aug_builder = GPRPhysicsConsistentAug(
        p=1.0,
        max_time_shift=args.gpr_max_time_shift,
        max_trace_shift=args.gpr_max_trace_shift,
        noise_std=args.gpr_noise_std,
        clutter_strength=args.gpr_clutter_strength,
        dielectric_jitter=args.gpr_dielectric_jitter,
        phase_jitter=args.gpr_phase_jitter,
    )
    split_reports = {}
    for split in ("train", "val", "test"):
        split_reports[split] = materialize_split(args.data, args.out, split, args, gpr3_builder, aug_builder)

    classes = split_reports["train"]["classes"]
    summary = {
        "source": str(args.data.resolve()),
        "out": str(args.out.resolve()),
        "feature_mode": args.feature_mode,
        "positive_class": args.positive_class,
        "positive_augmentations": args.positive_augmentations,
        "negative_augmentations": args.negative_augmentations,
        "classes": classes,
        "counts": {
            split: {label: int(split_reports[split]["counts"][split][label]) for label in classes}
            for split in ("train", "val", "test")
        },
        "split_reports": split_reports,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
