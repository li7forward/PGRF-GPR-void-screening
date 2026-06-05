import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path


IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Create a manifest for the gprMax device-aligned simulation set. "
            "The manifest can be passed to create_manifest_cls_view.py for "
            "scenario pre-training."
        )
    )
    parser.add_argument("--root", type=Path, default=Path("GPR_sim_device_aligned"))
    parser.add_argument("--out", type=Path, default=Path("manifests/gprmax_device_aligned_manifest.csv"))
    parser.add_argument("--seed", type=int, default=2051)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--label-mode", choices=("scenario", "binary_void_like"), default="scenario")
    parser.add_argument(
        "--positive-scenarios",
        nargs="*",
        default=("void", "cavity", "air_void", "delamination", "crack"),
        help="Scenarios mapped to void_like when --label-mode=binary_void_like.",
    )
    return parser.parse_args()


def find_image(image_dir, case_id):
    for ext in IMAGE_EXTS:
        path = image_dir / f"{case_id}{ext}"
        if path.is_file():
            return path
    return None


def scenario_to_binary(scenario, positives):
    return "void_like" if scenario in set(positives) else "non_void"


def main():
    args = parse_args()
    root = args.root.expanduser().resolve()
    meta_dir = root / "meta_json"
    image_dir = root / "images"
    if not meta_dir.is_dir():
        raise FileNotFoundError(f"Missing metadata directory: {meta_dir}")
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Missing image directory: {image_dir}")

    rows = []
    missing_images = []
    for meta_path in sorted(meta_dir.glob("*.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        case_id = meta.get("case_id") or meta_path.stem
        image_path = find_image(image_dir, case_id)
        if image_path is None:
            missing_images.append(case_id)
            continue
        scenario = str(meta.get("scenario", "unknown"))
        label = scenario if args.label_mode == "scenario" else scenario_to_binary(scenario, args.positive_scenarios)
        rows.append(
            {
                "sample_id": case_id,
                "image": str(image_path.resolve()),
                "scenario": scenario,
                "label": label,
                "domain": "gprmax_device_aligned",
                "eps_concrete": meta.get("eps_concrete", ""),
                "sigma_concrete": meta.get("sigma_concrete", ""),
                "frequency_hz": meta.get("frequency_hz", ""),
            }
        )

    if not rows:
        raise RuntimeError(f"No simulation images found under {root}")

    rng = random.Random(args.seed)
    by_label = {}
    for row in rows:
        by_label.setdefault(row["label"], []).append(row)

    final_rows = []
    for label, label_rows in sorted(by_label.items()):
        rng.shuffle(label_rows)
        n = len(label_rows)
        n_test = int(round(n * args.test_ratio))
        n_val = int(round(n * args.val_ratio))
        for idx, row in enumerate(label_rows):
            if idx < n_test:
                split = "test"
            elif idx < n_test + n_val:
                split = "val"
            else:
                split = "train"
            final_rows.append({**row, "split": split})
    final_rows.sort(key=lambda r: (r["split"], r["label"], r["sample_id"]))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_id",
        "image",
        "scenario",
        "label",
        "split",
        "domain",
        "eps_concrete",
        "sigma_concrete",
        "frequency_hz",
    ]
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(final_rows)

    counts = Counter((row["split"], row["label"]) for row in final_rows)
    summary = {
        "root": str(root),
        "manifest": str(args.out.resolve()),
        "label_mode": args.label_mode,
        "num_samples": len(final_rows),
        "num_missing_images": len(missing_images),
        "missing_examples": missing_images[:20],
        "counts": {f"{split}/{label}": count for (split, label), count in sorted(counts.items())},
    }
    summary_path = args.out.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
