import argparse
import csv
import json
import shutil
from collections import Counter
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create a torchvision ImageFolder classification view from a manifest.csv file."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--image-col", type=str, default="image")
    parser.add_argument("--label-col", type=str, default="scenario")
    parser.add_argument("--split-col", type=str, default="split")
    parser.add_argument("--domain", type=str, default=None, help="Optional value required in the manifest domain column.")
    parser.add_argument("--copy", action="store_true", help="Copy files instead of symlinking.")
    return parser.parse_args()


def safe_name(text):
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in str(text))


def link_or_copy(src, dst, copy=False):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy:
        shutil.copy2(src, dst)
        return "copy"
    try:
        dst.symlink_to(src.resolve())
        return "symlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def main():
    args = parse_args()
    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    copy_modes = Counter()
    counts = Counter()
    missing = []
    with args.manifest.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {args.image_col, args.label_col, args.split_col}
        if args.domain is not None:
            required.add("domain")
        missing_cols = required.difference(reader.fieldnames or [])
        if missing_cols:
            raise KeyError(f"Missing columns in {args.manifest}: {sorted(missing_cols)}")
        for row in reader:
            if args.domain is not None and row.get("domain") != args.domain:
                continue
            split = safe_name(row[args.split_col].strip().lower())
            label = safe_name(row[args.label_col].strip())
            src = Path(row[args.image_col])
            if not src.exists():
                missing.append(str(src))
                continue
            dst = args.out / split / label / f"{safe_name(row.get('sample_id') or src.stem)}{src.suffix.lower()}"
            mode = link_or_copy(src, dst, args.copy)
            copy_modes[mode] += 1
            counts[(split, label)] += 1
            rows.append(
                {
                    "split": split,
                    "label": label,
                    "source_path": str(src.resolve()),
                    "dataset_path": str(dst.relative_to(args.out)),
                }
            )

    labels = sorted({row["label"] for row in rows})
    splits = ("train", "val", "test")
    with (args.out / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "label", "source_path", "dataset_path"])
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "manifest": str(args.manifest.resolve()),
        "view_root": str(args.out.resolve()),
        "image_col": args.image_col,
        "label_col": args.label_col,
        "split_col": args.split_col,
        "domain_filter": args.domain,
        "num_images": len(rows),
        "num_missing_images": len(missing),
        "missing_examples": missing[:20],
        "copy_modes": dict(copy_modes),
        "classes": labels,
        "counts": {
            split: {label: counts[(split, label)] for label in labels}
            for split in splits
        },
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
