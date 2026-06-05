import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps


def median_fill_rgb(image):
    arr = np.asarray(image.convert("RGB"))
    med = np.median(arr.reshape(-1, 3), axis=0)
    return tuple(int(x) for x in med)


def pad_square(image):
    image = image.convert("RGB")
    w, h = image.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), median_fill_rgb(image))
    canvas.paste(image, ((side - w) // 2, (side - h) // 2))
    return canvas


def crop_top(image, frac):
    image = image.convert("RGB")
    w, h = image.size
    top = max(0, min(h - 2, int(round(frac * h))))
    return image.crop((0, top, w, h))


def percentile_contrast(image):
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    lo, hi = np.percentile(gray, [1.0, 99.0])
    if hi <= lo:
        return image.convert("RGB")
    out = np.clip((gray - lo) / (hi - lo), 0.0, 1.0)
    return Image.fromarray((out * 255.0).astype(np.uint8)).convert("RGB")


VARIANTS = {
    "original": lambda im: im.convert("RGB"),
    "timecrop15": lambda im: crop_top(im, 0.15),
    "timecrop25": lambda im: crop_top(im, 0.25),
    "pad_square": lambda im: pad_square(im),
    "timecrop15_pad_square": lambda im: pad_square(crop_top(im, 0.15)),
    "timecrop25_pad_square": lambda im: pad_square(crop_top(im, 0.25)),
    "horizontal_reverse": lambda im: ImageOps.mirror(im.convert("RGB")),
    "rot90_cw": lambda im: im.convert("RGB").rotate(-90, expand=True),
    "rot90_ccw": lambda im: im.convert("RGB").rotate(90, expand=True),
    "contrast_norm": lambda im: percentile_contrast(im),
    "contrast_norm_timecrop15": lambda im: percentile_contrast(crop_top(im, 0.15)),
}


def main():
    parser = argparse.ArgumentParser(description="Prepare fixed real-specimen preprocessing variants.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    args = parser.parse_args()

    manifest = pd.read_csv(args.input / "manifest.csv")
    args.out_root.mkdir(parents=True, exist_ok=True)
    for name, fn in VARIANTS.items():
        out_dir = args.out_root / name
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for _, row in manifest.iterrows():
            with Image.open(args.input / row["image_path"]) as image:
                out = fn(image)
            out_name = row["image_path"]
            out.save(out_dir / out_name)
            new_row = row.to_dict()
            new_row["preprocess_variant"] = name
            new_row["variant_width_px"] = out.size[0]
            new_row["variant_height_px"] = out.size[1]
            rows.append(new_row)
        pd.DataFrame(rows).to_csv(out_dir / "manifest.csv", index=False)
        print(name, out_dir)


if __name__ == "__main__":
    main()
