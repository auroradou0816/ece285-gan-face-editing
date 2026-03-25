"""Evaluate edited images against originals with lightweight metrics.

This script computes:
- LPIPS (perceptual distance)
- PSNR (fidelity to original)
- MAE (pixel-wise distance)
- Sharpness (variance of Laplacian)
- Change ratio (fraction of pixels changed above a threshold)

Results are saved as:
- summary JSON
- per-attribute CSV
"""

import argparse
import csv
import json
import os
from collections import defaultdict
from statistics import mean, pstdev

import cv2
import lpips
import numpy as np
import torch
from PIL import Image


def get_device():
    """Pick the best available torch device."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_rgb(path):
    """Load an image as RGB float32 in [0, 1]."""
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return arr


def to_lpips_tensor(img_np, device):
    """Convert [H,W,3] in [0,1] to LPIPS tensor in [-1,1]."""
    ten = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).to(device)
    return ten * 2.0 - 1.0


def psnr(img1, img2):
    """Compute PSNR where both inputs are in [0, 1]."""
    mse = np.mean((img1 - img2) ** 2)
    if mse <= 1e-12:
        return float("inf")
    return 10.0 * np.log10(1.0 / mse)


def mae(img1, img2):
    """Compute MAE where both inputs are in [0, 1]."""
    return float(np.mean(np.abs(img1 - img2)))


def sharpness_var_laplacian(img):
    """Compute variance of Laplacian on grayscale image."""
    gray = cv2.cvtColor((img * 255.0).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def change_ratio(img1, img2, threshold=25.0 / 255.0):
    """Fraction of pixels changed more than threshold (RGB max channel)."""
    diff = np.max(np.abs(img1 - img2), axis=2)
    return float(np.mean(diff > threshold))


def find_original(data_dir, base_name):
    """Find original image path by trying common extensions."""
    for ext in (".png", ".jpg", ".jpeg"):
        cand = os.path.join(data_dir, base_name + ext)
        if os.path.exists(cand):
            return cand
    return None


def summarize(vals):
    """Return mean/std/min/max/count for a list."""
    if not vals:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "min": None,
            "max": None,
        }
    return {
        "count": len(vals),
        "mean": float(mean(vals)),
        "std": float(pstdev(vals) if len(vals) > 1 else 0.0),
        "min": float(min(vals)),
        "max": float(max(vals)),
    }


def main():
    """Run evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate edited outputs.")
    parser.add_argument("--data_dir", default="data", help="Original images dir")
    parser.add_argument(
        "--output_dir",
        default="res/run/output_images",
        help="Edited outputs dir: <id>/<attr>.png",
    )
    parser.add_argument(
        "--save_json",
        default="res/run/eval_summary.json",
        help="Path to save summary json",
    )
    parser.add_argument(
        "--save_csv",
        default="res/run/eval_per_attribute.csv",
        help="Path to save per-attribute csv",
    )
    parser.add_argument(
        "--max_pairs",
        type=int,
        default=0,
        help="Optional cap on number of edited pairs to evaluate (0=all)",
    )
    args = parser.parse_args()

    device = get_device()
    print(f"Using device: {device}")

    lpips_model = lpips.LPIPS(net="vgg", verbose=False).to(device)
    lpips_model.eval()

    all_metrics = defaultdict(list)
    by_attr = defaultdict(lambda: defaultdict(list))

    ids = sorted(
        d for d in os.listdir(args.output_dir)
        if os.path.isdir(os.path.join(args.output_dir, d))
    )

    n_pairs = 0
    missing_original = 0
    skipped_non_png = 0

    with torch.no_grad():
        for base_name in ids:
            orig_path = find_original(args.data_dir, base_name)
            if orig_path is None:
                missing_original += 1
                continue

            orig = load_rgb(orig_path)
            orig_t = to_lpips_tensor(orig, device)

            edit_dir = os.path.join(args.output_dir, base_name)
            files = sorted(os.listdir(edit_dir))
            for file_name in files:
                if not file_name.endswith(".png"):
                    skipped_non_png += 1
                    continue

                attr = file_name[:-4]
                edit_path = os.path.join(edit_dir, file_name)
                edit = load_rgb(edit_path)

                if edit.shape != orig.shape:
                    edit = np.asarray(
                        Image.fromarray((edit * 255.0).astype(np.uint8))
                        .resize((orig.shape[1], orig.shape[0]), Image.BILINEAR),
                        dtype=np.float32,
                    ) / 255.0

                edit_t = to_lpips_tensor(edit, device)
                lp = float(lpips_model(orig_t, edit_t).item())
                p = psnr(orig, edit)
                m = mae(orig, edit)
                sh = sharpness_var_laplacian(edit)
                cr = change_ratio(orig, edit)

                values = {
                    "lpips": lp,
                    "psnr": p,
                    "mae": m,
                    "sharpness": sh,
                    "change_ratio": cr,
                }

                for key, val in values.items():
                    all_metrics[key].append(val)
                    by_attr[attr][key].append(val)

                n_pairs += 1
                if args.max_pairs and n_pairs >= args.max_pairs:
                    break
            if args.max_pairs and n_pairs >= args.max_pairs:
                break

    summary = {
        "config": {
            "data_dir": args.data_dir,
            "output_dir": args.output_dir,
            "device": device,
            "max_pairs": args.max_pairs,
        },
        "coverage": {
            "identities_found": len(ids),
            "pairs_evaluated": n_pairs,
            "missing_original_identities": missing_original,
            "skipped_non_png_files": skipped_non_png,
        },
        "overall": {k: summarize(v) for k, v in all_metrics.items()},
        "per_attribute": {
            attr: {k: summarize(v) for k, v in m.items()}
            for attr, m in by_attr.items()
        },
    }

    os.makedirs(os.path.dirname(args.save_json), exist_ok=True)
    with open(args.save_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    os.makedirs(os.path.dirname(args.save_csv), exist_ok=True)
    with open(args.save_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "attribute",
                "count",
                "lpips_mean",
                "psnr_mean",
                "mae_mean",
                "sharpness_mean",
                "change_ratio_mean",
            ]
        )
        for attr in sorted(by_attr.keys()):
            writer.writerow(
                [
                    attr,
                    len(by_attr[attr]["lpips"]),
                    mean(by_attr[attr]["lpips"]),
                    mean(by_attr[attr]["psnr"]),
                    mean(by_attr[attr]["mae"]),
                    mean(by_attr[attr]["sharpness"]),
                    mean(by_attr[attr]["change_ratio"]),
                ]
            )

    print(f"Done. Evaluated pairs: {n_pairs}")
    print(f"Summary JSON: {args.save_json}")
    print(f"Per-attribute CSV: {args.save_csv}")


if __name__ == "__main__":
    main()
