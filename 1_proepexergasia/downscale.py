"""
Υποδιπλασιασμος εικονων + μασκων: 6048x8064 (48MP) -> 3024x4032 (12MP)

Γιατι:
  - 48MP => ~3.7 GB RAM/εικονα στο FeatureExtraction -> crash
  - 48MP => βεβαιο OOM στο DepthMap με 6GB VRAM
  - Το EXIF διατηρειται, ωστε το Meshroom να διαβαζει focal/sensor

ΧΡΗΣΗ:
    cd D:\\sam2_work\\sam2
    (venv ενεργο)
    pip install pillow
    python downscale.py

Δημιουργει 3 νεους φακελους (τα πρωτοτυπα ΔΕΝ πειραζονται):
    photogrammetry_upper_small
    photogrammetry_lower_small
    masks_small
"""

import os
import glob
import numpy as np
import cv2
from PIL import Image

# ============================== CONFIG ==============================

BASE = r"D:\photogrammetry st3_iphone"

IMAGE_DIRS = [
    os.path.join(BASE, "photogrammetry_upper"),
    os.path.join(BASE, "photogrammetry_lower"),
]
MASKS_DIR = os.path.join(BASE, "masks")

SCALE = 0.5          # 6048x8064 -> 3024x4032 (12.2 MP)
JPEG_QUALITY = 95

# ====================================================================


def out_dir_for(path):
    return path + "_small"


def downscale_images(src_dir):
    dst_dir = out_dir_for(src_dir)
    os.makedirs(dst_dir, exist_ok=True)

    files = []
    for e in ("*.jpg", "*.jpeg", "*.JPG", "*.JPEG", "*.png", "*.PNG"):
        files += glob.glob(os.path.join(src_dir, e))
    files = sorted(set(files))

    print(f"\n{src_dir}  ->  {len(files)} εικονες")
    for i, path in enumerate(files, 1):
        im = Image.open(path)
        exif = im.info.get("exif")          # ΚΡΙΣΙΜΟ: το Meshroom το χρειαζεται
        w, h = im.size
        nw, nh = int(round(w * SCALE)), int(round(h * SCALE))
        im = im.resize((nw, nh), Image.LANCZOS)

        dst = os.path.join(dst_dir, os.path.basename(path))
        if exif:
            im.save(dst, quality=JPEG_QUALITY, exif=exif)
        else:
            im.save(dst, quality=JPEG_QUALITY)
            print(f"    ! χωρις EXIF: {os.path.basename(path)}")

        if i % 20 == 0 or i == len(files):
            print(f"    {i}/{len(files)}  ({nw}x{nh})")
    return dst_dir, len(files)


def downscale_masks(src_dir):
    dst_dir = out_dir_for(src_dir)
    os.makedirs(dst_dir, exist_ok=True)

    files = sorted(glob.glob(os.path.join(src_dir, "*.png")))
    print(f"\n{src_dir}  ->  {len(files)} μασκες")

    for i, path in enumerate(files, 1):
        m = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        h, w = m.shape[:2]
        nw, nh = int(round(w * SCALE)), int(round(h * SCALE))
        # INTER_NEAREST: κραταει τη μασκα δυαδικη (0 / 255)
        m = cv2.resize(m, (nw, nh), interpolation=cv2.INTER_NEAREST)

        dst = os.path.join(dst_dir, os.path.basename(path))
        cv2.imencode(".png", m)[1].tofile(dst)

        if i % 40 == 0 or i == len(files):
            print(f"    {i}/{len(files)}  ({nw}x{nh})")
    return dst_dir, len(files)


def main():
    total_img = 0
    outs = []
    for d in IMAGE_DIRS:
        o, n = downscale_images(d)
        outs.append(o)
        total_img += n

    om, nm = downscale_masks(MASKS_DIR)

    print("\n" + "=" * 60)
    print(f"Εικονες: {total_img}   ->  {outs[0]}")
    print(f"                       {outs[1]}")
    print(f"Μασκες:  {nm}   ->  {om}")
    if total_img != nm:
        print(f"\n!! ΠΡΟΣΟΧΗ: {total_img} εικονες αλλα {nm} μασκες — δεν ταιριαζουν.")
    print("=" * 60)


if __name__ == "__main__":
    main()
