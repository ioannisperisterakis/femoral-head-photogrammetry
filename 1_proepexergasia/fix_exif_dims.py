"""
Διορθωνει τα PixelXDimension / PixelYDimension στο EXIF των cropped εικονων,
ωστε να δηλωνουν τις ΠΡΑΓΜΑΤΙΚΕΣ διαστασεις του αρχειου.

Δεν επανακωδικοποιει pixel — γραφει μονο το EXIF (γρηγορο, χωρις απωλεια).

ΧΡΗΣΗ:
    cd D:\\sam2_work\\sam2
    python fix_exif_dims.py
"""

import os
import glob
import collections
import piexif
from PIL import Image

BASE = r"D:\photogrammetry_st5_iphone"
DIRS = ["Photogrammetry_upper_crop", "Photogrammetry_lower_crop"]


def main():
    files = []
    for d in DIRS:
        files += sorted(glob.glob(os.path.join(BASE, d, "*.jpg")))
    print(f"Αρχεια: {len(files)}\n")

    fixed = 0
    skipped = 0
    before = collections.Counter()
    after = collections.Counter()

    for i, f in enumerate(files, 1):
        with Image.open(f) as im:
            w, h = im.size

        try:
            ex = piexif.load(f)
        except Exception as e:
            print(f"  ! {os.path.basename(f)}: {e}")
            skipped += 1
            continue

        exif_ifd = ex.get("Exif", {})
        ox = exif_ifd.get(piexif.ExifIFD.PixelXDimension)
        oy = exif_ifd.get(piexif.ExifIFD.PixelYDimension)
        before[f"{ox}x{oy}"] += 1

        exif_ifd[piexif.ExifIFD.PixelXDimension] = w
        exif_ifd[piexif.ExifIFD.PixelYDimension] = h
        ex["Exif"] = exif_ifd
        ex["thumbnail"] = None
        ex["1st"] = {}

        try:
            piexif.insert(piexif.dump(ex), f)
            after[f"{w}x{h}"] += 1
            fixed += 1
        except Exception as e:
            print(f"  ! {os.path.basename(f)}: insert απετυχε: {e}")
            skipped += 1

        if i % 50 == 0 or i == len(files):
            print(f"  {i}/{len(files)}")

    print("\n" + "=" * 60)
    print(f"Διορθωθηκαν : {fixed}")
    if skipped:
        print(f"Παραλειφθηκαν: {skipped}")
    print(f"ΠΡΙΝ  : {dict(before)}")
    print(f"ΜΕΤΑ  : {dict(after)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
