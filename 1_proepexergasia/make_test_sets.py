"""
Φτιαχνει 3 μικρους φακελους δοκιμης (3 εικονες ο καθενας) για να απομονωσουμε
την αιτια της καταρρευσης του CameraInit.

  _test_1_orig   : 3 ΠΡΩΤΟΤΥΠΕΣ εικονες, ανεπαφες
  _test_2_crop   : οι 3 αντιστοιχες cropped, ΟΠΩΣ ΕΙΝΑΙ ΤΩΡΑ
  _test_3_clean  : οι ιδιες cropped, ξαναγραμμενες με OpenCV — ΜΗΔΕΝ μεταδεδομενα

ΧΡΗΣΗ:
    cd D:\\sam2_work\\sam2
    python make_test_sets.py
"""

import os
import glob
import shutil
import numpy as np
import cv2

BASE = r"D:\photogrammetry_st5_iphone"
ORIG = os.path.join(BASE, "Photogrammetry_upper")
CROP = os.path.join(BASE, "Photogrammetry_upper_crop")

N = 3


def list_jpgs(folder):
    fs = []
    for e in ("*.jpg", "*.jpeg", "*.JPG", "*.JPEG"):
        fs += glob.glob(os.path.join(folder, e))
    return sorted(set(fs), key=lambda p: os.path.basename(p).lower())


def fresh(d):
    if os.path.isdir(d):
        shutil.rmtree(d)
    os.makedirs(d)
    return d


def main():
    orig = list_jpgs(ORIG)
    crop = list_jpgs(CROP)
    if not orig or not crop:
        raise SystemExit("Δεν βρεθηκαν εικονες.")

    # διαλεγουμε 3 απλωμενες μεσα στη σειρα
    idx = [0, len(crop) // 2, len(crop) - 1]
    names = [os.path.basename(crop[i]) for i in idx]
    print("Εικονες δοκιμης:")
    for n in names:
        print("   ", n)

    d1 = fresh(os.path.join(BASE, "_test_1_orig"))
    d2 = fresh(os.path.join(BASE, "_test_2_crop"))
    d3 = fresh(os.path.join(BASE, "_test_3_clean"))

    orig_by_name = {os.path.basename(p): p for p in orig}

    for n in names:
        # 1. πρωτοτυπη
        if n in orig_by_name:
            shutil.copy2(orig_by_name[n], os.path.join(d1, n))
        else:
            print(f"   ! δεν βρεθηκε πρωτοτυπη για {n}")

        src = os.path.join(CROP, n)

        # 2. cropped οπως ειναι
        shutil.copy2(src, os.path.join(d2, n))

        # 3. cropped ξαναγραμμενη με OpenCV -> κανενα μεταδεδομενο
        img = cv2.imdecode(np.fromfile(src, dtype=np.uint8), cv2.IMREAD_COLOR)
        cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(
            os.path.join(d3, n))

    print(f"\nΕτοιμα:\n   {d1}\n   {d2}\n   {d3}")
    print("\nΔοκιμασε τους με τη σειρα στο Meshroom (File -> New καθε φορα,")
    print("συρε τον φακελο, δεξι click στο CameraInit -> Compute).")


if __name__ == "__main__":
    main()
