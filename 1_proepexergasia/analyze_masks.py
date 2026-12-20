"""
Αναλυση καλυψης αντικειμενου απο τις μασκες -> αποφαση crop vs downscale.

Υπολογιζει:
  - διασταση καρε
  - bounding box του αντικειμενου ανα μασκα (min / median / max)
  - ΕΝΩΣΗ ολων των bbox  -> το ελαχιστο ΕΝΙΑΙΟ crop που χωραει το αντικειμενο
    σε ΚΑΘΕ καρε (κρισιμο: το crop πρεπει να ειναι ιδιο για ολες τις εικονες,
    αλλιως μεταβαλλεται το principal point ανα εικονα και σπαει το μοντελο καμερας)
  - GSD (mm/pixel) για καθε σεναριο

ΧΡΗΣΗ:
    cd D:\\sam2_work\\sam2
    (venv ενεργο)
    python analyze_masks.py

Αν ξερεις τη μεγιστη διασταση του οστου σε mm, βαλ' την στο BONE_MM
για να τυπωθει απευθειας το GSD. Αλλιως αφησε None.
"""

import os
import glob
import numpy as np
import cv2

# ============================== CONFIG ==============================

MASKS_DIR = r"D:\photogrammetry_st5_iphone\masks"

BONE_MM = 57,1      # π.χ. 45.0  (μεγιστη διασταση οστου σε mm, με παχυμετρο)

MARGIN = 0.12       # περιθωριο γυρω απο την ενωση των bbox (12%)

RAPTOR_MM = 0.05    # ονομαστικη αβεβαιοτητα του σαρωτη αναφορας

# ====================================================================


def main():
    files = sorted(glob.glob(os.path.join(MASKS_DIR, "*.png")))
    if not files:
        raise SystemExit(f"Καμια μασκα στο {MASKS_DIR}")
    print(f"Μασκες: {len(files)}\n")

    W = H = None
    ws, hs = [], []
    x0s, y0s, x1s, y1s = [], [], [], []
    empty = []

    for f in files:
        m = cv2.imdecode(np.fromfile(f, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if m is None:
            print(f"  ! δεν διαβαζεται: {os.path.basename(f)}")
            continue
        if W is None:
            H, W = m.shape[:2]
        elif (H, W) != m.shape[:2]:
            print(f"  ! διαφορετικη διασταση: {os.path.basename(f)} {m.shape[:2]}")

        ys, xs = np.nonzero(m > 127)
        if len(xs) == 0:
            empty.append(os.path.basename(f))
            continue
        x0, x1 = xs.min(), xs.max()
        y0, y1 = ys.min(), ys.max()
        x0s.append(x0); x1s.append(x1); y0s.append(y0); y1s.append(y1)
        ws.append(x1 - x0 + 1); hs.append(y1 - y0 + 1)

    ws = np.array(ws); hs = np.array(hs)
    diag = np.maximum(ws, hs)

    print(f"Διασταση καρε: {W} x {H} px  ({W*H/1e6:.1f} MP)")
    if empty:
        print(f"!! ΚΕΝΕΣ ΜΑΣΚΕΣ ({len(empty)}): {empty[:5]}")
    print()

    print("Bounding box αντικειμενου:")
    print(f"  πλατος   min/median/max : {ws.min():5d} / {int(np.median(ws)):5d} / {ws.max():5d} px")
    print(f"  υψος     min/median/max : {hs.min():5d} / {int(np.median(hs)):5d} / {hs.max():5d} px")
    print(f"  μεγιστη διασταση median : {int(np.median(diag)):5d} px "
          f"({np.median(diag)/max(W,H)*100:.1f}% της μεγαλης πλευρας του καρε)")
    print()

    # --- ενιαιο crop που χωραει το αντικειμενο σε ΚΑΘΕ καρε ---
    ux0, uy0 = min(x0s), min(y0s)
    ux1, uy1 = max(x1s), max(y1s)
    uw, uh = ux1 - ux0 + 1, uy1 - uy0 + 1
    cx, cy = (ux0 + ux1) / 2, (uy0 + uy1) / 2
    cw, ch = uw * (1 + MARGIN), uh * (1 + MARGIN)
    cx0 = max(0, int(cx - cw / 2)); cy0 = max(0, int(cy - ch / 2))
    cx1 = min(W - 1, int(cx + cw / 2)); cy1 = min(H - 1, int(cy + ch / 2))
    crop_w, crop_h = cx1 - cx0 + 1, cy1 - cy0 + 1

    print(f"Ενωση ολων των bbox : x {ux0}..{ux1}  y {uy0}..{uy1}   ({uw} x {uh} px)")
    print(f"Ενιαιο crop (+{int(MARGIN*100)}%) : x {cx0}..{cx1}  y {cy0}..{cy1}")
    print(f"  -> {crop_w} x {crop_h} px  ({crop_w*crop_h/1e6:.1f} MP)")
    print(f"  -> το αντικειμενο καλυπτει {np.median(diag)/max(crop_w,crop_h)*100:.1f}% "
          f"της μεγαλης πλευρας (απο {np.median(diag)/max(W,H)*100:.1f}%)")
    print()

    # --- σεναρια ---
    print("=" * 66)
    print("ΣΕΝΑΡΙΑ")
    print("=" * 66)
    med = np.median(diag)
    scen = [
        ("A. Πληρες καρε, εγγενης αναλυση", W, H, med),
        ("B. Πληρες καρε, downscale x0.5",  W // 2, H // 2, med / 2),
        ("C. Ενιαιο crop, εγγενης αναλυση", crop_w, crop_h, med),
        ("D. Ενιαιο crop, downscale x0.5",  crop_w // 2, crop_h // 2, med / 2),
    ]
    for name, sw, sh, obj_px in scen:
        mp = sw * sh / 1e6
        line = f"{name:36s} {sw:5d}x{sh:5d}  {mp:5.1f} MP   οστο {int(obj_px):5d} px"
        if BONE_MM:
            gsd = BONE_MM / obj_px
            ratio = RAPTOR_MM / gsd
            line += f"   GSD {gsd:.4f} mm/px  ({ratio:.1f}x του Raptor)"
        print(line)
    print()

    if not BONE_MM:
        print("Βαλε το BONE_MM (μεγιστη διασταση οστου σε mm) για GSD.")
    else:
        print(f"(Αβεβαιοτητα Raptor: {RAPTOR_MM} mm. Θελουμε GSD αρκετα μικροτερο.)")


if __name__ == "__main__":
    main()
