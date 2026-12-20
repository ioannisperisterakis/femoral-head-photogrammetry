"""
Ενιαιο crop σε εικονες ΚΑΙ μασκες + καθαρο EXIF.  ΔΕΙΓΜΑ st3.

Κανει σε ΕΝΑ περασμα ο,τι εκαναν στο st5 τα crop_scale_st5.py + fix_exif_dims.py
+ clean_exif.py, και βγαζει αρχεια ιδιας μορφης με τα τελικα του st5:
  - ΕΝΙΑΙΟ ορθογωνιο crop (ιδιο σε ολες τις εικονες), υπολογισμενο απο τις μασκες
  - EXIF ελαχιστο (χωρις MakerNote / GPS / thumbnail), Orientation = 1
  - PixelXDimension ΚΑΙ PixelYDimension = πραγματικες διαστασεις
  - διορθωμενη εστιακη

ΔΙΑΦΟΡΕΣ ΑΠΟ ΤΟ st5 (και γιατι):
  SCALE  = 1.00 (st5: 0.85). Το st3 πιανει λιγοτερα pixel στο καρε (διαμεσος
           1795 px για 62.05 mm -> GSD 0.0346 mm/px). Το st5 ειχε μετα την
           κλιμακωση 1703 px για 57.1 mm -> 0.0335 mm/px και εβγαλε ακμη 0.195 mm
           (5.8 px/ακμη· το παλιο st3 στο x0.5 εδινε επισης 5.8). Καθε
           υποκλιμακωση του st3 το πηγαινει πανω απο τα 0.20 mm.
  MARGIN = 0.06 (st5: 0.12). Κραταει το μεγεθος στα ~13.1 MP, οσο ετρεξε το st5.
  ΕΣΤΙΑΚΗ με λογο ΔΙΑΓΩΝΙΩΝ, οχι πλατων. Απο το cameraInit.sfm του st5 φαινεται
           οτι το AliceVision αρχικοποιει  focal_px = f35 / 43.27 * διαγωνιος_px
           (χρησιμοποιει το FocalLengthIn35mmFilm). Αρα για να μεινει σωστη η
           focal_px μετα το crop:
               f35_new = f35_old * (SCALE * διαγωνιος_αρχικη) / διαγωνιος_τελικη
           Ο τυπος με τα πλατη ειναι ισοδυναμος ΜΟΝΟ αν το crop εχει αναλογια 3:4.

ΧΡΗΣΗ:
    cd D:\\sam2_work\\sam2
    (venv ενεργο)
    python crop_scale_st3.py            -> crop (συνεχιζει απο οπου σταματησε)
    python crop_scale_st3.py --check    -> μονο ελεγχος των αποτελεσματων

Δημιουργει (τα πρωτοτυπα ΔΕΝ πειραζονται):
    photogrammetry_upper_crop   photogrammetry_lower_crop   masks_crop
"""

import os
import sys
import glob
import math
import time
import collections
import numpy as np
import cv2
from PIL import Image
from PIL.TiffImagePlugin import IFDRational

# ============================== CONFIG ==============================

BASE = os.environ.get("ST3_ROOT", r"D:\photogrammetry st3_iphone")

IMAGE_DIRS = [
    os.path.join(BASE, "photogrammetry_upper"),
    os.path.join(BASE, "photogrammetry_lower"),
]
MASKS_DIR = os.path.join(BASE, "masks")

EXPECTED_IMAGES = 191
ORIG_SIZE = (6048, 8064)          # w, h

SCALE = 1.00
MARGIN = 0.06

JPEG_QUALITY = 95
MAX_SECONDS = float(os.environ.get("ST3_MAX_SECONDS", "0"))   # 0 = χωρις οριο

# EXIF tags
T_EXIF_IFD, T_ORIENT = 0x8769, 274
T_FOCAL, T_F35, T_PXW, T_PXH, T_MAKERNOTE = 37386, 41989, 40962, 40963, 37500
KEEP_0TH = [271, 272, 282, 283, 296, 306]          # Make, Model, X/YResolution, Unit, DateTime
KEEP_EXIF = [33434, 33437, 34855, 36864, 36867, 36868, 40961, 42035, 42036]
# ExposureTime, FNumber, ISO, ExifVersion, DateTimeOriginal, DateTimeDigitized,
# ColorSpace, LensMake, LensModel    (+ FocalLength, F35, PixelX/YDimension παρακατω)

# ====================================================================


def list_jpgs(folder):
    files = []
    for e in ("*.jpg", "*.jpeg", "*.JPG", "*.JPEG"):
        files += glob.glob(os.path.join(folder, e))
    return sorted(set(files), key=lambda p: os.path.basename(p).lower())


def imread_u(path, flags=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags)


def compute_crop():
    """Ενωση ολων των bbox απο τις μασκες -> ενιαιο ορθογωνιο (x0, y0, x1, y1) inclusive."""
    cache = os.path.join(BASE, "masks_bbox_cache.txt")
    files = sorted(glob.glob(os.path.join(MASKS_DIR, "*.png")))
    if len(files) != EXPECTED_IMAGES:
        raise SystemExit(f"ΣΦΑΛΜΑ: {len(files)} μασκες στο {MASKS_DIR}, αναμενονταν {EXPECTED_IMAGES}.")
    key = ";".join(f"{os.path.basename(f)}:{os.path.getsize(f)}:{int(os.path.getmtime(f))}" for f in files)
    boxes = None
    if os.path.exists(cache):
        lines = open(cache, encoding="utf-8").read().split("\n")
        if lines and lines[0] == key:
            boxes = [tuple(int(v) for v in l.split()) for l in lines[1:] if l.strip()]
    if boxes is None:
        print(f"Υπολογισμος crop απο {len(files)} μασκες...")
        boxes = []
        for f in files:
            m = imread_u(f, cv2.IMREAD_GRAYSCALE)
            if m is None or (m.shape[1], m.shape[0]) != ORIG_SIZE:
                raise SystemExit(f"ΣΦΑΛΜΑ: μασκα με λαθος διασταση ή αδιαβαστη: {f}")
            ys, xs = np.nonzero(m > 127)
            if len(xs) == 0:
                raise SystemExit(f"ΣΦΑΛΜΑ: κενη μασκα: {f}")
            boxes.append((int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())))
        with open(cache, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(key + "\n" + "\n".join(" ".join(map(str, b)) for b in boxes) + "\n")
    b = np.array(boxes)
    W, H = ORIG_SIZE
    ux0, uy0, ux1, uy1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    uw, uh = ux1 - ux0 + 1, uy1 - uy0 + 1
    cx, cy = (ux0 + ux1) / 2, (uy0 + uy1) / 2
    cw, ch = uw * (1 + MARGIN), uh * (1 + MARGIN)
    rect = (max(0, int(round(cx - cw / 2))), max(0, int(round(cy - ch / 2))),
            min(W - 1, int(round(cx + cw / 2))), min(H - 1, int(round(cy + ch / 2))))
    diag = np.maximum(b[:, 2] - b[:, 0] + 1, b[:, 3] - b[:, 1] + 1)
    print(f"  ενωση bbox : x {ux0}..{ux1}  y {uy0}..{uy1}  ({uw} x {uh})")
    return rect, float(np.median(diag))


def final_size(rect):
    x0, y0, x1, y1 = rect
    cw, ch = x1 - x0 + 1, y1 - y0 + 1
    return int(round(cw * SCALE)), int(round(ch * SCALE))


def focal_factor(final_wh):
    return SCALE * math.hypot(*ORIG_SIZE) / math.hypot(*final_wh)


def build_exif(src_exif, final_wh):
    """Καθαρο, ελαχιστο EXIF με διορθωμενη εστιακη και σωστες διαστασεις."""
    src_ifd = src_exif.get_ifd(T_EXIF_IFD)
    if T_FOCAL not in src_ifd or T_F35 not in src_ifd:
        raise SystemExit("ΣΦΑΛΜΑ: λειπει FocalLength / FocalLengthIn35mmFilm απο το EXIF.")
    k = focal_factor(final_wh)
    f_old, f35_old = float(src_ifd[T_FOCAL]), int(src_ifd[T_F35])
    f_new, f35_new = f_old * k, int(round(f35_old * k))

    out = Image.Exif()
    for t in KEEP_0TH:
        if t in src_exif:
            out[t] = src_exif[t]
    out[T_ORIENT] = 1
    ifd = out.get_ifd(T_EXIF_IFD)
    for t in KEEP_EXIF:
        if t in src_ifd:
            ifd[t] = src_ifd[t]
    ifd[T_FOCAL] = IFDRational(int(round(f_new * 1000)), 1000)
    ifd[T_F35] = f35_new
    ifd[T_PXW], ifd[T_PXH] = final_wh
    return out, (f_old, f_new, f35_old, f35_new, k)


def out_ok(path, final_wh):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return False
    try:
        with Image.open(path) as im:
            return im.size == final_wh
    except Exception:
        return False


def process(rect, t0):
    x0, y0, x1, y1 = rect
    fwh = final_size(rect)
    done = skipped = 0
    worst = 0.0
    jobs = []
    for d in IMAGE_DIRS:
        dst_dir = d + "_crop"
        os.makedirs(dst_dir, exist_ok=True)
        for p in list_jpgs(d):
            jobs.append((p, os.path.join(dst_dir, os.path.basename(p))))
    mdst = MASKS_DIR + "_crop"
    os.makedirs(mdst, exist_ok=True)
    if len(jobs) != EXPECTED_IMAGES:
        raise SystemExit(f"ΣΦΑΛΜΑ: {len(jobs)} εικονες, αναμενονταν {EXPECTED_IMAGES}.")

    for i, (src, dst) in enumerate(jobs, 1):
        stem = os.path.splitext(os.path.basename(src))[0]
        msrc = os.path.join(MASKS_DIR, stem + ".png")
        mout = os.path.join(mdst, stem + ".png")
        if not os.path.exists(msrc):
            raise SystemExit(f"ΣΦΑΛΜΑ: λειπει η μασκα για {stem}")
        if out_ok(dst, fwh) and out_ok(mout, fwh):
            skipped += 1
            continue
        if MAX_SECONDS and time.time() - t0 > MAX_SECONDS:
            print(f"  (οριο χρονου) εγιναν {done}, υπηρχαν {skipped}, μενουν {len(jobs) - i + 1}")
            return False, worst

        # --- μασκα πρωτα (αν αποτυχει, δεν μενει εικονα χωρις μασκα) ---
        m = imread_u(msrc, cv2.IMREAD_GRAYSCALE)
        sub = m[y0:y1 + 1, x0:x1 + 1]
        total, kept = int((m > 127).sum()), int((sub > 127).sum())
        lost = (total - kept) / total if total else 1.0
        worst = max(worst, lost)
        if lost > 0:
            raise SystemExit(f"ΣΦΑΛΜΑ: το crop κοβει {lost * 100:.3f}% του αντικειμενου στο {stem}.")
        if SCALE != 1.0:
            sub = cv2.resize(sub, fwh, interpolation=cv2.INTER_NEAREST)
        sub = np.where(sub > 127, 255, 0).astype(np.uint8)
        cv2.imencode(".png", sub)[1].tofile(mout + ".tmp")

        # --- εικονα ---
        with Image.open(src) as im:
            if im.size != ORIG_SIZE:
                raise SystemExit(f"ΣΦΑΛΜΑ: {stem} εχει διασταση {im.size}, οχι {ORIG_SIZE}.")
            src_exif = im.getexif()
            if src_exif.get(T_ORIENT, 1) != 1:
                raise SystemExit(f"ΣΦΑΛΜΑ: {stem} εχει Orientation {src_exif.get(T_ORIENT)} (αναμενεται 1).")
            exif, _ = build_exif(src_exif, fwh)
            out = im.convert("RGB").crop((x0, y0, x1 + 1, y1 + 1))
            if SCALE != 1.0:
                out = out.resize(fwh, Image.LANCZOS)
            out.save(dst + ".tmp", format="JPEG", quality=JPEG_QUALITY, exif=exif.tobytes())
        os.replace(mout + ".tmp", mout)
        os.replace(dst + ".tmp", dst)
        done += 1
        if done % 20 == 0:
            print(f"    {i}/{len(jobs)}")
    print(f"  νεα: {done}   ηδη υπηρχαν: {skipped}")
    return True, worst


def check(rect):
    """Ξαναδιαβαζει ΟΛΑ τα αποτελεσματα και ελεγχει διαστασεις, EXIF, αντιστοιχια μασκων."""
    fwh = final_size(rect)
    k = focal_factor(fwh)
    x0, y0, x1, y1 = rect
    summary = collections.Counter()
    n = bad = 0
    for d in IMAGE_DIRS:
        srcs = list_jpgs(d)
        outs = list_jpgs(d + "_crop")
        if [os.path.basename(p) for p in srcs] != [os.path.basename(p) for p in outs]:
            print(f"!! {d}_crop: {len(outs)} αρχεια, αναμενονταν {len(srcs)} με ιδια ονοματα.")
            bad += 1
        for p in outs:
            n += 1
            stem = os.path.splitext(os.path.basename(p))[0]
            with Image.open(p) as im:
                ex = im.getexif()
                ifd = ex.get_ifd(T_EXIF_IFD)
                summary[(im.size, round(float(ifd.get(T_FOCAL, 0)), 3), ifd.get(T_F35),
                         ifd.get(T_PXW), ifd.get(T_PXH), ex.get(T_ORIENT),
                         T_MAKERNOTE in ifd, len(ifd))] += 1
            mp = os.path.join(MASKS_DIR + "_crop", stem + ".png")
            m = imread_u(mp, cv2.IMREAD_GRAYSCALE) if os.path.exists(mp) else None
            if m is None or (m.shape[1], m.shape[0]) != fwh:
                print(f"!! μασκα λειπει ή εχει λαθος διασταση: {stem}")
                bad += 1
                continue
            vals = np.unique(m)
            if not set(vals.tolist()) <= {0, 255} or 255 not in vals:
                print(f"!! μασκα οχι δυαδικη ή κενη: {stem}")
                bad += 1
            if m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any():
                print(f"!! το αντικειμενο ακουμπα στην ακρη του crop: {stem}")
                bad += 1
    nm = len(glob.glob(os.path.join(MASKS_DIR + "_crop", "*.png")))
    print("\n" + "=" * 70)
    print(f"Εικονες crop : {n} / {EXPECTED_IMAGES}      Μασκες crop : {nm} / {EXPECTED_IMAGES}")
    print("(διασταση, FocalLength, F35, PixelX, PixelY, Orientation, MakerNote, πληθος πεδιων) x αρχεια")
    for key, v in summary.items():
        print(f"   {key}  x{v}")
    ok = (bad == 0 and n == EXPECTED_IMAGES and nm == EXPECTED_IMAGES and len(summary) == 1)
    if ok:
        (size, fl, f35, pw, ph, orient, mk, _), = summary.keys()
        ok = (size == fwh and (pw, ph) == fwh and orient == 1 and not mk)
    print("ΕΛΕΓΧΟΣ: " + ("ΟΚ" if ok else "!! ΑΠΟΤΥΧΙΑ -- δες τα μηνυματα παραπανω"))
    print("=" * 70)
    return ok


def main():
    t0 = time.time()
    rect, med = compute_crop()
    x0, y0, x1, y1 = rect
    fwh = final_size(rect)
    k = focal_factor(fwh)
    print(f"CROP   : x {x0}..{x1}  y {y0}..{y1}   ({x1 - x0 + 1} x {y1 - y0 + 1})")
    print(f"SCALE  : {SCALE}  ->  {fwh[0]} x {fwh[1]}  ({fwh[0] * fwh[1] / 1e6:.2f} MP)")
    print(f"ΟΣΤΟ   : διαμεσος {med * SCALE:.0f} px στο τελικο καρε")
    print(f"ΕΣΤΙΑΚΗ: συντελεστης {k:.4f}  (λογος διαγωνιων)   "
          f"[με πλατη θα ηταν {SCALE * ORIG_SIZE[0] / fwh[0]:.4f}]")
    print(f"         μετατοπιση κεντρου crop απο κεντρο καρε: "
          f"dx {((x0 + x1) / 2 - (ORIG_SIZE[0] - 1) / 2) * SCALE:+.0f} px, "
          f"dy {((y0 + y1) / 2 - (ORIG_SIZE[1] - 1) / 2) * SCALE:+.0f} px")

    if "--check" not in sys.argv:
        finished, _ = process(rect, t0)
        if not finished:
            print("ΔΕΝ ολοκληρωθηκε -- ξανατρεξε το ιδιο script, συνεχιζει απο εκει που εμεινε.")
            return
    check(rect)


if __name__ == "__main__":
    main()
