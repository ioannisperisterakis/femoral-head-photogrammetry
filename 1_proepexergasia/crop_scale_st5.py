"""
Ενιαιο crop + scale σε εικονες ΚΑΙ μασκες.  ΔΕΙΓΜΑ st5.

ΓΙΑΤΙ CROP:
  Το οστο πιανει μολις ~25% της μεγαλης πλευρας του καρε. Το 75% των pixel ειναι
  δισκος και φοντο: δεν φερουν πληροφορια για το αντικειμενο αλλα κοστιζουν
  πληρως σε μνημη. Το crop τα πεταει και κραταει τα χρησιμα σε εγγενη αναλυση.

ΓΙΑΤΙ ΕΝΙΑΙΟ (ιδιο ορθογωνιο για ΟΛΕΣ τις εικονες):
  Crop ανα εικονα θα μεταβαλλε το principal point ανα εικονα και θα επανεφερε
  το προβλημα που λυσαμε με την ενιαια ανακατασκευη. Ομοιομορφο crop μετατοπιζει
  το principal point κατα σταθερα, που το AliceVision εκτιμα στο bundle adjustment.

ΔΙΟΡΘΩΣΗ ΕΣΤΙΑΚΗΣ (κρισιμο):
  Το AliceVision υπολογιζει focal_px = f_mm / sensor_mm * image_width_px.
  Το crop αφαιρει pixel αλλα ΔΕΝ αλλαζει την πραγματικη focal_px.
  Χωρις διορθωση, η αρχικοποιηση βγαινει λαθος κατα ~34%.
  Το script γραφει στο EXIF διορθωμενη εστιακη:
      f_new = f_old * (SCALE * orig_width) / final_width

ΧΡΗΣΗ:
    cd D:\\sam2_work\\sam2
    (venv ενεργο)
    pip install piexif
    python crop_scale_st5.py

Δημιουργει (τα πρωτοτυπα ΔΕΝ πειραζονται):
    Photogrammetry_upper_crop
    Photogrammetry_lower_crop
    masks_crop
"""

import os
import glob
import numpy as np
import cv2
from PIL import Image

try:
    import piexif
    HAVE_PIEXIF = True
except ImportError:
    HAVE_PIEXIF = False

# ============================== CONFIG ==============================

BASE = r"D:\photogrammetry_st5_iphone"

IMAGE_DIRS = [
    os.path.join(BASE, "Photogrammetry_upper"),
    os.path.join(BASE, "Photogrammetry_lower"),
]
MASKS_DIR = os.path.join(BASE, "masks")

SCALE = 0.85        # μετα το crop
MARGIN = 0.12       # περιθωριο γυρω απο την ενωση των bbox

AUTO_CROP = True    # True: υπολογισε το crop απο τις μασκες (ασφαλες)
                    # False: χρησιμοποιησε το CROP_RECT παρακατω
CROP_RECT = (1115, 2537, 5121, 7061)   # x0, y0, x1, y1  (inclusive)

JPEG_QUALITY = 95

# ====================================================================


def list_jpgs(folder):
    files = []
    for e in ("*.jpg", "*.jpeg", "*.JPG", "*.JPEG"):
        files += glob.glob(os.path.join(folder, e))
    return sorted(set(files), key=lambda p: os.path.basename(p).lower())


def imread_u(path, flags=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags)


def compute_crop():
    """Πασο 1: ενωση ολων των bbox απο τις μασκες."""
    files = sorted(glob.glob(os.path.join(MASKS_DIR, "*.png")))
    if not files:
        raise SystemExit(f"Καμια μασκα στο {MASKS_DIR}")
    print(f"Πασο 1/2 — υπολογισμος crop απο {len(files)} μασκες...")

    W = H = None
    x0s, y0s, x1s, y1s = [], [], [], []
    for i, f in enumerate(files, 1):
        m = imread_u(f, cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise SystemExit(f"Δεν διαβαζεται: {f}")
        if W is None:
            H, W = m.shape[:2]
        ys, xs = np.nonzero(m > 127)
        if len(xs) == 0:
            print(f"  ! κενη μασκα: {os.path.basename(f)}")
            continue
        x0s.append(xs.min()); x1s.append(xs.max())
        y0s.append(ys.min()); y1s.append(ys.max())
        if i % 50 == 0:
            print(f"    {i}/{len(files)}")

    ux0, uy0, ux1, uy1 = min(x0s), min(y0s), max(x1s), max(y1s)
    uw, uh = ux1 - ux0 + 1, uy1 - uy0 + 1
    cx, cy = (ux0 + ux1) / 2, (uy0 + uy1) / 2
    cw, ch = uw * (1 + MARGIN), uh * (1 + MARGIN)
    rx0 = max(0, int(round(cx - cw / 2)))
    ry0 = max(0, int(round(cy - ch / 2)))
    rx1 = min(W - 1, int(round(cx + cw / 2)))
    ry1 = min(H - 1, int(round(cy + ch / 2)))
    print(f"  ενωση bbox : x {ux0}..{ux1}  y {uy0}..{uy1}  ({uw} x {uh})")
    return (rx0, ry0, rx1, ry1), (W, H)


def corrected_focal(exif_bytes, orig_w, final_w):
    """
    Επιστρεφει (new_exif_bytes, f_old_mm, f_new_mm, f35_old, f35_new)
    ή None αν δεν γινεται.
    """
    if not (HAVE_PIEXIF and exif_bytes):
        return None
    try:
        ex = piexif.load(exif_bytes)
    except Exception:
        return None

    factor = (SCALE * orig_w) / final_w
    exif_ifd = ex.get("Exif", {})

    f_old = f_new = None
    if piexif.ExifIFD.FocalLength in exif_ifd:
        num, den = exif_ifd[piexif.ExifIFD.FocalLength]
        f_old = num / den
        f_new = f_old * factor
        exif_ifd[piexif.ExifIFD.FocalLength] = (int(round(f_new * 1000)), 1000)

    f35_old = f35_new = None
    if piexif.ExifIFD.FocalLengthIn35mmFilm in exif_ifd:
        f35_old = exif_ifd[piexif.ExifIFD.FocalLengthIn35mmFilm]
        f35_new = int(round(f35_old * factor))
        exif_ifd[piexif.ExifIFD.FocalLengthIn35mmFilm] = f35_new

    # ενημερωση διαστασεων που δηλωνει το EXIF
    if piexif.ExifIFD.PixelXDimension in exif_ifd:
        exif_ifd[piexif.ExifIFD.PixelXDimension] = final_w
    ex["Exif"] = exif_ifd
    # τα thumbnails δεν ισχυουν πλεον
    ex["thumbnail"] = None
    ex["1st"] = {}
    try:
        return piexif.dump(ex), f_old, f_new, f35_old, f35_new
    except Exception:
        return None


def process_images(src_dir, rect, report):
    x0, y0, x1, y1 = rect
    dst_dir = src_dir + "_crop"
    os.makedirs(dst_dir, exist_ok=True)
    files = list_jpgs(src_dir)
    print(f"\n{src_dir}  ->  {len(files)} εικονες")

    for i, path in enumerate(files, 1):
        im = Image.open(path)
        exif_bytes = im.info.get("exif")
        ow = im.size[0]
        im = im.crop((x0, y0, x1 + 1, y1 + 1))
        cw, ch = im.size
        nw, nh = int(round(cw * SCALE)), int(round(ch * SCALE))
        im = im.resize((nw, nh), Image.LANCZOS)

        out_exif = exif_bytes
        res = corrected_focal(exif_bytes, ow, nw)
        if res:
            out_exif = res[0]
            if not report["done"]:
                report.update(done=True, f_old=res[1], f_new=res[2],
                              f35_old=res[3], f35_new=res[4],
                              factor=(SCALE * ow) / nw, final=(nw, nh))
        elif not report["done"]:
            report.update(done=True, f_old=None, f_new=None,
                          f35_old=None, f35_new=None,
                          factor=(SCALE * ow) / nw, final=(nw, nh))

        dst = os.path.join(dst_dir, os.path.basename(path))
        if out_exif:
            im.save(dst, quality=JPEG_QUALITY, exif=out_exif)
        else:
            im.save(dst, quality=JPEG_QUALITY)

        if i % 25 == 0 or i == len(files):
            print(f"    {i}/{len(files)}  ({nw}x{nh})")
    return dst_dir, len(files)


def process_masks(rect):
    x0, y0, x1, y1 = rect
    dst_dir = MASKS_DIR + "_crop"
    os.makedirs(dst_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(MASKS_DIR, "*.png")))
    print(f"\n{MASKS_DIR}  ->  {len(files)} μασκες")

    worst = 0.0
    for i, path in enumerate(files, 1):
        m = imread_u(path, cv2.IMREAD_GRAYSCALE)
        sub = m[y0:y1 + 1, x0:x1 + 1]

        # ελεγχος: μηπως κοπηκε αντικειμενο;
        total = int((m > 127).sum())
        kept = int((sub > 127).sum())
        if total:
            lost = (total - kept) / total
            worst = max(worst, lost)
            if lost > 0.001:
                print(f"  ! {os.path.basename(path)}: χαθηκε {lost*100:.2f}% του αντικειμενου")

        ch, cw = sub.shape[:2]
        nw, nh = int(round(cw * SCALE)), int(round(ch * SCALE))
        sub = cv2.resize(sub, (nw, nh), interpolation=cv2.INTER_NEAREST)
        sub = np.where(sub > 127, 255, 0).astype(np.uint8)

        cv2.imencode(".png", sub)[1].tofile(
            os.path.join(dst_dir, os.path.basename(path)))
        if i % 50 == 0 or i == len(files):
            print(f"    {i}/{len(files)}  ({nw}x{nh})")
    return dst_dir, len(files), worst


def main():
    if not HAVE_PIEXIF:
        print("!! Το piexif δεν ειναι εγκατεστημενο -> ΔΕΝ θα διορθωθει η εστιακη.")
        print("   Τρεξε:  pip install piexif   και ξανατρεξε.\n")

    if AUTO_CROP:
        rect, (W, H) = compute_crop()
    else:
        rect = CROP_RECT
        W = H = None

    x0, y0, x1, y1 = rect
    cw, ch = x1 - x0 + 1, y1 - y0 + 1
    fw, fh = int(round(cw * SCALE)), int(round(ch * SCALE))
    print(f"\nCROP  : x {x0}..{x1}  y {y0}..{y1}   ({cw} x {ch})")
    print(f"SCALE : {SCALE}  ->  {fw} x {fh}  ({fw*fh/1e6:.1f} MP)")

    print("\nΠασο 2/2 — crop + scale")
    report = {"done": False}
    outs = []
    total_img = 0
    for d in IMAGE_DIRS:
        o, n = process_images(d, rect, report)
        outs.append(o); total_img += n

    om, nm, worst = process_masks(rect)

    print("\n" + "=" * 68)
    print(f"Εικονες : {total_img}")
    for o in outs:
        print(f"          {o}")
    print(f"Μασκες  : {nm}   ->  {om}")
    if total_img != nm:
        print(f"!! ΑΣΥΜΦΩΝΙΑ: {total_img} εικονες vs {nm} μασκες.")
    print(f"Μεγιστη απωλεια αντικειμενου απο το crop: {worst*100:.3f}%")
    if worst > 0.001:
        print("!! Το crop κοβει αντικειμενο. Αυξησε το MARGIN και ξανατρεξε.")

    print("\n--- ΕΣΤΙΑΚΗ ---")
    if report.get("f_old"):
        print(f"Συντελεστης διορθωσης : {report['factor']:.4f}")
        print(f"FocalLength            : {report['f_old']:.3f} mm  ->  {report['f_new']:.3f} mm")
        if report.get("f35_old"):
            print(f"FocalLengthIn35mmFilm  : {report['f35_old']} mm  ->  {report['f35_new']} mm")
        print("Γραφτηκαν στο EXIF των cropped εικονων.")
    else:
        print("ΔΕΝ διορθωθηκε (λειπει piexif ή EXIF).")
        print(f"Συντελεστης που ΠΡΕΠΕΙ να εφαρμοστει: {report.get('factor', 0):.4f}")
        print("Βαλε χειροκινητα τη διορθωμενη εστιακη στο CameraInit του Meshroom.")
    print("=" * 68)


if __name__ == "__main__":
    main()
