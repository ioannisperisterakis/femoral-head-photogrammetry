"""
SAM 2 -> Masks για Meshroom.  ΔΕΙΓΜΑ st3 (ανακατασκευη με τη μεθοδο του st5).

Ενα περασμα ανα δαχτυλιδι, υποδειξεις ΜΟΝΟ στο 1ο καρε -> propagation.
7 δαχτυλιδια / 191 εικονες .jpg  (86 upper + 105 lower).

Τα 7 .dng εχουν μετακινηθει στο _archive\\dng, αρα οι φακελοι περιεχουν
ΜΟΝΟ .jpg και τα ορια ειναι πανω στη λιστα των .jpg (ελεγμενα 11/10/2026).

ΔΙΑΦΟΡΕΣ ΑΠΟ ΤΟ sam2_masks_st5.py:
  1. Τρεχει ΕΝΑ δαχτυλιδι τη φορα (ελεγχος μετα το 1ο, οχι μετα τα 7).
  2. Γραφει φυλλο ελεγχου  masks_qa\\<δαχτυλιδι>.jpg  με το περιγραμμα της
     μασκας πανω σε καθε καρε, και προειδοποιει για αποτομες αλλαγες εμβαδου.
  3. Ελεγχει οτι το 1ο/τελευταιο αρχειο καθε δαχτυλιδιου ειναι το αναμενομενο.

ΧΡΗΣΗ:
    cd D:\\sam2_work\\sam2
    (venv ενεργο)
    python sam2_masks_st3.py              -> δειχνει τα δαχτυλιδια και τι εχει γινει
    python sam2_masks_st3.py U_low        -> ΜΟΝΟ το 1ο δαχτυλιδι (ξεκινα απο εδω)
    python sam2_masks_st3.py U_eq U_high  -> συγκεκριμενα δαχτυλιδια
    python sam2_masks_st3.py all          -> ολα οσα ΔΕΝ εχουν γινει ακομα
    python sam2_masks_st3.py L_higher@12  -> τα clicks μπαινουν στο καρε 12 του
                                             δαχτυλιδιου αντι για το 1ο (οταν π.χ.
                                             η putty δεν φαινεται στο 1ο καρε).
                                             Το δαχτυλιδι ειναι κλειστος κυκλος, αρα
                                             απλως ξεκιναει απο αλλο σημειο του.

Στο 1ο καρε καθε δαχτυλιδιου:
    ΑΡΙΣΤΕΡΟ click = "αυτο ΕΙΝΑΙ το οστο"  (βαθια στο εσωτερικο, ενα ανα
                     οπτικα διακριτη ζωνη: λευκη / καφε / κοκκινη / τομη)
    ΔΕΞΙ click     = "αυτο ΔΕΝ ειναι"      (30-80 px εξω απο την ακμη, κοντα
                     στο αμφισβητουμενο οριο -- ΟΧΙ στις γωνιες του καδρου)
    PUTTY: οταν φαινεται, ΕΝΑ ΔΕΞΙ click στο κεντρο της. Ποτε ΑΡΙΣΤΕΡΟ πανω της.
                     (Ελεγμενο 11/10: το L_high με δεξι click στην putty βγηκε
                     καθαρο, τα L_higher/L_eq/L_low χωρις αυτο την πηραν μαζι.)
    ENTER          = ξεκινα το propagation
"""

import os
import sys
import glob
import numpy as np
import torch
import cv2
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from sam2.build_sam import build_sam2_video_predictor

# ============================== CONFIG ==============================

ROOT      = r"D:\photogrammetry st3_iphone"
UPPER_DIR = os.path.join(ROOT, "photogrammetry_upper")
LOWER_DIR = os.path.join(ROOT, "photogrammetry_lower")

MASKS_DIR = os.path.join(ROOT, "masks")       # πληρης αναλυση, για Meshroom
QA_DIR    = os.path.join(ROOT, "masks_qa")    # φυλλα ελεγχου

# (ονομα, φακελος, πρωτη, τελευταια, 1ο αρχειο, τελευταιο αρχειο)
# 1-based δεικτες ΜΕΣΑ στον φακελο, πανω στη λιστα των .jpg.
RINGS = [
    ("U_low",    UPPER_DIR,   1,  32, "20260714_135953241_iOS", "20260714_140141480_iOS"),  # 32
    ("U_eq",     UPPER_DIR,  33,  56, "20260714_140237646_iOS", "20260714_140407682_iOS"),  # 24
    ("U_high",   UPPER_DIR,  57,  86, "20260714_140505673_iOS", "20260714_140646067_iOS"),  # 30 (ηταν 37 με τα .dng)

    ("L_high",   LOWER_DIR,   1,  32, "20260714_141141868_iOS", "20260714_141403104_iOS"),  # 32
    ("L_higher", LOWER_DIR,  33,  54, "20260714_141520078_iOS", "20260714_141635647_iOS"),  # 22
    ("L_eq",     LOWER_DIR,  55,  77, "20260714_141711846_iOS", "20260714_141848325_iOS"),  # 23
    ("L_low",    LOWER_DIR,  78, 105, "20260714_142019510_iOS", "20260714_142230448_iOS"),  # 28
]
EXPECTED = {UPPER_DIR: 86, LOWER_DIR: 105}
EXPECTED_TOTAL = 191

WORK_SIZE = 1024          # αναλυση propagation (ασφαλες για 6GB VRAM)

CHECKPOINT = r"./checkpoints/sam2.1_hiera_small.pt"
MODEL_CFG  = "configs/sam2.1/sam2.1_hiera_s.yaml"

WHITE_IS_KEEP = True      # Meshroom: λευκο = κρατα

AREA_JUMP = 0.20          # προειδοποιηση αν το εμβαδο αλλαξει >20% απο καρε σε καρε

# ====================================================================


def stem_of(path):
    return os.path.splitext(os.path.basename(path))[0]


def list_images(folder):
    """ΜΟΝΟ .jpg. Αν βρεθει .dng στον φακελο σταματαει (δεν πρεπει να υπαρχει)."""
    if glob.glob(os.path.join(folder, "*.dng")):
        raise SystemExit(f"ΣΦΑΛΜΑ: υπαρχουν .dng στο {folder} -- "
                         f"μετακινησε τα στο _archive πριν συνεχισεις.")
    files = []
    for e in ("*.jpg", "*.jpeg", "*.JPG", "*.JPEG"):
        files += glob.glob(os.path.join(folder, e))
    files = sorted(set(files), key=lambda p: os.path.basename(p).lower())
    if not files:
        raise SystemExit(f"Καμια εικονα .jpg στο: {folder}")
    return files


def check_rings(cache):
    """Ελεγχος συνεπειας οριων ΠΡΙΝ φορτωθει το μοντελο."""
    for folder, exp in EXPECTED.items():
        n = len(cache[folder])
        if n != exp:
            raise SystemExit(f"ΣΦΑΛΜΑ: {folder} εχει {n} .jpg, αναμενονταν {exp}.")
    for folder in EXPECTED:
        spans = sorted((f, l) for _, d, f, l, _, _ in RINGS if d == folder)
        pos = 1
        for f, l in spans:
            if f != pos:
                raise SystemExit(f"ΣΦΑΛΜΑ ΟΡΙΩΝ: κενο/επικαλυψη στη θεση {pos} ({folder}).")
            pos = l + 1
        if pos - 1 != EXPECTED[folder]:
            raise SystemExit(f"ΣΦΑΛΜΑ ΟΡΙΩΝ: τα δαχτυλιδια δεν καλυπτουν ολο τον {folder}.")
    for name, folder, first, last, s0, s1 in RINGS:
        files = cache[folder][first - 1:last]
        if stem_of(files[0]) != s0 or stem_of(files[-1]) != s1:
            raise SystemExit(
                f"ΣΦΑΛΜΑ ΟΡΙΩΝ στο {name}: βρεθηκαν {stem_of(files[0])} .. "
                f"{stem_of(files[-1])}, αναμενονταν {s0} .. {s1}.")


def ring_done(cache, ring):
    name, folder, first, last, _, _ = ring
    files = cache[folder][first - 1:last]
    have = sum(os.path.exists(os.path.join(MASKS_DIR, stem_of(f) + ".png")) for f in files)
    return have, len(files)


def prep_frames(files, tmp_dir):
    """Γραφει resized JPEG με αριθμητικα ονοματα (το SAM2 video τα θελει ετσι)."""
    os.makedirs(tmp_dir, exist_ok=True)
    for f in glob.glob(os.path.join(tmp_dir, "*.jpg")):
        os.remove(f)

    sizes = []
    for i, path in enumerate(files):
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise SystemExit(f"Δεν διαβαζεται: {path}")
        h, w = img.shape[:2]
        sizes.append((w, h))
        s = WORK_SIZE / max(w, h)
        if s < 1.0:
            img = cv2.resize(img, (int(round(w * s)), int(round(h * s))),
                             interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(tmp_dir, f"{i:05d}.jpg"), img,
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
    return sizes


def get_clicks(frame_path, ring_name, n_frames):
    img = cv2.cvtColor(cv2.imread(frame_path), cv2.COLOR_BGR2RGB)
    pts, lbls, marks = [], [], []

    fig, ax = plt.subplots(figsize=(9, 11))
    ax.imshow(img)
    ax.set_title(f"[{ring_name}]  {n_frames} καρε\n"
                 f"ΑΡΙΣΤΕΡΟ = οστο   |   ΔΕΞΙ = οχι-οστο   |   "
                 f"BACKSPACE = αναιρεση   |   ENTER = τελος",
                 fontsize=10)
    ax.axis("off")

    def on_click(ev):
        if ev.inaxes != ax or ev.xdata is None:
            return
        if ev.button == 1:
            pts.append([ev.xdata, ev.ydata]); lbls.append(1)
            marks.append(ax.plot(ev.xdata, ev.ydata, "o", c="lime", ms=11, mec="k", mew=1.5)[0])
        elif ev.button == 3:
            pts.append([ev.xdata, ev.ydata]); lbls.append(0)
            marks.append(ax.plot(ev.xdata, ev.ydata, "x", c="red", ms=13, mew=3)[0])
        fig.canvas.draw_idle()

    def on_key(ev):
        if ev.key == "enter":
            plt.close(fig)
        elif ev.key == "backspace" and pts:      # αναιρεση τελευταιου click
            pts.pop(); lbls.pop(); marks.pop().remove()
            fig.canvas.draw_idle()

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.show()

    if not pts:
        raise SystemExit(f"Κανενα click στο {ring_name}. Ακυρο.")
    return np.array(pts, dtype=np.float32), np.array(lbls, dtype=np.int32)


def write_qa(ring_name, files, tmp_dir, small_masks, pts, lbls, numbers=None,
             cols=8, tile_w=360):
    """Φυλλο ελεγχου: καθε καρε με το περιγραμμα της μασκας (κιτρινο).
    Στο 1ο καρε σημειωνονται και τα clicks (πρασινο = οστο, κοκκινο = οχι)."""
    os.makedirs(QA_DIR, exist_ok=True)
    tiles = []
    for i, path in enumerate(files):
        img = cv2.imread(os.path.join(tmp_dir, f"{i:05d}.jpg"))
        m = small_masks[i]
        if m.shape[:2] != img.shape[:2]:
            m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cnts, -1, (0, 255, 255), 2)
        if i == 0:
            for (x, y), l in zip(pts, lbls):
                cv2.circle(img, (int(x), int(y)), 9,
                           (0, 255, 0) if l == 1 else (0, 0, 255), -1)
        # crop γυρω απο τη μασκα ωστε να φαινεται η ακμη
        ys, xs = np.nonzero(m)
        if len(xs):
            cx, cy = int(xs.mean()), int(ys.mean())
            half = int(max(xs.max() - xs.min(), ys.max() - ys.min()) * 0.75) + 20
            x0, y0 = max(cx - half, 0), max(cy - half, 0)
            x1, y1 = min(cx + half, img.shape[1]), min(cy + half, img.shape[0])
            img = img[y0:y1, x0:x1]
        img = cv2.resize(img, (tile_w, tile_w), interpolation=cv2.INTER_AREA)
        num = numbers[i] if numbers else i + 1
        cv2.putText(img, f"{num}  {stem_of(path)[9:15]}", (6, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(img)
    rows = (len(tiles) + cols - 1) // cols
    sheet = np.zeros((rows * tile_w, cols * tile_w, 3), np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet[r * tile_w:(r + 1) * tile_w, c * tile_w:(c + 1) * tile_w] = t
    out = os.path.join(QA_DIR, ring_name + ".jpg")
    cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(out)
    return out


def report_areas(ring_name, files, small_masks):
    areas = np.array([int(m.sum()) for m in small_masks], dtype=float)
    med = np.median(areas)
    print(f"    εμβαδο μασκας (px στα {WORK_SIZE}): "
          f"min {areas.min():.0f} | διαμεσος {med:.0f} | max {areas.max():.0f}")
    bad = []
    for i in range(len(areas)):
        if areas[i] == 0:
            bad.append((i, "ΑΔΕΙΑ μασκα"))
        elif i > 0 and areas[i - 1] > 0 and \
                abs(areas[i] - areas[i - 1]) / areas[i - 1] > AREA_JUMP:
            bad.append((i, f"αλμα {100 * (areas[i] - areas[i - 1]) / areas[i - 1]:+.0f}% "
                           f"απο το προηγουμενο"))
    for i, why in bad:
        print(f"    !! {i + 1}o στη σειρα ({stem_of(files[i])}): {why}")
    if not bad:
        print("    κανενα αποτομο αλμα εμβαδου.")
    return len(bad)


def main():
    cache = {UPPER_DIR: list_images(UPPER_DIR), LOWER_DIR: list_images(LOWER_DIR)}
    for folder, files in cache.items():
        print(f"{folder}  ->  {len(files)} εικονες .jpg")
    check_rings(cache)
    print("Ορια δαχτυλιδιων: ΟΚ (πληθος, καλυψη, 1ο/τελευταιο αρχειο).\n")

    names = [r[0] for r in RINGS]
    args = sys.argv[1:]
    start = {}                              # δαχτυλιδι -> καρε με τα clicks (1-based)
    if not args:
        print("Δαχτυλιδια:")
        for r in RINGS:
            have, n = ring_done(cache, r)
            print(f"  {r[0]:9s} {os.path.basename(r[1]):22s} {r[2]:3d}..{r[3]:3d}  "
                  f"({n} καρε)   μασκες: {have}/{n}")
        print("\nΞεκινα με:   python sam2_masks_st3.py U_low")
        return
    if args == ["all"]:
        todo = [r for r in RINGS if ring_done(cache, r)[0] < ring_done(cache, r)[1]]
    else:
        for a in args:                      # "ονομα" ή "ονομα@καρε"
            nm, _, k = a.partition("@")
            if nm not in names or (k and not k.isdigit()):
                raise SystemExit(f"Αγνωστο δαχτυλιδι: {a}. Διαθεσιμα: {names}")
            ring = RINGS[names.index(nm)]
            k = int(k) if k else 1
            if not 1 <= k <= ring[3] - ring[2] + 1:
                raise SystemExit(f"Το {nm} εχει {ring[3] - ring[2] + 1} καρε, οχι {k}.")
            start[nm] = k
        todo = [r for r in RINGS if r[0] in start]
    if not todo:
        print("Ολα τα δαχτυλιδια εχουν ηδη μασκες.")
        return

    os.makedirs(MASKS_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    predictor = build_sam2_video_predictor(MODEL_CFG, CHECKPOINT, device=device)

    tmp_dir = os.path.join(MASKS_DIR, "_tmp")

    for ring_name, folder, first, last, _, _ in todo:
        files = cache[folder][first - 1:last]
        k0 = start.get(ring_name, 1) - 1
        numbers = list(range(k0 + 1, len(files) + 1)) + list(range(1, k0 + 1))
        files = files[k0:] + files[:k0]     # κυκλικη μεταθεση: ιδια καρε, αλλη αρχη
        print(f"\n=== {ring_name}: {len(files)} καρε ({first}..{last}) ===")
        print(f"    clicks στο καρε {k0 + 1}: {os.path.basename(files[0])}")

        sizes = prep_frames(files, tmp_dir)
        pts, lbls = get_clicks(os.path.join(tmp_dir, "00000.jpg"),
                               ring_name, len(files))
        print(f"    clicks: {int((lbls == 1).sum())} θετικα, {int((lbls == 0).sum())} αρνητικα")

        small_masks = [None] * len(files)
        with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16):
            state = predictor.init_state(video_path=tmp_dir)
            predictor.reset_state(state)
            predictor.add_new_points_or_box(
                inference_state=state, frame_idx=0, obj_id=1,
                points=pts, labels=lbls,
            )

            done = 0
            for idx, obj_ids, logits in predictor.propagate_in_video(state):
                m = (logits[0] > 0.0).cpu().numpy().squeeze().astype(np.uint8)

                # κρατα μονο τη μεγαλυτερη συνεκτικη περιοχη
                n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
                if n > 1:
                    big = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
                    m = (lab == big).astype(np.uint8)
                small_masks[idx] = m.copy()

                w, h = sizes[idx]
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)

                # κλεισε μικρες τρυπες
                m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

                out = m * 255 if WHITE_IS_KEEP else (1 - m) * 255
                cv2.imencode(".png", out)[1].tofile(
                    os.path.join(MASKS_DIR, stem_of(files[idx]) + ".png"))
                done += 1

        if done != len(files) or any(m is None for m in small_masks):
            raise SystemExit(f"ΣΦΑΛΜΑ: {done} μασκες για {len(files)} καρε στο {ring_name}.")
        print(f"    -> {done} μασκες")
        report_areas(ring_name, files, small_masks)
        qa = write_qa(ring_name, files, tmp_dir, small_masks, pts, lbls, numbers)
        print(f"    φυλλο ελεγχου: {qa}")

    for f in glob.glob(os.path.join(tmp_dir, "*.jpg")):
        os.remove(f)
    try:
        os.rmdir(tmp_dir)
    except OSError:
        pass

    total = len(glob.glob(os.path.join(MASKS_DIR, "*.png")))
    print(f"\nΣυνολο μασκων στο {MASKS_DIR}: {total} / {EXPECTED_TOTAL}")
    if total == EXPECTED_TOTAL:
        print("ΕΤΟΙΜΟ: ολες οι μασκες υπαρχουν.")
    else:
        print("Ανοιξε το φυλλο ελεγχου ΠΡΙΝ τρεξεις το επομενο δαχτυλιδι.")


if __name__ == "__main__":
    main()
