"""
SAM 2 -> Masks για Meshroom.  ΔΕΙΓΜΑ st5 (2η μηριαια κεφαλη).

Ενα click ανα δαχτυλιδι -> propagation σε ολο το δαχτυλιδι.
7 δαχτυλιδια / 202 εικονες.

ΔΙΑΦΟΡΑ ΑΠΟ ΤΟ ΠΡΟΗΓΟΥΜΕΝΟ SCRIPT:
  Διαβαζονται ΜΟΝΟ αρχεια .jpg -- τα 4 .dng αγνοουνται εξ αρχης
  (upper: θεσεις 38, 58 | lower: θεσεις 15, 43 στην πληρη λιστα).
  Ετσι το συνολο ειναι εξ αρχης συνεπες: 202 εικονες / 202 μασκες.

ΧΡΗΣΗ:
    cd D:\\sam2_work\\sam2
    (venv ενεργο)
    python sam2_masks_st5.py

Για καθε δαχτυλιδι ανοιγει το 1ο καρε:
    ΑΡΙΣΤΕΡΟ click = "αυτο ΕΙΝΑΙ το οστο"
    ΔΕΞΙ click     = "αυτο ΔΕΝ ειναι" (δισκος, putty)
    ENTER          = ξεκινα το propagation
"""

import os
import glob
import numpy as np
import torch
import cv2
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from sam2.build_sam import build_sam2_video_predictor

# ============================== CONFIG ==============================

UPPER_DIR = r"D:\photogrammetry_st5_iphone\Photogrammetry_upper"
LOWER_DIR = r"D:\photogrammetry_st5_iphone\Photogrammetry_lower"

MASKS_DIR = r"D:\photogrammetry_st5_iphone\masks"

# (ονομα, φακελος, πρωτη, τελευταια)
# 1-based δεικτες πανω στη λιστα ΜΟΝΟ των .jpg (χωρις τα .dng).
RINGS = [
    ("U_high",    UPPER_DIR,   1,  30),   # πανω ληψη          (30)
    ("U_eq",      UPPER_DIR,  31,  53),   # ισημερινος         (23)
    ("U_low",     UPPER_DIR,  54,  80),   # κατω ληψη          (27)

    ("L_low",     LOWER_DIR,   1,  31),   # κατω ληψη          (31)
    ("L_eq",      LOWER_DIR,  32,  63),   # ισημερινος         (32)
    ("L_high",    LOWER_DIR,  64,  91),   # πανω ληψη          (28)
    ("L_higher",  LOWER_DIR,  92, 122),   # πιο πανω ληψη      (31)
]

WORK_SIZE = 1024          # αναλυση propagation (ασφαλες για 6GB VRAM)

CHECKPOINT = r"./checkpoints/sam2.1_hiera_small.pt"
MODEL_CFG  = "configs/sam2.1/sam2.1_hiera_s.yaml"

WHITE_IS_KEEP = True      # Meshroom: λευκο = κρατα

# ====================================================================


def list_images(folder):
    """ΜΟΝΟ .jpg -- τα .dng αγνοουνται σκοπιμα."""
    files = []
    for e in ("*.jpg", "*.jpeg", "*.JPG", "*.JPEG"):
        files += glob.glob(os.path.join(folder, e))
    files = sorted(set(files), key=lambda p: os.path.basename(p).lower())
    if not files:
        raise SystemExit(f"Καμια εικονα .jpg στο: {folder}")
    return files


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
    pts, lbls = [], []

    fig, ax = plt.subplots(figsize=(9, 11))
    ax.imshow(img)
    ax.set_title(f"[{ring_name}]  {n_frames} καρε\n"
                 f"ΑΡΙΣΤΕΡΟ = οστο   |   ΔΕΞΙ = οχι-οστο   |   ENTER = τελος",
                 fontsize=10)
    ax.axis("off")

    def on_click(ev):
        if ev.inaxes != ax or ev.xdata is None:
            return
        if ev.button == 1:
            pts.append([ev.xdata, ev.ydata]); lbls.append(1)
            ax.plot(ev.xdata, ev.ydata, "o", c="lime", ms=11, mec="k", mew=1.5)
        elif ev.button == 3:
            pts.append([ev.xdata, ev.ydata]); lbls.append(0)
            ax.plot(ev.xdata, ev.ydata, "x", c="red", ms=13, mew=3)
        fig.canvas.draw_idle()

    def on_key(ev):
        if ev.key == "enter":
            plt.close(fig)

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.show()

    if not pts:
        raise SystemExit(f"Κανενα click στο {ring_name}. Ακυρο.")
    return np.array(pts, dtype=np.float32), np.array(lbls, dtype=np.int32)


def main():
    os.makedirs(MASKS_DIR, exist_ok=True)

    cache = {}
    for _, folder, _, _ in RINGS:
        if folder not in cache:
            cache[folder] = list_images(folder)
            print(f"{folder}  ->  {len(cache[folder])} εικονες .jpg")

    # ελεγχος συνεπειας οριων πριν ξεκινησει οτιδηποτε
    for name, folder, first, last in RINGS:
        n = len(cache[folder])
        if last > n:
            raise SystemExit(
                f"ΣΦΑΛΜΑ ΟΡΙΩΝ: το δαχτυλιδι {name} ζηταει εως {last} "
                f"αλλα ο φακελος εχει {n} εικονες.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nDevice: {device}")
    predictor = build_sam2_video_predictor(MODEL_CFG, CHECKPOINT, device=device)

    tmp_dir = os.path.join(MASKS_DIR, "_tmp")
    total = 0

    for ring_name, folder, first, last in RINGS:
        files = cache[folder][first - 1:last]
        print(f"\n=== {ring_name}: {len(files)} καρε ({first}..{last}) ===")
        print(f"    1o: {os.path.basename(files[0])}")

        sizes = prep_frames(files, tmp_dir)
        pts, lbls = get_clicks(os.path.join(tmp_dir, "00000.jpg"),
                               ring_name, len(files))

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

                w, h = sizes[idx]
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)

                # κρατα μονο τη μεγαλυτερη συνεκτικη περιοχη
                n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
                if n > 1:
                    big = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
                    m = (lab == big).astype(np.uint8)

                # κλεισε μικρες τρυπες
                m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

                out = m * 255 if WHITE_IS_KEEP else (1 - m) * 255
                stem = os.path.splitext(os.path.basename(files[idx]))[0]
                cv2.imencode(".png", out)[1].tofile(
                    os.path.join(MASKS_DIR, stem + ".png"))
                done += 1

        total += done
        print(f"    -> {done} μασκες")

    for f in glob.glob(os.path.join(tmp_dir, "*.jpg")):
        os.remove(f)
    try:
        os.rmdir(tmp_dir)
    except OSError:
        pass

    print(f"\nΕΤΟΙΜΟ. {total} μασκες στο: {MASKS_DIR}")
    if total != 202:
        print(f"!! ΠΡΟΣΟΧΗ: αναμενονταν 202 μασκες, βγηκαν {total}.")


if __name__ == "__main__":
    main()
