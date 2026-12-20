# -*- coding: utf-8 -*-
"""
fig_v1_v2.py — Εικόνα e03_v1_v2_maps.jpg: χάρτης απόκλισης του st5 (α) με ICP σταματημένο στις
40 επαναλήψεις (υπόδειγμα 15.000 κορυφών, αρχή από PCA), όπως η πρώτη έκδοση της ανάλυσης,
και (β) με ICP μέχρι σύγκλιση. Γράφτηκε ξανά μετά την αρχική ανάλυση.
Βήματα: ICP 40 επαναλήψεων -> απόσταση -> χάρτης με τον κώδικα του _f17.py -> σύνθεση με τον
τελικό χάρτη, με την ίδια περικοπή που κάνει το composites.py (πάνω σειρά όψεων).
Χρήση (μέσα στον φάκελο όπου έτρεξαν prep_data.py και _f17.py):
    python fig_v1_v2.py <st5_photo.obj> <st5.obj>
"""
import os, sys
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "5_analysi_sygkrisis"))
from analysi_sygkrisis import (load_obj, subsample, init_pca, trimmed_icp, angle_deg,
                               vertex_normals, signed_distance)

Xn, _ = load_obj(sys.argv[1]); P, G = load_obj(sys.argv[2])
X = Xn * 151.4763; tree = cKDTree(P)
Xs = subsample(X, 15000, 1)
R0, t0 = init_pca(Xs, P, tree)
R, t, it, trms = trimmed_icp(Xs, tree, P, R0, t0, tol_deg=0, max_it=40)
Z1 = X @ R.T + t
Zf = np.load("st5_Z2.npy")                         # τελική, συγκλίνουσα θέση (prep_data.py)
Rf = np.linalg.lstsq(np.c_[X - X.mean(0)], Zf - Zf.mean(0), rcond=None)[0].T
d1 = signed_distance(Z1, P, vertex_normals(P, G), tree)
print(f"40 επαναλήψεις: απόσταση από τη συγκλίνουσα λύση {angle_deg(R @ Rf.T):.2f}°, "
      f"RMS {np.sqrt(np.mean(d1**2)):.3f} mm (συγκλίνουσα: {np.sqrt(np.mean(np.load('st5_sd2.npy')**2)):.3f})")
np.save("st5_v1_Z.npy", Z1); np.save("st5_v1_sd.npy", d1)
os.makedirs("v1_unconverged", exist_ok=True)
src = open(os.path.join(HERE, "_f17.py"), encoding="utf-8").read()
src = src.replace("np.load('st5_sd2.npy')", "np.load('st5_v1_sd.npy')").replace("np.load('st5_Z2.npy')", "np.load('st5_v1_Z.npy')")
src = src.replace("'thesis/figs/17_deviation_final.png'", "'v1_unconverged/17_deviation_final.png'")
src = src.replace("ευθυγράμμιση συγκλίνουσα (< 10⁻⁴°)", "ICP 40 επαναλήψεων")
exec(compile(src, "_f17_v1", "exec"))
# σύνθεση: ίδια περικοπή (0, 0.1, 0.92, 0.52) με το composites.py
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 34)
ims = []
for p in ("v1_unconverged/17_deviation_final.png", "thesis/figs/17_deviation_final.png"):
    im = Image.open(p).convert("RGB"); w, h = im.size
    im = im.crop((0, int(0.1 * h), int(0.92 * w), int(0.52 * h))); ims.append(im.resize((int(im.width * 500 / im.height), 500)))
gap = 16; W = max(i.width for i in ims); H = 500 * 2 + gap
canvas = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(canvas)
for k, im in enumerate(ims):
    y = k * (500 + gap); canvas.paste(im, ((W - im.width) // 2, y))
    d.rectangle([8, y + 8, 78, y + 54], fill="white"); d.text((14, y + 12), f"({'αβ'[k]})", fill="black", font=FONT)
if W > 2400: canvas = canvas.resize((2400, int(H * 2400 / W)))
canvas.save("e03_v1_v2_maps.jpg", quality=88); print("e03_v1_v2_maps.jpg", canvas.size)
