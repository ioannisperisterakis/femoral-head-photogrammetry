# -*- coding: utf-8 -*-
"""
fig_maskes_st5.py — Εικόνα st5_masks.png: (α) καρέ του δακτυλίου U_high και (β)–(δ) οι μάσκες
του πρώτου, μεσαίου και τελευταίου καρέ. Σύνθεση από τα screenshots
(figures_st5/03, 06, 07, 08). Γράφτηκε ξανά μετά την αρχική εικόνα.
Τα ορθογώνια περικοπής είναι μετρημένα πάνω στα screenshots (περιοχή εικόνας μέσα στο παράθυρο).
Χρήση: python fig_maskes_st5.py <φάκελος figures_st5>
"""
import sys
from PIL import Image, ImageDraw, ImageFont
S = sys.argv[1] if len(sys.argv) > 1 else "figures_st5"
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 30)
photo = Image.open(f"{S}/03_ring_U_high_frame.png").convert("RGB").crop((705, 139, 1263, 884))
masks = [Image.open(f"{S}/{f}.png").convert("RGB").crop((462, 48, 965, 718))
         for f in ("06_mask_U_high_first", "07_mask_U_high_mid", "08_mask_U_high_last")]
H = 600
tiles = []
for im in [photo] + masks:                      # κάτω 3/4 του καρέ, όπου είναι το οστό
    w, h = im.size; im = im.crop((0, h // 4, w, h)); tiles.append(im.resize((int(im.width * H / im.height), H)))
gap, top = 20, 50
W = sum(t.width for t in tiles) + gap * (len(tiles) - 1)
canvas = Image.new("RGB", (W, H + top), "white"); d = ImageDraw.Draw(canvas); x = 0
for k, t in enumerate(tiles):
    canvas.paste(t, (x, top)); d.text((x + 4, 6), f"({'αβγδ'[k]})", fill="black", font=FONT); x += t.width + gap
canvas.save("st5_masks.png"); print("st5_masks.png", canvas.size)
