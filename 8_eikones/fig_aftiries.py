# -*- coding: utf-8 -*-
"""
fig_aftiries.py — Εικόνα 22_st3_multistart.png: ιστόγραμμα του trimmed RMS των 200 τυχαίων
αφετηριών του st3 μετά από 60 επαναλήψεις ICP. Διαβάζει το aftiries_st3.json (aftiries_st3.py).
Γράφτηκε ξανά μετά την αρχική ανάλυση. Η αρχική εκτέλεση των αφετηριών
δεν αναπαράγεται (άλλες τυχαίες περιστροφές), οπότε η εικόνα δείχνει τη νέα εκτέλεση.
"""
import json
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
INK, MUTED, BLUE = "#2B2B2B", "#767676", "#2A78D6"
v = np.array([o["rms"] for o in json.load(open("aftiries_st3.json"))["starts"]])
fig, ax = plt.subplots(figsize=(9.5, 4.4), facecolor="white")
ax.hist(v, bins=np.arange(0.25, 2.6, 0.05), color=BLUE, rwidth=0.9)
n_mid = int(((v >= 1.5) & (v <= 2.5)).sum())
ax.text(0.55, 0.85, f"{n_mid} / {len(v)} αφετηρίες σταμάτησαν στα 1,5–2,5 mm\nμετά από 60 επαναλήψεις",
        transform=ax.transAxes, ha="center", color=INK, fontsize=10.5)
ax.annotate("καλύτερη αφετηρία: " + f"{v.min():.3f}".replace(".", ",") + " mm", xy=(v.min(), 1), xytext=(v.min() + 0.25, ax.get_ylim()[1] * 0.6),
            arrowprops=dict(arrowstyle="-", color=MUTED), color=INK, fontsize=10.5)
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.1f}".replace(".", ",")))  # δεκαδικό κόμμα
ax.set_xlabel("trimmed RMS μετά από 60 επαναλήψεις ICP (mm)", color=INK); ax.set_ylabel("αφετηρίες", color=INK)
ax.set_title("st3 — 200 τυχαίες αφετηρίες με σταθερό αριθμό επαναλήψεων", loc="left", color=INK, fontsize=12)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
for sp in ("left", "bottom"): ax.spines[sp].set_color("#D8D8D8")
ax.tick_params(colors=MUTED); ax.grid(axis="y", color="#EDEDED")
plt.tight_layout(); plt.savefig("22_st3_multistart.png", dpi=160, facecolor="white"); plt.close()
print("22_st3_multistart.png", f"καλύτερη {v.min():.3f}, <0,4: {(v < 0.4).sum()}, 1,5–2,5: {n_mid}")
