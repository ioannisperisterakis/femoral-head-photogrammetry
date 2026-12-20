# -*- coding: utf-8 -*-
"""
fig_avlaki_icp.py — Εικόνα 20_icp_landscape.png και τιμές του Πίνακα 4.13: πώς ανεβαίνει το
trimmed RMS (90 %) όταν το ευθυγραμμισμένο φωτογραμμετρικό πλέγμα στραφεί έως ±12° γύρω από
καθέναν από τους τρεις κύριους άξονές του (άξονας 1 = κεφαλή–αυχένας).
Γράφτηκε ξανά μετά την αρχική ανάλυση· ο αρχικός κώδικας δεν διατηρήθηκε.
Μέθοδος: άξονες από τις ροπές των κορυφών του φωτογραμμετρικού πλέγματος, στροφή γύρω από
το κέντρο βάρους του, απόσταση κάθε κορυφής από την πλησιέστερη κορυφή του σαρωτή, RMS του
καλύτερου 90 %. 
Διαβάζει τα .npy του prep_data.py. Χρήση: python fig_avlaki_icp.py <st5.obj> <st3.obj>
"""
import sys, os, json
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "5_analysi_sygkrisis"))
from analysi_sygkrisis import load_obj

INK, MUTED = "#2B2B2B", "#767676"
COL = ["#2A78D6", "#E8642C", "#1AAA7A"]
ang = np.linspace(-12, 12, 49)
fig, axs = plt.subplots(1, 2, figsize=(11.5, 5.2), sharey=True, facecolor="white")
table = {}
for ax, (name, Zf, ref) in zip(axs, [("st5", "st5_Z2.npy", sys.argv[1]), ("st3", "st3_final_Z.npy", sys.argv[2])]):
    Z = np.load(Zf); P, _ = load_obj(ref); tree = cKDTree(P)
    def trms(X):
        d, _ = tree.query(X); d = np.sort(d)[: int(0.9 * len(d))]
        return np.sqrt(np.mean(d ** 2))
    c = Z.mean(0)
    w, E = np.linalg.eigh(np.cov((Z - c).T)); E = E[:, np.argsort(w)[::-1]]
    r0 = trms(Z); table[name] = {"rms0": r0}
    for k in range(3):
        y = [trms((Z - c) @ Rotation.from_rotvec(np.radians(a) * E[:, k]).as_matrix().T + c) for a in ang]
        lab = "στροφή γύρω από τον άξονα 1 (κεφαλή–αυχένας)" if k == 0 else f"στροφή γύρω από τον άξονα {k + 1}"
        ax.plot(ang, y, color=COL[k], lw=2, label=lab)
        table[name][f"axis{k + 1}_+6"] = float(y[list(ang).index(6.0)] - r0)
        table[name][f"axis{k + 1}_-6"] = float(y[list(ang).index(-6.0)] - r0)
    ax.set_title(name, loc="left", color=INK); ax.set_xlabel("στροφή από τη λύση (μοίρες)", color=INK)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax.spines[sp].set_color("#D8D8D8")
    ax.tick_params(colors=MUTED); ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}".replace("-", "−"))); ax.grid(axis="y", color="#EDEDED")
axs[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.1f}".replace(".", ",")))  # δεκαδικό κόμμα
axs[0].set_ylabel("trimmed RMS 90 % (mm)", color=INK); axs[0].legend(frameon=False, fontsize=9.5)
fig.suptitle("Το «αυλάκι» του ICP: το κόστος ανεβαίνει αργά όταν η κεφαλή στρέφεται γύρω από τον άξονά της",
             x=0.01, ha="left", color=INK, fontsize=12)
plt.tight_layout(); plt.savefig("20_icp_landscape.png", dpi=160, facecolor="white"); plt.close()
json.dump(table, open("avlaki_icp_times.json", "w"), indent=1)
for n, t in table.items():
    print(n, "RMS στη λύση %.4f" % t["rms0"], "| αύξηση για +6°/−6°:",
          " ".join(f"άξ.{k}: {t[f'axis{k}_+6']:+.3f}/{t[f'axis{k}_-6']:+.3f}" for k in (1, 2, 3)))
