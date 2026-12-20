# -*- coding: utf-8 -*-
"""
fig_sarosi_klimakas.py — Εικόνες σάρωσης κλίμακας: 18_scale_convergence.png (st5) και
21_st3_scale_sweep.png (st3). RMS και μεροληψία συναρτήσει του συντελεστή κλίμακας.
Γράφτηκε ξανά μετά την αρχική ανάλυση. Τα σημεία έρχονται από τα
st5/st3_apotelesmata.json του analysi_sygkrisis.py (13 σημεία ±0,6 %, με επανευθυγράμμιση
μέχρι σύγκλιση σε κάθε σημείο). Τα αρχικά σημεία της διπλωματικής ήταν σε άλλες θέσεις, αλλά
η καμπύλη και τα δύο χαρακτηριστικά σημεία (ελάχιστο RMS, μηδενική μεροληψία) είναι ίδια.
Χρήση: python fig_sarosi_klimakas.py ../5_analysi_sygkrisis
"""
import json, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, BLUE, RUST = "#2B2B2B", "#767676", "#1F4E8C", "#A33B10"
src = sys.argv[1] if len(sys.argv) > 1 else "../5_analysi_sygkrisis"

for name, out, title in [("st5", "18_scale_convergence.png",
                          "st5 — εκτιμήσεις κλίμακας, με επανευθυγράμμιση μέχρι σύγκλιση σε κάθε σημείο"),
                         ("st3", "21_st3_scale_sweep.png",
                          "st3 — εκτιμήσεις κλίμακας, με επανευθυγράμμιση μέχρι σύγκλιση σε κάθε σημείο")]:
    r = json.load(open(os.path.join(src, f"{name}_apotelesmata.json")))
    pts = np.array(r["sweep"]["points"])            # στήλες: s, μεροληψία b, RMS
    s, b, rms = pts[:, 0], pts[:, 1], pts[:, 2]
    s0, su, cal = r["scale"]["s"], r["scale"]["s_unc"], r["scale"]["caliper"]
    # παραβολή στο RMS² (RMS² = b² + σ², και τα δύο σχεδόν τετραγωνικά στο s) και ευθεία στη μεροληψία
    c2 = np.polyfit(s, rms ** 2, 2); s_min = -c2[1] / (2 * c2[0])
    c1 = np.polyfit(s, b, 1)
    # οι τιμές που γράφονται πάνω στην εικόνα είναι αυτές του analysi_sygkrisis.py (ίδιες με το log και το κείμενο):
    # μηδενική μεροληψία με γραμμική παρεμβολή, ελάχιστο RMS από παραβολή στο RMS²
    s_zero, s_min = r["sweep"]["s_zero_bias"], r["sweep"]["s_min_rms"]
    ss = np.linspace(s.min() - 0.1 * np.ptp(s) / 2, s.max() + 0.1 * np.ptp(s) / 2, 300)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9.5, 7), sharex=True, facecolor="white")
    a1.plot(ss, np.sqrt(np.polyval(c2, ss)), color=BLUE, lw=2); a1.plot(s, rms, "o", color=BLUE, ms=5)
    a2.plot(ss, np.polyval(c1, ss), color=BLUE, lw=2); a2.plot(s, b, "o", color=BLUE, ms=5)
    a2.axhline(0, color="#BBBBBB", lw=1, ls="--")
    for ax in (a1, a2):
        ax.axvspan(s0 - su, s0 + su, color="#E9D6CC", alpha=0.6, lw=0)
        ax.axvline(s0, color=RUST, lw=1.6)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"): ax.spines[sp].set_color("#D8D8D8")
        ax.tick_params(colors=MUTED); ax.grid(axis="y", color="#EDEDED")
    a1.plot([s_min], [np.sqrt(np.polyval(c2, s_min))], "o", color="#444444", ms=7)
    a2.plot([s_zero], [0], "o", color="#444444", ms=7)
    gr = lambda x, d: f"{x:.{d}f}".replace(".", ",").replace("-", "−")   # ελληνικό δεκαδικό κόμμα
    for ax in (a1, a2):
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _, d=(3 if ax is a1 else 2): gr(y, d)))
    a2.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: gr(x, 2)))
    a1.text(0.02, 0.92, f"παχύμετρο {gr(cal, 2)} mm → {gr(s0, 3)} ± {gr(su, 3)} mm/μονάδα", transform=a1.transAxes, color=RUST, fontsize=10)
    a1.text(0.02, 0.82, f"ελάχιστο RMS: s = {gr(s_min, 3)} ({100 * (s_min / s0 - 1):+.3f} %)".replace(".", ",").replace("-", "−"), transform=a1.transAxes, color=INK, fontsize=10)
    a2.text(0.02, 0.88, f"μηδενική μεροληψία: s = {gr(s_zero, 3)} ({100 * (s_zero / s0 - 1):+.3f} %)".replace(".", ",").replace("-", "−"), transform=a2.transAxes, color=INK, fontsize=10)
    a1.set_ylabel("RMS απόκλισης (mm)", color=INK); a2.set_ylabel("μεροληψία (mm)", color=INK)
    a2.set_xlabel("συντελεστής κλίμακας (mm ανά μονάδα Meshroom)", color=INK)
    a1.set_title(title, loc="left", color=INK, fontsize=12)
    plt.tight_layout(); plt.savefig(out, dpi=160, facecolor="white"); plt.close()
    print(out, f"ελάχιστο RMS {s_min:.3f}, μηδενική μεροληψία {s_zero:.3f}")
