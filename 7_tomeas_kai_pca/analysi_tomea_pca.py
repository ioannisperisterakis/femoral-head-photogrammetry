# -*- coding: utf-8 -*-
"""
analysi_tomea_pca.py
Δύο αναλύσεις του Κεφαλαίου 4 που δεν εξαρτώνται από νέα ευθυγράμμιση:

  Α. Αζιμουθιακός τομέας του st5 (Ενότητα 4.7, Πίνακας 4.15)
     Ο προσανατολισμός Α του st5 έχασε 15 κάμερες. Βρίσκουμε το μεγαλύτερο κενό στο
     αζιμούθιο των καμερών του γύρω από τον άξονα της λήψης και συγκρίνουμε την απόκλιση
     της επιφάνειας μέσα και έξω από αυτόν τον τομέα. Επιπλέον: απόκλιση ανά ζώνη 20° και
     συσχέτιση κάλυψης (κάμερες ανά κορυφή) με την απόκλιση.

  Β. Εκτάσεις κατά τους κύριους άξονες (Ενότητα 4.9.2, Πίνακας 4.23)
     Ροπές πάνω στις κορυφές, ροπές κατά εμβαδόν με τους άξονες κάθε μοντέλου, και ροπές
     κατά εμβαδόν με τους άξονες της αναφοράς.

Γράφτηκε ξανά μετά την αρχική ανάλυση, επειδή ο αρχικός κώδικας δεν διατηρήθηκε.
Αναπαράγει ακριβώς τους Πίνακες 4.15 και 4.23.
Χρησιμοποιεί τις συναρτήσεις του analysi_sygkrisis.py (φάκελος 5) για φόρτωση πλέγματος,
κανονικά κορυφών και προσημασμένη απόσταση, και τους αποθηκευμένους πίνακες 4×4
του Παραρτήματος Β (δεν ξαναγίνεται ευθυγράμμιση).

Χρήση
  python analysi_tomea_pca.py --st5-photo st5_photogrammetry_clean.obj --st5-ref st5.obj
         --st5-T st5_transform_4x4.txt --st5-sfm cameras.sfm
         --st3-photo st3_photogrammetry_clean.obj --st3-ref st3.obj --st3-T st3_transform_4x4.txt

Απαιτεί numpy, scipy.
"""

import argparse
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "5_analysi_sygkrisis"))
from analysi_sygkrisis import load_obj, vertex_normals, signed_distance  # noqa: E402

S_ST5 = 151.4763      # mm ανά μονάδα Meshroom (παχύμετρο 60,83 mm / W_max πλέγματος)
S_ST3 = 178.1477      # mm ανά μονάδα (62,05 mm)
# Δακτύλιοι του προσανατολισμού Α (φάκελος upper), θέσεις στη λίστα των JPEG (sam2_masks_st5.py)
RINGS_A = {"U_high": (1, 30), "U_eq": (31, 53), "U_low": (54, 80)}
# Το αζιμούθιο 0° είναι σύμβαση. Η διπλωματική έχει το κενό στις 251,8°–296,0°. Ο αρχικός
# κώδικας χάθηκε, οπότε η αρχή μετράει εδώ από το διάνυσμα REF και στο τέλος μετατοπίζεται ώστε
# το κενό να ξεκινά στις 251,8°, μόνο για να συγκρίνονται οι ζώνες με το κείμενο.
REF = np.array([1.0, 0.0, 0.0])
THESIS_GAP_START = 251.8


def to_reference(V, s, T):
    """Μονάδες Meshroom -> mm (κλίμακα παχυμέτρου) -> σύστημα του σαρωτή (πίνακας 4×4)."""
    return (V * s) @ T[:3, :3].T + T[:3, 3]


def stats(d):
    return dict(n=int(len(d)), mean_abs=float(np.abs(d).mean()), bias=float(d.mean()),
                rms=float(np.sqrt(np.mean(d ** 2))))


# ═════════════════════ Α. αζιμουθιακός τομέας (st5) ═════════════════════

def camera_centres(sfm_path, s, T):
    """Κέντρα των επιλυμένων καμερών, χωρισμένα σε προσανατολισμό Α (upper) και όλες."""
    sfm = json.load(open(sfm_path))
    pose = {p["poseId"]: np.array(p["pose"]["transform"]["center"], float) for p in sfm["poses"]}
    upper = sorted([v for v in sfm["views"] if "upper" in v["path"].lower()],
                   key=lambda v: os.path.basename(v["path"]).lower())
    CA, ring = [], []
    for i, v in enumerate(upper, 1):
        if v["poseId"] in pose:
            CA.append(pose[v["poseId"]])
            ring.append(next(k for k, (a, b) in RINGS_A.items() if a <= i <= b))
    C_all = np.array(list(pose.values()))
    return to_reference(np.array(CA), s, T), np.array(ring), to_reference(C_all, s, T), len(upper)


def sector_analysis(a):
    T = np.loadtxt(a.st5_T)
    V, F = load_obj(a.st5_photo)
    P, G = load_obj(a.st5_ref)
    Z = to_reference(V, S_ST5, T)
    d = signed_distance(Z, P, vertex_normals(P, G), cKDTree(P))
    CA, ring, C_all, n_upper = camera_centres(a.st5_sfm, S_ST5, T)
    print(f"st5: {len(Z)} κορυφές, b = {d.mean():+.4f}, RMS = {np.sqrt(np.mean(d**2)):.4f} mm")
    print(f"προσανατολισμός Α: {len(CA)} / {n_upper} επιλυμένες κάμερες, συνολικά {len(C_all)}")

    # 1. Άξονας της λήψης: κάθετος στο επίπεδο που προσαρμόζεται (SVD) στα κέντρα των καμερών
    #    του Α, και περνά από το κέντρο βάρους των κορυφών του πλέγματος.
    axis = np.linalg.svd(CA - CA.mean(0))[2][2]
    u = np.cross(axis, REF); u /= np.linalg.norm(u)
    w = np.cross(axis, u)
    o = Z.mean(0)

    def azimuth(X):
        Q = X - o
        return np.degrees(np.arctan2(Q @ w, Q @ u)) % 360

    # 2. Αζιμούθιο κάθε κάμερας, ταξινόμηση, διαδοχικά κενά, μεγαλύτερο κενό
    az = np.sort(azimuth(CA))
    gaps = np.diff(np.r_[az, az[0] + 360])
    i = int(gaps.argmax())
    lo, width = az[i], gaps[i]
    offset = THESIS_GAP_START - lo
    print(f"μεγαλύτερο κενό {width:.1f}° (εδώ {lo:.1f}°–{(lo + width) % 360:.1f}°, "
          f"στη σύμβαση της διπλωματικής {(lo + offset) % 360:.1f}°–{(lo + width + offset) % 360:.1f}°), "
          f"τυπικό βήμα (διάμεσος) {np.median(gaps):.2f}°")

    # 3. Κορυφές της επιφάνειας που κοιτάζουν προς το κενό: το αζιμούθιο της θέσης τους πέφτει μέσα του
    azv = azimuth(Z)
    inside = ((azv - lo) % 360) <= width
    s_in, s_out = stats(d[inside]), stats(d[~inside])
    print(f"Πίν. 4.16  στραμμένη προς το κενό: {s_in['n']} κορυφές, μέση |d| {s_in['mean_abs']:.3f}, RMS {s_in['rms']:.3f} mm")
    print(f"           υπόλοιπη επιφάνεια:     {s_out['n']} κορυφές, μέση |d| {s_out['mean_abs']:.3f}, RMS {s_out['rms']:.3f} mm")

    # 4. Κάλυψη: για κάθε κορυφή, πόσες από όλες τις επιλυμένες κάμερες βρίσκονται μέσα σε
    #    κώνο 60° γύρω από το κανονικό της (συνημίτονο > 0,5). Δεν ελέγχεται απόκρυψη.
    NZ = vertex_normals(Z, F)
    cover = np.zeros(len(Z), int)
    for c in C_all:
        v = c - Z
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        cover += (np.einsum("ij,ij->i", v, NZ) > 0.5)
    r = np.corrcoef(cover, np.abs(d))[0, 1]
    print(f"κάλυψη: διάμεσος {np.median(cover):.0f} κάμερες/κορυφή, συσχέτιση κάλυψης με |d| = {r:+.3f}")

    # 5. Ζώνες 20° (στη σύμβαση της διπλωματικής)
    azt = (azv + offset) % 360
    zones = []
    print("ζώνη      κορυφές  μέση|d|   b       κάλυψη (μέσος όρος κάμερες/κορυφή)")
    for z0 in range(0, 360, 20):
        m = (azt >= z0) & (azt < z0 + 20)
        st = stats(d[m])
        zones.append(dict(zone=f"{z0}-{z0 + 20}", cover_mean=float(cover[m].mean()), **st))
        print(f"{z0:3d}-{z0 + 20:3d}°  {st['n']:7d}  {st['mean_abs']:.3f}  {st['bias']:+.3f}   {cover[m].mean():.1f}")
    return dict(gap_deg=float(width), step_deg=float(np.median(gaps)),
                gap_thesis_convention=[float((lo + offset) % 360), float((lo + width + offset) % 360)],
                inside=s_in, outside=s_out, coverage_median=float(np.median(cover)),
                corr_coverage_absd=float(r), zones=zones)


# ═════════════════════ Β. εκτάσεις κατά κύριους άξονες ═════════════════════

def axes_vertices(V):
    """Κύριοι άξονες από τη συνδιακύμανση των κορυφών (κάθε κορυφή μετράει το ίδιο)."""
    w, E = np.linalg.eigh(np.cov((V - V.mean(0)).T))
    return E[:, np.argsort(w)[::-1]]


def axes_area(V, F):
    """Κύριοι άξονες από τις ροπές της επιφάνειας, σταθμισμένες κατά εμβαδόν. Για κάθε τρίγωνο
    a, b, c με εμβαδόν A η ακριβής δεύτερη ροπή είναι
        A/12 · (aaᵀ + bbᵀ + ccᵀ + (a+b+c)(a+b+c)ᵀ).
    Έτσι η πυκνότητα των κορυφών δεν επηρεάζει τους άξονες."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    ar = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    A = ar.sum()
    mu = (ar[:, None] * (a + b + c) / 3).sum(0) / A
    s = a + b + c
    M = (ar[:, None, None] * (np.einsum("ni,nj->nij", a, a) + np.einsum("ni,nj->nij", b, b)
                              + np.einsum("ni,nj->nij", c, c) + np.einsum("ni,nj->nij", s, s)) / 12).sum(0) / A
    w, E = np.linalg.eigh(M - np.outer(mu, mu))
    return E[:, np.argsort(w)[::-1]], A


def extents(V, E):
    """Έκταση κατά κάθε άξονα: μέγιστη μείον ελάχιστη προβολή των κορυφών."""
    Pj = V @ E
    return Pj.max(0) - Pj.min(0)


def pca_analysis(name, photo, ref, s, Tpath):
    T = np.loadtxt(Tpath)
    V, F = load_obj(photo)
    P, G = load_obj(ref)
    Z = to_reference(V, s, T)
    pct = lambda x, y: 100 * (x / y - 1)
    e_vert = pct(extents(Z, axes_vertices(Z)), extents(P, axes_vertices(P)))
    Ez, Az = axes_area(Z, F)
    Ep, Ap = axes_area(P, G)
    e_own = pct(extents(Z, Ez), extents(P, Ep))
    e_ref = pct(extents(Z, Ep), extents(P, Ep))
    dens = (len(Z) / Az, len(P) / Ap)
    print(f"{name}: ροπές επί κορυφών {np.round(e_vert, 2)} %, κατά εμβαδόν (κάθε μοντέλου) {np.round(e_own, 2)} %, "
          f"κατά εμβαδόν (άξονες αναφοράς) {np.round(e_ref, 2)} %")
    print(f"      εκτάσεις αναφοράς {np.round(extents(P, Ep), 2)} mm, πυκνότητα {dens[0]:.1f} / {dens[1]:.1f} κορυφές/mm²")
    return dict(vertex_moments=e_vert.tolist(), area_own_axes=e_own.tolist(), area_ref_axes=e_ref.tolist(),
                ref_extents_mm=extents(P, Ep).tolist(), density_photo_ref=list(dens))


def main():
    ap = argparse.ArgumentParser()
    for k in ["st5-photo", "st5-ref", "st5-T", "st5-sfm", "st3-photo", "st3-ref", "st3-T"]:
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--out", default="tomeas_pca_apotelesmata.json")
    a = ap.parse_args()
    print("── Α. αζιμουθιακός τομέας (st5) ──")
    res = dict(sector_st5=sector_analysis(a))
    print("\n── Β. εκτάσεις κατά κύριους άξονες ──")
    res["pca_st3"] = pca_analysis("st3", a.st3_photo, a.st3_ref, S_ST3, a.st3_T)
    res["pca_st5"] = pca_analysis("st5", a.st5_photo, a.st5_ref, S_ST5, a.st5_T)
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(f"\nτέλος. αποθηκεύτηκε {a.out}")


if __name__ == "__main__":
    main()
