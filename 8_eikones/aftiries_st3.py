# -*- coding: utf-8 -*-
"""
aftiries_st3.py — Ενότητα 4.6 του st3: Εικόνα 4.10 (200 αφετηρίες) και Πίνακας 4.11
(σύγκλιση των τριών καλύτερων αφετηριών).
Γράφτηκε ξανά· ο αρχικός κώδικας δεν διατηρήθηκε και η αρχική
εκτέλεση δεν αναπαράγεται (άλλες τυχαίες περιστροφές), οπότε αυτό είναι νέα εκτέλεση.

Βήματα
  1. 200 τυχαίες περιστροφές (seed 1), από την καθεμία 60 επαναλήψεις trimmed ICP σε υπόδειγμα
     30.000 κορυφών, όπως το βήμα 2 του analysi_sygkrisis.py. Κρατιούνται για κάθε αφετηρία
     το trimmed RMS, η θέση (R, t) και η γωνία της από την τελική λύση.
  2. Οι τρεις αφετηρίες με το μικρότερο RMS τρέχουν μέχρι σύγκλιση (περιστροφή επανάληψης
     < 1e-4°): επαναλήψεις, trimmed RMS, διαφορά μεταξύ τους.
  3. Εκλέπτυνση της καλύτερης με όλες τις κορυφές, και σύγκριση με τον πίνακα του Παραρτήματος Β.
Γράφει aftiries_st3.json (το διαβάζει το fig_aftiries.py).
Χρήση: python aftiries_st3.py st3_photogrammetry_clean.obj st3.obj st3_transform_4x4.txt
Τρέχει σε 2 διεργασίες· στα 2 πυρήνες θέλει περίπου 35 λεπτά.
"""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "5_analysi_sygkrisis"))
from analysi_sygkrisis import load_obj, max_width, subsample, trimmed_icp, angle_deg

N_STARTS, ITS, SUB, SEED, CALIPER = 200, 60, 30000, 1, 62.05
G = {}


def _init(photo, ref):
    Xn, _ = load_obj(photo); P, _ = load_obj(ref)
    G["s"] = CALIPER / max_width(Xn)[0]
    G["X"] = Xn * G["s"]; G["Xs"] = subsample(G["X"], SUB, SEED)
    G["P"] = P; G["tree"] = cKDTree(P)


def _one(k):
    R0 = Rotation.random(N_STARTS, random_state=SEED).as_matrix()[k]
    Xs, P = G["Xs"], G["P"]
    R, t, _, rms = trimmed_icp(Xs, G["tree"], P, R0, P.mean(0) - R0 @ Xs.mean(0), tol_deg=0, max_it=ITS)
    return k, float(rms), R.tolist(), t.tolist()


def diff(Ra, ta, Rb, tb, X):
    """Διαφορά δύο θέσεων: γωνία (°) και μέση μετατόπιση των κορυφών (mm)."""
    return angle_deg(Ra @ Rb.T), float(np.linalg.norm((X @ Ra.T + ta) - (X @ Rb.T + tb), axis=1).mean())


if __name__ == "__main__":
    photo, ref, Tthesis = sys.argv[1:4]
    t0 = time.time()
    with Pool(2, initializer=_init, initargs=(photo, ref)) as pool:
        runs = pool.map(_one, range(N_STARTS))
    _init(photo, ref)
    X, Xs, P, tree = G["X"], G["Xs"], G["P"], G["tree"]
    T = np.loadtxt(Tthesis); RB, tB = T[:3, :3], T[:3, 3]
    starts = []
    for k, rms, R, t in runs:
        R, t = np.array(R), np.array(t)
        starts.append(dict(index=k, rms=rms, angle_to_final_deg=float(angle_deg(R @ RB.T)), R=R, t=t))
    starts.sort(key=lambda z: z["rms"])
    v = np.array([z["rms"] for z in starts])
    print(f"1. {N_STARTS} αφετηρίες × {ITS} επαναλ. ({time.time() - t0:.0f} s): καλύτερη {v[0]:.3f} mm "
          f"({starts[0]['angle_to_final_deg']:.1f}° από τη λύση), < 0,4 mm: {(v < 0.4).sum()}, "
          f"1,5–2,5 mm: {((v >= 1.5) & (v <= 2.5)).sum()}", flush=True)
    conv = []
    for z in starts[:3]:
        R, t, it, rms = trimmed_icp(Xs, tree, P, z["R"], z["t"])
        conv.append(dict(index=z["index"], rms60=z["rms"], angle60=z["angle_to_final_deg"], its=it, rms=rms, R=R, t=t))
    print("2. οι τρεις καλύτερες μέχρι σύγκλιση (υπόδειγμα 30.000):")
    for c in conv:
        worst = max(diff(c["R"], c["t"], o["R"], o["t"], Xs) for o in conv if o is not c)
        c["max_diff_deg"], c["max_diff_mm"] = worst
        print(f"   αφετηρία #{c['index']:3d}: από {c['rms60']:.3f} mm / {c['angle60']:.1f}° → {c['its']} επαναλ., "
              f"trimmed RMS {c['rms']:.4f} mm, μέγιστη διαφορά από τις άλλες {worst[0]:.4f}° / {worst[1]:.4f} mm")
    best = min(conv, key=lambda c: c["rms"])
    Rf, tf, itf, rf = trimmed_icp(X, tree, P, best["R"], best["t"])
    dref = diff(Rf, tf, best["R"], best["t"], X)
    dB = diff(Rf, tf, RB, tB, X)
    print(f"3. εκλέπτυνση με όλες τις {len(X)} κορυφές: {itf} επαναλ., trimmed RMS {rf:.4f} mm, "
          f"μετακίνηση {dref[0]:.3f}° / {dref[1]:.4f} mm")
    print(f"   διαφορά από τον πίνακα του Παραρτήματος Β: {dB[0]:.4f}° / {dB[1]:.4f} mm")
    for d in conv + starts:
        d.pop("R"); d.pop("t")
    json.dump(dict(scale=G["s"], starts=starts, converged=conv,
                   refine=dict(its=itf, trimmed_rms=rf, moved_deg=dref[0], moved_mm=dref[1]),
                   vs_appendix_B=dict(deg=dB[0], mm=dB[1])),
              open("aftiries_st3.json", "w"), indent=1, default=float)
    print(f"τέλος ({time.time() - t0:.0f} s). αποθηκεύτηκε aftiries_st3.json")
