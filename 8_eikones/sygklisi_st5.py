# -*- coding: utf-8 -*-
"""
sygklisi_st5.py — Πίνακας 4.12: πορεία σύγκλισης του ICP στο st5. Από την αρχική θέση της PCA,
trimmed ICP σε υπόδειγμα 15.000 κορυφών (όπως η πρώτη ανάλυση του st5) μέχρι σύγκλιση
(περιστροφή επανάληψης < 1e-4°). Σε 40, 50, 100, 200, 300 επαναλήψεις και στη σύγκλιση
γράφει πόσο απέχει η θέση από το τελικό ελάχιστο (υπόλοιπη στροφή).
Γράφτηκε ξανά μετά την αρχική ανάλυση· ο αρχικός κώδικας δεν διατηρήθηκε.
Χρήση: python sygklisi_st5.py st5_photogrammetry_clean.obj st5.obj
"""
import json, os, sys
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "5_analysi_sygkrisis"))
from analysi_sygkrisis import load_obj, subsample, init_pca, trimmed_icp, angle_deg

Xn, _ = load_obj(sys.argv[1]); P, _ = load_obj(sys.argv[2])
X = Xn * 151.4763; tree = cKDTree(P); Xs = subsample(X, 15000, 1)
R, t = init_pca(Xs, P, tree)
marks = [40, 50, 100, 200, 300]
poses = {}
done = 0
while True:                                   # βήματα ενός ICP, για να κρατηθούν οι ενδιάμεσες θέσεις
    R, t, it, rms = trimmed_icp(Xs, tree, P, R, t, tol_deg=0, max_it=1)
    done += 1
    if done in marks: poses[done] = (R, t)
    Rn, tn, it2, _ = trimmed_icp(Xs, tree, P, R, t, tol_deg=1e-4, max_it=1)
    if angle_deg(Rn @ R.T) < 1e-4: break
    if done > 5000: break
poses["σύγκλιση"] = (R, t)
Rf = R
out = {}
print(f"σύγκλιση μετά από {done} επαναλήψεις")
for k, (Rk, tk) in poses.items():
    out[str(k)] = angle_deg(Rk @ Rf.T)
    print(f"  {k}: υπόλοιπη στροφή {out[str(k)]:.2f}°")
json.dump(dict(converged_its=done, residual_deg=out), open("sygklisi_st5.json", "w"), indent=1)
