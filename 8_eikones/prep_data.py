# -*- coding: utf-8 -*-
"""
prep_data.py — φτιάχνει τα αρχεία .npy που διαβάζουν τα _f17.py, _f19.py και shade.py
(χάρτες απόκλισης, Εικόνες 4.x «map5», «map3», και σκιασμένες όψεις «shaded», «shaded3»).
Γράφτηκε ξανά: τα αρχικά .npy βγήκαν από κώδικα ανάλυσης που δεν διατηρήθηκε
Εδώ υπολογίζονται από τα πλέγματα και τους πίνακες 4×4 του Παραρτήματος Β,
με την προσημασμένη απόσταση του analysi_sygkrisis.py.
  st5_Z2.npy, Fc.npy, st5_sd2.npy          -> st5 (κορυφές στο σύστημα του σαρωτή, τρίγωνα, απόσταση)
  st3_final_Z.npy, st3b_F.npy, st3_final_sd.npy -> st3
Χρήση: python prep_data.py <st5_photo.obj> <st5.obj> <st5_T.txt> <st3_photo.obj> <st3.obj> <st3_T.txt>
"""
import os, sys
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "5_analysi_sygkrisis"))
from analysi_sygkrisis import load_obj, vertex_normals, signed_distance

a = sys.argv[1:]
for (photo, ref, Tp, s, names) in [(a[0], a[1], a[2], 151.4763, ("st5_Z2", "Fc", "st5_sd2")),
                                   (a[3], a[4], a[5], 178.1477, ("st3_final_Z", "st3b_F", "st3_final_sd"))]:
    V, F = load_obj(photo); P, G = load_obj(ref); T = np.loadtxt(Tp)
    Z = (V * s) @ T[:3, :3].T + T[:3, 3]
    d = signed_distance(Z, P, vertex_normals(P, G), cKDTree(P))
    for n, arr in zip(names, (Z, F, d)):
        np.save(n + ".npy", arr)
    print(names[0], len(Z), "b = %+.4f  RMS = %.4f" % (d.mean(), np.sqrt((d ** 2).mean())))
