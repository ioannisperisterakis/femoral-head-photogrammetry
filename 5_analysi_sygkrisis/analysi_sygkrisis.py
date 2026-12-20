# -*- coding: utf-8 -*-
"""
analysi_sygkrisis.py
Σύγκριση του φωτογραμμετρικού πλέγματος με το πλέγμα του σαρωτή (Raptor).

Γράφτηκε ξανά μετά την αρχική ανάλυση, της οποίας τα scripts δεν διατηρήθηκαν.
Αναπαράγει τις Ενότητες 3.8–3.10 και 4.5–4.8 της διπλωματικής.

Βήματα
  1. Κλίμακα: μέγιστο πλάτος W_max του πλέγματος (μονάδες Meshroom) και
     ένδειξη παχυμέτρου  ->  s = W_παχύμετρο / W_πλέγμα  (mm ανά μονάδα)
  2. Αρχική θέση: κύριοι άξονες (pca) ή τυχαίες αφετηρίες (random)
  3. Trimmed ICP σημείου προς σημείο, μέχρι η περιστροφή μιας επανάληψης
     να πέσει κάτω από 1e-4 μοίρες
  4. Έλεγχος μοναδικότητας: διαταραχή 15° σε τρεις τυχαίες διευθύνσεις
  5. Προσημασμένη απόσταση από τοπικό επίπεδο, στατιστικά, ζώνες γύρω από οπές
  6. Σάρωση κλίμακας με νέα ευθυγράμμιση σε κάθε σημείο
  7. W_max του πλέγματος του σαρωτή και ισότιμη αποκοπή ακραίων κορυφών

Χρήση (παράδειγμα)
  python analysi_sygkrisis.py --name st5 --photo st5_photogrammetry_clean.obj ^
         --ref st5.obj --caliper 60.83 --init pca --compare st5_transform_4x4.txt
  python analysi_sygkrisis.py --name st3 --photo st3_photogrammetry_clean.obj ^
         --ref st3.obj --caliper 62.05 --init random --compare st3_transform_4x4.txt

Απαιτεί numpy και scipy. Η απόσταση Hausdorff (--hausdorff) θέλει και trimesh.
"""

import argparse
import json
import sys
import time

import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


# ───────────────────────────── αρχεία ─────────────────────────────

def load_obj(path):
    """Διαβάζει κορυφές (v) και τρίγωνα (f) από OBJ. Αγνοεί υφή και κανονικά."""
    V, F = [], []
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("v "):
                V.append(line.split()[1:4])
            elif line.startswith("f "):
                idx = [int(tok.split("/")[0]) for tok in line.split()[1:]]
                for k in range(1, len(idx) - 1):          # πολύγωνα -> τρίγωνα
                    F.append((idx[0], idx[k], idx[k + 1]))
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    F = np.where(F < 0, F + len(V), F - 1)                 # OBJ: από 1, ή αρνητικά
    return V, F


# ─────────────────────── 1. μέγιστο πλάτος ────────────────────────

def max_width(V):
    """Μέγιστο πλάτος = η μεγαλύτερη απόσταση ανάμεσα σε δύο παράλληλα επίπεδα
    που ακουμπούν το σώμα = η διάμετρος του συνόλου (μέγιστη απόσταση δύο
    σημείων). Αρκεί να ψαχτούν οι κορυφές του κυρτού περιβλήματος."""
    H = V[ConvexHull(V).vertices]
    best, pair = -1.0, (0, 0)
    for i in range(0, len(H), 2000):
        D = np.linalg.norm(H[i:i + 2000, None, :] - H[None, :, :], axis=2)
        k = np.argmax(D)
        if D.flat[k] > best:
            a, b = np.unravel_index(k, D.shape)
            best, pair = D.flat[k], (i + a, b)
    u = H[pair[1]] - H[pair[0]]
    return best, u / np.linalg.norm(u)


def trimmed_width(V, u, n):
    """Πλάτος κατά τη διεύθυνση u, αφού αφαιρεθούν οι n ακραίες κορυφές
    από κάθε πλευρά."""
    p = np.sort(V @ u)
    return p[len(p) - 1 - n] - p[n]


# ───────────────────────── 3. Kabsch / ICP ─────────────────────────

def kabsch(A, B):
    """Καλύτερη περιστροφή R και μετατόπιση t ώστε R·A + t ≈ B (ελάχιστα τετράγωνα)."""
    ca, cb = A.mean(0), B.mean(0)
    H = (A - ca).T @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))                 # όχι κατοπτρισμός
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, cb - R @ ca


def angle_deg(R):
    """Γωνία (μοίρες) μιας περιστροφής."""
    return np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)))


def trimmed_icp(X, tree, P, R, t, keep=0.90, tol_deg=1e-4, max_it=3000):
    """ICP σημείου προς σημείο με αποκοπή του χειρότερου (1-keep) των ζευγαριών.
    Σταματά όταν η περιστροφή μιας επανάληψης είναι < tol_deg (tol_deg=0: τρέχει
    ακριβώς max_it επαναλήψεις). Επιστρέφει R, t, επαναλήψεις, trimmed RMS."""
    n_keep = int(keep * len(X))
    it = 0
    for it in range(1, max_it + 1):
        Y = X @ R.T + t
        d, idx = tree.query(Y)
        sel = np.argpartition(d, n_keep - 1)[:n_keep]
        dR, dt = kabsch(Y[sel], P[idx[sel]])
        R, t = dR @ R, dR @ t + dt
        if tol_deg > 0 and angle_deg(dR) < tol_deg:
            break
    Y = X @ R.T + t
    d, _ = tree.query(Y)
    d = np.sort(d)[:n_keep]
    return R, t, it, float(np.sqrt(np.mean(d ** 2)))


def subsample(X, n, seed):
    if len(X) <= n:
        return X
    return X[np.random.default_rng(seed).choice(len(X), n, replace=False)]


# ─────────────────────── 2. αρχική θέση ───────────────────────────

def pca_axes(V):
    w, E = np.linalg.eigh(np.cov((V - V.mean(0)).T))
    return E[:, np.argsort(w)[::-1]]                       # στήλες: μεγάλος -> μικρός


def init_pca(X, P, tree):
    """Ευθυγράμμιση κύριων αξόνων. Δοκιμάζει τους 4 συνδυασμούς προσήμων που
    δίνουν περιστροφή (όχι κατοπτρισμό) και κρατά τη μικρότερη μέση απόσταση."""
    Ax, Ap = pca_axes(X), pca_axes(P)
    cx, cp = X.mean(0), P.mean(0)
    best = None
    for s in ([1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]):
        R = Ap @ np.diag(s) @ Ax.T
        if np.linalg.det(R) < 0:
            R = Ap @ np.diag(-np.asarray(s)) @ Ax.T
        t = cp - R @ cx
        md = tree.query(X @ R.T + t)[0].mean()
        if best is None or md < best[2]:
            best = (R, t, md)
    return best[0], best[1]


def init_random(X, P, tree, n_starts, its, seed):
    """n_starts τυχαίες περιστροφές, ομοιόμορφα στον χώρο των περιστροφών,
    με κέντρο πάνω σε κέντρο. Από την καθεμία, its επαναλήψεις ICP.
    Επιστρέφει όλες τις λύσεις ταξινομημένες κατά trimmed RMS."""
    cx, cp = X.mean(0), P.mean(0)
    out = []
    for R0 in Rotation.random(n_starts, random_state=seed).as_matrix():
        R, t, _, rms = trimmed_icp(X, tree, P, R0, cp - R0 @ cx, tol_deg=0, max_it=its)
        out.append((rms, R, t))
    out.sort(key=lambda z: z[0])
    return out


# ─────────────────────── 5. αποστάσεις ────────────────────────────

def vertex_normals(V, F):
    """Κανονικό κορυφής = άθροισμα κανονικών των γειτονικών τριγώνων,
    σταθμισμένο με το εμβαδόν τους, προσανατολισμένο προς τα έξω."""
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n = np.zeros_like(V)
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    if np.mean(np.einsum("ij,ij->i", V - V.mean(0), n)) < 0:
        n = -n
    return n


def signed_distance(Z, P, N, tree, k=10):
    """Για κάθε σημείο Z: απόσταση από τα εφαπτόμενα επίπεδα των k πλησιέστερων
    κορυφών της αναφοράς, μέσος όρος σταθμισμένος με 1/απόσταση. + έξω, − μέσα."""
    dv, j = tree.query(Z, k=k)
    w = 1.0 / (dv + 1e-6)
    w /= w.sum(1, keepdims=True)
    dp = np.einsum("ijk,ijk->ij", Z[:, None, :] - P[j], N[j])
    return (dp * w).sum(1)


def stats(d):
    a = np.abs(d)
    return dict(n=int(len(d)), bias=float(d.mean()), rms=float(np.sqrt(np.mean(d ** 2))),
                sd=float(d.std()), mean_abs=float(a.mean()), median_abs=float(np.median(a)),
                p95=float(np.percentile(a, 95)), max_abs=float(a.max()),
                lt010=float(np.mean(a < 0.10)), lt020=float(np.mean(a < 0.20)),
                lt050=float(np.mean(a < 0.50)))


def rim_distance(Z, P, F):
    """Απόσταση κάθε σημείου Z από το πλησιέστερο χείλος οπής της αναφοράς
    (ακμές που ανήκουν σε ένα μόνο τρίγωνο)."""
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    u, c = np.unique(e, axis=0, return_counts=True)
    be = u[c == 1]
    if len(be) == 0:
        return np.full(len(Z), np.inf), 0
    s = np.linspace(0, 1, 11)[:, None, None]
    samp = (P[be[:, 0]] * (1 - s) + P[be[:, 1]] * s).reshape(-1, 3)
    return cKDTree(samp).query(Z)[0], len(be)


# ─────────────────────────── κύριο ────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--photo", required=True, help="φωτογραμμετρικό OBJ σε μονάδες Meshroom")
    ap.add_argument("--ref", required=True, help="OBJ του σαρωτή σε mm")
    ap.add_argument("--caliper", type=float, required=True, help="W_max με παχύμετρο (mm)")
    ap.add_argument("--caliper-unc", type=float, default=0.03)
    ap.add_argument("--init", choices=["pca", "random"], default="pca")
    ap.add_argument("--starts", type=int, default=200)
    ap.add_argument("--start-its", type=int, default=60)
    ap.add_argument("--sub", type=int, default=30000, help="κορυφές υποδείγματος για το ICP")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--compare", help="πίνακας 4x4 της διπλωματικής, για σύγκριση")
    ap.add_argument("--sweep", type=float, default=0.006, help="εύρος σάρωσης κλίμακας (±, σχετικό)")
    ap.add_argument("--sweep-n", type=int, default=13)
    ap.add_argument("--hausdorff", action="store_true")
    a = ap.parse_args()
    T0 = time.time()
    res = {"name": a.name}

    def log(*x):
        print(f"[{time.time() - T0:7.1f}s]", *x, flush=True)

    Xn, Fx = load_obj(a.photo)
    P, Fp = load_obj(a.ref)
    log(f"{a.name}: φωτογραμμετρία {len(Xn)} κορυφές / {len(Fx)} τρίγωνα, σαρωτής {len(P)} / {len(Fp)}")

    # 1. κλίμακα
    Wn, _ = max_width(Xn)
    s = a.caliper / Wn
    s_unc = s * a.caliper_unc / a.caliper
    X = Xn * s
    res["scale"] = dict(W_mesh_units=Wn, caliper=a.caliper, s=s, s_unc=s_unc)
    log(f"1. W_max πλέγματος = {Wn:.6f} μονάδες -> s = {s:.4f} ± {s_unc:.4f} mm/μονάδα")

    tree = cKDTree(P)
    Xs = subsample(X, a.sub, a.seed)

    # 2. αρχική θέση
    if a.init == "pca":
        R, t = init_pca(Xs, P, tree)
        cands = [(None, R, t)]
        log("2. αρχική θέση με PCA (4 συνδυασμοί προσήμων)")
    else:
        sols = init_random(Xs, P, tree, a.starts, a.start_its, a.seed)
        rr = np.array([z[0] for z in sols])
        res["random_starts"] = dict(n=a.starts, its=a.start_its, best=float(rr[0]),
                                    n_below_0p4=int(np.sum(rr < 0.4)),
                                    quartiles=[float(q) for q in np.percentile(rr, [25, 50, 75])])
        log(f"2. {a.starts} αφετηρίες x {a.start_its} επαναλ.: καλύτερο trimmed RMS {rr[0]:.3f} mm, "
            f"κάτω από 0,4 mm: {np.sum(rr < 0.4)}, διάμεσος {np.median(rr):.3f}")
        cands = sols[:3]

    # 3. ICP μέχρι σύγκλιση (υπόδειγμα), μετά εκλέπτυνση με όλες τις κορυφές
    conv = []
    for _, R0, t0 in cands:
        R1, t1, n1, r1 = trimmed_icp(Xs, tree, P, R0, t0)
        conv.append((r1, R1, t1, n1))
    conv.sort(key=lambda z: z[0])
    if len(conv) > 1:
        spread = max(angle_deg(c[1] @ conv[0][1].T) for c in conv)
        log(f"3. οι {len(conv)} καλύτερες αφετηρίες συγκλίνουν: max διαφορά {spread:.3f}°")
        res["start_spread_deg"] = spread
    _, R1, t1, n1 = conv[0]
    R, t, n2, rfull = trimmed_icp(X, tree, P, R1, t1)
    res["icp"] = dict(its_sub=n1, its_full=n2, trimmed_rms=rfull)
    log(f"3. ICP: {n1} επαναλ. (υπόδειγμα {len(Xs)}) + {n2} (όλες), trimmed RMS {rfull:.4f} mm")

    # 4. έλεγχος μοναδικότητας
    rng = np.random.default_rng(a.seed + 7)
    c = (X @ R.T + t).mean(0)
    uniq = []
    for k in range(3):
        ax = rng.normal(size=3)
        Rp = Rotation.from_rotvec(np.radians(15) * ax / np.linalg.norm(ax)).as_matrix()
        Rk, tk = Rp @ R, Rp @ (t - c) + c
        Rk, tk, nk, _ = trimmed_icp(Xs, tree, P, Rk, tk)
        Rk, tk, mk, _ = trimmed_icp(X, tree, P, Rk, tk)
        dang = angle_deg(Rk @ R.T)
        dmm = float(np.sqrt(np.mean(np.sum((X @ Rk.T + tk - (X @ R.T + t)) ** 2, 1))))
        uniq.append(dict(its=nk + mk, dangle_deg=dang, dvert_rms_mm=dmm))
        log(f"4. διαταραχή {k + 1}: {nk + mk} επαναλ., διαφορά {dang:.4f}° / {dmm:.4f} mm")
    res["uniqueness"] = uniq
    res["uniqueness_ok"] = bool(max(u["dangle_deg"] for u in uniq) < 0.1)

    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, t
    np.savetxt(f"{a.name}_transform_4x4_new.txt", M, fmt="%.9f")
    if a.compare:
        Mo = np.loadtxt(a.compare)
        Zo = X @ Mo[:3, :3].T + Mo[:3, 3]
        dang = angle_deg(R @ Mo[:3, :3].T)
        dmm = float(np.sqrt(np.mean(np.sum((X @ R.T + t - Zo) ** 2, 1))))
        res["vs_thesis_matrix"] = dict(dangle_deg=dang, dvert_rms_mm=dmm)
        log(f"   σύγκριση με τον πίνακα της διπλωματικής: {dang:.4f}° / {dmm:.4f} mm")

    # 5. αποστάσεις και στατιστικά
    Z = X @ R.T + t
    N = vertex_normals(P, Fp)
    d = signed_distance(Z, P, N, tree)
    res["metrics_plane"] = stats(d)
    dn = tree.query(Z)[0]
    res["rms_nearest_vertex"] = float(np.sqrt(np.mean(dn ** 2)))
    m = res["metrics_plane"]
    log(f"5. b = {m['bias']:+.4f}  RMS = {m['rms']:.4f}  σ = {m['sd']:.4f}  διάμ.|d| = {m['median_abs']:.4f}  "
        f"p95 = {m['p95']:.3f}  <0,1/0,2/0,5: {100*m['lt010']:.1f}/{100*m['lt020']:.1f}/{100*m['lt050']:.1f} %  "
        f"RMS/W = {100*m['rms']/a.caliper:.2f} %")
    log(f"   RMS προς πλησιέστερη κορυφή = {res['rms_nearest_vertex']:.4f} mm")

    rd, nbe = rim_distance(Z, P, Fp)
    holes = []
    for thr in (0.0, 1.0, 1.5, 2.0, 3.0):
        keep = rd > thr
        st = stats(d[keep])
        st["thr"] = thr
        st["frac"] = float(keep.mean())
        holes.append(st)
        log(f"   οπές, αποκλεισμός {thr:.1f} mm: {keep.sum()} κορυφές ({100*keep.mean():.1f} %), "
            f"b {st['bias']:+.4f}, RMS {st['rms']:.4f}, p95 {st['p95']:.3f}, |d|<0,2 {100*st['lt020']:.1f} %")
    res["holes"] = dict(boundary_edges=nbe, table=holes)

    if a.hausdorff:
        import trimesh
        mP = trimesh.Trimesh(P, Fp, process=False)
        mZ = trimesh.Trimesh(Z, Fx, process=False)

        def c2m(src, dst):
            pq, out = trimesh.proximity.ProximityQuery(dst), []
            for i in range(0, len(src), 4000):
                _, dd, _ = pq.on_surface(src[i:i + 4000])
                out.append(dd)
            return np.concatenate(out)
        h1, h2 = c2m(Z, mP).max(), c2m(P, mZ).max()
        res["hausdorff"] = dict(photo_to_ref=float(h1), ref_to_photo=float(h2), sym=float(max(h1, h2)))
        log(f"   Hausdorff: φωτ.->σαρ. {h1:.3f}, σαρ.->φωτ. {h2:.3f}, συμμετρική {max(h1, h2):.3f} mm")

    # 6. σάρωση κλίμακας
    sweep = []
    Rk, tk, s_prev = R, t, s
    Xs0 = subsample(Xn, a.sub, a.seed)
    cXn = Xn.mean(0)
    for f in np.linspace(1 - a.sweep, 1 + a.sweep, a.sweep_n):
        sk = s * f
        Xk, Xsk = Xn * sk, Xs0 * sk
        tk = tk + Rk @ (cXn * (s_prev - sk))     # κρατά το κέντρο βάρους στη θέση του
        s_prev = sk
        Rk, tk, _, _ = trimmed_icp(Xsk, tree, P, Rk, tk)
        Rk, tk, _, _ = trimmed_icp(Xk, tree, P, Rk, tk)
        dk = signed_distance(Xk @ Rk.T + tk, P, N, tree)
        sweep.append((sk, float(dk.mean()), float(np.sqrt(np.mean(dk ** 2)))))
        log(f"6. s = {sk:.3f} (W {sk*Wn:.2f} mm): b {dk.mean():+.4f}, RMS {np.sqrt(np.mean(dk**2)):.4f}")
    sw = np.array(sweep)
    s0 = float(np.interp(0.0, sw[:, 1], sw[:, 0]))                  # μηδενική μεροληψία
    cpar = np.polyfit(sw[:, 0], sw[:, 2] ** 2, 2)                  # ελάχιστο RMS (παραβολή στο RMS²)
    smin = float(-cpar[1] / (2 * cpar[0]))
    res["sweep"] = dict(points=sweep, s_zero_bias=s0, W_zero_bias=s0 * Wn,
                        s_min_rms=smin, W_min_rms=smin * Wn,
                        rms_min=float(np.sqrt(np.polyval(cpar, smin))))
    log(f"6. μηδενική μεροληψία: s = {s0:.3f} (W {s0*Wn:.2f} mm, {100*(s0/s-1):+.3f} %), "
        f"ελάχιστο RMS: s = {smin:.3f} (W {smin*Wn:.2f} mm, {100*(smin/s-1):+.3f} %)")

    # 7. W_max του σαρωτή και ισότιμη αποκοπή
    Wp, up = max_width(P)
    _, ux = max_width(Z)
    trim = []
    for n in (0, 5, 10, 20, 50):
        wz, wp = trimmed_width(Z, ux, n), trimmed_width(P, up, n)
        trim.append((n, float(wz), float(wp), float(wp - wz)))
        log(f"7. αποκοπή {n:2d}: φωτογρ. {wz:.3f}, σαρωτής {wp:.3f}, διαφορά {wp - wz:+.3f} mm")
    res["ref_width"] = dict(W=Wp, rel=float(Wp / a.caliper - 1), trimming=trim)
    log(f"7. W_max σαρωτή = {Wp:.3f} mm ({100*(Wp/a.caliper-1):+.2f} % από το παχύμετρο)")

    with open(f"{a.name}_apotelesmata.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1,
                  default=lambda o: o.tolist() if hasattr(o, "tolist") else o)
    log(f"τέλος. αποθηκεύτηκαν {a.name}_transform_4x4_new.txt και {a.name}_apotelesmata.json")


if __name__ == "__main__":
    main()
