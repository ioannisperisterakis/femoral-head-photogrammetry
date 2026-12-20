# -*- coding: utf-8 -*-
"""
elegxos_apostaseon.py — ξαναϋπολογίζει τις στήλες των Πινάκων 4.14, 4.16, 4.17, 4.18, 4.19 και 4.24
που δεν τυπώνει το analysi_sygkrisis.py, και τα νούμερα της 4.7 για τις οπές του st5.
Γράφτηκε για τον έλεγχο των πινάκων, μετά την ανάλυση.
Χρησιμοποιεί τους πίνακες 4×4 του Παραρτήματος Β (καμία νέα ευθυγράμμιση, εκτός από τη σάρωση
κλίμακας, όπου η ευθυγράμμιση ξαναγίνεται μέχρι σύγκλιση σε κάθε σημείο).
Χρήση: python elegxos_apostaseon.py <st5_photo> <st5_ref> <st5_T> <st3_photo> <st3_ref> <st3_T>
"""
import json, os, sys
import numpy as np
from scipy.spatial import cKDTree
import trimesh
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "5_analysi_sygkrisis"))
from analysi_sygkrisis import load_obj, vertex_normals, signed_distance, rim_distance, trimmed_icp, subsample, max_width

CAL = {"st5": (60.83, 151.4763), "st3": (62.05, 178.1477)}
SWEEP3 = [177.800, 178.1477, 178.500, 178.800, 179.000, 179.200, 179.500]


def describe(d, W, signed=True):
    a = np.abs(d)
    out = dict(mean_abs=a.mean(), median_abs=np.median(a), p95=np.percentile(a, 95), rms=np.sqrt(np.mean(d ** 2)),
               lt010=100 * (a < 0.1).mean(), lt020=100 * (a < 0.2).mean(), lt050=100 * (a < 0.5).mean(),
               rms_over_W=100 * np.sqrt(np.mean(d ** 2)) / W)
    if signed:
        out.update(bias=d.mean(), sd=d.std())
    return {k: float(v) for k, v in out.items()}


def c2m(src, mesh):
    pq, out = trimesh.proximity.ProximityQuery(mesh), []
    for i in range(0, len(src), 4000):
        out.append(pq.on_surface(src[i:i + 4000])[1])
    return np.concatenate(out)


def run(name, photo, ref, Tp):
    W, s = CAL[name]
    Xn, Fx = load_obj(photo); P, Fp = load_obj(ref); T = np.loadtxt(Tp)
    R, t = T[:3, :3], T[:3, 3]
    Z = (Xn * s) @ R.T + t
    N = vertex_normals(P, Fp); tree = cKDTree(P)
    d = signed_distance(Z, P, N, tree)
    dn = tree.query(Z)[0]
    res = dict(plane=describe(d, W), nearest_vertex=describe(dn, W, signed=False))
    print(f"\n══ {name} ══")
    for k in ("plane", "nearest_vertex"):
        r = res[k]
        print(f"{k:15s} b {r.get('bias', float('nan')):+.4f} RMS {r['rms']:.3f} σ {r.get('sd', float('nan')):.3f} "
              f"μέση|d| {r['mean_abs']:.3f} διάμ. {r['median_abs']:.3f} p95 {r['p95']:.3f} "
              f"<0,1/0,2/0,5 {r['lt010']:.1f}/{r['lt020']:.1f}/{r['lt050']:.1f} % RMS/W {r['rms_over_W']:.2f} %")
    # οπές: ζώνες αποκλεισμού γύρω από τα χείλη (ίδια μέθοδος με το analysi_sygkrisis.py)
    rd, nbe = rim_distance(Z, P, Fp)
    tri = Z[Fx]; ar = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    va = np.zeros(len(Z)); [np.add.at(va, Fx[:, k], ar / 3) for k in range(3)]
    res["holes"] = []
    for thr in (0.0, 1.0, 1.5, 2.0, 3.0):
        keep = rd > thr
        r = describe(d[keep], W); r.update(thr=thr, n=int(keep.sum()), area_pct=100 * va[keep].sum() / va.sum())
        res["holes"].append(r)
        print(f"οπές {thr:.1f} mm: {r['n']} κορυφές, επιφάνεια {r['area_pct']:.1f} %, b {r['bias']:+.4f}, RMS {r['rms']:.4f}, "
              f"μέση|d| {r['mean_abs']:.3f}, p95 {r['p95']:.3f}, <0,2 {r['lt020']:.1f} %")
    near = rd <= 1.5
    worst = np.abs(d) >= np.percentile(np.abs(d), 99)
    res["near_rim_1p5"] = dict(pct_vertices=100 * near.mean(), pct_of_worst1pct=100 * near[worst].mean(),
                               mean_abs_near=float(np.abs(d[near]).mean()), mean_abs_far=float(np.abs(d[~near]).mean()))
    print("κοντά σε οπή (≤ 1,5 mm): %.1f %% των κορυφών, %.1f %% του χειρότερου 1 %%, μέση |d| %.3f έναντι %.3f" %
          tuple(res["near_rim_1p5"].values()))
    # Hausdorff σημείο προς τρίγωνο, και ποσοστό κορυφών που «κοιτάζουν» σε οπή
    mP = trimesh.Trimesh(P, Fp, process=False); mZ = trimesh.Trimesh(Z, Fx, process=False)
    dPR = c2m(Z, mP); dRP = c2m(P, mZ)
    over_hole = (rd - dPR) < 0.02          # το πλησιέστερο σημείο της αναφοράς είναι (πρακτικά) πάνω στο χείλος
    res["hausdorff"] = dict(photo_to_ref=float(dPR.max()), ref_to_photo=float(dRP.max()), sym=float(max(dPR.max(), dRP.max())),
                            pct_nearest_on_rim=float(100 * over_hole.mean()),
                            common=float(max(dPR[~over_hole].max(), dRP.max())))
    h = res["hausdorff"]
    print(f"Hausdorff: φωτ.→αναφ. {h['photo_to_ref']:.2f}, αναφ.→φωτ. {h['ref_to_photo']:.2f}, συμμετρική {h['sym']:.2f}, "
          f"κορυφές με πλησιέστερο σημείο σε χείλος {h['pct_nearest_on_rim']:.2f} %, κοινή περιοχή {h['common']:.2f}")
    # ευαισθησία στο παχύμετρο (±0,03 mm): επανευθυγράμμιση μέχρι σύγκλιση στις δύο ακραίες κλίμακες
    Wn = max_width(Xn)[0]; Xs0 = subsample(Xn, 30000, 1); cX = Xn.mean(0)
    def at_scale(sk, R0, t0, s0):
        t1 = t0 + R0 @ (cX * (s0 - sk))
        Rk, tk, _, _ = trimmed_icp(Xs0 * sk, tree, P, R0, t1)
        Rk, tk, _, _ = trimmed_icp(Xn * sk, tree, P, Rk, tk)
        dk = signed_distance((Xn * sk) @ Rk.T + tk, P, N, tree)
        return float(dk.mean()), float(np.sqrt(np.mean(dk ** 2)))
    sens = {}
    for dW in (-0.03, +0.03):
        sk = (W + dW) / Wn
        sens[f"{dW:+.2f}"] = at_scale(sk, R, t, s)
    res["caliper_sensitivity"] = sens
    print("ευαισθησία παχυμέτρου ±0,03 mm (b, RMS):", {k: (round(v[0], 4), round(v[1], 4)) for k, v in sens.items()})
    if name == "st3":
        res["sweep_table"] = []
        for sk in SWEEP3:
            b, r = at_scale(sk, R, t, s)
            res["sweep_table"].append((sk, sk * Wn, b, r))
            print(f"Πίν. 4.20: s {sk:.3f}  W {sk * Wn:.2f} mm  b {b:+.3f}  RMS {r:.3f}")
    return res


if __name__ == "__main__":
    a = sys.argv[1:]
    out = {"st5": run("st5", *a[0:3]), "st3": run("st3", *a[3:6])}
    json.dump(out, open("elegxos_apostaseon.json", "w"), indent=1, default=float)
    print("\nτέλος")
