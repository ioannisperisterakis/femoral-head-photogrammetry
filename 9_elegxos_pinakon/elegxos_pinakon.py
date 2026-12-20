# -*- coding: utf-8 -*-
"""
elegxos_pinakon.py — ξαναϋπολογίζει από τα αρχικά δεδομένα τους πίνακες της διπλωματικής που
δεν τους βγάζει ήδη άλλο script (Κεφ. 3 και 4.1–4.8), για να φαίνεται από πού έρχεται κάθε νούμερο.
Γράφτηκε για τον έλεγχο των πινάκων, μετά την ανάλυση.

Δεδομένα (ορίσματα με όνομα):
  --st5-photo/--st3-photo   φωτογραμμετρικά OBJ (μονάδες Meshroom)
  --st5-ref/--st3-ref       OBJ του Raptor (mm)
  --st5-sfm/--st3-sfm       cameras.sfm του StructureFromMotion
  --st5-ih/--st3-ih         intrinsics_history.csv του StructureFromMotion
  --st5-log/--st3-log       log του StructureFromMotion
  --st5-mg/--st3-mg         αρχείο έργου Meshroom (.mg)
Οι ενδείξεις του παχυμέτρου είναι μετρήσεις του συγγραφέα και γράφονται εδώ ως δεδομένα.
"""
import argparse, json, os, re, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "5_analysi_sygkrisis"))
from analysi_sygkrisis import load_obj, max_width

CALIPER = {"st5": [60.43, 60.45, 60.46, 60.52, 60.55, 60.66, 60.67, 60.81, 60.82, 60.82, 60.83],
           "st3": [61.90, 61.95, 61.97, 61.98, 61.98, 62.00, 62.01, 62.01, 62.04, 62.05]}
RINGS = {"st5": {"upper": [("U_high", 30), ("U_eq", 23), ("U_low", 27)],
                 "lower": [("L_low", 31), ("L_eq", 32), ("L_high", 28), ("L_higher", 31)]},
         "st3": {"upper": [("U_low", 32), ("U_eq", 24), ("U_high", 30)],
                 "lower": [("L_high", 32), ("L_higher", 22), ("L_eq", 23), ("L_low", 28)]}}
CROP = {"st5": dict(rect=(1116, 2537, 5121, 7062), scale=0.85, L="width"),
        "st3": dict(rect=(1797, 1651, 5077, 5641), scale=1.00, L="diag")}
FRAME = (6048, 8064)


def topology(V, F):
    """Τοπολογία όπως στον Πίν. 4.7: οι κορυφές με ίδιες ακριβώς συντεταγμένες ενώνονται (το OBJ του
    Raptor έχει 1 και 5 διπλές), όλα τα τρίγωνα κρατιούνται, η διάμεση ακμή μετράει κάθε ακμή κάθε
    τριγώνου (half-edges). Έτσι αναπαράγονται ακριβώς V, E, F, οπές, μη πολλαπλές ακμές και χ."""
    Lh = np.linalg.norm(V[np.r_[F[:, 0], F[:, 1], F[:, 2]]] - V[np.r_[F[:, 1], F[:, 2], F[:, 0]]], axis=1)
    V, inv = np.unique(V, axis=0, return_inverse=True)
    F = inv.ravel()[F]
    E = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1)
    ue, cnt = np.unique(E, axis=0, return_counts=True)
    bnd = ue[cnt == 1]
    # συνεκτικές συνιστώσες (union-find στις ακμές)
    par = np.arange(len(V))
    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    for a, b in ue:
        ra, rb = find(a), find(b)
        if ra != rb: par[max(ra, rb)] = min(ra, rb)
    comps = len({find(v) for v in np.unique(F)})
    # βρόχοι συνόρου = οπές
    loops = 0
    if len(bnd):
        p2 = np.arange(len(V))
        def f2(a):
            while p2[a] != a:
                p2[a] = p2[p2[a]]; a = p2[a]
            return a
        for a, b in bnd:
            ra, rb = f2(a), f2(b)
            if ra != rb: p2[max(ra, rb)] = min(ra, rb)
        loops = len({f2(v) for v in np.unique(bnd)})
    Vn, En, Fn = len(np.unique(F)), len(ue), len(F)
    chi = Vn - En + Fn
    L = Lh
    genus = (2 - chi) // 2 if len(bnd) == 0 else None
    return dict(V=Vn, E=En, F=Fn, boundary_edges=int(len(bnd)), holes=loops, nonmanifold=int((cnt > 2).sum()),
                components=comps, chi=int(chi), genus=genus, median_edge=float(np.median(L)))


def sfm_tables(name, sfm_path, ih_path, log_path):
    d = json.load(open(sfm_path))
    posed = {p["poseId"] for p in d["poses"]}
    out = dict(images=len(d["views"]), posed=sum(v["poseId"] in posed for v in d["views"]))
    # ανά δακτύλιο
    per = []
    for folder, rings in RINGS[name].items():
        vs = sorted([v for v in d["views"] if folder in v["path"].lower()], key=lambda v: os.path.basename(v["path"]).lower())
        i = 0
        for rn, n in rings:
            sub = vs[i:i + n]; i += n
            per.append((rn, n, sum(v["poseId"] not in posed for v in sub)))
    out["per_ring"] = per
    # RMSE και landmarks από το log
    log = open(log_path, errors="ignore").read()
    out["log_rmse"] = float(re.findall(r"residual RMSE:\s*([\d.]+)", log)[-1])
    out["log_landmarks"] = int(re.findall(r"# landmarks:\s*(\d+)", log)[-1])
    # εστιακή: αρχική και τελική ανά ομάδα (intrinsics_history.csv), άνω όριο = αρχική + 0,2·max(w, h)
    rows = [l.strip().split(";") for l in open(ih_path) if l.strip()]
    first = [float(x) for x in rows[2] if x not in ("",)][1::3]
    last = [float(x) for x in rows[-1] if x not in ("",)][1::3]
    it = d["intrinsics"]
    w, h = int(it[0]["width"]), int(it[0]["height"])
    out["focal_initial"] = first; out["focal_final"] = last
    out["focal_upper_bound"] = [f + 0.2 * max(w, h) for f in first]
    out["focal_diff_pct"] = 100 * abs(last[0] - last[1]) / min(last)
    out["principal_point"] = [[float(x) for x in i["principalPoint"]] for i in it]
    out["pp_bound"] = [0.05 * w, 0.05 * h]
    return out


def crop_table(name):
    c = CROP[name]; x0, y0, x1, y1 = c["rect"]; s = c["scale"]
    cw, ch = x1 - x0 + 1, y1 - y0 + 1
    fw, fh = round(cw * s), round(ch * s)
    k_w = s * FRAME[0] / fw
    k_d = s * np.hypot(*FRAME) / np.hypot(fw, fh)
    k = k_w if c["L"] == "width" else k_d
    pp = (-((x0 + x1) / 2 - (FRAME[0] - 1) / 2) * s, -((y0 + y1) / 2 - (FRAME[1] - 1) / 2) * s)
    return dict(size=(fw, fh), MP=fw * fh / 1e6, factor=k, focal_mm=6.86 * k, f35=round(24 * k),
                f35_correct=round(24 * k_d), pp_shift=pp, pp_limit=(0.05 * fw, 0.05 * fh))


def caliper_table(name, Wmesh):
    r = np.array(CALIPER[name]); top = r.max()
    cluster = r[r >= top - 0.02]; rest = r[r < top - 0.02]
    s = top / Wmesh
    return dict(n=len(r), mean=r.mean(), sd=r.std(ddof=1), cluster=(cluster.min(), cluster.max(), len(cluster)),
                rest_mean=rest.mean(), estimate=top, scale=s, scale_unc=s * 0.03 / top)


def mg_params(path):
    g = json.load(open(path))["graph"]
    pick = {"FeatureExtraction_1": ["describerTypes", "describerPreset", "maxThreads", "masksFolder"],
            "ImageMatching_1": ["method", "minNbImages"],
            "FeatureMatching_1": ["minRequired2DMotion"],
            "StructureFromMotion_1": ["localizerEstimator", "observationConstraint"],
            "DepthMap_1": ["downscale", "maxTCams"],
            "Meshing_1": ["maxPoints"],
            "MeshFiltering_1": ["smoothingIterations", "filterLargeTrianglesFactor"]}
    return {n: {k: g[n]["inputs"].get(k, "(προεπιλογή)") for k in ks} for n, ks in pick.items() if n in g}


def main():
    ap = argparse.ArgumentParser()
    for sp in ("st5", "st3"):
        for k in ("photo", "ref", "sfm", "ih", "log", "mg"):
            ap.add_argument(f"--{sp}-{k}", required=True)
    a = vars(ap.parse_args())
    res = {}
    for sp in ("st5", "st3"):
        g = lambda k: a[f"{sp}_{k}"]
        Vp, Fp = load_obj(g("photo")); Vr, Fr = load_obj(g("ref"))
        Wn = max_width(Vp)[0]
        cal = caliper_table(sp, Wn)
        tp = topology(Vp * cal["scale"], Fp); tr = topology(Vr, Fr)
        Wr = max_width(Vr)[0]
        r = dict(caliper=cal, topo_photo=tp, topo_ref=tr, W_ref=Wr, ref_vs_caliper_pct=100 * (Wr / cal["estimate"] - 1),
                 sfm=sfm_tables(sp, g("sfm"), g("ih"), g("log")), crop=crop_table(sp), mg=mg_params(g("mg")))
        res[sp] = r
        print(f"\n══════ {sp} ══════")
        print(f"Πίν. 4.8 παχύμετρο: n={cal['n']}, μέση {cal['mean']:.2f}, σ {cal['sd']:.2f}, συστάδα κορυφής "
              f"{cal['cluster'][0]:.2f}–{cal['cluster'][1]:.2f} ({cal['cluster'][2]}), λοιπές {cal['rest_mean']:.2f}, "
              f"εκτιμητής {cal['estimate']:.2f} ± 0,03, s = {cal['scale']:.3f} ± {cal['scale_unc']:.3f}")
        for lab, t in (("φωτογρ.", tp), ("Raptor", tr)):
            print(f"Πίν. 4.7 / 3.1 {lab}: V {t['V']}, E {t['E']}, F {t['F']}, συνοριακές {t['boundary_edges']} "
                  f"({t['holes']} οπές), μη πολλαπλές {t['nonmanifold']}, συνιστώσες {t['components']}, χ {t['chi']}, "
                  f"γένος {t['genus']}, διάμεση ακμή {t['median_edge']:.4f} mm")
        print(f"W_max Raptor {Wr:.3f} mm ({r['ref_vs_caliper_pct']:+.2f} % από το παχύμετρο)")
        s = r["sfm"]
        print(f"Πίν. 4.4: εικόνες {s['images']}, με θέση {s['posed']} ({100 * s['posed'] / s['images']:.1f} %), "
              f"landmarks (log) {s['log_landmarks']}, RMSE (log) {s['log_rmse']:.2f} px, "
              f"διαφορά τελικής εστιακής {s['focal_diff_pct']:.2f} %")
        print("Πίν. 3.3 / 4.5 ανά δακτύλιο (λήψεις, χωρίς θέση):", ", ".join(f"{n} {k}/{m}" for n, k, m in s["per_ring"]))
        print(f"Πίν. 4.6: αρχική εστιακή {[round(x) for x in s['focal_initial']]}, άνω όριο (αρχική + 0,2·max(w,h)) "
              f"{[round(x) for x in s['focal_upper_bound']]}, τελική {[round(x) for x in s['focal_final']]}, "
              f"κύριο σημείο {[[round(v) for v in p] for p in s['principal_point']]}, όριο ±{[round(x, 2) for x in s['pp_bound']]}")
        c = r["crop"]
        print(f"Πίν. 3.5: {c['size'][0]}×{c['size'][1]} ({c['MP']:.1f} MP), συντελεστής ×{c['factor']:.4f} "
              f"(6,86 → {c['focal_mm']:.3f} mm), ισοδύναμη 35 mm {c['f35']} (ορθή {c['f35_correct']}), "
              f"μετατόπιση κύριου σημείου ({c['pp_shift'][0]:.0f}, {c['pp_shift'][1]:.0f}), όριο ±{c['pp_limit'][0]:.0f} / ±{c['pp_limit'][1]:.0f}")
        print("Πίν. 3.6 (.mg):", json.dumps(r["mg"], ensure_ascii=False))
    json.dump(res, open("elegxos_pinakon.json", "w"), indent=1, ensure_ascii=False, default=float)


if __name__ == "__main__":
    main()
