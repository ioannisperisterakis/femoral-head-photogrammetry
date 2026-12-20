import numpy as np, pickle, glob
from lm import load_case
from scipy.spatial.transform import Rotation as Rot
cfg={'st5':('res_st5.pkl',151.4763,'/mnt/user-data/uploads/photogrammetry_st5_iphone/test-1/MeshroomCache/StructureFromMotion/*/cameras.sfm',None,0.85),
     'st3':('res_st3.pkl',178.1477,'/mnt/user-data/uploads/photogrammetry st3_iphone/MeshroomCache/StructureFromMotion/*/cameras.sfm','/tmp/abcdump/out3/_mvgRoot_mvgCloud_mvgPointCloud_particleShape1_.geom_',1.0)}
for sp,(pkl,S,sfm,O,sc) in cfg.items():
    case=load_case(sfm,O); res=pickle.load(open(pkl,'rb'))
    for key in ('M0','A_free_2groups'):
        r=res[key]; cam=case['cam']; pidx=case['pidx']
        # solve() returns R folded (world->cam) and C
        R=r['R']; C=r['C']; X=r['X']
        z=np.einsum('nij,nj->ni',R[cam],X[pidx]-C[cam])[:,2]
        # scale: align this solution to M0 metric -> use ratio of point-cloud RMS radius
        X0=res['M0']['X']; s=np.sqrt(((X0-X0.mean(0))**2).sum(1).mean()/((X-X.mean(0))**2).sum(1).mean())
        f=r['K'][(np.zeros(2,int) if r['K'].shape[0]==1 else np.arange(2))[case['grp'][cam]],0]
        g=z*s*S/f
        print(f"{sp} {key:16s} f={np.round(r['K'][:,0]).tolist()}  depth median {np.median(z*s*S):6.1f} mm  GSD median {np.median(g):.4f} mm/px  P5–P95 {np.percentile(g,5):.4f}–{np.percentile(g,95):.4f}  (σε πλήρη ανάλυση iPhone: {np.median(g)*sc:.4f})")
