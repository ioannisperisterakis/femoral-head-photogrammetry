import numpy as np, pickle, sys
from scipy.spatial import cKDTree
from load import load
import glob
S_MM=151.4763
res=pickle.load(open(sys.argv[1],'rb'))
D=load(glob.glob('/mnt/user-data/uploads/photogrammetry_st5_iphone/test-1/MeshroomCache/StructureFromMotion/*/cameras.sfm')[0])
tl=np.bincount(D['pidx'],minlength=len(D['P']))
B=np.load('meshB.npy'); ref=res['M0']; X0=ref['X']
d,_=cKDTree(B).query(X0*np.array([1,-1,-1])); 
def umeyama(A,Bp):
    ma,mb=A.mean(0),Bp.mean(0); Ac,Bc=A-ma,Bp-mb
    U,Sg,Vt=np.linalg.svd(Bc.T@Ac/len(A)); Dg=np.diag([1,1,np.sign(np.linalg.det(U@Vt))])
    R=U@Dg@Vt; s=np.trace(np.diag(Sg)@Dg)/(Ac**2).sum(1).mean(); t=mb-s*R@ma; return s,R,t
for key in [k for k in res if k!='M0']:
  print('==',key, 'f',np.round(res[key]['K'][:,0]).tolist())
  for mint in (2,4,8):
    good=(d*S_MM<1.0)&(tl>=mint)
    Y0=X0[good]; Y=res[key]['X'][good]; s,R,t=umeyama(Y,Y0); Ya=(s*(R@Y.T)).T+t
    v=(Ya-Y0)*S_MM; dd=np.linalg.norm(v,axis=1)
    # systematic part: average displacement vector within 3 mm neighbourhood
    tree=cKDTree(Y0*S_MM); nb=tree.query_ball_point(Y0*S_MM,3.0)
    vs=np.array([v[n].mean(0) for n in nb]); ds=np.linalg.norm(vs,axis=1)
    # normal component of smoothed field (towards/away from surface) using mesh normals approx: radial from centroid
    print(f"  track>={mint:2d} n={good.sum():6d}  raw RMS {np.sqrt((dd**2).mean()):.3f} P95 {np.percentile(dd,95):.3f}  | smoothed(3mm) RMS {np.sqrt((ds**2).mean()):.3f} P95 {np.percentile(ds,95):.3f} max {ds.max():.3f} mm")
