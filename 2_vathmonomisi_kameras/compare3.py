import numpy as np, pickle, sys, glob
from scipy.spatial import cKDTree
from load import load
cfg={'st5':dict(pkl='res_st5.pkl',mesh='meshB.npy',S=151.4763,sfm='/mnt/user-data/uploads/photogrammetry_st5_iphone/test-1/MeshroomCache/StructureFromMotion/*/cameras.sfm',O='/tmp/abcdump/out/_mvgRoot_mvgCloud_mvgPointCloud_particleShape1_.geom_'),
     'st3':dict(pkl='res_st3.pkl',mesh='meshB3.npy',S=178.1477,sfm='/mnt/user-data/uploads/photogrammetry st3_iphone/MeshroomCache/StructureFromMotion/*/cameras.sfm',O='/tmp/abcdump/out3/_mvgRoot_mvgCloud_mvgPointCloud_particleShape1_.geom_')}
c=cfg[sys.argv[1]]; S_MM=c['S']
res=pickle.load(open(c['pkl'],'rb')); D=load(glob.glob(c['sfm'])[0],c['O'])
tl=np.bincount(D['pidx'],minlength=len(D['P'])); B=np.load(c['mesh']); X0=res['M0']['X']
d,_=cKDTree(B).query(X0*np.array([1,-1,-1])); print('frac within 1mm of mesh',np.mean(d*S_MM<1))
def umeyama(A,Bp):
    ma,mb=A.mean(0),Bp.mean(0); Ac,Bc=A-ma,Bp-mb
    U,Sg,Vt=np.linalg.svd(Bc.T@Ac/len(A)); Dg=np.diag([1,1,np.sign(np.linalg.det(U@Vt))])
    R=U@Dg@Vt; s=np.trace(np.diag(Sg)@Dg)/(Ac**2).sum(1).mean(); t=mb-s*R@ma; return s,R,t
for key in [k for k in res if k!='M0']:
  r=res[key]; print('==',key,'rmse',round(r['rmse'],4),'f',np.round(r['K'][:,0]).tolist(),'pp',np.round(r['K'][:,1:3]).tolist())
  for mint in (2,4,8):
    good=(d*S_MM<1.0)&(tl>=mint); Y0=X0[good]; Y=r['X'][good]; s,R,t=umeyama(Y,Y0); Ya=(s*(R@Y.T)).T+t
    v=(Ya-Y0)*S_MM; dd=np.linalg.norm(v,axis=1)
    tree=cKDTree(Y0*S_MM); nb=tree.query_ball_point(Y0*S_MM,3.0)
    vs=np.array([v[n].mean(0) for n in nb]); ds=np.linalg.norm(vs,axis=1)
    c0=Y0.mean(0); ev,V=np.linalg.eigh(np.cov((Y0-c0).T)); V=V[:,::-1]
    ext=lambda Y: np.percentile((Y-c0)@V,99.5,0)-np.percentile((Y-c0)@V,0.5,0)
    print(f"  track>={mint} n={good.sum():6d} raw RMS {np.sqrt((dd**2).mean()):.3f} | systematic(3mm) RMS {np.sqrt((ds**2).mean()):.3f} P95 {np.percentile(ds,95):.3f} max {ds.max():.3f} mm | Δεκτάσεις % {np.round((ext(Ya)/ext(Y0)-1)*100,3).tolist()}")
