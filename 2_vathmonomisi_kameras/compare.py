import numpy as np, pickle, sys
from scipy.spatial import cKDTree
S_MM=151.4763
res=pickle.load(open(sys.argv[1],'rb'))
B=np.load('meshB.npy')
ref=res['M0']; X0=ref['X']
# bone points: original points (raw frame = flipped back) within 1 mm of the Meshroom mesh
d,_=cKDTree(B).query(X0*np.array([1,-1,-1])); good=d*S_MM<1.0
print('points used',good.sum(),'/',len(good))
def umeyama(A,Bp):  # find s,R,t: Bp ~ s R A + t
    ma,mb=A.mean(0),Bp.mean(0); Ac,Bc=A-ma,Bp-mb
    U,Sg,Vt=np.linalg.svd(Bc.T@Ac/len(A)); Dg=np.diag([1,1,np.sign(np.linalg.det(U@Vt))])
    R=U@Dg@Vt; s=np.trace(np.diag(Sg)@Dg)/(Ac**2).sum(1).mean(); t=mb-s*R@ma; return s,R,t
Y0=X0[good]; c0=Y0.mean(0); ev,V=np.linalg.eigh(np.cov((Y0-c0).T)); V=V[:,::-1]
def ext(Y): q=(Y-c0)@V; return np.percentile(q,99.5,0)-np.percentile(q,0.5,0)
e0=ext(Y0)
camd0=np.median(np.linalg.norm(ref['C']-c0,axis=1))*S_MM
print(f"{'σενάριο':28s} {'RMSE px':>8s} {'f (px)':>16s} {'RMS μετ. mm':>11s} {'P95':>6s} {'max':>6s}  {'Δέκταση % (άξ.1/2/3)':>22s} {'απόστ. κάμ. mm':>14s}")
for k,s_ in res.items():
    Y=s_['X'][good]; s,R,t=umeyama(Y,Y0); Ya=(s*(R@Y.T)).T+t
    dd=np.linalg.norm(Ya-Y0,axis=1)*S_MM
    de=(ext(Ya)/e0-1)*100
    camd=np.median(np.linalg.norm((s*(R@s_['C'].T)).T+t-c0,axis=1))*S_MM
    print(f"{k:28s} {s_['rmse']:8.4f} {str(np.round(s_['K'][:,0]).astype(int).tolist()):>16s} {np.sqrt((dd**2).mean()):11.4f} {np.percentile(dd,95):6.3f} {dd.max():6.3f}  {np.round(de,3).tolist()!s:>22s} {camd:14.1f}")
    print(f"{'':28s} pp {np.round(s_['K'][:,1:3],1).tolist()}  k {np.round(s_['K'][:,3:],3).tolist()}")
