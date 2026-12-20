import numpy as np, trimesh, time
from scipy.spatial import cKDTree
A='/mnt/user-data/attachments/f47f78fd-f01e-5c75-9238-8a03330bf281/'; O='/mnt/user-data/outputs/'
def kabsch(A,B):
    ca,cb=A.mean(0),B.mean(0); H=(A-ca).T@(B-cb); U,_,Vt=np.linalg.svd(H)
    d=np.sign(np.linalg.det(Vt.T@U.T)); R=Vt.T@np.diag([1,1,d])@U.T; return R,cb-R@ca
def angle_deg(R): return np.degrees(np.arccos(np.clip((np.trace(R)-1)/2,-1,1)))
def trimmed_icp(X,P,R,t,keep=0.90,tol_deg=1e-4,max_it=3000):
    tree=cKDTree(P)
    for it in range(1,max_it+1):
        Y=X@R.T+t; d,idx=tree.query(Y); sel=np.argsort(d)[:int(keep*len(d))]
        dR,dt=kabsch(Y[sel],P[idx[sel]]); R,t=dR@R,dR@t+dt
        if angle_deg(dR)<tol_deg: break
    return R,t,it
for s,ref in (('st5','e7bb47a5-st5.obj'),('st3','8a22d6a3-st3.obj')):
    P=np.asarray(trimesh.load(A+ref,process=False,force='mesh').vertices)
    X=np.asarray(trimesh.load(O+f'{s}_photogrammetry_mm.obj',process=False,force='mesh').vertices)
    M=np.loadtxt(O+f'{s}_transform_4x4.txt'); t0=time.time()
    R,t,it=trimmed_icp(X,P,M[:3,:3],M[:3,3])
    dR=R@M[:3,:3].T; dt=t-M[:3,3]
    print(s,'iterations',it,'extra rotation %.4f deg'%angle_deg(dR),'shift %.4f mm'%np.linalg.norm(dt),'%.0fs'%(time.time()-t0))
