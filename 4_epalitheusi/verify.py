import numpy as np, trimesh
from scipy.spatial import cKDTree
A='/mnt/user-data/attachments/f47f78fd-f01e-5c75-9238-8a03330bf281/'
O='/mnt/user-data/outputs/'
def vertex_normals(P,F):
    fn=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]); n=np.zeros_like(P)
    for k in range(3): np.add.at(n,F[:,k],fn)
    return n/(np.linalg.norm(n,axis=1,keepdims=True)+1e-12)
def signed_distance(Z,P,Nr,k=10):
    dv,j=cKDTree(P).query(Z,k=k); w=1/(dv+1e-6); w/=w.sum(1,keepdims=True)
    return (np.einsum('ijk,ijk->ij',Z[:,None,:]-P[j],Nr[j])*w).sum(1)
for s,ref in (('st5','e7bb47a5-st5.obj'),('st3','8a22d6a3-st3.obj')):
    R=trimesh.load(A+ref,process=False,force='mesh'); X=trimesh.load(O+f'{s}_photogrammetry_mm.obj',process=False,force='mesh')
    M=np.loadtxt(O+f'{s}_transform_4x4.txt'); Z=X.vertices@M[:3,:3].T+M[:3,3]
    P=np.asarray(R.vertices); F=np.asarray(R.faces); N=vertex_normals(P,F)
    if np.mean(np.einsum('ij,ij->i',P-P.mean(0),N))<0: N=-N
    d=signed_distance(Z,P,N)
    print(s,len(Z),'bias %.4f RMS %.4f sd %.4f'%(d.mean(),np.sqrt((d**2).mean()),d.std()))
