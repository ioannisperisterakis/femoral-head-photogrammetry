import numpy as np, trimesh, sys
R=trimesh.load('/mnt/user-data/attachments/f47f78fd-f01e-5c75-9238-8a03330bf281/e7bb47a5-st5.obj',process=False,force='mesh')
P=trimesh.load('/mnt/user-data/outputs/st5_photogrammetry_mm.obj',process=False,force='mesh')
P.apply_transform(np.loadtxt('/mnt/user-data/outputs/st5_transform_4x4.txt'))
def c2m(src,dst,step=4000):
    pq=trimesh.proximity.ProximityQuery(dst); ds=[]; 
    for i in range(0,len(src),step):
        cp,d,tid=pq.on_surface(src[i:i+step])
        n=dst.face_normals[tid]; s=np.sign(np.einsum('ij,ij->i',src[i:i+step]-cp,n)); ds.append(d*np.where(s==0,1,s))
    return np.concatenate(ds)
dPR=c2m(P.vertices,R); np.save('dPR5.npy',dPR)
print('P->R signed: min %.3f max %.3f  max|d| %.3f  peak-to-peak %.3f  RMS %.3f mean %.3f'%(dPR.min(),dPR.max(),np.abs(dPR).max(),dPR.max()-dPR.min(),np.sqrt((dPR**2).mean()),dPR.mean()),flush=True)
dRP=c2m(R.vertices,P); np.save('dRP5.npy',dRP)
print('R->P signed: min %.3f max %.3f  max|d| %.3f'%(dRP.min(),dRP.max(),np.abs(dRP).max()))
print('Hausdorff (symmetric, vertex-to-surface) = %.3f'%max(np.abs(dPR).max(),np.abs(dRP).max()))
