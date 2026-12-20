import numpy as np, trimesh
from scipy.spatial import cKDTree
R=trimesh.load('/mnt/user-data/attachments/f47f78fd-f01e-5c75-9238-8a03330bf281/e7bb47a5-st5.obj',process=False,force='mesh')
P=trimesh.load('/mnt/user-data/outputs/st5_photogrammetry_mm.obj',process=False,force='mesh')
P.apply_transform(np.loadtxt('/mnt/user-data/outputs/st5_transform_4x4.txt'))
d=np.load('dPR5.npy')
# Raptor boundary (hole rims)
e=np.sort(R.edges,1); u,c=np.unique(e,axis=0,return_counts=True); be=u[c==1]
bv=np.unique(be); print('Raptor boundary edges',len(be),'boundary vertices',len(bv))
# group boundary loops roughly
bp=R.vertices[bv]
# sample along boundary edges
t=np.linspace(0,1,11)[:,None,None]; seg=R.vertices[be]; samp=(seg[:,0]*(1-t)+seg[:,1]*t).reshape(-1,3)
tb=cKDTree(samp); db,_=tb.query(P.vertices)
for thr in (1,2,3):
    m=db>thr
    print(f'excluding P vertices within {thr} mm of a Raptor hole rim: n_excl={np.sum(~m)}  max|d|={np.abs(d[m]).max():.3f}  RMS={np.sqrt((d[m]**2).mean()):.3f}')
i=np.argmax(np.abs(d)); print('max point d=%.3f, distance to Raptor rim %.2f mm'%(d[i],db[i]))
for q in (99,99.9,99.99): print('P%.2f |d| = %.3f'%(q,np.percentile(np.abs(d),q)))
big=np.abs(d)>1.6; print('vertices with |d|>1.6:',big.sum(),' of which within 3 mm of rim:',np.sum(big&(db<3)))
hole=(db-np.abs(d))<0.02   # nearest Raptor point is (practically) on a hole rim -> vertex lies over a hole
print('vertices whose nearest Raptor point is on a hole rim:',hole.sum(), f'({hole.mean()*100:.2f}%)')
m=~hole
print(f'valid region: max|d|={np.abs(d[m]).max():.3f} min={d[m].min():.3f} max={d[m].max():.3f} RMS={np.sqrt((d[m]**2).mean()):.3f} mean={d[m].mean():.3f}  P99.9={np.percentile(np.abs(d[m]),99.9):.3f}')
dRP=np.load('dRP5.npy'); print(f'Raptor->photo max|d|={np.abs(dRP).max():.3f}  => Hausdorff on valid region = {max(np.abs(d[m]).max(),np.abs(dRP).max()):.3f}')
print('hole-region |d| max',np.abs(d[hole]).max())
