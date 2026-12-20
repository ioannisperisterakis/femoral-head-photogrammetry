import numpy as np, trimesh
R=trimesh.load('/mnt/user-data/attachments/f47f78fd-f01e-5c75-9238-8a03330bf281/8a22d6a3-st3.obj',process=False,force='mesh')
P=trimesh.load('/mnt/user-data/outputs/st3_photogrammetry_mm.obj',process=False,force='mesh')
T=np.loadtxt('/mnt/user-data/outputs/st3_transform_4x4.txt')
print('R',len(R.vertices),R.bounds.round(2).tolist()); print('P',len(P.vertices),P.bounds.round(2).tolist())
Pt=P.copy(); Pt.apply_transform(T); print('P·T',Pt.bounds.round(2).tolist())
for nm,M in [('P',P),('P·T',Pt)]:
    sub=M.vertices[::50]
    _,d,_=trimesh.proximity.closest_point(R,sub); print(nm,'median dist to Raptor (subsample)',np.median(d))
