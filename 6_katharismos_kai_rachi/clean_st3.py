# clean_st3.py — καθαρισμός του πλέγματος του st3 (έξοδος MeshFiltering του Meshroom)
#   1) συγχώνευση κορυφών με ακμή < 1e-6, 2) κράτημα του μεγαλύτερου συνεκτικού τμήματος,
#   3) εγγραφή μόνο γεωμετρίας (v, f) στο st3_photogrammetry_clean.obj
# Τρέχει μέσα στον φάκελο του έργου Meshroom. Διαβάζει τις συναρτήσεις load/comps από το
# mesh_stats.py του ίδιου φακέλου.
import sys,numpy as np
import os; HERE=os.path.dirname(os.path.abspath(__file__))
src=open(os.path.join(HERE,'mesh_stats.py'),encoding='utf-8').read().split("for p in sys.argv[1:]:")[0]; ns={}; exec(src,ns)
import glob
p=glob.glob('MeshroomCache/MeshFiltering/*/mesh.obj')[0]
V,F,_=ns['load'](p)
TOL=1e-6
E=np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]); L=np.linalg.norm(V[E[:,0]]-V[E[:,1]],axis=1)
short=np.unique(np.sort(E[L<TOL],axis=1),axis=0); print('edges shorter than',TOL,':',len(short), 'lengths',np.sort(np.linalg.norm(V[short[:,0]]-V[short[:,1]],axis=1))[:10])
# any non-connected near-coincident vertices? grid hash check
key=np.round(V/TOL/4).astype(np.int64); _,inv,c=np.unique(key,axis=0,return_inverse=True,return_counts=True); print('vertices sharing a 4e-6 cell:',int((c>1).sum()))
# 1) merge by distance (collapse edges < TOL)
m=np.arange(len(V))
for a,b in short: 
    ra,rb=m[a],m[b]
    while m[ra]!=ra: ra=m[ra]
    while m[rb]!=rb: rb=m[rb]
    m[max(ra,rb)]=min(ra,rb)
while True:
    mm=m[m]
    if np.array_equal(mm,m): break
    m=mm
F2=m[F]; deg=(F2[:,0]==F2[:,1])|(F2[:,1]==F2[:,2])|(F2[:,0]==F2[:,2]); print('degenerate faces removed:',int(deg.sum())); F2=F2[~deg]
# 2) keep largest connected component
par=ns['comps'](len(V),F2); fl=par[F2[:,0]]; lab,fc=np.unique(fl,return_counts=True); main=lab[np.argmax(fc)]
print('components',len(lab),'removed fragments',len(lab)-1,'faces removed',int(len(F2)-fc.max()))
F3=F2[fl==main]; used=np.unique(F3); remap=-np.ones(len(V),np.int64); remap[used]=np.arange(len(used)); V3=V[used]; F3=remap[F3]
out='st3_photogrammetry_clean.obj'
with open(out,'w',newline='\n') as f:
    f.write('# st3 femoral head - photogrammetry (Meshroom 2025.1.0 MeshFiltering output)\n# cleaned: merge by distance 1e-6, largest connected component only, no UV/normals/materials\n# units: native Meshroom (unscaled)\n')
    np.savetxt(f,V3,fmt='v %.9g %.9g %.9g')
    np.savetxt(f,F3+1,fmt='f %d %d %d')
print('written',out,len(V3),len(F3))
