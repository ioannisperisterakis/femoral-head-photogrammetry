# bump.py — για τις 3 ψηλότερες κορυφές πλάτους: πόσες κορυφές του πλέγματος «στηρίζουν» κάθε
# άκρο της επαφής και πόσο απέχει από χείλος οπής (π.χ. 62,67 mm του Raptor: 11 κορυφές, 6,3 mm)
# Διαβάζει τις συναρτήσεις load/fib από το width.py του ίδιου φακέλου.
# Χρήση: python bump.py st3_raptor.obj 1.0   |   python bump.py st3_photogrammetry_clean.obj 178.1477
import numpy as np, sys
import os; HERE=os.path.dirname(os.path.abspath(__file__))
from scipy.spatial import ConvexHull
from scipy.optimize import minimize
from collections import Counter
exec(open(os.path.join(HERE,'width.py'),encoding='utf-8').read().split("Vp,_=load")[0])
V,F=load(sys.argv[1]); s=float(sys.argv[2]); V=V*s
H=V[ConvexHull(V).vertices]
# boundary vertices
E=np.sort(np.r_[F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]],axis=1)
u,c=np.unique(E,axis=0,return_counts=True); bv=np.unique(u[c==1])
from scipy.spatial import cKDTree
bt=cKDTree(V[bv]) if len(bv) else None
D=fib(200000); D=D[D[:,2]>=0]
W=np.concatenate([(lambda P:P.max(0)-P.min(0))(H@D[i:i+5000].T) for i in range(0,len(D),5000)])
order=np.argsort(-W)
peaks=[]
for i in order:
    if all(abs(D[i]@D[j])<np.cos(np.radians(6)) for j in peaks): peaks.append(i)
    if len(peaks)==3: break
c=V.mean(0)
for j in peaks:
    n=D[j]; p=V@n
    hi=V[p.argmax()]; lo=V[p.argmin()]
    # how many vertices within 0.1 mm of each extreme (support of the contact)
    nhi=(p>p.max()-0.1).sum(); nlo=(p<p.min()+0.1).sum()
    dh=bt.query(hi)[0] if bt else -1; dl=bt.query(lo)[0] if bt else -1
    print(f"W={W[j]:.3f}  +side max {p.max()-c@n:+.3f} (verts within .1mm: {nhi}, dist to hole edge {dh:.2f} mm)  -side {p.min()-c@n:+.3f} (verts {nlo}, hole {dl:.2f} mm)")
print('boundary verts',len(bv))
