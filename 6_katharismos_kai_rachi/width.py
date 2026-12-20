# width.py — συνάρτηση πλάτους σε ~100.000 διευθύνσεις και όλα τα τοπικά μέγιστά της (Πίνακας 4.10)
# Χρήση: python width.py st3_photogrammetry_clean.obj st3_raptor.obj
import numpy as np, sys
from scipy.spatial import ConvexHull, cKDTree
from scipy.optimize import minimize
def load(p):
    V=[];F=[]
    for l in open(p):
        if l.startswith('v '): V.append(l.split()[1:4])
        elif l.startswith('f '): F.append([int(t.split('/')[0])-1 for t in l.split()[1:4]])
    return np.array(V,float),np.array(F)
def fib(n):
    i=np.arange(n)+0.5; phi=np.arccos(1-2*i/n); th=np.pi*(1+5**0.5)*i
    return np.c_[np.cos(th)*np.sin(phi),np.sin(th)*np.sin(phi),np.cos(phi)]
def analyze(name,V,scale):
    V=V*scale; H=V[ConvexHull(V).vertices]
    D=fib(200000); D=D[D[:,2]>=0]  # hemisphere (W symmetric)
    W=np.concatenate([(lambda P:P.max(0)-P.min(0))(H@D[i:i+5000].T) for i in range(0,len(D),5000)])
    Dfull=np.r_[D,-D]; Wfull=np.r_[W,W]
    tree=cKDTree(Dfull); _,nb=tree.query(D,k=25)
    ismax=np.all(W[:,None]>=Wfull[nb[:,1:]],axis=1)
    idx=np.where(ismax)[0]
    def negW(x):
        n=np.array([np.sin(x[0])*np.cos(x[1]),np.sin(x[0])*np.sin(x[1]),np.cos(x[0])])
        p=H@n; return -(p.max()-p.min())
    res=[]
    for i in idx:
        d=D[i]; x0=[np.arccos(np.clip(d[2],-1,1)),np.arctan2(d[1],d[0])]
        r=minimize(negW,x0,method='Nelder-Mead',options={'xatol':1e-7,'fatol':1e-7})
        x=r.x; n=np.array([np.sin(x[0])*np.cos(x[1]),np.sin(x[0])*np.sin(x[1]),np.cos(x[0])])
        if n[2]<0: n=-n
        res.append((-r.fun,n))
    # merge
    uniq=[]
    for w,n in sorted(res,key=lambda t:-t[0]):
        if all(abs(n@m)<np.cos(np.radians(2)) for _,m in uniq): uniq.append((w,n))
    # principal axes (area-free, hull-independent: use all vertices)
    c=V.mean(0); evals,evecs=np.linalg.eigh(np.cov((V-c).T)); ax=evecs[:,::-1]
    print(f"\n== {name}: hull verts {len(H)}, grid max {W.max():.3f}, local maxima {len(uniq)}")
    for i,(w,n) in enumerate(uniq[:8]):
        print('   angle to global max dir: %.1f deg'%np.degrees(np.arccos(min(1,abs(n@uniq[0][1])))))
        p=H@n; a=H[p.argmax()]; b=H[p.argmin()]
        ang=[np.degrees(np.arccos(abs(n@ax[:,k]))) for k in range(3)]
        print(f"W={w:.3f} mm  ratio={w/uniq[0][0]:.4f}  angles to PCA axes 1/2/3: {ang[0]:.1f}/{ang[1]:.1f}/{ang[2]:.1f}  endpoints along ax1: {(a-c)@ax[:,0]:+.1f}, {(b-c)@ax[:,0]:+.1f}")
    # width profile: how flat is the global max? width drop at 2,5,10 deg
    w0,n0=uniq[0]
    for deg in [2,5,10]:
        drops=[]
        u=np.cross(n0,[1,0,0]); u/=np.linalg.norm(u); v=np.cross(n0,u)
        for t in np.linspace(0,2*np.pi,72,endpoint=False):
            m=np.cos(np.radians(deg))*n0+np.sin(np.radians(deg))*(np.cos(t)*u+np.sin(t)*v)
            p=H@m; drops.append(w0-(p.max()-p.min()))
        print(f"  tilt {deg}°: width drop min/max {min(drops):.3f}/{max(drops):.3f} mm")
    return uniq,ax
Vp,_=load(sys.argv[1]); Vr,_=load(sys.argv[2])
analyze('photogrammetry (s=178.1477)',Vp,178.1477)
analyze('raptor',Vr,1.0)
