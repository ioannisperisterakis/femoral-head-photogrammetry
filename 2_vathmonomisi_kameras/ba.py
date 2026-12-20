import numpy as np, glob, time, sys
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix, csr_matrix, coo_matrix
from scipy.spatial.transform import Rotation as Rot
from load import load
SCALE_MM=151.47
D=load(glob.glob('/mnt/user-data/uploads/photogrammetry_st5_iphone/test-1/MeshroomCache/StructureFromMotion/*/cameras.sfm')[0])
R0=np.transpose(D['R'],(0,2,1)); C0=D['C'].copy(); P0=D['P']*np.array([1,-1,-1])
cam=D['cam']; pidx=D['pidx']; obs=D['obs']; grp=D['grp']
nC=len(R0); nP=len(P0); nO=len(obs)
W,H=3405,3847
K0=np.array([[k['f'],k['ox'],k['oy'],*k['k']] for k in D['K']])   # 2 x 6

def setup(share=False, free=('f','pp','k'), fix_f=None, fix_k=None):
    """returns pack/unpack closures"""
    ng=1 if share else 2
    names=['f','ox','oy','k1','k2','k3']
    freeidx=[i for i,n in enumerate(names) if (n=='f' and 'f' in free) or (n in('ox','oy') and 'pp' in free) or (n.startswith('k') and 'k' in free)]
    Kbase=K0.copy() if not share else np.repeat(K0.mean(0,keepdims=True),1,0)
    if share: Kbase=np.array([K0[0]])
    if fix_f is not None: Kbase[:,0]=fix_f
    if fix_k is not None: Kbase[:,3:]=fix_k
    gmap=np.zeros(2,int) if share else np.arange(2)
    nk=len(freeidx)
    def unpack(x):
        w=x[:3*nC].reshape(nC,3); c=x[3*nC:6*nC].reshape(nC,3); p=x[6*nC:6*nC+3*nP].reshape(nP,3)
        K=Kbase.copy()
        if nk: K[:,freeidx]=x[6*nC+3*nP:].reshape(ng,nk)
        return w,c,p,K
    x0=np.concatenate([np.zeros(3*nC),C0.ravel(),P0.ravel(),Kbase[:,freeidx].ravel() if nk else []])
    return x0,unpack,gmap,ng,nk

def residuals(x,unpack,gmap):
    w,c,p,K=unpack(x)
    Rw=Rot.from_rotvec(w).as_matrix()@R0
    Xc=np.einsum('nij,nj->ni',Rw[cam],p[pidx]-c[cam])
    xn=Xc[:,0]/Xc[:,2]; yn=Xc[:,1]/Xc[:,2]
    Kg=K[gmap[grp[cam]]]
    r2=xn*xn+yn*yn; s=1+Kg[:,3]*r2+Kg[:,4]*r2**2+Kg[:,5]*r2**3
    u=Kg[:,0]*xn*s+W/2+Kg[:,1]; v=Kg[:,0]*yn*s+H/2+Kg[:,2]
    return np.concatenate([u-obs[:,0],v-obs[:,1]])

def sparsity(ng,nk,gmap):
    n=6*nC+3*nP+ng*nk
    rows=np.concatenate([np.arange(nO),np.arange(nO)+nO])
    blocks=[]
    def add(cols):
        for cc in cols: blocks.append((rows, np.tile(cc,2)))
    add([3*cam+j for j in range(3)]); add([3*nC+3*cam+j for j in range(3)]); add([6*nC+3*pidx+j for j in range(3)])
    if nk:
        g=gmap[grp[cam]]
        add([6*nC+3*nP+g*nk+j for j in range(nk)])
    r=np.concatenate([b[0] for b in blocks]); c=np.concatenate([b[1] for b in blocks])
    return coo_matrix((np.ones(len(r)),(r,c)),shape=(2*nO,n)).tocsr()

def run(label,share=False,free=('f','pp','k'),fix_f=None,fix_k=None,max_nfev=60,loss='huber',f_scale=4.0):
    x0,unpack,gmap,ng,nk=setup(share,free,fix_f,fix_k)
    A=sparsity(ng,nk,gmap); t=time.time()
    r0=residuals(x0,unpack,gmap)
    sol=least_squares(residuals,x0,jac_sparsity=A,method='trf',loss=loss,f_scale=f_scale,x_scale='jac',max_nfev=max_nfev,tr_solver='lsmr',verbose=0,args=(unpack,gmap))
    r=sol.fun; e=np.hypot(r[:nO],r[nO:])
    w,c,p,K=unpack(sol.x)
    rms=lambda rr: np.sqrt((rr**2).mean())
    print(f"[{label}] t={time.time()-t:.0f}s nfev={sol.nfev} status={sol.status}  RMSE(comp) {rms(r0):.4f} -> {rms(r):.4f}   median|e| {np.median(e):.4f}  cost {sol.cost:.1f}")
    for gi in range(ng): print("    K",gi,np.round(K[gi],4))
    return dict(w=w,c=c,p=p,K=K,e=e,cost=sol.cost,label=label)
