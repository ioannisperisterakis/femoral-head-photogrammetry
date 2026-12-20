import numpy as np, glob, time
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from scipy.sparse import csr_matrix, coo_matrix
from scipy.spatial.transform import Rotation as Rot
from load import load

def load_case(sfm_glob,O=None):
    D=load(glob.glob(sfm_glob)[0]) if O is None else load(glob.glob(sfm_glob)[0],O)
    R0=np.transpose(D['R'],(0,2,1)); P0=D['P']*np.array([1,-1,-1])
    K0=np.array([[k['f'],k['ox'],k['oy'],*k['k']] for k in D['K']])
    return dict(R0=R0,C0=D['C'].copy(),P0=P0,K0=K0,cam=D['cam'],pidx=D['pidx'],obs=D['obs'],grp=D['grp'],W=D['K'][0]['w'],H=D['K'][0]['h'])

def rodrigues(w):
    th=jnp.sqrt(jnp.sum(w*w)+1e-30); k=w/th
    Kx=jnp.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]])
    return jnp.eye(3)+jnp.sin(th)*Kx+(1-jnp.cos(th))*Kx@Kx

def make_res(W,H):
    def res1(camp,X,k,R0,o):
        R=rodrigues(camp[:3])@R0
        Xc=R@(X-camp[3:])
        xn=Xc[0]/Xc[2]; yn=Xc[1]/Xc[2]; r2=xn*xn+yn*yn
        s=1+k[3]*r2+k[4]*r2**2+k[5]*r2**3
        return jnp.array([k[0]*xn*s+W/2+k[1]-o[0], k[0]*yn*s+H/2+k[2]-o[1]])
    f=jax.jit(jax.vmap(res1))
    jc=jax.jit(jax.vmap(jax.jacfwd(res1,argnums=(0,1,2))))
    return f,jc

def solve(case, share=False, kfree=(0,1,2,3,4,5), Kinit=None, iters=60, delta=4.0, verbose=False, tol=1e-9, lam0=1e-3):
    """kfree: indices of intrinsic params [f,ox,oy,k1,k2,k3] that are refined. share: one intrinsic for both groups."""
    cam=case['cam']; pidx=case['pidx']; obs=case['obs']; grp=case['grp']
    nC=len(case['R0']); nP=len(case['P0']); nO=len(obs)
    ng=1 if share else case['K0'].shape[0]
    gmap=np.zeros(case['K0'].shape[0],int) if share else np.arange(case['K0'].shape[0])
    K=(np.array(Kinit,float).reshape(ng,6) if Kinit is not None else (case['K0'][:1].copy() if share else case['K0'].copy()))
    camp=np.concatenate([np.zeros((nC,3)),case['C0']],1); X=case['P0'].copy(); R0=case['R0']
    f,jc=make_res(case['W'],case['H'])
    og=gmap[grp[cam]]
    kf=np.array(kfree,int); nk=len(kf)
    na=6*nC+ng*nk
    def evalr(camp,X,K):
        return np.asarray(f(camp[cam],X[pidx],K[og],R0[cam],obs))
    def weights(r):
        e=np.linalg.norm(r,axis=1); w=np.where(e<=delta,1.0,delta/np.maximum(e,1e-12)); return w,e
    def cost(r):
        e=np.linalg.norm(r,axis=1); return np.sum(np.where(e<=delta,0.5*e**2,delta*e-0.5*delta**2))
    r=evalr(camp,X,K); c=cost(r); lam=lam0; it=-1
    # row/col index structure
    rows=np.repeat(np.arange(2*nO).reshape(nO,2),1,0)
    for it in range(iters):
        Jc,Jx,Jk=[np.asarray(a) for a in jc(camp[cam],X[pidx],K[og],R0[cam],obs)]   # (nO,2,6),(nO,2,3),(nO,2,6)
        w,_=weights(r); sw=np.sqrt(w)[:,None,None]
        Jc=Jc*sw; Jx=Jx*sw; Jk=Jk[:,:,kf]*sw; rr=r*np.sqrt(w)[:,None]
        # sparse Ja (2nO x na)
        ri=np.arange(2*nO).reshape(nO,2)
        rA=np.concatenate([np.repeat(ri[:,:,None],6,2).ravel(), np.repeat(ri[:,:,None],nk,2).ravel()])
        cA=np.concatenate([np.broadcast_to((6*cam)[:,None,None]+np.arange(6),(nO,2,6)).ravel(),
                           np.broadcast_to((6*nC+og*nk)[:,None,None]+np.arange(nk),(nO,2,nk)).ravel()])
        vA=np.concatenate([Jc.ravel(),Jk.ravel()])
        Ja=csr_matrix((vA,(rA,cA)),shape=(2*nO,na))
        rP=np.repeat(ri[:,:,None],3,2).ravel(); cP=np.broadcast_to((3*pidx)[:,None,None]+np.arange(3),(nO,2,3)).ravel()
        Jp=csr_matrix((Jx.ravel(),(rP,cP)),shape=(2*nO,3*nP))
        rv=rr.ravel()
        Haa=(Ja.T@Ja).toarray(); Hap=(Ja.T@Jp).tocsr(); ga=Ja.T@rv; gp=Jp.T@rv
        # Hpp blocks
        Hpp=np.zeros((nP,3,3)); np.add.at(Hpp,pidx,np.einsum('nki,nkj->nij',Jx,Jx))
        while True:
            Hd=Hpp+lam*np.einsum('nii->ni',Hpp)[:,:,None]*np.eye(3)+1e-12*np.eye(3)
            Hinv=np.linalg.inv(Hd)
            bi=np.repeat(np.arange(nP),9); r9=3*np.repeat(np.arange(nP),3)[:,None]+np.zeros(3,int)
            Rr=(3*np.arange(nP)[:,None,None]+np.arange(3)[None,:,None]+0*np.arange(3)[None,None,:]).ravel()
            Cc=(3*np.arange(nP)[:,None,None]+0*np.arange(3)[None,:,None]+np.arange(3)[None,None,:]).ravel()
            Hinv_s=csr_matrix((Hinv.ravel(),(Rr,Cc)),shape=(3*nP,3*nP))
            T=Hap@Hinv_s
            S=Haa+lam*np.diag(np.diag(Haa))+1e-9*np.eye(na)-(T@Hap.T).toarray()
            rhs=-(ga-T@gp)
            da=np.linalg.solve(S,rhs)
            dp=Hinv_s@(-(gp+Hap.T@da))
            dc=da[:6*nC].reshape(nC,6); dk=da[6*nC:].reshape(ng,nk)
            camp_n=camp+dc; X_n=X+dp.reshape(nP,3); K_n=K.copy(); K_n[:,kf]+=dk
            # fold rotation
            Rn=np.einsum('nij,njk->nik',Rot.from_rotvec(camp_n[:,:3]).as_matrix(),R0)
            camp_f=camp_n.copy(); camp_f[:,:3]=0
            r_n=np.asarray(f(camp_f[cam],X_n[pidx],K_n[og],Rn[cam],obs)); c_n=cost(r_n)
            if c_n<c:
                rel=(c-c_n)/c
                camp,X,K,R0,r,c=camp_f,X_n,K_n,Rn,r_n,c_n; lam=max(lam/3,1e-9)
                break
            lam*=4
            if lam>1e8: rel=0; break
        if verbose: print(f"  it {it:2d} cost {c:.2f} rmse {np.sqrt((r**2).mean()):.5f} lam {lam:.1e} K {np.round(K[:,0],2)}",flush=True)
        if rel<tol: break
    e=np.linalg.norm(r,axis=1)
    # camera centers
    return dict(K=K,X=X,R=R0,C=camp[:,3:],cost=c,rmse=np.sqrt((r**2).mean()),med=np.median(e),e=e,its=it+1)
