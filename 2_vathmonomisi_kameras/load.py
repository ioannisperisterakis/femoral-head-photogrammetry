import numpy as np, json, glob
O0='/tmp/abcdump/out/_mvgRoot_mvgCloud_mvgPointCloud_particleShape1_.geom_'
def rd(n,dt,O): return np.fromfile(O+n,dtype=dt)
def load(sfm,O=O0):
    P=rd('P',np.float32,O).reshape(-1,3).astype(float)
    vs=rd('.userProperties_mvg_visibilitySize',np.uint32,O)
    vid=rd('.userProperties_mvg_visibilityViewId',np.uint32,O)
    pos=rd('.userProperties_mvg_visibilityFeatPos',np.float32,O).reshape(-1,2).astype(float)
    pidx=np.repeat(np.arange(len(P)),vs)
    d=json.load(open(sfm))
    views={int(v['viewId']):v for v in d['views']}
    poses={int(p['poseId']):p['pose']['transform'] for p in d['poses']}
    intr={int(i['intrinsicId']):i for i in d['intrinsics']}
    vids=sorted(views); vmap={v:i for i,v in enumerate(vids)}
    R=np.zeros((len(vids),3,3)); C=np.zeros((len(vids),3)); grp=np.zeros(len(vids),int); has=np.zeros(len(vids),bool)
    gids=sorted(intr); gmap={g:i for i,g in enumerate(gids)}
    for v in vids:
        i=vmap[v]; grp[i]=gmap[int(views[v]['intrinsicId'])]
        pid=int(views[v]['poseId'])
        if pid in poses:
            has[i]=True; R[i]=np.array(poses[pid]['rotation'],float).reshape(3,3); C[i]=np.array(poses[pid]['center'],float)
    K=[]
    for g in gids:
        it=intr[g]; w,h=int(it['width']),int(it['height']); sw=float(it['sensorWidth'])
        f=float(it['focalLength'])/sw*max(w,h)
        pp=np.array(it['principalPoint'],float)
        K.append(dict(f=f,ox=pp[0],oy=pp[1],k=np.array(it['distortionParams'],float),w=w,h=h,serial=it['serialNumber']))
    cam=np.array([vmap[v] for v in vid])
    return dict(P=P,pidx=pidx,cam=cam,obs=pos,R=R,C=C,grp=grp,has=has,K=K,vids=vids,views=views)
def project(D,P,R,C,K,grp,cam,pidx):
    Xc=np.einsum('nij,nj->ni',R[cam],P[pidx]-C[cam])
    x=Xc[:,0]/Xc[:,2]; y=Xc[:,1]/Xc[:,2]
    g=grp[cam]; out=np.zeros((len(x),2))
    for gi,k in enumerate(K):
        m=g==gi; r2=x[m]**2+y[m]**2; kk=k['k']
        s=1+kk[0]*r2+kk[1]*r2**2+kk[2]*r2**3
        out[m,0]=k['f']*x[m]*s+k['w']/2+k['ox']; out[m,1]=k['f']*y[m]*s+k['h']/2+k['oy']
    return out, Xc[:,2]
