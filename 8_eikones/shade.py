import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
def views(Z,F,out,title):
    fn=np.cross(Z[F[:,1]]-Z[F[:,0]],Z[F[:,2]]-Z[F[:,0]]); vn=np.zeros_like(Z)
    for i in range(3): np.add.at(vn,F[:,i],fn)
    vn/=np.linalg.norm(vn,axis=1,keepdims=True)+1e-12
    Q=Z-Z.mean(0); s=np.abs(Q).max()
    def rot(ax,ay):
        ca,sa=np.cos(ax),np.sin(ax); cb,sb=np.cos(ay),np.sin(ay)
        return np.array([[cb,0,sb],[0,1,0],[-sb,0,cb]])@np.array([[1,0,0],[0,ca,-sa],[0,sa,ca]])
    V=[('εμπρός',0,0),('δεξιά',0,np.pi/2),('πίσω',0,np.pi),('αριστερά',0,-np.pi/2),('από πάνω',-np.pi/2,0)]
    fig,axs=plt.subplots(1,5,figsize=(16,3.6),facecolor='white')
    L=np.array([0.35,0.45,0.82]); L/=np.linalg.norm(L)
    for ax,(n,rx,ry) in zip(axs,V):
        R=rot(rx,ry); P=Q@R.T; N=vn@R.T; o=np.argsort(P[:,2])
        sh=np.clip(0.18+0.82*np.clip(N@L,0,1),0,1)
        ax.scatter(P[o,0],P[o,1],c=np.stack([sh*0.86,sh*0.85,sh*0.82],1)[o],s=0.6,linewidths=0)
        ax.set_xlim(-s*1.04,s*1.04); ax.set_ylim(-s*1.04,s*1.04); ax.set_aspect('equal'); ax.axis('off'); ax.set_title(n,fontsize=11)
    plt.savefig(out,dpi=150,bbox_inches='tight',facecolor='white'); plt.close()
views(np.load('st3_final_Z.npy'),np.load('st3b_F.npy'),'thesis/figs/st3_shaded.png','st3')
views(np.load('st5_Z2.npy'),np.load('Fc.npy'),'thesis/figs/st5_shaded.png','st5')
