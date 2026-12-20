import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
sd=np.load('st3_final_sd.npy'); Z=np.load('st3_final_Z.npy'); F=np.load('st3b_F.npy')
cmap=LinearSegmentedColormap.from_list('dev',
    ['#1B4F8C','#4D8FCB','#A9BCCB','#B8B8B8','#D9BFA0','#D98A3D','#A33B10'])
LIM=0.5; norm=Normalize(-LIM,LIM)
fn=np.cross(Z[F[:,1]]-Z[F[:,0]],Z[F[:,2]]-Z[F[:,0]])
vn=np.zeros_like(Z)
for i in range(3): np.add.at(vn,F[:,i],fn)
vn/=(np.linalg.norm(vn,axis=1,keepdims=True)+1e-12)
c=Z.mean(0); Q=Z-c; s=np.abs(Q).max()
def rot(ax,ay):
    ca,sa=np.cos(ax),np.sin(ax); cb,sb=np.cos(ay),np.sin(ay)
    return np.array([[cb,0,sb],[0,1,0],[-sb,0,cb]])@np.array([[1,0,0],[0,ca,-sa],[0,sa,ca]])
views=[('εμπρός',0,0),('δεξιά',0,np.pi/2),('πίσω',0,np.pi),('αριστερά',0,-np.pi/2),('από πάνω',-np.pi/2,0)]
fig=plt.figure(figsize=(16.5,7.6),facecolor='white')
gs=fig.add_gridspec(2,5,height_ratios=[1.45,1],hspace=0.24,wspace=0.06)
INK='#2B2B2B'; MUTED='#767676'
for k,(name,rx,ry) in enumerate(views):
    ax=fig.add_subplot(gs[0,k]); R=rot(rx,ry)
    Pr=Q@R.T; Nr=vn@R.T; o=np.argsort(Pr[:,2])
    sh=np.clip(0.55+0.45*Nr[:,2],0.45,1.0)
    col=cmap(norm(sd))[:,:3]*sh[:,None]
    ax.scatter(Pr[o,0],Pr[o,1],c=np.clip(col[o],0,1),s=1.0,linewidths=0)
    ax.set_xlim(-s*1.04,s*1.04); ax.set_ylim(-s*1.04,s*1.04)
    ax.set_aspect('equal'); ax.axis('off')
    ax.set_title(name,fontsize=10.5,color=INK,pad=4)
axh=fig.add_subplot(gs[1,:3])
bins=np.linspace(-1.2,1.2,181)
n,be=np.histogram(sd,bins=bins); cen=(be[:-1]+be[1:])/2
axh.bar(cen,n,width=(be[1]-be[0])*0.92,color=cmap(norm(cen)),linewidth=0)
axh.axvline(0,color=MUTED,lw=1,ls='--')
axh.set_xlabel('προσημασμένη απόκλιση (mm)',fontsize=10,color=INK)
axh.set_ylabel('πλήθος κορυφών',fontsize=10,color=INK)
axh.set_title('Κατανομή αποκλίσεων  ·  st3  ·  κλίμακα από παχύμετρο 178,148 mm/μονάδα  ·  ευθυγράμμιση συγκλίνουσα (< 10⁻⁴°)',
              fontsize=11.5,color=INK,loc='left',pad=8)
for sp in ('top','right'): axh.spines[sp].set_visible(False)
for sp in ('left','bottom'): axh.spines[sp].set_color('#D8D8D8')
axh.tick_params(colors=MUTED,labelsize=9)
axh.grid(axis='y',color='#EDEDED',lw=0.8); axh.set_axisbelow(True)
axt=fig.add_subplot(gs[1,3:]); axt.axis('off')
d=np.abs(sd)
rows=[('μέση |d|',f'{d.mean():.3f} mm'),('διάμεση |d|',f'{np.median(d):.3f} mm'),
      ('RMS',f'{np.sqrt((d**2).mean()):.3f} mm'),('τυπική απόκλιση (προσημ.)',f'{sd.std():.3f} mm'),
      ('μεροληψία (μετρημένη)',f'{sd.mean():+.4f} mm'),
      ('95ο εκατοστημόριο',f'{np.percentile(d,95):.3f} mm'),
      ('μέγιστο |d|',f'{d.max():.3f} mm'),
      ('|d| < 0,20 mm',f'{100*(d<0.2).mean():.1f} %'),
      ('|d| < 0,50 mm',f'{100*(d<0.5).mean():.1f} %')]
for i,(k_,v_) in enumerate(rows):
    y=0.94-i*0.105
    axt.text(0.02,y,k_,fontsize=10,color=MUTED,va='center')
    axt.text(0.60,y,v_,fontsize=10.5,color=INK,va='center')
cax=fig.add_axes([0.905,0.60,0.011,0.30])
cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),cax=cax)
cb.set_label('προσημασμένη απόκλιση (mm)',fontsize=9,color=INK)
cb.ax.tick_params(labelsize=8.5,colors=MUTED); cb.outline.set_visible(False)
fig.text(0.905,0.925,'εκτός\nαναφοράς',fontsize=8.5,color=MUTED)
fig.text(0.905,0.545,'εντός\nαναφοράς',fontsize=8.5,color=MUTED)
plt.savefig('thesis/figs/19_st3_deviation.png',dpi=160,facecolor='white',bbox_inches='tight')
plt.close()

