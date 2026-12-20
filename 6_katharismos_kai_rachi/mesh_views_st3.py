# mesh_views_st3.py — 6 όψεις του καθαρού πλέγματος για οπτικό έλεγχο (mesh_views_st3.png)
# Διαβάζει τη συνάρτηση load από το mesh_stats.py του ίδιου φακέλου.
import numpy as np, os
HERE=os.path.dirname(os.path.abspath(__file__))
from PIL import Image, ImageDraw, ImageFilter
src=open(os.path.join(HERE,'mesh_stats.py'),encoding='utf-8').read().split("for p in sys.argv[1:]:")[0]; ns={}; exec(src,ns)
V,F,_=ns['load']('st3_photogrammetry_clean.obj')
c=V.mean(0); Q=V-c; ax=np.linalg.svd(Q[::10],full_matrices=False)[2]
if np.linalg.det(ax)<0: ax[2]*=-1
P=Q@ax.T                      # x = long axis
fn=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]); 
vn=np.zeros_like(P)
for k in range(3): np.add.at(vn,F[:,k],fn)
vn/=np.linalg.norm(vn,axis=1)[:,None]+1e-12
fnn=fn/(np.linalg.norm(fn,axis=1)[:,None]+1e-12)
pts=np.concatenate([P,P[F].mean(1),(P[F[:,[0,1]]].mean(1)),(P[F[:,[1,2]]].mean(1)),(P[F[:,[2,0]]].mean(1))]); nrm=np.concatenate([vn,fnn,fnn,fnn,fnn])
# outward check
out=np.sign(np.mean(np.sum(vn*P,axis=1))); print('normals outward sign',out); nrm*=out
R=np.abs(P).max()*1.05; S=560
def view(right,up):
    right=np.array(right,float); up=np.array(up,float); fwd=np.cross(right,up)   # camera looks along -fwd
    x=pts@right; y=pts@up; z=pts@fwd
    px=((x+R)/(2*R)*(S-1)).astype(int); py=((R-y)/(2*R)*(S-1)).astype(int)
    idx=py*S+px; order=np.argsort(z); zb=np.full(S*S,-1e9); best=np.full(S*S,-1)
    zb[idx[order]]=z[order]; best[idx[order]]=order      # last write = largest z (closest)
    light=np.array([0.35,0.45,0.82]); light/=np.linalg.norm(light)
    n=nrm[best.clip(0)]; ncam=np.stack([n@right,n@up,n@fwd],1)
    sh=np.clip(ncam@light,0,1)*0.85+0.15; back=ncam[:,2]<0
    img=np.where(best>=0,(sh*255),0).astype(np.uint8); img[(best>=0)&back]=255  # backfacing shown white-> flagged later
    rgb=np.stack([img,img,img],1); rgb[(best>=0)&back]=[255,0,0]; rgb[best<0]=[25,25,40]
    im=Image.fromarray(rgb.reshape(S,S,3))
    return im, int(((best>=0)&back).sum()), int((best>=0).sum())
X,Y,Z=np.eye(3)
views=[('side +Y',Z,X,),('side +Z',-Y,X),('side -Y',-Z,X),('side -Z',Y,X),('end +X',Y,Z),('end -X',-Y,Z)]
sheet=Image.new('RGB',(S*3,S*2))
for i,(nm,r,u) in enumerate(views):
    im,nb,nt=view(r,u); ImageDraw.Draw(im).text((8,8),f'{nm}  backfacing px {nb}/{nt}',fill=(255,255,0)); sheet.paste(im,((i%3)*S,(i//3)*S))
sheet.save('mesh_views_st3.png'); print(sheet.size)
