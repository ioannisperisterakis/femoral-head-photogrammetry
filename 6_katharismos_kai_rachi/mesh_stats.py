# mesh_stats.py — στατιστικά πλέγματος (κορυφές, ακμές, συνεκτικά τμήματα, μέγιστη έκταση)
# Χρήση: python mesh_stats.py <πλέγμα.obj>   (υποθέτει παχύμετρο 62,05 mm)
import sys,numpy as np,collections
def load(p):
    V=[];F=[];other=collections.Counter()
    with open(p,'r',errors='ignore') as f:
        for ln in f:
            if ln.startswith('v '): V.append(ln.split()[1:4])
            elif ln.startswith('f '):
                t=[x.split('/')[0] for x in ln.split()[1:]]
                if len(t)!=3: other['nontri']+=1
                F.append(t[:3])
            else: other[ln.split(' ')[0].strip()[:8]]+=1
    return np.array(V,float),np.array(F,np.int64)-1,other
def comps(n,F):
    parent=np.arange(n)
    E=np.concatenate([F[:,[0,1]],F[:,[1,2]]])
    while True:
        a=parent[E[:,0]];b=parent[E[:,1]];m=np.minimum(a,b)
        new=parent.copy(); np.minimum.at(new,E[:,0],m); np.minimum.at(new,E[:,1],m)
        new=np.minimum(new,new[new])
        while True:
            nn=new[new]
            if np.array_equal(nn,new):break
            new=nn
        if np.array_equal(new,parent):break
        parent=new
    return parent
def stats(p,mm=None):
    V,F,other=load(p); print(p.split('/')[-3]+'/'+p.split('/')[-1] if '/' in p else p); print('  lines other:',dict(other))
    print('  vertices',len(V),'faces',len(F))
    uniq=np.unique(V,axis=0); print('  unique vertex positions',len(uniq),'duplicates',len(V)-len(uniq))
    used=np.unique(F); print('  unreferenced vertices',len(V)-len(used))
    E=np.sort(np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),axis=1)
    ue,cnt=np.unique(E,axis=0,return_counts=True)
    print('  edges',len(ue),'boundary',int((cnt==1).sum()),'non-manifold(>2)',int((cnt>2).sum()))
    par=comps(len(V),F); fl=par[F[:,0]]; lab,fc=np.unique(fl,return_counts=True); o=np.argsort(-fc)
    print('  components',len(lab),'largest faces',fc[o][:6].tolist(),'main share %.3f%%'%(100*fc[o][0]/len(F)))
    main=lab[o][0]; mv=np.unique(F[fl==main]); P=V[mv]
    L=np.linalg.norm(V[ue[:,0]]-V[ue[:,1]],axis=1); 
    # max extent of main component (farthest-point iterations)
    best=0
    for s in range(8):
        a=P[np.random.RandomState(s).randint(len(P))]
        for _ in range(6):
            b=P[np.argmax(((P-a)**2).sum(1))]; d=np.linalg.norm(a-b); a=b
            best=max(best,d)
    q=P-P.mean(0); ev=np.linalg.svd(q[::20],full_matrices=False)[2]; ext=[(q@e).max()-(q@e).min() for e in ev]
    print('  main: max extent %.5f units; PCA extents'%best,[round(x,4) for x in ext])
    print('  edge length units: median %.6f mean %.6f p5 %.6f p95 %.6f min %.2e'%(np.median(L),L.mean(),np.percentile(L,5),np.percentile(L,95),L.min()))
    if mm:
        k=mm/best; print('  scale (caliper %.2f mm / max extent) = %.3f mm/unit -> median edge %.4f mm, mean %.4f, p95 %.4f; PCA extents mm'%(mm,k,np.median(L)*k,L.mean()*k,np.percentile(L,95)*k),[round(x*k,2) for x in ext])
    # where are the small components relative to the main body
    c=P.mean(0); r=np.linalg.norm(P-c,axis=1).max()
    for i in o[1:6]:
        vv=np.unique(F[fl==lab[i]]); d=np.linalg.norm(V[vv].mean(0)-c); print('   comp faces',fc[i],'centroid dist/main radius %.2f'%(d/r))
    return V,F
for p in sys.argv[1:]:
    stats(p,62.05)
