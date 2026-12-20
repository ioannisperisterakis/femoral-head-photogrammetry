from load import *
D=load(glob.glob('/mnt/user-data/uploads/photogrammetry_st5_iphone/test-1/MeshroomCache/StructureFromMotion/*/cameras.sfm')[0])
print('obs',len(D['obs']),'pts',len(D['P']),'views w/ pose',D['has'].sum())
print('obs on views without pose:',(~D['has'][D['cam']]).sum())
for k in D['K']: print({a:(round(b,2) if isinstance(b,float) else b) for a,b in k.items() if a!='serial'}, k['serial'][-30:])
pr,z=project(D,D['P'],D['R'],D['C'],D['K'],D['grp'],D['cam'],D['pidx'])
e=pr-D['obs']; r=np.linalg.norm(e,axis=1)
print('z<0:',(z<0).sum(),' RMSE(px)',np.sqrt((r**2).mean()),' mean',r.mean(),' median',np.median(r),' p99',np.percentile(r,99))
# alt pp convention: offset sign / half-pixel
for sx in (1,-1):
  for hp in (0,-0.5):
    K2=[dict(k) for k in D['K']]
    for k in K2: k['ox']*=sx; k['oy']*=sx; k['w']+=2*hp; k['h']+=2*hp
    pr,z=project(D,D['P'],D['R'],D['C'],K2,D['grp'],D['cam'],D['pidx']); r=np.linalg.norm(pr-D['obs'],axis=1); print('sign',sx,'half',hp,'RMSE',np.sqrt((r**2).mean()))
