from lm import *
import pickle
case=load_case('/mnt/user-data/uploads/photogrammetry st3_iphone/MeshroomCache/StructureFromMotion/*/cameras.sfm', O='/tmp/abcdump/out3/_mvgRoot_mvgCloud_mvgPointCloud_particleShape1_.geom_')
out={}
s=solve(case,iters=0); out['M0']=s; print('M0 rmse',s['rmse'],'K',np.round(s['K'],3).tolist(),flush=True)
t=time.time(); s=solve(case,iters=200,tol=1e-7); s['time']=time.time()-t; out['A_free_2groups']=s
pickle.dump(out,open('res_st3.pkl','wb'))
print(f"A_free its {s['its']} t {s['time']:.0f}s rmse {s['rmse']:.4f} med {s['med']:.4f}\n K {np.round(s['K'],4).tolist()}",flush=True)
