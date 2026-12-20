from lm import *
import pickle,sys
case=load_case('/mnt/user-data/uploads/photogrammetry_st5_iphone/test-1/MeshroomCache/StructureFromMotion/*/cameras.sfm')
out={}
def go(key,**kw):
    t=time.time(); s=solve(case,iters=200,tol=1e-7,**kw); s['time']=time.time()-t
    out[key]=s; pickle.dump(out,open('res_st5.pkl','wb'))
    print(f"{key:40s} its {s['its']:3d} t {s['time']:.0f}s rmse {s['rmse']:.4f} med {s['med']:.4f} cost {s['cost']:.1f}\n   K {np.round(s['K'],4).tolist()}",flush=True)
# 0: Meshroom solution as is (no refinement)
s=solve(case,iters=0); out['M0']=s
go('A_free_2groups')
go('B_free_shared',share=True)
go('C_nodist_2groups',kfree=(0,1,2),Kinit=np.c_[case['K0'][:,:3],np.zeros((2,3))])
go('D_nodist_shared',share=True,kfree=(0,1,2),Kinit=np.r_[case['K0'][0,:3],0,0,0])
go('E_f4752_shared_dist',share=True,kfree=(1,2,3,4,5),Kinit=np.r_[4752,case['K0'][0,1:]])
go('F_f4752_shared_nodist',share=True,kfree=(1,2),Kinit=np.r_[4752,case['K0'][0,1:3],0,0,0])
