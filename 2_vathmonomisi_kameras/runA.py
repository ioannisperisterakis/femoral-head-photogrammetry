from lm import *
import pickle,sys
case=load_case('/mnt/user-data/uploads/photogrammetry_st5_iphone/test-1/MeshroomCache/StructureFromMotion/*/cameras.sfm')
t=time.time()
A=solve(case,verbose=True,iters=8)
print('time',time.time()-t, 'rmse',A['rmse'],'K',A['K'].round(3))
