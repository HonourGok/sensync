import json, os, sys, cv2, numpy as np
from scipy.spatial.transform import Rotation as Rot
from cam import load_cam, project
from v2common import *
from v2_cam import blob_near
cam=load_cam(); C=json.load(open("cam_calib.json")); s,init=sys.argv[1],sys.argv[2]
p=np.array(C[init]["p"]); Rm=Rot.from_rotvec(p[:3]).as_matrix(); Tg,G=load_gt(s); ims=images(s)[::6]
t=np.array([float(os.path.basename(x)[:-4]) for x in ims]); grays=[cv2.imread(x,cv2.IMREAD_GRAYSCALE) for x in ims]
# precompute black-hat maps
K=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(21,21)); BH=[cv2.morphologyEx(g,cv2.MORPH_BLACKHAT,K) for g in grays]
def score(L):
    g,ok=gt_at(Tg,G,t-L); uv,vis=project(g@Rm.T+p[3:6],cam); vis&=ok; hit=0
    for i in np.where(vis)[0]:
        u,v=int(uv[i,0]),int(uv[i,1]); w=BH[i][max(v-12,0):v+13,max(u-12,0):u+13]
        hit+=w.size>0 and w.max()>40
    return hit/max(vis.sum(),1), int(vis.sum())
res=[(L,)+score(L) for L in np.arange(-15,15.01,0.25)]
for L,f,n in sorted(res,key=lambda r:-r[1])[:8]: print("lag %.2f hit %.3f n %d"%(L,f,n))
print("at 0.2:",score(0.2))
