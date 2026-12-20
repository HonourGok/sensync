"""Leica->camera calibration without a usable radar/neighbour initialisation: RANSAC over dark-blob candidates (static background removed)."""
import json, os, sys, cv2, numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
from cam import load_cam, project
from v2common import *
cam=load_cam(); C=json.load(open("cam_calib.json")); s,init=sys.argv[1],sys.argv[2]
Tg,G=load_gt(s); T0=Tg[0]; ims=images(s)[::3]; t=np.array([float(os.path.basename(x)[:-4]) for x in ims])-T0; Tg=Tg-T0
K=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(21,21)); BH=[cv2.morphologyEx(cv2.imread(x,cv2.IMREAD_GRAYSCALE),cv2.MORPH_BLACKHAT,K) for x in ims]
bg=np.median(np.stack(BH[::10]),0).astype(np.uint8); yy,xx=np.mgrid[0:960,0:1280]; mask=((xx-615)**2+(yy-507)**2)<470**2
cands=[]
for i,b in enumerate(BH):
    r=cv2.subtract(b,cv2.add(bg,6)); r[~mask]=0; mx=(r==cv2.dilate(r,np.ones((25,25),np.uint8)))&(r>30); ys,xs=np.nonzero(mx)
    o=np.argsort(-r[ys,xs])[:3]; cands+= [(i,xs[k],ys[k]) for k in o]
cands=np.array(cands,float); print("candidates",len(cands),"frames",len(ims))
P=lambda q,g:project(g@Rot.from_rotvec(q[:3]).as_matrix().T+q[3:6],cam)[0]
def resid(q,idx):
    g,_=gt_at(Tg,G,t[cands[idx,0].astype(int)]-q[6]); return (P(q,g)-cands[idx,1:]).ravel()
p0=np.array(C[init]["p"]); rng=np.random.default_rng(0); best=(0,None)
g_all=lambda q:gt_at(Tg,G,t[cands[:,0].astype(int)]-q[6])[0]
for it in range(600):
    q0=p0.copy(); q0[2]+=rng.uniform(-np.pi,np.pi); q0[3:6]+=rng.normal(0,5,3); q0[6]=rng.uniform(-3,3)
    idx=rng.choice(len(cands),8,replace=False)
    try: q=least_squares(lambda q:resid(q,idx),q0,loss="soft_l1",f_scale=5,max_nfev=200).x
    except Exception: continue
    e=np.hypot(*(P(q,g_all(q))-cands[:,1:]).T); inl=len(np.unique(cands[e<8,0]))
    if inl>best[0]: best=(inl,q); print(it,"inlier frames",inl,"lag %.2f"%q[6],flush=True)
q=best[1]
for _ in range(3):
    e=np.hypot(*(P(q,g_all(q))-cands[:,1:]).T); idx=np.where(e<10)[0]; q=least_squares(lambda q:resid(q,idx),q,loss="soft_l1",f_scale=3).x
e=np.hypot(*(P(q,g_all(q))-cands[:,1:]).T); print("final inlier frames",len(np.unique(cands[e<8,0])),"of",len(ims),"lag",q[6])
json.dump(q.tolist(),open(f"ransac_{s}.json","w"))
