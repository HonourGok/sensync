"""Final labels per image: refined Leica->camera calibration (cam_calib.json) -> centre (u,v), visibility, range, approx. box size."""
import json, sys, glob, os, numpy as np
from scipy.spatial.transform import Rotation as Rot
from cam import load_cam, project
from common import *
cam=load_cam(); C=json.load(open("cam_calib.json"))
SPAN={"Avata":0.18,"Mavic2":0.35,"Mavic3":0.38,"Pham4":0.35,"M300":0.81}   # approx. diagonal size (m), from maker specs
def labels(s):
    p=np.array(C[s]["p"]); Rm=Rot.from_rotvec(p[:3]).as_matrix(); Tg,G=load_gt(s); T0=Tg[0]
    ims=sorted(glob.glob(f"imgL/{s}/*.jpg")); t=np.array([float(os.path.basename(x)[:-4]) for x in ims])
    g,ok=gt_at(Tg-T0,G,t-T0-p[6]); P=g@Rm.T+p[3:6]; uv,vis=project(P,cam); vis&=ok
    # pixel scale: project a point offset by the span sideways
    side=np.cross(P,[0,0,1.0]); side/=np.linalg.norm(side,axis=1,keepdims=True)+1e-9
    uv2,_=project(P+side*SPAN[s],cam); size=np.clip(np.hypot(*(uv2-uv).T),4,200)
    return [dict(img=os.path.basename(x),t=float(tt),u=float(a),v=float(b),vis=bool(vv),range=float(np.linalg.norm(q)),size=float(sz),block=int((tt-T0)//10))
            for x,tt,(a,b),vv,q,sz in zip(ims,t,uv,vis,P,size)]
if __name__=="__main__":
    for s in sys.argv[1:]:
        L=labels(s); json.dump(L,open(f"lab_{s}.json","w")); v=[l for l in L if l["vis"]]
        print(s,len(L),"visible",len(v),"size px med",np.median([l["size"] for l in v]).round(1),"range med",np.median([l["range"] for l in v]).round(1))
