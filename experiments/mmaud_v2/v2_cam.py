"""V2 Leica->camera: init from radar chain + CAD, refine 6-DoF + clock offset on dark-blob correspondences (even blocks), report odd blocks.
Then labels per image (u, v, visible, range, size)."""
import json, sys, os, cv2, numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
from cam import load_cam, project, T_CR
from v2common import *
cam=load_cam(); K=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(21,21))
SPAN={"m300":0.81,"m30":0.67,"p4":0.35}
def blob_near(gray,uv,r):
    u,v=int(uv[0]),int(uv[1]); x0,y0=max(u-r,0),max(v-r,0); x1,y1=min(u+r,1280),min(v+r,960)
    if x1-x0<10 or y1-y0<10: return None
    bh=cv2.morphologyEx(gray[y0:y1,x0:x1],cv2.MORPH_BLACKHAT,K); m=bh.max()
    if m<25: return None
    yy,xx=np.unravel_index(bh.argmax(),bh.shape); return (int(x0+xx),int(y0+yy),float(m))
def fit(s, A, init=None):
    a=A[s]["age"]; R=np.array(a["R"]); t=np.array(a["t"]); Rc=R.T; Tc=-R.T@t+T_CR
    if init is not None: Rc=Rot.from_rotvec(init[:3]).as_matrix(); Tc=np.array(init[3:6])
    Tg,G=load_gt(s); T0=Tg[0]; Tg=Tg-T0; ims=images(s); ti=np.array([float(os.path.basename(p)[:-4]) for p in ims])-T0
    p=np.r_[Rot.from_matrix(Rc).as_rotvec(),Tc,(init[6] if init is not None else 0.0)]; grays={}
    P=lambda q,g:project(g@Rot.from_rotvec(q[:3]).as_matrix().T+q[3:6],cam)
    for it,r in enumerate((100,50,25)):
        g,ok=gt_at(Tg,G,ti-p[6]); uv,vis=P(p,g); vis&=ok; obs=np.full((len(ti),2),np.nan)
        for i in np.where(vis)[0]:
            if i not in grays: grays[i]=cv2.imread(ims[i],cv2.IMREAD_GRAYSCALE)
            b=blob_near(grays[i],uv[i],r)
            if b and b[2]>35: obs[i]=b[:2]
        has=~np.isnan(obs[:,0]); even=((ti//10).astype(int)%2==0); sel=has&even
        if sel.sum()<20: break
        res=lambda q:(P(q,gt_at(Tg,G,ti[sel]-q[6])[0])[0]-obs[sel]).ravel()
        p=least_squares(res,p,loss="soft_l1",f_scale=3.0,x_scale=np.r_[0.01,0.01,0.01,0.05,0.05,0.05,0.02]).x
    g,ok=gt_at(Tg,G,ti-p[6]); uv,vis=P(p,g); e=np.hypot(*(uv-obs).T); odd=has&~even&ok
    m=dict(n_fit=int(sel.sum()),n_eval=int(odd.sum()),cam_minus_gt_s=float(p[6]),eval_med_px=float(np.median(e[odd])) if odd.any() else None,
           eval_lt10=float((e[odd]<10).mean()) if odd.any() else None, init_rot_change_deg=float(np.degrees(np.linalg.norm((Rot.from_rotvec(p[:3])*Rot.from_matrix(Rc).inv()).as_rotvec()))))
    return p,m
def labels(s,p):
    Rm=Rot.from_rotvec(p[:3]).as_matrix(); Tg,G=load_gt(s); T0=Tg[0]; ims=images(s); t=np.array([float(os.path.basename(x)[:-4]) for x in ims])
    g,ok=gt_at(Tg-T0,G,t-T0-p[6]); X=g@Rm.T+p[3:6]; uv,vis=project(X,cam); vis&=ok
    side=np.cross(X,[0,0,1.0]); side/=np.linalg.norm(side,axis=1,keepdims=True)+1e-9; uv2,_=project(X+side*SPAN[s.rstrip("12").rstrip("s")],cam)
    size=np.clip(np.hypot(*(uv2-uv).T),3,200)
    return [dict(img=os.path.basename(x),t=float(tt),u=float(a),v=float(b),vis=bool(vv),range=float(np.linalg.norm(q)),size=float(sz),block=int((tt-T0)//10))
            for x,tt,(a,b),vv,q,sz in zip(ims,t,uv,vis,X,size)]
if __name__=="__main__":
    A=json.load(open("align_radar.json")); C=json.load(open("cam_calib.json")) if os.path.exists("cam_calib.json") else {}
    import os
    INIT=os.environ.get("INIT_FROM")
    for s in sys.argv[1:]:
        p,m=fit(s,A,None if not INIT else np.array(C[INIT]["p"])); C[s]=dict(p=p.tolist(),**m); print(s,m,flush=True)
        L=labels(s,p); json.dump(L,open(f"lab_{s}.json","w")); v=[l for l in L if l["vis"]]
        print("  labels",len(L),"visible",len(v),"size px med",round(np.median([l["size"] for l in v]),1),"range med",round(np.median([l["range"] for l in v]),1))
    json.dump(C,open("cam_calib.json","w"),indent=1)
