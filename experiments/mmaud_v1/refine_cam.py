"""Stage 2b: refine Leica->camera (6-DoF + clock offset) from 3D-to-image correspondences (GT 3D, dark blob near the projection),
initialised from the radar chain. Fit on even 10 s blocks, report on odd blocks. Writes cam_calib.json."""
import json, sys, glob, os, cv2, numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
from cam import load_cam, project, T_CR
from common import *
from labels import blob_near
A=json.load(open("align_radar.json")); cam=load_cam()
def init(s):
    a=A[s]["age"]; R=np.array(a["R"]); t=np.array(a["t"]); Rc=R.T; Tc=-R.T@t+T_CR; return Rc,Tc   # cam = Rc g + Tc
def proj(p,g): return project(g@Rot.from_rotvec(p[:3]).as_matrix().T+p[3:6],cam)[0]
def fit(s, iters=3):
    Tg,G=load_gt(s); T0=Tg[0]; Tg=Tg-T0; ims=sorted(glob.glob(f"imgL/{s}/*.jpg")); t=np.array([float(os.path.basename(p)[:-4]) for p in ims])-T0
    grays={}
    Rc,Tc=init(s); p=np.r_[Rot.from_matrix(Rc).as_rotvec(),Tc,0.0]
    for it in range(iters):
        g,ok=gt_at(Tg,G,t-p[6]); uv,vis=project(g@Rot.from_rotvec(p[:3]).as_matrix().T+p[3:6],cam); vis&=ok
        obs=np.full((len(t),2),np.nan); r=[80,40,25][it]
        for i in np.where(vis)[0]:
            if i not in grays: grays[i]=cv2.imread(ims[i],cv2.IMREAD_GRAYSCALE)
            b=blob_near(grays[i],uv[i],r)
            if b and b[2]>35: obs[i]=b[:2]
        has=~np.isnan(obs[:,0]); even=(((t)//10).astype(int)%2==0)
        sel=has&even
        def res(q):
            gg,_=gt_at(Tg,G,t[sel]-q[6]); return (proj(q,gg)-obs[sel]).ravel()
        p=least_squares(res,p,loss="soft_l1",f_scale=3.0,x_scale=np.r_[0.01,0.01,0.01,0.05,0.05,0.05,0.02]).x
    gg,ok=gt_at(Tg,G,t-p[6]); uv=proj(p,gg); e=np.hypot(*(uv-obs).T)
    odd=has&~even&ok
    return p, dict(n_corr_fit=int(sel.sum()),n_eval=int(odd.sum()),cam_minus_gt_s=float(p[6]),eval_med_px=float(np.median(e[odd])),
                   eval_p90_px=float(np.percentile(e[odd],90)),eval_lt10=float((e[odd]<10).mean()),
                   init_vs_refined_rot_deg=float(np.degrees(np.linalg.norm((Rot.from_rotvec(p[:3])*Rot.from_matrix(init(s)[0]).inv()).as_rotvec()))))
if __name__=="__main__":
    out=json.load(open("cam_calib.json")) if os.path.exists("cam_calib.json") else {}
    for s in sys.argv[1:]:
        p,m=fit(s); out[s]=dict(p=p.tolist(),**m); print(s,{k:round(v,3) if isinstance(v,float) else v for k,v in m.items()},flush=True)
    json.dump(out,open("cam_calib.json","w"),indent=1)
