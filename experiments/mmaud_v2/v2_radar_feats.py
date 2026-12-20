"""Radar detection features (cluster around the detection centroid, raw scan with channels Doppler/Range/Power), truth flag (<0.5 m from
GT, aligned), time on the camera clock, projection into the image."""
import json, sys, numpy as np
from scipy.spatial.transform import Rotation as Rot
from cam import load_cam, project
from v2common import *
A=json.load(open("align_radar.json")); C=json.load(open("cam_calib.json")); cam=load_cam()
def stats(x): return [np.mean(x),np.std(x),np.min(x),np.max(x),np.median(x)] if len(x) else [np.nan]*5
def run(s):
    d=np.load(f"radar_det_{s}.npz"); a=A[s]["age"]; Rr=np.array(a["R"]); tr_=np.array(a["t"]); lag=a["lag_s"]
    p=np.array(C[s]["p"]); Rm=Rot.from_rotvec(p[:3]).as_matrix(); Tg,G=load_gt(s); src="radar_fit"
    # two candidate radar->Leica transforms: radar-only fit, or the camera chain (radar = cam - T_CR, lag refit); keep the one that
    # explains more detections (few radar detections in V2 make the radar-only fit weak in some sessions)
    from cam import T_CR
    frac=lambda R_,t_,L:np.mean(np.linalg.norm(d["c"]@R_.T+t_-gt_at(Tg,G,d["t_age"]-L)[0],axis=1)<0.5)
    Rc_=Rm.T; tc_=-Rm.T@(p[3:6]-T_CR); fc,Lc=max((frac(Rc_,tc_,L),L) for L in np.arange(-1,2.01,0.05))
    if fc>frac(Rr,tr_,lag): Rr,tr_,lag,src=Rc_,tc_,Lc,"camera_chain"
    tg=d["t_age"]-lag; g=d["c"]@Rr.T+tr_; uv,vis=project(g@Rm.T+p[3:6],cam)
    gt,ok=gt_at(Tg,G,tg); err=np.linalg.norm(g-gt,axis=1); true=ok&(err<0.5)
    ts,R,CH=load_radar(s); idx=np.searchsorted(ts,d["t"]-1e-4); F=[]
    for i,c in zip(idx,d["c"]):
        i=min(i,len(R)-1); q=R[i]; m=np.linalg.norm(q-c,axis=1)<1.0; ch=CH[i]
        rng=np.linalg.norm(c); sd=q[m].std(0) if m.sum()>1 else np.zeros(3)
        dop=ch["Doppler"][m] if "Doppler" in ch else []; pw=ch["Power"][m] if "Power" in ch else []
        F.append([m.sum(),m.sum()*rng**2/100,*sd,np.linalg.norm(sd)/max(rng,1e-3),*stats(np.abs(dop)),*stats(pw),
                  (np.mean(pw)+40*np.log10(max(rng,0.5))) if len(pw) else np.nan,                 # power corrected for range^4 (RCS-like)
                  len(np.unique(np.round(dop,2))) if len(dop) else 0])
    np.savez(f"radar_fus_{s}.npz",Rr=Rr,tr=tr_,lag=lag,g=g,t_header=d["t"],tcam=tg+p[6],tgt=tg,uv=uv,vis=vis,F=np.array(F,np.float32),true=true,err=err,rng=np.linalg.norm(d["c"],axis=1))
    print(s,src,"lag %.2f"%lag,"radar dets",len(tg),"true",round(true.mean(),3),"in image",round(vis.mean(),3),flush=True)
if __name__=="__main__":
    for s in sys.argv[1:]: run(s)
