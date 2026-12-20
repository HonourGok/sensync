"""Stage 5 evaluation: every method is read out at the same instants (all image times with GT), so coverage and error are comparable.
Methods: image-only pixel KF (2D CV), radar-only 3D KF, fusion 3D EKF (sensync-aligned radar time), fusion with raw radar time.
Track alive only if last accepted measurement < 3 s ago (and for 3D: position sigma < 2 m, the filter's own confidence).
Prediction: constant-velocity extrapolation H = 0.5 / 1 / 2 s ahead vs GT; baseline 'static' (drone stays where it is)."""
import json, sys, numpy as np
from tracker import EKF, measurements, h_pix, cam_pose
from cam import project, load_cam
from common import *
HS=(0.5,1.0,2.0); cam=load_cam()
def track3d(s, mode, radar_time, eval_t, q=2.0, sig_r=0.25, sig_px=3.0, sig_vr=0.5, img_thr=0.5):
    M,(Rm,T,lag)=measurements(s,radar_time,img_thr); E=[(t,"eval",None) for t in eval_t]
    ev=sorted(M+E,key=lambda m:(m[0],m[1]!="eval")); f=EKF(q); last_r=last_ok=-1e9; out={}
    c0=-Rm.T@T
    for t,kind,z in ev:
        if kind=="eval":
            if f.x is None or t-last_ok>3.0: continue
            f.predict(t); sd=np.sqrt(np.abs(np.diag(f.P)[:3])).max()
            if sd<2.0: out[t]=(f.x.copy(),sd)
            continue
        if (kind=="image" and mode=="radar_only"): continue
        if f.x is None or t-last_ok>3.0:
            if kind=="radar": f.x=np.r_[z,0,0,0]; f.P=np.diag([sig_r**2]*3+[3.0**2]*3); f.t=t; last_r=last_ok=t
            else: f.x=None
            continue
        f.predict(t)
        if kind=="radar":
            ok=f.update(z,np.c_[np.eye(3),np.zeros((3,3))],np.eye(3)*sig_r**2,f.x[:3],16.3)
            if not ok and t-last_r>1.5: f.x[:3]=z; f.P[:3,:3]=np.eye(3)*sig_r**2; f.P[3:,3:]=np.eye(3)*4.0; ok=True
            if ok: last_r=t
        else:
            hx=h_pix(f.x,Rm,T); H=np.zeros((2,6))
            for i in range(3):
                dx=np.zeros(6); dx[i]=1e-3; H[:,i]=(h_pix(f.x+dx,Rm,T)-hx)/1e-3
            ok=f.update(z,H,np.eye(2)*sig_px**2,hx,13.8)
            if ok and t-last_r>0.5:
                u=f.x[:3]-c0; u/=np.linalg.norm(u); Hr=np.r_[np.zeros(3),u][None]; f.update(np.zeros(1),Hr,np.eye(1)*sig_vr**2,Hr@f.x,1e9)
        if ok: last_ok=t
    return out,(Rm,T)
def track2d(s, eval_t, q=150.0, sig_px=3.0, img_thr=0.5):
    M,(Rm,T,lag)=measurements(s,"aligned",img_thr); M=[m for m in M if m[1]=="image"]+[(t,"eval",None) for t in eval_t]
    M.sort(key=lambda m:(m[0],m[1]!="eval")); x=P=None; tl=None; last_ok=-1e9; out={}
    for t,kind,z in M:
        if x is not None:
            dt=t-tl
            if dt>0:
                F=np.eye(4); F[:2,2:]=np.eye(2)*dt; G=np.r_[np.eye(2)*dt*dt/2,np.eye(2)*dt]; x=F@x; P=F@P@F.T+G@G.T*q**2; tl=t
        if kind=="eval":
            if x is not None and t-last_ok<=3.0: out[t]=x.copy()
            continue
        if x is None or t-last_ok>3.0: x=np.r_[z,0,0]; P=np.diag([9,9,200**2,200**2]); tl=t; last_ok=t; continue
        H=np.c_[np.eye(2),np.zeros((2,2))]; y=z-x[:2]; S=H@P@H.T+np.eye(2)*sig_px**2
        if y@np.linalg.solve(S,y)>13.8: continue
        K=P@H.T@np.linalg.inv(S); x=x+K@y; P=(np.eye(4)-K@H)@P; last_ok=t
    return out
def evaluate(s):
    Tg,G=load_gt(s); L=json.load(open(f"lab_{s}.json")); Rm,T,lag=cam_pose(s)
    et=np.array([l["t"]-lag for l in L]); g,ok=gt_at(Tg,G,et); et=et[ok]
    pix=lambda X:project(X@Rm.T+T,cam)[0]
    gpx=pix(gt_at(Tg,G,et)[0]); res={}; PERT={}
    def score(name,est,is3d):
        ts=np.array([t for t in et if t in est]); r=dict(coverage=len(ts)/len(et))
        if not len(ts): res[name]=r; return
        gt0,_=gt_at(Tg,G,ts); idx=np.searchsorted(et,ts)
        if is3d:
            X=np.array([est[t][0] for t in ts]); PERT[name]=dict(zip(ts,np.linalg.norm(X[:,:3]-gt0,axis=1))); r["err3d_med"]=float(np.median(np.linalg.norm(X[:,:3]-gt0,axis=1)))
            r["err3d_p90"]=float(np.percentile(np.linalg.norm(X[:,:3]-gt0,axis=1),90))
            gv=(gt_at(Tg,G,ts+0.25)[0]-gt_at(Tg,G,ts-0.25)[0])/0.5; r["speed_err_med"]=float(np.median(np.abs(np.linalg.norm(X[:,3:],axis=1)-np.linalg.norm(gv,axis=1))))
            r["px_med"]=float(np.median(np.hypot(*(pix(X[:,:3])-gpx[idx]).T)))
            for H in HS:
                gH,okH=gt_at(Tg,G,ts+H); P=X[:,:3]+X[:,3:]*H
                r[f"pred{H}_cv_m"]=float(np.median(np.linalg.norm(P-gH,axis=1)[okH])); r[f"pred{H}_static_m"]=float(np.median(np.linalg.norm(X[:,:3]-gH,axis=1)[okH]))
                r[f"pred{H}_cv_px"]=float(np.median(np.hypot(*(pix(P[okH])-pix(gH[okH])).T)))
        else:
            X=np.array([est[t] for t in ts]); r["px_med"]=float(np.median(np.hypot(*(X[:,:2]-gpx[idx]).T)))
            for H in HS:
                gH,okH=gt_at(Tg,G,ts+H); gp=pix(gH[okH]); P=X[okH,:2]+X[okH,2:]*H
                r[f"pred{H}_cv_px"]=float(np.median(np.hypot(*(P-gp).T))); r[f"pred{H}_static_px"]=float(np.median(np.hypot(*(X[okH,:2]-gp).T)))
        res[name]=r
    score("image_only_2d",track2d(s,et),False)
    for name,mode,rt in (("radar_only","radar_only","aligned"),("fusion","fusion","aligned"),("fusion_raw_time","fusion","raw"),("radar_only_raw_time","radar_only","raw")):
        score(name,track3d(s,mode,rt,et)[0],True)
    com=set(PERT["radar_only"])&set(PERT["fusion"])&set(PERT["fusion_raw_time"])
    res["common_frames"]={"n":len(com),**{k:float(np.median([PERT[k][t] for t in com])) for k in ("radar_only","fusion","fusion_raw_time")}}
    return res
if __name__=="__main__":
    out={}
    for s in sys.argv[1:] or SEQS:
        out[s]=evaluate(s)
        for k,v in out[s].items(): print(s,k,{a:round(b,2) for a,b in v.items()},flush=True)
    json.dump(out,open(f"track_results_{'_'.join(sys.argv[1:]) or 'all'}.json","w"),indent=1)
