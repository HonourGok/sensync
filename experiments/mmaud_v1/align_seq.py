"""Stage 1: radar detections (sensync.detect), radar clock lag (sensync), Leica->radar rigid fit on the calibration split, evaluated on the rest."""
import json, sys, numpy as np
sys.path.insert(0,"/home/claude/sensync")
from sensync.detect import detect_scans, age_corrected_times, estimate_lag, fit_rigid
from common import *
res={}
for s in SEQS:
    tr,R=load_dir(s,"radar_enhance_pcl"); Tg,G=load_gt(s)
    t_ns=np.concatenate([np.full(len(r),int(round(t*1e9)),np.int64) for t,r in zip(tr,R)]); xyz=np.concatenate([r.reshape(-1,3) for r in R]).astype(float)
    td,C,N,A=detect_scans(t_ns,xyz,return_age=True,dedupe=True); td=td/1e9
    tc=age_corrected_times(td,A)
    cal=(((td-Tg[0])//10).astype(int)%2==0); ev=~cal   # interleaved 10 s blocks: even=calibration, odd=evaluation
    out={"n_scans":len(tr),"n_det":len(td)}
    for name,tt in (("raw",td),("age",tc)):
        L=estimate_lag(tt[cal],C[cal],Tg,G,lags=np.arange(-2.5,2.51,0.05))
        g,ok=gt_at(Tg,G,tt[cal]-L["lag_s"]); Rr,tt_,e,keep=fit_rigid(C[cal][ok],g[ok])      # gt = Rr det + tt_
        g2,ok2=gt_at(Tg,G,tt[ev]-L["lag_s"]); e2=np.linalg.norm(C[ev][ok2]@Rr.T+tt_-g2[ok2],axis=1)
        g0,ok0=gt_at(Tg,G,tt[ev]); e0=np.linalg.norm(C[ev][ok0]@Rr.T+tt_-g0[ok0],axis=1)           # same transform, lag ignored
        out[name]=dict(lag_s=L["lag_s"],cal_inliers=L["inliers"],eval_med_err_m=float(np.median(e2)),eval_inlier_05=float((e2<0.5).mean()),
                       eval_med_err_nolag_m=float(np.median(e0)),eval_inlier_05_nolag=float((e0<0.5).mean()),R=Rr.tolist(),t=tt_.tolist(),
                       yaw_deg=float(np.degrees(np.arctan2(Rr[1,0],Rr[0,0]))))
    res[s]=out
    print(s,out["n_det"],"/",out["n_scans"],{k:{kk:(round(v,3) if isinstance(v,float) else v) for kk,v in out[k].items() if kk not in("R","t")} for k in("raw","age")},flush=True)
    np.savez(f"radar_det_{s}.npz",t=td,t_age=tc,c=C,n=N,age=A)
json.dump(res,open("align_radar.json","w"),indent=1)
