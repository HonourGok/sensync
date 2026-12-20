"""V2/V3 session: radar detections (sensync.detect, age-corrected), lag + Leica->radar rigid fit (even 10 s blocks), evaluated on odd blocks."""
import json, sys, numpy as np
sys.path.insert(0,"/home/claude/sensync")
from sensync.detect import detect_scans, age_corrected_times, estimate_lag, fit_rigid
from v2common import *
def align(s):
    tr,R,CH=load_radar(s); Tg,G=load_gt(s)
    t_ns=np.concatenate([np.full(len(r),int(round(t*1e9)),np.int64) for t,r in zip(tr,R)]); xyz=np.concatenate([r.reshape(-1,3) for r in R])
    td,C,N,A=detect_scans(t_ns,xyz,return_age=True,dedupe=True); td=td/1e9; tc=age_corrected_times(td,A)
    cal=(((td-Tg[0])//10).astype(int)%2==0); ev=~cal; out=dict(n_scans=len(tr),n_det=len(td))
    for name,tt in (("raw",td),("age",tc)):
        L=estimate_lag(tt[cal],C[cal],Tg,G,lags=np.arange(-3,3.01,0.05))
        g,ok=gt_at(Tg,G,tt[cal]-L["lag_s"]); Rr,t_,e,keep=fit_rigid(C[cal][ok],g[ok])
        g2,ok2=gt_at(Tg,G,tt[ev]-L["lag_s"]); e2=np.linalg.norm(C[ev][ok2]@Rr.T+t_-g2[ok2],axis=1)
        g0,ok0=gt_at(Tg,G,tt[ev]); e0=np.linalg.norm(C[ev][ok0]@Rr.T+t_-g0[ok0],axis=1)
        out[name]=dict(lag_s=L["lag_s"],cal_inliers=L["inliers"],eval_med_err_m=float(np.median(e2)),eval_in05=float((e2<0.5).mean()),
                       nolag_med_err_m=float(np.median(e0)),nolag_in05=float((e0<0.5).mean()),R=Rr.tolist(),t=t_.tolist())
    np.savez(f"radar_det_{s}.npz",t=td,t_age=tc,c=C,n=N,age=A)
    return out
if __name__=="__main__":
    import os
    res=json.load(open("align_radar.json")) if os.path.exists("align_radar.json") else {}
    for s in sys.argv[1:]:
        res[s]=align(s); o=res[s]
        print(s,o["n_det"],"/",o["n_scans"],{k:{kk:round(v,3) for kk,v in o[k].items() if kk not in("R","t")} for k in ("raw","age")},flush=True)
    json.dump(res,open("align_radar.json","w"),indent=1)
