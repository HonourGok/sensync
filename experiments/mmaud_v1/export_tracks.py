"""Frame-by-frame output: per image time, fused 3D position/velocity, step since the previous frame (m and px), and where it will be in 1 s."""
import json, csv, numpy as np
from track_eval import track3d, track2d, cam_pose, project, cam
from common import *
for s in SEQS:
    Tg,G=load_gt(s); L=json.load(open(f"lab_{s}.json")); Rm,T,lag=cam_pose(s)
    et=np.array([l["t"]-lag for l in L]); g,ok=gt_at(Tg,G,et); et=et[ok]
    F,_=track3d(s,"fusion","aligned",et); P2=track2d(s,et); prev=None; rows=[]
    pix=lambda X:project(np.atleast_2d(X)@Rm.T+T,cam)[0][0]
    for t in et:
        if t not in F and t not in P2: prev=None; continue
        r=dict(t_leica=round(t,3))
        if t in F:
            x,sd=F[t]; u,v=pix(x[:3]); p1=x[:3]+x[3:]*1.0; pu,pv=pix(p1)
            r.update(x=x[0],y=x[1],z=x[2],vx=x[3],vy=x[4],vz=x[5],speed_mps=np.linalg.norm(x[3:]),sigma_m=sd,u=u,v=v,
                     pred1s_x=p1[0],pred1s_y=p1[1],pred1s_z=p1[2],pred1s_u=pu,pred1s_v=pv)
            if prev is not None and "x" in prev: r["step_m"]=float(np.linalg.norm(x[:3]-np.array([prev["x"],prev["y"],prev["z"]])))
        if t in P2:
            q=P2[t]; r.update(img_u=q[0],img_v=q[1],img_du_px_s=q[2],img_dv_px_s=q[3],img_pred1s_u=q[0]+q[2],img_pred1s_v=q[1]+q[3])
            if prev is not None and "img_u" in prev: r["step_px"]=float(np.hypot(q[0]-prev["img_u"],q[1]-prev["img_v"]))
        gg=gt_at(Tg,G,np.array([t]))[0][0]; r.update(gt_x=gg[0],gt_y=gg[1],gt_z=gg[2])
        rows.append({k:(round(float(v),4) if not isinstance(v,str) else v) for k,v in r.items()}); prev=r
    keys=sorted({k for r in rows for k in r},key=lambda k:(k!="t_leica",k))
    with open(f"track_{s}.csv","w",newline="") as fh:
        w=csv.DictWriter(fh,keys); w.writeheader(); w.writerows(rows)
    print(s,len(rows),"rows")
