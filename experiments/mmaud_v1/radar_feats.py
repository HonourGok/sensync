"""Radar detections -> (a) camera-frame projection for fusion, (b) shape features for classification, (c) truth flag (<0.5 m from GT)."""
import json, numpy as np
from scipy.spatial.transform import Rotation as Rot
from cam import load_cam, project
from common import *
AR=json.load(open("align_radar.json")); CC=json.load(open("cam_calib.json")); cam=load_cam()
def run(s):
    d=np.load(f"radar_det_{s}.npz"); a=AR[s]["age"]; Rr=np.array(a["R"]); tr=np.array(a["t"]); lag=a["lag_s"]
    tg=d["t_age"]-lag                                   # radar detection time on the Leica clock
    g=d["c"]@Rr.T+tr                                    # radar centroid in Leica frame
    p=np.array(CC[s]["p"]); Rm=Rot.from_rotvec(p[:3]).as_matrix(); P=g@Rm.T+p[3:6]; uv,vis=project(P,cam)
    tcam=tg+p[6]                                        # same instant on the camera clock
    Tg,G=load_gt(s); gt,ok=gt_at(Tg,G,tg); err=np.linalg.norm(g-gt,axis=1); true=ok&(err<0.5)
    # shape features from the raw scan around the centroid
    tr_,Rs=load_dir(s,"radar_enhance_pcl"); idx=np.searchsorted(tr_,d["t"]-1e-4); F=[]
    for i,c in zip(idx,d["c"]):
        q=np.unique(np.round(Rs[min(i,len(Rs)-1)].reshape(-1,3),2),axis=0); q=q[np.linalg.norm(q-c,axis=1)<1.0]
        rng=np.linalg.norm(c); sd=q.std(0) if len(q)>1 else np.zeros(3)
        F.append([len(q),len(q)*rng**2/100,*sd,np.linalg.norm(sd)/max(rng,1e-3),*(np.ptp(q,0) if len(q) else np.zeros(3))])
    np.savez(f"radar_fus_{s}.npz",tcam=tcam,uv=uv,vis=vis,F=np.array(F,np.float32),true=true,err=err,rng=np.linalg.norm(d["c"],axis=1))
    print(s,"radar dets",len(tg),"true(<0.5m)",round(true.mean(),3),"in image",round(vis.mean(),3),flush=True)
if __name__=="__main__":
    for s in SEQS: run(s)
