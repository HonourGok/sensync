"""Tracking + prediction on V2/V3 with the V1 tracker and evaluation code unchanged (same EKF, gates, noise; nothing tuned on V2).
Image measurements: best candidate per image from CNN scores (pA = trained on V1 only, or pC = V1 + other V2 sessions), p >= 0.5."""
import sys, json, numpy as np
sys.path.insert(0,"/home/claude/mmaud_fusion")
import track_eval as TE
from scipy.spatial.transform import Rotation as Rot
from v2common import load_gt, gt_at
SCORES=sys.argv[1]; SESS=sys.argv[2:]
C=json.load(open("cam_calib.json"))
def cam_pose(s):
    p=np.array(C[s]["p"]); return Rot.from_rotvec(p[:3]).as_matrix(),p[3:6],p[6]
def measurements(s, radar_time="aligned", img_thr=0.5):
    Rm,T,lag=cam_pose(s); r=np.load(f"radar_fus_{s}.npz"); M=[]
    tr=r["tgt"] if radar_time=="aligned" else r["t_header"]
    M+=[(t,"radar",g) for t,g in zip(tr,r["g"])]
    c=np.load(f"cand_{s}.npz"); L=json.load(open(f"lab_{s}.json")); p=np.load(f"p{SCORES}_{s}.npy"); img=c["img"]
    o=np.lexsort((p,img)); last=np.r_[img[o][1:]!=img[o][:-1],True]
    for j in o[last]:
        if p[j]>=img_thr: M.append((L[img[j]]["t"]-lag,"image",c["pos"][j].astype(float)))
    M.sort(key=lambda m:m[0]); return M,(Rm,T,lag)
TE.measurements=measurements; TE.cam_pose=cam_pose; TE.load_gt=load_gt; TE.gt_at=gt_at
out={}
for s in SESS:
    out[s]=TE.evaluate(s)
    for k,v in out[s].items(): print(s,k,{a:round(b,2) for a,b in v.items()},flush=True)
json.dump(out,open(f"track_v2_{SCORES}_{'_'.join(SESS)}.json","w"),indent=1)
