"""Detection on V2/V3 (5 sessions). CNN scores from: A) trained on all of V1 (other site/day) ; C) V1 + the other 4 V2 sessions.
Fusion rule and its parameters (w=3, sigma=10 px, W=0.25 s) are the ones chosen on V1 -> nothing tuned on V2.
Evaluated on images where the drone is detectable (projected size >= 5 px, inside the fisheye circle) + images without the drone in view."""
import sys, json, numpy as np
sys.path.insert(0,"/home/claude/mmaud_fusion")
from cnn import train, predict
from detect_exp import per_image, ap, prf
from v2common import *
V2S=["m300s1","m300s2","m30s1","m30s2","p4s2"]; V1S=["Avata","M300","Mavic2","Mavic3","Pham4"]; V1D="/home/claude/mmaud_fusion"
W=0.25; WF,SG=3.0,10.0
def radar_feat(s,pos,img_t,mode):
    r=np.load(f"radar_fus_{s}.npz"); C=json.load(open("cam_calib.json"))
    t=r["tcam"].copy() if mode!="raw" else np.load(f"radar_det_{s}.npz")["t"]+C[s]["cam_minus_gt_s"]
    if mode.startswith("shift_"): t=t+float(mode[6:])
    o=np.argsort(t); t=t[o]; uv=r["uv"][o]; out=np.full(len(pos),999.0); lo=np.searchsorted(t,img_t-W); hi=np.searchsorted(t,img_t+W)
    for k in np.where(hi>lo)[0]: out[k]=np.hypot(*(uv[lo[k]:hi[k]]-pos[k]).T).min()
    return out
def sample(path,rng,neg=0.08):
    c=np.load(path); y=c["y"]; k=(y==1)|(rng.random(len(y))<neg); return c["crops"][k],y[k]
def evalset(s,p):
    c=np.load(f"cand_{s}.npz"); L=json.load(open(f"lab_{s}.json")); it=np.array([l["t"] for l in L])[c["img"]]
    det=np.array([l["vis"] and l["size"]>=5 and np.hypot(l["u"]-615,l["v"]-507)<470 for l in L]); vis=np.array([l["vis"] for l in L])
    keep=det|~vis                                          # drop images where the drone is in view but too small/at the rim
    lg=lambda q:np.log(q+1e-6)-np.log(1-q+1e-6); r={}
    def score(sc,name):
        b=per_image(sc,c["img"],c["y"],L); b=(b[0][keep],b[1][keep],det[keep]); P,R,F=prf(*b,0.5); r[name]=dict(AP=ap(*b),P=P,R=R,F1=F)
        has=np.zeros(len(L),bool); has[c["img"][dist<999]]=True; k2=keep&has
        r[name]["AP_radar_frames"]=ap(b[0][has[keep]],b[1][has[keep]],det[keep][has[keep]]); r[name]["n_radar_frames"]=int(k2.sum())
    dist=radar_feat(s,c["pos"],it,"aligned"); score(p,"image")
    for m in ("aligned","raw","shift_-0.5","shift_0.5","shift_1.0"):
        dist=radar_feat(s,c["pos"],it,m); score(1/(1+np.exp(-(lg(p)+WF*np.exp(-(dist/SG)**2)))),"fusion_"+m)
    r["n_images_eval"]=int(keep.sum()); r["n_detectable"]=int(det.sum()); return r
if __name__=="__main__":
    mode=sys.argv[1]; rng=np.random.default_rng(0); res={}
    if mode=="A":
        X,Y=zip(*[sample(f"{V1D}/cand_{s}.npz",rng) for s in V1S]); m=train(np.concatenate(X),np.concatenate(Y),epochs=6)
        for s in V2S:
            p=predict(m,np.load(f"cand_{s}.npz")["crops"])[:,1]; np.save(f"pA_{s}.npy",p); res[s]=evalset(s,p); print("A",s,{k:(round(v['AP'],3),round(v['AP_radar_frames'],3)) if isinstance(v,dict) else v for k,v in res[s].items()},flush=True)
    else:
        V1X,V1Y=zip(*[sample(f"{V1D}/cand_{s}.npz",rng) for s in V1S])
        for s in V2S:
            X2,Y2=zip(*[sample(f"cand_{q}.npz",rng) for q in V2S if q!=s])
            m=train(np.concatenate(V1X+X2),np.concatenate(V1Y+Y2),epochs=6); p=predict(m,np.load(f"cand_{s}.npz")["crops"])[:,1]; np.save(f"pC_{s}.npy",p)
            res[s]=evalset(s,p); print("C",s,{k:(round(v['AP'],3),round(v['AP_radar_frames'],3)) if isinstance(v,dict) else v for k,v in res[s].items()},flush=True)
    json.dump(res,open(f"det_v2_{mode}.json","w"),indent=1)
