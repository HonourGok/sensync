"""Stage 3: drone detection in the fisheye image, image-only vs image+radar fusion. Leave-one-sequence-out (train 4, test 1).
Per image the best-scoring candidate above a threshold is the detection. Metrics over images: AP (score-ranked, a detection is
correct within max(6, size/2) px of the projected label), and P/R/F1 at the threshold chosen on the training folds (max F1).
Radar feature per candidate: pixel distance to the nearest radar projection within +-W s (none -> 999) and that detection's age.
Timing modes: 'aligned' (sensync: point-age correction + lag), 'raw' (radar header stamps), 'shift_X' (aligned + X s error)."""
import json, sys, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from common import SEQS
W=0.25
def radar_feat(s, pos, img_t, mode):
    r=np.load(f"radar_fus_{s}.npz"); t=r["tcam"].copy()
    if mode=="raw":
        d=np.load(f"radar_det_{s}.npz"); t=d["t"]+json.load(open("cam_calib.json"))[s]["p"][6]   # header stamp, no lag/age correction
    elif mode.startswith("shift_"): t=t+float(mode[6:])
    o=np.argsort(t); t=t[o]; uv=r["uv"][o]; out=np.full((len(pos),2),999.0)
    lo=np.searchsorted(t,img_t-W); hi=np.searchsorted(t,img_t+W)
    for k in range(len(pos)):
        if hi[k]>lo[k]:
            dd=np.hypot(*(uv[lo[k]:hi[k]]-pos[k]).T); j=dd.argmin(); out[k]=(dd[j],abs(t[lo[k]+j]-img_t[k]))
    return out
def load(s, mode=None):
    c=np.load(f"cand_{s}.npz"); L=json.load(open(f"lab_{s}.json")); it=np.array([l["t"] for l in L])[c["img"]]
    X=c["F"]
    if mode: X=np.c_[X,radar_feat(s,c["pos"],it,mode)]
    return X,c["y"],c["img"],L
def per_image(score,img,y,L):
    n=len(L); best=np.full(n,-np.inf); hit=np.zeros(n,bool)
    o=np.lexsort((score,img)); last=np.r_[img[o][1:]!=img[o][:-1],True]; k=o[last]   # best candidate per image
    best[img[k]]=score[k]; hit[img[k]]=y[k]==1
    vis=np.array([l["vis"] for l in L]); return best,hit,vis
def ap(best,hit,vis):
    o=np.argsort(-best); tp=np.cumsum(hit[o]); prec=tp/np.arange(1,len(o)+1); rec=tp/max(vis.sum(),1)
    return float(np.sum(np.diff(np.r_[0,rec])*prec))
def prf(best,hit,vis,thr):
    det=best>=thr; tp=(det&hit).sum(); P=tp/max(det.sum(),1); R=tp/max(vis.sum(),1); return P,R,2*P*R/max(P+R,1e-9)
def run(mode):
    data={s:load(s,mode) for s in SEQS}; res={}
    for test in SEQS:
        tr=[s for s in SEQS if s!=test]; rng=np.random.default_rng(0); Xs,ys=[],[]
        for s in tr:
            X,y,_,_=data[s]; k=(y==1)|(rng.random(len(y))<0.15); Xs.append(X[k]); ys.append(y[k])
        clf=HistGradientBoostingClassifier(max_iter=300,learning_rate=0.08,max_leaf_nodes=31,random_state=0).fit(np.concatenate(Xs),np.concatenate(ys))
        # threshold: max F1 on the training sequences (full candidate sets)
        th_best=(0,0.5)
        bl=[per_image(clf.predict_proba(data[s][0])[:,1],data[s][2],data[s][1],data[s][3]) for s in tr]
        for th in np.linspace(0.05,0.95,19):
            f=np.mean([prf(*b,th)[2] for b in bl]); th_best=max(th_best,(f,th))
        X,y,img,L=data[test]; b=per_image(clf.predict_proba(X)[:,1],img,y,L); P,R,F=prf(*b,th_best[1])
        res[test]=dict(AP=ap(*b),P=P,R=R,F1=F,thr=th_best[1],cand_recall=float(b[1].sum()/max(b[2].sum(),1)))
        print(mode or "image", test, {k:round(float(v),3) for k,v in res[test].items()},flush=True)
    return res
if __name__=="__main__":
    out={}
    for m in sys.argv[1:]: out[m]=run(None if m=="image" else m)
    json.dump(out,open(f"det_{'_'.join(sys.argv[1:])}.json","w"),indent=1)
