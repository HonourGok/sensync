"""Cross-session drone-type classification on V2/V3 (3 classes: M300, M30, P4). Fold A: train s1 -> test s2; fold B: train s2 -> test s1.
Image CNN on drone crops; CONTROL CNN on background crops (same images, no drone); radar GBDT on cluster features (Doppler, power,
shape) of true radar detections; late fusion on test radar detections paired with an image crop within +-0.3 s; 2 s window vote.
Reported per fold and averaged; chance = 1/3."""
import json, numpy as np
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.ensemble import HistGradientBoostingClassifier
from cnn import train, predict
from v2common import *
TYPES=["m300","m30","p4"]
def ev(p,y):
    yh=p.argmax(1); return dict(acc=float((yh==y).mean()),macroF1=float(f1_score(y,yh,average="macro",labels=list(range(len(p[0]))))),n=int(len(y)),cm=confusion_matrix(y,yh,labels=list(range(len(p[0])))).tolist())
def win_vote(p,y,t,w=2.0):
    W={}
    for pp,yy,tt in zip(p,y,t): W.setdefault((int(yy),int(tt//w)),[]).append(np.log(pp+1e-6))
    return ev(np.array([np.exp(np.mean(v,0)) for v in W.values()]),np.array([k[0] for k in W]))
import sys
def tsplit(s,part):   # within-session split for P4 (only p4s2 usable): first 60 % / last 35 % of time
    d=dict(np.load(f"cls_{s}.npz")); t=d["meta"][:,1]; a,b=np.quantile(t,[0.60,0.65]); k=t<a if part=="tr" else t>b
    return {"drone":d["drone"][k],"bg":d["bg"][k],"meta":d["meta"][k],"_t":(a,b,part)}
res={}
THREE=len(sys.argv)>1 and sys.argv[1]=="3"
TYPES=["m300","m30","p4"] if THREE else ["m300","m30"]; NC=len(TYPES)
for fold,(trs,tes) in {"s1->s2":("s1","s2"),"s2->s1":("s2","s1")}.items():
    tr=[f"{k}{trs}" if k!="p4" else "p4s2_tr" for k in TYPES]; te=[f"{k}{tes}" if k!="p4" else "p4s2_te" for k in TYPES]
    D={s:(tsplit("p4s2",s[-2:]) if s.startswith("p4") else np.load(f"cls_{s}.npz")) for s in tr+te}
    Xtr=np.concatenate([D[s]["drone"] for s in tr]); Btr=np.concatenate([D[s]["bg"] for s in tr]); Ytr=np.concatenate([np.full(len(D[s]["drone"]),i) for i,s in enumerate(tr)])
    Xte=np.concatenate([D[s]["drone"] for s in te]); Bte=np.concatenate([D[s]["bg"] for s in te]); Yte=np.concatenate([np.full(len(D[s]["drone"]),i) for i,s in enumerate(te)])
    Tte=np.concatenate([D[s]["meta"][:,1] for s in te]); Rte=np.concatenate([D[s]["meta"][:,2] for s in te])
    w=len(Ytr)/(NC*np.bincount(Ytr,minlength=NC)); r={}
    pi=predict(train(Xtr,Ytr,ncls=NC,epochs=12,weights=w),Xte); r["image"]=ev(pi,Yte); r["image_2s_vote"]=win_vote(pi,Yte,Tte)
    pb=predict(train(Btr,Ytr,ncls=NC,epochs=12,weights=w),Bte); r["CONTROL_background"]=ev(pb,Yte)
    r["image_by_range"]={f"{lo}-{hi}m":dict(n=int(k.sum()),acc=float((pi[k].argmax(1)==Yte[k]).mean())) for lo,hi in ((0,10),(10,20),(20,35),(35,80)) for k in [(Rte>=lo)&(Rte<hi)] if k.sum()>20}
    def RF(ss):
        out=[]
        for s in ss:
            q=dict(np.load(f"radar_fus_{(s[:4] if s.startswith('p4') else s)}.npz"))
            if s.startswith("p4"):
                a,b=np.quantile(np.load("cls_p4s2.npz")["meta"][:,1],[0.60,0.65]); k=q["tcam"]<a if s.endswith("tr") else q["tcam"]>b
                q={kk:(v[k] if hasattr(v,"__len__") and len(v)==len(k) else v) for kk,v in q.items()}
            out.append(q)
        return out
    rtr=RF(tr); rte=RF(te)
    Ftr=np.concatenate([q["F"][q["true"]] for q in rtr]); Yrt=np.concatenate([np.full(q["true"].sum(),i) for i,q in enumerate(rtr)])
    Fte=np.concatenate([q["F"][q["true"]] for q in rte]); Yre=np.concatenate([np.full(q["true"].sum(),i) for i,q in enumerate(rte)]); Tre=np.concatenate([q["tcam"][q["true"]] for q in rte])
    gb=HistGradientBoostingClassifier(max_iter=200,learning_rate=0.05,class_weight="balanced",random_state=0).fit(Ftr,Yrt); pr=gb.predict_proba(Fte)
    r["radar"]=ev(pr,Yre); r["radar_2s_vote"]=win_vote(pr,Yre,Tre)
    fi,fr,fy,ft=[],[],[],[]
    for j,(t,y) in enumerate(zip(Tre,Yre)):
        k=np.where((Yte==y)&(np.abs(Tte-t)<0.3))[0]
        if len(k): fi.append(pi[k[np.abs(Tte[k]-t).argmin()]]); fr.append(pr[j]); fy.append(y); ft.append(t)
    fi,fr,fy,ft=map(np.array,(fi,fr,fy,ft))
    if len(fy):
        r["paired_image"]=ev(fi,fy); r["paired_radar"]=ev(fr,fy); pf=np.exp(np.log(fi+1e-6)+np.log(fr+1e-6)); pf/=pf.sum(1,keepdims=True)
        r["paired_fusion"]=ev(pf,fy); r["paired_fusion_2s_vote"]=win_vote(pf,fy,ft)
    res[fold]=r
    print("==",fold,"train crops",len(Ytr),"test crops",len(Yte),"radar train/test",len(Yrt),len(Yre))
    for k,v in r.items():
        if isinstance(v,dict) and "acc" in v: print(f"  {k:24s} acc {v['acc']:.3f} macroF1 {v['macroF1']:.3f} n={v['n']}")
    print("  image by range",r["image_by_range"],flush=True)
json.dump(res,open(f"cls_results_{NC}class.json","w"),indent=1)
