"""Where will it go? Motion forecasting on the drone's 3D trajectory (Leica, resampled 5 Hz) and pixel trajectory (labels, ~7.8 Hz).
Protocol: leave-one-sequence-out; input = last 2 s of positions; predict displacement at H = 0.5 / 1 / 2 s.
Models: static (stays), constant velocity (last 0.4 s), GBDT on the 2 s history (one model per axis per horizon).
History is ground truth here (standard forecasting protocol); with the tracker's own states see track_eval.py."""
import json, numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from common import *
HS=(0.5,1.0,2.0); DT=0.2; NH=10                       # 2 s history at 5 Hz
def series(s, kind):
    if kind=="3d":
        Tg,G=load_gt(s); t=np.arange(Tg[0],Tg[-1],DT); g,ok=gt_at(Tg,G,t); return t,g,ok
    L=json.load(open(f"lab_{s}.json")); tt=np.array([l["t"] for l in L]); P=np.array([[l["u"],l["v"]] for l in L]); v=np.array([l["vis"] for l in L])
    t=np.arange(tt[0],tt[-1],DT); i=np.clip(np.searchsorted(tt,t),1,len(tt)-1)
    ok=v[i]&v[i-1]&(tt[i]-tt[i-1]<0.5); w=((t-tt[i-1])/(tt[i]-tt[i-1]))[:,None]; return t,(1-w)*P[i-1]+w*P[i],ok
def samples(s,kind,H):
    t,X,ok=series(s,kind); k=int(round(H/DT)); F,Y,C=[],[],[]
    for i in range(NH,len(t)-k):
        if not ok[i-NH:i+1].all() or not ok[i+k]: continue
        hist=X[i-NH:i+1]-X[i]; F.append(np.r_[hist.ravel(),X[i]]); Y.append(X[i+k]-X[i]); C.append((X[i]-X[i-2])/(2*DT)*H)
    return np.array(F),np.array(Y),np.array(C)
res={}
for kind in ("3d","px"):
    for H in HS:
        D={s:samples(s,kind,H) for s in SEQS}; e={"static":[],"cv":[],"gbdt":[]}
        for test in SEQS:
            Ftr=np.concatenate([D[s][0] for s in SEQS if s!=test]); Ytr=np.concatenate([D[s][1] for s in SEQS if s!=test])
            F,Y,C=D[test]; pred=np.column_stack([HistGradientBoostingRegressor(max_iter=200,learning_rate=0.05,random_state=0).fit(Ftr,Ytr[:,a]).predict(F) for a in range(Y.shape[1])])
            e["static"].append(np.median(np.linalg.norm(Y,axis=1))); e["cv"].append(np.median(np.linalg.norm(Y-C,axis=1))); e["gbdt"].append(np.median(np.linalg.norm(Y-pred,axis=1)))
        res[f"{kind}_H{H}"]={k:dict(mean_over_seq=float(np.mean(v)),per_seq=[round(float(x),3) for x in v]) for k,v in e.items()}
        print(kind,"H=%.1fs"%H,{k:round(float(np.mean(v)),3) for k,v in e.items()},flush=True)
json.dump(res,open("forecast_results.json","w"),indent=1)
