"""Stage 3b: drone-type classification (5 classes = 5 V1 sequences). Per sequence: first 60 % of time = train, last 35 % = test
(5 % gap). Image CNN on drone crops; CONTROL: same CNN on background crops (if this works, the background/session leaks the class).
Radar: GBDT on cluster shape features of true radar detections. Late fusion: mean log-probability of image and radar within +-0.3 s,
and 2 s window voting. Reports accuracy, macro-F1, per range bin."""
import json, numpy as np
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.ensemble import HistGradientBoostingClassifier
from cnn import train, predict
from common import SEQS
def split(t):
    t0,t1=t.min(),t.max(); a=t0+0.60*(t1-t0); b=t0+0.65*(t1-t0); return t<a, t>b
D={s:np.load(f"cls_{s}.npz") for s in SEQS}; res={}
Xtr,Ytr,Xte,Yte,Btr,Bte,Mte=[],[],[],[],[],[],[]
for c,s in enumerate(SEQS):
    m=D[s]["meta"]; tr,te=split(m[:,1])
    Xtr.append(D[s]["drone"][tr]); Ytr.append(np.full(tr.sum(),c)); Btr.append(D[s]["bg"][tr])
    Xte.append(D[s]["drone"][te]); Yte.append(np.full(te.sum(),c)); Bte.append(D[s]["bg"][te]); Mte.append(np.c_[np.full(te.sum(),c),m[te]])
Xtr,Ytr,Xte,Yte,Btr,Bte,Mte=map(np.concatenate,(Xtr,Ytr,Xte,Yte,Btr,Bte,Mte))
w=len(Ytr)/(5*np.bincount(Ytr))
def ev(name,p,y):
    yh=p.argmax(1); r=dict(acc=float((yh==y).mean()),macroF1=float(f1_score(y,yh,average="macro")),cm=confusion_matrix(y,yh,labels=range(5)).tolist())
    print(name,{k:round(v,3) for k,v in r.items() if k!="cm"},flush=True); return r
mi=train(Xtr,Ytr,ncls=5,epochs=12,weights=w); pi=predict(mi,Xte); res["image"]=ev("image (drone crop)",pi,Yte)
mb=train(Btr,Ytr,ncls=5,epochs=12,weights=w); pb=predict(mb,Bte); res["control_background"]=ev("CONTROL background crop",pb,Yte)
rng_=Mte[:,3]; res["image_by_range"]={}
for lo,hi in ((0,10),(10,15),(15,20),(20,40)):
    k=(rng_>=lo)&(rng_<hi)
    if k.sum()>20: res["image_by_range"][f"{lo}-{hi}m"]=dict(n=int(k.sum()),acc=float((pi[k].argmax(1)==Yte[k]).mean()))
print("image acc by range",res["image_by_range"])
# radar
RF,RY,RT,RS=[],[],[],[]
for c,s in enumerate(SEQS):
    r=np.load(f"radar_fus_{s}.npz"); k=r["true"]; RF.append(r["F"][k]); RY.append(np.full(k.sum(),c)); RT.append(r["tcam"][k])
RF,RY,RT=map(np.concatenate,(RF,RY,RT)); rtr=np.zeros(len(RY),bool); rte=np.zeros(len(RY),bool)
for c in range(5):
    k=RY==c; a,b=split(RT[k]); rtr[np.where(k)[0][a]]=True; rte[np.where(k)[0][b]]=True
gb=HistGradientBoostingClassifier(max_iter=200,learning_rate=0.05,class_weight="balanced",random_state=0).fit(RF[rtr],RY[rtr])
pr=gb.predict_proba(RF[rte]); res["radar"]=ev("radar (cluster shape)",pr,RY[rte])
# late fusion on radar test detections that have an image crop within +-0.3 s (same class sequence)
ti=Mte[:,2]; fu_i,fu_r,fu_y=[],[],[]
for j,(t,y) in enumerate(zip(RT[rte],RY[rte])):
    k=np.where((Mte[:,0]==y)&(np.abs(ti-t)<0.3))[0]
    if len(k): fu_i.append(pi[k[np.abs(ti[k]-t).argmin()]]); fu_r.append(pr[j]); fu_y.append(y)
fu_i,fu_r,fu_y=map(np.array,(fu_i,fu_r,fu_y)); print("paired image+radar samples",len(fu_y))
res["paired_image_only"]=ev("paired: image only",fu_i,fu_y); res["paired_radar_only"]=ev("paired: radar only",fu_r,fu_y)
res["paired_fusion"]=ev("paired: fusion (mean log p)",np.exp(np.log(fu_i+1e-6)+np.log(fu_r+1e-6)),fu_y)
# 2 s window voting (track-level), image only
win={}
for p,(c,i,t,rg,sz) in zip(pi,Mte): win.setdefault((int(c),int(t//2)),[]).append(np.log(p+1e-6))
wy=np.array([k[0] for k in win]); wp=np.array([np.exp(np.mean(v,0)) for v in win.values()]); res["image_2s_window"]=ev("image, 2 s window vote",wp,wy)
json.dump(res,open("cls_results.json","w"),indent=1)
