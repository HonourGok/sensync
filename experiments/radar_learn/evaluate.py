"""Learned radar detector vs the sensync baseline (largest cluster per scan). Per scan the best-scoring cluster is the detection if its
score >= threshold (threshold = max F1 on the training sequences). Recall denominator = scans that contain a drone cluster.
Also: precision of the learned detector at the baseline's own recall (matched operating point). Models: GBDT on cluster features,
small PointNet on the cluster points (+ age, + Doppler/power/range in V2). Splits: leave-one-sequence-out in V1, in V2, and V1 -> V2."""
import sys, json, numpy as np, torch, torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier
torch.set_num_threads(2)
V1=[f"V1_{s}" for s in ["Avata","M300","Mavic2","Mavic3","Pham4"]]; V2=[f"V2_{s}" for s in ["m300s1","m300s2","m30s1","m30s2","p4s2"]]
D={n:dict(np.load(f"rc_{n}.npz")) for n in V1+V2}
def per_scan(score,d):
    s=d["scan"]; o=np.lexsort((score,s)); last=np.r_[s[o][1:]!=s[o][:-1],True]; k=o[last]; return score[k],d["y"][k]
def prf(sc,hit,ndet,thr):
    e=sc>=thr; tp=(e&(hit==1)).sum(); P=tp/max(e.sum(),1); R=tp/max(ndet,1); return P,R,2*P*R/max(P+R,1e-9),int(e.sum()),int(tp)
def ndet(d): return len(np.unique(d["scan"][d["y"]==1]))
def best_thr(pairs):
    return max((np.mean([prf(*per_scan(sc,d),ndet(d),th)[2] for sc,d in pairs]),th) for th in np.linspace(0.05,0.95,19))[1]
class PN(nn.Module):
    def __init__(s,cin):
        super().__init__(); s.f=nn.Sequential(nn.Linear(cin,32),nn.ReLU(),nn.Linear(32,64),nn.ReLU(),nn.Linear(64,64)); s.h=nn.Sequential(nn.Linear(64+4,32),nn.ReLU(),nn.Linear(32,1))
    def forward(s,p,g): return s.h(torch.cat([s.f(p).max(1).values,g],1)).squeeze(1)
def pn_prep(d,cols):
    P=np.nan_to_num(d["P"][:,:,:cols]); F=d["F"]; g=np.c_[F[:,1]/30,F[:,10]/3,np.minimum(F[:,14],10)/10,np.minimum(F[:,15],10)/10]   # range, age, dist-to-static, motion
    return torch.tensor(P),torch.tensor(g,dtype=torch.float32)
def pn_train(tr,cols,epochs=40,seed=0):
    torch.manual_seed(seed); P,G=zip(*[pn_prep(D[n],cols) for n in tr]); P=torch.cat(P); G=torch.cat(G); Y=torch.tensor(np.concatenate([D[n]["y"] for n in tr]),dtype=torch.float32)
    mu=P.reshape(-1,P.shape[2]).mean(0); sd=P.reshape(-1,P.shape[2]).std(0)+1e-6; m=PN(P.shape[2]); opt=torch.optim.Adam(m.parameters(),2e-3)
    pw=((1-Y.mean())/Y.mean()).clone().detach(); lf=nn.BCEWithLogitsLoss(pos_weight=pw)
    for ep in range(epochs):
        perm=torch.randperm(len(Y))
        for i in range(0,len(Y),256):
            j=perm[i:i+256]; loss=lf(m((P[j]-mu)/sd,G[j]),Y[j]); opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); return lambda n:torch.sigmoid(m((pn_prep(D[n],cols)[0]-mu)/sd,pn_prep(D[n],cols)[1])).detach().numpy()
def gb_train(tr,cols):
    g=HistGradientBoostingClassifier(max_iter=200,learning_rate=0.05,max_leaf_nodes=15,class_weight="balanced",random_state=0)
    g.fit(np.concatenate([D[n]["F"][:,:cols] for n in tr]),np.concatenate([D[n]["y"] for n in tr])); return lambda n:g.predict_proba(D[n]["F"][:,:cols])[:,1]
def run(name,folds,fcols,pcols):
    out={}
    for te,tr in folds:
        d=D[te]; nd=ndet(d); b=d["base"]==1; tpb=int((b&(d["y"]==1)).sum()); r=dict(n_scans_with_drone=nd,baseline=dict(P=tpb/max(b.sum(),1),R=tpb/nd,emitted=int(b.sum()),true=tpb))
        for mname,mk in (("gbdt",lambda:gb_train(tr,fcols)),("pointnet",lambda:pn_train(tr,pcols))):
            f=mk(); th=best_thr([(f(n),D[n]) for n in tr]); sc,hit=per_scan(f(te),d); P,R,F,e,tp=prf(sc,hit,nd,th)
            o=np.argsort(-sc); k=max(int(round(r["baseline"]["R"]*nd)),1); cum=np.cumsum(hit[o]==1); j=np.searchsorted(cum,k)   # matched recall
            Pm=k/(j+1) if j<len(o) else np.nan
            r[mname]=dict(P=P,R=R,F1=F,emitted=e,true=tp,thr=th,P_at_baseline_recall=float(Pm))
        out[te]=r
        print(name,te,"base P %.3f R %.3f | GBDT P %.3f R %.3f (P@baseR %.3f) | PointNet P %.3f R %.3f (P@baseR %.3f)"%(r["baseline"]["P"],r["baseline"]["R"],
              r["gbdt"]["P"],r["gbdt"]["R"],r["gbdt"]["P_at_baseline_recall"],r["pointnet"]["P"],r["pointnet"]["R"],r["pointnet"]["P_at_baseline_recall"]),flush=True)
    return out
SEED=int(sys.argv[2]) if len(sys.argv)>2 else 0
_pt=pn_train; pn_train=lambda tr,cols:_pt(tr,cols,seed=SEED)
which=sys.argv[1]; res={}
if which=="V1": res=run("V1",[(n,[m for m in V1 if m!=n]) for n in V1],19,4)
if which=="V2": res=run("V2",[(n,[m for m in V2 if m!=n]) for n in V2],31,7)
if which=="V1V2": res=run("V1->V2",[(n,V1) for n in V2],19,4)
json.dump(res,open(f"results_{which}_seed{SEED}.json","w"),indent=1,default=float)
