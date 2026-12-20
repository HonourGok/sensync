"""Detection v2: CNN (leave-one-sequence-out scores) vs CNN + radar (late fusion GBDT on [p_cnn, radar pixel distance, radar age]).
Fusion model trained on the other 4 sequences with ALIGNED radar time; at test time the radar clock is given as aligned (sensync),
raw (header stamps) or aligned + injected error. Also reports on the images where a radar detection exists within +-0.25 s."""
import json, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from detect_exp import radar_feat, per_image, ap, prf
from common import SEQS
MODES=["aligned","raw","shift_-1.0","shift_-0.5","shift_-0.25","shift_0.25","shift_0.5","shift_1.0"]
D={}
for s in SEQS:
    c=np.load(f"cand_{s}.npz"); L=json.load(open(f"lab_{s}.json")); it=np.array([l["t"] for l in L])[c["img"]]
    D[s]=dict(p=np.load(f"pcnn_{s}.npy"),y=c["y"],img=c["img"],L=L,rf={m:radar_feat(s,c["pos"],it,m) for m in MODES})
def X(s,m): return np.c_[D[s]["p"],D[s]["rf"][m]]
def best_thr(score_sets):
    return max((np.mean([prf(*b,th)[2] for b in score_sets]),th) for th in np.linspace(0.05,0.95,19))[1]
def main():
  res={}
  for test in SEQS:
      tr=[s for s in SEQS if s!=test]; d=D[test]; r={}
      th=best_thr([per_image(D[s]["p"],D[s]["img"],D[s]["y"],D[s]["L"]) for s in tr])
      b=per_image(d["p"],d["img"],d["y"],d["L"]); P,R,F=prf(*b,th); r["image_cnn"]=dict(AP=ap(*b),P=P,R=R,F1=F)
      has=np.zeros(len(d["L"]),bool); has[d["img"][d["rf"]["aligned"][:,0]<999]]=True
      sub=lambda bb:(bb[0][has],bb[1][has],bb[2][has])
      r["image_cnn_radar_frames"]=dict(AP=ap(*sub(b)),n=int(has.sum()))
      rng=np.random.default_rng(0); Xs,ys=[],[]
      for s in tr:
          y=D[s]["y"]; k=(y==1)|(rng.random(len(y))<0.2); Xs.append(X(s,"aligned")[k]); ys.append(y[k])
      g=HistGradientBoostingClassifier(max_iter=200,learning_rate=0.05,max_leaf_nodes=15,random_state=0).fit(np.concatenate(Xs),np.concatenate(ys))
      thf=best_thr([per_image(g.predict_proba(X(s,"aligned"))[:,1],D[s]["img"],D[s]["y"],D[s]["L"]) for s in tr])
      for m in MODES:
          bf=per_image(g.predict_proba(X(test,m))[:,1],d["img"],d["y"],d["L"]); P,R,F=prf(*bf,thf)
          r[f"fusion_{m}"]=dict(AP=ap(*bf),P=P,R=R,F1=F,AP_radar_frames=ap(*sub(bf)))
      res[test]=r
      print(test,"img AP %.3f F1 %.3f | fusion aligned AP %.3f F1 %.3f | raw AP %.3f | radar frames n=%d img AP %.3f fus AP %.3f raw %.3f"%(
          r["image_cnn"]["AP"],r["image_cnn"]["F1"],r["fusion_aligned"]["AP"],r["fusion_aligned"]["F1"],r["fusion_raw"]["AP"],
          r["image_cnn_radar_frames"]["n"],r["image_cnn_radar_frames"]["AP"],r["fusion_aligned"]["AP_radar_frames"],r["fusion_raw"]["AP_radar_frames"]),flush=True)
  json.dump(res,open("det2_results.json","w"),indent=1)

if __name__=='__main__': main()
