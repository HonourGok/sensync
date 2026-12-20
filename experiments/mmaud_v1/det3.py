"""Rule fusion (2 parameters chosen on the 4 training sequences): logit(p_cnn) + w * exp(-(d_radar/sigma)^2); no radar -> p_cnn unchanged."""
import json, numpy as np
from det2 import D, MODES, per_image, ap, prf, best_thr
from common import SEQS
lg=lambda p:np.log(p+1e-6)-np.log(1-p+1e-6)
def fuse(s,m,w,sg):
    d=D[s]["rf"][m][:,0]; z=lg(D[s]["p"])+w*np.exp(-(d/sg)**2); return 1/(1+np.exp(-z))
res={}
for test in SEQS:
    tr=[s for s in SEQS if s!=test]
    best=max((np.mean([ap(*per_image(fuse(s,"aligned",w,sg),D[s]["img"],D[s]["y"],D[s]["L"])) for s in tr]),w,sg)
             for w in (0,1,2,3,4,6) for sg in (10,20,40,80))
    _,w,sg=best; d=D[test]; has=np.zeros(len(d["L"]),bool); has[d["img"][d["rf"]["aligned"][:,0]<999]]=True
    sub=lambda bb:(bb[0][has],bb[1][has],bb[2][has])
    th=best_thr([per_image(fuse(s,"aligned",w,sg),D[s]["img"],D[s]["y"],D[s]["L"]) for s in tr])
    r=dict(w=w,sigma=sg); bi=per_image(d["p"],d["img"],d["y"],d["L"]); r["image"]=dict(AP=ap(*bi),AP_rf=ap(*sub(bi)))
    for m in MODES:
        b=per_image(fuse(test,m,w,sg),d["img"],d["y"],d["L"]); P,R,F=prf(*b,th); r[m]=dict(AP=ap(*b),AP_rf=ap(*sub(b)),F1=F)
    res[test]=r
    print(test,f"w={w} sg={sg}","| AP all: img %.3f fus %.3f raw %.3f | AP radar frames: img %.3f fus %.3f raw %.3f"%(r["image"]["AP"],r["aligned"]["AP"],r["raw"]["AP"],r["image"]["AP_rf"],r["aligned"]["AP_rf"],r["raw"]["AP_rf"]))
    print("   shifts AP_rf:"," ".join(f"{m[6:]}:{r[m]['AP_rf']:.3f}" for m in MODES if m.startswith("shift")))
json.dump(res,open("det3_results.json","w"),indent=1)
