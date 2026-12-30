"""python compare.py RUNS SWITCH_OUT : clean, 9 thermal faults, 9 visible faults, all 18; paired differences with intervals over filming places."""
import sys
import glob,evaluate as E,numpy as np
from data import SEEN,UNSEEN
F=("missing",)+SEEN+UNSEEN
runs, sw = sys.argv[1:3]
V = {}
G={"clean":["clean"],"ir9":["ir_"+k for k in F],"rgb9":["rgb_"+k for k in F]};G["all18"]=G["ir9"]+G["rgb9"]
for k in("any","any_notransplant","concat","rgb","ir","sw_top"):
  J={}
  for p in glob.glob(f"{runs if k == 'any_notransplant' else sw}/{k}_f?_s0.npy"):
    for c,rr in np.load(p,allow_pickle=True)[0].items(): J.setdefault(c,[]).extend(q for q in(E.judge(r,c) for r in rr) if q)
  pv={c:E.per_video(q,lambda r:r[2]) for c,q in J.items()}
  V[k]={g:{v:np.mean([pv.get(c,pv["clean"])[v] for c in q]) for v in pv["clean"]} for g,q in G.items()}
  print(k,{g:round(E.macro(V[k][g]),3) for g in G})
for a,b in(("sw_top","any"),("sw_top","concat"),("concat","any"),("concat","rgb"),("concat","ir"),("any","any_notransplant")):
  print(a,"-",b,"; ".join("%s %+.3f [%+.3f,%+.3f]"%(g,*E.boot(V[a][g],V[b][g])) for g in G))
